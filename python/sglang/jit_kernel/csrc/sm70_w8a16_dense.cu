// Native Volta (SM70) online W8A16 dense linear & HyperConnection kernels.
//
// Weight layout:
//   w_u8:   [N, K] uint8  (symmetric per-row INT8 stored as q + 128, q in [-127, 127])
//   scales: [N]    fp16   (row scale amax / 127.0)
//
// Kernels:
//   1. w8a16_gemv_kernel        (M = 1..4, general N >= 512 or K < 2048)
//   2. w8a16_gemv_splitk_kernel (M = 1..4, small N < 512 && K >= 2048, 128 threads/row)
//   3. w8a16_gemv_smallk_kernel (M = 1..4, K < 512 e.g. shared_expert down K=160/320)
//   4. w8a16_hc_down_silu_kernel(M = 1..8, fused HC down + /hc + SiLU, 128 threads/row)
//   5. w8a16_hc_up_reduce_kernel(M = 1..8, fused HC up + sigmoid + mul x_norm + mean)
//   6. w8a16_hmma_kernel        (M = 5..64, software-pipelined mma.sync.m8n8k4.row.col
//                                with deterministic self-resetting split-K)
//   7. hc_sigmoid_mul_mean_kernel (M = 9..64 epilogue for w8a16_hmma HC up)
//   8. dequant_u8_to_f16_kernel (M > 64 prefill -> cuBLAS FP16 Tensor Cores)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace sglang::sm70_w8a16 {

#define W8_HMMA_RC(C, A0, A1, B0, B1)                                         \
  asm volatile(                                                               \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                      \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                          \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),           \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                    \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Unpack 4 uint8 (int8 + 128) into 2 half2s: 2 Volta instructions per half2.
// IEEE-754 FP16 exponent 0x64 => 1024 + byte; subtracting 1152.0 gives byte - 128.
__device__ __forceinline__ void unpack_u8x4(uint32_t u4, __half2& h0, __half2& h1) {
  const __half2 bias = __float2half2_rn(1152.0f);
  const uint32_t r0 = __byte_perm(u4, 0x64646464u, 0x4140);
  const uint32_t r1 = __byte_perm(u4, 0x64646464u, 0x4342);
  h0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), bias);
  h1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), bias);
}

__device__ __forceinline__ uint4 unpack_u8x8_to_u4(uint2 u2) {
  __half2 h[4];
  unpack_u8x4(u2.x, h[0], h[1]);
  unpack_u8x4(u2.y, h[2], h[3]);
  return *reinterpret_cast<const uint4*>(h);
}

// ============================================================================
// 1. General W8A16 GEMV for M = 1..4 (1 warp per output row, 4 warps/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_kernel(const __half* __restrict__ x,
                  const uint8_t* __restrict__ w_u8,
                  const __half* __restrict__ scales,
                  const __half* __restrict__ bias,
                  __half* __restrict__ out,
                  int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = lane; ku < k_u4; ku += 32) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  const float sc = __half2float(scales[n]);
  const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) out[(int64_t)m * N + n] = __float2half_rn(v * sc + b);
    }
  }
}

// ============================================================================
// 2. Small-N Tall-K W8A16 GEMV for M = 1..4 (128 threads = 4 warps per row)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_splitk_kernel(const __half* __restrict__ x,
                         const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         const __half* __restrict__ bias,
                         __half* __restrict__ out,
                         int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 128) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  __shared__ float s_red[4][M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    const float sc = __half2float(scales[n]);
    const float b = bias ? __half2float(bias[n]) : 0.0f;
    out[(int64_t)tid * N + n] = __float2half_rn(tot * sc + b);
  }
}

// ============================================================================
// 3. Small-K W8A16 GEMV for M = 1..4, K < 512 (8 threads/row, 16 rows/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_smallk_kernel(const __half* __restrict__ x,
                         const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         const __half* __restrict__ bias,
                         __half* __restrict__ out,
                         int M, int N, int K) {
  const int sub = threadIdx.x >> 3;   // 0..15
  const int lane8 = threadIdx.x & 7;  // 0..7
  const int n = blockIdx.x * 16 + sub;
  if (n >= N) return;

  const uint2* w_row = reinterpret_cast<const uint2*>(w_u8 + (int64_t)n * K);
  const int k_u2 = K >> 3;  // K / 8
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = lane8; ku < k_u2; ku += 8) {
    const uint2 qw = __ldcs(w_row + ku);
    __half2 wv[4];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    const int k_off = ku << 3;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        acc[m] += __low2float(s0) + __high2float(s0);
      }
    }
  }

  const float sc = __half2float(scales[n]);
  const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_down_sync(0xffffffffu, v, 4, 8);
      v += __shfl_down_sync(0xffffffffu, v, 2, 8);
      v += __shfl_down_sync(0xffffffffu, v, 1, 8);
      if (lane8 == 0) out[(int64_t)m * N + n] = __float2half_rn(v * sc + b);
    }
  }
}

// ============================================================================
// 4. Fused W8A16 HC Down + /hc + SiLU (M = 1..8, 128 threads = 1 row/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_hc_down_silu_kernel(const __half* __restrict__ x_norm,
                          const uint8_t* __restrict__ w_down_u8,
                          const __half* __restrict__ s_down,
                          __half* __restrict__ out_down,
                          int M, int N, int K, float inv_hc) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_down_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 128) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_norm + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_norm + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  __shared__ float s_red[4][M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    float v = tot * (__half2float(s_down[n]) * inv_hc);
    float sv = v / (1.0f + __expf(-v));
    out_down[(int64_t)tid * N + n] = __float2half_rn(sv);
  }
}

// ============================================================================
// 5. Fused W8A16 HC Up + sigmoid + mul x_norm + mean(dim=hc) (M = 1..8)
//    down: [M, R] fp16 (R <= 512, R % 8 == 0, loaded once into SMEM!)
//    w_up_u8: [hc * H, R] uint8, s_up: [hc * H] fp16
//    x_norm: [M, hc * H] fp16 -> out: [M, H] fp16
//    16 hidden cols/CTA, 8 threads/col (coalesced 64B loads along R).
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_hc_up_reduce_kernel(const __half* __restrict__ down,
                          const __half* __restrict__ x_norm,
                          const uint8_t* __restrict__ w_up_u8,
                          const __half* __restrict__ s_up,
                          __half* __restrict__ out,
                          int M, int H, int R, int hc) {
  extern __shared__ __half s_down[];  // [M * R]
  const int tid = threadIdx.x;
  const int total_u4 = (M * R) >> 3;
  for (int i = tid; i < total_u4; i += 128) {
    reinterpret_cast<uint4*>(s_down)[i] = __ldg(reinterpret_cast<const uint4*>(down) + i);
  }
  __syncthreads();

  const int sub = tid >> 3;   // 0..15
  const int lane8 = tid & 7;  // 0..7
  const int h = blockIdx.x * 16 + sub;
  if (h >= H) return;

  const int r_u2 = R >> 3;
  const int hcH = hc * H;
  float out_acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) out_acc[m] = 0.0f;

  for (int b = 0; b < hc; ++b) {
    const int row_idx = b * H + h;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_up_u8 + (int64_t)row_idx * R);
    float acc[M_STATIC];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int ru = lane8; ru < r_u2; ru += 8) {
      const uint2 qw = __ldcs(w_row + ru);
      __half2 wv[4];
      unpack_u8x4(qw.x, wv[0], wv[1]);
      unpack_u8x4(qw.y, wv[2], wv[3]);
      const int r_off = ru << 3;
#pragma unroll
      for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
          const uint4 da = *reinterpret_cast<const uint4*>(s_down + m * R + r_off);
          const __half2* d0 = reinterpret_cast<const __half2*>(&da);
          __half2 s0 = __hmul2(d0[0], wv[0]);
          s0 = __hfma2(d0[1], wv[1], s0);
          s0 = __hfma2(d0[2], wv[2], s0);
          s0 = __hfma2(d0[3], wv[3], s0);
          acc[m] += __low2float(s0) + __high2float(s0);
        }
      }
    }

    const float sc = __half2float(s_up[row_idx]);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        float v = acc[m];
        v += __shfl_down_sync(0xffffffffu, v, 4, 8);
        v += __shfl_down_sync(0xffffffffu, v, 2, 8);
        v += __shfl_down_sync(0xffffffffu, v, 1, 8);
        if (lane8 == 0) {
          float g = 1.0f / (1.0f + __expf(-(v * sc)));
          float xv = __half2float(__ldg(x_norm + (int64_t)m * hcH + row_idx));
          out_acc[m] += g * xv;
        }
      }
    }
  }

  if (lane8 == 0) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) out[(int64_t)m * H + h] = __float2half_rn(out_acc[m] * inv_hc);
    }
  }
}

// ============================================================================
// 6. Software-Pipelined Volta SM70 W8A16 hmma.884 GEMM (M = 5..64)
//    EPILOGUE == 0: out = acc * scales[col] (+ bias[col])
//    EPILOGUE == 1: out = silu(acc * scales[col] * extra_scale)
// ============================================================================
template <int MB, int WARPS_N, int WARPS_K, int K_TILE, int SPLIT_K_CTA, int EPILOGUE>
__global__ void __launch_bounds__(WARPS_N * WARPS_K * 32)
w8a16_hmma_kernel(const __half* __restrict__ X,
                  const uint8_t* __restrict__ W_u8,
                  const __half* __restrict__ scales,
                  const __half* __restrict__ bias,
                  __half* __restrict__ Y,
                  float* __restrict__ partials,
                  int* __restrict__ counters,
                  int M, int N, int K, float extra_scale) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WARPS_N * 32;
  constexpr int K_PAD  = K_TILE + 8;
  constexpr int NTHREADS = WARPS_N * WARPS_K * 32;
  constexpr int VECS_PER_ROW = K_TILE / 8;
  constexpr int ROWS_PER_STEP = NTHREADS / VECS_PER_ROW;
  constexpr int W_ITERS = (N_TILE + ROWS_PER_STEP - 1) / ROWS_PER_STEP;
  constexpr int X_ITERS = (M_TILE + ROWS_PER_STEP - 1) / ROWS_PER_STEP;

  const int n_block = blockIdx.x;
  const int m_block = blockIdx.y;
  const int sk_cta  = blockIdx.z;
  const int tid     = threadIdx.x;
  const int warp    = tid >> 5;
  const int lane    = tid & 31;
  const int wn      = warp % WARPS_N;
  const int wk      = warp / WARPS_N;
  const int qp      = (lane >> 2) & 3;
  const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int m_base = m_block * M_TILE;
  const int n_base = n_block * N_TILE;

  union Smem {
    struct {
      __half sW[N_TILE * K_PAD];
      __half sX[M_TILE * K_PAD];
    } st;
    float sRed[WARPS_K > 1 ? WARPS_K * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  const int num_k_tiles = K / K_TILE;
  const int kt_start = (num_k_tiles * sk_cta) / SPLIT_K_CTA;
  const int kt_end   = (num_k_tiles * (sk_cta + 1)) / SPLIT_K_CTA;

  const int load_col_vec = tid & (VECS_PER_ROW - 1);
  const int load_row_0   = tid / VECS_PER_ROW;

  const uint8_t* w_row_ptrs[W_ITERS];
  bool w_row_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int nr = n_base + dr;
    w_row_ok[it] = (dr < N_TILE && nr < N);
    w_row_ptrs[it] = W_u8 + (size_t)(w_row_ok[it] ? nr : 0) * K + load_col_vec * 8;
  }
  const __half* x_row_ptrs[X_ITERS];
  bool x_row_ok[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int mr = m_base + dr;
    x_row_ok[it] = (dr < M_TILE && mr < M);
    x_row_ptrs[it] = X + (size_t)(x_row_ok[it] ? mr : 0) * K + load_col_vec * 8;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  constexpr int WK_K = K_TILE / WARPS_K;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;

  uint2 rW[W_ITERS];
  uint4 rX[X_ITERS];

  if (kt_start < kt_end) {
    const int k_off = kt_start * K_TILE;
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < N_TILE) {
        uint2 raw = w_row_ok[it]
                        ? __ldcs(reinterpret_cast<const uint2*>(w_row_ptrs[it] + k_off))
                        : make_uint2(0x80808080u, 0x80808080u);
        *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
            unpack_u8x8_to_u4(raw);
      }
    }
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < M_TILE) {
        *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + load_col_vec * 8) =
            x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                         : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
  }

  for (int kt = kt_start; kt < kt_end; ++kt) {
    if (kt + 1 < kt_end) {
      const int k_off = (kt + 1) * K_TILE;
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        rW[it] = w_row_ok[it]
                     ? __ldcs(reinterpret_cast<const uint2*>(w_row_ptrs[it] + k_off))
                     : make_uint2(0x80808080u, 0x80808080u);
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        rX[it] = x_row_ok[it]
                     ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                     : make_uint4(0, 0, 0, 0);
      }
    }

    const __half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(
            smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        W8_HMMA_RC(c[mb], A[0], A[1], B[0], B[1]);
        W8_HMMA_RC(c[mb], A[2], A[3], B[2], B[3]);
      }
    }

    if (kt + 1 < kt_end) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < N_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
              unpack_u8x8_to_u4(rW[it]);
        }
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < M_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + load_col_vec * 8) = rX[it];
        }
      }
      __syncthreads();
    }
  }

  auto finish = [&](int row, int col, float acc) {
    float v = acc * __half2float(scales[col]);
    if constexpr (EPILOGUE == 1) {
      v *= extra_scale;
      v = v / (1.0f + __expf(-v));
    } else if (bias) {
      v += __half2float(bias[col]);
    }
    Y[(size_t)row * N + col] = __float2half_rn(v);
  };

  if constexpr (WARPS_K == 1 && SPLIT_K_CTA == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = m_base + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int col = n_base + wn * 32 + qp * 8 +
                        ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < M && col < N) finish(row, col, c[mb][i]);
      }
    }
    return;
  }

  // Reduce across WARPS_K in SMEM if WARPS_K > 1
  if constexpr (WARPS_K > 1) {
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int lcol = wn * 32 + qp * 8 +
                         ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem.sRed[(wk * M_TILE + lrow) * N_TILE + lcol] = c[mb][i];
      }
    }
    __syncthreads();
  }

  if constexpr (SPLIT_K_CTA == 1) {
    constexpr int TOTAL = M_TILE * N_TILE;
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      const int lrow = idx / N_TILE;
      const int lcol = idx - lrow * N_TILE;
      const int row = m_base + lrow;
      const int col = n_base + lcol;
      if (row < M && col < N) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < WARPS_K; ++k) acc += smem.sRed[k * TOTAL + idx];
        finish(row, col, acc);
      }
    }
    return;
  }

  // SPLIT_K_CTA > 1: deterministic last-block reduction with self-resetting counters
  constexpr int TOTAL = M_TILE * N_TILE;
  const int tile_id = m_block * gridDim.x + n_block;
  float* my_part = partials + ((size_t)tile_id * SPLIT_K_CTA + sk_cta) * TOTAL;

  if constexpr (WARPS_K == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int lcol = wn * 32 + qp * 8 +
                         ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        my_part[lrow * N_TILE + lcol] = c[mb][i];
      }
    }
  } else {
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < WARPS_K; ++k) acc += smem.sRed[k * TOTAL + idx];
      my_part[idx] = acc;
    }
  }

  __threadfence();
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) {
    int old = atomicAdd(counters + tile_id, 1);
    is_last = (old == SPLIT_K_CTA - 1);
  }
  __syncthreads();

  if (is_last) {
    const float* base_part = partials + (size_t)tile_id * SPLIT_K_CTA * TOTAL;
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      const int lrow = idx / N_TILE;
      const int lcol = idx - lrow * N_TILE;
      const int row = m_base + lrow;
      const int col = n_base + lcol;
      if (row < M && col < N) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < SPLIT_K_CTA; ++s) acc += base_part[(size_t)s * TOTAL + idx];
        finish(row, col, acc);
      }
    }
    __syncthreads();
    if (tid == 0) counters[tile_id] = 0;
  }
}

// ============================================================================

// ============================================================================
// 6b. Wide-K (K_TILE=128, 16-byte uint4 W loads) W8A16 HMMA for large-N vocab
//     (N >= 16384, K % 128 == 0, SK=1). Halves K-loop iterations & barriers and
//     loads full 128B cache lines per row: 182us (M=12), 227us (M=24), 330us (M=48).
// ============================================================================
template <int MB, int WN, int WK>
__global__ void __launch_bounds__(WN * WK * 32)
w8a16_hmma_k128_kernel(const __half* __restrict__ X,
                       const uint8_t* __restrict__ W_u8,
                       const __half* __restrict__ scales,
                       const __half* __restrict__ bias,
                       __half* __restrict__ Y,
                       int M, int N, int K) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WN * 32;
  constexpr int K_TILE = 128;
  constexpr int K_PAD = K_TILE + 8;
  constexpr int NTHREADS = WN * WK * 32;
  constexpr int W_ROWS_STEP = NTHREADS / 8;
  constexpr int W_ITERS = (N_TILE + W_ROWS_STEP - 1) / W_ROWS_STEP;
  constexpr int X_ROWS_STEP = NTHREADS / 16;
  constexpr int X_ITERS = (M_TILE + X_ROWS_STEP - 1) / X_ROWS_STEP;

  const int n_base = blockIdx.x * N_TILE;
  const int m_base = blockIdx.y * M_TILE;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WN;
  const int wk = warp / WN;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  union Smem {
    struct {
      __half sW[N_TILE * K_PAD];
      __half sX[M_TILE * K_PAD];
    } st;
    float sRed[WK > 1 ? WK * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  const int w_col = tid & 7;
  const int w_r0  = tid >> 3;
  const int x_col = tid & 15;
  const int x_r0  = tid >> 4;

  const uint8_t* w_ptrs[W_ITERS];
  bool w_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = w_r0 + it * W_ROWS_STEP;
    int nr = n_base + dr;
    w_ok[it] = (dr < N_TILE && nr < N);
    w_ptrs[it] = W_u8 + (size_t)(w_ok[it] ? nr : 0) * K + w_col * 16;
  }
  const __half* x_ptrs[X_ITERS];
  bool x_ok[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = x_r0 + it * X_ROWS_STEP;
    int mr = m_base + dr;
    x_ok[it] = (dr < M_TILE && mr < M);
    x_ptrs[it] = X + (size_t)(x_ok[it] ? mr : 0) * K + x_col * 8;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  constexpr int WK_K = K_TILE / WK;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;
  const int num_kt = K / K_TILE;

  uint4 rW[W_ITERS];
  uint4 rX[X_ITERS];

  auto store_w_smem = [&](int it, uint4 qw) {
    int dr = w_r0 + it * W_ROWS_STEP;
    if (dr < N_TILE) {
      __half2 h[8];
      unpack_u8x4(qw.x, h[0], h[1]);
      unpack_u8x4(qw.y, h[2], h[3]);
      unpack_u8x4(qw.z, h[4], h[5]);
      unpack_u8x4(qw.w, h[6], h[7]);
      __half* dst = smem.st.sW + dr * K_PAD + w_col * 16;
      *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(&h[0]);
      *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&h[4]);
    }
  };

#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    uint4 qw = w_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_ptrs[it]))
                        : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    store_w_smem(it, qw);
  }
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = x_r0 + it * X_ROWS_STEP;
    if (dr < M_TILE) {
      *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col * 8) =
          x_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[it])) : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  for (int kt = 0; kt < num_kt; ++kt) {
    if (kt + 1 < num_kt) {
      const int k_off = (kt + 1) * K_TILE;
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it)
        rW[it] = w_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_ptrs[it] + k_off))
                          : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it)
        rX[it] = x_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[it] + k_off))
                          : make_uint4(0, 0, 0, 0);
    }
    const __half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(
            smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        W8_HMMA_RC(c[mb], A[0], A[1], B[0], B[1]);
        W8_HMMA_RC(c[mb], A[2], A[3], B[2], B[3]);
      }
    }
    if (kt + 1 < num_kt) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) store_w_smem(it, rW[it]);
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        int dr = x_r0 + it * X_ROWS_STEP;
        if (dr < M_TILE) *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col * 8) = rX[it];
      }
      __syncthreads();
    }
  }

  auto finish = [&](int row, int col, float acc) {
    float v = acc * __half2float(scales[col]);
    if (bias) v += __half2float(bias[col]);
    Y[(size_t)row * N + col] = __float2half_rn(v);
  };

  if constexpr (WK == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = m_base + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int col = n_base + wn * 32 + qp * 8 +
                        ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < M && col < N) finish(row, col, c[mb][i]);
      }
    }
    return;
  }

  __syncthreads();
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int lcol = wn * 32 + qp * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem.sRed[(wk * M_TILE + lrow) * N_TILE + lcol] = c[mb][i];
    }
  }
  __syncthreads();

  constexpr int TOTAL = M_TILE * N_TILE;
  for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
    const int lrow = idx / N_TILE;
    const int lcol = idx - lrow * N_TILE;
    const int row = m_base + lrow;
    const int col = n_base + lcol;
    if (row < M && col < N) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < WK; ++k) acc += smem.sRed[k * TOTAL + idx];
      finish(row, col, acc);
    }
  }
}

template <int MB, int WN, int WK>
void launch_hmma_k128(const __half* x, const uint8_t* w, const __half* sc, const __half* b,
                      __half* y, int M, int N, int K, cudaStream_t stream) {
  dim3 grid((N + WN * 32 - 1) / (WN * 32), (M + MB * 8 - 1) / (MB * 8));
  dim3 block(WN * WK * 32);
  w8a16_hmma_k128_kernel<MB, WN, WK><<<grid, block, 0, stream>>>(x, w, sc, b, y, M, N, K);
}

// 7. Fused sigmoid(up) * x_norm -> mean(dim=hc) for M = 9..64 HC up
// ============================================================================
__global__ void __launch_bounds__(256, 4)
hc_sigmoid_mul_mean_kernel(const __half* __restrict__ up,
                           const __half* __restrict__ x_norm,
                           __half* __restrict__ out,
                           int M, int H, int hc) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)M * H;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / H);
  const int h = static_cast<int>(idx - (int64_t)m * H);
  const int64_t base = (int64_t)m * hc * H + h;
  float sum = 0.0f;
  for (int b = 0; b < hc; ++b) {
    const int64_t off = base + (int64_t)b * H;
    const float u = __half2float(__ldg(up + off));
    const float x = __half2float(__ldg(x_norm + off));
    sum += (1.0f / (1.0f + __expf(-u))) * x;
  }
  out[idx] = __float2half_rn(sum / static_cast<float>(hc));
}

// ============================================================================
// 8. Fast W8A16 -> FP16 Dequantizer (820 GB/s, for M > 64 prefill + cuBLAS)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
dequant_u8_to_f16_kernel(const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         __half* __restrict__ w_f16,
                         int N, int K) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int k_u4 = K >> 4;
  const int64_t total = (int64_t)N * k_u4;
  if (idx >= total) return;
  const int n = static_cast<int>(idx / k_u4);
  const __half2 sc = __half2half2(scales[n]);
  const uint4 qw = __ldcs(reinterpret_cast<const uint4*>(w_u8) + idx);
  __half2 v[8];
  unpack_u8x4(qw.x, v[0], v[1]);
  unpack_u8x4(qw.y, v[2], v[3]);
  unpack_u8x4(qw.z, v[4], v[5]);
  unpack_u8x4(qw.w, v[6], v[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __hmul2(v[i], sc);
  uint4* dst = reinterpret_cast<uint4*>(w_f16) + idx * 2;
  dst[0] = *reinterpret_cast<const uint4*>(&v[0]);
  dst[1] = *reinterpret_cast<const uint4*>(&v[4]);
}

// ============================================================================
// Host Launchers
// ============================================================================
torch::Tensor w8a16_gemv(torch::Tensor x,
                         torch::Tensor w_u8,
                         torch::Tensor scales,
                         c10::optional<torch::Tensor> bias_opt) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = x.size(0), K = x.size(1), N = w_u8.size(0);
  auto out = torch::empty({M, N}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr());
  const uint8_t* w_ptr = w_u8.data_ptr<uint8_t>();
  const __half* s_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
  const __half* b_ptr = bias_opt.has_value()
                            ? reinterpret_cast<const __half*>(bias_opt->data_ptr())
                            : nullptr;
  __half* o_ptr = reinterpret_cast<__half*>(out.data_ptr());

  if (K < 512) {
    int blocks = (N + 15) / 16;
    if (M == 1) w8a16_gemv_smallk_kernel<1><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 2) w8a16_gemv_smallk_kernel<2><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else w8a16_gemv_smallk_kernel<4><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
  } else if (N < 512 && K >= 2048) {
    if (M == 1) w8a16_gemv_splitk_kernel<1><<<N, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 2) w8a16_gemv_splitk_kernel<2><<<N, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else w8a16_gemv_splitk_kernel<4><<<N, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
  } else {
    int blocks = (N + 3) / 4;
    if (M == 1) w8a16_gemv_kernel<1><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 2) w8a16_gemv_kernel<2><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 3) w8a16_gemv_kernel<3><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 4) w8a16_gemv_kernel<4><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 5) w8a16_gemv_kernel<5><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 6) w8a16_gemv_kernel<6><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else if (M == 7) w8a16_gemv_kernel<7><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
    else w8a16_gemv_kernel<8><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K);
  }
  return out;
}

template <int MB, int WN, int WK, int KT, int SK, int EPI>
void launch_hmma(const __half* x, const uint8_t* w, const __half* sc, const __half* b,
                 __half* y, float* partials, int* counters,
                 int M, int N, int K, float extra_scale, cudaStream_t stream) {
  dim3 grid((N + WN * 32 - 1) / (WN * 32), (M + MB * 8 - 1) / (MB * 8), SK);
  dim3 block(WN * WK * 32);
  w8a16_hmma_kernel<MB, WN, WK, KT, SK, EPI><<<grid, block, 0, stream>>>(
      x, w, sc, b, y, partials, counters, M, N, K, extra_scale);
}

torch::Tensor w8a16_hmma(torch::Tensor x,
                         torch::Tensor w_u8,
                         torch::Tensor scales,
                         c10::optional<torch::Tensor> bias_opt,
                         torch::Tensor partials,
                         torch::Tensor counters,
                         int epilogue,
                         float extra_scale) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = x.size(0), K = x.size(1), N = w_u8.size(0);
  auto out = torch::empty({M, N}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr());
  const uint8_t* w_ptr = w_u8.data_ptr<uint8_t>();
  const __half* s_ptr = reinterpret_cast<const __half*>(scales.data_ptr());
  const __half* b_ptr = bias_opt.has_value()
                            ? reinterpret_cast<const __half*>(bias_opt->data_ptr())
                            : nullptr;
  __half* o_ptr = reinterpret_cast<__half*>(out.data_ptr());
  float* p_ptr = partials.data_ptr<float>();
  int* c_ptr = counters.data_ptr<int>();

  const bool k64 = (K % 64 == 0);

  if (epilogue == 1) {
    // HC down: N=320, K=10240 or 12800 (always K % 64 == 0)
    if (M <= 16) launch_hmma<2, 1, 4, 64, 16, 1>(x_ptr, w_ptr, s_ptr, nullptr, o_ptr, p_ptr, c_ptr, M, N, K, extra_scale, stream);
    else if (M <= 32) launch_hmma<2, 1, 4, 64, 16, 1>(x_ptr, w_ptr, s_ptr, nullptr, o_ptr, p_ptr, c_ptr, M, N, K, extra_scale, stream);
    else launch_hmma<4, 1, 4, 64, 8, 1>(x_ptr, w_ptr, s_ptr, nullptr, o_ptr, p_ptr, c_ptr, M, N, K, extra_scale, stream);
    return out;
  }

  // General linear (epilogue == 0)
  if (!k64) {
    // K % 32 == 0 (e.g. shared_expert down K=160)
    if (M <= 16) launch_hmma<2, 1, 2, 32, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 32) launch_hmma<4, 1, 2, 32, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<4, 1, 2, 32, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  } else if (K <= 512) {
    // Short K (e.g. HC up K=320, shared_expert down TP2 K=320): no split-K needed
    if (M <= 16) launch_hmma<2, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<4, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  } else if (N <= 640) {
    // Small N, medium/large K (e.g. shared_expert gate_up [320/640, 2560])
    if (M <= 32) launch_hmma<2, 1, 4, 64, 8, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<4, 1, 4, 64, 4, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  } else if (N <= 2560) {
    // Medium N (e.g. GDN/QSA out_proj [2560, 1536/3072])
    if (M <= 16) launch_hmma<2, 1, 4, 64, 4, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 32) launch_hmma<2, 2, 2, 64, 4, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<4, 2, 2, 64, 2, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  } else if (N >= 16384) {
    // Very large N (e.g. vocab/lm_head [62080, 2048]): 970+ N-tiles already saturate
    // all 80 V100 SMs; use wide-K (K_TILE=128, uint4 16B loads) for M<=48 when K%128==0.
    if (K % 128 == 0 && M <= 48) {
      if (M <= 8) launch_hmma_k128<1, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K, stream);
      else if (M <= 16) launch_hmma_k128<2, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K, stream);
      else if (M <= 32) launch_hmma_k128<4, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K, stream);
      else launch_hmma_k128<6, 2, 2>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K, stream);
    } else if (M <= 8) launch_hmma<1, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 16) launch_hmma<2, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 32) launch_hmma<4, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 48) launch_hmma<6, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<8, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  } else {
    // Large N (e.g. GDN qkvz [4096/8192, 2560], QSA qkv [3584/7168, 2560])
    if (M <= 16) launch_hmma<2, 2, 2, 64, 4, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else if (M <= 32) launch_hmma<4, 2, 2, 64, 2, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
    else launch_hmma<4, 2, 2, 64, 1, 0>(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, c_ptr, M, N, K, 1.0f, stream);
  }
  return out;
}

torch::Tensor w8a16_hc_mix_small(torch::Tensor x_norm,
                                 torch::Tensor w_down_u8,
                                 torch::Tensor s_down,
                                 torch::Tensor w_up_u8,
                                 torch::Tensor s_up,
                                 int hc_count,
                                 int hidden_size) {
  c10::cuda::CUDAGuard guard(x_norm.device());
  const int M = x_norm.size(0);
  const int K = x_norm.size(1);
  const int R = w_down_u8.size(0);
  auto down = torch::empty({M, R}, x_norm.options());
  auto out = torch::empty({M, hidden_size}, x_norm.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const __half* x_ptr = reinterpret_cast<const __half*>(x_norm.data_ptr());
  const uint8_t* wd_ptr = w_down_u8.data_ptr<uint8_t>();
  const __half* sd_ptr = reinterpret_cast<const __half*>(s_down.data_ptr());
  const uint8_t* wu_ptr = w_up_u8.data_ptr<uint8_t>();
  const __half* su_ptr = reinterpret_cast<const __half*>(s_up.data_ptr());
  __half* d_ptr = reinterpret_cast<__half*>(down.data_ptr());
  __half* o_ptr = reinterpret_cast<__half*>(out.data_ptr());
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  const int up_blocks = (hidden_size + 15) / 16;
  const size_t smem_bytes = static_cast<size_t>(M) * R * sizeof(__half);

  if (M == 1) {
    w8a16_hc_down_silu_kernel<1><<<R, 128, 0, stream>>>(x_ptr, wd_ptr, sd_ptr, d_ptr, M, R, K, inv_hc);
    w8a16_hc_up_reduce_kernel<1><<<up_blocks, 128, smem_bytes, stream>>>(d_ptr, x_ptr, wu_ptr, su_ptr, o_ptr, M, hidden_size, R, hc_count);
  } else if (M <= 4) {
    w8a16_hc_down_silu_kernel<4><<<R, 128, 0, stream>>>(x_ptr, wd_ptr, sd_ptr, d_ptr, M, R, K, inv_hc);
    w8a16_hc_up_reduce_kernel<4><<<up_blocks, 128, smem_bytes, stream>>>(d_ptr, x_ptr, wu_ptr, su_ptr, o_ptr, M, hidden_size, R, hc_count);
  } else {
    w8a16_hc_down_silu_kernel<8><<<R, 128, 0, stream>>>(x_ptr, wd_ptr, sd_ptr, d_ptr, M, R, K, inv_hc);
    w8a16_hc_up_reduce_kernel<8><<<up_blocks, 128, smem_bytes, stream>>>(d_ptr, x_ptr, wu_ptr, su_ptr, o_ptr, M, hidden_size, R, hc_count);
  }
  return out;
}

torch::Tensor hc_sigmoid_mul_mean(torch::Tensor up,
                                  torch::Tensor x_norm,
                                  int hc_count,
                                  int hidden_size) {
  c10::cuda::CUDAGuard guard(up.device());
  const int M = up.size(0);
  auto out = torch::empty({M, hidden_size}, up.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t total = static_cast<int64_t>(M) * hidden_size;
  hc_sigmoid_mul_mean_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(up.data_ptr()),
      reinterpret_cast<const __half*>(x_norm.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      M, hidden_size, hc_count);
  return out;
}

torch::Tensor dequant_u8(torch::Tensor w_u8, torch::Tensor scales) {
  c10::cuda::CUDAGuard guard(w_u8.device());
  const int N = w_u8.size(0), K = w_u8.size(1);
  auto out = torch::empty({N, K}, scales.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t total = static_cast<int64_t>(N) * (K >> 4);
  dequant_u8_to_f16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      w_u8.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      N, K);
  return out;
}

}  // namespace sglang::sm70_w8a16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w8a16_gemv", &sglang::sm70_w8a16::w8a16_gemv);
  m.def("w8a16_hmma", &sglang::sm70_w8a16::w8a16_hmma);
  m.def("w8a16_hc_mix_small", &sglang::sm70_w8a16::w8a16_hc_mix_small);
  m.def("hc_sigmoid_mul_mean", &sglang::sm70_w8a16::hc_sigmoid_mul_mean);
  m.def("dequant_u8", &sglang::sm70_w8a16::dequant_u8);
}
