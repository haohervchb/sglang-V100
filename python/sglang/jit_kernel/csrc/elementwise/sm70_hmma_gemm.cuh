#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sglang::sm70_hmma_gemm {

#define SM70_MMA_8N8K4(C, A0, A1, B0, B1)                                   \
  asm volatile(                                                             \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                    \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                     \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                        \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),         \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                  \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Epilogue modes for general GEMM:
//   0 = plain FP16 store
//   1 = HC down: silu(acc * 0.25f)
template <int EPILOGUE>
__device__ __forceinline__ half apply_epilogue(float acc) {
  if constexpr (EPILOGUE == 1) {
    float v = acc * 0.25f;
    return __float2half_rn(v / (1.0f + __expf(-v)));
  } else {
    return __float2half_rn(acc);
  }
}

// Software-pipelined Volta SM70 hmma.884 tall-skinny FP16 GEMM:
//   Y[M, N] = epilogue(X[M, K] @ W[N, K]^T)
// Works directly on raw row-major FP16 weights (zero repacking).
// Uses single-launch deterministic last-block split-K with self-resetting
// tile counters (100% CUDA-graph safe, zero memset, bitwise deterministic).
template <int MB, int WARPS_N, int WARPS_K, int K_TILE, int SPLIT_K_CTA,
          int EPILOGUE = 0>
__global__ void __launch_bounds__(WARPS_N * WARPS_K * 32)
gemm_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    float* __restrict__ partials,
    int* __restrict__ counters,
    int M, int N, int K) {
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
      half sW[N_TILE * K_PAD];
      half sX[M_TILE * K_PAD];
    } st;
    float sRed[WARPS_K > 1 ? WARPS_K * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  const int num_k_tiles = K / K_TILE;
  const int kt_start = (num_k_tiles * sk_cta) / SPLIT_K_CTA;
  const int kt_end   = (num_k_tiles * (sk_cta + 1)) / SPLIT_K_CTA;

  const int load_col_vec = tid & (VECS_PER_ROW - 1);
  const int load_row_0   = tid / VECS_PER_ROW;

  const half* w_row_ptrs[W_ITERS];
  bool w_row_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int nr = n_base + dr;
    w_row_ok[it] = (dr < N_TILE && nr < N);
    w_row_ptrs[it] = W + (size_t)(w_row_ok[it] ? nr : 0) * K + load_col_vec * 8;
  }
  const half* x_row_ptrs[X_ITERS];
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
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.f;

  constexpr int WK_K = K_TILE / WARPS_K;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;

  uint4 rW[W_ITERS], rX[X_ITERS];

  if (kt_start < kt_end) {
    const int k_off = kt_start * K_TILE;
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < N_TILE) {
        *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
            w_row_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_row_ptrs[it] + k_off))
                         : make_uint4(0, 0, 0, 0);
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
        rW[it] = w_row_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_row_ptrs[it] + k_off))
                              : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        rX[it] = x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                              : make_uint4(0, 0, 0, 0);
      }
    }

    const half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        SM70_MMA_8N8K4(c[mb], A[0], A[1], B[0], B[1]);
        SM70_MMA_8N8K4(c[mb], A[2], A[3], B[2], B[3]);
      }
    }

    if (kt + 1 < kt_end) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < N_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) = rW[it];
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

  if constexpr (WARPS_K == 1 && SPLIT_K_CTA == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = m_base + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int col = n_base + wn * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < M && col < N) Y[(size_t)row * N + col] = apply_epilogue<EPILOGUE>(c[mb][i]);
      }
    }
    return;
  }

  if constexpr (WARPS_K == 1 && SPLIT_K_CTA > 1) {
    const int tile_id = m_block * gridDim.x + n_block;
    float* my_part = partials + ((size_t)tile_id * SPLIT_K_CTA + sk_cta) * (M_TILE * N_TILE);
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int lcol = wn * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        my_part[lrow * N_TILE + lcol] = c[mb][i];
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int old = atomicAdd(counters + tile_id, 1);
      is_last = (old == SPLIT_K_CTA - 1);
      if (is_last) atomicExch(counters + tile_id, 0);
    }
    __syncthreads();
    if (is_last) {
      const float* base_part = partials + (size_t)tile_id * SPLIT_K_CTA * (M_TILE * N_TILE);
      for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SPLIT_K_CTA; ++s) acc += __ldcg(&base_part[s * (M_TILE * N_TILE) + e]);
        const int row = m_base + (e / N_TILE);
        const int col = n_base + (e % N_TILE);
        if (row < M && col < N) Y[(size_t)row * N + col] = apply_epilogue<EPILOGUE>(acc);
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
      const int lcol = wn * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem.sRed[wk * (M_TILE * N_TILE) + lrow * N_TILE + lcol] = c[mb][i];
    }
  }
  __syncthreads();

  if constexpr (SPLIT_K_CTA == 1) {
    for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) acc += smem.sRed[w * (M_TILE * N_TILE) + e];
      const int row = m_base + (e / N_TILE);
      const int col = n_base + (e % N_TILE);
      if (row < M && col < N) Y[(size_t)row * N + col] = apply_epilogue<EPILOGUE>(acc);
    }
  } else {
    const int tile_id = m_block * gridDim.x + n_block;
    float* my_part = partials + ((size_t)tile_id * SPLIT_K_CTA + sk_cta) * (M_TILE * N_TILE);
    for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) acc += smem.sRed[w * (M_TILE * N_TILE) + e];
      my_part[e] = acc;
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int old = atomicAdd(counters + tile_id, 1);
      is_last = (old == SPLIT_K_CTA - 1);
      if (is_last) atomicExch(counters + tile_id, 0);
    }
    __syncthreads();
    if (is_last) {
      const float* base_part = partials + (size_t)tile_id * SPLIT_K_CTA * (M_TILE * N_TILE);
      for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SPLIT_K_CTA; ++s) acc += __ldcg(&base_part[s * (M_TILE * N_TILE) + e]);
        const int row = m_base + (e / N_TILE);
        const int col = n_base + (e % N_TILE);
        if (row < M && col < N) Y[(size_t)row * N + col] = apply_epilogue<EPILOGUE>(acc);
      }
    }
  }
}

// Fused HC_up + sigmoid * x_norm + branch mean for HC=4, H=2560, K=320:
//   Y[m, c] = 0.25 * sum_{b=0..3} sigmoid((down_act @ W_up^T)[m, b*2560 + c]) * x_norm[m, b*2560 + c]
// Grid = (2560/32 = 80, ceil(M / M_TILE), 1), Block = 128 (4 warps: warp b owns branch b!).
// Eliminates writing [M, 10240] to HBM and eliminates triton_poi_fused_mean_mul_sigmoid_view_1!
template <int MB>
__global__ void __launch_bounds__(128)
hc_up_reduce_kernel(
    const half* __restrict__ down_act,   // [M, 320]
    const half* __restrict__ x_norm,     // [M, 10240] (= [M, 4, 2560])
    const half* __restrict__ W_up,       // [10240, 320] (= [4, 2560, 320])
    half* __restrict__ Y,                // [M, 2560]
    int M, int H, int K) {
  constexpr int M_TILE = MB * 8;
  constexpr int K_TILE = 64;
  constexpr int K_PAD  = K_TILE + 8;
  constexpr int NTHREADS = 128;

  const int c_block = blockIdx.x;
  const int m_block = blockIdx.y;
  const int tid     = threadIdx.x;
  const int warp    = tid >> 5;   // branch b in 0..3
  const int lane    = tid & 31;
  const int qp      = (lane >> 2) & 3;
  const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int m_base = m_block * M_TILE;
  const int c_base = c_block * 32;

  union Smem {
    struct {
      half sW[4 * 32 * K_PAD];    // 4 branches x 32 cols x 72 = 18,432 B
      half sX[M_TILE * K_PAD];    // 16..32 x 72 = 2,304..4,608 B
    } st;
    float sRed[4 * M_TILE * 32];  // 4 x 16..32 x 32 x 4 = 8..16 KB
  };
  __shared__ Smem smem;

  // Coalesced loader: within each warp b (32 threads), 8 threads per row -> 4 rows/step, 8 iters for 32 cols!
  const int w_col_vec = lane & 7;      // 0..7 -> 8 halfs = 16B (128B/row)
  const int w_row_0   = lane >> 3;     // 0..3
  const int x_col_vec = tid & 7;
  const int x_row_0   = tid >> 3;      // 0..15 (16 rows/step)
  constexpr int X_ITERS = (M_TILE + 15) / 16;

  const half* w_base_ptr = W_up + ((size_t)warp * H + c_base) * K + w_col_vec * 8;
  const half* x_row_ptrs[X_ITERS];
  bool x_row_ok[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = x_row_0 + it * 16;
    int mr = m_base + dr;
    x_row_ok[it] = (dr < M_TILE && mr < M);
    x_row_ptrs[it] = down_act + (size_t)(x_row_ok[it] ? mr : 0) * K + x_col_vec * 8;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.f;

  const int num_k_tiles = K / K_TILE; // 5 for K=320
  uint4 rW[8], rX[X_ITERS];

  // Prologue load kt=0
  {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int dr = w_row_0 + it * 4;
      *reinterpret_cast<uint4*>(smem.st.sW + (warp * 32 + dr) * K_PAD + w_col_vec * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_base_ptr + (size_t)dr * K));
    }
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      int dr = x_row_0 + it * 16;
      if (dr < M_TILE) {
        *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col_vec * 8) =
            x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it]))
                         : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
  }

  const half* sW_row = smem.st.sW + (warp * 32 + qp * 8 + r) * K_PAD;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    if (kt + 1 < num_k_tiles) {
      const int k_off = (kt + 1) * K_TILE;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int dr = w_row_0 + it * 4;
        rW[it] = __ldcs(reinterpret_cast<const uint4*>(w_base_ptr + (size_t)dr * K + k_off));
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        rX[it] = x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                              : make_uint4(0, 0, 0, 0);
      }
    }

#pragma unroll
    for (int kk = 0; kk < K_TILE; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(smem.st.sX + (mb * 8 + r) * K_PAD + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        SM70_MMA_8N8K4(c[mb], A[0], A[1], B[0], B[1]);
        SM70_MMA_8N8K4(c[mb], A[2], A[3], B[2], B[3]);
      }
    }

    if (kt + 1 < num_k_tiles) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int dr = w_row_0 + it * 4;
        *reinterpret_cast<uint4*>(smem.st.sW + (warp * 32 + dr) * K_PAD + w_col_vec * 8) = rW[it];
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        int dr = x_row_0 + it * 16;
        if (dr < M_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col_vec * 8) = rX[it];
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: multiply sigmoid(c) * x_norm[row, warp*H + col] and reduce across 4 branches in SMEM!
  __syncthreads();
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int lcol = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const int row = m_base + lrow;
      const int col = c_base + lcol;
      float val = 0.f;
      if (row < M && col < H) {
        float sig = 1.0f / (1.0f + __expf(-c[mb][i]));
        float xn  = __half2float(x_norm[(size_t)row * (4 * H) + (size_t)warp * H + col]);
        val = sig * xn;
      }
      smem.sRed[warp * (M_TILE * 32) + lrow * 32 + lcol] = val;
    }
  }
  __syncthreads();

  for (int e = tid; e < M_TILE * 32; e += NTHREADS) {
    float acc = smem.sRed[0 * (M_TILE * 32) + e] +
                smem.sRed[1 * (M_TILE * 32) + e] +
                smem.sRed[2 * (M_TILE * 32) + e] +
                smem.sRed[3 * (M_TILE * 32) + e];
    const int row = m_base + (e >> 5);
    const int col = c_base + (e & 31);
    if (row < M && col < H) {
      Y[(size_t)row * H + col] = __float2half_rn(acc * 0.25f);
    }
  }
}

// TVM-FFI entry points
template <int MB, int WN, int WK, int KT, int SK, int EPI>
void run_gemm(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y,
              tvm::ffi::TensorView partials, tvm::ffi::TensorView counters) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{}, K = SymbolicSize{}, N = SymbolicSize{};
  TensorMatcher({M, K}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({N, K}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, N}).with_dtype<half>().with_device(dev).verify(y);
  const int m = static_cast<int>(M.unwrap());
  const int k = static_cast<int>(K.unwrap());
  const int n = static_cast<int>(N.unwrap());
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WN * 32;
  dim3 grid((n + N_TILE - 1) / N_TILE, (m + M_TILE - 1) / M_TILE, SK);
  dim3 block(WN * WK * 32);
  LaunchKernel(grid, block, dev.unwrap())(
      gemm_kernel<MB, WN, WK, KT, SK, EPI>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(y.data_ptr()),
      static_cast<float*>(partials.data_ptr()),
      static_cast<int*>(counters.data_ptr()),
      m, n, k);
}

template <int MB>
void run_hc_up_reduce(tvm::ffi::TensorView down_act, tvm::ffi::TensorView x_norm,
                      tvm::ffi::TensorView w_up, tvm::ffi::TensorView y) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{}, K = SymbolicSize{}, H = SymbolicSize{};
  TensorMatcher({M, K}).with_dtype<half>().with_device(dev).verify(down_act);
  TensorMatcher({M, H}).with_dtype<half>().with_device(dev).verify(y);
  const int m = static_cast<int>(M.unwrap());
  const int k = static_cast<int>(K.unwrap());
  const int h = static_cast<int>(H.unwrap());
  constexpr int M_TILE = MB * 8;
  dim3 grid(h / 32, (m + M_TILE - 1) / M_TILE, 1);
  dim3 block(128);
  LaunchKernel(grid, block, dev.unwrap())(
      hc_up_reduce_kernel<MB>,
      static_cast<const half*>(down_act.data_ptr()),
      static_cast<const half*>(x_norm.data_ptr()),
      static_cast<const half*>(w_up.data_ptr()),
      static_cast<half*>(y.data_ptr()),
      m, h, k);
}


// Direct-split GDN QKVZBA store helper:
//   N = N_QKV + N_Z + 2 * N_BA = [QKV(N_QKV), Z(N_Z), B(N_BA), A(N_BA)]
template <int N_QKV, int N_Z, int N_BA>
__device__ __forceinline__ void store_gdn_qkvzba(
    int row, int col, half val,
    half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b, half* __restrict__ a) {
  constexpr int N_QKVZ = N_QKV + N_Z;
  if (col < N_QKV) {
    qkv[(size_t)row * N_QKV + col] = val;
  } else if (col < N_QKVZ) {
    z[(size_t)row * N_Z + (col - N_QKV)] = val;
  } else if (col < N_QKVZ + N_BA) {
    b[(size_t)row * N_BA + (col - N_QKVZ)] = val;
  } else {
    a[(size_t)row * N_BA + (col - (N_QKVZ + N_BA))] = val;
  }
}

template <int MB, int WARPS_N, int WARPS_K, int K_TILE, int SPLIT_K_CTA,
          int K_DIM = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
__global__ void __launch_bounds__(WARPS_N * WARPS_K * 32)
gdn_qkvzba_gemm_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ qkv,
    half* __restrict__ z,
    half* __restrict__ b,
    half* __restrict__ a,
    float* __restrict__ partials,
    int* __restrict__ counters,
    int M) {
  constexpr int N = N_QKV + N_Z + 2 * N_BA;
  constexpr int K = K_DIM;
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
      half sW[N_TILE * K_PAD];
      half sX[M_TILE * K_PAD];
    } st;
    float sRed[WARPS_K > 1 ? WARPS_K * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  constexpr int num_k_tiles = K / K_TILE;
  const int kt_start = (num_k_tiles * sk_cta) / SPLIT_K_CTA;
  const int kt_end   = (num_k_tiles * (sk_cta + 1)) / SPLIT_K_CTA;

  const int load_col_vec = tid & (VECS_PER_ROW - 1);
  const int load_row_0   = tid / VECS_PER_ROW;

  const half* w_row_ptrs[W_ITERS];
  bool w_row_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int nr = n_base + dr;
    w_row_ok[it] = (dr < N_TILE && nr < N);
    w_row_ptrs[it] = W + (size_t)(w_row_ok[it] ? nr : 0) * K + load_col_vec * 8;
  }
  const half* x_row_ptrs[X_ITERS];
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
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.f;

  constexpr int WK_K = K_TILE / WARPS_K;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;
  uint4 rW[W_ITERS], rX[X_ITERS];

  if (kt_start < kt_end) {
    const int k_off = kt_start * K_TILE;
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < N_TILE) {
        *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
            w_row_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_row_ptrs[it] + k_off))
                         : make_uint4(0, 0, 0, 0);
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
        rW[it] = w_row_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_row_ptrs[it] + k_off))
                              : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        rX[it] = x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                              : make_uint4(0, 0, 0, 0);
      }
    }

    const half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        SM70_MMA_8N8K4(c[mb], A[0], A[1], B[0], B[1]);
        SM70_MMA_8N8K4(c[mb], A[2], A[3], B[2], B[3]);
      }
    }

    if (kt + 1 < kt_end) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < N_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) = rW[it];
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

  __syncthreads();
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int lcol = wn * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem.sRed[wk * (M_TILE * N_TILE) + lrow * N_TILE + lcol] = c[mb][i];
    }
  }
  __syncthreads();

  if constexpr (SPLIT_K_CTA == 1) {
    for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) acc += smem.sRed[w * (M_TILE * N_TILE) + e];
      const int row = m_base + (e / N_TILE);
      const int col = n_base + (e % N_TILE);
      if (row < M && col < N) {
        store_gdn_qkvzba<N_QKV, N_Z, N_BA>(row, col, __float2half_rn(acc), qkv, z, b, a);
      }
    }
  } else {
    const int tile_id = m_block * gridDim.x + n_block;
    float* my_part = partials + ((size_t)tile_id * SPLIT_K_CTA + sk_cta) * (M_TILE * N_TILE);
    for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) acc += smem.sRed[w * (M_TILE * N_TILE) + e];
      my_part[e] = acc;
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      int old = atomicAdd(counters + tile_id, 1);
      is_last = (old == SPLIT_K_CTA - 1);
      if (is_last) atomicExch(counters + tile_id, 0);
    }
    __syncthreads();
    if (is_last) {
      const float* base_part = partials + (size_t)tile_id * SPLIT_K_CTA * (M_TILE * N_TILE);
      for (int e = tid; e < M_TILE * N_TILE; e += NTHREADS) {
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SPLIT_K_CTA; ++s) acc += __ldcg(&base_part[s * (M_TILE * N_TILE) + e]);
        const int row = m_base + (e / N_TILE);
        const int col = n_base + (e % N_TILE);
        if (row < M && col < N) {
          store_gdn_qkvzba<N_QKV, N_Z, N_BA>(row, col, __float2half_rn(acc), qkv, z, b, a);
        }
      }
    }
  }
}

// Single-launch vectorized split of [M, N_QKV+N_Z+2*N_BA] -> qkv, z, b, a for M > 64 (prefill).
template <int N_QKV, int N_Z, int N_BA>
__global__ void split_gdn_qkvzba_kernel(
    const half* __restrict__ merged,
    half* __restrict__ qkv,
    half* __restrict__ z,
    half* __restrict__ b,
    half* __restrict__ a,
    int M) {
  constexpr int N_QKVZ = N_QKV + N_Z;
  constexpr int N_TOT = N_QKVZ + 2 * N_BA;
  constexpr int VECS_TOT = N_QKVZ / 8;
  constexpr int VECS_QKV = N_QKV / 8;
  const int row = blockIdx.x;
  if (row >= M) return;
  const half* src = merged + (size_t)row * N_TOT;
  for (int v = threadIdx.x; v < VECS_TOT; v += blockDim.x) {
    int4 val = reinterpret_cast<const int4*>(src)[v];
    if (v < VECS_QKV) {
      reinterpret_cast<int4*>(qkv + (size_t)row * N_QKV)[v] = val;
    } else {
      reinterpret_cast<int4*>(z + (size_t)row * N_Z)[v - VECS_QKV] = val;
    }
  }
  if (threadIdx.x < 2 * N_BA) {
    half val = src[N_QKVZ + threadIdx.x];
    if (threadIdx.x < N_BA) {
      b[(size_t)row * N_BA + threadIdx.x] = val;
    } else {
      a[(size_t)row * N_BA + (threadIdx.x - N_BA)] = val;
    }
  }
}

template <int MB, int WN, int WK, int KT, int SK,
          int K_DIM = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
void run_gdn_qkvzba(
    tvm::ffi::TensorView x, tvm::ffi::TensorView w,
    tvm::ffi::TensorView qkv, tvm::ffi::TensorView z,
    tvm::ffi::TensorView b, tvm::ffi::TensorView a,
    tvm::ffi::TensorView partials, tvm::ffi::TensorView counters) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{};
  constexpr int N_TOT = N_QKV + N_Z + 2 * N_BA;
  TensorMatcher({M, K_DIM}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({M, N_QKV}).with_dtype<half>().with_device(dev).verify(qkv);
  TensorMatcher({N_TOT, K_DIM}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, N_Z}).with_dtype<half>().with_device(dev).verify(z);
  TensorMatcher({M, N_BA}).with_dtype<half>().with_device(dev).verify(b).verify(a);
  const int m = static_cast<int>(M.unwrap());
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WN * 32;
  dim3 grid((N_TOT + N_TILE - 1) / N_TILE, (m + M_TILE - 1) / M_TILE, SK);
  dim3 block(WN * WK * 32);
  LaunchKernel(grid, block, dev.unwrap())(
      gdn_qkvzba_gemm_kernel<MB, WN, WK, KT, SK, K_DIM, N_QKV, N_Z, N_BA>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(qkv.data_ptr()),
      static_cast<half*>(z.data_ptr()),
      static_cast<half*>(b.data_ptr()),
      static_cast<half*>(a.data_ptr()),
      static_cast<float*>(partials.data_ptr()),
      static_cast<int*>(counters.data_ptr()),
      m);
}

template <int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
void run_split_gdn_qkvzba(
    tvm::ffi::TensorView merged,
    tvm::ffi::TensorView qkv, tvm::ffi::TensorView z,
    tvm::ffi::TensorView b, tvm::ffi::TensorView a) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto M = SymbolicSize{};
  constexpr int N_TOT = N_QKV + N_Z + 2 * N_BA;
  TensorMatcher({M, N_TOT}).with_dtype<half>().with_device(dev).verify(merged);
  TensorMatcher({M, N_QKV}).with_dtype<half>().with_device(dev).verify(qkv);
  TensorMatcher({M, N_Z}).with_dtype<half>().with_device(dev).verify(z);
  TensorMatcher({M, N_BA}).with_dtype<half>().with_device(dev).verify(b).verify(a);
  const int m = static_cast<int>(M.unwrap());
  LaunchKernel(dim3(m), dim3(256), dev.unwrap())(
      split_gdn_qkvzba_kernel<N_QKV, N_Z, N_BA>,
      static_cast<const half*>(merged.data_ptr()),
      static_cast<half*>(qkv.data_ptr()),
      static_cast<half*>(z.data_ptr()),
      static_cast<half*>(b.data_ptr()),
      static_cast<half*>(a.data_ptr()),
      m);
}

}  // namespace sglang::sm70_hmma_gemm
