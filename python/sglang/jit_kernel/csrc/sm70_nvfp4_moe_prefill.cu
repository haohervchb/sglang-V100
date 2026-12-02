// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) PTX hmma.884 grouped NVFP4 MoE prefill GEMM.
//
// Consumes the existing Marlin-repacked NVFP4 weights (zero extra VRAM) for
// both TP4 (E=512, I=160) and EP4 (E=128, I=640) Qwen3.8 Flash-Next shapes:
//   - Direct mma.sync.aligned.m8n8k4.row.row on Marlin [K=16, N=64/128/256] tiles
//   - Register-only dequant_fp4x8 + 2x __shfl_xor_sync(16) feeds 8 HMMAs per dequant
//   - Double-buffered SMEM (0 register spill, 3 CTAs/SM for BM=64, 4+ for BM=32)
//   - Fused topk_weight scaling + FP32 atomicAdd output for down_proj (eliminates
//     the 210 MB intermediate_cache3 buffer and _moe_sum_reduce kernel).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm70_nvfp4_prefill {

#define SM70_HMMA_RR(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__device__ __forceinline__ void dequant_fp4x8(uint32_t packed,
                                              __half2* values) {
  const uint32_t even =
      ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd =
      ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  uint32_t result[4] = {
      __byte_perm(even, 0, 0x2404), __byte_perm(odd, 0, 0x2404),
      __byte_perm(even, 0, 0x3414), __byte_perm(odd, 0, 0x3414)};
#pragma unroll
  for (int p = 0; p < 4; ++p)
    values[p] = *reinterpret_cast<__half2*>(&result[p]);
}

__device__ __forceinline__ void load_scales8(const uint8_t* encoded,
                                             __half2* out) {
  const uint2 raw = *reinterpret_cast<const uint2*>(encoded);
  const uint32_t bits[4] = {
      __byte_perm(raw.x, 0, 0x4240) << 7,
      __byte_perm(raw.x, 0, 0x4341) << 7,
      __byte_perm(raw.y, 0, 0x4240) << 7,
      __byte_perm(raw.y, 0, 0x4341) << 7};
#pragma unroll
  for (int p = 0; p < 4; ++p)
    out[p] = *reinterpret_cast<const __half2*>(&bits[p]);
}

constexpr int kAStride = 40;  // 32 + 8 FP16 padding for bank-free LDS.64

template <int BM>
struct alignas(128) SmemTile {
  alignas(16) __half a[2][BM * kAStride];
  alignas(16) uint32_t bq[2][2 * 256];  // 2 K-groups x 2 N-tiles(64) x 128 u32
  alignas(16) uint8_t bs[2][2 * 128];   // 2 K-groups x 128 scales
  int row_ids[BM];
};

// CTA = BM x 128 (BM in {32, 64}), 4 warps (128 threads: 2 M-warps x 2 N-warps).
// SUBTILES = Marlin N-interleave factor: 4 if N%256==0, 2 if N%128==0, else 1.
template <int BM, int SUBTILES, bool DIV_A_BY_TOPK, bool MUL_WEIGHT,
          bool ATOMIC_OUT_F32>
__global__ void __launch_bounds__(128, BM == 64 ? 3 : 4)
nvfp4_hmma_grouped_kernel(
    const __half* __restrict__ A,
    const uint32_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ global_scales,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ C_out,
    int num_valid_tokens,
    int num_experts,
    int N,
    int K,
    int top_k) {
  constexpr int kMB = (BM == 64) ? 4 : 2;  // 8-row HMMA blocks per warp
  const int m_blk = blockIdx.y;
  const int n_blk = blockIdx.x;
  if (m_blk * BM >= num_tokens_post_padded[0]) return;
  const int expert = expert_ids[m_blk];
  if (expert < 0 || expert >= num_experts) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..1
  const int wn = warp & 1;    // 0..1
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);

  __shared__ SmemTile<BM> sm;
  if (tid < BM) {
    sm.row_ids[tid] = sorted_token_ids[m_blk * BM + tid];
  }
  __syncthreads();

  const int num_groups = K >> 4;
  const int n_col_base = n_blk * 128;
  const bool has_hi_tile = (n_col_base + 64) < N;
  const uint32_t* Bq_exp = B_q + static_cast<int64_t>(expert) * num_groups * (N * 2);
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(expert) * num_groups * N + n_col_base;
  const int bq_g_stride = N * 2;
  const int bs_g_stride = N;

  const int b_r = tid >> 3;
  const int b_qw = tid & 7;
  const int group_tile_off =
      (SUBTILES == 4) ? ((n_blk >> 1) * 512 + b_r * 32 + b_qw * 4 + (n_blk & 1) * 2) :
      (SUBTILES == 2) ? (n_blk * 256 + b_r * 16 + b_qw * 2) :
                        (n_blk * 256 + tid * 2);

  auto load_bq_g = [&](int g) -> uint2 {
    if (g >= num_groups) return make_uint2(0, 0);
    if constexpr (SUBTILES == 1) {
      if (!has_hi_tile && tid >= 64) return make_uint2(0, 0);
    }
    return __ldg(reinterpret_cast<const uint2*>(
        Bq_exp + static_cast<int64_t>(g) * bq_g_stride + group_tile_off));
  };
  auto store_bq_g = [&](uint32_t* dst256, uint2 v) {
    if constexpr (SUBTILES == 1) {
      reinterpret_cast<uint2*>(dst256)[tid] = v;
    } else {
      dst256[b_r * 8 + b_qw] = v.x;
      dst256[128 + b_r * 8 + b_qw] = v.y;
    }
  };
  auto load_bs_g = [&](int g) -> uint2 {
    if (g >= num_groups) return make_uint2(0, 0);
    if (!has_hi_tile && tid >= 8) return make_uint2(0, 0);
    return __ldg(
        reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * bs_g_stride) +
        tid);
  };

  const int a_r0 = tid >> 2;  // 0..31
  const int a_c = (tid & 3) * 8;
  const int slot0 = sm.row_ids[a_r0];
  const int ar0 = (slot0 < num_valid_tokens)
                      ? (DIV_A_BY_TOPK ? (slot0 / top_k) : slot0)
                      : -1;
  const __half* A_ptr0 = (ar0 >= 0) ? (A + static_cast<int64_t>(ar0) * K + a_c) : nullptr;
  const __half* A_ptr1 = nullptr;
  if constexpr (BM == 64) {
    const int slot1 = sm.row_ids[a_r0 + 32];
    const int ar1 = (slot1 < num_valid_tokens)
                        ? (DIV_A_BY_TOPK ? (slot1 / top_k) : slot1)
                        : -1;
    A_ptr1 = (ar1 >= 0) ? (A + static_cast<int64_t>(ar1) * K + a_c) : nullptr;
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nt][i] = 0.f;

  *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kAStride + a_c) =
      A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
  if constexpr (BM == 64) {
    *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + 32) * kAStride + a_c) =
        A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0, 0, 0, 0);
  }
  store_bq_g(sm.bq[0], load_bq_g(0));
  store_bq_g(sm.bq[0] + 256, load_bq_g(1));
  if (tid < 16) {
    reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs_g(0);
    reinterpret_cast<uint2*>(sm.bs[0] + 128)[tid] = load_bs_g(1);
  }
  __syncthreads();

  const int qword_lane = (hi16 ? 4 : 0) + qp;
  const int warp_m = wm * (BM >> 1);

  for (int g0 = 0; g0 < num_groups; g0 += 2) {
    const int st = (g0 >> 1) & 1;
    const int nxt_g = g0 + 2;
    const int nxt_st = st ^ 1;
    uint4 pa0 = make_uint4(0, 0, 0, 0);
    uint4 pa1 = make_uint4(0, 0, 0, 0);
    uint2 pb0 = make_uint2(0, 0), pb1 = make_uint2(0, 0);
    uint2 ps0 = make_uint2(0, 0), ps1 = make_uint2(0, 0);
    if (nxt_g < num_groups) {
      const int k_n = nxt_g * 16;
      pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_n))
                   : make_uint4(0, 0, 0, 0);
      if constexpr (BM == 64) {
        pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_n))
                     : make_uint4(0, 0, 0, 0);
      }
      pb0 = load_bq_g(nxt_g);
      pb1 = load_bq_g(nxt_g + 1);
      if (tid < 16) {
        ps0 = load_bs_g(nxt_g);
        ps1 = load_bs_g(nxt_g + 1);
      }
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kAStride;
    }

    if (wn == 0 || has_hi_tile) {
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        if (g0 + gi >= num_groups) break;
        __half2 sc[4];
        load_scales8(sm.bs[st] + gi * 128 + wn * 64 + qword_lane * 8, sc);
        const uint32_t* bq_g = sm.bq[st] + gi * 256 + wn * 128;
        const int k_base = gi * 16;
#pragma unroll
        for (int kk = 0; kk < 16; kk += 4) {
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + k_base + kk);
          }
          const uint32_t packed = bq_g[(kk + kB) * 8 + qword_lane];
          __half2 val[4];
          dequant_fp4x8(packed, val);
#pragma unroll
          for (int p = 0; p < 4; ++p) val[p] = __hmul2(sc[p], val[p]);
          const unsigned u0 = *reinterpret_cast<const unsigned*>(&val[0]);
          const unsigned u1 = *reinterpret_cast<const unsigned*>(&val[1]);
          const unsigned u2 = *reinterpret_cast<const unsigned*>(&val[2]);
          const unsigned u3 = *reinterpret_cast<const unsigned*>(&val[3]);
          const unsigned x0 = __shfl_xor_sync(0xffffffffu, hi16 ? u0 : u2, 16);
          const unsigned x1 = __shfl_xor_sync(0xffffffffu, hi16 ? u1 : u3, 16);
          const unsigned b0_0 = hi16 ? x0 : u0, b0_1 = hi16 ? x1 : u1;
          const unsigned b1_0 = hi16 ? u2 : x0, b1_1 = hi16 ? u3 : x1;
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            SM70_HMMA_RR(acc[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
          }
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            SM70_HMMA_RR(acc[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
          }
        }
      }
    }

    if (nxt_g < num_groups) {
      *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kAStride + a_c) = pa0;
      if constexpr (BM == 64) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + 32) * kAStride + a_c) = pa1;
      }
      store_bq_g(sm.bq[nxt_st], pb0);
      store_bq_g(sm.bq[nxt_st] + 256, pb1);
      if (tid < 16) {
        reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
        reinterpret_cast<uint2*>(sm.bs[nxt_st] + 128)[tid] = ps1;
      }
      __syncthreads();
    }
  }

  if (wn == 1 && !has_hi_tile) return;
  const float gs = global_scales[expert];
  const int col_n = n_col_base + wn * 64;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int s0 = sm.row_ids[warp_m + mb * 8 + lr0];
    const int s1 = sm.row_ids[warp_m + mb * 8 + lr1];
    const float w0 = (s0 < num_valid_tokens) ? (MUL_WEIGHT ? gs * topk_weights[s0] : gs) : 0.f;
    const float w1 = (s1 < num_valid_tokens) ? (MUL_WEIGHT ? gs * topk_weights[s1] : gs) : 0.f;
    if constexpr (ATOMIC_OUT_F32) {
      float* out_f = reinterpret_cast<float*>(C_out);
      if (s0 < num_valid_tokens) {
        float* r0 = out_f + static_cast<int64_t>(s0 / top_k) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          atomicAdd(r0 + c, acc[mb][nt][0] * w0);
          atomicAdd(r0 + c + 1, acc[mb][nt][1] * w0);
          atomicAdd(r0 + c + 4, acc[mb][nt][4] * w0);
          atomicAdd(r0 + c + 5, acc[mb][nt][5] * w0);
        }
      }
      if (s1 < num_valid_tokens) {
        float* r1 = out_f + static_cast<int64_t>(s1 / top_k) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          atomicAdd(r1 + c, acc[mb][nt][2] * w1);
          atomicAdd(r1 + c + 1, acc[mb][nt][3] * w1);
          atomicAdd(r1 + c + 4, acc[mb][nt][6] * w1);
          atomicAdd(r1 + c + 5, acc[mb][nt][7] * w1);
        }
      }
    } else {
      __half* out_h = reinterpret_cast<__half*>(C_out);
      if (s0 < num_valid_tokens) {
        __half* r0 = out_h + static_cast<int64_t>(s0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(r0 + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][0] * w0),
              __float2half_rn(acc[mb][nt][1] * w0));
          *reinterpret_cast<__half2*>(r0 + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][4] * w0),
              __float2half_rn(acc[mb][nt][5] * w0));
        }
      }
      if (s1 < num_valid_tokens) {
        __half* r1 = out_h + static_cast<int64_t>(s1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(r1 + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][2] * w1),
              __float2half_rn(acc[mb][nt][3] * w1));
          *reinterpret_cast<__half2*>(r1 + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][6] * w1),
              __float2half_rn(acc[mb][nt][7] * w1));
        }
      }
    }
  }
}

template <int BM>
struct SmemTile64 {
  static constexpr int kAStride = 40;
  __half a[2][BM * kAStride];
  uint32_t bq[2][256];  // 2 groups x 128 words (64 cols)
  uint8_t bs[2][128];   // 2 groups x 64 scales
  int row_ids[BM];
};

// 64-thread (2 M-warps x 1 N-warp, BN=64) kernel for SUBTILES=1 (N=320 -> 5 exact tiles, 0 idle warps!).
template <int BM, bool DIV_A_BY_TOPK>
__global__ void __launch_bounds__(64, BM == 64 ? 6 : 8)
nvfp4_hmma_grouped_bn64_kernel(
    const __half* __restrict__ A,
    const uint32_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ global_scales,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded,
    __half* __restrict__ C_out,
    int num_valid_tokens,
    int num_experts,
    int top_k,
    int N,
    int K,
    int n_tile_offset) {
  const int n_tile = blockIdx.x + n_tile_offset;
  const int m_blk = blockIdx.y;
  const int num_post = num_tokens_post_padded[0];
  if (m_blk * BM >= num_post) return;
  const int expert = expert_ids[m_blk];
  if (expert < 0 || expert >= num_experts) return;

  const int tid = threadIdx.x;   // 0..63
  const int wm = tid >> 5;       // 0..1 (2 M-warps)
  const int lane = tid & 31;
  const int hi16 = lane >> 4;
  const int qp = (lane >> 2) & 3;
  const int rA = (lane & 3) | ((lane & 16) ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) | ((lane & 16) ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + ((lane >> 1) & 1) * 2;
  constexpr int kMB = (BM >> 1) / 8;
  constexpr int kAStride = SmemTile64<BM>::kAStride;

  __shared__ SmemTile64<BM> sm;
  if (tid < BM) {
    sm.row_ids[tid] = sorted_token_ids[m_blk * BM + tid];
  }
  __syncthreads();

  const int num_groups = K >> 4;
  const int n_col_base = n_tile * 64;
  const uint32_t* Bq_exp = B_q + static_cast<int64_t>(expert) * num_groups * (N * 2) + n_tile * 128;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(expert) * num_groups * N + n_col_base;
  const int bq_g_stride = N * 2;
  const int bs_g_stride = N;

  auto load_bq_g = [&](int g) -> uint2 {
    if (g >= num_groups) return make_uint2(0, 0);
    return __ldg(reinterpret_cast<const uint2*>(Bq_exp + static_cast<int64_t>(g) * bq_g_stride) + tid);
  };
  auto load_bs_g = [&](int g) -> uint2 {
    if (g >= num_groups) return make_uint2(0, 0);
    return __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * bs_g_stride) + tid);
  };

  // 64 threads load BM x 32 A-tile (4 uint4 per row -> 16 rows per step, BM/16 steps)
  const int a_r0 = tid >> 2;  // 0..15
  const int a_c = (tid & 3) * 8;
  constexpr int kASteps = BM / 16;
  const __half* A_ptr[kASteps];
#pragma unroll
  for (int s = 0; s < kASteps; ++s) {
    const int slot = sm.row_ids[a_r0 + s * 16];
    const int ar = (slot < num_valid_tokens) ? (DIV_A_BY_TOPK ? (slot / top_k) : slot) : -1;
    A_ptr[s] = (ar >= 0) ? (A + static_cast<int64_t>(ar) * K + a_c) : nullptr;
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nt][i] = 0.f;

#pragma unroll
  for (int s = 0; s < kASteps; ++s) {
    *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + s * 16) * kAStride + a_c) =
        A_ptr[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptr[s])) : make_uint4(0, 0, 0, 0);
  }
  reinterpret_cast<uint2*>(sm.bq[0])[tid] = load_bq_g(0);
  reinterpret_cast<uint2*>(sm.bq[0] + 128)[tid] = load_bq_g(1);
  if (tid < 8) {
    reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs_g(0);
    reinterpret_cast<uint2*>(sm.bs[0] + 64)[tid] = load_bs_g(1);
  }
  __syncthreads();

  const int qword_lane = (hi16 ? 4 : 0) + qp;
  const int warp_m = wm * (BM >> 1);

  for (int g0 = 0; g0 < num_groups; g0 += 2) {
    const int st = (g0 >> 1) & 1;
    const int nxt_g = g0 + 2;
    const int nxt_st = st ^ 1;
    uint4 pa[kASteps];
    uint2 pb0 = make_uint2(0, 0), pb1 = make_uint2(0, 0);
    uint2 ps0 = make_uint2(0, 0), ps1 = make_uint2(0, 0);
    if (nxt_g < num_groups) {
      const int k_n = nxt_g * 16;
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        pa[s] = A_ptr[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptr[s] + k_n)) : make_uint4(0, 0, 0, 0);
      }
      pb0 = load_bq_g(nxt_g);
      pb1 = load_bq_g(nxt_g + 1);
      if (tid < 8) {
        ps0 = load_bs_g(nxt_g);
        ps1 = load_bs_g(nxt_g + 1);
      }
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kAStride;
    }

#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      if (g0 + gi >= num_groups) break;
      __half2 sc[4];
      load_scales8(sm.bs[st] + gi * 64 + qword_lane * 8, sc);
      const uint32_t* bq_g = sm.bq[st] + gi * 128;
      const int k_base = gi * 16;
#pragma unroll
      for (int kk = 0; kk < 16; kk += 4) {
        uint2 av[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + k_base + kk);
        }
        const uint32_t packed = bq_g[(kk + kB) * 8 + qword_lane];
        __half2 val[4];
        dequant_fp4x8(packed, val);
#pragma unroll
        for (int p = 0; p < 4; ++p) val[p] = __hmul2(sc[p], val[p]);
        const unsigned u0 = *reinterpret_cast<const unsigned*>(&val[0]);
        const unsigned u1 = *reinterpret_cast<const unsigned*>(&val[1]);
        const unsigned u2 = *reinterpret_cast<const unsigned*>(&val[2]);
        const unsigned u3 = *reinterpret_cast<const unsigned*>(&val[3]);
        const unsigned x0 = __shfl_xor_sync(0xffffffffu, hi16 ? u0 : u2, 16);
        const unsigned x1 = __shfl_xor_sync(0xffffffffu, hi16 ? u1 : u3, 16);
        const unsigned b0_0 = hi16 ? x0 : u0, b0_1 = hi16 ? x1 : u1;
        const unsigned b1_0 = hi16 ? u2 : x0, b1_1 = hi16 ? u3 : x1;
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          SM70_HMMA_RR(acc[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
        }
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          SM70_HMMA_RR(acc[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
        }
      }
    }

    if (nxt_g < num_groups) {
      __syncthreads();
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + s * 16) * kAStride + a_c) = pa[s];
      }
      reinterpret_cast<uint2*>(sm.bq[nxt_st])[tid] = pb0;
      reinterpret_cast<uint2*>(sm.bq[nxt_st] + 128)[tid] = pb1;
      if (tid < 8) {
        reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
        reinterpret_cast<uint2*>(sm.bs[nxt_st] + 64)[tid] = ps1;
      }
      __syncthreads();
    }
  }

  const float gs = global_scales[expert];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int s0 = sm.row_ids[warp_m + mb * 8 + lr0];
    const int s1 = sm.row_ids[warp_m + mb * 8 + lr1];
    if (s0 < num_valid_tokens) {
      __half* r0 = C_out + static_cast<int64_t>(s0) * N + n_col_base;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = nt * 32 + base_col;
        *reinterpret_cast<__half2*>(r0 + c) = __halves2half2(
            __float2half_rn(acc[mb][nt][0] * gs), __float2half_rn(acc[mb][nt][1] * gs));
        *reinterpret_cast<__half2*>(r0 + c + 4) = __halves2half2(
            __float2half_rn(acc[mb][nt][4] * gs), __float2half_rn(acc[mb][nt][5] * gs));
      }
    }
    if (s1 < num_valid_tokens) {
      __half* r1 = C_out + static_cast<int64_t>(s1) * N + n_col_base;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = nt * 32 + base_col;
        *reinterpret_cast<__half2*>(r1 + c) = __halves2half2(
            __float2half_rn(acc[mb][nt][2] * gs), __float2half_rn(acc[mb][nt][3] * gs));
        *reinterpret_cast<__half2*>(r1 + c + 4) = __halves2half2(
            __float2half_rn(acc[mb][nt][6] * gs), __float2half_rn(acc[mb][nt][7] * gs));
      }
    }
  }
}

template <int BM, bool DIV_A_BY_TOPK, bool MUL_WEIGHT, bool ATOMIC_OUT_F32>
void dispatch_subtiles(
    const torch::Tensor& A,
    const torch::Tensor& B_q,
    const torch::Tensor& B_s,
    const torch::Tensor& gs,
    const torch::Tensor& sorted_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_padded,
    const float* topk_w_ptr,
    torch::Tensor& C,
    int num_valid_tokens,
    int top_k) {
  c10::cuda::CUDAGuard guard(A.device());
  auto stream = at::cuda::getCurrentCUDAStream(A.get_device()).stream();
  const int num_m_blks = static_cast<int>(sorted_ids.size(0)) / BM;
  const int N = static_cast<int>(C.size(1));
  const int K = static_cast<int>(A.size(1));
  const int E = static_cast<int>(B_q.size(0));
  if (num_m_blks <= 0) return;
  dim3 grid((N + 127) / 128, num_m_blks);
  const auto* a_ptr = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
  const auto* bq_ptr = reinterpret_cast<const uint32_t*>(B_q.data_ptr());
  const auto* bs_ptr = reinterpret_cast<const uint8_t*>(B_s.data_ptr());
  const float* gs_ptr = gs.data_ptr<float>();
  const int* sids_ptr = sorted_ids.data_ptr<int>();
  const int* eids_ptr = expert_ids.data_ptr<int>();
  const int* npad_ptr = num_padded.data_ptr<int>();
  void* c_ptr = C.data_ptr();

  if (N % 256 == 0) {
    nvfp4_hmma_grouped_kernel<BM, 4, DIV_A_BY_TOPK, MUL_WEIGHT, ATOMIC_OUT_F32>
        <<<grid, 128, 0, stream>>>(
            a_ptr, bq_ptr, bs_ptr, gs_ptr, sids_ptr, eids_ptr, npad_ptr,
            topk_w_ptr, c_ptr, num_valid_tokens, E, N, K, top_k);
  } else if (N % 128 == 0) {
    nvfp4_hmma_grouped_kernel<BM, 2, DIV_A_BY_TOPK, MUL_WEIGHT, ATOMIC_OUT_F32>
        <<<grid, 128, 0, stream>>>(
            a_ptr, bq_ptr, bs_ptr, gs_ptr, sids_ptr, eids_ptr, npad_ptr,
            topk_w_ptr, c_ptr, num_valid_tokens, E, N, K, top_k);
  } else {
    nvfp4_hmma_grouped_kernel<BM, 1, DIV_A_BY_TOPK, MUL_WEIGHT, ATOMIC_OUT_F32>
        <<<grid, 128, 0, stream>>>(
            a_ptr, bq_ptr, bs_ptr, gs_ptr, sids_ptr, eids_ptr, npad_ptr,
            topk_w_ptr, c_ptr, num_valid_tokens, E, N, K, top_k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_fwd(
    torch::Tensor A,
    torch::Tensor B_q,
    torch::Tensor B_s,
    torch::Tensor gs,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_padded,
    torch::Tensor C,
    int top_k,
    int block_m) {
  const int num_valid = static_cast<int>(A.size(0)) * top_k;
  const int N = static_cast<int>(C.size(1));
  const int K = static_cast<int>(A.size(1));
  const int num_experts = static_cast<int>(B_q.size(0));
  // For N=320 (TP4 gate_up, SUBTILES=1), run 2x128 + 1x64 (0 idle warps, -7.5 ms/4K!)
  if ((N % 256) != 0 && (N % 128) == 64 && N >= 192) {
    auto stream = at::cuda::getCurrentCUDAStream(A.get_device()).stream();
    const int num_m_blks = static_cast<int>(expert_ids.size(0));
    const auto* ap = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const auto* bp = reinterpret_cast<const uint32_t*>(B_q.data_ptr<int>());
    const auto* sp = reinterpret_cast<const uint8_t*>(B_s.data_ptr());
    const float* gp = gs.data_ptr<float>();
    const int* st = sorted_ids.data_ptr<int>();
    const int* ei = expert_ids.data_ptr<int>();
    const int* np = num_padded.data_ptr<int>();
    auto* cp = reinterpret_cast<__half*>(C.data_ptr<at::Half>());
    const int n128 = N / 128;
    dim3 g128(n128, num_m_blks);
    dim3 g64(1, num_m_blks);
    if (block_m == 32) {
      nvfp4_hmma_grouped_kernel<32, 1, true, false, false><<<g128, 128, 0, stream>>>(
          ap, bp, sp, gp, st, ei, np, nullptr, cp, num_valid, num_experts, N, K, top_k);
      nvfp4_hmma_grouped_bn64_kernel<32, true><<<g64, 64, 0, stream>>>(
          ap, bp, sp, gp, st, ei, np, cp, num_valid, num_experts, top_k, N, K, n128 * 2);
    } else {
      nvfp4_hmma_grouped_kernel<64, 1, true, false, false><<<g128, 128, 0, stream>>>(
          ap, bp, sp, gp, st, ei, np, nullptr, cp, num_valid, num_experts, N, K, top_k);
      nvfp4_hmma_grouped_bn64_kernel<64, true><<<g64, 64, 0, stream>>>(
          ap, bp, sp, gp, st, ei, np, cp, num_valid, num_experts, top_k, N, K, n128 * 2);
    }
    return;
  }
  if (block_m == 32) {
    dispatch_subtiles<32, true, false, false>(
        A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, nullptr, C,
        num_valid, top_k);
  } else {
    dispatch_subtiles<64, true, false, false>(
        A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, nullptr, C,
        num_valid, top_k);
  }
}

void down_fwd(
    torch::Tensor A,
    torch::Tensor B_q,
    torch::Tensor B_s,
    torch::Tensor gs,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_padded,
    torch::Tensor topk_w,
    torch::Tensor C,
    int top_k,
    int block_m,
    bool atomic_f32) {
  const int num_valid = static_cast<int>(A.size(0));
  const float* tw_ptr = topk_w.data_ptr<float>();
  if (block_m == 32) {
    if (atomic_f32) {
      dispatch_subtiles<32, false, true, true>(
          A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, tw_ptr, C,
          num_valid, top_k);
    } else {
      dispatch_subtiles<32, false, true, false>(
          A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, tw_ptr, C,
          num_valid, top_k);
    }
  } else {
    if (atomic_f32) {
      dispatch_subtiles<64, false, true, true>(
          A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, tw_ptr, C,
          num_valid, top_k);
    } else {
      dispatch_subtiles<64, false, true, false>(
          A, B_q, B_s, gs, sorted_ids, expert_ids, num_padded, tw_ptr, C,
          num_valid, top_k);
    }
  }
}

// Fast vectorized FP32 -> FP16 cast for down_fwd atomic_f32 output.
__global__ void cast_f32_to_f16_kernel(const float* __restrict__ src,
                                       __half* __restrict__ dst,
                                       int64_t n_pairs) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_pairs) return;
  const float2 v = reinterpret_cast<const float2*>(src)[idx];
  reinterpret_cast<__half2*>(dst)[idx] =
      __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
}

void cast_f32_to_f16(torch::Tensor src, torch::Tensor dst) {
  c10::cuda::CUDAGuard guard(src.device());
  auto stream = at::cuda::getCurrentCUDAStream(src.get_device()).stream();
  const int64_t n_pairs = src.numel() / 2;
  if (n_pairs <= 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((n_pairs + threads - 1) / threads);
  cast_f32_to_f16_kernel<<<blocks, threads, 0, stream>>>(
      src.data_ptr<float>(),
      reinterpret_cast<__half*>(dst.data_ptr<at::Half>()), n_pairs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef SM70_HMMA_RR

}  // namespace sm70_nvfp4_prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_up_fwd", &sm70_nvfp4_prefill::gate_up_fwd);
  m.def("down_fwd", &sm70_nvfp4_prefill::down_fwd);
  m.def("cast_f32_to_f16", &sm70_nvfp4_prefill::cast_f32_to_f16);
}
