// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) Block-128x128 FP8 (E4M3FN) W8A16 MoE extension.
//
// Designed for Qwen4-35B-A3B-FP8 (E=256/64, top_k=8, H=2048, I=128/256/512,
// weight_block_size=[128, 128]) and any block-128x128 E4M3FN MoE on SM70.
// Supports both TP-sharded and zero-dispatch EP (skips expert_id < 0 in O(1)).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sm70_fp8_moe {

#define SM70_HMMA_RR(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__device__ __forceinline__ float silu_mul_f32(float gate, float up) {
  return (gate / (1.0f + __expf(-gate))) * up;
}

__device__ __forceinline__ void dequant_fp8x8_s256(uint2 packed, __half2* val) {
  const uint32_t p0 = __byte_perm(packed.x, 0, 0x4140);
  const uint32_t p1 = __byte_perm(packed.x, 0, 0x4342);
  const uint32_t p2 = __byte_perm(packed.y, 0, 0x4140);
  const uint32_t p3 = __byte_perm(packed.y, 0, 0x4342);
  const uint32_t h0 = ((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7);
  const uint32_t h1 = ((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7);
  const uint32_t h2 = ((p2 & 0x00800080u) << 8) | ((p2 & 0x007F007Fu) << 7);
  const uint32_t h3 = ((p3 & 0x00800080u) << 8) | ((p3 & 0x007F007Fu) << 7);
  val[0] = *reinterpret_cast<const __half2*>(&h0);
  val[1] = *reinterpret_cast<const __half2*>(&h1);
  val[2] = *reinterpret_cast<const __half2*>(&h2);
  val[3] = *reinterpret_cast<const __half2*>(&h3);
}

__device__ __forceinline__ __half2 broadcast_half_reg(const uint32_t* xr, int idx) {
  const uint32_t word = xr[idx >> 1];
  const uint32_t dup = (idx & 1) ? __byte_perm(word, word, 0x3232)
                                 : __byte_perm(word, word, 0x1010);
  return *reinterpret_cast<const __half2*>(&dup);
}

template <bool IS_W13>
__global__ void repack_fp8_block128_kernel(
    const uint8_t* __restrict__ raw_w,
    uint2* __restrict__ out_q,
    int E,
    int N,
    int K) {
  const int num_g = K >> 5;
  const int num_nt = N >> 6;
  const int I = N >> 1;
  const int64_t total_qwords = static_cast<int64_t>(E) * num_g * num_nt * 32 * 8;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_qwords) return;

  int64_t tmp = idx;
  const int qw = static_cast<int>(tmp & 7); tmp >>= 3;
  const int r  = static_cast<int>(tmp & 31); tmp >>= 5;
  const int nt = static_cast<int>(tmp % num_nt); tmp /= num_nt;
  const int g  = static_cast<int>(tmp % num_g); tmp /= num_g;
  const int e  = static_cast<int>(tmp);

  const int k = g * 32 + r;
  const int col_tile_base = qw * 8;
  uint8_t bytes[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c_in_tile = col_tile_base + j;
    int orig_n;
    if constexpr (IS_W13) {
      orig_n = (c_in_tile < 32) ? (nt * 32 + c_in_tile)
                                : (I + nt * 32 + (c_in_tile - 32));
    } else {
      orig_n = nt * 64 + c_in_tile;
    }
    bytes[j] = raw_w[(static_cast<int64_t>(e) * N + orig_n) * K + k];
  }
  out_q[idx] = *reinterpret_cast<const uint2*>(bytes);
}

template <int BLOCK_M>
__global__ void sort_routes_grouped_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int num_routes,
    int num_experts) {
  __shared__ int counts[512];
  __shared__ int tile_off[512];
  __shared__ int write_cur[512];
  __shared__ int s_total_tiles;

  const int tid = threadIdx.x;
  for (int e = tid; e < num_experts; e += 256) {
    counts[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < num_routes; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int total = 0;
    for (int e = 0; e < num_experts; ++e) {
      tile_off[e] = total;
      write_cur[e] = 0;
      const int c = counts[e];
      if (c > 0) {
        total += (c + BLOCK_M - 1) / BLOCK_M;
      }
    }
    s_total_tiles = total;
    total_tiles_out[0] = total;
  }
  __syncthreads();

  const int total_tiles = s_total_tiles;
  const int total_slots = total_tiles * BLOCK_M;
  for (int i = tid; i < total_slots; i += 256) {
    sorted_routes[i] = -1;
  }
  for (int e = tid; e < num_experts; e += 256) {
    const int c = counts[e];
    if (c > 0) {
      const int nt = (c + BLOCK_M - 1) / BLOCK_M;
      const int base = tile_off[e];
      for (int t = 0; t < nt; ++t) {
        tile_experts[base + t] = e;
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < num_routes; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&write_cur[e], 1);
      sorted_routes[tile_off[e] * BLOCK_M + pos] = i;
    }
  }
}

// Volta-optimal FP8 decode w13 + SiLU(gate)*up:
//   - Warp layout: qw = lane & 7 (0..7), r4 = lane >> 3 (0..3).
//     All 32 lanes read 256 contiguous bytes (4 adjacent r rows x 8 uint2)
//     in a single 100%-coalesced __ldcs transaction.
//   - X[tok, 0..K-1] cached once in __shared__ s_x.
//   - Inner loop accumulates only 8 terms per lane in __half2 __hfma2 (cannot
//     overflow FP16 even at |x|=500), then folds immediately into FP32 per
//     32-element g-tile.
//   - For small M (M<=2), splits K across KSPLITS_CTA blocks (128+ CTAs across
//     all 80 V100 SMs) writing tiny partials to out_f32_buf + 2us epilogue.
//   - For M>=3 (M=4 MTP, M=8 DFlash2), single-pass (zero epilogue) with 8 warps.
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 2)
fp8_decode_w13_silu_v2_kernel(
    const __half* __restrict__ X,
    const uint2* __restrict__ W_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ inter_out,
    float* __restrict__ part_out,
    int E_local,
    int I,
    int K,
    int top_k,
    int k_splits) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_x = reinterpret_cast<__half*>(smem_raw);
  float* s_part = reinterpret_cast<float*>(smem_raw + K * sizeof(__half));

  const int nt = blockIdx.x;
  const int route = blockIdx.y;
  const int ksplit = blockIdx.z;
  const int exp = topk_ids[route];
  const int tid = threadIdx.x;
  if (exp < 0 || exp >= E_local) {
    if (k_splits == 1 && tid < 32) {
      inter_out[static_cast<int64_t>(route) * I + nt * 32 + tid] = __float2half_rn(0.0f);
    }
    return;
  }

  const int tok = route / top_k;
  const int num_nt = I >> 5;
  const int num_g = K >> 5;
  const int num_kb = K >> 7;
  const int num_nb = I >> 6;

  // Load X[tok, :] into shared memory using 128-bit vectorized loads.
  const int K_u4 = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * K);
  uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < K_u4; i += NWARPS * 32) {
    sx_u4[i] = __ldg(x_u4 + i);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qw = lane & 7;
  const int r4 = lane >> 3;  // 0..3
  const int nb = (qw < 4) ? (nt >> 2) : ((I >> 7) + (nt >> 2));

  const uint2* qp_exp = W_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                        nt * 256 + r4 * 8 + qw;
  const float* sp_row = S_256 + (static_cast<int64_t>(exp) * num_nb + nb) * num_kb;

  const int kb_per_split = (num_kb + k_splits - 1) / k_splits;
  const int kb_start = ksplit * kb_per_split;
  const int kb_end = min(num_kb, kb_start + kb_per_split);

  float acc_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = kb_start + warp; kb < kb_end; kb += NWARPS) {
    const float sc = __ldg(sp_row + kb);
#pragma unroll
    for (int sub_g = 0; sub_g < 4; ++sub_g) {
      const int g = kb * 4 + sub_g;
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      const __half* sx_g = s_x + g * 32 + r4;
      __half2 bacc[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
#pragma unroll
      for (int rr = 0; rr < 32; rr += 4) {
        const uint2 w = __ldcs(qp_g + rr * 8);
        const __half2 xh = __half2half2(sx_g[rr]);
        __half2 v[4];
        dequant_fp8x8_s256(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          bacc[p] = __hfma2(xh, v[p], bacc[p]);
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc_f[2 * p]     = fmaf(__low2float(bacc[p]),  sc, acc_f[2 * p]);
        acc_f[2 * p + 1] = fmaf(__high2float(bacc[p]), sc, acc_f[2 * p + 1]);
      }
    }
  }

  // Reduce across the 4 r4 groups within each warp (stride 16 then 8).
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 16);
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 8);
  }

  if (r4 == 0) {
    float* dst_s = s_part + warp * 64 + qw * 8;
    *reinterpret_cast<float4*>(dst_s)     = make_float4(acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
    *reinterpret_cast<float4*>(dst_s + 4) = make_float4(acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
  }
  __syncthreads();

  if (k_splits == 1) {
    if (tid < 32) {
      float g_sum = 0.0f, u_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        g_sum += s_part[w * 64 + tid];
        u_sum += s_part[w * 64 + 32 + tid];
      }
      inter_out[static_cast<int64_t>(route) * I + nt * 32 + tid] =
          __float2half_rn(silu_mul_f32(g_sum, u_sum));
    }
  } else {
    if (tid < 64) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        sum += s_part[w * 64 + tid];
      }
      // Layout: part_out[(route * num_nt + nt) * k_splits * 64 + ksplit * 64 + tid]
      const int64_t base = (static_cast<int64_t>(route) * num_nt + nt) * k_splits * 64;
      part_out[base + ksplit * 64 + tid] = sum;
    }
  }
}

__global__ void fp8_decode_w13_epilogue_kernel(
    const float* __restrict__ part_in,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ inter_out,
    int E_local,
    int I,
    int k_splits) {
  const int nt = blockIdx.x;
  const int route = blockIdx.y;
  const int c = threadIdx.x;
  const int exp = topk_ids[route];
  if (exp < 0 || exp >= E_local) {
    inter_out[static_cast<int64_t>(route) * I + nt * 32 + c] = __float2half_rn(0.0f);
    return;
  }
  const int num_nt = I >> 5;
  const int64_t base = (static_cast<int64_t>(route) * num_nt + nt) * k_splits * 64;
  float g_sum = 0.0f, u_sum = 0.0f;
  for (int s = 0; s < k_splits; ++s) {
    g_sum += part_in[base + s * 64 + c];
    u_sum += part_in[base + s * 64 + 32 + c];
  }
  inter_out[static_cast<int64_t>(route) * I + nt * 32 + c] =
      __float2half_rn(silu_mul_f32(g_sum, u_sum));
}

// Volta-optimal FP8 decode w2 + weighted top-k reduce:
//   - Grid = (H / 64, M), Block = NWARPS * 32 (8 warps = 256 threads).
//   - Each warp owns 1 active expert (rk = warp, warp + NWARPS, ...).
//   - All 32 lanes read 256 contiguous bytes (4 adjacent r rows x all 8 qw)
//     with 100% cache-line efficiency via __ldcs.
//   - inter[tok, 0..top_k-1, 0..I-1] cached once in __shared__.
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 2)
fp8_decode_w2_reduce_v2_kernel(
    const __half* __restrict__ inter,
    const uint2* __restrict__ W_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out,
    int E_local,
    int H,
    int I,
    int top_k) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_inter = reinterpret_cast<__half*>(smem_raw);
  float* s_part = reinterpret_cast<float*>(smem_raw + top_k * I * sizeof(__half));

  const int nt = blockIdx.x;
  const int tok = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qw = lane & 7;
  const int r4 = lane >> 3;  // 0..3

  const int num_nt = H >> 6;
  const int num_g = I >> 5;
  const int num_kb = I >> 7;
  const int num_nb = H >> 7;
  const int nb = nt >> 1;

  // Load inter[tok, 0..top_k-1, 0..I-1] into shared memory (128-bit vectorized).
  const int total_u4 = (top_k * I) >> 3;
  const uint4* in_u4 = reinterpret_cast<const uint4*>(
      inter + static_cast<int64_t>(tok) * top_k * I);
  uint4* si_u4 = reinterpret_cast<uint4*>(s_inter);
  for (int i = tid; i < total_u4; i += NWARPS * 32) {
    si_u4[i] = __ldg(in_u4 + i);
  }
  __syncthreads();

  float acc_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int rk = warp; rk < top_k; rk += NWARPS) {
    const int route = tok * top_k + rk;
    const int exp = topk_ids[route];
    if (exp < 0 || exp >= E_local) continue;
    const float rw = topk_weights[route];
    const uint2* qp_exp = W_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                          nt * 256 + r4 * 8 + qw;
    const float* sp_row = S_256 + (static_cast<int64_t>(exp) * num_nb + nb) * num_kb;
    const __half* si_rk = s_inter + rk * I + r4;

    for (int g = 0; g < num_g; ++g) {
      const float sc = __ldg(sp_row + (g >> 2)) * rw;
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      const __half* si_g = si_rk + g * 32;
      __half2 bacc[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
#pragma unroll
      for (int rr = 0; rr < 32; rr += 4) {
        const uint2 w = __ldcs(qp_g + rr * 8);
        const __half2 xh = __half2half2(si_g[rr]);
        __half2 v[4];
        dequant_fp8x8_s256(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          bacc[p] = __hfma2(xh, v[p], bacc[p]);
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc_f[2 * p]     = fmaf(__low2float(bacc[p]),  sc, acc_f[2 * p]);
        acc_f[2 * p + 1] = fmaf(__high2float(bacc[p]), sc, acc_f[2 * p + 1]);
      }
    }
  }

  // Warp-reduce across r4 = 0..3.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 16);
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 8);
  }

  if (r4 == 0) {
    float* dst_s = s_part + warp * 64 + qw * 8;
    *reinterpret_cast<float4*>(dst_s)     = make_float4(acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
    *reinterpret_cast<float4*>(dst_s + 4) = make_float4(acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
  }
  __syncthreads();

  if (tid < 64) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
      sum += s_part[w * 64 + tid];
    }
    out[static_cast<int64_t>(tok) * H + nt * 64 + tid] = __float2half_rn(sum);
  }
}

constexpr int kHmmaAStride = 40;

template <int BM, int BN>
struct alignas(128) HmmaSmem {
  alignas(16) __half a[2][BM * kHmmaAStride];
  alignas(16) uint2 bq[2][(BN / 64) * 256];
  int routes[BM];
};

template <int BM, int BN, int OUT_MODE>
__global__ void __launch_bounds__(128, BM == 32 ? 2 : 4)
fp8_hmma_grouped_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ topk_weights,
    void* __restrict__ C_out,
    int E_local,
    int N,
    int K,
    int top_k) {
  constexpr int kMWarps = (BM == 8) ? 1 : 2;
  constexpr int kNWarps = (BN == 128) ? 2 : 1;
  constexpr int kMB = BM / (kMWarps * 8);
  constexpr int kNSubTiles = BN / 64;

  const int m_tile = blockIdx.y;
  const int n_blk = blockIdx.x;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (kMWarps == 2) ? (warp >> 1) : 0;
  const int wn = (kNWarps == 2) ? (warp & 1) : 0;
  const bool active_warp = (warp < kMWarps * kNWarps);

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = qp + (hi16 ? 4 : 0);

  __shared__ HmmaSmem<BM, BN> sm;
  if (tid < BM) {
    sm.routes[tid] = sorted_routes[m_tile * BM + tid];
  }
  __syncthreads();

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const int num_nt = N >> 6;
  const int num_nb = N >> 7;
  const int nt0 = n_blk * kNSubTiles;
  const bool has_hi_tile = (kNSubTiles == 2) && ((nt0 + 1) < num_nt);

  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * num_nt * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb * num_kb;

  const int a_r0 = tid >> 2;
  const int a_c  = (tid & 3) << 3;
  const __half* A_ptr0 = nullptr;
  if (a_r0 < BM) {
    const int rt = sm.routes[a_r0];
    if (rt >= 0) {
      const int row = (OUT_MODE == 0) ? (rt / top_k) : rt;
      A_ptr0 = A + static_cast<int64_t>(row) * K + a_c;
    }
  }

  auto load_bq = [&](int k32, uint4& b0, uint4& b1) {
    const uint2* base = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256 + nt0 * 256;
    b0 = __ldg(reinterpret_cast<const uint4*>(base) + tid);
    if constexpr (kNSubTiles == 2) {
      b1 = has_hi_tile
               ? __ldg(reinterpret_cast<const uint4*>(base + 256) + tid)
               : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_bq = [&](int st, uint4 b0, uint4 b1) {
    reinterpret_cast<uint4*>(sm.bq[st])[tid] = b0;
    if constexpr (kNSubTiles == 2) {
      reinterpret_cast<uint4*>(sm.bq[st] + 256)[tid] = b1;
    }
  };

  float tot_acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

  const int my_nt = nt0 + wn;
  const int my_nb0 = (OUT_MODE == 0) ? (my_nt >> 2) : (my_nt >> 1);
  const int my_nb1 = (OUT_MODE == 0) ? ((N >> 8) + (my_nt >> 2)) : (my_nt >> 1);
  const int warp_m = wm * (kMB * 8);

  if (a_r0 < BM) {
    *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kHmmaAStride + a_c) =
        A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
  }
  {
    uint4 b0, b1;
    load_bq(0, b0, b1);
    store_bq(0, b0, b1);
  }
  __syncthreads();

  for (int kb = 0; kb < num_kb; ++kb) {
    float blk_acc[kMB][2][8];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
      for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
        for (int c = 0; c < 8; ++c) blk_acc[mb][nb_i][c] = 0.0f;

#pragma unroll
    for (int sub_g = 0; sub_g < 4; ++sub_g) {
      const int k32 = kb * 4 + sub_g;
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      const int nxt_k32 = k32 + 1;

      uint4 pa0 = make_uint4(0, 0, 0, 0);
      uint4 pb0 = make_uint4(0, 0, 0, 0), pb1 = make_uint4(0, 0, 0, 0);
      if (nxt_k32 < num_k32) {
        if (a_r0 < BM) {
          pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + nxt_k32 * 32))
                       : make_uint4(0, 0, 0, 0);
        }
        load_bq(nxt_k32, pb0, pb1);
      }

      if (active_warp && (wn == 0 || has_hi_tile)) {
        const __half* sa[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
        }
        const uint2* bq_t = sm.bq[st] + wn * 256;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
          }
          const uint2 packed = bq_t[(kk + kB) * 8 + qword_lane];
          __half2 val[4];
          dequant_fp8x8_s256(packed, val);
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
            SM70_HMMA_RR(blk_acc[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
          }
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            SM70_HMMA_RR(blk_acc[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
          }
        }
      }

      if (nxt_k32 < num_k32) {
        if (a_r0 < BM) {
          *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kHmmaAStride + a_c) = pa0;
        }
        store_bq(nxt_st, pb0, pb1);
        __syncthreads();
      }
    }

    if (active_warp && (wn == 0 || has_hi_tile)) {
      const float s0 = __ldg(Sp_exp + my_nb0 * num_kb + kb);
      const float s1 = (OUT_MODE == 0) ? __ldg(Sp_exp + my_nb1 * num_kb + kb) : s0;
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          tot_acc[mb][0][c] = fmaf(blk_acc[mb][0][c], s0, tot_acc[mb][0][c]);
          tot_acc[mb][1][c] = fmaf(blk_acc[mb][1][c], s1, tot_acc[mb][1][c]);
        }
      }
    }
  }

  if (!active_warp || (wn == 1 && !has_hi_tile)) return;

#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int r0 = sm.routes[warp_m + mb * 8 + lr0];
    const int r1 = sm.routes[warp_m + mb * 8 + lr1];
    if constexpr (OUT_MODE == 0) {
      __half* inter = reinterpret_cast<__half*>(C_out);
      const int I_out = N >> 1;
      const int out_c = my_nt * 32 + base_col;
      if (r0 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r0) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][0], tot_acc[mb][1][0])),
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][1], tot_acc[mb][1][1])));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][4], tot_acc[mb][1][4])),
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][5], tot_acc[mb][1][5])));
      }
      if (r1 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r1) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][2], tot_acc[mb][1][2])),
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][3], tot_acc[mb][1][3])));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][6], tot_acc[mb][1][6])),
            __float2half_rn(silu_mul_f32(tot_acc[mb][0][7], tot_acc[mb][1][7])));
      }
    } else {
      float* out_f32 = reinterpret_cast<float*>(C_out);
      const int c0 = my_nt * 64 + base_col;
      const int c1 = c0 + 32;
      if (r0 >= 0) {
        const float w = topk_weights[r0];
        const int tok = r0 / top_k;
        float* row_p = out_f32 + static_cast<int64_t>(tok) * N;
        atomicAdd(row_p + c0,     tot_acc[mb][0][0] * w);
        atomicAdd(row_p + c0 + 1, tot_acc[mb][0][1] * w);
        atomicAdd(row_p + c0 + 4, tot_acc[mb][0][4] * w);
        atomicAdd(row_p + c0 + 5, tot_acc[mb][0][5] * w);
        atomicAdd(row_p + c1,     tot_acc[mb][1][0] * w);
        atomicAdd(row_p + c1 + 1, tot_acc[mb][1][1] * w);
        atomicAdd(row_p + c1 + 4, tot_acc[mb][1][4] * w);
        atomicAdd(row_p + c1 + 5, tot_acc[mb][1][5] * w);
      }
      if (r1 >= 0) {
        const float w = topk_weights[r1];
        const int tok = r1 / top_k;
        float* row_p = out_f32 + static_cast<int64_t>(tok) * N;
        atomicAdd(row_p + c0,     tot_acc[mb][0][2] * w);
        atomicAdd(row_p + c0 + 1, tot_acc[mb][0][3] * w);
        atomicAdd(row_p + c0 + 4, tot_acc[mb][0][6] * w);
        atomicAdd(row_p + c0 + 5, tot_acc[mb][0][7] * w);
        atomicAdd(row_p + c1,     tot_acc[mb][1][2] * w);
        atomicAdd(row_p + c1 + 1, tot_acc[mb][1][3] * w);
        atomicAdd(row_p + c1 + 4, tot_acc[mb][1][6] * w);
        atomicAdd(row_p + c1 + 5, tot_acc[mb][1][7] * w);
      }
    }
  }
}

__global__ void f32_to_f16_vec4_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(src)[i];
  const __half2 h0 = __floats2half2_rn(v.x, v.y);
  const __half2 h1 = __floats2half2_rn(v.z, v.w);
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned*>(&h0);
  packed.y = *reinterpret_cast<const unsigned*>(&h1);
  reinterpret_cast<uint2*>(dst)[i] = packed;
}

torch::Tensor repack_fp8_weight(torch::Tensor raw_w, bool is_w13) {
  TORCH_CHECK(raw_w.is_cuda() && raw_w.is_contiguous() && raw_w.dim() == 3);
  TORCH_CHECK(raw_w.element_size() == 1);
  const int E = static_cast<int>(raw_w.size(0));
  const int N = static_cast<int>(raw_w.size(1));
  const int K = static_cast<int>(raw_w.size(2));
  TORCH_CHECK((N % 64) == 0 && (K % 128) == 0);
  const int num_g = K >> 5;
  const int num_nt = N >> 6;

  c10::cuda::CUDAGuard guard(raw_w.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out_u8 = torch::empty({E, num_g, num_nt, 32, 64},
                             raw_w.options().dtype(torch::kUInt8));
  const int64_t total_qwords = static_cast<int64_t>(E) * num_g * num_nt * 32 * 8;
  const int threads = 256;
  const int blocks = static_cast<int>((total_qwords + threads - 1) / threads);
  const uint8_t* raw_ptr = reinterpret_cast<const uint8_t*>(raw_w.data_ptr());
  uint2* out_ptr = reinterpret_cast<uint2*>(out_u8.data_ptr());
  if (is_w13) {
    repack_fp8_block128_kernel<true><<<blocks, threads, 0, stream>>>(
        raw_ptr, out_ptr, E, N, K);
  } else {
    repack_fp8_block128_kernel<false><<<blocks, threads, 0, stream>>>(
        raw_ptr, out_ptr, E, N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_u8;
}

void fp8_moe_forward(
    torch::Tensor x,
    torch::Tensor w13_q,
    torch::Tensor s13_256,
    torch::Tensor w2_q,
    torch::Tensor s2_256,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out_f32_buf,
    torch::Tensor sorted_routes,
    torch::Tensor tile_experts,
    torch::Tensor total_tiles,
    torch::Tensor out,
    int mode) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E_local = static_cast<int>(w13_q.size(0));
  const int num_nt13 = static_cast<int>(w13_q.size(2));
  const int I = num_nt13 * 32;
  const int top_k = static_cast<int>(topk_ids.size(1));
  const int num_routes = M * top_k;
  if (M == 0) return;

  c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  int sel = mode;
  if (sel < 0) {
    if (M <= 24) {
      sel = 0;
    } else if (M <= 512) {
      sel = 1;
    } else {
      sel = 2;
    }
  }

  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint2* w13_ptr = reinterpret_cast<const uint2*>(w13_q.data_ptr<uint8_t>());
  const float* s13_ptr = s13_256.data_ptr<float>();
  const uint2* w2_ptr = reinterpret_cast<const uint2*>(w2_q.data_ptr<uint8_t>());
  const float* s2_ptr = s2_256.data_ptr<float>();
  const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
  const float* wt_ptr = topk_weights.data_ptr<float>();
  __half* inter_ptr = reinterpret_cast<__half*>(inter_buf.data_ptr<at::Half>());
  __half* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (sel == 0 && (H % 128 == 0) && (I % 128 == 0) && top_k <= 16) {
    const int num_kb = H >> 7;
    const int base_ctas = (I >> 5) * num_routes;
    int k_splits = 1;
    if (base_ctas <= 32 && num_kb >= 8 && out_f32_buf.numel() >= static_cast<int64_t>(num_routes) * 2 * I * 4) {
      k_splits = 4;
    } else if (base_ctas <= 64 && num_kb >= 4 && out_f32_buf.numel() >= static_cast<int64_t>(num_routes) * 2 * I * 2) {
      k_splits = 2;
    }
    dim3 g13(I >> 5, num_routes, k_splits);
    float* part_ptr = (k_splits > 1) ? out_f32_buf.data_ptr<float>() : nullptr;
    if (k_splits > 1) {
      const size_t smem13 = static_cast<size_t>(H) * sizeof(__half) + 4 * 64 * sizeof(float);
      fp8_decode_w13_silu_v2_kernel<4><<<g13, 128, smem13, stream>>>(
          x_ptr, w13_ptr, s13_ptr, ids_ptr, inter_ptr, part_ptr, E_local, I, H, top_k, k_splits);
      dim3 ge(I >> 5, num_routes);
      fp8_decode_w13_epilogue_kernel<<<ge, 32, 0, stream>>>(
          part_ptr, ids_ptr, inter_ptr, E_local, I, k_splits);
    } else {
      const size_t smem13 = static_cast<size_t>(H) * sizeof(__half) + 8 * 64 * sizeof(float);
      fp8_decode_w13_silu_v2_kernel<8><<<g13, 256, smem13, stream>>>(
          x_ptr, w13_ptr, s13_ptr, ids_ptr, inter_ptr, nullptr, E_local, I, H, top_k, 1);
    }

    dim3 g2(H >> 6, M);
    const size_t smem2 = static_cast<size_t>(top_k) * I * sizeof(__half) + 8 * 64 * sizeof(float);
    fp8_decode_w2_reduce_v2_kernel<8><<<g2, 256, smem2, stream>>>(
        inter_ptr, w2_ptr, s2_ptr, ids_ptr, wt_ptr, out_ptr, E_local, H, I, top_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int BM = (sel == 1) ? 16 : 32;
  const int max_tiles = (num_routes + BM - 1) / BM + E_local;
  int32_t* sr_ptr = sorted_routes.data_ptr<int32_t>();
  int32_t* te_ptr = tile_experts.data_ptr<int32_t>();
  int32_t* tt_ptr = total_tiles.data_ptr<int32_t>();

  if (BM == 16) {
    sort_routes_grouped_kernel<16><<<1, 256, 0, stream>>>(
        ids_ptr, sr_ptr, te_ptr, tt_ptr, num_routes, E_local);
  } else {
    sort_routes_grouped_kernel<32><<<1, 256, 0, stream>>>(
        ids_ptr, sr_ptr, te_ptr, tt_ptr, num_routes, E_local);
  }

  const int n13_blks = ((2 * I) + 127) / 128;
  dim3 gw13(n13_blks, max_tiles);
  if (BM == 16) {
    fp8_hmma_grouped_kernel<16, 128, 0><<<gw13, 128, 0, stream>>>(
        x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, inter_ptr,
        E_local, 2 * I, H, top_k);
  } else {
    fp8_hmma_grouped_kernel<32, 128, 0><<<gw13, 128, 0, stream>>>(
        x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, inter_ptr,
        E_local, 2 * I, H, top_k);
  }

  float* out_f32_ptr = out_f32_buf.data_ptr<float>();
  C10_CUDA_CHECK(cudaMemsetAsync(
      out_f32_ptr, 0, static_cast<size_t>(M) * H * sizeof(float), stream));

  const int n2_blks = (H + 127) / 128;
  dim3 gw2(n2_blks, max_tiles);
  if (BM == 16) {
    fp8_hmma_grouped_kernel<16, 128, 1><<<gw2, 128, 0, stream>>>(
        inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, out_f32_ptr,
        E_local, H, I, top_k);
  } else {
    fp8_hmma_grouped_kernel<32, 128, 1><<<gw2, 128, 0, stream>>>(
        inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, out_f32_ptr,
        E_local, H, I, top_k);
  }

  const int64_t n4 = (static_cast<int64_t>(M) * H) >> 2;
  f32_to_f16_vec4_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
      out_f32_ptr, out_ptr, n4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_fp8_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_fp8_weight", &sm70_fp8_moe::repack_fp8_weight,
        "Repack Block-128x128 FP8 MoE weight to SM70 32x64 tile layout");
  m.def("fp8_moe_forward", &sm70_fp8_moe::fp8_moe_forward,
        "Volta SM70 Block-128x128 FP8 MoE forward (decode + HMMA grouped prefill)");
}
