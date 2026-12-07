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
#include <cstdlib>
#include <optional>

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
  const uint32_t q0 = __byte_perm(packed.x, 0, 0x1404);
  const uint32_t q1 = __byte_perm(packed.x, 0, 0x3424);
  const uint32_t q2 = __byte_perm(packed.y, 0, 0x1404);
  const uint32_t q3 = __byte_perm(packed.y, 0, 0x3424);
  const uint32_t h0 = (q0 & 0x80008000u) | ((q0 & 0x7F007F00u) >> 1);
  const uint32_t h1 = (q1 & 0x80008000u) | ((q1 & 0x7F007F00u) >> 1);
  const uint32_t h2 = (q2 & 0x80008000u) | ((q2 & 0x7F007F00u) >> 1);
  const uint32_t h3 = (q3 & 0x80008000u) | ((q3 & 0x7F007F00u) >> 1);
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
        const uint2 w = (NWARPS >= 8) ? __ldcs(qp_g + rr * 8) : __ldg(qp_g + rr * 8);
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

// ============================================================================
// Fast 1-CTA-per-token TopK-8 Softmax for E=256 (Qwen4-35B-A3B router)
//   Replaces 2-CTA topkGatingSoftmax (~9.2-11.5us/L -> ~2.0us/L, -0.30..0.38ms/step).
// ============================================================================
__device__ __forceinline__ void warp_argmax_f32(float& val, int& id) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, val, offset);
    int oid = __shfl_xor_sync(0xffffffffu, id, offset);
    if (ov > val || (ov == val && oid < id)) {
      val = ov;
      id = oid;
    }
  }
}

template <typename T>
__device__ __forceinline__ float load_router_logit(const T* ptr, int idx);

template <>
__device__ __forceinline__ float load_router_logit<__half>(const __half* ptr, int idx) {
  return __half2float(__ldg(ptr + idx));
}

template <>
__device__ __forceinline__ float load_router_logit<float>(const float* ptr, int idx) {
  return __ldg(ptr + idx);
}

// 1-warp (32-thread) register-only TopK-8 Softmax for E=256 (ZERO __syncthreads, ZERO SMEM!)
template <typename T>
__global__ void __launch_bounds__(32, 16)
topk8_e256_softmax_kernel(
    const T* __restrict__ logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;
  const T* row_ptr = logits + static_cast<int64_t>(row) * 256;

  float vals[8];
  if constexpr (sizeof(T) == 2) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      vals[j * 2] = f.x;
      vals[j * 2 + 1] = f.y;
    }
  } else {
    const float4 r0 = __ldg(reinterpret_cast<const float4*>(row_ptr) + lane * 2);
    const float4 r1 = __ldg(reinterpret_cast<const float4*>(row_ptr) + lane * 2 + 1);
    vals[0] = r0.x; vals[1] = r0.y; vals[2] = r0.z; vals[3] = r0.w;
    vals[4] = r1.x; vals[5] = r1.y; vals[6] = r1.z; vals[7] = r1.w;
  }

  int32_t* out_ids = topk_ids + static_cast<int64_t>(row) * 8;
  float* out_w = topk_weights + static_cast<int64_t>(row) * 8;
  float my_sel_val = 0.0f;

  // Compute each lane's initial local max ONCE; only the winning lane rescans!
  float my_bv = vals[0];
  int my_bj = 0;
#pragma unroll
  for (int j = 1; j < 8; ++j) {
    if (vals[j] > my_bv) {
      my_bv = vals[j];
      my_bj = j;
    }
  }

#pragma unroll
  for (int pick = 0; pick < 8; ++pick) {
    float bv = my_bv;
    int bid = (lane << 3) + my_bj;
    warp_argmax_f32(bv, bid);
    // warp_argmax_f32 uses __shfl_xor_sync, so all 32 lanes already hold (bv, bid)!
    if (lane == pick) {
      my_sel_val = bv;
      out_ids[pick] = bid;
    }
    if ((bid >> 3) == lane) {
      const int bj = bid & 7;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j == bj) vals[j] = -3.402823466e+38f;
      }
      if (pick < 7) {
        my_bv = vals[0];
        my_bj = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (vals[j] > my_bv) {
            my_bv = vals[j];
            my_bj = j;
          }
        }
      }
    }
  }

  if (lane < 8) {
    const float max_v = __shfl_sync(0xffu, my_sel_val, 0);
    float w = __expf(my_sel_val - max_v);
    float sum_w = w;
    sum_w += __shfl_xor_sync(0xffu, sum_w, 4);
    sum_w += __shfl_xor_sync(0xffu, sum_w, 2);
    sum_w += __shfl_xor_sync(0xffu, sum_w, 1);
    out_w[lane] = w / sum_w;
  }
}

void topk8_e256_softmax(
    torch::Tensor logits,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.size(1) == 256,
              "topk8_e256_softmax requires 2D CUDA logits [M, 256]");
  const int M = static_cast<int>(logits.size(0));
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();
  if (logits.scalar_type() == at::kHalf) {
    topk8_e256_softmax_kernel<__half><<<M, 32, 0, stream>>>(
        reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>());
  } else if (logits.scalar_type() == at::kFloat) {
    topk8_e256_softmax_kernel<float><<<M, 32, 0, stream>>>(
        logits.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>());
  } else {
    TORCH_CHECK(false, "topk8_e256_softmax supports fp16 or fp32 logits");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 2-warp (64-thread) ZERO-__syncthreads, ZERO-SMEM Fused TopK-8 Softmax + Shared Expert SiLU*Mul!
// Warp 0 runs register-only TopK-8 on cols [0..256), Warp 1 runs SiLU(gate)*up on cols [256..256+2*I_s) in parallel!
__global__ void __launch_bounds__(64, 16)
topk8_e256_softmax_silu_mul_kernel(
    const __half* __restrict__ fused_out,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    __half* __restrict__ shared_inter,
    __half* __restrict__ shared_gate_out,
    int I_shared,
    int stride) {
  const int row = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const __half* row_ptr = fused_out + static_cast<int64_t>(row) * stride;

  if (warp == 1) {
    if (shared_gate_out != nullptr && lane == 0) {
      const float g_logit = __half2float(__ldg(row_ptr + 256 + 2 * I_shared));
      shared_gate_out[row] = __float2half_rn(1.0f / (1.0f + __expf(-g_logit)));
    }
    const __half* gu_ptr = row_ptr + 256;
    __half* si_row = shared_inter + static_cast<int64_t>(row) * I_shared;
    if ((I_shared & 3) == 0 && (reinterpret_cast<uintptr_t>(gu_ptr) & 7u) == 0u) {
      const int n_u2 = I_shared >> 2;
      const uint2* g_u2 = reinterpret_cast<const uint2*>(gu_ptr);
      const uint2* u_u2 = reinterpret_cast<const uint2*>(gu_ptr + I_shared);
      uint2* out_u2 = reinterpret_cast<uint2*>(si_row);
      for (int i = lane; i < n_u2; i += 32) {
        const uint2 gv = __ldg(g_u2 + i);
        const uint2 uv = __ldg(u_u2 + i);
        const __half2* gh = reinterpret_cast<const __half2*>(&gv);
        const __half2* uh = reinterpret_cast<const __half2*>(&uv);
        uint2 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float2 fg = __half22float2(gh[j]);
          const float2 fu = __half22float2(uh[j]);
          oh[j] = __floats2half2_rn(
              (fg.x / (1.0f + __expf(-fg.x))) * fu.x,
              (fg.y / (1.0f + __expf(-fg.y))) * fu.y);
        }
        out_u2[i] = ov;
      }
    } else {
      for (int c = lane; c < I_shared; c += 32) {
        const float g = __half2float(__ldg(gu_ptr + c));
        const float u = __half2float(__ldg(gu_ptr + I_shared + c));
        si_row[c] = __float2half_rn((g / (1.0f + __expf(-g))) * u);
      }
    }
    return;
  }

  // Warp 0: register-only TopK-8 on cols [0..256)
  float vals[8];
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f = __half22float2(h2[j]);
    vals[j * 2] = f.x;
    vals[j * 2 + 1] = f.y;
  }

  int32_t* out_ids = topk_ids + static_cast<int64_t>(row) * 8;
  float* out_w = topk_weights + static_cast<int64_t>(row) * 8;
  float my_sel_val = 0.0f;

  // Compute each lane's initial local max ONCE; only the winning lane rescans!
  float my_bv = vals[0];
  int my_bj = 0;
#pragma unroll
  for (int j = 1; j < 8; ++j) {
    if (vals[j] > my_bv) {
      my_bv = vals[j];
      my_bj = j;
    }
  }

#pragma unroll
  for (int pick = 0; pick < 8; ++pick) {
    float bv = my_bv;
    int bid = (lane << 3) + my_bj;
    warp_argmax_f32(bv, bid);
    // warp_argmax_f32 uses __shfl_xor_sync, so all 32 lanes already hold (bv, bid)!
    if (lane == pick) {
      my_sel_val = bv;
      out_ids[pick] = bid;
    }
    if ((bid >> 3) == lane) {
      const int bj = bid & 7;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j == bj) vals[j] = -3.402823466e+38f;
      }
      if (pick < 7) {
        my_bv = vals[0];
        my_bj = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (vals[j] > my_bv) {
            my_bv = vals[j];
            my_bj = j;
          }
        }
      }
    }
  }

  if (lane < 8) {
    const float max_v = __shfl_sync(0xffu, my_sel_val, 0);
    float w = __expf(my_sel_val - max_v);
    float sum_w = w;
    sum_w += __shfl_xor_sync(0xffu, sum_w, 4);
    sum_w += __shfl_xor_sync(0xffu, sum_w, 2);
    sum_w += __shfl_xor_sync(0xffu, sum_w, 1);
    out_w[lane] = w / sum_w;
  }
}

void topk8_e256_softmax_silu_mul(
    torch::Tensor fused_out,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor shared_inter) {
  TORCH_CHECK(fused_out.is_cuda() && fused_out.dim() == 2 &&
              fused_out.scalar_type() == at::kHalf,
              "topk8_e256_softmax_silu_mul requires 2D CUDA fp16 fused_out");
  const int M = static_cast<int>(fused_out.size(0));
  const int I_shared = static_cast<int>(shared_inter.size(1));
  TORCH_CHECK(fused_out.size(1) == 256 + 2 * I_shared, "fused_out width mismatch");
  TORCH_CHECK((I_shared & 3) == 0, "I_shared must be multiple of 4 for 16B alignment");
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream(fused_out.device().index()).stream();
  topk8_e256_softmax_silu_mul_kernel<<<M, 64, 0, stream>>>(
      reinterpret_cast<const __half*>(fused_out.data_ptr<at::Half>()),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(shared_inter.data_ptr<at::Half>()),
      nullptr,
      I_shared,
      static_cast<int>(fused_out.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Single-CTA (512 threads = 16 warps) Fused Zero-Spill TopK-8 Softmax +
// Shared Expert SiLU*Mul + Shared Gate + sort_routes_v4<8> for M <= 64, E=256!
// Eliminates separate sort_routes_v4_kernel launch AND global topk_ids roundtrip!
__global__ void __launch_bounds__(512, 2)
topk8_e256_softmax_silu_mul_sort_v4_kernel(
    const __half* __restrict__ fused_out,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    __half* __restrict__ shared_inter,
    __half* __restrict__ shared_gate_out,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int M,
    int I_shared,
    int stride) {
  __shared__ int counts[256];
  __shared__ int tile_off[256];
  __shared__ int write_cur[256];
  __shared__ int warp_sums[8];
  __shared__ int s_ids[512];
  __shared__ int s_total_tiles;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < 256) {
    counts[tid] = 0;
    write_cur[tid] = 0;
  }
  __syncthreads();

  for (int row = warp; row < M; row += 16) {
    const __half* row_ptr = fused_out + static_cast<int64_t>(row) * stride;

    // Register-only zero-spill TopK-8 on cols [0..256)
    float vals[8];
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      vals[j * 2] = f.x;
      vals[j * 2 + 1] = f.y;
    }

    int32_t* out_ids = topk_ids + static_cast<int64_t>(row) * 8;
    float* out_w = topk_weights + static_cast<int64_t>(row) * 8;
    float my_sel_val = 0.0f;

    float my_bv = vals[0];
    int my_bj = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
      if (vals[j] > my_bv) {
        my_bv = vals[j];
        my_bj = j;
      }
    }

#pragma unroll
    for (int pick = 0; pick < 8; ++pick) {
      float bv = my_bv;
      int bid = (lane << 3) + my_bj;
      warp_argmax_f32(bv, bid);
      if (lane == pick) {
        my_sel_val = bv;
        out_ids[pick] = bid;
        s_ids[row * 8 + pick] = bid;
        atomicAdd(&counts[bid], 1);
      }
      if ((bid >> 3) == lane) {
        const int bj = bid & 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j == bj) vals[j] = -3.402823466e+38f;
        }
        if (pick < 7) {
          my_bv = vals[0];
          my_bj = 0;
#pragma unroll
          for (int j = 1; j < 8; ++j) {
            if (vals[j] > my_bv) {
              my_bv = vals[j];
              my_bj = j;
            }
          }
        }
      }
    }

    if (lane < 8) {
      const float max_v = __shfl_sync(0xffu, my_sel_val, 0);
      float w = __expf(my_sel_val - max_v);
      float sum_w = w;
      sum_w += __shfl_xor_sync(0xffu, sum_w, 4);
      sum_w += __shfl_xor_sync(0xffu, sum_w, 2);
      sum_w += __shfl_xor_sync(0xffu, sum_w, 1);
      out_w[lane] = w / sum_w;
    }

    // Shared expert SiLU*Mul + optional gate in the same warp!
    if (shared_gate_out != nullptr && lane == 0) {
      const float g_logit = __half2float(__ldg(row_ptr + 256 + 2 * I_shared));
      shared_gate_out[row] = __float2half_rn(1.0f / (1.0f + __expf(-g_logit)));
    }
    const __half* gu_ptr = row_ptr + 256;
    __half* si_row = shared_inter + static_cast<int64_t>(row) * I_shared;
    const int n_u2 = I_shared >> 2;
    const uint2* g_u2 = reinterpret_cast<const uint2*>(gu_ptr);
    const uint2* u_u2 = reinterpret_cast<const uint2*>(gu_ptr + I_shared);
    uint2* out_u2 = reinterpret_cast<uint2*>(si_row);
    for (int i = lane; i < n_u2; i += 32) {
      const uint2 gv = __ldg(g_u2 + i);
      const uint2 uv = __ldg(u_u2 + i);
      const __half2* gh = reinterpret_cast<const __half2*>(&gv);
      const __half2* uh = reinterpret_cast<const __half2*>(&uv);
      uint2 ov;
      __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 fg = __half22float2(gh[j]);
        const float2 fu = __half22float2(uh[j]);
        oh[j] = __floats2half2_rn(
            (fg.x / (1.0f + __expf(-fg.x))) * fu.x,
            (fg.y / (1.0f + __expf(-fg.y))) * fu.y);
      }
      out_u2[i] = ov;
    }
  }
  __syncthreads();

  // Exact 256-bin prefix sum for BM=8 (only warps 0..7 active!)
  int nt = 0;
  int v = 0;
  if (tid < 256) {
    nt = (counts[tid] > 0) ? ((counts[tid] + 7) >> 3) : 0;
    v = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, v, d);
      if (lane >= d) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, ws, d);
      if (lane >= d) ws += n;
    }
    if (lane < 8) warp_sums[lane] = ws;
  }
  __syncthreads();
  int excl = 0;
  if (tid < 256) {
    excl = ((warp > 0) ? warp_sums[warp - 1] : 0) + v - nt;
    tile_off[tid] = excl;
  }
  if (tid == 255) {
    s_total_tiles = warp_sums[7];
    total_tiles_out[0] = s_total_tiles;
  }
  __syncthreads();

  const int total_slots = s_total_tiles * 8;
  int4 neg1 = make_int4(-1, -1, -1, -1);
  int4* sr4 = reinterpret_cast<int4*>(sorted_routes);
  for (int i = tid; i < (total_slots >> 2); i += 512) sr4[i] = neg1;
  if (tid < 256 && nt > 0) {
    for (int t = 0; t < nt; ++t) tile_experts[excl + t] = tid;
  }
  __syncthreads();

  const int num_routes = M * 8;
  if (tid < num_routes) {
    const int e = s_ids[tid];
    const int pos = atomicAdd(&write_cur[e], 1);
    sorted_routes[tile_off[e] * 8 + pos] = tid;
  }
}

void topk8_e256_softmax_silu_mul_sort_v4(
    torch::Tensor fused_out,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor shared_inter,
    c10::optional<torch::Tensor> shared_gate,
    torch::Tensor sorted_routes,
    torch::Tensor tile_experts,
    torch::Tensor total_tiles) {
  const int M = static_cast<int>(fused_out.size(0));
  const int stride = static_cast<int>(fused_out.size(1));
  const int I_shared = static_cast<int>(shared_inter.size(1));
  TORCH_CHECK(M >= 1 && M <= 64, "topk8_e256_softmax_silu_mul_sort_v4 requires 1 <= M <= 64");
  TORCH_CHECK((I_shared & 3) == 0 && (stride & 7) == 0, "alignment mismatch");
  auto stream = at::cuda::getCurrentCUDAStream(fused_out.device().index()).stream();
  __half* sg_ptr = shared_gate.has_value()
      ? reinterpret_cast<__half*>(shared_gate->data_ptr<at::Half>())
      : nullptr;
  topk8_e256_softmax_silu_mul_sort_v4_kernel<<<1, 512, 0, stream>>>(
      reinterpret_cast<const __half*>(fused_out.data_ptr<at::Half>()),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(shared_inter.data_ptr<at::Half>()),
      sg_ptr,
      sorted_routes.data_ptr<int32_t>(),
      tile_experts.data_ptr<int32_t>(),
      total_tiles.data_ptr<int32_t>(),
      M, I_shared, stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void topk8_e256_softmax_silu_mul_gate(
    torch::Tensor fused_out,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor shared_inter,
    torch::Tensor shared_gate) {
  TORCH_CHECK(fused_out.is_cuda() && fused_out.dim() == 2 &&
              fused_out.scalar_type() == at::kHalf,
              "topk8_e256_softmax_silu_mul_gate requires 2D CUDA fp16 fused_out");
  const int M = static_cast<int>(fused_out.size(0));
  const int stride = static_cast<int>(fused_out.size(1));
  const int I_shared = static_cast<int>(shared_inter.size(1));
  TORCH_CHECK(stride >= 256 + 2 * I_shared + 1 && (stride & 7) == 0,
              "fused_out width mismatch for fused gate");
  TORCH_CHECK((I_shared & 3) == 0, "I_shared must be multiple of 4 for 16B alignment");
  TORCH_CHECK(shared_gate.is_cuda() && shared_gate.scalar_type() == at::kHalf &&
              shared_gate.numel() == M && shared_gate.is_contiguous(),
              "shared_gate must be contiguous [M, 1] fp16");
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream(fused_out.device().index()).stream();
  topk8_e256_softmax_silu_mul_kernel<<<M, 64, 0, stream>>>(
      reinterpret_cast<const __half*>(fused_out.data_ptr<at::Half>()),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(shared_inter.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(shared_gate.data_ptr<at::Half>()),
      I_shared,
      stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused final_out[m, :] += sigmoid(dot(x[m, :], w_gate[0, :])) * shared_out[m, :]
// Replaces sm70_qwen_fusions::gate + tensor add_ (40 fewer launches/step, -0.22ms/step!).
__global__ void __launch_bounds__(256, 4)
shared_gate_add_inplace_kernel(
    __half* __restrict__ final_out,
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ shared_out,
    int H) {
  __shared__ float s_dot[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h_u4 = H >> 3;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * H);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_gate);

  float acc = 0.0f;
  for (int i = tid; i < h_u4; i += 256) {
    const uint4 xv = __ldg(x_u4 + i);
    const uint4 wv = __ldg(w_u4 + i);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fx = __half22float2(xh[j]);
      float2 fw = __half22float2(wh[j]);
      acc = fmaf(fx.x, fw.x, acc);
      acc = fmaf(fx.y, fw.y, acc);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) s_dot[warp] = acc;
  __syncthreads();

  if (tid == 0) {
    float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] +
                s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
    s_dot[0] = 1.0f / (1.0f + expf(-tot));
  }
  __syncthreads();
  const float sig = s_dot[0];

  uint4* f_u4 = reinterpret_cast<uint4*>(final_out + static_cast<int64_t>(m) * H);
  const uint4* s_u4 = reinterpret_cast<const uint4*>(shared_out + static_cast<int64_t>(m) * H);
  for (int i = tid; i < h_u4; i += 256) {
    const uint4 fv = f_u4[i];
    const uint4 sv = __ldg(s_u4 + i);
    const __half2* fh = reinterpret_cast<const __half2*>(&fv);
    const __half2* sh = reinterpret_cast<const __half2*>(&sv);
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 ff = __half22float2(fh[j]);
      float2 fs = __half22float2(sh[j]);
      oh[j] = __floats2half2_rn(fmaf(sig, fs.x, ff.x), fmaf(sig, fs.y, ff.y));
    }
    f_u4[i] = ov;
  }
}

void shared_gate_add_inplace(
    torch::Tensor final_out,
    torch::Tensor x,
    torch::Tensor w_gate,
    torch::Tensor shared_out) {
  TORCH_CHECK(final_out.is_cuda() && final_out.scalar_type() == at::kHalf &&
              final_out.dim() == 2 && (final_out.size(1) % 8 == 0),
              "shared_gate_add_inplace requires 2D CUDA fp16 [M, H] with H%8==0");
  const int M = static_cast<int>(final_out.size(0));
  const int H = static_cast<int>(final_out.size(1));
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream(final_out.device().index()).stream();
  shared_gate_add_inplace_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<__half*>(final_out.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(w_gate.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(shared_out.data_ptr<at::Half>()),
      H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// FUSED Shared Expert down_proj + sigmoid(x @ w_gate^T) + in-place add to final_out!
//   final_out[m, col] += sigmoid(dot(x[m], w_gate)) * dot(shared_inter[m], w_down[col])
//   Replaces shared_expert.down_proj + shared_gate_add_inplace (eliminates 40 GEMMs + 40 adds!)
//   Grid: (H / 32, ceil(M / 8)), Block: 256 threads (32 cols/CTA, up to 8 tokens/CTA).
// ============================================================================
__device__ __forceinline__ float sda_dot_u4_f16(uint4 a, uint4 b) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  __half2 p0 = __hmul2(ha[0], hb[0]);
  __half2 p1 = __hmul2(ha[1], hb[1]);
  p0 = __hfma2(ha[2], hb[2], p0);
  p1 = __hfma2(ha[3], hb[3], p1);
  float2 f0 = __half22float2(p0);
  float2 f1 = __half22float2(p1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

template <int K_U4>
__global__ void __launch_bounds__(256, 4)
shared_down_gate_add_inplace_kernel(
    __half* __restrict__ final_out,
    const __half* __restrict__ shared_inter,
    const __half* __restrict__ w_down,
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    int M, int H) {
  __shared__ uint4 s_si[8][K_U4];
  __shared__ float s_dot[8][8];
  __shared__ float s_sig[8];

  const int col_base = static_cast<int>(blockIdx.x) * 32;
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int bm = (M - m0 < 8) ? (M - m0) : 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h_u4 = H >> 3;

  // 1. Load shared_inter[m0..m0+bm-1, 0..I_s) into SMEM
  const uint4* si_u4 = reinterpret_cast<const uint4*>(shared_inter + static_cast<int64_t>(m0) * (K_U4 << 3));
  const int total_si = bm * K_U4;
  for (int i = tid; i < total_si; i += 256) {
    s_si[i / K_U4][i % K_U4] = __ldg(si_u4 + i);
  }

  // 2. Compute sigmoid(dot(x[m0+tm], w_gate)) for tm = 0..bm-1
  const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gate);
  const bool single_pass_h = (h_u4 == 256);
  if (single_pass_h) {
    const uint4 wgv = __ldg(wg_u4 + tid);
    for (int tm = 0; tm < bm; ++tm) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0 + tm) * H) + tid);
      float d = sda_dot_u4_f16(xv, wgv);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, off);
      }
      if (lane == 0) s_dot[tm][warp] = d;
    }
  } else {
    for (int tm = 0; tm < bm; ++tm) {
      const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0 + tm) * H);
      float d = 0.0f;
      for (int i = tid; i < h_u4; i += 256) {
        d += sda_dot_u4_f16(__ldg(x_u4 + i), __ldg(wg_u4 + i));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, off);
      }
      if (lane == 0) s_dot[tm][warp] = d;
    }
  }
  __syncthreads();

  if (tid < bm) {
    float tot = s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3] +
                s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7];
    s_sig[tid] = 1.0f / (1.0f + __expf(-tot));
  }
  __syncthreads();

  // 3. Each 8-thread subgroup computes 1 output col across all bm tokens (1 weight load for up to 8 tokens!)
  const int sub_grp = tid >> 3;  // 0..31
  const int sub_lane = tid & 7;  // 0..7
  const int col = col_base + sub_grp;
  if (col >= H) return;

  const uint4* wd_row = reinterpret_cast<const uint4*>(w_down + static_cast<int64_t>(col) * (K_U4 << 3));
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int c = sub_lane; c < K_U4; c += 8) {
    const uint4 wv = __ldcs(wd_row + c);
    if (bm == 8) {
#pragma unroll
      for (int tm = 0; tm < 8; ++tm) {
        acc[tm] += sda_dot_u4_f16(s_si[tm][c], wv);
      }
    } else {
      for (int tm = 0; tm < bm; ++tm) {
        acc[tm] += sda_dot_u4_f16(s_si[tm][c], wv);
      }
    }
  }

  for (int tm = 0; tm < bm; ++tm) {
    float v = acc[tm];
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    if (sub_lane == 0) {
      __half* dst = final_out + static_cast<int64_t>(m0 + tm) * H + col;
      *dst = __float2half_rn(fmaf(s_sig[tm], v, __half2float(*dst)));
    }
  }
}

#ifndef SM70_FP8_MMA_8N8K4
#define SM70_FP8_MMA_8N8K4(C, A0, A1, B0, B1)                                \
  asm volatile(                                                              \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                     \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                      \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                        \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),          \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                   \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#endif

// Volta hmma.884 Fused Shared Down + Gate + Add Inplace for M = 4..16, I_s = 128 or 256
// Grid: (H / 32, ceil(M / 8)), Block: 128 threads (4 warps, each warp splits K by 4).
template <int I_S, bool REDUCE_W2 = false>
__global__ void __launch_bounds__(128, 4)
shared_down_gate_add_inplace_hmma_kernel(
    __half* __restrict__ final_out,
    const __half* __restrict__ shared_inter,
    const __half* __restrict__ w_down,
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ pre_gate,
    const __half* __restrict__ w2_tmp,
    int M, int H) {
  static_assert(I_S == 128 || I_S == 256, "HMMA shared_down supports I_S=128 or 256");
  constexpr int kKTile = 64;
  constexpr int kKPad = kKTile + 8;     // 72
  constexpr int kXPad = I_S + 8;        // 136 or 264
  constexpr int kNumKT = I_S / kKTile;  // 2 or 4
  const int col_base = static_cast<int>(blockIdx.x) * 32;
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int bm = (M - m0 < 8) ? (M - m0) : 8;
  const int tid = threadIdx.x;          // 0..127
  const int warp = tid >> 5;            // 0..3
  const int lane = tid & 31;            // 0..31
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int h_u4 = H >> 3;

  __shared__ __half sX[8 * kXPad];
  __shared__ float s_sig[8];
  union SmemW {
    __half sW[32 * kKPad];
    float sRed[4 * 8 * 32];
  };
  __shared__ SmemW sw;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  // 1. Load precomputed sigmoid(x @ w_gate) if provided, else compute 1 warp per 2 tokens
  if (pre_gate != nullptr) {
    if (tid < bm) s_sig[tid] = __half2float(__ldg(pre_gate + m0 + tid));
  } else {
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gate);
    for (int tm = warp; tm < bm; tm += 4) {
      const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0 + tm) * H);
      float d = 0.0f;
      for (int i = lane; i < h_u4; i += 32) {
        d += sda_dot_u4_f16(__ldg(x_u4 + i), __ldg(wg_u4 + i));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, off);
      }
      if (lane == 0) {
        s_sig[tm] = 1.0f / (1.0f + __expf(-d));
      }
    }
  }

  // 2. Load shared_inter[m0..m0+bm-1, 0..I_S) into sX
  constexpr int kXTotalU4 = 8 * (I_S >> 3);
  const uint4* si_u4 = reinterpret_cast<const uint4*>(shared_inter + static_cast<int64_t>(m0) * I_S);
  for (int idx = tid; idx < kXTotalU4; idx += 128) {
    const int tm = idx / (I_S >> 3);
    const int cu = idx % (I_S >> 3);
    *reinterpret_cast<uint4*>(sX + tm * kXPad + cu * 8) =
        (tm < bm) ? __ldg(si_u4 + tm * (I_S >> 3) + cu) : z4;
  }

  // 3. Load W tile 0: [32, 64] = 256 uint4s -> 2 uint4s/thread
  const int w_col_u4 = tid & 7;
  const int w_row0 = tid >> 3;  // 0..15
  const uint4* w_ptr0 = reinterpret_cast<const uint4*>(w_down + static_cast<int64_t>(col_base + w_row0) * I_S) + w_col_u4;
  const uint4* w_ptr1 = reinterpret_cast<const uint4*>(w_down + static_cast<int64_t>(col_base + w_row0 + 16) * I_S) + w_col_u4;
  *reinterpret_cast<uint4*>(sw.sW + w_row0 * kKPad + w_col_u4 * 8) = __ldcs(w_ptr0);
  *reinterpret_cast<uint4*>(sw.sW + (w_row0 + 16) * kKPad + w_col_u4 * 8) = __ldcs(w_ptr1);
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int w_srow = qp * 8 + r;
  const int wk_k0 = warp * 16;

#pragma unroll
  for (int kt = 0; kt < kNumKT; ++kt) {
    uint4 rw0, rw1;
    if (kt + 1 < kNumKT) {
      const int next_u4 = (kt + 1) * 8;
      rw0 = __ldcs(w_ptr0 + next_u4);
      rw1 = __ldcs(w_ptr1 + next_u4);
    }
    const __half* ax_base = sX + r * kXPad + kt * kKTile + wk_k0;
    const __half* bx_base = sw.sW + w_srow * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 16; kk += 8) {
      const uint4 a01 = *reinterpret_cast<const uint4*>(ax_base + kk);
      const uint4 b01 = *reinterpret_cast<const uint4*>(bx_base + kk);
      SM70_FP8_MMA_8N8K4(c, a01.x, a01.y, b01.x, b01.y);
      SM70_FP8_MMA_8N8K4(c, a01.z, a01.w, b01.z, b01.w);
    }
    if (kt + 1 < kNumKT) {
      __syncthreads();
      *reinterpret_cast<uint4*>(sw.sW + w_row0 * kKPad + w_col_u4 * 8) = rw0;
      *reinterpret_cast<uint4*>(sw.sW + (w_row0 + 16) * kKPad + w_col_u4 * 8) = rw1;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lrow = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int lcol = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    sw.sRed[(warp * 8 + lrow) * 32 + lcol] = c[i];
  }
  __syncthreads();

  const int total_out = bm * 32;
  for (int idx = tid; idx < total_out; idx += 128) {
    const int tm = idx >> 5;
    const int lc = idx & 31;
    const float acc = sw.sRed[(0 * 8 + tm) * 32 + lc] +
                      sw.sRed[(1 * 8 + tm) * 32 + lc] +
                      sw.sRed[(2 * 8 + tm) * 32 + lc] +
                      sw.sRed[(3 * 8 + tm) * 32 + lc];
    __half* dst = final_out + static_cast<int64_t>(m0 + tm) * H + col_base + lc;
    if constexpr (REDUCE_W2) {
      const __half* w2_row = w2_tmp + static_cast<int64_t>(m0 + tm) * 8 * H + col_base + lc;
      float moe_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        moe_sum += __half2float(__ldg(w2_row + static_cast<int64_t>(k) * H));
      }
      *dst = __float2half_rn(fmaf(s_sig[tm], acc, moe_sum));
    } else {
      *dst = __float2half_rn(fmaf(s_sig[tm], acc, __half2float(*dst)));
    }
  }
}


void shared_down_gate_add_inplace(
    torch::Tensor final_out,
    torch::Tensor shared_inter,
    torch::Tensor w_down,
    torch::Tensor x,
    torch::Tensor w_gate,
    std::optional<torch::Tensor> pre_gate_opt = std::nullopt) {
  TORCH_CHECK(final_out.is_cuda() && final_out.scalar_type() == at::kHalf &&
              final_out.dim() == 2 && (final_out.size(1) % 32 == 0),
              "shared_down_gate_add_inplace requires 2D CUDA fp16 [M, H] with H%32==0");
  const int M = static_cast<int>(final_out.size(0));
  const int H = static_cast<int>(final_out.size(1));
  const int I_s = static_cast<int>(shared_inter.size(1));
  TORCH_CHECK(I_s == 128 || I_s == 160 || I_s == 256 || I_s == 320 || I_s == 512,
              "shared_down_gate_add_inplace unsupported I_s");
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream(final_out.device().index()).stream();
  auto* fo = reinterpret_cast<__half*>(final_out.data_ptr<at::Half>());
  const auto* si = reinterpret_cast<const __half*>(shared_inter.data_ptr<at::Half>());
  const auto* wd = reinterpret_cast<const __half*>(w_down.data_ptr<at::Half>());
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* wg = reinterpret_cast<const __half*>(w_gate.data_ptr<at::Half>());
  const __half* pg = (pre_gate_opt.has_value() && pre_gate_opt->defined() && pre_gate_opt->numel() >= M)
      ? reinterpret_cast<const __half*>(pre_gate_opt->data_ptr<at::Half>())
      : nullptr;
  dim3 grid((H + 31) / 32, (M + 7) / 8);
  if (M >= 4 && I_s == 128)      shared_down_gate_add_inplace_hmma_kernel<128, false><<<grid, 128, 0, stream>>>(fo, si, wd, xp, wg, pg, nullptr, M, H);
  else if (M >= 4 && I_s == 256) shared_down_gate_add_inplace_hmma_kernel<256, false><<<grid, 128, 0, stream>>>(fo, si, wd, xp, wg, pg, nullptr, M, H);
  else if (I_s == 128) shared_down_gate_add_inplace_kernel<16><<<grid, 256, 0, stream>>>(fo, si, wd, xp, wg, M, H);
  else if (I_s == 160) shared_down_gate_add_inplace_kernel<20><<<grid, 256, 0, stream>>>(fo, si, wd, xp, wg, M, H);
  else if (I_s == 256) shared_down_gate_add_inplace_kernel<32><<<grid, 256, 0, stream>>>(fo, si, wd, xp, wg, M, H);
  else if (I_s == 320) shared_down_gate_add_inplace_kernel<40><<<grid, 256, 0, stream>>>(fo, si, wd, xp, wg, M, H);
  else                 shared_down_gate_add_inplace_kernel<64><<<grid, 256, 0, stream>>>(fo, si, wd, xp, wg, M, H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_down_gate_reduce_w2_f16(
    torch::Tensor final_out,
    torch::Tensor w2_tmp,
    torch::Tensor shared_inter,
    torch::Tensor w_down,
    torch::Tensor x,
    torch::Tensor w_gate,
    std::optional<torch::Tensor> pre_gate_opt = std::nullopt) {
  TORCH_CHECK(final_out.is_cuda() && final_out.scalar_type() == at::kHalf &&
              final_out.dim() == 2 && (final_out.size(1) % 32) == 0,
              "shared_down_gate_reduce_w2_f16 requires 2D CUDA fp16 [M, H] with H%32==0");
  const int M = static_cast<int>(final_out.size(0));
  const int H = static_cast<int>(final_out.size(1));
  const int I_s = static_cast<int>(shared_inter.size(1));
  TORCH_CHECK(I_s == 128 || I_s == 256, "shared_down_gate_reduce_w2_f16 requires I_s in {128, 256}");
  if (M == 0) return;
  c10::cuda::CUDAGuard guard(final_out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  __half* fo = reinterpret_cast<__half*>(final_out.data_ptr<at::Half>());
  const __half* wt = reinterpret_cast<const __half*>(w2_tmp.data_ptr<at::Half>());
  const __half* si = reinterpret_cast<const __half*>(shared_inter.data_ptr<at::Half>());
  const __half* wd = reinterpret_cast<const __half*>(w_down.data_ptr<at::Half>());
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* wg = reinterpret_cast<const __half*>(w_gate.data_ptr<at::Half>());
  const __half* pg = (pre_gate_opt.has_value() && pre_gate_opt->defined() && pre_gate_opt->numel() >= M)
      ? reinterpret_cast<const __half*>(pre_gate_opt->data_ptr<at::Half>())
      : nullptr;
  dim3 grid(H >> 5, (M + 7) >> 3);
  if (I_s == 128) shared_down_gate_add_inplace_hmma_kernel<128, true><<<grid, 128, 0, stream>>>(fo, si, wd, xp, wg, pg, wt, M, H);
  else            shared_down_gate_add_inplace_hmma_kernel<256, true><<<grid, 128, 0, stream>>>(fo, si, wd, xp, wg, pg, wt, M, H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// High-SM-Occupancy M<=2 W2 Decode Kernel (64 CTAs on V100 instead of 32!)
//   Grid = (H / 32, M), Block = 128 (4 warps = 8 half-warps = 1 half-warp/expert).
//   Each half-warp loads 4 r4 x 4 qw x 8B = 128B (exact coalesced L2 lines),
//   ZERO atomics, ZERO extra epilogue kernel!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
fp8_decode_w2_reduce_h32_kernel(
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

  const int nt32 = blockIdx.x;
  const int nt = nt32 >> 1;
  const int half_qw = (nt32 & 1) << 2;  // 0 or 4
  const int tok = blockIdx.y;
  const int tid = threadIdx.x;
  const int hw_id = tid >> 4;           // 0..7 (8 half-warps)
  const int h_lane = tid & 15;          // 0..15
  const int qw_loc = h_lane & 3;        // 0..3
  const int qw = half_qw + qw_loc;      // 0..7
  const int r4 = h_lane >> 2;           // 0..3

  const int num_nt = H >> 6;
  const int num_g = I >> 5;
  const int num_kb = I >> 7;
  const int num_nb = H >> 7;
  const int nb = nt >> 1;

  const int total_u4 = (top_k * I) >> 3;
  const uint4* in_u4 = reinterpret_cast<const uint4*>(
      inter + static_cast<int64_t>(tok) * top_k * I);
  uint4* si_u4 = reinterpret_cast<uint4*>(s_inter);
  for (int i = tid; i < total_u4; i += 128) {
    si_u4[i] = __ldg(in_u4 + i);
  }
  __syncthreads();

  float acc_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int rk = hw_id; rk < top_k; rk += 8) {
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
        const uint2 w = __ldg(qp_g + rr * 8);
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

  // Reduce across r4 = 0..3 within each 16-lane half-warp (stride 8 then 4).
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 8, 16);
    acc_f[i] += __shfl_down_sync(0xffffffffu, acc_f[i], 4, 16);
  }

  if (r4 == 0) {
    float* dst_s = s_part + hw_id * 32 + qw_loc * 8;
    *reinterpret_cast<float4*>(dst_s)     = make_float4(acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
    *reinterpret_cast<float4*>(dst_s + 4) = make_float4(acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
  }
  __syncthreads();

  if (tid < 32) {
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      sum += s_part[h * 32 + tid];
    }
    out[static_cast<int64_t>(tok) * H + nt32 * 32 + tid] = __float2half_rn(sum);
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


// =========================================================================
// V4B Fast Grouped Prefill & Medium-Batch Decode (BM=8/16/32/64, ZERO-ATOMIC W2)
// =========================================================================
template <int BLOCK_M>
__global__ void sort_routes_v4_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int32_t* __restrict__ inv_perm,
    int num_routes,
    int num_experts) {
  __shared__ int counts[512];
  __shared__ int tile_off[512];
  __shared__ int write_cur[512];
  __shared__ int warp_sums[16];
  __shared__ int s_total_tiles;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < num_experts) {
    counts[tid] = 0;
    write_cur[tid] = 0;
  }
  __syncthreads();

  for (int i = tid; i < num_routes; i += 512) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  int nt = (tid < num_experts && counts[tid] > 0) ? ((counts[tid] + BLOCK_M - 1) / BLOCK_M) : 0;
  int v = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += n;
  }
  if (lane == 31) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 16) ? warp_sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, ws, d);
      if (lane >= d) ws += n;
    }
    if (lane < 16) warp_sums[lane] = ws;
  }
  __syncthreads();
  int excl = ((warp > 0) ? warp_sums[warp - 1] : 0) + v - nt;
  if (tid < num_experts) tile_off[tid] = excl;
  if (tid == 511) {
    s_total_tiles = warp_sums[15];
    total_tiles_out[0] = s_total_tiles;
  }
  __syncthreads();

  const int total_slots = s_total_tiles * BLOCK_M;
  int4 neg1 = make_int4(-1, -1, -1, -1);
  int4* sr4 = reinterpret_cast<int4*>(sorted_routes);
  for (int i = tid; i < (total_slots >> 2); i += 512) sr4[i] = neg1;
  if (tid < num_experts && nt > 0) {
    for (int t = 0; t < nt; ++t) tile_experts[excl + t] = tid;
  }
  __syncthreads();

  for (int i = tid; i < num_routes; i += 512) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&write_cur[e], 1);
      const int dst_slot = tile_off[e] * BLOCK_M + pos;
      sorted_routes[dst_slot] = i;
      if (inv_perm != nullptr) inv_perm[i] = dst_slot;
    }
  }
}


// =========================================================================
// 64-CTA Parallel Bucket Sort for Prefill MoE (num_routes >= 4096, E <= 512)
// Replaces single-CTA sort_routes_v4_kernel (118us -> ~15us = -4.1ms/chunk!)
// =========================================================================
constexpr int kParSortCTAs = 64;

__global__ void sort_routes_v5_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ block_counts,  // [kParSortCTAs, 512]
    int num_routes,
    int num_experts) {
  __shared__ int s_cnt[512];
  const int tid = threadIdx.x;
  for (int e = tid; e < num_experts; e += 256) s_cnt[e] = 0;
  __syncthreads();

  const int chunk = (num_routes + kParSortCTAs - 1) / kParSortCTAs;
  const int lo = blockIdx.x * chunk;
  const int hi = min(num_routes, lo + chunk);
  for (int i = lo + tid; i < hi; i += 256) {
    const int e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int32_t* dst = block_counts + blockIdx.x * 512;
  for (int e = tid; e < num_experts; e += 256) dst[e] = s_cnt[e];
}

template <int BLOCK_M>
__global__ void sort_routes_v5_scan_kernel(
    int32_t* __restrict__ block_counts,  // in: [kParSortCTAs, 512], out: per-block exclusive offsets
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int num_experts) {
  __shared__ int warp_sums[16];
  const int tid = threadIdx.x;  // 0..511 (1 thread per expert!)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int total_e = 0;
  if (tid < num_experts) {
#pragma unroll 4
    for (int b = 0; b < kParSortCTAs; ++b) {
      int c = block_counts[b * 512 + tid];
      block_counts[b * 512 + tid] = total_e;
      total_e += c;
    }
  }
  const int nt = (tid < num_experts && total_e > 0) ? ((total_e + BLOCK_M - 1) / BLOCK_M) : 0;

  int v = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += n;
  }
  if (lane == 31) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 16) ? warp_sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, ws, d);
      if (lane >= d) ws += n;
    }
    if (lane < 16) warp_sums[lane] = ws;
  }
  __syncthreads();

  const int excl = ((warp > 0) ? warp_sums[warp - 1] : 0) + v - nt;
  if (tid == 511) total_tiles_out[0] = warp_sums[15];
  if (tid < num_experts) {
    const int base_slot = excl * BLOCK_M;
#pragma unroll 4
    for (int b = 0; b < kParSortCTAs; ++b) {
      block_counts[b * 512 + tid] += base_slot;
    }
    for (int t = 0; t < nt; ++t) tile_experts[excl + t] = tid;
    const int pad_end = nt * BLOCK_M;
    for (int p = total_e; p < pad_end; ++p) {
      sorted_routes[base_slot + p] = -1;
    }
  }
}

__global__ void sort_routes_v5_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ inv_perm,
    int num_routes,
    int num_experts) {
  __shared__ int s_cur[512];
  const int tid = threadIdx.x;
  const int32_t* src = block_offsets + blockIdx.x * 512;
  for (int e = tid; e < num_experts; e += 256) s_cur[e] = src[e];
  __syncthreads();

  const int chunk = (num_routes + kParSortCTAs - 1) / kParSortCTAs;
  const int lo = blockIdx.x * chunk;
  const int hi = min(num_routes, lo + chunk);
  for (int i = lo + tid; i < hi; i += 256) {
    const int e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      const int dst_slot = atomicAdd(&s_cur[e], 1);
      sorted_routes[dst_slot] = i;
      if (inv_perm != nullptr) inv_perm[i] = dst_slot;
    }
  }
}

constexpr int kV4AStride = 40;

template <int BM>
union alignas(128) V4BSmem {
  struct {
    alignas(16) __half a[2][BM * kV4AStride];
    alignas(16) uint2 bq[2][512];
  } gemm;
  alignas(16) __half epilogue[BM * 128];
};

template <int BM, int NTHREADS, int OUT_MODE, bool SINGLE_KB>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS == 256 ? 2 : (NTHREADS == 128 ? 4 : 8)))
fp8_hmma_v4b_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int E_local, int N, int K, int top_k,
    int n_tile_offset, int out_stride) {
  constexpr int kWarps = NTHREADS / 32;
  constexpr int kNWarps = 2;
  constexpr int kMWarps = kWarps / kNWarps;
  constexpr int kMB = BM / (kMWarps * 8);

  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;
  const int nt0 = blockIdx.x * kNWarps + n_tile_offset;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = qp + (hi16 ? 4 : 0);

  __shared__ V4BSmem<BM> sm;
  __shared__ int s_routes[BM];
  if (tid < BM) s_routes[tid] = sorted_routes[m_tile * BM + tid];
  __syncthreads();

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const int num_nt = N >> 6;
  const int num_nb = N >> 7;
  const int my_nt = nt0 + wn;
  const bool my_nt_valid = (my_nt < num_nt);

  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * num_nt * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb * num_kb;

  constexpr int kARowsPerStep = NTHREADS / 4;
  constexpr int kAIters = (BM + kARowsPerStep - 1) / kARowsPerStep;
  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) << 3;
  const __half* A_ptrs[kAIters];
#pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    int rr = a_r0 + it * kARowsPerStep;
    A_ptrs[it] = nullptr;
    if (rr < BM) {
      int rt = s_routes[rr];
      if (rt >= 0) {
        int row = (OUT_MODE == 0) ? (rt / top_k) : rt;
        A_ptrs[it] = A + static_cast<int64_t>(row) * K + a_c;
      }
    }
  }

  constexpr int kBU4Total = 256;
  constexpr int kBIters = (kBU4Total + NTHREADS - 1) / NTHREADS;
  auto load_bq = [&](int k32, uint4 (&bv)[kBIters]) {
    const uint2* base = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256 + nt0 * 256;
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      int idx = tid + it * NTHREADS;
      int sub_nt = idx >> 7;
      int off = idx & 127;
      bv[it] = ((nt0 + sub_nt) < num_nt)
          ? __ldg(reinterpret_cast<const uint4*>(base + sub_nt * 256) + off)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_bq = [&](int st, const uint4 (&bv)[kBIters]) {
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      int idx = tid + it * NTHREADS;
      reinterpret_cast<uint4*>(sm.gemm.bq[st])[idx] = bv[it];
    }
  };

  float tot_acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

  const int my_nb0 = (OUT_MODE == 0) ? (my_nt >> 2) : (my_nt >> 1);
  const int my_nb1 = (OUT_MODE == 0) ? ((N >> 8) + (my_nt >> 2)) : (my_nt >> 1);
  const int warp_m = wm * (kMB * 8);
  const int warp_n = wn * 64;

#pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    int rr = a_r0 + it * kARowsPerStep;
    if (rr < BM) {
      *reinterpret_cast<uint4*>(sm.gemm.a[0] + rr * kV4AStride + a_c) =
          A_ptrs[it] ? __ldg(reinterpret_cast<const uint4*>(A_ptrs[it])) : make_uint4(0, 0, 0, 0);
    }
  }
  {
    uint4 bv[kBIters];
    load_bq(0, bv);
    store_bq(0, bv);
  }
  __syncthreads();

  if constexpr (SINGLE_KB) {
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      const int nxt_k32 = k32 + 1;
      uint4 pa[kAIters];
      uint4 pb[kBIters];
      if (nxt_k32 < 4) {
#pragma unroll
        for (int it = 0; it < kAIters; ++it)
          pa[it] = A_ptrs[it] ? __ldg(reinterpret_cast<const uint4*>(A_ptrs[it] + nxt_k32 * 32)) : make_uint4(0, 0, 0, 0);
        load_bq(nxt_k32, pb);
      }
      if (my_nt_valid) {
        const __half* sa[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) sa[mb] = sm.gemm.a[st] + (warp_m + mb * 8 + rA) * kV4AStride;
        const uint2* bq_t = sm.gemm.bq[st] + wn * 256;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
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
          for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
        }
      }
      if (nxt_k32 < 4) {
#pragma unroll
        for (int it = 0; it < kAIters; ++it) {
          int rr = a_r0 + it * kARowsPerStep;
          if (rr < BM) *reinterpret_cast<uint4*>(sm.gemm.a[nxt_st] + rr * kV4AStride + a_c) = pa[it];
        }
        store_bq(nxt_st, pb);
        __syncthreads();
      }
    }
    if (my_nt_valid) {
      const float s0 = __ldg(Sp_exp + my_nb0);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          tot_acc[mb][0][c] *= s0;
          tot_acc[mb][1][c] *= s0;
        }
    }
  } else {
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
        uint4 pa[kAIters];
        uint4 pb[kBIters];
        if (nxt_k32 < num_k32) {
#pragma unroll
          for (int it = 0; it < kAIters; ++it)
            pa[it] = A_ptrs[it] ? __ldg(reinterpret_cast<const uint4*>(A_ptrs[it] + nxt_k32 * 32)) : make_uint4(0, 0, 0, 0);
          load_bq(nxt_k32, pb);
        }
        if (my_nt_valid) {
          const __half* sa[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) sa[mb] = sm.gemm.a[st] + (warp_m + mb * 8 + rA) * kV4AStride;
          const uint2* bq_t = sm.gemm.bq[st] + wn * 256;
#pragma unroll
          for (int kk = 0; kk < 32; kk += 4) {
            uint2 av[kMB];
#pragma unroll
            for (int mb = 0; mb < kMB; ++mb) av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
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
            for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(blk_acc[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
#pragma unroll
            for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(blk_acc[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
          }
        }
        if (nxt_k32 < num_k32) {
#pragma unroll
          for (int it = 0; it < kAIters; ++it) {
            int rr = a_r0 + it * kARowsPerStep;
            if (rr < BM) *reinterpret_cast<uint4*>(sm.gemm.a[nxt_st] + rr * kV4AStride + a_c) = pa[it];
          }
          store_bq(nxt_st, pb);
          __syncthreads();
        }
      }
      if (my_nt_valid) {
        const float s0 = __ldg(Sp_exp + my_nb0 * num_kb + kb);
        const float s1 = (OUT_MODE == 0) ? __ldg(Sp_exp + my_nb1 * num_kb + kb) : s0;
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            tot_acc[mb][0][c] = fmaf(blk_acc[mb][0][c], s0, tot_acc[mb][0][c]);
            tot_acc[mb][1][c] = fmaf(blk_acc[mb][1][c], s1, tot_acc[mb][1][c]);
          }
      }
    }
  }

  __syncthreads();
  if constexpr (OUT_MODE == 0) {
    constexpr int kOutCols = 64;
    if (my_nt_valid) {
      const int sc = wn * 32 + base_col;
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        const int row0 = warp_m + mb * 8 + lr0;
        const int row1 = warp_m + mb * 8 + lr1;
        __half* sp0 = sm.epilogue + row0 * kOutCols;
        __half* sp1 = sm.epilogue + row1 * kOutCols;
        *reinterpret_cast<__half2*>(sp0 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][0], tot_acc[mb][1][0]), silu_mul_f32(tot_acc[mb][0][1], tot_acc[mb][1][1]));
        *reinterpret_cast<__half2*>(sp0 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][4], tot_acc[mb][1][4]), silu_mul_f32(tot_acc[mb][0][5], tot_acc[mb][1][5]));
        *reinterpret_cast<__half2*>(sp1 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][2], tot_acc[mb][1][2]), silu_mul_f32(tot_acc[mb][0][3], tot_acc[mb][1][3]));
        *reinterpret_cast<__half2*>(sp1 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][6], tot_acc[mb][1][6]), silu_mul_f32(tot_acc[mb][0][7], tot_acc[mb][1][7]));
      }
    }
    __syncthreads();
    const int col_u4 = tid & 7;
    const int row_base = tid >> 3;
    const int row_step = NTHREADS >> 3;
    const int I_out = N >> 1;
    const int out_col = nt0 * 32 + col_u4 * 8;
    if (out_col < I_out) {
      for (int rr = row_base; rr < BM; rr += row_step) {
        const int rt = s_routes[rr];
        if (rt >= 0) {
          *reinterpret_cast<uint4*>(C_out + static_cast<int64_t>(rt) * I_out + out_col) =
              *reinterpret_cast<const uint4*>(sm.epilogue + rr * kOutCols + col_u4 * 8);
        }
      }
    }
  } else {
    if (my_nt_valid) {
      const int sc0 = warp_n + base_col;
      const int sc1 = sc0 + 32;
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        const int row0 = warp_m + mb * 8 + lr0;
        const int row1 = warp_m + mb * 8 + lr1;
        const int r0 = s_routes[row0];
        const int r1 = s_routes[row1];
        if (r0 >= 0) {
          const float w = __ldg(topk_weights + r0);
          __half* sp = sm.epilogue + row0 * 128;
          *reinterpret_cast<__half2*>(sp + sc0)     = __floats2half2_rn(tot_acc[mb][0][0] * w, tot_acc[mb][0][1] * w);
          *reinterpret_cast<__half2*>(sp + sc0 + 4) = __floats2half2_rn(tot_acc[mb][0][4] * w, tot_acc[mb][0][5] * w);
          *reinterpret_cast<__half2*>(sp + sc1)     = __floats2half2_rn(tot_acc[mb][1][0] * w, tot_acc[mb][1][1] * w);
          *reinterpret_cast<__half2*>(sp + sc1 + 4) = __floats2half2_rn(tot_acc[mb][1][4] * w, tot_acc[mb][1][5] * w);
        }
        if (r1 >= 0) {
          const float w = __ldg(topk_weights + r1);
          __half* sp = sm.epilogue + row1 * 128;
          *reinterpret_cast<__half2*>(sp + sc0)     = __floats2half2_rn(tot_acc[mb][0][2] * w, tot_acc[mb][0][3] * w);
          *reinterpret_cast<__half2*>(sp + sc0 + 4) = __floats2half2_rn(tot_acc[mb][0][6] * w, tot_acc[mb][0][7] * w);
          *reinterpret_cast<__half2*>(sp + sc1)     = __floats2half2_rn(tot_acc[mb][1][2] * w, tot_acc[mb][1][3] * w);
          *reinterpret_cast<__half2*>(sp + sc1 + 4) = __floats2half2_rn(tot_acc[mb][1][6] * w, tot_acc[mb][1][7] * w);
        }
      }
    }
    __syncthreads();
    const int col_u4 = tid & 15;
    const int row_base = tid >> 4;
    const int row_step = NTHREADS >> 4;
    const int out_col = blockIdx.x * 128 + col_u4 * 8;
    if ((nt0 * 64 + col_u4 * 8) < N) {
      for (int rr = row_base; rr < BM; rr += row_step) {
        const int rt = s_routes[rr];
        if (rt >= 0) {
          *reinterpret_cast<uint4*>(C_out + static_cast<int64_t>(rt) * out_stride + out_col) =
              *reinterpret_cast<const uint4*>(sm.epilogue + rr * 128 + col_u4 * 8);
        }
      }
    }
  }
}

// =========================================================================
// =========================================================================
// V4c Decode-Optimized Volta HMMA Grouped Kernels (BM=8, Direct-LDG B_q):
//   - Eliminates V4b's 80us single-CTA K-loop bottleneck on w13 by splitting
//     K=2048 across KWARPS (4 or 8) independent warps with ZERO K-loop
//     __syncthreads() and direct 100%-coalesced __ldg() on B_q (0 B bq SMEM).
//   - On w2 (K=128), NWARPS (4 or 8) warps share ONE 2 KB s_A load per
//     256-512 output cols with ZERO K-loop barriers and __stcs streaming stores.
// =========================================================================
template <int KWARPS>
__global__ void __launch_bounds__(KWARPS * 32, (KWARPS == 8 ? 3 : 6))
fp8_hmma_v4c_w13_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ C_out,
    int E_local, int N, int K, int top_k) {
  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int nt = blockIdx.x;
  const int num_nt = N >> 6;
  if (nt >= num_nt) return;

  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = qp + (hi16 ? 4 : 0);

  __shared__ int s_routes[8];
  __shared__ int s_tok[8];
  union SmemV4cW13 {
    __half a[KWARPS][8][40];
    struct {
      float gate[KWARPS][8][32];
      float up[KWARPS][8][32];
    } red;
  };
  __shared__ SmemV4cW13 sm;

  if (tid < 8) {
    const int rt = sorted_routes[m_tile * 8 + tid];
    s_routes[tid] = rt;
    s_tok[tid] = (rt >= 0) ? (rt / top_k) : -1;
  }
  __syncthreads();

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const int num_nb = N >> 7;
  const int my_nb0 = nt >> 2;
  const int my_nb1 = (N >> 8) + (nt >> 2);

  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * num_nt * 256 + nt * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb * num_kb;

  const int load_r = lane >> 2;
  const int load_c = (lane & 3) << 3;
  const int tok_r = s_tok[load_r];
  const __half* a_row_ptr = (tok_r >= 0) ? (A + static_cast<int64_t>(tok_r) * K + load_c) : nullptr;
  const int b_lane_off = kB * 8 + qword_lane;

  float tot_acc[2][8];
#pragma unroll
  for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
    for (int c = 0; c < 8; ++c) tot_acc[nb_i][c] = 0.0f;

  for (int kb = wk; kb < num_kb; kb += KWARPS) {
    float blk_acc[2][8];
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) blk_acc[nb_i][c] = 0.0f;

    uint4 a_next = a_row_ptr
        ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + static_cast<int64_t>(kb * 4) * 32))
        : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int sub_g = 0; sub_g < 4; ++sub_g) {
      const int k32 = kb * 4 + sub_g;
      *reinterpret_cast<uint4*>(sm.a[wk][load_r] + load_c) = a_next;
      __syncwarp();
      if (sub_g + 1 < 4) {
        a_next = a_row_ptr
            ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + static_cast<int64_t>(k32 + 1) * 32))
            : make_uint4(0u, 0u, 0u, 0u);
      }

      const __half* sa = sm.a[wk][rA];
      const uint2* bq_k32 = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256;
      uint2 b_cur = __ldg(bq_k32 + b_lane_off);

#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        uint2 b_nxt;
        if (kk + 4 < 32) {
          b_nxt = __ldg(bq_k32 + (kk + 4) * 8 + b_lane_off);
        }
        const uint2 av = *reinterpret_cast<const uint2*>(sa + kk);
        __half2 val[4];
        dequant_fp8x8_s256(b_cur, val);
        const unsigned u0 = *reinterpret_cast<const unsigned*>(&val[0]);
        const unsigned u1 = *reinterpret_cast<const unsigned*>(&val[1]);
        const unsigned u2 = *reinterpret_cast<const unsigned*>(&val[2]);
        const unsigned u3 = *reinterpret_cast<const unsigned*>(&val[3]);
        const unsigned x0 = __shfl_xor_sync(0xffffffffu, hi16 ? u0 : u2, 16);
        const unsigned x1 = __shfl_xor_sync(0xffffffffu, hi16 ? u1 : u3, 16);
        const unsigned b0_0 = hi16 ? x0 : u0, b0_1 = hi16 ? x1 : u1;
        const unsigned b1_0 = hi16 ? u2 : x0, b1_1 = hi16 ? u3 : x1;
        SM70_HMMA_RR(blk_acc[0], av.x, av.y, b0_0, b0_1);
        SM70_HMMA_RR(blk_acc[1], av.x, av.y, b1_0, b1_1);
        b_cur = b_nxt;
      }
      __syncwarp();
    }

    const float s0 = __ldg(Sp_exp + my_nb0 * num_kb + kb);
    const float s1 = __ldg(Sp_exp + my_nb1 * num_kb + kb);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      tot_acc[0][c] = fmaf(blk_acc[0][c], s0, tot_acc[0][c]);
      tot_acc[1][c] = fmaf(blk_acc[1][c], s1, tot_acc[1][c]);
    }
  }

  __syncthreads();
  sm.red.gate[wk][lr0][base_col]     = tot_acc[0][0];
  sm.red.gate[wk][lr0][base_col + 1] = tot_acc[0][1];
  sm.red.gate[wk][lr0][base_col + 4] = tot_acc[0][4];
  sm.red.gate[wk][lr0][base_col + 5] = tot_acc[0][5];
  sm.red.gate[wk][lr1][base_col]     = tot_acc[0][2];
  sm.red.gate[wk][lr1][base_col + 1] = tot_acc[0][3];
  sm.red.gate[wk][lr1][base_col + 4] = tot_acc[0][6];
  sm.red.gate[wk][lr1][base_col + 5] = tot_acc[0][7];

  sm.red.up[wk][lr0][base_col]       = tot_acc[1][0];
  sm.red.up[wk][lr0][base_col + 1]   = tot_acc[1][1];
  sm.red.up[wk][lr0][base_col + 4]   = tot_acc[1][4];
  sm.red.up[wk][lr0][base_col + 5]   = tot_acc[1][5];
  sm.red.up[wk][lr1][base_col]       = tot_acc[1][2];
  sm.red.up[wk][lr1][base_col + 1]   = tot_acc[1][3];
  sm.red.up[wk][lr1][base_col + 4]   = tot_acc[1][6];
  sm.red.up[wk][lr1][base_col + 5]   = tot_acc[1][7];
  __syncthreads();

  const int I_out = N >> 1;
  const int out_col_base = nt * 32;
  for (int idx = tid; idx < 256; idx += KWARPS * 32) {
    const int rr = idx >> 5;
    const int col = idx & 31;
    const int rt = s_routes[rr];
    if (rt >= 0) {
      float g = 0.0f, u = 0.0f;
#pragma unroll
      for (int w = 0; w < KWARPS; ++w) {
        g += sm.red.gate[w][rr][col];
        u += sm.red.up[w][rr][col];
      }
      C_out[static_cast<int64_t>(rt) * I_out + out_col_base + col] =
          __float2half_rn(silu_mul_f32(g, u));
    }
  }
}

// Specialized KWARPS=16 (512 threads, 64 regs, 0 stack, 16 KB SMEM) w13 kernel for H=2048 (num_kb=16):
// Every warp handles exactly 1 K-block (kb = wk), eliminating tot_acc[2][8] and reducing in 2 16KB phases.
template <int PREFETCH2>
__global__ void __launch_bounds__(512, 2)
fp8_hmma_v4c_w13_k16_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ C_out,
    int E_local, int N, int K, int top_k) {
  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int nt = blockIdx.x;
  const int num_nt = N >> 6;
  if (nt >= num_nt) return;

  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = qp + (hi16 ? 4 : 0);

  __shared__ int s_routes[8];
  __shared__ int s_tok[8];
  union SmemV4cW13K16 {
    __half a[16][8][40];
    float red[16][8][32];
  };
  __shared__ SmemV4cW13K16 sm;

  if (tid < 8) {
    const int rt = sorted_routes[m_tile * 8 + tid];
    s_routes[tid] = rt;
    s_tok[tid] = (rt >= 0) ? (rt / top_k) : -1;
  }
  __syncthreads();

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const int num_nb = N >> 7;
  const int my_nb0 = nt >> 2;
  const int my_nb1 = (N >> 8) + (nt >> 2);

  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * num_nt * 256 + nt * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb * num_kb;

  const int load_r = lane >> 2;
  const int load_c = (lane & 3) << 3;
  const int tok_r = s_tok[load_r];
  const __half* a_row_ptr = (tok_r >= 0) ? (A + static_cast<int64_t>(tok_r) * K + load_c) : nullptr;
  const int b_lane_off = kB * 8 + qword_lane;

  float blk_acc[2][8];
#pragma unroll
  for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
    for (int c = 0; c < 8; ++c) blk_acc[nb_i][c] = 0.0f;

  const int kb = wk;
  uint4 a_next = a_row_ptr
      ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + static_cast<int64_t>(kb * 4) * 32))
      : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (int sub_g = 0; sub_g < 4; ++sub_g) {
    const int k32 = kb * 4 + sub_g;
    *reinterpret_cast<uint4*>(sm.a[wk][load_r] + load_c) = a_next;
    __syncwarp();
    if (sub_g + 1 < 4) {
      a_next = a_row_ptr
          ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + static_cast<int64_t>(k32 + 1) * 32))
          : make_uint4(0u, 0u, 0u, 0u);
    }

    const __half* sa = sm.a[wk][rA];
    const uint2* bq_k32 = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256;
    uint2 b_cur = __ldg(bq_k32 + b_lane_off);
    uint2 b_nxt = PREFETCH2 ? __ldg(bq_k32 + 32 + b_lane_off) : make_uint2(0u, 0u);

#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      uint2 b_fetch;
      if constexpr (PREFETCH2) {
        if (kk + 8 < 32) {
          b_fetch = __ldg(bq_k32 + (kk + 8) * 8 + b_lane_off);
        }
      } else {
        if (kk + 4 < 32) {
          b_fetch = __ldg(bq_k32 + (kk + 4) * 8 + b_lane_off);
        }
      }
      const uint2 av = *reinterpret_cast<const uint2*>(sa + kk);
      __half2 val[4];
      dequant_fp8x8_s256(b_cur, val);
      const unsigned u0 = *reinterpret_cast<const unsigned*>(&val[0]);
      const unsigned u1 = *reinterpret_cast<const unsigned*>(&val[1]);
      const unsigned u2 = *reinterpret_cast<const unsigned*>(&val[2]);
      const unsigned u3 = *reinterpret_cast<const unsigned*>(&val[3]);
      const unsigned x0 = __shfl_xor_sync(0xffffffffu, hi16 ? u0 : u2, 16);
      const unsigned x1 = __shfl_xor_sync(0xffffffffu, hi16 ? u1 : u3, 16);
      const unsigned b0_0 = hi16 ? x0 : u0, b0_1 = hi16 ? x1 : u1;
      const unsigned b1_0 = hi16 ? u2 : x0, b1_1 = hi16 ? u3 : x1;
      SM70_HMMA_RR(blk_acc[0], av.x, av.y, b0_0, b0_1);
      SM70_HMMA_RR(blk_acc[1], av.x, av.y, b1_0, b1_1);
      if constexpr (PREFETCH2) {
        b_cur = b_nxt;
        b_nxt = b_fetch;
      } else {
        b_cur = b_fetch;
      }
    }
    __syncwarp();
  }

  const float s0 = __ldg(Sp_exp + my_nb0 * num_kb + kb);
  const float s1 = __ldg(Sp_exp + my_nb1 * num_kb + kb);
  __syncthreads();

  sm.red[wk][lr0][base_col]     = blk_acc[0][0] * s0;
  sm.red[wk][lr0][base_col + 1] = blk_acc[0][1] * s0;
  sm.red[wk][lr0][base_col + 4] = blk_acc[0][4] * s0;
  sm.red[wk][lr0][base_col + 5] = blk_acc[0][5] * s0;
  sm.red[wk][lr1][base_col]     = blk_acc[0][2] * s0;
  sm.red[wk][lr1][base_col + 1] = blk_acc[0][3] * s0;
  sm.red[wk][lr1][base_col + 4] = blk_acc[0][6] * s0;
  sm.red[wk][lr1][base_col + 5] = blk_acc[0][7] * s0;
  __syncthreads();

  float g_sum = 0.0f;
  if (tid < 256) {
    const int rr = tid >> 5;
    const int col = tid & 31;
#pragma unroll
    for (int w = 0; w < 16; ++w) g_sum += sm.red[w][rr][col];
  }
  __syncthreads();

  sm.red[wk][lr0][base_col]     = blk_acc[1][0] * s1;
  sm.red[wk][lr0][base_col + 1] = blk_acc[1][1] * s1;
  sm.red[wk][lr0][base_col + 4] = blk_acc[1][4] * s1;
  sm.red[wk][lr0][base_col + 5] = blk_acc[1][5] * s1;
  sm.red[wk][lr1][base_col]     = blk_acc[1][2] * s1;
  sm.red[wk][lr1][base_col + 1] = blk_acc[1][3] * s1;
  sm.red[wk][lr1][base_col + 4] = blk_acc[1][6] * s1;
  sm.red[wk][lr1][base_col + 5] = blk_acc[1][7] * s1;
  __syncthreads();

  if (tid < 256) {
    const int rr = tid >> 5;
    const int col = tid & 31;
    const int rt = s_routes[rr];
    if (rt >= 0) {
      float u_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) u_sum += sm.red[w][rr][col];
      C_out[static_cast<int64_t>(rt) * (N >> 1) + nt * 32 + col] =
          __float2half_rn(silu_mul_f32(g_sum, u_sum));
    }
  }
}

template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, (NWARPS == 8 ? 4 : 8))
fp8_hmma_v4c_w2_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int E_local, int N, int n_tile_offset, int out_stride) {
  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int num_nt = N >> 6;
  const int my_nt = n_tile_offset + blockIdx.x * NWARPS + warp;
  const int rel_col = (my_nt - n_tile_offset) * 64;
  const bool valid = (my_nt < num_nt) && (rel_col < out_stride);

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = qp + (hi16 ? 4 : 0);

  __shared__ int s_routes[8];
  __shared__ float s_wt[8];
  __shared__ __half s_A[8][136];
  __shared__ __half s_out[NWARPS][8][64];

  if (tid < 8) {
    const int rt = sorted_routes[m_tile * 8 + tid];
    s_routes[tid] = rt;
    s_wt[tid] = (rt >= 0) ? __ldg(topk_weights + rt) : 0.0f;
  }
  __syncthreads();

  for (int idx = tid; idx < 128; idx += NWARPS * 32) {
    const int rr = idx >> 4;
    const int c = (idx & 15) << 3;
    const int rt = s_routes[rr];
    *reinterpret_cast<uint4*>(s_A[rr] + c) =
        (rt >= 0) ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<int64_t>(rt) * 128 + c))
                  : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  if (!valid) return;

  const int num_nb = N >> 7;
  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * 4 * num_nt * 256 + my_nt * 256;
  const float s0 = __ldg(S_256 + static_cast<int64_t>(exp) * num_nb + (my_nt >> 1));
  const int b_lane_off = kB * 8 + qword_lane;

  float tot_acc[2][8];
#pragma unroll
  for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
    for (int c = 0; c < 8; ++c) tot_acc[nb_i][c] = 0.0f;

  const __half* sa_base = s_A[rA];
  uint2 b_cur = __ldg(Bq_exp + b_lane_off);
  uint2 b_nxt = __ldg(Bq_exp + 32 + b_lane_off);

#pragma unroll
  for (int k32 = 0; k32 < 4; ++k32) {
    const uint2* bq_k32 = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256;
    const uint2* bq_next_k32 = Bq_exp + static_cast<int64_t>(k32 + 1) * num_nt * 256;
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      uint2 b_fetch;
      if (kk + 8 < 32) {
        b_fetch = __ldg(bq_k32 + (kk + 8) * 8 + b_lane_off);
      } else if (k32 + 1 < 4) {
        b_fetch = __ldg(bq_next_k32 + ((kk + 8 - 32) * 8) + b_lane_off);
      }
      const uint2 av = *reinterpret_cast<const uint2*>(sa_base + k32 * 32 + kk);
      __half2 val[4];
      dequant_fp8x8_s256(b_cur, val);
      const unsigned u0 = *reinterpret_cast<const unsigned*>(&val[0]);
      const unsigned u1 = *reinterpret_cast<const unsigned*>(&val[1]);
      const unsigned u2 = *reinterpret_cast<const unsigned*>(&val[2]);
      const unsigned u3 = *reinterpret_cast<const unsigned*>(&val[3]);
      const unsigned x0 = __shfl_xor_sync(0xffffffffu, hi16 ? u0 : u2, 16);
      const unsigned x1 = __shfl_xor_sync(0xffffffffu, hi16 ? u1 : u3, 16);
      const unsigned b0_0 = hi16 ? x0 : u0, b0_1 = hi16 ? x1 : u1;
      const unsigned b1_0 = hi16 ? u2 : x0, b1_1 = hi16 ? u3 : x1;
      SM70_HMMA_RR(tot_acc[0], av.x, av.y, b0_0, b0_1);
      SM70_HMMA_RR(tot_acc[1], av.x, av.y, b1_0, b1_1);
      b_cur = b_nxt;
      b_nxt = b_fetch;
    }
  }

  const float w0 = s_wt[lr0] * s0;
  const float w1 = s_wt[lr1] * s0;
  __half* sp0 = s_out[warp][lr0];
  __half* sp1 = s_out[warp][lr1];
  *reinterpret_cast<__half2*>(sp0 + base_col)      = __floats2half2_rn(tot_acc[0][0] * w0, tot_acc[0][1] * w0);
  *reinterpret_cast<__half2*>(sp0 + base_col + 4)  = __floats2half2_rn(tot_acc[0][4] * w0, tot_acc[0][5] * w0);
  *reinterpret_cast<__half2*>(sp0 + base_col + 32) = __floats2half2_rn(tot_acc[1][0] * w0, tot_acc[1][1] * w0);
  *reinterpret_cast<__half2*>(sp0 + base_col + 36) = __floats2half2_rn(tot_acc[1][4] * w0, tot_acc[1][5] * w0);
  *reinterpret_cast<__half2*>(sp1 + base_col)      = __floats2half2_rn(tot_acc[0][2] * w1, tot_acc[0][3] * w1);
  *reinterpret_cast<__half2*>(sp1 + base_col + 4)  = __floats2half2_rn(tot_acc[0][6] * w1, tot_acc[0][7] * w1);
  *reinterpret_cast<__half2*>(sp1 + base_col + 32) = __floats2half2_rn(tot_acc[1][2] * w1, tot_acc[1][3] * w1);
  *reinterpret_cast<__half2*>(sp1 + base_col + 36) = __floats2half2_rn(tot_acc[1][6] * w1, tot_acc[1][7] * w1);
  __syncwarp();

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = lane + it * 32;
    const int rr = idx >> 3;
    const int cu = idx & 7;
    const int rt = s_routes[rr];
    if (rt >= 0) {
      const uint4 v = *reinterpret_cast<const uint4*>(s_out[warp][rr] + cu * 8);
      __stcs(reinterpret_cast<uint4*>(C_out + static_cast<int64_t>(rt) * out_stride + rel_col + cu * 8), v);
    }
  }
}

// V5 High-Throughput Volta HMMA Prefill Kernels (BN = 256, Dequant-on-Store FP16 SMEM):
//   - B is dequantized ONCE into 1-way bank-conflict-free FP16 SMEM on store_bq,
//     eliminating 4x/2x redundant inner-loop FP8 dequants AND all inner-loop shuffles!
//   - fp8_hmma_v5_w13_kernel: Single-pass N=256 (grid.x = 1!), 43 KB SMEM, 512t (16 warps/SM).
//   - fp8_hmma_v5_w2_kernel: BN=256, kMB=4, 43 KB dynamic SMEM -> 2 CTAs/SM (16 warps/SM)!
// =========================================================================
__device__ __forceinline__ void dequant_fp8x8_to_u2(uint2 packed, uint2& lo_u2, uint2& hi_u2) {
  const uint32_t q0 = __byte_perm(packed.x, 0, 0x1404);
  const uint32_t q1 = __byte_perm(packed.x, 0, 0x3424);
  const uint32_t q2 = __byte_perm(packed.y, 0, 0x1404);
  const uint32_t q3 = __byte_perm(packed.y, 0, 0x3424);
  lo_u2.x = (q0 & 0x80008000u) | ((q0 & 0x7F007F00u) >> 1);
  lo_u2.y = (q1 & 0x80008000u) | ((q1 & 0x7F007F00u) >> 1);
  hi_u2.x = (q2 & 0x80008000u) | ((q2 & 0x7F007F00u) >> 1);
  hi_u2.y = (q3 & 0x80008000u) | ((q3 & 0x7F007F00u) >> 1);
}

__device__ __forceinline__ int v5_b_swz_u2(int r) {
  return (r & 1) | ((r & 2) << 2);  // {0, 1, 8, 9} -> 1-way conflict-free LDS.64!
}

template <int BM>
union alignas(128) V5W13Smem {
  struct {
    alignas(16) __half a[2][BM * kV4AStride];    // 10,240 B (BM=64)
    alignas(16) uint2 bf16[2][4 * 32 * 16];      // 32,768 B (4 nt x 32 K x 64 FP16)
  } gemm;
  alignas(16) __half epilogue[BM * 128];
};
static_assert(sizeof(V5W13Smem<64>) <= 49152, "V5W13Smem<64> must fit 48 KB SMEM");

template <int BM, int NTHREADS, bool SORTED_OUT = false>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS == 512 ? 1 : 2))
fp8_hmma_v5_w13_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ C_out,
    int E_local, int K, int top_k) {
  constexpr int kWarps = NTHREADS / 32;
  constexpr int kNWarps = 4;
  constexpr int kMWarps = kWarps / kNWarps;
  constexpr int kMB = BM / (kMWarps * 8);

  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int b_u2_col0 = (qp * 2 + hi16) ^ v5_b_swz_u2(kB);
  const int b_u2_col1 = (8 + qp * 2 + hi16) ^ v5_b_swz_u2(kB);

  __shared__ V5W13Smem<BM> sm;
  __shared__ int s_routes[BM];
  if (tid < BM) s_routes[tid] = sorted_routes[m_tile * BM + tid];
  __syncthreads();

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * 1024;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * 2 * num_kb;

  const bool a_active = (tid < BM * 4);
  const int a_r = tid >> 2;
  const int a_c = (tid & 3) << 3;
  const __half* A_ptr = nullptr;
  if (a_active) {
    const int rt = s_routes[a_r];
    if (rt >= 0) {
      A_ptr = A + static_cast<int64_t>(rt / top_k) * K + a_c;
    }
  }

  constexpr int kBIters = 512 / NTHREADS;
  auto load_bq = [&](int k32, uint4 (&bv)[kBIters]) __attribute__((always_inline)) {
    const uint4* base4 = reinterpret_cast<const uint4*>(Bq_exp + static_cast<int64_t>(k32) * 1024);
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      bv[it] = __ldg(base4 + tid + it * NTHREADS);
    }
  };
  auto store_bf16 = [&](int st, const uint4 (&bv)[kBIters]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * NTHREADS;  // 0..511
      const int sub_nt = idx >> 7;          // 0..3
      const int off = idx & 127;            // 0..127 -> r=0..31, qw_pair=0..3
      const int r = off >> 2;
      const int qw0 = (off & 3) << 1;
      const int swz = v5_b_swz_u2(r);
      uint2* row_dst = sm.gemm.bf16[st] + sub_nt * 512 + r * 16;
      uint2 lo0, hi0, lo1, hi1;
      dequant_fp8x8_to_u2(make_uint2(bv[it].x, bv[it].y), lo0, hi0);
      dequant_fp8x8_to_u2(make_uint2(bv[it].z, bv[it].w), lo1, hi1);
      row_dst[(qw0 * 2 + 0) ^ swz] = lo0;
      row_dst[(qw0 * 2 + 1) ^ swz] = hi0;
      row_dst[(qw0 * 2 + 2) ^ swz] = lo1;
      row_dst[(qw0 * 2 + 3) ^ swz] = hi1;
    }
  };

  float tot_acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

  const int warp_m = wm * (kMB * 8);

  if (a_active) {
    *reinterpret_cast<uint4*>(sm.gemm.a[0] + a_r * kV4AStride + a_c) =
        A_ptr ? __ldg(reinterpret_cast<const uint4*>(A_ptr)) : make_uint4(0, 0, 0, 0);
  }
  {
    uint4 bv[kBIters];
    load_bq(0, bv);
    store_bf16(0, bv);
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
      uint4 pa = make_uint4(0, 0, 0, 0);
      uint4 pb[kBIters];
      if (nxt_k32 < num_k32) {
        if (a_active && A_ptr) {
          pa = __ldg(reinterpret_cast<const uint4*>(A_ptr + nxt_k32 * 32));
        }
        load_bq(nxt_k32, pb);
      }

      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.gemm.a[st] + (warp_m + mb * 8 + rA) * kV4AStride;
      }
      const uint2* b_nt = sm.gemm.bf16[st] + wn * 512 + kB * 16;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        uint2 av[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
        }
        const uint2 b0 = b_nt[kk * 16 + b_u2_col0];
        const uint2 b1 = b_nt[kk * 16 + b_u2_col1];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(blk_acc[mb][0], av[mb].x, av[mb].y, b0.x, b0.y);
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(blk_acc[mb][1], av[mb].x, av[mb].y, b1.x, b1.y);
      }

      if (nxt_k32 < num_k32) {
        if (a_active) {
          *reinterpret_cast<uint4*>(sm.gemm.a[nxt_st] + a_r * kV4AStride + a_c) = pa;
        }
        store_bf16(nxt_st, pb);
        __syncthreads();
      }
    }

    const float s0 = __ldg(Sp_exp + kb);
    const float s1 = __ldg(Sp_exp + num_kb + kb);
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        tot_acc[mb][0][c] = fmaf(blk_acc[mb][0][c], s0, tot_acc[mb][0][c]);
        tot_acc[mb][1][c] = fmaf(blk_acc[mb][1][c], s1, tot_acc[mb][1][c]);
      }
  }

  __syncthreads();
  const int sc = wn * 32 + base_col;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int row0 = warp_m + mb * 8 + lr0;
    const int row1 = warp_m + mb * 8 + lr1;
    __half* sp0 = sm.epilogue + row0 * 128;
    __half* sp1 = sm.epilogue + row1 * 128;
    *reinterpret_cast<__half2*>(sp0 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][0], tot_acc[mb][1][0]), silu_mul_f32(tot_acc[mb][0][1], tot_acc[mb][1][1]));
    *reinterpret_cast<__half2*>(sp0 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][4], tot_acc[mb][1][4]), silu_mul_f32(tot_acc[mb][0][5], tot_acc[mb][1][5]));
    *reinterpret_cast<__half2*>(sp1 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][2], tot_acc[mb][1][2]), silu_mul_f32(tot_acc[mb][0][3], tot_acc[mb][1][3]));
    *reinterpret_cast<__half2*>(sp1 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][6], tot_acc[mb][1][6]), silu_mul_f32(tot_acc[mb][0][7], tot_acc[mb][1][7]));
  }
  __syncthreads();

  const int col_u4 = tid & 15;
  const int row_base = tid >> 4;
  const int row_step = NTHREADS >> 4;
  for (int rr = row_base; rr < BM; rr += row_step) {
    const int rt = s_routes[rr];
    if (rt >= 0) {
      const int64_t dst_row = SORTED_OUT
          ? (static_cast<int64_t>(m_tile) * BM + rr)
          : static_cast<int64_t>(rt);
      *reinterpret_cast<uint4*>(C_out + dst_row * 128 + col_u4 * 8) =
          *reinterpret_cast<const uint4*>(sm.epilogue + rr * 128 + col_u4 * 8);
    }
  }
}

constexpr int kV5W2EpiStride = 264;

template <int BM>
union alignas(128) V5W2Smem {
  struct {
    alignas(16) __half a[2][BM * kV4AStride];    // 10,240 B (BM=64)
    alignas(16) uint2 bf16[2][4 * 32 * 16];      // 32,768 B (4 nt x 32 K x 64 FP16)
  } gemm;
  alignas(16) __half epilogue[BM * kV5W2EpiStride];  // 33,792 B
};
static_assert(sizeof(V5W2Smem<64>) <= 49152, "V5W2Smem<64> must fit 2 CTAs/SM in Volta 96 KB SMEM");

template <int BM, bool SORTED_OUT, bool SORTED_IN = false>
__global__ void __launch_bounds__(256, 2)
fp8_hmma_v5_w2_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int E_local, int N, int n_tile_offset, int out_stride) {
  constexpr int kNWarps = 4;
  constexpr int kMWarps = 2;
  constexpr int kMB = BM / (kMWarps * 8);

  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;
  const int nt0 = blockIdx.x * 4 + n_tile_offset;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int b_u2_col0 = (qp * 2 + hi16) ^ v5_b_swz_u2(kB);
  const int b_u2_col1 = (8 + qp * 2 + hi16) ^ v5_b_swz_u2(kB);

  __shared__ V5W2Smem<BM> sm;
  __shared__ int s_routes[BM];
  if (tid < BM) s_routes[tid] = sorted_routes[m_tile * BM + tid];
  __syncthreads();

  const int num_nt = N >> 6;
  const int num_nb = N >> 7;
  const int my_nt = nt0 + wn;
  const bool my_nt_valid = (my_nt < num_nt);

  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * 4 * num_nt * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb;

  const bool a_active = (tid < BM * 4);
  const int a_r = tid >> 2;
  const int a_c = (tid & 3) << 3;
  const __half* A_ptr = nullptr;
  if (a_active) {
    const int rt = s_routes[a_r];
    if (rt >= 0) {
      const int64_t src_row = SORTED_IN
          ? (static_cast<int64_t>(m_tile) * BM + a_r)
          : static_cast<int64_t>(rt);
      A_ptr = A + src_row * 128 + a_c;
    }
  }

  auto load_bq = [&](int k32, uint4 (&bv)[2]) __attribute__((always_inline)) {
    const uint2* base = Bq_exp + static_cast<int64_t>(k32) * num_nt * 256 + nt0 * 256;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int sub_nt = idx >> 7;
      const int off = idx & 127;
      bv[it] = ((nt0 + sub_nt) < num_nt)
          ? __ldg(reinterpret_cast<const uint4*>(base + sub_nt * 256) + off)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_bf16 = [&](int st, const uint4 (&bv)[2]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int sub_nt = idx >> 7;
      const int off = idx & 127;
      const int r = off >> 2;
      const int qw0 = (off & 3) << 1;
      const int swz = v5_b_swz_u2(r);
      uint2* row_dst = sm.gemm.bf16[st] + sub_nt * 512 + r * 16;
      uint2 lo0, hi0, lo1, hi1;
      dequant_fp8x8_to_u2(make_uint2(bv[it].x, bv[it].y), lo0, hi0);
      dequant_fp8x8_to_u2(make_uint2(bv[it].z, bv[it].w), lo1, hi1);
      row_dst[(qw0 * 2 + 0) ^ swz] = lo0;
      row_dst[(qw0 * 2 + 1) ^ swz] = hi0;
      row_dst[(qw0 * 2 + 2) ^ swz] = lo1;
      row_dst[(qw0 * 2 + 3) ^ swz] = hi1;
    }
  };

  float tot_acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

  const int warp_m = wm * (kMB * 8);
  const int warp_n = wn * 64;

  if (a_active) {
    *reinterpret_cast<uint4*>(sm.gemm.a[0] + a_r * kV4AStride + a_c) =
        A_ptr ? __ldg(reinterpret_cast<const uint4*>(A_ptr)) : make_uint4(0, 0, 0, 0);
  }
  {
    uint4 bv[2];
    load_bq(0, bv);
    store_bf16(0, bv);
  }
  __syncthreads();

#pragma unroll
  for (int k32 = 0; k32 < 4; ++k32) {
    const int st = k32 & 1;
    const int nxt_st = st ^ 1;
    const int nxt_k32 = k32 + 1;
    uint4 pa = make_uint4(0, 0, 0, 0);
    uint4 pb[2];
    if (nxt_k32 < 4) {
      if (a_active && A_ptr) {
        pa = __ldg(reinterpret_cast<const uint4*>(A_ptr + nxt_k32 * 32));
      }
      load_bq(nxt_k32, pb);
    }

    if (my_nt_valid) {
      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.gemm.a[st] + (warp_m + mb * 8 + rA) * kV4AStride;
      }
      const uint2* b_nt = sm.gemm.bf16[st] + wn * 512 + kB * 16;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        uint2 av[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
        }
        const uint2 b0 = b_nt[kk * 16 + b_u2_col0];
        const uint2 b1 = b_nt[kk * 16 + b_u2_col1];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][0], av[mb].x, av[mb].y, b0.x, b0.y);
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][1], av[mb].x, av[mb].y, b1.x, b1.y);
      }
    }

    if (nxt_k32 < 4) {
      if (a_active) {
        *reinterpret_cast<uint4*>(sm.gemm.a[nxt_st] + a_r * kV4AStride + a_c) = pa;
      }
      store_bf16(nxt_st, pb);
      __syncthreads();
    }
  }

  __syncthreads();
  if (my_nt_valid) {
    const float s0 = __ldg(Sp_exp + (my_nt >> 1));
    const int sc0 = warp_n + base_col;
    const int sc1 = sc0 + 32;
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      const int row0 = warp_m + mb * 8 + lr0;
      const int row1 = warp_m + mb * 8 + lr1;
      const int r0 = s_routes[row0];
      const int r1 = s_routes[row1];
      if (r0 >= 0) {
        const float w = s0 * __ldg(topk_weights + r0);
        __half* sp = sm.epilogue + row0 * kV5W2EpiStride;
        *reinterpret_cast<__half2*>(sp + sc0)     = __floats2half2_rn(tot_acc[mb][0][0] * w, tot_acc[mb][0][1] * w);
        *reinterpret_cast<__half2*>(sp + sc0 + 4) = __floats2half2_rn(tot_acc[mb][0][4] * w, tot_acc[mb][0][5] * w);
        *reinterpret_cast<__half2*>(sp + sc1)     = __floats2half2_rn(tot_acc[mb][1][0] * w, tot_acc[mb][1][1] * w);
        *reinterpret_cast<__half2*>(sp + sc1 + 4) = __floats2half2_rn(tot_acc[mb][1][4] * w, tot_acc[mb][1][5] * w);
      }
      if (r1 >= 0) {
        const float w = s0 * __ldg(topk_weights + r1);
        __half* sp = sm.epilogue + row1 * kV5W2EpiStride;
        *reinterpret_cast<__half2*>(sp + sc0)     = __floats2half2_rn(tot_acc[mb][0][2] * w, tot_acc[mb][0][3] * w);
        *reinterpret_cast<__half2*>(sp + sc0 + 4) = __floats2half2_rn(tot_acc[mb][0][6] * w, tot_acc[mb][0][7] * w);
        *reinterpret_cast<__half2*>(sp + sc1)     = __floats2half2_rn(tot_acc[mb][1][2] * w, tot_acc[mb][1][3] * w);
        *reinterpret_cast<__half2*>(sp + sc1 + 4) = __floats2half2_rn(tot_acc[mb][1][6] * w, tot_acc[mb][1][7] * w);
      }
    }
  }
  __syncthreads();

  const int col_u4 = tid & 31;
  const int row_base = tid >> 5;
  const int out_col = blockIdx.x * 256 + col_u4 * 8;
  if ((nt0 * 64 + col_u4 * 8) < N) {
    for (int rr = row_base; rr < BM; rr += 8) {
      const int rt = s_routes[rr];
      if (rt >= 0) {
        const int64_t dst_row = SORTED_OUT
            ? (static_cast<int64_t>(m_tile) * BM + rr)
            : static_cast<int64_t>(rt);
        *reinterpret_cast<uint4*>(C_out + dst_row * out_stride + out_col) =
            *reinterpret_cast<const uint4*>(sm.epilogue + rr * kV5W2EpiStride + col_u4 * 8);
      }
    }
  }
}

// =========================================================================
// V5b High-Throughput Volta HMMA Prefill Kernels:
//   1. fp8_hmma_v5b_w13_kernel<BM, NTHREADS, SORTED_OUT>:
//      Prescales FP8->FP16 B in SMEM by (s_kb / s_max) * 256 (max |bf16| <= 448,
//      zero overflow, zero subnormals), eliminating blk_acc (-64 regs/thread)
//      and unlocking BM=64 256t 2-CTA/SM kMB=4 AND BM=128 512t 1-CTA/SM kMB=4!
//   2. fp8_hmma_v5b_w2_reuseA_kernel<BM, NTHREADS, NTILES_PER_CTA, SORTED_OUT, SORTED_IN>:
//      Loads A[BM x 128] ONCE into XOR-swizzled bank-conflict-free SMEM and reuses
//      it across NTILES_PER_CTA x 256 output columns, slashing A HBM reads 4x-8x!
// =========================================================================
__device__ __forceinline__ uint2 scale_u2_h2(uint2 v, __half2 sc) {
  __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&v.x), sc);
  __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&v.y), sc);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  return out;
}

template <int BM, int NTHREADS, bool SORTED_OUT = false>
__global__ void __launch_bounds__(NTHREADS, (BM == 64 && NTHREADS == 256) ? 2 : 1)
fp8_hmma_v5b_w13_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    __half* __restrict__ C_out,
    int E_local, int K, int top_k) {
  constexpr int kWarps = NTHREADS / 32;
  constexpr int kNWarps = 4;
  constexpr int kMWarps = kWarps / kNWarps;
  constexpr int kMB = BM / (kMWarps * 8);  // 4 for both (64,256) and (128,512)

  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int b_u2_col0 = (qp * 2 + hi16) ^ v5_b_swz_u2(kB);
  const int b_u2_col1 = (8 + qp * 2 + hi16) ^ v5_b_swz_u2(kB);

  extern __shared__ uint4 v5b_smem[];
  V5W13Smem<BM>& sm = *reinterpret_cast<V5W13Smem<BM>*>(v5b_smem);
  __shared__ int s_routes[BM];
  __shared__ __half2 s_r0[32];
  __shared__ __half2 s_r1[32];
  __shared__ float s_epi[2];

  if (tid < BM) s_routes[tid] = sorted_routes[m_tile * BM + tid];

  const int num_k32 = K >> 5;
  const int num_kb = K >> 7;
  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * num_k32 * 1024;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * 2 * num_kb;

  // Warp 0 computes s0_max, s1_max across all num_kb blocks (<= 32)
  if (warp == 0) {
    float s0_val = (lane < num_kb) ? __ldg(Sp_exp + lane) : 0.0f;
    float s1_val = (lane < num_kb) ? __ldg(Sp_exp + num_kb + lane) : 0.0f;
    float s0_max = fabsf(s0_val);
    float s1_max = fabsf(s1_val);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      s0_max = fmaxf(s0_max, __shfl_xor_sync(0xffffffffu, s0_max, d));
      s1_max = fmaxf(s1_max, __shfl_xor_sync(0xffffffffu, s1_max, d));
    }
    if (lane < num_kb) {
      const float inv0 = (s0_max > 0.0f) ? (256.0f / s0_max) : 0.0f;
      const float inv1 = (s1_max > 0.0f) ? (256.0f / s1_max) : 0.0f;
      s_r0[lane] = __float2half2_rn(s0_val * inv0);
      s_r1[lane] = __float2half2_rn(s1_val * inv1);
    }
    if (lane == 0) {
      s_epi[0] = s0_max * (1.0f / 256.0f);
      s_epi[1] = s1_max * (1.0f / 256.0f);
    }
  }
  __syncthreads();

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) << 3;
  const __half* A_ptr = nullptr;
  {
    const int rt = s_routes[a_r];
    if (rt >= 0) {
      A_ptr = A + static_cast<int64_t>(rt / top_k) * K + a_c;
    }
  }

  constexpr int kBIters = 512 / NTHREADS;
  const bool is_up = ((tid & 2) != 0);
  auto load_bq = [&](int k32, uint4 (&bv)[kBIters]) __attribute__((always_inline)) {
    const uint4* base4 = reinterpret_cast<const uint4*>(Bq_exp + static_cast<int64_t>(k32) * 1024);
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      bv[it] = __ldg(base4 + tid + it * NTHREADS);
    }
  };
  auto store_bf16 = [&](int st, const uint4 (&bv)[kBIters], int kb) __attribute__((always_inline)) {
    const __half2 sc = is_up ? s_r1[kb] : s_r0[kb];
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * NTHREADS;
      const int sub_nt = idx >> 7;
      const int off = idx & 127;
      const int r = off >> 2;
      const int qw0 = (off & 3) << 1;
      const int swz = v5_b_swz_u2(r);
      uint2* row_dst = sm.gemm.bf16[st] + sub_nt * 512 + r * 16;
      uint2 lo0, hi0, lo1, hi1;
      dequant_fp8x8_to_u2(make_uint2(bv[it].x, bv[it].y), lo0, hi0);
      dequant_fp8x8_to_u2(make_uint2(bv[it].z, bv[it].w), lo1, hi1);
      row_dst[(qw0 * 2 + 0) ^ swz] = scale_u2_h2(lo0, sc);
      row_dst[(qw0 * 2 + 1) ^ swz] = scale_u2_h2(hi0, sc);
      row_dst[(qw0 * 2 + 2) ^ swz] = scale_u2_h2(lo1, sc);
      row_dst[(qw0 * 2 + 3) ^ swz] = scale_u2_h2(hi1, sc);
    }
  };

  float tot_acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
      for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

  const int warp_m = wm * (kMB * 8);

  *reinterpret_cast<uint4*>(sm.gemm.a[0] + a_r * kV4AStride + a_c) =
      A_ptr ? __ldg(reinterpret_cast<const uint4*>(A_ptr)) : make_uint4(0, 0, 0, 0);
  {
    uint4 bv[kBIters];
    load_bq(0, bv);
    store_bf16(0, bv, 0);
  }
  __syncthreads();

  for (int k32 = 0; k32 < num_k32; ++k32) {
    const int st = k32 & 1;
    const int nxt_st = st ^ 1;
    const int nxt_k32 = k32 + 1;
    uint4 pa = make_uint4(0, 0, 0, 0);
    uint4 pb[kBIters];
    if (nxt_k32 < num_k32) {
      if (A_ptr) {
        pa = __ldg(reinterpret_cast<const uint4*>(A_ptr + nxt_k32 * 32));
      }
      load_bq(nxt_k32, pb);
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      sa[mb] = sm.gemm.a[st] + (warp_m + mb * 8 + rA) * kV4AStride;
    }
    const uint2* b_nt = sm.gemm.bf16[st] + wn * 512 + kB * 16;
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      uint2 av[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
      }
      const uint2 b0 = b_nt[kk * 16 + b_u2_col0];
      const uint2 b1 = b_nt[kk * 16 + b_u2_col1];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][0], av[mb].x, av[mb].y, b0.x, b0.y);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][1], av[mb].x, av[mb].y, b1.x, b1.y);
    }

    if (nxt_k32 < num_k32) {
      *reinterpret_cast<uint4*>(sm.gemm.a[nxt_st] + a_r * kV4AStride + a_c) = pa;
      store_bf16(nxt_st, pb, nxt_k32 >> 2);
      __syncthreads();
    }
  }

  __syncthreads();
  const float s0_e = s_epi[0];
  const float s1_e = s_epi[1];
  const int sc = wn * 32 + base_col;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int row0 = warp_m + mb * 8 + lr0;
    const int row1 = warp_m + mb * 8 + lr1;
    __half* sp0 = sm.epilogue + row0 * 128;
    __half* sp1 = sm.epilogue + row1 * 128;
    *reinterpret_cast<__half2*>(sp0 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][0] * s0_e, tot_acc[mb][1][0] * s1_e), silu_mul_f32(tot_acc[mb][0][1] * s0_e, tot_acc[mb][1][1] * s1_e));
    *reinterpret_cast<__half2*>(sp0 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][4] * s0_e, tot_acc[mb][1][4] * s1_e), silu_mul_f32(tot_acc[mb][0][5] * s0_e, tot_acc[mb][1][5] * s1_e));
    *reinterpret_cast<__half2*>(sp1 + sc)     = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][2] * s0_e, tot_acc[mb][1][2] * s1_e), silu_mul_f32(tot_acc[mb][0][3] * s0_e, tot_acc[mb][1][3] * s1_e));
    *reinterpret_cast<__half2*>(sp1 + sc + 4) = __floats2half2_rn(silu_mul_f32(tot_acc[mb][0][6] * s0_e, tot_acc[mb][1][6] * s1_e), silu_mul_f32(tot_acc[mb][0][7] * s0_e, tot_acc[mb][1][7] * s1_e));
  }
  __syncthreads();

  const int col_u4 = tid & 15;
  const int row_base = tid >> 4;
  const int row_step = NTHREADS >> 4;
  for (int rr = row_base; rr < BM; rr += row_step) {
    const int rt = s_routes[rr];
    if (rt >= 0) {
      const int64_t dst_row = SORTED_OUT
          ? (static_cast<int64_t>(m_tile) * BM + rr)
          : static_cast<int64_t>(rt);
      *reinterpret_cast<uint4*>(C_out + dst_row * 128 + col_u4 * 8) =
          *reinterpret_cast<const uint4*>(sm.epilogue + rr * 128 + col_u4 * 8);
    }
  }
}

template <int BM>
struct alignas(128) V5bW2Smem {
  alignas(16) uint4 a_full[BM * 16];  // BM * 128 FP16 (XOR-swizzled: 16KB for BM=64, 32KB for BM=128)
  union {
    alignas(16) uint2 bf16[2][4 * 32 * 16];  // 32,768 B
    alignas(16) __half epilogue[64 * 256];   // 32,768 B (64 rows at a time, XOR-free u4 store!)
  } u;
};
static_assert(sizeof(V5bW2Smem<64>) == 49152, "V5bW2Smem<64> must fit 2 CTAs/SM in Volta 96 KB SMEM");
static_assert(sizeof(V5bW2Smem<128>) == 65536, "V5bW2Smem<128> must fit 1 CTA/SM in Volta 96 KB SMEM");

template <int BM, int NTHREADS, int NTILES_PER_CTA, bool SORTED_OUT = false, bool SORTED_IN = false>
__global__ void __launch_bounds__(NTHREADS, (BM == 64 && NTHREADS == 256) ? 2 : 1)
fp8_hmma_v5b_w2_reuseA_kernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ B_q,
    const float* __restrict__ S_256,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles_ptr,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int E_local, int N, int nt_offset, int out_stride) {
  constexpr int kWarps = NTHREADS / 32;
  constexpr int kNWarps = 4;
  constexpr int kMWarps = kWarps / kNWarps;
  constexpr int kMB = BM / (kMWarps * 8);

  const int m_tile = blockIdx.y;
  if (m_tile >= total_tiles_ptr[0]) return;
  const int exp = tile_experts[m_tile];
  if (exp < 0 || exp >= E_local) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int b_u2_col0 = (qp * 2 + hi16) ^ v5_b_swz_u2(kB);
  const int b_u2_col1 = (8 + qp * 2 + hi16) ^ v5_b_swz_u2(kB);

  extern __shared__ uint4 v5b_smem[];
  V5bW2Smem<BM>& sm = *reinterpret_cast<V5bW2Smem<BM>*>(v5b_smem);

  const int32_t* sr_tile = sorted_routes + m_tile * BM;
  const int col_u4_a = tid & 15;
  const int row_base_a = tid >> 4;
  const int row_step_a = NTHREADS >> 4;
#pragma unroll
  for (int rr = row_base_a; rr < BM; rr += row_step_a) {
    const int rt = __ldg(sr_tile + rr);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (rt >= 0) {
      const int64_t src_row = SORTED_IN
          ? (static_cast<int64_t>(m_tile) * BM + rr)
          : static_cast<int64_t>(rt);
      v = __ldg(reinterpret_cast<const uint4*>(A + src_row * 128) + col_u4_a);
    }
    sm.a_full[rr * 16 + (col_u4_a ^ (rr & 7))] = v;
  }

  const int warp_m = wm * (kMB * 8);
  const int warp_n = wn * 64;
  const int num_nt_total = N >> 6;
  const int num_nb = N >> 7;
  const uint2* Bq_exp = B_q + static_cast<int64_t>(exp) * 4 * num_nt_total * 256;
  const float* Sp_exp = S_256 + static_cast<int64_t>(exp) * num_nb;

  constexpr int kBIters = 512 / NTHREADS;
  const uint2* a_u2_base = reinterpret_cast<const uint2*>(sm.a_full);
  const int base_blk = blockIdx.x * NTILES_PER_CTA;

  auto load_bq_tile = [&](int nt0_cur, int k32, uint4 (&bv)[kBIters]) __attribute__((always_inline)) {
    const uint4* base4 = reinterpret_cast<const uint4*>(
        Bq_exp + (static_cast<int64_t>(k32) * num_nt_total + nt0_cur) * 256);
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * NTHREADS;
      const int sub_nt = idx >> 7;
      bv[it] = (nt0_cur + sub_nt < num_nt_total) ? __ldg(base4 + idx) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_bf16 = [&](int st, const uint4 (&bv)[kBIters]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int idx = tid + it * NTHREADS;
      const int sub_nt = idx >> 7;
      const int off = idx & 127;
      const int r = off >> 2;
      const int qw0 = (off & 3) << 1;
      const int swz = v5_b_swz_u2(r);
      uint2* row_dst = sm.u.bf16[st] + sub_nt * 512 + r * 16;
      uint2 lo0, hi0, lo1, hi1;
      dequant_fp8x8_to_u2(make_uint2(bv[it].x, bv[it].y), lo0, hi0);
      dequant_fp8x8_to_u2(make_uint2(bv[it].z, bv[it].w), lo1, hi1);
      row_dst[(qw0 * 2 + 0) ^ swz] = lo0;
      row_dst[(qw0 * 2 + 1) ^ swz] = hi0;
      row_dst[(qw0 * 2 + 2) ^ swz] = lo1;
      row_dst[(qw0 * 2 + 3) ^ swz] = hi1;
    }
  };

  uint4 bv_cur[kBIters];
  load_bq_tile(nt_offset + base_blk * 4, 0, bv_cur);

  for (int t_loc = 0; t_loc < NTILES_PER_CTA; ++t_loc) {
    const int n_blk = base_blk + t_loc;
    const int nt0 = nt_offset + n_blk * 4;
    if (nt0 >= num_nt_total) break;
    const int my_nt = nt0 + wn;
    const bool my_nt_valid = (my_nt < num_nt_total);

    store_bf16(0, bv_cur);
    __syncthreads();

    float tot_acc[kMB][2][8];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
      for (int nb_i = 0; nb_i < 2; ++nb_i)
#pragma unroll
        for (int c = 0; c < 8; ++c) tot_acc[mb][nb_i][c] = 0.0f;

#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      const int nxt_k32 = k32 + 1;
      uint4 pb[kBIters];
      if (nxt_k32 < 4) {
        load_bq_tile(nt0, nxt_k32, pb);
      }

      if (my_nt_valid) {
        const uint2* b_nt = sm.u.bf16[st] + wn * 512 + kB * 16;
        const int a_swz = (rA & 7) << 1;
        const int k_u2_base = k32 * 8;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const int col_swz = (k_u2_base + kk) ^ a_swz;
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            av[mb] = a_u2_base[(warp_m + mb * 8 + rA) * 32 + col_swz];
          }
          const uint2 b0 = b_nt[kk * 64 + b_u2_col0];
          const uint2 b1 = b_nt[kk * 64 + b_u2_col1];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][0], av[mb].x, av[mb].y, b0.x, b0.y);
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) SM70_HMMA_RR(tot_acc[mb][1], av[mb].x, av[mb].y, b1.x, b1.y);
        }
      }

      if (nxt_k32 < 4) {
        store_bf16(nxt_st, pb);
        __syncthreads();
      }
    }

    // Prefetch next N-tile k32=0 B weights overlapped with epilogue!
    if (t_loc + 1 < NTILES_PER_CTA && (nt0 + 4) < num_nt_total) {
      load_bq_tile(nt0 + 4, 0, bv_cur);
    }

    // Bank-conflict-free XOR-swizzled epilogue: 32 uint4 cols per row
    const float s0 = my_nt_valid ? __ldg(Sp_exp + (my_nt >> 1)) : 0.0f;
    const int sc0_u4 = (warp_n + base_col) >> 3;
    const int sc1_u4 = sc0_u4 + 4;
    const int in_u4_off = (base_col & 7);
    const int col_u4_e = tid & 31;
    const int row_base_e = tid >> 5;
    const int row_step_e = NTHREADS >> 5;
    const int out_col = n_blk * 256 + col_u4_e * 8;
    const bool col_valid = ((nt0 * 64 + col_u4_e * 8) < N);

    constexpr int kEpiChunks = BM / 64;
#pragma unroll
    for (int ec = 0; ec < kEpiChunks; ++ec) {
      __syncthreads();
      const int row_lo = ec * 64;
      if (my_nt_valid && (warp_m >= row_lo) && (warp_m < row_lo + 64)) {
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          const int g_row0 = warp_m + mb * 8 + lr0;
          const int g_row1 = warp_m + mb * 8 + lr1;
          const int r0 = __ldg(sr_tile + g_row0);
          const int r1 = __ldg(sr_tile + g_row1);
          if (r0 >= 0) {
            const float w0 = s0 * __ldg(topk_weights + r0);
            const int l_row0 = g_row0 - row_lo;
            const int sw0 = (l_row0 & 7);
            __half* sp0a = sm.u.epilogue + l_row0 * 256 + ((sc0_u4 ^ sw0) << 3) + in_u4_off;
            __half* sp0b = sm.u.epilogue + l_row0 * 256 + ((sc1_u4 ^ sw0) << 3) + in_u4_off;
            *reinterpret_cast<__half2*>(sp0a)     = __floats2half2_rn(tot_acc[mb][0][0] * w0, tot_acc[mb][0][1] * w0);
            *reinterpret_cast<__half2*>(sp0a + 4) = __floats2half2_rn(tot_acc[mb][0][4] * w0, tot_acc[mb][0][5] * w0);
            *reinterpret_cast<__half2*>(sp0b)     = __floats2half2_rn(tot_acc[mb][1][0] * w0, tot_acc[mb][1][1] * w0);
            *reinterpret_cast<__half2*>(sp0b + 4) = __floats2half2_rn(tot_acc[mb][1][4] * w0, tot_acc[mb][1][5] * w0);
          }
          if (r1 >= 0) {
            const float w1 = s0 * __ldg(topk_weights + r1);
            const int l_row1 = g_row1 - row_lo;
            const int sw1 = (l_row1 & 7);
            __half* sp1a = sm.u.epilogue + l_row1 * 256 + ((sc0_u4 ^ sw1) << 3) + in_u4_off;
            __half* sp1b = sm.u.epilogue + l_row1 * 256 + ((sc1_u4 ^ sw1) << 3) + in_u4_off;
            *reinterpret_cast<__half2*>(sp1a)     = __floats2half2_rn(tot_acc[mb][0][2] * w1, tot_acc[mb][0][3] * w1);
            *reinterpret_cast<__half2*>(sp1a + 4) = __floats2half2_rn(tot_acc[mb][0][6] * w1, tot_acc[mb][0][7] * w1);
            *reinterpret_cast<__half2*>(sp1b)     = __floats2half2_rn(tot_acc[mb][1][2] * w1, tot_acc[mb][1][3] * w1);
            *reinterpret_cast<__half2*>(sp1b + 4) = __floats2half2_rn(tot_acc[mb][1][6] * w1, tot_acc[mb][1][7] * w1);
          }
        }
      }
      __syncthreads();
      if (col_valid) {
        for (int rr = row_base_e; rr < 64; rr += row_step_e) {
          const int g_rr = row_lo + rr;
          const int rt = __ldg(sr_tile + g_rr);
          if (rt >= 0) {
            const int64_t dst_row = SORTED_OUT
                ? (static_cast<int64_t>(m_tile) * BM + g_rr)
                : static_cast<int64_t>(rt);
            const int sw_c = col_u4_e ^ (rr & 7);
            __stcs(
                reinterpret_cast<uint4*>(C_out + dst_row * out_stride + out_col),
                *reinterpret_cast<const uint4*>(sm.u.epilogue + rr * 256 + (sw_c << 3)));
          }
        }
      }
    }
    if (t_loc + 1 < NTILES_PER_CTA) __syncthreads();
  }
}

template <int TOP_K>
__global__ void reduce_w2_slice_kernel(
    const __half* __restrict__ w2_tmp,
    __half* __restrict__ out,
    int M, int H, int slice_off, int slice_w, int dyn_top_k) {
  const int v8_per_row = slice_w >> 3;
  const int64_t total_v8 = static_cast<int64_t>(M) * v8_per_row;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_v8) return;
  const int tok = static_cast<int>(idx / v8_per_row);
  const int c8 = static_cast<int>(idx % v8_per_row);
  const int tk = (TOP_K > 0) ? TOP_K : dyn_top_k;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4* base = reinterpret_cast<const uint4*>(w2_tmp + static_cast<int64_t>(tok) * tk * slice_w) + c8;
  if constexpr (TOP_K > 0) {
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      const uint4 v = __ldg(base + static_cast<int64_t>(k) * v8_per_row);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __half22float2(h2[p]);
        acc[2 * p] += f.x;
        acc[2 * p + 1] += f.y;
      }
    }
  } else {
    for (int k = 0; k < dyn_top_k; ++k) {
      const uint4 v = __ldg(base + static_cast<int64_t>(k) * v8_per_row);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __half22float2(h2[p]);
        acc[2 * p] += f.x;
        acc[2 * p + 1] += f.y;
      }
    }
  }
  uint4 o;
  __half2* oh = reinterpret_cast<__half2*>(&o);
#pragma unroll
  for (int p = 0; p < 4; ++p) oh[p] = __floats2half2_rn(acc[2 * p], acc[2 * p + 1]);
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H + slice_off + (c8 << 3)) = o;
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
    int mode,
    bool skip_reduce = false,
    std::optional<torch::Tensor> inv_perm = std::nullopt,
    bool skip_sort = false) {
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
    if (M <= 4) {
      sel = 0;
    } else if (M <= 256) {
      sel = 1;
    } else if (M <= 448) {
      sel = 2;
    } else if (M <= 2048) {
      sel = 3;
    } else {
      sel = 4;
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

    if (M <= 2 && (H % 64 == 0)) {
      dim3 g2(H >> 5, M);
      const size_t smem2 = static_cast<size_t>(top_k) * I * sizeof(__half) + 8 * 32 * sizeof(float);
      fp8_decode_w2_reduce_h32_kernel<<<g2, 128, smem2, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, ids_ptr, wt_ptr, out_ptr, E_local, H, I, top_k);
    } else {
      dim3 g2(H >> 6, M);
      const size_t smem2 = static_cast<size_t>(top_k) * I * sizeof(__half) + 8 * 64 * sizeof(float);
      fp8_decode_w2_reduce_v2_kernel<8><<<g2, 256, smem2, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, ids_ptr, wt_ptr, out_ptr, E_local, H, I, top_k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }


  int32_t* sr_ptr = sorted_routes.data_ptr<int32_t>();
  int32_t* te_ptr = tile_experts.data_ptr<int32_t>();
  int32_t* tt_ptr = total_tiles.data_ptr<int32_t>();

  if (out_f32_buf.scalar_type() == at::kHalf && (H % 128 == 0)) {
    const bool sorted_w2 = inv_perm.has_value() && inv_perm->numel() >= num_routes;
    int32_t* inv_perm_ptr = sorted_w2 ? inv_perm->data_ptr<int32_t>() : nullptr;
    const int n_slice = sorted_w2 ? H : static_cast<int>(out_f32_buf.numel() / num_routes);
    __half* w2_tmp_ptr = reinterpret_cast<__half*>(out_f32_buf.data_ptr<at::Half>());
    static const bool use_v5 = []() {
      const char* e = std::getenv("SGLANG_SM70_FP8_MOE_V5");
      return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    static const bool use_v5b = []() {
      const char* e = std::getenv("SGLANG_SM70_FP8_MOE_V5B");
      return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    auto run_v4b = [&](auto bm_tag, auto nt_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      constexpr int NT = decltype(nt_tag)::value;
      const int max_tiles = std::min(num_routes, (num_routes + BM - 1) / BM + E_local);
      if (num_routes >= 4096 && E_local <= 512) {
        static thread_local int32_t* d_par_hist[8] = {nullptr};
        int dev_id = x.get_device();
        if (dev_id >= 0 && dev_id < 8) {
          if (d_par_hist[dev_id] == nullptr) {
            cudaMalloc(&d_par_hist[dev_id], kParSortCTAs * 512 * sizeof(int32_t));
          }
          sort_routes_v5_hist_kernel<<<kParSortCTAs, 256, 0, stream>>>(
              ids_ptr, d_par_hist[dev_id], num_routes, E_local);
          sort_routes_v5_scan_kernel<BM><<<1, 512, 0, stream>>>(
              d_par_hist[dev_id], sr_ptr, te_ptr, tt_ptr, E_local);
          sort_routes_v5_scatter_kernel<<<kParSortCTAs, 256, 0, stream>>>(
              ids_ptr, d_par_hist[dev_id], sr_ptr, inv_perm_ptr, num_routes, E_local);
        } else {
          sort_routes_v4_kernel<BM><<<1, 512, 0, stream>>>(
              ids_ptr, sr_ptr, te_ptr, tt_ptr, inv_perm_ptr, num_routes, E_local);
        }
      } else {
        sort_routes_v4_kernel<BM><<<1, 512, 0, stream>>>(
            ids_ptr, sr_ptr, te_ptr, tt_ptr, inv_perm_ptr, num_routes, E_local);
      }
      const bool sorted_inter =
          use_v5 && I == 128 && (BM == 64 || BM == 32) &&
          (static_cast<int64_t>(inter_buf.size(0)) >= static_cast<int64_t>(max_tiles) * BM);
      if (use_v5 && I == 128 && (BM == 64 || BM == 32)) {
        static bool v5_carveout_set = false;
        if (!v5_carveout_set) {
          cudaFuncSetAttribute(fp8_hmma_v5_w13_kernel<64, 512, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w13_kernel<64, 512, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w13_kernel<32, 256, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w13_kernel<32, 256, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<64, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<64, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<64, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<64, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<32, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<32, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(fp8_hmma_v5_w2_kernel<32, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          auto set_v5b_attr = [](auto fn, size_t dyn_smem) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
          };
          set_v5b_attr(fp8_hmma_v5b_w13_kernel<64, 256, false>, sizeof(V5W13Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w13_kernel<64, 256, true>,  sizeof(V5W13Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 8, false, false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 8, true,  false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 8, false, true>,  sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 8, true,  true>,  sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 4, false, false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 4, true,  false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 4, false, true>,  sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 4, true,  true>,  sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 2, false, false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 2, true,  false>, sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 2, false, true>,  sizeof(V5bW2Smem<64>));
          set_v5b_attr(fp8_hmma_v5b_w2_reuseA_kernel<64, 256, 2, true,  true>,  sizeof(V5bW2Smem<64>));
          v5_carveout_set = true;
        }
        dim3 gw13(1, max_tiles);
        if constexpr (BM == 64) {
          if (use_v5b && H <= 4096) {
            if (sorted_inter) {
              fp8_hmma_v5b_w13_kernel<64, 256, true><<<gw13, 256, sizeof(V5W13Smem<64>), stream>>>(
                  x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                  E_local, H, top_k);
            } else {
              fp8_hmma_v5b_w13_kernel<64, 256, false><<<gw13, 256, sizeof(V5W13Smem<64>), stream>>>(
                  x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                  E_local, H, top_k);
            }
          } else if (sorted_inter) {
            fp8_hmma_v5_w13_kernel<64, 512, true><<<gw13, 512, 0, stream>>>(
                x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                E_local, H, top_k);
          } else {
            fp8_hmma_v5_w13_kernel<64, 512, false><<<gw13, 512, 0, stream>>>(
                x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                E_local, H, top_k);
          }
        } else if constexpr (BM == 32) {
          if (sorted_inter) {
            fp8_hmma_v5_w13_kernel<32, 256, true><<<gw13, 256, 0, stream>>>(
                x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                E_local, H, top_k);
          } else {
            fp8_hmma_v5_w13_kernel<32, 256, false><<<gw13, 256, 0, stream>>>(
                x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
                E_local, H, top_k);
          }
        }
      } else {
        const int n13_blks = ((2 * I) + 127) / 128;
        dim3 gw13(n13_blks, max_tiles);
        fp8_hmma_v4b_kernel<BM, NT, 0, false><<<gw13, NT, 0, stream>>>(
            x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, inter_ptr,
            E_local, 2 * I, H, top_k, 0, I);
      }
      for (int sl = 0; sl < H; sl += n_slice) {
        const int sw = std::min(n_slice, H - sl);
        if (use_v5 && I == 128 && (sw % 256 == 0) && (BM == 64 || BM == 32)) {
          dim3 gw2(sw / 256, max_tiles);
          if constexpr (BM == 64) {
            auto launch_w2_v5b = [&](auto nt_tag) {
              constexpr int NT_CTA = decltype(nt_tag)::value;
              dim3 gw2b(sw / (256 * NT_CTA), max_tiles);
              if (sorted_w2 && sorted_inter) {
                fp8_hmma_v5b_w2_reuseA_kernel<64, 256, NT_CTA, true, true><<<gw2b, 256, sizeof(V5bW2Smem<64>), stream>>>(
                    inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                    E_local, H, sl / 64, sw);
              } else if (sorted_w2) {
                fp8_hmma_v5b_w2_reuseA_kernel<64, 256, NT_CTA, true, false><<<gw2b, 256, sizeof(V5bW2Smem<64>), stream>>>(
                    inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                    E_local, H, sl / 64, sw);
              } else if (sorted_inter) {
                fp8_hmma_v5b_w2_reuseA_kernel<64, 256, NT_CTA, false, true><<<gw2b, 256, sizeof(V5bW2Smem<64>), stream>>>(
                    inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                    E_local, H, sl / 64, sw);
              } else {
                fp8_hmma_v5b_w2_reuseA_kernel<64, 256, NT_CTA, false, false><<<gw2b, 256, sizeof(V5bW2Smem<64>), stream>>>(
                    inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                    E_local, H, sl / 64, sw);
              }
            };
            if (use_v5b && (sw % 2048 == 0) && M >= 3072 && M < 6144) {
              launch_w2_v5b(std::integral_constant<int, 8>{});
            } else if (use_v5b && (sw % 1024 == 0)) {
              launch_w2_v5b(std::integral_constant<int, 4>{});
            } else if (use_v5b && (sw % 512 == 0)) {
              launch_w2_v5b(std::integral_constant<int, 2>{});
            } else if (sorted_w2 && sorted_inter) {
              fp8_hmma_v5_w2_kernel<64, true, true><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else if (sorted_w2) {
              fp8_hmma_v5_w2_kernel<64, true, false><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else if (sorted_inter) {
              fp8_hmma_v5_w2_kernel<64, false, true><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else {
              fp8_hmma_v5_w2_kernel<64, false, false><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            }
          } else if constexpr (BM == 32) {
            if (sorted_w2 && sorted_inter) {
              fp8_hmma_v5_w2_kernel<32, true, true><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else if (sorted_w2) {
              fp8_hmma_v5_w2_kernel<32, true, false><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else if (sorted_inter) {
              fp8_hmma_v5_w2_kernel<32, false, true><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            } else {
              fp8_hmma_v5_w2_kernel<32, false, false><<<gw2, 256, 0, stream>>>(
                  inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                  E_local, H, sl / 64, sw);
            }
          }
        } else {
          dim3 gw2((sw + 127) / 128, max_tiles);
          if (I == 128) {
            fp8_hmma_v4b_kernel<BM, NT, 1, true><<<gw2, NT, 0, stream>>>(
                inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                E_local, H, I, top_k, sl / 64, sw);
          } else {
            fp8_hmma_v4b_kernel<BM, NT, 1, false><<<gw2, NT, 0, stream>>>(
                inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
                E_local, H, I, top_k, sl / 64, sw);
          }
        }
        if (!(skip_reduce && n_slice == H)) {
          const int64_t tot_v8 = static_cast<int64_t>(M) * (sw >> 3);
          const int rgrid = static_cast<int>((tot_v8 + 255) / 256);
          if (top_k == 8) {
            reduce_w2_slice_kernel<8><<<rgrid, 256, 0, stream>>>(
                w2_tmp_ptr, out_ptr, M, H, sl, sw, 8);
          } else {
            reduce_w2_slice_kernel<0><<<rgrid, 256, 0, stream>>>(
                w2_tmp_ptr, out_ptr, M, H, sl, sw, top_k);
          }
        }
      }
    };
    auto run_v4c = [&](auto kw_tag, auto nw_tag) {
      constexpr int KW = decltype(kw_tag)::value;
      constexpr int NW = decltype(nw_tag)::value;
      constexpr int BM = 8;
      const int max_tiles = std::min(num_routes, (num_routes + BM - 1) / BM + E_local);
      if (!skip_sort) {
        sort_routes_v4_kernel<BM><<<1, 512, 0, stream>>>(
            ids_ptr, sr_ptr, te_ptr, tt_ptr, inv_perm_ptr, num_routes, E_local);
      }
      dim3 gw13((2 * I) >> 6, max_tiles);
      if constexpr (KW == 16) {
        fp8_hmma_v4c_w13_k16_kernel<1><<<gw13, 512, 0, stream>>>(
            x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
            E_local, 2 * I, H, top_k);
      } else if constexpr (KW == 17) {
        fp8_hmma_v4c_w13_k16_kernel<0><<<gw13, 512, 0, stream>>>(
            x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
            E_local, 2 * I, H, top_k);
      } else {
        fp8_hmma_v4c_w13_kernel<KW><<<gw13, KW * 32, 0, stream>>>(
            x_ptr, w13_ptr, s13_ptr, sr_ptr, te_ptr, tt_ptr, inter_ptr,
            E_local, 2 * I, H, top_k);
      }
      for (int sl = 0; sl < H; sl += n_slice) {
        const int sw = std::min(n_slice, H - sl);
        dim3 gw2((sw + NW * 64 - 1) / (NW * 64), max_tiles);
        fp8_hmma_v4c_w2_kernel<NW><<<gw2, NW * 32, 0, stream>>>(
            inter_ptr, w2_ptr, s2_ptr, sr_ptr, te_ptr, tt_ptr, wt_ptr, w2_tmp_ptr,
            E_local, H, sl / 64, sw);
        if (!(skip_reduce && n_slice == H)) {
          const int64_t tot_v8 = static_cast<int64_t>(M) * (sw >> 3);
          const int rgrid = static_cast<int>((tot_v8 + 255) / 256);
          if (top_k == 8) {
            reduce_w2_slice_kernel<8><<<rgrid, 256, 0, stream>>>(
                w2_tmp_ptr, out_ptr, M, H, sl, sw, 8);
          } else {
            reduce_w2_slice_kernel<0><<<rgrid, 256, 0, stream>>>(
                w2_tmp_ptr, out_ptr, M, H, sl, sw, top_k);
          }
        }
      }
    };
    if (sel == 10) {
      run_v4c(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
    } else if (sel == 11) {
      run_v4c(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    } else if (sel == 12) {
      run_v4c(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
    } else if (sel == 13) {
      run_v4c(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
    } else if (sel == 1) {
      if (I == 128 && (H % 128 == 0) && (H % 256 == 0)) {
        if (M <= 12) {
          run_v4c(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
        } else if (M <= 20 && H == 2048) {
          run_v4c(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        } else if (M <= 40) {
          run_v4c(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else if (M <= 56 && H == 2048) {
          run_v4c(std::integral_constant<int, 17>{}, std::integral_constant<int, 4>{});
        } else {
          run_v4c(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
        }
      } else {
        run_v4b(std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{});
      }
    } else if (sel == 2) {
      run_v4b(std::integral_constant<int, 16>{}, std::integral_constant<int, 128>{});
    } else if (sel == 3) {
      run_v4b(std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{});
    } else {
      run_v4b(std::integral_constant<int, 64>{}, std::integral_constant<int, 256>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Fallback atomic path (used if caller passes FP32 out_f32_buf directly)
  const int BM = (sel <= 2) ? 16 : 32;
  const int max_tiles = (num_routes + BM - 1) / BM + E_local;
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
  m.def("shared_down_gate_add_inplace", &sm70_fp8_moe::shared_down_gate_add_inplace,
        "Fused final_out += sigmoid(x @ w_gate^T) * (shared_inter @ w_down^T)",
        py::arg("final_out"), py::arg("shared_inter"), py::arg("w_down"),
        py::arg("x"), py::arg("w_gate"), py::arg("pre_gate") = std::nullopt);
  m.def("shared_down_gate_reduce_w2_f16", &sm70_fp8_moe::shared_down_gate_reduce_w2_f16,
        "Fused shared-expert HMMA down*sigmoid(gate) + MoE topk-8 w2 reduction",
        py::arg("final_out"), py::arg("w2_tmp"), py::arg("shared_inter"),
        py::arg("w_down"), py::arg("x"), py::arg("w_gate"),
        py::arg("pre_gate") = std::nullopt);
  m.def("shared_gate_add_inplace", &sm70_fp8_moe::shared_gate_add_inplace,
        "Fused final_out += sigmoid(x @ w_gate^T) * shared_out");
  m.def("topk8_e256_softmax_silu_mul_gate", &sm70_fp8_moe::topk8_e256_softmax_silu_mul_gate, "Fused TopK-8 softmax + shared SiLU*Mul + shared gate sigmoid");
  m.def("topk8_e256_softmax_silu_mul_sort_v4", &sm70_fp8_moe::topk8_e256_softmax_silu_mul_sort_v4,
        "Single-CTA fused TopK-8 softmax + shared SiLU*Mul + optional gate + sort_routes_v4<8>",
        py::arg("fused_out"), py::arg("topk_weights"), py::arg("topk_ids"),
        py::arg("shared_inter"), py::arg("shared_gate"),
        py::arg("sorted_routes"), py::arg("tile_experts"), py::arg("total_tiles"));
  m.def("topk8_e256_softmax_silu_mul", &sm70_fp8_moe::topk8_e256_softmax_silu_mul,
        "Fused topk-8 softmax + shared expert SiLU*Mul on [M, 256+2*I_s]");
  m.def("topk8_e256_softmax", &sm70_fp8_moe::topk8_e256_softmax,
        "Fast 1-CTA-per-token topk-8 softmax for E=256");
  m.def("fp8_moe_forward", &sm70_fp8_moe::fp8_moe_forward,
        "Volta SM70 Block-128x128 FP8 MoE forward (decode + HMMA grouped prefill)",
        py::arg("x"), py::arg("w13_q"), py::arg("s13_256"), py::arg("w2_q"),
        py::arg("s2_256"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("inter_buf"), py::arg("out_f32_buf"), py::arg("sorted_routes"),
        py::arg("tile_experts"), py::arg("total_tiles"), py::arg("out"),
        py::arg("mode"), py::arg("skip_reduce") = false,
        py::arg("inv_perm") = std::nullopt, py::arg("skip_sort") = false);
}
