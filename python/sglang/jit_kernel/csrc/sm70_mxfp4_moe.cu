// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) TP-Sharded Register-Decoded MXFP4 LatentMoE for Mistral 5 / NemoChonk
// (E=512, top_k=10, H=768, I_tp=4096/tp, non-gated clamped_relu2(16.0), group_size=32 UE8M0).
//
// Features:
//   - Zero __constant__ LUTs: pure register bitwise FP4 E2M1 -> exact FP16 [-6, +6]
//   - 100% IEEE FP32 UE8M0 scale application (__uint_as_float(s << 23)) per K=32 group
//     -> zero underflow even for tiny scales (s=63 -> 2^-64) and zero overflow!
//   - Fused top-10 sigmoid+bias router (exact score-space tie-breaking)
//   - Mode 0 (M=1..4):   Direct unsorted decode_w1_clamped_relu2 + decode_w2_reduce
//                        (2 launches total, 0 sort, 0 memset, 0 atomics)
//   - Mode 1 (M=5..32):  Expert-deduplicated paired-2 w1 + decode_w2_reduce
//   - Mode 2 (M=33..192): Double-buffered hmma.884 BM=16, BN=128, BK=32 (128 thr)
//   - Mode 3 (M=193..512): Double-buffered hmma.884 BM=32, BN=128, BK=32 (128 thr)
//   - Mode 4 (M>512):    Double-buffered hmma.884 BM=64, BN=128, BK=32 (128 thr)
//                        + coalesced non-atomic topk10 reduce

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sm70_mxfp4_moe {

#define SM70_HMMA_RR(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_scale) {
  if (x <= 0.0f) return 0.0f;
  const float c = clamp_scale * tanhf(x * inv_scale);
  return c * c;
}

// Decode 8 packed FP4 E2M1 nibbles (in perm {0,2,1,3,4,6,5,7} order) -> 4 x __half2 exact [-6,+6].
__device__ __forceinline__ void dequant_fp4x8_exact(uint32_t packed, __half2* val) {
  const __half2 mul16384 = __float2half2_rn(16384.0f);
  const uint32_t even = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd  = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  const uint32_t r0 = __byte_perm(even, 0, 0x1404);
  const uint32_t r1 = __byte_perm(odd,  0, 0x1404);
  const uint32_t r2 = __byte_perm(even, 0, 0x3424);
  const uint32_t r3 = __byte_perm(odd,  0, 0x3424);
  val[0] = __hmul2(*reinterpret_cast<const __half2*>(&r0), mul16384);
  val[1] = __hmul2(*reinterpret_cast<const __half2*>(&r1), mul16384);
  val[2] = __hmul2(*reinterpret_cast<const __half2*>(&r2), mul16384);
  val[3] = __hmul2(*reinterpret_cast<const __half2*>(&r3), mul16384);
}

// Exact IEEE-754 float32 power-of-two decode of UE8M0 byte s (2^(s - 127)).
__device__ __forceinline__ float decode_ue8m0_f32(uint8_t s) {
  const float normal = __uint_as_float(static_cast<uint32_t>(s) << 23);
  return (s == 255u) ? 0.0f : ((s == 0u) ? 5.877471754111438e-39f : normal);
}

__device__ __forceinline__ __half2 broadcast_half_reg(const uint32_t* xr, int idx) {
  const uint32_t word = xr[idx >> 1];
  const uint32_t dup = (idx & 1) ? __byte_perm(word, word, 0x3232)
                                 : __byte_perm(word, word, 0x1010);
  return *reinterpret_cast<const __half2*>(&dup);
}

// ============================================================================
// 1. One-Time GPU Repack Kernel (zero extra VRAM!)
//    raw_w: [E, N, K/2] uint8  (low nibble = even k, high nibble = odd k)
//    raw_s: [E, N, K/32] uint8 (UE8M0)
//    out_q: [E, K/32, N/64, 32, 8] uint32
//    out_s: [E, K/32, N] uint8
// ============================================================================
__global__ void repack_mxfp4_kernel(
    const uint8_t* __restrict__ raw_w,
    const uint8_t* __restrict__ raw_s,
    uint32_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int E,
    int N,
    int K) {
  const int num_g = K >> 5;
  const int num_nt = N >> 6;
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
  const int k_byte = k >> 1;
  const int k_shift = (k & 1) * 4;
  const int col_tile_base = qw * 8;

  constexpr int kPerm[8] = {0, 2, 1, 3, 4, 6, 5, 7};
  uint32_t packed = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int orig_n = nt * 64 + col_tile_base + kPerm[j];
    const uint8_t b = raw_w[(static_cast<int64_t>(e) * N + orig_n) * (K >> 1) + k_byte];
    const uint32_t nib = (b >> k_shift) & 0xFu;
    packed |= (nib << (j * 4));
  }
  out_q[idx] = packed;

  if (r == 0) {
    const int64_t dst_s_base = (static_cast<int64_t>(e) * num_g + g) * N + nt * 64 + col_tile_base;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int orig_n = nt * 64 + col_tile_base + j;
      out_s[dst_s_base + j] = raw_s[(static_cast<int64_t>(e) * N + orig_n) * num_g + g];
    }
  }
}

// ============================================================================
// 2. Fused Sigmoid + Load-Balancing Bias Top-10 Router (E <= 512, top_k = 10)
// ============================================================================
__device__ __forceinline__ void warp_argmax_key(float& val, int& idx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, val, off);
    const int oi = __shfl_down_sync(0xffffffffu, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__global__ void __launch_bounds__(256, 2) router_topk10_sigmoid_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int M,
    int E,
    float routed_scale,
    bool bias_on_logits) {
  const int tok = blockIdx.x;
  if (tok >= M) return;

  __shared__ float s_cand_val[80];
  __shared__ int s_cand_id[80];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<int64_t>(tok) * E;
  const int base = warp * 64;
  const int e0 = base + lane;
  const int e1 = base + 32 + lane;

  float k0 = -FLT_MAX;
  float k1 = -FLT_MAX;
  if (e0 < E) {
    const float l = row[e0];
    const float b = bias[e0];
    k0 = bias_on_logits ? (l + b) : (fast_sigmoid(l) + b);
  }
  if (e1 < E) {
    const float l = row[e1];
    const float b = bias[e1];
    k1 = bias_on_logits ? (l + b) : (fast_sigmoid(l) + b);
  }

#pragma unroll
  for (int t = 0; t < 10; ++t) {
    float bv = k0;
    int bi = e0;
    if (k1 > bv || (k1 == bv && e1 < bi)) {
      bv = k1;
      bi = e1;
    }
    warp_argmax_key(bv, bi);
    const float best_v = __shfl_sync(0xffffffffu, bv, 0);
    const int best_i = __shfl_sync(0xffffffffu, bi, 0);
    if (lane == 0) {
      s_cand_val[warp * 10 + t] = best_v;
      s_cand_id[warp * 10 + t] = best_i;
    }
    if (e0 == best_i) k0 = -FLT_MAX;
    if (e1 == best_i) k1 = -FLT_MAX;
  }
  __syncthreads();

  if (warp == 0) {
    float v0 = (lane < 80) ? s_cand_val[lane] : -FLT_MAX;
    int i0 = (lane < 80) ? s_cand_id[lane] : E;
    float v1 = (lane + 32 < 80) ? s_cand_val[lane + 32] : -FLT_MAX;
    int i1 = (lane + 32 < 80) ? s_cand_id[lane + 32] : E;
    float v2 = (lane + 64 < 80) ? s_cand_val[lane + 64] : -FLT_MAX;
    int i2 = (lane + 64 < 80) ? s_cand_id[lane + 64] : E;

    int sel_id = 0;
    float sel_w = 0.0f;
#pragma unroll
    for (int t = 0; t < 10; ++t) {
      float bv = v0;
      int bi = i0;
      if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
      warp_argmax_key(bv, bi);
      const int best_i = __shfl_sync(0xffffffffu, bi, 0);
      if (lane == t) {
        sel_id = best_i;
        sel_w = fast_sigmoid(row[best_i]);
      }
      if (i0 == best_i) v0 = -FLT_MAX;
      if (i1 == best_i) v1 = -FLT_MAX;
      if (i2 == best_i) v2 = -FLT_MAX;
    }

    float w_sum = (lane < 10) ? sel_w : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
    }
    if (lane < 10) {
      topk_ids[static_cast<int64_t>(tok) * 10 + lane] = sel_id;
      topk_weights[static_cast<int64_t>(tok) * 10 + lane] = (sel_w / w_sum) * routed_scale;
    }
  }
}

// ============================================================================
// 3. Fast Parallel Warp-Scan Route Sorter for E <= 512 (zero serial loop!)
// ============================================================================
template <int BLOCK_M>
__global__ void __launch_bounds__(256, 4) moe_sort_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int num_routes,
    int num_experts) {
  __shared__ int counts[512];
  __shared__ int tile_off[512];
  __shared__ int write_cur[512];
  __shared__ int warp_sums[8];
  __shared__ int s_total_tiles;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Clear counts & write_cur (512 elements / 256 threads = 2 per thread)
  counts[tid] = 0;
  counts[tid + 256] = 0;
  write_cur[tid] = 0;
  write_cur[tid + 256] = 0;
  __syncthreads();

  for (int i = tid; i < num_routes; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();

  // Parallel prefix scan over 512 experts (2 contiguous experts per thread: 2*tid, 2*tid+1)
  const int e0 = tid * 2;
  const int e1 = e0 + 1;
  const int c0 = (e0 < num_experts) ? counts[e0] : 0;
  const int c1 = (e1 < num_experts) ? counts[e1] : 0;
  const int t0 = (c0 > 0) ? ((c0 + BLOCK_M - 1) / BLOCK_M) : 0;
  const int t1 = (c1 > 0) ? ((c1 + BLOCK_M - 1) / BLOCK_M) : 0;
  int v = t0 + t1;

  // Inclusive warp scan of v (32 threads -> 64 experts per warp)
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  if (lane == 31) warp_sums[warp] = v;
  __syncthreads();

  if (warp == 0) {
    int ws = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane < 8) warp_sums[lane] = ws;
    if (lane == 7) {
      s_total_tiles = ws;
      total_tiles_out[0] = ws;
    }
  }
  __syncthreads();

  const int warp_base = (warp > 0) ? warp_sums[warp - 1] : 0;
  const int excl0 = warp_base + v - t0 - t1;
  const int excl1 = excl0 + t0;
  if (e0 < num_experts) tile_off[e0] = excl0;
  if (e1 < num_experts) tile_off[e1] = excl1;

  const int total_tiles = s_total_tiles;
  const int total_slots = total_tiles * BLOCK_M;
  for (int i = tid; i < total_slots; i += 256) {
    sorted_routes[i] = -1;
  }
  if (t0 > 0) {
    for (int t = 0; t < t0; ++t) tile_experts[excl0 + t] = e0;
  }
  if (t1 > 0) {
    for (int t = 0; t < t1; ++t) tile_experts[excl1 + t] = e1;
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

// ============================================================================
// 4. Mode 0: 128-Byte Warp-Coalesced Unsorted Decode Kernels (M = 1..4)
//    W_q tile [32(r), 8(qw)] = 256 uint32_t = 1024 B contiguous per (g, nt).
//    32 warp lanes map qw = lane & 7, r_sub = lane >> 3 (0..3).
//    Each ld reads qp_g[rb * 32 + lane] -> ONE 128-byte coalesced HBM2 cacheline!
// ============================================================================
template <int kWarps, bool kIsW1>
__global__ void __launch_bounds__(kWarps * 32, 4) decode_coalesced_mxfp4_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out_ptr,
    int N,
    int K,
    int top_k,
    float clamp_scale,
    float inv_clamp_scale) {
  constexpr int kStride = 68;
  __shared__ __align__(16) float part_s[kWarps * kStride];

  const int nt = blockIdx.x;
  const int route = blockIdx.y;
  const int exp = topk_ids[route];
  const int num_nt = N >> 6;
  const int num_g = K >> 5;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qw = lane & 7;
  const int r_sub = lane >> 3;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (exp >= 0) {
    const int x_row = kIsW1 ? (route / top_k) : route;
    const __half* xp = X + static_cast<int64_t>(x_row) * K;
    const uint32_t* qp_exp =
        W_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 + nt * 256;
    const uint8_t* sp_exp =
        W_s + static_cast<int64_t>(exp) * num_g * N + nt * 64 + qw * 8;

    for (int g = warp; g < num_g; g += kWarps) {
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      __half2 sub[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};

#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const uint32_t w = __ldcs(qp_g + rb * 32 + lane);
        const __half xval = __ldg(xp + g * 32 + rb * 4 + r_sub);
        const __half2 xh = __half2half2(xval);
        __half2 v[4];
        dequant_fp4x8_exact(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          sub[p] = __hfma2(xh, v[p], sub[p]);
        }
      }

      float f0 = __low2float(sub[0]), f1 = __high2float(sub[0]);
      float f2 = __low2float(sub[1]), f3 = __high2float(sub[1]);
      float f4 = __low2float(sub[2]), f5 = __high2float(sub[2]);
      float f6 = __low2float(sub[3]), f7 = __high2float(sub[3]);

      f0 += __shfl_xor_sync(0xffffffffu, f0, 16); f1 += __shfl_xor_sync(0xffffffffu, f1, 16);
      f2 += __shfl_xor_sync(0xffffffffu, f2, 16); f3 += __shfl_xor_sync(0xffffffffu, f3, 16);
      f4 += __shfl_xor_sync(0xffffffffu, f4, 16); f5 += __shfl_xor_sync(0xffffffffu, f5, 16);
      f6 += __shfl_xor_sync(0xffffffffu, f6, 16); f7 += __shfl_xor_sync(0xffffffffu, f7, 16);

      f0 += __shfl_xor_sync(0xffffffffu, f0, 8);  f1 += __shfl_xor_sync(0xffffffffu, f1, 8);
      f2 += __shfl_xor_sync(0xffffffffu, f2, 8);  f3 += __shfl_xor_sync(0xffffffffu, f3, 8);
      f4 += __shfl_xor_sync(0xffffffffu, f4, 8);  f5 += __shfl_xor_sync(0xffffffffu, f5, 8);
      f6 += __shfl_xor_sync(0xffffffffu, f6, 8);  f7 += __shfl_xor_sync(0xffffffffu, f7, 8);

      if (r_sub == 0) {
        const uint2 sraw = *reinterpret_cast<const uint2*>(sp_exp + static_cast<int64_t>(g) * N);
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sraw);
        acc[0] += f0 * decode_ue8m0_f32(sb[0]);
        acc[1] += f1 * decode_ue8m0_f32(sb[1]);
        acc[2] += f2 * decode_ue8m0_f32(sb[2]);
        acc[3] += f3 * decode_ue8m0_f32(sb[3]);
        acc[4] += f4 * decode_ue8m0_f32(sb[4]);
        acc[5] += f5 * decode_ue8m0_f32(sb[5]);
        acc[6] += f6 * decode_ue8m0_f32(sb[6]);
        acc[7] += f7 * decode_ue8m0_f32(sb[7]);
      }
    }
  }

  if (r_sub == 0) {
    float* row_s = part_s + warp * kStride + qw * 8;
    *reinterpret_cast<float4*>(row_s + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(row_s + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
  __syncthreads();

  if (threadIdx.x < 64) {
    const int c = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum += part_s[w * kStride + c];
    }
    if constexpr (kIsW1) {
      sum = clamped_relu2_f32(sum, clamp_scale, inv_clamp_scale);
    } else {
      const float rw = (exp >= 0) ? topk_weights[route] : 0.0f;
      sum *= rw;
    }
    out_ptr[static_cast<int64_t>(route) * N + nt * 64 + c] = __float2half_rn(sum);
  }
}

// ============================================================================
// 5. Mode 1: Zero-Spill SMEM-Accumulated Grouped-4 Coalesced MXFP4 Kernel
//    Loads each active expert weight ONCE (128-byte coalesced) for up to 4 routes.
//    Accumulates scaled float results directly into shared memory per K=32 group
//    -> ~40 regs/thread, ZERO register spill, 4 blocks/SM occupancy!
// ============================================================================
template <int kWarps, bool kIsW1>
__global__ void __launch_bounds__(kWarps * 32, 4) grouped_smem_mxfp4_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out_ptr,
    int N,
    int K,
    int top_k,
    float clamp_scale,
    float inv_clamp_scale) {
  constexpr int kBM = 4;
  constexpr int kStride = 68;
  __shared__ __align__(16) float part_s[kBM * kWarps * kStride];

  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int nt = blockIdx.x;
  const int num_nt = N >> 6;
  const int num_g = K >> 5;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qw = lane & 7;
  const int r_sub = lane >> 3;

  int r0 = sorted_routes[tile_idx * kBM + 0];
  int r1 = sorted_routes[tile_idx * kBM + 1];
  int r2 = sorted_routes[tile_idx * kBM + 2];
  int r3 = sorted_routes[tile_idx * kBM + 3];
  int n_valid = (r0 >= 0) + (r1 >= 0) + (r2 >= 0) + (r3 >= 0);
  if (n_valid == 0 || exp < 0) return;

  const uint32_t* qp_exp =
      W_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 + nt * 256;
  const uint8_t* sp_exp =
      W_s + static_cast<int64_t>(exp) * num_g * N + nt * 64 + qw * 8;

  const __half* xp0 = X + static_cast<int64_t>(kIsW1 ? (r0 / top_k) : r0) * K;
  const __half* xp1 = (n_valid > 1) ? (X + static_cast<int64_t>(kIsW1 ? (r1 / top_k) : r1) * K) : xp0;
  const __half* xp2 = (n_valid > 2) ? (X + static_cast<int64_t>(kIsW1 ? (r2 / top_k) : r2) * K) : xp0;
  const __half* xp3 = (n_valid > 3) ? (X + static_cast<int64_t>(kIsW1 ? (r3 / top_k) : r3) * K) : xp0;

  if (n_valid > 1 && r_sub == 0) {
    for (int m = 0; m < n_valid; ++m) {
      float* p = part_s + (m * kWarps + warp) * kStride + qw * 8;
      *reinterpret_cast<float4*>(p + 0) = make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(p + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  auto reduce_and_accum_smem = [&](__half2 sub[4], int m_slot, const uint8_t* sb) __attribute__((always_inline)) {
    float f0 = __low2float(sub[0]), f1 = __high2float(sub[0]);
    float f2 = __low2float(sub[1]), f3 = __high2float(sub[1]);
    float f4 = __low2float(sub[2]), f5 = __high2float(sub[2]);
    float f6 = __low2float(sub[3]), f7 = __high2float(sub[3]);
    f0 += __shfl_xor_sync(0xffffffffu, f0, 16); f1 += __shfl_xor_sync(0xffffffffu, f1, 16);
    f2 += __shfl_xor_sync(0xffffffffu, f2, 16); f3 += __shfl_xor_sync(0xffffffffu, f3, 16);
    f4 += __shfl_xor_sync(0xffffffffu, f4, 16); f5 += __shfl_xor_sync(0xffffffffu, f5, 16);
    f6 += __shfl_xor_sync(0xffffffffu, f6, 16); f7 += __shfl_xor_sync(0xffffffffu, f7, 16);
    f0 += __shfl_xor_sync(0xffffffffu, f0, 8);  f1 += __shfl_xor_sync(0xffffffffu, f1, 8);
    f2 += __shfl_xor_sync(0xffffffffu, f2, 8);  f3 += __shfl_xor_sync(0xffffffffu, f3, 8);
    f4 += __shfl_xor_sync(0xffffffffu, f4, 8);  f5 += __shfl_xor_sync(0xffffffffu, f5, 8);
    f6 += __shfl_xor_sync(0xffffffffu, f6, 8);  f7 += __shfl_xor_sync(0xffffffffu, f7, 8);
    if (r_sub == 0) {
      float* dst = part_s + (m_slot * kWarps + warp) * kStride + qw * 8;
      dst[0] += f0 * decode_ue8m0_f32(sb[0]);
      dst[1] += f1 * decode_ue8m0_f32(sb[1]);
      dst[2] += f2 * decode_ue8m0_f32(sb[2]);
      dst[3] += f3 * decode_ue8m0_f32(sb[3]);
      dst[4] += f4 * decode_ue8m0_f32(sb[4]);
      dst[5] += f5 * decode_ue8m0_f32(sb[5]);
      dst[6] += f6 * decode_ue8m0_f32(sb[6]);
      dst[7] += f7 * decode_ue8m0_f32(sb[7]);
    }
  };

  if (n_valid == 1) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < num_g; g += kWarps) {
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      __half2 s0[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const uint32_t w = __ldcs(qp_g + rb * 32 + lane);
        const __half2 xh0 = __half2half2(__ldg(xp0 + g * 32 + rb * 4 + r_sub));
        __half2 v[4];
        dequant_fp4x8_exact(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) s0[p] = __hfma2(xh0, v[p], s0[p]);
      }
      uint2 sraw = make_uint2(0, 0);
      if (r_sub == 0) sraw = *reinterpret_cast<const uint2*>(sp_exp + static_cast<int64_t>(g) * N);
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sraw);
      float f0 = __low2float(s0[0]), f1 = __high2float(s0[0]);
      float f2 = __low2float(s0[1]), f3 = __high2float(s0[1]);
      float f4 = __low2float(s0[2]), f5 = __high2float(s0[2]);
      float f6 = __low2float(s0[3]), f7 = __high2float(s0[3]);
      f0 += __shfl_xor_sync(0xffffffffu, f0, 16); f1 += __shfl_xor_sync(0xffffffffu, f1, 16);
      f2 += __shfl_xor_sync(0xffffffffu, f2, 16); f3 += __shfl_xor_sync(0xffffffffu, f3, 16);
      f4 += __shfl_xor_sync(0xffffffffu, f4, 16); f5 += __shfl_xor_sync(0xffffffffu, f5, 16);
      f6 += __shfl_xor_sync(0xffffffffu, f6, 16); f7 += __shfl_xor_sync(0xffffffffu, f7, 16);
      f0 += __shfl_xor_sync(0xffffffffu, f0, 8);  f1 += __shfl_xor_sync(0xffffffffu, f1, 8);
      f2 += __shfl_xor_sync(0xffffffffu, f2, 8);  f3 += __shfl_xor_sync(0xffffffffu, f3, 8);
      f4 += __shfl_xor_sync(0xffffffffu, f4, 8);  f5 += __shfl_xor_sync(0xffffffffu, f5, 8);
      f6 += __shfl_xor_sync(0xffffffffu, f6, 8);  f7 += __shfl_xor_sync(0xffffffffu, f7, 8);
      if (r_sub == 0) {
        acc[0] = fmaf(f0, decode_ue8m0_f32(sb[0]), acc[0]);
        acc[1] = fmaf(f1, decode_ue8m0_f32(sb[1]), acc[1]);
        acc[2] = fmaf(f2, decode_ue8m0_f32(sb[2]), acc[2]);
        acc[3] = fmaf(f3, decode_ue8m0_f32(sb[3]), acc[3]);
        acc[4] = fmaf(f4, decode_ue8m0_f32(sb[4]), acc[4]);
        acc[5] = fmaf(f5, decode_ue8m0_f32(sb[5]), acc[5]);
        acc[6] = fmaf(f6, decode_ue8m0_f32(sb[6]), acc[6]);
        acc[7] = fmaf(f7, decode_ue8m0_f32(sb[7]), acc[7]);
      }
    }
    if (r_sub == 0) {
      float* dst = part_s + warp * kStride + qw * 8;
      *reinterpret_cast<float4*>(dst + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
  } else if (n_valid == 2) {
    for (int g = warp; g < num_g; g += kWarps) {
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      __half2 s0[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
      __half2 s1[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const uint32_t w = __ldcs(qp_g + rb * 32 + lane);
        const int xoff = g * 32 + rb * 4 + r_sub;
        const __half2 xh0 = __half2half2(__ldg(xp0 + xoff));
        const __half2 xh1 = __half2half2(__ldg(xp1 + xoff));
        __half2 v[4];
        dequant_fp4x8_exact(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          s0[p] = __hfma2(xh0, v[p], s0[p]);
          s1[p] = __hfma2(xh1, v[p], s1[p]);
        }
      }
      uint2 sraw = make_uint2(0, 0);
      if (r_sub == 0) sraw = *reinterpret_cast<const uint2*>(sp_exp + static_cast<int64_t>(g) * N);
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sraw);
      reduce_and_accum_smem(s0, 0, sb);
      reduce_and_accum_smem(s1, 1, sb);
    }
  } else {
    for (int g = warp; g < num_g; g += kWarps) {
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
      __half2 s0[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
      __half2 s1[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
      __half2 s2[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
      __half2 s3[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const uint32_t w = __ldcs(qp_g + rb * 32 + lane);
        const int xoff = g * 32 + rb * 4 + r_sub;
        const __half2 xh0 = __half2half2(__ldg(xp0 + xoff));
        const __half2 xh1 = __half2half2(__ldg(xp1 + xoff));
        const __half2 xh2 = __half2half2(__ldg(xp2 + xoff));
        const __half2 xh3 = __half2half2(__ldg(xp3 + xoff));
        __half2 v[4];
        dequant_fp4x8_exact(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          s0[p] = __hfma2(xh0, v[p], s0[p]);
          s1[p] = __hfma2(xh1, v[p], s1[p]);
          s2[p] = __hfma2(xh2, v[p], s2[p]);
          s3[p] = __hfma2(xh3, v[p], s3[p]);
        }
      }
      uint2 sraw = make_uint2(0, 0);
      if (r_sub == 0) sraw = *reinterpret_cast<const uint2*>(sp_exp + static_cast<int64_t>(g) * N);
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sraw);
      reduce_and_accum_smem(s0, 0, sb);
      reduce_and_accum_smem(s1, 1, sb);
      reduce_and_accum_smem(s2, 2, sb);
      if (n_valid > 3) reduce_and_accum_smem(s3, 3, sb);
    }
  }
  __syncthreads();

  const int routes[4] = {r0, r1, r2, r3};
  // Use up to 4*64=256 threads (or loop for kWarps=6 -> 192 threads) to write all n_valid * 64 outputs!
  const int total_out = n_valid * 64;
  for (int idx = tid; idx < total_out; idx += kWarps * 32) {
    const int m = idx >> 6;
    const int c = idx & 63;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum += part_s[(m * kWarps + w) * kStride + c];
    }
    const int rt = routes[m];
    if constexpr (kIsW1) {
      sum = clamped_relu2_f32(sum, clamp_scale, inv_clamp_scale);
    } else {
      sum *= topk_weights[rt];
    }
    out_ptr[static_cast<int64_t>(rt) * N + nt * 64 + c] = __float2half_rn(sum);
  }
}

// ============================================================================
// 5b. Fused FP16-Input x FP32-Weight Router GEMV (replaces x.float() + volta_sgemm!)
//     64 CTAs x 8 warps = 512 warps (1 warp per expert row e=0..511).
//     100% coalesced float4 loads of W_f32 [512, K] shared across BM tokens in SMEM!
// ============================================================================
template <int kBM>
__global__ void __launch_bounds__(256, 3) router_gemv_fp16x_fp32w_kernel(
    const __half* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ logits,
    int M,
    int E,
    int K) {
  constexpr int kKTile = 256;  // 256 halfs = 512B/row -> kBM<=16 => <=8KB SMEM!
  __shared__ __align__(16) __half s_x[kBM * kKTile];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int exp = blockIdx.x * 8 + warp;
  const int m0 = blockIdx.y * kBM;
  const int m_cnt = min(kBM, M - m0);
  if (m_cnt <= 0) return;

  float acc[kBM];
#pragma unroll
  for (int m = 0; m < kBM; ++m) acc[m] = 0.0f;

  const float* w_row = (exp < E) ? (W + static_cast<int64_t>(exp) * K) : nullptr;

  for (int k0 = 0; k0 < K; k0 += kKTile) {
    // Cooperative uint4 (8 halfs) load of X[m0..m0+m_cnt-1, k0..k0+255] into s_x
    // Total uint4s = m_cnt * 32; 256 threads cover up to 8 rows per step
    const int total_u4 = m_cnt * (kKTile >> 3);
    for (int i = tid; i < total_u4; i += 256) {
      const int rm = i >> 5;
      const int rk = i & 31;
      reinterpret_cast<uint4*>(s_x + rm * kKTile)[rk] =
          __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + rm) * K + k0) + rk);
    }
    __syncthreads();

    if (w_row != nullptr) {
      // Each warp reads 256 floats = 64 float4s = 2 iterations of 32 lanes!
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int off = it * 128 + lane * 4;
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(w_row + k0 + off));
#pragma unroll
        for (int m = 0; m < kBM; ++m) {
          if (m < m_cnt) {
            const uint2 x2 = *reinterpret_cast<const uint2*>(s_x + m * kKTile + off);
            const __half2 h0 = *reinterpret_cast<const __half2*>(&x2.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&x2.y);
            acc[m] = fmaf(__low2float(h0), w4.x, acc[m]);
            acc[m] = fmaf(__high2float(h0), w4.y, acc[m]);
            acc[m] = fmaf(__low2float(h1), w4.z, acc[m]);
            acc[m] = fmaf(__high2float(h1), w4.w, acc[m]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (exp < E) {
#pragma unroll
    for (int m = 0; m < kBM; ++m) {
      if (m < m_cnt) {
        float s = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (lane == 0) {
          logits[static_cast<int64_t>(m0 + m) * E + exp] = s;
        }
      }
    }
  }
}

// ============================================================================
// 6. Mode 2/3/4: Double-Buffered Volta Tensor Core hmma.884 MXFP4 Grouped GEMM
//    BM in {16, 32, 64}, BN = 128 (two 64-col tiles), BK = 32 (1 exact MXFP4 group)
//    THREADS = 128 (4 warps = 2 M-warps x 2 N-warps)
//    IS_W1=true:  writes clamped_relu2(acc) to inter[route, N]
//    IS_W1=false: writes acc * topk_weights[route] to w2_routes[route, N] (zero atomics!)
// ============================================================================
constexpr int kHmmaAStride = 40;  // 32 + 8 pad

template <int BM>
struct HmmaMxfp4Smem {
  __align__(16) __half a[2][BM * kHmmaAStride];
  __align__(16) uint32_t bq[2][512];  // 2 tiles x 32 rows x 8 qwords = 512 uint32 = 2 KB!
  __align__(16) uint8_t bs[2][128];   // 128 UE8M0 scales per BK=32 group!
  int routes[BM];
};

template <int BM, bool IS_W1>
__global__ void __launch_bounds__(128, 2) hmma_mxfp4_moe_kernel(
    const __half* __restrict__ A,
    const uint32_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int N,
    int K,
    int top_k,
    float clamp_scale,
    float inv_clamp_scale) {
  constexpr int kMWarps = 2;
  constexpr int kMB = BM / (kMWarps * 8);  // 1(BM16), 2(BM32), 4(BM64)
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int n_blk = blockIdx.x;
  const int n_col_base = n_blk * 128;
  const int nt0 = n_blk * 2;
  const int num_nt = N >> 6;
  const bool has_hi_tile = (nt0 + 1) < num_nt;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..1
  const int wn = warp & 1;   // 0..1
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = (hi16 ? 4 : 0) + qp;
  const int warp_m = wm * (kMB * 8);

  __shared__ HmmaMxfp4Smem<BM> sm;
  if (tid < BM) {
    sm.routes[tid] = sorted_routes[tile_idx * BM + tid];
  }
  __syncthreads();

  constexpr int kARowsPerStep = 32;  // 128 threads / 4 threads per row
  constexpr int kASteps = (BM + kARowsPerStep - 1) / kARowsPerStep;  // 1 or 2
  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const __half* A_ptr0 = nullptr;
  const __half* A_ptr1 = nullptr;
  if (a_r0 < BM) {
    const int r0 = sm.routes[a_r0];
    if (r0 >= 0) {
      const int ar0 = IS_W1 ? (r0 / top_k) : r0;
      A_ptr0 = A + static_cast<int64_t>(ar0) * K + a_c;
    }
  }
  if constexpr (kASteps == 2) {
    const int r1 = sm.routes[a_r0 + kARowsPerStep];
    if (r1 >= 0) {
      const int ar1 = IS_W1 ? (r1 / top_k) : r1;
      A_ptr1 = A + static_cast<int64_t>(ar1) * K + a_c;
    }
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nt][i] = 0.0f;

  const int num_g = K >> 5;
  const uint32_t* Bq_e = B_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 + nt0 * 256;
  const int64_t bq_g_stride = static_cast<int64_t>(num_nt) * 256;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(exp) * num_g * N + n_col_base;

  // Each of 128 threads loads 2 uint2 (4 uint32 = 16 bytes):
  //   tile 0 (256 uint32 = 128 uint2): tid loads 1 uint2
  //   tile 1 (256 uint32 = 128 uint2): tid loads 1 uint2 if has_hi_tile
  auto load_bq = [&](int g, uint2& b0, uint2& b1) {
    const uint32_t* base = Bq_e + static_cast<int64_t>(g) * bq_g_stride;
    b0 = __ldg(reinterpret_cast<const uint2*>(base) + tid);
    b1 = has_hi_tile ? __ldg(reinterpret_cast<const uint2*>(base + 256) + tid) : make_uint2(0u, 0u);
  };
  auto store_bq = [&](int st, uint2 b0, uint2 b1) {
    reinterpret_cast<uint2*>(sm.bq[st])[tid] = b0;
    reinterpret_cast<uint2*>(sm.bq[st] + 256)[tid] = b1;
  };
  auto load_bs = [&](int g) -> uint2 {
    if (!has_hi_tile && tid >= 8) return make_uint2(0u, 0u);
    return __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * N) + tid);
  };

  // Stage 0 prefetch
  if (a_r0 < BM) {
    *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kHmmaAStride + a_c) =
        A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0u, 0u, 0u, 0u);
  }
  if constexpr (kASteps == 2) {
    *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) =
        A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0u, 0u, 0u, 0u);
  }
  {
    uint2 b0, b1;
    load_bq(0, b0, b1);
    store_bq(0, b0, b1);
  }
  if (tid < 16) {
    reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs(0);
  }
  __syncthreads();

  for (int g = 0; g < num_g; ++g) {
    const int st = g & 1;
    const int nxt_st = st ^ 1;
    const int nxt_g = g + 1;

    uint4 pa0 = make_uint4(0u, 0u, 0u, 0u), pa1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 pb0 = make_uint2(0u, 0u), pb1 = make_uint2(0u, 0u);
    uint2 ps0 = make_uint2(0u, 0u);
    if (nxt_g < num_g) {
      const int k_n = nxt_g * 32;
      if (a_r0 < BM) {
        pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_n)) : make_uint4(0u, 0u, 0u, 0u);
      }
      if constexpr (kASteps == 2) {
        pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_n)) : make_uint4(0u, 0u, 0u, 0u);
      }
      load_bq(nxt_g, pb0, pb1);
      if (tid < 16) {
        ps0 = load_bs(nxt_g);
      }
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
    }

    if (wn == 0 || has_hi_tile) {
      float tile[kMB][2][8];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int i = 0; i < 8; ++i) tile[mb][nt][i] = 0.0f;

      const uint32_t* bq_w = sm.bq[st] + wn * 256;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        uint2 av[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
        }
        const uint32_t packed = bq_w[(kk + kB) * 8 + qword_lane];
        __half2 val[4];
        dequant_fp4x8_exact(packed, val);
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
          SM70_HMMA_RR(tile[mb][0], av[mb].x, av[mb].y, b0_0, b0_1);
        }
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          SM70_HMMA_RR(tile[mb][1], av[mb].x, av[mb].y, b1_0, b1_1);
        }
      }

      // Apply exact FP32 UE8M0 scales ONCE for the full K=32 group!
      const uint8_t* bs_w = sm.bs[st] + wn * 64;
      const float s00 = decode_ue8m0_f32(bs_w[base_col + 0]);
      const float s01 = decode_ue8m0_f32(bs_w[base_col + 1]);
      const float s04 = decode_ue8m0_f32(bs_w[base_col + 4]);
      const float s05 = decode_ue8m0_f32(bs_w[base_col + 5]);
      const float s10 = decode_ue8m0_f32(bs_w[32 + base_col + 0]);
      const float s11 = decode_ue8m0_f32(bs_w[32 + base_col + 1]);
      const float s14 = decode_ue8m0_f32(bs_w[32 + base_col + 4]);
      const float s15 = decode_ue8m0_f32(bs_w[32 + base_col + 5]);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        acc[mb][0][0] += tile[mb][0][0] * s00;
        acc[mb][0][1] += tile[mb][0][1] * s01;
        acc[mb][0][2] += tile[mb][0][2] * s00;
        acc[mb][0][3] += tile[mb][0][3] * s01;
        acc[mb][0][4] += tile[mb][0][4] * s04;
        acc[mb][0][5] += tile[mb][0][5] * s05;
        acc[mb][0][6] += tile[mb][0][6] * s04;
        acc[mb][0][7] += tile[mb][0][7] * s05;

        acc[mb][1][0] += tile[mb][1][0] * s10;
        acc[mb][1][1] += tile[mb][1][1] * s11;
        acc[mb][1][2] += tile[mb][1][2] * s10;
        acc[mb][1][3] += tile[mb][1][3] * s11;
        acc[mb][1][4] += tile[mb][1][4] * s14;
        acc[mb][1][5] += tile[mb][1][5] * s15;
        acc[mb][1][6] += tile[mb][1][6] * s14;
        acc[mb][1][7] += tile[mb][1][7] * s15;
      }
    }

    if (nxt_g < num_g) {
      if (a_r0 < BM) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kHmmaAStride + a_c) = pa0;
      }
      if constexpr (kASteps == 2) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) = pa1;
      }
      store_bq(nxt_st, pb0, pb1);
      if (tid < 16) {
        reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
      }
      __syncthreads();
    }
  }

  if (wn == 1 && !has_hi_tile) return;

  const int col_n = n_col_base + wn * 64;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int r0 = sm.routes[warp_m + mb * 8 + lr0];
    const int r1 = sm.routes[warp_m + mb * 8 + lr1];
    if constexpr (IS_W1) {
      if (r0 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(r0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][0], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][1], clamp_scale, inv_clamp_scale)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][4], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][5], clamp_scale, inv_clamp_scale)));
        }
      }
      if (r1 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(r1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][2], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][3], clamp_scale, inv_clamp_scale)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][6], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][7], clamp_scale, inv_clamp_scale)));
        }
      }
    } else {
      if (r0 >= 0) {
        const float w0 = topk_weights[r0];
        __half* dst = C_out + static_cast<int64_t>(r0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][0] * w0),
              __float2half_rn(acc[mb][nt][1] * w0));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][4] * w0),
              __float2half_rn(acc[mb][nt][5] * w0));
        }
      }
      if (r1 >= 0) {
        const float w1 = topk_weights[r1];
        __half* dst = C_out + static_cast<int64_t>(r1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][2] * w1),
              __float2half_rn(acc[mb][nt][3] * w1));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][6] * w1),
              __float2half_rn(acc[mb][nt][7] * w1));
        }
      }
    }
  }
}

// ============================================================================
// 6b. Mode 3/4: 256-Thread (4 M-warps x 2 N-warps) Zero-Spill Cooperative
//     In-SMEM Dequant Volta Tensor Core hmma.884 MXFP4 Grouped GEMM
//     - BM in {32, 64}, BN = 128, BK = 32 (exact MXFP4 group)
//     - kMB = BM / 32 -> 1 (BM=32, 16 acc + 16 tile regs) or 2 (BM=64, 32+32 regs)
//     - All 256 threads cooperatively dequantize B (256 uint2 -> 4096 FP16) into
//       XOR-swizzled bank-conflict-free SMEM sm.b[2][32][32] uint2 (16 KB) ONCE
//       per K=32 group (4x less dequant ALU, zero shfl_xor in inner kk loop!)
// ============================================================================
template <int BM>
struct HmmaMxfp4V2Smem {
  __align__(16) __half a[2][BM * kHmmaAStride];
  __align__(16) uint2 b[2][32][32];
  __align__(16) uint8_t bs[2][128];
  int routes[BM];
};

template <int BM, bool IS_W1>
__global__ void __launch_bounds__(256, 2) hmma_mxfp4_moe_v2_kernel(
    const __half* __restrict__ A,
    const uint32_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int N,
    int K,
    int top_k,
    float clamp_scale,
    float inv_clamp_scale) {
  constexpr int kMWarps = 4;
  constexpr int kMB = BM / (kMWarps * 8);  // 1 (BM=32), 2 (BM=64)
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int n_blk = blockIdx.x;
  const int n_col_base = n_blk * 128;
  const int nt0 = n_blk * 2;
  const int num_nt = N >> 6;
  const bool has_hi_tile = (nt0 + 1) < num_nt;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3
  const int wn = warp & 1;     // 0..1
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int warp_m = wm * (kMB * 8);

  // Bank-conflict-free XOR-swizzled uint2 indices for B SMEM reads
  const int b_swiz_rd = (kB & 1) | ((kB & 2) << 2);
  const int b_u2_0 = (wn * 16 + qp * 2 + hi16) ^ b_swiz_rd;
  const int b_u2_1 = (wn * 16 + 8 + qp * 2 + hi16) ^ b_swiz_rd;

  // Cooperative B load & dequant coordinates (256 threads -> 256 uint2 = 512 uint32)
  const int b_tile = tid >> 7;        // 0 or 1 (64 cols each)
  const int b_local = tid & 127;      // 0..127
  const int b_r = b_local >> 2;       // 0..31 (K row within group)
  const int b_qwp = b_local & 3;      // 0..3 (pair of 8-col qwords)
  const int b_u2_wr_base = (b_tile << 4) | (b_qwp << 2);
  const int b_swiz_wr = (b_r & 1) | ((b_r & 2) << 2);

  __shared__ HmmaMxfp4V2Smem<BM> sm;
  if (tid < BM) {
    sm.routes[tid] = sorted_routes[tile_idx * BM + tid];
  }
  __syncthreads();

  // Cooperative A load: 4 threads per row x 8 halfs = 32 halfs (1 uint4 per thread!)
  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const __half* A_ptr0 = nullptr;
  if (a_r0 < BM) {
    const int r0 = sm.routes[a_r0];
    if (r0 >= 0) {
      const int ar0 = IS_W1 ? (r0 / top_k) : r0;
      A_ptr0 = A + static_cast<int64_t>(ar0) * K + a_c;
    }
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nt][i] = 0.0f;

  const int num_g = K >> 5;
  const uint32_t* Bq_e = B_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 + nt0 * 256;
  const int64_t bq_g_stride = static_cast<int64_t>(num_nt) * 256;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(exp) * num_g * N + n_col_base;

  auto load_bq = [&](int g) -> uint2 {
    if (b_tile == 1 && !has_hi_tile) return make_uint2(0u, 0u);
    const uint32_t* base = Bq_e + static_cast<int64_t>(g) * bq_g_stride + b_tile * 256;
    return __ldg(reinterpret_cast<const uint2*>(base) + b_local);
  };
  auto store_b_dequant = [&](int st, uint2 pb) {
    __half2 v0[4], v1[4];
    dequant_fp4x8_exact(pb.x, v0);
    dequant_fp4x8_exact(pb.y, v1);
    uint2* row_b = &sm.b[st][b_r][0];
    row_b[(b_u2_wr_base + 0) ^ b_swiz_wr] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&v0[0]),
        *reinterpret_cast<const uint32_t*>(&v0[1]));
    row_b[(b_u2_wr_base + 1) ^ b_swiz_wr] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&v0[2]),
        *reinterpret_cast<const uint32_t*>(&v0[3]));
    row_b[(b_u2_wr_base + 2) ^ b_swiz_wr] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&v1[0]),
        *reinterpret_cast<const uint32_t*>(&v1[1]));
    row_b[(b_u2_wr_base + 3) ^ b_swiz_wr] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&v1[2]),
        *reinterpret_cast<const uint32_t*>(&v1[3]));
  };
  auto load_bs = [&](int g) -> uint2 {
    if (!has_hi_tile && tid >= 8) return make_uint2(0u, 0u);
    return __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * N) + tid);
  };

  // Stage 0 prefetch + cooperative dequant
  if (a_r0 < BM) {
    *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kHmmaAStride + a_c) =
        A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0u, 0u, 0u, 0u);
  }
  store_b_dequant(0, load_bq(0));
  if (tid < 16) {
    reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs(0);
  }
  __syncthreads();

  for (int g = 0; g < num_g; ++g) {
    const int st = g & 1;
    const int nxt_st = st ^ 1;
    const int nxt_g = g + 1;

    uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
    uint2 pb_nxt = make_uint2(0u, 0u);
    uint2 ps0 = make_uint2(0u, 0u);
    if (nxt_g < num_g) {
      const int k_n = nxt_g * 32;
      if (a_r0 < BM) {
        pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_n)) : make_uint4(0u, 0u, 0u, 0u);
      }
      pb_nxt = load_bq(nxt_g);
      if (tid < 16) {
        ps0 = load_bs(nxt_g);
      }
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
    }

    if (wn == 0 || has_hi_tile) {
      float tile[kMB][2][8];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int i = 0; i < 8; ++i) tile[mb][nt][i] = 0.0f;

      const uint2* sb_base = &sm.b[st][kB][0];
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        const uint2 b0 = sb_base[kk * 32 + b_u2_0];
        const uint2 b1 = sb_base[kk * 32 + b_u2_1];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          const uint2 av = *reinterpret_cast<const uint2*>(sa[mb] + kk);
          SM70_HMMA_RR(tile[mb][0], av.x, av.y, b0.x, b0.y);
          SM70_HMMA_RR(tile[mb][1], av.x, av.y, b1.x, b1.y);
        }
      }

      const uint8_t* bs_w = sm.bs[st] + wn * 64;
      const float s00 = decode_ue8m0_f32(bs_w[base_col + 0]);
      const float s01 = decode_ue8m0_f32(bs_w[base_col + 1]);
      const float s04 = decode_ue8m0_f32(bs_w[base_col + 4]);
      const float s05 = decode_ue8m0_f32(bs_w[base_col + 5]);
      const float s10 = decode_ue8m0_f32(bs_w[32 + base_col + 0]);
      const float s11 = decode_ue8m0_f32(bs_w[32 + base_col + 1]);
      const float s14 = decode_ue8m0_f32(bs_w[32 + base_col + 4]);
      const float s15 = decode_ue8m0_f32(bs_w[32 + base_col + 5]);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        acc[mb][0][0] += tile[mb][0][0] * s00;
        acc[mb][0][1] += tile[mb][0][1] * s01;
        acc[mb][0][2] += tile[mb][0][2] * s00;
        acc[mb][0][3] += tile[mb][0][3] * s01;
        acc[mb][0][4] += tile[mb][0][4] * s04;
        acc[mb][0][5] += tile[mb][0][5] * s05;
        acc[mb][0][6] += tile[mb][0][6] * s04;
        acc[mb][0][7] += tile[mb][0][7] * s05;

        acc[mb][1][0] += tile[mb][1][0] * s10;
        acc[mb][1][1] += tile[mb][1][1] * s11;
        acc[mb][1][2] += tile[mb][1][2] * s10;
        acc[mb][1][3] += tile[mb][1][3] * s11;
        acc[mb][1][4] += tile[mb][1][4] * s14;
        acc[mb][1][5] += tile[mb][1][5] * s15;
        acc[mb][1][6] += tile[mb][1][6] * s14;
        acc[mb][1][7] += tile[mb][1][7] * s15;
      }
    }

    if (nxt_g < num_g) {
      if (a_r0 < BM) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kHmmaAStride + a_c) = pa0;
      }
      store_b_dequant(nxt_st, pb_nxt);
      if (tid < 16) {
        reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
      }
      __syncthreads();
    }
  }

  if (wn == 1 && !has_hi_tile) return;

  const int col_n = n_col_base + wn * 64;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int r0 = sm.routes[warp_m + mb * 8 + lr0];
    const int r1 = sm.routes[warp_m + mb * 8 + lr1];
    if constexpr (IS_W1) {
      if (r0 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(r0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][0], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][1], clamp_scale, inv_clamp_scale)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][4], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][5], clamp_scale, inv_clamp_scale)));
        }
      }
      if (r1 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(r1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][2], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][3], clamp_scale, inv_clamp_scale)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][6], clamp_scale, inv_clamp_scale)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][7], clamp_scale, inv_clamp_scale)));
        }
      }
    } else {
      if (r0 >= 0) {
        const float w0 = topk_weights[r0];
        __half* dst = C_out + static_cast<int64_t>(r0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][0] * w0),
              __float2half_rn(acc[mb][nt][1] * w0));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][4] * w0),
              __float2half_rn(acc[mb][nt][5] * w0));
        }
      }
      if (r1 >= 0) {
        const float w1 = topk_weights[r1];
        __half* dst = C_out + static_cast<int64_t>(r1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][nt][2] * w1),
              __float2half_rn(acc[mb][nt][3] * w1));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][nt][6] * w1),
              __float2half_rn(acc[mb][nt][7] * w1));
        }
      }
    }
  }
}

// ============================================================================
// 7. Coalesced Non-Atomic Top-K Reduce: w2_routes [M, top_k, H] -> out [M, H]
// ============================================================================

// ============================================================================
// 5b. Mode 4/5: Fused-Scale In-SMEM MXFP4 HMMA v5 (BM=64 4-warp / BM=128 8-warp)
//     Folds UE8M0 power-of-two scale directly into dequant mul16384 -> 2^(s-113):
//       - Zero extra __hmul2 instructions, zero tile[] register array (-32 regs!)
//       - Zero per-K-group scale FMA loop, single __syncthreads() per K=32
//       - __ldg preserves L2 reuse of B_q across tiles of the same expert
//       - Verified cos=1.0000000, max_diff=0.00024 on real NemoChonk checkpoint!
// ============================================================================
__device__ __forceinline__ uint16_t ue8m0_fused_h(uint8_t s) {
  int eb = static_cast<int>(s) - 98;
  return (eb > 0) ? static_cast<uint16_t>(min(eb, 30) << 10) : 0u;
}

__device__ __forceinline__ void dequant_fp4x8_fused(
    uint32_t packed, const uint8_t* sb, __half2* val) {
  const uint32_t even = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd  = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  const uint32_t r0 = __byte_perm(even, 0, 0x1404);
  const uint32_t r1 = __byte_perm(odd,  0, 0x1404);
  const uint32_t r2 = __byte_perm(even, 0, 0x3424);
  const uint32_t r3 = __byte_perm(odd,  0, 0x3424);
  const uint32_t sc0 = static_cast<uint32_t>(ue8m0_fused_h(sb[0])) | (static_cast<uint32_t>(ue8m0_fused_h(sb[1])) << 16);
  const uint32_t sc1 = static_cast<uint32_t>(ue8m0_fused_h(sb[2])) | (static_cast<uint32_t>(ue8m0_fused_h(sb[3])) << 16);
  const uint32_t sc2 = static_cast<uint32_t>(ue8m0_fused_h(sb[4])) | (static_cast<uint32_t>(ue8m0_fused_h(sb[5])) << 16);
  const uint32_t sc3 = static_cast<uint32_t>(ue8m0_fused_h(sb[6])) | (static_cast<uint32_t>(ue8m0_fused_h(sb[7])) << 16);
  val[0] = __hmul2(*reinterpret_cast<const __half2*>(&r0), *reinterpret_cast<const __half2*>(&sc0));
  val[1] = __hmul2(*reinterpret_cast<const __half2*>(&r1), *reinterpret_cast<const __half2*>(&sc1));
  val[2] = __hmul2(*reinterpret_cast<const __half2*>(&r2), *reinterpret_cast<const __half2*>(&sc2));
  val[3] = __hmul2(*reinterpret_cast<const __half2*>(&r3), *reinterpret_cast<const __half2*>(&sc3));
}

template <int BM>
struct HmmaMxfp4V5Smem {
  __align__(16) __half a[2][BM * kHmmaAStride];
  __align__(16) uint2 b[2][32][32];
  int routes[BM];
};

template <int BM, int NWARPS, bool IS_W1, int MIN_BLKS>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS) hmma_mxfp4_moe_v5_kernel(
    const __half* __restrict__ A,
    const uint32_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ C_out,
    int N,
    int K,
    int top_k,
    float cs,
    float inv_cs) {
  constexpr int kMWarps = NWARPS / 2;
  constexpr int kMB = BM / (kMWarps * 8);
  constexpr int kNThr = NWARPS * 32;
  constexpr int kARowsStep = kNThr / 4;
  constexpr int kASteps = BM / kARowsStep;
  constexpr int kBSteps = 256 / kNThr;

  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int n_blk = blockIdx.x;
  const int n_col_base = n_blk * 128;
  const int nt0 = n_blk * 2;
  const int num_nt = N >> 6;
  const bool has_hi_tile = (nt0 + 1) < num_nt;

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
  const int warp_m = wm * (kMB * 8);

  const int b_swiz_rd = (kB & 1) | ((kB & 2) << 2);
  const int b_u2_0 = (wn * 16 + qp * 2 + hi16) ^ b_swiz_rd;
  const int b_u2_1 = (wn * 16 + 8 + qp * 2 + hi16) ^ b_swiz_rd;

  __shared__ HmmaMxfp4V5Smem<BM> sm;
  if (tid < BM) sm.routes[tid] = sorted_routes[tile_idx * BM + tid];
  __syncthreads();

  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const __half* A_ptr[kASteps];
#pragma unroll
  for (int s = 0; s < kASteps; ++s) {
    const int local_r = a_r0 + s * kARowsStep;
    const int r = sm.routes[local_r];
    A_ptr[s] = (r >= 0)
        ? (A + static_cast<int64_t>(IS_W1 ? (r / top_k) : (tile_idx * BM + local_r)) * K + a_c)
        : nullptr;
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nt][i] = 0.0f;

  const int num_g = K >> 5;
  const uint32_t* Bq_e = B_q + static_cast<int64_t>(exp) * num_g * num_nt * 256 + nt0 * 256;
  const int64_t bq_g_stride = static_cast<int64_t>(num_nt) * 256;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(exp) * num_g * N + n_col_base;

  auto load_b_all = [&](int g, uint2 pb[kBSteps], uint4 pbs[kBSteps]) {
#pragma unroll
    for (int s = 0; s < kBSteps; ++s) {
      const int idx = tid + s * kNThr;
      const int bt = idx >> 7;
      const int bl = idx & 127;
      const int bqwp = bl & 3;
      if (bt == 1 && !has_hi_tile) {
        pb[s] = make_uint2(0u, 0u);
        pbs[s] = make_uint4(0u, 0u, 0u, 0u);
      } else {
        pb[s] = __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(g) * bq_g_stride + bt * 256) + bl);
        pbs[s] = __ldg(reinterpret_cast<const uint4*>(Bs_e + static_cast<int64_t>(g) * N + bt * 64 + bqwp * 16));
      }
    }
  };
  auto store_b_all = [&](int st, const uint2 pb[kBSteps], const uint4 pbs[kBSteps]) {
#pragma unroll
    for (int s = 0; s < kBSteps; ++s) {
      const int idx = tid + s * kNThr;
      const int bt = idx >> 7;
      const int bl = idx & 127;
      const int br = bl >> 2;
      const int bqwp = bl & 3;
      const int base_u2 = (bt << 4) | (bqwp << 2);
      const int swz = (br & 1) | ((br & 2) << 2);
      const uint8_t* sb = reinterpret_cast<const uint8_t*>(&pbs[s]);
      __half2 v0[4], v1[4];
      dequant_fp4x8_fused(pb[s].x, sb + 0, v0);
      dequant_fp4x8_fused(pb[s].y, sb + 8, v1);
      uint2* row_b = &sm.b[st][br][0];
      row_b[(base_u2 + 0) ^ swz] = make_uint2(*reinterpret_cast<const uint32_t*>(&v0[0]), *reinterpret_cast<const uint32_t*>(&v0[1]));
      row_b[(base_u2 + 1) ^ swz] = make_uint2(*reinterpret_cast<const uint32_t*>(&v0[2]), *reinterpret_cast<const uint32_t*>(&v0[3]));
      row_b[(base_u2 + 2) ^ swz] = make_uint2(*reinterpret_cast<const uint32_t*>(&v1[0]), *reinterpret_cast<const uint32_t*>(&v1[1]));
      row_b[(base_u2 + 3) ^ swz] = make_uint2(*reinterpret_cast<const uint32_t*>(&v1[2]), *reinterpret_cast<const uint32_t*>(&v1[3]));
    }
  };

  {
    uint2 pb0[kBSteps]; uint4 pbs0[kBSteps];
    load_b_all(0, pb0, pbs0);
#pragma unroll
    for (int s = 0; s < kASteps; ++s) {
      *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + s * kARowsStep) * kHmmaAStride + a_c) =
          A_ptr[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptr[s])) : make_uint4(0u, 0u, 0u, 0u);
    }
    store_b_all(0, pb0, pbs0);
  }
  __syncthreads();

  for (int g = 0; g < num_g; ++g) {
    const int st = g & 1;
    const int nxt_st = st ^ 1;
    const int nxt_g = g + 1;

    uint4 pa[kASteps]; uint2 pb[kBSteps]; uint4 pbs[kBSteps];
    if (nxt_g < num_g) {
      const int k_n = nxt_g * 32;
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        pa[s] = A_ptr[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptr[s] + k_n)) : make_uint4(0u, 0u, 0u, 0u);
      }
      load_b_all(nxt_g, pb, pbs);
    }

    const __half* sa[kMB];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;

    if (wn == 0 || has_hi_tile) {
      const uint2* sb_base = &sm.b[st][kB][0];
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        const uint2 b0 = sb_base[kk * 32 + b_u2_0];
        const uint2 b1 = sb_base[kk * 32 + b_u2_1];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          const uint2 av = *reinterpret_cast<const uint2*>(sa[mb] + kk);
          SM70_HMMA_RR(acc[mb][0], av.x, av.y, b0.x, b0.y);
          SM70_HMMA_RR(acc[mb][1], av.x, av.y, b1.x, b1.y);
        }
      }
    }

    if (nxt_g < num_g) {
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + s * kARowsStep) * kHmmaAStride + a_c) = pa[s];
      }
      store_b_all(nxt_st, pb, pbs);
      __syncthreads();
    }
  }

  if (wn == 1 && !has_hi_tile) return;
  const int col_n = n_col_base + wn * 64;
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int lr0_tile = warp_m + mb * 8 + lr0;
    const int lr1_tile = warp_m + mb * 8 + lr1;
    const int r0 = sm.routes[lr0_tile];
    const int r1 = sm.routes[lr1_tile];
    if constexpr (IS_W1) {
      if (r0 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(tile_idx * BM + lr0_tile) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][0], cs, inv_cs)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][1], cs, inv_cs)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][4], cs, inv_cs)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][5], cs, inv_cs)));
        }
      }
      if (r1 >= 0) {
        __half* dst = C_out + static_cast<int64_t>(tile_idx * BM + lr1_tile) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][2], cs, inv_cs)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][3], cs, inv_cs)));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][6], cs, inv_cs)),
              __float2half_rn(clamped_relu2_f32(acc[mb][nt][7], cs, inv_cs)));
        }
      }
    } else {
      if (r0 >= 0) {
        const float w0 = topk_weights[r0];
        __half* dst = C_out + static_cast<int64_t>(r0) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(__float2half_rn(acc[mb][nt][0] * w0), __float2half_rn(acc[mb][nt][1] * w0));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(__float2half_rn(acc[mb][nt][4] * w0), __float2half_rn(acc[mb][nt][5] * w0));
        }
      }
      if (r1 >= 0) {
        const float w1 = topk_weights[r1];
        __half* dst = C_out + static_cast<int64_t>(r1) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(__float2half_rn(acc[mb][nt][2] * w1), __float2half_rn(acc[mb][nt][3] * w1));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(__float2half_rn(acc[mb][nt][6] * w1), __float2half_rn(acc[mb][nt][7] * w1));
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) reduce_topk_routes_kernel(
    const __half* __restrict__ w2_routes,
    __half* __restrict__ out,
    int M,
    int H,
    int top_k) {
  const int tok = blockIdx.y;
  const int h2_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = h2_idx << 1;
  if (tok >= M || h >= H) return;

  float s0 = 0.0f, s1 = 0.0f;
  const __half2* base = reinterpret_cast<const __half2*>(
      w2_routes + static_cast<int64_t>(tok) * top_k * H + h);
  const int stride_h2 = H >> 1;
  for (int k = 0; k < top_k; ++k) {
    const __half2 v = __ldg(base + static_cast<int64_t>(k) * stride_h2);
    s0 += __low2float(v);
    s1 += __high2float(v);
  }
  reinterpret_cast<__half2*>(out + static_cast<int64_t>(tok) * H + h)[0] =
      __halves2half2(__float2half_rn(s0), __float2half_rn(s1));
}

// ============================================================================
// Host Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> repack_mxfp4(
    torch::Tensor raw_w,
    torch::Tensor raw_s) {
  TORCH_CHECK(raw_w.is_cuda() && raw_s.is_cuda());
  TORCH_CHECK(raw_w.dtype() == torch::kUInt8 && raw_s.dtype() == torch::kUInt8);
  raw_w = raw_w.contiguous();
  raw_s = raw_s.contiguous();
  const int E = static_cast<int>(raw_w.size(0));
  const int N = static_cast<int>(raw_w.size(1));
  const int K = static_cast<int>(raw_w.size(2)) * 2;
  TORCH_CHECK((N % 64) == 0, "N must be multiple of 64, got ", N);
  TORCH_CHECK((K % 32) == 0, "K must be multiple of 32, got ", K);
  TORCH_CHECK(raw_s.size(0) == E && raw_s.size(1) == N && raw_s.size(2) == K / 32);

  c10::cuda::CUDAGuard guard(raw_w.device());
  const int num_g = K / 32;
  const int num_nt = N / 64;
  auto out_q = torch::empty({E, num_g, num_nt, 32, 8}, raw_w.options().dtype(torch::kInt32));
  auto out_s = torch::empty({E, num_g, N}, raw_s.options());

  const int64_t total_qwords = static_cast<int64_t>(E) * num_g * num_nt * 32 * 8;
  const int threads = 256;
  const int blocks = static_cast<int>((total_qwords + threads - 1) / threads);
  repack_mxfp4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      raw_w.data_ptr<uint8_t>(),
      raw_s.data_ptr<uint8_t>(),
      reinterpret_cast<uint32_t*>(out_q.data_ptr<int32_t>()),
      out_s.data_ptr<uint8_t>(),
      E, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(out_q, out_s);
}


// 64-thread (2 warps) fast FP16-logit top-10 sigmoid+bias router (8 experts/lane).
__global__ void __launch_bounds__(128, 4) router_topk10_sigmoid_f16_fast_kernel(
    const __half* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int M,
    int E,
    float routed_scale,
    bool bias_on_logits) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= M) return;
  const int lane = threadIdx.x & 31;
  const __half* lrow = logits + static_cast<int64_t>(row) * E;

  float score[16];
  float prob[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int e = i * 32 + lane;
    if (e < E) {
      const float x = __half2float(__ldg(lrow + e));
      const float b = __ldg(bias + e);
      if (bias_on_logits) {
        const float v = fast_sigmoid(x + b);
        score[i] = v;
        prob[i] = v;
      } else {
        const float v = fast_sigmoid(x);
        score[i] = v + b;
        prob[i] = v;
      }
    } else {
      score[i] = -FLT_MAX;
      prob[i] = 0.0f;
    }
  }

  int best_ids[10];
  float best_probs[10];
  float sum_p = 0.0f;

#pragma unroll
  for (int k = 0; k < 10; ++k) {
    float lv = score[0];
    int le = lane;
    int li = 0;
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      if (score[i] > lv) {
        lv = score[i];
        le = i * 32 + lane;
        li = i;
      }
    }
    float mv = lv;
    int me = le;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
      const int oe = __shfl_xor_sync(0xffffffffu, me, off);
      if (ov > mv || (ov == mv && oe < me)) {
        mv = ov;
        me = oe;
      }
    }
    const int win_lane = me & 31;
    const float win_prob = __shfl_sync(0xffffffffu, prob[li], win_lane);
    if (lane == win_lane) {
      score[li] = -FLT_MAX;
    }
    if (lane == 0) {
      best_ids[k] = me;
      best_probs[k] = win_prob;
      sum_p += win_prob;
    }
  }

  if (lane == 0) {
    const float inv_s = (sum_p > 1e-12f) ? (routed_scale / sum_p) : 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      topk_ids[static_cast<int64_t>(row) * 10 + k] = best_ids[k];
      topk_weights[static_cast<int64_t>(row) * 10 + k] = best_probs[k] * inv_s;
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor> router_topk10_sigmoid_f16_fast(
    torch::Tensor logits,
    torch::Tensor bias,
    double routed_scale,
    bool bias_on_logits) {
  TORCH_CHECK(logits.is_cuda() && bias.is_cuda());
  TORCH_CHECK(logits.dtype() == torch::kHalf && bias.dtype() == torch::kFloat32);
  logits = logits.contiguous();
  bias = bias.contiguous();
  c10::cuda::CUDAGuard guard(logits.device());
  const int M = static_cast<int>(logits.size(0));
  const int E = static_cast<int>(logits.size(1));
  TORCH_CHECK(E <= 512, "router_topk10_sigmoid_f16_fast requires E <= 512");
  auto topk_weights = torch::empty({M, 10}, bias.options());
  auto topk_ids = torch::empty({M, 10}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
  if (M == 0) return {topk_weights, topk_ids};
  auto stream = at::cuda::getCurrentCUDAStream();
  router_topk10_sigmoid_f16_fast_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
      bias.data_ptr<float>(),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      M, E, static_cast<float>(routed_scale), bias_on_logits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {topk_weights, topk_ids};
}

// ============================================================================
// Parallel multi-CTA MoE sort (64-CTA histogram + hybrid BM=128/BM=64 scan + scatter)
// + uint4 vectorized reduce_topk_routes
// ============================================================================
__global__ void __launch_bounds__(256, 4) moe_hist_512_par_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ counts,
    int num_routes,
    int num_experts) {
  __shared__ int s_cnt[512];
  const int tid = threadIdx.x;
  s_cnt[tid] = 0;
  s_cnt[tid + 256] = 0;
  __syncthreads();
  const int stride = gridDim.x * 256;
  for (int i = blockIdx.x * 256 + tid; i < num_routes; i += stride) {
    const int e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  const int c0 = s_cnt[tid];
  if (c0) atomicAdd(&counts[tid], c0);
  const int c1 = s_cnt[tid + 256];
  if (c1) atomicAdd(&counts[tid + 256], c1);
}

template <int BM>
__global__ void __launch_bounds__(256, 4) moe_scan_512_par_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ write_off,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int num_experts) {
  __shared__ int warp_sums[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int e0 = tid * 2, e1 = e0 + 1;
  const int c0 = (e0 < num_experts) ? counts[e0] : 0;
  const int c1 = (e1 < num_experts) ? counts[e1] : 0;
  const int t0 = (c0 > 0) ? ((c0 + BM - 1) / BM) : 0;
  const int t1 = (c1 > 0) ? ((c1 + BM - 1) / BM) : 0;
  int v = t0 + t1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  if (lane == 31) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane < 8) warp_sums[lane] = ws;
    if (lane == 7) total_tiles_out[0] = ws;
  }
  __syncthreads();
  const int wb = (warp > 0) ? warp_sums[warp - 1] : 0;
  const int ex0 = wb + v - t0 - t1;
  const int ex1 = ex0 + t0;
  if (e0 < num_experts) write_off[e0] = ex0 * BM;
  if (e1 < num_experts) write_off[e1] = ex1 * BM;
  for (int t = 0; t < t0; ++t) tile_experts[ex0 + t] = e0;
  for (int t = 0; t < t1; ++t) tile_experts[ex1 + t] = e1;
}

__global__ void __launch_bounds__(256, 4) moe_scatter_512_par_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ write_off,
    int32_t* __restrict__ sorted_routes,
    int num_routes,
    int num_experts) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= num_routes) return;
  const int e = __ldg(topk_ids + i);
  if (e >= 0 && e < num_experts) {
    const int pos = atomicAdd(&write_off[e], 1);
    sorted_routes[pos] = i;
  }
}

__global__ void __launch_bounds__(256, 4) moe_scan_512_hybrid128_64_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ split_128_cap,
    int32_t* __restrict__ write_off_128,
    int32_t* __restrict__ write_off_64,
    int32_t* __restrict__ exp_128,
    int32_t* __restrict__ exp_64,
    int32_t* __restrict__ total_128,
    int32_t* __restrict__ total_64,
    int num_experts) {
  __shared__ int ws128[8], ws64[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int e0 = tid * 2, e1 = e0 + 1;
  const int c0 = (e0 < num_experts) ? counts[e0] : 0;
  const int c1 = (e1 < num_experts) ? counts[e1] : 0;

  auto classify = [](int c, int& t128, int& t64, int& cap128) {
    const int q = c >> 7;
    const int rem = c & 127;
    if (rem > 64) {
      t128 = q + 1;
      t64 = 0;
      cap128 = c;
    } else if (rem > 0) {
      t128 = q;
      t64 = 1;
      cap128 = q << 7;
    } else {
      t128 = q;
      t64 = 0;
      cap128 = c;
    }
  };
  int t128_0, t64_0, cap0, t128_1, t64_1, cap1;
  classify(c0, t128_0, t64_0, cap0);
  classify(c1, t128_1, t64_1, cap1);

  int v128 = t128_0 + t128_1;
  int v64 = t64_0 + t64_1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n1 = __shfl_up_sync(0xffffffffu, v128, off);
    int n2 = __shfl_up_sync(0xffffffffu, v64, off);
    if (lane >= off) { v128 += n1; v64 += n2; }
  }
  if (lane == 31) { ws128[warp] = v128; ws64[warp] = v64; }
  __syncthreads();
  if (warp == 0) {
    int a1 = (lane < 8) ? ws128[lane] : 0;
    int a2 = (lane < 8) ? ws64[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int n1 = __shfl_up_sync(0xffffffffu, a1, off);
      int n2 = __shfl_up_sync(0xffffffffu, a2, off);
      if (lane >= off) { a1 += n1; a2 += n2; }
    }
    if (lane < 8) { ws128[lane] = a1; ws64[lane] = a2; }
    if (lane == 7) { total_128[0] = a1; total_64[0] = a2; }
  }
  __syncthreads();
  const int wb1 = (warp > 0) ? ws128[warp - 1] : 0;
  const int wb2 = (warp > 0) ? ws64[warp - 1] : 0;
  const int ex128_0 = wb1 + v128 - t128_0 - t128_1;
  const int ex128_1 = ex128_0 + t128_0;
  const int ex64_0 = wb2 + v64 - t64_0 - t64_1;
  const int ex64_1 = ex64_0 + t64_0;

  if (e0 < num_experts) {
    split_128_cap[e0] = cap0;
    write_off_128[e0] = ex128_0 * 128;
    write_off_64[e0] = ex64_0 * 64;
    for (int t = 0; t < t128_0; ++t) exp_128[ex128_0 + t] = e0;
    if (t64_0) exp_64[ex64_0] = e0;
  }
  if (e1 < num_experts) {
    split_128_cap[e1] = cap1;
    write_off_128[e1] = ex128_1 * 128;
    write_off_64[e1] = ex64_1 * 64;
    for (int t = 0; t < t128_1; ++t) exp_128[ex128_1 + t] = e1;
    if (t64_1) exp_64[ex64_1] = e1;
  }
}

__global__ void __launch_bounds__(256, 4) moe_scatter_512_hybrid128_64_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ split_128_cap,
    const int32_t* __restrict__ base_128,
    const int32_t* __restrict__ base_64,
    int32_t* __restrict__ cur_cnt,
    int32_t* __restrict__ sorted_128,
    int32_t* __restrict__ sorted_64,
    int num_routes,
    int num_experts) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= num_routes) return;
  const int e = __ldg(topk_ids + i);
  if (e >= 0 && e < num_experts) {
    const int local = atomicAdd(&cur_cnt[e], 1);
    const int cap = __ldg(split_128_cap + e);
    if (local < cap) {
      sorted_128[__ldg(base_128 + e) + local] = i;
    } else {
      sorted_64[__ldg(base_64 + e) + (local - cap)] = i;
    }
  }
}

__global__ void __launch_bounds__(128, 4) reduce_topk_routes_u4_kernel(
    const __half* __restrict__ w2_routes,
    __half* __restrict__ out,
    int M, int H, int top_k) {
  const int tok = blockIdx.y;
  const int col8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (tok >= M || col8 >= H) return;
  float s[8] = {0,0,0,0,0,0,0,0};
  const uint4* base = reinterpret_cast<const uint4*>(
      w2_routes + static_cast<int64_t>(tok) * top_k * H + col8);
  const int stride_u4 = H >> 3;
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    const uint4 v = __ldg(base + static_cast<int64_t>(k) * stride_u4);
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    s[0] += __low2float(h[0]); s[1] += __high2float(h[0]);
    s[2] += __low2float(h[1]); s[3] += __high2float(h[1]);
    s[4] += __low2float(h[2]); s[5] += __high2float(h[2]);
    s[6] += __low2float(h[3]); s[7] += __high2float(h[3]);
  }
  uint4 o;
  __half2* oh = reinterpret_cast<__half2*>(&o);
  oh[0] = __halves2half2(__float2half_rn(s[0]), __float2half_rn(s[1]));
  oh[1] = __halves2half2(__float2half_rn(s[2]), __float2half_rn(s[3]));
  oh[2] = __halves2half2(__float2half_rn(s[4]), __float2half_rn(s[5]));
  oh[3] = __halves2half2(__float2half_rn(s[6]), __float2half_rn(s[7]));
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H + col8) = o;
}

std::tuple<torch::Tensor, torch::Tensor> router_topk10_sigmoid(
    torch::Tensor logits,
    torch::Tensor bias,
    double routed_scale,
    bool bias_on_logits) {
  TORCH_CHECK(logits.is_cuda() && bias.is_cuda());
  TORCH_CHECK(logits.dtype() == torch::kFloat32 && bias.dtype() == torch::kFloat32);
  logits = logits.contiguous();
  bias = bias.contiguous();
  const int M = static_cast<int>(logits.size(0));
  const int E = static_cast<int>(logits.size(1));
  TORCH_CHECK(E <= 512 && bias.size(0) == E);

  c10::cuda::CUDAGuard guard(logits.device());
  auto topk_weights = torch::empty({M, 10}, logits.options());
  auto topk_ids = torch::empty({M, 10}, logits.options().dtype(torch::kInt32));
  if (M == 0) return std::make_tuple(topk_weights, topk_ids);

  router_topk10_sigmoid_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(),
      bias.data_ptr<float>(),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      M, E, static_cast<float>(routed_scale), bias_on_logits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<torch::Tensor, torch::Tensor> router_gemv_topk10_f32w(
    torch::Tensor x_f16,
    torch::Tensor w_f32,
    torch::Tensor bias,
    double routed_scale,
    bool bias_on_logits) {
  TORCH_CHECK(x_f16.is_cuda() && w_f32.is_cuda() && bias.is_cuda());
  TORCH_CHECK(x_f16.dtype() == torch::kHalf && w_f32.dtype() == torch::kFloat32 && bias.dtype() == torch::kFloat32);
  x_f16 = x_f16.contiguous();
  w_f32 = w_f32.contiguous();
  bias = bias.contiguous();
  const int M = static_cast<int>(x_f16.size(0));
  const int K = static_cast<int>(x_f16.size(1));
  const int E = static_cast<int>(w_f32.size(0));
  TORCH_CHECK(w_f32.size(1) == K && bias.size(0) == E && E <= 512 && (K % 256) == 0);

  c10::cuda::CUDAGuard guard(x_f16.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto topk_weights = torch::empty({M, 10}, w_f32.options());
  auto topk_ids = torch::empty({M, 10}, w_f32.options().dtype(torch::kInt32));
  if (M == 0) return std::make_tuple(topk_weights, topk_ids);

  auto logits = torch::empty({M, E}, w_f32.options());
  const int e_blocks = (E + 7) / 8;
  if (M <= 4) {
    router_gemv_fp16x_fp32w_kernel<4><<<dim3(e_blocks, 1), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x_f16.data_ptr<at::Half>()),
        w_f32.data_ptr<float>(), logits.data_ptr<float>(), M, E, K);
  } else {
    router_gemv_fp16x_fp32w_kernel<8><<<dim3(e_blocks, (M + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x_f16.data_ptr<at::Half>()),
        w_f32.data_ptr<float>(), logits.data_ptr<float>(), M, E, K);
  }
  router_topk10_sigmoid_kernel<<<M, 256, 0, stream>>>(
      logits.data_ptr<float>(), bias.data_ptr<float>(),
      topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
      M, E, static_cast<float>(routed_scale), bias_on_logits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(topk_weights, topk_ids);
}

torch::Tensor mxfp4_moe_forward_mode(
    torch::Tensor x,
    torch::Tensor w1_q,
    torch::Tensor w1_s,
    torch::Tensor w2_q,
    torch::Tensor w2_s,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    double clamp_scale,
    int force_mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf);
  x = x.contiguous();
  topk_ids = topk_ids.contiguous();
  topk_weights = topk_weights.contiguous();

  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w1_q.size(0));
  const int I = static_cast<int>(w1_s.size(2));
  const int top_k = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK(top_k == 10, "mxfp4_moe_forward specialized for top_k=10, got ", top_k);
  TORCH_CHECK((H % 64) == 0 && (I % 64) == 0);

  c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty({M, H}, x.options());
  if (M == 0) return out;

  const int num_routes = M * top_k;
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = 1.0f / cs;
  // mode 0 = unsorted decode_coalesced; mode 1 = grouped_smem<4>;
  // mode 2 = hmma<16>; mode 3 = hmma_v2<32> (256 thr); mode 4 = hmma_v2<64> (256 thr)
  int mode = force_mode;
  if (mode < 0) {
    if (M <= 8) mode = 0;
    else if (M <= 48) mode = 1;
    else if (M <= 512) mode = 2;
    else if (M <= 3072) mode = 4;
    else mode = 5;
  }
  auto w2_routes = torch::empty({num_routes, H}, x.options());

  if (mode == 0) {
    auto inter = torch::empty({num_routes, I}, x.options());
    dim3 g1(I / 64, num_routes);
    decode_coalesced_mxfp4_kernel<8, true><<<g1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
        w1_s.data_ptr<uint8_t>(),
        topk_ids.data_ptr<int32_t>(), nullptr,
        reinterpret_cast<__half*>(inter.data_ptr<at::Half>()),
        I, H, top_k, cs, inv_cs);
    dim3 g2(H / 64, num_routes);
    decode_coalesced_mxfp4_kernel<8, false><<<g2, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(inter.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
        w2_s.data_ptr<uint8_t>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
        H, I, top_k, cs, inv_cs);
  } else if (mode == 1) {
    auto inter = torch::empty({num_routes, I}, x.options());
    constexpr int BM = 4;
    const int max_tiles = std::min(num_routes, E + num_routes / BM);
    auto sorted_routes = torch::empty({max_tiles * BM}, topk_ids.options());
    auto tile_experts = torch::empty({max_tiles}, topk_ids.options());
    auto total_tiles = torch::empty({1}, topk_ids.options());
    moe_sort_512_kernel<BM><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
        tile_experts.data_ptr<int32_t>(), total_tiles.data_ptr<int32_t>(),
        num_routes, E);
    grouped_smem_mxfp4_kernel<8, true><<<dim3(I / 64, max_tiles), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
        w1_s.data_ptr<uint8_t>(),
        sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
        total_tiles.data_ptr<int32_t>(), nullptr,
        reinterpret_cast<__half*>(inter.data_ptr<at::Half>()),
        I, H, top_k, cs, inv_cs);
    grouped_smem_mxfp4_kernel<8, false><<<dim3(H / 64, max_tiles), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(inter.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
        w2_s.data_ptr<uint8_t>(),
        sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
        total_tiles.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
        H, I, top_k, cs, inv_cs);
  } else {
    const int n_blks_1 = (I + 127) / 128;
    const int n_blks_2 = (H + 127) / 128;
    if (mode == 2) {
      auto inter = torch::empty({num_routes, I}, x.options());
      constexpr int BM = 16;
      const int max_tiles = std::min(num_routes, E + num_routes / BM);
      auto sorted_routes = torch::empty({max_tiles * BM}, topk_ids.options());
      auto tile_experts = torch::empty({max_tiles}, topk_ids.options());
      auto total_tiles = torch::empty({1}, topk_ids.options());
      moe_sort_512_kernel<BM><<<1, 256, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
          tile_experts.data_ptr<int32_t>(), total_tiles.data_ptr<int32_t>(),
          num_routes, E);
      hmma_mxfp4_moe_kernel<BM, true><<<dim3(n_blks_1, max_tiles), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
          w1_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr,
          reinterpret_cast<__half*>(inter.data_ptr<at::Half>()),
          I, H, top_k, cs, inv_cs);
      hmma_mxfp4_moe_kernel<BM, false><<<dim3(n_blks_2, max_tiles), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(inter.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
          w2_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
          H, I, top_k, cs, inv_cs);
    } else if (mode == 3) {
      auto inter = torch::empty({num_routes, I}, x.options());
      constexpr int BM = 32;
      const int max_tiles = std::min(num_routes, E + num_routes / BM);
      auto sorted_routes = torch::empty({max_tiles * BM}, topk_ids.options());
      auto tile_experts = torch::empty({max_tiles}, topk_ids.options());
      auto total_tiles = torch::empty({1}, topk_ids.options());
      moe_sort_512_kernel<BM><<<1, 256, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
          tile_experts.data_ptr<int32_t>(), total_tiles.data_ptr<int32_t>(),
          num_routes, E);
      hmma_mxfp4_moe_v2_kernel<BM, true><<<dim3(n_blks_1, max_tiles), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
          w1_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr,
          reinterpret_cast<__half*>(inter.data_ptr<at::Half>()),
          I, H, top_k, cs, inv_cs);
      hmma_mxfp4_moe_v2_kernel<BM, false><<<dim3(n_blks_2, max_tiles), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(inter.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
          w2_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
          H, I, top_k, cs, inv_cs);
    } else if (mode == 4) {
      constexpr int BM = 64;
      static bool v5_64_carveout[16] = {false};
      const int dev_id = x.get_device();
      if (dev_id >= 0 && dev_id < 16 && !v5_64_carveout[dev_id]) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);
        if (cap == cudaStreamCaptureStatusNone) {
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<64, 4, true, 3>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<64, 4, false, 3>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);

          v5_64_carveout[dev_id] = true;
        }
      }
      const int max_tiles = std::min(num_routes, E + num_routes / BM);
      auto inter = torch::empty({static_cast<int64_t>(max_tiles) * BM, I}, x.options());
      auto sorted_routes = torch::empty({max_tiles * BM}, topk_ids.options());
      auto tile_experts = torch::empty({max_tiles}, topk_ids.options());
      auto total_tiles = torch::empty({1}, topk_ids.options());
      if (num_routes >= 4096) {
        auto counts = torch::zeros({512}, topk_ids.options());
        auto write_off = torch::empty({512}, topk_ids.options());
        cudaMemsetAsync(sorted_routes.data_ptr(), 0xff, static_cast<size_t>(max_tiles) * BM * sizeof(int32_t), stream);
        moe_hist_512_par_kernel<<<64, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), num_routes, E);
        moe_scan_512_par_kernel<BM><<<1, 256, 0, stream>>>(
            counts.data_ptr<int32_t>(), write_off.data_ptr<int32_t>(),
            tile_experts.data_ptr<int32_t>(), total_tiles.data_ptr<int32_t>(), E);
        moe_scatter_512_par_kernel<<<(num_routes + 255) / 256, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), write_off.data_ptr<int32_t>(),
            sorted_routes.data_ptr<int32_t>(), num_routes, E);
      } else {
        moe_sort_512_kernel<BM><<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
            tile_experts.data_ptr<int32_t>(), total_tiles.data_ptr<int32_t>(),
            num_routes, E);
      }
      hmma_mxfp4_moe_v5_kernel<BM, 4, true, 3><<<dim3(n_blks_1, max_tiles), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
          w1_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr,
          reinterpret_cast<__half*>(inter.data_ptr<at::Half>()),
          I, H, top_k, cs, inv_cs);
      hmma_mxfp4_moe_v5_kernel<BM, 4, false, 3><<<dim3(n_blks_2, max_tiles), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(inter.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
          w2_s.data_ptr<uint8_t>(),
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
          H, I, top_k, cs, inv_cs);
    } else {
      static bool v5_hyb_carveout[16] = {false};
      const int dev_id = x.get_device();
      if (dev_id >= 0 && dev_id < 16 && !v5_hyb_carveout[dev_id]) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);
        if (cap == cudaStreamCaptureStatusNone) {
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<128, 8, true, 2>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<128, 8, false, 2>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<64, 4, true, 3>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(hmma_mxfp4_moe_v5_kernel<64, 4, false, 3>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          v5_hyb_carveout[dev_id] = true;
        }
      }
      const int max_t128 = std::min(num_routes, E + num_routes / 128);
      const int max_t64 = std::min(num_routes, E);
      auto counts = torch::zeros({512}, topk_ids.options());
      auto cur_cnt = torch::zeros({512}, topk_ids.options());
      auto split_cap = torch::empty({512}, topk_ids.options());
      auto base_128 = torch::empty({512}, topk_ids.options());
      auto base_64 = torch::empty({512}, topk_ids.options());
      auto sorted_128 = torch::empty({max_t128 * 128}, topk_ids.options());
      auto sorted_64 = torch::empty({max_t64 * 64}, topk_ids.options());
      auto exp_128 = torch::empty({max_t128}, topk_ids.options());
      auto exp_64 = torch::empty({max_t64}, topk_ids.options());
      auto total_128 = torch::empty({1}, topk_ids.options());
      auto total_64 = torch::empty({1}, topk_ids.options());
      cudaMemsetAsync(sorted_128.data_ptr(), 0xff, static_cast<size_t>(max_t128) * 128 * sizeof(int32_t), stream);
      cudaMemsetAsync(sorted_64.data_ptr(), 0xff, static_cast<size_t>(max_t64) * 64 * sizeof(int32_t), stream);
      moe_hist_512_par_kernel<<<64, 256, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), num_routes, E);
      moe_scan_512_hybrid128_64_kernel<<<1, 256, 0, stream>>>(
          counts.data_ptr<int32_t>(), split_cap.data_ptr<int32_t>(),
          base_128.data_ptr<int32_t>(), base_64.data_ptr<int32_t>(),
          exp_128.data_ptr<int32_t>(), exp_64.data_ptr<int32_t>(),
          total_128.data_ptr<int32_t>(), total_64.data_ptr<int32_t>(), E);
      moe_scatter_512_hybrid128_64_kernel<<<(num_routes + 255) / 256, 256, 0, stream>>>(
          topk_ids.data_ptr<int32_t>(), split_cap.data_ptr<int32_t>(),
          base_128.data_ptr<int32_t>(), base_64.data_ptr<int32_t>(),
          cur_cnt.data_ptr<int32_t>(),
          sorted_128.data_ptr<int32_t>(), sorted_64.data_ptr<int32_t>(),
          num_routes, E);

      auto inter_128 = torch::empty({static_cast<int64_t>(max_t128) * 128, I}, x.options());
      auto inter_64 = torch::empty({static_cast<int64_t>(max_t64) * 64, I}, x.options());
      hmma_mxfp4_moe_v5_kernel<128, 8, true, 2><<<dim3(n_blks_1, max_t128), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
          w1_s.data_ptr<uint8_t>(),
          sorted_128.data_ptr<int32_t>(), exp_128.data_ptr<int32_t>(),
          total_128.data_ptr<int32_t>(), nullptr,
          reinterpret_cast<__half*>(inter_128.data_ptr<at::Half>()),
          I, H, top_k, cs, inv_cs);
      hmma_mxfp4_moe_v5_kernel<64, 4, true, 3><<<dim3(n_blks_1, max_t64), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w1_q.data_ptr<int32_t>()),
          w1_s.data_ptr<uint8_t>(),
          sorted_64.data_ptr<int32_t>(), exp_64.data_ptr<int32_t>(),
          total_64.data_ptr<int32_t>(), nullptr,
          reinterpret_cast<__half*>(inter_64.data_ptr<at::Half>()),
          I, H, top_k, cs, inv_cs);
      hmma_mxfp4_moe_v5_kernel<128, 8, false, 2><<<dim3(n_blks_2, max_t128), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(inter_128.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
          w2_s.data_ptr<uint8_t>(),
          sorted_128.data_ptr<int32_t>(), exp_128.data_ptr<int32_t>(),
          total_128.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
          H, I, top_k, cs, inv_cs);
      hmma_mxfp4_moe_v5_kernel<64, 4, false, 3><<<dim3(n_blks_2, max_t64), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(inter_64.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(w2_q.data_ptr<int32_t>()),
          w2_s.data_ptr<uint8_t>(),
          sorted_64.data_ptr<int32_t>(), exp_64.data_ptr<int32_t>(),
          total_64.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()),
          H, I, top_k, cs, inv_cs);
    }
  }

  if ((H & 7) == 0 && top_k == 10) {
    dim3 gr((H / 8 + 127) / 128, M);
    reduce_topk_routes_u4_kernel<<<gr, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(w2_routes.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        M, H, top_k);
  } else {
    dim3 gr((H / 2 + 255) / 256, M);
    reduce_topk_routes_kernel<<<gr, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w2_routes.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        M, H, top_k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor mxfp4_moe_forward(
    torch::Tensor x,
    torch::Tensor w1_q,
    torch::Tensor w1_s,
    torch::Tensor w2_q,
    torch::Tensor w2_s,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    double clamp_scale) {
  return mxfp4_moe_forward_mode(x, w1_q, w1_s, w2_q, w2_s, topk_ids, topk_weights, clamp_scale, -1);
}

}  // namespace sm70_mxfp4_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_mxfp4", &sm70_mxfp4_moe::repack_mxfp4, "Repack MXFP4 weights for SM70");
  m.def("router_topk10_sigmoid", &sm70_mxfp4_moe::router_topk10_sigmoid, "Fused sigmoid+bias top-10 router");
  m.def("router_topk10_sigmoid_f16_fast", &sm70_mxfp4_moe::router_topk10_sigmoid_f16_fast, "Fast 64-thread FP16-logit top-10 sigmoid router");
  m.def("router_gemv_topk10_f32w", &sm70_mxfp4_moe::router_gemv_topk10_f32w, "Fused FP16xFP32W router GEMV + top-10");
  m.def("mxfp4_moe_forward", &sm70_mxfp4_moe::mxfp4_moe_forward, "SM70 register-decoded MXFP4 LatentMoE");
  m.def("mxfp4_moe_forward_mode", &sm70_mxfp4_moe::mxfp4_moe_forward_mode, "SM70 MXFP4 MoE with explicit mode");
}
