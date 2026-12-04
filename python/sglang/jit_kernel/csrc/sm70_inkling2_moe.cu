// SPDX-License-Identifier: Apache-2.0
// High-throughput Native Volta (SM70) TP-Sharded Register-Decoded NVFP4 & MXFP8 MoE
// for ThinkingMachines Inkling-2-Mini (E=128, H=2304, I_tp in {288, 576, 1152}, top_k=8).
//
// Features:
//   - Zero __constant__ LUTs (pure register bitwise FP4/E4M3/UE8M0 decoding)
//   - W13 32-col (gate[32], up[32]) tile interleaving -> 100% register-fused capped_swiglu
//   - Mode 0 (M=1..4): Direct unsorted decode_w13 + decode_w2_reduce (2 launches, 0 sort/memset/atomic)
//   - Mode 1 (M=5..24): Zero-spill paired-2 expert-deduplicated w13 + decode_w2_reduce
//   - Mode 3 (M=25..192): Double-buffered HMMA BM=16, BN=128, BK=32 (128 threads)
//   - Mode 4 (M=193..512): Double-buffered HMMA BM=32, BN=128, BK=32 (128 threads)
//   - Mode 5 (M>512): Double-buffered HMMA BM=64, BN=128, BK=32 (128 threads) + coalesced non-atomic W2 + topk8 reduce
//   - Mode 6 (M>512): Double-buffered HMMA BM=128, BN=128, BK=32 (256 threads) + coalesced non-atomic W2 + topk8 reduce

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sm70_inkling2_moe {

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

__device__ __forceinline__ float capped_swiglu(
    float gate, float up, float gate_cap, float up_cap) {
  const float sig = fast_sigmoid(gate);
  if (gate_cap > 0.0f) {
    gate = gate_cap * tanhf(gate / gate_cap);
  }
  if (up_cap > 0.0f) {
    up = up_cap * tanhf(up / up_cap);
  }
  return gate * sig * up;
}

// ============================================================================
// Register-only Bitwise Decoders (ZERO __constant__ memory!)
// ============================================================================
__device__ __forceinline__ void dequant_fp4x8_linear(uint32_t packed, __half2* val) {
  const uint32_t even = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  packed >>= 4;
  const uint32_t odd = ((packed << 1) & 0x0e0e0e0eu) | ((packed << 4) & 0x80808080u);
  const uint32_t r0 = __byte_perm(even, 0, 0x1404);
  const uint32_t r1 = __byte_perm(odd,  0, 0x1404);
  const uint32_t r2 = __byte_perm(even, 0, 0x3424);
  const uint32_t r3 = __byte_perm(odd,  0, 0x3424);
  val[0] = *reinterpret_cast<const __half2*>(&r0);
  val[1] = *reinterpret_cast<const __half2*>(&r1);
  val[2] = *reinterpret_cast<const __half2*>(&r2);
  val[3] = *reinterpret_cast<const __half2*>(&r3);
}

__device__ __forceinline__ void decode_e4m3_scales8_p7(uint2 raw, __half2* sc) {
  const __half2 mul32768 = __float2half2_rn(32768.0f);
  const uint32_t b0 = __byte_perm(raw.x, 0, 0x4140) << 7;
  const uint32_t b1 = __byte_perm(raw.x, 0, 0x4342) << 7;
  const uint32_t b2 = __byte_perm(raw.y, 0, 0x4140) << 7;
  const uint32_t b3 = __byte_perm(raw.y, 0, 0x4342) << 7;
  sc[0] = __hmul2(*reinterpret_cast<const __half2*>(&b0), mul32768);
  sc[1] = __hmul2(*reinterpret_cast<const __half2*>(&b1), mul32768);
  sc[2] = __hmul2(*reinterpret_cast<const __half2*>(&b2), mul32768);
  sc[3] = __hmul2(*reinterpret_cast<const __half2*>(&b3), mul32768);
}

__device__ __forceinline__ void load_e4m3_scales8_p7(const uint8_t* ptr, __half2* sc) {
  decode_e4m3_scales8_p7(*reinterpret_cast<const uint2*>(ptr), sc);
}

__device__ __forceinline__ void load_e4m3_scales8_p0(const uint8_t* ptr, __half2* sc) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __half2 mul256 = __float2half2_rn(256.0f);
  const uint32_t b0 = __byte_perm(raw.x, 0, 0x4140) << 7;
  const uint32_t b1 = __byte_perm(raw.x, 0, 0x4342) << 7;
  const uint32_t b2 = __byte_perm(raw.y, 0, 0x4140) << 7;
  const uint32_t b3 = __byte_perm(raw.y, 0, 0x4342) << 7;
  sc[0] = __hmul2(*reinterpret_cast<const __half2*>(&b0), mul256);
  sc[1] = __hmul2(*reinterpret_cast<const __half2*>(&b1), mul256);
  sc[2] = __hmul2(*reinterpret_cast<const __half2*>(&b2), mul256);
  sc[3] = __hmul2(*reinterpret_cast<const __half2*>(&b3), mul256);
}


__device__ __forceinline__ void dequant_fp8x8_linear(uint2 packed, __half2* val) {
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

__device__ __forceinline__ uint16_t decode_ue8m0_fp16_p14(uint8_t s) {
  if (s == 255) return 0u;
  const int exp16 = static_cast<int>(s) - 98;
  if (exp16 >= 1 && exp16 <= 30) {
    return static_cast<uint16_t>(exp16 << 10);
  }
  return __half_as_ushort(__float2half_rn(ldexpf(1.0f, static_cast<int>(s) - 113)));
}

__device__ __forceinline__ void decode_ue8m0_scales8_p14(uint2 raw, __half2* sc) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t h = static_cast<uint32_t>(decode_ue8m0_fp16_p14(b[2 * p])) |
                       (static_cast<uint32_t>(decode_ue8m0_fp16_p14(b[2 * p + 1])) << 16);
    sc[p] = *reinterpret_cast<const __half2*>(&h);
  }
}

__device__ __forceinline__ void load_ue8m0_scales8_p14(const uint8_t* ptr, __half2* sc) {
  decode_ue8m0_scales8_p14(*reinterpret_cast<const uint2*>(ptr), sc);
}

__device__ __forceinline__ __half2 broadcast_half_reg(const uint32_t* xr, int idx) {
  const uint32_t word = xr[idx >> 1];
  const uint32_t dup = (idx & 1) ? __byte_perm(word, word, 0x3232)
                                 : __byte_perm(word, word, 0x1010);
  return *reinterpret_cast<const __half2*>(&dup);
}

// ============================================================================
// 1. One-Time GPU Repack Kernels
// ============================================================================
template <bool IS_W13>
__global__ void repack_nvfp4_kernel(
    const uint8_t* __restrict__ raw_w,
    const uint8_t* __restrict__ raw_s,
    uint32_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int E,
    int N,
    int K) {
  const int num_g = K >> 4;
  const int num_nt = N >> 6;
  const int I = N >> 1;
  const int64_t total_qwords = static_cast<int64_t>(E) * num_g * num_nt * 16 * 8;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_qwords) return;

  int64_t tmp = idx;
  const int qw = static_cast<int>(tmp & 7); tmp >>= 3;
  const int r  = static_cast<int>(tmp & 15); tmp >>= 4;
  const int nt = static_cast<int>(tmp % num_nt); tmp /= num_nt;
  const int g  = static_cast<int>(tmp % num_g); tmp /= num_g;
  const int e  = static_cast<int>(tmp);

  const int k = g * 16 + r;
  const int k_byte = k >> 1;
  const int k_shift = (k & 1) * 4;
  const int col_tile_base = qw * 8;

  constexpr int kPerm[8] = {0, 2, 1, 3, 4, 6, 5, 7};
  uint32_t packed = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c_in_tile = col_tile_base + kPerm[j];
    int orig_n;
    if constexpr (IS_W13) {
      orig_n = (c_in_tile < 32) ? ((nt * 32 + c_in_tile) * 2)
                                : ((nt * 32 + (c_in_tile - 32)) * 2 + 1);
    } else {
      orig_n = nt * 64 + c_in_tile;
    }
    const uint8_t b = raw_w[(static_cast<int64_t>(e) * N + orig_n) * (K >> 1) + k_byte];
    const uint32_t nib = (b >> k_shift) & 0xFu;
    packed |= (nib << (j * 4));
  }
  out_q[idx] = packed;

  if (r == 0) {
    const int64_t dst_s_base = (static_cast<int64_t>(e) * num_g + g) * N + nt * 64 + col_tile_base;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c_in_tile = col_tile_base + j;
      int orig_n;
      if constexpr (IS_W13) {
        orig_n = (c_in_tile < 32) ? ((nt * 32 + c_in_tile) * 2)
                                  : ((nt * 32 + (c_in_tile - 32)) * 2 + 1);
      } else {
        orig_n = nt * 64 + c_in_tile;
      }
      out_s[dst_s_base + j] = raw_s[(static_cast<int64_t>(e) * N + orig_n) * num_g + g];
    }
  }
}

template <bool IS_W13>
__global__ void repack_mxfp8_kernel(
    const uint8_t* __restrict__ raw_w,
    const uint8_t* __restrict__ raw_s,
    uint2* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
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
      orig_n = (c_in_tile < 32) ? ((nt * 32 + c_in_tile) * 2)
                                : ((nt * 32 + (c_in_tile - 32)) * 2 + 1);
    } else {
      orig_n = nt * 64 + c_in_tile;
    }
    bytes[j] = raw_w[(static_cast<int64_t>(e) * N + orig_n) * K + k];
  }
  out_q[idx] = *reinterpret_cast<const uint2*>(bytes);

  if (r == 0) {
    const int64_t dst_s_base = (static_cast<int64_t>(e) * num_g + g) * N + nt * 64 + col_tile_base;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c_in_tile = col_tile_base + j;
      int orig_n;
      if constexpr (IS_W13) {
        orig_n = (c_in_tile < 32) ? ((nt * 32 + c_in_tile) * 2)
                                  : ((nt * 32 + (c_in_tile - 32)) * 2 + 1);
      } else {
        orig_n = nt * 64 + c_in_tile;
      }
      out_s[dst_s_base + j] = raw_s[(static_cast<int64_t>(e) * N + orig_n) * num_g + g];
    }
  }
}

// ============================================================================
// 2. Fast TP-128 Route Sorter
// ============================================================================
template <int BLOCK_M>
__global__ void __launch_bounds__(256) moe_sort_tp_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int num_routes,
    int num_experts) {
  __shared__ int counts[256];
  __shared__ int tile_off[256];
  __shared__ int write_cur[256];
  __shared__ int s_total_tiles;

  const int tid = threadIdx.x;
  if (tid < num_experts) {
    counts[tid] = 0;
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
  if (tid < num_experts) {
    const int c = counts[tid];
    if (c > 0) {
      const int nt = (c + BLOCK_M - 1) / BLOCK_M;
      const int base = tile_off[tid];
      for (int t = 0; t < nt; ++t) {
        tile_experts[base + t] = tid;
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

// ============================================================================
// 3. Direct Unsorted Decode Kernels (M <= 4: 2 launches total!)
// ============================================================================
template <bool IS_NVFP4>
__global__ void __launch_bounds__(192, 4) decode_w13_swiglu_kernel(
    const __half* __restrict__ X,
    const void* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_gs,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ inter_out,
    int I,
    int K,
    int top_k,
    float gate_cap,
    float up_cap) {
  constexpr int kSplits = 24;
  constexpr int kStride = 68;
  __shared__ __align__(16) float part_s[kSplits * kStride];

  const int nt = blockIdx.x;
  const int route = blockIdx.y;
  const int tok = route / top_k;
  const int exp = topk_ids[route];
  const int num_nt = I >> 5;
  const int N = I << 1;

  const int qw = threadIdx.x & 7;
  const int split = threadIdx.x >> 3;

  constexpr int kGroupSize = IS_NVFP4 ? 16 : 32;
  const int num_g = K / kGroupSize;
  const int g_per_split = num_g / kSplits;
  const int g0 = split * g_per_split;

  __half2 acc[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};

  const __half* xp = X + static_cast<int64_t>(tok) * K;
  const uint8_t* sp_exp = W_s + static_cast<int64_t>(exp) * num_g * N + nt * 64 + qw * 8;

  if constexpr (IS_NVFP4) {
    const uint32_t* qp_exp = reinterpret_cast<const uint32_t*>(W_q) +
                             static_cast<int64_t>(exp) * num_g * num_nt * 128 +
                             nt * 128 + qw;
    const __half2 mul128 = __float2half2_rn(128.0f);
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_e4m3_scales8_p0(sp_exp + static_cast<int64_t>(g) * N, sc);
      uint32_t xr[8];
      const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp + g * 16));
      const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + g * 16 + 8));
      xr[0] = xa.x; xr[1] = xa.y; xr[2] = xa.z; xr[3] = xa.w;
      xr[4] = xb.x; xr[5] = xb.y; xr[6] = xb.z; xr[7] = xb.w;
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 128;
      __half2 sub[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t w = __ldg(qp_g + r * 8);
        const __half2 xh = __hmul2(broadcast_half_reg(xr, r), mul128);
        __half2 v[4];
        dequant_fp4x8_linear(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          sub[p] = __hfma2(xh, v[p], sub[p]);
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc[p] = __hfma2(sc[p], sub[p], acc[p]);
      }
    }
  } else {
    const uint2* qp_exp = reinterpret_cast<const uint2*>(W_q) +
                          static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                          nt * 256 + qw;
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_ue8m0_scales8_p14(sp_exp + static_cast<int64_t>(g) * N, sc);
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t xr[8];
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp + g * 32 + sub * 16));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + g * 32 + sub * 16 + 8));
        xr[0] = xa.x; xr[1] = xa.y; xr[2] = xa.z; xr[3] = xa.w;
        xr[4] = xb.x; xr[5] = xb.y; xr[6] = xb.z; xr[7] = xb.w;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const uint2 w = __ldg(qp_g + (sub * 16 + r) * 8);
          const __half2 xh = broadcast_half_reg(xr, r);
          __half2 v[4];
          dequant_fp8x8_linear(w, v);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            acc[p] = __hfma2(xh, __hmul2(sc[p], v[p]), acc[p]);
          }
        }
      }
    }
  }

  float* row_s = part_s + split * kStride + qw * 8;
#pragma unroll
  for (int p = 0; p < 4; p += 2) {
    float4 fv;
    fv.x = __low2float(acc[p]);
    fv.y = __high2float(acc[p]);
    fv.z = __low2float(acc[p + 1]);
    fv.w = __high2float(acc[p + 1]);
    *reinterpret_cast<float4*>(row_s + 2 * p) = fv;
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int c = threadIdx.x;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      g_sum += part_s[s * kStride + c];
      u_sum += part_s[s * kStride + 32 + c];
    }
    const float gs = IS_NVFP4 ? W_gs[exp] : (1.0f / 64.0f);
    const float out_v = capped_swiglu(g_sum * gs, u_sum * gs, gate_cap, up_cap);
    inter_out[static_cast<int64_t>(route) * I + nt * 32 + c] = __float2half_rn(out_v);
  }
}

template <bool IS_NVFP4>
__global__ void __launch_bounds__(288, 3) decode_w2_reduce_kernel(
    const __half* __restrict__ inter,
    const void* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_gs,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out,
    int H,
    int I,
    int top_k) {
  constexpr int kSplits = 9;
  constexpr int kTopK = 8;
  constexpr int kStride = 36;
  __shared__ __align__(16) float part_s[kTopK * kSplits * kStride];

  const int half_tile = blockIdx.x;
  const int tok = blockIdx.y;
  const int nt = half_tile >> 1;
  const int qw_base = (half_tile & 1) << 2;
  const int num_nt = H >> 6;

  const int tid = threadIdx.x;
  const int q_local = tid & 3;
  const int rs = tid >> 2;
  const int split = rs % kSplits;
  const int rk = rs / kSplits;
  const int qw = qw_base + q_local;
  const int route = tok * kTopK + rk;
  const int exp = topk_ids[route];

  constexpr int kGroupSize = IS_NVFP4 ? 16 : 32;
  const int num_g = I / kGroupSize;
  const int g_per_split = num_g / kSplits;
  const int g0 = split * g_per_split;

  __half2 acc[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};

  const __half* xp = inter + static_cast<int64_t>(route) * I;
  const uint8_t* sp_exp = W_s + static_cast<int64_t>(exp) * num_g * H + nt * 64 + qw * 8;

  if constexpr (IS_NVFP4) {
    const uint32_t* qp_exp = reinterpret_cast<const uint32_t*>(W_q) +
                             static_cast<int64_t>(exp) * num_g * num_nt * 128 +
                             nt * 128 + qw;
    const __half2 mul128 = __float2half2_rn(128.0f);
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_e4m3_scales8_p0(sp_exp + static_cast<int64_t>(g) * H, sc);
      uint32_t xr[8];
      const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp + g * 16));
      const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + g * 16 + 8));
      xr[0] = xa.x; xr[1] = xa.y; xr[2] = xa.z; xr[3] = xa.w;
      xr[4] = xb.x; xr[5] = xb.y; xr[6] = xb.z; xr[7] = xb.w;
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 128;
      __half2 sub[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t w = __ldg(qp_g + r * 8);
        const __half2 xh = __hmul2(broadcast_half_reg(xr, r), mul128);
        __half2 v[4];
        dequant_fp4x8_linear(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          sub[p] = __hfma2(xh, v[p], sub[p]);
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc[p] = __hfma2(sc[p], sub[p], acc[p]);
      }
    }
  } else {
    const uint2* qp_exp = reinterpret_cast<const uint2*>(W_q) +
                          static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                          nt * 256 + qw;
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_ue8m0_scales8_p14(sp_exp + static_cast<int64_t>(g) * H, sc);
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t xr[8];
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp + g * 32 + sub * 16));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + g * 32 + sub * 16 + 8));
        xr[0] = xa.x; xr[1] = xa.y; xr[2] = xa.z; xr[3] = xa.w;
        xr[4] = xb.x; xr[5] = xb.y; xr[6] = xb.z; xr[7] = xb.w;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const uint2 w = __ldg(qp_g + (sub * 16 + r) * 8);
          const __half2 xh = broadcast_half_reg(xr, r);
          __half2 v[4];
          dequant_fp8x8_linear(w, v);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            acc[p] = __hfma2(xh, __hmul2(sc[p], v[p]), acc[p]);
          }
        }
      }
    }
  }

  const float mult = (IS_NVFP4 ? W_gs[exp] : (1.0f / 64.0f)) * topk_weights[route];
  float* row_s = part_s + rs * kStride + q_local * 8;
#pragma unroll
  for (int p = 0; p < 4; p += 2) {
    float4 fv;
    fv.x = __low2float(acc[p]) * mult;
    fv.y = __high2float(acc[p]) * mult;
    fv.z = __low2float(acc[p + 1]) * mult;
    fv.w = __high2float(acc[p + 1]) * mult;
    *reinterpret_cast<float4*>(row_s + 2 * p) = fv;
  }
  __syncthreads();

  if (tid < 32) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kTopK * kSplits; ++i) {
      sum += part_s[i * kStride + tid];
    }
    out[static_cast<int64_t>(tok) * H + half_tile * 32 + tid] = __float2half_rn(sum);
  }
}

// ============================================================================
// 4. Zero-Spill Paired-2 Expert-Deduplicated W13 (M = 5..24)
// ============================================================================
template <bool IS_NVFP4>
__global__ void __launch_bounds__(192, 3) paired2_w13_swiglu_kernel(
    const __half* __restrict__ X,
    const void* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_gs,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    __half* __restrict__ inter_out,
    int I,
    int K,
    int top_k,
    float gate_cap,
    float up_cap) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int nt = blockIdx.x;
  const int num_nt = I >> 5;
  const int N = I << 1;

  const int r0 = sorted_routes[tile_idx * 2 + 0];
  const int r1 = sorted_routes[tile_idx * 2 + 1];
  if (r0 < 0) return;
  const int tok0 = r0 / top_k;
  const bool has1 = (r1 >= 0);
  const int tok1 = has1 ? (r1 / top_k) : tok0;

  constexpr int kSplits = 24;
  constexpr int kStride = 68;
  __shared__ __align__(16) float part_s[kSplits * kStride];

  const int qw = threadIdx.x & 7;
  const int split = threadIdx.x >> 3;
  constexpr int kGroupSize = IS_NVFP4 ? 16 : 32;
  const int num_g = K / kGroupSize;
  const int g_per_split = num_g / kSplits;
  const int g0 = split * g_per_split;

  __half2 acc0[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  __half2 acc1[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};

  const __half* xp0 = X + static_cast<int64_t>(tok0) * K;
  const __half* xp1 = X + static_cast<int64_t>(tok1) * K;
  const uint8_t* sp_exp = W_s + static_cast<int64_t>(exp) * num_g * N + nt * 64 + qw * 8;

  if constexpr (IS_NVFP4) {
    const uint32_t* qp_exp = reinterpret_cast<const uint32_t*>(W_q) +
                             static_cast<int64_t>(exp) * num_g * num_nt * 128 +
                             nt * 128 + qw;
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_e4m3_scales8_p7(sp_exp + static_cast<int64_t>(g) * N, sc);
      uint32_t xr0[8], xr1[8];
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 16));
      const uint4 xb0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 16 + 8));
      xr0[0] = xa0.x; xr0[1] = xa0.y; xr0[2] = xa0.z; xr0[3] = xa0.w;
      xr0[4] = xb0.x; xr0[5] = xb0.y; xr0[6] = xb0.z; xr0[7] = xb0.w;
      if (has1) {
        const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 16));
        const uint4 xb1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 16 + 8));
        xr1[0] = xa1.x; xr1[1] = xa1.y; xr1[2] = xa1.z; xr1[3] = xa1.w;
        xr1[4] = xb1.x; xr1[5] = xb1.y; xr1[6] = xb1.z; xr1[7] = xb1.w;
      }
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 128;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t w = __ldg(qp_g + r * 8);
        __half2 v[4];
        dequant_fp4x8_linear(w, v);
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = __hmul2(sc[p], v[p]);
        const __half2 x0 = broadcast_half_reg(xr0, r);
#pragma unroll
        for (int p = 0; p < 4; ++p) acc0[p] = __hfma2(x0, v[p], acc0[p]);
        if (has1) {
          const __half2 x1 = broadcast_half_reg(xr1, r);
#pragma unroll
          for (int p = 0; p < 4; ++p) acc1[p] = __hfma2(x1, v[p], acc1[p]);
        }
      }
    }
  } else {
    const uint2* qp_exp = reinterpret_cast<const uint2*>(W_q) +
                          static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                          nt * 256 + qw;
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_ue8m0_scales8_p14(sp_exp + static_cast<int64_t>(g) * N, sc);
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t xr0[8], xr1[8];
        const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 32 + sub * 16));
        const uint4 xb0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 32 + sub * 16 + 8));
        xr0[0] = xa0.x; xr0[1] = xa0.y; xr0[2] = xa0.z; xr0[3] = xa0.w;
        xr0[4] = xb0.x; xr0[5] = xb0.y; xr0[6] = xb0.z; xr0[7] = xb0.w;
        if (has1) {
          const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 32 + sub * 16));
          const uint4 xb1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 32 + sub * 16 + 8));
          xr1[0] = xa1.x; xr1[1] = xa1.y; xr1[2] = xa1.z; xr1[3] = xa1.w;
          xr1[4] = xb1.x; xr1[5] = xb1.y; xr1[6] = xb1.z; xr1[7] = xb1.w;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const uint2 w = __ldg(qp_g + (sub * 16 + r) * 8);
          __half2 v[4];
          dequant_fp8x8_linear(w, v);
#pragma unroll
          for (int p = 0; p < 4; ++p) v[p] = __hmul2(sc[p], v[p]);
          const __half2 x0 = broadcast_half_reg(xr0, r);
#pragma unroll
          for (int p = 0; p < 4; ++p) acc0[p] = __hfma2(x0, v[p], acc0[p]);
          if (has1) {
            const __half2 x1 = broadcast_half_reg(xr1, r);
#pragma unroll
            for (int p = 0; p < 4; ++p) acc1[p] = __hfma2(x1, v[p], acc1[p]);
          }
        }
      }
    }
  }

  const float gs = IS_NVFP4 ? W_gs[exp] : (1.0f / 64.0f);
  float* row_s = part_s + split * kStride + qw * 8;
#pragma unroll
  for (int p = 0; p < 4; p += 2) {
    *reinterpret_cast<float4*>(row_s + 2 * p) = make_float4(
        __low2float(acc0[p]), __high2float(acc0[p]),
        __low2float(acc0[p + 1]), __high2float(acc0[p + 1]));
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = threadIdx.x;
    float g_sum = 0.0f, u_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      g_sum += part_s[s * kStride + c];
      u_sum += part_s[s * kStride + 32 + c];
    }
    inter_out[static_cast<int64_t>(r0) * I + nt * 32 + c] =
        __float2half_rn(capped_swiglu(g_sum * gs, u_sum * gs, gate_cap, up_cap));
  }
  if (has1) {
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      *reinterpret_cast<float4*>(row_s + 2 * p) = make_float4(
          __low2float(acc1[p]), __high2float(acc1[p]),
          __low2float(acc1[p + 1]), __high2float(acc1[p + 1]));
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int c = threadIdx.x;
      float g_sum = 0.0f, u_sum = 0.0f;
#pragma unroll
      for (int s = 0; s < kSplits; ++s) {
        g_sum += part_s[s * kStride + c];
        u_sum += part_s[s * kStride + 32 + c];
      }
      inter_out[static_cast<int64_t>(r1) * I + nt * 32 + c] =
          __float2half_rn(capped_swiglu(g_sum * gs, u_sum * gs, gate_cap, up_cap));
    }
  }
}

// ============================================================================
// 5. Double-Buffered Volta hmma.884.row.row Grouped GEMM
//    BM in {16, 32, 64} (128 threads = 2x2 warps) and BM=128 (256 threads = 4x2 warps)
//    OUT_MODE: 0 = W13 register-fused capped_swiglu -> inter[route, I] FP16
//              1 = W2 atomicAdd -> accum[tok, H] FP32 (for small/medium M)
//              2 = W2 coalesced direct -> w2_routes[route, H] FP16 (ZERO atomics for large M!)
// ============================================================================
// ============================================================================
// 4b. Zero-Spill Paired-2 Expert-Deduplicated W2 (M = 4..24)
//     NVFP4: 96 thr = 16 qw (128 cols) x 6 splits (num_g = 18/36/72)
//     MXFP8: 96 thr = 32 qw (256 cols) x 3 splits (num_g = 9/18/36)
// ============================================================================
template <bool IS_NVFP4>
__global__ void __launch_bounds__(96, 8) paired2_w2_kernel(
    const __half* __restrict__ inter,
    const void* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_gs,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ w2_routes,
    int H,
    int I) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int r0 = sorted_routes[tile_idx * 2 + 0];
  const int r1 = sorted_routes[tile_idx * 2 + 1];
  if (r0 < 0) return;
  const bool has1 = (r1 >= 0);

  constexpr int kNTPerBlk = IS_NVFP4 ? 2 : 4;
  constexpr int kSplits = IS_NVFP4 ? 6 : 3;
  constexpr int kQW = kNTPerBlk * 8;      // 16 or 32
  constexpr int kCols = kNTPerBlk * 64;   // 128 or 256
  constexpr int kStride = kCols + 4;
  __shared__ __align__(16) float part_s[kSplits * kStride];

  const int tid = threadIdx.x;
  const int qw_tot = tid & (kQW - 1);
  const int split = tid / kQW;
  const int nt = blockIdx.x * kNTPerBlk + (qw_tot >> 3);
  const int qw = qw_tot & 7;
  const int num_nt = H >> 6;

  constexpr int kGroupSize = IS_NVFP4 ? 16 : 32;
  const int num_g = I / kGroupSize;
  const int g_per_split = num_g / kSplits;
  const int g0 = split * g_per_split;

  __half2 acc0[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  __half2 acc1[4] = {
      __float2half2_rn(0.0f), __float2half2_rn(0.0f),
      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};

  const __half* xp0 = inter + static_cast<int64_t>(r0) * I;
  const __half* xp1 = inter + static_cast<int64_t>(has1 ? r1 : r0) * I;
  const uint8_t* sp_exp = W_s + static_cast<int64_t>(exp) * num_g * H + nt * 64 + qw * 8;

  if constexpr (IS_NVFP4) {
    const uint32_t* qp_exp = reinterpret_cast<const uint32_t*>(W_q) +
                             static_cast<int64_t>(exp) * num_g * num_nt * 128 +
                             nt * 128 + qw;
    const __half2 mul128 = __float2half2_rn(128.0f);
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_e4m3_scales8_p0(sp_exp + static_cast<int64_t>(g) * H, sc);
      uint32_t xr0[8], xr1[8];
      const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 16));
      const uint4 xb0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 16 + 8));
      xr0[0] = xa0.x; xr0[1] = xa0.y; xr0[2] = xa0.z; xr0[3] = xa0.w;
      xr0[4] = xb0.x; xr0[5] = xb0.y; xr0[6] = xb0.z; xr0[7] = xb0.w;
      if (has1) {
        const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 16));
        const uint4 xb1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 16 + 8));
        xr1[0] = xa1.x; xr1[1] = xa1.y; xr1[2] = xa1.z; xr1[3] = xa1.w;
        xr1[4] = xb1.x; xr1[5] = xb1.y; xr1[6] = xb1.z; xr1[7] = xb1.w;
      }
      const uint32_t* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 128;
      __half2 sub0[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
      __half2 sub1[4] = {
          __float2half2_rn(0.0f), __float2half2_rn(0.0f),
          __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t w = __ldg(qp_g + r * 8);
        __half2 v[4];
        dequant_fp4x8_linear(w, v);
        const __half2 xh0 = __hmul2(broadcast_half_reg(xr0, r), mul128);
#pragma unroll
        for (int p = 0; p < 4; ++p) sub0[p] = __hfma2(xh0, v[p], sub0[p]);
        if (has1) {
          const __half2 xh1 = __hmul2(broadcast_half_reg(xr1, r), mul128);
#pragma unroll
          for (int p = 0; p < 4; ++p) sub1[p] = __hfma2(xh1, v[p], sub1[p]);
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) acc0[p] = __hfma2(sc[p], sub0[p], acc0[p]);
      if (has1) {
#pragma unroll
        for (int p = 0; p < 4; ++p) acc1[p] = __hfma2(sc[p], sub1[p], acc1[p]);
      }
    }
  } else {
    const uint2* qp_exp = reinterpret_cast<const uint2*>(W_q) +
                          static_cast<int64_t>(exp) * num_g * num_nt * 256 +
                          nt * 256 + qw;
    for (int gi = 0; gi < g_per_split; ++gi) {
      const int g = g0 + gi;
      __half2 sc[4];
      load_ue8m0_scales8_p14(sp_exp + static_cast<int64_t>(g) * H, sc);
      const uint2* qp_g = qp_exp + static_cast<int64_t>(g) * num_nt * 256;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t xr0[8], xr1[8];
        const uint4 xa0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 32 + sub * 16));
        const uint4 xb0 = __ldg(reinterpret_cast<const uint4*>(xp0 + g * 32 + sub * 16 + 8));
        xr0[0] = xa0.x; xr0[1] = xa0.y; xr0[2] = xa0.z; xr0[3] = xa0.w;
        xr0[4] = xb0.x; xr0[5] = xb0.y; xr0[6] = xb0.z; xr0[7] = xb0.w;
        if (has1) {
          const uint4 xa1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 32 + sub * 16));
          const uint4 xb1 = __ldg(reinterpret_cast<const uint4*>(xp1 + g * 32 + sub * 16 + 8));
          xr1[0] = xa1.x; xr1[1] = xa1.y; xr1[2] = xa1.z; xr1[3] = xa1.w;
          xr1[4] = xb1.x; xr1[5] = xb1.y; xr1[6] = xb1.z; xr1[7] = xb1.w;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const uint2 w = __ldg(qp_g + (sub * 16 + r) * 8);
          __half2 v[4];
          dequant_fp8x8_linear(w, v);
#pragma unroll
          for (int p = 0; p < 4; ++p) v[p] = __hmul2(sc[p], v[p]);
          const __half2 xh0 = broadcast_half_reg(xr0, r);
#pragma unroll
          for (int p = 0; p < 4; ++p) acc0[p] = __hfma2(xh0, v[p], acc0[p]);
          if (has1) {
            const __half2 xh1 = broadcast_half_reg(xr1, r);
#pragma unroll
            for (int p = 0; p < 4; ++p) acc1[p] = __hfma2(xh1, v[p], acc1[p]);
          }
        }
      }
    }
  }

  const float base_gs = IS_NVFP4 ? W_gs[exp] : (1.0f / 64.0f);
  const int col_base = blockIdx.x * kCols;

  {
    float* row_s = part_s + split * kStride + qw_tot * 8;
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      float4 fv;
      fv.x = __low2float(acc0[p]);
      fv.y = __high2float(acc0[p]);
      fv.z = __low2float(acc0[p + 1]);
      fv.w = __high2float(acc0[p + 1]);
      *reinterpret_cast<float4*>(row_s + 2 * p) = fv;
    }
    __syncthreads();
    const float mult0 = base_gs * topk_weights[r0];
    __half2* dst0 = reinterpret_cast<__half2*>(w2_routes + static_cast<int64_t>(r0) * H + col_base);
    constexpr int kPairs = kCols / 2;
    for (int c2 = tid; c2 < kPairs; c2 += 96) {
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int sp = 0; sp < kSplits; ++sp) {
        s0 += part_s[sp * kStride + c2 * 2 + 0];
        s1 += part_s[sp * kStride + c2 * 2 + 1];
      }
      dst0[c2] = __halves2half2(__float2half_rn(s0 * mult0), __float2half_rn(s1 * mult0));
    }
  }

  if (has1) {
    __syncthreads();
    float* row_s = part_s + split * kStride + qw_tot * 8;
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      float4 fv;
      fv.x = __low2float(acc1[p]);
      fv.y = __high2float(acc1[p]);
      fv.z = __low2float(acc1[p + 1]);
      fv.w = __high2float(acc1[p + 1]);
      *reinterpret_cast<float4*>(row_s + 2 * p) = fv;
    }
    __syncthreads();
    const float mult1 = base_gs * topk_weights[r1];
    __half2* dst1 = reinterpret_cast<__half2*>(w2_routes + static_cast<int64_t>(r1) * H + col_base);
    constexpr int kPairs = kCols / 2;
    for (int c2 = tid; c2 < kPairs; c2 += 96) {
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int sp = 0; sp < kSplits; ++sp) {
        s0 += part_s[sp * kStride + c2 * 2 + 0];
        s1 += part_s[sp * kStride + c2 * 2 + 1];
      }
      dst1[c2] = __halves2half2(__float2half_rn(s0 * mult1), __float2half_rn(s1 * mult1));
    }
  }
}

constexpr int kHmmaAStride = 40;

template <int BM, bool IS_NVFP4>
struct alignas(128) HmmaSmem {
  alignas(16) __half a[2][BM * kHmmaAStride];
  alignas(16) uint32_t bq[2][IS_NVFP4 ? 512 : 1024];
  alignas(16) uint8_t bs[2][IS_NVFP4 ? 256 : 128];
  int routes[BM];
};

template <int BM, int THREADS, bool IS_NVFP4, int OUT_MODE>
__global__ void __launch_bounds__(THREADS, BM == 128 ? 2 : (BM == 64 ? 3 : 4))
hmma_grouped_moe_kernel(
    const __half* __restrict__ A,
    const void* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    void* __restrict__ C_out,
    int N,
    int K,
    int top_k,
    float gate_cap,
    float up_cap) {
  constexpr int kMWarps = THREADS / 64;   // 2 for 128 thr, 4 for 256 thr
  constexpr int kMB = BM / (kMWarps * 8); // 1(BM16), 2(BM32), 4(BM64), 4(BM128)
  constexpr bool IS_W13 = (OUT_MODE == 0);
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
  const int wm = warp >> 1;   // 0..kMWarps-1
  const int wn = warp & 1;    // 0..1
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = (hi16 ? 4 : 0) + qp;
  const int warp_m = wm * (kMB * 8);

  __shared__ HmmaSmem<BM, IS_NVFP4> sm;
  if (tid < BM) {
    sm.routes[tid] = sorted_routes[tile_idx * BM + tid];
  }
  __syncthreads();

  // Cooperative A loading: 4 threads per row (each loads uint4 = 8 FP16 -> 32 cols)
  constexpr int kARowsPerStep = THREADS / 4;  // 32 for 128 thr, 64 for 256 thr
  constexpr int kASteps = (BM + kARowsPerStep - 1) / kARowsPerStep;  // 1 or 2
  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const __half* A_ptr0 = nullptr;
  const __half* A_ptr1 = nullptr;
  if (a_r0 < BM) {
    const int r0 = sm.routes[a_r0];
    if (r0 >= 0) {
      const int ar0 = IS_W13 ? (r0 / top_k) : r0;
      A_ptr0 = A + static_cast<int64_t>(ar0) * K + a_c;
    }
  }
  if constexpr (kASteps == 2) {
    const int r1 = sm.routes[a_r0 + kARowsPerStep];
    if (r1 >= 0) {
      const int ar1 = IS_W13 ? (r1 / top_k) : r1;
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

  const int num_k32 = K >> 5;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(exp) * (IS_NVFP4 ? (K >> 4) : num_k32) * N + n_col_base;

  if constexpr (IS_NVFP4) {
    const int num_g = K >> 4;
    const uint32_t* Bq_e = reinterpret_cast<const uint32_t*>(B_q) +
                           static_cast<int64_t>(exp) * num_g * num_nt * 128 +
                           nt0 * 128;
    const int64_t bq_g_stride = static_cast<int64_t>(num_nt) * 128;

    // For THREADS == 128: every thread loads 1 uint2 from g0 and 1 uint2 from g1.
    // For THREADS == 256: tid 0..127 load g0, tid 128..255 load g1 (1 single uint2 per thread!).
    auto load_bq_stage = [&](int k32_idx, uint2& b0, uint2& b1) {
      if constexpr (THREADS == 128) {
        const bool ok = has_hi_tile || (tid < 64);
        b0 = ok ? __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(k32_idx * 2) * bq_g_stride) + tid)
                : make_uint2(0, 0);
        b1 = ok ? __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(k32_idx * 2 + 1) * bq_g_stride) + tid)
                : make_uint2(0, 0);
      } else {
        const int g_off = tid >> 7;
        const int sub_tid = tid & 127;
        const bool ok = has_hi_tile || (sub_tid < 64);
        b0 = ok ? __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(k32_idx * 2 + g_off) * bq_g_stride) + sub_tid)
                : make_uint2(0, 0);
      }
    };
    auto store_bq_stage = [&](int st, uint2 b0, uint2 b1) {
      if constexpr (THREADS == 128) {
        reinterpret_cast<uint2*>(sm.bq[st])[tid] = b0;
        reinterpret_cast<uint2*>(sm.bq[st] + 256)[tid] = b1;
      } else {
        reinterpret_cast<uint2*>(sm.bq[st])[tid] = b0;
      }
    };
    auto load_bs_g = [&](int g) -> uint2 {
      if (!has_hi_tile && tid >= 8) return make_uint2(0, 0);
      return __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * N) + tid);
    };

    if (a_r0 < BM) {
      *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kHmmaAStride + a_c) =
          A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
    }
    if constexpr (kASteps == 2) {
      *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) =
          A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0, 0, 0, 0);
    }
    {
      uint2 b0, b1;
      load_bq_stage(0, b0, b1);
      store_bq_stage(0, b0, b1);
    }
    if (tid < 16) {
      reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs_g(0);
      reinterpret_cast<uint2*>(sm.bs[0] + 128)[tid] = load_bs_g(1);
    }
    __syncthreads();

    for (int k32 = 0; k32 < num_k32; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      const int nxt_k32 = k32 + 1;
      uint4 pa0 = make_uint4(0, 0, 0, 0), pa1 = make_uint4(0, 0, 0, 0);
      uint2 pb0 = make_uint2(0, 0), pb1 = make_uint2(0, 0);
      uint2 ps0 = make_uint2(0, 0), ps1 = make_uint2(0, 0);
      if (nxt_k32 < num_k32) {
        const int k_n = nxt_k32 * 32;
        if (a_r0 < BM) {
          pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_n)) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (kASteps == 2) {
          pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_n)) : make_uint4(0, 0, 0, 0);
        }
        load_bq_stage(nxt_k32, pb0, pb1);
        if (tid < 16) {
          ps0 = load_bs_g(nxt_k32 * 2);
          ps1 = load_bs_g(nxt_k32 * 2 + 1);
        }
      }

      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
      }

      if (wn == 0 || has_hi_tile) {
#pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
          __half2 sc[4];
          load_e4m3_scales8_p7(sm.bs[st] + gi * 128 + wn * 64 + qword_lane * 8, sc);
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
            dequant_fp4x8_linear(packed, val);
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

      if (nxt_k32 < num_k32) {
        if (a_r0 < BM) {
          *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kHmmaAStride + a_c) = pa0;
        }
        if constexpr (kASteps == 2) {
          *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) = pa1;
        }
        store_bq_stage(nxt_st, pb0, pb1);
        if (tid < 16) {
          reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
          reinterpret_cast<uint2*>(sm.bs[nxt_st] + 128)[tid] = ps1;
        }
        __syncthreads();
      }
    }
  } else {
    const uint4* Bq_e = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint2*>(B_q) +
        static_cast<int64_t>(exp) * num_k32 * num_nt * 256 +
        nt0 * 256);
    const int64_t bq_g_stride_u4 = static_cast<int64_t>(num_nt) * 128;

    auto load_bq_stage = [&](int g, uint4& b0, uint4& b1) {
      if constexpr (THREADS == 128) {
        b0 = __ldg(Bq_e + static_cast<int64_t>(g) * bq_g_stride_u4 + tid);
        b1 = has_hi_tile ? __ldg(Bq_e + static_cast<int64_t>(g) * bq_g_stride_u4 + 128 + tid)
                         : make_uint4(0, 0, 0, 0);
      } else {
        const bool ok = has_hi_tile || (tid < 128);
        b0 = ok ? __ldg(Bq_e + static_cast<int64_t>(g) * bq_g_stride_u4 + tid)
                : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_bq_stage = [&](int st, uint4 b0, uint4 b1) {
      if constexpr (THREADS == 128) {
        reinterpret_cast<uint4*>(sm.bq[st])[tid] = b0;
        reinterpret_cast<uint4*>(sm.bq[st])[128 + tid] = b1;
      } else {
        reinterpret_cast<uint4*>(sm.bq[st])[tid] = b0;
      }
    };
    auto load_bs_g = [&](int g) -> uint2 {
      if (!has_hi_tile && tid >= 8) return make_uint2(0, 0);
      return __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(g) * N) + tid);
    };

    if (a_r0 < BM) {
      *reinterpret_cast<uint4*>(sm.a[0] + a_r0 * kHmmaAStride + a_c) =
          A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
    }
    if constexpr (kASteps == 2) {
      *reinterpret_cast<uint4*>(sm.a[0] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) =
          A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0, 0, 0, 0);
    }
    {
      uint4 b0, b1;
      load_bq_stage(0, b0, b1);
      store_bq_stage(0, b0, b1);
    }
    if (tid < 16) {
      reinterpret_cast<uint2*>(sm.bs[0])[tid] = load_bs_g(0);
    }
    __syncthreads();

    for (int k32 = 0; k32 < num_k32; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      const int nxt_k32 = k32 + 1;
      uint4 pa0 = make_uint4(0, 0, 0, 0), pa1 = make_uint4(0, 0, 0, 0);
      uint4 pb0 = make_uint4(0, 0, 0, 0), pb1 = make_uint4(0, 0, 0, 0);
      uint2 ps0 = make_uint2(0, 0);
      if (nxt_k32 < num_k32) {
        const int k_n = nxt_k32 * 32;
        if (a_r0 < BM) {
          pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_n)) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (kASteps == 2) {
          pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_n)) : make_uint4(0, 0, 0, 0);
        }
        load_bq_stage(nxt_k32, pb0, pb1);
        if (tid < 16) {
          ps0 = load_bs_g(nxt_k32);
        }
      }

      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
      }

      if (wn == 0 || has_hi_tile) {
        __half2 sc[4];
        load_ue8m0_scales8_p14(sm.bs[st] + wn * 64 + qword_lane * 8, sc);
        const uint2* bq_t = reinterpret_cast<const uint2*>(sm.bq[st]) + wn * 256;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
          }
          const uint2 packed = bq_t[(kk + kB) * 8 + qword_lane];
          __half2 val[4];
          dequant_fp8x8_linear(packed, val);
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

      if (nxt_k32 < num_k32) {
        if (a_r0 < BM) {
          *reinterpret_cast<uint4*>(sm.a[nxt_st] + a_r0 * kHmmaAStride + a_c) = pa0;
        }
        if constexpr (kASteps == 2) {
          *reinterpret_cast<uint4*>(sm.a[nxt_st] + (a_r0 + kARowsPerStep) * kHmmaAStride + a_c) = pa1;
        }
        store_bq_stage(nxt_st, pb0, pb1);
        if (tid < 16) {
          reinterpret_cast<uint2*>(sm.bs[nxt_st])[tid] = ps0;
        }
        __syncthreads();
      }
    }
  }

  if (wn == 1 && !has_hi_tile) return;
  const float gs = IS_NVFP4 ? B_gs[exp] : (1.0f / 64.0f);

#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int r0 = sm.routes[warp_m + mb * 8 + lr0];
    const int r1 = sm.routes[warp_m + mb * 8 + lr1];
    if constexpr (OUT_MODE == 0) {
      __half* inter = reinterpret_cast<__half*>(C_out);
      const int I_out = N >> 1;
      const int out_c = (nt0 + wn) * 32 + base_col;
      if (r0 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r0) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][0] * gs, acc[mb][1][0] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][1] * gs, acc[mb][1][1] * gs, gate_cap, up_cap)));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][4] * gs, acc[mb][1][4] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][5] * gs, acc[mb][1][5] * gs, gate_cap, up_cap)));
      }
      if (r1 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r1) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][2] * gs, acc[mb][1][2] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][3] * gs, acc[mb][1][3] * gs, gate_cap, up_cap)));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][6] * gs, acc[mb][1][6] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][7] * gs, acc[mb][1][7] * gs, gate_cap, up_cap)));
      }
    } else if constexpr (OUT_MODE == 1) {
      float* out_f = reinterpret_cast<float*>(C_out);
      const int col_n = n_col_base + wn * 64;
      if (r0 >= 0) {
        const float w0 = gs * topk_weights[r0];
        float* dst = out_f + static_cast<int64_t>(r0 / top_k) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          atomicAdd(dst + c,     acc[mb][nt][0] * w0);
          atomicAdd(dst + c + 1, acc[mb][nt][1] * w0);
          atomicAdd(dst + c + 4, acc[mb][nt][4] * w0);
          atomicAdd(dst + c + 5, acc[mb][nt][5] * w0);
        }
      }
      if (r1 >= 0) {
        const float w1 = gs * topk_weights[r1];
        float* dst = out_f + static_cast<int64_t>(r1 / top_k) * N + col_n;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = nt * 32 + base_col;
          atomicAdd(dst + c,     acc[mb][nt][2] * w1);
          atomicAdd(dst + c + 1, acc[mb][nt][3] * w1);
          atomicAdd(dst + c + 4, acc[mb][nt][6] * w1);
          atomicAdd(dst + c + 5, acc[mb][nt][7] * w1);
        }
      }
    } else {
      // OUT_MODE == 2: Coalesced direct FP16 write to w2_routes[route, H] (ZERO global atomics!)
      __half* out_h = reinterpret_cast<__half*>(C_out);
      const int col_n = n_col_base + wn * 64;
      if (r0 >= 0) {
        const float w0 = gs * topk_weights[r0];
        __half* dst = out_h + static_cast<int64_t>(r0) * N + col_n;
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
        const float w1 = gs * topk_weights[r1];
        __half* dst = out_h + static_cast<int64_t>(r1) * N + col_n;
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
// 5b. Dedicated BN=64 Grouped HMMA MoE (ZERO has_hi_tile waste on 576!)
//     - BM=8,  64 thr (2 K-warps x 1 M-warp): ideal for M=41..192 (C16 DSPARK!)
//     - BM=64, 64 thr (2 M-warps x kMB=4):   ideal for M>512 (8K Prefill! 6 CTAs/SM!)
// ============================================================================
template <int BM, bool IS_NVFP4>
struct alignas(128) HmmaSmemBN64 {
  union {
    struct {
      alignas(16) __half a[2][BM * kHmmaAStride];
      alignas(16) uint32_t bq[2][IS_NVFP4 ? 256 : 512];  // 1 N-tile (64 cols) x 32 K-rows!
      alignas(16) uint8_t bs[2][IS_NVFP4 ? 128 : 64];
    } st;
    float red_k[2][BM][64];
  } u;
  int routes[BM];
};

template <int BM, bool IS_NVFP4, int OUT_MODE>
__global__ void __launch_bounds__(64, BM <= 16 ? 8 : 6)
hmma_grouped_moe_bn64_kernel(
    const __half* __restrict__ A,
    const void* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    void* __restrict__ C_out,
    int N,
    int K,
    int top_k,
    float gate_cap,
    float up_cap) {
  constexpr bool IS_W13 = (OUT_MODE == 0);
  constexpr bool SPLIT_K2 = (BM <= 16);
  constexpr int kMB = SPLIT_K2 ? (BM / 8) : (BM / 16);  // 1 for BM=8, 2 for BM=16 (2 K-warps!)

  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int nt = blockIdx.x;
  const int n_col_base = nt * 64;
  const int num_nt = N >> 6;

  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;    // 0..1
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int qword_lane = (hi16 ? 4 : 0) + qp;
  const int warp_m = SPLIT_K2 ? 0 : (warp * kMB * 8);

  __shared__ HmmaSmemBN64<BM, IS_NVFP4> sm;
  if (tid < BM) {
    sm.routes[tid] = sorted_routes[tile_idx * BM + tid];
  }
  __syncthreads();

  // Cooperative A loading: 64 threads = 16 rows/step (4 threads/row x uint4 = 32 cols)
  constexpr int kASteps = (BM + 15) / 16;  // 1 for BM=8, 4 for BM=64
  const int a_r0 = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const __half* A_ptrs[kASteps];
#pragma unroll
  for (int s = 0; s < kASteps; ++s) {
    const int rr = a_r0 + s * 16;
    A_ptrs[s] = nullptr;
    if (rr < BM) {
      const int rt = sm.routes[rr];
      if (rt >= 0) {
        const int ar = IS_W13 ? (rt / top_k) : rt;
        A_ptrs[s] = A + static_cast<int64_t>(ar) * K + a_c;
      }
    }
  }

  float acc[kMB][2][8];
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][j][i] = 0.0f;

  const int num_k32 = K >> 5;
  const uint8_t* Bs_e = B_s + static_cast<int64_t>(exp) * (IS_NVFP4 ? (K >> 4) : num_k32) * N + n_col_base;

  if constexpr (IS_NVFP4) {
    const int num_g = K >> 4;
    const uint32_t* Bq_e = reinterpret_cast<const uint32_t*>(B_q) +
                           static_cast<int64_t>(exp) * num_g * num_nt * 128 + nt * 128;
    const int64_t bq_g_stride = static_cast<int64_t>(num_nt) * 128;

    // 64 threads load 128 uint32 = 64 uint2 per g -> 1 uint2 per thread for g0, 1 uint2 for g1!
    auto load_stage = [&](int k32_idx, uint4 pa[kASteps], uint2& pb0, uint2& pb1, uint2& ps0, uint2& ps1) {
      const int k_off = k32_idx * 32;
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        pa[s] = A_ptrs[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptrs[s] + k_off)) : make_uint4(0, 0, 0, 0);
      }
      pb0 = __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(k32_idx * 2) * bq_g_stride) + tid);
      pb1 = __ldg(reinterpret_cast<const uint2*>(Bq_e + static_cast<int64_t>(k32_idx * 2 + 1) * bq_g_stride) + tid);
      if (tid < 8) {
        ps0 = __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(k32_idx * 2) * N) + tid);
        ps1 = __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(k32_idx * 2 + 1) * N) + tid);
      }
    };
    auto store_stage = [&](int st, const uint4 pa[kASteps], uint2 pb0, uint2 pb1, uint2 ps0, uint2 ps1) {
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        const int rr = a_r0 + s * 16;
        if (rr < BM) *reinterpret_cast<uint4*>(sm.u.st.a[st] + rr * kHmmaAStride + a_c) = pa[s];
      }
      reinterpret_cast<uint2*>(sm.u.st.bq[st])[tid] = pb0;
      reinterpret_cast<uint2*>(sm.u.st.bq[st])[64 + tid] = pb1;
      if (tid < 8) {
        reinterpret_cast<uint2*>(sm.u.st.bs[st])[tid] = ps0;
        reinterpret_cast<uint2*>(sm.u.st.bs[st] + 64)[tid] = ps1;
      }
    };

    uint4 pa[kASteps]; uint2 pb0, pb1, ps0, ps1;
    load_stage(0, pa, pb0, pb1, ps0, ps1);
    store_stage(0, pa, pb0, pb1, ps0, ps1);
    __syncthreads();

    for (int k32 = 0; k32 < num_k32; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      if (k32 + 1 < num_k32) load_stage(k32 + 1, pa, pb0, pb1, ps0, ps1);

      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.u.st.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
      }

      const int g_begin = SPLIT_K2 ? warp : 0;
      const int g_end   = SPLIT_K2 ? (warp + 1) : 2;
      for (int g_sub = g_begin; g_sub < g_end; ++g_sub) {
        __half2 sc[4];
        load_e4m3_scales8_p7(sm.u.st.bs[st] + g_sub * 64 + qword_lane * 8, sc);
        const uint32_t* bq_g = sm.u.st.bq[st] + g_sub * 128;
        const int k_base = g_sub * 16;
#pragma unroll
        for (int kk = 0; kk < 16; kk += 4) {
          uint2 av[kMB];
#pragma unroll
          for (int mb = 0; mb < kMB; ++mb) {
            av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + k_base + kk);
          }
          const uint32_t packed = bq_g[(kk + kB) * 8 + qword_lane];
          __half2 val[4];
          dequant_fp4x8_linear(packed, val);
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
      if (k32 + 1 < num_k32) {
        store_stage(nxt_st, pa, pb0, pb1, ps0, ps1);
        __syncthreads();
      }
    }
  } else {
    // MXFP8: 1 N-tile x 32 K-rows = 256 uint2 = 128 uint4 -> 2 uint4 per thread!
    const uint4* Bq_e = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint2*>(B_q) +
        static_cast<int64_t>(exp) * num_k32 * num_nt * 256 + nt * 256);
    const int64_t bq_g_stride_u4 = static_cast<int64_t>(num_nt) * 128;

    auto load_stage = [&](int k32_idx, uint4 pa[kASteps], uint4& pb0, uint4& pb1, uint2& ps0) {
      const int k_off = k32_idx * 32;
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        pa[s] = A_ptrs[s] ? __ldg(reinterpret_cast<const uint4*>(A_ptrs[s] + k_off)) : make_uint4(0, 0, 0, 0);
      }
      pb0 = __ldg(Bq_e + static_cast<int64_t>(k32_idx) * bq_g_stride_u4 + tid);
      pb1 = __ldg(Bq_e + static_cast<int64_t>(k32_idx) * bq_g_stride_u4 + 64 + tid);
      if (tid < 8) ps0 = __ldg(reinterpret_cast<const uint2*>(Bs_e + static_cast<int64_t>(k32_idx) * N) + tid);
    };
    auto store_stage = [&](int st, const uint4 pa[kASteps], uint4 pb0, uint4 pb1, uint2 ps0) {
#pragma unroll
      for (int s = 0; s < kASteps; ++s) {
        const int rr = a_r0 + s * 16;
        if (rr < BM) *reinterpret_cast<uint4*>(sm.u.st.a[st] + rr * kHmmaAStride + a_c) = pa[s];
      }
      reinterpret_cast<uint4*>(sm.u.st.bq[st])[tid] = pb0;
      reinterpret_cast<uint4*>(sm.u.st.bq[st])[64 + tid] = pb1;
      if (tid < 8) reinterpret_cast<uint2*>(sm.u.st.bs[st])[tid] = ps0;
    };

    uint4 pa[kASteps]; uint4 pb0, pb1; uint2 ps0;
    load_stage(0, pa, pb0, pb1, ps0);
    store_stage(0, pa, pb0, pb1, ps0);
    __syncthreads();

    for (int k32 = 0; k32 < num_k32; ++k32) {
      const int st = k32 & 1;
      const int nxt_st = st ^ 1;
      if (k32 + 1 < num_k32) load_stage(k32 + 1, pa, pb0, pb1, ps0);

      __half2 sc[4];
      load_ue8m0_scales8_p14(sm.u.st.bs[st] + qword_lane * 8, sc);
      const uint2* bq_g = reinterpret_cast<const uint2*>(sm.u.st.bq[st]);
      const __half* sa[kMB];
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        sa[mb] = sm.u.st.a[st] + (warp_m + mb * 8 + rA) * kHmmaAStride;
      }
      const int kk_begin = SPLIT_K2 ? (warp * 16) : 0;
      const int kk_end   = SPLIT_K2 ? (warp * 16 + 16) : 32;
      for (int kk = kk_begin; kk < kk_end; kk += 4) {
        uint2 av[kMB];
#pragma unroll
        for (int mb = 0; mb < kMB; ++mb) {
          av[mb] = *reinterpret_cast<const uint2*>(sa[mb] + kk);
        }
        const uint2 packed = bq_g[(kk + kB) * 8 + qword_lane];
        __half2 val[4];
        dequant_fp8x8_linear(packed, val);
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
      if (k32 + 1 < num_k32) {
        store_stage(nxt_st, pa, pb0, pb1, ps0);
        __syncthreads();
      }
    }
  }

  const float gs = IS_NVFP4 ? B_gs[exp] : (1.0f / 64.0f);

  if constexpr (SPLIT_K2) {
    // Sync before reusing unioned SMEM for K-split reduction!
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      const int r0 = mb * 8 + lr0;
      const int r1 = mb * 8 + lr1;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = j * 32 + base_col;
        sm.u.red_k[warp][r0][c + 0] = acc[mb][j][0]; sm.u.red_k[warp][r0][c + 1] = acc[mb][j][1];
        sm.u.red_k[warp][r1][c + 0] = acc[mb][j][2]; sm.u.red_k[warp][r1][c + 1] = acc[mb][j][3];
        sm.u.red_k[warp][r0][c + 4] = acc[mb][j][4]; sm.u.red_k[warp][r0][c + 5] = acc[mb][j][5];
        sm.u.red_k[warp][r1][c + 4] = acc[mb][j][6]; sm.u.red_k[warp][r1][c + 5] = acc[mb][j][7];
      }
    }
    __syncthreads();
    if constexpr (OUT_MODE == 0) {
      const int I_out = N >> 1;
      for (int idx = tid; idx < BM * 32; idx += 64) {
        const int r_loc = idx >> 5;
        const int c = idx & 31;
        const int rt = sm.routes[r_loc];
        if (rt >= 0) {
          const float g_v = (sm.u.red_k[0][r_loc][c] + sm.u.red_k[1][r_loc][c]) * gs;
          const float u_v = (sm.u.red_k[0][r_loc][32 + c] + sm.u.red_k[1][r_loc][32 + c]) * gs;
          reinterpret_cast<__half*>(C_out)[static_cast<int64_t>(rt) * I_out + nt * 32 + c] =
              __float2half_rn(capped_swiglu(g_v, u_v, gate_cap, up_cap));
        }
      }
    } else if constexpr (OUT_MODE == 2) {
      const int c = tid;
      __half* out_h = reinterpret_cast<__half*>(C_out);
#pragma unroll
      for (int r_loc = 0; r_loc < BM; ++r_loc) {
        const int rt = sm.routes[r_loc];
        if (rt >= 0) {
          const float w = gs * topk_weights[rt];
          const float v = (sm.u.red_k[0][r_loc][c] + sm.u.red_k[1][r_loc][c]) * w;
          out_h[static_cast<int64_t>(rt) * N + n_col_base + c] = __float2half_rn(v);
        }
      }
    }
    return;
  }

  // Non-split-K epilogue (BM=64, 2 M-warps x kMB=4)
#pragma unroll
  for (int mb = 0; mb < kMB; ++mb) {
    const int r0 = sm.routes[warp_m + mb * 8 + lr0];
    const int r1 = sm.routes[warp_m + mb * 8 + lr1];
    if constexpr (OUT_MODE == 0) {
      __half* inter = reinterpret_cast<__half*>(C_out);
      const int I_out = N >> 1;
      const int out_c = nt * 32 + base_col;
      if (r0 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r0) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][0] * gs, acc[mb][1][0] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][1] * gs, acc[mb][1][1] * gs, gate_cap, up_cap)));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][4] * gs, acc[mb][1][4] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][5] * gs, acc[mb][1][5] * gs, gate_cap, up_cap)));
      }
      if (r1 >= 0) {
        __half* dst = inter + static_cast<int64_t>(r1) * I_out + out_c;
        *reinterpret_cast<__half2*>(dst) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][2] * gs, acc[mb][1][2] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][3] * gs, acc[mb][1][3] * gs, gate_cap, up_cap)));
        *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(
            __float2half_rn(capped_swiglu(acc[mb][0][6] * gs, acc[mb][1][6] * gs, gate_cap, up_cap)),
            __float2half_rn(capped_swiglu(acc[mb][0][7] * gs, acc[mb][1][7] * gs, gate_cap, up_cap)));
      }
    } else if constexpr (OUT_MODE == 2) {
      __half* out_h = reinterpret_cast<__half*>(C_out);
      if (r0 >= 0) {
        const float w0 = gs * topk_weights[r0];
        __half* dst = out_h + static_cast<int64_t>(r0) * N + n_col_base;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = j * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][j][0] * w0), __float2half_rn(acc[mb][j][1] * w0));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][j][4] * w0), __float2half_rn(acc[mb][j][5] * w0));
        }
      }
      if (r1 >= 0) {
        const float w1 = gs * topk_weights[r1];
        __half* dst = out_h + static_cast<int64_t>(r1) * N + n_col_base;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = j * 32 + base_col;
          *reinterpret_cast<__half2*>(dst + c) = __halves2half2(
              __float2half_rn(acc[mb][j][2] * w1), __float2half_rn(acc[mb][j][3] * w1));
          *reinterpret_cast<__half2*>(dst + c + 4) = __halves2half2(
              __float2half_rn(acc[mb][j][6] * w1), __float2half_rn(acc[mb][j][7] * w1));
        }
      }
    }
  }
}

// Vectorized 8-route FP16->FP32->FP16 reduction (H=2304 -> 288 uint4s/token!)
__global__ void __launch_bounds__(288) moe_reduce_topk8_vec8_kernel(
    const uint4* __restrict__ route_out,  // [M * 8, H/8]
    uint4* __restrict__ dst,              // [M, H/8]
    int H_vec8) {
  const int tok = blockIdx.x;
  const int v = threadIdx.x;
  if (v >= H_vec8) return;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4* base = route_out + static_cast<int64_t>(tok * 8) * H_vec8 + v;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 ld = __ldg(base + static_cast<int64_t>(k) * H_vec8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&ld);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = __half22float2(h2[p]);
      sum[2 * p] += f.x;
      sum[2 * p + 1] += f.y;
    }
  }
  uint4 out_v;
  __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    oh[p] = __halves2half2(__float2half_rn(sum[2 * p]), __float2half_rn(sum[2 * p + 1]));
  }
  dst[static_cast<int64_t>(tok) * H_vec8 + v] = out_v;
}

__global__ void cast_f32_to_f16_vec4_kernel(
    const float4* __restrict__ src,
    uint2* __restrict__ dst,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) return;
  const float4 v = src[idx];
  __half2 h0 = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
  __half2 h1 = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
  dst[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1));
}

// ============================================================================
// PyBind Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> repack_nvfp4(
    torch::Tensor raw_w,
    torch::Tensor raw_s,
    bool is_w13) {
  const at::cuda::OptionalCUDAGuard guard(device_of(raw_w));
  TORCH_CHECK(raw_w.is_cuda() && raw_w.is_contiguous());
  TORCH_CHECK(raw_s.is_cuda() && raw_s.is_contiguous());
  const int E = raw_w.size(0);
  const int N = raw_w.size(1);
  const int K = raw_w.size(2) * 2;
  TORCH_CHECK(N % 64 == 0 && K % 16 == 0);
  const int num_g = K / 16;
  const int num_nt = N / 64;
  auto out_q = torch::empty({E, num_g, num_nt, 16, 8},
                            torch::TensorOptions().dtype(torch::kInt32).device(raw_w.device()));
  auto out_s = torch::empty({E, num_g, N},
                            torch::TensorOptions().dtype(torch::kUInt8).device(raw_w.device()));
  const int64_t total = static_cast<int64_t>(E) * num_g * num_nt * 16 * 8;
  const int blocks = static_cast<int>((total + 255) / 256);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (is_w13) {
    repack_nvfp4_kernel<true><<<blocks, 256, 0, stream>>>(
        raw_w.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(raw_s.data_ptr()),
        reinterpret_cast<uint32_t*>(out_q.data_ptr<int32_t>()), out_s.data_ptr<uint8_t>(), E, N, K);
  } else {
    repack_nvfp4_kernel<false><<<blocks, 256, 0, stream>>>(
        raw_w.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(raw_s.data_ptr()),
        reinterpret_cast<uint32_t*>(out_q.data_ptr<int32_t>()), out_s.data_ptr<uint8_t>(), E, N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_q, out_s};
}

std::tuple<torch::Tensor, torch::Tensor> repack_mxfp8(
    torch::Tensor raw_w,
    torch::Tensor raw_s,
    bool is_w13) {
  const at::cuda::OptionalCUDAGuard guard(device_of(raw_w));
  TORCH_CHECK(raw_w.is_cuda() && raw_w.is_contiguous());
  TORCH_CHECK(raw_s.is_cuda() && raw_s.is_contiguous());
  const int E = raw_w.size(0);
  const int N = raw_w.size(1);
  const int K = raw_w.size(2);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0);
  const int num_g = K / 32;
  const int num_nt = N / 64;
  auto out_q = torch::empty({E, num_g, num_nt, 32, 16},
                            torch::TensorOptions().dtype(torch::kInt32).device(raw_w.device()));
  auto out_s = torch::empty({E, num_g, N},
                            torch::TensorOptions().dtype(torch::kUInt8).device(raw_w.device()));
  const int64_t total = static_cast<int64_t>(E) * num_g * num_nt * 32 * 8;
  const int blocks = static_cast<int>((total + 255) / 256);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (is_w13) {
    repack_mxfp8_kernel<true><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(raw_w.data_ptr()), raw_s.data_ptr<uint8_t>(),
        reinterpret_cast<uint2*>(out_q.data_ptr<int32_t>()), out_s.data_ptr<uint8_t>(), E, N, K);
  } else {
    repack_mxfp8_kernel<false><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(raw_w.data_ptr()), raw_s.data_ptr<uint8_t>(),
        reinterpret_cast<uint2*>(out_q.data_ptr<int32_t>()), out_s.data_ptr<uint8_t>(), E, N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_q, out_s};
}

// force_mode:
//  -1 = auto
//   0 = direct unsorted decode (w13 + w2_reduce)
//   1 = paired-2 w13 + decode_w2_reduce
//   3 = HMMA BM=16 atomic
//   4 = HMMA BM=32 atomic
//   5 = HMMA BM=64 coalesced non-atomic + topk8 reduce
//   6 = HMMA BM=128 (256 thr) coalesced non-atomic + topk8 reduce
void moe_forward_tp(
    torch::Tensor x,
    torch::Tensor w13_q,
    torch::Tensor w13_s,
    c10::optional<torch::Tensor> w13_gs,
    torch::Tensor w2_q,
    torch::Tensor w2_s,
    c10::optional<torch::Tensor> w2_gs,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter,
    torch::Tensor accum,
    torch::Tensor w2_routes,
    torch::Tensor sorted_routes,
    torch::Tensor tile_experts,
    torch::Tensor total_tiles,
    torch::Tensor out,
    bool is_nvfp4,
    double gate_cap,
    double up_cap,
    int64_t force_mode) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int M = x.size(0);
  if (M == 0) return;
  const int H = x.size(1);
  const int top_k = topk_ids.size(1);
  const int num_routes = M * top_k;
  const int E = w13_q.size(0);
  const int I = w13_s.size(2) / 2;
  const auto* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* inter_ptr = reinterpret_cast<const __half*>(inter.data_ptr<at::Half>());
  auto* inter_mut = reinterpret_cast<__half*>(inter.data_ptr<at::Half>());
  auto* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const float* gs13 = w13_gs.has_value() ? w13_gs->data_ptr<float>() : nullptr;
  const float* gs2 = w2_gs.has_value() ? w2_gs->data_ptr<float>() : nullptr;
  const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
  const float* wts_ptr = topk_weights.data_ptr<float>();
  auto stream = at::cuda::getCurrentCUDAStream();

  int mode = static_cast<int>(force_mode);
  if (mode < 0) {
    if (I >= 1024) {
      // TP1 (I_tp=1152): paired2_w13+paired2_w2 beats Mode 7 by 17-37% across M=3..28!
      if (M <= 2) mode = 0;
      else if (M <= 28 && is_nvfp4) mode = 1;
      else if (M <= 10) mode = 1;
      else if (M <= 80) mode = 7;
      else if (M <= 288) mode = 8;
      else if (M <= 768) mode = 4;
      else mode = 5;
    } else if (I >= 512) {
      // TP2 (I_tp=576): paired2_w13+paired2_w2 beats Mode 0 & Mode 7 across M=4..28!
      if (M <= 3) mode = 0;
      else if (M <= 28 && is_nvfp4) mode = 1;
      else if (M <= 10) mode = 1;
      else if (M <= 80) mode = 7;
      else if (M <= 288) mode = 8;
      else if (M <= 768) mode = 4;
      else mode = 5;
    } else {
      // TP4 (I_tp=288): paired2_w13+paired2_w2 wins up to M=28 for NVFP4!
      if (M <= 6) mode = 0;
      else if (M <= 28 && is_nvfp4) mode = 1;
      else if (M <= 10) mode = 1;
      else if (M <= 80) mode = 7;
      else if (M <= 192) mode = 8;
      else if (M <= 768) mode = 4;
      else mode = 5;
    }
  }

  if (mode == 0) {
    const dim3 g13(I / 32, num_routes);
    const dim3 g2(H / 32, M);
    if (is_nvfp4) {
      decode_w13_swiglu_kernel<true><<<g13, 192, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), gs13,
          ids_ptr, inter_mut, I, H, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      decode_w2_reduce_kernel<true><<<g2, 288, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
          ids_ptr, wts_ptr, out_ptr, H, I, top_k);
    } else {
      decode_w13_swiglu_kernel<false><<<g13, 192, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), nullptr,
          ids_ptr, inter_mut, I, H, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      decode_w2_reduce_kernel<false><<<g2, 288, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
          ids_ptr, wts_ptr, out_ptr, H, I, top_k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (mode == 1) {
    moe_sort_tp_kernel<2><<<1, 256, 0, stream>>>(
        ids_ptr, sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
        total_tiles.data_ptr<int32_t>(), num_routes, E);
    const int max_tiles = (num_routes + 1) / 2 + E;
    const dim3 g13(I / 32, max_tiles);
    const bool use_paired2_w2 = (top_k == 8 && (H % 256 == 0) && w2_routes.numel() >= static_cast<int64_t>(num_routes) * H);
    if (is_nvfp4) {
      paired2_w13_swiglu_kernel<true><<<g13, 192, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), gs13,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), inter_mut, I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      if (use_paired2_w2) {
        const dim3 g2(H / 128, max_tiles);
        paired2_w2_kernel<true><<<g2, 96, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), wts_ptr,
            reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()), H, I);
        moe_reduce_topk8_vec8_kernel<<<M, H / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(w2_routes.data_ptr<at::Half>()),
            reinterpret_cast<uint4*>(out_ptr), H / 8);
      } else {
        const dim3 g2(H / 32, M);
        decode_w2_reduce_kernel<true><<<g2, 288, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
            ids_ptr, wts_ptr, out_ptr, H, I, top_k);
      }
    } else {
      paired2_w13_swiglu_kernel<false><<<g13, 192, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), nullptr,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), inter_mut, I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      if (use_paired2_w2) {
        const dim3 g2(H / 256, max_tiles);
        paired2_w2_kernel<false><<<g2, 96, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), wts_ptr,
            reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>()), H, I);
        moe_reduce_topk8_vec8_kernel<<<M, H / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(w2_routes.data_ptr<at::Half>()),
            reinterpret_cast<uint4*>(out_ptr), H / 8);
      } else {
        const dim3 g2(H / 32, M);
        decode_w2_reduce_kernel<false><<<g2, 288, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
            ids_ptr, wts_ptr, out_ptr, H, I, top_k);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int n13_blks = (2 * I + 127) / 128;
  const int n2_blks = (H + 127) / 128;

  if (mode == 3 || mode == 4) {
    C10_CUDA_CHECK(cudaMemsetAsync(
        accum.data_ptr<float>(), 0, static_cast<size_t>(M) * H * sizeof(float), stream));
    auto launch_atomic = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      moe_sort_tp_kernel<BM><<<1, 256, 0, stream>>>(
          ids_ptr, sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), num_routes, E);
      const int max_tiles = (num_routes + BM - 1) / BM + E;
      const dim3 g13(n13_blks, max_tiles);
      const dim3 g2(n2_blks, max_tiles);
      if (is_nvfp4) {
        hmma_grouped_moe_kernel<BM, 128, true, 0><<<g13, 128, 0, stream>>>(
            x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), gs13,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
            static_cast<float>(gate_cap), static_cast<float>(up_cap));
        hmma_grouped_moe_kernel<BM, 128, true, 1><<<g2, 128, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), wts_ptr, accum.data_ptr<float>(), H, I, top_k,
            0.0f, 0.0f);
      } else {
        hmma_grouped_moe_kernel<BM, 128, false, 0><<<g13, 128, 0, stream>>>(
            x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), nullptr,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
            static_cast<float>(gate_cap), static_cast<float>(up_cap));
        hmma_grouped_moe_kernel<BM, 128, false, 1><<<g2, 128, 0, stream>>>(
            inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
            sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
            total_tiles.data_ptr<int32_t>(), wts_ptr, accum.data_ptr<float>(), H, I, top_k,
            0.0f, 0.0f);
      }
    };
    if (mode == 3) launch_atomic(std::integral_constant<int, 16>{});
    else launch_atomic(std::integral_constant<int, 32>{});

    const int64_t n4 = static_cast<int64_t>(M) * H / 4;
    cast_f32_to_f16_vec4_kernel<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(accum.data_ptr<float>()),
        reinterpret_cast<uint2*>(out_ptr), n4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Modes 5 (BM=64, 128 thr) and 6 (BM=128, 256 thr): Coalesced non-atomic W2 + topk8 reduce!
  auto* w2r_ptr = reinterpret_cast<__half*>(w2_routes.data_ptr<at::Half>());
  auto launch_coalesced = [&](auto bm_tag, auto thr_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    constexpr int THR = decltype(thr_tag)::value;
    moe_sort_tp_kernel<BM><<<1, 256, 0, stream>>>(
        ids_ptr, sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
        total_tiles.data_ptr<int32_t>(), num_routes, E);
    const int max_tiles = (num_routes + BM - 1) / BM + E;
    const dim3 g13(n13_blks, max_tiles);
    const dim3 g2(n2_blks, max_tiles);
    if (is_nvfp4) {
      hmma_grouped_moe_kernel<BM, THR, true, 0><<<g13, THR, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), gs13,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      hmma_grouped_moe_kernel<BM, THR, true, 2><<<g2, THR, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), wts_ptr, w2r_ptr, H, I, top_k,
          0.0f, 0.0f);
    } else {
      hmma_grouped_moe_kernel<BM, THR, false, 0><<<g13, THR, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), nullptr,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      hmma_grouped_moe_kernel<BM, THR, false, 2><<<g2, THR, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), wts_ptr, w2r_ptr, H, I, top_k,
          0.0f, 0.0f);
    }
  };
  auto launch_bn64 = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    moe_sort_tp_kernel<BM><<<1, 256, 0, stream>>>(
        ids_ptr, sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
        total_tiles.data_ptr<int32_t>(), num_routes, E);
    const int max_tiles = (num_routes + BM - 1) / BM + E;
    const dim3 g13((2 * I) >> 6, max_tiles);
    const dim3 g2(H >> 6, max_tiles);
    if (is_nvfp4) {
      hmma_grouped_moe_bn64_kernel<BM, true, 0><<<g13, 64, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), gs13,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      hmma_grouped_moe_bn64_kernel<BM, true, 2><<<g2, 64, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), gs2,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), wts_ptr, w2r_ptr, H, I, top_k,
          0.0f, 0.0f);
    } else {
      hmma_grouped_moe_bn64_kernel<BM, false, 0><<<g13, 64, 0, stream>>>(
          x_ptr, w13_q.data_ptr(), w13_s.data_ptr<uint8_t>(), nullptr,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), nullptr, inter_mut, 2 * I, H, top_k,
          static_cast<float>(gate_cap), static_cast<float>(up_cap));
      hmma_grouped_moe_bn64_kernel<BM, false, 2><<<g2, 64, 0, stream>>>(
          inter_ptr, w2_q.data_ptr(), w2_s.data_ptr<uint8_t>(), nullptr,
          sorted_routes.data_ptr<int32_t>(), tile_experts.data_ptr<int32_t>(),
          total_tiles.data_ptr<int32_t>(), wts_ptr, w2r_ptr, H, I, top_k,
          0.0f, 0.0f);
    }
  };
  if (mode == 5) {
    launch_coalesced(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{});
  } else if (mode == 7) {
    launch_bn64(std::integral_constant<int, 8>{});
  } else if (mode == 8) {
    launch_bn64(std::integral_constant<int, 16>{});
  } else {
    launch_coalesced(std::integral_constant<int, 128>{}, std::integral_constant<int, 256>{});
  }
  const int H_vec8 = H / 8;  // 288
  moe_reduce_topk8_vec8_kernel<<<M, H_vec8, 0, stream>>>(
      reinterpret_cast<const uint4*>(w2r_ptr),
      reinterpret_cast<uint4*>(out_ptr), H_vec8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef SM70_HMMA_RR

}  // namespace sm70_inkling2_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_nvfp4", &sm70_inkling2_moe::repack_nvfp4);
  m.def("repack_mxfp8", &sm70_inkling2_moe::repack_mxfp8);
  m.def("moe_forward_tp", &sm70_inkling2_moe::moe_forward_tp);
}
