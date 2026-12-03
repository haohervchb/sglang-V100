// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) CUDA C++ & PTX hmma.884 Kernels for ThinkingMachines Inkling-2:
//   1. Fused Top-8 LogSigmoid Renorm Router (inkling2_topk8_logsigmoid)
//   2. Grouped 4-Token Coalesced Warp-Streaming NVFP4 & MXFP8 Decode/Verify MoE (M <= 32)
//   3. Volta hmma.884.row.col Grouped NVFP4 & MXFP8 Prefill MoE (M > 32)
//   4. 4-Tap Causal ShortConvolution (Static & Dynamic, Decode/Extend/TargetVerify)
//   5. Volta hmma.884 Flash-Attention + Relative Bias + Fused GateSink (Prefill)
//   6. Native Split-KV Relative-Bias Attention + Fused GateSink (Decode & TargetVerify)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sm70_inkling2 {

#define SM70_HMMA_RC(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__constant__ float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__constant__ float kE4m3Lut[256] = {
    0.0000000000e+00f, 1.9531250000e-03f, 3.9062500000e-03f, 5.8593750000e-03f, 7.8125000000e-03f, 9.7656250000e-03f, 1.1718750000e-02f, 1.3671875000e-02f,
    1.5625000000e-02f, 1.7578125000e-02f, 1.9531250000e-02f, 2.1484375000e-02f, 2.3437500000e-02f, 2.5390625000e-02f, 2.7343750000e-02f, 2.9296875000e-02f,
    3.1250000000e-02f, 3.5156250000e-02f, 3.9062500000e-02f, 4.2968750000e-02f, 4.6875000000e-02f, 5.0781250000e-02f, 5.4687500000e-02f, 5.8593750000e-02f,
    6.2500000000e-02f, 7.0312500000e-02f, 7.8125000000e-02f, 8.5937500000e-02f, 9.3750000000e-02f, 1.0156250000e-01f, 1.0937500000e-01f, 1.1718750000e-01f,
    1.2500000000e-01f, 1.4062500000e-01f, 1.5625000000e-01f, 1.7187500000e-01f, 1.8750000000e-01f, 2.0312500000e-01f, 2.1875000000e-01f, 2.3437500000e-01f,
    2.5000000000e-01f, 2.8125000000e-01f, 3.1250000000e-01f, 3.4375000000e-01f, 3.7500000000e-01f, 4.0625000000e-01f, 4.3750000000e-01f, 4.6875000000e-01f,
    5.0000000000e-01f, 5.6250000000e-01f, 6.2500000000e-01f, 6.8750000000e-01f, 7.5000000000e-01f, 8.1250000000e-01f, 8.7500000000e-01f, 9.3750000000e-01f,
    1.0000000000e+00f, 1.1250000000e+00f, 1.2500000000e+00f, 1.3750000000e+00f, 1.5000000000e+00f, 1.6250000000e+00f, 1.7500000000e+00f, 1.8750000000e+00f,
    2.0000000000e+00f, 2.2500000000e+00f, 2.5000000000e+00f, 2.7500000000e+00f, 3.0000000000e+00f, 3.2500000000e+00f, 3.5000000000e+00f, 3.7500000000e+00f,
    4.0000000000e+00f, 4.5000000000e+00f, 5.0000000000e+00f, 5.5000000000e+00f, 6.0000000000e+00f, 6.5000000000e+00f, 7.0000000000e+00f, 7.5000000000e+00f,
    8.0000000000e+00f, 9.0000000000e+00f, 1.0000000000e+01f, 1.1000000000e+01f, 1.2000000000e+01f, 1.3000000000e+01f, 1.4000000000e+01f, 1.5000000000e+01f,
    1.6000000000e+01f, 1.8000000000e+01f, 2.0000000000e+01f, 2.2000000000e+01f, 2.4000000000e+01f, 2.6000000000e+01f, 2.8000000000e+01f, 3.0000000000e+01f,
    3.2000000000e+01f, 3.6000000000e+01f, 4.0000000000e+01f, 4.4000000000e+01f, 4.8000000000e+01f, 5.2000000000e+01f, 5.6000000000e+01f, 6.0000000000e+01f,
    6.4000000000e+01f, 7.2000000000e+01f, 8.0000000000e+01f, 8.8000000000e+01f, 9.6000000000e+01f, 1.0400000000e+02f, 1.1200000000e+02f, 1.2000000000e+02f,
    1.2800000000e+02f, 1.4400000000e+02f, 1.6000000000e+02f, 1.7600000000e+02f, 1.9200000000e+02f, 2.0800000000e+02f, 2.2400000000e+02f, 2.4000000000e+02f,
    2.5600000000e+02f, 2.8800000000e+02f, 3.2000000000e+02f, 3.5200000000e+02f, 3.8400000000e+02f, 4.1600000000e+02f, 4.4800000000e+02f, 0.0000000000e+00f,
    -0.0000000000e+00f, -1.9531250000e-03f, -3.9062500000e-03f, -5.8593750000e-03f, -7.8125000000e-03f, -9.7656250000e-03f, -1.1718750000e-02f, -1.3671875000e-02f,
    -1.5625000000e-02f, -1.7578125000e-02f, -1.9531250000e-02f, -2.1484375000e-02f, -2.3437500000e-02f, -2.5390625000e-02f, -2.7343750000e-02f, -2.9296875000e-02f,
    -3.1250000000e-02f, -3.5156250000e-02f, -3.9062500000e-02f, -4.2968750000e-02f, -4.6875000000e-02f, -5.0781250000e-02f, -5.4687500000e-02f, -5.8593750000e-02f,
    -6.2500000000e-02f, -7.0312500000e-02f, -7.8125000000e-02f, -8.5937500000e-02f, -9.3750000000e-02f, -1.0156250000e-01f, -1.0937500000e-01f, -1.1718750000e-01f,
    -1.2500000000e-01f, -1.4062500000e-01f, -1.5625000000e-01f, -1.7187500000e-01f, -1.8750000000e-01f, -2.0312500000e-01f, -2.1875000000e-01f, -2.3437500000e-01f,
    -2.5000000000e-01f, -2.8125000000e-01f, -3.1250000000e-01f, -3.4375000000e-01f, -3.7500000000e-01f, -4.0625000000e-01f, -4.3750000000e-01f, -4.6875000000e-01f,
    -5.0000000000e-01f, -5.6250000000e-01f, -6.2500000000e-01f, -6.8750000000e-01f, -7.5000000000e-01f, -8.1250000000e-01f, -8.7500000000e-01f, -9.3750000000e-01f,
    -1.0000000000e+00f, -1.1250000000e+00f, -1.2500000000e+00f, -1.3750000000e+00f, -1.5000000000e+00f, -1.6250000000e+00f, -1.7500000000e+00f, -1.8750000000e+00f,
    -2.0000000000e+00f, -2.2500000000e+00f, -2.5000000000e+00f, -2.7500000000e+00f, -3.0000000000e+00f, -3.2500000000e+00f, -3.5000000000e+00f, -3.7500000000e+00f,
    -4.0000000000e+00f, -4.5000000000e+00f, -5.0000000000e+00f, -5.5000000000e+00f, -6.0000000000e+00f, -6.5000000000e+00f, -7.0000000000e+00f, -7.5000000000e+00f,
    -8.0000000000e+00f, -9.0000000000e+00f, -1.0000000000e+01f, -1.1000000000e+01f, -1.2000000000e+01f, -1.3000000000e+01f, -1.4000000000e+01f, -1.5000000000e+01f,
    -1.6000000000e+01f, -1.8000000000e+01f, -2.0000000000e+01f, -2.2000000000e+01f, -2.4000000000e+01f, -2.6000000000e+01f, -2.8000000000e+01f, -3.0000000000e+01f,
    -3.2000000000e+01f, -3.6000000000e+01f, -4.0000000000e+01f, -4.4000000000e+01f, -4.8000000000e+01f, -5.2000000000e+01f, -5.6000000000e+01f, -6.0000000000e+01f,
    -6.4000000000e+01f, -7.2000000000e+01f, -8.0000000000e+01f, -8.8000000000e+01f, -9.6000000000e+01f, -1.0400000000e+02f, -1.1200000000e+02f, -1.2000000000e+02f,
    -1.2800000000e+02f, -1.4400000000e+02f, -1.6000000000e+02f, -1.7600000000e+02f, -1.9200000000e+02f, -2.0800000000e+02f, -2.2400000000e+02f, -2.4000000000e+02f,
    -2.5600000000e+02f, -2.8800000000e+02f, -3.2000000000e+02f, -3.5200000000e+02f, -3.8400000000e+02f, -4.1600000000e+02f, -4.4800000000e+02f, 0.0000000000e+00f
};


__device__ __forceinline__ float decode_ue8m0(uint8_t s) {
  if (s == 0) return ldexpf(1.0f, -127);
  if (s == 255) return 0.0f;
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// Prescaled by 2^+12 for lossless IEEE FP16 representation of MXFP8 weights (scales in 113..118)
__device__ __forceinline__ float decode_ue8m0_prescaled12(uint8_t s) {
  int shifted = static_cast<int>(s) + 12;
  if (shifted <= 0) return ldexpf(1.0f, shifted - 127);
  if (shifted >= 255) return ldexpf(1.0f, 127);
  return __uint_as_float(static_cast<uint32_t>(shifted) << 23);
}

__device__ __forceinline__ float decode_fp8_e5m2(uint8_t b) {
  uint16_t h_bits = static_cast<uint16_t>(b) << 8;
  return __half2float(*reinterpret_cast<const __half*>(&h_bits));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float capped_swiglu(
    float gate, float up, float gamma, float gate_cap, float up_cap) {
  const float sig = fast_sigmoid(gate);
  if (gate_cap > 0.0f) {
    gate = gate_cap * tanhf(gate / gate_cap);
  }
  if (up_cap > 0.0f) {
    up = up_cap * tanhf(up / up_cap);
  }
  return gate * sig * up * gamma;
}

__device__ __forceinline__ void warp_argmax(float& val, int& idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float oval = __shfl_down_sync(0xffffffffu, val, offset);
    int oidx = __shfl_down_sync(0xffffffffu, idx, offset);
    if (oval > val || (oval == val && oidx < idx)) {
      val = oval;
      idx = oidx;
    }
  }
}

// ============================================================================
// 1. Fused Router Top-8 + LogSigmoid Renormalization (128 experts)
// ============================================================================
__global__ void __launch_bounds__(32) topk8_logsigmoid_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    float route_scale,
    int num_experts) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* row_logits = logits + static_cast<int64_t>(row) * num_experts;

  float v[4];
  int id[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int e = lane + i * 32;
    if (e < num_experts) {
      v[i] = row_logits[e] + (bias ? bias[e] : 0.0f);
      id[i] = e;
    } else {
      v[i] = -FLT_MAX;
      id[i] = 0x7fffffff;
    }
  }

  float sel_val = 0.0f;
  int sel_id = 0;
#pragma unroll
  for (int pick = 0; pick < 8; ++pick) {
    float best = v[0];
    int best_id = id[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (v[i] > best || (v[i] == best && id[i] < best_id)) {
        best = v[i];
        best_id = id[i];
      }
    }
    warp_argmax(best, best_id);
    best = __shfl_sync(0xffffffffu, best, 0);
    best_id = __shfl_sync(0xffffffffu, best_id, 0);
    if (lane == pick) {
      sel_val = best;
      sel_id = best_id;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (id[i] == best_id) {
        v[i] = -FLT_MAX;
      }
    }
  }

  float log_p = -FLT_MAX;
  if (lane < 8) {
    float ax = fabsf(sel_val);
    float mn = fminf(sel_val, 0.0f);
    log_p = mn - log1pf(expf(-ax));
  }
  float max_lp = log_p;
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xffffffffu, max_lp, offset));
  }
  max_lp = __shfl_sync(0xffffffffu, max_lp, 0);

  float exp_s = (lane < 8) ? expf(log_p - max_lp) : 0.0f;
  float sum_exp = exp_s;
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, offset);
  }
  sum_exp = __shfl_sync(0xffffffffu, sum_exp, 0);
  float lse = max_lp + logf(sum_exp);

  if (lane < 8) {
    topk_ids[row * 8 + lane] = sel_id;
    topk_weights[row * 8 + lane] = expf(log_p - lse) * route_scale;
  }
}

// ============================================================================
// 2. Expert Tile Sorter (TILE_M = 4 for Decode/Verify, 32 for HMMA Prefill)
// ============================================================================
template <int TILE_M>
__global__ void __launch_bounds__(256) moe_sort_local_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_routes,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ total_tiles_out,
    int total_routes,
    int start_expert,
    int num_local,
    int max_tiles) {
  __shared__ int counts[128];
  __shared__ int tile_offs[129];
  __shared__ int write_cursor[128];

  const int tid = threadIdx.x;
  if (tid < 128) {
    counts[tid] = 0;
  }
  __syncthreads();

  for (int i = tid; i < total_routes; i += 256) {
    int exp = topk_ids[i] - start_expert;
    if (static_cast<unsigned>(exp) < static_cast<unsigned>(num_local)) {
      atomicAdd(&counts[exp], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int t_off = 0;
    for (int e = 0; e < num_local; ++e) {
      tile_offs[e] = t_off;
      int tiles = (counts[e] + TILE_M - 1) / TILE_M;
      t_off += tiles;
    }
    tile_offs[num_local] = t_off;
    total_tiles_out[0] = t_off;
  }
  __syncthreads();

  const int total_tiles = tile_offs[num_local];
  if (tid < num_local) {
    write_cursor[tid] = tile_offs[tid] * TILE_M;
    const int t0 = tile_offs[tid];
    const int t1 = tile_offs[tid + 1];
    for (int t = t0; t < t1 && t < max_tiles; ++t) {
      tile_experts[t] = tid;
    }
  }
  const int total_padded = min(total_tiles, max_tiles) * TILE_M;
  for (int i = tid; i < total_padded; i += 256) {
    sorted_routes[i] = -1;
  }
  __syncthreads();

  for (int i = tid; i < total_routes; i += 256) {
    int exp = topk_ids[i] - start_expert;
    if (static_cast<unsigned>(exp) < static_cast<unsigned>(num_local)) {
      int dst = atomicAdd(&write_cursor[exp], 1);
      if (dst < max_tiles * TILE_M) {
        sorted_routes[dst] = i;
      }
    }
  }
}

// ============================================================================
// 2b. Grouped 4-Route Coalesced Warp-Streaming MoE (C1..C16 Decode & Verify M <= 32)
// ============================================================================
constexpr int kDecodeGroupM = 4;

template <bool IS_NVFP4>
__global__ void __launch_bounds__(256, 2) moe_grouped4_w13_swiglu_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    const float* __restrict__ topk_weights,
    __half* __restrict__ inter_out,
    int H,
    int I,
    int top_k,
    float gate_cap,
    float up_cap) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];

  extern __shared__ char smem_raw[];
  __half* sm_x = reinterpret_cast<__half*>(smem_raw);
  __shared__ int sm_routes[kDecodeGroupM];
  __shared__ int sm_cnt;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kDecodeGroupM) {
    sm_routes[tid] = sorted_routes[tile_idx * kDecodeGroupM + tid];
  }
  __syncthreads();
  if (tid == 0) {
    int c = 0;
    while (c < kDecodeGroupM && sm_routes[c] >= 0) ++c;
    sm_cnt = c;
  }
  __syncthreads();

  const int cnt = sm_cnt;
  if (cnt == 0) return;

  for (int m = 0; m < cnt; ++m) {
    const int tok = sm_routes[m] / top_k;
    const __half* x_row = x + static_cast<int64_t>(tok) * H;
    __half* dst_row = sm_x + m * H;
    for (int c = tid * 8; c < H; c += 256 * 8) {
      *reinterpret_cast<uint4*>(dst_row + c) =
          __ldg(reinterpret_cast<const uint4*>(x_row + c));
    }
  }
  __syncthreads();

  const int pair_idx = blockIdx.x * 8 + warp;
  if (pair_idx >= I) return;
  const int row_g = pair_idx * 2;
  const int row_u = row_g + 1;
  const int N_w13 = 2 * I;

  float acc_g[kDecodeGroupM] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[kDecodeGroupM] = {0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (IS_NVFP4) {
    const int half_H = H >> 1;
    const int scale_H = H >> 4;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(
        w13 + (static_cast<int64_t>(exp) * N_w13 + row_g) * half_H);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(
        w13 + (static_cast<int64_t>(exp) * N_w13 + row_u) * half_H);
    const uint16_t* sg_u16 = reinterpret_cast<const uint16_t*>(
        w13_scale + (static_cast<int64_t>(exp) * N_w13 + row_g) * scale_H);
    const uint16_t* su_u16 = reinterpret_cast<const uint16_t*>(
        w13_scale + (static_cast<int64_t>(exp) * N_w13 + row_u) * scale_H);
    const int num_u4 = half_H >> 4;

    for (int u = lane; u < num_u4; u += 32) {
      const uint4 wg = __ldg(wg_u4 + u);
      const uint4 wu = __ldg(wu_u4 + u);
      const uint16_t sg2 = __ldg(sg_u16 + u);
      const uint16_t su2 = __ldg(su_u16 + u);
      const float sg0 = kE4m3Lut[sg2 & 0xFFu];
      const float sg1 = kE4m3Lut[sg2 >> 8];
      const float su0 = kE4m3Lut[su2 & 0xFFu];
      const float su1 = kE4m3Lut[su2 >> 8];

      const uint32_t g_words[4] = {wg.x, wg.y, wg.z, wg.w};
      const uint32_t u_words[4] = {wu.x, wu.y, wu.z, wu.w};
      const int k_base = u * 32;

#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float sg = (w < 2) ? sg0 : sg1;
        const float su = (w < 2) ? su0 : su1;
        uint32_t gw = g_words[w];
        uint32_t uw = u_words[w];
        float wg_f[8], wu_f[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint8_t gb = (gw >> (b * 8)) & 0xFFu;
          const uint8_t ub = (uw >> (b * 8)) & 0xFFu;
          wg_f[b * 2 + 0] = kFp4Lut[gb & 0xFu] * sg;
          wg_f[b * 2 + 1] = kFp4Lut[gb >> 4] * sg;
          wu_f[b * 2 + 0] = kFp4Lut[ub & 0xFu] * su;
          wu_f[b * 2 + 1] = kFp4Lut[ub >> 4] * su;
        }
        for (int m = 0; m < cnt; ++m) {
          const uint4 xv_u4 = *reinterpret_cast<const uint4*>(sm_x + m * H + k_base + w * 8);
          const __half2* xv2 = reinterpret_cast<const __half2*>(&xv_u4);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 xf = __half22float2(xv2[b]);
            acc_g[m] = fmaf(xf.x, wg_f[b * 2 + 0], acc_g[m]);
            acc_g[m] = fmaf(xf.y, wg_f[b * 2 + 1], acc_g[m]);
            acc_u[m] = fmaf(xf.x, wu_f[b * 2 + 0], acc_u[m]);
            acc_u[m] = fmaf(xf.y, wu_f[b * 2 + 1], acc_u[m]);
          }
        }
      }
    }
  } else {
    const int scale_H = H >> 5;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(
        w13 + (static_cast<int64_t>(exp) * N_w13 + row_g) * H);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(
        w13 + (static_cast<int64_t>(exp) * N_w13 + row_u) * H);
    const uint8_t* sg_ptr = w13_scale + (static_cast<int64_t>(exp) * N_w13 + row_g) * scale_H;
    const uint8_t* su_ptr = w13_scale + (static_cast<int64_t>(exp) * N_w13 + row_u) * scale_H;
    const int num_u4 = H >> 4;

    for (int u = lane; u < num_u4; u += 32) {
      const uint4 wg = __ldg(wg_u4 + u);
      const uint4 wu = __ldg(wu_u4 + u);
      const float sg = decode_ue8m0(__ldg(sg_ptr + (u >> 1)));
      const float su = decode_ue8m0(__ldg(su_ptr + (u >> 1)));
      const uint8_t* gb = reinterpret_cast<const uint8_t*>(&wg);
      const uint8_t* ub = reinterpret_cast<const uint8_t*>(&wu);
      const int k_base = u * 16;

#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float wg_f[8], wu_f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          wg_f[i] = kE4m3Lut[gb[p * 8 + i]] * sg;
          wu_f[i] = kE4m3Lut[ub[p * 8 + i]] * su;
        }
        for (int m = 0; m < cnt; ++m) {
          const uint4 xv_u4 = *reinterpret_cast<const uint4*>(sm_x + m * H + k_base + p * 8);
          const __half2* xv2 = reinterpret_cast<const __half2*>(&xv_u4);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 xf = __half22float2(xv2[b]);
            acc_g[m] = fmaf(xf.x, wg_f[b * 2 + 0], acc_g[m]);
            acc_g[m] = fmaf(xf.y, wg_f[b * 2 + 1], acc_g[m]);
            acc_u[m] = fmaf(xf.x, wu_f[b * 2 + 0], acc_u[m]);
            acc_u[m] = fmaf(xf.y, wu_f[b * 2 + 1], acc_u[m]);
          }
        }
      }
    }
  }

  const float outer = IS_NVFP4 ? (w13_amax[exp] / w13_denom[0]) : 1.0f;
  for (int m = 0; m < cnt; ++m) {
    float g = acc_g[m];
    float u = acc_u[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      g += __shfl_down_sync(0xffffffffu, g, offset);
      u += __shfl_down_sync(0xffffffffu, u, offset);
    }
    if (lane == 0) {
      const int r = sm_routes[m];
      const float gamma = topk_weights[r];
      const float act = capped_swiglu(g * outer, u * outer, gamma, gate_cap, up_cap);
      inter_out[static_cast<int64_t>(r) * I + pair_idx] = __float2half_rn(act);
    }
  }
}

template <bool IS_NVFP4>
__global__ void __launch_bounds__(256, 2) moe_grouped4_w2_atomic_kernel(
    const __half* __restrict__ inter,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ tile_experts,
    const int32_t* __restrict__ total_tiles,
    float* __restrict__ out_accum,
    int H,
    int I,
    int top_k) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];

  extern __shared__ char smem_raw[];
  __half* sm_x = reinterpret_cast<__half*>(smem_raw);
  __shared__ int sm_routes[kDecodeGroupM];
  __shared__ int sm_cnt;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kDecodeGroupM) {
    sm_routes[tid] = sorted_routes[tile_idx * kDecodeGroupM + tid];
  }
  __syncthreads();
  if (tid == 0) {
    int c = 0;
    while (c < kDecodeGroupM && sm_routes[c] >= 0) ++c;
    sm_cnt = c;
  }
  __syncthreads();

  const int cnt = sm_cnt;
  if (cnt == 0) return;

  for (int m = 0; m < cnt; ++m) {
    const int r = sm_routes[m];
    const __half* x_row = inter + static_cast<int64_t>(r) * I;
    __half* dst_row = sm_x + m * I;
    for (int c = tid * 8; c < I; c += 256 * 8) {
      *reinterpret_cast<uint4*>(dst_row + c) =
          __ldg(reinterpret_cast<const uint4*>(x_row + c));
    }
  }
  __syncthreads();

  const int col0 = blockIdx.x * 16 + warp * 2;
  if (col0 >= H) return;
  const int col1 = col0 + 1;

  float acc0[kDecodeGroupM] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[kDecodeGroupM] = {0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (IS_NVFP4) {
    const int half_I = I >> 1;
    const int scale_I = I >> 4;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(
        w2 + (static_cast<int64_t>(exp) * H + col0) * half_I);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(
        w2 + (static_cast<int64_t>(exp) * H + col1) * half_I);
    const uint16_t* s0_u16 = reinterpret_cast<const uint16_t*>(
        w2_scale + (static_cast<int64_t>(exp) * H + col0) * scale_I);
    const uint16_t* s1_u16 = reinterpret_cast<const uint16_t*>(
        w2_scale + (static_cast<int64_t>(exp) * H + col1) * scale_I);
    const int num_u4 = half_I >> 4;

    for (int u = lane; u < num_u4; u += 32) {
      const uint4 w0 = __ldg(w0_u4 + u);
      const uint4 w1 = __ldg(w1_u4 + u);
      const uint16_t s0_2 = __ldg(s0_u16 + u);
      const uint16_t s1_2 = __ldg(s1_u16 + u);
      const float s0a = kE4m3Lut[s0_2 & 0xFFu];
      const float s0b = kE4m3Lut[s0_2 >> 8];
      const float s1a = kE4m3Lut[s1_2 & 0xFFu];
      const float s1b = kE4m3Lut[s1_2 >> 8];

      const uint32_t w0_words[4] = {w0.x, w0.y, w0.z, w0.w};
      const uint32_t w1_words[4] = {w1.x, w1.y, w1.z, w1.w};
      const int k_base = u * 32;

#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float s0 = (w < 2) ? s0a : s0b;
        const float s1 = (w < 2) ? s1a : s1b;
        uint32_t v0 = w0_words[w];
        uint32_t v1 = w1_words[w];
        float w0_f[8], w1_f[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint8_t b0 = (v0 >> (b * 8)) & 0xFFu;
          const uint8_t b1 = (v1 >> (b * 8)) & 0xFFu;
          w0_f[b * 2 + 0] = kFp4Lut[b0 & 0xFu] * s0;
          w0_f[b * 2 + 1] = kFp4Lut[b0 >> 4] * s0;
          w1_f[b * 2 + 0] = kFp4Lut[b1 & 0xFu] * s1;
          w1_f[b * 2 + 1] = kFp4Lut[b1 >> 4] * s1;
        }
        for (int m = 0; m < cnt; ++m) {
          const uint4 xv_u4 = *reinterpret_cast<const uint4*>(sm_x + m * I + k_base + w * 8);
          const __half2* xv2 = reinterpret_cast<const __half2*>(&xv_u4);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 xf = __half22float2(xv2[b]);
            acc0[m] = fmaf(xf.x, w0_f[b * 2 + 0], acc0[m]);
            acc0[m] = fmaf(xf.y, w0_f[b * 2 + 1], acc0[m]);
            acc1[m] = fmaf(xf.x, w1_f[b * 2 + 0], acc1[m]);
            acc1[m] = fmaf(xf.y, w1_f[b * 2 + 1], acc1[m]);
          }
        }
      }
    }
  } else {
    const int scale_I = I >> 5;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(
        w2 + (static_cast<int64_t>(exp) * H + col0) * I);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(
        w2 + (static_cast<int64_t>(exp) * H + col1) * I);
    const uint8_t* s0_ptr = w2_scale + (static_cast<int64_t>(exp) * H + col0) * scale_I;
    const uint8_t* s1_ptr = w2_scale + (static_cast<int64_t>(exp) * H + col1) * scale_I;
    const int num_u4 = I >> 4;

    for (int u = lane; u < num_u4; u += 32) {
      const uint4 w0 = __ldg(w0_u4 + u);
      const uint4 w1 = __ldg(w1_u4 + u);
      const float s0 = decode_ue8m0(__ldg(s0_ptr + (u >> 1)));
      const float s1 = decode_ue8m0(__ldg(s1_ptr + (u >> 1)));
      const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&w0);
      const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&w1);
      const int k_base = u * 16;

#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float w0_f[8], w1_f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          w0_f[i] = kE4m3Lut[b0[p * 8 + i]] * s0;
          w1_f[i] = kE4m3Lut[b1[p * 8 + i]] * s1;
        }
        for (int m = 0; m < cnt; ++m) {
          const uint4 xv_u4 = *reinterpret_cast<const uint4*>(sm_x + m * I + k_base + p * 8);
          const __half2* xv2 = reinterpret_cast<const __half2*>(&xv_u4);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 xf = __half22float2(xv2[b]);
            acc0[m] = fmaf(xf.x, w0_f[b * 2 + 0], acc0[m]);
            acc0[m] = fmaf(xf.y, w0_f[b * 2 + 1], acc0[m]);
            acc1[m] = fmaf(xf.x, w1_f[b * 2 + 0], acc1[m]);
            acc1[m] = fmaf(xf.y, w1_f[b * 2 + 1], acc1[m]);
          }
        }
      }
    }
  }

  const float outer = IS_NVFP4 ? (w2_amax[exp] / w2_denom[0]) : 1.0f;
  for (int m = 0; m < cnt; ++m) {
    float v0 = acc0[m];
    float v1 = acc1[m];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v0 += __shfl_down_sync(0xffffffffu, v0, offset);
      v1 += __shfl_down_sync(0xffffffffu, v1, offset);
    }
    if (lane == 0) {
      const int token = sm_routes[m] / top_k;
      float* dst = out_accum + static_cast<int64_t>(token) * H;
      atomicAdd(dst + col0, v0 * outer);
      if (col1 < H) {
        atomicAdd(dst + col1, v1 * outer);
      }
    }
  }
}

__global__ void cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < n) {
    const float4 v = *reinterpret_cast<const float4*>(src + idx);
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst + idx) = out;
  } else {
    for (int64_t i = idx; i < n; ++i) {
      dst[i] = __float2half_rn(src[i]);
    }
  }
}

// ============================================================================
// 3. Volta hmma.884.row.col Grouped NVFP4 & MXFP8 Prefill MoE (BM=32, BN=64, BK=32)
// ============================================================================
constexpr int kPrefillBM = 32;
constexpr int kPrefillBN = 64;
constexpr int kPrefillBK = 32;
constexpr int kSmemStride = 40;

struct alignas(128) PrefillSmem {
  int routes[kPrefillBM];
  int tokens[kPrefillBM];
  alignas(16) __half a[kPrefillBM * kSmemStride];
  alignas(16) __half b[kPrefillBN * kSmemStride];
};

template <bool IS_NVFP4, bool IS_W13_SWIGLU>
__global__ void __launch_bounds__(128, 5) moe_hmma_grouped_kernel(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ B_amax,
    const float* __restrict__ B_denom,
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
  const int tile_idx = blockIdx.y;
  if (tile_idx >= total_tiles[0]) return;
  const int exp = tile_experts[tile_idx];
  const int n_base = blockIdx.x * kPrefillBN;
  if (n_base >= N) return;

  __shared__ PrefillSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kPrefillBM) {
    int r = sorted_routes[tile_idx * kPrefillBM + tid];
    sm.routes[tid] = r;
    sm.tokens[tid] = (r >= 0) ? (IS_W13_SWIGLU ? (r / top_k) : r) : -1;
  }
  __syncthreads();

  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int rA = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lr0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int col_pair0 = wn * 32 + qp * 8 + (((lane >> 1) & 1) << 1);
  const int col_pair1 = col_pair0 + 4;

  float acc[2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[mb][i] = 0.0f;
  }

  const int a_row = tid >> 2;
  const int a_col = (tid & 3) * 8;
  const int src_row = sm.tokens[a_row];

  const int b_row = tid >> 1;
  const int b_kh = (tid & 1) * 16;
  const int global_n = n_base + b_row;
  const bool valid_n = (global_n < N);
  const int64_t b_row_idx = static_cast<int64_t>(exp) * N + global_n;

  for (int k0 = 0; k0 < K; k0 += kPrefillBK) {
    uint4 av = make_uint4(0, 0, 0, 0);
    if (src_row >= 0 && (k0 + a_col) < K) {
      av = __ldg(reinterpret_cast<const uint4*>(
          A + static_cast<int64_t>(src_row) * K + k0 + a_col));
    }
    *reinterpret_cast<uint4*>(sm.a + a_row * kSmemStride + a_col) = av;

    __half bh[16];
    if (valid_n && (k0 + b_kh) < K) {
      if constexpr (IS_NVFP4) {
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
            B_q + b_row_idx * (K >> 1) + ((k0 + b_kh) >> 1)));
        const uint8_t sc_byte = __ldg(B_s + b_row_idx * (K >> 4) + ((k0 + b_kh) >> 4));
        const float sc = kE4m3Lut[sc_byte];
        const uint32_t words[2] = {raw8.x, raw8.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          uint32_t v = words[w];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            uint8_t byte = (v >> (b * 8)) & 0xFFu;
            bh[w * 8 + b * 2 + 0] = __float2half_rn(kFp4Lut[byte & 0xFu] * sc);
            bh[w * 8 + b * 2 + 1] = __float2half_rn(kFp4Lut[byte >> 4] * sc);
          }
        }
      } else {
        const uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
            B_q + b_row_idx * K + k0 + b_kh));
        const uint8_t sc_byte = __ldg(B_s + b_row_idx * (K >> 5) + ((k0 + b_kh) >> 5));
        const float sc = decode_ue8m0_prescaled12(sc_byte);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw16);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          bh[i] = __float2half_rn(kE4m3Lut[bytes[i]] * sc);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) bh[i] = __float2half_rn(0.0f);
    }
    *reinterpret_cast<uint4*>(sm.b + b_row * kSmemStride + b_kh) =
        *reinterpret_cast<const uint4*>(bh);
    *reinterpret_cast<uint4*>(sm.b + b_row * kSmemStride + b_kh + 8) =
        *reinterpret_cast<const uint4*>(bh + 8);

    __syncthreads();

    const __half* a_ptr0 = sm.a + (wm * 16 + rA) * kSmemStride;
    const __half* a_ptr1 = sm.a + (wm * 16 + 8 + rA) * kSmemStride;
    const __half* b_ptr = sm.b + (wn * 32 + qp * 8 + rA) * kSmemStride;

#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 qa0 = *reinterpret_cast<const uint4*>(a_ptr0 + ku * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(a_ptr1 + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(b_ptr + ku * 8);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      const unsigned* B0 = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(acc[0], A0[0], A0[1], B0[0], B0[1]);
      SM70_HMMA_RC(acc[1], A1[0], A1[1], B0[0], B0[1]);
      SM70_HMMA_RC(acc[0], A0[2], A0[3], B0[2], B0[3]);
      SM70_HMMA_RC(acc[1], A1[2], A1[3], B0[2], B0[3]);
    }
    __syncthreads();
  }

  const float post_scale = IS_NVFP4 ? (B_amax[exp] / B_denom[0]) : (1.0f / 4096.0f);

#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int m0 = wm * 16 + mb * 8 + lr0;
    const int m1 = wm * 16 + mb * 8 + lr1;
    const int r0 = sm.routes[m0];
    const int r1 = sm.routes[m1];

    if constexpr (IS_W13_SWIGLU) {
      __half* inter = reinterpret_cast<__half*>(C_out);
      const int I_out = N >> 1;
      const int p0 = (n_base + col_pair0) >> 1;
      const int p1 = (n_base + col_pair1) >> 1;
      if (r0 >= 0) {
        const float g0 = topk_weights[r0];
        if (p0 < I_out) {
          inter[static_cast<int64_t>(r0) * I_out + p0] = __float2half_rn(
              capped_swiglu(acc[mb][0] * post_scale, acc[mb][1] * post_scale, g0, gate_cap, up_cap));
        }
        if (p1 < I_out) {
          inter[static_cast<int64_t>(r0) * I_out + p1] = __float2half_rn(
              capped_swiglu(acc[mb][4] * post_scale, acc[mb][5] * post_scale, g0, gate_cap, up_cap));
        }
      }
      if (r1 >= 0) {
        const float g1 = topk_weights[r1];
        if (p0 < I_out) {
          inter[static_cast<int64_t>(r1) * I_out + p0] = __float2half_rn(
              capped_swiglu(acc[mb][2] * post_scale, acc[mb][3] * post_scale, g1, gate_cap, up_cap));
        }
        if (p1 < I_out) {
          inter[static_cast<int64_t>(r1) * I_out + p1] = __float2half_rn(
              capped_swiglu(acc[mb][6] * post_scale, acc[mb][7] * post_scale, g1, gate_cap, up_cap));
        }
      }
    } else {
      float* out_accum = reinterpret_cast<float*>(C_out);
      const int c0 = n_base + col_pair0;
      const int c1 = n_base + col_pair1;
      if (r0 >= 0) {
        const int tok0 = r0 / top_k;
        float* dst0 = out_accum + static_cast<int64_t>(tok0) * N;
        if (c0 + 0 < N) atomicAdd(dst0 + c0 + 0, acc[mb][0] * post_scale);
        if (c0 + 1 < N) atomicAdd(dst0 + c0 + 1, acc[mb][1] * post_scale);
        if (c1 + 0 < N) atomicAdd(dst0 + c1 + 0, acc[mb][4] * post_scale);
        if (c1 + 1 < N) atomicAdd(dst0 + c1 + 1, acc[mb][5] * post_scale);
      }
      if (r1 >= 0) {
        const int tok1 = r1 / top_k;
        float* dst1 = out_accum + static_cast<int64_t>(tok1) * N;
        if (c0 + 0 < N) atomicAdd(dst1 + c0 + 0, acc[mb][2] * post_scale);
        if (c0 + 1 < N) atomicAdd(dst1 + c0 + 1, acc[mb][3] * post_scale);
        if (c1 + 0 < N) atomicAdd(dst1 + c1 + 0, acc[mb][6] * post_scale);
        if (c1 + 1 < N) atomicAdd(dst1 + c1 + 1, acc[mb][7] * post_scale);
      }
    }
  }
}

// ============================================================================
// 4. Native 4-Tap Causal ShortConvolution (Decode / Extend / TargetVerify)
// ============================================================================
template <bool IS_DYNAMIC, int MODE>
__global__ void __launch_bounds__(256) sconv4_forward_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const __half* __restrict__ Dyn,
    __half* __restrict__ Cache,
    __half* __restrict__ VerifyWin,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ seq_idx_map,
    __half* __restrict__ Y,
    int rows,
    int D,
    int head_dim,
    int verify_width) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;

  int seq = row;
  int bos = row;
  if constexpr (MODE == 1) {
    seq = seq_idx_map[row];
    bos = qo_indptr[seq];
  } else if constexpr (MODE == 2) {
    seq = row / verify_width;
    bos = seq * verify_width;
  }

  const int64_t slot = req_slots[seq];
  const bool valid_slot = (slot > 0);
  const float current = __half2float(X[static_cast<int64_t>(row) * D + col]);

  float acc = 0.0f;
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const int lag = IS_DYNAMIC ? tap : (3 - tap);
    const int src = row - lag;
    float val = 0.0f;
    if (src >= bos) {
      val = __half2float(X[static_cast<int64_t>(src) * D + col]);
    } else if (valid_slot) {
      const int cache_tap = src - bos + 3;
      val = __half2float(Cache[(slot * 3 + cache_tap) * D + col]);
    }

    if constexpr (MODE == 2) {
      if (lag < 3 && valid_slot) {
        const int step = row - bos;
        const int win_tap = 2 - lag;
        VerifyWin[((slot * verify_width + step) * 3 + win_tap) * D + col] =
            __float2half_rn(val);
      }
    }

    float w_val;
    if constexpr (IS_DYNAMIC) {
      const int n_heads = D / head_dim;
      const int h = col / head_dim;
      w_val = __half2float(W[tap * D + col]) +
              __half2float(Dyn[(static_cast<int64_t>(row) * n_heads + h) * 4 + tap]);
    } else {
      w_val = __half2float(W[col * 4 + tap]);
    }
    acc = fmaf(val, w_val, acc);
  }

  // Residual is always enabled on Inkling-2 ShortConvolution
  acc += current;
  Y[static_cast<int64_t>(row) * D + col] = __float2half_rn(acc);

  if constexpr (MODE == 0) {
    if (valid_slot) {
      __half c1 = Cache[(slot * 3 + 1) * D + col];
      __half c2 = Cache[(slot * 3 + 2) * D + col];
      Cache[(slot * 3 + 0) * D + col] = c1;
      Cache[(slot * 3 + 1) * D + col] = c2;
      Cache[(slot * 3 + 2) * D + col] = __float2half_rn(current);
    }
  }
}

__global__ void __launch_bounds__(256) sconv4_update_extend_cache_kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Cache,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ qo_indptr,
    int batch,
    int D) {
  const int b = blockIdx.y;
  if (b >= batch) return;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;
  const int64_t slot = req_slots[b];
  if (slot <= 0) return;

  const int bos = qo_indptr[b];
  const int eos = qo_indptr[b + 1];
  const int len = eos - bos;
  if (len <= 0) return;

  __half old0 = Cache[(slot * 3 + 0) * D + col];
  __half old1 = Cache[(slot * 3 + 1) * D + col];
  __half old2 = Cache[(slot * 3 + 2) * D + col];
  __half next_c[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int src = eos - 3 + t;
    if (src >= bos) {
      next_c[t] = X[static_cast<int64_t>(src) * D + col];
    } else {
      const int ct = src - bos + 3;
      next_c[t] = (ct == 0) ? old0 : ((ct == 1) ? old1 : old2);
    }
  }
  Cache[(slot * 3 + 0) * D + col] = next_c[0];
  Cache[(slot * 3 + 1) * D + col] = next_c[1];
  Cache[(slot * 3 + 2) * D + col] = next_c[2];
}

__global__ void __launch_bounds__(256) sconv4_commit_verify_kernel(
    __half* __restrict__ AllCache,
    const __half* __restrict__ AllVerifyWin,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ commit_lens,
    int num_streams,
    int max_slots,
    int verify_width,
    int D) {
  const int s = blockIdx.z;
  const int b = blockIdx.y;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= 3 * D) return;
  const int64_t slot = req_slots[b];
  if (slot <= 0 || slot >= max_slots) return;
  int clen = commit_lens[b];
  if (clen <= 0) return;
  if (clen > verify_width) clen = verify_width;
  const int step = clen - 1;
  const int64_t src_off =
      (((static_cast<int64_t>(s) * max_slots + slot) * verify_width + step) * 3) * D + idx;
  const int64_t dst_off =
      ((static_cast<int64_t>(s) * max_slots + slot) * 3) * D + idx;
  AllCache[dst_off] = AllVerifyWin[src_off];
}

// ============================================================================
// 5. Volta hmma.884 Flash-Attention + Relative Bias + Fused GateSink (Prefill, D=128)
// ============================================================================
constexpr int kAttnBM = 32;
constexpr int kAttnBN = 32;
constexpr int kAttnD = 128;
constexpr int kAttnQStride = 136;
constexpr int kAttnPStride = 40;

struct alignas(128) FlashAttnSmem {
  alignas(16) __half q[kAttnBM * kAttnQStride];
  union {
    alignas(16) __half k[kAttnBN * kAttnQStride];
    alignas(16) __half vt[kAttnD * kAttnPStride];
  } u;
  alignas(16) __half p[kAttnBM * kAttnPStride];
};

template <bool IS_FP8_E5M2>
__device__ __forceinline__ void attn_online_step(
    const FlashAttnSmem& sm_read,
    FlashAttnSmem& sm_write,
    const __half* __restrict__ Bias,
    int64_t stride_bt,
    int64_t stride_bh,
    int q_start,
    int ext_len,
    int prefix_len,
    int m_block_base,
    int start_n,
    int n_limit,
    bool is_ext_phase,
    int h,
    int window,
    int extent,
    float scale_log2,
    int warp,
    int lane,
    int qp,
    int rA,
    int lr0,
    int lr1,
    int c0_rel,
    int c1_rel,
    float& m0,
    float& l0,
    float& m1,
    float& l1,
    float o_acc[4][8]) {
  float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const __half* q_ptr = sm_read.q + (warp * 8 + rA) * kAttnQStride;
  const __half* k_ptr = sm_read.u.k + (qp * 8 + rA) * kAttnQStride;

#pragma unroll
  for (int ku = 0; ku < 16; ++ku) {
    const uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + ku * 8);
    const uint4 kb = *reinterpret_cast<const uint4*>(k_ptr + ku * 8);
    const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
    const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
    SM70_HMMA_RC(s_acc, A[0], A[1], B[0], B[1]);
    SM70_HMMA_RC(s_acc, A[2], A[3], B[2], B[3]);
  }

  constexpr float kLog2e = 1.4426950408889634f;
  const int m_idx0 = m_block_base + warp * 8 + lr0;
  const int m_idx1 = m_block_base + warp * 8 + lr1;
  const bool valid_m0 = (m_idx0 < ext_len);
  const bool valid_m1 = (m_idx1 < ext_len);
  const int q_pos0 = prefix_len + m_idx0;
  const int q_pos1 = prefix_len + m_idx1;
  const int64_t b_base0 = (static_cast<int64_t>(q_start + m_idx0) * stride_bt) + h * stride_bh;
  const int64_t b_base1 = (static_cast<int64_t>(q_start + m_idx1) * stride_bt) + h * stride_bh;

  const int cols[4] = {c0_rel, c0_rel + 1, c1_rel, c1_rel + 1};
  const int r0_map[4] = {0, 1, 4, 5};
  const int r1_map[4] = {2, 3, 6, 7};

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int n_local = start_n + cols[j];
    const bool valid_n = (n_local < n_limit);
    const int k_pos = is_ext_phase ? (prefix_len + n_local) : n_local;

    {
      const int dist = q_pos0 - k_pos;
      bool ok = valid_m0 && valid_n && (!is_ext_phase || dist >= 0);
      if (window >= 0) ok = ok && (dist <= window);
      if (ok) {
        float bval = (dist >= 0 && dist < extent) ? __half2float(__ldg(Bias + b_base0 + dist)) : 0.0f;
        s_acc[r0_map[j]] = s_acc[r0_map[j]] * scale_log2 + bval * kLog2e;
      } else {
        s_acc[r0_map[j]] = -FLT_MAX;
      }
    }
    {
      const int dist = q_pos1 - k_pos;
      bool ok = valid_m1 && valid_n && (!is_ext_phase || dist >= 0);
      if (window >= 0) ok = ok && (dist <= window);
      if (ok) {
        float bval = (dist >= 0 && dist < extent) ? __half2float(__ldg(Bias + b_base1 + dist)) : 0.0f;
        s_acc[r1_map[j]] = s_acc[r1_map[j]] * scale_log2 + bval * kLog2e;
      } else {
        s_acc[r1_map[j]] = -FLT_MAX;
      }
    }
  }

  float tile_max0 = fmaxf(fmaxf(s_acc[0], s_acc[1]), fmaxf(s_acc[4], s_acc[5]));
  float tile_max1 = fmaxf(fmaxf(s_acc[2], s_acc[3]), fmaxf(s_acc[6], s_acc[7]));
#pragma unroll
  for (int mask = 2; mask <= 8; mask <<= 1) {
    tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffffu, tile_max0, mask));
    tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffffu, tile_max1, mask));
  }

  const float m0_new = fmaxf(m0, tile_max0);
  const float m1_new = fmaxf(m1, tile_max1);
  const float m0_ref = (m0_new <= -1e30f) ? 0.0f : m0_new;
  const float m1_ref = (m1_new <= -1e30f) ? 0.0f : m1_new;
  const float alpha0 = (m0 <= -1e30f) ? 0.0f : exp2f(m0 - m0_ref);
  const float alpha1 = (m1 <= -1e30f) ? 0.0f : exp2f(m1 - m1_ref);

  float p0_f[4], p1_f[4];
  float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p0_f[j] = (s_acc[r0_map[j]] <= -1e30f) ? 0.0f : exp2f(s_acc[r0_map[j]] - m0_ref);
    p1_f[j] = (s_acc[r1_map[j]] <= -1e30f) ? 0.0f : exp2f(s_acc[r1_map[j]] - m1_ref);
    sum0 += p0_f[j];
    sum1 += p1_f[j];
  }
#pragma unroll
  for (int mask = 2; mask <= 8; mask <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, mask);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, mask);
  }
  l0 = l0 * alpha0 + sum0;
  l1 = l1 * alpha1 + sum1;
  m0 = m0_new;
  m1 = m1_new;

#pragma unroll
  for (int db = 0; db < 4; ++db) {
    o_acc[db][0] *= alpha0;
    o_acc[db][1] *= alpha0;
    o_acc[db][4] *= alpha0;
    o_acc[db][5] *= alpha0;
    o_acc[db][2] *= alpha1;
    o_acc[db][3] *= alpha1;
    o_acc[db][6] *= alpha1;
    o_acc[db][7] *= alpha1;
  }

  *reinterpret_cast<__half2*>(&sm_write.p[(warp * 8 + lr0) * kAttnPStride + c0_rel]) =
      __floats2half2_rn(p0_f[0], p0_f[1]);
  *reinterpret_cast<__half2*>(&sm_write.p[(warp * 8 + lr0) * kAttnPStride + c1_rel]) =
      __floats2half2_rn(p0_f[2], p0_f[3]);
  *reinterpret_cast<__half2*>(&sm_write.p[(warp * 8 + lr1) * kAttnPStride + c0_rel]) =
      __floats2half2_rn(p1_f[0], p1_f[1]);
  *reinterpret_cast<__half2*>(&sm_write.p[(warp * 8 + lr1) * kAttnPStride + c1_rel]) =
      __floats2half2_rn(p1_f[2], p1_f[3]);
}

__device__ __forceinline__ int64_t ld_idx_i64(const void* ptr, bool is_i64, int64_t idx) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

template <bool IS_FP8_E5M2>
__global__ void __launch_bounds__(128, 3) rel_extend_flash_gatesink_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ Bias,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sinks,
    __half* __restrict__ Y,
    const void* __restrict__ qo_indptr,
    const void* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    bool qo_is_i64,
    bool kv_ind_is_i64,
    bool kv_idx_is_i64,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_kt_ext,
    int64_t stride_kh_ext,
    int64_t stride_vt_ext,
    int64_t stride_vh_ext,
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    int64_t stride_bt,
    int64_t stride_bh,
    int64_t stride_gt,
    int64_t stride_st,
    int heads,
    int group,
    int window,
    int extent,
    float scale_log2,
    float k_descale,
    float v_descale) {
  const int mblk = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  const int q_start = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b));
  const int ext_len = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b + 1)) - q_start;
  const int m_block_base = mblk * kAttnBM;
  if (m_block_base >= ext_len) return;

  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int prefix_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const int kvh = h / group;

  __shared__ FlashAttnSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int idx = tid; idx < 512; idx += 128) {
    const int r = idx >> 4;
    const int d8 = (idx & 15) * 8;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (m_block_base + r < ext_len) {
      const int64_t q_off =
          static_cast<int64_t>(q_start + m_block_base + r) * stride_qt + h * stride_qh + d8;
      qv = __ldg(reinterpret_cast<const uint4*>(Q + q_off));
    }
    *reinterpret_cast<uint4*>(&sm.q[r * kAttnQStride + d8]) = qv;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int rA = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lr0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int c0_rel = qp * 8 + (((lane >> 1) & 1) << 1);
  const int c1_rel = c0_rel + 4;

  float m0 = -FLT_MAX, l0 = 0.0f;
  float m1 = -FLT_MAX, l1 = 0.0f;
  float o_acc[4][8];
#pragma unroll
  for (int db = 0; db < 4; ++db) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[db][i] = 0.0f;
  }

  int pref_start = 0;
  if (window >= 0) {
    int earliest = prefix_len + m_block_base - window;
    if (earliest > 0) pref_start = (earliest / kAttnBN) * kAttnBN;
  }
  for (int start_n = pref_start; start_n < prefix_len; start_n += kAttnBN) {
    for (int idx = tid; idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (start_n + r < prefix_len) {
        const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + start_n + r);
        if constexpr (!IS_FP8_E5M2) {
          const __half* kb = reinterpret_cast<const __half*>(K_Buf);
          kv = __ldg(reinterpret_cast<const uint4*>(kb + loc * stride_ks + kvh * stride_kh + d8));
        } else {
          const uint8_t* kb = reinterpret_cast<const uint8_t*>(K_Buf);
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kb + loc * stride_ks + kvh * stride_kh + d8));
          const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);
          __half* kh = reinterpret_cast<__half*>(&kv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            kh[j] = __float2half_rn(decode_fp8_e5m2(bytes[j]) * k_descale);
          }
        }
      }
      *reinterpret_cast<uint4*>(&sm.u.k[r * kAttnQStride + d8]) = kv;
    }
    __syncthreads();

    attn_online_step<IS_FP8_E5M2>(
        sm, sm, Bias, stride_bt, stride_bh, q_start, ext_len, prefix_len,
        m_block_base, start_n, prefix_len, false, h, window, extent, scale_log2,
        warp, lane, qp, rA, lr0, lr1, c0_rel, c1_rel, m0, l0, m1, l1, o_acc);
    __syncthreads();

    for (int idx = tid; idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (start_n + r < prefix_len) {
        const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + start_n + r);
        if constexpr (!IS_FP8_E5M2) {
          const __half* vb = reinterpret_cast<const __half*>(V_Buf);
          vv = __ldg(reinterpret_cast<const uint4*>(vb + loc * stride_vs + kvh * stride_vh + d8));
        } else {
          const uint8_t* vb = reinterpret_cast<const uint8_t*>(V_Buf);
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(vb + loc * stride_vs + kvh * stride_vh + d8));
          const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);
          __half* vh = reinterpret_cast<__half*>(&vv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            vh[j] = __float2half_rn(decode_fp8_e5m2(bytes[j]) * v_descale);
          }
        }
      }
      const __half* vh = reinterpret_cast<const __half*>(&vv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sm.u.vt[(d8 + j) * kAttnPStride + r] = vh[j];
      }
    }
    __syncthreads();

    const __half* p_ptr = sm.p + (warp * 8 + rA) * kAttnPStride;
#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 pa = *reinterpret_cast<const uint4*>(p_ptr + ku * 8);
      const unsigned* PA = reinterpret_cast<const unsigned*>(&pa);
#pragma unroll
      for (int db = 0; db < 4; ++db) {
        const __half* vt_ptr = sm.u.vt + (db * 32 + qp * 8 + rA) * kAttnPStride;
        const uint4 vb = *reinterpret_cast<const uint4*>(vt_ptr + ku * 8);
        const unsigned* VB = reinterpret_cast<const unsigned*>(&vb);
        SM70_HMMA_RC(o_acc[db], PA[0], PA[1], VB[0], VB[1]);
        SM70_HMMA_RC(o_acc[db], PA[2], PA[3], VB[2], VB[3]);
      }
    }
    __syncthreads();
  }

  int ext_start = 0;
  if (window >= 0) {
    int earliest = m_block_base - window;
    if (earliest > 0) ext_start = (earliest / kAttnBN) * kAttnBN;
  }
  const int ext_limit = min(m_block_base + kAttnBM, ext_len);
  for (int start_n = ext_start; start_n < ext_limit; start_n += kAttnBN) {
    for (int idx = tid; idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (start_n + r < ext_len) {
        const int64_t k_off =
            static_cast<int64_t>(q_start + start_n + r) * stride_kt_ext + kvh * stride_kh_ext + d8;
        kv = __ldg(reinterpret_cast<const uint4*>(K_Ext + k_off));
      }
      *reinterpret_cast<uint4*>(&sm.u.k[r * kAttnQStride + d8]) = kv;
    }
    __syncthreads();

    attn_online_step<false>(
        sm, sm, Bias, stride_bt, stride_bh, q_start, ext_len, prefix_len,
        m_block_base, start_n, ext_len, true, h, window, extent, scale_log2,
        warp, lane, qp, rA, lr0, lr1, c0_rel, c1_rel, m0, l0, m1, l1, o_acc);
    __syncthreads();

    for (int idx = tid; idx < 512; idx += 128) {
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (start_n + r < ext_len) {
        const int64_t v_off =
            static_cast<int64_t>(q_start + start_n + r) * stride_vt_ext + kvh * stride_vh_ext + d8;
        vv = __ldg(reinterpret_cast<const uint4*>(V_Ext + v_off));
      }
      const __half* vh = reinterpret_cast<const __half*>(&vv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sm.u.vt[(d8 + j) * kAttnPStride + r] = vh[j];
      }
    }
    __syncthreads();

    const __half* p_ptr = sm.p + (warp * 8 + rA) * kAttnPStride;
#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 pa = *reinterpret_cast<const uint4*>(p_ptr + ku * 8);
      const unsigned* PA = reinterpret_cast<const unsigned*>(&pa);
#pragma unroll
      for (int db = 0; db < 4; ++db) {
        const __half* vt_ptr = sm.u.vt + (db * 32 + qp * 8 + rA) * kAttnPStride;
        const uint4 vb = *reinterpret_cast<const uint4*>(vt_ptr + ku * 8);
        const unsigned* VB = reinterpret_cast<const unsigned*>(&vb);
        SM70_HMMA_RC(o_acc[db], PA[0], PA[1], VB[0], VB[1]);
        SM70_HMMA_RC(o_acc[db], PA[2], PA[3], VB[2], VB[3]);
      }
    }
    __syncthreads();
  }

  constexpr float kInvLog2e = 0.6931471805599453f;
  const int m_idx0 = m_block_base + warp * 8 + lr0;
  const int m_idx1 = m_block_base + warp * 8 + lr1;

  if (m_idx0 < ext_len) {
    const int64_t q_row0 = q_start + m_idx0;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float lse0 = (l0 > 0.0f) ? (m0 * kInvLog2e + logf(l0)) : -FLT_MAX;
    const float sink0 = __half2float(__ldg(Sinks + q_row0 * stride_st + h));
    const float sink_gate0 = fast_sigmoid(lse0 - sink0) * inv_l0;
    const __half* g_row0 = Gate + q_row0 * stride_gt + h * kAttnD;
    __half* y_row0 = Y + (q_row0 * heads + h) * kAttnD;
#pragma unroll
    for (int db = 0; db < 4; ++db) {
      const int dc0 = db * 32 + c0_rel;
      const int dc1 = db * 32 + c1_rel;
      const float2 gv0 = __half22float2(*reinterpret_cast<const __half2*>(g_row0 + dc0));
      const float2 gv1 = __half22float2(*reinterpret_cast<const __half2*>(g_row0 + dc1));
      *reinterpret_cast<__half2*>(y_row0 + dc0) = __floats2half2_rn(
          o_acc[db][0] * sink_gate0 * fast_sigmoid(gv0.x),
          o_acc[db][1] * sink_gate0 * fast_sigmoid(gv0.y));
      *reinterpret_cast<__half2*>(y_row0 + dc1) = __floats2half2_rn(
          o_acc[db][4] * sink_gate0 * fast_sigmoid(gv1.x),
          o_acc[db][5] * sink_gate0 * fast_sigmoid(gv1.y));
    }
  }

  if (m_idx1 < ext_len) {
    const int64_t q_row1 = q_start + m_idx1;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float lse1 = (l1 > 0.0f) ? (m1 * kInvLog2e + logf(l1)) : -FLT_MAX;
    const float sink1 = __half2float(__ldg(Sinks + q_row1 * stride_st + h));
    const float sink_gate1 = fast_sigmoid(lse1 - sink1) * inv_l1;
    const __half* g_row1 = Gate + q_row1 * stride_gt + h * kAttnD;
    __half* y_row1 = Y + (q_row1 * heads + h) * kAttnD;
#pragma unroll
    for (int db = 0; db < 4; ++db) {
      const int dc0 = db * 32 + c0_rel;
      const int dc1 = db * 32 + c1_rel;
      const float2 gv0 = __half22float2(*reinterpret_cast<const __half2*>(g_row1 + dc0));
      const float2 gv1 = __half22float2(*reinterpret_cast<const __half2*>(g_row1 + dc1));
      *reinterpret_cast<__half2*>(y_row1 + dc0) = __floats2half2_rn(
          o_acc[db][2] * sink_gate1 * fast_sigmoid(gv0.x),
          o_acc[db][3] * sink_gate1 * fast_sigmoid(gv0.y));
      *reinterpret_cast<__half2*>(y_row1 + dc1) = __floats2half2_rn(
          o_acc[db][6] * sink_gate1 * fast_sigmoid(gv1.x),
          o_acc[db][7] * sink_gate1 * fast_sigmoid(gv1.y));
    }
  }
}

// ============================================================================
// 6. Native CUDA Split-KV Relative-Bias Attention + Fused GateSink (Decode & Verify)
// ============================================================================
constexpr int kMaxGroup = 4;

template <bool IS_DECODE, bool IS_FP8_E5M2>
__global__ void __launch_bounds__(32, 16) rel_split_kv_stage1_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ Bias,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_ML,
    const void* __restrict__ qo_indptr,
    const void* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    bool qo_is_i64,
    bool kv_ind_is_i64,
    bool kv_idx_is_i64,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_kt_ext,
    int64_t stride_kh_ext,
    int64_t stride_vt_ext,
    int64_t stride_vh_ext,
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    int64_t stride_bt,
    int64_t stride_bh,
    int heads,
    int kv_heads,
    int group,
    int splits,
    int window,
    int extent,
    float scale,
    float k_descale,
    float v_descale) {
  const int split = blockIdx.x;
  const int bk = blockIdx.y;
  const int b = bk / kv_heads;
  const int kvh = bk % kv_heads;
  const int qi = blockIdx.z;

  int q_start = b;
  int ext_len = 1;
  if constexpr (!IS_DECODE) {
    q_start = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b));
    ext_len = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b + 1)) - q_start;
    if (qi >= ext_len) return;
  }
  const int64_t q_row = q_start + qi;
  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int kv_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const int q_pos = IS_DECODE ? (kv_len - 1) : (kv_len + qi);

  const int lane = threadIdx.x;
  const int d4 = lane * 4;

  float q_reg[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (g < group) {
      const int h = kvh * group + g;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + q_row * stride_qt + h * stride_qh + d4));
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      const float2 f0 = __half22float2(qh2[0]);
      const float2 f1 = __half22float2(qh2[1]);
      q_reg[g][0] = f0.x * scale;
      q_reg[g][1] = f0.y * scale;
      q_reg[g][2] = f1.x * scale;
      q_reg[g][3] = f1.y * scale;
    }
  }

  float m_g[kMaxGroup];
  float l_g[kMaxGroup];
  float o_g[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    m_g[g] = -FLT_MAX;
    l_g[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_g[g][i] = 0.0f;
  }

  int eff_start = 0;
  if (window >= 0) {
    int earliest = q_pos - window;
    if (earliest > 0) eff_start = earliest;
  }
  const int active_len = max(0, kv_len - eff_start);
  const int chunk = max(16, ((active_len + splits - 1) / splits + 15) & ~15);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, kv_len);

  for (int pos = s0; pos < s1; ++pos) {
    const int dist = q_pos - pos;
    if (dist < 0 || (window >= 0 && dist > window)) continue;

    const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + pos);
    float kf[4], vf[4];
    if constexpr (!IS_FP8_E5M2) {
      const __half* kb = reinterpret_cast<const __half*>(K_Buf);
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(kb + loc * stride_ks + kvh * stride_kh + d4));
      const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
      const float2 kf0 = __half22float2(kh2[0]);
      const float2 kf1 = __half22float2(kh2[1]);
      kf[0] = kf0.x; kf[1] = kf0.y; kf[2] = kf1.x; kf[3] = kf1.y;
    } else {
      const uint8_t* kb = reinterpret_cast<const uint8_t*>(K_Buf);
      const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(kb + loc * stride_ks + kvh * stride_kh + d4));
      kf[0] = decode_fp8_e5m2(raw4 & 0xFFu) * k_descale;
      kf[1] = decode_fp8_e5m2((raw4 >> 8) & 0xFFu) * k_descale;
      kf[2] = decode_fp8_e5m2((raw4 >> 16) & 0xFFu) * k_descale;
      kf[3] = decode_fp8_e5m2((raw4 >> 24) & 0xFFu) * k_descale;
    }

    float scores[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        float dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                    q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const int h = kvh * group + g;
        if (dist < extent) {
          dot += __half2float(__ldg(Bias + q_row * stride_bt + h * stride_bh + dist));
        }
        scores[g] = dot;
      }
    }

    if constexpr (!IS_FP8_E5M2) {
      const __half* vb = reinterpret_cast<const __half*>(V_Buf);
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(vb + loc * stride_vs + kvh * stride_vh + d4));
      const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
      const float2 vf0 = __half22float2(vh2[0]);
      const float2 vf1 = __half22float2(vh2[1]);
      vf[0] = vf0.x; vf[1] = vf0.y; vf[2] = vf1.x; vf[3] = vf1.y;
    } else {
      const uint8_t* vb = reinterpret_cast<const uint8_t*>(V_Buf);
      const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(vb + loc * stride_vs + kvh * stride_vh + d4));
      vf[0] = decode_fp8_e5m2(raw4 & 0xFFu) * v_descale;
      vf[1] = decode_fp8_e5m2((raw4 >> 8) & 0xFFu) * v_descale;
      vf[2] = decode_fp8_e5m2((raw4 >> 16) & 0xFFu) * v_descale;
      vf[3] = decode_fp8_e5m2((raw4 >> 24) & 0xFFu) * v_descale;
    }

#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        const float s = scores[g];
        const float m_new = fmaxf(m_g[g], s);
        const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
        const float p = __expf(s - m_new);
        l_g[g] = l_g[g] * alpha + p;
        m_g[g] = m_new;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
        }
      }
    }
  }

  if constexpr (!IS_DECODE) {
    if (split == 0) {
      for (int j = 0; j <= qi; ++j) {
        const int dist = qi - j;
        if (window >= 0 && dist > window) continue;
        const int64_t ext_row = q_start + j;
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(K_Ext + ext_row * stride_kt_ext + kvh * stride_kh_ext + d4));
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const float2 kf0 = __half22float2(kh2[0]);
        const float2 kf1 = __half22float2(kh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};

        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(V_Ext + ext_row * stride_vt_ext + kvh * stride_vh_ext + d4));
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 vf0 = __half22float2(vh2[0]);
        const float2 vf1 = __half22float2(vh2[1]);
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            float dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                        q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const int h = kvh * group + g;
            if (dist < extent) {
              dot += __half2float(__ldg(Bias + q_row * stride_bt + h * stride_bh + dist));
            }
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
            }
          }
        }
      }
    }
  }

  for (int g = 0; g < group; ++g) {
    const int h = kvh * group + g;
    const int64_t slot = (q_row * heads + h) * splits + split;
    *reinterpret_cast<float4*>(Mid_O + slot * kAttnD + d4) =
        make_float4(o_g[g][0], o_g[g][1], o_g[g][2], o_g[g][3]);
    if (lane == 0) {
      Mid_ML[slot * 2 + 0] = m_g[g];
      Mid_ML[slot * 2 + 1] = l_g[g];
    }
  }
}

__global__ void __launch_bounds__(128) rel_split_kv_reduce_gatesink_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_ML,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sinks,
    __half* __restrict__ Y,
    int64_t stride_gt,
    int64_t stride_st,
    int heads,
    int splits) {
  const int64_t q_row = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x;

  const int64_t base_slot = (q_row * heads + h) * splits;
  float m_acc = -FLT_MAX;
  float l_acc = 0.0f;
  float o_acc = 0.0f;

  for (int s = 0; s < splits; ++s) {
    const float ms = Mid_ML[(base_slot + s) * 2 + 0];
    const float ls = Mid_ML[(base_slot + s) * 2 + 1];
    if (ls <= 0.0f) continue;
    const float ov = Mid_O[(base_slot + s) * kAttnD + d];
    const float m_new = fmaxf(m_acc, ms);
    const float alpha = (m_acc <= -1e30f) ? 0.0f : __expf(m_acc - m_new);
    const float beta = __expf(ms - m_new);
    l_acc = l_acc * alpha + ls * beta;
    o_acc = o_acc * alpha + ov * beta;
    m_acc = m_new;
  }

  float val = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
  const float lse = (l_acc > 0.0f) ? (m_acc + logf(l_acc)) : -FLT_MAX;
  const float gate = __half2float(__ldg(Gate + q_row * stride_gt + h * kAttnD + d));
  const float sink = __half2float(__ldg(Sinks + q_row * stride_st + h));
  val = val * fast_sigmoid(gate) * fast_sigmoid(lse - sink);
  Y[(q_row * heads + h) * kAttnD + d] = __float2half_rn(val);
}

// ============================================================================
// C++ PyBind Entrypoints
// ============================================================================
void inkling2_topk8_logsigmoid(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    double route_scale) {
  const at::cuda::OptionalCUDAGuard guard(device_of(logits));
  const int M = logits.size(0);
  if (M == 0) return;
  const int E = logits.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  topk8_logsigmoid_kernel<<<M, 32, 0, stream>>>(
      logits.data_ptr<float>(),
      bias.has_value() ? bias->data_ptr<float>() : nullptr,
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      static_cast<float>(route_scale),
      E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_moe_forward(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w13_scale,
    c10::optional<torch::Tensor> w13_amax,
    c10::optional<torch::Tensor> w13_denom,
    torch::Tensor w2,
    torch::Tensor w2_scale,
    c10::optional<torch::Tensor> w2_amax,
    c10::optional<torch::Tensor> w2_denom,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor out_accum_buf,
    torch::Tensor sorted_routes_buf,
    torch::Tensor tile_experts_buf,
    torch::Tensor total_tiles_buf,
    torch::Tensor out,
    int64_t start_expert,
    double gate_cap,
    double up_cap,
    int64_t decode_max_tokens) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int M = x.size(0);
  if (M == 0) return;

  const int H = x.size(1);
  const int num_local = w13.size(0);
  const int N_w13 = w13.size(1);
  const int I = N_w13 >> 1;
  const int top_k = topk_ids.size(1);
  const int total_routes = M * top_k;
  const bool is_nvfp4 = w13_amax.has_value();

  auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      out_accum_buf.data_ptr<float>(), 0, static_cast<size_t>(M) * H * sizeof(float), stream));

  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  __half* inter_ptr = reinterpret_cast<__half*>(inter_buf.data_ptr<at::Half>());
  const uint8_t* w13_ptr = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  const uint8_t* s13_ptr = reinterpret_cast<const uint8_t*>(w13_scale.data_ptr());
  const uint8_t* w2_ptr = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  const uint8_t* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());

  if (M <= decode_max_tokens) {
    const int max_tiles = (total_routes + kDecodeGroupM - 1) / kDecodeGroupM + num_local;
    moe_sort_local_kernel<kDecodeGroupM><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        sorted_routes_buf.data_ptr<int32_t>(),
        tile_experts_buf.data_ptr<int32_t>(),
        total_tiles_buf.data_ptr<int32_t>(),
        total_routes,
        static_cast<int>(start_expert),
        num_local,
        max_tiles);

    const dim3 g13((I + 7) / 8, max_tiles);
    const dim3 g2((H + 15) / 16, max_tiles);
    const size_t smem13 = static_cast<size_t>(kDecodeGroupM) * H * sizeof(__half);
    const size_t smem2 = static_cast<size_t>(kDecodeGroupM) * I * sizeof(__half);

    if (is_nvfp4) {
      moe_grouped4_w13_swiglu_kernel<true><<<g13, 256, smem13, stream>>>(
          x_ptr, w13_ptr, s13_ptr, w13_amax->data_ptr<float>(), w13_denom->data_ptr<float>(),
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), inter_ptr,
          H, I, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      moe_grouped4_w2_atomic_kernel<true><<<g2, 256, smem2, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, w2_amax->data_ptr<float>(), w2_denom->data_ptr<float>(),
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), out_accum_buf.data_ptr<float>(), H, I, top_k);
    } else {
      moe_grouped4_w13_swiglu_kernel<false><<<g13, 256, smem13, stream>>>(
          x_ptr, w13_ptr, s13_ptr, nullptr, nullptr,
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), inter_ptr,
          H, I, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      moe_grouped4_w2_atomic_kernel<false><<<g2, 256, smem2, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, nullptr, nullptr,
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), out_accum_buf.data_ptr<float>(), H, I, top_k);
    }
  } else {
    const int max_tiles = (total_routes + kPrefillBM - 1) / kPrefillBM + num_local;
    moe_sort_local_kernel<kPrefillBM><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        sorted_routes_buf.data_ptr<int32_t>(),
        tile_experts_buf.data_ptr<int32_t>(),
        total_tiles_buf.data_ptr<int32_t>(),
        total_routes,
        static_cast<int>(start_expert),
        num_local,
        max_tiles);

    const dim3 g13((N_w13 + kPrefillBN - 1) / kPrefillBN, max_tiles);
    const dim3 g2((H + kPrefillBN - 1) / kPrefillBN, max_tiles);
    if (is_nvfp4) {
      moe_hmma_grouped_kernel<true, true><<<g13, 128, 0, stream>>>(
          x_ptr, w13_ptr, s13_ptr, w13_amax->data_ptr<float>(), w13_denom->data_ptr<float>(),
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), inter_ptr,
          N_w13, H, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      moe_hmma_grouped_kernel<true, false><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, w2_amax->data_ptr<float>(), w2_denom->data_ptr<float>(),
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          out_accum_buf.data_ptr<float>(), H, I, top_k, 0.0f, 0.0f);
    } else {
      moe_hmma_grouped_kernel<false, true><<<g13, 128, 0, stream>>>(
          x_ptr, w13_ptr, s13_ptr, nullptr, nullptr,
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), inter_ptr,
          N_w13, H, top_k, static_cast<float>(gate_cap), static_cast<float>(up_cap));
      moe_hmma_grouped_kernel<false, false><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, s2_ptr, nullptr, nullptr,
          sorted_routes_buf.data_ptr<int32_t>(), tile_experts_buf.data_ptr<int32_t>(),
          total_tiles_buf.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
          out_accum_buf.data_ptr<float>(), H, I, top_k, 0.0f, 0.0f);
    }
  }

  const int64_t total_out = static_cast<int64_t>(M) * H;
  const int blocks = (total_out / 4 + 255) / 256;
  cast_f32_to_f16_kernel<<<blocks, 256, 0, stream>>>(
      out_accum_buf.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      total_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_sconv_forward(
    torch::Tensor x,
    torch::Tensor w,
    c10::optional<torch::Tensor> dyn,
    torch::Tensor cache,
    c10::optional<torch::Tensor> verify_win,
    torch::Tensor req_slots,
    c10::optional<torch::Tensor> qo_indptr,
    c10::optional<torch::Tensor> seq_idx_map,
    torch::Tensor y,
    int64_t mode,
    int64_t head_dim,
    int64_t verify_width) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int rows = x.size(0);
  if (rows == 0) return;
  const int D = x.size(1);
  const bool is_dyn = dyn.has_value();
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((D + 255) / 256, rows);

  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* w_ptr = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  const __half* d_ptr = is_dyn ? reinterpret_cast<const __half*>(dyn->data_ptr<at::Half>()) : nullptr;
  __half* c_ptr = reinterpret_cast<__half*>(cache.data_ptr<at::Half>());
  __half* v_ptr = verify_win.has_value() ? reinterpret_cast<__half*>(verify_win->data_ptr<at::Half>()) : nullptr;
  const int64_t* rs_ptr = req_slots.data_ptr<int64_t>();
  const int32_t* qo_ptr = qo_indptr.has_value() ? qo_indptr->data_ptr<int32_t>() : nullptr;
  const int32_t* sm_ptr = seq_idx_map.has_value() ? seq_idx_map->data_ptr<int32_t>() : nullptr;
  __half* y_ptr = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

  if (mode == 0) {
    if (is_dyn) {
      sconv4_forward_kernel<true, 0><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, d_ptr, c_ptr, nullptr, rs_ptr, nullptr, nullptr, y_ptr, rows, D, head_dim, 1);
    } else {
      sconv4_forward_kernel<false, 0><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, nullptr, c_ptr, nullptr, rs_ptr, nullptr, nullptr, y_ptr, rows, D, head_dim, 1);
    }
  } else if (mode == 1) {
    if (is_dyn) {
      sconv4_forward_kernel<true, 1><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, d_ptr, c_ptr, nullptr, rs_ptr, qo_ptr, sm_ptr, y_ptr, rows, D, head_dim, 1);
    } else {
      sconv4_forward_kernel<false, 1><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, nullptr, c_ptr, nullptr, rs_ptr, qo_ptr, sm_ptr, y_ptr, rows, D, head_dim, 1);
    }
    const int batch = req_slots.size(0);
    const dim3 ugrid((D + 255) / 256, batch);
    sconv4_update_extend_cache_kernel<<<ugrid, 256, 0, stream>>>(
        x_ptr, c_ptr, rs_ptr, qo_ptr, batch, D);
  } else {
    if (is_dyn) {
      sconv4_forward_kernel<true, 2><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, d_ptr, c_ptr, v_ptr, rs_ptr, nullptr, nullptr, y_ptr, rows, D, head_dim, verify_width);
    } else {
      sconv4_forward_kernel<false, 2><<<grid, 256, 0, stream>>>(
          x_ptr, w_ptr, nullptr, c_ptr, v_ptr, rs_ptr, nullptr, nullptr, y_ptr, rows, D, head_dim, verify_width);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_sconv_commit_verify(
    torch::Tensor all_cache,
    torch::Tensor all_verify_win,
    torch::Tensor req_slots,
    torch::Tensor commit_lens) {
  const at::cuda::OptionalCUDAGuard guard(device_of(all_cache));
  const int bs = commit_lens.size(0);
  if (bs == 0) return;
  const int num_streams = all_cache.size(0);
  const int max_slots = all_cache.size(1);
  const int D = all_cache.size(3);
  const int verify_width = all_verify_win.size(2);
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((3 * D + 255) / 256, bs, num_streams);
  sconv4_commit_verify_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__half*>(all_cache.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(all_verify_win.data_ptr<at::Half>()),
      req_slots.data_ptr<int64_t>(),
      commit_lens.data_ptr<int32_t>(),
      num_streams,
      max_slots,
      verify_width,
      D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_rel_extend_attn(
    torch::Tensor q,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor rel_bias,
    torch::Tensor gate,
    torch::Tensor sinks,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor y,
    int64_t max_extend_len,
    double scaling,
    int64_t window,
    double k_descale,
    double v_descale) {
  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const int tokens = q.size(0);
  if (tokens == 0) return;
  const int heads = q.size(1);
  const int kv_heads = k_ext.size(1);
  const int group = heads / kv_heads;
  const int batch = qo_indptr.size(0) - 1;
  const int extent = rel_bias.size(2);
  const int num_m_blocks = (static_cast<int>(max_extend_len) + kAttnBM - 1) / kAttnBM;
  if (num_m_blocks <= 0 || batch <= 0) return;

  const bool is_fp8 = (k_buf.scalar_type() == at::ScalarType::Float8_e5m2 ||
                       k_buf.scalar_type() == at::ScalarType::Byte);
  const dim3 grid(num_m_blocks, heads, batch);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = static_cast<float>(scaling * 1.4426950408889634);

  if (!is_fp8) {
    rel_extend_flash_gatesink_kernel<false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        k_buf.data_ptr(),
        v_buf.data_ptr(),
        reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        rel_bias.stride(0), rel_bias.stride(1),
        gate.stride(0), sinks.stride(0),
        heads, group, static_cast<int>(window), extent, scale_log2,
        static_cast<float>(k_descale), static_cast<float>(v_descale));
  } else {
    rel_extend_flash_gatesink_kernel<true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        k_buf.data_ptr(),
        v_buf.data_ptr(),
        reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        rel_bias.stride(0), rel_bias.stride(1),
        gate.stride(0), sinks.stride(0),
        heads, group, static_cast<int>(window), extent, scale_log2,
        static_cast<float>(k_descale), static_cast<float>(v_descale));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_rel_split_kv_attn(
    torch::Tensor q,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor rel_bias,
    torch::Tensor gate,
    torch::Tensor sinks,
    c10::optional<torch::Tensor> qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor mid_o,
    torch::Tensor mid_ml,
    torch::Tensor y,
    int64_t max_extend_len,
    double scaling,
    bool is_decode,
    int64_t window,
    double k_descale,
    double v_descale) {
  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const int tokens = q.size(0);
  if (tokens == 0) return;
  const int heads = q.size(1);
  const int kv_heads = k_ext.size(1);
  const int group = heads / kv_heads;
  const int batch = is_decode ? tokens : (qo_indptr->size(0) - 1);
  const int splits = mid_o.size(2);
  const int extent = rel_bias.size(2);
  const bool is_fp8 = (k_buf.scalar_type() == at::ScalarType::Float8_e5m2 ||
                       k_buf.scalar_type() == at::ScalarType::Byte);

  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 g1(splits, batch * kv_heads, is_decode ? 1 : static_cast<int>(max_extend_len));

  if (is_decode) {
    if (!is_fp8) {
      rel_split_kv_stage1_kernel<true, false><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          nullptr, kv_indptr.data_ptr(), kv_indices.data_ptr(), false, kv_indptr.scalar_type() == at::ScalarType::Long, kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
          v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
          v_buf.stride(0), v_buf.stride(1), rel_bias.stride(0), rel_bias.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    } else {
      rel_split_kv_stage1_kernel<true, true><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          nullptr, kv_indptr.data_ptr(), kv_indices.data_ptr(), false, kv_indptr.scalar_type() == at::ScalarType::Long, kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
          v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
          v_buf.stride(0), v_buf.stride(1), rel_bias.stride(0), rel_bias.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    }
  } else {
    if (!is_fp8) {
      rel_split_kv_stage1_kernel<false, false><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(), qo_indptr->scalar_type() == at::ScalarType::Long, kv_indptr.scalar_type() == at::ScalarType::Long, kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
          v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
          v_buf.stride(0), v_buf.stride(1), rel_bias.stride(0), rel_bias.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    } else {
      rel_split_kv_stage1_kernel<false, true><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(rel_bias.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(), qo_indptr->scalar_type() == at::ScalarType::Long, kv_indptr.scalar_type() == at::ScalarType::Long, kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
          v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
          v_buf.stride(0), v_buf.stride(1), rel_bias.stride(0), rel_bias.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    }
  }

  const dim3 g2(heads, tokens);
  rel_split_kv_reduce_gatesink_kernel<<<g2, 128, 0, stream>>>(
      mid_o.data_ptr<float>(),
      mid_ml.data_ptr<float>(),
      reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
      gate.stride(0),
      sinks.stride(0),
      heads,
      splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_inkling2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk8_logsigmoid", &sm70_inkling2::inkling2_topk8_logsigmoid);
  m.def("moe_forward", &sm70_inkling2::inkling2_moe_forward);
  m.def("sconv_forward", &sm70_inkling2::inkling2_sconv_forward);
  m.def("sconv_commit_verify", &sm70_inkling2::inkling2_sconv_commit_verify);
  m.def("rel_extend_attn", &sm70_inkling2::inkling2_rel_extend_attn);
  m.def("rel_split_kv_attn", &sm70_inkling2::inkling2_rel_split_kv_attn);
}
