#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nc {
namespace {

// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) Fused Primitives for Mistral 5 / NemoChonk:
//   1. wide_residual_write_read_rmsnorm : fused 3-stream write + 1 or 2 reads + RMSNorm (FP32 accum)
//   2. clamped_relu2_f16                : vectorized relu(scale * tanh(x / scale))^2
//   3. rmsnorm_gated_mamba2_f16         : grouped RMSNorm(x * silu(z)) (norm_before_gate=False)
//   4. gdp_decode_3hh                   : register-resident 3-Householder GDP decode (D_k=128, D_v=64)
//   5. gdp_verify_3hh                   : register-resident 3-Householder GDP MTP target_verify
//   6. indexer_k_norm_write_f16         : fused LayerNorm(128) + scatter into dsa_index_k_buffer
//   7. indexer_paged_logits_f16         : direct paged NoPE 4-head ReLU-weighted MQA logits
//   8. indexer_short_topk               : device-side fast-path [0..len-1, -1..] for len <= topk

#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>


__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x <= 20.0f) ? log1pf(__expf(x)) : x;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Clean block sum for 256 threads (8 warps)
__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < 8) ? smem[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  return smem[0];
}

// ============================================================================
// 1. Fused Wide Residual Write + 1 or 2 Reads + RMSNorm
//    streams: [M, 3 * H] (FP16 or FP32)
//    H must be divisible by 256 (e.g. 3072 -> 12 elems/thread, 5632 -> 22 elems/thread)
// ============================================================================
// Use explicit overload for StreamT conversion (since __half -> float needs __half2float)
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }
template <typename T> __device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }

__device__ __forceinline__ void load4_half_to_f32(const __half* p, float out[4]) {
  const uint2 v = *reinterpret_cast<const uint2*>(p);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
  out[0] = __low2float(h0);
  out[1] = __high2float(h0);
  out[2] = __low2float(h1);
  out[3] = __high2float(h1);
}

__device__ __forceinline__ void store4_f32_to_half(__half* p, const float in[4]) {
  const __half2 h0 = __halves2half2(__float2half_rn(in[0]), __float2half_rn(in[1]));
  const __half2 h1 = __halves2half2(__float2half_rn(in[2]), __float2half_rn(in[3]));
  *reinterpret_cast<uint2*>(p) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1));
}

template <typename StreamT>
__device__ __forceinline__ void load4_stream(const StreamT* p, float out[4]);
template <>
__device__ __forceinline__ void load4_stream<__half>(const __half* p, float out[4]) {
  load4_half_to_f32(p, out);
}
template <>
__device__ __forceinline__ void load4_stream<float>(const float* p, float out[4]) {
  const float4 v = *reinterpret_cast<const float4*>(p);
  out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <typename StreamT>
__device__ __forceinline__ void store4_stream_round(StreamT* p, float v[4]);
template <>
__device__ __forceinline__ void store4_stream_round<__half>(__half* p, float v[4]) {
  const __half2 h0 = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
  const __half2 h1 = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
  *reinterpret_cast<uint2*>(p) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1));
  v[0] = __low2float(h0);
  v[1] = __high2float(h0);
  v[2] = __low2float(h1);
  v[3] = __high2float(h1);
}
template <>
__device__ __forceinline__ void store4_stream_round<float>(float* p, float v[4]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

// Vectorized 4-elem/iter (uint2 for FP16, float4 for FP32) fused wide residual + RMSNorm
template <typename StreamT, bool DO_WRITE, bool HAS_EXTRA, bool DO_READ2>
__global__ void __launch_bounds__(256) wide_res_kernel(
    StreamT* __restrict__ streams,
    const __half* __restrict__ update,
    const __half* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1,
    const __half* __restrict__ norm_w1,
    __half* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __half* __restrict__ norm_w2,
    __half* __restrict__ out2,
    int M,
    int H,
    float eps1,
    float eps2,
    float max_forget) {
  const int tok = blockIdx.x;
  if (tok >= M) return;
  const int tid = threadIdx.x;

  __shared__ float s_reduce1[8];
  __shared__ float s_reduce2[8];
  __shared__ float s_w[3];
  __shared__ float s_ret[3];
  __shared__ float s_r1[3];
  __shared__ float s_r2[3];

  if (tid < 3) {
    if constexpr (DO_WRITE) {
      s_w[tid] = 2.0f * fast_sigmoid(write_logit[tid]);
      s_ret[tid] = 1.0f - max_forget * fast_sigmoid(-retention_logit[tid]);
    }
    s_r1[tid] = fast_sigmoid(read_logit1[tid]);
    if constexpr (DO_READ2) {
      s_r2[tid] = fast_sigmoid(read_logit2[tid]);
    }
  }
  __syncthreads();

  const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
  const float ret0 = s_ret[0], ret1 = s_ret[1], ret2 = s_ret[2];
  const float r1_0 = s_r1[0], r1_1 = s_r1[1], r1_2 = s_r1[2];
  const float r2_0 = s_r2[0], r2_1 = s_r2[1], r2_2 = s_r2[2];

  StreamT* st_row = streams + static_cast<int64_t>(tok) * (3 * H);
  const __half* u_row = DO_WRITE ? (update + static_cast<int64_t>(tok) * H) : nullptr;
  const __half* eu_row = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(tok) * H) : nullptr;

  const int H4 = H >> 2;
  float sq1 = 0.0f;
  float sq2 = 0.0f;
  for (int c4 = tid; c4 < H4; c4 += 256) {
    const int c = c4 << 2;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if constexpr (DO_WRITE) {
      float u[4];
      load4_half_to_f32(u_row + c, u);
      u0 = u[0]; u1 = u[1]; u2 = u[2]; u3 = u[3];
      if constexpr (HAS_EXTRA) {
        float eu[4];
        load4_half_to_f32(eu_row + c, eu);
        u0 += eu[0]; u1 += eu[1]; u2 += eu[2]; u3 += eu[3];
      }
    }
    float x0[4], x1[4], x2[4];
    load4_stream<StreamT>(st_row + 0 * H + c, x0);
    load4_stream<StreamT>(st_row + 1 * H + c, x1);
    load4_stream<StreamT>(st_row + 2 * H + c, x2);
    if constexpr (DO_WRITE) {
      x0[0] = x0[0] * ret0 + u0 * w0; x0[1] = x0[1] * ret0 + u1 * w0;
      x0[2] = x0[2] * ret0 + u2 * w0; x0[3] = x0[3] * ret0 + u3 * w0;
      x1[0] = x1[0] * ret1 + u0 * w1; x1[1] = x1[1] * ret1 + u1 * w1;
      x1[2] = x1[2] * ret1 + u2 * w1; x1[3] = x1[3] * ret1 + u3 * w1;
      x2[0] = x2[0] * ret2 + u0 * w2; x2[1] = x2[1] * ret2 + u1 * w2;
      x2[2] = x2[2] * ret2 + u2 * w2; x2[3] = x2[3] * ret2 + u3 * w2;
      store4_stream_round<StreamT>(st_row + 0 * H + c, x0);
      store4_stream_round<StreamT>(st_row + 1 * H + c, x1);
      store4_stream_round<StreamT>(st_row + 2 * H + c, x2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float m1 = x0[j] * r1_0 + x1[j] * r1_1 + x2[j] * r1_2;
      sq1 += m1 * m1;
      if constexpr (DO_READ2) {
        const float m2 = x0[j] * r2_0 + x1[j] * r2_1 + x2[j] * r2_2;
        sq2 += m2 * m2;
      }
    }
  }

  const float sum1 = block_reduce_sum_256(sq1, s_reduce1);
  const float inv_rms1 = rsqrtf(sum1 / static_cast<float>(H) + eps1);

  float inv_rms2 = 0.0f;
  if constexpr (DO_READ2) {
    const float sum2 = block_reduce_sum_256(sq2, s_reduce2);
    inv_rms2 = rsqrtf(sum2 / static_cast<float>(H) + eps2);
  }

  __half* o1_row = out1 + static_cast<int64_t>(tok) * H;
  __half* o2_row = DO_READ2 ? (out2 + static_cast<int64_t>(tok) * H) : nullptr;
  for (int c4 = tid; c4 < H4; c4 += 256) {
    const int c = c4 << 2;
    float x0[4], x1[4], x2[4];
    load4_stream<StreamT>(st_row + 0 * H + c, x0);
    load4_stream<StreamT>(st_row + 1 * H + c, x1);
    load4_stream<StreamT>(st_row + 2 * H + c, x2);
    float nw1[4], y1[4];
    load4_half_to_f32(norm_w1 + c, nw1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float m1 = x0[j] * r1_0 + x1[j] * r1_1 + x2[j] * r1_2;
      y1[j] = m1 * inv_rms1 * nw1[j];
    }
    store4_f32_to_half(o1_row + c, y1);
    if constexpr (DO_READ2) {
      float nw2[4], y2[4];
      load4_half_to_f32(norm_w2 + c, nw2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float m2 = x0[j] * r2_0 + x1[j] * r2_1 + x2[j] * r2_2;
        y2[j] = m2 * inv_rms2 * nw2[j];
      }
      store4_f32_to_half(o2_row + c, y2);
    }
  }
}


// Specialized H==3072 wide residual kernel: 384 threads x 8 elems (uint4 = 16B) = 3072 in ONE pass!
// Zero loop, zero register spills, single sync-pair for both norms (~1.96x faster on SM70!).
__device__ __forceinline__ void load8_half_to_f32(const __half* p, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
  const __half2 h2 = *reinterpret_cast<const __half2*>(&v.z);
  const __half2 h3 = *reinterpret_cast<const __half2*>(&v.w);
  out[0] = __low2float(h0); out[1] = __high2float(h0);
  out[2] = __low2float(h1); out[3] = __high2float(h1);
  out[4] = __low2float(h2); out[5] = __high2float(h2);
  out[6] = __low2float(h3); out[7] = __high2float(h3);
}
__device__ __forceinline__ void store8_f32_to_half(__half* p, const float in[8]) {
  const __half2 h0 = __halves2half2(__float2half_rn(in[0]), __float2half_rn(in[1]));
  const __half2 h1 = __halves2half2(__float2half_rn(in[2]), __float2half_rn(in[3]));
  const __half2 h2 = __halves2half2(__float2half_rn(in[4]), __float2half_rn(in[5]));
  const __half2 h3 = __halves2half2(__float2half_rn(in[6]), __float2half_rn(in[7]));
  *reinterpret_cast<uint4*>(p) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}
template <typename StreamT>
__device__ __forceinline__ void load8_stream(const StreamT* p, float out[8]);
template <>
__device__ __forceinline__ void load8_stream<__half>(const __half* p, float out[8]) {
  load8_half_to_f32(p, out);
}
template <>
__device__ __forceinline__ void load8_stream<float>(const float* p, float out[8]) {
  const float4 v0 = *reinterpret_cast<const float4*>(p);
  const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
  out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
  out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}
template <typename StreamT>
__device__ __forceinline__ void store8_stream_round(StreamT* p, float v[8]);
template <>
__device__ __forceinline__ void store8_stream_round<__half>(__half* p, float v[8]) {
  const __half2 h0 = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
  const __half2 h1 = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
  const __half2 h2 = __halves2half2(__float2half_rn(v[4]), __float2half_rn(v[5]));
  const __half2 h3 = __halves2half2(__float2half_rn(v[6]), __float2half_rn(v[7]));
  *reinterpret_cast<uint4*>(p) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  v[0] = __low2float(h0); v[1] = __high2float(h0);
  v[2] = __low2float(h1); v[3] = __high2float(h1);
  v[4] = __low2float(h2); v[5] = __high2float(h2);
  v[6] = __low2float(h3); v[7] = __high2float(h3);
}
template <>
__device__ __forceinline__ void store8_stream_round<float>(float* p, float v[8]) {
  *reinterpret_cast<float4*>(p)     = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

template <typename StreamT, bool DO_WRITE, bool HAS_EXTRA, bool DO_READ2>
__global__ void __launch_bounds__(384, 2) wide_res_3072_kernel(
    StreamT* __restrict__ streams,
    const __half* __restrict__ update,
    const __half* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1,
    const __half* __restrict__ norm_w1,
    __half* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __half* __restrict__ norm_w2,
    __half* __restrict__ out2,
    int M,
    float eps1,
    float eps2,
    float max_forget) {
  const int tok = blockIdx.x;
  if (tok >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = tid * 8;

  __shared__ float s_w[3], s_ret[3], s_r1[3], s_r2[3];
  __shared__ float s_red1[12], s_red2[12];
  if (tid < 3) {
    if constexpr (DO_WRITE) {
      s_w[tid] = 2.0f * fast_sigmoid(write_logit[tid]);
      s_ret[tid] = 1.0f - max_forget * fast_sigmoid(-retention_logit[tid]);
    }
    s_r1[tid] = fast_sigmoid(read_logit1[tid]);
    if constexpr (DO_READ2) s_r2[tid] = fast_sigmoid(read_logit2[tid]);
  }
  __syncthreads();

  StreamT* st_row = streams + static_cast<int64_t>(tok) * (3 * 3072);
  float x0[8], x1[8], x2[8];
  load8_stream<StreamT>(st_row + 0 * 3072 + c, x0);
  load8_stream<StreamT>(st_row + 1 * 3072 + c, x1);
  load8_stream<StreamT>(st_row + 2 * 3072 + c, x2);

  if constexpr (DO_WRITE) {
    float u[8];
    load8_half_to_f32(update + static_cast<int64_t>(tok) * 3072 + c, u);
    if constexpr (HAS_EXTRA) {
      float eu[8];
      load8_half_to_f32(extra_update + static_cast<int64_t>(tok) * 3072 + c, eu);
#pragma unroll
      for (int j = 0; j < 8; ++j) u[j] += eu[j];
    }
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
    const float ret0 = s_ret[0], ret1 = s_ret[1], ret2 = s_ret[2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x0[j] = fmaf(x0[j], ret0, u[j] * w0);
      x1[j] = fmaf(x1[j], ret1, u[j] * w1);
      x2[j] = fmaf(x2[j], ret2, u[j] * w2);
    }
    store8_stream_round<StreamT>(st_row + 0 * 3072 + c, x0);
    store8_stream_round<StreamT>(st_row + 1 * 3072 + c, x1);
    store8_stream_round<StreamT>(st_row + 2 * 3072 + c, x2);
  }

  const float r1_0 = s_r1[0], r1_1 = s_r1[1], r1_2 = s_r1[2];
  float m1[8], sq1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    m1[j] = x0[j] * r1_0 + x1[j] * r1_1 + x2[j] * r1_2;
    sq1 = fmaf(m1[j], m1[j], sq1);
  }
  float m2[8], sq2 = 0.0f;
  if constexpr (DO_READ2) {
    const float r2_0 = s_r2[0], r2_1 = s_r2[1], r2_2 = s_r2[2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      m2[j] = x0[j] * r2_0 + x1[j] * r2_1 + x2[j] * r2_2;
      sq2 = fmaf(m2[j], m2[j], sq2);
    }
  }

  sq1 = warp_sum(sq1);
  if constexpr (DO_READ2) sq2 = warp_sum(sq2);
  if (lane == 0) {
    s_red1[warp] = sq1;
    if constexpr (DO_READ2) s_red2[warp] = sq2;
  }
  __syncthreads();
  if (warp == 0) {
    float v1 = warp_sum((lane < 12) ? s_red1[lane] : 0.0f);
    if (lane == 0) s_red1[0] = v1;
    if constexpr (DO_READ2) {
      float v2 = warp_sum((lane < 12) ? s_red2[lane] : 0.0f);
      if (lane == 0) s_red2[0] = v2;
    }
  }
  __syncthreads();

  const float inv1 = rsqrtf(s_red1[0] * (1.0f / 3072.0f) + eps1);
  float nw1[8];
  load8_half_to_f32(norm_w1 + c, nw1);
#pragma unroll
  for (int j = 0; j < 8; ++j) m1[j] = m1[j] * inv1 * nw1[j];
  store8_f32_to_half(out1 + static_cast<int64_t>(tok) * 3072 + c, m1);

  if constexpr (DO_READ2) {
    const float inv2 = rsqrtf(s_red2[0] * (1.0f / 3072.0f) + eps2);
    float nw2[8];
    load8_half_to_f32(norm_w2 + c, nw2);
#pragma unroll
    for (int j = 0; j < 8; ++j) m2[j] = m2[j] * inv2 * nw2[j];
    store8_f32_to_half(out2 + static_cast<int64_t>(tok) * 3072 + c, m2);
  }
}

// ============================================================================
// 2. Vectorized Clamped Squared-ReLU (FP16 -> FP16)
// ============================================================================
__global__ void __launch_bounds__(256) clamped_relu2_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int64_t n2,
    float scale,
    float inv_scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n2) return;
  const __half2 h = reinterpret_cast<const __half2*>(x)[idx];
  const float a = __low2float(h);
  const float b = __high2float(h);
  float oa = 0.0f, ob = 0.0f;
  if (a > 0.0f) { const float ca = scale * tanhf(a * inv_scale); oa = ca * ca; }
  if (b > 0.0f) { const float cb = scale * tanhf(b * inv_scale); ob = cb * cb; }
  reinterpret_cast<__half2*>(out)[idx] = __halves2half2(__float2half_rn(oa), __float2half_rn(ob));
}

// ============================================================================
// 3. Grouped RMSNormGated (norm_before_gate=False, activation="silu", group=64)
//    out = RMSNorm(x * silu(z)) * w
//    1 warp per (token, head) -> 32 threads x 2 elems = 64 elems, zero syncthreads!
// ============================================================================
__global__ void __launch_bounds__(256) rmsnorm_gated_mamba2_64_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ z,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M,
    int num_heads,
    int64_t x_stride_tok,
    int64_t z_stride_tok,
    float eps) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total_groups = M * num_heads;
  if (warp_global >= total_groups) return;

  const int tok = warp_global / num_heads;
  const int head = warp_global - tok * num_heads;
  const int col = head * 64 + lane * 2;

  const __half2 xh = *reinterpret_cast<const __half2*>(x + static_cast<int64_t>(tok) * x_stride_tok + col);
  const __half2 zh = *reinterpret_cast<const __half2*>(z + static_cast<int64_t>(tok) * z_stride_tok + col);
  const __half2 wh = *reinterpret_cast<const __half2*>(w + col);

  const float z0 = __low2float(zh);
  const float z1 = __high2float(zh);
  const float y0 = __low2float(xh) * (z0 * fast_sigmoid(z0));
  const float y1 = __high2float(xh) * (z1 * fast_sigmoid(z1));

  const float sum_sq = warp_sum(y0 * y0 + y1 * y1);
  const float inv_rms = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);

  *reinterpret_cast<__half2*>(out + static_cast<int64_t>(tok) * (num_heads * 64) + col) =
      __halves2half2(
          __float2half_rn(y0 * inv_rms * __low2float(wh)),
          __float2half_rn(y1 * inv_rms * __high2float(wh)));
}

// ============================================================================
// 4 & 5. Register-Resident 3-Householder Gated Delta Product (GDP)
//        D_k = 128, D_v = 64, num_householder = 3
//        Supports BOTH decode (K_steps=1) AND MTP target_verify (K_steps=draft_token_num)
//        64 threads/CTA (2 warps), 8 V-rows/CTA (4 V-rows/warp, 16 floats/thread in regs!)
//        Grid: (8 * local_heads, B) -> 48 CTAs at B=1, 768 CTAs at B=16!
// ============================================================================
template <typename StateT, typename IdxT, bool IS_VERIFY>
__global__ void __launch_bounds__(64, 8) gdp_3hh_recurrent_kernel(
    const __half* __restrict__ mixed_qkv,  // [B * K_steps, q_dim + k_dim + v_dim]
    const __half* __restrict__ decay_ptr,  // [B * K_steps, H]
    const __half* __restrict__ beta_ptr,   // [B * K_steps, H * 3]
    const float* __restrict__ A_log,       // [H]
    const float* __restrict__ dt_bias,     // [H]
    StateT* __restrict__ ssm_states,       // [slots, H, 64, 128]
    StateT* __restrict__ inter_ssm,        // [B, K_steps, H, 64, 128] (IS_VERIFY only, may be null)
    __half* __restrict__ out_ptr,          // [B * K_steps, H, 64]
    const IdxT* __restrict__ cache_indices,// [B]
    const IdxT* __restrict__ inter_indices,// [B] (optional)
    int B,
    int H,
    int K_steps,
    int64_t stride_qkv,
    int64_t stride_decay,
    int64_t stride_beta,
    float scale,
    bool has_lower_bound,
    float lower_bound,
    bool disable_state_update) {
  const int vblk_head = blockIdx.x;  // 0..(8*H - 1)
  const int seq = blockIdx.y;        // 0..(B - 1)
  if (seq >= B) return;

  const int head = vblk_head >> 3;   // 0..(H - 1)
  const int vblk = vblk_head & 7;    // 0..7 -> 8 V-rows starting at vblk*8
  const int warp = threadIdx.x >> 5; // 0..1
  const int lane = threadIdx.x & 31; // 0..31 -> k = lane*4 .. lane*4+3
  const int v0 = vblk * 8 + warp * 4;
  const int k0 = lane * 4;

  const int64_t slot = static_cast<int64_t>(cache_indices[seq]);
  if (slot < 0) {
    if (lane < 4) {
      for (int t = 0; t < K_steps; ++t) {
        const int tok = seq * K_steps + t;
        out_ptr[(static_cast<int64_t>(tok) * H + head) * 64 + v0 + lane] = __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int q_dim = H * 128;
  const int k_dim = H * 3 * 128;

  // Load state S[4][4] (4 V-rows x 4 K-cols per lane) ONCE from HBM2!
  const int64_t state_head_off = (slot * H + head) * (64 * 128);
  StateT* state_base = ssm_states + state_head_off;

  float S[4][4];
#pragma unroll
  for (int vi = 0; vi < 4; ++vi) {
    const StateT* row = state_base + (v0 + vi) * 128 + k0;
    if constexpr (sizeof(StateT) == 4) {
      const float4 fv = *reinterpret_cast<const float4*>(row);
      S[vi][0] = fv.x; S[vi][1] = fv.y; S[vi][2] = fv.z; S[vi][3] = fv.w;
    } else {
      const uint2 hv = *reinterpret_cast<const uint2*>(row);
      const __half2 h0 = *reinterpret_cast<const __half2*>(&hv.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&hv.y);
      S[vi][0] = __low2float(h0); S[vi][1] = __high2float(h0);
      S[vi][2] = __low2float(h1); S[vi][3] = __high2float(h1);
    }
  }

  const float neg_exp_a = -__expf(A_log[head]);
  const float bias_h = dt_bias[head];

  for (int t = 0; t < K_steps; ++t) {
    const int tok = seq * K_steps + t;
    const __half* qkv_tok = mixed_qkv + static_cast<int64_t>(tok) * stride_qkv;
    const __half* q_tok = qkv_tok + head * 128;
    const __half* k_tok = qkv_tok + q_dim + head * (3 * 128);
    const __half* v_tok = qkv_tok + q_dim + k_dim + head * (3 * 64);

    // 1. Decay applied ONCE before the 3 Householder steps
    const float dec_raw = __half2float(decay_ptr[static_cast<int64_t>(tok) * stride_decay + head]);
    float g = neg_exp_a * softplus_f32(dec_raw + bias_h);
    if (has_lower_bound && g < lower_bound) g = lower_bound;
    const float alpha = __expf(g);

#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      S[vi][0] *= alpha; S[vi][1] *= alpha; S[vi][2] *= alpha; S[vi][3] *= alpha;
    }

    // 2. Three sequential Householder delta-rule updates 100% IN REGISTERS!
    const __half* beta_h = beta_ptr + static_cast<int64_t>(tok) * stride_beta + head * 3;
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
      const uint2 kh = *reinterpret_cast<const uint2*>(k_tok + hh * 128 + k0);
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&kh.x);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&kh.y);
      float kr0 = __low2float(kh0), kr1 = __high2float(kh0);
      float kr2 = __low2float(kh1), kr3 = __high2float(kh1);

      const float k_sq = warp_sum(kr0 * kr0 + kr1 * kr1 + kr2 * kr2 + kr3 * kr3);
      const float k_inv = rsqrtf(k_sq + 1e-6f);
      kr0 *= k_inv; kr1 *= k_inv; kr2 *= k_inv; kr3 *= k_inv;

      const float b_r = fast_sigmoid(__half2float(beta_h[hh]));
      const uint2 vh = *reinterpret_cast<const uint2*>(v_tok + hh * 64 + v0);
      const __half2 vh0 = *reinterpret_cast<const __half2*>(&vh.x);
      const __half2 vh1 = *reinterpret_cast<const __half2*>(&vh.y);
      float vr[4] = {__low2float(vh0), __high2float(vh0), __low2float(vh1), __high2float(vh1)};

#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const float pred = warp_sum(S[vi][0] * kr0 + S[vi][1] * kr1 + S[vi][2] * kr2 + S[vi][3] * kr3);
        const float delta = b_r * (vr[vi] - pred);
        S[vi][0] += delta * kr0;
        S[vi][1] += delta * kr1;
        S[vi][2] += delta * kr2;
        S[vi][3] += delta * kr3;
      }
    }

    // 3. Readout with L2-normalized scaled Q AFTER all 3 Householder updates
    const uint2 qh = *reinterpret_cast<const uint2*>(q_tok + k0);
    const __half2 qh0 = *reinterpret_cast<const __half2*>(&qh.x);
    const __half2 qh1 = *reinterpret_cast<const __half2*>(&qh.y);
    float qr0 = __low2float(qh0), qr1 = __high2float(qh0);
    float qr2 = __low2float(qh1), qr3 = __high2float(qh1);
    const float q_sq = warp_sum(qr0 * qr0 + qr1 * qr1 + qr2 * qr2 + qr3 * qr3);
    const float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
    qr0 *= q_inv; qr1 *= q_inv; qr2 *= q_inv; qr3 *= q_inv;

    __half* o_base = out_ptr + (static_cast<int64_t>(tok) * H + head) * 64 + v0;
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      const float o_val = warp_sum(S[vi][0] * qr0 + S[vi][1] * qr1 + S[vi][2] * qr2 + S[vi][3] * qr3);
      if (lane == 0) {
        o_base[vi] = __float2half_rn(o_val);
      }
    }

    // 4. For target_verify: snapshot intermediate state for rollback
    if constexpr (IS_VERIFY) {
      if (inter_ssm != nullptr) {
        const int64_t islot = (inter_indices != nullptr) ? static_cast<int64_t>(inter_indices[seq]) : static_cast<int64_t>(seq);
        if (islot >= 0) {
        StateT* dst = inter_ssm + ((islot * K_steps + t) * H + head) * (64 * 128);
#pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
          StateT* drow = dst + (v0 + vi) * 128 + k0;
          if constexpr (sizeof(StateT) == 4) {
            *reinterpret_cast<float4*>(drow) = make_float4(S[vi][0], S[vi][1], S[vi][2], S[vi][3]);
          } else {
            __half2 h0 = __halves2half2(__float2half_rn(S[vi][0]), __float2half_rn(S[vi][1]));
            __half2 h1 = __halves2half2(__float2half_rn(S[vi][2]), __float2half_rn(S[vi][3]));
            *reinterpret_cast<uint2*>(drow) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1));
          }
        }
        }
      }
    }
  }

  // Write final state back to HBM2 ONCE (for decode, or verify when state update enabled)
  if (!disable_state_update) {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      StateT* row = state_base + (v0 + vi) * 128 + k0;
      if constexpr (sizeof(StateT) == 4) {
        *reinterpret_cast<float4*>(row) = make_float4(S[vi][0], S[vi][1], S[vi][2], S[vi][3]);
      } else {
        __half2 h0 = __halves2half2(__float2half_rn(S[vi][0]), __float2half_rn(S[vi][1]));
        __half2 h1 = __halves2half2(__float2half_rn(S[vi][2]), __float2half_rn(S[vi][3]));
        *reinterpret_cast<uint2*>(row) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  }
}

// ============================================================================
// 6. Fused Indexer K LayerNorm(128) + Cache Scatter (100% CUDA-graph safe!)
//    1 warp per token (32 lanes x 4 elems = 128 elems)
// ============================================================================
template <typename IdxT>
__global__ void __launch_bounds__(256) indexer_k_norm_write_f16_kernel(
    const __half* __restrict__ k_raw,      // [M, 128]
    const __half* __restrict__ ln_w,       // [128]
    const __half* __restrict__ ln_b,       // [128]
    const IdxT* __restrict__ out_loc,      // [M]
    __half* __restrict__ k_cache,          // [capacity, 1, 128]
    int M,
    int k_stride,
    float eps) {
  const int tok = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tok >= M) return;
  const int64_t slot = static_cast<int64_t>(out_loc[tok]);
  if (slot < 0) return;

  const int c = lane * 4;
  const uint2 kv = *reinterpret_cast<const uint2*>(k_raw + static_cast<int64_t>(tok) * k_stride + c);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&kv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&kv.y);
  float x0 = __low2float(h0), x1 = __high2float(h0);
  float x2 = __low2float(h1), x3 = __high2float(h1);

  const float mean = warp_sum(x0 + x1 + x2 + x3) * (1.0f / 128.0f);
  x0 -= mean; x1 -= mean; x2 -= mean; x3 -= mean;
  const float var = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f);
  const float rstd = rsqrtf(var + eps);

  const uint2 wv = *reinterpret_cast<const uint2*>(ln_w + c);
  const uint2 bv = *reinterpret_cast<const uint2*>(ln_b + c);
  const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x), w1 = *reinterpret_cast<const __half2*>(&wv.y);
  const __half2 b0 = *reinterpret_cast<const __half2*>(&bv.x), b1 = *reinterpret_cast<const __half2*>(&bv.y);

  const __half2 o0 = __halves2half2(
      __float2half_rn(x0 * rstd * __low2float(w0) + __low2float(b0)),
      __float2half_rn(x1 * rstd * __high2float(w0) + __high2float(b0)));
  const __half2 o1 = __halves2half2(
      __float2half_rn(x2 * rstd * __low2float(w1) + __low2float(b1)),
      __float2half_rn(x3 * rstd * __high2float(w1) + __high2float(b1)));
  *reinterpret_cast<uint2*>(k_cache + slot * 128 + c) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&o0),
      *reinterpret_cast<const uint32_t*>(&o1));
}

// ============================================================================
// 7. Paged NoPE 4-Head ReLU-Weighted DSA Indexer Logits (100% CUDA-graph safe!)
//    Computes logits[r, j] = sum_{h=0..3} w[r, h] * scale * ReLU(dot(q[r, h], k_cache[slot(r, j)]))
//    for j in [0, seq_len[r]), -inf for j >= seq_len[r].
//    Grid: ((max_len + 7) / 8, num_rows), Block: 256 (8 warps, 1 key token per warp!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) indexer_paged_logits_4h128_kernel(
    const __half* __restrict__ q,          // [R, 4, 128]
    const __half* __restrict__ w,          // [R, 4]
    const __half* __restrict__ k_cache,    // [cap, 1, 128]
    const int32_t* __restrict__ req_to_tok,// [max_reqs, max_ctx]
    const int32_t* __restrict__ row_req,   // [R]
    const int32_t* __restrict__ seq_lens,  // [R]
    float* __restrict__ logits,            // [R, max_len]
    int R,
    int max_len,
    int64_t req_table_stride,
    float weights_scale) {
  const int r = blockIdx.y;
  if (r >= R) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.x * 8 + warp;
  if (j >= max_len) return;

  const int slen = seq_lens[r];
  if (j >= slen) {
    if (lane == 0) logits[static_cast<int64_t>(r) * max_len + j] = -FLT_MAX;
    return;
  }

  const int req_idx = row_req[r];
  const int32_t slot = req_to_tok[static_cast<int64_t>(req_idx) * req_table_stride + j];
  const int c = lane * 4;

  // Load K[slot, c..c+3] once (4 floats)
  const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_cache + static_cast<int64_t>(slot) * 128 + c));
  const __half2 kh0 = *reinterpret_cast<const __half2*>(&kv.x);
  const __half2 kh1 = *reinterpret_cast<const __half2*>(&kv.y);
  const float k0 = __low2float(kh0), k1 = __high2float(kh0);
  const float k2 = __low2float(kh1), k3 = __high2float(kh1);

  const __half* q_row = q + static_cast<int64_t>(r) * (4 * 128);
  const __half* w_row = w + static_cast<int64_t>(r) * 4;

  float score = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row + h * 128 + c));
    const __half2 qh0 = *reinterpret_cast<const __half2*>(&qv.x);
    const __half2 qh1 = *reinterpret_cast<const __half2*>(&qv.y);
    const float dot = warp_sum(
        __low2float(qh0) * k0 + __high2float(qh0) * k1 +
        __low2float(qh1) * k2 + __high2float(qh1) * k3);
    if (lane == 0 && dot > 0.0f) {
      score += (__half2float(w_row[h]) * weights_scale) * dot;
    }
  }
  if (lane == 0) {
    logits[static_cast<int64_t>(r) * max_len + j] = score;
  }
}

// Fast CUDA-graph-safe dense topk fill when seq_len <= topk:
// writes [0, 1, ..., seq_len[r]-1, -1, ..., -1] directly!
__global__ void __launch_bounds__(256) indexer_short_topk_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_topk,
    int R,
    int topk) {
  const int r = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R || j >= topk) return;
  const int slen = seq_lens[r];
  out_topk[static_cast<int64_t>(r) * topk + j] = (j < slen) ? j : -1;
}

// ============================================================================
// Host Entrypoints
// ============================================================================









// Graph-safe persistent grid-stride 4H x 128D NoPE indexer scorer.
// Exits immediately in ~2 us for any row with seq_len <= topk (short context)!
__global__ void __launch_bounds__(128, 4) indexer_paged_logits_4h128_graph_kernel(
    const __half* __restrict__ q_ptr,          // [rows, 4, 128]
    const __half* __restrict__ w_ptr,          // [rows, 4]
    const __half* __restrict__ k_cache,        // [pool_slots, 128]
    const int32_t* __restrict__ req_to_tok,    // [max_reqs, max_ctx]
    const int32_t* __restrict__ row_req_idx,   // [rows]
    const int32_t* __restrict__ seq_lens,      // [rows]
    float* __restrict__ logits_out,            // [rows, out_stride]
    int rows,
    int max_ctx,
    int out_stride,
    int topk,
    float weights_scale) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int len = seq_lens[row];
  if (len <= topk) return;  // Short-context fast exit (~2 us)!

  const int req_id = row_req_idx[row];
  if (req_id < 0) return;

  const int warp = threadIdx.x >> 5;  // 0..3 -> 4 keys per warp step
  const int lane = threadIdx.x & 31;  // 0..31 -> d = lane*4 .. lane*4+3
  const int d0 = lane * 4;

  float q0[4], q1[4], q2[4], q3[4];
  const __half* qb = q_ptr + static_cast<int64_t>(row) * 512;
  {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(qb + 0 * 128 + d0));
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    q0[0] = __low2float(h0); q0[1] = __high2float(h0); q0[2] = __low2float(h1); q0[3] = __high2float(h1);
  }
  {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(qb + 1 * 128 + d0));
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    q1[0] = __low2float(h0); q1[1] = __high2float(h0); q1[2] = __low2float(h1); q1[3] = __high2float(h1);
  }
  {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(qb + 2 * 128 + d0));
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    q2[0] = __low2float(h0); q2[1] = __high2float(h0); q2[2] = __low2float(h1); q2[3] = __high2float(h1);
  }
  {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(qb + 3 * 128 + d0));
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    q3[0] = __low2float(h0); q3[1] = __high2float(h0); q3[2] = __low2float(h1); q3[3] = __high2float(h1);
  }

  const __half* wb = w_ptr + static_cast<int64_t>(row) * 4;
  const float w0 = __half2float(__ldg(wb + 0)) * weights_scale;
  const float w1 = __half2float(__ldg(wb + 1)) * weights_scale;
  const float w2 = __half2float(__ldg(wb + 2)) * weights_scale;
  const float w3 = __half2float(__ldg(wb + 3)) * weights_scale;

  const int32_t* tok_row = req_to_tok + static_cast<int64_t>(req_id) * max_ctx;
  float* out_row = logits_out + static_cast<int64_t>(row) * out_stride;
  const int lim = (len < out_stride) ? len : out_stride;

  for (int k_pos = blockIdx.x * 4 + warp; k_pos < lim; k_pos += gridDim.x * 4) {
    const int slot = __ldg(tok_row + k_pos);
    float score = -INFINITY;
    if (slot >= 0) {
      const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + static_cast<int64_t>(slot) * 128 + d0));
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
      const float k0 = __low2float(kh0), k1 = __high2float(kh0);
      const float k2 = __low2float(kh1), k3 = __high2float(kh1);

      float d_0 = warp_sum(q0[0] * k0 + q0[1] * k1 + q0[2] * k2 + q0[3] * k3);
      float d_1 = warp_sum(q1[0] * k0 + q1[1] * k1 + q1[2] * k2 + q1[3] * k3);
      float d_2 = warp_sum(q2[0] * k0 + q2[1] * k1 + q2[2] * k2 + q2[3] * k3);
      float d_3 = warp_sum(q3[0] * k0 + q3[1] * k1 + q3[2] * k2 + q3[3] * k3);
      score = fmaxf(d_0, 0.0f) * w0 + fmaxf(d_1, 0.0f) * w1
            + fmaxf(d_2, 0.0f) * w2 + fmaxf(d_3, 0.0f) * w3;
    }
    if (lane == 0) out_row[k_pos] = score;
  }
}



// ============================================================================
// 9. Exact FP16 Small-N Linear (e.g. w_decay_beta [24, 3072], wk [132, 3072])
//    1 CTA (256 thr = 8 warps) per (n, m_tile of kBM=8), uint4 loads, FP32 acc.
// ============================================================================
template <int kBM>
__global__ void __launch_bounds__(256, 4) small_n_linear_f16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int n = blockIdx.x;
  const int m0 = blockIdx.y * kBM;
  const int m_cnt = min(kBM, M - m0);
  if (n >= N || m_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_u4 = K >> 3;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
  const uint4* x_u4_base = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0) * K);

  float acc[kBM];
#pragma unroll
  for (int m = 0; m < kBM; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 256) {
    const uint4 wv = __ldg(w_u4 + ku);
    const __half2 wh0 = *reinterpret_cast<const __half2*>(&wv.x);
    const __half2 wh1 = *reinterpret_cast<const __half2*>(&wv.y);
    const __half2 wh2 = *reinterpret_cast<const __half2*>(&wv.z);
    const __half2 wh3 = *reinterpret_cast<const __half2*>(&wv.w);
    const float2 wf0 = __half22float2(wh0);
    const float2 wf1 = __half22float2(wh1);
    const float2 wf2 = __half22float2(wh2);
    const float2 wf3 = __half22float2(wh3);
#pragma unroll
    for (int m = 0; m < kBM; ++m) {
      if (m < m_cnt) {
        const uint4 xv = __ldg(x_u4_base + static_cast<int64_t>(m) * k_u4 + ku);
        const float2 xf0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 xf1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 xf2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 xf3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, acc[m]));
        acc[m] = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, acc[m]));
        acc[m] = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, acc[m]));
        acc[m] = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]));
      }
    }
  }

  __shared__ float s_red[kBM][8];
#pragma unroll
  for (int m = 0; m < kBM; ++m) {
    if (m < m_cnt) {
      float s = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
      if (lane == 0) s_red[m][warp] = s;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m_cnt) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[lane][w];
    Y[static_cast<int64_t>(m0 + lane) * N + n] = __float2half_rn(tot);
  }
}




// ============================================================================
// 8. Fused 4-Head FP16 ReLU + Weighted Sum -> FP32 Logits (DSA Prefill Indexer)
//    dots: [4, C, S] FP16 contiguous, w: [C, 4] FP32 contiguous -> out: [C, S] FP32
//    Eliminates 3 full [4, C, S] FP32 temporary passes (6x less HBM traffic!)
// ============================================================================
__global__ void __launch_bounds__(256) indexer_relu_weighted_sum_4h_kernel(
    const __half* __restrict__ dots,
    const float* __restrict__ w,
    float* __restrict__ out,
    int C,
    int S) {
  const int c = blockIdx.y;
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C || s >= S) return;
  const int64_t cs = static_cast<int64_t>(C) * S;
  const int64_t off = static_cast<int64_t>(c) * S + s;
  const float* wc = w + static_cast<int64_t>(c) * 4;
  float acc = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float d = __half2float(dots[h * cs + off]);
    if (d > 0.0f) acc = fmaf(d, wc[h], acc);
  }
  out[off] = acc;
}



// ============================================================================
// 9. Native Volta (SM70) HMMA 3-Householder GDP Prefill Kernels (K=128, V=64, BT=64)
//    - sm70_chunk_kkt_solve_k128  : HMMA k@k^T + exact FP32 SMEM triangular solve (~5.6x faster!)
//    - sm70_chunk_delta_h_k128_v64: Pipelined HMMA register-resident recurrence (~2.1x faster!)
//    - sm70_chunk_fwd_o_hh3_k128_v64: hh=3-aware HMMA output skipping 2/3 zero q (~8.8x faster!)
// ============================================================================
#define SM70_GDP_HMMA_RR(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define SM70_GDP_HMMA_RC(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

template <typename IdxT>
__global__ void __launch_bounds__(256, 2) sm70_chunk_kkt_solve_k128_kernel(
    const __half* __restrict__ k_ptr,
    const float* __restrict__ g_ptr,
    const float* __restrict__ beta_ptr,
    __half* __restrict__ A_out_ptr,
    const IdxT* __restrict__ cu_seqlens,
    const IdxT* __restrict__ chunk_indices,
    int H, int Hg) {
  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_hk = i_h / (H / Hg);
  const int i_n = static_cast<int>(chunk_indices[i_tg * 2 + 0]);
  const int i_t = static_cast<int>(chunk_indices[i_tg * 2 + 1]);

  const int bos = static_cast<int>(cu_seqlens[i_n]);
  const int eos = static_cast<int>(cu_seqlens[i_n + 1]);
  const int T = eos - bos;
  const int c0 = i_t * 64;
  if (c0 >= T) return;
  const int clen = (c0 + 64 <= T) ? 64 : (T - c0);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;

  __shared__ __align__(16) union {
    __half k[64][136];
    float tmp[6][16][17];
  } sm_u;
  __shared__ __align__(16) float sm_A[64][65];
  __shared__ float sm_g[64];
  __shared__ float sm_b[64];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_a = static_cast<int64_t>(H) * 64;
  const __half* k_base = k_ptr + static_cast<int64_t>(bos + c0) * stride_k + i_hk * 128;
  const float*  g_base = g_ptr + static_cast<int64_t>(bos + c0) * H + i_h;
  const float*  b_base = beta_ptr + static_cast<int64_t>(bos + c0) * H + i_h;
  __half* a_base = A_out_ptr + static_cast<int64_t>(bos + c0) * stride_a + i_h * 64;

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    *reinterpret_cast<uint4*>(&sm_u.k[r][c]) = (r < clen)
        ? __ldg(reinterpret_cast<const uint4*>(k_base + static_cast<int64_t>(r) * stride_k + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 64) {
    sm_g[tid] = (tid < clen) ? __ldg(g_base + static_cast<int64_t>(tid) * H) : 0.0f;
    sm_b[tid] = (tid < clen) ? __ldg(b_base + static_cast<int64_t>(tid) * H) : 0.0f;
  }
  __syncthreads();

  const int col_base = wn * 32 + qp * 8 + lc0;
  float acc[2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[mb][i] = 0.0f;

  if (!(wn == 1 && wm < 2)) {
    const int k_row_b = wn * 32 + qp * 8 + rA;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 4) {
      const uint2 b = *reinterpret_cast<const uint2*>(&sm_u.k[k_row_b][kk]);
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        const uint2 a = *reinterpret_cast<const uint2*>(&sm_u.k[wm * 16 + mb * 8 + rA][kk]);
        SM70_GDP_HMMA_RC(acc[mb], a.x, a.y, b.x, b.y);
      }
    }
  }

  auto eval_a = [&](float v, int r, int c) -> float {
    if (r > c && r < clen && c < clen) {
      return v * __expf(fminf(sm_g[r] - sm_g[c], 0.0f)) * sm_b[r];
    }
    return 0.0f;
  };
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int r0 = wm * 16 + mb * 8 + lr0;
    const int r1 = wm * 16 + mb * 8 + lr1;
    sm_A[r0][col_base + 0] = eval_a(acc[mb][0], r0, col_base + 0);
    sm_A[r0][col_base + 1] = eval_a(acc[mb][1], r0, col_base + 1);
    sm_A[r1][col_base + 0] = eval_a(acc[mb][2], r1, col_base + 0);
    sm_A[r1][col_base + 1] = eval_a(acc[mb][3], r1, col_base + 1);
    sm_A[r0][col_base + 4] = eval_a(acc[mb][4], r0, col_base + 4);
    sm_A[r0][col_base + 5] = eval_a(acc[mb][5], r0, col_base + 5);
    sm_A[r1][col_base + 4] = eval_a(acc[mb][6], r1, col_base + 4);
    sm_A[r1][col_base + 5] = eval_a(acc[mb][7], r1, col_base + 5);
  }
  __syncthreads();

  if (tid < 64) {
    const int blk = tid >> 4;
    const int c_loc = tid & 15;
    const int base = blk * 16;
    const int c = base + c_loc;
    sm_u.tmp[blk][c_loc][c_loc] = 1.0f;
    sm_A[c][c] = 1.0f;
    for (int r_loc = c_loc + 1; r_loc < 16; ++r_loc) {
      const int r = base + r_loc;
      float s = -sm_A[r][c];
      for (int j = c_loc + 1; j < r_loc; ++j) s = fmaf(-sm_A[r][base + j], sm_u.tmp[blk][j][c_loc], s);
      sm_u.tmp[blk][r_loc][c_loc] = s;
    }
  }
  __syncthreads();
  if (tid < 64) {
    const int blk = tid >> 4;
    const int c_loc = tid & 15;
    const int base = blk * 16;
    const int c = base + c_loc;
    for (int r_loc = c_loc + 1; r_loc < 16; ++r_loc) sm_A[base + r_loc][c] = sm_u.tmp[blk][r_loc][c_loc];
  }
  __syncthreads();

  const int br = tid >> 4;
  const int bc = tid & 15;
  {
    float t10 = 0.f, t21 = 0.f, t32 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      t10 = fmaf(sm_A[16 + br][16 + k], sm_A[16 + k][0  + bc], t10);
      t21 = fmaf(sm_A[32 + br][32 + k], sm_A[32 + k][16 + bc], t21);
      t32 = fmaf(sm_A[48 + br][48 + k], sm_A[48 + k][32 + bc], t32);
    }
    sm_u.tmp[0][br][bc] = -t10;
    sm_u.tmp[1][br][bc] = -t21;
    sm_u.tmp[2][br][bc] = -t32;
  }
  __syncthreads();
  float r_ai10 = 0.f, r_ai21 = 0.f, r_ai32 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    r_ai10 = fmaf(sm_u.tmp[0][br][k], sm_A[0  + k][0  + bc], r_ai10);
    r_ai21 = fmaf(sm_u.tmp[1][br][k], sm_A[16 + k][16 + bc], r_ai21);
    r_ai32 = fmaf(sm_u.tmp[2][br][k], sm_A[32 + k][32 + bc], r_ai32);
  }
  sm_u.tmp[3][br][bc] = r_ai10;
  sm_u.tmp[4][br][bc] = r_ai21;
  sm_u.tmp[5][br][bc] = r_ai32;
  __syncthreads();

  {
    float s20 = 0.f, s31 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      s20 = fmaf(sm_A[32 + br][0  + k], sm_A[0  + k][0  + bc], s20);
      s20 = fmaf(sm_A[32 + br][16 + k], sm_u.tmp[3][k][bc],    s20);
      s31 = fmaf(sm_A[48 + br][16 + k], sm_A[16 + k][16 + bc], s31);
      s31 = fmaf(sm_A[48 + br][32 + k], sm_u.tmp[4][k][bc],    s31);
    }
    sm_u.tmp[0][br][bc] = -s20;
    sm_u.tmp[1][br][bc] = -s31;
  }
  __syncthreads();
  float r_ai20 = 0.f, r_ai31 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    r_ai20 = fmaf(sm_A[32 + br][32 + k], sm_u.tmp[0][k][bc], r_ai20);
    r_ai31 = fmaf(sm_A[48 + br][48 + k], sm_u.tmp[1][k][bc], r_ai31);
  }
  sm_u.tmp[2][br][bc] = r_ai20;
  __syncthreads();

  {
    float s30 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      s30 = fmaf(sm_A[48 + br][0  + k], sm_A[0 + k][0 + bc], s30);
      s30 = fmaf(sm_A[48 + br][16 + k], sm_u.tmp[3][k][bc],  s30);
      s30 = fmaf(sm_A[48 + br][32 + k], sm_u.tmp[2][k][bc],  s30);
    }
    sm_u.tmp[0][br][bc] = -s30;
  }
  __syncthreads();
  float r_ai30 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) r_ai30 = fmaf(sm_A[48 + br][48 + k], sm_u.tmp[0][k][bc], r_ai30);

  sm_A[16 + br][0  + bc] = r_ai10;
  sm_A[32 + br][16 + bc] = r_ai21;
  sm_A[48 + br][32 + bc] = r_ai32;
  sm_A[32 + br][0  + bc] = r_ai20;
  sm_A[48 + br][16 + bc] = r_ai31;
  sm_A[48 + br][0  + bc] = r_ai30;
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 3;
    const int c = (idx & 7) * 8;
    if (r < clen) {
      __half h[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) h[j] = __float2half_rn(sm_A[r][c + j]);
      *reinterpret_cast<uint4*>(a_base + static_cast<int64_t>(r) * stride_a + c) = *reinterpret_cast<const uint4*>(h);
    }
  }
}

template <typename StateT, typename IdxT>
__global__ void __launch_bounds__(256, 2) sm70_chunk_delta_h_k128_v64_kernel(
    const __half* __restrict__ k_ptr,
    const __half* __restrict__ w_ptr,
    const __half* __restrict__ u_ptr,
    const float* __restrict__ g_ptr,
    __half* __restrict__ h_out_ptr,
    __half* __restrict__ v_new_ptr,
    StateT* __restrict__ init_state_ptr,
    const int32_t* __restrict__ state_indices,
    const IdxT* __restrict__ cu_seqlens,
    const IdxT* __restrict__ chunk_offsets,
    int H, int Hg) {
  const int i_v = blockIdx.x;
  const int v_base = i_v * 8;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh % H;
  const int i_hk = i_h / (H / Hg);

  const int bos = static_cast<int>(cu_seqlens[i_n]);
  const int eos = static_cast<int>(cu_seqlens[i_n + 1]);
  const int T = eos - bos;
  if (T <= 0) return;
  const int NT = (T + 63) >> 6;
  const int boh = static_cast<int>(chunk_offsets[i_n]);
  const int64_t slot = static_cast<int64_t>(state_indices[i_n]);

  const int tid = threadIdx.x;        // 0..255 (8 warps = 2 warps/sub-core!)
  const int warp = tid >> 5;          // 0..7
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;

  const int warp_half = warp >> 2;    // 0 or 1
  const int warp_k = warp & 3;        // 0..3
  const int k_base = warp_k * 32 + qp * 8 + lc0;
  float h_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  StateT* s_base = (slot >= 0) ? (init_state_ptr + ((slot * H + i_h) * 64 + v_base) * 128) : nullptr;
  if (warp_half == 0 && s_base != nullptr) {
    auto load_s = [&](int vr, int kc) -> float {
      if constexpr (sizeof(StateT) == 4) return s_base[vr * 128 + kc];
      else return __half2float(s_base[vr * 128 + kc]);
    };
    h_reg[0] = load_s(lr0, k_base + 0); h_reg[1] = load_s(lr0, k_base + 1);
    h_reg[2] = load_s(lr1, k_base + 0); h_reg[3] = load_s(lr1, k_base + 1);
    h_reg[4] = load_s(lr0, k_base + 4); h_reg[5] = load_s(lr0, k_base + 5);
    h_reg[6] = load_s(lr1, k_base + 4); h_reg[7] = load_s(lr1, k_base + 5);
  }

  __shared__ __align__(16) __half sm_wk[64][136];
  __shared__ __align__(16) __half sm_h[8][136];
  __shared__ __align__(16) float sm_vpart[4][64][9];
  __shared__ __align__(16) float sm_dh[8][132];
  __shared__ __align__(16) __half sm_vg[8][72];
  __shared__ float sm_g[64];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_w = static_cast<int64_t>(H) * 128;
  const int64_t stride_v = static_cast<int64_t>(H) * 64;
  const int64_t stride_h = static_cast<int64_t>(H) * 64 * 128;

  const __half* k_seq = k_ptr + static_cast<int64_t>(bos) * stride_k + i_hk * 128;
  const __half* w_seq = w_ptr + static_cast<int64_t>(bos) * stride_w + i_h * 128;
  const __half* u_seq = u_ptr + static_cast<int64_t>(bos) * stride_v + i_h * 64 + v_base;
  __half* vn_seq = v_new_ptr + static_cast<int64_t>(bos) * stride_v + i_h * 64 + v_base;
  const float* g_seq = g_ptr + static_cast<int64_t>(bos) * H + i_h;
  __half* h_seq = h_out_ptr + (static_cast<int64_t>(boh) * H + i_h) * (64 * 128) + v_base * 128;

  const int ld_r0 = tid >> 4;         // 0..15 (16 rows per iter -> 4 iters for 64 rows!)
  const int ld_c  = (tid & 15) * 8;   // 0..120 step 8
  const int r_v = tid >> 2;           // 0..63
  const int c_v = (tid & 3) * 2;      // 0, 2, 4, 6

  uint4 pref[4];
  {
    const int clen0 = (64 <= T) ? 64 : T;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + ld_r0;
      pref[it] = (r < clen0)
          ? __ldg(reinterpret_cast<const uint4*>(w_seq + static_cast<int64_t>(r) * stride_w + ld_c))
          : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  for (int i_t = 0; i_t < NT; ++i_t) {
    const int t0 = i_t * 64;
    const int clen = (t0 + 64 <= T) ? 64 : (T - t0);

    if (warp_half == 0) {
      *reinterpret_cast<__half2*>(&sm_h[lr0][k_base + 0]) = __halves2half2(__float2half_rn(h_reg[0]), __float2half_rn(h_reg[1]));
      *reinterpret_cast<__half2*>(&sm_h[lr0][k_base + 4]) = __halves2half2(__float2half_rn(h_reg[4]), __float2half_rn(h_reg[5]));
      *reinterpret_cast<__half2*>(&sm_h[lr1][k_base + 0]) = __halves2half2(__float2half_rn(h_reg[2]), __float2half_rn(h_reg[3]));
      *reinterpret_cast<__half2*>(&sm_h[lr1][k_base + 4]) = __halves2half2(__float2half_rn(h_reg[6]), __float2half_rn(h_reg[7]));
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      *reinterpret_cast<uint4*>(&sm_wk[it * 16 + ld_r0][ld_c]) = pref[it];
    }
    if (tid < 64) {
      sm_g[tid] = (tid < clen) ? __ldg(g_seq + static_cast<int64_t>(t0 + tid) * H) : 0.0f;
    }
    __syncthreads();

    if (tid < 128) {
      __half* hc = h_seq + static_cast<int64_t>(i_t) * stride_h;
      const int hr = tid >> 4;
      const int hc_col = (tid & 15) * 8;
      *reinterpret_cast<uint4*>(hc + hr * 128 + hc_col) = *reinterpret_cast<const uint4*>(&sm_h[hr][hc_col]);
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + ld_r0;
      pref[it] = (r < clen)
          ? __ldg(reinterpret_cast<const uint4*>(k_seq + static_cast<int64_t>(t0 + r) * stride_k + ld_c))
          : make_uint4(0u, 0u, 0u, 0u);
    }

    // 8 warps = 2 M-halves x 4 K-quarters -> only 8 HMMAs/warp!
    float acc_v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int w_row = warp_half * 32 + qp * 8 + rA;
    const int kk0 = warp_k * 32;
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(&sm_wk[w_row][kk0 + kk]);
      const uint2 b = *reinterpret_cast<const uint2*>(&sm_h[rA][kk0 + kk]);
      SM70_GDP_HMMA_RC(acc_v, a.x, a.y, b.x, b.y);
    }
    const int vr0 = warp_half * 32 + qp * 8 + lr0;
    const int vr1 = warp_half * 32 + qp * 8 + lr1;
    sm_vpart[warp_k][vr0][lc0 + 0] = acc_v[0]; sm_vpart[warp_k][vr0][lc0 + 1] = acc_v[1];
    sm_vpart[warp_k][vr1][lc0 + 0] = acc_v[2]; sm_vpart[warp_k][vr1][lc0 + 1] = acc_v[3];
    sm_vpart[warp_k][vr0][lc0 + 4] = acc_v[4]; sm_vpart[warp_k][vr0][lc0 + 5] = acc_v[5];
    sm_vpart[warp_k][vr1][lc0 + 4] = acc_v[6]; sm_vpart[warp_k][vr1][lc0 + 5] = acc_v[7];
    __syncthreads();

    const float g_last = sm_g[clen - 1];
    float vn0 = 0.f, vn1 = 0.f;
    if (r_v < clen) {
      const __half2 u0 = __ldg(reinterpret_cast<const __half2*>(u_seq + static_cast<int64_t>(t0 + r_v) * stride_v + c_v));
      vn0 = __low2float(u0)  - ((sm_vpart[0][r_v][c_v + 0] + sm_vpart[1][r_v][c_v + 0]) + (sm_vpart[2][r_v][c_v + 0] + sm_vpart[3][r_v][c_v + 0]));
      vn1 = __high2float(u0) - ((sm_vpart[0][r_v][c_v + 1] + sm_vpart[1][r_v][c_v + 1]) + (sm_vpart[2][r_v][c_v + 1] + sm_vpart[3][r_v][c_v + 1]));
      *reinterpret_cast<__half2*>(vn_seq + static_cast<int64_t>(t0 + r_v) * stride_v + c_v) =
          __halves2half2(__float2half_rn(vn0), __float2half_rn(vn1));
      const float gate = __expf(fminf(g_last - sm_g[r_v], 0.0f));
      vn0 *= gate; vn1 *= gate;
    }
    sm_vg[c_v + 0][r_v] = __float2half_rn(vn0);
    sm_vg[c_v + 1][r_v] = __float2half_rn(vn1);

    if (warp_half == 0) {
      const float decay_h = __expf(g_last);
#pragma unroll
      for (int i = 0; i < 8; ++i) h_reg[i] *= decay_h;
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      *reinterpret_cast<uint4*>(&sm_wk[it * 16 + ld_r0][ld_c]) = pref[it];
    }
    __syncthreads();

    if (i_t + 1 < NT) {
      const int nt0 = (i_t + 1) * 64;
      const int nclen = (nt0 + 64 <= T) ? 64 : (T - nt0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = it * 16 + ld_r0;
        pref[it] = (r < nclen)
            ? __ldg(reinterpret_cast<const uint4*>(w_seq + static_cast<int64_t>(nt0 + r) * stride_w + ld_c))
            : make_uint4(0u, 0u, 0u, 0u);
      }
    }

    // 8 warps = 2 T-halves x 4 K-quarters -> only 8 HMMAs/warp!
    const int k_col_b = warp_k * 32 + qp * 8 + hi16 * 4;
    const int tt0 = warp_half * 32;
    if (warp_half == 0) {
#pragma unroll
      for (int tt = 0; tt < 32; tt += 4) {
        const uint2 a = *reinterpret_cast<const uint2*>(&sm_vg[rA][tt0 + tt]);
        const uint2 b = *reinterpret_cast<const uint2*>(&sm_wk[tt0 + tt + kB][k_col_b]);
        SM70_GDP_HMMA_RR(h_reg, a.x, a.y, b.x, b.y);
      }
    } else {
      float dh[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int tt = 0; tt < 32; tt += 4) {
        const uint2 a = *reinterpret_cast<const uint2*>(&sm_vg[rA][tt0 + tt]);
        const uint2 b = *reinterpret_cast<const uint2*>(&sm_wk[tt0 + tt + kB][k_col_b]);
        SM70_GDP_HMMA_RR(dh, a.x, a.y, b.x, b.y);
      }
      sm_dh[lr0][k_base + 0] = dh[0]; sm_dh[lr0][k_base + 1] = dh[1];
      sm_dh[lr1][k_base + 0] = dh[2]; sm_dh[lr1][k_base + 1] = dh[3];
      sm_dh[lr0][k_base + 4] = dh[4]; sm_dh[lr0][k_base + 5] = dh[5];
      sm_dh[lr1][k_base + 4] = dh[6]; sm_dh[lr1][k_base + 5] = dh[7];
    }
    __syncthreads();
    if (warp_half == 0) {
      h_reg[0] += sm_dh[lr0][k_base + 0]; h_reg[1] += sm_dh[lr0][k_base + 1];
      h_reg[2] += sm_dh[lr1][k_base + 0]; h_reg[3] += sm_dh[lr1][k_base + 1];
      h_reg[4] += sm_dh[lr0][k_base + 4]; h_reg[5] += sm_dh[lr0][k_base + 5];
      h_reg[6] += sm_dh[lr1][k_base + 4]; h_reg[7] += sm_dh[lr1][k_base + 5];
    }
  }

  if (warp_half == 0 && s_base != nullptr) {
    auto store_s = [&](int vr, int kc, float val) {
      if constexpr (sizeof(StateT) == 4) s_base[vr * 128 + kc] = val;
      else s_base[vr * 128 + kc] = __float2half_rn(val);
    };
    store_s(lr0, k_base + 0, h_reg[0]); store_s(lr0, k_base + 1, h_reg[1]);
    store_s(lr1, k_base + 0, h_reg[2]); store_s(lr1, k_base + 1, h_reg[3]);
    store_s(lr0, k_base + 4, h_reg[4]); store_s(lr0, k_base + 5, h_reg[5]);
    store_s(lr1, k_base + 4, h_reg[6]); store_s(lr1, k_base + 5, h_reg[7]);
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(192, 3) sm70_chunk_fwd_o_hh3_k128_v64_kernel(
    const __half* __restrict__ q_tok_ptr,
    const __half* __restrict__ k_exp_ptr,
    const __half* __restrict__ v_exp_ptr,
    const __half* __restrict__ h_ptr,
    const float* __restrict__ g_exp_ptr,
    __half* __restrict__ o_tok_ptr,
    const IdxT* __restrict__ cu_seqlens_exp,
    const IdxT* __restrict__ chunk_indices,
    int H, int Hg, float scale) {
  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_hk = i_h / (H / Hg);
  const int i_n = static_cast<int>(chunk_indices[i_tg * 2 + 0]);
  const int i_t = static_cast<int>(chunk_indices[i_tg * 2 + 1]);

  const int bos_exp = static_cast<int>(cu_seqlens_exp[i_n]);
  const int eos_exp = static_cast<int>(cu_seqlens_exp[i_n + 1]);
  const int T_exp = eos_exp - bos_exp;
  const int c0 = i_t * 64;
  if (c0 >= T_exp) return;
  const int clen = (c0 + 64 <= T_exp) ? 64 : (T_exp - c0);

  const int first_e = (2 - (c0 % 3) + 3) % 3;
  const int n_act = (clen > first_e) ? ((clen - 1 - first_e) / 3 + 1) : 0;
  if (n_act == 0) return;
  const int bos_tok = bos_exp / 3;
  const int first_tok = bos_tok + (c0 + first_e) / 3;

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
  const int lc0 = ((lane >> 1) & 1) << 1;

  __shared__ __align__(16) __half sm_q[24][136];
  __shared__ __align__(16) __half sm_a[24][72];
  __shared__ __align__(16) __half sm_kv[64][136];
  __shared__ float sm_g[64];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_v = static_cast<int64_t>(H) * 64;

  const __half* q_base = q_tok_ptr + static_cast<int64_t>(first_tok) * stride_k + i_hk * 128;
  const __half* k_base = k_exp_ptr + static_cast<int64_t>(bos_exp + c0) * stride_k + i_hk * 128;
  const __half* v_base = v_exp_ptr + static_cast<int64_t>(bos_exp + c0) * stride_v + i_h * 64;
  const float*  g_base = g_exp_ptr + static_cast<int64_t>(bos_exp + c0) * H + i_h;
  const __half* h_base = h_ptr + (static_cast<int64_t>(i_tg) * H + i_h) * (64 * 128);
  __half* o_base = o_tok_ptr + static_cast<int64_t>(first_tok) * stride_v + i_h * 64;

  for (int idx = tid; idx < 24 * 16; idx += 192) {
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    *reinterpret_cast<uint4*>(&sm_q[r][c]) = (r < n_act)
        ? __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<int64_t>(r) * stride_k + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 64) {
    sm_g[tid] = (tid < clen) ? __ldg(g_base + static_cast<int64_t>(tid) * H) : 0.0f;
  }
  for (int idx = tid; idx < 64 * 16; idx += 192) {
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    *reinterpret_cast<uint4*>(&sm_kv[r][c]) = (r < clen)
        ? __ldg(reinterpret_cast<const uint4*>(k_base + static_cast<int64_t>(r) * stride_k + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  float a_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int q_row = wm * 8 + rA;
  const int k_row = wn * 32 + qp * 8 + rA;
#pragma unroll
  for (int kk = 0; kk < 128; kk += 4) {
    const uint2 a = *reinterpret_cast<const uint2*>(&sm_q[q_row][kk]);
    const uint2 b = *reinterpret_cast<const uint2*>(&sm_kv[k_row][kk]);
    SM70_GDP_HMMA_RC(a_acc, a.x, a.y, b.x, b.y);
  }

  const int m0 = wm * 8 + lr0;
  const int m1 = wm * 8 + lr1;
  const int e0 = first_e + 3 * m0;
  const int e1 = first_e + 3 * m1;
  const float gm0 = (m0 < n_act) ? sm_g[e0] : 0.0f;
  const float gm1 = (m1 < n_act) ? sm_g[e1] : 0.0f;
  const int jc0 = wn * 32 + qp * 8 + lc0;
  auto gate_a = [&](float val, int m, int em, float gm, int j) -> __half {
    if (m >= n_act || j > em) return __float2half(0.0f);
    return __float2half_rn(val * __expf(fminf(gm - sm_g[j], 0.0f)));
  };
  *reinterpret_cast<__half2*>(&sm_a[m0][jc0 + 0]) = __halves2half2(
      gate_a(a_acc[0], m0, e0, gm0, jc0 + 0), gate_a(a_acc[1], m0, e0, gm0, jc0 + 1));
  *reinterpret_cast<__half2*>(&sm_a[m0][jc0 + 4]) = __halves2half2(
      gate_a(a_acc[4], m0, e0, gm0, jc0 + 4), gate_a(a_acc[5], m0, e0, gm0, jc0 + 5));
  *reinterpret_cast<__half2*>(&sm_a[m1][jc0 + 0]) = __halves2half2(
      gate_a(a_acc[2], m1, e1, gm1, jc0 + 0), gate_a(a_acc[3], m1, e1, gm1, jc0 + 1));
  *reinterpret_cast<__half2*>(&sm_a[m1][jc0 + 4]) = __halves2half2(
      gate_a(a_acc[6], m1, e1, gm1, jc0 + 4), gate_a(a_acc[7], m1, e1, gm1, jc0 + 5));
  __syncthreads();

  for (int idx = tid; idx < 64 * 16; idx += 192) {
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    *reinterpret_cast<uint4*>(&sm_kv[r][c]) =
        __ldg(reinterpret_cast<const uint4*>(h_base + static_cast<int64_t>(r) * 128 + c));
  }
  __syncthreads();

  float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kk = 0; kk < 128; kk += 4) {
    const uint2 a = *reinterpret_cast<const uint2*>(&sm_q[q_row][kk]);
    const uint2 b = *reinterpret_cast<const uint2*>(&sm_kv[k_row][kk]);
    SM70_GDP_HMMA_RC(o_acc, a.x, a.y, b.x, b.y);
  }
  const float eg0 = (m0 < n_act) ? __expf(gm0) : 0.0f;
  const float eg1 = (m1 < n_act) ? __expf(gm1) : 0.0f;
  o_acc[0] *= eg0; o_acc[1] *= eg0; o_acc[4] *= eg0; o_acc[5] *= eg0;
  o_acc[2] *= eg1; o_acc[3] *= eg1; o_acc[6] *= eg1; o_acc[7] *= eg1;
  __syncthreads();

  for (int idx = tid; idx < 64 * 8; idx += 192) {
    const int r = idx >> 3;
    const int c = (idx & 7) * 8;
    *reinterpret_cast<uint4*>(&sm_kv[r][c]) = (r < clen)
        ? __ldg(reinterpret_cast<const uint4*>(v_base + static_cast<int64_t>(r) * stride_v + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int v_col_b = wn * 32 + qp * 8 + hi16 * 4;
#pragma unroll
  for (int tt = 0; tt < 64; tt += 4) {
    const uint2 a = *reinterpret_cast<const uint2*>(&sm_a[q_row][tt]);
    const uint2 b = *reinterpret_cast<const uint2*>(&sm_kv[tt + kB][v_col_b]);
    SM70_GDP_HMMA_RR(o_acc, a.x, a.y, b.x, b.y);
  }

  if (m0 < n_act) {
    __half* dst = o_base + static_cast<int64_t>(m0) * stride_v + jc0;
    *reinterpret_cast<__half2*>(dst + 0) = __halves2half2(__float2half_rn(o_acc[0] * scale), __float2half_rn(o_acc[1] * scale));
    *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(__float2half_rn(o_acc[4] * scale), __float2half_rn(o_acc[5] * scale));
  }
  if (m1 < n_act) {
    __half* dst = o_base + static_cast<int64_t>(m1) * stride_v + jc0;
    *reinterpret_cast<__half2*>(dst + 0) = __halves2half2(__float2half_rn(o_acc[2] * scale), __float2half_rn(o_acc[3] * scale));
    *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(__float2half_rn(o_acc[6] * scale), __float2half_rn(o_acc[7] * scale));
  }
}





// ============================================================================
// 10. Fused 4-Head Volta HMMA DSA Prefill Indexer Logits (64x128 double-buffered)
//     logits[c, s] = sum_{h=0..3} w[c, h] * max(0, q[c, h, :] . k[s, :])
//     - Loads k[128, 128] ONCE across all 4 heads (4x less K HBM2 traffic!)
//     - Eliminates [4, C, S] FP16 intermediate tensor & k_seq.transpose().contiguous()!
//     - Skips strictly upper-triangular blocks (n_base >= max_end_in_tile)
// ============================================================================
__global__ void __launch_bounds__(256, 2) sm70_indexer_logits_4h128_hmma_kernel(
    const __half* __restrict__ q_ptr,
    const __half* __restrict__ k_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ row_ends,
    float* __restrict__ out_ptr,
    int C, int S) {
  const int m_base = blockIdx.x * 64;
  const int n_base = blockIdx.y * 128;
  const int tid = threadIdx.x;

  __shared__ int s_max_end;
  if (row_ends != nullptr) {
    if (tid == 0) s_max_end = 0;
    __syncthreads();
    if (tid < 64 && (m_base + tid) < C) atomicMax(&s_max_end, row_ends[m_base + tid]);
    __syncthreads();
    if (n_base >= s_max_end) return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;

  __shared__ __align__(16) __half sm_k[128][136];
  __shared__ __align__(16) __half sm_q[2][64][40];

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    const int gr = n_base + r;
    *reinterpret_cast<uint4*>(&sm_k[r][c]) = (gr < S)
        ? __ldg(reinterpret_cast<const uint4*>(k_ptr + static_cast<int64_t>(gr) * 128 + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }

  float out[2][2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) out[mb][nb][i] = 0.0f;

  const int q_r = tid >> 2;
  const int q_c = (tid & 3) * 8;
  const int q_gr = m_base + q_r;
  const __half* q_row_base = (q_gr < C) ? (q_ptr + static_cast<int64_t>(q_gr) * 512 + q_c) : nullptr;

  const int mr0_0 = m_base + wm * 16 + 0 + lr0;
  const int mr1_0 = m_base + wm * 16 + 0 + lr1;
  const int mr0_1 = m_base + wm * 16 + 8 + lr0;
  const int mr1_1 = m_base + wm * 16 + 8 + lr1;
  const int k_row0 = wn * 64 + qp * 8 + rA;
  const int k_row1 = wn * 64 + 32 + qp * 8 + rA;

  *reinterpret_cast<uint4*>(&sm_q[0][q_r][q_c]) =
      q_row_base ? __ldg(reinterpret_cast<const uint4*>(q_row_base)) : make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  for (int h = 0; h < 4; ++h) {
    float dot[2][2][8];
#pragma unroll
    for (int mb = 0; mb < 2; ++mb)
#pragma unroll
      for (int nb = 0; nb < 2; ++nb)
#pragma unroll
        for (int i = 0; i < 8; ++i) dot[mb][nb][i] = 0.0f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int st = ks & 1;
      const int nxt_st = st ^ 1;
      const int nxt_h = (ks < 3) ? h : (h + 1);
      const int nxt_ks = (ks < 3) ? (ks + 1) : 0;
      uint4 pq = make_uint4(0u, 0u, 0u, 0u);
      if (nxt_h < 4 && q_row_base != nullptr) {
        pq = __ldg(reinterpret_cast<const uint4*>(q_row_base + nxt_h * 128 + nxt_ks * 32));
      }

      const int k_off = ks * 32;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        const uint2 b0 = *reinterpret_cast<const uint2*>(&sm_k[k_row0][k_off + kk]);
        const uint2 b1 = *reinterpret_cast<const uint2*>(&sm_k[k_row1][k_off + kk]);
        const uint2 a0 = *reinterpret_cast<const uint2*>(&sm_q[st][wm * 16 + 0 + rA][kk]);
        const uint2 a1 = *reinterpret_cast<const uint2*>(&sm_q[st][wm * 16 + 8 + rA][kk]);
        SM70_GDP_HMMA_RC(dot[0][0], a0.x, a0.y, b0.x, b0.y);
        SM70_GDP_HMMA_RC(dot[0][1], a0.x, a0.y, b1.x, b1.y);
        SM70_GDP_HMMA_RC(dot[1][0], a1.x, a1.y, b0.x, b0.y);
        SM70_GDP_HMMA_RC(dot[1][1], a1.x, a1.y, b1.x, b1.y);
      }

      if (nxt_h < 4) {
        *reinterpret_cast<uint4*>(&sm_q[nxt_st][q_r][q_c]) = pq;
        __syncthreads();
      }
    }

    const float w00 = (mr0_0 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr0_0) * 4 + h) : 0.0f;
    const float w10 = (mr1_0 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr1_0) * 4 + h) : 0.0f;
    const float w01 = (mr0_1 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr0_1) * 4 + h) : 0.0f;
    const float w11 = (mr1_1 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr1_1) * 4 + h) : 0.0f;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      out[0][nb][0] = fmaf(fmaxf(dot[0][nb][0], 0.0f), w00, out[0][nb][0]);
      out[0][nb][1] = fmaf(fmaxf(dot[0][nb][1], 0.0f), w00, out[0][nb][1]);
      out[0][nb][4] = fmaf(fmaxf(dot[0][nb][4], 0.0f), w00, out[0][nb][4]);
      out[0][nb][5] = fmaf(fmaxf(dot[0][nb][5], 0.0f), w00, out[0][nb][5]);
      out[0][nb][2] = fmaf(fmaxf(dot[0][nb][2], 0.0f), w10, out[0][nb][2]);
      out[0][nb][3] = fmaf(fmaxf(dot[0][nb][3], 0.0f), w10, out[0][nb][3]);
      out[0][nb][6] = fmaf(fmaxf(dot[0][nb][6], 0.0f), w10, out[0][nb][6]);
      out[0][nb][7] = fmaf(fmaxf(dot[0][nb][7], 0.0f), w10, out[0][nb][7]);

      out[1][nb][0] = fmaf(fmaxf(dot[1][nb][0], 0.0f), w01, out[1][nb][0]);
      out[1][nb][1] = fmaf(fmaxf(dot[1][nb][1], 0.0f), w01, out[1][nb][1]);
      out[1][nb][4] = fmaf(fmaxf(dot[1][nb][4], 0.0f), w01, out[1][nb][4]);
      out[1][nb][5] = fmaf(fmaxf(dot[1][nb][5], 0.0f), w01, out[1][nb][5]);
      out[1][nb][2] = fmaf(fmaxf(dot[1][nb][2], 0.0f), w11, out[1][nb][2]);
      out[1][nb][3] = fmaf(fmaxf(dot[1][nb][3], 0.0f), w11, out[1][nb][3]);
      out[1][nb][6] = fmaf(fmaxf(dot[1][nb][6], 0.0f), w11, out[1][nb][6]);
      out[1][nb][7] = fmaf(fmaxf(dot[1][nb][7], 0.0f), w11, out[1][nb][7]);
    }
  }

  const bool s_even = ((S & 1) == 0);
  auto store_pair = [&](int gr, int nc, float v0, float v1, float v4, float v5) {
    if (gr >= C) return;
    float* row_out = out_ptr + static_cast<int64_t>(gr) * S;
    const bool pair_ok = s_even || ((gr & 1) == 0);
    if (pair_ok && (nc + 1 < S)) {
      *reinterpret_cast<float2*>(row_out + nc) = make_float2(v0, v1);
    } else {
      if (nc < S) row_out[nc] = v0;
      if (nc + 1 < S) row_out[nc + 1] = v1;
    }
    if (pair_ok && (nc + 5 < S)) {
      *reinterpret_cast<float2*>(row_out + nc + 4) = make_float2(v4, v5);
    } else {
      if (nc + 4 < S) row_out[nc + 4] = v4;
      if (nc + 5 < S) row_out[nc + 5] = v5;
    }
  };
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const int nc = n_base + wn * 64 + nb * 32 + qp * 8 + lc0;
    store_pair(mr0_0, nc, out[0][nb][0], out[0][nb][1], out[0][nb][4], out[0][nb][5]);
    store_pair(mr1_0, nc, out[0][nb][2], out[0][nb][3], out[0][nb][6], out[0][nb][7]);
    store_pair(mr0_1, nc, out[1][nb][0], out[1][nb][1], out[1][nb][4], out[1][nb][5]);
    store_pair(mr1_1, nc, out[1][nb][2], out[1][nb][3], out[1][nb][6], out[1][nb][7]);
  }
}




// ============================================================================
// 11. Fused 3-HH GDP Prefill Prep (split + decay + sigmoid + transpose + L2norm + cumsum64)
//     Replaces 14 separate PyTorch/Triton ops (21.2ms -> ~5ms at M=8192 across 32L!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) sm70_gdp_prep_qkv_3hh_kernel(
    const __half* __restrict__ mixed_qkv,  // [T, H*(128 + 3*128 + 3*64)] = [T, H*704]
    const __half* __restrict__ a_ptr,      // [T, H]
    const __half* __restrict__ b_ptr,      // [T, H*3]
    const float* __restrict__ A_log,       // [H]
    const float* __restrict__ dt_bias,     // [H]
    __half* __restrict__ q_norm_out,       // [T, H, 128]
    __half* __restrict__ ek_norm_out,      // [3*T, H, 128]
    __half* __restrict__ ev_out,           // [3*T, H, 64]
    float* __restrict__ eg_out,            // [3*T, H]
    float* __restrict__ eb_out,            // [3*T, H]
    int T, int H, int a_stride, int b_stride, int has_lb, float lb) {
  const int pair_id = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (pair_id >= T * H) return;
  const int t = pair_id / H;
  const int h = pair_id - t * H;
  const int lane = threadIdx.x & 31;

  const int q_dim = H * 128;
  const int k_dim = H * 384;
  const int total_dim = q_dim + k_dim + H * 192;
  const __half* row_qkv = mixed_qkv + static_cast<int64_t>(t) * total_dim;

  auto l2norm_copy_128 = [&](const __half* src, __half* dst) {
    uint2 v = __ldg(reinterpret_cast<const uint2*>(src) + lane);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float f0 = __low2float(h2[0]), f1 = __high2float(h2[0]);
    float f2 = __low2float(h2[1]), f3 = __high2float(h2[1]);
    float ss = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv = rsqrtf(ss + 1e-6f);
    __half2 o0 = __halves2half2(__float2half_rn(f0 * inv), __float2half_rn(f1 * inv));
    __half2 o1 = __halves2half2(__float2half_rn(f2 * inv), __float2half_rn(f3 * inv));
    uint2 ov = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    reinterpret_cast<uint2*>(dst)[lane] = ov;
  };

  // 1. q_norm[t, h, 0..127]
  l2norm_copy_128(row_qkv + h * 128, q_norm_out + (static_cast<int64_t>(t) * H + h) * 128);

  // 2. ek_norm[t*3 + j, h, 0..127] and ev[t*3 + j, h, 0..63]
  const __half* k_base = row_qkv + q_dim + h * 384;
  const __half* v_base = row_qkv + q_dim + k_dim + h * 192;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int64_t et = static_cast<int64_t>(t) * 3 + j;
    l2norm_copy_128(k_base + j * 128, ek_norm_out + (et * H + h) * 128);
    const __half2 vv = __ldg(reinterpret_cast<const __half2*>(v_base + j * 64) + lane);
    reinterpret_cast<__half2*>(ev_out + (et * H + h) * 64)[lane] = vv;
  }

  // 3. decay g (slot 0) and beta sigmoid (slots 0..2)
  if (lane < 3) {
    const int64_t et = static_cast<int64_t>(t) * 3 + lane;
    const float bv = __half2float(__ldg(b_ptr + static_cast<int64_t>(t) * b_stride + h * 3 + lane));
    eb_out[et * H + h] = 1.0f / (1.0f + __expf(-bv));
    if (lane == 0) {
      const float av = __half2float(__ldg(a_ptr + static_cast<int64_t>(t) * a_stride + h));
      const float x = av + __ldg(dt_bias + h);
      const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
      float g = -__expf(__ldg(A_log + h)) * sp;
      if (has_lb && g < lb) g = lb;
      eg_out[et * H + h] = g;
    } else {
      eg_out[et * H + h] = 0.0f;
    }
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(64, 8) sm70_chunk_cumsum64_inplace_kernel(
    float* __restrict__ g_ptr,  // [3*T, H]
    const IdxT* __restrict__ cu_seqlens,
    const IdxT* __restrict__ chunk_indices,
    int H) {
  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = static_cast<int>(chunk_indices[i_tg * 2]);
  const int i_t = static_cast<int>(chunk_indices[i_tg * 2 + 1]);
  const int bos = static_cast<int>(cu_seqlens[i_n]);
  const int eos = static_cast<int>(cu_seqlens[i_n + 1]);
  const int t0 = bos + i_t * 64;
  const int clen = min(64, eos - t0);

  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = (tid < clen) ? g_ptr[static_cast<int64_t>(t0 + tid) * H + i_h] : 0.0f;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  __shared__ float s_w0;
  if (tid == 31) s_w0 = v;
  __syncthreads();
  if (warp == 1) v += s_w0;
  if (tid < clen) g_ptr[static_cast<int64_t>(t0 + tid) * H + i_h] = v;
}


// ============================================================================
// 12. Native Volta HMMA recompute_w_u (K=128, V=64, BT=64)
//     u = A @ (v * beta), w = A @ (k * beta * exp(g_cs))
//     Replaces Triton wy_fast (13.1ms -> ~2.0ms across 32L at M=8192!)
// ============================================================================
template <typename IdxT>
__global__ void __launch_bounds__(256, 2) sm70_recompute_w_u_k128_v64_kernel(
    const __half* __restrict__ k_ptr,     // [1, T_exp, H, 128]
    const __half* __restrict__ v_ptr,     // [1, T_exp, H, 64]
    const float* __restrict__ beta_ptr,   // [1, T_exp, H]
    const float* __restrict__ g_ptr,      // [1, T_exp, H]
    const __half* __restrict__ A_ptr,     // [1, T_exp, H, 64]
    __half* __restrict__ w_out,           // [1, T_exp, H, 128]
    __half* __restrict__ u_out,           // [1, T_exp, H, 64]
    const IdxT* __restrict__ cu_seqlens,
    const IdxT* __restrict__ chunk_indices,
    int H) {
  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = static_cast<int>(chunk_indices[i_tg * 2]);
  const int i_t = static_cast<int>(chunk_indices[i_tg * 2 + 1]);
  const int bos = static_cast<int>(cu_seqlens[i_n]);
  const int eos = static_cast<int>(cu_seqlens[i_n + 1]);
  const int t0 = bos + i_t * 64;
  const int clen = min(64, eos - t0);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = qp * 8 + (((lane >> 1) & 1) << 1);

  __shared__ __align__(16) __half sm_A[64][72];
  __shared__ __align__(16) __half sm_B[64][136];  // reused: first kb[64,128], then vb[64,64]
  __shared__ float sm_beta[64];
  __shared__ float sm_bg[64];

  if (tid < 64) {
    if (tid < clen) {
      const float bv = __ldg(beta_ptr + static_cast<int64_t>(t0 + tid) * H + i_h);
      const float gv = __ldg(g_ptr + static_cast<int64_t>(t0 + tid) * H + i_h);
      sm_beta[tid] = bv;
      sm_bg[tid] = bv * __expf(gv);
    } else {
      sm_beta[tid] = 0.0f;
      sm_bg[tid] = 0.0f;
    }
  }
  __syncthreads();

  // Load A[64, 64] -> sm_A[64][72] (256 threads * 2 iters * 8 halfs = 4096 halfs)
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 3;
    const int c = (idx & 7) * 8;
    *reinterpret_cast<uint4*>(&sm_A[r][c]) = (r < clen)
        ? __ldg(reinterpret_cast<const uint4*>(A_ptr + (static_cast<int64_t>(t0 + r) * H + i_h) * 64 + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  // Load k[64, 128] * sm_bg -> sm_B[64][136] (256 threads * 4 iters * 8 halfs = 8192 halfs)
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    if (r < clen) {
      uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_ptr + (static_cast<int64_t>(t0 + r) * H + i_h) * 128 + c));
      const __half2 sc = __float2half2_rn(sm_bg[r]);
      __half2* kh = reinterpret_cast<__half2*>(&kv);
      kh[0] = __hmul2(kh[0], sc); kh[1] = __hmul2(kh[1], sc);
      kh[2] = __hmul2(kh[2], sc); kh[3] = __hmul2(kh[3], sc);
      *reinterpret_cast<uint4*>(&sm_B[r][c]) = kv;
    } else {
      *reinterpret_cast<uint4*>(&sm_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  // Pass 1: w = A[64,64] @ kb[64,128]
  // 8 warps: wm = warp >> 1 (0..3 -> 16 rows each), wn = warp & 1 (0..1 -> 64 cols each = 2x32)
  const int wm = warp >> 1;
  const int wn = warp & 1;
  float w_acc[2][2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) w_acc[mb][nb][i] = 0.0f;

  const int bcol0 = wn * 64 + 0 + qp * 8 + hi16 * 4;
  const int bcol1 = wn * 64 + 32 + qp * 8 + hi16 * 4;
#pragma unroll
  for (int kk = 0; kk < 64; kk += 4) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(&sm_A[wm * 16 + 0 + rA][kk]);
    const uint2 a1 = *reinterpret_cast<const uint2*>(&sm_A[wm * 16 + 8 + rA][kk]);
    const uint2 b0 = *reinterpret_cast<const uint2*>(&sm_B[kk + kB][bcol0]);
    const uint2 b1 = *reinterpret_cast<const uint2*>(&sm_B[kk + kB][bcol1]);
    SM70_GDP_HMMA_RR(w_acc[0][0], a0.x, a0.y, b0.x, b0.y);
    SM70_GDP_HMMA_RR(w_acc[0][1], a0.x, a0.y, b1.x, b1.y);
    SM70_GDP_HMMA_RR(w_acc[1][0], a1.x, a1.y, b0.x, b0.y);
    SM70_GDP_HMMA_RR(w_acc[1][1], a1.x, a1.y, b1.x, b1.y);
  }

  auto store_w = [&](int row, int col, float v0, float v1, float v4, float v5) {
    if (row >= clen) return;
    __half* dst = w_out + (static_cast<int64_t>(t0 + row) * H + i_h) * 128 + col;
    *reinterpret_cast<__half2*>(dst + 0) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(__float2half_rn(v4), __float2half_rn(v5));
  };
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int r0 = wm * 16 + mb * 8 + lr0;
    const int r1 = wm * 16 + mb * 8 + lr1;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = wn * 64 + nb * 32 + lc0;
      store_w(r0, col, w_acc[mb][nb][0], w_acc[mb][nb][1], w_acc[mb][nb][4], w_acc[mb][nb][5]);
      store_w(r1, col, w_acc[mb][nb][2], w_acc[mb][nb][3], w_acc[mb][nb][6], w_acc[mb][nb][7]);
    }
  }
  __syncthreads();

  // Pass 2: Load v[64, 64] * sm_beta -> sm_B[64][72] (256 threads * 2 iters * 8 halfs)
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 3;
    const int c = (idx & 7) * 8;
    if (r < clen) {
      uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_ptr + (static_cast<int64_t>(t0 + r) * H + i_h) * 64 + c));
      const __half2 sc = __float2half2_rn(sm_beta[r]);
      __half2* vh = reinterpret_cast<__half2*>(&vv);
      vh[0] = __hmul2(vh[0], sc); vh[1] = __hmul2(vh[1], sc);
      vh[2] = __hmul2(vh[2], sc); vh[3] = __hmul2(vh[3], sc);
      *reinterpret_cast<uint4*>(&sm_B[r][c]) = vv;
    } else {
      *reinterpret_cast<uint4*>(&sm_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  // u = A[64,64] @ vb[64,64] (each warp handles 16 rows x 32 cols!)
  float u_acc[2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) u_acc[mb][i] = 0.0f;

  const int vcol = wn * 32 + qp * 8 + hi16 * 4;
#pragma unroll
  for (int kk = 0; kk < 64; kk += 4) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(&sm_A[wm * 16 + 0 + rA][kk]);
    const uint2 a1 = *reinterpret_cast<const uint2*>(&sm_A[wm * 16 + 8 + rA][kk]);
    const uint2 b0 = *reinterpret_cast<const uint2*>(&sm_B[kk + kB][vcol]);
    SM70_GDP_HMMA_RR(u_acc[0], a0.x, a0.y, b0.x, b0.y);
    SM70_GDP_HMMA_RR(u_acc[1], a1.x, a1.y, b0.x, b0.y);
  }
  const int ucol = wn * 32 + lc0;
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int r0 = wm * 16 + mb * 8 + lr0;
    const int r1 = wm * 16 + mb * 8 + lr1;
    if (r0 < clen) {
      __half* dst = u_out + (static_cast<int64_t>(t0 + r0) * H + i_h) * 64 + ucol;
      *reinterpret_cast<__half2*>(dst + 0) = __halves2half2(__float2half_rn(u_acc[mb][0]), __float2half_rn(u_acc[mb][1]));
      *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(__float2half_rn(u_acc[mb][4]), __float2half_rn(u_acc[mb][5]));
    }
    if (r1 < clen) {
      __half* dst = u_out + (static_cast<int64_t>(t0 + r1) * H + i_h) * 64 + ucol;
      *reinterpret_cast<__half2*>(dst + 0) = __halves2half2(__float2half_rn(u_acc[mb][2]), __float2half_rn(u_acc[mb][3]));
      *reinterpret_cast<__half2*>(dst + 4) = __halves2half2(__float2half_rn(u_acc[mb][6]), __float2half_rn(u_acc[mb][7]));
    }
  }
}



// ============================================================================
// 13. Fused FP16 bmax16 HMMA Indexer + Exact bmax16-Pruned Top-2048
//     - Writes 2x smaller FP16 logits (32-aligned stride) + in-register bmax16
//     - Prunes >50% of blocks at 64K, >75% at 131K, >88% at 262K before reading logits!
// ============================================================================
__global__ void __launch_bounds__(256, 2) sm70_indexer_logits_4h128_f16_bmax16_kernel(
    const __half* __restrict__ q_ptr,
    const __half* __restrict__ k_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ row_ends,
    __half* __restrict__ out_f16,
    __half* __restrict__ bmax16_f16,
    int C, int S, int S_pad, int num_b16) {
  const int m_base = blockIdx.x * 64;
  const int n_base = blockIdx.y * 128;
  const int tid = threadIdx.x;

  __shared__ int s_max_end;
  __shared__ int s_re[64];
  if (tid == 0) s_max_end = 0;
  __syncthreads();
  if (tid < 64) {
    int re = ((m_base + tid) < C) ? (row_ends ? row_ends[m_base + tid] : S) : 0;
    if (re > S) re = S;
    if (re < 0) re = 0;
    s_re[tid] = re;
    atomicMax(&s_max_end, re);
  }
  __syncthreads();
  if (n_base >= s_max_end) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;

  __shared__ __align__(16) __half sm_k[128][136];
  __shared__ __align__(16) __half sm_q[2][64][40];

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c = (idx & 15) * 8;
    const int gr = n_base + r;
    *reinterpret_cast<uint4*>(&sm_k[r][c]) = (gr < S)
        ? __ldg(reinterpret_cast<const uint4*>(k_ptr + static_cast<int64_t>(gr) * 128 + c))
        : make_uint4(0u, 0u, 0u, 0u);
  }

  float out[2][2][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) out[mb][nb][i] = 0.0f;

  const int q_r = tid >> 2;
  const int q_c = (tid & 3) * 8;
  const int q_gr = m_base + q_r;
  const __half* q_row_base = (q_gr < C) ? (q_ptr + static_cast<int64_t>(q_gr) * 512 + q_c) : nullptr;

  const int mr0_0 = m_base + wm * 16 + 0 + lr0;
  const int mr1_0 = m_base + wm * 16 + 0 + lr1;
  const int mr0_1 = m_base + wm * 16 + 8 + lr0;
  const int mr1_1 = m_base + wm * 16 + 8 + lr1;
  const int k_row0 = wn * 64 + qp * 8 + rA;
  const int k_row1 = wn * 64 + 32 + qp * 8 + rA;

  *reinterpret_cast<uint4*>(&sm_q[0][q_r][q_c]) =
      q_row_base ? __ldg(reinterpret_cast<const uint4*>(q_row_base)) : make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  for (int h = 0; h < 4; ++h) {
    float dot[2][2][8];
#pragma unroll
    for (int mb = 0; mb < 2; ++mb)
#pragma unroll
      for (int nb = 0; nb < 2; ++nb)
#pragma unroll
        for (int i = 0; i < 8; ++i) dot[mb][nb][i] = 0.0f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int st = ks & 1;
      const int nxt_st = st ^ 1;
      const int nxt_h = (ks < 3) ? h : (h + 1);
      const int nxt_ks = (ks < 3) ? (ks + 1) : 0;
      uint4 pq = make_uint4(0u, 0u, 0u, 0u);
      if (nxt_h < 4 && q_row_base != nullptr) {
        pq = __ldg(reinterpret_cast<const uint4*>(q_row_base + nxt_h * 128 + nxt_ks * 32));
      }
      const int k_off = ks * 32;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 4) {
        const uint2 b0 = *reinterpret_cast<const uint2*>(&sm_k[k_row0][k_off + kk]);
        const uint2 b1 = *reinterpret_cast<const uint2*>(&sm_k[k_row1][k_off + kk]);
        const uint2 a0 = *reinterpret_cast<const uint2*>(&sm_q[st][wm * 16 + 0 + rA][kk]);
        const uint2 a1 = *reinterpret_cast<const uint2*>(&sm_q[st][wm * 16 + 8 + rA][kk]);
        SM70_GDP_HMMA_RC(dot[0][0], a0.x, a0.y, b0.x, b0.y);
        SM70_GDP_HMMA_RC(dot[0][1], a0.x, a0.y, b1.x, b1.y);
        SM70_GDP_HMMA_RC(dot[1][0], a1.x, a1.y, b0.x, b0.y);
        SM70_GDP_HMMA_RC(dot[1][1], a1.x, a1.y, b1.x, b1.y);
      }
      if (nxt_h < 4) {
        *reinterpret_cast<uint4*>(&sm_q[nxt_st][q_r][q_c]) = pq;
        __syncthreads();
      }
    }

    const float w00 = (mr0_0 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr0_0) * 4 + h) : 0.0f;
    const float w10 = (mr1_0 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr1_0) * 4 + h) : 0.0f;
    const float w01 = (mr0_1 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr0_1) * 4 + h) : 0.0f;
    const float w11 = (mr1_1 < C) ? __ldg(w_ptr + static_cast<int64_t>(mr1_1) * 4 + h) : 0.0f;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      out[0][nb][0] = fmaf(fmaxf(dot[0][nb][0], 0.0f), w00, out[0][nb][0]);
      out[0][nb][1] = fmaf(fmaxf(dot[0][nb][1], 0.0f), w00, out[0][nb][1]);
      out[0][nb][4] = fmaf(fmaxf(dot[0][nb][4], 0.0f), w00, out[0][nb][4]);
      out[0][nb][5] = fmaf(fmaxf(dot[0][nb][5], 0.0f), w00, out[0][nb][5]);
      out[0][nb][2] = fmaf(fmaxf(dot[0][nb][2], 0.0f), w10, out[0][nb][2]);
      out[0][nb][3] = fmaf(fmaxf(dot[0][nb][3], 0.0f), w10, out[0][nb][3]);
      out[0][nb][6] = fmaf(fmaxf(dot[0][nb][6], 0.0f), w10, out[0][nb][6]);
      out[0][nb][7] = fmaf(fmaxf(dot[0][nb][7], 0.0f), w10, out[0][nb][7]);

      out[1][nb][0] = fmaf(fmaxf(dot[1][nb][0], 0.0f), w01, out[1][nb][0]);
      out[1][nb][1] = fmaf(fmaxf(dot[1][nb][1], 0.0f), w01, out[1][nb][1]);
      out[1][nb][4] = fmaf(fmaxf(dot[1][nb][4], 0.0f), w01, out[1][nb][4]);
      out[1][nb][5] = fmaf(fmaxf(dot[1][nb][5], 0.0f), w01, out[1][nb][5]);
      out[1][nb][2] = fmaf(fmaxf(dot[1][nb][2], 0.0f), w11, out[1][nb][2]);
      out[1][nb][3] = fmaf(fmaxf(dot[1][nb][3], 0.0f), w11, out[1][nb][3]);
      out[1][nb][6] = fmaf(fmaxf(dot[1][nb][6], 0.0f), w11, out[1][nb][6]);
      out[1][nb][7] = fmaf(fmaxf(dot[1][nb][7], 0.0f), w11, out[1][nb][7]);
    }
  }

  auto clamp_f16 = [&](float v, bool ok) -> float {
    return ok ? fminf(fmaxf(v, -65504.0f), 65504.0f) : -65504.0f;
  };
  const int re00 = (mr0_0 < C) ? s_re[wm * 16 + 0 + lr0] : 0;
  const int re10 = (mr1_0 < C) ? s_re[wm * 16 + 0 + lr1] : 0;
  const int re01 = (mr0_1 < C) ? s_re[wm * 16 + 8 + lr0] : 0;
  const int re11 = (mr1_1 < C) ? s_re[wm * 16 + 8 + lr1] : 0;

  auto store_f16_bmax16 = [&](int gr, int re, int nc, int b16, float v0, float v1, float v4, float v5) {
    float c0 = clamp_f16(v0, nc + 0 < re);
    float c1 = clamp_f16(v1, nc + 1 < re);
    float c4 = clamp_f16(v4, nc + 4 < re);
    float c5 = clamp_f16(v5, nc + 5 < re);
    if (gr < C && nc < S_pad) {
      __half* row_out = out_f16 + static_cast<int64_t>(gr) * S_pad;
      *reinterpret_cast<__half2*>(row_out + nc)     = __halves2half2(__float2half_rn(c0), __float2half_rn(c1));
      *reinterpret_cast<__half2*>(row_out + nc + 4) = __halves2half2(__float2half_rn(c4), __float2half_rn(c5));
    }
    // 4 lanes per 16-col block share (hi16, lane&1, qp>>1) and vary bit 1 (XOR 2) and bit 2 (XOR 4)!
    float bm = fmaxf(fmaxf(c0, c1), fmaxf(c4, c5));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
    if (((qp & 1) == 0) && (lc0 == 0) && (gr < C) && (b16 < num_b16)) {
      bmax16_f16[static_cast<int64_t>(gr) * num_b16 + b16] = __float2half_rn(bm);
    }
  };

#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const int n_b32 = n_base + wn * 64 + nb * 32;
    const int nc = n_b32 + qp * 8 + lc0;
    const int b16 = (n_b32 >> 4) + (qp >> 1);
    store_f16_bmax16(mr0_0, re00, nc, b16, out[0][nb][0], out[0][nb][1], out[0][nb][4], out[0][nb][5]);
    store_f16_bmax16(mr1_0, re10, nc, b16, out[0][nb][2], out[0][nb][3], out[0][nb][6], out[0][nb][7]);
    store_f16_bmax16(mr0_1, re01, nc, b16, out[1][nb][0], out[1][nb][1], out[1][nb][4], out[1][nb][5]);
    store_f16_bmax16(mr1_1, re11, nc, b16, out[1][nb][2], out[1][nb][3], out[1][nb][6], out[1][nb][7]);
  }
}

__device__ __forceinline__ uint32_t bmax16_half_to_key16(uint16_t bits) {
  return (bits & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~bits))
                          : static_cast<uint32_t>(static_cast<uint16_t>(bits | 0x8000u));
}

__device__ __forceinline__ void bmax16_suffix_sum_256(
    int* __restrict__ s_hist, int* __restrict__ s_wsum, int tx) {
  const int bin = 255 - tx;
  int scan = s_hist[bin];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, scan, d);
    if ((tx & 31) >= d) scan += up;
  }
  if ((tx & 31) == 31) s_wsum[tx >> 5] = scan;
  s_hist[bin] = scan;
  __syncthreads();
  if (tx < 8) {
    const int wv = s_wsum[tx];
    int ws = wv;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up = __shfl_up_sync(0xffu, ws, d);
      if (tx >= d) ws += up;
    }
    s_wsum[tx] = ws - wv;
  }
  __syncthreads();
  s_hist[bin] += s_wsum[tx >> 5];
  if (tx == 0) s_hist[256] = 0;
  __syncthreads();
}

__device__ __forceinline__ void bmax16_find_thresh_256(
    const int* __restrict__ s_hist, int target, int* __restrict__ s_thresh, int tx) {
  if (s_hist[tx] >= target && s_hist[tx + 1] < target) {
    *s_thresh = tx;
  }
  __syncthreads();
}

struct alignas(256) SmemTopkBmax16_2048 {
  static constexpr int kMaxSurv = 8192;
  static constexpr int kMaxCands = 5120;
  uint16_t surv[kMaxSurv];      // 16,384 B
  int32_t cand_idx[kMaxCands];  // 20,480 B (aliases 8*256=2048 ints in Step 1)
  uint16_t cand_key[kMaxCands]; // 10,240 B
  int32_t hist[257];            //  1,028 B
  int32_t wsum[16];             //     64 B
};
static_assert(sizeof(SmemTopkBmax16_2048) <= 49152, "Fits 2 CTAs/SM in Volta 96 KB SMEM");

template <int kTopK = 2048>
__global__ void __launch_bounds__(256, 2) sm70_fast_topk_f16_bmax16_kernel(
    const __half* __restrict__ logits,
    const __half* __restrict__ bmax16,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_indices,
    int S_pad, int S, int num_b16) {
  constexpr int kThreads = 256;
  const int bid = blockIdx.x;
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;

  int r_end = row_ends ? row_ends[bid] : S;
  if (r_end > S) r_end = S;
  if (r_end < 0) r_end = 0;
  int32_t* const out_row = out_indices + static_cast<int64_t>(bid) * kTopK;

  if (r_end <= kTopK) {
    for (int i = tx; i < kTopK; i += kThreads) {
      out_row[i] = (i < r_end) ? i : -1;
    }
    return;
  }

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemTopkBmax16_2048*>(raw);
  __shared__ int s_thresh;
  __shared__ int s_surv_cnt;
  __shared__ int s_cand_cnt;
  __shared__ int s_out_cnt;
  __shared__ int s_tie_cnt;

  const __half* const row_logits = logits + static_cast<int64_t>(bid) * S_pad;
  const __half* const row_bmax = bmax16 + static_cast<int64_t>(bid) * num_b16;
  const int nb = (r_end + 15) >> 4;

  uint32_t t_lb = 0u;
  // Step 1: Exact lower bound T_lb = exact 16-bit kTopK-th largest bmax16 value!
  if (nb > kTopK) {
    int* const h8 = sm.cand_idx;
    for (int i = tx; i < 8 * 256; i += kThreads) h8[i] = 0;
    if (tx == 0) s_thresh = 0;
    __syncthreads();

    int* const my_h8 = h8 + (tx & 7) * 256;
    for (int b = tx; b < nb; b += kThreads) {
      const uint32_t k16 = bmax16_half_to_key16(__half_as_ushort(__ldg(row_bmax + b)));
      atomicAdd(my_h8 + (k16 >> 8), 1);
    }
    __syncthreads();

    int hsum = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) hsum += h8[c * 256 + tx];
    sm.hist[tx] = hsum;
    __syncthreads();

    bmax16_suffix_sum_256(sm.hist, sm.wsum, tx);
    bmax16_find_thresh_256(sm.hist, kTopK, &s_thresh, tx);
    const uint32_t lb_hi = static_cast<uint32_t>(s_thresh);
    const int lb_rem = kTopK - sm.hist[lb_hi + 1];
    __syncthreads();

    sm.hist[tx] = 0;
    if (tx == 0) s_thresh = 0;
    __syncthreads();
    for (int b = tx; b < nb; b += kThreads) {
      const uint32_t k16 = bmax16_half_to_key16(__half_as_ushort(__ldg(row_bmax + b)));
      if ((k16 >> 8) == lb_hi) atomicAdd(&sm.hist[k16 & 0xFFu], 1);
    }
    __syncthreads();

    bmax16_suffix_sum_256(sm.hist, sm.wsum, tx);
    bmax16_find_thresh_256(sm.hist, lb_rem, &s_thresh, tx);
    t_lb = (lb_hi << 8) | static_cast<uint32_t>(s_thresh);
    __syncthreads();
  }

  // Step 2: Collect surviving 16-key blocks with bmax16 >= T_lb
  if (tx == 0) {
    s_surv_cnt = 0;
    s_cand_cnt = 0;
    s_out_cnt = 0;
    s_tie_cnt = 0;
    s_thresh = 0;
  }
  sm.hist[tx] = 0;
  __syncthreads();

  if (nb <= kTopK) {
    for (int b = tx; b < nb; b += kThreads) sm.surv[b] = static_cast<uint16_t>(b);
    if (tx == 0) s_surv_cnt = nb;
  } else {
    const int nb_iters = (nb + kThreads - 1) / kThreads;
    for (int it = 0; it < nb_iters; ++it) {
      const int b = it * kThreads + tx;
      const bool ok = (b < nb) &&
          (bmax16_half_to_key16(__half_as_ushort(__ldg(row_bmax + b))) >= t_lb);
      const uint32_t m = __ballot_sync(0xffffffffu, ok);
      if (m != 0u) {
        int wb = 0;
        if (lane == 0) wb = atomicAdd(&s_surv_cnt, __popc(m));
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (ok) {
          const int pos = wb + __popc(m & ((1u << lane) - 1u));
          if (pos < SmemTopkBmax16_2048::kMaxSurv && b < 65536) {
            sm.surv[pos] = static_cast<uint16_t>(b);
          }
        }
      }
    }
  }
  __syncthreads();

  const int n_surv = s_surv_cnt;
  const bool use_all = (n_surv > SmemTopkBmax16_2048::kMaxSurv) || (nb > 65536);
  const int scan_blks = use_all ? nb : n_surv;

  // Step 3: Vectorized uint4 pass over surviving 16-key blocks (2 lanes/block = 16 blocks/warp = 128 blocks/iter!)
  const int blk_in_warp = lane >> 1;  // 0..15
  const int q_in_blk = lane & 1;      // 0..1 (2 uint4s = 16 FP16s!)
  const int total_iters = (scan_blks + 127) >> 7;
  for (int it = 0; it < total_iters; ++it) {
    const int bi = (it << 7) + (warp << 4) + blk_in_warp;
    const bool bi_ok = (bi < scan_blks);
    const int b = bi_ok ? (use_all ? bi : static_cast<int>(sm.surv[bi])) : 0;
    const int c0 = (b << 4) + (q_in_blk << 3);
    const uint4 v = bi_ok ? __ldg(reinterpret_cast<const uint4*>(row_logits + c0)) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t k0 = (bi_ok && (c0 + 0) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.x & 0xFFFFu)) : 0u;
    const uint32_t k1 = (bi_ok && (c0 + 1) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.x >> 16)) : 0u;
    const uint32_t k2 = (bi_ok && (c0 + 2) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.y & 0xFFFFu)) : 0u;
    const uint32_t k3 = (bi_ok && (c0 + 3) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.y >> 16)) : 0u;
    const uint32_t k4 = (bi_ok && (c0 + 4) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.z & 0xFFFFu)) : 0u;
    const uint32_t k5 = (bi_ok && (c0 + 5) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.z >> 16)) : 0u;
    const uint32_t k6 = (bi_ok && (c0 + 6) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.w & 0xFFFFu)) : 0u;
    const uint32_t k7 = (bi_ok && (c0 + 7) < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(v.w >> 16)) : 0u;
    uint32_t keep_mask = 0u;
    if (bi_ok && (c0 + 0) < r_end && k0 >= t_lb) keep_mask |= (1u << 0);
    if (bi_ok && (c0 + 1) < r_end && k1 >= t_lb) keep_mask |= (1u << 1);
    if (bi_ok && (c0 + 2) < r_end && k2 >= t_lb) keep_mask |= (1u << 2);
    if (bi_ok && (c0 + 3) < r_end && k3 >= t_lb) keep_mask |= (1u << 3);
    if (bi_ok && (c0 + 4) < r_end && k4 >= t_lb) keep_mask |= (1u << 4);
    if (bi_ok && (c0 + 5) < r_end && k5 >= t_lb) keep_mask |= (1u << 5);
    if (bi_ok && (c0 + 6) < r_end && k6 >= t_lb) keep_mask |= (1u << 6);
    if (bi_ok && (c0 + 7) < r_end && k7 >= t_lb) keep_mask |= (1u << 7);
    if (__any_sync(0xffffffffu, keep_mask != 0u)) {
      const int my_n = __popc(keep_mask);
      if (my_n > 0) {
        int pos = atomicAdd(&s_cand_cnt, my_n);
        auto emit_one = [&](int j, uint32_t k16) __attribute__((always_inline)) {
          if (keep_mask & (1u << j)) {
            atomicAdd(&sm.hist[k16 >> 8], 1);
            if (pos < SmemTopkBmax16_2048::kMaxCands) {
              sm.cand_idx[pos] = c0 + j;
              sm.cand_key[pos] = static_cast<uint16_t>(k16);
            }
            ++pos;
          }
        };
        emit_one(0, k0); emit_one(1, k1); emit_one(2, k2); emit_one(3, k3);
        emit_one(4, k4); emit_one(5, k5); emit_one(6, k6); emit_one(7, k7);
      }
    }
  }
  __syncthreads();

  bmax16_suffix_sum_256(sm.hist, sm.wsum, tx);
  bmax16_find_thresh_256(sm.hist, kTopK, &s_thresh, tx);
  const uint32_t thresh_hi = static_cast<uint32_t>(s_thresh);
  const int above_hi = sm.hist[thresh_hi + 1];
  const int remain_hi = kTopK - above_hi;
  const bool take_all_hi = (sm.hist[thresh_hi] == kTopK);
  const int cand_cnt = s_cand_cnt;
  __syncthreads();

  auto warp_emit = [&](int idx, bool emit) __attribute__((always_inline)) {
    const uint32_t m = __ballot_sync(0xffffffffu, emit);
    if (m != 0u) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_out_cnt, __popc(m));
      wb = __shfl_sync(0xffffffffu, wb, 0);
      if (emit) {
        const int pos = wb + __popc(m & ((1u << lane) - 1u));
        if (pos < kTopK) out_row[pos] = idx;
      }
    }
  };

  sm.hist[tx] = 0;
  __syncthreads();

  if (cand_cnt <= SmemTopkBmax16_2048::kMaxCands) {
    const int c_iters = (cand_cnt + kThreads - 1) / kThreads;
    for (int it = 0; it < c_iters; ++it) {
      const int ci = it * kThreads + tx;
      const bool ok = (ci < cand_cnt);
      const uint32_t k16 = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
      const uint32_t hi = k16 >> 8;
      const bool emit = ok && (take_all_hi ? (hi >= thresh_hi) : (hi > thresh_hi));
      warp_emit(ok ? sm.cand_idx[ci] : 0, emit);
      if (ok && (!take_all_hi) && (hi == thresh_hi)) {
        atomicAdd(&sm.hist[k16 & 0xFFu], 1);
      }
    }
    __syncthreads();
    if (!take_all_hi) {
      bmax16_suffix_sum_256(sm.hist, sm.wsum, tx);
      bmax16_find_thresh_256(sm.hist, remain_hi, &s_thresh, tx);
      const uint32_t thresh_lo = static_cast<uint32_t>(s_thresh);
      const int above_lo = sm.hist[thresh_lo + 1];
      const int tie_need = remain_hi - above_lo;
      const int tie_base = above_hi + above_lo;
      __syncthreads();
      for (int it = 0; it < c_iters; ++it) {
        const int ci = it * kThreads + tx;
        const bool ok = (ci < cand_cnt);
        const uint32_t k16 = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
        const bool is_eq = ok && ((k16 >> 8) == thresh_hi);
        const uint32_t lo = k16 & 0xFFu;
        const int idx = ok ? sm.cand_idx[ci] : 0;
        warp_emit(idx, is_eq && (lo > thresh_lo));
        if (is_eq && (lo == thresh_lo)) {
          const int tp = atomicAdd(&s_tie_cnt, 1);
          if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = idx;
        }
      }
    }
  } else {
    // Exact fallback when >5120 candidates have key >= T_lb (large tie plateau)
    if (tx == 0) s_cand_cnt = 0;
    __syncthreads();
    for (int it = 0; it < total_iters; ++it) {
      const int bi = (it << 7) + (warp << 4) + blk_in_warp;
      const bool bi_ok = (bi < scan_blks);
      const int b = bi_ok ? (use_all ? bi : static_cast<int>(sm.surv[bi])) : 0;
      const int c0 = (b << 4) + (q_in_blk << 3);
      const uint4 v = bi_ok ? __ldg(reinterpret_cast<const uint4*>(row_logits + c0)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        for (int sub = 0; sub < 2; ++sub) {
          const int c = c0 + w * 2 + sub;
          const bool valid = bi_ok && (c < r_end);
          const uint32_t k16 = valid ? bmax16_half_to_key16(static_cast<uint16_t>(sub ? (words[w] >> 16) : (words[w] & 0xFFFFu))) : 0u;
          const uint32_t hi = k16 >> 8;
          const bool emit = valid && (take_all_hi ? (hi >= thresh_hi) : (hi > thresh_hi));
          warp_emit(c, emit);
          if (valid && (!take_all_hi) && (hi == thresh_hi)) {
            atomicAdd(&sm.hist[k16 & 0xFFu], 1);
            const int pos = atomicAdd(&s_cand_cnt, 1);
            if (pos < SmemTopkBmax16_2048::kMaxCands) {
              sm.cand_idx[pos] = c;
              sm.cand_key[pos] = static_cast<uint16_t>(k16 & 0xFFu);
            }
          }
        }
      }
    }
    __syncthreads();
    if (!take_all_hi) {
      bmax16_suffix_sum_256(sm.hist, sm.wsum, tx);
      bmax16_find_thresh_256(sm.hist, remain_hi, &s_thresh, tx);
      const uint32_t thresh_lo = static_cast<uint32_t>(s_thresh);
      const int above_lo = sm.hist[thresh_lo + 1];
      const int tie_need = remain_hi - above_lo;
      const int tie_base = above_hi + above_lo;
      const int eq_cnt = s_cand_cnt;
      __syncthreads();
      if (eq_cnt <= SmemTopkBmax16_2048::kMaxCands) {
        const int e_iters = (eq_cnt + kThreads - 1) / kThreads;
        for (int it = 0; it < e_iters; ++it) {
          const int ci = it * kThreads + tx;
          const bool ok = (ci < eq_cnt);
          const uint32_t lo = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
          const int idx = ok ? sm.cand_idx[ci] : 0;
          warp_emit(idx, ok && (lo > thresh_lo));
          if (ok && (lo == thresh_lo)) {
            const int tp = atomicAdd(&s_tie_cnt, 1);
            if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = idx;
          }
        }
      } else {
        for (int it = 0; it < total_iters; ++it) {
          const int bi = (it << 7) + (warp << 4) + blk_in_warp;
          const bool bi_ok = (bi < scan_blks);
          const int b = bi_ok ? (use_all ? bi : static_cast<int>(sm.surv[bi])) : 0;
          const int c0 = (b << 4) + (q_in_blk << 3);
          const uint4 v = bi_ok ? __ldg(reinterpret_cast<const uint4*>(row_logits + c0)) : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            for (int sub = 0; sub < 2; ++sub) {
              const int c = c0 + w * 2 + sub;
              const bool valid = bi_ok && (c < r_end);
              const uint32_t k16 = valid ? bmax16_half_to_key16(static_cast<uint16_t>(sub ? (words[w] >> 16) : (words[w] & 0xFFFFu))) : 0u;
              const bool is_eq = valid && ((k16 >> 8) == thresh_hi);
              const uint32_t lo = k16 & 0xFFu;
              warp_emit(c, is_eq && (lo > thresh_lo));
              if (is_eq && (lo == thresh_lo)) {
                const int tp = atomicAdd(&s_tie_cnt, 1);
                if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = c;
              }
            }
          }
        }
      }
    }
  }
}


// ============================================================================
// 14. Grouped-4 Exact Union-Deduped QSA Sparse Prefill (4 tokens x 4 heads = 16 Q rows/CTA)
//     - Lock-free 64 KB SMEM hash-set deduplicates union of 4 consecutive tokens' top-2048
//     - Exact 4-bit per-token mask -> 100% BIT-EXACT sparse attention, ZERO approximation!
//     - 4x better HMMA M-row utilization (16 vs 4) + up to 3.5x less K/V HBM2 bandwidth!
// ============================================================================
__device__ __forceinline__ void qsa_g4_e5m2_to_fp16_16(const uint4 raw, __half* dst) {
  const uint32_t* r = reinterpret_cast<const uint32_t*>(&raw);
  uint32_t out[8];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t b = r[w];
    out[2 * w] = ((b & 0x000000ffu) << 8) | (((b >> 8) & 0x000000ffu) << 24);
    out[2 * w + 1] = (((b >> 16) & 0x000000ffu) << 8) | (((b >> 24) & 0x000000ffu) << 24);
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(out + 4);
}

__global__ void __launch_bounds__(256, 1) qsa_union4_plan_kernel(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ seq_lens,
    int req_stride,
    int M_total,
    int q_offset,
    int topk,
    int max_u,
    uint32_t* __restrict__ union_packed,
    int32_t* __restrict__ union_len) {
  extern __shared__ uint32_t ht[];  // 16384 * 4B = 65536 B
  __shared__ int s_cnt;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int grp = blockIdx.x;
  const int q_base = q_offset + grp * 4;
  const int seq_len = seq_lens[0];
  const int req_idx = (req_stride == 0) ? 0 : req_indices[0];

#pragma unroll
  for (int i = 0; i < 64; ++i) {
    ht[i * 256 + tid] = 0xFFFFFFFFu;
  }
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  for (int g = 0; g < 4; ++g) {
    const int q_idx = q_base + g;
    if (q_idx >= M_total) break;
    const int visible = min(seq_len, q_idx + seq_len - M_total + 1);
    const int row_topk = min(topk, max(0, visible));
    const int32_t* row_idx = indices + static_cast<int64_t>(q_idx) * topk;
    const uint32_t bit = 1u << g;
    for (int j = tid; j < row_topk; j += 256) {
      const int val = __ldg(row_idx + j);
      if (val < 0 || val >= visible) continue;
      const int slot = (req_stride == 0) ? val : __ldg(req_to_token + static_cast<int64_t>(req_idx) * req_stride + val);
      if (slot < 0) continue;
      const uint32_t u_slot = static_cast<uint32_t>(slot);
      const uint32_t key_hi = u_slot << 4;
      // Locality-preserving block-16 hash (power-of-2 bitmask, keeps 16-token spans contiguous for L2!)
      uint32_t pos = ((((u_slot >> 4) * 40503u) & 1023u) << 4) | (u_slot & 15u);
      for (;;) {
        const uint32_t cur = ht[pos];
        if ((cur >> 4) == u_slot) {
          atomicOr(&ht[pos], bit);
          break;
        }
        if (cur == 0xFFFFFFFFu) {
          const uint32_t old = atomicCAS(&ht[pos], 0xFFFFFFFFu, key_hi | bit);
          if (old == 0xFFFFFFFFu) break;
          if ((old >> 4) == u_slot) {
            atomicOr(&ht[pos], bit);
            break;
          }
        }
        pos = (pos + 1u) & 16383u;
      }
    }
  }
  __syncthreads();

  uint32_t* dst = union_packed + static_cast<int64_t>(grp) * max_u;
  for (int i = 0; i < 64; ++i) {
    const uint32_t v = ht[i * 256 + tid];
    const bool ok = (v != 0xFFFFFFFFu);
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (m != 0u) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_cnt, __popc(m));
      wb = __shfl_sync(0xffffffffu, wb, 0);
      if (ok) {
        const int p = wb + __popc(m & ((1u << lane) - 1u));
        if (p < max_u) dst[p] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0) union_len[grp] = min(s_cnt, max_u);
}

template <typename KV>
__global__ void __launch_bounds__(256, 2) qsa_prefill_hmma_grouped4_kernel(
    const __half* __restrict__ q,
    const KV* __restrict__ k_cache,
    const KV* __restrict__ v_cache,
    const uint32_t* __restrict__ union_packed,
    const int32_t* __restrict__ union_len,
    int M_total,
    int q_offset,
    int max_u,
    float score_scale,
    __half* __restrict__ output) {
  constexpr int kDim = 256;
  constexpr int kBlockN = 32;
  constexpr int kKVStride = 264;
  constexpr float kLog2E = 1.4426950408889634f;

  const int grp = blockIdx.x;
  const int q_base = q_offset + grp * 4;
  const int rem = min(4, M_total - q_base);
  const int u_len = union_len[grp];

  __shared__ __half ks[kBlockN * kKVStride];   // 16,896 B
  __shared__ __half vs[kBlockN * kKVStride];   // 16,896 B
  __shared__ float s_part[4][16][33];          //  8,448 B
  __shared__ __half p_smem[16][36];            //  1,152 B
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];
  __shared__ uint8_t masks[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 2;            // 0..1 (2 tokens = 8 Q rows/warp)
  const int wd = warp & 3;             // 0..3 (64 dims/warp)
  const int d_base = wd * 64;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int r = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int row0 = (hi16 ? 4 : 0) | (lane & 1);
  const int row1 = row0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const float scale_log2 = score_scale * kLog2E;

  const int qrow_r = wm * 8 + r;
  const int tok_r = qrow_r >> 2;
  const int head_r = qrow_r & 3;
  uint4 q_reg[8];
  if (tok_r < rem) {
    const __half* qr_ptr = q + (static_cast<int64_t>(q_base + tok_r) * 4 + head_r) * kDim + d_base;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      q_reg[k] = __ldg(reinterpret_cast<const uint4*>(qr_ptr) + k);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = make_uint4(0u, 0u, 0u, 0u);
  }

  if (tid < 16) {
    sm_m[tid] = -1.0e30f;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 1.0f;
  }
  float o_acc[2][8];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[t][i] = 0.0f;

  // Each of 256 threads owns 2 KV slots (tl0 in 0..15, tl1 = tl0+16 in 16..31), 16 elems each!
  const int tl0 = tid >> 4;
  const int tl1 = tl0 + 16;
  const int d_off = (tid & 15) << 4;
  const int dst0 = tl0 * kKVStride + d_off;
  const int dst1 = tl1 * kKVStride + d_off;

  const int num_tiles = (u_len + kBlockN - 1) / kBlockN;
  const uint32_t* grp_packed = union_packed + static_cast<int64_t>(grp) * max_u;
  const __half* k_base_ptr = ks + (qp * 8 + r) * kKVStride + d_base;
  const int v_col0 = d_base + qp * 8 + (hi16 ? 4 : 0);
  const int v_col1 = v_col0 + 32;

  auto fetch_meta = [&](int tile_idx, int& s0, int& s1, uint8_t& m0, uint8_t& m1) {
    const int p0 = tile_idx * kBlockN + tl0;
    const int p1 = tile_idx * kBlockN + tl1;
    if (p0 < u_len) {
      const uint32_t pk = __ldg(grp_packed + p0);
      s0 = static_cast<int>(pk >> 4);
      m0 = static_cast<uint8_t>(pk & 0xFu);
    } else { s0 = -1; m0 = 0u; }
    if (p1 < u_len) {
      const uint32_t pk = __ldg(grp_packed + p1);
      s1 = static_cast<int>(pk >> 4);
      m1 = static_cast<uint8_t>(pk & 0xFu);
    } else { s1 = -1; m1 = 0u; }
  };

  auto load_2 = [&](const KV* cache, int s0, int s1, uint4& a0, uint4& a1, uint4& b0, uint4& b1) {
    if (s0 >= 0) {
      const int64_t b = static_cast<int64_t>(s0) * kDim + d_off;
      if constexpr (sizeof(KV) == 1) a0 = __ldg(reinterpret_cast<const uint4*>(cache + b));
      else { const uint4* p = reinterpret_cast<const uint4*>(cache + b); a0 = __ldg(p); a1 = __ldg(p + 1); }
    } else { a0 = make_uint4(0u,0u,0u,0u); a1 = make_uint4(0u,0u,0u,0u); }
    if (s1 >= 0) {
      const int64_t b = static_cast<int64_t>(s1) * kDim + d_off;
      if constexpr (sizeof(KV) == 1) b0 = __ldg(reinterpret_cast<const uint4*>(cache + b));
      else { const uint4* p = reinterpret_cast<const uint4*>(cache + b); b0 = __ldg(p); b1 = __ldg(p + 1); }
    } else { b0 = make_uint4(0u,0u,0u,0u); b1 = make_uint4(0u,0u,0u,0u); }
  };

  auto store_2 = [&](__half* sm_buf, int s0, int s1, const uint4& a0, const uint4& a1, const uint4& b0, const uint4& b1) {
    const uint4 z = make_uint4(0u,0u,0u,0u);
    if (s0 >= 0) {
      if constexpr (sizeof(KV) == 1) qsa_g4_e5m2_to_fp16_16(a0, sm_buf + dst0);
      else { reinterpret_cast<uint4*>(sm_buf + dst0)[0] = a0; reinterpret_cast<uint4*>(sm_buf + dst0)[1] = a1; }
    } else { reinterpret_cast<uint4*>(sm_buf + dst0)[0] = z; reinterpret_cast<uint4*>(sm_buf + dst0)[1] = z; }
    if (s1 >= 0) {
      if constexpr (sizeof(KV) == 1) qsa_g4_e5m2_to_fp16_16(b0, sm_buf + dst1);
      else { reinterpret_cast<uint4*>(sm_buf + dst1)[0] = b0; reinterpret_cast<uint4*>(sm_buf + dst1)[1] = b1; }
    } else { reinterpret_cast<uint4*>(sm_buf + dst1)[0] = z; reinterpret_cast<uint4*>(sm_buf + dst1)[1] = z; }
  };

  int cs0 = -1, cs1 = -1;
  uint8_t cm0 = 0u, cm1 = 0u;
  if (num_tiles > 0) {
    fetch_meta(0, cs0, cs1, cm0, cm1);
    if (d_off == 0) { masks[tl0] = cm0; masks[tl1] = cm1; }
    uint4 ka0, ka1, kb0, kb1;
    load_2(k_cache, cs0, cs1, ka0, ka1, kb0, kb1);
    store_2(ks, cs0, cs1, ka0, ka1, kb0, kb1);
  }
  __syncthreads();

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tb = tile * kBlockN;
    const int tile_tokens = min(kBlockN, u_len - tb);

    // Issue V[tile] HBM loads BEFORE Q@K^T HMMA to overlap HBM2 latency with Tensor Cores!
    uint4 va0, va1, vb0, vb1;
    load_2(v_cache, cs0, cs1, va0, va1, vb0, vb1);

    // Stage 1: Q[8, 64] @ K[32, 64]^T -> s_part[wd][wm*8 + row][32]
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 kb = *reinterpret_cast<const uint4*>(k_base_ptr + k * 8);
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
      const unsigned* A = reinterpret_cast<const unsigned*>(&q_reg[k]);
      SM70_GDP_HMMA_RC(s_acc, A[0], A[1], B[0], B[1]);
      SM70_GDP_HMMA_RC(s_acc, A[2], A[3], B[2], B[3]);
    }
    const int qr0 = wm * 8 + row0;
    const int qr1 = wm * 8 + row1;
    s_part[wd][qr0][base_col + 0] = s_acc[0]; s_part[wd][qr0][base_col + 1] = s_acc[1];
    s_part[wd][qr0][base_col + 4] = s_acc[4]; s_part[wd][qr0][base_col + 5] = s_acc[5];
    s_part[wd][qr1][base_col + 0] = s_acc[2]; s_part[wd][qr1][base_col + 1] = s_acc[3];
    s_part[wd][qr1][base_col + 4] = s_acc[6]; s_part[wd][qr1][base_col + 5] = s_acc[7];

    // Commit V[tile] into vs and prefetch tile+1 metadata
    store_2(vs, cs0, cs1, va0, va1, vb0, vb1);
    int ns0 = -1, ns1 = -1;
    uint8_t nm0 = 0u, nm1 = 0u;
    if (tile + 1 < num_tiles) {
      fetch_meta(tile + 1, ns0, ns1, nm0, nm1);
    }
    __syncthreads();

    // Issue K[tile+1] HBM loads BEFORE Softmax + P@V!
    uint4 ka0, ka1, kb0, kb1;
    if (tile + 1 < num_tiles) {
      load_2(k_cache, ns0, ns1, ka0, ka1, kb0, kb1);
    }

    // Stage 2: Exact per-token masked online softmax (8 warps x 2 Q-rows = 16 Q-rows!)
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int qrow = warp * 2 + ri;
      const int tok = qrow >> 2;
      const int n = lane;
      const bool valid = (tok < rem) && (n < tile_tokens) && (((masks[n] >> tok) & 1u) != 0u);
      float sc = -1.0e30f;
      if (valid) {
        sc = (s_part[0][qrow][n] + s_part[1][qrow][n]) + (s_part[2][qrow][n] + s_part[3][qrow][n]);
      }
      float loc_max = sc;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_old = sm_m[qrow];
      const float m_new = fmaxf(m_old, loc_max);
      const float alpha = (m_old > -1.0e29f) ? exp2f((m_old - m_new) * scale_log2) : 0.f;
      const float p = (valid && loc_max > -1.0e29f) ? exp2f((sc - m_new) * scale_log2) : 0.f;
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      p_smem[qrow][n] = __float2half_rn(p);
      if (lane == 0) {
        sm_m[qrow] = m_new;
        sm_l[qrow] = sm_l[qrow] * alpha + loc_sum;
        sm_alpha[qrow] = alpha;
      }
    }
    __syncthreads();

    // Stage 3: Rescale + O += P[8, 32] @ V[32, 64]
    const float a0 = sm_alpha[qr0];
    const float a1 = sm_alpha[qr1];
    if (a0 != 1.0f) {
      o_acc[0][0] *= a0; o_acc[0][1] *= a0; o_acc[0][4] *= a0; o_acc[0][5] *= a0;
      o_acc[1][0] *= a0; o_acc[1][1] *= a0; o_acc[1][4] *= a0; o_acc[1][5] *= a0;
    }
    if (a1 != 1.0f) {
      o_acc[0][2] *= a1; o_acc[0][3] *= a1; o_acc[0][6] *= a1; o_acc[0][7] *= a1;
      o_acc[1][2] *= a1; o_acc[1][3] *= a1; o_acc[1][6] *= a1; o_acc[1][7] *= a1;
    }
    const __half* p_ptr = &p_smem[qrow_r][0];
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 pa = *reinterpret_cast<const uint2*>(p_ptr + kk);
      const uint2 v_b0 = *reinterpret_cast<const uint2*>(vs + (kk + kB) * kKVStride + v_col0);
      const uint2 v_b1 = *reinterpret_cast<const uint2*>(vs + (kk + kB) * kKVStride + v_col1);
      SM70_GDP_HMMA_RR(o_acc[0], pa.x, pa.y, v_b0.x, v_b0.y);
      SM70_GDP_HMMA_RR(o_acc[1], pa.x, pa.y, v_b1.x, v_b1.y);
    }

    // Commit K[tile+1] and masks[tile+1]
    if (tile + 1 < num_tiles) {
      if (d_off == 0) { masks[tl0] = nm0; masks[tl1] = nm1; }
      store_2(ks, ns0, ns1, ka0, ka1, kb0, kb1);
      cs0 = ns0; cs1 = ns1; cm0 = nm0; cm1 = nm1;
    }
    __syncthreads();
  }

  // Stage 4: Normalize & store FP16 output
  const int qr0 = wm * 8 + row0;
  const int qr1 = wm * 8 + row1;
  const int t0 = qr0 >> 2, h0 = qr0 & 3;
  const int t1 = qr1 >> 2, h1 = qr1 & 3;
  if (t0 < rem) {
    const float inv0 = (sm_l[qr0] > 0.f) ? (1.f / sm_l[qr0]) : 0.f;
    __half* o0 = output + (static_cast<int64_t>(q_base + t0) * 4 + h0) * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o0 + 0)  = __halves2half2(__float2half_rn(o_acc[0][0] * inv0), __float2half_rn(o_acc[0][1] * inv0));
    *reinterpret_cast<__half2*>(o0 + 4)  = __halves2half2(__float2half_rn(o_acc[0][4] * inv0), __float2half_rn(o_acc[0][5] * inv0));
    *reinterpret_cast<__half2*>(o0 + 32) = __halves2half2(__float2half_rn(o_acc[1][0] * inv0), __float2half_rn(o_acc[1][1] * inv0));
    *reinterpret_cast<__half2*>(o0 + 36) = __halves2half2(__float2half_rn(o_acc[1][4] * inv0), __float2half_rn(o_acc[1][5] * inv0));
  }
  if (t1 < rem) {
    const float inv1 = (sm_l[qr1] > 0.f) ? (1.f / sm_l[qr1]) : 0.f;
    __half* o1 = output + (static_cast<int64_t>(q_base + t1) * 4 + h1) * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o1 + 0)  = __halves2half2(__float2half_rn(o_acc[0][2] * inv1), __float2half_rn(o_acc[0][3] * inv1));
    *reinterpret_cast<__half2*>(o1 + 4)  = __halves2half2(__float2half_rn(o_acc[0][6] * inv1), __float2half_rn(o_acc[0][7] * inv1));
    *reinterpret_cast<__half2*>(o1 + 32) = __halves2half2(__float2half_rn(o_acc[1][2] * inv1), __float2half_rn(o_acc[1][3] * inv1));
    *reinterpret_cast<__half2*>(o1 + 36) = __halves2half2(__float2half_rn(o_acc[1][6] * inv1), __float2half_rn(o_acc[1][7] * inv1));
  }
}




// ============================================================================
// Ported Split-KV HBM2 QSA Decode (4Q / 1KV, D=256, E5M2 or FP16, ZERO PCIe!)
// ============================================================================
namespace qsa_dec {
#include <mma.h>

#include <cstdint>
#include <type_traits>


constexpr int kThreads = 512;
constexpr int kBlockN = 32;          // tokens per tile (smem-bounded)
constexpr int kDim = 256;
constexpr int kPairsPerLane = (kDim / 2) / 32;  // half2 pairs per lane (4)
constexpr int kAccPerLane = 2 * kPairsPerLane;  // fp32 accumulators per lane
constexpr int kPageSize = 16;        // KV cache tokens per page
constexpr int kKVStride = 264;       // padded smem row stride (half units)
constexpr int kSmemKV = kBlockN * kKVStride;  // halves per K or V tile
constexpr float kLog2E = 1.4426950408889634f;

constexpr int kIndexerThreads = 256;
constexpr int kIndexerWarps = kIndexerThreads / 32;
constexpr int kIndexerHeads = 4;
constexpr int kIndexerDim = 128;
constexpr int kIndexerPageSize = 4;
constexpr int kIndexerKeysPerWarp = 8;
constexpr int kIndexerKeysPerBlock = kIndexerWarps * kIndexerKeysPerWarp;

__device__ __forceinline__ void e5m2_to_fp16_16(const uint4 raw, half* dst) {
  // E5M2 shares sign/exponent bit positions with FP16: each byte shifted left
  // by 8 is an exact value conversion, and the 16 output halves must keep the
  // same dim order as the 16 input bytes. Each 32-bit input word b = [b0..b3]
  // produces one uint32 pair [fp16(b0), fp16(b1)] and one [fp16(b2), fp16(b3)];
  // the pairs go to consecutive uint32 slots so dim order is preserved.
  const uint32_t* r = reinterpret_cast<const uint32_t*>(&raw);
  uint32_t out[8];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t b = r[w];
    out[2 * w] = (b & 0x000000ffu) << 8 | ((b >> 8) & 0x000000ffu) << 24;
    out[2 * w + 1] = ((b >> 16) & 0x000000ffu) << 8 |
                     ((b >> 24) & 0x000000ffu) << 24;
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(out + 4);
}

// Load one K/V token tile into shared memory. The cache element type selects
// the read path: the E5M2 byte cache is read as one 16-byte vector per thread
// and dequantized to FP16; an FP16 cache is read as two 16-byte vectors per
// thread and copied directly. Both write 16 FP16 values per thread to the same
// smem row layout, so the QK/softmax/PV math that reads ks/vs is dtype-agnostic.
template <typename KV, int kLoadThreads = kThreads>
__device__ __forceinline__ void load_kv_tile(const KV* __restrict__ k_cache,
                                             const KV* __restrict__ v_cache,
                                             const int* __restrict__ slots,
                                             const int tile_tokens, const int tid,
                                             __half* __restrict__ ks,
                                             __half* __restrict__ vs) {
  constexpr int kLoadIters = (kBlockN * (kDim / 16) + kLoadThreads - 1) / kLoadThreads;
#pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int vector = tid + it * kLoadThreads;
    const int off = vector << 4;       // 16 elements per thread
    const int tok_local = off >> 8;    // 256 elements per token row
    const int d_off = off & 255;       // dim offset, 16-aligned
    const int dst = tok_local * kKVStride + d_off;
    const int slot = slots[tok_local];
    uint4* dk = reinterpret_cast<uint4*>(ks + dst);
    uint4* dv = reinterpret_cast<uint4*>(vs + dst);
    if (tok_local < tile_tokens && slot >= 0) {
      const int64_t base = (int64_t)slot * kDim + d_off;
      if constexpr (sizeof(KV) == 1) {
        // E5M2 byte cache: base is in bytes, one 16-byte vector per thread.
        e5m2_to_fp16_16(*reinterpret_cast<const uint4*>(k_cache + base),
                        ks + dst);
        e5m2_to_fp16_16(*reinterpret_cast<const uint4*>(v_cache + base),
                        vs + dst);
      } else {
        // FP16 cache: base is in halves, two 16-byte vectors per thread.
        const uint4* sk = reinterpret_cast<const uint4*>(k_cache + base);
        const uint4* sv = reinterpret_cast<const uint4*>(v_cache + base);
        dk[0] = sk[0];
        dk[1] = sk[1];
        dv[0] = sv[0];
        dv[1] = sv[1];
      }
    } else {
      // Out-of-range token or invalid slot: zero the 16 FP16 smem slots,
      // matching the E5M2 path's zero dequant.
      const uint4 zero = make_uint4(0, 0, 0, 0);
      dk[0] = zero;
      dk[1] = zero;
      dv[0] = zero;
      dv[1] = zero;
    }
  }
}


// latency in half, eliminating the probs SMEM array & second barrier, and
// doubling CTA occupancy on Volta 96 KB SMEM.
template <typename KV, int kG = 4>
__global__ void __launch_bounds__(kG * 64, 2)
qsa_decode_partial_g4_kernel(
    const __half* __restrict__ q, const KV* __restrict__ k_cache,
    const KV* __restrict__ v_cache,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_indices, const int* __restrict__ indices,
    const int* __restrict__ seq_lens, const int q_stride, const int req_stride, const int topk,
    const int max_splits, const int min_tokens_per_split,
    const float score_scale, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  constexpr int kG4Threads = kG * 64;
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;
  const int seq_len = seq_lens[seq_id];
  const bool compressed_g4 = (topk == 512 && req_stride > 0);
  const int eff_topk = compressed_g4 ? 2051 : topk;
  const int context = min(seq_len, eff_topk);
  const int valid_tokens = compressed_g4 ? (min(seq_len >> 2, 512) << 2) : context;
  const int tail_count = compressed_g4 ? (seq_len & 3) : 0;
  const int tail_start = seq_len & ~3;
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) {
    return;
  }
  const int split_len = (context + active_splits - 1) / active_splits;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    return;
  }

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kG * kDim];
  __shared__ float s_half[kG * 2 * kBlockN];
  __shared__ int slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r = warp >> 1;     // head 0..3
  const int dh = warp & 1;     // dim half 0..1 (d = dh*128 .. dh*128+127)
  const int req_index = (req_stride == 0) ? 0 : req_indices[seq_id];
  const float scale_log2 = score_scale * kLog2E;

  // Load Q[seq_id, 4, 256] (1024 halfs = 4 halfs/thread)
  const uint2* q_u2 = reinterpret_cast<const uint2*>(q + (int64_t)seq_id * q_stride);
  reinterpret_cast<uint2*>(qs)[tid] = __ldg(q_u2 + tid);

  float m_row = -1.0e30f;
  float l_row = 0.f;
  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  __syncthreads();

  const __half2* qr_half = reinterpret_cast<const __half2*>(qs + r * kDim + dh * 128);
  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      if (selected < split_end) {
        int val = -1;
        if (compressed_g4) {
          if (selected < valid_tokens) {
            const int blk = __ldg(indices + (int64_t)seq_id * 512 + (selected >> 2));
            if (blk >= 0) val = (blk << 2) | (selected & 3);
          } else if (selected < valid_tokens + tail_count) {
            val = tail_start + (selected - valid_tokens);
          }
        } else {
          val = __ldg(indices + (int64_t)seq_id * topk + selected);
        }
        if (req_stride == 0) {
          slot = val;
        } else if (val >= 0 && val < seq_len) {
          slot = __ldg(req_to_token + (int64_t)req_index * req_stride + val);
        }
      }
      slots[tid] = slot;
    }
    __syncthreads();

    load_kv_tile<KV, kG4Threads>(k_cache, v_cache, slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    // Half-dim Q*K dot product: 64 half2s = 16 iters x 4 half2s (2x fewer ops!)
    const __half2* krow =
        reinterpret_cast<const __half2*>(ks + lane * kKVStride + dh * 128);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      const float2 q0 = __half22float2(qr_half[4 * h]);
      const float2 k0 = __half22float2(krow[4 * h]);
      const float2 q1 = __half22float2(qr_half[4 * h + 1]);
      const float2 k1 = __half22float2(krow[4 * h + 1]);
      const float2 q2 = __half22float2(qr_half[4 * h + 2]);
      const float2 k2 = __half22float2(krow[4 * h + 2]);
      const float2 q3 = __half22float2(qr_half[4 * h + 3]);
      const float2 k3 = __half22float2(krow[4 * h + 3]);
      acc0 = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, acc0));
      acc1 = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, acc1));
      acc2 = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, acc2));
      acc3 = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, acc3));
    }
    s_half[(r * 2 + dh) * kBlockN + lane] = (acc0 + acc1) + (acc2 + acc3);
    __syncthreads();

    // Both warps of head r combine half-scores and run identical register softmax
    const bool valid_tok = (lane < tile_tokens && slots[lane] >= 0);
    const float sc = valid_tok
        ? (s_half[(r * 2) * kBlockN + lane] + s_half[(r * 2 + 1) * kBlockN + lane])
        : -1.0e30f;

    float loc_max = sc;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
    }
    const float m_new = fmaxf(m_row, loc_max);
    const float alpha = exp2f((m_row - m_new) * scale_log2);
    m_row = m_new;
    l_row *= alpha;
    if (alpha != 1.f) {
      o_acc[0] *= alpha;
      o_acc[1] *= alpha;
      o_acc[2] *= alpha;
      o_acc[3] *= alpha;
    }
    const float p_lane = valid_tok ? exp2f((sc - m_new) * scale_log2) : 0.f;
    float loc_sum = p_lane;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
    }
    l_row += loc_sum;

    // P*V over half-dim (128 dims -> 2 half2s/lane, p broadcast via warp shuffle!)
    const int v_col_h2 = dh * 64 + lane;
    for (int n = 0; n < tile_tokens; ++n) {
      const float p = __shfl_sync(0xffffffffu, p_lane, n);
      if (p == 0.f) continue;
      const __half2* vrow = reinterpret_cast<const __half2*>(vs + n * kKVStride);
      const float2 v0 = __half22float2(vrow[v_col_h2]);
      const float2 v1 = __half22float2(vrow[v_col_h2 + 32]);
      o_acc[0] = fmaf(p, v0.x, o_acc[0]);
      o_acc[1] = fmaf(p, v0.y, o_acc[1]);
      o_acc[2] = fmaf(p, v1.x, o_acc[2]);
      o_acc[3] = fmaf(p, v1.y, o_acc[3]);
    }
    __syncthreads();
  }

  const float inv_l = l_row > 0.f ? 1.f / l_row : 0.f;
  __half2* out_h2 = reinterpret_cast<__half2*>(
      partial_o + (((int64_t)seq_id * max_splits + split_id) * kG + r) * kDim + dh * 128);
  out_h2[lane] = __floats2half2_rn(o_acc[0] * inv_l, o_acc[1] * inv_l);
  out_h2[lane + 32] = __floats2half2_rn(o_acc[2] * inv_l, o_acc[3] * inv_l);
  if (dh == 0 && lane == 0) {
    partial_lse[((int64_t)seq_id * max_splits + split_id) * kG + r] =
        l_row > 0.f ? __log2f(l_row) + m_row * scale_log2 : -1.0e30f;
  }
}



__global__ void __launch_bounds__(128, 4)
qsa_decode_combine_g4_kernel(
    const __half* __restrict__ partial_o,   // [B, max_splits, 4, 256]
    const float* __restrict__ partial_lse,  // [B, max_splits, 4] (log2!)
    const int32_t* __restrict__ seq_lens,   // [B]
    __half* __restrict__ out,               // [B, 4, 256]
    int B, int topk, int max_splits, int min_tokens_per_split) {
  // 1 block per (b, head), 128 threads -> 2 dims per thread!
  const int b = blockIdx.y;
  const int h = blockIdx.x;
  const int tid = threadIdx.x; // 0..127 -> half2 col tid
  if (b >= B) return;
  const int ctx = min(seq_lens[b], topk);
  const int active = min(max_splits, max(1, (ctx + min_tokens_per_split - 1) / min_tokens_per_split));
  float m_max = -1.0e30f;
  for (int s = 0; s < active; ++s) {
    const float lse = partial_lse[((int64_t)b * max_splits + s) * 4 + h];
    if (lse > -1.0e29f) m_max = fmaxf(m_max, lse);
  }
  float sum_w = 0.f, a0 = 0.f, a1 = 0.f;
  for (int s = 0; s < active; ++s) {
    const int64_t p_idx = ((int64_t)b * max_splits + s) * 4 + h;
    const float lse = partial_lse[p_idx];
    if (lse > -1.0e29f) {
      const float w = exp2f(lse - m_max);
      sum_w += w;
      const __half2 v = reinterpret_cast<const __half2*>(partial_o + p_idx * 256)[tid];
      a0 = fmaf(__low2float(v), w, a0);
      a1 = fmaf(__high2float(v), w, a1);
    }
  }
  const float inv = (sum_w > 0.f) ? (1.0f / sum_w) : 0.f;
  reinterpret_cast<__half2*>(out + ((int64_t)b * 4 + h) * 256)[tid] =
      __floats2half2_rn(a0 * inv, a1 * inv);
}

}  // namespace qsa_dec

// ============================================================================
// Pure-CUDA Primitives: Embed, RMSNorm, LayerNorm, Add, Conv1d, KV-Write,
// Paged Indexer bmax16 Decode, and Utility Kernels
// ============================================================================
__global__ void __launch_bounds__(256, 4)
vocab_parallel_embed_kernel(
    const int32_t* __restrict__ ids, const __half* __restrict__ w, __half* __restrict__ out,
    int M, int H, int vocab_start, int local_V) {
  const int tok = blockIdx.y;
  const int col8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (tok >= M || col8 >= H) return;
  const int id = ids[tok] - vocab_start;
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H + col8);
  if (id >= 0 && id < local_V) {
    *dst = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(id) * H + col8);
  } else {
    *dst = make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ float block_sum_256(float v) {
  v = warp_sum(v);
  __shared__ float sm[8];
  const int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  float out = 0.0f;
  if (tid < 8) {
    out = sm[tid];
    for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(0xffu, out, off);
    if (tid == 0) sm[0] = out;
  }
  __syncthreads();
  return sm[0];
}

__global__ void __launch_bounds__(256, 4)
rmsnorm_f16_kernel(
    const __half* __restrict__ x, const __half* __restrict__ w, __half* __restrict__ out,
    int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const __half* xr = x + static_cast<int64_t>(row) * H;
  __half* orow = out + static_cast<int64_t>(row) * H;
  float ss = 0.0f;
  const int H2 = H >> 1;
  const __half2* x2 = reinterpret_cast<const __half2*>(xr);
  for (int i = tid; i < H2; i += 256) {
    const float2 f = __half22float2(x2[i]);
    ss += f.x * f.x + f.y * f.y;
  }
  ss = block_sum_256(ss);
  const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);
  __half2* o2 = reinterpret_cast<__half2*>(orow);
  for (int i = tid; i < H2; i += 256) {
    const float2 fx = __half22float2(x2[i]);
    const float2 fw = __half22float2(w2[i]);
    o2[i] = __floats2half2_rn(fx.x * inv * fw.x, fx.y * inv * fw.y);
  }
}

__global__ void __launch_bounds__(256, 4)
rmsnorm_add_f16_kernel(
    const __half* __restrict__ x, __half* __restrict__ res,
    const __half* __restrict__ w, __half* __restrict__ out,
    int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int H2 = H >> 1;
  const __half2* x2 = reinterpret_cast<const __half2*>(x + static_cast<int64_t>(row) * H);
  __half2* r2 = reinterpret_cast<__half2*>(res + static_cast<int64_t>(row) * H);
  float ss = 0.0f;
  for (int i = tid; i < H2; i += 256) {
    const float2 fx = __half22float2(x2[i]);
    const float2 fr = __half22float2(r2[i]);
    const float s0 = fx.x + fr.x, s1 = fx.y + fr.y;
    r2[i] = __floats2half2_rn(s0, s1);
    const float2 fq = __half22float2(r2[i]);
    ss += fq.x * fq.x + fq.y * fq.y;
  }
  ss = block_sum_256(ss);
  const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);
  __half2* o2 = reinterpret_cast<__half2*>(out + static_cast<int64_t>(row) * H);
  for (int i = tid; i < H2; i += 256) {
    const float2 fr = __half22float2(r2[i]);
    const float2 fw = __half22float2(w2[i]);
    o2[i] = __floats2half2_rn(fr.x * inv * fw.x, fr.y * inv * fw.y);
  }
}

__global__ void __launch_bounds__(256, 4)
layernorm_f16_kernel(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ b, __half* __restrict__ out,
    int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int H2 = H >> 1;
  const __half2* x2 = reinterpret_cast<const __half2*>(x + static_cast<int64_t>(row) * H);
  float s = 0.f, ss = 0.f;
  for (int i = tid; i < H2; i += 256) {
    const float2 f = __half22float2(x2[i]);
    s += f.x + f.y;
    ss += f.x * f.x + f.y * f.y;
  }
  const float mean = block_sum_256(s) / static_cast<float>(H);
  const float var = fmaxf(block_sum_256(ss) / static_cast<float>(H) - mean * mean, 0.0f);
  const float inv = rsqrtf(var + eps);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);
  const __half2* b2 = b ? reinterpret_cast<const __half2*>(b) : nullptr;
  __half2* o2 = reinterpret_cast<__half2*>(out + static_cast<int64_t>(row) * H);
  for (int i = tid; i < H2; i += 256) {
    const float2 fx = __half22float2(x2[i]);
    const float2 fw = __half22float2(w2[i]);
    const float2 fb = b2 ? __half22float2(b2[i]) : make_float2(0.f, 0.f);
    o2[i] = __floats2half2_rn((fx.x - mean) * inv * fw.x + fb.x,
                              (fx.y - mean) * inv * fw.y + fb.y);
  }
}

__global__ void __launch_bounds__(256, 4)
add_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ out, int64_t n2) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n2) return;
  const float2 fa = __half22float2(reinterpret_cast<const __half2*>(a)[i]);
  const float2 fb = __half22float2(reinterpret_cast<const __half2*>(b)[i]);
  reinterpret_cast<__half2*>(out)[i] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
}

// Causal Depthwise Conv1d (width=4) + SiLU for GDP local_qkv_dim=4224
// 2D time-tiled (64 tokens/CTA x 256 channels/CTA): fills all 80 SMs (~50x faster than serial!)
__global__ void __launch_bounds__(256, 4)
causal_conv1d_silu_prefill_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_states,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ cu_seqlens,
    const uint8_t* __restrict__ has_init,
    __half* __restrict__ qkv_out,
    int D, int qkv_stride) {
  constexpr int kTileT = 64;
  const int seq = static_cast<int>(blockIdx.z);
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  const int t0 = cu_seqlens[seq];
  const int t1 = cu_seqlens[seq + 1];
  const int L = t1 - t0;
  const int tile_off = static_cast<int>(blockIdx.y) * kTileT;
  if (tile_off >= L) return;

  const int t_beg = t0 + tile_off;
  const int t_end = min(t1, t_beg + kTileT);
  const int slot = slot_ids[seq];
  const __half* cw = conv_w + static_cast<int64_t>(d) * 4;
  const float w0 = __half2float(__ldg(cw + 0));
  const float w1 = __half2float(__ldg(cw + 1));
  const float w2 = __half2float(__ldg(cw + 2));
  const float w3 = __half2float(__ldg(cw + 3));

  const bool use_init = (has_init && has_init[seq] && slot >= 0);
  const __half* st_in = use_init ? (conv_states + static_cast<int64_t>(slot) * 3 * D + d) : nullptr;
  auto load_halo = [&](int rel) -> float {
    if (rel >= 0) return __half2float(__ldg(qkv_in + static_cast<int64_t>(t0 + rel) * qkv_stride + d));
    return st_in ? __half2float(__ldg(st_in + static_cast<int64_t>(rel + 3) * D)) : 0.0f;
  };
  float s0 = load_halo(tile_off - 3);
  float s1 = load_halo(tile_off - 2);
  float s2 = load_halo(tile_off - 1);

  for (int t = t_beg; t < t_end; ++t) {
    const float x = __half2float(__ldg(qkv_in + static_cast<int64_t>(t) * qkv_stride + d));
    const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
    const float act = y / (1.0f + __expf(-y));
    qkv_out[static_cast<int64_t>(t) * D + d] = __float2half_rn(act);
    s0 = s1; s1 = s2; s2 = x;
  }
  if (t_end == t1 && slot >= 0) {
    __half* st = conv_states + static_cast<int64_t>(slot) * 3 * D + d;
    st[0] = __float2half_rn(s0);
    st[D] = __float2half_rn(s1);
    st[2 * D] = __float2half_rn(s2);
  }
}

__global__ void __launch_bounds__(256, 4)
causal_conv1d_silu_decode_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_states,
    const int32_t* __restrict__ slot_ids,
    __half* __restrict__ qkv_out,
    int B, int D, int qkv_stride) {
  const int b = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (b >= B || d >= D) return;
  const int slot = slot_ids[b];
  if (slot < 0) {
    qkv_out[static_cast<int64_t>(b) * D + d] = __float2half_rn(0.0f);
    return;
  }
  const __half* cw = conv_w + static_cast<int64_t>(d) * 4;
  __half* st = conv_states + static_cast<int64_t>(slot) * 3 * D + d;
  const float s0 = __half2float(st[0]);
  const float s1 = __half2float(st[D]);
  const float s2 = __half2float(st[2 * D]);
  const float x  = __half2float(qkv_in[static_cast<int64_t>(b) * qkv_stride + d]);
  const float y = __half2float(cw[0]) * s0 + __half2float(cw[1]) * s1 +
                  __half2float(cw[2]) * s2 + __half2float(cw[3]) * x;
  qkv_out[static_cast<int64_t>(b) * D + d] = __float2half_rn(y / (1.0f + __expf(-y)));
  st[0] = __float2half_rn(s1);
  st[D] = __float2half_rn(s2);
  st[2 * D] = __float2half_rn(x);
}

__global__ void __launch_bounds__(256, 4)
causal_conv1d_silu_verify_kernel(
    const __half* __restrict__ qkv_in,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_states,
    __half* __restrict__ inter_conv,
    const int32_t* __restrict__ slot_ids,
    __half* __restrict__ qkv_out,
    int B, int K, int D, int qkv_stride) {
  const int b = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (b >= B || d >= D) return;
  const int slot = slot_ids[b];
  if (slot < 0) return;
  const __half* cw = conv_w + static_cast<int64_t>(d) * 4;
  const float w0 = __half2float(cw[0]);
  const float w1 = __half2float(cw[1]);
  const float w2 = __half2float(cw[2]);
  const float w3 = __half2float(cw[3]);
  const __half* st = conv_states + static_cast<int64_t>(slot) * 3 * D + d;
  float s0 = __half2float(st[0]);
  float s1 = __half2float(st[D]);
  float s2 = __half2float(st[2 * D]);
  for (int k = 0; k < K; ++k) {
    const int tok = b * K + k;
    const float x = __half2float(qkv_in[static_cast<int64_t>(tok) * qkv_stride + d]);
    const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[static_cast<int64_t>(tok) * D + d] = __float2half_rn(y / (1.0f + __expf(-y)));
    s0 = s1; s1 = s2; s2 = x;
    __half* dst = inter_conv + static_cast<int64_t>(b * K + k) * 3 * D + d;
    dst[0] = __float2half_rn(s0);
    dst[D] = __float2half_rn(s1);
    dst[2 * D] = __float2half_rn(s2);
  }
}

__global__ void __launch_bounds__(256, 4)
gdp_commit_verify_state_kernel(
    __half* __restrict__ conv_states, const __half* __restrict__ inter_conv,
    __half* __restrict__ ssm_states,  const __half* __restrict__ inter_ssm,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ accept_idx,
    int B, int K, int conv_elems, int ssm_elems) {
  const int b = blockIdx.y;
  if (b >= B) return;
  const int slot = slot_ids[b];
  const int ak = accept_idx[b];
  if (slot < 0 || ak < 0 || ak >= K) return;
  const int idx8 = (blockIdx.x * 256 + threadIdx.x) * 8;
  const int64_t src_k = static_cast<int64_t>(b) * K + ak;
  if (idx8 < conv_elems) {
    *reinterpret_cast<uint4*>(conv_states + static_cast<int64_t>(slot) * conv_elems + idx8) =
        *reinterpret_cast<const uint4*>(inter_conv + src_k * conv_elems + idx8);
  }
  if (idx8 < ssm_elems) {
    *reinterpret_cast<uint4*>(ssm_states + static_cast<int64_t>(slot) * ssm_elems + idx8) =
        *reinterpret_cast<const uint4*>(inter_ssm + src_k * ssm_elems + idx8);
  }
}

// ============================================================================
// 5B. Fused 3-in-1 GDP Decode + Fused 3-in-1 GDP Verify with Deferred Replay!
//     (HV=6, Dk=128, Dv=64, HH=3, ConvK=4, D_QKV=4224, QKV_STRIDE=4608)
//     - Eliminates 96->32 launches/step (Decode & Verify)
//     - Eliminates ALL 32 gdp_commit_verify_state_f16 launches & 241.5 MiB inter_ssm/conv!
//     - Zero atomics & zero scratch for GRID_X==1 (B>=9); L2-coherent self-resetting
//       acq_rel atomics for GRID_X in {8, 4, 2} (B<=8). Strictly 0 spills!
// ============================================================================
__device__ __forceinline__ uint32_t gdp_atomic_add_acq_rel_gpu(uint32_t* ptr, uint32_t val) {
  uint32_t prev;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
  return prev;
}

__device__ __forceinline__ void gdp_st_rel_f32(float* ptr, float v) {
  asm volatile("st.release.gpu.global.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ float gdp_ld_acq_f32(const float* ptr) {
  float v;
  asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void gdp_load_s_fp16(
    const __half* state_base, int v0, int k0, float S_row[4]) {
  const uint2 hv = __ldcs(reinterpret_cast<const uint2*>(state_base + v0 * 128 + k0));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
  S_row[0] = f0.x; S_row[1] = f0.y; S_row[2] = f1.x; S_row[3] = f1.y;
}

__device__ __forceinline__ void gdp_store_s_fp16_round(
    __half* state_base, int v0, int k0, float S_row[4], bool round_regs) {
  const __half2 h0 = __floats2half2_rn(S_row[0], S_row[1]);
  const __half2 h1 = __floats2half2_rn(S_row[2], S_row[3]);
  const uint2 pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                              *reinterpret_cast<const uint32_t*>(&h1));
  __stcs(reinterpret_cast<uint2*>(state_base + v0 * 128 + k0), pk);
  if (round_regs) {
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    S_row[0] = f0.x; S_row[1] = f0.y; S_row[2] = f1.x; S_row[3] = f1.y;
  }
}

template <int GRID_X, int THREADS, int V_PER_WARP, int MIN_BLOCKS>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS)
gdp_decode_fused_3in1_kernel(
    const __half* __restrict__ qkv_gate,
    const __half* __restrict__ decay_beta,
    const __half* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm_w,
    __half* __restrict__ conv_states,
    __half* __restrict__ ssm_states,
    float* __restrict__ o_scratch,
    uint32_t* __restrict__ conv_done,
    uint32_t* __restrict__ norm_done,
    const int32_t* __restrict__ slot_ids,
    __half* __restrict__ normed_o,
    int B, float scale, float rms_eps) {
  constexpr int kHV = 6;
  constexpr int kDQkv = 4224;
  constexpr int kQkvStride = 4608;
  constexpr int kDbStride = 24;
  constexpr int kVCnt = 64 / GRID_X;
  constexpr int kQkIters = 512 / THREADS;

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int b = by / kHV;
  const int head = by - b * kHV;
  if (b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_base = bx * kVCnt;
  const int v0 = v_base + warp * V_PER_WARP;
  const int k0 = lane * 4;

  const int64_t slot = static_cast<int64_t>(__ldg(slot_ids + b));
  if (slot < 0) {
    if (tid < kVCnt) {
      normed_o[static_cast<int64_t>(b) * 384 + head * 64 + v_base + tid] = __float2half_rn(0.0f);
    }
    return;
  }

  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[3][128];
  __shared__ float s_v[3][kVCnt];
  __shared__ float s_o[kVCnt];
  __shared__ float s_ab[4];
  __shared__ bool s_is_last_conv;
  __shared__ bool s_is_last_norm;

  __half* state_base = ssm_states + (slot * kHV + head) * 8192;
  __half* cs_base = conv_states + slot * (3 * kDQkv);
  const __half* qkv_row = qkv_gate + static_cast<int64_t>(b) * kQkvStride;

  float S[V_PER_WARP][4];
  if constexpr (V_PER_WARP <= 4) {
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      gdp_load_s_fp16(state_base, v0 + vi, k0, S[vi]);
    }
  }

  // Phase 1: Conv1D + SiLU for Q+K (512 ch) & V (3 * kVCnt ch) + alpha/beta
  int qk_ch[kQkIters];
  __half qk_s1[kQkIters], qk_s2[kQkIters], qk_x[kQkIters];
#pragma unroll
  for (int it = 0; it < kQkIters; ++it) {
    const int c = it * THREADS + tid;
    const int ch = (c < 128) ? (head * 128 + c) : (768 + head * 384 + (c - 128));
    qk_ch[it] = ch;
    const __half* cs = cs_base + ch;
    const __half h0 = __ldg(cs + 0);
    const __half h1 = __ldg(cs + kDQkv);
    const __half h2 = __ldg(cs + 2 * kDQkv);
    const __half hx = __ldg(qkv_row + ch);
    qk_s1[it] = h1; qk_s2[it] = h2; qk_x[it] = hx;

    const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch) * 4));
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w4.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w4.y));
    const float y = fmaf(__half2float(h0), w01.x,
                    fmaf(__half2float(h1), w01.y,
                    fmaf(__half2float(h2), w23.x, __half2float(hx) * w23.y)));
    const float act = __half2float(__float2half_rn(y / (1.0f + __expf(-y))));
    if (c < 128) {
      s_q[c] = act;
    } else {
      const int ck = c - 128;
      s_k[ck >> 7][ck & 127] = act;
    }
    if constexpr (GRID_X == 1) {
      __stcs(cs_base + ch, h1);
      __stcs(cs_base + kDQkv + ch, h2);
      __stcs(cs_base + 2 * kDQkv + ch, hx);
    }
  }

  if (tid < 3 * kVCnt) {
    const int hh = tid / kVCnt;
    const int vl = tid - hh * kVCnt;
    const int v_ch = 3072 + head * 192 + hh * 64 + v_base + vl;
    const __half* cs = cs_base + v_ch;
    const __half h0 = __ldg(cs + 0);
    const __half h1 = __ldg(cs + kDQkv);
    const __half h2 = __ldg(cs + 2 * kDQkv);
    const __half hx = __ldg(qkv_row + v_ch);

    const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(v_ch) * 4));
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w4.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w4.y));
    const float y = fmaf(__half2float(h0), w01.x,
                    fmaf(__half2float(h1), w01.y,
                    fmaf(__half2float(h2), w23.x, __half2float(hx) * w23.y)));
    s_v[hh][vl] = __half2float(__float2half_rn(y / (1.0f + __expf(-y))));
    // V channels are exclusive to this CTA -> immediate race-free commit!
    __stcs(cs_base + v_ch, h1);
    __stcs(cs_base + kDQkv + v_ch, h2);
    __stcs(cs_base + 2 * kDQkv + v_ch, hx);
  }

  if (tid == 0) {
    const __half* db = decay_beta + static_cast<int64_t>(b) * kDbStride;
    const float neg_exp_a = -__expf(__ldg(A_log + head));
    const float dec_raw = __half2float(__ldg(db + head));
    s_ab[0] = __expf(neg_exp_a * softplus_f32(dec_raw + __ldg(dt_bias + head)));
    s_ab[1] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 0)));
    s_ab[2] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 1)));
    s_ab[3] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 2)));
  }
  __syncthreads();

  if constexpr (GRID_X > 1) {
    if (tid == 0) {
      const uint32_t prev = gdp_atomic_add_acq_rel_gpu(&conv_done[by], 1u);
      s_is_last_conv = (prev == static_cast<uint32_t>(GRID_X - 1));
      if (s_is_last_conv) conv_done[by] = 0u;
    }
  }

  // Phase 1b: Warps 0..3 L2-normalize Q (scaled) and K[0..2] ONCE in SMEM!
  if (warp < 4) {
    float4* vec_p = (warp == 0)
        ? (reinterpret_cast<float4*>(&s_q[0]) + lane)
        : (reinterpret_cast<float4*>(&s_k[warp - 1][0]) + lane);
    const float4 v = *vec_p;
    const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
    const float inv = rsqrtf(sq + 1e-6f) * ((warp == 0) ? scale : 1.0f);
    *vec_p = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
  __syncthreads();

  if constexpr (GRID_X > 1) {
    if (s_is_last_conv) {
#pragma unroll
      for (int it = 0; it < kQkIters; ++it) {
        const int ch = qk_ch[it];
        __stcs(cs_base + ch, qk_s1[it]);
        __stcs(cs_base + kDQkv + ch, qk_s2[it]);
        __stcs(cs_base + 2 * kDQkv + ch, qk_x[it]);
      }
    }
  }

  if constexpr (V_PER_WARP > 4) {
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      gdp_load_s_fp16(state_base, v0 + vi, k0, S[vi]);
    }
  }

  // Phase 2: 3-Householder Recurrence + Q Readout + Single __stcs State Commit
  const float alpha = s_ab[0];
#pragma unroll
  for (int vi = 0; vi < V_PER_WARP; ++vi) {
    S[vi][0] *= alpha; S[vi][1] *= alpha; S[vi][2] *= alpha; S[vi][3] *= alpha;
  }

#pragma unroll
  for (int hh = 0; hh < 3; ++hh) {
    const float4 kr = *reinterpret_cast<const float4*>(&s_k[hh][k0]);
    const float b_r = s_ab[1 + hh];
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      const float vr = s_v[hh][warp * V_PER_WARP + vi];
      const float pred = warp_sum(
          fmaf(S[vi][0], kr.x, fmaf(S[vi][1], kr.y, fmaf(S[vi][2], kr.z, S[vi][3] * kr.w))));
      const float delta = b_r * (vr - pred);
      S[vi][0] = fmaf(delta, kr.x, S[vi][0]);
      S[vi][1] = fmaf(delta, kr.y, S[vi][1]);
      S[vi][2] = fmaf(delta, kr.z, S[vi][2]);
      S[vi][3] = fmaf(delta, kr.w, S[vi][3]);
    }
  }

  const float4 qr = *reinterpret_cast<const float4*>(&s_q[k0]);
#pragma unroll
  for (int vi = 0; vi < V_PER_WARP; ++vi) {
    const float o_val = warp_sum(
        fmaf(S[vi][0], qr.x, fmaf(S[vi][1], qr.y, fmaf(S[vi][2], qr.z, S[vi][3] * qr.w))));
    if (lane == 0) {
      s_o[warp * V_PER_WARP + vi] = __half2float(__float2half_rn(o_val));
    }
    gdp_store_s_fp16_round(state_base, v0 + vi, k0, S[vi], false);
  }
  __syncthreads();

  // Phase 3: Fused Gated RMSNorm (0 atomics for GRID_X==1; last-CTA L2-coherent for GRID_X>1!)
  if constexpr (GRID_X == 1) {
    if (warp == 0) {
      const int col = head * 64 + lane * 2;
      const float o0 = s_o[lane * 2];
      const float o1 = s_o[lane * 2 + 1];
      const uint32_t zh = __ldg(reinterpret_cast<const uint32_t*>(qkv_row + kDQkv + col));
      const uint32_t wh = __ldg(reinterpret_cast<const uint32_t*>(o_norm_w + col));
      const float2 zf = __half22float2(*reinterpret_cast<const __half2*>(&zh));
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&wh));
      const float y0 = o0 * (zf.x * fast_sigmoid(zf.x));
      const float y1 = o1 * (zf.y * fast_sigmoid(zf.y));
      const float inv = rsqrtf(warp_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + rms_eps);
      const __half2 out2 = __floats2half2_rn(y0 * inv * wf.x, y1 * inv * wf.y);
      *reinterpret_cast<uint32_t*>(normed_o + static_cast<int64_t>(b) * 384 + col) =
          *reinterpret_cast<const uint32_t*>(&out2);
    }
  } else {
    if (tid < kVCnt) {
      gdp_st_rel_f32(o_scratch + static_cast<int64_t>(by) * 64 + v_base + tid, s_o[tid]);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const uint32_t prev = gdp_atomic_add_acq_rel_gpu(&norm_done[by], 1u);
      s_is_last_norm = (prev == static_cast<uint32_t>(GRID_X - 1));
      if (s_is_last_norm) norm_done[by] = 0u;
    }
    __syncthreads();
    if (s_is_last_norm && warp == 0) {
      const float* osc = o_scratch + static_cast<int64_t>(by) * 64;
      const float o0 = gdp_ld_acq_f32(osc + lane * 2);
      const float o1 = gdp_ld_acq_f32(osc + lane * 2 + 1);
      const int col = head * 64 + lane * 2;
      const uint32_t zh = __ldg(reinterpret_cast<const uint32_t*>(qkv_row + kDQkv + col));
      const uint32_t wh = __ldg(reinterpret_cast<const uint32_t*>(o_norm_w + col));
      const float2 zf = __half22float2(*reinterpret_cast<const __half2*>(&zh));
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&wh));
      const float y0 = o0 * (zf.x * fast_sigmoid(zf.x));
      const float y1 = o1 * (zf.y * fast_sigmoid(zf.y));
      const float inv = rsqrtf(warp_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + rms_eps);
      const __half2 out2 = __floats2half2_rn(y0 * inv * wf.x, y1 * inv * wf.y);
      *reinterpret_cast<uint32_t*>(normed_o + static_cast<int64_t>(b) * 384 + col) =
          *reinterpret_cast<const uint32_t*>(&out2);
    }
  }
}

template <int GRID_X, int THREADS, int V_PER_WARP, int MIN_BLOCKS, bool IS_FLUSH>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS)
gdp_verify_fused_3in1_kernel(
    const __half* __restrict__ qkv_gate,
    const __half* __restrict__ decay_beta,
    const __half* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm_w,
    __half* __restrict__ conv_states,
    __half* __restrict__ ssm_states,
    __half* __restrict__ conv_hist,
    float* __restrict__ rbuf_kv,
    float* __restrict__ o_scratch,
    uint32_t* __restrict__ conv_done,
    uint32_t* __restrict__ norm_done,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ replay_slots,
    const int32_t* __restrict__ replay_ns,
    const int32_t* __restrict__ replay_sides,
    __half* __restrict__ normed_o,
    int B, float scale, float rms_eps) {
  constexpr int kHV = 6;
  constexpr int kTc = 4;
  constexpr int kDQkv = 4224;
  constexpr int kQkvStride = 4608;
  constexpr int kDbStride = 24;
  constexpr int kRbufSlots = 16;
  constexpr int kRbufHeadFl = 580;
  constexpr int kVCnt = 64 / GRID_X;
  constexpr int kQkIters = 512 / THREADS;
  constexpr int kNumWarps = THREADS / 32;

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int b = by / kHV;
  const int head = by - b * kHV;
  if (b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_base = bx * kVCnt;
  const int v0 = v_base + warp * V_PER_WARP;
  const int k0 = lane * 4;

  const int64_t slot = static_cast<int64_t>(__ldg(slot_ids + b));
  if (slot < 0) {
    if constexpr (!IS_FLUSH) {
      if (warp < kTc && lane < kVCnt) {
        for (int vl = lane; vl < kVCnt; vl += 32) {
          normed_o[static_cast<int64_t>(b * kTc + warp) * 384 + head * 64 + v_base + vl] =
              __float2half_rn(0.0f);
        }
      }
    }
    return;
  }

  const int rslot = __ldg(replay_slots + b);
  const int R0    = __ldg(replay_ns + b);
  const int side  = __ldg(replay_sides + b);
  const int prev_side = side ^ 1;
  if constexpr (IS_FLUSH) {
    if (R0 <= 0) return;
  }

  __shared__ __align__(16) float s_q[kTc][128];
  __shared__ __align__(16) float s_k[kTc][3][128];
  __shared__ float s_v[kTc][3][kVCnt];
  __shared__ float s_o[kTc][kVCnt];
  __shared__ float s_ab[kTc][4];
  __shared__ bool s_is_last_conv;
  __shared__ bool s_is_last_norm;

  __half* state_base = ssm_states + (slot * kHV + head) * 8192;
  __half* cs_base = conv_states + slot * (3 * kDQkv);
  const int64_t chist_seq = static_cast<int64_t>(kTc) * kDQkv;
  const int64_t rbuf_seq = static_cast<int64_t>(kTc) * kHV * kRbufHeadFl;
  __half* cur_ch = conv_hist + (static_cast<int64_t>(side) * kRbufSlots + rslot) * chist_seq;
  const __half* prv_ch = conv_hist + (static_cast<int64_t>(prev_side) * kRbufSlots + rslot) * chist_seq;
  float* cur_rb = rbuf_kv + (static_cast<int64_t>(side) * kRbufSlots + rslot) * rbuf_seq;
  const float* prv_rb = rbuf_kv + (static_cast<int64_t>(prev_side) * kRbufSlots + rslot) * rbuf_seq;

  float S[V_PER_WARP][4];
  if constexpr (V_PER_WARP <= 4) {
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      gdp_load_s_fp16(state_base, v0 + vi, k0, S[vi]);
    }
  }

  auto load_committed_conv3 = [&](int ch, __half& nc0, __half& nc1, __half& nc2) {
    const __half* cs = cs_base + ch;
    if (R0 == 0) {
      nc0 = __ldg(cs + 0); nc1 = __ldg(cs + kDQkv); nc2 = __ldg(cs + 2 * kDQkv);
    } else if (R0 == 1) {
      nc0 = __ldg(cs + kDQkv); nc1 = __ldg(cs + 2 * kDQkv); nc2 = __ldg(prv_ch + ch);
    } else if (R0 == 2) {
      nc0 = __ldg(cs + 2 * kDQkv); nc1 = __ldg(prv_ch + ch); nc2 = __ldg(prv_ch + kDQkv + ch);
    } else {
      nc0 = __ldg(prv_ch + static_cast<int64_t>(R0 - 3) * kDQkv + ch);
      nc1 = __ldg(prv_ch + static_cast<int64_t>(R0 - 2) * kDQkv + ch);
      nc2 = __ldg(prv_ch + static_cast<int64_t>(R0 - 1) * kDQkv + ch);
    }
  };

  auto run_conv1d_4 = [&](int ch, __half nc0, __half nc1, __half nc2,
                          float* dst_col, int dst_stride, bool write_hist) {
    const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch) * 4));
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w4.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w4.y));
    const __half* xp = qkv_gate + static_cast<int64_t>(b * kTc) * kQkvStride + ch;
    const __half x0 = __ldg(xp + 0 * kQkvStride);
    const __half x1 = __ldg(xp + 1 * kQkvStride);
    const __half x2 = __ldg(xp + 2 * kQkvStride);
    const __half x3 = __ldg(xp + 3 * kQkvStride);

    const float f0 = __half2float(nc0), f1 = __half2float(nc1), f2 = __half2float(nc2);
    const float fx0 = __half2float(x0), fx1 = __half2float(x1);
    const float fx2 = __half2float(x2), fx3 = __half2float(x3);
    auto conv_act = [&](float a, float b_, float c_, float d_) -> float {
      const float y = fmaf(a, w01.x, fmaf(b_, w01.y, fmaf(c_, w23.x, d_ * w23.y)));
      return __half2float(__float2half_rn(y / (1.0f + __expf(-y))));
    };
    dst_col[0 * dst_stride] = conv_act(f0,  f1,  f2,  fx0);
    dst_col[1 * dst_stride] = conv_act(f1,  f2,  fx0, fx1);
    dst_col[2 * dst_stride] = conv_act(f2,  fx0, fx1, fx2);
    dst_col[3 * dst_stride] = conv_act(fx0, fx1, fx2, fx3);

    if (write_hist) {
      __stcs(cur_ch + 0 * kDQkv + ch, x0);
      __stcs(cur_ch + 1 * kDQkv + ch, x1);
      __stcs(cur_ch + 2 * kDQkv + ch, x2);
      __stcs(cur_ch + 3 * kDQkv + ch, x3);
    }
  };

  // Phase 2: Hoisted Conv1D + Replay Conv3 Load + V ConvState Commit
  int qk_ch[kQkIters];
  __half qk_nc0[kQkIters], qk_nc1[kQkIters], qk_nc2[kQkIters];
#pragma unroll
  for (int it = 0; it < kQkIters; ++it) {
    const int c = it * THREADS + tid;
    const int ch = (c < 128) ? (head * 128 + c) : (768 + head * 384 + (c - 128));
    qk_ch[it] = ch;
    load_committed_conv3(ch, qk_nc0[it], qk_nc1[it], qk_nc2[it]);
    if constexpr (!IS_FLUSH) {
      if (c < 128) {
        run_conv1d_4(ch, qk_nc0[it], qk_nc1[it], qk_nc2[it], &s_q[0][c], 128, (bx == 0));
      } else {
        const int ck = c - 128;
        run_conv1d_4(ch, qk_nc0[it], qk_nc1[it], qk_nc2[it],
                     &s_k[0][ck >> 7][ck & 127], 384, (bx == 0));
      }
    }
  }

  if (tid < 3 * kVCnt) {
    const int hh = tid / kVCnt;
    const int vl = tid - hh * kVCnt;
    const int v_ch = 3072 + head * 192 + hh * 64 + v_base + vl;
    __half vc0, vc1, vc2;
    load_committed_conv3(v_ch, vc0, vc1, vc2);
    if constexpr (!IS_FLUSH) {
      run_conv1d_4(v_ch, vc0, vc1, vc2, &s_v[0][hh][vl], 3 * kVCnt, true);
    }
    if (R0 > 0) {
      __stcs(cs_base + v_ch, vc0);
      __stcs(cs_base + kDQkv + v_ch, vc1);
      __stcs(cs_base + 2 * kDQkv + v_ch, vc2);
    }
  }

  if constexpr (!IS_FLUSH) {
    if (tid < kTc) {
      const __half* db = decay_beta + static_cast<int64_t>(b * kTc + tid) * kDbStride;
      const float neg_exp_a = -__expf(__ldg(A_log + head));
      const float dec_raw = __half2float(__ldg(db + head));
      s_ab[tid][0] = __expf(neg_exp_a * softplus_f32(dec_raw + __ldg(dt_bias + head)));
      s_ab[tid][1] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 0)));
      s_ab[tid][2] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 1)));
      s_ab[tid][3] = fast_sigmoid(__half2float(__ldg(db + kHV + head * 3 + 2)));
    }
  }
  __syncthreads();

  // Safe Q+K ConvState commit: 0 atomics when GRID_X==1 or R0>=3; self-resetting atomic when GRID_X>1 && R0 in {1,2}
  if (R0 > 0) {
    if constexpr (GRID_X == 1) {
#pragma unroll
      for (int it = 0; it < kQkIters; ++it) {
        const int ch = qk_ch[it];
        __stcs(cs_base + ch, qk_nc0[it]);
        __stcs(cs_base + kDQkv + ch, qk_nc1[it]);
        __stcs(cs_base + 2 * kDQkv + ch, qk_nc2[it]);
      }
    } else if (R0 >= 3) {
      if (bx == 0) {
#pragma unroll
        for (int it = 0; it < kQkIters; ++it) {
          const int ch = qk_ch[it];
          __stcs(cs_base + ch, qk_nc0[it]);
          __stcs(cs_base + kDQkv + ch, qk_nc1[it]);
          __stcs(cs_base + 2 * kDQkv + ch, qk_nc2[it]);
        }
      }
    } else {
      if (tid == 0) {
        const uint32_t prev = gdp_atomic_add_acq_rel_gpu(&conv_done[by], 1u);
        s_is_last_conv = (prev == static_cast<uint32_t>(GRID_X - 1));
        if (s_is_last_conv) conv_done[by] = 0u;
      }
    }
  }

  // Phase 2b: Normalize 4 Q + 12 K = 16 vectors ONCE in SMEM (0 redundant rsqrtf!)
  if constexpr (!IS_FLUSH) {
#pragma unroll
    for (int vidx = warp; vidx < 16; vidx += kNumWarps) {
      const int t = vidx >> 2;
      const int kind = vidx & 3;
      float4* vec_p = (kind == 0)
          ? (reinterpret_cast<float4*>(&s_q[t][0]) + lane)
          : (reinterpret_cast<float4*>(&s_k[t][kind - 1][0]) + lane);
      const float4 v = *vec_p;
      const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
      const float inv = rsqrtf(sq + 1e-6f) * ((kind == 0) ? scale : 1.0f);
      *vec_p = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
  }
  __syncthreads();

  if constexpr (GRID_X > 1) {
    if ((R0 == 1 || R0 == 2) && s_is_last_conv) {
#pragma unroll
      for (int it = 0; it < kQkIters; ++it) {
        const int ch = qk_ch[it];
        __stcs(cs_base + ch, qk_nc0[it]);
        __stcs(cs_base + kDQkv + ch, qk_nc1[it]);
        __stcs(cs_base + 2 * kDQkv + ch, qk_nc2[it]);
      }
    }
  }

  if constexpr (V_PER_WARP > 4) {
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      gdp_load_s_fp16(state_base, v0 + vi, k0, S[vi]);
    }
  }

  // Phase 3: Deferred Replay of R0 (0..4) accepted tokens + SINGLE __stcs commit to ssm_states!
  if (R0 > 0) {
#pragma unroll 1
    for (int rt = 0; rt < R0; ++rt) {
      const float* rb = prv_rb + (rt * kHV + head) * kRbufHeadFl;
      const float4 ab = __ldg(reinterpret_cast<const float4*>(rb + 576));
      const float alpha = ab.x;
#pragma unroll
      for (int vi = 0; vi < V_PER_WARP; ++vi) {
        S[vi][0] *= alpha; S[vi][1] *= alpha; S[vi][2] *= alpha; S[vi][3] *= alpha;
      }
#pragma unroll
      for (int hh = 0; hh < 3; ++hh) {
        const float4 kr = __ldg(reinterpret_cast<const float4*>(rb + hh * 128) + lane);
        const float b_r = (hh == 0) ? ab.y : ((hh == 1) ? ab.z : ab.w);
#pragma unroll
        for (int vi = 0; vi < V_PER_WARP; ++vi) {
          const float vr = __ldg(rb + 384 + hh * 64 + v0 + vi);
          const float pred = warp_sum(
              fmaf(S[vi][0], kr.x, fmaf(S[vi][1], kr.y, fmaf(S[vi][2], kr.z, S[vi][3] * kr.w))));
          const float delta = b_r * (vr - pred);
          S[vi][0] = fmaf(delta, kr.x, S[vi][0]);
          S[vi][1] = fmaf(delta, kr.y, S[vi][1]);
          S[vi][2] = fmaf(delta, kr.z, S[vi][2]);
          S[vi][3] = fmaf(delta, kr.w, S[vi][3]);
        }
      }
    }
#pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
      gdp_store_s_fp16_round(state_base, v0 + vi, k0, S[vi], !IS_FLUSH);
    }
  }

  if constexpr (!IS_FLUSH) {
    // Phase 4: Verify Tc=4 tokens 100% IN REGISTERS (ZERO inter_ssm writes!)
#pragma unroll 1
    for (int t = 0; t < kTc; ++t) {
      const float alpha = s_ab[t][0];
#pragma unroll
      for (int vi = 0; vi < V_PER_WARP; ++vi) {
        S[vi][0] *= alpha; S[vi][1] *= alpha; S[vi][2] *= alpha; S[vi][3] *= alpha;
      }
#pragma unroll
      for (int hh = 0; hh < 3; ++hh) {
        const float4 kr = *reinterpret_cast<const float4*>(&s_k[t][hh][k0]);
        const float b_r = s_ab[t][1 + hh];
#pragma unroll
        for (int vi = 0; vi < V_PER_WARP; ++vi) {
          const float vr = s_v[t][hh][warp * V_PER_WARP + vi];
          const float pred = warp_sum(
              fmaf(S[vi][0], kr.x, fmaf(S[vi][1], kr.y, fmaf(S[vi][2], kr.z, S[vi][3] * kr.w))));
          const float delta = b_r * (vr - pred);
          S[vi][0] = fmaf(delta, kr.x, S[vi][0]);
          S[vi][1] = fmaf(delta, kr.y, S[vi][1]);
          S[vi][2] = fmaf(delta, kr.z, S[vi][2]);
          S[vi][3] = fmaf(delta, kr.w, S[vi][3]);
        }
      }
      const float4 qr = *reinterpret_cast<const float4*>(&s_q[t][k0]);
#pragma unroll
      for (int vi = 0; vi < V_PER_WARP; ++vi) {
        const float o_val = warp_sum(
            fmaf(S[vi][0], qr.x, fmaf(S[vi][1], qr.y, fmaf(S[vi][2], qr.z, S[vi][3] * qr.w))));
        if (lane == 0) {
          s_o[t][warp * V_PER_WARP + vi] = __half2float(__float2half_rn(o_val));
        }
      }
    }
    __syncthreads();

    // Phase 5: Fused Gated RMSNorm (0 atomics for GRID_X==1; L2-coherent last-CTA for GRID_X>1!)
    if constexpr (GRID_X == 1) {
      if (warp < kTc) {
        const int tok = b * kTc + warp;
        const int col = head * 64 + lane * 2;
        const float o0 = s_o[warp][lane * 2];
        const float o1 = s_o[warp][lane * 2 + 1];
        const uint32_t zh = __ldg(reinterpret_cast<const uint32_t*>(
            qkv_gate + static_cast<int64_t>(tok) * kQkvStride + kDQkv + col));
        const uint32_t wh = __ldg(reinterpret_cast<const uint32_t*>(o_norm_w + col));
        const float2 zf = __half22float2(*reinterpret_cast<const __half2*>(&zh));
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&wh));
        const float y0 = o0 * (zf.x * fast_sigmoid(zf.x));
        const float y1 = o1 * (zf.y * fast_sigmoid(zf.y));
        const float inv = rsqrtf(warp_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + rms_eps);
        const __half2 out2 = __floats2half2_rn(y0 * inv * wf.x, y1 * inv * wf.y);
        *reinterpret_cast<uint32_t*>(normed_o + static_cast<int64_t>(tok) * 384 + col) =
            *reinterpret_cast<const uint32_t*>(&out2);
      }
    } else {
      if (warp < kTc && lane < kVCnt) {
        const int tok = b * kTc + warp;
        gdp_st_rel_f32(o_scratch + (static_cast<int64_t>(tok) * kHV + head) * 64 + v_base + lane,
                       s_o[warp][lane]);
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        const uint32_t prev = gdp_atomic_add_acq_rel_gpu(&norm_done[by], 1u);
        s_is_last_norm = (prev == static_cast<uint32_t>(GRID_X - 1));
        if (s_is_last_norm) norm_done[by] = 0u;
      }
      __syncthreads();
      if (s_is_last_norm && warp < kTc) {
        const int tok = b * kTc + warp;
        const float* osc = o_scratch + (static_cast<int64_t>(tok) * kHV + head) * 64;
        const float o0 = gdp_ld_acq_f32(osc + lane * 2);
        const float o1 = gdp_ld_acq_f32(osc + lane * 2 + 1);
        const int col = head * 64 + lane * 2;
        const uint32_t zh = __ldg(reinterpret_cast<const uint32_t*>(
            qkv_gate + static_cast<int64_t>(tok) * kQkvStride + kDQkv + col));
        const uint32_t wh = __ldg(reinterpret_cast<const uint32_t*>(o_norm_w + col));
        const float2 zf = __half22float2(*reinterpret_cast<const __half2*>(&zh));
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&wh));
        const float y0 = o0 * (zf.x * fast_sigmoid(zf.x));
        const float y1 = o1 * (zf.y * fast_sigmoid(zf.y));
        const float inv = rsqrtf(warp_sum(fmaf(y0, y0, y1 * y1)) * (1.0f / 64.0f) + rms_eps);
        const __half2 out2 = __floats2half2_rn(y0 * inv * wf.x, y1 * inv * wf.y);
        *reinterpret_cast<uint32_t*>(normed_o + static_cast<int64_t>(tok) * 384 + col) =
            *reinterpret_cast<const uint32_t*>(&out2);
      }
    }

    // Phase 6: Deferred non-critical __stcs stores into cur_rb (K_norm, V, alpha/beta)
    if (warp < kTc) {
      float* rb = cur_rb + (warp * kHV + head) * kRbufHeadFl;
#pragma unroll
      for (int hh = 0; hh < 3; ++hh) {
        for (int vl = lane; vl < kVCnt; vl += 32) {
          __stcs(rb + 384 + hh * 64 + v_base + vl, s_v[warp][hh][vl]);
        }
      }
      if (bx == 0) {
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
          __stcs(reinterpret_cast<float4*>(rb + hh * 128) + lane,
                 *reinterpret_cast<const float4*>(&s_k[warp][hh][k0]));
        }
        if (lane == 0) {
          __stcs(reinterpret_cast<float4*>(rb + 576),
                 make_float4(s_ab[warp][0], s_ab[warp][1], s_ab[warp][2], s_ab[warp][3]));
        }
      }
    }
  }
}

// Fast E5M2 and FP16 KV Cache Write from strided qkv [M, qkv_stride]
__device__ __forceinline__ uint8_t fp16_bits_to_e5m2_satfinite_rn(uint16_t bits) {
  const uint16_t sign = (bits >> 8) & 0x80u;
  const uint16_t magnitude = bits & 0x7fffu;
  const uint16_t exponent = magnitude >> 10;
  const uint16_t mantissa = magnitude & 0x03ffu;
  if (exponent == 0x1fu) {
    return mantissa == 0 ? static_cast<uint8_t>(sign | 0x7bu) : 0x7fu;
  }
  uint16_t rounded = magnitude >> 8;
  const uint16_t remainder = magnitude & 0x00ffu;
  rounded += remainder > 0x80u || (remainder == 0x80u && (rounded & 1u) != 0u);
  rounded = rounded > 0x7bu ? 0x7bu : rounded;
  return static_cast<uint8_t>(sign | rounded);
}

__global__ void __launch_bounds__(256, 4)
kv_write_e5m2_f16_kernel(
    const __half* __restrict__ qkv, const int32_t* __restrict__ locs,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
    int M, int qkv_stride, int k_off, int v_off) {
  const int tok = blockIdx.x;
  const int d = threadIdx.x; // 0..255
  if (tok >= M) return;
  const int64_t loc = locs[tok];
  if (loc < 0) return;
  const __half* row = qkv + static_cast<int64_t>(tok) * qkv_stride;
  kc[loc * 256 + d] = fp16_bits_to_e5m2_satfinite_rn(__half_as_ushort(row[k_off + d]));
  vc[loc * 256 + d] = fp16_bits_to_e5m2_satfinite_rn(__half_as_ushort(row[v_off + d]));
}

__global__ void __launch_bounds__(256, 4)
kv_write_fp16_kernel(
    const __half* __restrict__ qkv, const int32_t* __restrict__ locs,
    __half* __restrict__ kc, __half* __restrict__ vc,
    int M, int qkv_stride, int k_off, int v_off) {
  const int tok = blockIdx.x;
  const int d = threadIdx.x; // 0..255
  if (tok >= M) return;
  const int64_t loc = locs[tok];
  if (loc < 0) return;
  const __half* row = qkv + static_cast<int64_t>(tok) * qkv_stride;
  kc[loc * 256 + d] = row[k_off + d];
  vc[loc * 256 + d] = row[v_off + d];
}

__global__ void __launch_bounds__(256, 4)
gather_index_k_kernel(
    const __half* __restrict__ k_cache, const int32_t* __restrict__ req_to_tok,
    int req_id, int req_stride, int slen, __half* __restrict__ k_out) {
  const int pos = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pos >= slen) return;
  const int64_t slot = (req_stride > 0) ? req_to_tok[static_cast<int64_t>(req_id) * req_stride + pos]
                                        : req_to_tok[pos];
  uint2* dst = reinterpret_cast<uint2*>(k_out + static_cast<int64_t>(pos) * 128) + lane;
  if (slot >= 0) {
    *dst = __ldg(reinterpret_cast<const uint2*>(k_cache + slot * 128) + lane);
  } else {
    *dst = make_uint2(0u, 0u);
  }
}

// Graph-safe Paged Indexer FP16 Logits + bmax16 (for decode/verify when max_seq_cap > 2048!)
// Grid: (num_b16_blocks, B), Block: 256 (8 warps = 16 keys -> 1 bmax16 entry per 2 blocks or 16 keys/CTA!)
// Simpler & ultra-fast: 1 CTA = 16 keys (1 bmax16 block!), 16 warps? No, 8 warps x 2 keys/warp = 16 keys = 1 bmax16 block!
__global__ void __launch_bounds__(256, 4)
indexer_paged_logits_f16_bmax16_kernel(
    const __half* __restrict__ q,          // [B, 4, 128]
    const __half* __restrict__ w_raw,      // [B, w_stride] (weights at col 128..131)
    const __half* __restrict__ k_cache,    // [max_tokens, 128]
    const int32_t* __restrict__ req_to_tok,
    const int32_t* __restrict__ req_ids,
    const int32_t* __restrict__ row_ends,
    __half* __restrict__ logits_f16,       // [B, S_pad]
    __half* __restrict__ bmax16_f16,       // [B, num_b16]
    int B, int w_stride, int req_stride, int S_pad, int num_b16, float weights_scale) {
  // Persistent grid-stride: loads Q[4, 128] ONCE per CTA and loops only over active_nb = ceil(r_end/16)!
  const int b = blockIdx.y;
  if (b >= B) return;
  const int r_end = row_ends[b];
  if (r_end <= 2048) return;
  const int active_nb = min(num_b16, (r_end + 15) >> 4);
  if (static_cast<int>(blockIdx.x) >= active_nb) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const __half* q_row = q + static_cast<int64_t>(b) * 512;
  const __half* w_ptr = w_raw + static_cast<int64_t>(b) * w_stride + 128;
  const float w0 = __half2float(__ldg(w_ptr + 0)) * weights_scale;
  const float w1 = __half2float(__ldg(w_ptr + 1)) * weights_scale;
  const float w2 = __half2float(__ldg(w_ptr + 2)) * weights_scale;
  const float w3 = __half2float(__ldg(w_ptr + 3)) * weights_scale;

  const uint2 q0v = __ldg(reinterpret_cast<const uint2*>(q_row + 0) + lane);
  const uint2 q1v = __ldg(reinterpret_cast<const uint2*>(q_row + 128) + lane);
  const uint2 q2v = __ldg(reinterpret_cast<const uint2*>(q_row + 256) + lane);
  const uint2 q3v = __ldg(reinterpret_cast<const uint2*>(q_row + 384) + lane);
  const __half2* q0h = reinterpret_cast<const __half2*>(&q0v);
  const __half2* q1h = reinterpret_cast<const __half2*>(&q1v);
  const __half2* q2h = reinterpret_cast<const __half2*>(&q2v);
  const __half2* q3h = reinterpret_cast<const __half2*>(&q3v);
  const float q0a = __low2float(q0h[0]), q0b = __high2float(q0h[0]), q0c = __low2float(q0h[1]), q0d = __high2float(q0h[1]);
  const float q1a = __low2float(q1h[0]), q1b = __high2float(q1h[0]), q1c = __low2float(q1h[1]), q1d = __high2float(q1h[1]);
  const float q2a = __low2float(q2h[0]), q2b = __high2float(q2h[0]), q2c = __low2float(q2h[1]), q2d = __high2float(q2h[1]);
  const float q3a = __low2float(q3h[0]), q3b = __high2float(q3h[0]), q3c = __low2float(q3h[1]), q3d = __high2float(q3h[1]);

  const int req_id = req_ids[b];
  const int32_t* table = req_to_tok + static_cast<int64_t>(req_id) * req_stride;
  __half* row_l = logits_f16 + static_cast<int64_t>(b) * S_pad;
  __half* row_m = bmax16_f16 + static_cast<int64_t>(b) * num_b16;

  __shared__ float sm_s[16];
  for (int blk16 = blockIdx.x; blk16 < active_nb; blk16 += gridDim.x) {
    const int k_base = blk16 * 16;
    for (int it = 0; it < 2; ++it) {
      const int loc_k = warp * 2 + it;
      const int k_pos = k_base + loc_k;
      float sc = -65504.f;
      if (k_pos < r_end) {
        const int64_t slot = __ldg(table + k_pos);
        if (slot >= 0) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_cache + slot * 128) + lane);
          const __half2* kh = reinterpret_cast<const __half2*>(&kv);
          const float ka = __low2float(kh[0]), kb = __high2float(kh[0]), kc = __low2float(kh[1]), kd = __high2float(kh[1]);
          float d0 = warp_sum(q0a * ka + q0b * kb + q0c * kc + q0d * kd);
          float d1 = warp_sum(q1a * ka + q1b * kb + q1c * kc + q1d * kd);
          float d2 = warp_sum(q2a * ka + q2b * kb + q2c * kc + q2d * kd);
          float d3 = warp_sum(q3a * ka + q3b * kb + q3c * kc + q3d * kd);
          sc = w0 * fmaxf(d0, 0.f) + w1 * fmaxf(d1, 0.f) + w2 * fmaxf(d2, 0.f) + w3 * fmaxf(d3, 0.f);
          sc = fminf(fmaxf(sc, -65504.f), 65504.f);
        }
      }
      if (lane == 0) {
        sm_s[loc_k] = sc;
        row_l[k_pos] = __float2half_rn(sc);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float mx = -65504.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) mx = fmaxf(mx, sm_s[i]);
      row_m[blk16] = __float2half_rn(mx);
    }
    __syncthreads();
  }
}

// Utility kernels
__global__ void __launch_bounds__(256, 4)
pack_topk_f16_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w, __half* __restrict__ pk, int M) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= M * 10) return;
  const int row = i / 10;
  const int k = i - row * 10;
  int32_t* dst = reinterpret_cast<int32_t*>(pk + static_cast<int64_t>(row) * 40);
  dst[k] = ids[i];
  reinterpret_cast<float*>(dst + 10)[k] = w[i];
}

__global__ void __launch_bounds__(256, 4)
unpack_topk_f16_kernel(const __half* __restrict__ pk, int32_t* __restrict__ ids, float* __restrict__ w, int M) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= M * 10) return;
  const int row = i / 10;
  const int k = i - row * 10;
  const int32_t* src = reinterpret_cast<const int32_t*>(pk + static_cast<int64_t>(row) * 40);
  ids[i] = src[k];
  w[i] = reinterpret_cast<const float*>(src + 10)[k];
}

__global__ void __launch_bounds__(256, 4)
slice_strided_f16_kernel(const __half* __restrict__ src, __half* __restrict__ dst, int M, int src_stride, int col_off, int cols) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int c2 = cols >> 1;
  if (idx >= static_cast<int64_t>(M) * c2) return;
  const int r = static_cast<int>(idx / c2);
  const int c = static_cast<int>(idx - static_cast<int64_t>(r) * c2);
  reinterpret_cast<__half2*>(dst + static_cast<int64_t>(r) * cols)[c] =
      reinterpret_cast<const __half2*>(src + static_cast<int64_t>(r) * src_stride + col_off)[c];
}

__global__ void __launch_bounds__(256, 4)
gather_rows_f16_kernel(const __half* __restrict__ src, const int32_t* __restrict__ idx, __half* __restrict__ dst, int num_idx, int H) {
  const int r = blockIdx.y;
  const int c2 = (blockIdx.x * 256 + threadIdx.x) * 2;
  if (r >= num_idx || c2 >= H) return;
  const int srow = idx[r];
  *reinterpret_cast<__half2*>(dst + static_cast<int64_t>(r) * H + c2) =
      *reinterpret_cast<const __half2*>(src + static_cast<int64_t>(srow) * H + c2);
}

__global__ void __launch_bounds__(256, 4)
extract_scale_idx_w_kernel(const __half* __restrict__ kw, float* __restrict__ w_out, int C, int stride, float scale) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= C * 4) return;
  const int r = i >> 2;
  const int h = i & 3;
  w_out[i] = __half2float(kw[static_cast<int64_t>(r) * stride + 128 + h]) * scale;
}

__global__ void __launch_bounds__(256, 4)
init_wide_streams_kernel(const __half* __restrict__ hidden, __half* __restrict__ streams, int M, int H, int lo_row, int m_shard) {
  const int r = blockIdx.y;
  const int c8 = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (r >= m_shard || c8 >= H) return;
  const uint4 v = (lo_row + r < M) ? *reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(lo_row + r) * H + c8) : make_uint4(0u, 0u, 0u, 0u);
  __half* dst = streams + static_cast<int64_t>(r) * (3 * H) + c8;
  *reinterpret_cast<uint4*>(dst + 0) = v;
  *reinterpret_cast<uint4*>(dst + H) = v;
  *reinterpret_cast<uint4*>(dst + 2 * H) = v;
}

__global__ void __launch_bounds__(256, 4)
slice_mtp_eagle_in_kernel(const __half* __restrict__ norm_e, const __half* __restrict__ norm_h, __half* __restrict__ out_shard, int M, int H, int rank) {
  // Full input is [norm_e (3072), norm_h (3072)] = 6144 cols; TP4 shard = 1536 cols!
  // rank 0: norm_e[0..1536), rank 1: norm_e[1536..3072), rank 2: norm_h[0..1536), rank 3: norm_h[1536..3072)
  const int shard_w = H >> 1; // 1536
  const int r = blockIdx.y;
  const int c8 = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (r >= M || c8 >= shard_w) return;
  const __half* src_mat = (rank < 2) ? norm_e : norm_h;
  const int col_off = (rank & 1) * shard_w;
  *reinterpret_cast<uint4*>(out_shard + static_cast<int64_t>(r) * shard_w + c8) =
      *reinterpret_cast<const uint4*>(src_mat + static_cast<int64_t>(r) * H + col_off + c8);
}

// Fused RMSNorm(H=3072) + half-width slice [col_off .. col_off + 1536) for Half-Rank TP4 mtp.eh_proj!
__global__ void __launch_bounds__(384, 2)
rmsnorm_half_slice_3072_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out_half,
    int M, int col_off, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);  // 0..383 (8 elems/thr = 3072)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = tid * 8;

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 3072 + c));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
  float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
             fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
             fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
  sq = warp_sum(sq);
  __shared__ float s_w[12];
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 12) ? s_w[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 3072.0f) + eps);
  }
  __syncthreads();
  const int dst_c = c - col_off;
  if (dst_c >= 0 && dst_c < 1536) {
    const float ir = s_w[0];
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + c));
    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
    const __half2 o0 = __floats2half2_rn(f0.x * ir * w0.x, f0.y * ir * w0.y);
    const __half2 o1 = __floats2half2_rn(f1.x * ir * w1.x, f1.y * ir * w1.y);
    const __half2 o2 = __floats2half2_rn(f2.x * ir * w2.x, f2.y * ir * w2.y);
    const __half2 o3 = __floats2half2_rn(f3.x * ir * w3.x, f3.y * ir * w3.y);
    *reinterpret_cast<uint4*>(out_half + static_cast<int64_t>(row) * 1536 + dst_c) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
  }
}

// 1-CTA GPU greedy draft-vs-verify matcher: populates MTP Extend/Draft metadata directly on GPU!
__global__ void __launch_bounds__(128, 4)
mtp_greedy_prep_sync_kernel(
    const int32_t* __restrict__ d_in_ids,
    const int32_t* __restrict__ d_out_tokens,
    const int32_t* __restrict__ d_cache_locs,
    const int32_t* __restrict__ d_seq_req_ids,
    const int32_t* __restrict__ d_seq_lens,
    int32_t* __restrict__ d_accept_idx,
    int32_t* __restrict__ d_mtp_ext_ids,
    int32_t* __restrict__ d_mtp_ext_locs,
    int32_t* __restrict__ d_mtp_tail_idx,
    int32_t* __restrict__ d_mtp_ext_lens,
    int32_t* __restrict__ d_mtp_d0_len,
    int32_t* __restrict__ d_mtp_d1_len,
    int32_t* __restrict__ d_round_out,
    int B_pad) {
  const int b = static_cast<int>(threadIdx.x);
  if (b >= B_pad) return;

  const int base = b * 4;
  const int32_t slot = d_seq_req_ids[b];
  int32_t v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v[k] = d_out_tokens[base + k];
    d_round_out[base + k] = v[k];
  }

  if (slot < 0) {
    d_accept_idx[b] = 0;
    d_mtp_tail_idx[b] = base;
    d_mtp_ext_lens[b] = 1;
    d_mtp_d0_len[b] = 1;
    d_mtp_d1_len[b] = 1;
    d_round_out[B_pad * 7 + b] = 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      d_mtp_ext_ids[base + k] = 0;
      d_mtp_ext_locs[base + k] = -1;
    }
    return;
  }

  int j = 0;
  if (v[0] >= 0 && v[0] == d_in_ids[base + 1]) {
    j = 1;
    if (v[1] >= 0 && v[1] == d_in_ids[base + 2]) {
      j = 2;
      if (v[2] >= 0 && v[2] == d_in_ids[base + 3]) {
        j = 3;
      }
    }
  }
  const int base_len = d_seq_lens[base + 0] - 1;
  d_accept_idx[b] = j;
  d_mtp_tail_idx[b] = base + j;
  d_mtp_ext_lens[b] = base_len + j + 1;
  d_mtp_d0_len[b]   = base_len + j + 2;
  d_mtp_d1_len[b]   = base_len + j + 3;
  d_round_out[B_pad * 7 + b] = j + 1;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    d_mtp_ext_ids[base + k]  = (k <= j && v[k] >= 0) ? v[k] : 0;
    d_mtp_ext_locs[base + k] = (k <= j && v[k] >= 0) ? d_cache_locs[base + k] : -1;
  }
}

// ============================================================================
// Bit-Exact 512-Thread 1-2 Pass SM70 FP16 Radix Top-64 + Exact FP32 Local LSE
// & GPU TP4 Merge + Philox-4x32-10 Sampler / Exact One-Hot Leviathan Rejection
// (Strictly ZERO local/stack spills!)
// ============================================================================
constexpr uint16_t kFp16NegInfOrd = 0x03FFu;
constexpr uint32_t kRadixMaxCands = 512u;

__device__ __forceinline__ uint16_t fp16_bits_to_ord16(uint16_t b) {
  if ((b & 0x7FFFu) > 0x7C00u) return 0u;  // NaN -> bottom
  return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

__device__ __forceinline__ float ord16_to_f32(uint16_t key) {
  if (key == 0u) return -INFINITY;
  const uint16_t b = (key & 0x8000u) ? static_cast<uint16_t>(key ^ 0x8000u) : static_cast<uint16_t>(~key);
  return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ float2 philox4x32_10_u01(uint32_t seed_lo, uint32_t seed_hi,
                                                     uint32_t step, uint32_t row_idx) {
  constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
  uint32_t c0 = step, c1 = 0u, c2 = row_idx, c3 = 0u;
  uint32_t k0 = seed_lo, k1 = seed_hi;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(kM0, c0), lo0 = kM0 * c0;
    const uint32_t hi1 = __umulhi(kM1, c2), lo1 = kM1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return make_float2(
      fminf((static_cast<float>(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f), 0x1.fffffep-1f),
      fminf((static_cast<float>(c1 >> 9) + 0.5f) * (1.0f / 8388608.0f), 0x1.fffffep-1f));
}

__device__ __forceinline__ void radix_hist_find_warp0(
    const uint32_t* s_hist, uint32_t target, int lane,
    uint32_t& out_bin, uint32_t& out_above, uint32_t& out_in_bin, uint32_t& out_total) {
  uint32_t c0 = s_hist[8 * lane + 0], c1 = s_hist[8 * lane + 1];
  uint32_t c2 = s_hist[8 * lane + 2], c3 = s_hist[8 * lane + 3];
  uint32_t c4 = s_hist[8 * lane + 4], c5 = s_hist[8 * lane + 5];
  uint32_t c6 = s_hist[8 * lane + 6], c7 = s_hist[8 * lane + 7];
  const uint32_t lane_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  uint32_t lanes_from = lane_sum;
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const uint32_t other = __shfl_down_sync(0xffffffffu, lanes_from, step);
    if (lane + step < 32) lanes_from += other;
  }
  out_total = __shfl_sync(0xffffffffu, lanes_from, 0);
  const uint32_t reached = __ballot_sync(0xffffffffu, lanes_from >= target);
  const int cut_lane = reached ? (31 - __clz(reached)) : 0;
  uint32_t run = lanes_from - lane_sum;
  uint32_t m_bin = 0u, m_above = 0u, m_in = 0u;
  bool found = false;
  auto chk = [&](uint32_t cnt, uint32_t j) {
    if (!found && run + cnt >= target) {
      m_bin = static_cast<uint32_t>(8 * lane) + j;
      m_above = run;
      m_in = cnt;
      found = true;
    }
    run += cnt;
  };
  chk(c7, 7u); chk(c6, 6u); chk(c5, 5u); chk(c4, 4u);
  chk(c3, 3u); chk(c2, 2u); chk(c1, 1u); chk(c0, 0u);
  out_bin = __shfl_sync(0xffffffffu, m_bin, cut_lane);
  out_above = __shfl_sync(0xffffffffu, m_above, cut_lane);
  out_in_bin = __shfl_sync(0xffffffffu, m_in, cut_lane);
}

__global__ void __launch_bounds__(512, 2)
local_topk64_radix_kernel(
    const __half* __restrict__ logits,
    uint32_t* __restrict__ out_packed,  // nullable: [M, 132]
    float* __restrict__ out_vals,       // nullable: [M, 64]
    int32_t* __restrict__ out_ids,      // nullable: [M, 64]
    const float* __restrict__ temps,    // nullable: [num_seqs]
    int M, int rows_per_seq, int local_V, int vocab_start) {
  constexpr int kT = 512;
  constexpr int kW = 16;
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_cand_key[kRadixMaxCands];
  __shared__ int32_t s_cand_id[kRadixMaxCands];
  __shared__ uint32_t s_scan[2 * kW];
  __shared__ float s_warp_sum[kW];
  __shared__ uint32_t s_warp_max[kW];
  __shared__ uint32_t s_cand_cnt;
  __shared__ uint32_t s_bound, s_max_key, s_k_eff, s_hi_cut, s_above_hi, s_in_hi;
  __shared__ uint32_t s_exact_cut, s_ties_need, s_above_lo;
  __shared__ float s_lse;

  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const __half* const rptr = logits + static_cast<int64_t>(row) * local_V;
  const uint4* const rvec = reinterpret_cast<const uint4*>(rptr);
  const int vec_n = local_V >> 3;
  const int seq = (rows_per_seq > 1) ? (row / rows_per_seq) : row;
  const float raw_t = (temps != nullptr) ? __ldg(temps + seq) : 1.0f;
  const float inv_t = (raw_t > 1e-5f) ? (1.0f / raw_t) : 1.0f;
  const bool need_lse = (out_packed != nullptr);

  if (tid < 256) s_hist[tid] = 0u;
  if (tid == 0) s_cand_cnt = 0u;
  __syncthreads();

  // Sample first 4096 elems -> lower bound on cut high byte
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int idx = tid + s * kT;
    if (idx < local_V) {
      const uint16_t key = fp16_bits_to_ord16(__half_as_ushort(__ldg(rptr + idx)));
      if (key > kFp16NegInfOrd) atomicAdd(&s_hist[key >> 8], 1u);
    }
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t b = 0u, ab = 0u, inb = 0u, tot = 0u;
    radix_hist_find_warp0(s_hist, 64u, lane, b, ab, inb, tot);
    if (lane == 0) s_bound = (tot >= 64u) ? b : 0u;
  }
  __syncthreads();
  const uint32_t bound_byte = s_bound;
  if (tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  // Pass 1: vectorized uint4 scan for max_key + high-byte histogram >= bound_byte
  uint32_t my_max = 0u;
  auto pass1_one = [&](uint16_t bits) {
    const uint16_t key = fp16_bits_to_ord16(bits);
    my_max = max(my_max, static_cast<uint32_t>(key));
    if (key > kFp16NegInfOrd && (key >> 8) >= bound_byte) {
      atomicAdd(&s_hist[key >> 8], 1u);
    }
  };
  for (int i = tid; i < vec_n; i += kT) {
    const uint4 v = __ldg(rvec + i);
    pass1_one(static_cast<uint16_t>(v.x & 0xFFFFu)); pass1_one(static_cast<uint16_t>(v.x >> 16));
    pass1_one(static_cast<uint16_t>(v.y & 0xFFFFu)); pass1_one(static_cast<uint16_t>(v.y >> 16));
    pass1_one(static_cast<uint16_t>(v.z & 0xFFFFu)); pass1_one(static_cast<uint16_t>(v.z >> 16));
    pass1_one(static_cast<uint16_t>(v.w & 0xFFFFu)); pass1_one(static_cast<uint16_t>(v.w >> 16));
  }
  for (int i = (vec_n << 3) + tid; i < local_V; i += kT) {
    pass1_one(__half_as_ushort(__ldg(rptr + i)));
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) my_max = max(my_max, __shfl_xor_sync(0xffffffffu, my_max, m));
  if (lane == 0) s_warp_max[warp] = my_max;
  __syncthreads();

  if (warp == 0) {
    uint32_t bmax = (lane < kW) ? s_warp_max[lane] : 0u;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, m));
    uint32_t b = 0u, ab = 0u, inb = 0u, tot = 0u;
    radix_hist_find_warp0(s_hist, 64u, lane, b, ab, inb, tot);
    const uint32_t k_eff = min(tot, 64u);
    if (k_eff > 0u && k_eff < 64u) radix_hist_find_warp0(s_hist, k_eff, lane, b, ab, inb, tot);
    if (lane == 0) {
      s_max_key = bmax;
      s_k_eff = k_eff;
      s_hi_cut = b;
      s_above_hi = ab;
      s_in_hi = inb;
    }
  }
  __syncthreads();

  const uint32_t k_eff = s_k_eff;
  const float max_val = ord16_to_f32(static_cast<uint16_t>(s_max_key));
  const uint32_t hi_cut = s_hi_cut;
  const uint32_t above_hi = s_above_hi;
  const bool fast_path = (above_hi + s_in_hi) <= kRadixMaxCands;
  const bool calc_lse = need_lse && isfinite(max_val);
  if (!fast_path && tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  // Pass 2: exact LSE + collect candidates (and low-byte hist if crowded cut byte)
  float lsum = 0.0f;
  auto pass2_one = [&](uint16_t bits, int32_t idx) {
    const uint16_t key = fp16_bits_to_ord16(bits);
    if (key > kFp16NegInfOrd) {
      if (calc_lse) {
        lsum += __expf((__half2float(__ushort_as_half(bits)) - max_val) * inv_t);
      }
      const uint32_t hi = key >> 8;
      if (fast_path ? (hi >= hi_cut) : (hi > hi_cut)) {
        const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
        if (pos < kRadixMaxCands) {
          s_cand_key[pos] = key;
          s_cand_id[pos] = idx;
        }
      } else if (!fast_path && hi == hi_cut) {
        atomicAdd(&s_hist[key & 0xFFu], 1u);
      }
    }
  };
  for (int i = tid; i < vec_n; i += kT) {
    const uint4 v = __ldg(rvec + i);
    const int base = i << 3;
    pass2_one(static_cast<uint16_t>(v.x & 0xFFFFu), base + 0); pass2_one(static_cast<uint16_t>(v.x >> 16), base + 1);
    pass2_one(static_cast<uint16_t>(v.y & 0xFFFFu), base + 2); pass2_one(static_cast<uint16_t>(v.y >> 16), base + 3);
    pass2_one(static_cast<uint16_t>(v.z & 0xFFFFu), base + 4); pass2_one(static_cast<uint16_t>(v.z >> 16), base + 5);
    pass2_one(static_cast<uint16_t>(v.w & 0xFFFFu), base + 6); pass2_one(static_cast<uint16_t>(v.w >> 16), base + 7);
  }
  for (int i = (vec_n << 3) + tid; i < local_V; i += kT) {
    pass2_one(__half_as_ushort(__ldg(rptr + i)), i);
  }
  if (calc_lse) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, m);
    if (lane == 0) s_warp_sum[warp] = lsum;
  }
  __syncthreads();

  if (warp == 0) {
    if (lane == 0) {
      float lse = -INFINITY;
      if (need_lse) {
        if (isfinite(max_val)) {
          float tot = 0.0f;
#pragma unroll
          for (int w = 0; w < kW; ++w) tot += s_warp_sum[w];
          lse = max_val * inv_t + logf(fmaxf(tot, 1e-38f));
        } else if (isinf(max_val) && max_val > 0.0f) {
          lse = INFINITY;
        }
      }
      s_lse = lse;
    }
    if (!fast_path && k_eff > 0u) {
      uint32_t b = 0u, ab = 0u, inb = 0u, tot = 0u;
      const uint32_t need_hi = (k_eff > above_hi) ? (k_eff - above_hi) : 1u;
      radix_hist_find_warp0(s_hist, need_hi, lane, b, ab, inb, tot);
      if (lane == 0) {
        s_exact_cut = (hi_cut << 8) | b;
        s_ties_need = (need_hi > ab) ? (need_hi - ab) : 0u;
        s_above_lo = ab;
      }
    }
  }
  __syncthreads();

  // Rare Pass 3 (crowded cut byte)
  if (!fast_path && k_eff > 0u) {
    const uint32_t exact_cut = s_exact_cut;
    const uint32_t ties_need = s_ties_need;
    const uint32_t above_exp = s_above_lo;
    uint32_t ties_taken = 0u, above_taken = 0u;
    int parity = 0;
    for (int base = 0; base < local_V; base += kT) {
      const int idx = base + tid;
      const uint16_t key = (idx < local_V) ? fp16_bits_to_ord16(__half_as_ushort(__ldg(rptr + idx))) : 0u;
      const bool in_b = (key > kFp16NegInfOrd) && ((key >> 8) == hi_cut);
      const bool above = in_b && (key > exact_cut);
      const bool tie = in_b && (key == exact_cut);
      if (above) {
        const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
        if (pos < kRadixMaxCands) { s_cand_key[pos] = key; s_cand_id[pos] = idx; }
      }
      const uint32_t tb = __ballot_sync(0xffffffffu, tie);
      const uint32_t ac = __popc(__ballot_sync(0xffffffffu, above));
      if (lane == 0) s_scan[parity * kW + warp] = (ac << 16) | __popc(tb);
      __syncthreads();
      uint32_t before = 0u, total = 0u;
#pragma unroll
      for (int w = 0; w < kW; ++w) {
        const uint32_t sv = s_scan[parity * kW + w];
        if (w < warp) before += sv;
        total += sv;
      }
      if (tie) {
        const uint32_t rnk = ties_taken + (before & 0xFFFFu) + __popc(tb & ((1u << lane) - 1u));
        if (rnk < ties_need) {
          const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
          if (pos < kRadixMaxCands) { s_cand_key[pos] = key; s_cand_id[pos] = idx; }
        }
      }
      ties_taken += total & 0xFFFFu;
      above_taken += total >> 16;
      parity ^= 1;
      if (ties_taken >= ties_need && above_taken >= above_exp) break;
    }
    __syncthreads();
  }

  // Bitonic sort descending by (key, -id) over power-of-2 padded s_cand_key/s_cand_id
  const uint32_t cnt = min(s_cand_cnt, kRadixMaxCands);
  uint32_t n_pow2 = 1u;
  while (n_pow2 < cnt) n_pow2 <<= 1;
  if (n_pow2 < 64u) n_pow2 = 64u;
  if (tid >= static_cast<int>(cnt) && tid < static_cast<int>(n_pow2)) {
    s_cand_key[tid] = 0u;
    s_cand_id[tid] = 0x7fffffff;
  }
  __syncthreads();

  const int half_n = static_cast<int>(n_pow2 >> 1);
  for (int k = 2; k <= static_cast<int>(n_pow2); k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < half_n) {
        const int lo = (tid & (j - 1)) | ((tid & ~(j - 1)) << 1);
        const int hi = lo | j;
        const uint32_t ka = s_cand_key[lo], kb = s_cand_key[hi];
        const int32_t ia = s_cand_id[lo], ib = s_cand_id[hi];
        const bool desc = ((lo & k) == 0);
        const bool a_lt_b = (ka < kb) || (ka == kb && ia > ib);
        if (desc ? a_lt_b : !a_lt_b) {
          s_cand_key[lo] = kb; s_cand_id[lo] = ib;
          s_cand_key[hi] = ka; s_cand_id[hi] = ia;
        }
      }
      __syncthreads();
    }
  }

  if (tid < 64) {
    const bool valid = (static_cast<uint32_t>(tid) < k_eff) && (s_cand_key[tid] > kFp16NegInfOrd);
    const float fv = valid ? ord16_to_f32(static_cast<uint16_t>(s_cand_key[tid])) : -INFINITY;
    const int32_t gid = valid ? (vocab_start + s_cand_id[tid]) : -1;
    if (out_vals != nullptr) out_vals[row * 64 + tid] = fv;
    if (out_ids != nullptr)  out_ids[row * 64 + tid] = gid;
    if (out_packed != nullptr) {
      uint32_t* dst = out_packed + static_cast<size_t>(row) * 132u;
      dst[tid] = __float_as_uint(fv);
      dst[64 + tid] = static_cast<uint32_t>(gid);
      if (tid == 0) {
        dst[128] = __float_as_uint(s_lse);
        dst[129] = 0u; dst[130] = 0u; dst[131] = 0u;
      }
    }
  }
}

// Device helper: 128 threads merge 4 TP ranks' Top-64 packets + exact global LSE in SMEM!
__device__ __forceinline__ void tp4_merge_topk64_smem(
    const uint32_t* __restrict__ gathered_packed, int M, int row, int tid,
    float* s_val, int32_t* s_id, float* s_lse_out) {
  const int r0 = tid >> 6;          // 0 or 1
  const int k0 = tid & 63;
  const int r1 = r0 + 2;            // 2 or 3
  const uint32_t* p0 = gathered_packed + (static_cast<size_t>(r0) * M + row) * 132u;
  const uint32_t* p1 = gathered_packed + (static_cast<size_t>(r1) * M + row) * 132u;
  s_val[tid] = __uint_as_float(__ldg(p0 + k0));
  s_id[tid]  = static_cast<int32_t>(__ldg(p0 + 64 + k0));
  s_val[tid + 128] = __uint_as_float(__ldg(p1 + k0));
  s_id[tid + 128]  = static_cast<int32_t>(__ldg(p1 + 64 + k0));
  if (tid == 0) {
    float l0 = __uint_as_float(__ldg(gathered_packed + (0ull * M + row) * 132u + 128u));
    float l1 = __uint_as_float(__ldg(gathered_packed + (1ull * M + row) * 132u + 128u));
    float l2 = __uint_as_float(__ldg(gathered_packed + (2ull * M + row) * 132u + 128u));
    float l3 = __uint_as_float(__ldg(gathered_packed + (3ull * M + row) * 132u + 128u));
    float lm = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    if (isfinite(lm)) {
      float z = expf(l0 - lm) + expf(l1 - lm) + expf(l2 - lm) + expf(l3 - lm);
      *s_lse_out = lm + logf(fmaxf(z, 1e-38f));
    } else {
      *s_lse_out = lm;
    }
  }
  __syncthreads();

  // Exact 256-element bitonic sort descending by (val, -id) -> 128 threads = 1 pair/thread!
  for (int k = 2; k <= 256; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int lo = (tid & (j - 1)) | ((tid & ~(j - 1)) << 1);
      const int hi = lo | j;
      const float va = s_val[lo], vb = s_val[hi];
      const int32_t ia = s_id[lo], ib = s_id[hi];
      const bool desc = ((lo & k) == 0);
      const bool a_lt_b = (va < vb) || (va == vb && ia > ib);
      if (desc ? a_lt_b : !a_lt_b) {
        s_val[lo] = vb; s_id[lo] = ib;
        s_val[hi] = va; s_id[hi] = ia;
      }
      __syncthreads();
    }
  }
}

// Compute filtered normalized probs[0..kept-1] from sorted top-64 + exact full-vocab global LSE
__device__ __forceinline__ void compute_filtered_probs_smem(
    const float* s_val, const int32_t* s_id, float* s_prob,
    float temp, float top_p, int32_t top_k, float global_lse,
    int32_t& out_n_valid, int32_t& out_kept) {
  int32_t n_valid = 0;
  for (int i = 0; i < 64; ++i) {
    if (s_id[i] >= 0 && isfinite(s_val[i])) ++n_valid;
    else break;
  }
  out_n_valid = n_valid;
  if (n_valid == 0) { out_kept = 0; return; }
  if (temp <= 1e-5f) {
    s_prob[0] = 1.0f;
    out_kept = 1;
    return;
  }
  const int32_t lim = (top_k > 0 && top_k < n_valid) ? top_k : n_valid;
  const float inv_t = 1.0f / temp;
  const bool use_global = isfinite(global_lse) && (top_k <= 0 || top_k >= 64) && (top_p >= 1.0f - 1e-6f);
  const float ref = use_global ? global_lse : (s_val[0] * inv_t);
  float raw_sum = 0.0f;
  for (int i = 0; i < lim; ++i) {
    const float p = expf(s_val[i] * inv_t - ref);
    s_prob[i] = p;
    raw_sum += p;
  }
  if (!use_global && raw_sum > 0.0f) {
    const float inv_s = 1.0f / raw_sum;
    for (int i = 0; i < lim; ++i) s_prob[i] *= inv_s;
    raw_sum = 1.0f;
  }
  int32_t kept = lim;
  if (top_p > 0.0f && top_p < 1.0f) {
    float cum = 0.0f;
    for (int i = 0; i < lim; ++i) {
      cum += s_prob[i];
      if (cum >= top_p) { kept = i + 1; break; }
    }
  }
  float fsum = 0.0f;
  for (int i = 0; i < kept; ++i) fsum += s_prob[i];
  if (fsum > 0.0f) {
    const float inv_f = 1.0f / fsum;
    for (int i = 0; i < kept; ++i) s_prob[i] *= inv_f;
  } else {
    s_prob[0] = 1.0f;
    kept = 1;
  }
  out_kept = kept;
}

__device__ __forceinline__ int32_t sample_cdf_t0(const float* probs, int32_t kept, float u) {
  float acc = 0.0f;
  int32_t last = 0;
  for (int i = 0; i < kept; ++i) {
    if (probs[i] > 0.0f) {
      last = i;
      acc += probs[i];
      if (acc >= u) return i;
    }
  }
  return last;
}

__global__ void __launch_bounds__(128, 4)
tp_merge_topk64_sample_kernel(
    const uint32_t* __restrict__ gathered_packed,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const uint32_t* __restrict__ seed_lo,
    const uint32_t* __restrict__ seed_hi,
    const uint32_t* __restrict__ steps,
    int32_t* __restrict__ out_tokens,
    int B) {
  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ float s_prob[64];
  __shared__ float s_lse;

  const int row = static_cast<int>(blockIdx.x);
  if (row >= B) return;
  const int tid = static_cast<int>(threadIdx.x);

  tp4_merge_topk64_smem(gathered_packed, B, row, tid, s_val, s_id, &s_lse);
  if (tid == 0) {
    const float temp = temps[row];
    const float top_p = top_ps[row];
    const int32_t top_k = top_ks[row];
    int32_t n_valid = 0, kept = 0;
    compute_filtered_probs_smem(s_val, s_id, s_prob, temp, top_p, top_k, s_lse, n_valid, kept);
    if (n_valid == 0) {
      out_tokens[row] = -2;  // W2 Non-finite logit guard (never silently emit token 0!)
    } else if (kept <= 1) {
      out_tokens[row] = s_id[0];
    } else {
      const float2 u = philox4x32_10_u01(seed_lo[row], seed_hi[row], steps[row], static_cast<uint32_t>(row));
      out_tokens[row] = s_id[sample_cdf_t0(s_prob, kept, u.x)];
    }
  }
}

__global__ void __launch_bounds__(128, 4)
mtp_rejection_prep_sync_kernel(
    const uint32_t* __restrict__ gathered_packed,
    const int32_t* __restrict__ d_in_ids,
    const int32_t* __restrict__ d_cache_locs,
    const int32_t* __restrict__ d_seq_req_ids,
    const int32_t* __restrict__ d_seq_lens,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const uint32_t* __restrict__ seed_lo,
    const uint32_t* __restrict__ seed_hi,
    const uint32_t* __restrict__ steps,
    int32_t* __restrict__ d_accept_idx,
    int32_t* __restrict__ d_mtp_ext_ids,
    int32_t* __restrict__ d_mtp_ext_locs,
    int32_t* __restrict__ d_mtp_tail_idx,
    int32_t* __restrict__ d_mtp_ext_lens,
    int32_t* __restrict__ d_mtp_d0_len,
    int32_t* __restrict__ d_mtp_d1_len,
    int32_t* __restrict__ d_round_out,
    int B_pad) {
  __shared__ float s_val[256];
  __shared__ int32_t s_id[256];
  __shared__ float s_prob[64];
  __shared__ float s_lse;
  __shared__ int32_t s_stop;
  __shared__ int32_t s_j;
  __shared__ int32_t s_toks[4];

  const int b = static_cast<int>(blockIdx.x);
  if (b >= B_pad) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int base = b * 4;
  const int32_t slot = d_seq_req_ids[b];

  if (slot < 0) {
    if (tid == 0) {
      d_accept_idx[b] = 0;
      d_mtp_tail_idx[b] = base;
      d_mtp_ext_lens[b] = 1;
      d_mtp_d0_len[b] = 1;
      d_mtp_d1_len[b] = 1;
      d_round_out[B_pad * 7 + b] = 1;
      for (int k = 0; k < 4; ++k) {
        d_round_out[base + k] = 0;
        d_mtp_ext_ids[base + k] = 0;
        d_mtp_ext_locs[base + k] = -1;
      }
    }
    return;
  }

  if (tid == 0) {
    s_stop = 0;
    s_j = 0;
    s_toks[0] = 0; s_toks[1] = 0; s_toks[2] = 0; s_toks[3] = 0;
  }
  __syncthreads();

  const float temp = temps[b];
  const float top_p = top_ps[b];
  const int32_t top_k = top_ks[b];
  const uint32_t slo = seed_lo[b], shi = seed_hi[b], stp = steps[b];
  const int M_pad = B_pad * 4;

  for (int k = 0; k < 4; ++k) {
    if (s_stop) break;
    tp4_merge_topk64_smem(gathered_packed, M_pad, base + k, tid, s_val, s_id, &s_lse);
    if (tid == 0) {
      int32_t n_valid = 0, kept = 0;
      compute_filtered_probs_smem(s_val, s_id, s_prob, temp, top_p, top_k, s_lse, n_valid, kept);
      const float2 u = philox4x32_10_u01(slo, shi, stp, static_cast<uint32_t>(k));
      if (n_valid == 0) {
        // W2 Non-finite logit guard: abort speculative step and report -2 cleanly
        s_toks[k] = -2;
        s_j = k;
        s_stop = 1;
      } else if (k < 3) {
        const int32_t draft_tok = d_in_ids[base + k + 1];
        if (temp <= 1e-5f) {
          const int32_t best_tok = s_id[0];
          s_toks[k] = best_tok;
          if (best_tok != draft_tok) { s_j = k; s_stop = 1; }
        } else {
          int32_t d_slot = -1;
          for (int i = 0; i < kept; ++i) {
            if (s_id[i] == draft_tok && s_prob[i] > 0.0f) { d_slot = i; break; }
          }
          const float p_draft = (d_slot >= 0) ? s_prob[d_slot] : 0.0f;
          if (u.x < p_draft) {
            s_toks[k] = draft_tok;
          } else {
            // Exact unbiased residual distribution: max(0, p(x) - 1_{x==draft}) / (1 - p(draft))
            int32_t chosen = (s_id[0] >= 0) ? s_id[0] : -2;
            if (kept > 0) {
              float rsum = 0.0f;
              for (int i = 0; i < kept; ++i) {
                const float r = (i == d_slot) ? 0.0f : s_prob[i];
                s_prob[i] = r;
                rsum += r;
              }
              if (rsum > 0.0f) {
                const float inv_r = 1.0f / rsum;
                for (int i = 0; i < kept; ++i) s_prob[i] *= inv_r;
                chosen = s_id[sample_cdf_t0(s_prob, kept, u.y)];
              }
            }
            s_toks[k] = chosen;
            s_j = k;
            s_stop = 1;
          }
        }
      } else {
        int32_t chosen = (s_id[0] >= 0) ? s_id[0] : -2;
        if (kept > 1) chosen = s_id[sample_cdf_t0(s_prob, kept, u.x)];
        s_toks[3] = chosen;
        s_j = 3;
        s_stop = 1;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int j = s_j;
    const int base_len = d_seq_lens[base + 0] - 1;
    d_accept_idx[b] = j;
    d_mtp_tail_idx[b] = base + j;
    d_mtp_ext_lens[b] = base_len + j + 1;
    d_mtp_d0_len[b]   = base_len + j + 2;
    d_mtp_d1_len[b]   = base_len + j + 3;
    d_round_out[B_pad * 7 + b] = j + 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      d_round_out[base + k]    = s_toks[k];
      d_mtp_ext_ids[base + k]  = (k <= j && s_toks[k] >= 0) ? s_toks[k] : 0;
      d_mtp_ext_locs[base + k] = (k <= j && s_toks[k] >= 0) ? d_cache_locs[base + k] : -1;
    }
  }
}


__global__ void scatter_req_to_tok_kernel(
    int32_t* __restrict__ req_to_tok, const int32_t* __restrict__ req_ids,
    const int32_t* __restrict__ seq_lens, const int32_t* __restrict__ cache_locs,
    int M, int req_stride) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  const int loc = cache_locs[i];
  const int r = req_ids[i];
  const int pos = seq_lens[i] - 1;
  if (loc >= 0 && r >= 0 && pos >= 0 && pos < req_stride) {
    req_to_tok[static_cast<int64_t>(r) * req_stride + pos] = loc;
  }
}

}  // namespace

// ============================================================================
// Public C++ API Implementations (matching include/kernels.cuh)
// ============================================================================
void vocab_parallel_embed_f16(const int32_t* input_ids, const __half* embed_w, __half* out, int M, int H, int vocab_start, int local_V, cudaStream_t stream) {
  if (M <= 0) return;
  dim3 grid((H / 8 + 255) / 256, M);
  vocab_parallel_embed_kernel<<<grid, 256, 0, stream>>>(input_ids, embed_w, out, M, H, vocab_start, local_V);
}

void rmsnorm_f16(const __half* x, const __half* w, __half* out, int M, int H, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  rmsnorm_f16_kernel<<<M, 256, 0, stream>>>(x, w, out, M, H, eps);
}

void rmsnorm_add_f16(const __half* x, __half* residual, const __half* w, __half* out, int M, int H, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  rmsnorm_add_f16_kernel<<<M, 256, 0, stream>>>(x, residual, w, out, M, H, eps);
}

void layernorm_f16(const __half* x, const __half* w, const __half* b, __half* out, int M, int H, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  layernorm_f16_kernel<<<M, 256, 0, stream>>>(x, w, b, out, M, H, eps);
}

void add_f16(const __half* a, const __half* b, __half* out, int numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const int64_t n2 = numel >> 1;
  add_f16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(a, b, out, n2);
}

void clamped_relu2_f16(const __half* x, __half* out, int numel, float clamp_scale, cudaStream_t stream) {
  if (numel <= 0) return;
  const float cs = clamp_scale;
  const float inv_cs = 1.0f / cs;
  const int64_t n2 = numel >> 1;
  clamped_relu2_f16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(x, out, n2, cs, inv_cs);
}

void small_n_linear_f16(const __half* x, const __half* w, __half* out, int M, int N, int K, cudaStream_t stream) {
  if (M <= 0) return;
  if (M <= 4) small_n_linear_f16_kernel<4><<<dim3(N, 1), 256, 0, stream>>>(x, w, out, M, N, K);
  else        small_n_linear_f16_kernel<8><<<dim3(N, (M + 7) / 8), 256, 0, stream>>>(x, w, out, M, N, K);
}

void wide_residual_write_read_rmsnorm_f16(
    __half* streams, const __half* update, const float* write_logit, const float* ret_logit,
    const float* read_logit1, const __half* norm_w1, __half* out1,
    const float* read_logit2, const __half* norm_w2, __half* out2,
    int M, int H, float eps1, float eps2, float max_forget, cudaStream_t stream) {
  if (M <= 0) return;
  const bool do_write = (update != nullptr);
  const bool do_read2 = (read_logit2 != nullptr);
#define LAUNCH_WR(W, R2) \
  if (H == 3072) wide_res_3072_kernel<__half, W, false, R2><<<M, 384, 0, stream>>>(streams, update, nullptr, write_logit, ret_logit, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, eps1, eps2, max_forget); \
  else           wide_res_kernel<__half, W, false, R2><<<M, 256, 0, stream>>>(streams, update, nullptr, write_logit, ret_logit, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, eps1, eps2, max_forget);
  if (!do_write && !do_read2) { LAUNCH_WR(false, false); }
  else if (!do_write && do_read2) { LAUNCH_WR(false, true); }
  else if (do_write && !do_read2) { LAUNCH_WR(true, false); }
  else { LAUNCH_WR(true, true); }
#undef LAUNCH_WR
}

void rmsnorm_gated_mamba2_f16(const __half* x, const __half* z, const __half* w, __half* out, int M, int H, int group_size, float eps, int z_stride, cudaStream_t stream) {
  if (M <= 0) return;
  const int num_heads = H / group_size; // 384 / 64 = 6
  const int total_groups = M * num_heads;
  const int blocks = (total_groups + 7) / 8;
  rmsnorm_gated_mamba2_64_kernel<<<blocks, 256, 0, stream>>>(x, z, w, out, M, num_heads, H, z_stride, eps);
}

void causal_conv1d_silu_prefill_f16(
    const __half* qkv_in, const __half* conv_w, __half* conv_states,
    const int32_t* slot_ids, const int32_t* cu_seqlens, const uint8_t* has_init,
    __half* qkv_out, int num_seqs, int T, int D, int qkv_stride, cudaStream_t stream) {
  if (num_seqs <= 0 || T <= 0) return;
  dim3 grid((D + 255) / 256, (T + 63) / 64, num_seqs);
  causal_conv1d_silu_prefill_kernel<<<grid, 256, 0, stream>>>(
      qkv_in, conv_w, conv_states, slot_ids, cu_seqlens, has_init, qkv_out, D, qkv_stride);
}

void causal_conv1d_silu_decode_f16(
    const __half* qkv_in, const __half* conv_w, __half* conv_states,
    const int32_t* slot_ids, __half* qkv_out, int B, int D, int qkv_stride, cudaStream_t stream) {
  if (B <= 0) return;
  dim3 grid((D + 255) / 256, B);
  causal_conv1d_silu_decode_kernel<<<grid, 256, 0, stream>>>(
      qkv_in, conv_w, conv_states, slot_ids, qkv_out, B, D, qkv_stride);
}

void causal_conv1d_silu_verify_f16(
    const __half* qkv_in, const __half* conv_w, __half* conv_states, __half* inter_conv,
    const int32_t* slot_ids, __half* qkv_out, int B, int K, int D, int qkv_stride, cudaStream_t stream) {
  if (B <= 0) return;
  dim3 grid((D + 255) / 256, B);
  causal_conv1d_silu_verify_kernel<<<grid, 256, 0, stream>>>(
      qkv_in, conv_w, conv_states, inter_conv, slot_ids, qkv_out, B, K, D, qkv_stride);
}

void gdp_commit_verify_state_f16(
    __half* conv_states, const __half* inter_conv,
    __half* ssm_states,  const __half* inter_ssm,
    const int32_t* slot_ids, const int32_t* accept_idx,
    int B, int K, int D_conv, int ssm_elems_per_slot, cudaStream_t stream) {
  if (B <= 0) return;
  const int conv_elems = 3 * D_conv;
  const int max_elems = std::max(conv_elems, ssm_elems_per_slot);
  dim3 grid((max_elems / 8 + 255) / 256, B);
  gdp_commit_verify_state_kernel<<<grid, 256, 0, stream>>>(
      conv_states, inter_conv, ssm_states, inter_ssm, slot_ids, accept_idx, B, K, conv_elems, ssm_elems_per_slot);
}

void gdp_decode_3hh_f16(
    const __half* mixed_qkv, const __half* decay, const __half* beta,
    const float* A_log, const float* dt_bias, __half* ssm_states,
    const int32_t* slot_ids, __half* out, int B, int HV, int db_stride, float scale, cudaStream_t stream) {
  if (B <= 0) return;
  dim3 grid(8 * HV, B);
  gdp_3hh_recurrent_kernel<__half, int32_t, false><<<grid, 64, 0, stream>>>(
      mixed_qkv, decay, beta, A_log, dt_bias, ssm_states, nullptr, out,
      slot_ids, nullptr, B, HV, 1, HV * 704, db_stride, db_stride, scale, false, 0.0f, false);
}

void gdp_verify_3hh_f16(
    const __half* mixed_qkv, const __half* decay_beta,
    const float* A_log, const float* dt_bias, __half* ssm_states, __half* inter_ssm,
    const int32_t* slot_ids, __half* out, int B, int K, int HV, int db_stride, float scale, cudaStream_t stream) {
  if (B <= 0) return;
  dim3 grid(8 * HV, B);
  gdp_3hh_recurrent_kernel<__half, int32_t, true><<<grid, 64, 0, stream>>>(
      mixed_qkv, decay_beta, decay_beta + HV, A_log, dt_bias, ssm_states, inter_ssm, out,
      slot_ids, nullptr, B, HV, K, HV * 704, db_stride, db_stride, scale, false, 0.0f, true);
}

void gdp_decode_fused_3in1_f16(
    const __half* qkv_gate, const __half* decay_beta, const __half* conv_w,
    const float* A_log, const float* dt_bias, const __half* o_norm_w,
    __half* conv_states, __half* ssm_states,
    float* o_scratch, uint32_t* conv_done, uint32_t* norm_done,
    const int32_t* slot_ids, __half* normed_o,
    int B, float scale, float rms_eps, cudaStream_t stream) {
  if (B <= 0) return;
  if (B <= 2) {
    gdp_decode_fused_3in1_kernel<8, 256, 1, 4><<<dim3(8, B * 6), 256, 0, stream>>>(
        qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
        conv_states, ssm_states, o_scratch, conv_done, norm_done,
        slot_ids, normed_o, B, scale, rms_eps);
  } else if (B <= 4) {
    gdp_decode_fused_3in1_kernel<4, 256, 2, 4><<<dim3(4, B * 6), 256, 0, stream>>>(
        qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
        conv_states, ssm_states, o_scratch, conv_done, norm_done,
        slot_ids, normed_o, B, scale, rms_eps);
  } else if (B <= 8) {
    gdp_decode_fused_3in1_kernel<2, 256, 4, 2><<<dim3(2, B * 6), 256, 0, stream>>>(
        qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
        conv_states, ssm_states, o_scratch, conv_done, norm_done,
        slot_ids, normed_o, B, scale, rms_eps);
  } else {
    gdp_decode_fused_3in1_kernel<1, 512, 4, 2><<<dim3(1, B * 6), 512, 0, stream>>>(
        qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
        conv_states, ssm_states, o_scratch, conv_done, norm_done,
        slot_ids, normed_o, B, scale, rms_eps);
  }
}

void gdp_verify_fused_3in1_f16(
    const __half* qkv_gate, const __half* decay_beta, const __half* conv_w,
    const float* A_log, const float* dt_bias, const __half* o_norm_w,
    __half* conv_states, __half* ssm_states, __half* conv_hist, float* rbuf_kv,
    float* o_scratch, uint32_t* conv_done, uint32_t* norm_done,
    const int32_t* slot_ids, const int32_t* replay_slots,
    const int32_t* replay_ns, const int32_t* replay_sides,
    __half* normed_o, int B, int Tc, float scale, float rms_eps, cudaStream_t stream) {
  if (B <= 0) return;
  if (Tc == 0) {
    if (B <= 2) {
      gdp_verify_fused_3in1_kernel<8, 256, 1, 4, true><<<dim3(8, B * 6), 256, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    } else if (B <= 8) {
      gdp_verify_fused_3in1_kernel<4, 512, 1, 2, true><<<dim3(4, B * 6), 512, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    } else {
      gdp_verify_fused_3in1_kernel<2, 512, 2, 2, true><<<dim3(2, B * 6), 512, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    }
  } else {
    if (B <= 2) {
      gdp_verify_fused_3in1_kernel<8, 256, 1, 4, false><<<dim3(8, B * 6), 256, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    } else if (B <= 8) {
      gdp_verify_fused_3in1_kernel<4, 512, 1, 2, false><<<dim3(4, B * 6), 512, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    } else {
      gdp_verify_fused_3in1_kernel<2, 512, 2, 2, false><<<dim3(2, B * 6), 512, 0, stream>>>(
          qkv_gate, decay_beta, conv_w, A_log, dt_bias, o_norm_w,
          conv_states, ssm_states, conv_hist, rbuf_kv, o_scratch, conv_done, norm_done,
          slot_ids, replay_slots, replay_ns, replay_sides, normed_o, B, scale, rms_eps);
    }
  }
}

void gdp_prefill_3hh_f16(
    GpuArena& arena,
    const __half* mixed_qkv, const __half* decay_beta,
    const float* A_log, const float* dt_bias, __half* ssm_states,
    const int32_t* slot_ids, const int32_t* cu_seqlens,
    const int64_t* cu_exp, const int64_t* chunk_idx, const int64_t* chunk_off,
    int num_seqs, int T, int nt_total, int HV, int db_stride, float scale,
    __half* out, cudaStream_t stream) {
  (void)cu_seqlens;
  if (num_seqs <= 0 || T <= 0 || nt_total <= 0) return;
  static bool carve_set[8] = {false};
  int dev = 0; cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !carve_set[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(sm70_chunk_kkt_solve_k128_kernel<int64_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(sm70_chunk_fwd_o_hh3_k128_v64_kernel<int64_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carve_set[dev] = true;
    }
  }
  const size_t mark = arena.mark();
  const size_t T3 = static_cast<size_t>(T) * 3;
  __half* q_norm  = arena.alloc<__half>(static_cast<size_t>(T) * HV * 128);
  __half* ek_norm = arena.alloc<__half>(T3 * HV * 128);
  __half* ev      = arena.alloc<__half>(T3 * HV * 64);
  float*  eg_cs   = arena.alloc<float>(T3 * HV);
  float*  eb      = arena.alloc<float>(T3 * HV);
  __half* A_mat   = arena.alloc<__half>(T3 * HV * 64);
  __half* w_out   = arena.alloc<__half>(T3 * HV * 128);
  __half* u_out   = arena.alloc<__half>(T3 * HV * 64);
  __half* h_out   = arena.alloc<__half>(static_cast<size_t>(nt_total) * HV * 64 * 128);
  __half* v_new   = arena.alloc<__half>(T3 * HV * 64);

  sm70_gdp_prep_qkv_3hh_kernel<<<(T * HV + 3) / 4, 128, 0, stream>>>(
      mixed_qkv, decay_beta, decay_beta + HV, A_log, dt_bias,
      q_norm, ek_norm, ev, eg_cs, eb, T, HV, db_stride, db_stride, 0, 0.0f);
  sm70_chunk_cumsum64_inplace_kernel<int64_t><<<dim3(nt_total, HV), 64, 0, stream>>>(
      eg_cs, cu_exp, chunk_idx, HV);
  sm70_chunk_kkt_solve_k128_kernel<int64_t><<<dim3(nt_total, HV), 256, 0, stream>>>(
      ek_norm, eg_cs, eb, A_mat, cu_exp, chunk_idx, HV, HV);
  sm70_recompute_w_u_k128_v64_kernel<int64_t><<<dim3(nt_total, HV), 256, 0, stream>>>(
      ek_norm, ev, eb, eg_cs, A_mat, w_out, u_out, cu_exp, chunk_idx, HV);
  sm70_chunk_delta_h_k128_v64_kernel<__half, int64_t><<<dim3(8, HV * num_seqs), 256, 0, stream>>>(
      ek_norm, w_out, u_out, eg_cs, h_out, v_new, ssm_states, slot_ids, cu_exp, chunk_off, HV, HV);
  sm70_chunk_fwd_o_hh3_k128_v64_kernel<int64_t><<<dim3(nt_total, HV), 192, 0, stream>>>(
      q_norm, ek_norm, v_new, h_out, eg_cs, out, cu_exp, chunk_idx, HV, HV, scale);
  arena.restore(mark);
}

void kv_write_e5m2_f16(const __half* qkv, const int32_t* cache_locs, uint8_t* k_cache, uint8_t* v_cache, int M, int qkv_stride, int k_off, int v_off, cudaStream_t stream) {
  if (M <= 0) return;
  kv_write_e5m2_f16_kernel<<<M, 256, 0, stream>>>(qkv, cache_locs, k_cache, v_cache, M, qkv_stride, k_off, v_off);
}

void kv_write_fp16(const __half* qkv, const int32_t* cache_locs, __half* k_cache, __half* v_cache, int M, int qkv_stride, int k_off, int v_off, cudaStream_t stream) {
  if (M <= 0) return;
  kv_write_fp16_kernel<<<M, 256, 0, stream>>>(qkv, cache_locs, k_cache, v_cache, M, qkv_stride, k_off, v_off);
}

void indexer_k_norm_write_f16(const __half* k_raw, const __half* gamma, const __half* beta, const int32_t* cache_locs, __half* k_cache, int M, int k_stride, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  indexer_k_norm_write_f16_kernel<int32_t><<<(M + 7) / 8, 256, 0, stream>>>(
      k_raw, gamma, beta, cache_locs, k_cache, M, k_stride, eps);
}

void gather_index_k_f16(const __half* k_cache, const int32_t* req_to_tok, int req_id, int req_stride, int slen, __half* k_seq_out, cudaStream_t stream) {
  if (slen <= 0) return;
  gather_index_k_kernel<<<(slen + 7) / 8, 256, 0, stream>>>(k_cache, req_to_tok, req_id, req_stride, slen, k_seq_out);
}

void indexer_short_topk(const int32_t* row_ends, int32_t* out_idx, int rows, int topk, cudaStream_t stream) {
  if (rows <= 0) return;
  dim3 grid((topk + 255) / 256, rows);
  indexer_short_topk_kernel<<<grid, 256, 0, stream>>>(row_ends, out_idx, rows, topk);
}

void indexer_topk2048_bmax16(
    GpuArena& arena, const __half* q, const __half* k_seq, const float* w_scaled,
    const int32_t* row_ends, int32_t* out_idx, int C, int S, cudaStream_t stream) {
  if (C <= 0 || S <= 0) return;
  static bool cfg[8] = {false};
  int dev = 0; cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !cfg[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(sm70_indexer_logits_4h128_f16_bmax16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(SmemTopkBmax16_2048)));
      cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cfg[dev] = true;
    }
  }
  const int S_pad = (S + 31) & ~31;
  const int num_b16 = S_pad >> 4;
  // Bound scratch to ~256 MB FP16 inside arena
  const int raw_chunk = static_cast<int>((128LL * 1024LL * 1024LL) / std::max(S_pad, 1));
  const int chunk_rows = std::min(C, std::max(64, (raw_chunk / 64) * 64));
  const size_t mark = arena.mark();
  __half* logits_f16 = arena.alloc<__half>(static_cast<size_t>(chunk_rows) * S_pad);
  __half* bmax16_f16 = arena.alloc<__half>(static_cast<size_t>(chunk_rows) * num_b16);

  for (int r0 = 0; r0 < C; r0 += chunk_rows) {
    const int cr = std::min(chunk_rows, C - r0);
    sm70_indexer_logits_4h128_f16_bmax16_kernel<<<dim3((cr + 63) / 64, (S + 127) / 128), 256, 0, stream>>>(
        q + static_cast<int64_t>(r0) * 512, k_seq, w_scaled + static_cast<int64_t>(r0) * 4,
        row_ends + r0, logits_f16, bmax16_f16, cr, S, S_pad, num_b16);
    sm70_fast_topk_f16_bmax16_kernel<2048><<<cr, 256, sizeof(SmemTopkBmax16_2048), stream>>>(
        logits_f16, bmax16_f16, row_ends + r0, out_idx + static_cast<int64_t>(r0) * 2048,
        S_pad, S, num_b16);
  }
  arena.restore(mark);
}

void indexer_decode_topk2048(
    GpuArena& arena, const __half* q, const __half* w_raw, const __half* k_cache,
    const int32_t* req_to_tok, const int32_t* req_ids, const int32_t* row_ends,
    int32_t* out_idx, int B, int w_stride, int req_stride, int max_seq_cap, float weights_scale,
    cudaStream_t stream) {
  if (B <= 0) return;
  if (max_seq_cap <= 2048) {
    indexer_short_topk(row_ends, out_idx, B, 2048, stream);
    return;
  }
  static bool cfg[8] = {false};
  int dev = 0; cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !cfg[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(SmemTopkBmax16_2048)));
      cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cfg[dev] = true;
    }
  }
  const int S_pad = (max_seq_cap + 31) & ~31;
  const int num_b16 = S_pad >> 4;
  const size_t mark = arena.mark();
  __half* logits_f16 = arena.alloc<__half>(static_cast<size_t>(B) * S_pad);
  __half* bmax16_f16 = arena.alloc<__half>(static_cast<size_t>(B) * num_b16);
  const int grid_x = std::min(num_b16, std::max(16, (320 + B - 1) / B));
  indexer_paged_logits_f16_bmax16_kernel<<<dim3(grid_x, B), 256, 0, stream>>>(
      q, w_raw, k_cache, req_to_tok, req_ids, row_ends, logits_f16, bmax16_f16,
      B, w_stride, req_stride, S_pad, num_b16, weights_scale);
  sm70_fast_topk_f16_bmax16_kernel<2048><<<B, 256, sizeof(SmemTopkBmax16_2048), stream>>>(
      logits_f16, bmax16_f16, row_ends, out_idx, S_pad, max_seq_cap, num_b16);
  arena.restore(mark);
}

void qsa_prefill_grouped4(
    GpuArena& arena, const __half* q, const void* k_cache, const void* v_cache, bool is_e5m2,
    const int32_t* req_to_tok, int req_stride, const int32_t* req_ids,
    const int32_t* indices, const int32_t* seq_lens, __half* out,
    int M, int topk, float scale, cudaStream_t stream) {
  if (M <= 0) return;
  static bool g4_cfg[8] = {false};
  int dev = 0; cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !g4_cfg[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(qsa_union4_plan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
      cudaFuncSetAttribute(qsa_union4_plan_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(qsa_prefill_hmma_grouped4_kernel<uint8_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(qsa_prefill_hmma_grouped4_kernel<__half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      g4_cfg[dev] = true;
    }
  }
  const int total_groups = (M + 3) / 4;
  const int max_u = std::min(8192, topk * 4);
  const int chunk_groups = std::min(total_groups, 1024);
  const size_t mark = arena.mark();
  uint32_t* union_packed = arena.alloc<uint32_t>(static_cast<size_t>(chunk_groups) * max_u);
  int32_t*  union_len    = arena.alloc<int32_t>(chunk_groups);

  for (int g0 = 0; g0 < total_groups; g0 += chunk_groups) {
    const int ng = std::min(chunk_groups, total_groups - g0);
    const int q_off = g0 * 4;
    qsa_union4_plan_kernel<<<ng, 256, 65536, stream>>>(
        indices, req_to_tok, req_ids, seq_lens, req_stride, M, q_off, topk, max_u, union_packed, union_len);
    if (is_e5m2) {
      qsa_prefill_hmma_grouped4_kernel<uint8_t><<<ng, 256, 0, stream>>>(
          q, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
          union_packed, union_len, M, q_off, max_u, scale, out);
    } else {
      qsa_prefill_hmma_grouped4_kernel<__half><<<ng, 256, 0, stream>>>(
          q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
          union_packed, union_len, M, q_off, max_u, scale, out);
    }
  }
  arena.restore(mark);
}

void qsa_decode_hbm(
    GpuArena& arena, const __half* q, const void* k_cache, const void* v_cache, bool is_e5m2,
    const int32_t* req_to_tok, int req_stride, const int32_t* req_ids,
    const int32_t* indices, const int32_t* seq_lens, __half* out,
    int B, int q_stride, int topk, float scale, cudaStream_t stream) {
  if (B <= 0) return;
  static bool g4_set[8] = {false};
  int dev = 0; cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !g4_set[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(qsa_dec::qsa_decode_partial_g4_kernel<uint8_t, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(qsa_dec::qsa_decode_partial_g4_kernel<__half, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      g4_set[dev] = true;
    }
  }
  // Adaptive split count so 80 SMs stay well-occupied at small B and zero waste at B=64!
  const int max_splits = (B <= 4) ? 16 : (B <= 16 ? 8 : (B <= 64 ? 4 : 2));
  const int min_tok_per_split = 64;
  const size_t mark = arena.mark();
  __half* partial_o   = arena.alloc<__half>(static_cast<size_t>(B) * max_splits * 4 * 256);
  float*  partial_lse = arena.alloc<float>(static_cast<size_t>(B) * max_splits * 4);
  dim3 grid(1, max_splits, B);
  if (is_e5m2) {
    qsa_dec::qsa_decode_partial_g4_kernel<uint8_t, 4><<<grid, 256, 0, stream>>>(
        q, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
        req_to_tok, req_ids, indices, seq_lens, q_stride, req_stride, topk,
        max_splits, min_tok_per_split, scale, partial_o, partial_lse);
  } else {
    qsa_dec::qsa_decode_partial_g4_kernel<__half, 4><<<grid, 256, 0, stream>>>(
        q, static_cast<const __half*>(k_cache), static_cast<const __half*>(v_cache),
        req_to_tok, req_ids, indices, seq_lens, q_stride, req_stride, topk,
        max_splits, min_tok_per_split, scale, partial_o, partial_lse);
  }
  qsa_dec::qsa_decode_combine_g4_kernel<<<dim3(4, B), 128, 0, stream>>>(
      partial_o, partial_lse, seq_lens, out, B, topk, max_splits, min_tok_per_split);
  arena.restore(mark);
}

void pack_topk_f16(const int32_t* ids, const float* w, __half* packed, int M, cudaStream_t stream) {
  if (M <= 0) return;
  pack_topk_f16_kernel<<<(M * 10 + 255) / 256, 256, 0, stream>>>(ids, w, packed, M);
}

void unpack_topk_f16(const __half* packed, int32_t* ids, float* w, int M, cudaStream_t stream) {
  if (M <= 0) return;
  unpack_topk_f16_kernel<<<(M * 10 + 255) / 256, 256, 0, stream>>>(packed, ids, w, M);
}

void slice_strided_f16(const __half* src, __half* dst, int M, int src_stride, int col_off, int cols, cudaStream_t stream) {
  if (M <= 0) return;
  const int64_t n2 = static_cast<int64_t>(M) * (cols >> 1);
  slice_strided_f16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(src, dst, M, src_stride, col_off, cols);
}

void gather_rows_f16(const __half* src, const int32_t* idx, __half* dst, int num_idx, int H, cudaStream_t stream) {
  if (num_idx <= 0) return;
  dim3 grid((H / 2 + 255) / 256, num_idx);
  gather_rows_f16_kernel<<<grid, 256, 0, stream>>>(src, idx, dst, num_idx, H);
}

void extract_scale_idx_w(const __half* kw, float* w_out, int C, int stride, float scale, cudaStream_t stream) {
  if (C <= 0) return;
  extract_scale_idx_w_kernel<<<(C * 4 + 255) / 256, 256, 0, stream>>>(kw, w_out, C, stride, scale);
}

void init_wide_streams_f16(const __half* hidden, __half* streams, int M, int H, int lo_row, int m_shard, cudaStream_t stream) {
  if (m_shard <= 0) return;
  dim3 grid((H / 8 + 255) / 256, m_shard);
  init_wide_streams_kernel<<<grid, 256, 0, stream>>>(hidden, streams, M, H, lo_row, m_shard);
}

void slice_mtp_eagle_in_f16(const __half* norm_e, const __half* norm_h, __half* out_shard, int M, int H, int rank, cudaStream_t stream) {
  if (M <= 0) return;
  dim3 grid(((H >> 1) / 8 + 255) / 256, M);
  slice_mtp_eagle_in_kernel<<<grid, 256, 0, stream>>>(norm_e, norm_h, out_shard, M, H, rank);
}

void rmsnorm_half_slice_f16(const __half* x, const __half* w, __half* out_half, int M, int H, int col_off, float eps, cudaStream_t stream) {
  (void)H;
  if (M <= 0) return;
  rmsnorm_half_slice_3072_kernel<<<M, 384, 0, stream>>>(x, w, out_half, M, col_off, eps);
}

void mtp_greedy_prep_sync(
    const int32_t* d_in_ids, const int32_t* d_out_tokens, const int32_t* d_cache_locs,
    const int32_t* d_seq_req_ids, const int32_t* d_seq_lens,
    int32_t* d_accept_idx, int32_t* d_mtp_ext_ids, int32_t* d_mtp_ext_locs,
    int32_t* d_mtp_tail_idx, int32_t* d_mtp_ext_lens, int32_t* d_mtp_d0_len,
    int32_t* d_mtp_d1_len, int32_t* d_round_out, int B_pad, cudaStream_t stream) {
  if (B_pad <= 0) return;
  mtp_greedy_prep_sync_kernel<<<1, 128, 0, stream>>>(
      d_in_ids, d_out_tokens, d_cache_locs, d_seq_req_ids, d_seq_lens,
      d_accept_idx, d_mtp_ext_ids, d_mtp_ext_locs, d_mtp_tail_idx,
      d_mtp_ext_lens, d_mtp_d0_len, d_mtp_d1_len, d_round_out, B_pad);
}

void scatter_req_to_tok(int32_t* req_to_tok, const int32_t* req_ids, const int32_t* seq_lens, const int32_t* cache_locs, int M, int req_stride, cudaStream_t stream) {
  if (M <= 0) return;
  scatter_req_to_tok_kernel<<<(M + 255) / 256, 256, 0, stream>>>(req_to_tok, req_ids, seq_lens, cache_locs, M, req_stride);
}

void zero_fill_bytes(void* ptr, size_t bytes, cudaStream_t stream) {
  if (bytes > 0) CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, stream));
}

void local_topk64_packed_f16(
    const __half* local_logits, uint32_t* out_packed, const float* temps,
    int M, int rows_per_seq, int local_V, int vocab_start, cudaStream_t stream) {
  if (M <= 0) return;
  local_topk64_radix_kernel<<<static_cast<unsigned>(M), 512u, 0, stream>>>(
      local_logits, out_packed, nullptr, nullptr, temps, M, rows_per_seq, local_V, vocab_start);
}

void tp_merge_topk64_sample_gpu(
    const uint32_t* gathered_packed, const float* temps, const float* top_ps,
    const int32_t* top_ks, const uint32_t* seed_lo, const uint32_t* seed_hi,
    const uint32_t* steps, int32_t* out_tokens, int B, cudaStream_t stream) {
  if (B <= 0) return;
  tp_merge_topk64_sample_kernel<<<static_cast<unsigned>(B), 128u, 0, stream>>>(
      gathered_packed, temps, top_ps, top_ks, seed_lo, seed_hi, steps, out_tokens, B);
}

void mtp_rejection_prep_sync(
    const uint32_t* gathered_packed,
    const int32_t* d_in_ids, const int32_t* d_cache_locs,
    const int32_t* d_seq_req_ids, const int32_t* d_seq_lens,
    const float* temps, const float* top_ps, const int32_t* top_ks,
    const uint32_t* seed_lo, const uint32_t* seed_hi, const uint32_t* steps,
    int32_t* d_accept_idx, int32_t* d_mtp_ext_ids, int32_t* d_mtp_ext_locs,
    int32_t* d_mtp_tail_idx, int32_t* d_mtp_ext_lens, int32_t* d_mtp_d0_len,
    int32_t* d_mtp_d1_len, int32_t* d_round_out, int B_pad, cudaStream_t stream) {
  if (B_pad <= 0) return;
  mtp_rejection_prep_sync_kernel<<<static_cast<unsigned>(B_pad), 128u, 0, stream>>>(
      gathered_packed, d_in_ids, d_cache_locs, d_seq_req_ids, d_seq_lens,
      temps, top_ps, top_ks, seed_lo, seed_hi, steps,
      d_accept_idx, d_mtp_ext_ids, d_mtp_ext_locs, d_mtp_tail_idx,
      d_mtp_ext_lens, d_mtp_d0_len, d_mtp_d1_len, d_round_out, B_pad);
}

void vocab_top64_shard_f16(const __half* local_logits, float* out_vals, int32_t* out_ids, int M, int local_V, int vocab_start, cudaStream_t stream) {
  if (M <= 0) return;
  local_topk64_radix_kernel<<<static_cast<unsigned>(M), 512u, 0, stream>>>(
      local_logits, nullptr, out_vals, out_ids, nullptr, M, 1, local_V, vocab_start);
}

// ============================================================================
// Commercial Extensions: Coalesced DCP4 KV Pack/Unpack, Vision Scatter, Guided Mask
// Strictly STACK: 0, LOCAL: 0!
// ============================================================================
namespace {

__global__ void __launch_bounds__(64, 16)
kv_pack_dcp4_layer_kernel(
    const int32_t* __restrict__ d_local_slots, int C,
    const uint8_t* __restrict__ src_k, const uint8_t* __restrict__ src_v,
    const int8_t* __restrict__ src_i8, const float* __restrict__ src_sc,
    uint8_t* __restrict__ dst_k, uint8_t* __restrict__ dst_v,
    int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= C) return;
  const int32_t s = d_local_slots[i];
  if (s < 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 16) {
    reinterpret_cast<uint4*>(dst_k + static_cast<size_t>(i) * 256u)[tid] =
        reinterpret_cast<const uint4*>(src_k + static_cast<size_t>(s) * 256u)[tid];
  } else if (tid < 32) {
    const int u = tid - 16;
    reinterpret_cast<uint4*>(dst_v + static_cast<size_t>(i) * 256u)[u] =
        reinterpret_cast<const uint4*>(src_v + static_cast<size_t>(s) * 256u)[u];
  } else if (tid < 40) {
    const int u = tid - 32;
    reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(i) * 128u)[u] =
        reinterpret_cast<const uint4*>(src_i8 + static_cast<size_t>(s) * 128u)[u];
  } else if (tid == 40) {
    reinterpret_cast<float2*>(dst_sc)[i] = reinterpret_cast<const float2*>(src_sc)[s];
  }
}

__global__ void __launch_bounds__(64, 16)
kv_unpack_dcp4_layer_kernel(
    const int32_t* __restrict__ d_local_slots, int C,
    const uint8_t* __restrict__ src_k, const uint8_t* __restrict__ src_v,
    const int8_t* __restrict__ src_i8, const float* __restrict__ src_sc,
    uint8_t* __restrict__ dst_k, uint8_t* __restrict__ dst_v,
    int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= C) return;
  const int32_t s = d_local_slots[i];
  if (s < 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 16) {
    reinterpret_cast<uint4*>(dst_k + static_cast<size_t>(s) * 256u)[tid] =
        reinterpret_cast<const uint4*>(src_k + static_cast<size_t>(i) * 256u)[tid];
  } else if (tid < 32) {
    const int u = tid - 16;
    reinterpret_cast<uint4*>(dst_v + static_cast<size_t>(s) * 256u)[u] =
        reinterpret_cast<const uint4*>(src_v + static_cast<size_t>(i) * 256u)[u];
  } else if (tid < 40) {
    const int u = tid - 32;
    reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(s) * 128u)[u] =
        reinterpret_cast<const uint4*>(src_i8 + static_cast<size_t>(i) * 128u)[u];
  } else if (tid == 40) {
    reinterpret_cast<float2*>(dst_sc)[s] = reinterpret_cast<const float2*>(src_sc)[i];
  }
}

__global__ void __launch_bounds__(256, 4)
scatter_vision_embeds_f16_kernel(
    __half* __restrict__ hidden,
    const __half* __restrict__ vis_embeds,
    const int32_t* __restrict__ vis_indices,
    int n_vis, int H) {
  const int i = static_cast<int>(blockIdx.y);
  if (i >= n_vis) return;
  const int32_t dst_row = vis_indices[i];
  if (dst_row < 0) return;
  const int vec = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int h_u4 = H >> 3;
  if (vec >= h_u4) return;
  reinterpret_cast<uint4*>(hidden + static_cast<size_t>(dst_row) * H)[vec] =
      reinterpret_cast<const uint4*>(vis_embeds + static_cast<size_t>(i) * H)[vec];
}

__global__ void __launch_bounds__(256, 4)
apply_guided_mask_f16_kernel(
    __half* __restrict__ local_logits,
    const uint64_t* __restrict__ bitmasks,
    const uint8_t* __restrict__ row_active,
    int B, int local_V) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || !row_active[b]) return;
  const int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= local_V) return;
  const int words = (local_V + 63) >> 6;
  const uint64_t w = bitmasks[static_cast<size_t>(b) * words + (v >> 6)];
  if (((w >> (v & 63)) & 1ull) == 0ull) {
    local_logits[static_cast<size_t>(b) * local_V + v] = __float2half_rn(-65504.0f);
  }
}

}  // namespace

void kv_pack_dcp4_layer(
    const int32_t* d_local_slots, int C,
    const uint8_t* src_k, const uint8_t* src_v,
    const int8_t* src_i8, const float* src_sc,
    uint8_t* dst_packed, cudaStream_t stream) {
  if (C <= 0) return;
  uint8_t* dst_k = dst_packed;
  uint8_t* dst_v = dst_k + static_cast<size_t>(C) * 256u;
  int8_t*  dst_i8 = reinterpret_cast<int8_t*>(dst_v + static_cast<size_t>(C) * 256u);
  float*   dst_sc = reinterpret_cast<float*>(dst_i8 + static_cast<size_t>(C) * 128u);
  kv_pack_dcp4_layer_kernel<<<static_cast<unsigned>(C), 64u, 0, stream>>>(
      d_local_slots, C, src_k, src_v, src_i8, src_sc, dst_k, dst_v, dst_i8, dst_sc);
}

void kv_unpack_dcp4_layer(
    const int32_t* d_local_slots, int C,
    const uint8_t* src_packed,
    uint8_t* dst_k, uint8_t* dst_v,
    int8_t* dst_i8, float* dst_sc, cudaStream_t stream) {
  if (C <= 0) return;
  const uint8_t* src_k = src_packed;
  const uint8_t* src_v = src_k + static_cast<size_t>(C) * 256u;
  const int8_t*  src_i8 = reinterpret_cast<const int8_t*>(src_v + static_cast<size_t>(C) * 256u);
  const float*   src_sc = reinterpret_cast<const float*>(src_i8 + static_cast<size_t>(C) * 128u);
  kv_unpack_dcp4_layer_kernel<<<static_cast<unsigned>(C), 64u, 0, stream>>>(
      d_local_slots, C, src_k, src_v, src_i8, src_sc, dst_k, dst_v, dst_i8, dst_sc);
}

void scatter_vision_embeds_f16(
    __half* hidden, const __half* d_vis_embeds, const int32_t* d_vis_indices,
    int n_vis, int H, cudaStream_t stream) {
  if (n_vis <= 0 || H <= 0) return;
  const int h_u4 = H >> 3;
  dim3 grid(static_cast<unsigned>((h_u4 + 255) / 256), static_cast<unsigned>(n_vis), 1u);
  scatter_vision_embeds_f16_kernel<<<grid, 256u, 0, stream>>>(
      hidden, d_vis_embeds, d_vis_indices, n_vis, H);
}

void apply_guided_mask_f16(
    __half* local_logits, const uint64_t* d_bitmasks, const uint8_t* d_row_active,
    int B, int local_V, cudaStream_t stream) {
  if (B <= 0 || local_V <= 0) return;
  dim3 grid(static_cast<unsigned>((local_V + 255) / 256), static_cast<unsigned>(B), 1u);
  apply_guided_mask_f16_kernel<<<grid, 256u, 0, stream>>>(
      local_logits, d_bitmasks, d_row_active, B, local_V);
}

__global__ void debug_nonfinite_count_kernel(const __half* p, int64_t n, int* cnt) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (!isfinite(__half2float(p[i]))) atomicAdd(cnt, 1);
  }
}

int debug_count_nonfinite_f16(const __half* p, int64_t n, cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap);
  if (cap != cudaStreamCaptureStatusNone) return 0;
  int* d_cnt = nullptr;
  cudaMallocAsync(&d_cnt, sizeof(int), stream);
  cudaMemsetAsync(d_cnt, 0, sizeof(int), stream);
  debug_nonfinite_count_kernel<<<256, 256, 0, stream>>>(p, n, d_cnt);
  int h_cnt = 0;
  cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaFreeAsync(d_cnt, stream);
  cudaStreamSynchronize(stream);
  return h_cnt;
}

__global__ void debug_large_count_kernel(const __half* p, int64_t n, float threshold, int* cnt) {  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (fabsf(__half2float(p[i])) > threshold) atomicAdd(cnt, 1);
  }
}

int debug_count_large_f16(const __half* p, int64_t n, float threshold, cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap);
  if (cap != cudaStreamCaptureStatusNone) return 0;
  int* d_cnt = nullptr;
  cudaMallocAsync(&d_cnt, sizeof(int), stream);
  cudaMemsetAsync(d_cnt, 0, sizeof(int), stream);
  debug_large_count_kernel<<<256, 256, 0, stream>>>(p, n, threshold, d_cnt);
  int h_cnt = 0;
  cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaFreeAsync(d_cnt, stream);
  cudaStreamSynchronize(stream);
  return h_cnt;
}

__global__ void debug_find_nonfinite_kernel(const __half* p, int64_t n, int* cnt, int64_t* out8) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (!isfinite(__half2float(p[i]))) {
      const int slot = atomicAdd(cnt, 1);
      if (slot < 8) out8[slot] = i;
    }
  }
}

int debug_find_nonfinite_f16(const __half* p, int64_t n, int64_t* out8, cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap);
  if (cap != cudaStreamCaptureStatusNone) return 0;
  int* d_cnt = nullptr;
  int64_t* d_out = nullptr;
  cudaMallocAsync(&d_cnt, sizeof(int), stream);
  cudaMallocAsync(&d_out, 8 * sizeof(int64_t), stream);
  cudaMemsetAsync(d_cnt, 0, sizeof(int), stream);
  cudaMemsetAsync(d_out, 0, 8 * sizeof(int64_t), stream);
  debug_find_nonfinite_kernel<<<256, 256, 0, stream>>>(p, n, d_cnt, d_out);
  int h_cnt = 0;
  cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(out8, d_out, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream);
  cudaFreeAsync(d_cnt, stream);
  cudaFreeAsync(d_out, stream);
  cudaStreamSynchronize(stream);
  return h_cnt;
}

}  // namespace nc
