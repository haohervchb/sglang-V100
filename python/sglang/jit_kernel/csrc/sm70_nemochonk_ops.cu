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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sm70_nemochonk {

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

  constexpr int kMaxVecIters = 6;  // 6 * 256 * 4 = 6144 >= 5632
  float reg_m1[kMaxVecIters][4];
  float reg_m2[kMaxVecIters][4];

  const int H4 = H >> 2;
  float sq1 = 0.0f;
  float sq2 = 0.0f;
  int idx = 0;
  for (int c4 = tid; c4 < H4; c4 += 256, ++idx) {
    const int c = c4 << 2;
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (DO_WRITE) {
      load4_half_to_f32(u_row + c, u);
      if constexpr (HAS_EXTRA) {
        float eu[4];
        load4_half_to_f32(eu_row + c, eu);
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] += eu[j];
      }
    }
    float x0[4], x1[4], x2[4];
    load4_stream<StreamT>(st_row + 0 * H + c, x0);
    load4_stream<StreamT>(st_row + 1 * H + c, x1);
    load4_stream<StreamT>(st_row + 2 * H + c, x2);
    if constexpr (DO_WRITE) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x0[j] = x0[j] * ret0 + u[j] * w0;
        x1[j] = x1[j] * ret1 + u[j] * w1;
        x2[j] = x2[j] * ret2 + u[j] * w2;
      }
      store4_stream_round<StreamT>(st_row + 0 * H + c, x0);
      store4_stream_round<StreamT>(st_row + 1 * H + c, x1);
      store4_stream_round<StreamT>(st_row + 2 * H + c, x2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float m1 = x0[j] * r1_0 + x1[j] * r1_1 + x2[j] * r1_2;
      reg_m1[idx][j] = m1;
      sq1 += m1 * m1;
      if constexpr (DO_READ2) {
        const float m2 = x0[j] * r2_0 + x1[j] * r2_1 + x2[j] * r2_2;
        reg_m2[idx][j] = m2;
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
  idx = 0;
  for (int c4 = tid; c4 < H4; c4 += 256, ++idx) {
    const int c = c4 << 2;
    float nw1[4], y1[4];
    load4_half_to_f32(norm_w1 + c, nw1);
#pragma unroll
    for (int j = 0; j < 4; ++j) y1[j] = reg_m1[idx][j] * inv_rms1 * nw1[j];
    store4_f32_to_half(o1_row + c, y1);
    if constexpr (DO_READ2) {
      float nw2[4], y2[4];
      load4_half_to_f32(norm_w2 + c, nw2);
#pragma unroll
      for (int j = 0; j < 4; ++j) y2[j] = reg_m2[idx][j] * inv_rms2 * nw2[j];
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
    float eps) {
  const int tok = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tok >= M) return;
  const int64_t slot = static_cast<int64_t>(out_loc[tok]);
  if (slot < 0) return;

  const int c = lane * 4;
  const uint2 kv = *reinterpret_cast<const uint2*>(k_raw + static_cast<int64_t>(tok) * 128 + c);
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
std::tuple<torch::Tensor, torch::Tensor> wide_residual_write_read_rmsnorm(
    torch::Tensor streams,
    c10::optional<torch::Tensor> update_opt,
    c10::optional<torch::Tensor> extra_update_opt,
    c10::optional<torch::Tensor> write_logit_opt,
    c10::optional<torch::Tensor> retention_logit_opt,
    double max_forget,
    torch::Tensor read_logit1,
    torch::Tensor norm_w1,
    double eps1,
    c10::optional<torch::Tensor> read_logit2_opt,
    c10::optional<torch::Tensor> norm_w2_opt,
    double eps2) {
  TORCH_CHECK(streams.is_cuda());
  const int M = static_cast<int>(streams.size(0));
  const int H = static_cast<int>(norm_w1.size(0));
  TORCH_CHECK(streams.size(1) == 3 * H && H <= 256 * 24 && (H % 4) == 0);
  const bool do_write = update_opt.has_value();
  const bool has_extra = extra_update_opt.has_value();
  const bool do_read2 = read_logit2_opt.has_value();

  c10::cuda::CUDAGuard guard(streams.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out1 = torch::empty({M, H}, norm_w1.options());
  auto out2 = do_read2 ? torch::empty({M, H}, norm_w1.options()) : torch::empty({0}, norm_w1.options());
  if (M == 0) return std::make_tuple(out1, out2);

  const __half* u_ptr = do_write ? reinterpret_cast<const __half*>(update_opt->data_ptr<at::Half>()) : nullptr;
  const __half* eu_ptr = has_extra ? reinterpret_cast<const __half*>(extra_update_opt->data_ptr<at::Half>()) : nullptr;
  const float* wl_ptr = do_write ? write_logit_opt->data_ptr<float>() : nullptr;
  const float* rl_ptr = do_write ? retention_logit_opt->data_ptr<float>() : nullptr;
  const float* r2_ptr = do_read2 ? read_logit2_opt->data_ptr<float>() : nullptr;
  const __half* nw2_ptr = do_read2 ? reinterpret_cast<const __half*>(norm_w2_opt->data_ptr<at::Half>()) : nullptr;
  __half* o2_ptr = do_read2 ? reinterpret_cast<__half*>(out2.data_ptr<at::Half>()) : nullptr;

#define DISPATCH_WR(StreamT, W, E, R2)                                         \
  do {                                                                         \
    if (H == 3072) {                                                           \
      wide_res_3072_kernel<StreamT, W, E, R2><<<M, 384, 0, stream>>>(          \
          reinterpret_cast<StreamT*>(streams.data_ptr()),                      \
          u_ptr, eu_ptr, wl_ptr, rl_ptr,                                       \
          read_logit1.data_ptr<float>(),                                       \
          reinterpret_cast<const __half*>(norm_w1.data_ptr<at::Half>()),       \
          reinterpret_cast<__half*>(out1.data_ptr<at::Half>()),                \
          r2_ptr, nw2_ptr, o2_ptr,                                             \
          M, static_cast<float>(eps1), static_cast<float>(eps2),               \
          static_cast<float>(max_forget));                                     \
    } else {                                                                   \
      wide_res_kernel<StreamT, W, E, R2><<<M, 256, 0, stream>>>(               \
          reinterpret_cast<StreamT*>(streams.data_ptr()),                      \
          u_ptr, eu_ptr, wl_ptr, rl_ptr,                                       \
          read_logit1.data_ptr<float>(),                                       \
          reinterpret_cast<const __half*>(norm_w1.data_ptr<at::Half>()),       \
          reinterpret_cast<__half*>(out1.data_ptr<at::Half>()),                \
          r2_ptr, nw2_ptr, o2_ptr,                                             \
          M, H, static_cast<float>(eps1), static_cast<float>(eps2),            \
          static_cast<float>(max_forget));                                     \
    }                                                                          \
  } while (0)

  if (streams.dtype() == torch::kHalf) {
    if (!do_write) {
      if (do_read2) DISPATCH_WR(__half, false, false, true);
      else          DISPATCH_WR(__half, false, false, false);
    } else if (!has_extra) {
      if (do_read2) DISPATCH_WR(__half, true, false, true);
      else          DISPATCH_WR(__half, true, false, false);
    } else {
      if (do_read2) DISPATCH_WR(__half, true, true, true);
      else          DISPATCH_WR(__half, true, true, false);
    }
  } else {
    TORCH_CHECK(streams.dtype() == torch::kFloat32);
    if (!do_write) {
      if (do_read2) DISPATCH_WR(float, false, false, true);
      else          DISPATCH_WR(float, false, false, false);
    } else if (!has_extra) {
      if (do_read2) DISPATCH_WR(float, true, false, true);
      else          DISPATCH_WR(float, true, false, false);
    } else {
      if (do_read2) DISPATCH_WR(float, true, true, true);
      else          DISPATCH_WR(float, true, true, false);
    }
  }
#undef DISPATCH_WR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(out1, out2);
}

torch::Tensor clamped_relu2_f16(torch::Tensor x, double clamp_scale) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf);
  x = x.contiguous();
  auto out = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  TORCH_CHECK((n & 1) == 0);
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t n2 = n >> 1;
  const int blocks = static_cast<int>((n2 + 255) / 256);
  clamped_relu2_f16_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      n2, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor rmsnorm_gated_mamba2_f16(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor w,
    double eps) {
  TORCH_CHECK(x.is_cuda() && z.is_cuda() && w.is_cuda());
  TORCH_CHECK(x.dtype() == torch::kHalf && z.dtype() == torch::kHalf && w.dtype() == torch::kHalf);
  const int M = static_cast<int>(x.size(0));
  const int D = static_cast<int>(w.size(0));
  TORCH_CHECK((D % 64) == 0);
  const int num_heads = D / 64;
  c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({M, D}, w.options());
  if (M == 0) return out;

  const int total_groups = M * num_heads;
  const int blocks = (total_groups * 32 + 255) / 256;
  rmsnorm_gated_mamba2_64_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(z.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      M, num_heads, x.stride(0), z.stride(0), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor gdp_decode_3hh(
    torch::Tensor mixed_qkv,
    torch::Tensor decay,
    torch::Tensor beta,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor ssm_states,
    torch::Tensor cache_indices,
    double scale,
    c10::optional<double> lower_bound_opt) {
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kHalf);
  const int B = static_cast<int>(mixed_qkv.size(0));
  const int H = static_cast<int>(A_log.size(0));
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  auto out = torch::empty({B, H, 64}, mixed_qkv.options());
  if (B == 0) return out;

  const bool has_lb = lower_bound_opt.has_value();
  const float lb = has_lb ? static_cast<float>(*lower_bound_opt) : 0.0f;
  dim3 grid(8 * H, B);
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_GDP_DEC(StateT, IdxT)                                           \
  gdp_3hh_recurrent_kernel<StateT, IdxT, false><<<grid, 64, 0, stream>>>(      \
      reinterpret_cast<const __half*>(mixed_qkv.data_ptr<at::Half>()),         \
      reinterpret_cast<const __half*>(decay.data_ptr<at::Half>()),             \
      reinterpret_cast<const __half*>(beta.data_ptr<at::Half>()),              \
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),                      \
      reinterpret_cast<StateT*>(ssm_states.data_ptr()), nullptr,               \
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),                     \
      cache_indices.data_ptr<IdxT>(),                                          \
      static_cast<const IdxT*>(nullptr),                                       \
      B, H, 1, mixed_qkv.stride(0), decay.stride(0), beta.stride(0),           \
      static_cast<float>(scale), has_lb, lb, false)

  if (ssm_states.dtype() == torch::kFloat32) {
    if (cache_indices.dtype() == torch::kInt64) LAUNCH_GDP_DEC(float, int64_t);
    else                                        LAUNCH_GDP_DEC(float, int32_t);
  } else {
    TORCH_CHECK(ssm_states.dtype() == torch::kHalf);
    if (cache_indices.dtype() == torch::kInt64) LAUNCH_GDP_DEC(__half, int64_t);
    else                                        LAUNCH_GDP_DEC(__half, int32_t);
  }
#undef LAUNCH_GDP_DEC
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor gdp_verify_3hh(
    torch::Tensor mixed_qkv,
    torch::Tensor decay,
    torch::Tensor beta,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor ssm_states,
    c10::optional<torch::Tensor> inter_ssm_opt,
    torch::Tensor cache_indices,
    c10::optional<torch::Tensor> inter_indices_opt,
    int64_t K_steps,
    double scale,
    c10::optional<double> lower_bound_opt,
    bool disable_state_update) {
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kHalf);
  const int total_toks = static_cast<int>(mixed_qkv.size(0));
  const int K = static_cast<int>(K_steps);
  TORCH_CHECK(K > 0 && (total_toks % K) == 0);
  const int B = total_toks / K;
  const int H = static_cast<int>(A_log.size(0));
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  auto out = torch::empty({total_toks, H, 64}, mixed_qkv.options());
  if (B == 0) return out;

  const bool has_lb = lower_bound_opt.has_value();
  const float lb = has_lb ? static_cast<float>(*lower_bound_opt) : 0.0f;
  dim3 grid(8 * H, B);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* inter_ptr = inter_ssm_opt.has_value() ? inter_ssm_opt->data_ptr() : nullptr;
  const void* iidx_ptr = inter_indices_opt.has_value() ? inter_indices_opt->data_ptr() : nullptr;

#define LAUNCH_GDP_VER(StateT, IdxT)                                           \
  gdp_3hh_recurrent_kernel<StateT, IdxT, true><<<grid, 64, 0, stream>>>(       \
      reinterpret_cast<const __half*>(mixed_qkv.data_ptr<at::Half>()),         \
      reinterpret_cast<const __half*>(decay.data_ptr<at::Half>()),             \
      reinterpret_cast<const __half*>(beta.data_ptr<at::Half>()),              \
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),                      \
      reinterpret_cast<StateT*>(ssm_states.data_ptr()),                        \
      reinterpret_cast<StateT*>(inter_ptr),                                    \
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),                     \
      cache_indices.data_ptr<IdxT>(),                                          \
      reinterpret_cast<const IdxT*>(iidx_ptr),                                 \
      B, H, K, mixed_qkv.stride(0), decay.stride(0), beta.stride(0),           \
      static_cast<float>(scale), has_lb, lb, disable_state_update)

  if (ssm_states.dtype() == torch::kFloat32) {
    if (cache_indices.dtype() == torch::kInt64) LAUNCH_GDP_VER(float, int64_t);
    else                                        LAUNCH_GDP_VER(float, int32_t);
  } else {
    TORCH_CHECK(ssm_states.dtype() == torch::kHalf);
    if (cache_indices.dtype() == torch::kInt64) LAUNCH_GDP_VER(__half, int64_t);
    else                                        LAUNCH_GDP_VER(__half, int32_t);
  }
#undef LAUNCH_GDP_VER
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void indexer_k_norm_write_f16(
    torch::Tensor k_raw,
    torch::Tensor ln_w,
    torch::Tensor ln_b,
    torch::Tensor out_loc,
    torch::Tensor k_cache,
    double eps) {
  TORCH_CHECK(k_raw.is_cuda() && k_raw.dtype() == torch::kHalf);
  k_raw = k_raw.contiguous();
  const int M = static_cast<int>(k_raw.size(0));
  if (M == 0) return;
  c10::cuda::CUDAGuard guard(k_raw.device());
  const int blocks = (M * 32 + 255) / 256;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (out_loc.dtype() == torch::kInt64) {
    indexer_k_norm_write_f16_kernel<int64_t><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k_raw.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ln_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ln_b.data_ptr<at::Half>()),
        out_loc.data_ptr<int64_t>(),
        reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>()),
        M, static_cast<float>(eps));
  } else {
    indexer_k_norm_write_f16_kernel<int32_t><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k_raw.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ln_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ln_b.data_ptr<at::Half>()),
        out_loc.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>()),
        M, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor indexer_paged_logits_4h128(
    torch::Tensor q,
    torch::Tensor w,
    torch::Tensor k_cache,
    torch::Tensor req_to_tok,
    torch::Tensor row_req,
    torch::Tensor seq_lens,
    int64_t max_len,
    double weights_scale) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kHalf);
  q = q.contiguous();
  w = w.contiguous();
  const int R = static_cast<int>(q.size(0));
  const int ML = static_cast<int>(max_len);
  c10::cuda::CUDAGuard guard(q.device());
  auto logits = torch::empty({R, ML}, q.options().dtype(torch::kFloat32));
  if (R == 0 || ML == 0) return logits;
  dim3 grid((ML + 7) / 8, R);
  indexer_paged_logits_4h128_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
      req_to_tok.data_ptr<int32_t>(),
      row_req.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      logits.data_ptr<float>(),
      R, ML, req_to_tok.stride(0), static_cast<float>(weights_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return logits;
}

torch::Tensor indexer_short_topk(torch::Tensor seq_lens, int64_t topk) {
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.dtype() == torch::kInt32);
  const int R = static_cast<int>(seq_lens.size(0));
  const int K = static_cast<int>(topk);
  c10::cuda::CUDAGuard guard(seq_lens.device());
  auto out = torch::empty({R, K}, seq_lens.options());
  if (R == 0) return out;
  dim3 grid((K + 255) / 256, R);
  indexer_short_topk_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      seq_lens.data_ptr<int32_t>(), out.data_ptr<int32_t>(), R, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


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

void indexer_paged_logits_4h128_graph(
    torch::Tensor q,
    torch::Tensor w,
    torch::Tensor k_cache,
    torch::Tensor req_to_tok,
    torch::Tensor row_req_idx,
    torch::Tensor seq_lens,
    torch::Tensor logits_buf,
    int64_t topk,
    double weights_scale) {
  const int rows = static_cast<int>(q.size(0));
  if (rows == 0) return;
  const int max_ctx = static_cast<int>(req_to_tok.size(1));
  const int out_stride = static_cast<int>(logits_buf.size(1));
  c10::cuda::CUDAGuard guard(q.device());
  dim3 grid(256, rows);
  indexer_paged_logits_4h128_graph_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
      req_to_tok.data_ptr<int32_t>(),
      row_req_idx.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      logits_buf.data_ptr<float>(),
      rows, max_ctx, out_stride, static_cast<int>(topk), static_cast<float>(weights_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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

torch::Tensor small_n_linear_f16(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.dtype() == torch::kHalf && w.dtype() == torch::kHalf);
  x = x.contiguous();
  w = w.contiguous();
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  TORCH_CHECK(w.size(1) == K && (K % 8) == 0);
  c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return y;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (M <= 4) {
    small_n_linear_f16_kernel<4><<<dim3(N, 1), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, N, K);
  } else {
    small_n_linear_f16_kernel<8><<<dim3(N, (M + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace sm70_nemochonk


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

torch::Tensor indexer_relu_weighted_sum_4h(torch::Tensor dots, torch::Tensor w) {
  TORCH_CHECK(dots.is_cuda() && w.is_cuda());
  TORCH_CHECK(dots.dtype() == torch::kHalf && w.dtype() == torch::kFloat32);
  TORCH_CHECK(dots.dim() == 3 && dots.size(0) == 4 && w.dim() == 2 && w.size(1) == 4);
  dots = dots.contiguous();
  w = w.contiguous();
  const int C = static_cast<int>(dots.size(1));
  const int S = static_cast<int>(dots.size(2));
  TORCH_CHECK(w.size(0) == C);
  c10::cuda::CUDAGuard guard(dots.device());
  auto out = torch::empty({C, S}, w.options());
  if (C == 0 || S == 0) return out;
  dim3 grid((S + 255) / 256, C);
  indexer_relu_weighted_sum_4h_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(dots.data_ptr<at::Half>()),
      w.data_ptr<float>(),
      out.data_ptr<float>(),
      C, S);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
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
    float col_x[16];
    col_x[c_loc] = 1.0f;
    sm_A[c][c] = 1.0f;
    for (int r_loc = c_loc + 1; r_loc < 16; ++r_loc) {
      const int r = base + r_loc;
      float s = -sm_A[r][c];
      for (int j = c_loc + 1; j < r_loc; ++j) s = fmaf(-sm_A[r][base + j], col_x[j], s);
      col_x[r_loc] = s;
    }
    for (int r_loc = c_loc + 1; r_loc < 16; ++r_loc) sm_A[base + r_loc][c] = col_x[r_loc];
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
    const IdxT* __restrict__ state_indices,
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

torch::Tensor sm70_chunk_kkt_solve_k128(
    torch::Tensor k, torch::Tensor g, torch::Tensor beta,
    torch::Tensor cu_seqlens, torch::Tensor chunk_indices) {
  TORCH_CHECK(k.is_cuda() && k.dtype() == torch::kHalf && k.size(3) == 128);
  k = k.contiguous();
  g = g.contiguous();
  beta = beta.contiguous();
  cu_seqlens = cu_seqlens.to(torch::kInt64).contiguous();
  chunk_indices = chunk_indices.to(torch::kInt64).contiguous();
  c10::cuda::CUDAGuard guard(k.device());
  const int T_tot = static_cast<int>(k.size(1));
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(g.size(2));
  const int NT_tot = static_cast<int>(chunk_indices.size(0));
  auto A = torch::empty({1, T_tot, H, 64}, k.options());
  if (NT_tot == 0 || T_tot == 0) return A;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  static bool carve[16] = {false};
  int dev = k.get_device();
  if (dev >= 0 && dev < 16 && !carve[dev]) {
    cudaFuncSetAttribute(sm70_chunk_kkt_solve_k128_kernel<int64_t>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carve[dev] = true;
  }
  sm70_chunk_kkt_solve_k128_kernel<int64_t><<<dim3(NT_tot, H), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      g.data_ptr<float>(), beta.data_ptr<float>(),
      reinterpret_cast<__half*>(A.data_ptr<at::Half>()),
      cu_seqlens.data_ptr<int64_t>(), chunk_indices.data_ptr<int64_t>(), H, Hg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return A;
}

std::tuple<torch::Tensor, torch::Tensor> sm70_chunk_delta_h_k128_v64(
    torch::Tensor k, torch::Tensor w, torch::Tensor u, torch::Tensor g,
    torch::Tensor init_state, torch::Tensor state_indices,
    torch::Tensor cu_seqlens, torch::Tensor chunk_offsets, int NT_tot) {
  TORCH_CHECK(k.is_cuda() && k.dtype() == torch::kHalf && k.size(3) == 128 && u.size(3) == 64);
  k = k.contiguous();
  w = w.contiguous();
  u = u.contiguous();
  g = g.contiguous();
  state_indices = state_indices.to(torch::kInt64).contiguous();
  cu_seqlens = cu_seqlens.to(torch::kInt64).contiguous();
  chunk_offsets = chunk_offsets.to(torch::kInt64).contiguous();
  c10::cuda::CUDAGuard guard(k.device());
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(w.size(2));
  const int N_seqs = static_cast<int>(cu_seqlens.size(0)) - 1;
  auto h_out = torch::empty({1, NT_tot, H, 64, 128}, k.options());
  auto v_new = torch::empty_like(u);
  if (N_seqs <= 0 || NT_tot == 0) return std::make_tuple(h_out, v_new);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (init_state.dtype() == torch::kFloat32) {
    sm70_chunk_delta_h_k128_v64_kernel<float, int64_t><<<dim3(8, H * N_seqs), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(u.data_ptr<at::Half>()),
        g.data_ptr<float>(),
        reinterpret_cast<__half*>(h_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_new.data_ptr<at::Half>()),
        init_state.data_ptr<float>(), state_indices.data_ptr<int64_t>(),
        cu_seqlens.data_ptr<int64_t>(), chunk_offsets.data_ptr<int64_t>(), H, Hg);
  } else {
    TORCH_CHECK(init_state.dtype() == torch::kHalf);
    sm70_chunk_delta_h_k128_v64_kernel<__half, int64_t><<<dim3(8, H * N_seqs), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(u.data_ptr<at::Half>()),
        g.data_ptr<float>(),
        reinterpret_cast<__half*>(h_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_new.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(init_state.data_ptr<at::Half>()),
        state_indices.data_ptr<int64_t>(),
        cu_seqlens.data_ptr<int64_t>(), chunk_offsets.data_ptr<int64_t>(), H, Hg);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(h_out, v_new);
}

torch::Tensor sm70_chunk_fwd_o_hh3_k128_v64(
    torch::Tensor q_tok, torch::Tensor k_exp, torch::Tensor v_exp,
    torch::Tensor h, torch::Tensor g_exp,
    torch::Tensor cu_seqlens_exp, torch::Tensor chunk_indices, double scale) {
  TORCH_CHECK(q_tok.is_cuda() && q_tok.dtype() == torch::kHalf && q_tok.size(2) == 128);
  q_tok = q_tok.contiguous();
  k_exp = k_exp.contiguous();
  v_exp = v_exp.contiguous();
  h = h.contiguous();
  g_exp = g_exp.contiguous();
  cu_seqlens_exp = cu_seqlens_exp.to(torch::kInt64).contiguous();
  chunk_indices = chunk_indices.to(torch::kInt64).contiguous();
  c10::cuda::CUDAGuard guard(q_tok.device());
  const int T_tok = static_cast<int>(q_tok.size(0));
  const int Hg = static_cast<int>(q_tok.size(1));
  const int H = static_cast<int>(v_exp.size(2));
  const int NT_tot = static_cast<int>(chunk_indices.size(0));
  auto o_tok = torch::empty({T_tok, H, 64}, q_tok.options());
  if (T_tok == 0 || NT_tot == 0) return o_tok;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  static bool carve[16] = {false};
  int dev = q_tok.get_device();
  if (dev >= 0 && dev < 16 && !carve[dev]) {
    cudaFuncSetAttribute(sm70_chunk_fwd_o_hh3_k128_v64_kernel<int64_t>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carve[dev] = true;
  }
  sm70_chunk_fwd_o_hh3_k128_v64_kernel<int64_t><<<dim3(NT_tot, H), 192, 0, stream>>>(
      reinterpret_cast<const __half*>(q_tok.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_exp.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v_exp.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(h.data_ptr<at::Half>()),
      g_exp.data_ptr<float>(),
      reinterpret_cast<__half*>(o_tok.data_ptr<at::Half>()),
      cu_seqlens_exp.data_ptr<int64_t>(), chunk_indices.data_ptr<int64_t>(),
      H, Hg, static_cast<float>(scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o_tok;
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

torch::Tensor indexer_logits_4h128_hmma(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor w,
    c10::optional<torch::Tensor> row_ends_opt) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && w.is_cuda());
  TORCH_CHECK(q.dtype() == torch::kHalf && k.dtype() == torch::kHalf && w.dtype() == torch::kFloat32);
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128 && k.dim() == 2 && k.size(1) == 128 && w.dim() == 2 && w.size(0) == q.size(0) && w.size(1) == 4);
  q = q.contiguous();
  k = k.contiguous();
  w = w.contiguous();
  c10::cuda::CUDAGuard guard(q.device());
  const int C = static_cast<int>(q.size(0));
  const int S = static_cast<int>(k.size(0));
  auto out = torch::empty({C, S}, w.options());
  if (C == 0 || S == 0) return out;
  const int32_t* re_ptr = nullptr;
  torch::Tensor re_contig;
  if (row_ends_opt.has_value()) {
    re_contig = row_ends_opt->to(torch::kInt32).contiguous();
    re_ptr = re_contig.data_ptr<int32_t>();
  }
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  static bool carve[16] = {false};
  int dev = q.get_device();
  if (dev >= 0 && dev < 16 && !carve[dev]) {
    cudaFuncSetAttribute(sm70_indexer_logits_4h128_hmma_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carve[dev] = true;
  }
  sm70_indexer_logits_4h128_hmma_kernel<<<dim3((C + 63) / 64, (S + 127) / 128), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      w.data_ptr<float>(),
      re_ptr,
      out.data_ptr<float>(),
      C, S);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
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
    int T, int H, int has_lb, float lb) {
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
    const float bv = __half2float(__ldg(b_ptr + static_cast<int64_t>(t) * (H * 3) + h * 3 + lane));
    eb_out[et * H + h] = 1.0f / (1.0f + __expf(-bv));
    if (lane == 0) {
      const float av = __half2float(__ldg(a_ptr + static_cast<int64_t>(t) * H + h));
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

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
sm70_gdp_prep_3hh_k128_v64(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor cu_exp,
    torch::Tensor chunk_indices,
    int64_t H,
    bool has_lb,
    double lb) {
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  mixed_qkv = mixed_qkv.contiguous();
  a = a.contiguous();
  b = b.contiguous();
  const int T = static_cast<int>(mixed_qkv.size(0));
  const int NT = static_cast<int>(chunk_indices.size(0));
  auto opts_h = mixed_qkv.options();
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(mixed_qkv.device());
  auto q_norm = torch::empty({T, H, 128}, opts_h);
  auto ek_norm = torch::empty({1, 3 * T, H, 128}, opts_h);
  auto ev = torch::empty({1, 3 * T, H, 64}, opts_h);
  auto eg_cs = torch::empty({1, 3 * T, H}, opts_f);
  auto eb = torch::empty({1, 3 * T, H}, opts_f);
  if (T == 0) return {q_norm, ek_norm, ev, eg_cs, eb};
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  sm70_gdp_prep_qkv_3hh_kernel<<<(T * static_cast<int>(H) + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(mixed_qkv.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
      A_log.data_ptr<float>(),
      dt_bias.data_ptr<float>(),
      reinterpret_cast<__half*>(q_norm.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(ek_norm.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(ev.data_ptr<at::Half>()),
      eg_cs.data_ptr<float>(),
      eb.data_ptr<float>(),
      T, static_cast<int>(H), has_lb ? 1 : 0, static_cast<float>(lb));
  if (NT > 0) {
    if (cu_exp.scalar_type() == torch::kInt64) {
      sm70_chunk_cumsum64_inplace_kernel<int64_t><<<dim3(NT, static_cast<int>(H)), 64, 0, stream>>>(
          eg_cs.data_ptr<float>(), cu_exp.data_ptr<int64_t>(),
          chunk_indices.to(torch::kInt64).data_ptr<int64_t>(), static_cast<int>(H));
    } else {
      sm70_chunk_cumsum64_inplace_kernel<int32_t><<<dim3(NT, static_cast<int>(H)), 64, 0, stream>>>(
          eg_cs.data_ptr<float>(), cu_exp.data_ptr<int32_t>(),
          chunk_indices.to(torch::kInt32).data_ptr<int32_t>(), static_cast<int>(H));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_norm, ek_norm, ev, eg_cs, eb};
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

std::tuple<torch::Tensor, torch::Tensor> sm70_recompute_w_u_k128_v64(
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor beta,
    torch::Tensor g_cs,
    torch::Tensor A,
    torch::Tensor cu_seqlens,
    torch::Tensor chunk_indices) {
  c10::cuda::CUDAGuard guard(k.device());
  const int T_exp = static_cast<int>(k.size(1));
  const int H = static_cast<int>(k.size(2));
  const int NT = static_cast<int>(chunk_indices.size(0));
  auto w_out = torch::empty_like(k);
  auto u_out = torch::empty_like(v);
  if (NT == 0) return {w_out, u_out};
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (cu_seqlens.scalar_type() == torch::kInt64) {
    auto ci64 = chunk_indices.to(torch::kInt64).contiguous();
    sm70_recompute_w_u_k128_v64_kernel<int64_t><<<dim3(NT, H), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        beta.data_ptr<float>(),
        g_cs.data_ptr<float>(),
        reinterpret_cast<const __half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(w_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(u_out.data_ptr<at::Half>()),
        cu_seqlens.data_ptr<int64_t>(),
        ci64.data_ptr<int64_t>(),
        H);
  } else {
    auto ci32 = chunk_indices.to(torch::kInt32).contiguous();
    sm70_recompute_w_u_k128_v64_kernel<int32_t><<<dim3(NT, H), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        beta.data_ptr<float>(),
        g_cs.data_ptr<float>(),
        reinterpret_cast<const __half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(w_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(u_out.data_ptr<at::Half>()),
        cu_seqlens.data_ptr<int32_t>(),
        ci32.data_ptr<int32_t>(),
        H);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {w_out, u_out};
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
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t k8[8];
    uint32_t keep_mask = 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int c_a = c0 + w * 2;
      const int c_b = c_a + 1;
      const uint32_t ka = (bi_ok && c_a < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(words[w] & 0xFFFFu)) : 0u;
      const uint32_t kb = (bi_ok && c_b < r_end) ? bmax16_half_to_key16(static_cast<uint16_t>(words[w] >> 16)) : 0u;
      k8[w * 2] = ka;
      k8[w * 2 + 1] = kb;
      if (bi_ok && c_a < r_end && ka >= t_lb) keep_mask |= (1u << (w * 2));
      if (bi_ok && c_b < r_end && kb >= t_lb) keep_mask |= (1u << (w * 2 + 1));
    }
    if (__any_sync(0xffffffffu, keep_mask != 0u)) {
      const int my_n = __popc(keep_mask);
      if (my_n > 0) {
        int pos = atomicAdd(&s_cand_cnt, my_n);
        while (keep_mask != 0u) {
          const int j = __ffs(keep_mask) - 1;
          keep_mask &= (keep_mask - 1u);
          const uint32_t k16 = k8[j];
          atomicAdd(&sm.hist[k16 >> 8], 1);
          if (pos < SmemTopkBmax16_2048::kMaxCands) {
            sm.cand_idx[pos] = c0 + j;
            sm.cand_key[pos] = static_cast<uint16_t>(k16);
          }
          ++pos;
        }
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

torch::Tensor indexer_topk2048_4h128_hmma_bmax16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor w,
    torch::Tensor row_ends) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && w.is_cuda() && row_ends.is_cuda());
  TORCH_CHECK(q.dtype() == torch::kHalf && k.dtype() == torch::kHalf && w.dtype() == torch::kFloat32);
  q = q.contiguous();
  k = k.contiguous();
  w = w.contiguous();
  auto re = row_ends.to(torch::kInt32).contiguous();
  c10::cuda::CUDAGuard guard(q.device());
  const int C = static_cast<int>(q.size(0));
  const int S = static_cast<int>(k.size(0));
  auto out = torch::empty({C, 2048}, re.options());
  if (C == 0 || S == 0) return out;

  const int S_pad = (S + 31) & ~31;
  const int num_b16 = S_pad >> 4;
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  static bool cfg[16] = {false};
  int dev = q.get_device();
  if (dev >= 0 && dev < 16 && !cfg[dev]) {
    cudaFuncSetAttribute(sm70_indexer_logits_4h128_f16_bmax16_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(SmemTopkBmax16_2048)));
    cudaFuncSetAttribute(sm70_fast_topk_f16_bmax16_kernel<2048>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cfg[dev] = true;
  }

  // Bound scratch to ~512 MB FP16 (256M halves -> 2x more rows per chunk than FP32!)
  const int raw_chunk = static_cast<int>((256LL * 1024LL * 1024LL) / std::max(S_pad, 1));
  const int chunk_rows = std::min(C, std::max(64, (raw_chunk / 64) * 64));
  auto logits_f16 = torch::empty({chunk_rows, S_pad}, q.options());
  auto bmax16_f16 = torch::empty({chunk_rows, num_b16}, q.options());

  for (int r0 = 0; r0 < C; r0 += chunk_rows) {
    const int cr = std::min(chunk_rows, C - r0);
    sm70_indexer_logits_4h128_f16_bmax16_kernel<<<dim3((cr + 63) / 64, (S + 127) / 128), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()) + static_cast<int64_t>(r0) * 512,
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        w.data_ptr<float>() + static_cast<int64_t>(r0) * 4,
        re.data_ptr<int32_t>() + r0,
        reinterpret_cast<__half*>(logits_f16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(bmax16_f16.data_ptr<at::Half>()),
        cr, S, S_pad, num_b16);
    sm70_fast_topk_f16_bmax16_kernel<2048><<<cr, 256, sizeof(SmemTopkBmax16_2048), stream>>>(
        reinterpret_cast<const __half*>(logits_f16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(bmax16_f16.data_ptr<at::Half>()),
        re.data_ptr<int32_t>() + r0,
        out.data_ptr<int32_t>() + static_cast<int64_t>(r0) * 2048,
        S_pad, S, num_b16);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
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

void sm70_qsa_prefill_grouped4(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor indices,
    torch::Tensor seq_lens,
    double softmax_scale,
    torch::Tensor output) {
  c10::cuda::CUDAGuard guard(q.device());
  const int M = static_cast<int>(q.size(0));
  const int topk = static_cast<int>(indices.size(1));
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 256 && q.scalar_type() == torch::kHalf);
  TORCH_CHECK(topk <= 2048);
  if (M == 0) return;

  const bool is_e5m2 = (k_cache.scalar_type() == torch::kUInt8);
  const bool direct_slots = (req_to_token.numel() == 0);
  const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int32_t>();
  const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int32_t>();
  const int r_stride = direct_slots ? 0 : static_cast<int>(req_to_token.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  static bool g4_cfg[16] = {false};
  int dev = q.get_device();
  if (dev >= 0 && dev < 16 && !g4_cfg[dev]) {
    cudaFuncSetAttribute(qsa_union4_plan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(qsa_union4_plan_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qsa_prefill_hmma_grouped4_kernel<uint8_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qsa_prefill_hmma_grouped4_kernel<__half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    g4_cfg[dev] = true;
  }

  const int total_groups = (M + 3) / 4;
  const int max_u = std::min(8192, topk * 4);
  const int chunk_groups = std::min(total_groups, 1024);
  auto union_packed = torch::empty({chunk_groups, max_u}, torch::dtype(torch::kInt32).device(q.device()));
  auto union_len = torch::empty({chunk_groups}, torch::dtype(torch::kInt32).device(q.device()));

  for (int g0 = 0; g0 < total_groups; g0 += chunk_groups) {
    const int ng = std::min(chunk_groups, total_groups - g0);
    const int q_off = g0 * 4;
    qsa_union4_plan_kernel<<<ng, 256, 65536, stream>>>(
        indices.data_ptr<int32_t>(), rtt_ptr, ri_ptr, seq_lens.data_ptr<int32_t>(),
        r_stride, M, q_off, topk, max_u,
        reinterpret_cast<uint32_t*>(union_packed.data_ptr<int32_t>()),
        union_len.data_ptr<int32_t>());
    if (is_e5m2) {
      qsa_prefill_hmma_grouped4_kernel<uint8_t><<<ng, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          reinterpret_cast<const uint32_t*>(union_packed.data_ptr<int32_t>()),
          union_len.data_ptr<int32_t>(),
          M, q_off, max_u, static_cast<float>(softmax_scale),
          reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
    } else {
      qsa_prefill_hmma_grouped4_kernel<__half><<<ng, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(union_packed.data_ptr<int32_t>()),
          union_len.data_ptr<int32_t>(),
          M, q_off, max_u, static_cast<float>(softmax_scale),
          reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wide_residual_write_read_rmsnorm", &sm70_nemochonk::wide_residual_write_read_rmsnorm);
  m.def("clamped_relu2_f16", &sm70_nemochonk::clamped_relu2_f16);
  m.def("rmsnorm_gated_mamba2_f16", &sm70_nemochonk::rmsnorm_gated_mamba2_f16);
  m.def("gdp_decode_3hh", &sm70_nemochonk::gdp_decode_3hh);
  m.def("gdp_verify_3hh", &sm70_nemochonk::gdp_verify_3hh);
  m.def("indexer_k_norm_write_f16", &sm70_nemochonk::indexer_k_norm_write_f16);
  m.def("indexer_paged_logits_4h128", &sm70_nemochonk::indexer_paged_logits_4h128);
  m.def("indexer_short_topk", &sm70_nemochonk::indexer_short_topk);
  m.def("indexer_paged_logits_4h128_graph", &sm70_nemochonk::indexer_paged_logits_4h128_graph);
  m.def("small_n_linear_f16", &sm70_nemochonk::small_n_linear_f16);
  m.def("indexer_relu_weighted_sum_4h", &indexer_relu_weighted_sum_4h);
  m.def("sm70_chunk_kkt_solve_k128", &sm70_chunk_kkt_solve_k128);
  m.def("sm70_chunk_delta_h_k128_v64", &sm70_chunk_delta_h_k128_v64);
  m.def("sm70_chunk_fwd_o_hh3_k128_v64", &sm70_chunk_fwd_o_hh3_k128_v64);
  m.def("indexer_logits_4h128_hmma", &indexer_logits_4h128_hmma);
  m.def("sm70_gdp_prep_3hh_k128_v64", &sm70_gdp_prep_3hh_k128_v64);
  m.def("sm70_recompute_w_u_k128_v64", &sm70_recompute_w_u_k128_v64);
  m.def("indexer_topk2048_4h128_hmma_bmax16", &indexer_topk2048_4h128_hmma_bmax16);
  m.def("sm70_qsa_prefill_grouped4", &sm70_qsa_prefill_grouped4);
}
