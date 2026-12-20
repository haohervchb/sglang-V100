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

  __shared__ float s_reduce[8];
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

  const float sum1 = block_reduce_sum_256(sq1, s_reduce);
  const float inv_rms1 = rsqrtf(sum1 / static_cast<float>(H) + eps1);

  float inv_rms2 = 0.0f;
  if constexpr (DO_READ2) {
    const float sum2 = block_reduce_sum_256(sq2, s_reduce);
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
  wide_res_kernel<StreamT, W, E, R2><<<M, 256, 0, stream>>>(                   \
      reinterpret_cast<StreamT*>(streams.data_ptr()),                          \
      u_ptr, eu_ptr, wl_ptr, rl_ptr,                                           \
      read_logit1.data_ptr<float>(),                                           \
      reinterpret_cast<const __half*>(norm_w1.data_ptr<at::Half>()),           \
      reinterpret_cast<__half*>(out1.data_ptr<at::Half>()),                    \
      r2_ptr, nw2_ptr, o2_ptr,                                                 \
      M, H, static_cast<float>(eps1), static_cast<float>(eps2),                \
      static_cast<float>(max_forget))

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
}
