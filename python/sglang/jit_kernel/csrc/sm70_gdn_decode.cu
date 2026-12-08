#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace sglang {
namespace sm70_gdn {

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ void st_global_cs_u2(void* ptr, uint2 val) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :: "l"(ptr), "r"(val.x), "r"(val.y) : "memory");
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

__device__ __forceinline__ void load_k128_vec4(const __half* ptr, int lane, float2& v01, float2& v23) {
  uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  v01 = __half22float2(h2[0]);
  v23 = __half22float2(h2[1]);
}

// ---------------------------------------------------------------------------
// 1. Native SM70 Packed GDN Decode (T = 1 per request, K = 128, V = 128)
//    1 warp (32 threads) per CTA owns BV rows of V x all 128 cols of K.
//    Zero __syncthreads(), zero SMEM, zero redundant Q/K L2 norm across warps,
//    coalesced uint2 loads/stores along K=128 and coalesced v/o across lanes.
// ---------------------------------------------------------------------------
template <int BV, typename ALogT, typename DtBiasT, typename IdxT>
__global__ void sm70_gdn_packed_decode_kernel(
    const __half* __restrict__ mixed_qkv,
    const __half* __restrict__ a_ptr,
    const __half* __restrict__ b_ptr,
    const ALogT* __restrict__ A_log_ptr,
    const DtBiasT* __restrict__ dt_bias_ptr,
    __half* __restrict__ ssm_states,
    __half* __restrict__ out_ptr,
    const IdxT* __restrict__ cache_indices,
    float scale,
    int64_t stride_qkv,
    int64_t stride_a,
    int64_t stride_b,
    int64_t stride_ssm_slot,
    int H,
    int HV,
    bool use_qk_l2norm) {
  const int lane = threadIdx.x;  // 0..31 -> 4 K elements
  const int i_vblk = blockIdx.x; // 0..(128/BV - 1)
  const int i_nhv = blockIdx.y;  // 0..(B * HV - 1)
  const int i_b = i_nhv / HV;
  const int i_hv = i_nhv - i_b * HV;
  const int i_h = i_hv / (HV / H);

  const int64_t slot = static_cast<int64_t>(cache_indices[i_b]);
  const int v0 = i_vblk * BV;
  __half* o_base = out_ptr + (int64_t)i_nhv * 128;

  if (slot < 0) {
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(0.0f);
    }
    return;
  }

  const __half* qkv_row = mixed_qkv + (int64_t)i_b * stride_qkv;
  const __half* q_ptr = qkv_row + (int64_t)i_h * 128;
  const __half* k_ptr = qkv_row + (int64_t)(H + i_h) * 128;
  const __half* v_ptr = qkv_row + (int64_t)(2 * H + i_hv) * 128;

  float2 q01, q23, k01, k23;
  load_k128_vec4(q_ptr, lane, q01, q23);
  load_k128_vec4(k_ptr, lane, k01, k23);

  if (use_qk_l2norm) {
    float q_sq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
    float k_sq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
    float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
    float k_inv = rsqrtf(k_sq + 1e-6f);
    q01.x *= q_inv; q01.y *= q_inv; q23.x *= q_inv; q23.y *= q_inv;
    k01.x *= k_inv; k01.y *= k_inv; k23.x *= k_inv; k23.y *= k_inv;
  } else {
    q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;
  }

  const float a_val = __half2float(__ldg(a_ptr + (int64_t)i_b * stride_a + i_hv));
  const float b_val = __half2float(__ldg(b_ptr + (int64_t)i_b * stride_b + i_hv));
  const float A_val = to_f32(__ldg(A_log_ptr + i_hv));
  const float dt_val = to_f32(__ldg(dt_bias_ptr + i_hv));
  const float x = a_val + dt_val;
  const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
  const float decay = expf(-expf(A_val) * sp);
  const float beta = 1.0f / (1.0f + expf(-b_val));

  float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
  float o_lane = 0.0f;

  __half* h_head = ssm_states + slot * stride_ssm_slot + (int64_t)i_hv * (128 * 128);

#pragma unroll
  for (int u = 0; u < BV; ++u) {
    __half* h_row = h_head + (int64_t)(v0 + u) * 128;
    uint2 h_raw = __ldg(reinterpret_cast<const uint2*>(h_row) + lane);
    const __half2* hh = reinterpret_cast<const __half2*>(&h_raw);
    float2 h01 = __half22float2(hh[0]);
    float2 h23 = __half22float2(hh[1]);

    h01.x *= decay; h01.y *= decay;
    h23.x *= decay; h23.y *= decay;

    float kv = warp_reduce_sum(h01.x * k01.x + h01.y * k01.y + h23.x * k23.x + h23.y * k23.y);
    float v_val = __shfl_sync(0xffffffff, v_lane, u);
    float dv = (v_val - kv) * beta;

    h01.x = fmaf(k01.x, dv, h01.x);
    h01.y = fmaf(k01.y, dv, h01.y);
    h23.x = fmaf(k23.x, dv, h23.x);
    h23.y = fmaf(k23.y, dv, h23.y);

    uint2 h_out;
    __half2* ho = reinterpret_cast<__half2*>(&h_out);
    ho[0] = __floats2half2_rn(h01.x, h01.y);
    ho[1] = __floats2half2_rn(h23.x, h23.y);
    reinterpret_cast<uint2*>(h_row)[lane] = h_out;

    float ov = warp_reduce_sum(h01.x * q01.x + h01.y * q01.y + h23.x * q23.x + h23.y * q23.y);
    if (lane == u) {
      o_lane = ov;
    }
  }

  if (lane < BV) {
    o_base[v0 + lane] = __float2half_rn(o_lane);
  }
}

// ---------------------------------------------------------------------------
// 2. Native SM70 MTP Target-Verify GDN Kernel (K = 128, V = 128, linear chain)
//    1 warp (32 threads) per CTA owns BV rows of V x all 128 cols of K in
//    registers across all T_step tokens, writing intermediate states with
//    st.global.cs (cache-streaming) to avoid L2 thrashing!
// ---------------------------------------------------------------------------
template <int BV, typename ALogT, typename DtBiasT, typename IdxT, typename SeqT>
__global__ void sm70_gdn_verify_kernel(
    const __half* __restrict__ q_base,
    const __half* __restrict__ k_base,
    const __half* __restrict__ v_base,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const ALogT* __restrict__ A_log_ptr,
    const DtBiasT* __restrict__ dt_bias_ptr,
    __half* __restrict__ h0_source,
    const IdxT* __restrict__ h0_indices,
    const SeqT* __restrict__ cu_seqlens,
    __half* __restrict__ inter_buf,
    const IdxT* __restrict__ inter_indices,
    __half* __restrict__ out_base,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_h0_slot,
    int64_t stride_inter_slot,
    int64_t stride_inter_step,
    int H,
    int HV,
    int fixed_T,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool cache_intermediate,
    bool quantize_each_step,
    bool replay_ssm) {
  const int lane = threadIdx.x;  // 0..31
  const int i_vblk = blockIdx.x; // 0..(128/BV - 1)
  const int i_nhv = blockIdx.y;  // 0..(N * HV - 1)
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int i_h = i_hv / (HV / H);
  const int v0 = i_vblk * BV;

  int bos, T_step;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int>(cu_seqlens[i_n]);
    int eos = static_cast<int>(cu_seqlens[i_n + 1]);
    T_step = eos - bos;
  } else {
    bos = i_n * fixed_T;
    T_step = fixed_T;
  }
  if (T_step <= 0) return;

  const int64_t h0_idx = static_cast<int64_t>(h0_indices[i_n]);
  float2 h01[BV], h23[BV];

  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + (int64_t)i_hv * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + (int64_t)(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }

  const float neg_exp_A = -expf(to_f32(__ldg(A_log_ptr + i_hv)));
  const float dt_val = to_f32(__ldg(dt_bias_ptr + i_hv));
  const int64_t inter_idx = (cache_intermediate && inter_indices != nullptr)
                                ? static_cast<int64_t>(inter_indices[i_n])
                                : -1;
  __half* inter_slot_base = (inter_idx >= 0)
                                ? (inter_buf + inter_idx * stride_inter_slot + (int64_t)i_hv * (128 * 128))
                                : nullptr;

  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const __half* q_ptr = q_base + tok * stride_q_t + (int64_t)i_h * 128;
    const __half* k_ptr = k_base + tok * stride_k_t + (int64_t)i_h * 128;
    const __half* v_ptr = v_base + tok * stride_v_t + (int64_t)i_hv * 128;

    float2 q01, q23, k01, k23;
    load_k128_vec4(q_ptr, lane, q01, q23);
    load_k128_vec4(k_ptr, lane, k01, k23);

    if (use_qk_l2norm) {
      float q_sq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
      float k_sq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
      float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
      float k_inv = rsqrtf(k_sq + 1e-6f);
      q01.x *= q_inv; q01.y *= q_inv; q23.x *= q_inv; q23.y *= q_inv;
      k01.x *= k_inv; k01.y *= k_inv; k23.x *= k_inv; k23.y *= k_inv;
    } else {
      q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;
    }

    const float a_val = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
    const float b_val = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
    const float x = a_val + dt_val;
    const float bx = softplus_beta * x;
    const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
    const float decay = expf(neg_exp_A * sp);
    const float beta = 1.0f / (1.0f + expf(-b_val));

    float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;

    __half* o_base = out_base + (tok * HV + i_hv) * 128;
    __half* c_head = (inter_slot_base != nullptr)
                         ? (inter_slot_base + (int64_t)t * stride_inter_step)
                         : nullptr;

#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;

      float kv = warp_reduce_sum(h01[u].x * k01.x + h01[u].y * k01.y +
                                 h23[u].x * k23.x + h23[u].y * k23.y);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;

      h01[u].x = fmaf(k01.x, dv, h01[u].x);
      h01[u].y = fmaf(k01.y, dv, h01[u].y);
      h23[u].x = fmaf(k23.x, dv, h23[u].x);
      h23[u].y = fmaf(k23.y, dv, h23[u].y);

      float ov = warp_reduce_sum(h01[u].x * q01.x + h01[u].y * q01.y +
                                 h23[u].x * q23.x + h23[u].y * q23.y);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }

      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if (!replay_ssm) {
          uint2 h_out;
          __half2* ho = reinterpret_cast<__half2*>(&h_out);
          ho[0] = p01;
          ho[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + (int64_t)(v0 + u) * 128) + lane, h_out);
        }
        if (quantize_each_step) {
          h01[u] = __half22float2(p01);
          h23[u] = __half22float2(p23);
        }
      }
    }

    if (replay_ssm && c_head != nullptr) {
      float* rec = reinterpret_cast<float*>(c_head);
      if (lane < BV) {
        rec[128 + v0 + lane] = dv_lane;
      }
      if (i_vblk == 0) {
        reinterpret_cast<float4*>(rec)[lane] = make_float4(k01.x, k01.y, k23.x, k23.y);
        if (lane == 0) rec[256] = decay;
      }
    }

    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }

  if (!disable_state_update && h0_idx >= 0) {
    __half* h_head = h0_source + h0_idx * stride_h0_slot + (int64_t)i_hv * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 h_out;
      __half2* ho = reinterpret_cast<__half2*>(&h_out);
      ho[0] = __floats2half2_rn(h01[u].x, h01[u].y);
      ho[1] = __floats2half2_rn(h23[u].x, h23[u].y);
      reinterpret_cast<uint2*>(h_head + (int64_t)(v0 + u) * 128)[lane] = h_out;
    }
  }
}


// ---------------------------------------------------------------------------
// 2b. Multi-Warp SM70 MTP Target-Verify GDN Kernel (NWARPS=4, 128 threads/CTA)
//     All 4 warps prepare up to 4 tokens (q/k l2norm, softplus, expf, sigmoid)
//     in parallel into 4.1 KB SMEM, eliminating 4x redundant q/k/a/b loads &
//     transcendental ops AND breaking Volta 32-CTA/SM limit (64 warps/SM)!
// ---------------------------------------------------------------------------
template <int BV, int NWARPS, typename ALogT, typename DtBiasT, typename IdxT, typename SeqT>
__global__ void __launch_bounds__(NWARPS * 32, 8)
sm70_gdn_verify_mw_kernel(
    const __half* __restrict__ q_base,
    const __half* __restrict__ k_base,
    const __half* __restrict__ v_base,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const ALogT* __restrict__ A_log_ptr,
    const DtBiasT* __restrict__ dt_bias_ptr,
    __half* __restrict__ h0_source,
    const IdxT* __restrict__ h0_indices,
    const SeqT* __restrict__ cu_seqlens,
    __half* __restrict__ inter_buf,
    const IdxT* __restrict__ inter_indices,
    __half* __restrict__ out_base,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_h0_slot,
    int64_t stride_inter_slot,
    int64_t stride_inter_step,
    int H,
    int HV,
    int fixed_T,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool cache_intermediate,
    bool quantize_each_step,
    bool replay_ssm) {
  const int warp = threadIdx.x >> 5;  // 0..NWARPS-1
  const int lane = threadIdx.x & 31;  // 0..31
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int i_h = i_hv / (HV / H);
  const int v0 = (blockIdx.x * NWARPS + warp) * BV;

  int bos, T_step;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int>(cu_seqlens[i_n]);
    int eos = static_cast<int>(cu_seqlens[i_n + 1]);
    T_step = eos - bos;
  } else {
    bos = i_n * fixed_T;
    T_step = fixed_T;
  }
  if (T_step <= 0) return;

  __shared__ float4 s_q[NWARPS][32];
  __shared__ float4 s_k[NWARPS][32];
  __shared__ float s_decay[NWARPS];
  __shared__ float s_beta[NWARPS];

  const int64_t h0_idx = static_cast<int64_t>(h0_indices[i_n]);
  float2 h01[BV], h23[BV];

  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + (int64_t)i_hv * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + (int64_t)(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }

  const float neg_exp_A = -expf(to_f32(__ldg(A_log_ptr + i_hv)));
  const float dt_val = to_f32(__ldg(dt_bias_ptr + i_hv));
  const int64_t inter_idx = (cache_intermediate && inter_indices != nullptr)
                                ? static_cast<int64_t>(inter_indices[i_n])
                                : -1;
  __half* inter_slot_base = (inter_idx >= 0)
                                ? (inter_buf + inter_idx * stride_inter_slot + (int64_t)i_hv * (128 * 128))
                                : nullptr;

  for (int t_blk = 0; t_blk < T_step; t_blk += NWARPS) {
    const int chunk = (T_step - t_blk < NWARPS) ? (T_step - t_blk) : NWARPS;
    if (warp < chunk) {
      const int64_t tok_p = static_cast<int64_t>(bos + t_blk + warp);
      const __half* q_ptr = q_base + tok_p * stride_q_t + (int64_t)i_h * 128;
      const __half* k_ptr = k_base + tok_p * stride_k_t + (int64_t)i_h * 128;
      float2 q01, q23, k01, k23;
      load_k128_vec4(q_ptr, lane, q01, q23);
      load_k128_vec4(k_ptr, lane, k01, k23);
      if (use_qk_l2norm) {
        float q_sq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        float k_sq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
        float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
        float k_inv = rsqrtf(k_sq + 1e-6f);
        q01.x *= q_inv; q01.y *= q_inv; q23.x *= q_inv; q23.y *= q_inv;
        k01.x *= k_inv; k01.y *= k_inv; k23.x *= k_inv; k23.y *= k_inv;
      } else {
        q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;
      }
      s_q[warp][lane] = make_float4(q01.x, q01.y, q23.x, q23.y);
      s_k[warp][lane] = make_float4(k01.x, k01.y, k23.x, k23.y);
      if (lane == 0) {
        const float a_val = __half2float(__ldg(a_base + tok_p * stride_a_t + i_hv));
        const float b_val = __half2float(__ldg(b_base + tok_p * stride_b_t + i_hv));
        const float x = a_val + dt_val;
        const float bx = softplus_beta * x;
        const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
        s_decay[warp] = expf(neg_exp_A * sp);
        s_beta[warp] = 1.0f / (1.0f + expf(-b_val));
      }
    }
    __syncthreads();

    for (int dt = 0; dt < chunk; ++dt) {
      const int t = t_blk + dt;
      const int64_t tok = static_cast<int64_t>(bos + t);
      const __half* v_ptr = v_base + tok * stride_v_t + (int64_t)i_hv * 128;

      const float4 qv = s_q[dt][lane];
      const float4 kv4 = s_k[dt][lane];
      const float decay = s_decay[dt];
      const float beta = s_beta[dt];

      float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
      float o_lane = 0.0f;
      float dv_lane = 0.0f;

      __half* o_base = out_base + (tok * HV + i_hv) * 128;
      __half* c_head = (inter_slot_base != nullptr)
                           ? (inter_slot_base + (int64_t)t * stride_inter_step)
                           : nullptr;

#pragma unroll
      for (int u = 0; u < BV; ++u) {
        h01[u].x *= decay; h01[u].y *= decay;
        h23[u].x *= decay; h23[u].y *= decay;

        float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                   h23[u].x * kv4.z + h23[u].y * kv4.w);
        float v_val = __shfl_sync(0xffffffff, v_lane, u);
        float dv = (v_val - kv) * beta;

        h01[u].x = fmaf(kv4.x, dv, h01[u].x);
        h01[u].y = fmaf(kv4.y, dv, h01[u].y);
        h23[u].x = fmaf(kv4.z, dv, h23[u].x);
        h23[u].y = fmaf(kv4.w, dv, h23[u].y);

        float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                   h23[u].x * qv.z + h23[u].y * qv.w);
        if (lane == u) {
          o_lane = ov;
          dv_lane = dv;
        }

        if (c_head != nullptr) {
          __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
          __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
          if (!replay_ssm) {
            uint2 h_out;
            __half2* ho = reinterpret_cast<__half2*>(&h_out);
            ho[0] = p01;
            ho[1] = p23;
            st_global_cs_u2(reinterpret_cast<uint2*>(c_head + (int64_t)(v0 + u) * 128) + lane, h_out);
          }
          if (quantize_each_step) {
            h01[u] = __half22float2(p01);
            h23[u] = __half22float2(p23);
          }
        }
      }

      if (replay_ssm && c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (blockIdx.x == 0 && warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }

      if (lane < BV) {
        o_base[v0 + lane] = __float2half_rn(o_lane);
      }
    }
    if (t_blk + NWARPS < T_step) __syncthreads();
  }

  if (!disable_state_update && h0_idx >= 0) {
    __half* h_head = h0_source + h0_idx * stride_h0_slot + (int64_t)i_hv * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 h_out;
      __half2* ho = reinterpret_cast<__half2*>(&h_out);
      ho[0] = __floats2half2_rn(h01[u].x, h01[u].y);
      ho[1] = __floats2half2_rn(h23[u].x, h23[u].y);
      reinterpret_cast<uint2*>(h_head + (int64_t)(v0 + u) * 128)[lane] = h_out;
    }
  }
}

template <int BV, typename ALogT, typename DtBiasT, typename IdxT>
void launch_packed_decode_bv(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_states, torch::Tensor out, torch::Tensor cache_indices,
    double scale, int H, int HV, bool use_qk_l2norm) {
  const int B = static_cast<int>(mixed_qkv.size(0));
  if (B <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(128 / BV, B * HV);
  sm70_gdn_packed_decode_kernel<BV, ALogT, DtBiasT, IdxT><<<grid, 32, 0, stream>>>(
      reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),
      reinterpret_cast<const __half*>(a.data_ptr()),
      reinterpret_cast<const __half*>(b.data_ptr()),
      reinterpret_cast<const ALogT*>(A_log.data_ptr()),
      reinterpret_cast<const DtBiasT*>(dt_bias.data_ptr()),
      reinterpret_cast<__half*>(ssm_states.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      cache_indices.data_ptr<IdxT>(),
      static_cast<float>(scale),
      mixed_qkv.stride(0), a.stride(0), b.stride(0), ssm_states.stride(0),
      H, HV, use_qk_l2norm);
}

void packed_decode(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_states, torch::Tensor out, torch::Tensor cache_indices,
    double scale, int H, int HV, bool use_qk_l2norm) {
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const int B = static_cast<int>(mixed_qkv.size(0));
  const bool a_f32 = (A_log.scalar_type() == torch::kFloat32);
  const bool d_f32 = (dt_bias.scalar_type() == torch::kFloat32);
  const bool i_i64 = (cache_indices.scalar_type() == torch::kInt64);
  auto go = [&](auto at, auto dt) {
    using AT = decltype(at);
    using DT = decltype(dt);
    if (B <= 2) {
      if (i_i64) launch_packed_decode_bv<4, AT, DT, int64_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
      else       launch_packed_decode_bv<4, AT, DT, int32_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
    } else if (B <= 8) {
      if (i_i64) launch_packed_decode_bv<8, AT, DT, int64_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
      else       launch_packed_decode_bv<8, AT, DT, int32_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
    } else {
      if (i_i64) launch_packed_decode_bv<16, AT, DT, int64_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
      else       launch_packed_decode_bv<16, AT, DT, int32_t>(mixed_qkv, a, b, A_log, dt_bias, ssm_states, out, cache_indices, scale, H, HV, use_qk_l2norm);
    }
  };
  if (a_f32 && !d_f32) go(float{}, __half{});
  else if (a_f32 && d_f32) go(float{}, float{});
  else if (!a_f32 && !d_f32) go(__half{}, __half{});
  else go(__half{}, float{});
}

template <int BV, typename ALogT, typename DtBiasT, typename IdxT, typename SeqT>
void launch_verify_bv(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor h0_source, torch::Tensor h0_indices,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> inter_buf_opt,
    c10::optional<torch::Tensor> inter_indices_opt,
    torch::Tensor out,
    double scale, double softplus_beta, double softplus_threshold,
    int N, int fixed_T, int H, int HV,
    bool use_qk_l2norm, bool disable_state_update, bool quantize_each_step,
    bool replay_ssm) {
  if (N <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const SeqT* cu_ptr = cu_seqlens_opt.has_value() ? cu_seqlens_opt->data_ptr<SeqT>() : nullptr;
  __half* inter_ptr = inter_buf_opt.has_value()
                          ? reinterpret_cast<__half*>(inter_buf_opt->data_ptr())
                          : nullptr;
  const IdxT* inter_idx_ptr = inter_indices_opt.has_value()
                                  ? inter_indices_opt->data_ptr<IdxT>()
                                  : nullptr;
  int64_t stride_inter_slot = inter_buf_opt.has_value() ? inter_buf_opt->stride(0) : 0;
  int64_t stride_inter_step = inter_buf_opt.has_value() ? inter_buf_opt->stride(1) : 0;
  int64_t stride_a = a.stride(a.dim() - 2);
  int64_t stride_b = b.stride(b.dim() - 2);
  static const bool use_mw = []() {
    const char* e = std::getenv("SGLANG_SM70_GDN_VERIFY_MW");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  if (use_mw && (128 % (BV * 4) == 0)) {
    dim3 grid(128 / (BV * 4), N * HV);
    sm70_gdn_verify_mw_kernel<BV, 4, ALogT, DtBiasT, IdxT, SeqT><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(v.data_ptr()),
        reinterpret_cast<const __half*>(a.data_ptr()),
        reinterpret_cast<const __half*>(b.data_ptr()),
        reinterpret_cast<const ALogT*>(A_log.data_ptr()),
        reinterpret_cast<const DtBiasT*>(dt_bias.data_ptr()),
        reinterpret_cast<__half*>(h0_source.data_ptr()),
        h0_indices.data_ptr<IdxT>(),
        cu_ptr,
        inter_ptr,
        inter_idx_ptr,
        reinterpret_cast<__half*>(out.data_ptr()),
        static_cast<float>(scale),
        static_cast<float>(softplus_beta),
        static_cast<float>(softplus_threshold),
        q.stride(1), k.stride(1), v.stride(1),
        stride_a, stride_b,
        h0_source.stride(0), stride_inter_slot, stride_inter_step,
        H, HV, fixed_T,
        use_qk_l2norm, disable_state_update, inter_ptr != nullptr, quantize_each_step,
        replay_ssm);
    return;
  }
  dim3 grid(128 / BV, N * HV);
  sm70_gdn_verify_kernel<BV, ALogT, DtBiasT, IdxT, SeqT><<<grid, 32, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      reinterpret_cast<const __half*>(a.data_ptr()),
      reinterpret_cast<const __half*>(b.data_ptr()),
      reinterpret_cast<const ALogT*>(A_log.data_ptr()),
      reinterpret_cast<const DtBiasT*>(dt_bias.data_ptr()),
      reinterpret_cast<__half*>(h0_source.data_ptr()),
      h0_indices.data_ptr<IdxT>(),
      cu_ptr,
      inter_ptr,
      inter_idx_ptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      static_cast<float>(scale),
      static_cast<float>(softplus_beta),
      static_cast<float>(softplus_threshold),
      q.stride(1), k.stride(1), v.stride(1),
      stride_a, stride_b,
      h0_source.stride(0), stride_inter_slot, stride_inter_step,
      H, HV, fixed_T,
      use_qk_l2norm, disable_state_update, inter_ptr != nullptr, quantize_each_step,
      replay_ssm);
}

void verify(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor h0_source, torch::Tensor h0_indices,
    c10::optional<torch::Tensor> cu_seqlens_opt,
    c10::optional<torch::Tensor> inter_buf_opt,
    c10::optional<torch::Tensor> inter_indices_opt,
    torch::Tensor out,
    double scale, double softplus_beta, double softplus_threshold,
    int N, int fixed_T, int H, int HV,
    bool use_qk_l2norm, bool disable_state_update, bool quantize_each_step,
    bool replay_ssm) {
  c10::cuda::CUDAGuard guard(q.device());
  const bool a_f32 = (A_log.scalar_type() == torch::kFloat32);
  const bool d_f32 = (dt_bias.scalar_type() == torch::kFloat32);
  const bool i_i64 = (h0_indices.scalar_type() == torch::kInt64);
  const bool s_i64 = cu_seqlens_opt.has_value() && (cu_seqlens_opt->scalar_type() == torch::kInt64);

  auto go_bv = [&](auto bv_tag, auto at, auto dt) {
    constexpr int BV = decltype(bv_tag)::value;
    using AT = decltype(at);
    using DT = decltype(dt);
    if (!i_i64 && !s_i64) {
      launch_verify_bv<BV, AT, DT, int32_t, int32_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step, replay_ssm);
    } else if (i_i64 && !s_i64) {
      launch_verify_bv<BV, AT, DT, int64_t, int32_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step, replay_ssm);
    } else if (!i_i64 && s_i64) {
      launch_verify_bv<BV, AT, DT, int32_t, int64_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step, replay_ssm);
    } else {
      launch_verify_bv<BV, AT, DT, int64_t, int64_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step, replay_ssm);
    }
  };
  auto go = [&](auto at, auto dt) {
    if (N <= 2) go_bv(std::integral_constant<int, 2>{}, at, dt);
    else go_bv(std::integral_constant<int, 4>{}, at, dt);
  };
  if (a_f32 && !d_f32) go(float{}, __half{});
  else if (a_f32 && d_f32) go(float{}, float{});
  else if (!a_f32 && !d_f32) go(__half{}, __half{});
  else go(__half{}, float{});
}



// ===========================================================================
// Wave 3a: 1-CTA-per-head Fused SM70 GDN Target-Verify + RMSNormGated (G=1)
//   - Zero atomics, zero __threadfence(), zero intermediate core_attn_out HBM!
//   - For N*HV <= 80 (e.g. BS=8 -> 64 CTAs): BV=4, NWARPS=32 (1024T, 1 CTA/SM, 1 wave!)
//   - For N*HV > 80  (e.g. BS=12..16 -> 96..128 CTAs): BV=16, NWARPS=8 (256T, 2 CTAs/SM, 1 wave!)
// ===========================================================================
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int64_t load_idx_any(const void* ptr, int64_t i, bool is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ float load_scalar_any(const void* ptr, int i, bool is_f32) {
  return is_f32 ? reinterpret_cast<const float*>(ptr)[i]
                : __half2float(reinterpret_cast<const __half*>(ptr)[i]);
}

template <int BV, int NWARPS, int MIN_BLKS, bool QUANTIZE, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
sm70_gdn_verify_norm_g1_kernel(
    const __half* __restrict__ mixed_qkv,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const __half* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    __half* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    const __half* __restrict__ z_base,
    const void* __restrict__ norm_w_ptr,
    __half* __restrict__ y_out,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    float norm_eps,
    int64_t stride_qkv,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_h0_slot,
    int64_t stride_is_slot,
    int64_t stride_is_step,
    int64_t stride_z_t,
    int H,
    int HV,
    int T_step,
    bool a_f32,
    bool d_f32,
    bool nw_f32,
    bool idx_i64,
    bool use_sigmoid) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i_nhv = blockIdx.x;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int i_h = i_hv / (HV / H);
  const int v0 = warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];
  __shared__ __half s_o[4][128];

  if (warp < T_step) {
    const int64_t tok = static_cast<int64_t>(bos + warp);
    uint2 qr = __ldg(reinterpret_cast<const uint2*>(mixed_qkv + tok * stride_qkv + static_cast<int64_t>(i_h) * 128) + lane);
    uint2 kr = __ldg(reinterpret_cast<const uint2*>(mixed_qkv + tok * stride_qkv + static_cast<int64_t>(H + i_h) * 128) + lane);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;
  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  __half* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const __half* v_ptr = mixed_qkv + tok * stride_qkv + static_cast<int64_t>(2 * H + i_hv) * 128;
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    __half* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;

      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;

      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);

      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }

      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        if constexpr (QUANTIZE) {
          h01[u] = __half22float2(p01);
          h23[u] = __half22float2(p23);
        }
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      s_o[t][v0 + lane] = __float2half_rn(o_lane);
    }
  }

  __syncthreads();
  if (warp < T_step) {
    const int t = warp;
    const int64_t tok = static_cast<int64_t>(bos + t);
    uint2 xr = *reinterpret_cast<const uint2*>(&s_o[t][lane * 4]);
    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]);
    float ss = warp_reduce_sum(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);

    uint2 zr = __ldg(reinterpret_cast<const uint2*>(z_base + tok * stride_z_t + static_cast<int64_t>(i_hv) * 128) + lane);
    const __half2* zh = reinterpret_cast<const __half2*>(&zr);
    float2 z0 = __half22float2(zh[0]), z1 = __half22float2(zh[1]);

    float2 w0, w1;
    if (nw_f32) {
      float4 wr = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_w_ptr) + lane * 4));
      w0 = make_float2(wr.x, wr.y);
      w1 = make_float2(wr.z, wr.w);
    } else {
      uint2 wr = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(norm_w_ptr) + lane * 4));
      const __half2* wh = reinterpret_cast<const __half2*>(&wr);
      w0 = __half22float2(wh[0]);
      w1 = __half22float2(wh[1]);
    }

    auto gate_fn = [&](float v) -> float {
      float sig = 1.0f / (1.0f + __expf(-v));
      return use_sigmoid ? sig : (v * sig);
    };
    uint2 yr;
    reinterpret_cast<__half2*>(&yr)[0] = __floats2half2_rn(
        (x0.x * rstd * w0.x) * gate_fn(z0.x),
        (x0.y * rstd * w0.y) * gate_fn(z0.y));
    reinterpret_cast<__half2*>(&yr)[1] = __floats2half2_rn(
        (x1.x * rstd * w1.x) * gate_fn(z1.x),
        (x1.y * rstd * w1.y) * gate_fn(z1.y));
    *reinterpret_cast<uint2*>(y_out + (tok * HV + i_hv) * 128 + lane * 4) = yr;
  }
}


__device__ __forceinline__ void st_global_cs_u4(uint4* ptr, uint4 val) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

__device__ __forceinline__ void gdn_conv1d_128ch_direct(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ conv_states,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_bias,
    __half* __restrict__ inter_conv_window,
    __half s_out[4][128],
    int64_t bos,
    int64_t h0_idx,
    int64_t inter_idx,
    int64_t stride_qkv,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_win,
    int64_t stride_icw_slot,
    int64_t stride_icw_step,
    int64_t stride_icw_dim,
    int64_t stride_icw_win,
    int chan_base,
    int T_step,
    int ch_local,
    bool do_write,
    bool use_silu) {
  const int c = chan_base + ch_local;
  uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
  const __half2* wh = reinterpret_cast<const __half2*>(&wr);
  float2 wf01 = __half22float2(wh[0]);
  float2 wf23 = __half22float2(wh[1]);
  const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
  const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  __half s0_h, s1_h, s2_h;
  if (h0_idx >= 0) {
    const __half* cs = conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * stride_cs_dim;
    s0_h = __ldg(cs);
    s1_h = __ldg(cs + stride_cs_win);
    s2_h = __ldg(cs + 2 * stride_cs_win);
  } else {
    s0_h = __float2half_rn(0.0f);
    s1_h = __float2half_rn(0.0f);
    s2_h = __float2half_rn(0.0f);
  }

  for (int t = 0; t < T_step; ++t) {
    const __half xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
    float acc = b_val
        + __half2float(s0_h) * w0
        + __half2float(s1_h) * w1
        + __half2float(s2_h) * w2
        + __half2float(xh) * w3;
    s0_h = s1_h;
    s1_h = s2_h;
    s2_h = xh;
    if (do_write && h0_idx >= 0 && inter_idx >= 0) {
      __half* dst = inter_conv_window
          + inter_idx * stride_icw_slot
          + static_cast<int64_t>(t) * stride_icw_step
          + static_cast<int64_t>(c) * stride_icw_dim;
      dst[0] = s0_h;
      dst[stride_icw_win] = s1_h;
      dst[2 * stride_icw_win] = s2_h;
    }
    if (use_silu) {
      acc = acc / (1.0f + __expf(-acc));
    }
    s_out[t][ch_local] = __float2half_rn(acc);
  }
}

// High-occupancy (8.2 KB SMEM, 64 regs, 0 stack, 2 CTAs/SM = 32 warps/SM) fused
// conv1d + GDN verify + RMSNormGated for N*HV > 80 (BS=11..16+).
template <int BV, int NWARPS, int MIN_BLKS, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
sm70_gdn_verify_conv_norm_g1_direct_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ conv_states,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_bias,
    __half* __restrict__ inter_conv_window,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const __half* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    __half* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    const __half* __restrict__ z_base,
    const void* __restrict__ norm_w_ptr,
    __half* __restrict__ y_out,
    float scale, float softplus_beta, float softplus_threshold, float norm_eps,
    int64_t stride_qkv,
    int64_t stride_cs_slot, int64_t stride_cs_dim, int64_t stride_cs_win,
    int64_t stride_icw_slot, int64_t stride_icw_step, int64_t stride_icw_dim, int64_t stride_icw_win,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int64_t stride_z_t,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool nw_f32, bool idx_i64, bool use_sigmoid) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.x;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (i_hv == i_h * G);
  const int v0 = warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ __half s_v[4][128];
  __shared__ __half s_qk_tmp[2][4][128];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];
  __shared__ __half s_o[4][128];

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  for (int c_idx = tid; c_idx < 384; c_idx += NWARPS * 32) {
    const int grp = c_idx >> 7;
    const int ch_l = c_idx & 127;
    const int chan_base = (grp == 0) ? (i_h * 128) : ((grp == 1) ? ((H + i_h) * 128) : ((2 * H + i_hv) * 128));
    const bool do_w = (grp == 2) ? true : write_qk;
    __half (*dst_sm)[128] = (grp == 2) ? s_v : s_qk_tmp[grp];
    gdn_conv1d_128ch_direct(
        raw_qkv, conv_states, conv_w, conv_bias, inter_conv_window,
        dst_sm, bos, h0_idx, inter_idx, stride_qkv,
        stride_cs_slot, stride_cs_dim, stride_cs_win,
        stride_icw_slot, stride_icw_step, stride_icw_dim, stride_icw_win,
        chan_base, T_step, ch_l, do_w, use_silu);
  }
  __syncthreads();

  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&s_qk_tmp[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&s_qk_tmp[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }

  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  __half* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][v0 + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    __half* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      s_o[t][v0 + lane] = __float2half_rn(o_lane);
    }
  }

  __syncthreads();
  if (warp < T_step) {
    const int t = warp;
    const int64_t tok = static_cast<int64_t>(bos + t);
    uint2 xr = *reinterpret_cast<const uint2*>(&s_o[t][lane * 4]);
    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]);
    float ss = warp_reduce_sum(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);

    uint2 zr = __ldg(reinterpret_cast<const uint2*>(z_base + tok * stride_z_t + static_cast<int64_t>(i_hv) * 128) + lane);
    const __half2* zh = reinterpret_cast<const __half2*>(&zr);
    float2 z0 = __half22float2(zh[0]), z1 = __half22float2(zh[1]);

    float2 w0, w1;
    if (nw_f32) {
      float4 wr = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_w_ptr) + lane * 4));
      w0 = make_float2(wr.x, wr.y);
      w1 = make_float2(wr.z, wr.w);
    } else {
      uint2 wr = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(norm_w_ptr) + lane * 4));
      const __half2* wh = reinterpret_cast<const __half2*>(&wr);
      w0 = __half22float2(wh[0]);
      w1 = __half22float2(wh[1]);
    }
    auto gate_fn = [&](float v) -> float {
      float sig = 1.0f / (1.0f + __expf(-v));
      return use_sigmoid ? sig : (v * sig);
    };
    uint2 yr;
    reinterpret_cast<__half2*>(&yr)[0] = __floats2half2_rn(
        (x0.x * rstd * w0.x) * gate_fn(z0.x),
        (x0.y * rstd * w0.y) * gate_fn(z0.y));
    reinterpret_cast<__half2*>(&yr)[1] = __floats2half2_rn(
        (x1.x * rstd * w1.x) * gate_fn(z1.x),
        (x1.y * rstd * w1.y) * gate_fn(z1.y));
    *reinterpret_cast<uint2*>(y_out + (tok * HV + i_hv) * 128 + lane * 4) = yr;
  }
}

// Coalesced-uint4 + overlapped-h0 (64 regs, 0 stack, 1 CTA/SM = 32 warps/SM) fused
// conv1d + GDN verify + RMSNormGated for N*HV <= 80 (BS=5..10).
template <bool REPLAY_SSM>
__global__ void __launch_bounds__(1024, 1)
sm70_gdn_verify_conv_norm_g1_u4_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ conv_states,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_bias,
    __half* __restrict__ inter_conv_window,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const __half* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    __half* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    const __half* __restrict__ z_base,
    const void* __restrict__ norm_w_ptr,
    __half* __restrict__ y_out,
    float scale, float softplus_beta, float softplus_threshold, float norm_eps,
    int64_t stride_qkv, int64_t stride_cs_slot,
    int64_t stride_icw_slot, int64_t stride_icw_step,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int64_t stride_z_t,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool nw_f32, bool idx_i64, bool use_sigmoid) {
  constexpr int BV = 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.x;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (i_hv == i_h * G);
  const int v0 = warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ __half s_v[4][128];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];
  __shared__ __half s_o[4][128];
  struct ConvSmemU4 {
    __half cs[3][384];
    __half raw[3][4][128];
    __half qk_out[2][4][128];
    __half icw[3][4][384];
  };
  __shared__ ConvSmemU4 sm;

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  const int chan_bases[3] = {i_h * 128, (H + i_h) * 128, (2 * H + i_hv) * 128};
  if (tid < 144) {
    const int grp = tid / 48;
    const int u4_i = tid - grp * 48;
    if (h0_idx >= 0) {
      const __half* cs_slot = conv_states + h0_idx * stride_cs_slot;
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) =
          __ldg(reinterpret_cast<const uint4*>(cs_slot + static_cast<int64_t>(chan_bases[grp]) * 3) + u4_i);
    } else {
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  const int total_raw_u4 = 3 * T_step * 16;
  if (tid < total_raw_u4) {
    const int u4_i = tid & 15;
    const int gt = tid >> 4;
    const int grp = gt / T_step;
    const int t = gt - grp * T_step;
    *reinterpret_cast<uint4*>(&sm.raw[grp][t][u4_i * 8]) =
        __ldg(reinterpret_cast<const uint4*>(raw_qkv + (bos + t) * stride_qkv + chan_bases[grp]) + u4_i);
  }

  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  if (tid < 384) {
    const int grp = tid >> 7;
    const int ch_l = tid & 127;
    const int c = chan_bases[grp] + ch_l;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

    __half s0_h = sm.cs[grp][ch_l * 3 + 0];
    __half s1_h = sm.cs[grp][ch_l * 3 + 1];
    __half s2_h = sm.cs[grp][ch_l * 3 + 2];
    __half (*dst_sm)[128] = (grp == 2) ? s_v : sm.qk_out[grp];

    for (int t = 0; t < T_step; ++t) {
      const __half xh = sm.raw[grp][t][ch_l];
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      sm.icw[grp][t][ch_l * 3 + 0] = s0_h;
      sm.icw[grp][t][ch_l * 3 + 1] = s1_h;
      sm.icw[grp][t][ch_l * 3 + 2] = s2_h;
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      dst_sm[t][ch_l] = __float2half_rn(acc);
    }
  }
  __syncthreads();

  if (h0_idx >= 0 && inter_idx >= 0) {
    __half* icw_slot = inter_conv_window + inter_idx * stride_icw_slot;
    const int n_grp = write_qk ? 3 : 1;
    const int g_off = write_qk ? 0 : 2;
    const int total_u4 = n_grp * T_step * 48;
    if (tid < total_u4) {
      const int gt = tid / 48;
      const int u4_i = tid - gt * 48;
      const int grp = g_off + (gt / T_step);
      const int t = gt % T_step;
      st_global_cs_u4(
          reinterpret_cast<uint4*>(icw_slot + static_cast<int64_t>(t) * stride_icw_step
                                   + static_cast<int64_t>(chan_bases[grp]) * 3) + u4_i,
          *reinterpret_cast<const uint4*>(&sm.icw[grp][t][u4_i * 8]));
    }
  }
  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&sm.qk_out[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&sm.qk_out[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }
  __syncthreads();

  __half* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][v0 + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    __half* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      s_o[t][v0 + lane] = __float2half_rn(o_lane);
    }
  }

  __syncthreads();
  if (warp < T_step) {
    const int t = warp;
    const int64_t tok = static_cast<int64_t>(bos + t);
    uint2 xr = *reinterpret_cast<const uint2*>(&s_o[t][lane * 4]);
    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]);
    float ss = warp_reduce_sum(x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);

    uint2 zr = __ldg(reinterpret_cast<const uint2*>(z_base + tok * stride_z_t + static_cast<int64_t>(i_hv) * 128) + lane);
    const __half2* zh = reinterpret_cast<const __half2*>(&zr);
    float2 z0 = __half22float2(zh[0]), z1 = __half22float2(zh[1]);

    float2 w0, w1;
    if (nw_f32) {
      float4 wr = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_w_ptr) + lane * 4));
      w0 = make_float2(wr.x, wr.y);
      w1 = make_float2(wr.z, wr.w);
    } else {
      uint2 wr = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(norm_w_ptr) + lane * 4));
      const __half2* wh = reinterpret_cast<const __half2*>(&wr);
      w0 = __half22float2(wh[0]);
      w1 = __half22float2(wh[1]);
    }
    auto gate_fn = [&](float v) -> float {
      float sig = 1.0f / (1.0f + __expf(-v));
      return use_sigmoid ? sig : (v * sig);
    };
    uint2 yr;
    reinterpret_cast<__half2*>(&yr)[0] = __floats2half2_rn(
        (x0.x * rstd * w0.x) * gate_fn(z0.x),
        (x0.y * rstd * w0.y) * gate_fn(z0.y));
    reinterpret_cast<__half2*>(&yr)[1] = __floats2half2_rn(
        (x1.x * rstd * w1.x) * gate_fn(z1.x),
        (x1.y * rstd * w1.y) * gate_fn(z1.y));
    *reinterpret_cast<uint2*>(y_out + (tok * HV + i_hv) * 128 + lane * 4) = yr;
  }
}

void verify_conv_norm_g1(
    torch::Tensor raw_qkv,
    torch::Tensor conv_states,
    torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor inter_conv_window,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor h0_source,
    torch::Tensor h0_indices,
    torch::Tensor inter_ssm,
    torch::Tensor inter_indices,
    torch::Tensor z,
    torch::Tensor norm_w,
    torch::Tensor y_out,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    double norm_eps,
    int N,
    int T_step,
    int H,
    int HV,
    bool use_silu,
    bool use_sigmoid,
    bool replay_ssm) {
  if (N <= 0 || T_step <= 0) return;
  TORCH_CHECK(T_step <= 4, "verify_conv_norm_g1 requires 1 <= T_step <= 4");
  c10::cuda::CUDAGuard guard(raw_qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const __half* cb = conv_bias.has_value()
                         ? reinterpret_cast<const __half*>(conv_bias->data_ptr())
                         : nullptr;
  const bool a_f32 = (A_log.scalar_type() == torch::kFloat32);
  const bool d_f32 = (dt_bias.scalar_type() == torch::kFloat32);
  const bool nw_f32 = (norm_w.scalar_type() == torch::kFloat32);
  const bool idx_i64 = (h0_indices.scalar_type() == torch::kInt64);
  TORCH_CHECK(inter_indices.scalar_type() == h0_indices.scalar_type(),
              "h0_indices and inter_indices must share dtype");

  const int total_heads = N * HV;
  const bool u4_aligned =
      (conv_states.stride(2) == 1) && (conv_states.stride(1) == 3) &&
      (inter_conv_window.stride(3) == 1) && (inter_conv_window.stride(2) == 3) &&
      ((reinterpret_cast<uintptr_t>(raw_qkv.data_ptr()) & 15u) == 0) &&
      ((raw_qkv.stride(0) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(conv_states.data_ptr()) & 15u) == 0) &&
      ((conv_states.stride(0) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(inter_conv_window.data_ptr()) & 15u) == 0) &&
      ((inter_conv_window.stride(0) & 7) == 0) &&
      ((inter_conv_window.stride(1) & 7) == 0);

  auto launch = [&](auto replay_tag) {
    constexpr bool R = decltype(replay_tag)::value;
    if (total_heads <= 80 && u4_aligned) {
      sm70_gdn_verify_conv_norm_g1_u4_kernel<R><<<total_heads, 1024, 0, stream>>>(
          reinterpret_cast<const __half*>(raw_qkv.data_ptr()),
          reinterpret_cast<const __half*>(conv_states.data_ptr()),
          reinterpret_cast<const __half*>(conv_w.data_ptr()), cb,
          reinterpret_cast<__half*>(inter_conv_window.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<const __half*>(z.data_ptr()), norm_w.data_ptr(),
          reinterpret_cast<__half*>(y_out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold), static_cast<float>(norm_eps),
          raw_qkv.stride(0), conv_states.stride(0),
          inter_conv_window.stride(0), inter_conv_window.stride(1),
          a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1), z.stride(0),
          H, HV, T_step, use_silu, a_f32, d_f32, nw_f32, idx_i64, use_sigmoid);
    } else if (total_heads <= 80) {
      sm70_gdn_verify_conv_norm_g1_direct_kernel<4, 32, 1, R><<<total_heads, 1024, 0, stream>>>(
          reinterpret_cast<const __half*>(raw_qkv.data_ptr()),
          reinterpret_cast<const __half*>(conv_states.data_ptr()),
          reinterpret_cast<const __half*>(conv_w.data_ptr()), cb,
          reinterpret_cast<__half*>(inter_conv_window.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<const __half*>(z.data_ptr()), norm_w.data_ptr(),
          reinterpret_cast<__half*>(y_out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold), static_cast<float>(norm_eps),
          raw_qkv.stride(0),
          conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
          inter_conv_window.stride(0), inter_conv_window.stride(1),
          inter_conv_window.stride(2), inter_conv_window.stride(3),
          a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1), z.stride(0),
          H, HV, T_step, use_silu, a_f32, d_f32, nw_f32, idx_i64, use_sigmoid);
    } else {
      sm70_gdn_verify_conv_norm_g1_direct_kernel<8, 16, 2, R><<<total_heads, 512, 0, stream>>>(
          reinterpret_cast<const __half*>(raw_qkv.data_ptr()),
          reinterpret_cast<const __half*>(conv_states.data_ptr()),
          reinterpret_cast<const __half*>(conv_w.data_ptr()), cb,
          reinterpret_cast<__half*>(inter_conv_window.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<const __half*>(z.data_ptr()), norm_w.data_ptr(),
          reinterpret_cast<__half*>(y_out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold), static_cast<float>(norm_eps),
          raw_qkv.stride(0),
          conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
          inter_conv_window.stride(0), inter_conv_window.stride(1),
          inter_conv_window.stride(2), inter_conv_window.stride(3),
          a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1), z.stride(0),
          H, HV, T_step, use_silu, a_f32, d_f32, nw_f32, idx_i64, use_sigmoid);
    }
  };
  if (replay_ssm) launch(std::true_type{});
  else launch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Multi-CTA Fused Conv1d + GDN Verify for 1 <= N <= 4 (saturates all 80 SMs)
// Eliminates 30x _causal_conv1d_update_kernel + conv_out HBM round-trip on BS=1..4
// ---------------------------------------------------------------------------
template <int BV, int NWARPS, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, 6)
sm70_gdn_verify_conv_mw_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ conv_states,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_bias,
    __half* __restrict__ inter_conv_window,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const __half* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    __half* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    __half* __restrict__ out_base,
    float scale, float softplus_beta, float softplus_threshold,
    int64_t stride_qkv,
    int64_t stride_cs_slot, int64_t stride_cs_dim, int64_t stride_cs_win,
    int64_t stride_icw_slot, int64_t stride_icw_step, int64_t stride_icw_dim, int64_t stride_icw_win,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool idx_i64) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (blockIdx.x == 0 && i_hv == i_h * G);
  const int v_cta_base = blockIdx.x * (NWARPS * BV);
  const int v0 = v_cta_base + warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ __half s_qk_tmp[2][4][128];
  __shared__ __half s_v[4][NWARPS * BV];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  // Issue initial state loads first to overlap HBM latency with conv1d prologue
  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }

  // Fused 4-tap Conv1d + SiLU: 128 threads compute Q(128ch) + K(128ch) + V(NWARPS*BV ch)
  gdn_conv1d_128ch_direct(
      raw_qkv, conv_states, conv_w, conv_bias, inter_conv_window,
      s_qk_tmp[0], bos, h0_idx, inter_idx, stride_qkv,
      stride_cs_slot, stride_cs_dim, stride_cs_win,
      stride_icw_slot, stride_icw_step, stride_icw_dim, stride_icw_win,
      i_h * 128, T_step, tid, write_qk, use_silu);
  gdn_conv1d_128ch_direct(
      raw_qkv, conv_states, conv_w, conv_bias, inter_conv_window,
      s_qk_tmp[1], bos, h0_idx, inter_idx, stride_qkv,
      stride_cs_slot, stride_cs_dim, stride_cs_win,
      stride_icw_slot, stride_icw_step, stride_icw_dim, stride_icw_win,
      (H + i_h) * 128, T_step, tid, write_qk, use_silu);
  if (tid < NWARPS * BV) {
    const int c = (2 * H + i_hv) * 128 + v_cta_base + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;
    __half s0_h, s1_h, s2_h;
    if (h0_idx >= 0) {
      const __half* cs = conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * stride_cs_dim;
      s0_h = __ldg(cs);
      s1_h = __ldg(cs + stride_cs_win);
      s2_h = __ldg(cs + 2 * stride_cs_win);
    } else {
      s0_h = __float2half_rn(0.0f);
      s1_h = __float2half_rn(0.0f);
      s2_h = __float2half_rn(0.0f);
    }
    for (int t = 0; t < T_step; ++t) {
      const __half xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (h0_idx >= 0 && inter_idx >= 0) {
        __half* dst = inter_conv_window
            + inter_idx * stride_icw_slot
            + static_cast<int64_t>(t) * stride_icw_step
            + static_cast<int64_t>(c) * stride_icw_dim;
        dst[0] = s0_h;
        dst[stride_icw_win] = s1_h;
        dst[2 * stride_icw_win] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      s_v[t][tid] = __float2half_rn(acc);
    }
  }
  __syncthreads();

  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&s_qk_tmp[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&s_qk_tmp[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }
  __syncthreads();

  __half* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][warp * BV + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    __half* o_base = out_base + (tok * HV + i_hv) * 128;
    __half* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (blockIdx.x == 0 && warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }
}

template <int BV, int NWARPS, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, 6)
sm70_gdn_verify_conv_mw_u4_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ conv_states,
    const __half* __restrict__ conv_w,
    const __half* __restrict__ conv_bias,
    __half* __restrict__ inter_conv_window,
    const __half* __restrict__ a_base,
    const __half* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const __half* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    __half* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    __half* __restrict__ out_base,
    float scale, float softplus_beta, float softplus_threshold,
    int64_t stride_qkv,
    int64_t stride_cs_slot,
    int64_t stride_icw_slot, int64_t stride_icw_step,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool idx_i64) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (blockIdx.x == 0 && i_hv == i_h * G);
  const int v_cta_base = blockIdx.x * (NWARPS * BV);
  const int v0 = v_cta_base + warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ __half s_v[4][NWARPS * BV];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];
  struct ConvSmemMWU4 {
    __half cs[2][384];
    __half raw[2][4][128];
    __half qk_out[2][4][128];
    __half icw[2][4][384];
  };
  __shared__ ConvSmemMWU4 sm;

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  // Coalesced uint4 loads of Q & K conv_states (96 uint4s) + raw_qkv (<= 128 uint4s)
  const int qk_bases[2] = {i_h * 128, (H + i_h) * 128};
  if (tid < 96) {
    const int grp = (tid >= 48) ? 1 : 0;
    const int u4_i = tid - grp * 48;
    if (h0_idx >= 0) {
      const __half* cs_slot = conv_states + h0_idx * stride_cs_slot;
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) =
          __ldg(reinterpret_cast<const uint4*>(cs_slot + static_cast<int64_t>(qk_bases[grp]) * 3) + u4_i);
    } else {
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  const int total_raw_u4 = 2 * T_step * 16;
  if (tid < total_raw_u4) {
    const int u4_i = tid & 15;
    const int gt = tid >> 4;
    const int grp = gt / T_step;
    const int t = gt - grp * T_step;
    *reinterpret_cast<uint4*>(&sm.raw[grp][t][u4_i * 8]) =
        __ldg(reinterpret_cast<const uint4*>(raw_qkv + (bos + t) * stride_qkv + qk_bases[grp]) + u4_i);
  }

  // Overlap initial SSM state h0 loads with SMEM conv input loads
  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const __half* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  // Compute Q and K conv1d from SMEM (2 channels per thread)
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int c = qk_bases[grp] + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

    __half s0_h = sm.cs[grp][tid * 3 + 0];
    __half s1_h = sm.cs[grp][tid * 3 + 1];
    __half s2_h = sm.cs[grp][tid * 3 + 2];
    for (int t = 0; t < T_step; ++t) {
      const __half xh = sm.raw[grp][t][tid];
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (write_qk) {
        sm.icw[grp][t][tid * 3 + 0] = s0_h;
        sm.icw[grp][t][tid * 3 + 1] = s1_h;
        sm.icw[grp][t][tid * 3 + 2] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      sm.qk_out[grp][t][tid] = __float2half_rn(acc);
    }
  }

  // Compute V conv1d for this CTA's NWARPS*BV channels (8 or 16 channels)
  if (tid < NWARPS * BV) {
    const int c = (2 * H + i_hv) * 128 + v_cta_base + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;
    __half s0_h, s1_h, s2_h;
    if (h0_idx >= 0) {
      const __half* cs = conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * 3;
      s0_h = __ldg(cs);
      s1_h = __ldg(cs + 1);
      s2_h = __ldg(cs + 2);
    } else {
      s0_h = __float2half_rn(0.0f);
      s1_h = __float2half_rn(0.0f);
      s2_h = __float2half_rn(0.0f);
    }
    for (int t = 0; t < T_step; ++t) {
      const __half xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (h0_idx >= 0 && inter_idx >= 0) {
        __half* dst = inter_conv_window
            + inter_idx * stride_icw_slot
            + static_cast<int64_t>(t) * stride_icw_step
            + static_cast<int64_t>(c) * 3;
        dst[0] = s0_h;
        dst[1] = s1_h;
        dst[2] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      s_v[t][tid] = __float2half_rn(acc);
    }
  }
  __syncthreads();

  // Coalesced uint4 write-out of Q+K inter_conv_window (only blockIdx.x==0 && write_qk)
  if (write_qk && h0_idx >= 0 && inter_idx >= 0) {
    __half* icw_slot = inter_conv_window + inter_idx * stride_icw_slot;
    const int total_u4 = 2 * T_step * 48;
    for (int i = tid; i < total_u4; i += 128) {
      const int gt = i / 48;
      const int u4_i = i - gt * 48;
      const int grp = gt / T_step;
      const int t = gt - grp * T_step;
      st_global_cs_u4(
          reinterpret_cast<uint4*>(icw_slot + static_cast<int64_t>(t) * stride_icw_step
                                   + static_cast<int64_t>(qk_bases[grp]) * 3) + u4_i,
          *reinterpret_cast<const uint4*>(&sm.icw[grp][t][u4_i * 8]));
    }
  }

  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&sm.qk_out[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&sm.qk_out[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }
  __syncthreads();

  __half* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][warp * BV + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    __half* o_base = out_base + (tok * HV + i_hv) * 128;
    __half* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (blockIdx.x == 0 && warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }
}

void verify_conv_mw(
    torch::Tensor raw_qkv,
    torch::Tensor conv_states,
    torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor inter_conv_window,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor h0_source,
    torch::Tensor h0_indices,
    torch::Tensor inter_ssm,
    torch::Tensor inter_indices,
    torch::Tensor out,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    int N,
    int T_step,
    int H,
    int HV,
    bool use_silu,
    bool replay_ssm) {
  if (N <= 0 || T_step <= 0) return;
  TORCH_CHECK(T_step <= 4, "verify_conv_mw requires 1 <= T_step <= 4");
  c10::cuda::CUDAGuard guard(raw_qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const __half* cb = conv_bias.has_value()
                         ? reinterpret_cast<const __half*>(conv_bias->data_ptr())
                         : nullptr;
  const bool a_f32 = (A_log.scalar_type() == torch::kFloat32);
  const bool d_f32 = (dt_bias.scalar_type() == torch::kFloat32);
  const bool idx_i64 = (h0_indices.scalar_type() == torch::kInt64);
  TORCH_CHECK(inter_indices.scalar_type() == h0_indices.scalar_type(),
              "h0_indices and inter_indices must share dtype");

  const bool u4_aligned =
      (conv_states.stride(2) == 1) && (conv_states.stride(1) == 3) &&
      (inter_conv_window.stride(3) == 1) && (inter_conv_window.stride(2) == 3) &&
      ((reinterpret_cast<uintptr_t>(raw_qkv.data_ptr()) & 15u) == 0) &&
      ((raw_qkv.stride(0) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(conv_states.data_ptr()) & 15u) == 0) &&
      ((conv_states.stride(0) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(inter_conv_window.data_ptr()) & 15u) == 0) &&
      ((inter_conv_window.stride(0) & 7) == 0) &&
      ((inter_conv_window.stride(1) & 7) == 0);

  auto launch = [&](auto bv_tag, auto replay_tag) {
    constexpr int BV = decltype(bv_tag)::value;
    constexpr bool R = decltype(replay_tag)::value;
    dim3 grid(128 / (BV * 4), N * HV);
    if (u4_aligned) {
      sm70_gdn_verify_conv_mw_u4_kernel<BV, 4, R><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __half*>(raw_qkv.data_ptr()),
          reinterpret_cast<const __half*>(conv_states.data_ptr()),
          reinterpret_cast<const __half*>(conv_w.data_ptr()), cb,
          reinterpret_cast<__half*>(inter_conv_window.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<__half*>(out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold),
          raw_qkv.stride(0), conv_states.stride(0),
          inter_conv_window.stride(0), inter_conv_window.stride(1),
          a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1),
          H, HV, T_step, use_silu, a_f32, d_f32, idx_i64);
    } else {
      sm70_gdn_verify_conv_mw_kernel<BV, 4, R><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __half*>(raw_qkv.data_ptr()),
          reinterpret_cast<const __half*>(conv_states.data_ptr()),
          reinterpret_cast<const __half*>(conv_w.data_ptr()), cb,
          reinterpret_cast<__half*>(inter_conv_window.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<__half*>(out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold),
          raw_qkv.stride(0),
          conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
          inter_conv_window.stride(0), inter_conv_window.stride(1),
          inter_conv_window.stride(2), inter_conv_window.stride(3),
          a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1),
          H, HV, T_step, use_silu, a_f32, d_f32, idx_i64);
    }
  };
  if (N <= 2) {
    if (replay_ssm) launch(std::integral_constant<int, 2>{}, std::true_type{});
    else            launch(std::integral_constant<int, 2>{}, std::false_type{});
  } else {
    if (replay_ssm) launch(std::integral_constant<int, 4>{}, std::true_type{});
    else            launch(std::integral_constant<int, 4>{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void verify_norm_g1(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor h0_source,
    torch::Tensor h0_indices,
    torch::Tensor inter_ssm,
    torch::Tensor inter_indices,
    torch::Tensor z,
    torch::Tensor norm_w,
    torch::Tensor y_out,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    double norm_eps,
    int N,
    int T_step,
    int H,
    int HV,
    bool use_sigmoid,
    bool quantize_each_step,
    bool replay_ssm) {
  if (N <= 0 || T_step <= 0) return;
  TORCH_CHECK(T_step <= 4 && quantize_each_step, "verify_norm_g1 requires 1 <= T_step <= 4 and quantize_each_step=true");
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const bool a_f32 = (A_log.scalar_type() == torch::kFloat32);
  const bool d_f32 = (dt_bias.scalar_type() == torch::kFloat32);
  const bool nw_f32 = (norm_w.scalar_type() == torch::kFloat32);
  const bool idx_i64 = (h0_indices.scalar_type() == torch::kInt64);
  TORCH_CHECK(inter_indices.scalar_type() == h0_indices.scalar_type(),
              "h0_indices and inter_indices must share dtype");

  const int total_heads = N * HV;
  auto launch = [&](auto replay_tag) {
    constexpr bool R = decltype(replay_tag)::value;
    if (total_heads <= 80) {
      sm70_gdn_verify_norm_g1_kernel<4, 32, 1, true, R><<<total_heads, 1024, 0, stream>>>(
          reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<const __half*>(z.data_ptr()), norm_w.data_ptr(),
          reinterpret_cast<__half*>(y_out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold), static_cast<float>(norm_eps),
          mixed_qkv.stride(0), a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1), z.stride(0),
          H, HV, T_step, a_f32, d_f32, nw_f32, idx_i64, use_sigmoid);
    } else {
      sm70_gdn_verify_norm_g1_kernel<16, 8, 2, true, R><<<total_heads, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),
          reinterpret_cast<const __half*>(a.data_ptr()),
          reinterpret_cast<const __half*>(b.data_ptr()),
          A_log.data_ptr(), dt_bias.data_ptr(),
          reinterpret_cast<const __half*>(h0_source.data_ptr()), h0_indices.data_ptr(),
          reinterpret_cast<__half*>(inter_ssm.data_ptr()), inter_indices.data_ptr(),
          reinterpret_cast<const __half*>(z.data_ptr()), norm_w.data_ptr(),
          reinterpret_cast<__half*>(y_out.data_ptr()),
          static_cast<float>(scale), static_cast<float>(softplus_beta),
          static_cast<float>(softplus_threshold), static_cast<float>(norm_eps),
          mixed_qkv.stride(0), a.stride(a.dim() - 2), b.stride(b.dim() - 2),
          h0_source.stride(0), inter_ssm.stride(0), inter_ssm.stride(1), z.stride(0),
          H, HV, T_step, a_f32, d_f32, nw_f32, idx_i64, use_sigmoid);
    }
  };
  if (replay_ssm) launch(std::true_type{});
  else launch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ===========================================================================
// Native Volta (SM70) WMMA Chunked GDN Prefill (K=V=128, BT=64)
//   - prepare_packed: vectorized QK L2-norm + warp-shuffle gate cumsum
//   - kkt_inv_recompute_wu: fused K@K^T + 16/32/64 inverse + gated W & U (zero A_inv HBM traffic)
//   - chunk_fwd_h_v3: pipelined 2-stage WMMA inter-chunk recurrence (FP16/FP32 state + checkpoints)
//   - chunk_fwd_o_v3: WMMA intra-chunk attention + state output
// ===========================================================================

namespace wmma = nvcuda::wmma;
constexpr int kPrefillBT = 64;
constexpr int kPrefillK = 128;
constexpr int kPrefillV = 128;

__global__ void gdn_prepare_packed_qk_norm_kernel(
    const __half* __restrict__ mixed_qkv,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    int T_tot, int Hg, int mixed_dim) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 4 + warp;
  const int hq = blockIdx.y;
  if (tok >= T_tot) return;

  const __half* row = mixed_qkv + static_cast<int64_t>(tok) * mixed_dim;
  const __half* q_src = row + hq * 128 + lane * 4;
  const __half* k_src = row + (Hg + hq) * 128 + lane * 4;

  uint2 qr = __ldg(reinterpret_cast<const uint2*>(q_src));
  uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_src));
  const __half2* qh = reinterpret_cast<const __half2*>(&qr);
  const __half2* kh = reinterpret_cast<const __half2*>(&kr);
  float2 q0 = __half22float2(qh[0]), q1 = __half22float2(qh[1]);
  float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);

  float qsq = q0.x*q0.x + q0.y*q0.y + q1.x*q1.x + q1.y*q1.y;
  float ksq = k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qsq += __shfl_xor_sync(0xffffffff, qsq, off);
    ksq += __shfl_xor_sync(0xffffffff, ksq, off);
  }
  float q_inv = rsqrtf(qsq + 1e-6f);
  float k_inv = rsqrtf(ksq + 1e-6f);

  uint2 qo, ko;
  __half2* qoh = reinterpret_cast<__half2*>(&qo);
  __half2* koh = reinterpret_cast<__half2*>(&ko);
  qoh[0] = __floats2half2_rn(q0.x * q_inv, q0.y * q_inv);
  qoh[1] = __floats2half2_rn(q1.x * q_inv, q1.y * q_inv);
  koh[0] = __floats2half2_rn(k0.x * k_inv, k0.y * k_inv);
  koh[1] = __floats2half2_rn(k1.x * k_inv, k1.y * k_inv);

  const int64_t out_off = (static_cast<int64_t>(tok) * Hg + hq) * 128 + lane * 4;
  *reinterpret_cast<uint2*>(q_out + out_off) = qo;
  *reinterpret_cast<uint2*>(k_out + out_off) = ko;
}

__global__ void gdn_prepare_gate_cumsum_kernel(
    const __half* __restrict__ gate_a,
    const __half* __restrict__ gate_b,
    const float* __restrict__ a_log,
    const __half* __restrict__ dt_bias,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx,
    float* __restrict__ g_cumsum,
    float* __restrict__ beta_out,
    int Hv, int64_t a_stride, int64_t b_stride) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int tid = threadIdx.x;
  const int wlane = tid & 31;

  const int seq_id = chunk_idx[cid * 2];
  const int loc_c = chunk_idx[cid * 2 + 1];
  const int tok = cu_seqlens[seq_id] + loc_c * kPrefillBT + tid;
  const int eos = cu_seqlens[seq_id + 1];

  __shared__ float s_w0_sum;

  float g = 0.0f;
  if (tok < eos) {
    const int64_t out_idx = static_cast<int64_t>(tok) * Hv + hv;
    const int64_t a_idx = static_cast<int64_t>(tok) * a_stride + hv;
    const int64_t b_idx = static_cast<int64_t>(tok) * b_stride + hv;
    float gx = __half2float(__ldg(gate_a + a_idx)) + __half2float(__ldg(dt_bias + hv));
    float sp = (gx <= 20.0f) ? log1pf(expf(gx)) : gx;
    g = -expf(__ldg(a_log + hv)) * sp;
    float bx = __half2float(__ldg(gate_b + b_idx));
    float b16 = __half2float(__float2half_rn(1.0f / (1.0f + expf(-bx))));
    beta_out[out_idx] = b16;
  }

#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float v = __shfl_up_sync(0xffffffff, g, off);
    if (wlane >= off) g += v;
  }
  if (tid == 31) s_w0_sum = g;
  __syncthreads();
  if (tid >= 32) g += s_w0_sum;
  if (tok < eos) {
    g_cumsum[static_cast<int64_t>(tok) * Hv + hv] = g;
  }
}

__global__ void __launch_bounds__(128, 2)
gdn_wmma_kkt_inv_recompute_wu_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const float* __restrict__ g_cumsum,
    const float* __restrict__ beta,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ state_idx,
    __half* __restrict__ W_out,
    __half* __restrict__ U_out,
    int Hg, int Hv,
    int v_row_stride, int v_head_offset) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv / (Hv / Hg);

  const int seq_id = chunk_idx[cid * 2];
  if (state_idx[seq_id] < 0) return;
  const int loc_c = chunk_idx[cid * 2 + 1];
  const int bos = cu_seqlens[seq_id];
  const int eos = cu_seqlens[seq_id + 1];
  const int t0 = bos + loc_c * kPrefillBT;
  const int valid_t = min(kPrefillBT, eos - t0);
  if (valid_t <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) __half s_kv[kPrefillBT * 136];
  __shared__ __align__(16) float  s_low[kPrefillBT * 68];
  __shared__ __align__(16) __half s_inv[kPrefillBT * 72];
  __shared__ float s_g[kPrefillBT];
  __shared__ float s_b[kPrefillBT];

  if (tid < kPrefillBT) {
    if (tid < valid_t) {
      const int64_t gi = static_cast<int64_t>(t0 + tid) * Hv + hv;
      s_g[tid] = __ldg(g_cumsum + gi);
      s_b[tid] = __ldg(beta + gi);
    } else {
      s_g[tid] = 0.0f;
      s_b[tid] = 0.0f;
    }
  }

  for (int idx = tid; idx < kPrefillBT * 16; idx += 128) {
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 v = (r < valid_t)
        ? __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s_kv + r * 136 + c8 * 8) = v;
  }
  __syncthreads();

  static constexpr int kTileR[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  static constexpr int kTileC[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};
  for (int ti = warp; ti < 10; ti += 4) {
    const int br = kTileR[ti] * 16;
    const int bc = kTileC[ti] * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < kPrefillK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
      wmma::load_matrix_sync(fa, s_kv + br * 136 + kk, 136);
      wmma::load_matrix_sync(fb, s_kv + bc * 136 + kk, 136);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(s_low + br * 68 + bc, acc, 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < kPrefillBT * kPrefillBT; idx += 128) {
    int r = idx >> 6;
    int c = idx & 63;
    float v = (c < r && r < valid_t) ? (s_b[r] * s_low[r * 68 + c]) : 0.0f;
    s_low[r * 68 + c] = v;
    s_inv[r * 72 + c] = __float2half_rn(0.0f);
  }
  __syncthreads();

  {
    const int base = warp * 16;
    if (lane < 16) {
      const int c = lane;
      float col[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) col[r] = 0.0f;
      col[c] = 1.0f;
      for (int r = c + 1; r < 16; ++r) {
        float acc = -s_low[(base + r) * 68 + (base + c)];
        for (int k = c + 1; k < r; ++k) {
          acc -= s_low[(base + r) * 68 + (base + k)] * col[k];
        }
        col[r] = acc;
      }
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        s_inv[(base + r) * 72 + (base + c)] = __float2half_rn(col[r]);
      }
    }
  }
  for (int idx = tid; idx < 256; idx += 128) {
    int r = idx >> 4;
    int c = idx & 15;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low[(16 + r) * 68 + c]);
    s_inv[r * 72 + 48 + c] = __float2half_rn(s_low[(48 + r) * 68 + 32 + c]);
  }
  __syncthreads();

  if (warp < 2) {
    const int base = warp * 32;
    const int scr_c = 32 + warp * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::load_matrix_sync(fa, s_inv + (base + 16) * 72 + (base + 16), 72);
    wmma::load_matrix_sync(fb, s_inv + 0 * 72 + scr_c, 72);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(s_low + 0 * 68 + scr_c, acc, 68, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
      int r = idx >> 4;
      int c = idx & 15;
      s_inv[(16 + r) * 72 + scr_c + c] = __float2half_rn(s_low[r * 68 + scr_c + c]);
    }
    __syncwarp();
    wmma::fill_fragment(acc, 0.0f);
    wmma::load_matrix_sync(fa, s_inv + 16 * 72 + scr_c, 72);
    wmma::load_matrix_sync(fb, s_inv + base * 72 + base, 72);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(s_low + 0 * 68 + scr_c, acc, 68, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
      int r = idx >> 4;
      int c = idx & 15;
      s_inv[(base + 16 + r) * 72 + base + c] = __float2half_rn(-s_low[r * 68 + scr_c + c]);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 5;
    int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low[(32 + r) * 68 + c]);
  }
  __syncthreads();

  {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
      wmma::load_matrix_sync(fa, s_inv + (32 + qm * 16) * 72 + (32 + kk), 72);
      wmma::load_matrix_sync(fb, s_inv + kk * 72 + (32 + qn * 16), 72);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(s_low + (qm * 16) * 68 + (32 + qn * 16), acc, 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 5;
    int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low[r * 68 + 32 + c]);
  }
  __syncthreads();

  {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
      wmma::load_matrix_sync(fa, s_inv + (qm * 16) * 72 + (32 + kk), 72);
      wmma::load_matrix_sync(fb, s_inv + kk * 72 + (qn * 16), 72);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(s_low + (qm * 16) * 68 + (32 + qn * 16), acc, 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < kPrefillBT * kPrefillBT; idx += 128) {
    int r = idx >> 6;
    int c = idx & 63;
    float a_val = 0.0f;
    if (r < valid_t && c <= r) {
      if (r >= 32 && c < 32) {
        a_val = -s_low[(r - 32) * 68 + (32 + c)];
      } else {
        a_val = __half2float(s_inv[r * 72 + c]);
      }
      a_val *= __expf(s_g[r] - s_g[c]);
    }
    s_inv[r * 72 + c] = __float2half_rn(a_val);
  }

  for (int idx = tid; idx < kPrefillBT * 16; idx += 128) {
    int r = idx >> 4;
    int c8 = idx & 15;
    if (r < valid_t) {
      __half2 sc2 = __float2half2_rn(s_b[r] * __expf(s_g[r]));
      uint4 raw = *reinterpret_cast<const uint4*>(s_kv + r * 136 + c8 * 8);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      *reinterpret_cast<uint4*>(s_kv + r * 136 + c8 * 8) = raw;
    }
  }
  __syncthreads();

  const int k_lim = (warp + 1) * 16;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);
    for (int kk = 0; kk < k_lim; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, s_inv + (warp * 16) * 72 + kk, 72);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
        wmma::load_matrix_sync(fb, s_kv + kk * 136 + half * 64 + j * 16, 136);
        wmma::mma_sync(acc[j], fa, fb, acc[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(s_low + (warp * 16) * 68 + j * 16, acc[j], 68, wmma::mem_row_major);
    }
    __syncwarp();
    for (int step = 0; step < 4; ++step) {
      int idx = lane + step * 32;
      int lr = idx >> 3;
      int c8 = idx & 7;
      int r = warp * 16 + lr;
      if (r < valid_t) {
        const float* fp = s_low + r * 68 + c8 * 8;
        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(fp[0], fp[1]);
        oh[1] = __floats2half2_rn(fp[2], fp[3]);
        oh[2] = __floats2half2_rn(fp[4], fp[5]);
        oh[3] = __floats2half2_rn(fp[6], fp[7]);
        *reinterpret_cast<uint4*>(W_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + half * 64 + c8 * 8) = out_u4;
      }
    }
    __syncwarp();
  }
  __syncthreads();

  for (int idx = tid; idx < kPrefillBT * 16; idx += 128) {
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 out_u4 = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      const __half* v_row = V_in + static_cast<int64_t>(t0 + r) * v_row_stride + v_head_offset + hv * 128;
      uint4 raw = __ldg(reinterpret_cast<const uint4*>(v_row) + c8);
      __half2 sc2 = __float2half2_rn(s_b[r]);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      out_u4 = raw;
    }
    *reinterpret_cast<uint4*>(s_kv + r * 136 + c8 * 8) = out_u4;
  }
  __syncthreads();

#pragma unroll
  for (int half = 0; half < 2; ++half) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);
    for (int kk = 0; kk < k_lim; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, s_inv + (warp * 16) * 72 + kk, 72);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
        wmma::load_matrix_sync(fb, s_kv + kk * 136 + half * 64 + j * 16, 136);
        wmma::mma_sync(acc[j], fa, fb, acc[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(s_low + (warp * 16) * 68 + j * 16, acc[j], 68, wmma::mem_row_major);
    }
    __syncwarp();
    for (int step = 0; step < 4; ++step) {
      int idx = lane + step * 32;
      int lr = idx >> 3;
      int c8 = idx & 7;
      int r = warp * 16 + lr;
      if (r < valid_t) {
        const float* fp = s_low + r * 68 + c8 * 8;
        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(fp[0], fp[1]);
        oh[1] = __floats2half2_rn(fp[2], fp[3]);
        oh[2] = __floats2half2_rn(fp[4], fp[5]);
        oh[3] = __floats2half2_rn(fp[6], fp[7]);
        *reinterpret_cast<uint4*>(U_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + half * 64 + c8 * 8) = out_u4;
      }
    }
    __syncwarp();
  }
}

template <bool STATE_FP32, bool STORE_CKPT>
__global__ void __launch_bounds__(128, 2)
gdn_wmma_chunk_fwd_h_v3_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_in,
    const float* __restrict__ g_cumsum,
    void* __restrict__ ssm_state_raw,
    const int32_t* __restrict__ state_idx,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_off,
    __half* __restrict__ h_out,
    __half* __restrict__ v_new_out,
    __half* __restrict__ ckpt_out,
    int Hg, int Hv) {
  const int vb = blockIdx.x;
  const int hv = blockIdx.y;
  const int seq = blockIdx.z;
  const int hq = hv / (Hv / Hg);

  const int slot = state_idx[seq];
  if (slot < 0) return;

  const int bos = cu_seqlens[seq];
  const int eos = cu_seqlens[seq + 1];
  const int seq_len = eos - bos;
  if (seq_len <= 0) return;
  const int num_c = (seq_len + kPrefillBT - 1) / kPrefillBT;
  const int c_base = chunk_off[seq];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) __half s_h[kPrefillK * 24];
  __shared__ __align__(16) __half s_w[kPrefillBT * 136];
  __shared__ __align__(16) __half s_k[kPrefillBT * 136];
  __shared__ __align__(16) __half s_uv[kPrefillBT * 24];
  __shared__ __align__(16) __half s_wh[kPrefillBT * 24];
  __shared__ float s_g[kPrefillBT];

  float* s_hf = reinterpret_cast<float*>(s_k);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> h_frag[2];
  {
    const int64_t st_off = ((static_cast<int64_t>(slot) * Hv + hv) * kPrefillV + vb * 16) * kPrefillK;
    for (int idx = tid; idx < 16 * kPrefillK; idx += 128) {
      int v_r = idx >> 7;
      int k_c = idx & 127;
      float val;
      if constexpr (STATE_FP32) {
        val = __ldg(reinterpret_cast<const float*>(ssm_state_raw) + st_off + v_r * kPrefillK + k_c);
      } else {
        val = __half2float(__ldg(reinterpret_cast<const __half*>(ssm_state_raw) + st_off + v_r * kPrefillK + k_c));
      }
      s_hf[k_c * 20 + v_r] = val;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::load_matrix_sync(h_frag[j], s_hf + (warp * 32 + j * 16) * 20, 20, wmma::mem_row_major);
    }
    __syncthreads();
  }

  auto load_chunk_wu_g = [&](int t0, int valid_t) {
    if (tid < kPrefillBT) s_g[tid] = (tid < valid_t) ? __ldg(g_cumsum + (t0 + tid) * Hv + hv) : 0.0f;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 4;
      int c8 = idx & 15;
      uint4 v = (r < valid_t)
          ? __ldg(reinterpret_cast<const uint4*>(W_in + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128) + c8)
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(s_w + r * 136 + c8 * 8) = v;
    }
    int ur = tid >> 1;
    int uc8 = tid & 1;
    uint4 uv = (ur < valid_t)
        ? __ldg(reinterpret_cast<const uint4*>(U_in + (static_cast<int64_t>(t0 + ur) * Hv + hv) * 128 + vb * 16) + uc8)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s_uv + ur * 24 + uc8 * 8) = uv;
  };
  load_chunk_wu_g(bos, min(kPrefillBT, seq_len));

  for (int lc = 0; lc < num_c; ++lc) {
    const int t0 = bos + lc * kPrefillBT;
    const int valid_t = min(kPrefillBT, eos - t0);
    const int gc_idx = c_base + lc;

#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(s_hf + (warp * 32 + j * 16) * 20, h_frag[j], 20, wmma::mem_row_major);
    }
    __syncwarp();
    __half* h_dst = h_out + (static_cast<int64_t>(gc_idx) * Hv + hv) * kPrefillK * kPrefillV + vb * 16;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = lane + step * 32;
      int kr = warp * 32 + (idx >> 1);
      int c8 = idx & 1;
      const float* fp = s_hf + kr * 20 + c8 * 8;
      uint4 h_u4;
      __half2* hh = reinterpret_cast<__half2*>(&h_u4);
      hh[0] = __floats2half2_rn(fp[0], fp[1]);
      hh[1] = __floats2half2_rn(fp[2], fp[3]);
      hh[2] = __floats2half2_rn(fp[4], fp[5]);
      hh[3] = __floats2half2_rn(fp[6], fp[7]);
      *reinterpret_cast<uint4*>(s_h + kr * 24 + c8 * 8) = h_u4;
      *reinterpret_cast<uint4*>(h_dst + kr * kPrefillV + c8 * 8) = h_u4;
    }
    __syncthreads();

    if constexpr (STORE_CKPT) {
      __half* ck_base = ckpt_out + ((static_cast<int64_t>(gc_idx) * Hv + hv) * kPrefillV + vb * 16) * kPrefillK;
      for (int idx = tid; idx < 16 * kPrefillK; idx += 128) {
        int v_r = idx >> 7;
        int k_c = idx & 127;
        ck_base[v_r * kPrefillK + k_c] = s_h[k_c * 24 + v_r];
      }
    }

    const float g_last = s_g[valid_t - 1];
    uint4 k_regs[8];
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 4;
      int c8 = idx & 15;
      k_regs[step] = (r < valid_t)
          ? __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8)
          : make_uint4(0, 0, 0, 0);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> wh;
    wmma::fill_fragment(wh, 0.0f);
#pragma unroll
    for (int kk = 0; kk < kPrefillK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fw;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fh;
      wmma::load_matrix_sync(fw, s_w + (warp * 16) * 136 + kk, 136);
      wmma::load_matrix_sync(fh, s_h + kk * 24, 24);
      wmma::mma_sync(wh, fw, fh, wh);
    }

    float* s_whf = reinterpret_cast<float*>(s_w + warp * 16 * 136);
    wmma::store_matrix_sync(s_whf, wh, 20, wmma::mem_row_major);
    __syncwarp();
    {
      int lr = lane >> 1;
      int c8 = lane & 1;
      int r = warp * 16 + lr;
      if (r < valid_t) {
        uint4 u_raw = *reinterpret_cast<const uint4*>(s_uv + r * 24 + c8 * 8);
        const __half2* uh = reinterpret_cast<const __half2*>(&u_raw);
        const float* fp = s_whf + lr * 20 + c8 * 8;
        uint4 v_u4;
        __half2* vh = reinterpret_cast<__half2*>(&v_u4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 uf = __half22float2(uh[p]);
          vh[p] = __floats2half2_rn(uf.x - fp[2*p], uf.y - fp[2*p + 1]);
        }
        *reinterpret_cast<uint4*>(s_wh + r * 24 + c8 * 8) = v_u4;
        *reinterpret_cast<uint4*>(v_new_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vb * 16 + c8 * 8) = v_u4;
      } else {
        *reinterpret_cast<uint4*>(s_wh + r * 24 + c8 * 8) = make_uint4(0, 0, 0, 0);
      }
    }

#pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 4;
      int c8 = idx & 15;
      if (r < valid_t) {
        __half2 sc2 = __float2half2_rn(__expf(g_last - s_g[r]));
        __half2* h2 = reinterpret_cast<__half2*>(&k_regs[step]);
#pragma unroll
        for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      }
      *reinterpret_cast<uint4*>(s_k + r * 136 + c8 * 8) = k_regs[step];
    }

    const bool has_next = (lc + 1) < num_c;
    uint4 nw_regs[8];
    uint4 nu_reg = make_uint4(0, 0, 0, 0);
    float ng_reg = 0.0f;
    if (has_next) {
      const int nt0 = t0 + kPrefillBT;
      const int nvalid = min(kPrefillBT, eos - nt0);
      if (tid < kPrefillBT) ng_reg = (tid < nvalid) ? __ldg(g_cumsum + (nt0 + tid) * Hv + hv) : 0.0f;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        nw_regs[step] = (r < nvalid)
            ? __ldg(reinterpret_cast<const uint4*>(W_in + (static_cast<int64_t>(nt0 + r) * Hv + hv) * 128) + c8)
            : make_uint4(0, 0, 0, 0);
      }
      int ur = tid >> 1;
      int uc8 = tid & 1;
      nu_reg = (ur < nvalid)
          ? __ldg(reinterpret_cast<const uint4*>(U_in + (static_cast<int64_t>(nt0 + ur) * Hv + hv) * 128 + vb * 16) + uc8)
          : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const float decay = __expf(g_last);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int e = 0; e < h_frag[j].num_elements; ++e) h_frag[j].x[e] *= decay;
    }
#pragma unroll
    for (int tt = 0; tt < kPrefillBT; tt += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
      wmma::load_matrix_sync(fv, s_wh + tt * 24, 24);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fkt;
        wmma::load_matrix_sync(fkt, s_k + tt * 136 + (warp * 32 + j * 16), 136);
        wmma::mma_sync(h_frag[j], fkt, fv, h_frag[j]);
      }
    }

    if (has_next) {
      if (tid < kPrefillBT) s_g[tid] = ng_reg;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        *reinterpret_cast<uint4*>(s_w + r * 136 + c8 * 8) = nw_regs[step];
      }
      int ur = tid >> 1;
      int uc8 = tid & 1;
      *reinterpret_cast<uint4*>(s_uv + ur * 24 + uc8 * 8) = nu_reg;
    }
    __syncthreads();
  }

  {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(s_hf + (warp * 32 + j * 16) * 20, h_frag[j], 20, wmma::mem_row_major);
    }
    __syncthreads();
    const int64_t st_off = ((static_cast<int64_t>(slot) * Hv + hv) * kPrefillV + vb * 16) * kPrefillK;
    for (int idx = tid; idx < 16 * kPrefillK; idx += 128) {
      int v_r = idx >> 7;
      int k_c = idx & 127;
      float val = s_hf[k_c * 20 + v_r];
      if constexpr (STATE_FP32) {
        reinterpret_cast<float*>(ssm_state_raw)[st_off + v_r * kPrefillK + k_c] = val;
      } else {
        reinterpret_cast<__half*>(ssm_state_raw)[st_off + v_r * kPrefillK + k_c] = __float2half_rn(val);
      }
    }
  }
}

__global__ void __launch_bounds__(256, 2)
gdn_wmma_chunk_fwd_o_v3_kernel(
    const __half* __restrict__ Q_in,
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_new,
    const __half* __restrict__ h_in,
    const float* __restrict__ g_cumsum,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ state_idx,
    __half* __restrict__ O_out,
    float scale, int Hg, int Hv) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int vh = blockIdx.z;
  const int hq = hv / (Hv / Hg);

  const int seq_id = chunk_idx[cid * 2];
  const int loc_c = chunk_idx[cid * 2 + 1];
  const int bos = cu_seqlens[seq_id];
  const int eos = cu_seqlens[seq_id + 1];
  const int t0 = bos + loc_c * kPrefillBT;
  const int valid_t = min(kPrefillBT, eos - t0);
  if (valid_t <= 0) return;

  const int tid = threadIdx.x;
  if (state_idx[seq_id] < 0) {
    for (int idx = tid; idx < valid_t * 8; idx += 256) {
      int r = idx >> 3;
      int c8 = idx & 7;
      *reinterpret_cast<uint4*>(O_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vh * 64 + c8 * 8) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  __shared__ __align__(16) __half s_q[kPrefillBT * 136];
  __shared__ __align__(16) union {
    __half k[kPrefillBT * 136];
    __half h[kPrefillK * 72];
    __half v[kPrefillBT * 72];
    float  sf[kPrefillBT * 68];
  } s_buf;
  __shared__ __align__(16) __half s_a[kPrefillBT * 72];
  __shared__ float s_g[kPrefillBT];

  if (tid < kPrefillBT) s_g[tid] = (tid < valid_t) ? __ldg(g_cumsum + (t0 + tid) * Hv + hv) : 0.0f;

  for (int idx = tid; idx < kPrefillBT * 16; idx += 256) {
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      qv = __ldg(reinterpret_cast<const uint4*>(Q_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8);
      kv = __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8);
    }
    *reinterpret_cast<uint4*>(s_q + r * 136 + c8 * 8) = qv;
    *reinterpret_cast<uint4*>(s_buf.k + r * 136 + c8 * 8) = kv;
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc[2];
  wmma::fill_fragment(s_acc[0], 0.0f);
  wmma::fill_fragment(s_acc[1], 0.0f);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int col0 = wn * 32 + j * 16;
    if (wm * 16 + 15 >= col0) {
#pragma unroll
      for (int kk = 0; kk < kPrefillK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fkt;
        wmma::load_matrix_sync(fq, s_q + (wm * 16) * 136 + kk, 136);
        wmma::load_matrix_sync(fkt, s_buf.k + col0 * 136 + kk, 136);
        wmma::mma_sync(s_acc[j], fq, fkt, s_acc[j]);
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(s_buf.sf + (wm * 16) * 68 + (wn * 32 + j * 16), s_acc[j], 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < kPrefillBT * kPrefillBT; idx += 256) {
    int r = idx >> 6;
    int c = idx & 63;
    float val = 0.0f;
    if (r < valid_t && c <= r) {
      val = s_buf.sf[r * 68 + c] * scale * __expf(s_g[r] - s_g[c]);
    }
    s_a[r * 72 + c] = __float2half_rn(val);
  }
  __syncthreads();

  const __half* h_src = h_in + (static_cast<int64_t>(cid) * Hv + hv) * kPrefillK * kPrefillV + vh * 64;
  for (int idx = tid; idx < kPrefillK * 8; idx += 256) {
    int kr = idx >> 3;
    int c8 = idx & 7;
    *reinterpret_cast<uint4*>(s_buf.h + kr * 72 + c8 * 8) =
        __ldg(reinterpret_cast<const uint4*>(h_src + kr * kPrefillV) + c8);
  }
  for (int idx = tid; idx < kPrefillBT * 16; idx += 256) {
    int r = idx >> 4;
    int c8 = idx & 15;
    if (r < valid_t) {
      __half2 sc2 = __float2half2_rn(scale * __expf(s_g[r]));
      uint4 raw = *reinterpret_cast<const uint4*>(s_q + r * 136 + c8 * 8);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      *reinterpret_cast<uint4*>(s_q + r * 136 + c8 * 8) = raw;
    }
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[2];
  wmma::fill_fragment(o_acc[0], 0.0f);
  wmma::fill_fragment(o_acc[1], 0.0f);
#pragma unroll
  for (int kk = 0; kk < kPrefillK; kk += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
    wmma::load_matrix_sync(fq, s_q + (wm * 16) * 136 + kk, 136);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fh;
      wmma::load_matrix_sync(fh, s_buf.h + kk * 72 + (wn * 32 + j * 16), 72);
      wmma::mma_sync(o_acc[j], fq, fh, o_acc[j]);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < kPrefillBT * 8; idx += 256) {
    int r = idx >> 3;
    int c8 = idx & 7;
    uint4 vv = (r < valid_t)
        ? __ldg(reinterpret_cast<const uint4*>(V_new + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vh * 64) + c8)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s_buf.v + r * 72 + c8 * 8) = vv;
  }
  __syncthreads();

  const int k_lim = (wm + 1) * 16;
  for (int kk = 0; kk < k_lim; kk += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::load_matrix_sync(fa, s_a + (wm * 16) * 72 + kk, 72);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
      wmma::load_matrix_sync(fv, s_buf.v + kk * 72 + (wn * 32 + j * 16), 72);
      wmma::mma_sync(o_acc[j], fa, fv, o_acc[j]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(s_buf.sf + (wm * 16) * 68 + (wn * 32 + j * 16), o_acc[j], 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < valid_t * 8; idx += 256) {
    int r = idx >> 3;
    int c8 = idx & 7;
    const float* fp = s_buf.sf + r * 68 + c8 * 8;
    uint4 out_u4;
    __half2* oh = reinterpret_cast<__half2*>(&out_u4);
    oh[0] = __floats2half2_rn(fp[0], fp[1]);
    oh[1] = __floats2half2_rn(fp[2], fp[3]);
    oh[2] = __floats2half2_rn(fp[4], fp[5]);
    oh[3] = __floats2half2_rn(fp[6], fp[7]);
    *reinterpret_cast<uint4*>(O_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vh * 64 + c8 * 8) = out_u4;
  }
}

void prepare_packed(
    torch::Tensor mixed_qkv, torch::Tensor gate_a, torch::Tensor gate_b,
    torch::Tensor a_log, torch::Tensor dt_bias,
    torch::Tensor cu_seqlens, torch::Tensor chunk_idx,
    torch::Tensor q_out, torch::Tensor k_out,
    torch::Tensor g_cumsum, torch::Tensor beta_out,
    int Hg, int Hv) {
  const int T_tot = static_cast<int>(mixed_qkv.size(0));
  const int num_c = static_cast<int>(chunk_idx.size(0));
  if (T_tot == 0 || num_c == 0) return;
  c10::cuda::CUDAGuard guard(mixed_qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int mixed_dim = static_cast<int>(mixed_qkv.size(1));
  gdn_prepare_packed_qk_norm_kernel<<<dim3((T_tot + 3) / 4, Hg), 128, 0, stream>>>(
      reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),
      reinterpret_cast<__half*>(q_out.data_ptr()),
      reinterpret_cast<__half*>(k_out.data_ptr()),
      T_tot, Hg, mixed_dim);
  const int64_t a_stride = gate_a.stride(0);
  const int64_t b_stride = gate_b.stride(0);
  gdn_prepare_gate_cumsum_kernel<<<dim3(num_c, Hv), 64, 0, stream>>>(
      reinterpret_cast<const __half*>(gate_a.data_ptr()),
      reinterpret_cast<const __half*>(gate_b.data_ptr()),
      a_log.data_ptr<float>(),
      reinterpret_cast<const __half*>(dt_bias.data_ptr()),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      g_cumsum.data_ptr<float>(),
      beta_out.data_ptr<float>(),
      Hv, a_stride, b_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wmma_prefill(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor g_cumsum, torch::Tensor beta, torch::Tensor ssm_state,
    torch::Tensor state_idx, torch::Tensor cu_seqlens, torch::Tensor chunk_idx, torch::Tensor chunk_off,
    torch::Tensor w_buf, torch::Tensor u_buf, torch::Tensor h_buf, torch::Tensor vnew_buf,
    torch::Tensor out, torch::Tensor ckpt_out,
    double scale, bool packed_v, bool store_ckpt) {
  const int num_c = static_cast<int>(chunk_idx.size(0));
  const int N_seq = static_cast<int>(state_idx.size(0));
  if (num_c == 0 || N_seq == 0) return;
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int Hg = static_cast<int>(q.size(2));
  const int Hv = static_cast<int>(ssm_state.size(1));
  const int v_row_stride = packed_v ? static_cast<int>(v.size(1)) : (Hv * 128);
  const int v_head_off = packed_v ? (2 * Hg * 128) : 0;

  gdn_wmma_kkt_inv_recompute_wu_kernel<<<dim3(num_c, Hv), 128, 0, stream>>>(
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      g_cumsum.data_ptr<float>(),
      beta.data_ptr<float>(),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      state_idx.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(w_buf.data_ptr()),
      reinterpret_cast<__half*>(u_buf.data_ptr()),
      Hg, Hv, v_row_stride, v_head_off);

  const bool state_fp32 = (ssm_state.scalar_type() == at::kFloat);
  __half* ckpt_ptr = store_ckpt ? reinterpret_cast<__half*>(ckpt_out.data_ptr()) : nullptr;
  auto launch_h = [&](auto s_tag, auto c_tag) {
    constexpr bool SF32 = decltype(s_tag)::value;
    constexpr bool SCKPT = decltype(c_tag)::value;
    gdn_wmma_chunk_fwd_h_v3_kernel<SF32, SCKPT><<<dim3(8, Hv, N_seq), 128, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(w_buf.data_ptr()),
        reinterpret_cast<const __half*>(u_buf.data_ptr()),
        g_cumsum.data_ptr<float>(),
        ssm_state.data_ptr(),
        state_idx.data_ptr<int32_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        chunk_off.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(h_buf.data_ptr()),
        reinterpret_cast<__half*>(vnew_buf.data_ptr()),
        ckpt_ptr,
        Hg, Hv);
  };
  if (state_fp32) {
    if (store_ckpt) launch_h(std::true_type{}, std::true_type{});
    else launch_h(std::true_type{}, std::false_type{});
  } else {
    if (store_ckpt) launch_h(std::false_type{}, std::true_type{});
    else launch_h(std::false_type{}, std::false_type{});
  }

  gdn_wmma_chunk_fwd_o_v3_kernel<<<dim3(num_c, Hv, 2), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(vnew_buf.data_ptr()),
      reinterpret_cast<const __half*>(h_buf.data_ptr()),
      g_cumsum.data_ptr<float>(),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      state_idx.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(out.data_ptr()),
      static_cast<float>(scale), Hg, Hv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// Native Volta SM70 PTX hmma.884 GDN Chunked Prefill Suite
//   - Unified [num_c, Hv, V=128, K=128] layout eliminates duplicate h_buf
//     (saves 33.6 MB/layer = 1.01 GB HBM2 writes when store_ckpt=true) and
//     matches ssm_state & checkpoints with zero transpose!
//   - 256 threads (8 warps/CTA = 2 warps/sub-core) across all 3 kernels.
//   - Zero-bank-conflict SMEM strides + 2 barriers/chunk in fwd_h.
//   - Fused vh=0+1 in fwd_o eliminates 2x redundant Q@K^T & Q/K loads.
// ============================================================================

#define SM70_GDN_HMMA_RC(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define SM70_GDN_HMMA_RR(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define SM70_GDN_HMMA_CR(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__device__ __forceinline__ void gdn_pair_barrier(int id) {
  asm volatile("bar.sync %0, 64;\n" :: "r"(id + 1) : "memory");
}

// ----------------------------------------------------------------------------
// Kernel 1: gdn_hmma_kkt_inv_recompute_wu_kernel (256t = 8 warps, 2 CTAs/SM)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
gdn_hmma_kkt_inv_recompute_wu_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const float* __restrict__ g_cumsum,
    const float* __restrict__ beta,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ state_idx,
    __half* __restrict__ W_out,
    __half* __restrict__ U_out,
    int Hg, int Hv,
    int v_row_stride, int v_head_offset) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv / (Hv / Hg);

  const int seq_id = chunk_idx[cid * 2];
  if (state_idx[seq_id] < 0) return;
  const int loc_c = chunk_idx[cid * 2 + 1];
  const int bos = cu_seqlens[seq_id];
  const int eos = cu_seqlens[seq_id + 1];
  const int t0 = bos + loc_c * kPrefillBT;
  const int valid_t = min(kPrefillBT, eos - t0);
  if (valid_t <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..3
  const int wn = warp & 1;    // 0..1
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp >> 1;
  const int qp_n = qp & 1;
  const int hi16 = (lane >> 4) & 1;
  const int t4 = lane & 3;
  const int rA = (hi16 << 2) | t4;
  const int lr0 = (hi16 << 2) | (lane & 1);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;
  const int lc4 = lc0 + 4;

  // SMEM layout (~46.6 KB <= 48 KB -> 2 CTAs/SM = 16 warps/SM)
  __shared__ __align__(16) __half s_kv[kPrefillBT * 144];
  __shared__ __align__(16) union {
    float f[kPrefillBT * 64];
    __half h[kPrefillBT * 128];
  } s_low;
  __shared__ __align__(16) __half s_inv[kPrefillBT * 72];
  __shared__ float s_g[kPrefillBT];
  __shared__ float s_b[kPrefillBT];

  if (tid < kPrefillBT) {
    if (tid < valid_t) {
      const int64_t gi = static_cast<int64_t>(t0 + tid) * Hv + hv;
      s_g[tid] = __ldg(g_cumsum + gi);
      s_b[tid] = __ldg(beta + gi);
    } else {
      s_g[tid] = 0.0f;
      s_b[tid] = 0.0f;
    }
  }

  // Load K[64, 128] into s_kv (1024 uint4 / 256 threads = 4 uint4/thread)
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 v = (r < valid_t)
        ? __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s_kv + r * 144 + c8 * 8) = v;
  }
  __syncthreads();

  // Phase 1: Lower-triangular K @ K^T * beta[r] via native hmma.884.row.col
  {
    const int r0 = wm * 16 + qp_m * 8 + lr0;
    const int r1 = wm * 16 + qp_m * 8 + lr1;
    const float br0 = (r0 < valid_t) ? s_b[r0] : 0.0f;
    const float br1 = (r1 < valid_t) ? s_b[r1] : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int bc = wn * 32 + nt * 16;
      const int br = wm * 16;
      const int c0 = bc + qp_n * 8 + lc0;
      const int c4 = bc + qp_n * 8 + lc4;
      if (br + 15 > bc) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const __half* a_ptr = s_kv + (br + qp_m * 8 + rA) * 144;
        const __half* b_ptr = s_kv + (bc + qp_n * 8 + rA) * 144;
#pragma unroll
        for (int kk = 0; kk < kPrefillK; kk += 8) {
          uint4 qa = *reinterpret_cast<const uint4*>(a_ptr + kk);
          uint4 kb = *reinterpret_cast<const uint4*>(b_ptr + kk);
          const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
          const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
          SM70_GDN_HMMA_RC(acc, A[0], A[1], B[0], B[1]);
          SM70_GDN_HMMA_RC(acc, A[2], A[3], B[2], B[3]);
        }
        s_low.f[r0 * 64 + c0    ] = (c0     < r0) ? br0 * acc[0] : 0.0f;
        s_low.f[r0 * 64 + c0 + 1] = (c0 + 1 < r0) ? br0 * acc[1] : 0.0f;
        s_low.f[r1 * 64 + c0    ] = (c0     < r1) ? br1 * acc[2] : 0.0f;
        s_low.f[r1 * 64 + c0 + 1] = (c0 + 1 < r1) ? br1 * acc[3] : 0.0f;
        s_low.f[r0 * 64 + c4    ] = (c4     < r0) ? br0 * acc[4] : 0.0f;
        s_low.f[r0 * 64 + c4 + 1] = (c4 + 1 < r0) ? br0 * acc[5] : 0.0f;
        s_low.f[r1 * 64 + c4    ] = (c4     < r1) ? br1 * acc[6] : 0.0f;
        s_low.f[r1 * 64 + c4 + 1] = (c4 + 1 < r1) ? br1 * acc[7] : 0.0f;
      } else {
        s_low.f[r0 * 64 + c0    ] = 0.0f; s_low.f[r0 * 64 + c0 + 1] = 0.0f;
        s_low.f[r1 * 64 + c0    ] = 0.0f; s_low.f[r1 * 64 + c0 + 1] = 0.0f;
        s_low.f[r0 * 64 + c4    ] = 0.0f; s_low.f[r0 * 64 + c4 + 1] = 0.0f;
        s_low.f[r1 * 64 + c4    ] = 0.0f; s_low.f[r1 * 64 + c4 + 1] = 0.0f;
      }
      const __half2 z2 = __float2half2_rn(0.0f);
      *reinterpret_cast<__half2*>(s_inv + r0 * 72 + c0) = z2;
      *reinterpret_cast<__half2*>(s_inv + r1 * 72 + c0) = z2;
      *reinterpret_cast<__half2*>(s_inv + r0 * 72 + c4) = z2;
      *reinterpret_cast<__half2*>(s_inv + r1 * 72 + c4) = z2;
    }
  }
  __syncthreads();

  // Phase 2: 4 diagonal 16x16 forward substitutions (warps 0..3) + copy off-diag (warps 4..7)
  if (warp < 4) {
    const int base = warp * 16;
    if (lane < 16) {
      const int c = lane;
      float col[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) col[r] = 0.0f;
      col[c] = 1.0f;
      for (int r = c + 1; r < 16; ++r) {
        float acc = -s_low.f[(base + r) * 64 + (base + c)];
        for (int k = c + 1; k < r; ++k) {
          acc -= s_low.f[(base + r) * 64 + (base + k)] * col[k];
        }
        col[r] = acc;
      }
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        s_inv[(base + r) * 72 + (base + c)] = __float2half_rn(col[r]);
      }
    }
  } else {
    const int ltid = tid - 128;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = ltid + step * 128;
      int r = idx >> 4;
      int c = idx & 15;
      s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[(16 + r) * 64 + c]);
      s_inv[r * 72 + 48 + c] = __float2half_rn(s_low.f[(48 + r) * 64 + 32 + c]);
    }
  }
  __syncthreads();

  // Phase 3: 32x32 block Schur complements via hmma.884.row.row (warps 0, 1)
  if (warp < 2) {
    const int base = warp * 32;
    const int scr_c = 32 + warp * 16;
    const int rr0 = qp_m * 8 + lr0;
    const int rr1 = qp_m * 8 + lr1;
    const int cc0 = qp_n * 8 + lc0;
    const int cc4 = qp_n * 8 + lc4;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 16; kk += 4) {
      uint2 qa = *reinterpret_cast<const uint2*>(s_inv + (base + 16 + qp_m * 8 + rA) * 72 + base + 16 + kk);
      uint2 kb = *reinterpret_cast<const uint2*>(s_inv + (kk + t4) * 72 + scr_c + qp_n * 8 + hi16 * 4);
      SM70_GDN_HMMA_RR(acc, qa.x, qa.y, kb.x, kb.y);
    }
    *reinterpret_cast<__half2*>(s_inv + (16 + rr0) * 72 + scr_c + cc0) = __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr1) * 72 + scr_c + cc0) = __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr0) * 72 + scr_c + cc4) = __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(s_inv + (16 + rr1) * 72 + scr_c + cc4) = __floats2half2_rn(acc[6], acc[7]);
    __syncwarp();

#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 16; kk += 4) {
      uint2 qa = *reinterpret_cast<const uint2*>(s_inv + (16 + qp_m * 8 + rA) * 72 + scr_c + kk);
      uint2 kb = *reinterpret_cast<const uint2*>(s_inv + (base + kk + t4) * 72 + base + qp_n * 8 + hi16 * 4);
      SM70_GDN_HMMA_RR(acc, qa.x, qa.y, kb.x, kb.y);
    }
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr0) * 72 + base + cc0) = __floats2half2_rn(-acc[0], -acc[1]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr1) * 72 + base + cc0) = __floats2half2_rn(-acc[2], -acc[3]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr0) * 72 + base + cc4) = __floats2half2_rn(-acc[4], -acc[5]);
    *reinterpret_cast<__half2*>(s_inv + (base + 16 + rr1) * 72 + base + cc4) = __floats2half2_rn(-acc[6], -acc[7]);
  }
  __syncthreads();

  // Phase 4: 64x64 lower-left 32x32 block Schur complement (warps 0..3)
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 5;
    int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[(32 + r) * 64 + c]);
  }
  __syncthreads();

  if (warp < 4) {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      uint2 qa = *reinterpret_cast<const uint2*>(s_inv + (32 + qm * 16 + qp_m * 8 + rA) * 72 + 32 + kk);
      uint2 kb = *reinterpret_cast<const uint2*>(s_inv + (kk + t4) * 72 + 32 + qn * 16 + qp_n * 8 + hi16 * 4);
      SM70_GDN_HMMA_RR(acc, qa.x, qa.y, kb.x, kb.y);
    }
    const int rr0 = qm * 16 + qp_m * 8 + lr0;
    const int rr1 = qm * 16 + qp_m * 8 + lr1;
    const int cc0 = 32 + qn * 16 + qp_n * 8 + lc0;
    const int cc4 = 32 + qn * 16 + qp_n * 8 + lc4;
    s_low.f[rr0 * 64 + cc0    ] = acc[0]; s_low.f[rr0 * 64 + cc0 + 1] = acc[1];
    s_low.f[rr1 * 64 + cc0    ] = acc[2]; s_low.f[rr1 * 64 + cc0 + 1] = acc[3];
    s_low.f[rr0 * 64 + cc4    ] = acc[4]; s_low.f[rr0 * 64 + cc4 + 1] = acc[5];
    s_low.f[rr1 * 64 + cc4    ] = acc[6]; s_low.f[rr1 * 64 + cc4 + 1] = acc[7];
  }
  __syncthreads();

#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 5;
    int c = idx & 31;
    s_inv[r * 72 + 32 + c] = __float2half_rn(s_low.f[r * 64 + 32 + c]);
  }
  __syncthreads();

  if (warp < 4) {
    const int qm = warp >> 1;
    const int qn = warp & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      uint2 qa = *reinterpret_cast<const uint2*>(s_inv + (qm * 16 + qp_m * 8 + rA) * 72 + 32 + kk);
      uint2 kb = *reinterpret_cast<const uint2*>(s_inv + (kk + t4) * 72 + qn * 16 + qp_n * 8 + hi16 * 4);
      SM70_GDN_HMMA_RR(acc, qa.x, qa.y, kb.x, kb.y);
    }
    const int rr0 = qm * 16 + qp_m * 8 + lr0;
    const int rr1 = qm * 16 + qp_m * 8 + lr1;
    const int cc0 = 32 + qn * 16 + qp_n * 8 + lc0;
    const int cc4 = 32 + qn * 16 + qp_n * 8 + lc4;
    s_low.f[rr0 * 64 + cc0    ] = acc[0]; s_low.f[rr0 * 64 + cc0 + 1] = acc[1];
    s_low.f[rr1 * 64 + cc0    ] = acc[2]; s_low.f[rr1 * 64 + cc0 + 1] = acc[3];
    s_low.f[rr0 * 64 + cc4    ] = acc[4]; s_low.f[rr0 * 64 + cc4 + 1] = acc[5];
    s_low.f[rr1 * 64 + cc4    ] = acc[6]; s_low.f[rr1 * 64 + cc4 + 1] = acc[7];
  }
  __syncthreads();

  // Finalize s_inv[r, c] = A_inv[r, c] * exp(g[r] - g[c]) (c <= r) AND scale s_kv (K) by beta*exp(g)
  for (int idx = tid; idx < kPrefillBT * kPrefillBT; idx += 256) {
    int r = idx >> 6;
    int c = idx & 63;
    float a_val = 0.0f;
    if (r < valid_t && c <= r) {
      if (r >= 32 && c < 32) {
        a_val = -s_low.f[(r - 32) * 64 + (32 + c)];
      } else {
        a_val = __half2float(s_inv[r * 72 + c]);
      }
      a_val *= __expf(s_g[r] - s_g[c]);
    }
    s_inv[r * 72 + c] = __float2half_rn(a_val);
  }
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    if (r < valid_t) {
      __half2 sc2 = __float2half2_rn(s_b[r] * __expf(s_g[r]));
      uint4 raw = *reinterpret_cast<const uint4*>(s_kv + r * 144 + c8 * 8);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      *reinterpret_cast<uint4*>(s_kv + r * 144 + c8 * 8) = raw;
    }
  }
  __syncthreads();

  // Phase 5: W = s_inv @ s_kv (64x128) in ONE single pass across 8 warps (each warp = 16x64!)
  const int k_lim = (wm + 1) * 16;
  const int rr0 = wm * 16 + qp_m * 8 + lr0;
  const int rr1 = wm * 16 + qp_m * 8 + lr1;
  {
    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

    const __half* a_row = s_inv + (wm * 16 + qp_m * 8 + rA) * 72;
    for (int kk = 0; kk < k_lim; kk += 8) {
      uint4 pa = *reinterpret_cast<const uint4*>(a_row + kk);
      const unsigned* A = reinterpret_cast<const unsigned*>(&pa);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col_b = wn * 64 + j * 16 + qp_n * 8 + hi16 * 4;
        uint2 b0 = *reinterpret_cast<const uint2*>(s_kv + (kk + t4) * 144 + col_b);
        uint2 b1 = *reinterpret_cast<const uint2*>(s_kv + (kk + 4 + t4) * 144 + col_b);
        SM70_GDN_HMMA_RR(acc[j], A[0], A[1], b0.x, b0.y);
        SM70_GDN_HMMA_RR(acc[j], A[2], A[3], b1.x, b1.y);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = wn * 64 + j * 16 + qp_n * 8 + lc0;
      const int c4 = c0 + 4;
      *reinterpret_cast<__half2*>(s_low.h + rr0 * 128 + c0) = __floats2half2_rn(acc[j][0], acc[j][1]);
      *reinterpret_cast<__half2*>(s_low.h + rr1 * 128 + c0) = __floats2half2_rn(acc[j][2], acc[j][3]);
      *reinterpret_cast<__half2*>(s_low.h + rr0 * 128 + c4) = __floats2half2_rn(acc[j][4], acc[j][5]);
      *reinterpret_cast<__half2*>(s_low.h + rr1 * 128 + c4) = __floats2half2_rn(acc[j][6], acc[j][7]);
    }
    __syncwarp();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = lane + step * 32;
      int r = wm * 16 + (idx >> 3);
      int c8 = wn * 8 + (idx & 7);
      if (r < valid_t) {
        *reinterpret_cast<uint4*>(W_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + c8 * 8) =
            *reinterpret_cast<const uint4*>(s_low.h + r * 128 + c8 * 8);
      }
    }
  }
  __syncthreads();

  // Load V * beta into s_kv (1024 uint4 / 256 threads = 4 uint4/thread)
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 out_u4 = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      const __half* v_row = V_in + static_cast<int64_t>(t0 + r) * v_row_stride + v_head_offset + hv * 128;
      uint4 raw = __ldg(reinterpret_cast<const uint4*>(v_row) + c8);
      __half2 sc2 = __float2half2_rn(s_b[r]);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      out_u4 = raw;
    }
    *reinterpret_cast<uint4*>(s_kv + r * 144 + c8 * 8) = out_u4;
  }
  __syncthreads();

  // Phase 6: U = s_inv @ (V * beta) in ONE single pass!
  {
    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

    const __half* a_row = s_inv + (wm * 16 + qp_m * 8 + rA) * 72;
    for (int kk = 0; kk < k_lim; kk += 8) {
      uint4 pa = *reinterpret_cast<const uint4*>(a_row + kk);
      const unsigned* A = reinterpret_cast<const unsigned*>(&pa);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col_b = wn * 64 + j * 16 + qp_n * 8 + hi16 * 4;
        uint2 b0 = *reinterpret_cast<const uint2*>(s_kv + (kk + t4) * 144 + col_b);
        uint2 b1 = *reinterpret_cast<const uint2*>(s_kv + (kk + 4 + t4) * 144 + col_b);
        SM70_GDN_HMMA_RR(acc[j], A[0], A[1], b0.x, b0.y);
        SM70_GDN_HMMA_RR(acc[j], A[2], A[3], b1.x, b1.y);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = wn * 64 + j * 16 + qp_n * 8 + lc0;
      const int c4 = c0 + 4;
      *reinterpret_cast<__half2*>(s_low.h + rr0 * 128 + c0) = __floats2half2_rn(acc[j][0], acc[j][1]);
      *reinterpret_cast<__half2*>(s_low.h + rr1 * 128 + c0) = __floats2half2_rn(acc[j][2], acc[j][3]);
      *reinterpret_cast<__half2*>(s_low.h + rr0 * 128 + c4) = __floats2half2_rn(acc[j][4], acc[j][5]);
      *reinterpret_cast<__half2*>(s_low.h + rr1 * 128 + c4) = __floats2half2_rn(acc[j][6], acc[j][7]);
    }
    __syncwarp();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = lane + step * 32;
      int r = wm * 16 + (idx >> 3);
      int c8 = wn * 8 + (idx & 7);
      if (r < valid_t) {
        *reinterpret_cast<uint4*>(U_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + c8 * 8) =
            *reinterpret_cast<const uint4*>(s_low.h + r * 128 + c8 * 8);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Kernel 2: gdn_hmma_chunk_fwd_h_kernel (256t = 8 warps, [V, K] unified layout!)
//   - Only 2 __syncthreads() per chunk, zero bank conflicts, zero duplicate h_buf!
// ----------------------------------------------------------------------------
template <bool STATE_FP32>
__global__ void __launch_bounds__(256, 2)
gdn_hmma_chunk_fwd_h_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_in,
    const float* __restrict__ g_cumsum,
    void* __restrict__ ssm_state_raw,
    const int32_t* __restrict__ state_idx,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_off,
    __half* __restrict__ h_vk_out,    // [num_c, Hv, V=128, K=128]
    __half* __restrict__ v_new_out,
    int Hg, int Hv) {
  const int vb = blockIdx.x;  // 0..7 (16 rows of V per CTA)
  const int hv = blockIdx.y;
  const int seq = blockIdx.z;
  const int hq = hv / (Hv / Hg);

  const int slot = state_idx[seq];
  if (slot < 0) return;

  const int bos = cu_seqlens[seq];
  const int eos = cu_seqlens[seq + 1];
  const int seq_len = eos - bos;
  if (seq_len <= 0) return;
  const int num_c = (seq_len + kPrefillBT - 1) / kPrefillBT;
  const int c_base = chunk_off[seq];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3 (for WH)
  const int wk = warp & 1;     // 0..1 (split-K for WH)
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp >> 1;
  const int qp_n = qp & 1;
  const int hi16 = (lane >> 4) & 1;
  const int t4 = lane & 3;
  const int rA = (hi16 << 2) | t4;
  const int lr0 = (hi16 << 2) | (lane & 1);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;
  const int lc4 = lc0 + 4;

  // Total static SMEM = 17408 + 18432 + 4352 + 2048 + 2048 + 4096 + 256 = 48,640 B (<= 48 KB!)
  __shared__ __align__(16) __half s_w[kPrefillBT * 136];    // 1-way for uint4 row.col
  __shared__ __align__(16) __half s_k[kPrefillBT * 144];    // 1-way for uint2 col.row
  __shared__ __align__(16) __half s_h[16 * 136];            // 1-way for uint4 row.col
  __shared__ __align__(16) __half s_uv[kPrefillBT * 16];    // 1-way
  __shared__ __align__(16) __half s_vnew[kPrefillBT * 16];  // 1-way for uint2 col.row
  __shared__ __align__(16) float  s_red[4 * 32 * 8];        // split-K reduction for WH
  __shared__ float s_g[kPrefillBT];

  const int hv0 = qp_m * 8 + lr0;
  const int hv1 = qp_m * 8 + lr1;
  const int hk0 = warp * 16 + qp_n * 8 + lc0;
  const int hk4 = hk0 + 4;

  float h_reg[8];
  const int64_t st_off = ((static_cast<int64_t>(slot) * Hv + hv) * kPrefillV + vb * 16) * kPrefillK;
  if constexpr (STATE_FP32) {
    const float* sp = reinterpret_cast<const float*>(ssm_state_raw) + st_off;
    h_reg[0] = __ldg(sp + hv0 * 128 + hk0    );
    h_reg[1] = __ldg(sp + hv0 * 128 + hk0 + 1);
    h_reg[2] = __ldg(sp + hv1 * 128 + hk0    );
    h_reg[3] = __ldg(sp + hv1 * 128 + hk0 + 1);
    h_reg[4] = __ldg(sp + hv0 * 128 + hk4    );
    h_reg[5] = __ldg(sp + hv0 * 128 + hk4 + 1);
    h_reg[6] = __ldg(sp + hv1 * 128 + hk4    );
    h_reg[7] = __ldg(sp + hv1 * 128 + hk4 + 1);
  } else {
    const __half* sp = reinterpret_cast<const __half*>(ssm_state_raw) + st_off;
    __half2 a0 = __ldg(reinterpret_cast<const __half2*>(sp + hv0 * 128 + hk0));
    __half2 a1 = __ldg(reinterpret_cast<const __half2*>(sp + hv1 * 128 + hk0));
    __half2 a2 = __ldg(reinterpret_cast<const __half2*>(sp + hv0 * 128 + hk4));
    __half2 a3 = __ldg(reinterpret_cast<const __half2*>(sp + hv1 * 128 + hk4));
    float2 f0 = __half22float2(a0), f1 = __half22float2(a1), f2 = __half22float2(a2), f3 = __half22float2(a3);
    h_reg[0] = f0.x; h_reg[1] = f0.y;
    h_reg[2] = f1.x; h_reg[3] = f1.y;
    h_reg[4] = f2.x; h_reg[5] = f2.y;
    h_reg[6] = f3.x; h_reg[7] = f3.y;
  }

  // Prologue: load chunk 0 W, U, g
  {
    const int valid0 = min(kPrefillBT, seq_len);
    if (tid < kPrefillBT) s_g[tid] = (tid < valid0) ? __ldg(g_cumsum + (bos + tid) * Hv + hv) : 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = tid + step * 256;
      int r = idx >> 4;
      int c8 = idx & 15;
      uint4 v = (r < valid0)
          ? __ldg(reinterpret_cast<const uint4*>(W_in + (static_cast<int64_t>(bos + r) * Hv + hv) * 128) + c8)
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(s_w + r * 136 + c8 * 8) = v;
    }
    if (tid < 128) {
      int ur = tid >> 1;
      int uc8 = tid & 1;
      uint4 uv = (ur < valid0)
          ? __ldg(reinterpret_cast<const uint4*>(U_in + (static_cast<int64_t>(bos + ur) * Hv + hv) * 128 + vb * 16) + uc8)
          : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(s_uv + ur * 16 + uc8 * 8) = uv;
    }
  }

  for (int lc = 0; lc < num_c; ++lc) {
    const int t0 = bos + lc * kPrefillBT;
    const int valid_t = min(kPrefillBT, eos - t0);
    const int gc_idx = c_base + lc;

    // Pack H from registers directly into s_h[16, 136] FP16
    *reinterpret_cast<__half2*>(s_h + hv0 * 136 + hk0) = __floats2half2_rn(h_reg[0], h_reg[1]);
    *reinterpret_cast<__half2*>(s_h + hv1 * 136 + hk0) = __floats2half2_rn(h_reg[2], h_reg[3]);
    *reinterpret_cast<__half2*>(s_h + hv0 * 136 + hk4) = __floats2half2_rn(h_reg[4], h_reg[5]);
    *reinterpret_cast<__half2*>(s_h + hv1 * 136 + hk4) = __floats2half2_rn(h_reg[6], h_reg[7]);
    __syncthreads();  // Barrier #1: s_h, s_w, s_uv, s_g ready

    // 1. Coalesced 128-bit store of H -> h_vk_out[gc_idx, hv, vb*16..+15, 0..127]
    const float g_last = s_g[valid_t - 1];
    {
      __half* h_dst = h_vk_out + ((static_cast<int64_t>(gc_idx) * Hv + hv) * kPrefillV + vb * 16) * kPrefillK;
      int r = tid >> 4;
      int c8 = tid & 15;
      *reinterpret_cast<uint4*>(h_dst + r * 128 + c8 * 8) = *reinterpret_cast<const uint4*>(s_h + r * 136 + c8 * 8);
    }

    // 2. Prefetch K_in[t0..+63, 0..127] into 4 uint4 regs/thread (overlaps with WH!)
    uint4 k_regs[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = tid + step * 256;
      int r = idx >> 4;
      int c8 = idx & 15;
      k_regs[step] = (r < valid_t)
          ? __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8)
          : make_uint4(0, 0, 0, 0);
    }

    // 3. WH[64, 16] = W[64, 128] @ H^T[128, 16] via native hmma.884.row.col
    float wh[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const __half* w_ptr = s_w + (wm * 16 + qp_m * 8 + rA) * 136 + wk * 64;
    const __half* h_ptr = s_h + (qp_n * 8 + rA) * 136 + wk * 64;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
      uint4 qa = *reinterpret_cast<const uint4*>(w_ptr + kk);
      uint4 hb = *reinterpret_cast<const uint4*>(h_ptr + kk);
      const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
      const unsigned* B = reinterpret_cast<const unsigned*>(&hb);
      SM70_GDN_HMMA_RC(wh, A[0], A[1], B[0], B[1]);
      SM70_GDN_HMMA_RC(wh, A[2], A[3], B[2], B[3]);
    }

    // 4. Split-K pair_barrier reduction + V_new = U - WH -> s_vnew[64, 16]
    if (wk == 1) {
      float* dst = s_red + (wm * 32 + lane) * 8;
      *reinterpret_cast<float4*>(dst    ) = make_float4(wh[0], wh[1], wh[2], wh[3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(wh[4], wh[5], wh[6], wh[7]);
      gdn_pair_barrier(wm);
    } else {
      gdn_pair_barrier(wm);
      const float* src = s_red + (wm * 32 + lane) * 8;
      float4 p0 = *reinterpret_cast<const float4*>(src);
      float4 p1 = *reinterpret_cast<const float4*>(src + 4);
      wh[0] += p0.x; wh[1] += p0.y; wh[2] += p0.z; wh[3] += p0.w;
      wh[4] += p1.x; wh[5] += p1.y; wh[6] += p1.z; wh[7] += p1.w;

      const int r0 = wm * 16 + qp_m * 8 + lr0;
      const int r1 = wm * 16 + qp_m * 8 + lr1;
      const int c0 = qp_n * 8 + lc0;
      const int c4 = c0 + 4;
      const __half2 z2 = __float2half2_rn(0.0f);
      if (r0 < valid_t) {
        float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(s_uv + r0 * 16 + c0));
        float2 u4 = __half22float2(*reinterpret_cast<const __half2*>(s_uv + r0 * 16 + c4));
        *reinterpret_cast<__half2*>(s_vnew + r0 * 16 + c0) = __floats2half2_rn(u0.x - wh[0], u0.y - wh[1]);
        *reinterpret_cast<__half2*>(s_vnew + r0 * 16 + c4) = __floats2half2_rn(u4.x - wh[4], u4.y - wh[5]);
      } else {
        *reinterpret_cast<__half2*>(s_vnew + r0 * 16 + c0) = z2;
        *reinterpret_cast<__half2*>(s_vnew + r0 * 16 + c4) = z2;
      }
      if (r1 < valid_t) {
        float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(s_uv + r1 * 16 + c0));
        float2 u4 = __half22float2(*reinterpret_cast<const __half2*>(s_uv + r1 * 16 + c4));
        *reinterpret_cast<__half2*>(s_vnew + r1 * 16 + c0) = __floats2half2_rn(u0.x - wh[2], u0.y - wh[3]);
        *reinterpret_cast<__half2*>(s_vnew + r1 * 16 + c4) = __floats2half2_rn(u4.x - wh[6], u4.y - wh[7]);
      } else {
        *reinterpret_cast<__half2*>(s_vnew + r1 * 16 + c0) = z2;
        *reinterpret_cast<__half2*>(s_vnew + r1 * 16 + c4) = z2;
      }
    }

    // 5. Scale K by precomputed s_kscale[r] (no per-thread expf!) and write to s_k[64, 144]
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = tid + step * 256;
      int r = idx >> 4;
      int c8 = idx & 15;
      if (r < valid_t) {
        __half2 sc2 = __float2half2_rn(__expf(g_last - s_g[r]));
        __half2* h2 = reinterpret_cast<__half2*>(&k_regs[step]);
#pragma unroll
        for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      }
      *reinterpret_cast<uint4*>(s_k + r * 144 + c8 * 8) = k_regs[step];
    }
    __syncthreads();  // Barrier #2: s_vnew, s_k ready; s_w, s_uv, s_g, s_h free!

    // 6. Coalesced 128-bit store of s_vnew -> v_new_out
    if (tid < 128) {
      int r = tid >> 1;
      int c8 = tid & 1;
      if (r < valid_t) {
        *reinterpret_cast<uint4*>(v_new_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vb * 16 + c8 * 8) =
            *reinterpret_cast<const uint4*>(s_vnew + r * 16 + c8 * 8);
      }
    }

    // 7. Prefetch NEXT chunk W, U, g into registers (overlaps with H update!)
    const bool has_next = (lc + 1) < num_c;
    uint4 nw_regs[4];
    uint4 nu_reg = make_uint4(0, 0, 0, 0);
    float ng_reg = 0.0f;
    if (has_next) {
      const int nt0 = t0 + kPrefillBT;
      const int nvalid = min(kPrefillBT, eos - nt0);
      if (tid < kPrefillBT) ng_reg = (tid < nvalid) ? __ldg(g_cumsum + (nt0 + tid) * Hv + hv) : 0.0f;
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 256;
        int r = idx >> 4;
        int c8 = idx & 15;
        nw_regs[step] = (r < nvalid)
            ? __ldg(reinterpret_cast<const uint4*>(W_in + (static_cast<int64_t>(nt0 + r) * Hv + hv) * 128) + c8)
            : make_uint4(0, 0, 0, 0);
      }
      if (tid < 128) {
        int ur = tid >> 1;
        int uc8 = tid & 1;
        nu_reg = (ur < nvalid)
            ? __ldg(reinterpret_cast<const uint4*>(U_in + (static_cast<int64_t>(nt0 + ur) * Hv + hv) * 128 + vb * 16) + uc8)
            : make_uint4(0, 0, 0, 0);
      }
    }

    // 8. H_new[16, 128] = decay * H + V_new^T[16, 64] @ K_scaled[64, 128] via hmma.884.col.row!
    const float decay = __expf(g_last);
#pragma unroll
    for (int i = 0; i < 8; ++i) h_reg[i] *= decay;

    const int v_col = qp_m * 8 + hi16 * 4;
    const int k_col = warp * 16 + qp_n * 8 + hi16 * 4;
#pragma unroll
    for (int tt = 0; tt < kPrefillBT; tt += 4) {
      uint2 va = *reinterpret_cast<const uint2*>(s_vnew + (tt + t4) * 16 + v_col);
      uint2 kb = *reinterpret_cast<const uint2*>(s_k + (tt + t4) * 144 + k_col);
      SM70_GDN_HMMA_CR(h_reg, va.x, va.y, kb.x, kb.y);
    }

    // 9. Store prefetched next chunk into s_w, s_uv, s_g (synced at next Barrier #1!)
    if (has_next) {
      if (tid < kPrefillBT) s_g[tid] = ng_reg;
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        int idx = tid + step * 256;
        int r = idx >> 4;
        int c8 = idx & 15;
        *reinterpret_cast<uint4*>(s_w + r * 136 + c8 * 8) = nw_regs[step];
      }
      if (tid < 128) {
        int ur = tid >> 1;
        int uc8 = tid & 1;
        *reinterpret_cast<uint4*>(s_uv + ur * 16 + uc8 * 8) = nu_reg;
      }
    }
  }

  // Epilogue: write final H[16, 128] to ssm_state_raw[slot, hv, vb*16..+15, 0..127]
  if constexpr (STATE_FP32) {
    float* sp = reinterpret_cast<float*>(ssm_state_raw) + st_off;
    *reinterpret_cast<float2*>(sp + hv0 * 128 + hk0) = make_float2(h_reg[0], h_reg[1]);
    *reinterpret_cast<float2*>(sp + hv1 * 128 + hk0) = make_float2(h_reg[2], h_reg[3]);
    *reinterpret_cast<float2*>(sp + hv0 * 128 + hk4) = make_float2(h_reg[4], h_reg[5]);
    *reinterpret_cast<float2*>(sp + hv1 * 128 + hk4) = make_float2(h_reg[6], h_reg[7]);
  } else {
    *reinterpret_cast<__half2*>(s_h + hv0 * 136 + hk0) = __floats2half2_rn(h_reg[0], h_reg[1]);
    *reinterpret_cast<__half2*>(s_h + hv1 * 136 + hk0) = __floats2half2_rn(h_reg[2], h_reg[3]);
    *reinterpret_cast<__half2*>(s_h + hv0 * 136 + hk4) = __floats2half2_rn(h_reg[4], h_reg[5]);
    *reinterpret_cast<__half2*>(s_h + hv1 * 136 + hk4) = __floats2half2_rn(h_reg[6], h_reg[7]);
    __syncthreads();
    __half* sp = reinterpret_cast<__half*>(ssm_state_raw) + st_off;
    int r = tid >> 4;
    int c8 = tid & 15;
    *reinterpret_cast<uint4*>(sp + r * 128 + c8 * 8) = *reinterpret_cast<const uint4*>(s_h + r * 136 + c8 * 8);
  }
}

// ----------------------------------------------------------------------------
// Kernel 3: gdn_hmma_chunk_fwd_o_kernel (256t = 8 warps, FUSED vh=0+1!)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
gdn_hmma_chunk_fwd_o_kernel(
    const __half* __restrict__ Q_in,
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_new,
    const __half* __restrict__ h_vk_in,  // [num_c, Hv, V=128, K=128]
    const float* __restrict__ g_cumsum,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ state_idx,
    __half* __restrict__ O_out,
    float scale, int Hg, int Hv) {
  const int cid = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv / (Hv / Hg);

  const int seq_id = chunk_idx[cid * 2];
  const int loc_c = chunk_idx[cid * 2 + 1];
  const int bos = cu_seqlens[seq_id];
  const int eos = cu_seqlens[seq_id + 1];
  const int t0 = bos + loc_c * kPrefillBT;
  const int valid_t = min(kPrefillBT, eos - t0);
  if (valid_t <= 0) return;

  const int tid = threadIdx.x;
  if (state_idx[seq_id] < 0) {
    for (int idx = tid; idx < valid_t * 16; idx += 256) {
      int r = idx >> 4;
      int c8 = idx & 15;
      *reinterpret_cast<uint4*>(O_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + c8 * 8) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3
  const int wn = warp & 1;   // 0..1
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp >> 1;
  const int qp_n = qp & 1;
  const int hi16 = (lane >> 4) & 1;
  const int t4 = lane & 3;
  const int rA = (hi16 << 2) | t4;
  const int lr0 = (hi16 << 2) | (lane & 1);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;
  const int lc4 = lc0 + 4;

  // SMEM: 17408 + 17408 + 9216 + 256 = 44,288 B (<= 48 KB -> 2 CTAs/SM = 16 warps/SM!)
  __shared__ __align__(16) __half s_q[kPrefillBT * 136];
  __shared__ __align__(16) union {
    __half k[kPrefillBT * 136];
    __half h[64 * 136];
    __half v[kPrefillBT * 80];
    __half o[kPrefillBT * 64];
  } s_buf;
  __shared__ __align__(16) __half s_a[kPrefillBT * 72];
  __shared__ float s_g[kPrefillBT];

  if (tid < kPrefillBT) s_g[tid] = (tid < valid_t) ? __ldg(g_cumsum + (t0 + tid) * Hv + hv) : 0.0f;

#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
    if (r < valid_t) {
      qv = __ldg(reinterpret_cast<const uint4*>(Q_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8);
      kv = __ldg(reinterpret_cast<const uint4*>(K_in + (static_cast<int64_t>(t0 + r) * Hg + hq) * 128) + c8);
    }
    *reinterpret_cast<uint4*>(s_q + r * 136 + c8 * 8) = qv;
    *reinterpret_cast<uint4*>(s_buf.k + r * 136 + c8 * 8) = kv;
  }
  __syncthreads();

  // Phase 1: Causal S = Q @ K^T * scale * exp(g[r] - g[c]) -> s_a[64, 72]
  const int rr0 = wm * 16 + qp_m * 8 + lr0;
  const int rr1 = wm * 16 + qp_m * 8 + lr1;
  {
    const float gr0 = s_g[rr0];
    const float gr1 = s_g[rr1];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int bc = wn * 32 + nt * 16;
      const int c0 = bc + qp_n * 8 + lc0;
      const int c4 = bc + qp_n * 8 + lc4;
      if (wm * 16 + 15 >= bc) {
        float sc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const __half* a_ptr = s_q + (wm * 16 + qp_m * 8 + rA) * 136;
        const __half* b_ptr = s_buf.k + (bc + qp_n * 8 + rA) * 136;
#pragma unroll
        for (int kk = 0; kk < kPrefillK; kk += 8) {
          uint4 qa = *reinterpret_cast<const uint4*>(a_ptr + kk);
          uint4 kb = *reinterpret_cast<const uint4*>(b_ptr + kk);
          const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
          const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
          SM70_GDN_HMMA_RC(sc, A[0], A[1], B[0], B[1]);
          SM70_GDN_HMMA_RC(sc, A[2], A[3], B[2], B[3]);
        }
        float v00 = (rr0 < valid_t && c0     <= rr0) ? sc[0] * scale * __expf(gr0 - s_g[c0    ]) : 0.f;
        float v01 = (rr0 < valid_t && c0 + 1 <= rr0) ? sc[1] * scale * __expf(gr0 - s_g[c0 + 1]) : 0.f;
        float v10 = (rr1 < valid_t && c0     <= rr1) ? sc[2] * scale * __expf(gr1 - s_g[c0    ]) : 0.f;
        float v11 = (rr1 < valid_t && c0 + 1 <= rr1) ? sc[3] * scale * __expf(gr1 - s_g[c0 + 1]) : 0.f;
        float v04 = (rr0 < valid_t && c4     <= rr0) ? sc[4] * scale * __expf(gr0 - s_g[c4    ]) : 0.f;
        float v05 = (rr0 < valid_t && c4 + 1 <= rr0) ? sc[5] * scale * __expf(gr0 - s_g[c4 + 1]) : 0.f;
        float v14 = (rr1 < valid_t && c4     <= rr1) ? sc[6] * scale * __expf(gr1 - s_g[c4    ]) : 0.f;
        float v15 = (rr1 < valid_t && c4 + 1 <= rr1) ? sc[7] * scale * __expf(gr1 - s_g[c4 + 1]) : 0.f;
        *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c0) = __floats2half2_rn(v00, v01);
        *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c0) = __floats2half2_rn(v10, v11);
        *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c4) = __floats2half2_rn(v04, v05);
        *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c4) = __floats2half2_rn(v14, v15);
      } else {
        const __half2 z2 = __float2half2_rn(0.0f);
        *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c0) = z2;
        *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c0) = z2;
        *reinterpret_cast<__half2*>(s_a + rr0 * 72 + c4) = z2;
        *reinterpret_cast<__half2*>(s_a + rr1 * 72 + c4) = z2;
      }
    }
  }
  __syncthreads();

  // Precompute qscale[64] in s_g (s_g no longer needed after Phase 1!)
  if (tid < kPrefillBT) s_g[tid] = (tid < valid_t) ? (scale * __expf(s_g[tid])) : 0.0f;
  __syncthreads();
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    int idx = tid + step * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    if (r < valid_t) {
      __half2 sc2 = __float2half2_rn(s_g[r]);
      uint4 raw = *reinterpret_cast<const uint4*>(s_q + r * 136 + c8 * 8);
      __half2* h2 = reinterpret_cast<__half2*>(&raw);
#pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc2);
      *reinterpret_cast<uint4*>(s_q + r * 136 + c8 * 8) = raw;
    }
  }

  const int k_lim = (wm + 1) * 16;
  const __half* h_base = h_vk_in + (static_cast<int64_t>(cid) * Hv + hv) * kPrefillV * kPrefillK;

#pragma unroll
  for (int vh = 0; vh < 2; ++vh) {
    const __half* h_src = h_base + vh * 64 * kPrefillK;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = tid + step * 256;
      int vr = idx >> 4;
      int c8 = idx & 15;
      *reinterpret_cast<uint4*>(s_buf.h + vr * 136 + c8 * 8) =
          __ldg(reinterpret_cast<const uint4*>(h_src + vr * 128) + c8);
    }
    __syncthreads();

    // Prefetch V_new for this vh into 2 uint4 regs/thread BEFORE Q@H so HBM latency overlaps!
    uint4 v_regs[2];
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 256;
      int r = idx >> 3;
      int c8 = idx & 7;
      v_regs[step] = (r < valid_t)
          ? __ldg(reinterpret_cast<const uint4*>(V_new + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vh * 64) + c8)
          : make_uint4(0, 0, 0, 0);
    }

    float o_acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[j][i] = 0.f;

    const __half* q_ptr = s_q + (wm * 16 + qp_m * 8 + rA) * 136;
    const __half* h_ptr0 = s_buf.h + (wn * 32 + qp_n * 8 + rA) * 136;
    const __half* h_ptr1 = s_buf.h + (wn * 32 + 16 + qp_n * 8 + rA) * 136;
#pragma unroll
    for (int kk = 0; kk < kPrefillK; kk += 8) {
      uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + kk);
      uint4 hb0 = *reinterpret_cast<const uint4*>(h_ptr0 + kk);
      uint4 hb1 = *reinterpret_cast<const uint4*>(h_ptr1 + kk);
      const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
      const unsigned* B0 = reinterpret_cast<const unsigned*>(&hb0);
      const unsigned* B1 = reinterpret_cast<const unsigned*>(&hb1);
      SM70_GDN_HMMA_RC(o_acc[0], A[0], A[1], B0[0], B0[1]);
      SM70_GDN_HMMA_RC(o_acc[1], A[0], A[1], B1[0], B1[1]);
      SM70_GDN_HMMA_RC(o_acc[0], A[2], A[3], B0[2], B0[3]);
      SM70_GDN_HMMA_RC(o_acc[1], A[2], A[3], B1[2], B1[3]);
    }
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 256;
      int r = idx >> 3;
      int c8 = idx & 7;
      *reinterpret_cast<uint4*>(s_buf.v + r * 80 + c8 * 8) = v_regs[step];
    }
    __syncthreads();

    const __half* a_ptr = s_a + (wm * 16 + qp_m * 8 + rA) * 72;
    const int v_col0 = wn * 32 + qp_n * 8 + hi16 * 4;
    const int v_col1 = v_col0 + 16;
    for (int kk = 0; kk < k_lim; kk += 8) {
      uint4 pa = *reinterpret_cast<const uint4*>(a_ptr + kk);
      const unsigned* A = reinterpret_cast<const unsigned*>(&pa);
      uint2 v00 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + t4) * 80 + v_col0);
      uint2 v01 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + t4) * 80 + v_col1);
      uint2 v10 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + 4 + t4) * 80 + v_col0);
      uint2 v11 = *reinterpret_cast<const uint2*>(s_buf.v + (kk + 4 + t4) * 80 + v_col1);
      SM70_GDN_HMMA_RR(o_acc[0], A[0], A[1], v00.x, v00.y);
      SM70_GDN_HMMA_RR(o_acc[1], A[0], A[1], v01.x, v01.y);
      SM70_GDN_HMMA_RR(o_acc[0], A[2], A[3], v10.x, v10.y);
      SM70_GDN_HMMA_RR(o_acc[1], A[2], A[3], v11.x, v11.y);
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = wn * 32 + j * 16 + qp_n * 8 + lc0;
      const int c4 = c0 + 4;
      *reinterpret_cast<__half2*>(s_buf.o + rr0 * 64 + c0) = __floats2half2_rn(o_acc[j][0], o_acc[j][1]);
      *reinterpret_cast<__half2*>(s_buf.o + rr1 * 64 + c0) = __floats2half2_rn(o_acc[j][2], o_acc[j][3]);
      *reinterpret_cast<__half2*>(s_buf.o + rr0 * 64 + c4) = __floats2half2_rn(o_acc[j][4], o_acc[j][5]);
      *reinterpret_cast<__half2*>(s_buf.o + rr1 * 64 + c4) = __floats2half2_rn(o_acc[j][6], o_acc[j][7]);
    }
    __syncwarp();
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = lane + step * 32;
      int r = wm * 16 + (idx >> 2);
      int c8 = wn * 4 + (idx & 3);
      if (r < valid_t) {
        *reinterpret_cast<uint4*>(O_out + (static_cast<int64_t>(t0 + r) * Hv + hv) * 128 + vh * 64 + c8 * 8) =
            *reinterpret_cast<const uint4*>(s_buf.o + r * 64 + c8 * 8);
      }
    }
    if (vh == 0) __syncthreads();
  }
}

void hmma_prefill(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor g_cumsum, torch::Tensor beta, torch::Tensor ssm_state,
    torch::Tensor state_idx, torch::Tensor cu_seqlens, torch::Tensor chunk_idx, torch::Tensor chunk_off,
    torch::Tensor w_buf, torch::Tensor u_buf, torch::Tensor h_vk_buf, torch::Tensor vnew_buf,
    torch::Tensor out,
    double scale, bool packed_v) {
  const int num_c = static_cast<int>(chunk_idx.size(0));
  const int N_seq = static_cast<int>(state_idx.size(0));
  if (num_c == 0 || N_seq == 0) return;
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int Hg = static_cast<int>(q.size(2));
  const int Hv = static_cast<int>(ssm_state.size(1));
  const int v_row_stride = packed_v ? static_cast<int>(v.size(1)) : (Hv * 128);
  const int v_head_off = packed_v ? (2 * Hg * 128) : 0;

  gdn_hmma_kkt_inv_recompute_wu_kernel<<<dim3(num_c, Hv), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      g_cumsum.data_ptr<float>(),
      beta.data_ptr<float>(),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      state_idx.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(w_buf.data_ptr()),
      reinterpret_cast<__half*>(u_buf.data_ptr()),
      Hg, Hv, v_row_stride, v_head_off);

  const bool state_fp32 = (ssm_state.scalar_type() == at::kFloat);
  if (state_fp32) {
    gdn_hmma_chunk_fwd_h_kernel<true><<<dim3(8, Hv, N_seq), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(w_buf.data_ptr()),
        reinterpret_cast<const __half*>(u_buf.data_ptr()),
        g_cumsum.data_ptr<float>(),
        ssm_state.data_ptr(),
        state_idx.data_ptr<int32_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        chunk_off.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(h_vk_buf.data_ptr()),
        reinterpret_cast<__half*>(vnew_buf.data_ptr()),
        Hg, Hv);
  } else {
    gdn_hmma_chunk_fwd_h_kernel<false><<<dim3(8, Hv, N_seq), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(w_buf.data_ptr()),
        reinterpret_cast<const __half*>(u_buf.data_ptr()),
        g_cumsum.data_ptr<float>(),
        ssm_state.data_ptr(),
        state_idx.data_ptr<int32_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        chunk_off.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(h_vk_buf.data_ptr()),
        reinterpret_cast<__half*>(vnew_buf.data_ptr()),
        Hg, Hv);
  }

  gdn_hmma_chunk_fwd_o_kernel<<<dim3(num_c, Hv), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(vnew_buf.data_ptr()),
      reinterpret_cast<const __half*>(h_vk_buf.data_ptr()),
      g_cumsum.data_ptr<float>(),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      state_idx.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(out.data_ptr()),
      static_cast<float>(scale), Hg, Hv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ----------------------------------------------------------------------------
// Native SM70 Strided RMSNormGated (D=128, FP16, norm_before_gate=True)
//   Supports both FP16 and FP32 norm weights and both SiLU/Swish and Sigmoid gating.
//   Reads z directly from merged_out[:, z_off : z_off + Hv*128] (arbitrary row stride)
//   eliminating both split_gdn_qkvzba and 30x aten::copy_[[T, Hv, 128]]!
// ----------------------------------------------------------------------------
template <typename WeightT, bool kUseSigmoid>
__global__ void __launch_bounds__(256, 4)
gdn_rmsnorm_gated_strided_f16_kernel(
    const __half* __restrict__ X,   // [T, Hv, 128] contiguous
    const __half* __restrict__ Z,   // [T, Hv*128] strided with z_tok_stride
    const WeightT* __restrict__ W,  // [128] contiguous (FP16 or FP32)
    __half* __restrict__ Y,         // [T, Hv, 128] contiguous
    int T_tot, int Hv, int64_t z_tok_stride, float eps) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_id = blockIdx.x * 8 + warp;
  const int total_rows = T_tot * Hv;
  if (row_id >= total_rows) return;

  const int tok = row_id / Hv;
  const int hv = row_id - tok * Hv;
  const int64_t x_off = static_cast<int64_t>(row_id) * 128 + lane * 4;
  const int64_t z_off = static_cast<int64_t>(tok) * z_tok_stride + hv * 128 + lane * 4;

  uint2 xr = __ldg(reinterpret_cast<const uint2*>(X + x_off));
  uint2 zr = __ldg(reinterpret_cast<const uint2*>(Z + z_off));
  const __half2* xh = reinterpret_cast<const __half2*>(&xr);
  const __half2* zh = reinterpret_cast<const __half2*>(&zr);

  float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]);
  float2 z0 = __half22float2(zh[0]), z1 = __half22float2(zh[1]);
  float2 w0, w1;
  if constexpr (std::is_same<WeightT, __half>::value) {
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(W + lane * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    w0 = __half22float2(wh[0]);
    w1 = __half22float2(wh[1]);
  } else {
    float4 wr = __ldg(reinterpret_cast<const float4*>(W + lane * 4));
    w0 = make_float2(wr.x, wr.y);
    w1 = make_float2(wr.z, wr.w);
  }

  float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);

  auto gate_fn = [](float v) -> float {
    float sig = 1.0f / (1.0f + __expf(-v));
    return kUseSigmoid ? sig : (v * sig);
  };
  float y0 = (x0.x * rstd * w0.x) * gate_fn(z0.x);
  float y1 = (x0.y * rstd * w0.y) * gate_fn(z0.y);
  float y2 = (x1.x * rstd * w1.x) * gate_fn(z1.x);
  float y3 = (x1.y * rstd * w1.y) * gate_fn(z1.y);

  uint2 yr;
  __half2* yh = reinterpret_cast<__half2*>(&yr);
  yh[0] = __floats2half2_rn(y0, y1);
  yh[1] = __floats2half2_rn(y2, y3);
  *reinterpret_cast<uint2*>(Y + x_off) = yr;
}

void rmsnorm_gated_strided(
    torch::Tensor x, torch::Tensor z, torch::Tensor w, torch::Tensor y,
    int Hv, double eps, bool use_sigmoid = false) {
  const int T_tot = static_cast<int>(z.size(0));
  if (T_tot == 0) return;
  c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t z_tok_stride = z.stride(0);
  const int total_rows = T_tot * Hv;
  const int blocks = (total_rows + 7) / 8;
  const bool w_is_f32 = (w.scalar_type() == torch::kFloat32);
  if (w_is_f32) {
    if (use_sigmoid) {
      gdn_rmsnorm_gated_strided_f16_kernel<float, true><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()),
          reinterpret_cast<const __half*>(z.data_ptr()),
          w.data_ptr<float>(),
          reinterpret_cast<__half*>(y.data_ptr()),
          T_tot, Hv, z_tok_stride, static_cast<float>(eps));
    } else {
      gdn_rmsnorm_gated_strided_f16_kernel<float, false><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()),
          reinterpret_cast<const __half*>(z.data_ptr()),
          w.data_ptr<float>(),
          reinterpret_cast<__half*>(y.data_ptr()),
          T_tot, Hv, z_tok_stride, static_cast<float>(eps));
    }
  } else {
    if (use_sigmoid) {
      gdn_rmsnorm_gated_strided_f16_kernel<__half, true><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()),
          reinterpret_cast<const __half*>(z.data_ptr()),
          reinterpret_cast<const __half*>(w.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          T_tot, Hv, z_tok_stride, static_cast<float>(eps));
    } else {
      gdn_rmsnorm_gated_strided_f16_kernel<__half, false><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()),
          reinterpret_cast<const __half*>(z.data_ptr()),
          reinterpret_cast<const __half*>(w.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          T_tot, Hv, z_tok_stride, static_cast<float>(eps));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ----------------------------------------------------------------------------
// Native SM70 Fused Strided Q+K GemmaRMSNorm directly from QKV projection (D=256)
//   Reads interleaved [q_h, gate_h] and k_hk directly from qkv [T, row_stride],
//   writing contiguous q_out [T, Hq*256] and k_out [T, Hkv*256] in one pass!
//   Eliminates 10x aten::copy_[[T, Hq, 256]] for q + fuses q_norm & k_norm!
// ----------------------------------------------------------------------------
template <typename WeightT>
__global__ void __launch_bounds__(256, 4)
qsa_qkv_strided_gemma_rmsnorm_d256_kernel(
    const __half* __restrict__ qkv,   // [T, row_stride]
    const WeightT* __restrict__ qw,   // [256]
    const WeightT* __restrict__ kw,   // [256]
    __half* __restrict__ q_out,       // [T, Hq * 256]
    __half* __restrict__ k_out,       // [T, Hkv * 256]
    int T_tot, int Hq, int Hkv, int64_t row_stride, float eps) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int H_tot = Hq + Hkv;
  const int row_id = blockIdx.x * 8 + warp;
  if (row_id >= T_tot * H_tot) return;

  const int tok = row_id / H_tot;
  const int h = row_id - tok * H_tot;
  const bool is_q = (h < Hq);
  const int64_t src_off =
      static_cast<int64_t>(tok) * row_stride +
      (is_q ? (static_cast<int64_t>(h) * 512)
            : (static_cast<int64_t>(Hq) * 512 + static_cast<int64_t>(h - Hq) * 256)) +
      lane * 8;
  const WeightT* w_ptr = is_q ? qw : kw;

  uint4 xr = __ldg(reinterpret_cast<const uint4*>(qkv + src_off));
  const __half2* xh = reinterpret_cast<const __half2*>(&xr);
  float2 x0 = __half22float2(xh[0]);
  float2 x1 = __half22float2(xh[1]);
  float2 x2 = __half22float2(xh[2]);
  float2 x3 = __half22float2(xh[3]);

  float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y +
             x2.x * x2.x + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  const float rstd = rsqrtf(ss * (1.0f / 256.0f) + eps);

  float2 w0, w1, w2, w3;
  if constexpr (std::is_same<WeightT, __half>::value) {
    uint4 wr = __ldg(reinterpret_cast<const uint4*>(w_ptr + lane * 8));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    w0 = __half22float2(wh[0]);
    w1 = __half22float2(wh[1]);
    w2 = __half22float2(wh[2]);
    w3 = __half22float2(wh[3]);
  } else {
    float4 wa = __ldg(reinterpret_cast<const float4*>(w_ptr + lane * 8));
    float4 wb = __ldg(reinterpret_cast<const float4*>(w_ptr + lane * 8 + 4));
    w0 = make_float2(wa.x, wa.y);
    w1 = make_float2(wa.z, wa.w);
    w2 = make_float2(wb.x, wb.y);
    w3 = make_float2(wb.z, wb.w);
  }

  uint4 yr;
  __half2* yh = reinterpret_cast<__half2*>(&yr);
  yh[0] = __floats2half2_rn(x0.x * rstd * (1.0f + w0.x), x0.y * rstd * (1.0f + w0.y));
  yh[1] = __floats2half2_rn(x1.x * rstd * (1.0f + w1.x), x1.y * rstd * (1.0f + w1.y));
  yh[2] = __floats2half2_rn(x2.x * rstd * (1.0f + w2.x), x2.y * rstd * (1.0f + w2.y));
  yh[3] = __floats2half2_rn(x3.x * rstd * (1.0f + w3.x), x3.y * rstd * (1.0f + w3.y));

  if (is_q) {
    const int64_t dst_off =
        (static_cast<int64_t>(tok) * Hq + h) * 256 + lane * 8;
    *reinterpret_cast<uint4*>(q_out + dst_off) = yr;
  } else {
    const int64_t dst_off =
        (static_cast<int64_t>(tok) * Hkv + (h - Hq)) * 256 + lane * 8;
    *reinterpret_cast<uint4*>(k_out + dst_off) = yr;
  }
}

void qsa_qkv_strided_gemma_rmsnorm(
    torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw,
    torch::Tensor q_out, torch::Tensor k_out,
    int Hq, int Hkv, double eps) {
  const int T_tot = static_cast<int>(qkv.size(0));
  if (T_tot == 0) return;
  c10::cuda::CUDAGuard guard(qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t row_stride = qkv.stride(0);
  const int total_rows = T_tot * (Hq + Hkv);
  const int blocks = (total_rows + 7) / 8;
  if (qw.scalar_type() == torch::kFloat32) {
    qsa_qkv_strided_gemma_rmsnorm_d256_kernel<float><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr()),
        qw.data_ptr<float>(),
        kw.data_ptr<float>(),
        reinterpret_cast<__half*>(q_out.data_ptr()),
        reinterpret_cast<__half*>(k_out.data_ptr()),
        T_tot, Hq, Hkv, row_stride, static_cast<float>(eps));
  } else {
    qsa_qkv_strided_gemma_rmsnorm_d256_kernel<__half><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr()),
        reinterpret_cast<const __half*>(qw.data_ptr()),
        reinterpret_cast<const __half*>(kw.data_ptr()),
        reinterpret_cast<__half*>(q_out.data_ptr()),
        reinterpret_cast<__half*>(k_out.data_ptr()),
        T_tot, Hq, Hkv, row_stride, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// Native vectorized CUDA mamba_state_scatter_with_mask (zero Triton Python overhead!)
// Copies dst[l, dst_indices[r], :] = src[l, r, step_indices[r], :] for step >= 0.
// ============================================================================
__global__ void mamba_state_scatter_u4_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ dst_indices,
    const int32_t* __restrict__ step_indices,
    int64_t row_u4,
    int64_t src_layer_bytes,
    int64_t src_req_bytes,
    int64_t src_step_bytes,
    int64_t dst_layer_bytes,
    int64_t dst_req_bytes,
    int64_t src_req_size,
    int64_t src_step_size,
    int64_t dst_req_size,
    int64_t u4_per_cta) {
  const int64_t req = blockIdx.x;
  const int64_t layer = blockIdx.y;
  const int64_t blk = blockIdx.z;
  const int64_t step_idx = static_cast<int64_t>(step_indices[req]);
  if (step_idx < 0 || step_idx >= src_step_size || req >= src_req_size) return;
  const int64_t dst_idx = static_cast<int64_t>(dst_indices[req]);
  if (dst_idx < 0 || dst_idx >= dst_req_size) return;

  const uint4* s_ptr = reinterpret_cast<const uint4*>(
      src + layer * src_layer_bytes + req * src_req_bytes + step_idx * src_step_bytes);
  uint4* d_ptr = reinterpret_cast<uint4*>(
      dst + layer * dst_layer_bytes + dst_idx * dst_req_bytes);

  const int64_t start = blk * u4_per_cta;
  const int64_t end = (start + u4_per_cta < row_u4) ? (start + u4_per_cta) : row_u4;
  for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
    d_ptr[i] = __ldg(s_ptr + i);
  }
}

void mamba_state_scatter_with_mask(
    torch::Tensor dst,
    torch::Tensor src,
    torch::Tensor dst_indices_raw,
    torch::Tensor step_indices_raw) {
  const int64_t total_requests = step_indices_raw.size(0);
  if (total_requests == 0) return;
  const int64_t num_layers = dst.size(0);
  const int64_t dst_req_size = dst.size(1);
  const int64_t src_req_size = src.size(1);
  const int64_t src_step_size = src.size(2);
  const int64_t elem_size = dst.element_size();
  const int64_t elem_per_entry = dst.numel() / (num_layers * dst_req_size);
  const int64_t row_bytes = elem_per_entry * elem_size;
  TORCH_CHECK(row_bytes % 16 == 0, "mamba_state_scatter_with_mask requires 16-byte aligned rows");

  auto dst_idx = (dst_indices_raw.scalar_type() == torch::kInt32 && dst_indices_raw.is_contiguous())
                     ? dst_indices_raw
                     : dst_indices_raw.to(torch::kInt32).contiguous();
  auto step_idx = (step_indices_raw.scalar_type() == torch::kInt32 && step_indices_raw.is_contiguous())
                      ? step_indices_raw
                      : step_indices_raw.to(torch::kInt32).contiguous();

  c10::cuda::CUDAGuard guard(dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t row_u4 = row_bytes >> 4;
  // Target 1024 uint4 (16 KB) per CTA for large SSM states, or 1 CTA/entry for small conv states
  const int64_t u4_per_cta = (row_u4 >= 2048) ? 1024 : row_u4;
  const int64_t num_blks = (row_u4 + u4_per_cta - 1) / u4_per_cta;
  dim3 grid(static_cast<unsigned int>(total_requests),
            static_cast<unsigned int>(num_layers),
            static_cast<unsigned int>(num_blks));
  const int threads = (u4_per_cta >= 256) ? 256 : 128;
  mamba_state_scatter_u4_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src.data_ptr()),
      reinterpret_cast<uint8_t*>(dst.data_ptr()),
      dst_idx.data_ptr<int32_t>(),
      step_idx.data_ptr<int32_t>(),
      row_u4,
      src.stride(0) * elem_size,
      src.stride(1) * elem_size,
      src.stride(2) * elem_size,
      dst.stride(0) * elem_size,
      dst.stride(1) * elem_size,
      src_req_size,
      src_step_size,
      dst_req_size,
      u4_per_cta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}



// ============================================================================
// Wave 3b: Single-launch fused Mamba state scatter (SSM + Conv + Optional Track
//          + inline commit_lens / track_interval index computation).
// ============================================================================
__global__ void __launch_bounds__(256, 4)
mamba_state_scatter_all_u4_kernel(
    const uint8_t* __restrict__ ssm_src,
    uint8_t* __restrict__ ssm_dst,
    const uint8_t* __restrict__ conv_src,
    uint8_t* __restrict__ conv_dst,
    const void* __restrict__ state_indices,
    const void* __restrict__ step_or_commit,
    const void* __restrict__ track_indices,
    const void* __restrict__ track_step_or_pre,
    int64_t mamba_track_interval,
    int64_t ssm_row_u4,
    int64_t conv_row_u4,
    int64_t ssm_src_l, int64_t ssm_src_r, int64_t ssm_src_s,
    int64_t ssm_dst_l, int64_t ssm_dst_r,
    int64_t conv_src_l, int64_t conv_src_r, int64_t conv_src_s,
    int64_t conv_dst_l, int64_t conv_dst_r,
    int64_t src_req_size,
    int64_t src_step_size,
    int64_t dst_req_size,
    int64_t ssm_blks,
    int64_t u4_per_cta,
    bool state_i64,
    bool step_i64,
    bool track_idx_i64,
    bool track_step_i64,
    bool from_commit_lens) {
  const int64_t req = blockIdx.x;
  const int64_t layer = blockIdx.y;
  const int64_t blk = blockIdx.z;
  if (req >= src_req_size) return;

  int64_t step_idx;
  int64_t track_step = -1;
  int64_t track_dst = -1;

  if (from_commit_lens) {
    const int64_t cl = load_idx_any(step_or_commit, req, step_i64);
    step_idx = cl - 1;
    if (track_indices != nullptr && track_step_or_pre != nullptr && mamba_track_interval > 0) {
      const int64_t pre = load_idx_any(track_step_or_pre, req, track_step_i64);
      const int64_t post = pre + cl;
      const int64_t q_pre = pre / mamba_track_interval;
      const int64_t q_post = post / mamba_track_interval;
      if (q_pre != q_post) {
        const int64_t track_pt = q_post * mamba_track_interval;
        int64_t ith = track_pt - pre - 1;
        if (ith < 0) ith = 0;
        if (ith < cl) {
          track_step = ith;
          track_dst = load_idx_any(track_indices, req, track_idx_i64);
        }
      }
    }
  } else {
    step_idx = load_idx_any(step_or_commit, req, step_i64);
    if (track_indices != nullptr && track_step_or_pre != nullptr) {
      track_step = load_idx_any(track_step_or_pre, req, track_step_i64);
      if (track_step >= 0) {
        track_dst = load_idx_any(track_indices, req, track_idx_i64);
      }
    }
  }

  const int64_t dst_idx = load_idx_any(state_indices, req, state_i64);
  const bool do_main = (step_idx >= 0 && step_idx < src_step_size && dst_idx >= 0 && dst_idx < dst_req_size);
  const bool do_track = (track_step >= 0 && track_step < src_step_size && track_dst >= 0 && track_dst < dst_req_size);
  if (!do_main && !do_track) return;

  const bool is_ssm = (blk < ssm_blks);
  const uint8_t* src_base = is_ssm ? ssm_src : conv_src;
  uint8_t* dst_base = is_ssm ? ssm_dst : conv_dst;
  const int64_t src_l = is_ssm ? ssm_src_l : conv_src_l;
  const int64_t src_r = is_ssm ? ssm_src_r : conv_src_r;
  const int64_t src_s = is_ssm ? ssm_src_s : conv_src_s;
  const int64_t dst_l = is_ssm ? ssm_dst_l : conv_dst_l;
  const int64_t dst_r = is_ssm ? ssm_dst_r : conv_dst_r;
  const int64_t row_u4 = is_ssm ? ssm_row_u4 : conv_row_u4;
  const int64_t local_blk = is_ssm ? blk : (blk - ssm_blks);

  const int64_t start = local_blk * u4_per_cta;
  const int64_t end = (start + u4_per_cta < row_u4) ? (start + u4_per_cta) : row_u4;

  const uint4* s_main = do_main
      ? reinterpret_cast<const uint4*>(src_base + layer * src_l + req * src_r + step_idx * src_s)
      : nullptr;
  uint4* d_main = do_main
      ? reinterpret_cast<uint4*>(dst_base + layer * dst_l + dst_idx * dst_r)
      : nullptr;
  const uint4* s_trk = do_track
      ? reinterpret_cast<const uint4*>(src_base + layer * src_l + req * src_r + track_step * src_s)
      : nullptr;
  uint4* d_trk = do_track
      ? reinterpret_cast<uint4*>(dst_base + layer * dst_l + track_dst * dst_r)
      : nullptr;

  if (do_main && !do_track) {
    int64_t i = start + threadIdx.x;
    for (; i + 3 * 256 < end; i += 4 * 256) {
      uint4 v0 = __ldg(s_main + i);
      uint4 v1 = __ldg(s_main + i + 256);
      uint4 v2 = __ldg(s_main + i + 512);
      uint4 v3 = __ldg(s_main + i + 768);
      st_cs_u4(d_main + i, v0);
      st_cs_u4(d_main + i + 256, v1);
      st_cs_u4(d_main + i + 512, v2);
      st_cs_u4(d_main + i + 768, v3);
    }
    for (; i < end; i += 256) {
      st_cs_u4(d_main + i, __ldg(s_main + i));
    }
  } else if (do_main && do_track && track_step == step_idx) {
    for (int64_t i = start + threadIdx.x; i < end; i += 256) {
      uint4 v = __ldg(s_main + i);
      st_cs_u4(d_main + i, v);
      st_cs_u4(d_trk + i, v);
    }
  } else {
    for (int64_t i = start + threadIdx.x; i < end; i += 256) {
      if (do_main) st_cs_u4(d_main + i, __ldg(s_main + i));
      if (do_track) st_cs_u4(d_trk + i, __ldg(s_trk + i));
    }
  }
}

void mamba_state_scatter_all(
    torch::Tensor ssm_dst,
    torch::Tensor ssm_src,
    torch::Tensor conv_dst,
    torch::Tensor conv_src,
    torch::Tensor state_indices,
    torch::Tensor step_or_commit,
    c10::optional<torch::Tensor> track_indices_opt,
    c10::optional<torch::Tensor> track_step_or_pre_opt,
    int64_t mamba_track_interval,
    bool from_commit_lens) {
  const int64_t total_requests = step_or_commit.size(0);
  if (total_requests == 0) return;
  const int64_t num_layers = ssm_dst.size(0);
  const int64_t dst_req_size = ssm_dst.size(1);
  const int64_t src_req_size = ssm_src.size(1);
  const int64_t src_step_size = ssm_src.size(2);

  const int64_t ssm_es = ssm_dst.element_size();
  const int64_t conv_es = conv_dst.element_size();
  const int64_t ssm_row_bytes = (ssm_dst.numel() / (num_layers * dst_req_size)) * ssm_es;
  const int64_t conv_row_bytes = (conv_dst.numel() / (num_layers * dst_req_size)) * conv_es;
  TORCH_CHECK(ssm_row_bytes % 16 == 0 && conv_row_bytes % 16 == 0,
              "mamba_state_scatter_all requires 16-byte aligned rows");

  auto s_idx = state_indices.is_contiguous() ? state_indices : state_indices.contiguous();
  auto st_in = step_or_commit.is_contiguous() ? step_or_commit : step_or_commit.contiguous();
  torch::Tensor t_idx, t_st;
  const void* t_idx_ptr = nullptr;
  const void* t_st_ptr = nullptr;
  bool t_idx_i64 = false, t_st_i64 = false;
  if (track_indices_opt.has_value() && track_step_or_pre_opt.has_value()) {
    t_idx = track_indices_opt->is_contiguous() ? *track_indices_opt : track_indices_opt->contiguous();
    t_st = track_step_or_pre_opt->is_contiguous() ? *track_step_or_pre_opt : track_step_or_pre_opt->contiguous();
    t_idx_ptr = t_idx.data_ptr();
    t_st_ptr = t_st.data_ptr();
    t_idx_i64 = (t_idx.scalar_type() == torch::kInt64);
    t_st_i64 = (t_st.scalar_type() == torch::kInt64);
  }

  c10::cuda::CUDAGuard guard(ssm_dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t ssm_row_u4 = ssm_row_bytes >> 4;
  const int64_t conv_row_u4 = conv_row_bytes >> 4;
  const int64_t u4_per_cta = (total_requests * num_layers >= 240) ? 2048 : 1024;
  const int64_t ssm_blks = (ssm_row_u4 + u4_per_cta - 1) / u4_per_cta;
  const int64_t conv_blks = (conv_row_u4 + u4_per_cta - 1) / u4_per_cta;

  dim3 grid(static_cast<unsigned int>(total_requests),
            static_cast<unsigned int>(num_layers),
            static_cast<unsigned int>(ssm_blks + conv_blks));
  mamba_state_scatter_all_u4_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(ssm_src.data_ptr()),
      reinterpret_cast<uint8_t*>(ssm_dst.data_ptr()),
      reinterpret_cast<const uint8_t*>(conv_src.data_ptr()),
      reinterpret_cast<uint8_t*>(conv_dst.data_ptr()),
      s_idx.data_ptr(),
      st_in.data_ptr(),
      t_idx_ptr,
      t_st_ptr,
      mamba_track_interval,
      ssm_row_u4,
      conv_row_u4,
      ssm_src.stride(0) * ssm_es, ssm_src.stride(1) * ssm_es, ssm_src.stride(2) * ssm_es,
      ssm_dst.stride(0) * ssm_es, ssm_dst.stride(1) * ssm_es,
      conv_src.stride(0) * conv_es, conv_src.stride(1) * conv_es, conv_src.stride(2) * conv_es,
      conv_dst.stride(0) * conv_es, conv_dst.stride(1) * conv_es,
      src_req_size,
      src_step_size,
      dst_req_size,
      ssm_blks,
      u4_per_cta,
      s_idx.scalar_type() == torch::kInt64,
      st_in.scalar_type() == torch::kInt64,
      t_idx_i64,
      t_st_i64,
      from_commit_lens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Exact Bit-for-Bit ReplaySSM + Hyperflare L2 evict_first GDN State Commit
// Reads 1,028-byte FP32 (k_norm[128], dv[128], decay) records written by verify,
// replays exact mul + fmaf + __floats2half2_rn + __half22float2 in-place on
// ssm_dst with streaming ld.global.cs / st.global.cs, plus conv scatter & track!
// ============================================================================
__global__ void __launch_bounds__(256, 4)
mamba_state_replay_commit_all_kernel(
    const uint8_t* __restrict__ ssm_src,
    uint8_t* __restrict__ ssm_dst,
    const uint8_t* __restrict__ conv_src,
    uint8_t* __restrict__ conv_dst,
    const void* __restrict__ state_indices,
    const void* __restrict__ step_or_commit,
    const void* __restrict__ track_indices,
    const void* __restrict__ track_step_or_pre,
    int64_t mamba_track_interval,
    int64_t HV,
    int64_t conv_row_u4,
    int64_t ssm_src_l, int64_t ssm_src_r, int64_t ssm_src_s, int64_t ssm_src_h,
    int64_t ssm_dst_l, int64_t ssm_dst_r, int64_t ssm_dst_h,
    int64_t conv_src_l, int64_t conv_src_r, int64_t conv_src_s,
    int64_t conv_dst_l, int64_t conv_dst_r,
    int64_t src_req_size,
    int64_t src_step_size,
    int64_t dst_req_size,
    int64_t conv_u4_per_cta,
    bool state_i64,
    bool step_i64,
    bool track_idx_i64,
    bool track_step_i64,
    bool from_commit_lens) {
  const int64_t req = blockIdx.x;
  const int64_t layer = blockIdx.y;
  const int64_t blk = blockIdx.z;
  if (req >= src_req_size) return;

  int64_t step_idx;
  int64_t track_step = -1;
  int64_t track_dst = -1;

  if (from_commit_lens) {
    const int64_t cl = load_idx_any(step_or_commit, req, step_i64);
    step_idx = cl - 1;
    if (track_indices != nullptr && track_step_or_pre != nullptr && mamba_track_interval > 0) {
      const int64_t pre = load_idx_any(track_step_or_pre, req, track_step_i64);
      const int64_t post = pre + cl;
      const int64_t q_pre = pre / mamba_track_interval;
      const int64_t q_post = post / mamba_track_interval;
      if (q_pre != q_post) {
        const int64_t track_pt = q_post * mamba_track_interval;
        int64_t ith = track_pt - pre - 1;
        if (ith < 0) ith = 0;
        if (ith < cl) {
          track_step = ith;
          track_dst = load_idx_any(track_indices, req, track_idx_i64);
        }
      }
    }
  } else {
    step_idx = load_idx_any(step_or_commit, req, step_i64);
    if (track_indices != nullptr && track_step_or_pre != nullptr) {
      track_step = load_idx_any(track_step_or_pre, req, track_step_i64);
      if (track_step >= 0) {
        track_dst = load_idx_any(track_indices, req, track_idx_i64);
      }
    }
  }

  const int64_t dst_idx = load_idx_any(state_indices, req, state_i64);
  const bool do_main = (step_idx >= 0 && step_idx < src_step_size && dst_idx >= 0 && dst_idx < dst_req_size);
  const bool do_track = (track_step >= 0 && track_step < src_step_size && track_dst >= 0 && track_dst < dst_req_size);
  if (!do_main && !do_track) return;

  if (blk >= HV) {
    const int64_t local_blk = blk - HV;
    const int64_t start = local_blk * conv_u4_per_cta;
    const int64_t end = (start + conv_u4_per_cta < conv_row_u4) ? (start + conv_u4_per_cta) : conv_row_u4;
    const uint4* s_main = do_main
        ? reinterpret_cast<const uint4*>(conv_src + layer * conv_src_l + req * conv_src_r + step_idx * conv_src_s)
        : nullptr;
    uint4* d_main = do_main
        ? reinterpret_cast<uint4*>(conv_dst + layer * conv_dst_l + dst_idx * conv_dst_r)
        : nullptr;
    const uint4* s_trk = do_track
        ? reinterpret_cast<const uint4*>(conv_src + layer * conv_src_l + req * conv_src_r + track_step * conv_src_s)
        : nullptr;
    uint4* d_trk = do_track
        ? reinterpret_cast<uint4*>(conv_dst + layer * conv_dst_l + track_dst * conv_dst_r)
        : nullptr;
    if (do_main && !do_track) {
      for (int64_t i = start + threadIdx.x; i < end; i += 256) {
        st_cs_u4(d_main + i, __ldg(s_main + i));
      }
    } else if (do_main && do_track && track_step == step_idx) {
      for (int64_t i = start + threadIdx.x; i < end; i += 256) {
        uint4 v = __ldg(s_main + i);
        st_cs_u4(d_main + i, v);
        st_cs_u4(d_trk + i, v);
      }
    } else {
      for (int64_t i = start + threadIdx.x; i < end; i += 256) {
        if (do_main) st_cs_u4(d_main + i, __ldg(s_main + i));
        if (do_track) st_cs_u4(d_trk + i, __ldg(s_trk + i));
      }
    }
    return;
  }

  // Exact FP32->FP16 ReplaySSM for head i_hv = blk
  const int tid = threadIdx.x;
  const int max_t = static_cast<int>(
      (do_main && do_track) ? (step_idx > track_step ? step_idx : track_step)
                            : (do_main ? step_idx : track_step));

  __shared__ float s_k[4][128];
  __shared__ float s_dv[4][128];
  __shared__ float s_decay[4];

  const uint8_t* rec_head_base = ssm_src + layer * ssm_src_l + req * ssm_src_r + blk * ssm_src_h;
  for (int t = 0; t <= max_t; ++t) {
    const float* rec = reinterpret_cast<const float*>(rec_head_base + static_cast<int64_t>(t) * ssm_src_s);
    if (tid < 128) {
      s_k[t][tid] = __ldg(rec + tid);
    } else {
      s_dv[t][tid - 128] = __ldg(rec + tid);
    }
    if (tid == 0) {
      s_decay[t] = __ldg(rec + 256);
    }
  }
  __syncthreads();

  const bool has_h0 = (dst_idx >= 0 && dst_idx < dst_req_size);
  const uint4* h0_head = has_h0
      ? reinterpret_cast<const uint4*>(ssm_dst + layer * ssm_dst_l + dst_idx * ssm_dst_r + blk * ssm_dst_h)
      : nullptr;
  uint4* d_main_head = do_main
      ? reinterpret_cast<uint4*>(ssm_dst + layer * ssm_dst_l + dst_idx * ssm_dst_r + blk * ssm_dst_h)
      : nullptr;
  uint4* d_trk_head = do_track
      ? reinterpret_cast<uint4*>(ssm_dst + layer * ssm_dst_l + track_dst * ssm_dst_r + blk * ssm_dst_h)
      : nullptr;

  const int k_u4 = tid & 15;   // 0..15 -> 8 FP16 cols
  const int v_lane = tid >> 4; // 0..15

#pragma unroll
  for (int iter = 0; iter < 8; iter += 2) {
    const int va = iter * 16 + v_lane;
    const int vb = (iter + 1) * 16 + v_lane;
    const int idx_a = va * 16 + k_u4;
    const int idx_b = vb * 16 + k_u4;

    uint4 raw_a = has_h0 ? ld_global_cs_u4(h0_head + idx_a) : make_uint4(0u, 0u, 0u, 0u);
    uint4 raw_b = has_h0 ? ld_global_cs_u4(h0_head + idx_b) : make_uint4(0u, 0u, 0u, 0u);

    const __half2* ha = reinterpret_cast<const __half2*>(&raw_a);
    float2 a0 = __half22float2(ha[0]);
    float2 a1 = __half22float2(ha[1]);
    float2 a2 = __half22float2(ha[2]);
    float2 a3 = __half22float2(ha[3]);

    const __half2* hb = reinterpret_cast<const __half2*>(&raw_b);
    float2 b0 = __half22float2(hb[0]);
    float2 b1 = __half22float2(hb[1]);
    float2 b2 = __half22float2(hb[2]);
    float2 b3 = __half22float2(hb[3]);

    for (int t = 0; t <= max_t; ++t) {
      const float decay = s_decay[t];
      const float4 ka = *reinterpret_cast<const float4*>(&s_k[t][k_u4 * 8 + 0]);
      const float4 kb = *reinterpret_cast<const float4*>(&s_k[t][k_u4 * 8 + 4]);
      const float dv_a = s_dv[t][va];
      const float dv_b = s_dv[t][vb];

      a0.x *= decay; a0.y *= decay;
      a1.x *= decay; a1.y *= decay;
      a2.x *= decay; a2.y *= decay;
      a3.x *= decay; a3.y *= decay;
      a0.x = fmaf(ka.x, dv_a, a0.x); a0.y = fmaf(ka.y, dv_a, a0.y);
      a1.x = fmaf(ka.z, dv_a, a1.x); a1.y = fmaf(ka.w, dv_a, a1.y);
      a2.x = fmaf(kb.x, dv_a, a2.x); a2.y = fmaf(kb.y, dv_a, a2.y);
      a3.x = fmaf(kb.z, dv_a, a3.x); a3.y = fmaf(kb.w, dv_a, a3.y);

      b0.x *= decay; b0.y *= decay;
      b1.x *= decay; b1.y *= decay;
      b2.x *= decay; b2.y *= decay;
      b3.x *= decay; b3.y *= decay;
      b0.x = fmaf(ka.x, dv_b, b0.x); b0.y = fmaf(ka.y, dv_b, b0.y);
      b1.x = fmaf(ka.z, dv_b, b1.x); b1.y = fmaf(ka.w, dv_b, b1.y);
      b2.x = fmaf(kb.x, dv_b, b2.x); b2.y = fmaf(kb.y, dv_b, b2.y);
      b3.x = fmaf(kb.z, dv_b, b3.x); b3.y = fmaf(kb.w, dv_b, b3.y);

      __half2 pa0 = __floats2half2_rn(a0.x, a0.y);
      __half2 pa1 = __floats2half2_rn(a1.x, a1.y);
      __half2 pa2 = __floats2half2_rn(a2.x, a2.y);
      __half2 pa3 = __floats2half2_rn(a3.x, a3.y);
      __half2 pb0 = __floats2half2_rn(b0.x, b0.y);
      __half2 pb1 = __floats2half2_rn(b1.x, b1.y);
      __half2 pb2 = __floats2half2_rn(b2.x, b2.y);
      __half2 pb3 = __floats2half2_rn(b3.x, b3.y);

      uint4 pack_a, pack_b;
      reinterpret_cast<__half2*>(&pack_a)[0] = pa0;
      reinterpret_cast<__half2*>(&pack_a)[1] = pa1;
      reinterpret_cast<__half2*>(&pack_a)[2] = pa2;
      reinterpret_cast<__half2*>(&pack_a)[3] = pa3;
      reinterpret_cast<__half2*>(&pack_b)[0] = pb0;
      reinterpret_cast<__half2*>(&pack_b)[1] = pb1;
      reinterpret_cast<__half2*>(&pack_b)[2] = pb2;
      reinterpret_cast<__half2*>(&pack_b)[3] = pb3;

      if (do_track && t == track_step) {
        st_cs_u4(d_trk_head + idx_a, pack_a);
        st_cs_u4(d_trk_head + idx_b, pack_b);
      }
      if (do_main && t == step_idx) {
        st_cs_u4(d_main_head + idx_a, pack_a);
        st_cs_u4(d_main_head + idx_b, pack_b);
      }
      if (t < max_t) {
        a0 = __half22float2(pa0); a1 = __half22float2(pa1);
        a2 = __half22float2(pa2); a3 = __half22float2(pa3);
        b0 = __half22float2(pb0); b1 = __half22float2(pb1);
        b2 = __half22float2(pb2); b3 = __half22float2(pb3);
      }
    }
  }
}

void mamba_state_replay_commit_all(
    torch::Tensor ssm_dst,
    torch::Tensor ssm_src,
    torch::Tensor conv_dst,
    torch::Tensor conv_src,
    torch::Tensor state_indices,
    torch::Tensor step_or_commit,
    c10::optional<torch::Tensor> track_indices_opt,
    c10::optional<torch::Tensor> track_step_or_pre_opt,
    int64_t mamba_track_interval,
    bool from_commit_lens) {
  const int64_t total_requests = step_or_commit.size(0);
  if (total_requests == 0) return;
  TORCH_CHECK(ssm_dst.dim() == 5 && ssm_src.dim() == 6,
              "mamba_state_replay_commit_all expects 5D ssm_dst and 6D ssm_src");
  TORCH_CHECK(ssm_dst.scalar_type() == torch::kFloat16 && ssm_src.scalar_type() == torch::kFloat16,
              "mamba_state_replay_commit_all requires FP16 ssm tensors");
  const int64_t num_layers = ssm_dst.size(0);
  const int64_t dst_req_size = ssm_dst.size(1);
  const int64_t HV = ssm_dst.size(2);
  const int64_t src_req_size = ssm_src.size(1);
  const int64_t src_step_size = ssm_src.size(2);
  TORCH_CHECK(src_step_size >= 1 && src_step_size <= 4,
              "mamba_state_replay_commit_all requires 1 <= src_step_size <= 4");
  TORCH_CHECK(ssm_dst.size(3) == 128 && ssm_dst.size(4) == 128 &&
              ssm_src.size(3) == HV && ssm_src.size(4) == 128 && ssm_src.size(5) == 128,
              "mamba_state_replay_commit_all requires K=V=128");

  const int64_t conv_es = conv_dst.element_size();
  const int64_t conv_row_bytes = (conv_dst.numel() / (num_layers * dst_req_size)) * conv_es;
  TORCH_CHECK(conv_row_bytes % 16 == 0,
              "mamba_state_replay_commit_all requires 16-byte aligned conv rows");

  auto s_idx = state_indices.is_contiguous() ? state_indices : state_indices.contiguous();
  auto st_in = step_or_commit.is_contiguous() ? step_or_commit : step_or_commit.contiguous();
  torch::Tensor t_idx, t_st;
  const void* t_idx_ptr = nullptr;
  const void* t_st_ptr = nullptr;
  bool t_idx_i64 = false, t_st_i64 = false;
  if (track_indices_opt.has_value() && track_step_or_pre_opt.has_value()) {
    t_idx = track_indices_opt->is_contiguous() ? *track_indices_opt : track_indices_opt->contiguous();
    t_st = track_step_or_pre_opt->is_contiguous() ? *track_step_or_pre_opt : track_step_or_pre_opt->contiguous();
    t_idx_ptr = t_idx.data_ptr();
    t_st_ptr = t_st.data_ptr();
    t_idx_i64 = (t_idx.scalar_type() == torch::kInt64);
    t_st_i64 = (t_st.scalar_type() == torch::kInt64);
  }

  c10::cuda::CUDAGuard guard(ssm_dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t conv_row_u4 = conv_row_bytes >> 4;
  const int64_t conv_u4_per_cta = (total_requests * num_layers >= 240) ? 2048 : 1024;
  const int64_t conv_blks = (conv_row_u4 + conv_u4_per_cta - 1) / conv_u4_per_cta;

  dim3 grid(static_cast<unsigned int>(total_requests),
            static_cast<unsigned int>(num_layers),
            static_cast<unsigned int>(HV + conv_blks));
  mamba_state_replay_commit_all_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(ssm_src.data_ptr()),
      reinterpret_cast<uint8_t*>(ssm_dst.data_ptr()),
      reinterpret_cast<const uint8_t*>(conv_src.data_ptr()),
      reinterpret_cast<uint8_t*>(conv_dst.data_ptr()),
      s_idx.data_ptr(),
      st_in.data_ptr(),
      t_idx_ptr,
      t_st_ptr,
      mamba_track_interval,
      HV,
      conv_row_u4,
      ssm_src.stride(0) * 2, ssm_src.stride(1) * 2, ssm_src.stride(2) * 2, ssm_src.stride(3) * 2,
      ssm_dst.stride(0) * 2, ssm_dst.stride(1) * 2, ssm_dst.stride(2) * 2,
      conv_src.stride(0) * conv_es, conv_src.stride(1) * conv_es, conv_src.stride(2) * conv_es,
      conv_dst.stride(0) * conv_es, conv_dst.stride(1) * conv_es,
      src_req_size,
      src_step_size,
      dst_req_size,
      conv_u4_per_cta,
      s_idx.scalar_type() == torch::kInt64,
      st_in.scalar_type() == torch::kInt64,
      t_idx_i64,
      t_st_i64,
      from_commit_lens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Fused Single-Launch CUDA Graph Replay Metadata Prep (replaces 15 PyTorch ops)
// ============================================================================
__global__ void mamba_replay_metadata_kernel(
    const void* __restrict__ seq_lens,
    void* __restrict__ req_pool_indices,
    const void* __restrict__ req_to_mamba_map,
    int32_t* __restrict__ state_indices_out,
    int32_t* __restrict__ qsl_out,
    int64_t fill_val,
    int32_t bs,
    int32_t stride,
    int32_t pad_slot_id,
    bool seq_i64,
    bool req_i64,
    bool map_i64) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  const bool active = (tid < bs);
  const bool is_pad = active && (load_idx_any(seq_lens, tid, seq_i64) == fill_val);

  if (active) {
    int64_t r = 0;
    if (is_pad) {
      if (req_i64) reinterpret_cast<int64_t*>(req_pool_indices)[tid] = 0;
      else         reinterpret_cast<int32_t*>(req_pool_indices)[tid] = 0;
      state_indices_out[tid] = pad_slot_id;
    } else {
      r = load_idx_any(req_pool_indices, tid, req_i64);
      state_indices_out[tid] = static_cast<int32_t>(load_idx_any(req_to_mamba_map, r, map_i64));
    }
  }

  const uint32_t mask = __ballot_sync(0xffffffffu, active && !is_pad);
  const uint32_t lower = (lane == 31) ? 0xffffffffu : ((1u << (lane + 1)) - 1u);
  int32_t csum = __popc(mask & lower);

  if (nwarps > 1) {
    __shared__ int32_t warp_tot[32];
    if (lane == 31) warp_tot[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      int32_t orig = (lane < nwarps) ? warp_tot[lane] : 0;
      int32_t val = orig;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
      }
      warp_tot[lane] = val - orig;
    }
    __syncthreads();
    csum += warp_tot[warp];
  }

  if (tid == 0) {
    qsl_out[0] = 0;
  }
  if (active) {
    qsl_out[tid + 1] = csum * stride;
  }
}

void mamba_replay_metadata(
    torch::Tensor seq_lens,
    torch::Tensor req_pool_indices,
    torch::Tensor req_to_mamba_map,
    torch::Tensor state_indices_out,
    torch::Tensor qsl_out,
    int64_t fill_val,
    int64_t bs,
    int64_t stride,
    int64_t pad_slot_id) {
  if (bs <= 0) return;
  TORCH_CHECK(bs <= 1024, "mamba_replay_metadata supports bs <= 1024");
  c10::cuda::CUDAGuard guard(seq_lens.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int threads = 32;
  if (bs > 32) {
    threads = static_cast<int>(((bs + 31) / 32) * 32);
  }
  mamba_replay_metadata_kernel<<<1, threads, 0, stream>>>(
      seq_lens.data_ptr(),
      req_pool_indices.data_ptr(),
      req_to_mamba_map.data_ptr(),
      state_indices_out.data_ptr<int32_t>(),
      qsl_out.data_ptr<int32_t>(),
      fill_val,
      static_cast<int32_t>(bs),
      static_cast<int32_t>(stride),
      static_cast<int32_t>(pad_slot_id),
      seq_lens.scalar_type() == torch::kInt64,
      req_pool_indices.scalar_type() == torch::kInt64,
      req_to_mamba_map.scalar_type() == torch::kInt64);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Native SM70 row-major causal_conv1d_fwd (width=4, FP16, 1 row/CTA fast path)
// Consumes row-major mixed_qkv [T, dim] (arbitrary row stride >= dim, % 8 == 0)
// directly with zero transpose:
//   - blockIdx.x == 0 handles edge rows rel_t = 0..min(3,seqlen)-1 AND updates
//     conv_states[slot] in-place (zero inter-CTA race!).
//   - blockIdx.x >= 1 handles rel_t = blockIdx.x + 2 with 4 parallel LDG.E.128
//     loads (adjacent rows hit Volta 6 MB L2 cache -> ~711 GB/s, 91% of raw copy).
// ---------------------------------------------------------------------------
template <bool SINGLE_SEQ, bool HAS_BIAS, bool SILU>
__global__ void gdn_causal_conv1d_fwd_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ bias,
    __half* __restrict__ conv_states,
    const int32_t* __restrict__ cache_idx,
    const bool* __restrict__ has_init,
    const int32_t* __restrict__ q_start,
    __half* __restrict__ out,
    int single_seqlen,
    int dim,
    int64_t x_stride,
    int64_t s_stride_seq,
    int64_t s_stride_dim,
    int64_t s_stride_tok,
    int pad_slot_id) {
  const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
  if (c >= dim) return;

  const int b = SINGLE_SEQ ? 0 : static_cast<int>(blockIdx.z);
  const int seq_start = SINGLE_SEQ ? 0 : __ldg(q_start + b);
  const int seq_end = SINGLE_SEQ ? single_seqlen : __ldg(q_start + b + 1);
  const int seqlen = seq_end - seq_start;

  if (__builtin_expect(blockIdx.x > 0, 1)) {
    const int rel_t = static_cast<int>(blockIdx.x) + 2;
    if constexpr (!SINGLE_SEQ) {
      if (rel_t >= seqlen) return;
      if (conv_states != nullptr && cache_idx != nullptr &&
          __ldg(cache_idx + b) == pad_slot_id) {
        return;
      }
    }
    const int64_t row = static_cast<int64_t>(seq_start + rel_t);
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(x + row * x_stride + c));
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(x + (row - 1) * x_stride + c));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(x + (row - 2) * x_stride + c));
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(x + (row - 3) * x_stride + c));
    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
    const uint4* wp = reinterpret_cast<const uint4*>(w + c * 4);
    const uint4 bv = HAS_BIAS ? __ldg(reinterpret_cast<const uint4*>(bias + c))
                              : make_uint4(0, 0, 0, 0);
    const __half2* hb = reinterpret_cast<const __half2*>(&bv);
    __half2 ho[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint4 wv = __ldg(wp + p);
      const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
      const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
      const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
      const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
      const float2 x0 = __half22float2(h0[p]);
      const float2 x1 = __half22float2(h1[p]);
      const float2 x2 = __half22float2(h2[p]);
      const float2 x3 = __half22float2(h3[p]);
      float a0 = HAS_BIAS ? __half22float2(hb[p]).x : 0.0f;
      float a1 = HAS_BIAS ? __half22float2(hb[p]).y : 0.0f;
      a0 = fmaf(x3.x, wf1.y, fmaf(x2.x, wf1.x, fmaf(x1.x, wf0.y, fmaf(x0.x, wf0.x, a0))));
      a1 = fmaf(x3.y, wf3.y, fmaf(x2.y, wf3.x, fmaf(x1.y, wf2.y, fmaf(x0.y, wf2.x, a1))));
      if constexpr (SILU) {
        a0 = a0 * __frcp_rn(1.0f + __expf(-a0));
        a1 = a1 * __frcp_rn(1.0f + __expf(-a1));
      }
      ho[p] = __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
    }
    *reinterpret_cast<uint4*>(out + row * dim + c) = *reinterpret_cast<const uint4*>(ho);
    return;
  }

  // blockIdx.x == 0: handle rows 0..min(3, seqlen)-1 and update conv_states[slot].
  if (seqlen <= 0) return;
  int slot = b;
  if (conv_states != nullptr && cache_idx != nullptr) {
    slot = cache_idx[b];
    if (slot == pad_slot_id) return;
  }
  const bool use_init = (conv_states != nullptr) && (has_init == nullptr || has_init[b]);
  __half s0[8], s1[8], s2[8];
  if (use_init) {
    const __half* sb = conv_states + static_cast<int64_t>(slot) * s_stride_seq + c * s_stride_dim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s0[i] = sb[i * s_stride_dim + 0 * s_stride_tok];
      s1[i] = sb[i * s_stride_dim + 1 * s_stride_tok];
      s2[i] = sb[i * s_stride_dim + 2 * s_stride_tok];
    }
  } else {
    *reinterpret_cast<uint4*>(s0) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s1) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(s2) = make_uint4(0, 0, 0, 0);
  }
  uint4 r0 = *reinterpret_cast<const uint4*>(s0);
  uint4 r1 = *reinterpret_cast<const uint4*>(s1);
  uint4 r2 = *reinterpret_cast<const uint4*>(s2);

  const uint4* wp = reinterpret_cast<const uint4*>(w + c * 4);
  const uint4 bv = HAS_BIAS ? __ldg(reinterpret_cast<const uint4*>(bias + c))
                            : make_uint4(0, 0, 0, 0);
  const __half2* hb = reinterpret_cast<const __half2*>(&bv);

  const int n_edge = min(3, seqlen);
  for (int dt = 0; dt < n_edge; ++dt) {
    const int64_t row = static_cast<int64_t>(seq_start + dt);
    const uint4 r3 = __ldg(reinterpret_cast<const uint4*>(x + row * x_stride + c));
    const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&r2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&r3);
    __half2 ho[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint4 wv = __ldg(wp + p);
      const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
      const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
      const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
      const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
      const float2 x0 = __half22float2(h0[p]);
      const float2 x1 = __half22float2(h1[p]);
      const float2 x2 = __half22float2(h2[p]);
      const float2 x3 = __half22float2(h3[p]);
      float a0 = HAS_BIAS ? __half22float2(hb[p]).x : 0.0f;
      float a1 = HAS_BIAS ? __half22float2(hb[p]).y : 0.0f;
      a0 = fmaf(x3.x, wf1.y, fmaf(x2.x, wf1.x, fmaf(x1.x, wf0.y, fmaf(x0.x, wf0.x, a0))));
      a1 = fmaf(x3.y, wf3.y, fmaf(x2.y, wf3.x, fmaf(x1.y, wf2.y, fmaf(x0.y, wf2.x, a1))));
      if constexpr (SILU) {
        a0 = a0 * __frcp_rn(1.0f + __expf(-a0));
        a1 = a1 * __frcp_rn(1.0f + __expf(-a1));
      }
      ho[p] = __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
    }
    *reinterpret_cast<uint4*>(out + row * dim + c) = *reinterpret_cast<const uint4*>(ho);
    r0 = r1;
    r1 = r2;
    r2 = r3;
  }

  if (conv_states != nullptr) {
    if (seqlen > 3) {
      r0 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 3) * x_stride + c));
      r1 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 2) * x_stride + c));
      r2 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(seq_end - 1) * x_stride + c));
    }
    const __half* p0 = reinterpret_cast<const __half*>(&r0);
    const __half* p1 = reinterpret_cast<const __half*>(&r1);
    const __half* p2 = reinterpret_cast<const __half*>(&r2);
    __half* sb = conv_states + static_cast<int64_t>(slot) * s_stride_seq + c * s_stride_dim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sb[i * s_stride_dim + 0 * s_stride_tok] = p0[i];
      sb[i * s_stride_dim + 1 * s_stride_tok] = p1[i];
      sb[i * s_stride_dim + 2 * s_stride_tok] = p2[i];
    }
  }
}

void causal_conv1d_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias_opt,
    const c10::optional<torch::Tensor>& conv_states_opt,
    const torch::Tensor& query_start_loc,
    const c10::optional<torch::Tensor>& cache_indices_opt,
    const c10::optional<torch::Tensor>& has_initial_state_opt,
    torch::Tensor& out,
    int64_t num_seqs,
    int64_t max_seqlen,
    bool single_seq_exact,
    bool silu,
    int64_t pad_slot_id) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf && x.dim() == 2);
  TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 8) == 0);
  TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kHalf &&
              weight.is_contiguous() && weight.dim() == 2 && weight.size(1) == 4);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kHalf &&
              out.is_contiguous() && out.sizes() == x.sizes());
  const int dim = static_cast<int>(x.size(1));
  TORCH_CHECK((dim % 8) == 0 && weight.size(0) == dim);
  if (num_seqs <= 0 || max_seqlen <= 0 || x.size(0) == 0) return;

  const __half* bias_ptr = nullptr;
  if (bias_opt.has_value()) {
    const auto& b = bias_opt.value();
    TORCH_CHECK(b.is_cuda() && b.scalar_type() == torch::kHalf && b.is_contiguous() && b.numel() == dim);
    bias_ptr = reinterpret_cast<const __half*>(b.data_ptr<at::Half>());
  }
  __half* cs_ptr = nullptr;
  int64_t s_seq = 0, s_dim = 0, s_tok = 0;
  if (conv_states_opt.has_value()) {
    const auto& cs = conv_states_opt.value();
    TORCH_CHECK(cs.is_cuda() && cs.scalar_type() == torch::kHalf && cs.dim() == 3 &&
                cs.size(1) == dim && cs.size(2) >= 3);
    cs_ptr = reinterpret_cast<__half*>(cs.data_ptr<at::Half>());
    s_seq = cs.stride(0);
    s_dim = cs.stride(1);
    s_tok = cs.stride(2);
  }
  torch::Tensor ci_i32;
  const int32_t* ci_ptr = nullptr;
  if (cache_indices_opt.has_value()) {
    const auto& ci = cache_indices_opt.value();
    ci_i32 = (ci.scalar_type() == torch::kInt32 && ci.is_contiguous())
                 ? ci
                 : ci.to(torch::kInt32).contiguous();
    ci_ptr = ci_i32.data_ptr<int32_t>();
  }
  const bool* hi_ptr = nullptr;
  torch::Tensor hi_b;
  if (has_initial_state_opt.has_value()) {
    const auto& hi = has_initial_state_opt.value();
    hi_b = (hi.scalar_type() == torch::kBool && hi.is_contiguous())
               ? hi
               : hi.to(torch::kBool).contiguous();
    hi_ptr = hi_b.data_ptr<bool>();
  }
  torch::Tensor qs_i32 = (query_start_loc.scalar_type() == torch::kInt32 &&
                          query_start_loc.is_contiguous())
                             ? query_start_loc
                             : query_start_loc.to(torch::kInt32).contiguous();

  c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int grid_x = (max_seqlen <= 3) ? 1 : static_cast<int>(max_seqlen - 2);
  const int grid_y = (dim + 2047) / 2048;
  dim3 grid(grid_x, grid_y, static_cast<unsigned int>(num_seqs));

  const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* w_ptr = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  __half* o_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int64_t xs = x.stride(0);
  const int single_sl = static_cast<int>(max_seqlen);
  const bool has_bias = (bias_ptr != nullptr);

  auto launch = [&](auto single_tag, auto bias_tag, auto silu_tag) {
    gdn_causal_conv1d_fwd_f16_kernel<
        decltype(single_tag)::value,
        decltype(bias_tag)::value,
        decltype(silu_tag)::value><<<grid, 256, 0, stream>>>(
        x_ptr, w_ptr, bias_ptr, cs_ptr, ci_ptr, hi_ptr, qs_i32.data_ptr<int32_t>(),
        o_ptr, single_sl, dim, xs, s_seq, s_dim, s_tok, static_cast<int>(pad_slot_id));
  };

  if (single_seq_exact) {
    if (!has_bias && silu) launch(std::true_type{}, std::false_type{}, std::true_type{});
    else if (has_bias && silu) launch(std::true_type{}, std::true_type{}, std::true_type{});
    else if (!has_bias && !silu) launch(std::true_type{}, std::false_type{}, std::false_type{});
    else launch(std::true_type{}, std::true_type{}, std::false_type{});
  } else {
    if (!has_bias && silu) launch(std::false_type{}, std::false_type{}, std::true_type{});
    else if (has_bias && silu) launch(std::false_type{}, std::true_type{}, std::true_type{});
    else if (!has_bias && !silu) launch(std::false_type{}, std::false_type{}, std::false_type{});
    else launch(std::false_type{}, std::true_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_gdn
}  // namespace sglang

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("packed_decode", &sglang::sm70_gdn::packed_decode, "SM70 GDN packed decode");
  m.def("verify", &sglang::sm70_gdn::verify, "SM70 GDN target verify");
  m.def("prepare_packed", &sglang::sm70_gdn::prepare_packed, "SM70 GDN native packed QK norm + gate cumsum");
  m.def("wmma_prefill", &sglang::sm70_gdn::wmma_prefill, "SM70 GDN native WMMA chunked prefill");
  m.def("hmma_prefill", &sglang::sm70_gdn::hmma_prefill, "SM70 GDN native hmma.884 chunked prefill");
  m.def("rmsnorm_gated_strided", &sglang::sm70_gdn::rmsnorm_gated_strided, "SM70 GDN strided RMSNormGated FP16",
        py::arg("x"), py::arg("z"), py::arg("w"), py::arg("y"), py::arg("Hv"), py::arg("eps"), py::arg("use_sigmoid") = false);
  m.def("qsa_qkv_strided_gemma_rmsnorm", &sglang::sm70_gdn::qsa_qkv_strided_gemma_rmsnorm, "SM70 QSA fused strided Q+K GemmaRMSNorm D=256 FP16");
  m.def("mamba_state_scatter_with_mask", &sglang::sm70_gdn::mamba_state_scatter_with_mask, "SM70 native vectorized mamba state scatter with mask");
  m.def("verify_norm_g1", &sglang::sm70_gdn::verify_norm_g1, "SM70 GDN 1-CTA/head fused verify + rmsnorm_gated");
  m.def("verify_conv_norm_g1", &sglang::sm70_gdn::verify_conv_norm_g1, "SM70 GDN 1-CTA/head fused conv1d + verify + rmsnorm_gated");
  m.def("verify_conv_mw", &sglang::sm70_gdn::verify_conv_mw, "SM70 GDN multi-CTA fused conv1d + verify for BS=1..4");
  m.def("mamba_state_scatter_all", &sglang::sm70_gdn::mamba_state_scatter_all, "SM70 fused Mamba SSM+Conv+Track state scatter");
  m.def("mamba_state_replay_commit_all", &sglang::sm70_gdn::mamba_state_replay_commit_all, "SM70 exact bit-for-bit ReplaySSM + Conv + Track state commit");
  m.def("mamba_replay_metadata", &sglang::sm70_gdn::mamba_replay_metadata, "SM70 fused 1-launch CUDA graph replay metadata prep");
  m.def("causal_conv1d_fwd", &sglang::sm70_gdn::causal_conv1d_fwd, "SM70 native row-major causal_conv1d_fwd width=4 FP16");
}
