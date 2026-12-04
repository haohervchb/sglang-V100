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
    bool quantize_each_step) {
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
      }

      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        uint2 h_out;
        __half2* ho = reinterpret_cast<__half2*>(&h_out);
        ho[0] = p01;
        ho[1] = p23;
        st_global_cs_u2(reinterpret_cast<uint2*>(c_head + (int64_t)(v0 + u) * 128) + lane, h_out);
        if (quantize_each_step) {
          h01[u] = __half22float2(p01);
          h23[u] = __half22float2(p23);
        }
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
    bool use_qk_l2norm, bool disable_state_update, bool quantize_each_step) {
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
      use_qk_l2norm, disable_state_update, inter_ptr != nullptr, quantize_each_step);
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
    bool use_qk_l2norm, bool disable_state_update, bool quantize_each_step) {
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
      launch_verify_bv<BV, AT, DT, int32_t, int32_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step);
    } else if (i_i64 && !s_i64) {
      launch_verify_bv<BV, AT, DT, int64_t, int32_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step);
    } else if (!i_i64 && s_i64) {
      launch_verify_bv<BV, AT, DT, int32_t, int64_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step);
    } else {
      launch_verify_bv<BV, AT, DT, int64_t, int64_t>(q, k, v, a, b, A_log, dt_bias, h0_source, h0_indices, cu_seqlens_opt, inter_buf_opt, inter_indices_opt, out, scale, softplus_beta, softplus_threshold, N, fixed_T, H, HV, use_qk_l2norm, disable_state_update, quantize_each_step);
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
    int Hv) {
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
    const int64_t idx = static_cast<int64_t>(tok) * Hv + hv;
    float gx = __half2float(__ldg(gate_a + idx)) + __half2float(__ldg(dt_bias + hv));
    float sp = (gx <= 20.0f) ? log1pf(expf(gx)) : gx;
    g = -expf(__ldg(a_log + hv)) * sp;
    float bx = __half2float(__ldg(gate_b + idx));
    float b16 = __half2float(__float2half_rn(1.0f / (1.0f + expf(-bx))));
    beta_out[idx] = b16;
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
  gdn_prepare_gate_cumsum_kernel<<<dim3(num_c, Hv), 64, 0, stream>>>(
      reinterpret_cast<const __half*>(gate_a.data_ptr()),
      reinterpret_cast<const __half*>(gate_b.data_ptr()),
      a_log.data_ptr<float>(),
      reinterpret_cast<const __half*>(dt_bias.data_ptr()),
      cu_seqlens.data_ptr<int32_t>(),
      chunk_idx.data_ptr<int32_t>(),
      g_cumsum.data_ptr<float>(),
      beta_out.data_ptr<float>(),
      Hv);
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

}  // namespace sm70_gdn
}  // namespace sglang

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("packed_decode", &sglang::sm70_gdn::packed_decode, "SM70 GDN packed decode");
  m.def("verify", &sglang::sm70_gdn::verify, "SM70 GDN target verify");
  m.def("prepare_packed", &sglang::sm70_gdn::prepare_packed, "SM70 GDN native packed QK norm + gate cumsum");
  m.def("wmma_prefill", &sglang::sm70_gdn::wmma_prefill, "SM70 GDN native WMMA chunked prefill");
}
