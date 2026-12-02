#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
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
    if (N <= 2) go_bv(std::integral_constant<int, 4>{}, at, dt);
    else if (N <= 4) go_bv(std::integral_constant<int, 8>{}, at, dt);
    else go_bv(std::integral_constant<int, 16>{}, at, dt);
  };
  if (a_f32 && !d_f32) go(float{}, __half{});
  else if (a_f32 && d_f32) go(float{}, float{});
  else if (!a_f32 && !d_f32) go(__half{}, __half{});
  else go(__half{}, float{});
}

}  // namespace sm70_gdn
}  // namespace sglang

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("packed_decode", &sglang::sm70_gdn::packed_decode, "SM70 GDN packed decode");
  m.def("verify", &sglang::sm70_gdn::verify, "SM70 GDN target verify");
}
