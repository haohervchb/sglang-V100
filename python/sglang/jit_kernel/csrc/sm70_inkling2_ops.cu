// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) CUDA C++ & PTX hmma.884 Kernels for ThinkingMachines Inkling-2:
//   1. Fused Top-8 LogSigmoid Renorm Router (inkling2_topk8_logsigmoid)
//   2. Single-Pass Vectorized Block Attention Residual (inkling2_block_attn_res, ZERO torch.stack!)
//   3. Fused Finalize Layer Residual Update (inkling2_finalize_layer)
//   4. Native Vectorized Message Controller Prep & Epilogue (inkling2_msg_ctrl_prep / _epilogue)
//   5. Fused Q/K/V/R L2-Clip + V-RMSNorm + Tau Scale (inkling2_qkvr_norm_clip)
//   6. Fast 4-Tap Causal ShortConvolution (Static & Dynamic, Decode/Extend/TargetVerify)
//   7. Volta hmma.884 BM=64 Zero-Transpose Flash-Attention + Relative Bias + Fused GateSink (Prefill)
//   8. Native Split-KV Decode + Shared-KV 8-Query Verify Relative-Bias Attention + Fused GateSink

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sm70_inkling2 {

#define SM70_HMMA_RC(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define SM70_HMMA_RR(d, a0, a1, b0, b1)                                        \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

__device__ __forceinline__ float decode_fp8_e5m2(uint8_t b) {
  uint16_t h_bits = static_cast<uint16_t>(b) << 8;
  return __half2float(*reinterpret_cast<const __half*>(&h_bits));
}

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

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// 1-instruction-per-weight offset-uint8 (q + 128) -> 4 x __half2 exact decode!
__device__ __forceinline__ uint4 dequant_u8x8_to_u4(uint2 packed) {
  const __half2 sub1152 = __float2half2_rn(1152.0f);
  const uint32_t b0 = __byte_perm(packed.x, 0x64006400u, 0x5150);
  const uint32_t b1 = __byte_perm(packed.x, 0x64006400u, 0x5352);
  const uint32_t b2 = __byte_perm(packed.y, 0x64006400u, 0x5150);
  const uint32_t b3 = __byte_perm(packed.y, 0x64006400u, 0x5352);
  const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&b0), sub1152);
  const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&b1), sub1152);
  const __half2 h2 = __hsub2(*reinterpret_cast<const __half2*>(&b2), sub1152);
  const __half2 h3 = __hsub2(*reinterpret_cast<const __half2*>(&b3), sub1152);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

// Per-row symmetric INT8 quantizer stored as offset uint8 (q + 128) + FP16 row scale!
__global__ void __launch_bounds__(256) quantize_w8_u8_kernel(
    const __half* __restrict__ W,
    uint8_t* __restrict__ W_u8,
    __half* __restrict__ W_scale,
    int num_rows,
    int K) {
  const int row = blockIdx.x;
  if (row >= num_rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_u4 = K >> 3;
  const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row) * K);

  float amax = 0.0f;
  for (int ku = tid; ku < k_u4; ku += 256) {
    const uint4 v = __ldg(w_row + ku);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = __half22float2(h2[p]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  __shared__ float s_inv;
  if (tid == 0) {
    float gmax = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);
    const __half sc_h = __float2half_rn(fmaxf(gmax / 127.0f, 1e-7f));
    W_scale[row] = sc_h;
    s_inv = 1.0f / __half2float(sc_h);
  }
  __syncthreads();
  const float inv = s_inv;

  uint2* dst_row = reinterpret_cast<uint2*>(W_u8 + static_cast<int64_t>(row) * K);
  for (int ku = tid; ku < k_u4; ku += 256) {
    const uint4 v = __ldg(w_row + ku);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    uint8_t b[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = __half22float2(h2[p]);
      const int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
      const int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
      b[2 * p + 0] = static_cast<uint8_t>(q0 + 128);
      b[2 * p + 1] = static_cast<uint8_t>(q1 + 128);
    }
    dst_row[ku] = *reinterpret_cast<const uint2*>(b);
  }
}

__global__ void __launch_bounds__(256) dequant_u8_to_f16_kernel(
    const uint8_t* __restrict__ W_u8,
    const __half* __restrict__ W_scale,
    __half* __restrict__ W_out,
    int num_rows,
    int K) {
  const int k_u4 = K >> 3;
  const int64_t total = static_cast<int64_t>(num_rows) * k_u4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / k_u4);
  const uint2 packed = __ldg(reinterpret_cast<const uint2*>(W_u8) + idx);
  uint4 u = dequant_u8x8_to_u4(packed);
  const __half2 sc = __half2half2(__ldg(W_scale + row));
  __half2* h2 = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], sc);
  reinterpret_cast<uint4*>(W_out)[idx] = u;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ void warp_argmax3(float& val, int& idx, float& prob) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float oval = __shfl_down_sync(0xffffffffu, val, offset);
    int oidx = __shfl_down_sync(0xffffffffu, idx, offset);
    float oprob = __shfl_down_sync(0xffffffffu, prob, offset);
    if (oval > val || (oval == val && oidx < idx)) {
      val = oval;
      idx = oidx;
      prob = oprob;
    }
  }
}

__device__ __forceinline__ void warp_topk8_select_write(
    const float* __restrict__ lrow,
    const float* __restrict__ bias,
    float* __restrict__ wrow,
    int32_t* __restrict__ irow,
    int num_experts,
    float route_scale,
    int lane) {
  float scores[4];
  float probs[4];
  int ids[4];

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = lane + j * 32;
    ids[j] = e;
    if (e < num_experts) {
      float x = lrow[e];
      float p = fast_sigmoid(x);
      probs[j] = p;
      scores[j] = (bias != nullptr) ? (p + bias[e]) : p;
    } else {
      probs[j] = 0.0f;
      scores[j] = -FLT_MAX;
    }
  }

  float sel_p[8];
  int sel_id[8];

#pragma unroll
  for (int pick = 0; pick < 8; ++pick) {
    float best_s = scores[0];
    int best_e = ids[0];
    float best_p = probs[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (scores[j] > best_s || (scores[j] == best_s && ids[j] < best_e)) {
        best_s = scores[j];
        best_e = ids[j];
        best_p = probs[j];
      }
    }
    warp_argmax3(best_s, best_e, best_p);
    int win = __shfl_sync(0xffffffffu, best_e, 0);
    if (lane == 0) {
      sel_p[pick] = best_p;
      sel_id[pick] = win;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (ids[j] == win) {
        scores[j] = -FLT_MAX;
      }
    }
  }

  if (lane == 0) {
    float sum_p = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum_p += sel_p[k];
    float inv = route_scale / (sum_p + 1e-20f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      wrow[k] = sel_p[k] * inv;
      irow[k] = sel_id[k];
    }
  }
}

// ============================================================================
// 1. Fused Top-8 LogSigmoid Renorm Router (E = 128, top_k = 8)
// ============================================================================
__global__ void __launch_bounds__(32) topk8_logsigmoid_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int num_experts,
    float route_scale) {
  const int row = blockIdx.x;
  warp_topk8_select_write(
      logits + static_cast<int64_t>(row) * num_experts,
      bias,
      topk_weights + static_cast<int64_t>(row) * 8,
      topk_ids + static_cast<int64_t>(row) * 8,
      num_experts, route_scale, threadIdx.x);
}

// Single-launch fused Router GEMV + Top-8 LogSigmoid (grid=M, block=512, E=128, K=2304!)
__global__ void __launch_bounds__(512, 2) router_gemv_topk8_fused_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int E, int K, float route_scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ __half sm_x[2304];
  __shared__ float sm_logits[128];

  const int k_u4 = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K);
  uint4* sm_xu4 = reinterpret_cast<uint4*>(sm_x);
  if (tid < k_u4) {
    sm_xu4[tid] = __ldg(x_row + tid);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int e = warp * 8 + (lane >> 2);
  const int t4 = lane & 3;

  if (e < E) {
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * K);
    float acc = 0.0f;
    for (int ku = t4; ku < k_u4; ku += 4) {
      const uint4 wv = __ldg(w_row + ku);
      const uint4 xv = sm_xu4[ku];
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 wf = __half22float2(wh[p]);
        const float2 xf = __half22float2(xh[p]);
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (t4 == 0) sm_logits[e] = acc;
  }
  __syncthreads();

  if (warp == 0) {
    warp_topk8_select_write(
        sm_logits, bias,
        topk_weights + static_cast<int64_t>(row) * 8,
        topk_ids + static_cast<int64_t>(row) * 8,
        E, route_scale, lane);
  }
}

// ============================================================================
// 2. Single-Pass Vectorized Block Attention Residual (ZERO torch.stack!)
//    H = 2304 -> 288 threads (9 warps), each thread holds 2 x float4 = 8 floats!
//    Supports N <= 6 in 1 single HBM pass (registers), and N > 6 in 2-pass fallback.
// ============================================================================
struct PtrList8 {
  const float* p[8];
};

template <int N_SRC, int Q_NUM, bool DO_NORM>
__global__ void __launch_bounds__(576, 2) block_attn_res_h2304_1pass_kernel(
    PtrList8 srcs,
    const __half* __restrict__ add_half,
    const float* __restrict__ queries,
    const __half* __restrict__ norm_w,
    void* __restrict__ out,
    int T,
    bool normalize_values,
    bool out_fp16,
    uint32_t fp16_mask,
    float norm_eps) {
  constexpr int kH = 2304;
  constexpr int kWarps = 18;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..575
  const int warp = tid >> 5;    // 0..17
  const int lane = tid & 31;
  const int c0 = tid * 4;
  const int64_t row_off = static_cast<int64_t>(t) * kH + c0;

  __shared__ float s_red[N_SRC][1 + Q_NUM][kWarps];
  __shared__ float s_inv[N_SRC];
  __shared__ float s_logits[Q_NUM][N_SRC];
  __shared__ float s_prob[Q_NUM][N_SRC];

  float qv[Q_NUM][4];
#pragma unroll
  for (int q = 0; q < Q_NUM; ++q) {
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(queries + q * kH + c0));
    qv[q][0] = q0.x; qv[q][1] = q0.y; qv[q][2] = q0.z; qv[q][3] = q0.w;
  }

  float v_reg[N_SRC][4];

#pragma unroll
  for (int n = 0; n < N_SRC; ++n) {
    float v0, v1, v2, v3;
    if ((fp16_mask >> n) & 1u) {
      const uint2 lh = __ldg(reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(srcs.p[n]) + row_off));
      const __half2* h2 = reinterpret_cast<const __half2*>(&lh);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    } else {
      const float4 a0 = __ldg(reinterpret_cast<const float4*>(srcs.p[n] + row_off));
      v0 = a0.x; v1 = a0.y; v2 = a0.z; v3 = a0.w;
    }
    if (add_half != nullptr && (n == N_SRC - 1)) {
      const uint2 ah = __ldg(reinterpret_cast<const uint2*>(add_half + row_off));
      const __half2* h2 = reinterpret_cast<const __half2*>(&ah);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      v0 += f0.x; v1 += f0.y; v2 += f1.x; v3 += f1.y;
    }

    v_reg[n][0] = v0; v_reg[n][1] = v1; v_reg[n][2] = v2; v_reg[n][3] = v3;

    float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    if (lane == 0) s_red[n][0][warp] = ss;
#pragma unroll
    for (int q = 0; q < Q_NUM; ++q) {
      float d = warp_sum(qv[q][0] * v0 + qv[q][1] * v1 + qv[q][2] * v2 + qv[q][3] * v3);
      if (lane == 0) s_red[n][1 + q][warp] = d;
    }
  }
  __syncthreads();

  // Parallel reduction across all N_SRC sources in warp 0 (ZERO serial loop over N_SRC!)
  if (tid < N_SRC) {
    float tot_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot_ss += s_red[tid][0][w];
    const float inv = rsqrtf(tot_ss * (1.0f / kH) + 1e-6f);
    s_inv[tid] = inv;
#pragma unroll
    for (int q = 0; q < Q_NUM; ++q) {
      float tot_d = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot_d += s_red[tid][1 + q][w];
      s_logits[q][tid] = tot_d * inv;
    }
  }
  __syncwarp();
  if (tid < Q_NUM) {
    float mx = -FLT_MAX;
#pragma unroll
    for (int n = 0; n < N_SRC; ++n) mx = fmaxf(mx, s_logits[tid][n]);
    float sum_e = 0.0f;
    float exps[N_SRC];
#pragma unroll
    for (int n = 0; n < N_SRC; ++n) {
      exps[n] = __expf(s_logits[tid][n] - mx);
      sum_e += exps[n];
    }
    const float inv_e = 1.0f / sum_e;
#pragma unroll
    for (int n = 0; n < N_SRC; ++n) {
      s_prob[tid][n] = exps[n] * inv_e * (normalize_values ? s_inv[n] : 1.0f);
    }
  }
  __syncthreads();

  float out_r[Q_NUM][4];
#pragma unroll
  for (int q = 0; q < Q_NUM; ++q) {
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int n = 0; n < N_SRC; ++n) {
      const float p = s_prob[q][n];
      o0 = fmaf(p, v_reg[n][0], o0);
      o1 = fmaf(p, v_reg[n][1], o1);
      o2 = fmaf(p, v_reg[n][2], o2);
      o3 = fmaf(p, v_reg[n][3], o3);
    }
    out_r[q][0] = o0; out_r[q][1] = o1; out_r[q][2] = o2; out_r[q][3] = o3;
  }

  if constexpr (DO_NORM) {
#pragma unroll
    for (int q = 0; q < Q_NUM; ++q) {
      float ss = warp_sum(out_r[q][0] * out_r[q][0] + out_r[q][1] * out_r[q][1] +
                          out_r[q][2] * out_r[q][2] + out_r[q][3] * out_r[q][3]);
      if (lane == 0) s_red[0][q][warp] = ss;
    }
    __syncthreads();
    if (tid < Q_NUM) {
      float tot_ss = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot_ss += s_red[0][tid][w];
      s_inv[tid] = rsqrtf(tot_ss * (1.0f / kH) + norm_eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Q_NUM; ++q) {
      const float inv = s_inv[q];
      const uint2 nwv = __ldg(reinterpret_cast<const uint2*>(norm_w + q * kH + c0));
      const __half2* nh2 = reinterpret_cast<const __half2*>(&nwv);
      const float2 nf0 = __half22float2(nh2[0]);
      const float2 nf1 = __half22float2(nh2[1]);
      out_r[q][0] *= inv * nf0.x;
      out_r[q][1] *= inv * nf0.y;
      out_r[q][2] *= inv * nf1.x;
      out_r[q][3] *= inv * nf1.y;
    }
  }

#pragma unroll
  for (int q = 0; q < Q_NUM; ++q) {
    const int64_t o_off = (static_cast<int64_t>(q) * T + t) * kH + c0;
    if (out_fp16) {
      __half2 h0 = __halves2half2(__float2half_rn(out_r[q][0]), __float2half_rn(out_r[q][1]));
      __half2 h1 = __halves2half2(__float2half_rn(out_r[q][2]), __float2half_rn(out_r[q][3]));
      *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out) + o_off) = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
      *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o_off) =
          make_float4(out_r[q][0], out_r[q][1], out_r[q][2], out_r[q][3]);
    }
  }
}

// ============================================================================
// 3. Fused Finalize Layer (partial += attn + mlp, or out = attn + mlp)
// ============================================================================
template <bool INPLACE>
__global__ void __launch_bounds__(256) finalize_layer_vec8_kernel(
    float* __restrict__ partial,
    const __half* __restrict__ attn_out,
    const __half* __restrict__ mlp_out,
    int64_t n_vec8) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8) return;
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(attn_out) + idx);
  const uint4 m = __ldg(reinterpret_cast<const uint4*>(mlp_out) + idx);
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* mh = reinterpret_cast<const __half2*>(&m);
  const float2 a0 = __half22float2(ah[0]), m0 = __half22float2(mh[0]);
  const float2 a1 = __half22float2(ah[1]), m1 = __half22float2(mh[1]);
  const float2 a2 = __half22float2(ah[2]), m2 = __half22float2(mh[2]);
  const float2 a3 = __half22float2(ah[3]), m3 = __half22float2(mh[3]);

  float4 p0 = make_float4(a0.x + m0.x, a0.y + m0.y, a1.x + m1.x, a1.y + m1.y);
  float4 p1 = make_float4(a2.x + m2.x, a2.y + m2.y, a3.x + m3.x, a3.y + m3.y);
  float4* pdst = reinterpret_cast<float4*>(partial) + idx * 2;
  if constexpr (INPLACE) {
    const float4 c0 = pdst[0];
    const float4 c1 = pdst[1];
    p0.x += c0.x; p0.y += c0.y; p0.z += c0.z; p0.w += c0.w;
    p1.x += c1.x; p1.y += c1.y; p1.z += c1.z; p1.w += c1.w;
  }
  pdst[0] = p0;
  pdst[1] = p1;
}

// ============================================================================
// 4. Native Vectorized Message Controller Prep & Epilogue (H = 2304, 288 thr)
// ============================================================================
template <bool DEST_BCAST, bool SRC_FP16>
__global__ void __launch_bounds__(288, 4) msg_ctrl_prep_h2304_kernel(
    const void* __restrict__ dest,    // [num or 1, T, 2304] FP32 or FP16
    const void* __restrict__ msg,     // [num, T, 2304] FP32 or FP16
    __half* __restrict__ pair,        // [num, T, 4608] FP16
    int T,
    float eps) {
  constexpr int kH = 2304;
  constexpr int kWarps = 9;
  const int pid = blockIdx.x;
  const int k = pid / T;
  const int t = pid - k * T;
  const int dk = DEST_BCAST ? 0 : k;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;    // 0..8
  const int lane = tid & 31;
  const int c0 = tid * 8;

  const int64_t d_off = (static_cast<int64_t>(dk) * T + t) * kH + c0;
  const int64_t m_off = (static_cast<int64_t>(k) * T + t) * kH + c0;

  float dv[8], mv[8];
  if constexpr (!SRC_FP16) {
    const float4 d0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dest) + d_off));
    const float4 d1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dest) + d_off + 4));
    const float4 m0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(msg) + m_off));
    const float4 m1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(msg) + m_off + 4));
    dv[0]=d0.x; dv[1]=d0.y; dv[2]=d0.z; dv[3]=d0.w; dv[4]=d1.x; dv[5]=d1.y; dv[6]=d1.z; dv[7]=d1.w;
    mv[0]=m0.x; mv[1]=m0.y; mv[2]=m0.z; mv[3]=m0.w; mv[4]=m1.x; mv[5]=m1.y; mv[6]=m1.z; mv[7]=m1.w;
  } else {
    const uint4 dr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(dest) + d_off));
    const uint4 mr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(msg) + m_off));
    const __half2* dh = reinterpret_cast<const __half2*>(&dr);
    const __half2* mh = reinterpret_cast<const __half2*>(&mr);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 df = __half22float2(dh[p]);
      const float2 mf = __half22float2(mh[p]);
      dv[2*p] = df.x; dv[2*p+1] = df.y;
      mv[2*p] = mf.x; mv[2*p+1] = mf.y;
    }
  }

  float dss = warp_sum(dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2] + dv[3]*dv[3] +
                       dv[4]*dv[4] + dv[5]*dv[5] + dv[6]*dv[6] + dv[7]*dv[7]);
  float mss = warp_sum(mv[0]*mv[0] + mv[1]*mv[1] + mv[2]*mv[2] + mv[3]*mv[3] +
                       mv[4]*mv[4] + mv[5]*mv[5] + mv[6]*mv[6] + mv[7]*mv[7]);
  __shared__ float s_d[kWarps], s_m[kWarps];
  if (lane == 0) {
    s_d[warp] = dss;
    s_m[warp] = mss;
  }
  __syncthreads();
  if (tid == 0) {
    float td = 0.0f, tm = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { td += s_d[w]; tm += s_m[w]; }
    s_d[0] = rsqrtf(td * (1.0f / kH) + eps);
    s_m[0] = rsqrtf(tm * (1.0f / kH) + eps);
  }
  __syncthreads();
  const float dinv = s_d[0];
  const float minv = s_m[0];

  const int64_t p_base = (static_cast<int64_t>(k) * T + t) * (2 * kH);
  uint4 od, om;
  __half2* ohd = reinterpret_cast<__half2*>(&od);
  __half2* ohm = reinterpret_cast<__half2*>(&om);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    ohd[p] = __halves2half2(__float2half_rn(dv[2*p] * dinv), __float2half_rn(dv[2*p+1] * dinv));
    ohm[p] = __halves2half2(__float2half_rn(mv[2*p] * minv), __float2half_rn(mv[2*p+1] * minv));
  }
  *reinterpret_cast<uint4*>(pair + p_base + c0) = od;
  *reinterpret_cast<uint4*>(pair + p_base + kH + c0) = om;
}

template <bool DEST_BCAST, bool DO_NORM, bool NORM_BCAST, bool OUT_FP16, bool SRC_FP16>
__global__ void __launch_bounds__(288, 4) msg_ctrl_epilogue_h2304_kernel(
    const void* __restrict__ dest,
    const void* __restrict__ msg,
    const __half* __restrict__ gf_raw,
    const __half* __restrict__ norm_w,
    void* __restrict__ out,
    int T,
    float norm_eps) {
  constexpr int kH = 2304;
  constexpr int kWarps = 9;
  const int pid = blockIdx.x;
  const int k = pid / T;
  const int t = pid - k * T;
  const int dk = DEST_BCAST ? 0 : k;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 8;

  const int64_t d_off = (static_cast<int64_t>(dk) * T + t) * kH + c0;
  const int64_t m_off = (static_cast<int64_t>(k) * T + t) * kH + c0;
  const int64_t gf_base = (static_cast<int64_t>(k) * T + t) * (2 * kH);

  float dv[8], mv[8];
  if constexpr (!SRC_FP16) {
    const float4 d0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dest) + d_off));
    const float4 d1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dest) + d_off + 4));
    const float4 m0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(msg) + m_off));
    const float4 m1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(msg) + m_off + 4));
    dv[0]=d0.x; dv[1]=d0.y; dv[2]=d0.z; dv[3]=d0.w; dv[4]=d1.x; dv[5]=d1.y; dv[6]=d1.z; dv[7]=d1.w;
    mv[0]=m0.x; mv[1]=m0.y; mv[2]=m0.z; mv[3]=m0.w; mv[4]=m1.x; mv[5]=m1.y; mv[6]=m1.z; mv[7]=m1.w;
  } else {
    const uint4 dr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(dest) + d_off));
    const uint4 mr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(msg) + m_off));
    const __half2* dh = reinterpret_cast<const __half2*>(&dr);
    const __half2* mh = reinterpret_cast<const __half2*>(&mr);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 df = __half22float2(dh[p]);
      const float2 mf = __half22float2(mh[p]);
      dv[2*p] = df.x; dv[2*p+1] = df.y;
      mv[2*p] = mf.x; mv[2*p+1] = mf.y;
    }
  }

  const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gf_raw + gf_base + c0));
  const uint4 fr = __ldg(reinterpret_cast<const uint4*>(gf_raw + gf_base + kH + c0));
  const __half2* gh = reinterpret_cast<const __half2*>(&gr);
  const __half2* fh = reinterpret_cast<const __half2*>(&fr);

  float res[8];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 gf = __half22float2(gh[p]);
    const float2 ff = __half22float2(fh[p]);
    res[2 * p]     = (1.0f - tanhf(ff.x)) * dv[2 * p]     + tanhf(gf.x) * mv[2 * p];
    res[2 * p + 1] = (1.0f - tanhf(ff.y)) * dv[2 * p + 1] + tanhf(gf.y) * mv[2 * p + 1];
  }

  if constexpr (DO_NORM) {
    float nss = warp_sum(res[0]*res[0] + res[1]*res[1] + res[2]*res[2] + res[3]*res[3] +
                         res[4]*res[4] + res[5]*res[5] + res[6]*res[6] + res[7]*res[7]);
    __shared__ float s_n[kWarps];
    if (lane == 0) s_n[warp] = nss;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += s_n[w];
      s_n[0] = rsqrtf(tot * (1.0f / kH) + norm_eps);
    }
    __syncthreads();
    const float ninv = s_n[0];
    const int nk = NORM_BCAST ? 0 : k;
    const uint4 nwr = __ldg(reinterpret_cast<const uint4*>(norm_w + static_cast<int64_t>(nk) * kH + c0));
    const __half2* nwh = reinterpret_cast<const __half2*>(&nwr);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 wf = __half22float2(nwh[p]);
      res[2 * p]     *= ninv * wf.x;
      res[2 * p + 1] *= ninv * wf.y;
    }
  }

  const int64_t out_off = (static_cast<int64_t>(k) * T + t) * kH + c0;
  if constexpr (OUT_FP16) {
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      oh[p] = __halves2half2(__float2half_rn(res[2 * p]), __float2half_rn(res[2 * p + 1]));
    }
    *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(out) + out_off) = ov;
  } else {
    float* of = reinterpret_cast<float*>(out) + out_off;
    *reinterpret_cast<float4*>(of) = make_float4(res[0], res[1], res[2], res[3]);
    *reinterpret_cast<float4*>(of + 4) = make_float4(res[4], res[5], res[6], res[7]);
  }
}

// ============================================================================
// 5. Fused Q/K/V/R L2-Clip + V-RMSNorm + Tau Scale (replaces 4 Triton kernels!)
//    1 warp per head! Reads strided q and r directly (ZERO .contiguous()!).
//    Total warps per CTA = nh (Q) + nkv (K) + nkv (V) + 1 (all R heads in 1 warp!)
// ============================================================================
template <bool WRITE_CACHE, bool CACHE_FP8_E5M2, bool WRITE_DENSE_KV>
__global__ void __launch_bounds__(256) qkvr_norm_clip_kernel(
    const __half* __restrict__ q_in,
    int64_t sq0,
    const __half* __restrict__ k_in,
    int64_t sk0,
    const __half* __restrict__ v_in,
    int64_t sv0,
    const __half* __restrict__ r_in,
    int64_t sr0,
    const __half* __restrict__ q_scale,   // [nh, 128]
    const __half* __restrict__ r_scale,   // [nh, 16]
    const float* __restrict__ tau,        // [T] or nullptr
    __half* __restrict__ q_out,           // [T, nh, 128]
    __half* __restrict__ k_out,           // [T, nkv, 128] or nullptr
    __half* __restrict__ v_out,           // [T, nkv, 128] or nullptr
    __half* __restrict__ r_out,           // [T, nh, 16]
    void* __restrict__ k_buf,             // [N_pool, nkv, 128] or nullptr
    void* __restrict__ v_buf,             // [N_pool, nkv, 128] or nullptr
    const void* __restrict__ cache_loc,   // [T] int32 or int64
    bool loc_is_i64,
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    float k_inv_scale,
    float v_inv_scale,
    int nh,
    int nkv,
    float qk_thresh,
    float rel_thresh,
    float eps,
    bool do_v_norm,
    const __half* __restrict__ k_sw,
    __half* __restrict__ k_scache,
    const __half* __restrict__ v_sw,
    __half* __restrict__ v_scache,
    const int64_t* __restrict__ req_slots) {
  const int t = blockIdx.x;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_items = nh + nkv + nkv + 1;
  const float tau_val = (tau != nullptr) ? __ldg(tau + t) : 1.0f;
  int64_t loc = -1;
  if constexpr (WRITE_CACHE) {
    loc = loc_is_i64 ? static_cast<const int64_t*>(cache_loc)[t]
                     : static_cast<int64_t>(static_cast<const int32_t*>(cache_loc)[t]);
  }

  for (int item = wid; item < total_items; item += (blockDim.x >> 5)) {
    if (item < nh) {
      const int h = item;
      const int d4 = lane * 4;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_in + static_cast<int64_t>(t) * sq0 + h * 128 + d4));
      const uint2 sv = __ldg(reinterpret_cast<const uint2*>(q_scale + h * 128 + d4));
      const __half2* qh = reinterpret_cast<const __half2*>(&qv);
      const __half2* sh = reinterpret_cast<const __half2*>(&sv);
      const float2 qf0 = __half22float2(qh[0]), qf1 = __half22float2(qh[1]);
      const float2 sf0 = __half22float2(sh[0]), sf1 = __half22float2(sh[1]);
      float u0 = qf0.x * sf0.x, u1 = qf0.y * sf0.y, u2 = qf1.x * sf1.x, u3 = qf1.y * sf1.y;
      const float norm = sqrtf(warp_sum(u0*u0 + u1*u1 + u2*u2 + u3*u3));
      const float clip = fminf(qk_thresh / (norm + eps), 1.0f);
      u0 *= clip; u1 *= clip; u2 *= clip; u3 *= clip;
      if (tau != nullptr) {
        u0 = __half2float(__float2half_rn(u0)) * tau_val;
        u1 = __half2float(__float2half_rn(u1)) * tau_val;
        u2 = __half2float(__float2half_rn(u2)) * tau_val;
        u3 = __half2float(__float2half_rn(u3)) * tau_val;
      }
      uint2 ov;
      __half2* oh = reinterpret_cast<__half2*>(&ov);
      oh[0] = __halves2half2(__float2half_rn(u0), __float2half_rn(u1));
      oh[1] = __halves2half2(__float2half_rn(u2), __float2half_rn(u3));
      *reinterpret_cast<uint2*>(q_out + (static_cast<int64_t>(t) * nh + h) * 128 + d4) = ov;
    } else if (item < nh + nkv) {
      const int h = item - nh;
      const int d4 = lane * 4;
      uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_in + static_cast<int64_t>(t) * sk0 + h * 128 + d4));
      if (k_sw != nullptr) {
        const int D_kv = nkv * 128;
        const int col0 = h * 128 + d4;
        const int64_t slot = req_slots[t];
        const bool vslot = (slot > 0);
        uint2 c0v = make_uint2(0u, 0u), c1v = make_uint2(0u, 0u), c2v = make_uint2(0u, 0u);
        if (vslot) {
          c0v = __ldg(reinterpret_cast<const uint2*>(k_scache + (slot * 3 + 0) * D_kv + col0));
          c1v = __ldg(reinterpret_cast<const uint2*>(k_scache + (slot * 3 + 1) * D_kv + col0));
          c2v = __ldg(reinterpret_cast<const uint2*>(k_scache + (slot * 3 + 2) * D_kv + col0));
          *reinterpret_cast<uint2*>(k_scache + (slot * 3 + 0) * D_kv + col0) = c1v;
          *reinterpret_cast<uint2*>(k_scache + (slot * 3 + 1) * D_kv + col0) = c2v;
          *reinterpret_cast<uint2*>(k_scache + (slot * 3 + 2) * D_kv + col0) = kv;
        }
        const __half* xh = reinterpret_cast<const __half*>(&kv);
        const __half* c0h = reinterpret_cast<const __half*>(&c0v);
        const __half* c1h = reinterpret_cast<const __half*>(&c1v);
        const __half* c2h = reinterpret_cast<const __half*>(&c2v);
        __half yh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 wr = __ldg(reinterpret_cast<const uint2*>(k_sw + (col0 + j) * 4));
          const __half* wh = reinterpret_cast<const __half*>(&wr);
          const float x3 = __half2float(xh[j]);
          const float acc = fmaf(__half2float(c0h[j]), __half2float(wh[0]),
                            fmaf(__half2float(c1h[j]), __half2float(wh[1]),
                            fmaf(__half2float(c2h[j]), __half2float(wh[2]),
                            fmaf(x3, __half2float(wh[3]), x3))));
          yh[j] = __float2half_rn(acc);
        }
        kv = *reinterpret_cast<const uint2*>(yh);
      }
      const __half2* kh = reinterpret_cast<const __half2*>(&kv);
      const float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
      const float norm = sqrtf(warp_sum(kf0.x*kf0.x + kf0.y*kf0.y + kf1.x*kf1.x + kf1.y*kf1.y));
      const float clip = fminf(qk_thresh / (norm + eps), 1.0f);
      const __half h0 = __float2half_rn(kf0.x * clip);
      const __half h1 = __float2half_rn(kf0.y * clip);
      const __half h2 = __float2half_rn(kf1.x * clip);
      const __half h3 = __float2half_rn(kf1.y * clip);
      uint2 ov;
      __half2* oh = reinterpret_cast<__half2*>(&ov);
      oh[0] = __halves2half2(h0, h1);
      oh[1] = __halves2half2(h2, h3);
      if constexpr (WRITE_DENSE_KV) {
        *reinterpret_cast<uint2*>(k_out + (static_cast<int64_t>(t) * nkv + h) * 128 + d4) = ov;
      }
      if constexpr (WRITE_CACHE) {
        if (loc >= 0) {
          if constexpr (!CACHE_FP8_E5M2) {
            *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(k_buf) + loc * stride_ks + h * stride_kh + d4) = ov;
          } else {
            const uint16_t b0 = (k_inv_scale == 1.0f) ? __half_as_ushort(h0) : __half_as_ushort(__float2half_rn(__half2float(h0) * k_inv_scale));
            const uint16_t b1 = (k_inv_scale == 1.0f) ? __half_as_ushort(h1) : __half_as_ushort(__float2half_rn(__half2float(h1) * k_inv_scale));
            const uint16_t b2 = (k_inv_scale == 1.0f) ? __half_as_ushort(h2) : __half_as_ushort(__float2half_rn(__half2float(h2) * k_inv_scale));
            const uint16_t b3 = (k_inv_scale == 1.0f) ? __half_as_ushort(h3) : __half_as_ushort(__float2half_rn(__half2float(h3) * k_inv_scale));
            const uint32_t p = static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b0)) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b1)) << 8) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b2)) << 16) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b3)) << 24);
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(k_buf) + loc * stride_ks + h * stride_kh + d4) = p;
          }
        }
      }
    } else if (item < nh + 2 * nkv) {
      const int h = item - nh - nkv;
      const int d4 = lane * 4;
      uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_in + static_cast<int64_t>(t) * sv0 + h * 128 + d4));
      if (v_sw != nullptr) {
        const int D_kv = nkv * 128;
        const int col0 = h * 128 + d4;
        const int64_t slot = req_slots[t];
        const bool vslot = (slot > 0);
        uint2 c0v = make_uint2(0u, 0u), c1v = make_uint2(0u, 0u), c2v = make_uint2(0u, 0u);
        if (vslot) {
          c0v = __ldg(reinterpret_cast<const uint2*>(v_scache + (slot * 3 + 0) * D_kv + col0));
          c1v = __ldg(reinterpret_cast<const uint2*>(v_scache + (slot * 3 + 1) * D_kv + col0));
          c2v = __ldg(reinterpret_cast<const uint2*>(v_scache + (slot * 3 + 2) * D_kv + col0));
          *reinterpret_cast<uint2*>(v_scache + (slot * 3 + 0) * D_kv + col0) = c1v;
          *reinterpret_cast<uint2*>(v_scache + (slot * 3 + 1) * D_kv + col0) = c2v;
          *reinterpret_cast<uint2*>(v_scache + (slot * 3 + 2) * D_kv + col0) = vv;
        }
        const __half* xh = reinterpret_cast<const __half*>(&vv);
        const __half* c0h = reinterpret_cast<const __half*>(&c0v);
        const __half* c1h = reinterpret_cast<const __half*>(&c1v);
        const __half* c2h = reinterpret_cast<const __half*>(&c2v);
        __half yh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 wr = __ldg(reinterpret_cast<const uint2*>(v_sw + (col0 + j) * 4));
          const __half* wh = reinterpret_cast<const __half*>(&wr);
          const float x3 = __half2float(xh[j]);
          const float acc = fmaf(__half2float(c0h[j]), __half2float(wh[0]),
                            fmaf(__half2float(c1h[j]), __half2float(wh[1]),
                            fmaf(__half2float(c2h[j]), __half2float(wh[2]),
                            fmaf(x3, __half2float(wh[3]), x3))));
          yh[j] = __float2half_rn(acc);
        }
        vv = *reinterpret_cast<const uint2*>(yh);
      }
      uint2 ov = vv;
      __half h0, h1, h2, h3;
      if (!do_v_norm) {
        const __half* vh_raw = reinterpret_cast<const __half*>(&vv);
        h0 = vh_raw[0]; h1 = vh_raw[1]; h2 = vh_raw[2]; h3 = vh_raw[3];
      } else {
        const __half2* vh = reinterpret_cast<const __half2*>(&vv);
        const float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);
        const float ss = warp_sum(vf0.x*vf0.x + vf0.y*vf0.y + vf1.x*vf1.x + vf1.y*vf1.y);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        h0 = __float2half_rn(vf0.x * inv);
        h1 = __float2half_rn(vf0.y * inv);
        h2 = __float2half_rn(vf1.x * inv);
        h3 = __float2half_rn(vf1.y * inv);
        __half2* oh = reinterpret_cast<__half2*>(&ov);
        oh[0] = __halves2half2(h0, h1);
        oh[1] = __halves2half2(h2, h3);
      }
      if constexpr (WRITE_DENSE_KV) {
        *reinterpret_cast<uint2*>(v_out + (static_cast<int64_t>(t) * nkv + h) * 128 + d4) = ov;
      }
      if constexpr (WRITE_CACHE) {
        if (loc >= 0) {
          if constexpr (!CACHE_FP8_E5M2) {
            *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(v_buf) + loc * stride_vs + h * stride_vh + d4) = ov;
          } else {
            const uint16_t b0 = (v_inv_scale == 1.0f) ? __half_as_ushort(h0) : __half_as_ushort(__float2half_rn(__half2float(h0) * v_inv_scale));
            const uint16_t b1 = (v_inv_scale == 1.0f) ? __half_as_ushort(h1) : __half_as_ushort(__float2half_rn(__half2float(h1) * v_inv_scale));
            const uint16_t b2 = (v_inv_scale == 1.0f) ? __half_as_ushort(h2) : __half_as_ushort(__float2half_rn(__half2float(h2) * v_inv_scale));
            const uint16_t b3 = (v_inv_scale == 1.0f) ? __half_as_ushort(h3) : __half_as_ushort(__float2half_rn(__half2float(h3) * v_inv_scale));
            const uint32_t p = static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b0)) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b1)) << 8) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b2)) << 16) |
                               (static_cast<uint32_t>(fp16_bits_to_e5m2_satfinite_rn(b3)) << 24);
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(v_buf) + loc * stride_vs + h * stride_vh + d4) = p;
          }
        }
      }
    } else {
      const int half_w = lane >> 4;
      const int d = lane & 15;
      for (int h_base = 0; h_base < nh; h_base += 2) {
        const int h = h_base + half_w;
        float u = 0.0f;
        if (h < nh) {
          u = __half2float(__ldg(r_in + static_cast<int64_t>(t) * sr0 + h * 16 + d)) *
              __half2float(__ldg(r_scale + h * 16 + d));
        }
        float ss = u * u;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        if (h < nh) {
          float y = u * fminf(rel_thresh / (sqrtf(ss) + eps), 1.0f);
          if (tau != nullptr) {
            y = __half2float(__float2half_rn(y)) * tau_val;
          }
          r_out[(static_cast<int64_t>(t) * nh + h) * 16 + d] = __float2half_rn(y);
        }
      }
    }
  }
}

// ============================================================================
// 6. Fast 4-Tap Causal ShortConvolution (Vectorized W-load + 4-row extend tiling)
// ============================================================================
template <bool IS_DYNAMIC, int MODE>
__global__ void __launch_bounds__(256) sconv4_forward_kernel(
    const __half* __restrict__ X,
    int64_t sx0,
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
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;

  if constexpr (MODE == 1 && !IS_DYNAMIC) {
    // Extend static fast-path: process 4 consecutive rows per thread (reuses W & sliding X!)
    const int row0 = blockIdx.y * 4;
    if (row0 >= rows) return;
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(W + col * 4));
    const __half* wh = reinterpret_cast<const __half*>(&wraw);
    const float w0 = __half2float(wh[0]);
    const float w1 = __half2float(wh[1]);
    const float w2 = __half2float(wh[2]);
    const float w3 = __half2float(wh[3]);

    for (int dr = 0; dr < 4; ++dr) {
      const int row = row0 + dr;
      if (row >= rows) break;
      const int seq = seq_idx_map[row];
      const int bos = qo_indptr[seq];
      const int64_t slot = req_slots[seq];
      const bool valid_slot = (slot > 0);
      auto load_src = [&](int src) -> float {
        if (src >= bos) return __half2float(__ldg(X + static_cast<int64_t>(src) * sx0 + col));
        if (valid_slot) return __half2float(__ldg(Cache + (slot * 3 + (src - bos + 3)) * D + col));
        return 0.0f;
      };
      const float x_cur = __half2float(__ldg(X + static_cast<int64_t>(row) * sx0 + col));
      const float acc = fmaf(load_src(row - 3), w0,
                        fmaf(load_src(row - 2), w1,
                        fmaf(load_src(row - 1), w2,
                        fmaf(x_cur, w3, x_cur))));
      Y[static_cast<int64_t>(row) * D + col] = __float2half_rn(acc);
    }
    return;
  }

  const int row = blockIdx.y;
  if (row >= rows) return;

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
  const float current = __half2float(__ldg(X + static_cast<int64_t>(row) * sx0 + col));

  float ws[4];
  if constexpr (!IS_DYNAMIC) {
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(W + col * 4));
    const __half* wh = reinterpret_cast<const __half*>(&wraw);
    ws[0] = __half2float(wh[0]);
    ws[1] = __half2float(wh[1]);
    ws[2] = __half2float(wh[2]);
    ws[3] = __half2float(wh[3]);
  }

  float acc = 0.0f;
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const int lag = IS_DYNAMIC ? tap : (3 - tap);
    const int src = row - lag;
    float val = 0.0f;
    if (src >= bos) {
      val = __half2float(__ldg(X + static_cast<int64_t>(src) * sx0 + col));
    } else if (valid_slot) {
      const int cache_tap = src - bos + 3;
      val = __half2float(__ldg(Cache + (slot * 3 + cache_tap) * D + col));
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
      w_val = __half2float(__ldg(W + tap * D + col)) +
              __half2float(__ldg(Dyn + (static_cast<int64_t>(row) * n_heads + h) * 4 + tap));
    } else {
      w_val = ws[tap];
    }
    acc = fmaf(val, w_val, acc);
  }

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
    int64_t sx0,
    __half* __restrict__ Cache,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ qo_indptr,
    int batch_size,
    int D) {
  const int seq = blockIdx.y;
  if (seq >= batch_size) return;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;
  const int64_t slot = req_slots[seq];
  if (slot <= 0) return;

  const int bos = qo_indptr[seq];
  const int eos = qo_indptr[seq + 1];
  const int len = eos - bos;
  if (len <= 0) return;

  __half old_c[3];
  old_c[0] = Cache[(slot * 3 + 0) * D + col];
  old_c[1] = Cache[(slot * 3 + 1) * D + col];
  old_c[2] = Cache[(slot * 3 + 2) * D + col];

#pragma unroll
  for (int out_t = 0; out_t < 3; ++out_t) {
    const int src = eos - 3 + out_t;
    __half val;
    if (src >= bos) {
      val = X[static_cast<int64_t>(src) * sx0 + col];
    } else {
      val = old_c[src - bos + 3];
    }
    Cache[(slot * 3 + out_t) * D + col] = val;
  }
}

__global__ void __launch_bounds__(256) sconv4_commit_verify_kernel(
    __half* __restrict__ Cache,
    const __half* __restrict__ VerifyWin,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ commit_lens,
    int batch_size,
    int num_streams,
    int max_slots,
    int verify_width,
    int D) {
  const int stream_idx = blockIdx.z;
  const int seq = blockIdx.y;
  if (stream_idx >= num_streams || seq >= batch_size) return;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;
  const int64_t slot = req_slots[seq];
  const int clen = commit_lens[seq];
  if (slot <= 0 || clen <= 0) return;
  const int step = min(clen - 1, verify_width - 1);

  const int64_t c_base = (static_cast<int64_t>(stream_idx) * max_slots + slot) * 3 * D + col;
  const int64_t v_base =
      ((static_cast<int64_t>(stream_idx) * max_slots + slot) * verify_width + step) * 3 * D + col;
  Cache[c_base + 0 * D] = VerifyWin[v_base + 0 * D];
  Cache[c_base + 1 * D] = VerifyWin[v_base + 1 * D];
  Cache[c_base + 2 * D] = VerifyWin[v_base + 2 * D];
}

// ============================================================================
// 7. Volta hmma.884 BM=64 BN=32 Zero-Transpose Flash-Attention + GateSink (Prefill)
//    256 threads (8 warps x 8 Q-rows = 64 Q-rows/CTA), 2 CTAs/SM (39.9 KB SMEM)!
//    Parallel K+V uint4 loads, SM70_HMMA_RR for P@V (ZERO V transpose!), __syncwarp()!
// ============================================================================
constexpr int kAttnBM = 64;
constexpr int kAttnBN = 64;
constexpr int kAttnD = 128;
constexpr int kAttnQStride = 136;
constexpr int kAttnVStride = 160;  // 128 + 32 pad -> bank-conflict-free in P@V HMMA!
constexpr int kAttnPStride = 68;   // 64 + 4 pad (8B aligned for uint2 P loads!)

struct alignas(128) FlashAttnSmem64 {
  alignas(16) __half q[kAttnBM * kAttnQStride];   // 17,408 B (pre-scaled by scale_log2)
  alignas(16) __half kv[kAttnBN * kAttnVStride];  // 20,480 B (K w/ stride 136, then V w/ stride 160!)
  union {
    alignas(16) __half p[kAttnBM * kAttnPStride]; //  8,704 B
    alignas(16) __half wrel[128 * 16];            //  4,096 B
  } u;
  alignas(16) __half r[kAttnBM * 16];             //  2,048 B (pre-scaled by kLog2e!)
};                                                // Total = 48,640 B (47.5 KB -> 2 CTAs/SM!)

__device__ __forceinline__ int64_t ld_idx_i64(const void* ptr, bool is_i64, int64_t idx) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float dot16_smem_h2(const __half* a, const __half* b) {
  const uint4 a0 = *reinterpret_cast<const uint4*>(a);
  const uint4 a1 = *reinterpret_cast<const uint4*>(a + 8);
  const uint4 b0 = *reinterpret_cast<const uint4*>(b);
  const uint4 b1 = *reinterpret_cast<const uint4*>(b + 8);
  const __half2* ah0 = reinterpret_cast<const __half2*>(&a0);
  const __half2* ah1 = reinterpret_cast<const __half2*>(&a1);
  const __half2* bh0 = reinterpret_cast<const __half2*>(&b0);
  const __half2* bh1 = reinterpret_cast<const __half2*>(&b1);
  __half2 acc0 = __hmul2(ah0[0], bh0[0]);
  __half2 acc1 = __hmul2(ah1[0], bh1[0]);
  acc0 = __hfma2(ah0[1], bh0[1], acc0);
  acc1 = __hfma2(ah1[1], bh1[1], acc1);
  acc0 = __hfma2(ah0[2], bh0[2], acc0);
  acc1 = __hfma2(ah1[2], bh1[2], acc1);
  acc0 = __hfma2(ah0[3], bh0[3], acc0);
  acc1 = __hfma2(ah1[3], bh1[3], acc1);
  const float2 f = __half22float2(__hadd2(acc0, acc1));
  return f.x + f.y;
}

__device__ __forceinline__ void attn64_qk_bias_step(
    FlashAttnSmem64& sm,
    int d_lo,
    bool tile_has_bias,
    int ext_len,
    int prefix_len,
    int m_block_base,
    int start_n,
    int n_limit,
    bool is_ext_phase,
    int window,
    int extent,
    int warp,
    int qp,
    int rA,
    int lr0,
    int lr1,
    int c0_rel,
    int c1_rel,
    float s0_acc[8],
    float s1_acc[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) { s0_acc[i] = 0.f; s1_acc[i] = 0.f; }

  const __half* q_ptr = sm.q + (warp * 8 + rA) * kAttnQStride;
  const __half* k0_ptr = sm.kv + (qp * 8 + rA) * kAttnQStride;
  const __half* k1_ptr = sm.kv + ((32 + qp * 8) + rA) * kAttnQStride;

#pragma unroll
  for (int ku = 0; ku < 16; ++ku) {
    const uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + ku * 8);
    const uint4 kb0 = *reinterpret_cast<const uint4*>(k0_ptr + ku * 8);
    const uint4 kb1 = *reinterpret_cast<const uint4*>(k1_ptr + ku * 8);
    const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
    const unsigned* B0 = reinterpret_cast<const unsigned*>(&kb0);
    const unsigned* B1 = reinterpret_cast<const unsigned*>(&kb1);
    SM70_HMMA_RC(s0_acc, A[0], A[1], B0[0], B0[1]);
    SM70_HMMA_RC(s1_acc, A[0], A[1], B1[0], B1[1]);
    SM70_HMMA_RC(s0_acc, A[2], A[3], B0[2], B0[3]);
    SM70_HMMA_RC(s1_acc, A[2], A[3], B1[2], B1[3]);
  }

  const int m_idx0 = m_block_base + warp * 8 + lr0;
  const int m_idx1 = m_block_base + warp * 8 + lr1;
  const bool valid_m0 = (m_idx0 < ext_len);
  const bool valid_m1 = (m_idx1 < ext_len);
  const int q_pos0 = prefix_len + m_idx0;
  const int q_pos1 = prefix_len + m_idx1;
  const __half* r_row0 = sm.r + (warp * 8 + lr0) * 16;
  const __half* r_row1 = sm.r + (warp * 8 + lr1) * 16;

  const int cols[4] = {c0_rel, c0_rel + 1, c1_rel, c1_rel + 1};
  const int r0_map[4] = {0, 1, 4, 5};
  const int r1_map[4] = {2, 3, 6, 7};

  auto apply_half = [&](int n_off, float s_acc[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n_local = start_n + n_off + cols[j];
      const bool valid_n = (n_local < n_limit);
      const int k_pos = is_ext_phase ? (prefix_len + n_local) : n_local;
      {
        const int dist = q_pos0 - k_pos;
        bool ok = valid_m0 && valid_n && (!is_ext_phase || dist >= 0);
        if (window >= 0) ok = ok && (dist <= window);
        if (ok) {
          float score = s_acc[r0_map[j]];
          if (tile_has_bias && dist >= 0 && dist < extent) {
            score += dot16_smem_h2(r_row0, sm.u.wrel + (dist - d_lo) * 16);
          }
          s_acc[r0_map[j]] = score;
        } else {
          s_acc[r0_map[j]] = -FLT_MAX;
        }
      }
      {
        const int dist = q_pos1 - k_pos;
        bool ok = valid_m1 && valid_n && (!is_ext_phase || dist >= 0);
        if (window >= 0) ok = ok && (dist <= window);
        if (ok) {
          float score = s_acc[r1_map[j]];
          if (tile_has_bias && dist >= 0 && dist < extent) {
            score += dot16_smem_h2(r_row1, sm.u.wrel + (dist - d_lo) * 16);
          }
          s_acc[r1_map[j]] = score;
        } else {
          s_acc[r1_map[j]] = -FLT_MAX;
        }
      }
    }
  };
  apply_half(0, s0_acc);
  apply_half(32, s1_acc);
}

__device__ __forceinline__ void attn64_softmax_store_p(
    FlashAttnSmem64& sm,
    const float s0_acc[8],
    const float s1_acc[8],
    int warp,
    int lr0,
    int lr1,
    int c0_rel,
    int c1_rel,
    float& m0,
    float& l0,
    float& m1,
    float& l1,
    float o_acc[4][8]) {
  float tile_max0 = fmaxf(
      fmaxf(fmaxf(s0_acc[0], s0_acc[1]), fmaxf(s0_acc[4], s0_acc[5])),
      fmaxf(fmaxf(s1_acc[0], s1_acc[1]), fmaxf(s1_acc[4], s1_acc[5])));
  float tile_max1 = fmaxf(
      fmaxf(fmaxf(s0_acc[2], s0_acc[3]), fmaxf(s0_acc[6], s0_acc[7])),
      fmaxf(fmaxf(s1_acc[2], s1_acc[3]), fmaxf(s1_acc[6], s1_acc[7])));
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

  const int r0_map[4] = {0, 1, 4, 5};
  const int r1_map[4] = {2, 3, 6, 7};
  float p0a[4], p1a[4], p0b[4], p1b[4];
  float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p0a[j] = (s0_acc[r0_map[j]] <= -1e30f) ? 0.0f : exp2f(s0_acc[r0_map[j]] - m0_ref);
    p1a[j] = (s0_acc[r1_map[j]] <= -1e30f) ? 0.0f : exp2f(s0_acc[r1_map[j]] - m1_ref);
    p0b[j] = (s1_acc[r0_map[j]] <= -1e30f) ? 0.0f : exp2f(s1_acc[r0_map[j]] - m0_ref);
    p1b[j] = (s1_acc[r1_map[j]] <= -1e30f) ? 0.0f : exp2f(s1_acc[r1_map[j]] - m1_ref);
    sum0 += p0a[j] + p0b[j];
    sum1 += p1a[j] + p1b[j];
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
    o_acc[db][0] *= alpha0; o_acc[db][1] *= alpha0; o_acc[db][4] *= alpha0; o_acc[db][5] *= alpha0;
    o_acc[db][2] *= alpha1; o_acc[db][3] *= alpha1; o_acc[db][6] *= alpha1; o_acc[db][7] *= alpha1;
  }

  __half* p_row0 = sm.u.p + (warp * 8 + lr0) * kAttnPStride;
  __half* p_row1 = sm.u.p + (warp * 8 + lr1) * kAttnPStride;
  *reinterpret_cast<__half2*>(p_row0 + c0_rel) = __halves2half2(__float2half_rn(p0a[0]), __float2half_rn(p0a[1]));
  *reinterpret_cast<__half2*>(p_row0 + c1_rel) = __halves2half2(__float2half_rn(p0a[2]), __float2half_rn(p0a[3]));
  *reinterpret_cast<__half2*>(p_row1 + c0_rel) = __halves2half2(__float2half_rn(p1a[0]), __float2half_rn(p1a[1]));
  *reinterpret_cast<__half2*>(p_row1 + c1_rel) = __halves2half2(__float2half_rn(p1a[2]), __float2half_rn(p1a[3]));
  *reinterpret_cast<__half2*>(p_row0 + 32 + c0_rel) = __halves2half2(__float2half_rn(p0b[0]), __float2half_rn(p0b[1]));
  *reinterpret_cast<__half2*>(p_row0 + 32 + c1_rel) = __halves2half2(__float2half_rn(p0b[2]), __float2half_rn(p0b[3]));
  *reinterpret_cast<__half2*>(p_row1 + 32 + c0_rel) = __halves2half2(__float2half_rn(p1b[0]), __float2half_rn(p1b[1]));
  *reinterpret_cast<__half2*>(p_row1 + 32 + c1_rel) = __halves2half2(__float2half_rn(p1b[2]), __float2half_rn(p1b[3]));
}

__device__ __forceinline__ void attn64_pv_step(
    const FlashAttnSmem64& sm,
    int warp,
    int qp,
    int hi16,
    int rA,
    int kB,
    float o_acc[4][8]) {
  const __half* p_ld = sm.u.p + (warp * 8 + rA) * kAttnPStride;
#pragma unroll
  for (int ku = 0; ku < 16; ++ku) {
    const uint2 pv = *reinterpret_cast<const uint2*>(p_ld + ku * 4);
    const __half* v_row = sm.kv + (ku * 4 + kB) * kAttnVStride + qp * 8 + (hi16 ? 4 : 0);
#pragma unroll
    for (int db = 0; db < 4; ++db) {
      const uint2 vv = *reinterpret_cast<const uint2*>(v_row + db * 32);
      SM70_HMMA_RR(o_acc[db], pv.x, pv.y, vv.x, vv.y);
    }
  }
}

template <bool IS_FP8_E5M2>
__global__ void __launch_bounds__(256, 2) rel_extend_flash_gatesink_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ R,
    const __half* __restrict__ RelProjT,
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
    int64_t stride_rt,
    int64_t stride_rh,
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

  __shared__ FlashAttnSmem64 sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __half2 sc_h2 = __float2half2_rn(scale_log2);
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx = step * 256 + tid;
    const int r = idx >> 4;
    const int d8 = (idx & 15) * 8;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (m_block_base + r < ext_len) {
      const int64_t q_off =
          static_cast<int64_t>(q_start + m_block_base + r) * stride_qt + h * stride_qh + d8;
      qv = __ldg(reinterpret_cast<const uint4*>(Q + q_off));
      __half2* qh2 = reinterpret_cast<__half2*>(&qv);
#pragma unroll
      for (int p = 0; p < 4; ++p) qh2[p] = __hmul2(qh2[p], sc_h2);
    }
    *reinterpret_cast<uint4*>(&sm.q[r * kAttnQStride + d8]) = qv;
  }
  if (tid < 128) {
    constexpr float kLog2e = 1.4426950408889634f;
    const __half2 l2_h2 = __float2half2_rn(kLog2e);
    const int r = tid >> 1;
    const int d8 = (tid & 1) * 8;
    uint4 rv = make_uint4(0, 0, 0, 0);
    if (m_block_base + r < ext_len) {
      const int64_t r_off =
          static_cast<int64_t>(q_start + m_block_base + r) * stride_rt + h * stride_rh + d8;
      rv = __ldg(reinterpret_cast<const uint4*>(R + r_off));
      __half2* rh2 = reinterpret_cast<__half2*>(&rv);
#pragma unroll
      for (int p = 0; p < 4; ++p) rh2[p] = __hmul2(rh2[p], l2_h2);
    }
    *reinterpret_cast<uint4*>(&sm.r[r * 16 + d8]) = rv;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int c0_rel = qp * 8 + (((lane >> 1) & 1) << 1);
  const int c1_rel = c0_rel + 4;

  const int q_pos_min = prefix_len + m_block_base;
  const int q_pos_max = prefix_len + min(ext_len, m_block_base + kAttnBM) - 1;

  float m0 = -FLT_MAX, l0 = 0.0f;
  float m1 = -FLT_MAX, l1 = 0.0f;
  float o_acc[4][8];
#pragma unroll
  for (int db = 0; db < 4; ++db)
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[db][i] = 0.0f;

  // Phase 1: Prefix KV from paged buffer (BN = 64)
  int pref_start = 0;
  if (window >= 0) {
    int earliest = prefix_len + m_block_base - window;
    if (earliest > 0) pref_start = (earliest / kAttnBN) * kAttnBN;
  }
  for (int start_n = pref_start; start_n < prefix_len; start_n += kAttnBN) {
    const int k_pos_min = start_n;
    const int k_pos_max = min(prefix_len, start_n + kAttnBN) - 1;
    const int d_lo = max(0, q_pos_min - k_pos_max);
    const int d_hi = min(extent - 1, q_pos_max - k_pos_min);
    const bool tile_has_bias = (d_lo <= d_hi);
    if (tile_has_bias) {
      const int d_cnt = d_hi - d_lo + 1;
      if (tid < d_cnt * 2) {
        const int dr = tid >> 1;
        const int d8 = (tid & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.u.wrel[dr * 16 + d8]) =
            __ldg(reinterpret_cast<const uint4*>(RelProjT + static_cast<int64_t>(d_lo + dr) * 16 + d8));
      }
    }
    // Load K [64, 128] into sm.kv (stride kAttnQStride = 136)
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = step * 256 + tid;
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (start_n + r < prefix_len) {
        const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + start_n + r);
        if constexpr (!IS_FP8_E5M2) {
          kv = __ldg(reinterpret_cast<const uint4*>(
              reinterpret_cast<const __half*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d8));
        } else {
          const uint2 rawk = __ldg(reinterpret_cast<const uint2*>(
              reinterpret_cast<const uint8_t*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d8));
          const uint8_t* bk = reinterpret_cast<const uint8_t*>(&rawk);
          __half* kh = reinterpret_cast<__half*>(&kv);
#pragma unroll
          for (int j = 0; j < 8; ++j) kh[j] = __float2half_rn(decode_fp8_e5m2(bk[j]) * k_descale);
        }
      }
      *reinterpret_cast<uint4*>(&sm.kv[r * kAttnQStride + d8]) = kv;
    }
    __syncthreads();

    float s0_acc[8], s1_acc[8];
    attn64_qk_bias_step(
        sm, d_lo, tile_has_bias, ext_len, prefix_len,
        m_block_base, start_n, prefix_len, false, window, extent,
        warp, qp, rA, lr0, lr1, c0_rel, c1_rel, s0_acc, s1_acc);
    __syncthreads();

    // Now safe to overwrite sm.kv (with V) AND sm.u.p (over sm.u.wrel) in parallel!
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = step * 256 + tid;
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (start_n + r < prefix_len) {
        const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + start_n + r);
        if constexpr (!IS_FP8_E5M2) {
          vv = __ldg(reinterpret_cast<const uint4*>(
              reinterpret_cast<const __half*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d8));
        } else {
          const uint2 rawv = __ldg(reinterpret_cast<const uint2*>(
              reinterpret_cast<const uint8_t*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d8));
          const uint8_t* bv = reinterpret_cast<const uint8_t*>(&rawv);
          __half* vh = reinterpret_cast<__half*>(&vv);
#pragma unroll
          for (int j = 0; j < 8; ++j) vh[j] = __float2half_rn(decode_fp8_e5m2(bv[j]) * v_descale);
        }
      }
      *reinterpret_cast<uint4*>(&sm.kv[r * kAttnVStride + d8]) = vv;
    }
    attn64_softmax_store_p(sm, s0_acc, s1_acc, warp, lr0, lr1, c0_rel, c1_rel, m0, l0, m1, l1, o_acc);
    __syncthreads();

    attn64_pv_step(sm, warp, qp, hi16, rA, kB, o_acc);
    __syncthreads();
  }

  // Phase 2: Causal extend KV directly from contiguous K_Ext / V_Ext (BN = 64)
  int ext_start = 0;
  if (window >= 0) {
    int earliest = m_block_base - window;
    if (earliest > 0) ext_start = (earliest / kAttnBN) * kAttnBN;
  }
  const int ext_end = min(ext_len, m_block_base + kAttnBM);
  for (int start_n = ext_start; start_n < ext_end; start_n += kAttnBN) {
    const int k_pos_min = prefix_len + start_n;
    const int k_pos_max = prefix_len + min(ext_len, start_n + kAttnBN) - 1;
    const int d_lo = max(0, q_pos_min - k_pos_max);
    const int d_hi = min(extent - 1, q_pos_max - k_pos_min);
    const bool tile_has_bias = (d_lo <= d_hi);
    if (tile_has_bias) {
      const int d_cnt = d_hi - d_lo + 1;
      if (tid < d_cnt * 2) {
        const int dr = tid >> 1;
        const int d8 = (tid & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.u.wrel[dr * 16 + d8]) =
            __ldg(reinterpret_cast<const uint4*>(RelProjT + static_cast<int64_t>(d_lo + dr) * 16 + d8));
      }
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = step * 256 + tid;
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (start_n + r < ext_len) {
        const int64_t row_e = q_start + start_n + r;
        kv = __ldg(reinterpret_cast<const uint4*>(
            K_Ext + row_e * stride_kt_ext + kvh * stride_kh_ext + d8));
      }
      *reinterpret_cast<uint4*>(&sm.kv[r * kAttnQStride + d8]) = kv;
    }
    __syncthreads();

    float s0_acc[8], s1_acc[8];
    attn64_qk_bias_step(
        sm, d_lo, tile_has_bias, ext_len, prefix_len,
        m_block_base, start_n, ext_len, true, window, extent,
        warp, qp, rA, lr0, lr1, c0_rel, c1_rel, s0_acc, s1_acc);
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = step * 256 + tid;
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (start_n + r < ext_len) {
        const int64_t row_e = q_start + start_n + r;
        vv = __ldg(reinterpret_cast<const uint4*>(
            V_Ext + row_e * stride_vt_ext + kvh * stride_vh_ext + d8));
      }
      *reinterpret_cast<uint4*>(&sm.kv[r * kAttnVStride + d8]) = vv;
    }
    attn64_softmax_store_p(sm, s0_acc, s1_acc, warp, lr0, lr1, c0_rel, c1_rel, m0, l0, m1, l1, o_acc);
    __syncthreads();

    attn64_pv_step(sm, warp, qp, hi16, rA, kB, o_acc);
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

constexpr int kMaxGroup = 4;

__device__ __forceinline__ float warp_rel_dot16(float r_lane, float w_lane, int lane) {
  float p = (lane < 16) ? (r_lane * w_lane) : 0.0f;
  p += __shfl_xor_sync(0xffffffffu, p, 8);
  p += __shfl_xor_sync(0xffffffffu, p, 4);
  p += __shfl_xor_sync(0xffffffffu, p, 2);
  p += __shfl_xor_sync(0xffffffffu, p, 1);
  return __shfl_sync(0xffffffffu, p, 0);
}

template <bool IS_DECODE, bool IS_FP8_E5M2>
__global__ void __launch_bounds__(32, 16) rel_split_kv_stage1_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ R,
    const __half* __restrict__ RelProjT,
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
    int64_t stride_rt,
    int64_t stride_rh,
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
  float r_reg[kMaxGroup];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    r_reg[g] = 0.0f;
    if (g < group) {
      const int h = kvh * group + g;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + q_row * stride_qt + h * stride_qh + d4));
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      const float2 f0 = __half22float2(qh2[0]);
      const float2 f1 = __half22float2(qh2[1]);
      q_reg[g][0] = f0.x * scale; q_reg[g][1] = f0.y * scale;
      q_reg[g][2] = f1.x * scale; q_reg[g][3] = f1.y * scale;
      if (lane < 16) {
        r_reg[g] = __half2float(__ldg(R + q_row * stride_rt + h * stride_rh + lane));
      }
    }
  }

  float m_g[kMaxGroup], l_g[kMaxGroup], o_g[kMaxGroup][4];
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
  const int chunk = max(4, ((active_len + splits - 1) / splits + 3) & ~3);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, kv_len);

  for (int pos = s0; pos < s1; ++pos) {
    const int dist = q_pos - pos;
    if (dist < 0 || (window >= 0 && dist > window)) continue;

    const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + pos);
    float kf[4], vf[4];
    if constexpr (!IS_FP8_E5M2) {
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
      const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
      const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
      const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
      const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
      kf[0] = kf0.x; kf[1] = kf0.y; kf[2] = kf1.x; kf[3] = kf1.y;
      vf[0] = vf0.x; vf[1] = vf0.y; vf[2] = vf1.x; vf[3] = vf1.y;
    } else {
      const uint32_t rawk = __ldg(reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const uint8_t*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
      const uint32_t rawv = __ldg(reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const uint8_t*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
      kf[0] = decode_fp8_e5m2(rawk & 0xFFu) * k_descale;
      kf[1] = decode_fp8_e5m2((rawk >> 8) & 0xFFu) * k_descale;
      kf[2] = decode_fp8_e5m2((rawk >> 16) & 0xFFu) * k_descale;
      kf[3] = decode_fp8_e5m2((rawk >> 24) & 0xFFu) * k_descale;
      vf[0] = decode_fp8_e5m2(rawv & 0xFFu) * v_descale;
      vf[1] = decode_fp8_e5m2((rawv >> 8) & 0xFFu) * v_descale;
      vf[2] = decode_fp8_e5m2((rawv >> 16) & 0xFFu) * v_descale;
      vf[3] = decode_fp8_e5m2((rawv >> 24) & 0xFFu) * v_descale;
    }

    float w_lane = 0.0f;
    const bool has_rel = (dist < extent);
    if (has_rel && lane < 16) {
      w_lane = __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
    }

#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        float p_dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                      q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
        if (has_rel && lane < 16) p_dot += r_reg[g] * w_lane;
        const float dot = warp_sum(p_dot);
        const float m_new = fmaxf(m_g[g], dot);
        const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
        const float p = __expf(dot - m_new);
        l_g[g] = l_g[g] * alpha + p;
        m_g[g] = m_new;
#pragma unroll
        for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
      }
    }
  }

  if constexpr (!IS_DECODE) {
    if (split == 0) {
      for (int j = 0; j <= qi; ++j) {
        const int dist = qi - j;
        if (window >= 0 && dist > window) continue;
        const int64_t k_row = q_start + j;
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(
            K_Ext + k_row * stride_kt_ext + kvh * stride_kh_ext + d4));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(
            V_Ext + k_row * stride_vt_ext + kvh * stride_vh_ext + d4));
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

        float w_lane = 0.0f;
        const bool has_rel = (dist < extent);
        if (has_rel && lane < 16) {
          w_lane = __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
        }

#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            float p_dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                          q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
            if (has_rel && lane < 16) p_dot += r_reg[g] * w_lane;
            const float dot = warp_sum(p_dot);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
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

// Single-Pass Fused SWA Decode Attention + GateSink (active_len <= 1024 -> ALL 40 SWA layers!)
// 1 CTA per (head, batch), 256 threads (8 warps split KV in SMEM) -> ZERO Mid_O/Mid_ML, ZERO reduce launch!
template <bool IS_FP8_E5M2>
__global__ void __launch_bounds__(256, 3) rel_decode_1pass_gatesink_kernel(
    const __half* __restrict__ Q,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ R,
    const __half* __restrict__ RelProjT,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sinks,
    __half* __restrict__ Y,
    const void* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    bool kv_ind_is_i64,
    bool kv_idx_is_i64,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    int64_t stride_rt,
    int64_t stride_rh,
    int64_t stride_gt,
    int64_t stride_st,
    int heads,
    int group,
    int window,
    int extent,
    float scale,
    float k_descale,
    float v_descale) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int kvh = h / group;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int d4 = lane * 4;

  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int kv_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const int q_pos = kv_len - 1;

  int eff_start = 0;
  if (window >= 0) {
    int earliest = q_pos - window;
    if (earliest > 0) eff_start = earliest;
  }
  const int active_len = max(0, kv_len - eff_start);
  const int chunk = max(1, (active_len + 7) >> 3);
  const int s0 = eff_start + warp * chunk;
  const int s1 = min(s0 + chunk, kv_len);

  float m_v = -FLT_MAX, l_v = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  if (s0 < s1) {
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + static_cast<int64_t>(b) * stride_qt + h * stride_qh + d4));
    const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
    const float2 qf0 = __half22float2(qh2[0]);
    const float2 qf1 = __half22float2(qh2[1]);
    const float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;
    const float r_reg = (lane < 16) ? __half2float(__ldg(R + static_cast<int64_t>(b) * stride_rt + h * stride_rh + lane)) : 0.0f;

    for (int pos = s0; pos < s1; ++pos) {
      const int dist = q_pos - pos;
      const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + pos);
      float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
      if constexpr (!IS_FP8_E5M2) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(
            reinterpret_cast<const __half*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(
            reinterpret_cast<const __half*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 ka = __half22float2(kh2[0]), kb = __half22float2(kh2[1]);
        const float2 va = __half22float2(vh2[0]), vb = __half22float2(vh2[1]);
        kf0 = ka.x; kf1 = ka.y; kf2 = kb.x; kf3 = kb.y;
        vf0 = va.x; vf1 = va.y; vf2 = vb.x; vf3 = vb.y;
      } else {
        const uint32_t rawk = __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
        const uint32_t rawv = __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
        kf0 = decode_fp8_e5m2(rawk & 0xFFu) * k_descale;
        kf1 = decode_fp8_e5m2((rawk >> 8) & 0xFFu) * k_descale;
        kf2 = decode_fp8_e5m2((rawk >> 16) & 0xFFu) * k_descale;
        kf3 = decode_fp8_e5m2((rawk >> 24) & 0xFFu) * k_descale;
        vf0 = decode_fp8_e5m2(rawv & 0xFFu) * v_descale;
        vf1 = decode_fp8_e5m2((rawv >> 8) & 0xFFu) * v_descale;
        vf2 = decode_fp8_e5m2((rawv >> 16) & 0xFFu) * v_descale;
        vf3 = decode_fp8_e5m2((rawv >> 24) & 0xFFu) * v_descale;
      }
      float p_dot = q0 * kf0 + q1 * kf1 + q2 * kf2 + q3 * kf3;
      if (dist < extent && lane < 16) {
        p_dot += r_reg * __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
      }
      const float dot = warp_sum(p_dot);
      const float m_new = fmaxf(m_v, dot);
      const float alpha = (m_v <= -1e30f) ? 0.0f : __expf(m_v - m_new);
      const float p = __expf(dot - m_new);
      l_v = l_v * alpha + p;
      m_v = m_new;
      o0 = o0 * alpha + p * vf0;
      o1 = o1 * alpha + p * vf1;
      o2 = o2 * alpha + p * vf2;
      o3 = o3 * alpha + p * vf3;
    }
  }

  __shared__ float sm_o[8][128];
  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  *reinterpret_cast<float4*>(&sm_o[warp][d4]) = make_float4(o0, o1, o2, o3);
  if (lane == 0) {
    sm_m[warp] = m_v;
    sm_l[warp] = l_v;
  }
  __syncthreads();

  if (tid < 128) {
    float m_acc = -FLT_MAX, l_acc = 0.0f, o_acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float lw = sm_l[w];
      if (lw <= 0.0f) continue;
      const float mw = sm_m[w];
      const float ow = sm_o[w][tid];
      const float m_new = fmaxf(m_acc, mw);
      const float alpha = (m_acc <= -1e30f) ? 0.0f : __expf(m_acc - m_new);
      const float beta = __expf(mw - m_new);
      l_acc = l_acc * alpha + lw * beta;
      o_acc = o_acc * alpha + ow * beta;
      m_acc = m_new;
    }
    float val = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
    const float lse = (l_acc > 0.0f) ? (m_acc + logf(l_acc)) : -FLT_MAX;
    const float gate = __half2float(__ldg(Gate + static_cast<int64_t>(b) * stride_gt + h * 128 + tid));
    const float sink = __half2float(__ldg(Sinks + static_cast<int64_t>(b) * stride_st + h));
    val = val * fast_sigmoid(gate) * fast_sigmoid(lse - sink);
    Y[(static_cast<int64_t>(b) * heads + h) * 128 + tid] = __float2half_rn(val);
  }
}

template <bool IS_FP8_E5M2>
__global__ void __launch_bounds__(32, 32) rel_split_kv_decode_qhead_stage1_kernel(
    const __half* __restrict__ Q,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ R,
    const __half* __restrict__ RelProjT,
    float* __restrict__ Mid_O,
    float* __restrict__ Mid_ML,
    const void* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    bool kv_ind_is_i64,
    bool kv_idx_is_i64,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_ks,
    int64_t stride_kh,
    int64_t stride_vs,
    int64_t stride_vh,
    int64_t stride_rt,
    int64_t stride_rh,
    int heads,
    int group,
    int splits,
    int window,
    int extent,
    float scale,
    float k_descale,
    float v_descale) {
  const int split = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh / heads;
  const int h = bh % heads;
  const int kvh = h / group;
  const int lane = threadIdx.x;
  const int d4 = lane * 4;

  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int kv_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const int q_pos = kv_len - 1;

  int eff_start = 0;
  if (window >= 0) {
    int earliest = q_pos - window;
    if (earliest > 0) eff_start = earliest;
  }
  const int active_len = max(0, kv_len - eff_start);
  const int chunk = max(4, ((active_len + splits - 1) / splits + 3) & ~3);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, kv_len);

  const int64_t slot = (static_cast<int64_t>(b) * heads + h) * splits + split;
  if (s0 >= s1) {
    *reinterpret_cast<float4*>(Mid_O + slot * kAttnD + d4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane == 0) {
      Mid_ML[slot * 2 + 0] = -FLT_MAX;
      Mid_ML[slot * 2 + 1] = 0.0f;
    }
    return;
  }

  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + static_cast<int64_t>(b) * stride_qt + h * stride_qh + d4));
  const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
  const float2 qf0 = __half22float2(qh2[0]);
  const float2 qf1 = __half22float2(qh2[1]);
  const float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;
  const float r_reg = (lane < 16) ? __half2float(__ldg(R + static_cast<int64_t>(b) * stride_rt + h * stride_rh + lane)) : 0.0f;

  float m_v = -FLT_MAX, l_v = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int pos = s0; pos < s1; ++pos) {
    const int dist = q_pos - pos;
    const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + pos);
    float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
    if constexpr (!IS_FP8_E5M2) {
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
      const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
      const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
      const float2 ka = __half22float2(kh2[0]), kb = __half22float2(kh2[1]);
      const float2 va = __half22float2(vh2[0]), vb = __half22float2(vh2[1]);
      kf0 = ka.x; kf1 = ka.y; kf2 = kb.x; kf3 = kb.y;
      vf0 = va.x; vf1 = va.y; vf2 = vb.x; vf3 = vb.y;
    } else {
      const uint32_t rawk = __ldg(reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const uint8_t*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
      const uint32_t rawv = __ldg(reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const uint8_t*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
      kf0 = decode_fp8_e5m2(rawk & 0xFFu) * k_descale;
      kf1 = decode_fp8_e5m2((rawk >> 8) & 0xFFu) * k_descale;
      kf2 = decode_fp8_e5m2((rawk >> 16) & 0xFFu) * k_descale;
      kf3 = decode_fp8_e5m2((rawk >> 24) & 0xFFu) * k_descale;
      vf0 = decode_fp8_e5m2(rawv & 0xFFu) * v_descale;
      vf1 = decode_fp8_e5m2((rawv >> 8) & 0xFFu) * v_descale;
      vf2 = decode_fp8_e5m2((rawv >> 16) & 0xFFu) * v_descale;
      vf3 = decode_fp8_e5m2((rawv >> 24) & 0xFFu) * v_descale;
    }
    float p_dot = q0 * kf0 + q1 * kf1 + q2 * kf2 + q3 * kf3;
    if (dist < extent && lane < 16) {
      p_dot += r_reg * __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
    }
    const float dot = warp_sum(p_dot);
    const float m_new = fmaxf(m_v, dot);
    const float alpha = (m_v <= -1e30f) ? 0.0f : __expf(m_v - m_new);
    const float p = __expf(dot - m_new);
    l_v = l_v * alpha + p;
    m_v = m_new;
    o0 = o0 * alpha + p * vf0;
    o1 = o1 * alpha + p * vf1;
    o2 = o2 * alpha + p * vf2;
    o3 = o3 * alpha + p * vf3;
  }

  *reinterpret_cast<float4*>(Mid_O + slot * kAttnD + d4) = make_float4(o0, o1, o2, o3);
  if (lane == 0) {
    Mid_ML[slot * 2 + 0] = m_v;
    Mid_ML[slot * 2 + 1] = l_v;
  }
}

template <bool IS_FP8_E5M2>
__global__ void __launch_bounds__(256, 3) rel_split_kv_verify8_stage1_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const void* __restrict__ K_Buf,
    const void* __restrict__ V_Buf,
    const __half* __restrict__ R,
    const __half* __restrict__ RelProjT,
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
    int64_t stride_rt,
    int64_t stride_rh,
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
  const int qi = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d4 = lane * 4;

  const int q_start = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b));
  const int ext_len = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b + 1)) - q_start;
  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int kv_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const bool valid_q = (qi < ext_len);
  const int64_t q_row = q_start + qi;
  const int q_pos = kv_len + qi;

  float q_reg[kMaxGroup][4];
  float r_reg[kMaxGroup];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    r_reg[g] = 0.0f;
    if (valid_q && g < group) {
      const int h = kvh * group + g;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + q_row * stride_qt + h * stride_qh + d4));
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      const float2 f0 = __half22float2(qh2[0]);
      const float2 f1 = __half22float2(qh2[1]);
      q_reg[g][0] = f0.x * scale; q_reg[g][1] = f0.y * scale;
      q_reg[g][2] = f1.x * scale; q_reg[g][3] = f1.y * scale;
      if (lane < 16) {
        r_reg[g] = __half2float(__ldg(R + q_row * stride_rt + h * stride_rh + lane));
      }
    }
  }

  float m_g[kMaxGroup], l_g[kMaxGroup], o_g[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    m_g[g] = -FLT_MAX;
    l_g[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_g[g][i] = 0.0f;
  }

  int eff_start = 0;
  if (window >= 0) {
    int earliest = kv_len - window;
    if (earliest > 0) eff_start = earliest;
  }
  const int active_len = max(0, kv_len - eff_start);
  const int chunk = max(8, ((active_len + splits - 1) / splits + 7) & ~7);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, kv_len);

  __shared__ alignas(16) __half sk[8][136];
  __shared__ alignas(16) __half sv[8][136];

  for (int base = s0; base < s1; base += 8) {
    const int load_pos = base + qi;
    if (load_pos < s1) {
      const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + load_pos);
      if constexpr (!IS_FP8_E5M2) {
        *reinterpret_cast<uint2*>(&sk[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
            reinterpret_cast<const __half*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
        *reinterpret_cast<uint2*>(&sv[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
            reinterpret_cast<const __half*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
      } else {
        const uint32_t rawk = __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(K_Buf) + loc * stride_ks + kvh * stride_kh + d4));
        const uint32_t rawv = __ldg(reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(V_Buf) + loc * stride_vs + kvh * stride_vh + d4));
        __half2 kh0 = __halves2half2(__float2half_rn(decode_fp8_e5m2(rawk & 0xFFu) * k_descale),
                                     __float2half_rn(decode_fp8_e5m2((rawk >> 8) & 0xFFu) * k_descale));
        __half2 kh1 = __halves2half2(__float2half_rn(decode_fp8_e5m2((rawk >> 16) & 0xFFu) * k_descale),
                                     __float2half_rn(decode_fp8_e5m2((rawk >> 24) & 0xFFu) * k_descale));
        __half2 vh0 = __halves2half2(__float2half_rn(decode_fp8_e5m2(rawv & 0xFFu) * v_descale),
                                     __float2half_rn(decode_fp8_e5m2((rawv >> 8) & 0xFFu) * v_descale));
        __half2 vh1 = __halves2half2(__float2half_rn(decode_fp8_e5m2((rawv >> 16) & 0xFFu) * v_descale),
                                     __float2half_rn(decode_fp8_e5m2((rawv >> 24) & 0xFFu) * v_descale));
        *reinterpret_cast<uint2*>(&sk[qi][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&kh0), *reinterpret_cast<uint32_t*>(&kh1));
        *reinterpret_cast<uint2*>(&sv[qi][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&vh0), *reinterpret_cast<uint32_t*>(&vh1));
      }
    }
    __syncthreads();

    const int n_valid = min(8, s1 - base);
    if (valid_q) {
      for (int p_off = 0; p_off < n_valid; ++p_off) {
        const int pos = base + p_off;
        const int dist = q_pos - pos;
        if (dist < 0 || (window >= 0 && dist > window)) continue;
        const uint2 kv = *reinterpret_cast<const uint2*>(&sk[p_off][d4]);
        const uint2 vv = *reinterpret_cast<const uint2*>(&sv[p_off][d4]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        float w_lane = 0.0f;
        const bool has_rel = (dist < extent);
        if (has_rel && lane < 16) {
          w_lane = __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
        }
#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            float p_dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                          q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
            if (has_rel && lane < 16) p_dot += r_reg[g] * w_lane;
            const float dot = warp_sum(p_dot);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
          }
        }
      }
    }
    __syncthreads();
  }

  if (split == 0) {
    if (valid_q) {
      *reinterpret_cast<uint2*>(&sk[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          K_Ext + q_row * stride_kt_ext + kvh * stride_kh_ext + d4));
      *reinterpret_cast<uint2*>(&sv[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          V_Ext + q_row * stride_vt_ext + kvh * stride_vh_ext + d4));
    }
    __syncthreads();
    if (valid_q) {
      for (int j = 0; j <= qi; ++j) {
        const int dist = qi - j;
        if (window >= 0 && dist > window) continue;
        const uint2 kv = *reinterpret_cast<const uint2*>(&sk[j][d4]);
        const uint2 vv = *reinterpret_cast<const uint2*>(&sv[j][d4]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        float w_lane = 0.0f;
        const bool has_rel = (dist < extent);
        if (has_rel && lane < 16) {
          w_lane = __half2float(__ldg(RelProjT + static_cast<int64_t>(dist) * 16 + lane));
        }
#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            float p_dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                          q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
            if (has_rel && lane < 16) p_dot += r_reg[g] * w_lane;
            const float dot = warp_sum(p_dot);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
          }
        }
      }
    }
  }

  if (valid_q) {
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
// 9. Native SM70 Split-KV DSpark Draft Attention (Replaces 3.3ms Triton _fwd_kernel!)
// ============================================================================
template <bool IS_CAUSAL>
__global__ void __launch_bounds__(256, 3) dspark_draft_attn_stage1_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_Ext,
    const __half* __restrict__ V_Ext,
    const __half* __restrict__ K_Buf,
    const __half* __restrict__ V_Buf,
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
    int heads,
    int kv_heads,
    int group,
    int splits,
    int window,
    float scale) {
  const int split = blockIdx.x;
  const int bk = blockIdx.y;
  const int b = bk / kv_heads;
  const int kvh = bk % kv_heads;
  const int qi = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d4 = lane * 4;

  const int q_start = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b));
  const int ext_len = static_cast<int>(ld_idx_i64(qo_indptr, qo_is_i64, b + 1)) - q_start;
  const int kv_start = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b));
  const int prefix_len = static_cast<int>(ld_idx_i64(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const bool valid_q = (qi < ext_len);
  const int64_t q_row = q_start + qi;
  const int q_pos = prefix_len + qi;

  float q_reg[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (valid_q && g < group) {
      const int h = kvh * group + g;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + q_row * stride_qt + h * stride_qh + d4));
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      const float2 f0 = __half22float2(qh2[0]);
      const float2 f1 = __half22float2(qh2[1]);
      q_reg[g][0] = f0.x * scale; q_reg[g][1] = f0.y * scale;
      q_reg[g][2] = f1.x * scale; q_reg[g][3] = f1.y * scale;
    }
  }

  float m_g[kMaxGroup], l_g[kMaxGroup], o_g[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    m_g[g] = -FLT_MAX;
    l_g[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_g[g][i] = 0.0f;
  }

  int eff_start = 0;
  if (window > 0) {
    int earliest = prefix_len - window;
    if (earliest > 0) eff_start = earliest;
  }
  const int active_len = max(0, prefix_len - eff_start);
  const int chunk = max(8, ((active_len + splits - 1) / splits + 7) & ~7);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, prefix_len);

  __shared__ alignas(16) __half sk[8][136];
  __shared__ alignas(16) __half sv[8][136];

  for (int base = s0; base < s1; base += 8) {
    const int load_pos = base + qi;
    if (load_pos < s1) {
      const int64_t loc = ld_idx_i64(kv_indices, kv_idx_is_i64, kv_start + load_pos);
      *reinterpret_cast<uint2*>(&sk[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          K_Buf + loc * stride_ks + kvh * stride_kh + d4));
      *reinterpret_cast<uint2*>(&sv[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          V_Buf + loc * stride_vs + kvh * stride_vh + d4));
    }
    __syncthreads();

    const int n_valid = min(8, s1 - base);
    if (valid_q) {
      for (int p_off = 0; p_off < n_valid; ++p_off) {
        const int pos = base + p_off;
        if (window > 0 && q_pos > pos + window) continue;
        const uint2 kv = *reinterpret_cast<const uint2*>(&sk[p_off][d4]);
        const uint2 vv = *reinterpret_cast<const uint2*>(&sv[p_off][d4]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            const float dot = warp_sum(q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                                       q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3]);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
          }
        }
      }
    }
    __syncthreads();
  }

  if (split == 0) {
    if (valid_q) {
      *reinterpret_cast<uint2*>(&sk[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          K_Ext + q_row * stride_kt_ext + kvh * stride_kh_ext + d4));
      *reinterpret_cast<uint2*>(&sv[qi][d4]) = __ldg(reinterpret_cast<const uint2*>(
          V_Ext + q_row * stride_vt_ext + kvh * stride_vh_ext + d4));
    }
    __syncthreads();
    if (valid_q) {
      const int j_end = IS_CAUSAL ? (qi + 1) : ext_len;
      for (int j = 0; j < j_end; ++j) {
        if (window > 0 && qi > j + window) continue;
        const uint2 kv = *reinterpret_cast<const uint2*>(&sk[j][d4]);
        const uint2 vv = *reinterpret_cast<const uint2*>(&sv[j][d4]);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            const float dot = warp_sum(q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] +
                                       q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3]);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e30f) ? 0.0f : __expf(m_g[g] - m_new);
            const float p = __expf(dot - m_new);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_g[g][i] = o_g[g][i] * alpha + p * vf[i];
          }
        }
      }
    }
  }

  if (valid_q) {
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
}

__global__ void __launch_bounds__(128) dspark_draft_attn_reduce_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_ML,
    __half* __restrict__ Y,
    int64_t stride_yt,
    int64_t stride_yh,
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
  const float val = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
  Y[q_row * stride_yt + h * stride_yh + d] = __float2half_rn(val);
}


// ============================================================================
// 10. Ultra-Fast Volta SM70 FP16 Dense GEMV (M=1..4) & Zero-SplitK HMMA (M=5..128)
//     Supports unified single-launch KVQR cross-source projection (src_k, src_v, src_q)!
// ============================================================================
__device__ __forceinline__ float dot8_u4_f32(uint4 a, uint4 b) {
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* bh = reinterpret_cast<const __half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __half22float2(ah[i]);
    const float2 fb = __half22float2(bh[i]);
    s = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, s));
  }
  return s;
}

template <int M_STATIC, bool HAS_CROSS, bool IS_W8>
__global__ void __launch_bounds__(128, 4) dense_fp16_gemv_kernel(
    const __half* __restrict__ X_q,
    const __half* __restrict__ X_k,
    const __half* __restrict__ X_v,
    const void* __restrict__ W,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ Bias,
    __half* __restrict__ Out,
    int M, int N, int K, int sk, int skv) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const __half* X = X_q;
  if constexpr (HAS_CROSS) {
    X = (n < sk) ? X_k : ((n < skv) ? X_v : X_q);
  }

  const int k_u4 = K >> 3;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  if constexpr (!IS_W8) {
    const uint4* w_row = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(W) + static_cast<int64_t>(n) * K);
    for (int ku = lane; ku < k_u4; ku += 32) {
      const uint4 wv = __ldcs(w_row + ku);
#pragma unroll
      for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + ku);
          acc[m] += dot8_u4_f32(xv, wv);
        }
      }
    }
  } else {
    const uint2* w_row = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(W) + static_cast<int64_t>(n) * K);
    for (int ku = lane; ku < k_u4; ku += 32) {
      const uint4 wv = dequant_u8x8_to_u4(__ldcs(w_row + ku));
#pragma unroll
      for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + ku);
          acc[m] += dot8_u4_f32(xv, wv);
        }
      }
    }
  }

  const float sc = IS_W8 ? __half2float(__ldg(W_scale + n)) : 1.0f;
  const float b = (Bias != nullptr) ? __half2float(__ldg(Bias + n)) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = warp_sum(acc[m]) * sc;
      if (lane == 0) Out[static_cast<int64_t>(m) * N + n] = __float2half_rn(v + b);
    }
  }
}

// Zero-SplitK Volta HMMA.884 GEMM for M=5..128 (BM=8 w/ BK=128 or BM=16 w/ BK=64, BN=16!)
// Supports batched (grid.z = batch) AND fused kvqr_cross (sk, skv multiples of 16)!
template <int BM, bool HAS_CROSS, bool IS_W8>
__global__ void __launch_bounds__(128, 4) dense_fp16_hmma_bn16_kernel(
    const __half* __restrict__ X_q,
    const __half* __restrict__ X_k,
    const __half* __restrict__ X_v,
    const void* __restrict__ W,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ Bias,
    __half* __restrict__ Out,
    int M, int N, int K, int sk, int skv) {
  // BM == 8:  BK = 128, 4 warps split K into 4x32, 1 M-group (8 rows) x 2 N-tiles (16 cols)
  // BM == 16: BK = 64,  warps 0,1 handle m=0..7 (split K into 2x32); warps 2,3 handle m=8..15 (split K into 2x32)
  constexpr int BK = (BM == 8) ? 128 : 64;
  constexpr int kS = BK + 8;

  const int n0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * BM;
  const int batch_id = blockIdx.z;
  if (n0 >= N || m0 >= M) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __half* X_base = X_q + static_cast<int64_t>(batch_id) * M * K;
  if constexpr (HAS_CROSS) {
    X_base = (n0 < sk) ? (X_k + static_cast<int64_t>(batch_id) * M * K)
                       : ((n0 < skv) ? (X_v + static_cast<int64_t>(batch_id) * M * K)
                                     : (X_q + static_cast<int64_t>(batch_id) * M * K));
  }
  const __half* W_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(W) + static_cast<int64_t>(batch_id) * N * K);
  const uint8_t* W_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(W) + static_cast<int64_t>(batch_id) * N * K) : nullptr;
  const __half* Ws_base = IS_W8 ? (W_scale + static_cast<int64_t>(batch_id) * N) : nullptr;
  __half* O_base = Out + static_cast<int64_t>(batch_id) * M * N;

  __shared__ alignas(16) __half sA[2][BM * kS];
  __shared__ alignas(16) __half sB[2][16 * kS];
  __shared__ float sRed[4][8][16];

  const int k_tiles = K / BK;
  auto load_tile = [&](int stage, int kt) {
    const int k_off = kt * BK;
    if constexpr (BM == 8) {
      const int rA = tid >> 4;
      const int cA = (tid & 15) * 8;
      uint4 va = make_uint4(0, 0, 0, 0);
      if (m0 + rA < M) va = __ldg(reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m0 + rA) * K + k_off + cA));
      *reinterpret_cast<uint4*>(&sA[stage][rA * kS + cA]) = va;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int idx = s * 128 + tid;
        const int rB = idx >> 4;
        const int cB = (idx & 15) * 8;
        uint4 vb = make_uint4(0, 0, 0, 0);
        if (n0 + rB < N) {
          if constexpr (!IS_W8) {
            vb = __ldcs(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(n0 + rB) * K + k_off + cB));
          } else {
            vb = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(n0 + rB) * K + k_off + cB)));
          }
        }
        *reinterpret_cast<uint4*>(&sB[stage][rB * kS + cB]) = vb;
      }
    } else {
      const int r = tid >> 3;
      const int c = (tid & 7) * 8;
      uint4 va = make_uint4(0, 0, 0, 0);
      uint4 vb = make_uint4(0, 0, 0, 0);
      if (m0 + r < M) va = __ldg(reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m0 + r) * K + k_off + c));
      if (n0 + r < N) {
        if constexpr (!IS_W8) {
          vb = __ldcs(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(n0 + r) * K + k_off + c));
        } else {
          vb = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(n0 + r) * K + k_off + c)));
        }
      }
      *reinterpret_cast<uint4*>(&sA[stage][r * kS + c]) = va;
      *reinterpret_cast<uint4*>(&sB[stage][r * kS + c]) = vb;
    }
  };

  load_tile(0, 0);
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int w_m = (BM == 8) ? 0 : (warp >> 1);
  const int w_k = (BM == 8) ? warp : (warp & 1);
  const int k_sub = w_k * 32;

  float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < k_tiles) load_tile(nxt, kt + 1);

    const __half* pA = &sA[cur][(w_m * 8 + rA_l) * kS + k_sub];
    const __half* pB0 = &sB[cur][rA_l * kS + k_sub];
    const __half* pB1 = &sB[cur][(8 + rA_l) * kS + k_sub];
    // For qp in 0..3: quad pair qp handles k-slice? Wait: SM70_HMMA_RC maps qp=0..3 to N-cols 0..31?
    // Check SM70_HMMA_RC mapping in attn64_tile_step:
    //   In attn64_tile_step: A_ptr = sm.q[(warp*8 + rA)], B_ptr = sm.k[(qp*8 + rA)],
    //   and lane outputs rows lr0=(lane&1)+(hi16?4:0), lr1=lr0+2, cols c0=qp*8+((lane>>1)&1)*2, c1=c0+4!
    //   Here BN=16 (only 2 N-blocks of 8: qp_n = qp & 1, and qp_k = qp >> 1 splits k by 2?!)
    //   Even simpler: keep standard 8x8 tile (qp=0..1 -> N=0..15, qp=2..3 -> duplicate OR split K across qp>>1!!).
    //   WAIT: in mma.sync.m8n8k4, ALL 32 lanes of a warp compute a SINGLE 16x16 or 4x(8x8) tile where
    //   quad-pair (lane>>2)&3 chooses WHICH of 4 independent 8x8 tiles!
    //   So qp=0 computes N[0..7] for k_slice 0, qp=1 computes N[8..15] for k_slice 0,
    //      qp=2 computes N[0..7] for k_slice 1, qp=3 computes N[8..15] for k_slice 1!!
    //   That computes 16 K-elements per 2 HMMA instructions with ZERO wasted lanes!!
    const int n_blk = (qp & 1) * 8;
    const int k_qp = (qp >> 1) * 16;  // qp 0,1 -> k+0..15; qp 2,3 -> k+16..31
    const __half* pA_q = &sA[cur][(w_m * 8 + rA_l) * kS + k_sub + k_qp];
    const __half* pB_q = &sB[cur][(n_blk + rA_l) * kS + k_sub + k_qp];
#pragma unroll
    for (int ku = 0; ku < 2; ++ku) {
      const uint4 qa = *reinterpret_cast<const uint4*>(pA_q + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB_q + ku * 8);
      const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A[0], A[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A[2], A[3], B[2], B[3]);
    }
    __syncthreads();
  }

  // Handle K remainder if K % BK != 0 (e.g., K=768 % 128 == 0, K=2304 % 128 == 0, K=4608 % 128 == 0, K=64 % 64 == 0!)
  // Note: for K=64 with BM=8, we dispatch BM=16 (BK=64) so K % BK == 0 ALWAYS!

  // Reduce qp=2,3 into qp=0,1 via warp shuffle (xor 8 switches qp 0<->2 and 1<->3!)
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c0[i] += __shfl_xor_sync(0xffffffffu, c0[i], 8);
  }

  // Store warp partial [8][16] into sRed[warp] (only qp=0,1 write!)
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = (qp & 1) * 8 + (((lane >> 1) & 1) << 1);
  const int lc1 = lc0 + 4;
  if (qp < 2) {
    sRed[warp][lr0][lc0 + 0] = c0[0]; sRed[warp][lr0][lc0 + 1] = c0[1];
    sRed[warp][lr1][lc0 + 0] = c0[2]; sRed[warp][lr1][lc0 + 1] = c0[3];
    sRed[warp][lr0][lc1 + 0] = c0[4]; sRed[warp][lr0][lc1 + 1] = c0[5];
    sRed[warp][lr1][lc1 + 0] = c0[6]; sRed[warp][lr1][lc1 + 1] = c0[7];
  }
  __syncthreads();

  if constexpr (BM == 8) {
    const int rm = tid >> 4;
    const int cn = tid & 15;
    if (m0 + rm < M && n0 + cn < N) {
      const float sc = IS_W8 ? __half2float(__ldg(Ws_base + n0 + cn)) : 1.0f;
      float v = (sRed[0][rm][cn] + sRed[1][rm][cn] + sRed[2][rm][cn] + sRed[3][rm][cn]) * sc;
      if (Bias != nullptr) v += __half2float(__ldg(Bias + n0 + cn));
      O_base[static_cast<int64_t>(m0 + rm) * N + n0 + cn] = __float2half_rn(v);
    }
  } else {
    const int rm0 = tid >> 4;
    const int cn = tid & 15;
    if (n0 + cn < N) {
      const float sc = IS_W8 ? __half2float(__ldg(Ws_base + n0 + cn)) : 1.0f;
      const float b = (Bias != nullptr) ? __half2float(__ldg(Bias + n0 + cn)) : 0.0f;
      if (m0 + rm0 < M) {
        float v = (sRed[0][rm0][cn] + sRed[1][rm0][cn]) * sc + b;
        O_base[static_cast<int64_t>(m0 + rm0) * N + n0 + cn] = __float2half_rn(v);
      }
      if (m0 + 8 + rm0 < M) {
        float v = (sRed[2][rm0][cn] + sRed[3][rm0][cn]) * sc + b;
        O_base[static_cast<int64_t>(m0 + 8 + rm0) * N + n0 + cn] = __float2half_rn(v);
      }
    }
  }
}

// ============================================================================
// 11. Fast Router GEMV (128 CTAs x 128 threads, reads W[128, 2304] ONCE for M<=16!)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4) router_gemv_f32_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Logits,
    int M, int E, int K) {
  const int e = blockIdx.x;
  if (e >= E) return;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;

  const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * K);
  const int k_u4 = K >> 3;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 128) {
    const uint4 wv = __ldcs(w_row + ku);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + ku);
        acc[m] += dot8_u4_f32(xv, wv);
      }
    }
  }

  __shared__ float s_w[4][M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = warp_sum(acc[m]);
      if (lane == 0) s_w[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    Logits[static_cast<int64_t>(tid) * E + e] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
  }
}

// ============================================================================
// 12. Fast Small-T MsgCtrl Down (R=64, K=4608) & GF (N=4608, K=64) GEMV Kernels
// ============================================================================
template <int T_STATIC, bool IS_W8>
__global__ void __launch_bounds__(128, 4) msg_ctrl_down_gemv_kernel(
    const __half* __restrict__ Pair,
    const void* __restrict__ DownW,
    const __half* __restrict__ DownS,
    __half* __restrict__ H_out,
    int T, int R, int K) {
  const int r = blockIdx.x;
  const int k = blockIdx.y;
  if (r >= R) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __half* x_base = Pair + static_cast<int64_t>(k) * T * K;
  const int k_u4 = K >> 3;
  float acc[T_STATIC];
#pragma unroll
  for (int t = 0; t < T_STATIC; ++t) acc[t] = 0.0f;

  if constexpr (!IS_W8) {
    const uint4* w_row = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(DownW) + (static_cast<int64_t>(k) * R + r) * K);
    for (int ku = tid; ku < k_u4; ku += 128) {
      const uint4 wv = __ldcs(w_row + ku);
#pragma unroll
      for (int t = 0; t < T_STATIC; ++t) {
        if (t < T) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(t) * K) + ku);
          acc[t] += dot8_u4_f32(xv, wv);
        }
      }
    }
  } else {
    const uint2* w_row = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(DownW) + (static_cast<int64_t>(k) * R + r) * K);
    for (int ku = tid; ku < k_u4; ku += 128) {
      const uint4 wv = dequant_u8x8_to_u4(__ldcs(w_row + ku));
#pragma unroll
      for (int t = 0; t < T_STATIC; ++t) {
        if (t < T) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(t) * K) + ku);
          acc[t] += dot8_u4_f32(xv, wv);
        }
      }
    }
  }
  __shared__ float s_w[4][T_STATIC];
#pragma unroll
  for (int t = 0; t < T_STATIC; ++t) {
    if (t < T) {
      float v = warp_sum(acc[t]);
      if (lane == 0) s_w[warp][t] = v;
    }
  }
  __syncthreads();
  if (tid < T) {
    const float sc = IS_W8 ? __half2float(__ldg(DownS + static_cast<int64_t>(k) * R + r)) : 1.0f;
    const float tot = (s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid]) * sc;
    H_out[(static_cast<int64_t>(k) * T + tid) * R + r] = __float2half_rn(tot);
  }
}

template <int T_STATIC, bool IS_W8>
__global__ void __launch_bounds__(128, 4) msg_ctrl_gf_gemv_kernel(
    const __half* __restrict__ H_in,
    const void* __restrict__ GfW,
    const __half* __restrict__ GfS,
    __half* __restrict__ GfOut,
    int T, int N) {
  const int k = blockIdx.y;
  const int n0 = blockIdx.x * 16;
  const int tid = threadIdx.x;
  const int row_in_cta = tid >> 3;
  const int sub = tid & 7;
  const int n = n0 + row_in_cta;

  __shared__ alignas(16) __half sH[T_STATIC][64];
  const int total_u4 = T * 8;
  if (tid < total_u4) {
    const int t = tid >> 3;
    const int c8 = (tid & 7) * 8;
    *reinterpret_cast<uint4*>(&sH[t][c8]) =
        __ldg(reinterpret_cast<const uint4*>(H_in + (static_cast<int64_t>(k) * T + t) * 64 + c8));
  }
  __syncthreads();

  if (n >= N) return;
  uint4 wv;
  if constexpr (!IS_W8) {
    wv = __ldcs(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(GfW) + (static_cast<int64_t>(k) * N + n) * 64) + sub);
  } else {
    wv = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(GfW) + (static_cast<int64_t>(k) * N + n) * 64) + sub));
  }
  const float sc = IS_W8 ? __half2float(__ldg(GfS + static_cast<int64_t>(k) * N + n)) : 1.0f;
#pragma unroll
  for (int t = 0; t < T_STATIC; ++t) {
    if (t < T) {
      const uint4 hv = *reinterpret_cast<const uint4*>(&sH[t][sub * 8]);
      float s = dot8_u4_f32(hv, wv);
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      if (sub == 0) {
        GfOut[(static_cast<int64_t>(k) * T + t) * N + n] = __float2half_rn(s * sc);
      }
    }
  }
}

// ============================================================================
// 13. Fused MLP Sconv4 + Finalize Layer (Eliminates 48 finalize_layer launches + 1.8GB!)
// ============================================================================
template <int MODE, bool INPLACE>
__global__ void __launch_bounds__(256) sconv4_finalize_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Cache,
    __half* __restrict__ VerifyWin,
    const int64_t* __restrict__ req_slots,
    const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ seq_idx_map,
    const __half* __restrict__ AttnOut,
    float* __restrict__ Partial,
    int rows,
    int D,
    int verify_width) {
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= D) return;

  const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(W + col * 4));
  const __half* wh = reinterpret_cast<const __half*>(&wraw);
  const float w0 = __half2float(wh[0]);
  const float w1 = __half2float(wh[1]);
  const float w2 = __half2float(wh[2]);
  const float w3 = __half2float(wh[3]);

  if constexpr (MODE == 1) {
    const int row0 = blockIdx.y * 4;
    if (row0 >= rows) return;
    for (int dr = 0; dr < 4; ++dr) {
      const int row = row0 + dr;
      if (row >= rows) break;
      const int seq = seq_idx_map[row];
      const int bos = qo_indptr[seq];
      const int64_t slot = req_slots[seq];
      const bool valid_slot = (slot > 0);
      auto load_src = [&](int src) -> float {
        if (src >= bos) return __half2float(__ldg(X + static_cast<int64_t>(src) * D + col));
        if (valid_slot) return __half2float(__ldg(Cache + (slot * 3 + (src - bos + 3)) * D + col));
        return 0.0f;
      };
      const float x3 = __half2float(__ldg(X + static_cast<int64_t>(row) * D + col));
      const float x2 = load_src(row - 1);
      const float x1 = load_src(row - 2);
      const float x0 = load_src(row - 3);
      const float y_conv = __half2float(__float2half_rn(fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, fmaf(x3, w3, x3))))));
      const int64_t off = static_cast<int64_t>(row) * D + col;
      const float a = __half2float(__ldg(AttnOut + off));
      if constexpr (INPLACE) {
        Partial[off] += a + y_conv;
      } else {
        Partial[off] = a + y_conv;
      }
    }
    return;
  }

  const int row = blockIdx.y;
  if (row >= rows) return;

  if constexpr (MODE == 0) {
    const int64_t slot = req_slots[row];
    const float x3 = __half2float(__ldg(X + static_cast<int64_t>(row) * D + col));
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    if (slot > 0) {
      const int64_t cbase = slot * 3 * D + col;
      x0 = __half2float(Cache[cbase + 0 * D]);
      x1 = __half2float(Cache[cbase + 1 * D]);
      x2 = __half2float(Cache[cbase + 2 * D]);
      Cache[cbase + 0 * D] = __float2half_rn(x1);
      Cache[cbase + 1 * D] = __float2half_rn(x2);
      Cache[cbase + 2 * D] = __float2half_rn(x3);
    }
    const float y_conv = __half2float(__float2half_rn(fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, fmaf(x3, w3, x3))))));
    const int64_t off = static_cast<int64_t>(row) * D + col;
    const float a = __half2float(__ldg(AttnOut + off));
    if constexpr (INPLACE) Partial[off] += a + y_conv;
    else Partial[off] = a + y_conv;
  } else {
    // MODE == 2 (verify)
    const int seq = row / verify_width;
    const int pos = row - seq * verify_width;
    const int64_t slot = req_slots[seq];
    const bool valid_slot = (slot > 0);
    const int64_t cbase = valid_slot ? (slot * 3 * D + col) : 0;
    const int64_t vbase = (static_cast<int64_t>(seq) * (verify_width + 3)) * D + col;
    auto load_v = [&](int p) -> float {
      if (p >= 0) return __half2float(__ldg(X + static_cast<int64_t>(seq * verify_width + p) * D + col));
      if (valid_slot) return __half2float(__ldg(Cache + cbase + (p + 3) * D));
      return 0.0f;
    };
    const float x3 = __half2float(__ldg(X + static_cast<int64_t>(row) * D + col));
    const float x2 = load_v(pos - 1);
    const float x1 = load_v(pos - 2);
    const float x0 = load_v(pos - 3);
    if (pos == 0) {
      VerifyWin[vbase + 0 * D] = valid_slot ? Cache[cbase + 0 * D] : __float2half_rn(0.0f);
      VerifyWin[vbase + 1 * D] = valid_slot ? Cache[cbase + 1 * D] : __float2half_rn(0.0f);
      VerifyWin[vbase + 2 * D] = valid_slot ? Cache[cbase + 2 * D] : __float2half_rn(0.0f);
    }
    VerifyWin[vbase + (pos + 3) * D] = __float2half_rn(x3);
    const float y_conv = __half2float(__float2half_rn(fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, fmaf(x3, w3, x3))))));
    const int64_t off = static_cast<int64_t>(row) * D + col;
    const float a = __half2float(__ldg(AttnOut + off));
    if constexpr (INPLACE) Partial[off] += a + y_conv;
    else Partial[off] = a + y_conv;
  }
}

// ============================================================================
// 14. Fused MTP Folded Markov Argmax (R=256, zero [bs, V] step_logits buffer!)
// ============================================================================
// ============================================================================
// 13. Fast TP Top-1 Pack/Unpack for 5.5us NV2 push_ar_f16 (replaces 56.5us all_gather!)
// ============================================================================

// ============================================================================
// Batch 4A.2:
//  (1) dense_w8_hmma_tile_kernel<BM, HAS_CROSS, IS_W8> (BN=64, BK=32, BM=16/32/64)
//  (2) dense_tiny_n_kernel<IS_W8> (for N<=16, K>=1024 e.g. dyn_sconv weight_proj)
//  (3) msg_ctrl_prep_down_hmma_kernel<IS_W8, SRC_FP16> (BM=64, BN=64, ZERO pair buffer!)
//  (4) msg_ctrl_down_splitk_hmma_kernel<BM, SPLIT_K, IS_W8> + reduce (T=4..127)
//  (5) msg_ctrl_gf_epilogue_hmma_kernel<IS_W8, SRC_FP16, DO_NORM, OUT_FP16> (ZERO gf_raw!)
//  (6) router_hmma_f32_splitk_kernel (BM=16, BN=16, SPLIT_K=9) + topk8 (M=5..16)
//  (7) mtp_fold_argmax_w8_stage1/stage2 (fused fold + base + argmax!)
// ============================================================================

template <int BM, bool HAS_CROSS, bool IS_W8>
__global__ void __launch_bounds__(BM == 64 ? 256 : (BM == 32 ? 128 : 64), BM == 64 ? 3 : 4)
dense_w8_hmma_tile_kernel(
    const __half* __restrict__ X_q,
    const __half* __restrict__ X_k,
    const __half* __restrict__ X_v,
    const void* __restrict__ W,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ Bias,
    __half* __restrict__ Out,
    int M, int N, int K, int sk, int skv) {
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kS = 40;
  constexpr int THREADS = (BM == 64) ? 256 : ((BM == 32) ? 128 : 64);

  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.y * BM;
  const int batch_id = blockIdx.z;
  if (n0 >= N || m0 >= M) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __half* X_base = X_q + static_cast<int64_t>(batch_id) * M * K;
  if constexpr (HAS_CROSS) {
    X_base = (n0 < sk) ? (X_k + static_cast<int64_t>(batch_id) * M * K)
                       : ((n0 < skv) ? (X_v + static_cast<int64_t>(batch_id) * M * K)
                                     : (X_q + static_cast<int64_t>(batch_id) * M * K));
  }
  const __half* W_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(W) + static_cast<int64_t>(batch_id) * N * K);
  const uint8_t* W_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(W) + static_cast<int64_t>(batch_id) * N * K) : nullptr;
  const __half* Ws_base = IS_W8 ? (W_scale + static_cast<int64_t>(batch_id) * N) : nullptr;
  __half* O_base = Out + static_cast<int64_t>(batch_id) * M * N;

  __shared__ alignas(16) __half sA[2][BM * kS];
  __shared__ alignas(16) __half sB[2][BN * kS];

  const int k_tiles = K / BK;

  auto load_tile = [&](int stage, int kt) {
    const int k_off = kt * BK;
    constexpr int kAU4 = BM * 4;
#pragma unroll
    for (int idx = tid; idx < kAU4; idx += THREADS) {
      const int r = idx >> 2;
      const int c = (idx & 3) * 8;
      uint4 va = make_uint4(0, 0, 0, 0);
      if (m0 + r < M) {
        va = __ldg(reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m0 + r) * K + k_off + c));
      }
      *reinterpret_cast<uint4*>(&sA[stage][r * kS + c]) = va;
    }
#pragma unroll
    for (int idx = tid; idx < 256; idx += THREADS) {
      const int r = idx >> 2;
      const int c = (idx & 3) * 8;
      uint4 vb = make_uint4(0, 0, 0, 0);
      if (n0 + r < N) {
        if constexpr (!IS_W8) {
          vb = __ldcs(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(n0 + r) * K + k_off + c));
        } else {
          vb = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(n0 + r) * K + k_off + c)));
        }
      }
      *reinterpret_cast<uint4*>(&sB[stage][r * kS + c]) = vb;
    }
  };

  load_tile(0, 0);
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int w_m = warp >> 1;
  const int w_n = warp & 1;
  const int m_w = w_m * 16;
  const int n_w = w_n * 32 + qp * 8;

  float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < k_tiles) load_tile(nxt, kt + 1);

    const __half* pA0 = &sA[cur][(m_w + rA_l) * kS];
    const __half* pA1 = &sA[cur][(m_w + 8 + rA_l) * kS];
    const __half* pB = &sB[cur][(n_w + rA_l) * kS];
#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 qa0 = *reinterpret_cast<const uint4*>(pA0 + ku * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(pA1 + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB + ku * 8);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A0[0], A0[1], B[0], B[1]);
      SM70_HMMA_RC(c1, A1[0], A1[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A0[2], A0[3], B[2], B[3]);
      SM70_HMMA_RC(c1, A1[2], A1[3], B[2], B[3]);
    }
    __syncthreads();
  }

  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) * 2;
  const int lc1 = lc0 + 4;
  const int col0 = n0 + n_w + lc0;
  const int col1 = n0 + n_w + lc1;

  const float s00 = (IS_W8 && col0 < N) ? __half2float(__ldg(Ws_base + col0)) : 1.0f;
  const float s01 = (IS_W8 && col0 + 1 < N) ? __half2float(__ldg(Ws_base + col0 + 1)) : 1.0f;
  const float s10 = (IS_W8 && col1 < N) ? __half2float(__ldg(Ws_base + col1)) : 1.0f;
  const float s11 = (IS_W8 && col1 + 1 < N) ? __half2float(__ldg(Ws_base + col1 + 1)) : 1.0f;
  const float b00 = (Bias != nullptr && col0 < N) ? __half2float(__ldg(Bias + col0)) : 0.0f;
  const float b01 = (Bias != nullptr && col0 + 1 < N) ? __half2float(__ldg(Bias + col0 + 1)) : 0.0f;
  const float b10 = (Bias != nullptr && col1 < N) ? __half2float(__ldg(Bias + col1)) : 0.0f;
  const float b11 = (Bias != nullptr && col1 + 1 < N) ? __half2float(__ldg(Bias + col1 + 1)) : 0.0f;

  auto store_quad = [&](int row_base, const float c[8]) {
    const int r0 = m0 + row_base + lr0;
    const int r1 = m0 + row_base + lr1;
    if (r0 < M) {
      if (col0 + 1 < N) {
        *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r0) * N + col0) =
            __halves2half2(__float2half_rn(c[0] * s00 + b00), __float2half_rn(c[1] * s01 + b01));
      } else if (col0 < N) {
        O_base[static_cast<int64_t>(r0) * N + col0] = __float2half_rn(c[0] * s00 + b00);
      }
      if (col1 + 1 < N) {
        *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r0) * N + col1) =
            __halves2half2(__float2half_rn(c[4] * s10 + b10), __float2half_rn(c[5] * s11 + b11));
      } else if (col1 < N) {
        O_base[static_cast<int64_t>(r0) * N + col1] = __float2half_rn(c[4] * s10 + b10);
      }
    }
    if (r1 < M) {
      if (col0 + 1 < N) {
        *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r1) * N + col0) =
            __halves2half2(__float2half_rn(c[2] * s00 + b00), __float2half_rn(c[3] * s01 + b01));
      } else if (col0 < N) {
        O_base[static_cast<int64_t>(r1) * N + col0] = __float2half_rn(c[2] * s00 + b00);
      }
      if (col1 + 1 < N) {
        *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r1) * N + col1) =
            __halves2half2(__float2half_rn(c[6] * s10 + b10), __float2half_rn(c[7] * s11 + b11));
      } else if (col1 < N) {
        O_base[static_cast<int64_t>(r1) * N + col1] = __float2half_rn(c[6] * s10 + b10);
      }
    }
  };

  store_quad(m_w, c0);
  store_quad(m_w + 8, c1);
}

template <bool IS_W8>
__global__ void __launch_bounds__(256, 4) dense_tiny_n_kernel(
    const __half* __restrict__ X,
    const void* __restrict__ W,
    const __half* __restrict__ W_scale,
    const __half* __restrict__ Bias,
    __half* __restrict__ Out,
    int M, int N, int K) {
  const int n = blockIdx.x;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const int tid = threadIdx.x;
  const int k_u4 = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K);
  const __half* w_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(W) + static_cast<int64_t>(n) * K);
  const uint8_t* w_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(W) + static_cast<int64_t>(n) * K) : nullptr;
  float acc = 0.0f;
  for (int ku = tid; ku < k_u4; ku += 256) {
    const uint4 xv = __ldg(x_row + ku);
    const uint4 wv = IS_W8
        ? dequant_u8x8_to_u4(__ldg(reinterpret_cast<const uint2*>(w_u8 + ku * 8)))
        : __ldg(reinterpret_cast<const uint4*>(w_f16 + ku * 8));
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 xf = __half22float2(xh[p]);
      const float2 wf = __half22float2(wh[p]);
      acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
  }
  acc = warp_sum(acc);
  __shared__ float sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) {
      if constexpr (IS_W8) v *= __half2float(__ldg(W_scale + n));
      if (Bias != nullptr) v += __half2float(__ldg(Bias + n));
      Out[static_cast<int64_t>(m) * N + n] = __float2half_rn(v);
    }
  }
}

template <bool IS_W8, bool SRC_FP16>
__global__ void __launch_bounds__(256, 3) msg_ctrl_prep_down_hmma_kernel(
    const void* __restrict__ Dest,
    const void* __restrict__ Msgs,
    const void* __restrict__ DownW,
    const __half* __restrict__ DownS,
    __half* __restrict__ HOut,
    int num_d, int T, float eps) {
  constexpr int H = 2304;
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kS = 40;

  const int m0 = blockIdx.x * BM;
  const int k_id = blockIdx.y;
  if (m0 >= T) return;
  const int dk = (num_d == 1) ? 0 : k_id;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_inv_d[BM];
  __shared__ float s_inv_m[BM];
  __shared__ alignas(16) __half sA[2][BM * kS];
  __shared__ alignas(16) __half sB[2][BN * kS];

  {
    const int r = tid >> 2;
    const int l4 = tid & 3;
    float sd = 0.0f, sm = 0.0f;
    if (m0 + r < T) {
      const int64_t d_off = (static_cast<int64_t>(dk) * T + (m0 + r)) * H;
      const int64_t m_off = (static_cast<int64_t>(k_id) * T + (m0 + r)) * H;
      if constexpr (SRC_FP16) {
        const uint4* dp = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(Dest) + d_off);
        const uint4* mp = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(Msgs) + m_off);
        for (int c = l4; c < H / 8; c += 4) {
          const uint4 dv = __ldg(dp + c);
          const uint4 mv = __ldg(mp + c);
          const __half2* dh = reinterpret_cast<const __half2*>(&dv);
          const __half2* mh = reinterpret_cast<const __half2*>(&mv);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 df = __half22float2(dh[p]);
            const float2 mf = __half22float2(mh[p]);
            sd = fmaf(df.x, df.x, fmaf(df.y, df.y, sd));
            sm = fmaf(mf.x, mf.x, fmaf(mf.y, mf.y, sm));
          }
        }
      } else {
        const float4* dp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(Dest) + d_off);
        const float4* mp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(Msgs) + m_off);
        for (int c = l4; c < H / 4; c += 4) {
          const float4 dv = __ldg(dp + c);
          const float4 mv = __ldg(mp + c);
          sd = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, sd))));
          sm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sm))));
        }
      }
    }
    sd += __shfl_xor_sync(0xffffffffu, sd, 1);
    sd += __shfl_xor_sync(0xffffffffu, sd, 2);
    sm += __shfl_xor_sync(0xffffffffu, sm, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    if (l4 == 0) {
      s_inv_d[r] = rsqrtf(sd * (1.0f / static_cast<float>(H)) + eps);
      s_inv_m[r] = rsqrtf(sm * (1.0f / static_cast<float>(H)) + eps);
    }
  }
  __syncthreads();

  const __half* W_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(DownW) + static_cast<int64_t>(k_id) * BN * (2 * H));
  const uint8_t* W_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(DownW) + static_cast<int64_t>(k_id) * BN * (2 * H)) : nullptr;
  const __half* Ws_base = IS_W8 ? (DownS + static_cast<int64_t>(k_id) * BN) : nullptr;

  auto load_tile = [&](int stage, int kt) {
    const bool is_msg = (kt >= (H / BK));
    const int k_local = (is_msg ? (kt - (H / BK)) : kt) * BK;
    const int k_w = kt * BK;
    const int r = tid >> 2;
    const int c = (tid & 3) * 8;
    uint4 va = make_uint4(0, 0, 0, 0);
    if (m0 + r < T) {
      const float inv = is_msg ? s_inv_m[r] : s_inv_d[r];
      const int64_t off = (static_cast<int64_t>(is_msg ? k_id : dk) * T + (m0 + r)) * H + k_local + c;
      __half2* oh = reinterpret_cast<__half2*>(&va);
      if constexpr (SRC_FP16) {
        const __half* base = reinterpret_cast<const __half*>(is_msg ? Msgs : Dest);
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base + off));
        const __half2* rh = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 rf = __half22float2(rh[p]);
          oh[p] = __halves2half2(__float2half_rn(rf.x * inv), __float2half_rn(rf.y * inv));
        }
      } else {
        const float* base = reinterpret_cast<const float*>(is_msg ? Msgs : Dest);
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(base + off));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(base + off + 4));
        oh[0] = __halves2half2(__float2half_rn(f0.x * inv), __float2half_rn(f0.y * inv));
        oh[1] = __halves2half2(__float2half_rn(f0.z * inv), __float2half_rn(f0.w * inv));
        oh[2] = __halves2half2(__float2half_rn(f1.x * inv), __float2half_rn(f1.y * inv));
        oh[3] = __halves2half2(__float2half_rn(f1.z * inv), __float2half_rn(f1.w * inv));
      }
    }
    *reinterpret_cast<uint4*>(&sA[stage][r * kS + c]) = va;

    uint4 vb;
    if constexpr (!IS_W8) {
      vb = __ldg(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(r) * (2 * H) + k_w + c));
    } else {
      vb = dequant_u8x8_to_u4(__ldg(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(r) * (2 * H) + k_w + c)));
    }
    *reinterpret_cast<uint4*>(&sB[stage][r * kS + c]) = vb;
  };

  constexpr int kTiles = (2 * H) / BK;
  load_tile(0, 0);
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int w_m = warp >> 1;
  const int w_n = warp & 1;
  const int m_w = w_m * 16;
  const int n_w = w_n * 32 + qp * 8;

  float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = 0; kt < kTiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < kTiles) load_tile(nxt, kt + 1);

    const __half* pA0 = &sA[cur][(m_w + rA_l) * kS];
    const __half* pA1 = &sA[cur][(m_w + 8 + rA_l) * kS];
    const __half* pB = &sB[cur][(n_w + rA_l) * kS];
#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 qa0 = *reinterpret_cast<const uint4*>(pA0 + ku * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(pA1 + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB + ku * 8);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A0[0], A0[1], B[0], B[1]);
      SM70_HMMA_RC(c1, A1[0], A1[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A0[2], A0[3], B[2], B[3]);
      SM70_HMMA_RC(c1, A1[2], A1[3], B[2], B[3]);
    }
    __syncthreads();
  }

  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) * 2;
  const int lc1 = lc0 + 4;
  const int col0 = n_w + lc0;
  const int col1 = n_w + lc1;

  const float s00 = IS_W8 ? __half2float(__ldg(Ws_base + col0)) : 1.0f;
  const float s01 = IS_W8 ? __half2float(__ldg(Ws_base + col0 + 1)) : 1.0f;
  const float s10 = IS_W8 ? __half2float(__ldg(Ws_base + col1)) : 1.0f;
  const float s11 = IS_W8 ? __half2float(__ldg(Ws_base + col1 + 1)) : 1.0f;
  __half* O_base = HOut + static_cast<int64_t>(k_id) * T * BN;

  auto store_q = [&](int row_base, const float c[8]) {
    const int r0 = m0 + row_base + lr0;
    const int r1 = m0 + row_base + lr1;
    if (r0 < T) {
      *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r0) * BN + col0) =
          __halves2half2(__float2half_rn(c[0] * s00), __float2half_rn(c[1] * s01));
      *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r0) * BN + col1) =
          __halves2half2(__float2half_rn(c[4] * s10), __float2half_rn(c[5] * s11));
    }
    if (r1 < T) {
      *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r1) * BN + col0) =
          __halves2half2(__float2half_rn(c[2] * s00), __float2half_rn(c[3] * s01));
      *reinterpret_cast<__half2*>(O_base + static_cast<int64_t>(r1) * BN + col1) =
          __halves2half2(__float2half_rn(c[6] * s10), __float2half_rn(c[7] * s11));
    }
  };
  store_q(m_w, c0);
  store_q(m_w + 8, c1);
}

template <int BM, int SPLIT_K, bool IS_W8>
__global__ void __launch_bounds__(BM == 64 ? 256 : (BM == 32 ? 128 : 64), 4)
msg_ctrl_down_splitk_hmma_kernel(
    const __half* __restrict__ Pair,
    const void* __restrict__ DownW,
    float* __restrict__ Part,
    int T, int K) {
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kS = 40;
  constexpr int THREADS = (BM == 64) ? 256 : ((BM == 32) ? 128 : 64);

  const int sp = blockIdx.x;
  const int m0 = blockIdx.y * BM;
  const int k_id = blockIdx.z;
  if (m0 >= T) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_kt = K / BK;
  const int kt_per_sp = total_kt / SPLIT_K;
  const int kt_start = sp * kt_per_sp;
  const int kt_end = (sp + 1 == SPLIT_K) ? total_kt : (kt_start + kt_per_sp);

  const __half* X_base = Pair + static_cast<int64_t>(k_id) * T * K;
  const __half* W_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(DownW) + static_cast<int64_t>(k_id) * BN * K);
  const uint8_t* W_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(DownW) + static_cast<int64_t>(k_id) * BN * K) : nullptr;

  __shared__ alignas(16) __half sA[2][BM * kS];
  __shared__ alignas(16) __half sB[2][BN * kS];

  auto load_tile = [&](int stage, int kt) {
    const int k_off = kt * BK;
    constexpr int kAU4 = BM * 4;
#pragma unroll
    for (int idx = tid; idx < kAU4; idx += THREADS) {
      const int r = idx >> 2;
      const int c = (idx & 3) * 8;
      uint4 va = make_uint4(0, 0, 0, 0);
      if (m0 + r < T) va = __ldg(reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m0 + r) * K + k_off + c));
      *reinterpret_cast<uint4*>(&sA[stage][r * kS + c]) = va;
    }
#pragma unroll
    for (int idx = tid; idx < 256; idx += THREADS) {
      const int r = idx >> 2;
      const int c = (idx & 3) * 8;
      uint4 vb;
      if constexpr (!IS_W8) {
        vb = __ldcs(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(r) * K + k_off + c));
      } else {
        vb = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(r) * K + k_off + c)));
      }
      *reinterpret_cast<uint4*>(&sB[stage][r * kS + c]) = vb;
    }
  };

  load_tile(0, kt_start);
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int w_m = warp >> 1;
  const int w_n = warp & 1;
  const int m_w = w_m * 16;
  const int n_w = w_n * 32 + qp * 8;

  float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = kt_start; kt < kt_end; ++kt) {
    const int cur = (kt - kt_start) & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < kt_end) load_tile(nxt, kt + 1);
    const __half* pA0 = &sA[cur][(m_w + rA_l) * kS];
    const __half* pA1 = &sA[cur][(m_w + 8 + rA_l) * kS];
    const __half* pB = &sB[cur][(n_w + rA_l) * kS];
#pragma unroll
    for (int ku = 0; ku < 4; ++ku) {
      const uint4 qa0 = *reinterpret_cast<const uint4*>(pA0 + ku * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(pA1 + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB + ku * 8);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A0[0], A0[1], B[0], B[1]);
      SM70_HMMA_RC(c1, A1[0], A1[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A0[2], A0[3], B[2], B[3]);
      SM70_HMMA_RC(c1, A1[2], A1[3], B[2], B[3]);
    }
    __syncthreads();
  }

  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) * 2;
  const int lc1 = lc0 + 4;
  const int col0 = n_w + lc0;
  const int col1 = n_w + lc1;
  float* P_base = Part + (static_cast<int64_t>(k_id) * SPLIT_K + sp) * T * BN;

  auto store_p = [&](int row_base, const float c[8]) {
    const int r0 = m0 + row_base + lr0;
    const int r1 = m0 + row_base + lr1;
    if (r0 < T) {
      P_base[static_cast<int64_t>(r0) * BN + col0 + 0] = c[0];
      P_base[static_cast<int64_t>(r0) * BN + col0 + 1] = c[1];
      P_base[static_cast<int64_t>(r0) * BN + col1 + 0] = c[4];
      P_base[static_cast<int64_t>(r0) * BN + col1 + 1] = c[5];
    }
    if (r1 < T) {
      P_base[static_cast<int64_t>(r1) * BN + col0 + 0] = c[2];
      P_base[static_cast<int64_t>(r1) * BN + col0 + 1] = c[3];
      P_base[static_cast<int64_t>(r1) * BN + col1 + 0] = c[6];
      P_base[static_cast<int64_t>(r1) * BN + col1 + 1] = c[7];
    }
  };
  store_p(m_w, c0);
  store_p(m_w + 8, c1);
}

template <int SPLIT_K, bool IS_W8>
__global__ void __launch_bounds__(256) msg_ctrl_splitk_reduce_kernel(
    const float* __restrict__ Part,
    const __half* __restrict__ DownS,
    __half* __restrict__ HOut,
    int num, int T) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = num * T * 64;
  if (idx >= total) return;
  const int col = idx & 63;
  const int tr = idx >> 6;
  const int t = tr % T;
  const int k_id = tr / T;
  float sum = 0.0f;
#pragma unroll
  for (int sp = 0; sp < SPLIT_K; ++sp) {
    sum += Part[((static_cast<int64_t>(k_id) * SPLIT_K + sp) * T + t) * 64 + col];
  }
  if constexpr (IS_W8) {
    sum *= __half2float(__ldg(DownS + k_id * 64 + col));
  }
  HOut[idx] = __float2half_rn(sum);
}

template <bool IS_W8, bool SRC_FP16, bool DO_NORM, bool OUT_FP16>
__global__ void __launch_bounds__(256, 3) msg_ctrl_gf_epilogue_hmma_kernel(
    const void* __restrict__ Dest,
    const void* __restrict__ Msgs,
    const __half* __restrict__ HIn,
    const void* __restrict__ GfW,
    const __half* __restrict__ GfS,
    const __half* __restrict__ NormW,
    void* __restrict__ Out,
    int num_d, int norm_bcast, int T, float norm_eps) {
  constexpr int H = 2304;
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int kHS = 72;
  constexpr int kBS = 72;

  const int m0 = blockIdx.x * BM;
  const int k_id = blockIdx.y;
  if (m0 >= T) return;
  const int dk = (num_d == 1) ? 0 : k_id;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ alignas(16) __half sH[BM * kHS];
  __shared__ alignas(16) __half sB[BN * kBS];
  __shared__ float s_sum_sq[BM];

  const __half* h_base = HIn + static_cast<int64_t>(k_id) * T * 64;
#pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    const int r = idx >> 3;
    const int c = (idx & 7) * 8;
    uint4 vh = make_uint4(0, 0, 0, 0);
    if (m0 + r < T) vh = __ldg(reinterpret_cast<const uint4*>(h_base + static_cast<int64_t>(m0 + r) * 64 + c));
    *reinterpret_cast<uint4*>(&sH[r * kHS + c]) = vh;
  }
  if constexpr (DO_NORM) {
    if (tid < BM) s_sum_sq[tid] = 0.0f;
  }
  __syncthreads();

  const __half* W_f16 = IS_W8 ? nullptr : (reinterpret_cast<const __half*>(GfW) + static_cast<int64_t>(k_id) * (2 * H) * 64);
  const uint8_t* W_u8 = IS_W8 ? (reinterpret_cast<const uint8_t*>(GfW) + static_cast<int64_t>(k_id) * (2 * H) * 64) : nullptr;
  const __half* Ws_base = IS_W8 ? (GfS + static_cast<int64_t>(k_id) * (2 * H)) : nullptr;

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int w_m = warp >> 1;
  const int w_n = warp & 1;
  const int m_w = w_m * 16;
  const int n_w = w_n * 32 + qp * 8;

  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) * 2;
  const int lc1 = lc0 + 4;

  const int rl[4] = {m_w + lr0, m_w + lr1, m_w + 8 + lr0, m_w + 8 + lr1};
  float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto load_b_k64 = [&](int row_off) {
#pragma unroll
    for (int idx = tid; idx < 512; idx += 256) {
      const int r = idx >> 3;
      const int c = (idx & 7) * 8;
      uint4 vb;
      if constexpr (!IS_W8) {
        vb = __ldg(reinterpret_cast<const uint4*>(W_f16 + static_cast<int64_t>(row_off + r) * 64 + c));
      } else {
        vb = dequant_u8x8_to_u4(__ldg(reinterpret_cast<const uint2*>(W_u8 + static_cast<int64_t>(row_off + r) * 64 + c)));
      }
      *reinterpret_cast<uint4*>(&sB[r * kBS + c]) = vb;
    }
  };

  auto hmma_k64 = [&](float c0[8], float c1[8]) {
    const __half* pA0 = &sH[(m_w + rA_l) * kHS];
    const __half* pA1 = &sH[(m_w + 8 + rA_l) * kHS];
    const __half* pB = &sB[(n_w + rA_l) * kBS];
#pragma unroll
    for (int ku = 0; ku < 8; ++ku) {
      const uint4 qa0 = *reinterpret_cast<const uint4*>(pA0 + ku * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(pA1 + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB + ku * 8);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A0[0], A0[1], B[0], B[1]);
      SM70_HMMA_RC(c1, A1[0], A1[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A0[2], A0[3], B[2], B[3]);
      SM70_HMMA_RC(c1, A1[2], A1[3], B[2], B[3]);
    }
  };

  auto ld_src2 = [&](const void* ptr, int64_t base_row, int col) -> float2 {
    if constexpr (SRC_FP16) {
      const __half2 h = __ldg(reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(ptr) + base_row * H + col));
      return __half22float2(h);
    } else {
      return __ldg(reinterpret_cast<const float2*>(reinterpret_cast<const float*>(ptr) + base_row * H + col));
    }
  };

  auto st_out2 = [&](int64_t base_row, int col, float v0, float v1) {
    if constexpr (OUT_FP16) {
      *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(Out) + base_row * H + col) =
          __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    } else {
      *reinterpret_cast<float2*>(reinterpret_cast<float*>(Out) + base_row * H + col) = make_float2(v0, v1);
    }
  };

  for (int nb = 0; nb < H / BN; ++nb) {
    const int c0_base = nb * BN;
    float g0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float g1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float f0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float f1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_b_k64(c0_base);
    __syncthreads();
    hmma_k64(g0, g1);
    __syncthreads();

    load_b_k64(H + c0_base);
    __syncthreads();
    hmma_k64(f0, f1);
    __syncthreads();

    const int col0 = c0_base + n_w + lc0;
    const int col1 = c0_base + n_w + lc1;
    const float sg00 = IS_W8 ? __half2float(__ldg(Ws_base + col0)) : 1.0f;
    const float sg01 = IS_W8 ? __half2float(__ldg(Ws_base + col0 + 1)) : 1.0f;
    const float sg10 = IS_W8 ? __half2float(__ldg(Ws_base + col1)) : 1.0f;
    const float sg11 = IS_W8 ? __half2float(__ldg(Ws_base + col1 + 1)) : 1.0f;
    const float sf00 = IS_W8 ? __half2float(__ldg(Ws_base + H + col0)) : 1.0f;
    const float sf01 = IS_W8 ? __half2float(__ldg(Ws_base + H + col0 + 1)) : 1.0f;
    const float sf10 = IS_W8 ? __half2float(__ldg(Ws_base + H + col1)) : 1.0f;
    const float sf11 = IS_W8 ? __half2float(__ldg(Ws_base + H + col1 + 1)) : 1.0f;

    auto blend_row = [&](int r_idx, float gv0, float gv1, float gv2, float gv3,
                         float fv0, float fv1, float fv2, float fv3) {
      const int row = m0 + rl[r_idx];
      if (row >= T) return;
      const int64_t d_row = static_cast<int64_t>(dk) * T + row;
      const int64_t m_row = static_cast<int64_t>(k_id) * T + row;
      const float2 d0 = ld_src2(Dest, d_row, col0);
      const float2 m0v = ld_src2(Msgs, m_row, col0);
      const float2 d1 = ld_src2(Dest, d_row, col1);
      const float2 m1v = ld_src2(Msgs, m_row, col1);
      const float y0 = fmaf(d0.x, 1.0f - tanhf(fv0 * sf00), m0v.x * tanhf(gv0 * sg00));
      const float y1 = fmaf(d0.y, 1.0f - tanhf(fv1 * sf01), m0v.y * tanhf(gv1 * sg01));
      const float y2 = fmaf(d1.x, 1.0f - tanhf(fv2 * sf10), m1v.x * tanhf(gv2 * sg10));
      const float y3 = fmaf(d1.y, 1.0f - tanhf(fv3 * sf11), m1v.y * tanhf(gv3 * sg11));
      if constexpr (DO_NORM) {
        ss[r_idx] = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, fmaf(y3, y3, ss[r_idx]))));
      }
      st_out2(m_row, col0, y0, y1);
      st_out2(m_row, col1, y2, y3);
    };

    blend_row(0, g0[0], g0[1], g0[4], g0[5], f0[0], f0[1], f0[4], f0[5]);
    blend_row(1, g0[2], g0[3], g0[6], g0[7], f0[2], f0[3], f0[6], f0[7]);
    blend_row(2, g1[0], g1[1], g1[4], g1[5], f1[0], f1[1], f1[4], f1[5]);
    blend_row(3, g1[2], g1[3], g1[6], g1[7], f1[2], f1[3], f1[6], f1[7]);
  }

  if constexpr (DO_NORM) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      atomicAdd(&s_sum_sq[rl[i]], ss[i]);
    }
    __syncthreads();
    if (tid < BM) {
      s_sum_sq[tid] = rsqrtf(s_sum_sq[tid] * (1.0f / static_cast<float>(H)) + norm_eps);
    }
    __syncthreads();

    const __half* nw = NormW + (norm_bcast ? 0 : static_cast<int64_t>(k_id) * H);
    const int r = tid >> 2;
    const int l4 = tid & 3;
    if (m0 + r < T) {
      const float inv = s_sum_sq[r];
      const int64_t row_off = (static_cast<int64_t>(k_id) * T + (m0 + r)) * H;
      if constexpr (OUT_FP16) {
        uint4* op = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(Out) + row_off);
        const uint4* np = reinterpret_cast<const uint4*>(nw);
        for (int c = l4; c < H / 8; c += 4) {
          uint4 ov = op[c];
          const uint4 nv = __ldg(np + c);
          __half2* oh = reinterpret_cast<__half2*>(&ov);
          const __half2* nh = reinterpret_cast<const __half2*>(&nv);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 of = __half22float2(oh[p]);
            const float2 nf = __half22float2(nh[p]);
            oh[p] = __halves2half2(__float2half_rn(of.x * inv * nf.x), __float2half_rn(of.y * inv * nf.y));
          }
          op[c] = ov;
        }
      } else {
        float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(Out) + row_off);
        const uint2* np = reinterpret_cast<const uint2*>(nw);
        for (int c = l4; c < H / 4; c += 4) {
          float4 ov = op[c];
          const uint2 nv = __ldg(np + c);
          const __half2* nh = reinterpret_cast<const __half2*>(&nv);
          const float2 n0 = __half22float2(nh[0]);
          const float2 n1 = __half22float2(nh[1]);
          ov.x *= inv * n0.x; ov.y *= inv * n0.y;
          ov.z *= inv * n1.x; ov.w *= inv * n1.y;
          op[c] = ov;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(64, 8) router_hmma_f32_splitk_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Part,
    int M, int E, int K) {
  constexpr int BM = 16;
  constexpr int BN = 16;
  constexpr int BK = 32;
  constexpr int kS = 40;
  constexpr int SPLIT_K = 9;

  const int n0 = blockIdx.x * BN;
  const int sp = blockIdx.y;
  if (n0 >= E) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_kt = K / BK;
  const int kt_per_sp = total_kt / SPLIT_K;
  const int kt_start = sp * kt_per_sp;
  const int kt_end = kt_start + kt_per_sp;

  __shared__ alignas(16) __half sA[2][BM * kS];
  __shared__ alignas(16) __half sB[2][BN * kS];

  auto load_tile = [&](int stage, int kt) {
    const int k_off = kt * BK;
    const int r = tid >> 2;
    const int c = (tid & 3) * 8;
    uint4 va = make_uint4(0, 0, 0, 0);
    uint4 vb = make_uint4(0, 0, 0, 0);
    if (r < M) va = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r) * K + k_off + c));
    if (n0 + r < E) vb = __ldg(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n0 + r) * K + k_off + c));
    *reinterpret_cast<uint4*>(&sA[stage][r * kS + c]) = va;
    *reinterpret_cast<uint4*>(&sB[stage][r * kS + c]) = vb;
  };

  load_tile(0, kt_start);
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int rA_l = (lane & 3) + (hi16 ? 4 : 0);
  const int qp = (lane >> 2) & 3;
  const int n_blk = (qp & 1) * 8;
  const int k_qp = (qp >> 1) * 16;
  const int m_w = warp * 8;

  float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = kt_start; kt < kt_end; ++kt) {
    const int cur = (kt - kt_start) & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < kt_end) load_tile(nxt, kt + 1);
    const __half* pA = &sA[cur][(m_w + rA_l) * kS + k_qp];
    const __half* pB = &sB[cur][(n_blk + rA_l) * kS + k_qp];
#pragma unroll
    for (int ku = 0; ku < 2; ++ku) {
      const uint4 qa = *reinterpret_cast<const uint4*>(pA + ku * 8);
      const uint4 qb = *reinterpret_cast<const uint4*>(pB + ku * 8);
      const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
      const unsigned* B = reinterpret_cast<const unsigned*>(&qb);
      SM70_HMMA_RC(c0, A[0], A[1], B[0], B[1]);
      SM70_HMMA_RC(c0, A[2], A[3], B[2], B[3]);
    }
    __syncthreads();
  }

  __shared__ float sR[2][16][16];
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) * 2;
  const int lc1 = lc0 + 4;
  const int k_half = qp >> 1;
  sR[k_half][m_w + lr0][n_blk + lc0 + 0] = c0[0];
  sR[k_half][m_w + lr0][n_blk + lc0 + 1] = c0[1];
  sR[k_half][m_w + lr1][n_blk + lc0 + 0] = c0[2];
  sR[k_half][m_w + lr1][n_blk + lc0 + 1] = c0[3];
  sR[k_half][m_w + lr0][n_blk + lc1 + 0] = c0[4];
  sR[k_half][m_w + lr0][n_blk + lc1 + 1] = c0[5];
  sR[k_half][m_w + lr1][n_blk + lc1 + 0] = c0[6];
  sR[k_half][m_w + lr1][n_blk + lc1 + 1] = c0[7];
  __syncthreads();

  float* P_sp = Part + static_cast<int64_t>(sp) * M * E;
  for (int idx = tid; idx < M * 16; idx += 64) {
    const int r = idx >> 4;
    const int c = idx & 15;
    if (n0 + c < E) P_sp[r * E + n0 + c] = sR[0][r][c] + sR[1][r][c];
  }
}

__global__ void __launch_bounds__(128) router_splitk_topk8_kernel(
    const float* __restrict__ Part,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int M, int E, float route_scale) {
  constexpr int SPLIT_K = 9;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float sm_logits[128];
  if (tid < E) {
    float s = 0.0f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
      s += Part[(static_cast<int64_t>(sp) * M + row) * E + tid];
    }
    sm_logits[tid] = s;
  }
  __syncthreads();
  if (tid < 32) {
    warp_topk8_select_write(
        sm_logits, bias,
        topk_weights + static_cast<int64_t>(row) * 8,
        topk_ids + static_cast<int64_t>(row) * 8,
        E, route_scale, tid);
  }
}

__global__ void __launch_bounds__(128, 8) mtp_fold_argmax_w8_stage1_kernel(
    const __half* __restrict__ Latent,
    const uint8_t* __restrict__ FoldW8,
    const __half* __restrict__ FoldS8,
    const __half* __restrict__ FoldB,
    const __half* __restrict__ LocalBase,
    int64_t base_stride,
    float* __restrict__ PartVal,
    int32_t* __restrict__ PartId,
    int bs, int V) {
  const int blk = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4 lv = __ldg(reinterpret_cast<const uint4*>(Latent + static_cast<int64_t>(b) * 256 + lane * 8));
  const __half2* lh = reinterpret_cast<const __half2*>(&lv);
  const float2 lf0 = __half22float2(lh[0]);
  const float2 lf1 = __half22float2(lh[1]);
  const float2 lf2 = __half22float2(lh[2]);
  const float2 lf3 = __half22float2(lh[3]);

  const __half* base_row = LocalBase + static_cast<int64_t>(b) * base_stride;

  const int chunk = (V + 127) / 128;
  const int v_start = blk * chunk;
  const int v_end = min(V, v_start + chunk);

  float best_v = -FLT_MAX;
  int best_id = 0;

  for (int v = v_start + warp; v < v_end; v += 4) {
    const uint4 wv = dequant_u8x8_to_u4(__ldcs(reinterpret_cast<const uint2*>(FoldW8 + static_cast<int64_t>(v) * 256 + lane * 8)));
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    const float2 wf0 = __half22float2(wh[0]);
    const float2 wf1 = __half22float2(wh[1]);
    const float2 wf2 = __half22float2(wh[2]);
    const float2 wf3 = __half22float2(wh[3]);
    float dot = fmaf(lf0.x, wf0.x, fmaf(lf0.y, wf0.y,
                fmaf(lf1.x, wf1.x, fmaf(lf1.y, wf1.y,
                fmaf(lf2.x, wf2.x, fmaf(lf2.y, wf2.y,
                fmaf(lf3.x, wf3.x, lf3.y * wf3.y)))))));
    dot = warp_sum(dot);
    if (lane == 0) {
      const float proj = fmaf(dot, __half2float(__ldg(FoldS8 + v)), __half2float(__ldg(FoldB + v)));
      const float tot = __half2float(__hadd(__ldg(base_row + v), __float2half_rn(proj)));
      if (tot > best_v || (tot == best_v && v < best_id)) {
        best_v = tot;
        best_id = v;
      }
    }
  }

  __shared__ float sv[4];
  __shared__ int si[4];
  if (lane == 0) {
    sv[warp] = best_v;
    si[warp] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
      }
    }
    PartVal[b * 128 + blk] = bv;
    PartId[b * 128 + blk] = bi;
  }
}

__global__ void __launch_bounds__(128) mtp_fold_argmax_w8_stage2_kernel(
    const float* __restrict__ PartVal,
    const int32_t* __restrict__ PartId,
    __half* __restrict__ OutVal,
    int64_t* __restrict__ OutId,
    int64_t start_idx) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  float v = PartVal[b * 128 + tid];
  int id = PartId[b * 128 + tid];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, v, off);
    int oi = __shfl_xor_sync(0xffffffffu, id, off);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
  }
  __shared__ float sv[4];
  __shared__ int si[4];
  if ((tid & 31) == 0) {
    sv[tid >> 5] = v;
    si[tid >> 5] = id;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
    }
    OutVal[b] = __float2half_rn(bv);
    OutId[b] = static_cast<int64_t>(bi) + start_idx;
  }
}

__global__ void __launch_bounds__(128) pack_tp_top1_push_ar_kernel(
    const void* __restrict__ local_vals,
    const int64_t* __restrict__ global_ids,
    __half* __restrict__ buf,
    int bs, int rank, int tp_size, bool vals_is_f32) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tp_size * bs;
  if (idx >= total) return;
  const int r = idx / bs;
  const int b = idx - r * bs;
  __half* dst = buf + static_cast<int64_t>(idx) * 4;
  if (r == rank) {
    const __half vh = vals_is_f32
        ? __float2half_rn(reinterpret_cast<const float*>(local_vals)[b])
        : reinterpret_cast<const __half*>(local_vals)[b];
    const int32_t gid = static_cast<int32_t>(global_ids[b]);
    const __half2 p0 = __halves2half2(vh, __int2half_rn(gid & 1023));
    const __half2 p1 = __halves2half2(__int2half_rn(gid >> 10), __float2half_rn(0.0f));
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
  } else {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
  }
}

__global__ void __launch_bounds__(128) unpack_tp_top1_push_ar_kernel(
    const __half* __restrict__ buf,
    int64_t* __restrict__ out_ids,
    int bs, int tp_size) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= bs) return;
  float best_v = -FLT_MAX;
  int best_r = 0;
  for (int r = 0; r < tp_size; ++r) {
    const float v = __half2float(buf[(static_cast<int64_t>(r) * bs + b) * 4 + 0]);
    if (r == 0 || v > best_v) {
      best_v = v;
      best_r = r;
    }
  }
  const __half* win = buf + (static_cast<int64_t>(best_r) * bs + b) * 4;
  const int lo = __half2int_rn(win[1]);
  const int hi = __half2int_rn(win[2]);
  out_ids[b] = static_cast<int64_t>((hi << 10) + lo);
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
      E,
      static_cast<float>(route_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor inkling2_block_attn_res(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> add_half,
    torch::Tensor queries,
    c10::optional<torch::Tensor> norm_weights,
    bool normalize_values,
    double norm_eps,
    bool out_fp16) {
  TORCH_CHECK(!sources.empty() && sources.size() <= 8, "Expected 1..8 sources");
  const at::cuda::OptionalCUDAGuard guard(device_of(sources[0]));
  const int N = static_cast<int>(sources.size());
  const int T = static_cast<int>(sources[0].size(0));
  const int H = static_cast<int>(sources[0].size(1));
  TORCH_CHECK(H == 2304, "Fast 1-pass block_attn_res requires H=2304");
  const int Q = static_cast<int>(queries.size(0));
  TORCH_CHECK(Q == 1 || Q == 3, "Expected Q=1 or Q=3");

  auto out_dtype = out_fp16 ? torch::kFloat16 : torch::kFloat32;
  auto out = torch::empty({Q, T, H}, torch::TensorOptions().dtype(out_dtype).device(sources[0].device()));
  if (T == 0) return out;

  PtrList8 plist{};
  uint32_t fp16_mask = 0u;
  for (int i = 0; i < N; ++i) {
    TORCH_CHECK(sources[i].is_contiguous());
    if (sources[i].scalar_type() == at::ScalarType::Half) {
      fp16_mask |= (1u << i);
      plist.p[i] = reinterpret_cast<const float*>(sources[i].data_ptr<at::Half>());
    } else {
      TORCH_CHECK(sources[i].scalar_type() == at::ScalarType::Float);
      plist.p[i] = sources[i].data_ptr<float>();
    }
  }
  const __half* ah_ptr = add_half.has_value()
                             ? reinterpret_cast<const __half*>(add_half->data_ptr<at::Half>())
                             : nullptr;
  const __half* nw_ptr = norm_weights.has_value()
                             ? reinterpret_cast<const __half*>(norm_weights->data_ptr<at::Half>())
                             : nullptr;
  const bool do_norm = norm_weights.has_value();
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch_nq = [&](auto n_tag, auto q_tag) {
    constexpr int NS = decltype(n_tag)::value;
    constexpr int QN = decltype(q_tag)::value;
    if (do_norm) {
      block_attn_res_h2304_1pass_kernel<NS, QN, true><<<T, 576, 0, stream>>>(
          plist, ah_ptr, queries.data_ptr<float>(), nw_ptr, out.data_ptr(), T, normalize_values, out_fp16, fp16_mask, static_cast<float>(norm_eps));
    } else {
      block_attn_res_h2304_1pass_kernel<NS, QN, false><<<T, 576, 0, stream>>>(
          plist, ah_ptr, queries.data_ptr<float>(), nw_ptr, out.data_ptr(), T, normalize_values, out_fp16, fp16_mask, static_cast<float>(norm_eps));
    }
  };
  auto launch_n = [&](auto q_tag) {
    switch (N) {
      case 1: launch_nq(std::integral_constant<int, 1>{}, q_tag); break;
      case 2: launch_nq(std::integral_constant<int, 2>{}, q_tag); break;
      case 3: launch_nq(std::integral_constant<int, 3>{}, q_tag); break;
      case 4: launch_nq(std::integral_constant<int, 4>{}, q_tag); break;
      case 5: launch_nq(std::integral_constant<int, 5>{}, q_tag); break;
      case 6: launch_nq(std::integral_constant<int, 6>{}, q_tag); break;
      case 7: launch_nq(std::integral_constant<int, 7>{}, q_tag); break;
      default: launch_nq(std::integral_constant<int, 8>{}, q_tag); break;
    }
  };
  if (Q == 1) launch_n(std::integral_constant<int, 1>{});
  else launch_n(std::integral_constant<int, 3>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void inkling2_finalize_layer(
    torch::Tensor partial,
    torch::Tensor attn_out,
    torch::Tensor mlp_out,
    bool inplace) {
  const at::cuda::OptionalCUDAGuard guard(device_of(partial));
  const int64_t numel = partial.numel();
  if (numel == 0) return;
  TORCH_CHECK(numel % 8 == 0);
  const int64_t n_vec8 = numel / 8;
  const int blocks = static_cast<int>((n_vec8 + 255) / 256);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (inplace) {
    finalize_layer_vec8_kernel<true><<<blocks, 256, 0, stream>>>(
        partial.data_ptr<float>(),
        reinterpret_cast<const __half*>(attn_out.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(mlp_out.data_ptr<at::Half>()),
        n_vec8);
  } else {
    finalize_layer_vec8_kernel<false><<<blocks, 256, 0, stream>>>(
        partial.data_ptr<float>(),
        reinterpret_cast<const __half*>(attn_out.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(mlp_out.data_ptr<at::Half>()),
        n_vec8);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_msg_ctrl_prep(
    torch::Tensor dest,
    torch::Tensor msg,
    torch::Tensor pair,
    double eps) {
  const at::cuda::OptionalCUDAGuard guard(device_of(msg));
  const int num = msg.size(0);
  const int T = msg.size(1);
  if (T == 0 || num == 0) return;
  const bool dest_bcast = (dest.size(0) == 1 && num > 1);
  const bool src_fp16 = (msg.scalar_type() == at::ScalarType::Half);
  TORCH_CHECK(dest.scalar_type() == msg.scalar_type(), "dest and msg dtype mismatch");
  auto stream = at::cuda::getCurrentCUDAStream();
  if (!src_fp16) {
    if (dest_bcast) {
      msg_ctrl_prep_h2304_kernel<true, false><<<num * T, 288, 0, stream>>>(
          dest.data_ptr(), msg.data_ptr(), reinterpret_cast<__half*>(pair.data_ptr<at::Half>()), T, static_cast<float>(eps));
    } else {
      msg_ctrl_prep_h2304_kernel<false, false><<<num * T, 288, 0, stream>>>(
          dest.data_ptr(), msg.data_ptr(), reinterpret_cast<__half*>(pair.data_ptr<at::Half>()), T, static_cast<float>(eps));
    }
  } else {
    if (dest_bcast) {
      msg_ctrl_prep_h2304_kernel<true, true><<<num * T, 288, 0, stream>>>(
          dest.data_ptr(), msg.data_ptr(), reinterpret_cast<__half*>(pair.data_ptr<at::Half>()), T, static_cast<float>(eps));
    } else {
      msg_ctrl_prep_h2304_kernel<false, true><<<num * T, 288, 0, stream>>>(
          dest.data_ptr(), msg.data_ptr(), reinterpret_cast<__half*>(pair.data_ptr<at::Half>()), T, static_cast<float>(eps));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_msg_ctrl_epilogue(
    torch::Tensor dest,
    torch::Tensor msg,
    torch::Tensor gf_raw,
    c10::optional<torch::Tensor> norm_w,
    torch::Tensor out,
    double norm_eps) {
  const at::cuda::OptionalCUDAGuard guard(device_of(msg));
  const int num = msg.size(0);
  const int T = msg.size(1);
  if (T == 0 || num == 0) return;
  const bool dest_bcast = (dest.size(0) == 1 && num > 1);
  const bool do_norm = norm_w.has_value();
  const bool norm_bcast = do_norm && (norm_w->dim() == 1 || norm_w->size(0) == 1);
  const bool out_fp16 = (out.scalar_type() == at::ScalarType::Half);
  const bool src_fp16 = (msg.scalar_type() == at::ScalarType::Half);
  TORCH_CHECK(dest.scalar_type() == msg.scalar_type(), "dest and msg dtype mismatch");
  const __half* nw_ptr = do_norm ? reinterpret_cast<const __half*>(norm_w->data_ptr<at::Half>()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto db, auto dn, auto nb, auto of, auto sf) {
    msg_ctrl_epilogue_h2304_kernel<decltype(db)::value, decltype(dn)::value, decltype(nb)::value, decltype(of)::value, decltype(sf)::value>
        <<<num * T, 288, 0, stream>>>(
            dest.data_ptr(), msg.data_ptr(),
            reinterpret_cast<const __half*>(gf_raw.data_ptr<at::Half>()),
            nw_ptr, out.data_ptr(), T, static_cast<float>(norm_eps));
  };
  auto l4 = [&](auto db, auto dn, auto nb, auto of) {
    if (src_fp16) launch(db, dn, nb, of, std::true_type{});
    else launch(db, dn, nb, of, std::false_type{});
  };
  auto l3 = [&](auto db, auto dn, auto nb) {
    if (out_fp16) l4(db, dn, nb, std::true_type{});
    else l4(db, dn, nb, std::false_type{});
  };
  auto l2 = [&](auto db, auto dn) {
    if (norm_bcast) l3(db, dn, std::true_type{});
    else l3(db, dn, std::false_type{});
  };
  auto l1 = [&](auto db) {
    if (do_norm) l2(db, std::true_type{});
    else l2(db, std::false_type{});
  };
  if (dest_bcast) l1(std::true_type{});
  else l1(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_qkvr_norm_clip(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor r_in,
    torch::Tensor q_scale,
    torch::Tensor r_scale,
    c10::optional<torch::Tensor> tau,
    torch::Tensor q_out,
    c10::optional<torch::Tensor> k_out,
    c10::optional<torch::Tensor> v_out,
    torch::Tensor r_out,
    c10::optional<torch::Tensor> k_buf,
    c10::optional<torch::Tensor> v_buf,
    c10::optional<torch::Tensor> cache_loc,
    double k_inv_scale,
    double v_inv_scale,
    int64_t nh,
    int64_t nkv,
    double qk_thresh,
    double rel_thresh,
    double eps,
    bool do_v_norm,
    c10::optional<torch::Tensor> k_sw,
    c10::optional<torch::Tensor> k_scache,
    c10::optional<torch::Tensor> v_sw,
    c10::optional<torch::Tensor> v_scache,
    c10::optional<torch::Tensor> req_slots) {
  const at::cuda::OptionalCUDAGuard guard(device_of(q_in));
  const int T = q_in.size(0);
  if (T == 0) return;
  const int warps = std::min(8, static_cast<int>(nh + 2 * nkv + 1));
  const int threads = warps * 32;
  const float* tau_ptr = tau.has_value() ? tau->data_ptr<float>() : nullptr;
  __half* ko_ptr = k_out.has_value() ? reinterpret_cast<__half*>(k_out->data_ptr<at::Half>()) : nullptr;
  __half* vo_ptr = v_out.has_value() ? reinterpret_cast<__half*>(v_out->data_ptr<at::Half>()) : nullptr;
  const bool write_dense = (ko_ptr != nullptr && vo_ptr != nullptr);
  const bool write_cache = (k_buf.has_value() && v_buf.has_value() && cache_loc.has_value());
  const bool is_fp8 = write_cache && (k_buf->scalar_type() == at::ScalarType::Float8_e5m2 ||
                                      k_buf->scalar_type() == at::ScalarType::Byte);
  void* kb_ptr = write_cache ? k_buf->data_ptr() : nullptr;
  void* vb_ptr = write_cache ? v_buf->data_ptr() : nullptr;
  const void* loc_ptr = write_cache ? cache_loc->data_ptr() : nullptr;
  const bool loc_is_i64 = write_cache && (cache_loc->scalar_type() == at::ScalarType::Long);
  const int64_t sks = write_cache ? k_buf->stride(0) : 0;
  const int64_t skh = write_cache ? k_buf->stride(1) : 0;
  const int64_t svs = write_cache ? v_buf->stride(0) : 0;
  const int64_t svh = write_cache ? v_buf->stride(1) : 0;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto wc, auto fp8, auto wd) {
    qkvr_norm_clip_kernel<decltype(wc)::value, decltype(fp8)::value, decltype(wd)::value>
        <<<T, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()), q_in.stride(0),
            reinterpret_cast<const __half*>(k_in.data_ptr<at::Half>()), k_in.stride(0),
            reinterpret_cast<const __half*>(v_in.data_ptr<at::Half>()), v_in.stride(0),
            reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()), r_in.stride(0),
            reinterpret_cast<const __half*>(q_scale.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(r_scale.data_ptr<at::Half>()),
            tau_ptr,
            reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
            ko_ptr, vo_ptr,
            reinterpret_cast<__half*>(r_out.data_ptr<at::Half>()),
            kb_ptr, vb_ptr, loc_ptr, loc_is_i64,
            sks, skh, svs, svh,
            static_cast<float>(k_inv_scale), static_cast<float>(v_inv_scale),
            static_cast<int>(nh), static_cast<int>(nkv),
            static_cast<float>(qk_thresh), static_cast<float>(rel_thresh),
            static_cast<float>(eps), do_v_norm,
            k_sw.has_value() ? reinterpret_cast<const __half*>(k_sw->data_ptr<at::Half>()) : nullptr,
            k_scache.has_value() ? reinterpret_cast<__half*>(k_scache->data_ptr<at::Half>()) : nullptr,
            v_sw.has_value() ? reinterpret_cast<const __half*>(v_sw->data_ptr<at::Half>()) : nullptr,
            v_scache.has_value() ? reinterpret_cast<__half*>(v_scache->data_ptr<at::Half>()) : nullptr,
            req_slots.has_value() ? req_slots->data_ptr<int64_t>() : nullptr);
  };
  if (!write_cache) {
    launch(std::false_type{}, std::false_type{}, std::true_type{});
  } else if (!is_fp8) {
    if (write_dense) launch(std::true_type{}, std::false_type{}, std::true_type{});
    else launch(std::true_type{}, std::false_type{}, std::false_type{});
  } else {
    if (write_dense) launch(std::true_type{}, std::true_type{}, std::true_type{});
    else launch(std::true_type{}, std::true_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_sconv_forward(
    torch::Tensor x,
    torch::Tensor weight,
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

  const int64_t sx0 = x.stride(0);
  const auto* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* w_ptr = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  const auto* d_ptr = is_dyn ? reinterpret_cast<const __half*>(dyn->data_ptr<at::Half>()) : nullptr;
  const int32_t* qo_ptr = qo_indptr.has_value() ? qo_indptr->data_ptr<int32_t>() : nullptr;
  const int32_t* seq_ptr = seq_idx_map.has_value() ? seq_idx_map->data_ptr<int32_t>() : nullptr;
  auto* c_ptr = reinterpret_cast<__half*>(cache.data_ptr<at::Half>());
  auto* vw_ptr = verify_win.has_value() ? reinterpret_cast<__half*>(verify_win->data_ptr<at::Half>()) : nullptr;
  auto* y_ptr = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

  const dim3 grid((D + 255) / 256, rows);
  if (mode == 0) {
    if (is_dyn) {
      sconv4_forward_kernel<true, 0><<<grid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    } else {
      sconv4_forward_kernel<false, 0><<<grid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    }
  } else if (mode == 1) {
    if (is_dyn) {
      sconv4_forward_kernel<true, 1><<<grid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    } else {
      const dim3 egrid((D + 255) / 256, (rows + 3) / 4);
      sconv4_forward_kernel<false, 1><<<egrid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    }
    const int batch_size = qo_indptr->size(0) - 1;
    const dim3 ugrid((D + 255) / 256, batch_size);
    sconv4_update_extend_cache_kernel<<<ugrid, 256, 0, stream>>>(
        x_ptr, sx0, c_ptr, req_slots.data_ptr<int64_t>(), qo_ptr, batch_size, D);
  } else {
    if (is_dyn) {
      sconv4_forward_kernel<true, 2><<<grid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    } else {
      sconv4_forward_kernel<false, 2><<<grid, 256, 0, stream>>>(
          x_ptr, sx0, w_ptr, d_ptr, c_ptr, vw_ptr, req_slots.data_ptr<int64_t>(),
          qo_ptr, seq_ptr,
          y_ptr, rows, D, static_cast<int>(head_dim), static_cast<int>(verify_width));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_sconv_commit_verify(
    torch::Tensor cache,
    torch::Tensor verify_win,
    torch::Tensor req_slots,
    torch::Tensor commit_lens) {
  const at::cuda::OptionalCUDAGuard guard(device_of(cache));
  const int batch_size = commit_lens.size(0);
  if (batch_size == 0) return;
  const int num_streams = cache.size(0);
  const int max_slots = cache.size(1);
  const int verify_width = verify_win.size(2);
  const int D = cache.size(3);
  const dim3 grid((D + 255) / 256, batch_size, num_streams);
  auto stream = at::cuda::getCurrentCUDAStream();
  sconv4_commit_verify_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__half*>(cache.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(verify_win.data_ptr<at::Half>()),
      req_slots.data_ptr<int64_t>(),
      commit_lens.data_ptr<int32_t>(),
      batch_size, num_streams, max_slots, verify_width, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_rel_extend_attn(
    torch::Tensor q,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor r_in,
    torch::Tensor rel_proj_t,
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
  const int extent = rel_proj_t.size(0);
  const int num_m_blocks = (static_cast<int>(max_extend_len) + kAttnBM - 1) / kAttnBM;
  if (num_m_blocks <= 0 || batch <= 0) return;

  static bool carveout_set = false;
  if (!carveout_set) {
    cudaFuncSetAttribute(rel_extend_flash_gatesink_kernel<false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(rel_extend_flash_gatesink_kernel<true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    carveout_set = true;
  }

  const bool is_fp8 = (k_buf.scalar_type() == at::ScalarType::Float8_e5m2 ||
                       k_buf.scalar_type() == at::ScalarType::Byte);
  const dim3 grid(num_m_blocks, heads, batch);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = static_cast<float>(scaling * 1.4426950408889634);

  if (!is_fp8) {
    rel_extend_flash_gatesink_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        k_buf.data_ptr(), v_buf.data_ptr(),
        reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        qo_indptr.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1), r_in.stride(0), r_in.stride(1),
        gate.stride(0), sinks.stride(0),
        heads, group, static_cast<int>(window), extent, scale_log2,
        static_cast<float>(k_descale), static_cast<float>(v_descale));
  } else {
    rel_extend_flash_gatesink_kernel<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        k_buf.data_ptr(), v_buf.data_ptr(),
        reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        qo_indptr.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1), r_in.stride(0), r_in.stride(1),
        gate.stride(0), sinks.stride(0),
        heads, group, static_cast<int>(window), extent, scale_log2,
        static_cast<float>(k_descale), static_cast<float>(v_descale));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_rel_split_kv_attn(
    torch::Tensor q,
    c10::optional<torch::Tensor> k_ext,
    c10::optional<torch::Tensor> v_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor r_in,
    torch::Tensor rel_proj_t,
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
  const int kv_heads = k_buf.size(1);
  const int group = heads / kv_heads;
  const int batch = is_decode ? tokens : (qo_indptr->size(0) - 1);
  const int splits = mid_o.size(2);
  const int extent = rel_proj_t.size(0);
  const int max_q = is_decode ? 1 : static_cast<int>(max_extend_len);
  const bool is_fp8 = (k_buf.scalar_type() == at::ScalarType::Float8_e5m2 ||
                       k_buf.scalar_type() == at::ScalarType::Byte);
  const __half* ke_ptr = k_ext.has_value() ? reinterpret_cast<const __half*>(k_ext->data_ptr<at::Half>()) : nullptr;
  const __half* ve_ptr = v_ext.has_value() ? reinterpret_cast<const __half*>(v_ext->data_ptr<at::Half>()) : nullptr;
  const int64_t skt_e = k_ext.has_value() ? k_ext->stride(0) : 0;
  const int64_t skh_e = k_ext.has_value() ? k_ext->stride(1) : 0;
  const int64_t svt_e = v_ext.has_value() ? v_ext->stride(0) : 0;
  const int64_t svh_e = v_ext.has_value() ? v_ext->stride(1) : 0;
  auto stream = at::cuda::getCurrentCUDAStream();

  if (false && is_decode && window >= 0 && window <= 1024) {
    // 1-pass fused SWA decode + GateSink: ZERO Mid_O/Mid_ML, ZERO reduce launch!
    const dim3 g1(heads, batch, 1);
    if (!is_fp8) {
      rel_decode_1pass_gatesink_kernel<false><<<g1, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
          kv_indptr.data_ptr(), kv_indices.data_ptr(),
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1),
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1), gate.stride(0), sinks.stride(0),
          heads, group, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    } else {
      rel_decode_1pass_gatesink_kernel<true><<<g1, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
          kv_indptr.data_ptr(), kv_indices.data_ptr(),
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1),
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1), gate.stride(0), sinks.stride(0),
          heads, group, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (is_decode) {
    if (batch * heads <= 32) {
      const dim3 g1(splits, batch * heads, 1);
      if (!is_fp8) {
        rel_split_kv_decode_qhead_stage1_kernel<false><<<g1, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            k_buf.data_ptr(), v_buf.data_ptr(),
            reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
            mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
            kv_indptr.data_ptr(), kv_indices.data_ptr(),
            kv_indptr.scalar_type() == at::ScalarType::Long,
            kv_indices.scalar_type() == at::ScalarType::Long,
            q.stride(0), q.stride(1),
            k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            r_in.stride(0), r_in.stride(1),
            heads, group, splits, static_cast<int>(window), extent,
            static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
      } else {
        rel_split_kv_decode_qhead_stage1_kernel<true><<<g1, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            k_buf.data_ptr(), v_buf.data_ptr(),
            reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
            mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
            kv_indptr.data_ptr(), kv_indices.data_ptr(),
            kv_indptr.scalar_type() == at::ScalarType::Long,
            kv_indices.scalar_type() == at::ScalarType::Long,
            q.stride(0), q.stride(1),
            k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            r_in.stride(0), r_in.stride(1),
            heads, group, splits, static_cast<int>(window), extent,
            static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
      }
    } else {
      const dim3 g1(splits, batch * kv_heads, 1);
      if (!is_fp8) {
        rel_split_kv_stage1_kernel<true, false><<<g1, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
            reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
            mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
            nullptr, kv_indptr.data_ptr(), kv_indices.data_ptr(), false,
            kv_indptr.scalar_type() == at::ScalarType::Long,
            kv_indices.scalar_type() == at::ScalarType::Long,
            q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
            k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            r_in.stride(0), r_in.stride(1),
            heads, kv_heads, group, splits, static_cast<int>(window), extent,
            static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
      } else {
        rel_split_kv_stage1_kernel<true, true><<<g1, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
            reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
            mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
            nullptr, kv_indptr.data_ptr(), kv_indices.data_ptr(), false,
            kv_indptr.scalar_type() == at::ScalarType::Long,
            kv_indices.scalar_type() == at::ScalarType::Long,
            q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
            k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
            r_in.stride(0), r_in.stride(1),
            heads, kv_heads, group, splits, static_cast<int>(window), extent,
            static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
      }
    }
  } else if (max_q <= 8) {
    const dim3 g1(splits, batch * kv_heads, 1);
    if (!is_fp8) {
      rel_split_kv_verify8_stage1_kernel<false><<<g1, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
          qo_indptr->scalar_type() == at::ScalarType::Long,
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    } else {
      rel_split_kv_verify8_stage1_kernel<true><<<g1, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
          qo_indptr->scalar_type() == at::ScalarType::Long,
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    }
  } else {
    const dim3 g1(splits, batch * kv_heads, max_q);
    if (!is_fp8) {
      rel_split_kv_stage1_kernel<false, false><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
          qo_indptr->scalar_type() == at::ScalarType::Long,
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1),
          heads, kv_heads, group, splits, static_cast<int>(window), extent,
          static_cast<float>(scaling), static_cast<float>(k_descale), static_cast<float>(v_descale));
    } else {
      rel_split_kv_stage1_kernel<false, true><<<g1, 32, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          ke_ptr, ve_ptr, k_buf.data_ptr(), v_buf.data_ptr(),
          reinterpret_cast<const __half*>(r_in.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(rel_proj_t.data_ptr<at::Half>()),
          mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
          qo_indptr->data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
          qo_indptr->scalar_type() == at::ScalarType::Long,
          kv_indptr.scalar_type() == at::ScalarType::Long,
          kv_indices.scalar_type() == at::ScalarType::Long,
          q.stride(0), q.stride(1), skt_e, skh_e, svt_e, svh_e,
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
          r_in.stride(0), r_in.stride(1),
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

void inkling2_dspark_draft_attn(
    torch::Tensor q,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor mid_o,
    torch::Tensor mid_ml,
    torch::Tensor y,
    double scaling,
    int64_t window,
    bool is_causal) {
  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const int tokens = q.size(0);
  if (tokens == 0) return;
  const int heads = q.size(1);
  const int kv_heads = k_buf.size(1);
  const int group = heads / kv_heads;
  const int batch = qo_indptr.size(0) - 1;
  const int splits = mid_o.size(2);
  auto stream = at::cuda::getCurrentCUDAStream();

  const dim3 g1(splits, batch * kv_heads, 1);
  if (!is_causal) {
    dspark_draft_attn_stage1_kernel<false><<<g1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_buf.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_buf.data_ptr<at::Half>()),
        mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
        qo_indptr.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        heads, kv_heads, group, splits, static_cast<int>(window),
        static_cast<float>(scaling));
  } else {
    dspark_draft_attn_stage1_kernel<true><<<g1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_ext.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_buf.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_buf.data_ptr<at::Half>()),
        mid_o.data_ptr<float>(), mid_ml.data_ptr<float>(),
        qo_indptr.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(),
        qo_indptr.scalar_type() == at::ScalarType::Long,
        kv_indptr.scalar_type() == at::ScalarType::Long,
        kv_indices.scalar_type() == at::ScalarType::Long,
        q.stride(0), q.stride(1), k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        heads, kv_heads, group, splits, static_cast<int>(window),
        static_cast<float>(scaling));
  }

  const dim3 g2(heads, tokens);
  dspark_draft_attn_reduce_kernel<<<g2, 128, 0, stream>>>(
      mid_o.data_ptr<float>(),
      mid_ml.data_ptr<float>(),
      reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
      y.stride(0), y.stride(1), heads, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


std::tuple<torch::Tensor, torch::Tensor> inkling2_quantize_w8_u8(torch::Tensor w) {
  const at::cuda::OptionalCUDAGuard guard(device_of(w));
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.scalar_type() == at::ScalarType::Half);
  const int K = w.size(-1);
  TORCH_CHECK(K % 8 == 0, "quantize_w8_u8 requires K % 8 == 0");
  const int num_rows = static_cast<int>(w.numel() / K);
  auto w_u8 = torch::empty(w.sizes(), torch::TensorOptions().dtype(torch::kUInt8).device(w.device()));
  std::vector<int64_t> sc_shape(w.sizes().begin(), w.sizes().end() - 1);
  auto w_sc = torch::empty(sc_shape, torch::TensorOptions().dtype(torch::kFloat16).device(w.device()));
  if (num_rows > 0) {
    auto stream = at::cuda::getCurrentCUDAStream();
    quantize_w8_u8_kernel<<<num_rows, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        w_u8.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(w_sc.data_ptr<at::Half>()),
        num_rows, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {w_u8, w_sc};
}

void inkling2_dequant_u8_to_f16(torch::Tensor w_u8, torch::Tensor w_scale, torch::Tensor out_f16) {
  const at::cuda::OptionalCUDAGuard guard(device_of(w_u8));
  const int K = w_u8.size(-1);
  const int num_rows = static_cast<int>(w_u8.numel() / K);
  if (num_rows == 0) return;
  const int64_t total = static_cast<int64_t>(num_rows) * (K >> 3);
  auto stream = at::cuda::getCurrentCUDAStream();
  dequant_u8_to_f16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      w_u8.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(w_scale.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_f16.data_ptr<at::Half>()),
      num_rows, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_dense_fp16(
    torch::Tensor x_q,
    c10::optional<torch::Tensor> x_k,
    c10::optional<torch::Tensor> x_v,
    torch::Tensor w,
    c10::optional<torch::Tensor> w_scale,
    c10::optional<torch::Tensor> bias,
    torch::Tensor out,
    int64_t sk,
    int64_t skv) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x_q));
  const bool is_3d = (x_q.dim() == 3);
  const int batch = is_3d ? x_q.size(0) : 1;
  const int M = is_3d ? x_q.size(1) : x_q.size(0);
  const int K = x_q.size(-1);
  const int N = w.size(-2);
  if (M == 0 || N == 0 || batch == 0) return;
  const bool has_cross = x_k.has_value() && x_v.has_value();
  const bool is_w8 = (w.scalar_type() == at::ScalarType::Byte);
  const __half* xq_p = reinterpret_cast<const __half*>(x_q.data_ptr<at::Half>());
  const __half* xk_p = has_cross ? reinterpret_cast<const __half*>(x_k->data_ptr<at::Half>()) : nullptr;
  const __half* xv_p = has_cross ? reinterpret_cast<const __half*>(x_v->data_ptr<at::Half>()) : nullptr;
  const void* w_p = w.data_ptr();
  const __half* ws_p = (is_w8 && w_scale.has_value()) ? reinterpret_cast<const __half*>(w_scale->data_ptr<at::Half>()) : nullptr;
  const __half* b_p = bias.has_value() ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
  __half* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  auto stream = at::cuda::getCurrentCUDAStream();

  const bool can_bn64 = (K % 32 == 0) && (!has_cross || ((sk % 64 == 0) && (skv % 64 == 0)));
  auto dispatch_w8 = [&](auto w8_tag) {
    constexpr bool W8 = decltype(w8_tag)::value;
    if (!is_3d && !has_cross && N <= 16 && K >= 1024 && (K % 8 == 0) && M <= 16) {
      const dim3 grid(N, M);
      dense_tiny_n_kernel<W8><<<grid, 256, 0, stream>>>(
          xq_p, w_p, ws_p, b_p, o_p, M, N, K);
    } else if (!is_3d && (M <= 2 || (M <= 4 && (K % 128 != 0)))) {
      const int grid = (N + 3) / 4;
      auto run_g = [&](auto m_tag) {
        constexpr int MS = decltype(m_tag)::value;
        if (has_cross) {
          dense_fp16_gemv_kernel<MS, true, W8><<<grid, 128, 0, stream>>>(
              xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, static_cast<int>(sk), static_cast<int>(skv));
        } else {
          dense_fp16_gemv_kernel<MS, false, W8><<<grid, 128, 0, stream>>>(
              xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, 0, 0);
        }
      };
      if (M == 1) run_g(std::integral_constant<int, 1>{});
      else if (M == 2) run_g(std::integral_constant<int, 2>{});
      else run_g(std::integral_constant<int, 4>{});
    } else if (M <= 8 && (K % 128 == 0)) {
      const dim3 grid((N + 15) / 16, 1, batch);
      if (has_cross) {
        dense_fp16_hmma_bn16_kernel<8, true, W8><<<grid, 128, 0, stream>>>(
            xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, static_cast<int>(sk), static_cast<int>(skv));
      } else {
        dense_fp16_hmma_bn16_kernel<8, false, W8><<<grid, 128, 0, stream>>>(
            xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, 0, 0);
      }
    } else if (can_bn64 && K == 64 && N >= 2048 && M >= 5) {
      auto run_bm = [&](auto bm_tag, int threads) {
        constexpr int BM = decltype(bm_tag)::value;
        const dim3 grid((N + 63) / 64, (M + BM - 1) / BM, batch);
        if (has_cross) {
          dense_w8_hmma_tile_kernel<BM, true, W8><<<grid, threads, 0, stream>>>(
              xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, static_cast<int>(sk), static_cast<int>(skv));
        } else {
          dense_w8_hmma_tile_kernel<BM, false, W8><<<grid, threads, 0, stream>>>(
              xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, 0, 0);
        }
      };
      if (M <= 16) run_bm(std::integral_constant<int, 16>{}, 64);
      else if (M <= 32) run_bm(std::integral_constant<int, 32>{}, 128);
      else run_bm(std::integral_constant<int, 64>{}, 256);
    } else {
      TORCH_CHECK(K % 64 == 0, "dense_fp16_hmma requires K % 64 == 0");
      const dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
      if (has_cross) {
        dense_fp16_hmma_bn16_kernel<16, true, W8><<<grid, 128, 0, stream>>>(
            xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, static_cast<int>(sk), static_cast<int>(skv));
      } else {
        dense_fp16_hmma_bn16_kernel<16, false, W8><<<grid, 128, 0, stream>>>(
            xq_p, xk_p, xv_p, w_p, ws_p, b_p, o_p, M, N, K, 0, 0);
      }
    }
  };
  if (is_w8) dispatch_w8(std::true_type{});
  else dispatch_w8(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_router_topk8(
    torch::Tensor x,
    torch::Tensor w,
    c10::optional<torch::Tensor> bias,
    torch::Tensor logits_ws,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    double route_scale) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int M = x.size(0);
  if (M == 0) return;
  const int E = w.size(0);
  const int K = w.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (E == 128 && K == 2304 && M <= 16 && logits_ws.numel() >= 9 * M * E) {
    const dim3 rg(E / 16, 9);
    router_hmma_f32_splitk_kernel<<<rg, 64, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        logits_ws.data_ptr<float>(), M, E, K);
    router_splitk_topk8_kernel<<<M, 128, 0, stream>>>(
        logits_ws.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        M, E, static_cast<float>(route_scale));
  } else {
    auto run_r = [&](auto m_tag) {
      router_gemv_f32_kernel<decltype(m_tag)::value><<<E, 128, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
          logits_ws.data_ptr<float>(), M, E, K);
    };
    if (M == 1) run_r(std::integral_constant<int, 1>{});
    else if (M <= 4) run_r(std::integral_constant<int, 4>{});
    else if (M <= 8) run_r(std::integral_constant<int, 8>{});
    else run_r(std::integral_constant<int, 16>{});

    topk8_logsigmoid_kernel<<<M, 32, 0, stream>>>(
        logits_ws.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        E,
        static_cast<float>(route_scale));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_msg_ctrl_small_gemm(
    torch::Tensor pair,
    torch::Tensor down_w,
    c10::optional<torch::Tensor> down_s,
    torch::Tensor h_buf,
    torch::Tensor gf_w,
    c10::optional<torch::Tensor> gf_s,
    torch::Tensor gf_raw) {
  const at::cuda::OptionalCUDAGuard guard(device_of(pair));
  const int num = pair.size(0);
  const int T = pair.size(1);
  const int K = pair.size(2);
  const int R = down_w.size(1);
  if (T == 0 || num == 0) return;
  const bool is_w8 = (down_w.scalar_type() == at::ScalarType::Byte);
  const __half* ds_p = (is_w8 && down_s.has_value()) ? reinterpret_cast<const __half*>(down_s->data_ptr<at::Half>()) : nullptr;
  const __half* gs_p = (is_w8 && gf_s.has_value()) ? reinterpret_cast<const __half*>(gf_s->data_ptr<at::Half>()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 g_dn(R, num);
  const dim3 g_gf((K + 15) / 16, num);
  auto run_tw = [&](auto t_tag, auto w8_tag) {
    constexpr int TS = decltype(t_tag)::value;
    constexpr bool W8 = decltype(w8_tag)::value;
    msg_ctrl_down_gemv_kernel<TS, W8><<<g_dn, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(pair.data_ptr<at::Half>()),
        down_w.data_ptr(), ds_p,
        reinterpret_cast<__half*>(h_buf.data_ptr<at::Half>()), T, R, K);
    msg_ctrl_gf_gemv_kernel<TS, W8><<<g_gf, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(h_buf.data_ptr<at::Half>()),
        gf_w.data_ptr(), gs_p,
        reinterpret_cast<__half*>(gf_raw.data_ptr<at::Half>()), T, K);
  };
  auto run_t = [&](auto t_tag) {
    if (is_w8) run_tw(t_tag, std::true_type{});
    else run_tw(t_tag, std::false_type{});
  };
  if (T == 1) run_t(std::integral_constant<int, 1>{});
  else if (T <= 4) run_t(std::integral_constant<int, 4>{});
  else if (T <= 8) run_t(std::integral_constant<int, 8>{});
  else run_t(std::integral_constant<int, 16>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_sconv_finalize(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor cache,
    c10::optional<torch::Tensor> verify_win,
    torch::Tensor req_slots,
    c10::optional<torch::Tensor> qo_indptr,
    c10::optional<torch::Tensor> seq_idx_map,
    torch::Tensor attn_out,
    torch::Tensor partial,
    int64_t mode,
    int64_t verify_width,
    bool inplace) {
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const int rows = x.size(0);
  const int D = x.size(1);
  if (rows == 0) return;
  const int gx = (D + 255) / 256;
  auto stream = at::cuda::getCurrentCUDAStream();
  __half* vw_ptr = verify_win.has_value() ? reinterpret_cast<__half*>(verify_win->data_ptr<at::Half>()) : nullptr;
  const int32_t* qo_ptr = qo_indptr.has_value() ? qo_indptr->data_ptr<int32_t>() : nullptr;
  const int32_t* seq_ptr = seq_idx_map.has_value() ? seq_idx_map->data_ptr<int32_t>() : nullptr;

  auto launch = [&](auto m_tag, auto ip_tag) {
    constexpr int MD = decltype(m_tag)::value;
    const int gy = (MD == 1) ? ((rows + 3) / 4) : rows;
    sconv4_finalize_kernel<MD, decltype(ip_tag)::value><<<dim3(gx, gy), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(cache.data_ptr<at::Half>()),
        vw_ptr, req_slots.data_ptr<int64_t>(), qo_ptr, seq_ptr,
        reinterpret_cast<const __half*>(attn_out.data_ptr<at::Half>()),
        partial.data_ptr<float>(), rows, D, static_cast<int>(verify_width));
  };
  if (mode == 0) {
    if (inplace) launch(std::integral_constant<int, 0>{}, std::true_type{});
    else launch(std::integral_constant<int, 0>{}, std::false_type{});
  } else if (mode == 1) {
    if (inplace) launch(std::integral_constant<int, 1>{}, std::true_type{});
    else launch(std::integral_constant<int, 1>{}, std::false_type{});
  } else {
    if (inplace) launch(std::integral_constant<int, 2>{}, std::true_type{});
    else launch(std::integral_constant<int, 2>{}, std::false_type{});
  }
  if (mode == 1) {
    const int bs = qo_indptr->size(0) - 1;
    if (bs > 0) {
      sconv4_update_extend_cache_kernel<<<dim3(gx, bs), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), x.stride(0),
          reinterpret_cast<__half*>(cache.data_ptr<at::Half>()),
          req_slots.data_ptr<int64_t>(), qo_ptr, bs, D);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_pack_tp_top1_push_ar(
    torch::Tensor local_vals,
    torch::Tensor global_ids,
    torch::Tensor buf,
    int64_t rank,
    int64_t tp_size) {
  const at::cuda::OptionalCUDAGuard guard(device_of(local_vals));
  const int bs = local_vals.size(0);
  if (bs == 0) return;
  const int total = static_cast<int>(tp_size) * bs;
  const bool is_f32 = (local_vals.scalar_type() == at::ScalarType::Float);
  auto stream = at::cuda::getCurrentCUDAStream();
  pack_tp_top1_push_ar_kernel<<<(total + 127) / 128, 128, 0, stream>>>(
      local_vals.data_ptr(), global_ids.data_ptr<int64_t>(),
      reinterpret_cast<__half*>(buf.data_ptr<at::Half>()),
      bs, static_cast<int>(rank), static_cast<int>(tp_size), is_f32);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_unpack_tp_top1_push_ar(
    torch::Tensor buf,
    torch::Tensor out_ids,
    int64_t tp_size) {
  const at::cuda::OptionalCUDAGuard guard(device_of(buf));
  const int bs = out_ids.size(0);
  if (bs == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  unpack_tp_top1_push_ar_kernel<<<(bs + 127) / 128, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(buf.data_ptr<at::Half>()),
      out_ids.data_ptr<int64_t>(), bs, static_cast<int>(tp_size));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef SM70_HMMA_RC
#undef SM70_HMMA_RR


void inkling2_msg_ctrl_fused_prefill(
    torch::Tensor dest,
    torch::Tensor msgs,
    torch::Tensor down_w,
    c10::optional<torch::Tensor> down_s,
    torch::Tensor gf_w,
    c10::optional<torch::Tensor> gf_s,
    c10::optional<torch::Tensor> norm_w,
    torch::Tensor h_buf,
    torch::Tensor out,
    double eps,
    double norm_eps) {
  const at::cuda::OptionalCUDAGuard guard(device_of(msgs));
  const int num = msgs.size(0);
  const int num_d = dest.size(0);
  const int T = msgs.size(1);
  if (num == 0 || T == 0) return;
  const bool is_w8 = (down_w.scalar_type() == at::ScalarType::Byte);
  const bool src_f16 = (dest.scalar_type() == at::ScalarType::Half && msgs.scalar_type() == at::ScalarType::Half);
  const bool do_norm = norm_w.has_value();
  const bool out_f16 = (out.scalar_type() == at::ScalarType::Half);
  const int norm_bcast = (do_norm && (norm_w->dim() == 1 || norm_w->size(0) == 1)) ? 1 : 0;
  const __half* ds_p = (is_w8 && down_s.has_value()) ? reinterpret_cast<const __half*>(down_s->data_ptr<at::Half>()) : nullptr;
  const __half* gs_p = (is_w8 && gf_s.has_value()) ? reinterpret_cast<const __half*>(gf_s->data_ptr<at::Half>()) : nullptr;
  const __half* nw_p = do_norm ? reinterpret_cast<const __half*>(norm_w->data_ptr<at::Half>()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 g((T + 63) / 64, num);

  auto launch = [&](auto w8_t, auto sf16_t, auto dn_t, auto of16_t) {
    constexpr bool W8 = decltype(w8_t)::value;
    constexpr bool SF16 = decltype(sf16_t)::value;
    constexpr bool DN = decltype(dn_t)::value;
    constexpr bool OF16 = decltype(of16_t)::value;
    msg_ctrl_prep_down_hmma_kernel<W8, SF16><<<g, 256, 0, stream>>>(
        dest.data_ptr(), msgs.data_ptr(), down_w.data_ptr(), ds_p,
        reinterpret_cast<__half*>(h_buf.data_ptr<at::Half>()),
        num_d, T, static_cast<float>(eps));
    msg_ctrl_gf_epilogue_hmma_kernel<W8, SF16, DN, OF16><<<g, 256, 0, stream>>>(
        dest.data_ptr(), msgs.data_ptr(),
        reinterpret_cast<const __half*>(h_buf.data_ptr<at::Half>()),
        gf_w.data_ptr(), gs_p, nw_p, out.data_ptr(),
        num_d, norm_bcast, T, static_cast<float>(norm_eps));
  };

  auto d3 = [&](auto w8_t, auto sf16_t, auto dn_t) {
    if (out_f16) launch(w8_t, sf16_t, dn_t, std::true_type{});
    else launch(w8_t, sf16_t, dn_t, std::false_type{});
  };
  auto d2 = [&](auto w8_t, auto sf16_t) {
    if (do_norm) d3(w8_t, sf16_t, std::true_type{});
    else d3(w8_t, sf16_t, std::false_type{});
  };
  auto d1 = [&](auto w8_t) {
    if (src_f16) d2(w8_t, std::true_type{});
    else d2(w8_t, std::false_type{});
  };
  if (is_w8) d1(std::true_type{});
  else d1(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_msg_ctrl_down_splitk(
    torch::Tensor pair,
    torch::Tensor down_w,
    c10::optional<torch::Tensor> down_s,
    torch::Tensor part_ws,
    torch::Tensor h_buf) {
  const at::cuda::OptionalCUDAGuard guard(device_of(pair));
  const int num = pair.size(0);
  const int T = pair.size(1);
  const int K = pair.size(2);
  if (num == 0 || T == 0) return;
  const bool is_w8 = (down_w.scalar_type() == at::ScalarType::Byte);
  const __half* ds_p = (is_w8 && down_s.has_value()) ? reinterpret_cast<const __half*>(down_s->data_ptr<at::Half>()) : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto run = [&](auto bm_t, auto sp_t, auto w8_t, int thr) {
    constexpr int BM = decltype(bm_t)::value;
    constexpr int SP = decltype(sp_t)::value;
    constexpr bool W8 = decltype(w8_t)::value;
    const dim3 gd(SP, (T + BM - 1) / BM, num);
    msg_ctrl_down_splitk_hmma_kernel<BM, SP, W8><<<gd, thr, 0, stream>>>(
        reinterpret_cast<const __half*>(pair.data_ptr<at::Half>()),
        down_w.data_ptr(), part_ws.data_ptr<float>(), T, K);
    const int tot = num * T * 64;
    msg_ctrl_splitk_reduce_kernel<SP, W8><<<(tot + 255) / 256, 256, 0, stream>>>(
        part_ws.data_ptr<float>(), ds_p,
        reinterpret_cast<__half*>(h_buf.data_ptr<at::Half>()), num, T);
  };
  auto run_w = [&](auto w8_t) {
    if (T <= 16) run(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{}, w8_t, 64);
    else if (T <= 32) run(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{}, w8_t, 128);
    else run(std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{}, w8_t, 256);
  };
  if (is_w8) run_w(std::true_type{});
  else run_w(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void inkling2_mtp_fold_argmax_w8(
    torch::Tensor latent,
    torch::Tensor fold_w8,
    torch::Tensor fold_s8,
    torch::Tensor fold_b,
    torch::Tensor local_base,
    torch::Tensor part_val,
    torch::Tensor part_id,
    torch::Tensor out_val,
    torch::Tensor out_id,
    int64_t start_idx) {
  const at::cuda::OptionalCUDAGuard guard(device_of(latent));
  const int bs = latent.size(0);
  const int V = fold_w8.size(0);
  if (bs == 0 || V == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 g1(128, bs);
  mtp_fold_argmax_w8_stage1_kernel<<<g1, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(latent.data_ptr<at::Half>()),
      fold_w8.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(fold_s8.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(fold_b.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(local_base.data_ptr<at::Half>()),
      local_base.stride(0),
      part_val.data_ptr<float>(),
      part_id.data_ptr<int32_t>(),
      bs, V);
  mtp_fold_argmax_w8_stage2_kernel<<<bs, 128, 0, stream>>>(
      part_val.data_ptr<float>(),
      part_id.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(out_val.data_ptr<at::Half>()),
      out_id.data_ptr<int64_t>(),
      start_idx);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_inkling2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk8_logsigmoid", &sm70_inkling2::inkling2_topk8_logsigmoid);
  m.def("block_attn_res", &sm70_inkling2::inkling2_block_attn_res);
  m.def("finalize_layer", &sm70_inkling2::inkling2_finalize_layer);
  m.def("msg_ctrl_prep", &sm70_inkling2::inkling2_msg_ctrl_prep);
  m.def("msg_ctrl_epilogue", &sm70_inkling2::inkling2_msg_ctrl_epilogue);
  m.def("qkvr_norm_clip", &sm70_inkling2::inkling2_qkvr_norm_clip);
  m.def("sconv_forward", &sm70_inkling2::inkling2_sconv_forward);
  m.def("sconv_commit_verify", &sm70_inkling2::inkling2_sconv_commit_verify);
  m.def("rel_extend_attn", &sm70_inkling2::inkling2_rel_extend_attn);
  m.def("rel_split_kv_attn", &sm70_inkling2::inkling2_rel_split_kv_attn);
  m.def("dspark_draft_attn", &sm70_inkling2::inkling2_dspark_draft_attn);
  m.def("quantize_w8_u8", &sm70_inkling2::inkling2_quantize_w8_u8);
  m.def("dequant_u8_to_f16", &sm70_inkling2::inkling2_dequant_u8_to_f16);
  m.def("dense_fp16", &sm70_inkling2::inkling2_dense_fp16);
  m.def("router_topk8", &sm70_inkling2::inkling2_router_topk8);
  m.def("msg_ctrl_small_gemm", &sm70_inkling2::inkling2_msg_ctrl_small_gemm);
  m.def("sconv_finalize", &sm70_inkling2::inkling2_sconv_finalize);
  m.def("pack_tp_top1_push_ar", &sm70_inkling2::inkling2_pack_tp_top1_push_ar);
  m.def("unpack_tp_top1_push_ar", &sm70_inkling2::inkling2_unpack_tp_top1_push_ar);
  m.def("msg_ctrl_fused_prefill", &sm70_inkling2::inkling2_msg_ctrl_fused_prefill);
  m.def("msg_ctrl_down_splitk", &sm70_inkling2::inkling2_msg_ctrl_down_splitk);
  m.def("mtp_fold_argmax_w8", &sm70_inkling2::inkling2_mtp_fold_argmax_w8);
}
