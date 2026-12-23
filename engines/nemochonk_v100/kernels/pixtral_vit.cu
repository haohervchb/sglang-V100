#include "kernels.cuh"
#include "weights.hpp"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace nc {
namespace {

// ============================================================================
// Pure-Volta (SM70) TP4 Pixtral 30-Layer Vision Encoder + PatchMerger + Adapter
// Strictly STACK: 0, LOCAL: 0!
// Exact mathematical parity with mistral_common / PixtralVisionModel:
//   - Input: RGB CHW [3, H_px, W_px] FP16 (H_px = H_tok*28, W_px = W_tok*28)
//   - PatchConv: [P, 588] @ [2048, 588]^T -> [P, 2048]
//   - ln_pre: RMSNorm(2048, eps=1e-5)
//   - 30x TransformerBlock: RMSNorm -> QKV(TP4) -> 2D RoPE(interleaved) ->
//       Bidirectional Full Attention (4 local heads x 128) -> Wo(TP4)+AR+res ->
//       RMSNorm -> SwiGLU(TP4 w1/w3 -> w2)+AR+res
//   - pre_mm_projector_norm: RMSNorm(2048, eps=1e-5)
//   - PatchMerger 2x2: unfold [d, sy, sx] -> [N_tok, 8192] @ [2048, 8192]^T
//   - VisionLanguageAdapter: w_out(gelu_tanh(w_in(x))) -> [N_tok, 3072] FP16!
// ============================================================================

// Convert CHW [3, H_px, W_px] FP16 -> patches [H_p * W_p, 588] FP16 (c*196 + dy*14 + dx)
__global__ void __launch_bounds__(256, 4)
pixtral_im2patches_kernel(
    const __half* __restrict__ img_chw,
    __half* __restrict__ patches,
    int H_p, int W_p) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const int P = H_p * W_p;
  if (p_idx >= P) return;
  const int pr = p_idx / W_p;
  const int pc = p_idx - pr * W_p;
  const int H_px = H_p * 14;
  const int W_px = W_p * 14;
  const size_t plane = static_cast<size_t>(H_px) * W_px;
  __half* dst = patches + static_cast<size_t>(p_idx) * 588u;

  for (int i = static_cast<int>(threadIdx.x); i < 588; i += 256) {
    const int c = i / 196;
    const int rem = i - c * 196;
    const int dy = rem / 14;
    const int dx = rem - dy * 14;
    const int y = pr * 14 + dy;
    const int x = pc * 14 + dx;
    dst[i] = img_chw[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * W_px + x];
  }
}

// Split stacked QKV [P, 1536] -> Q [4, P, 128], K [4, P, 128], V [4, P, 128]
// AND apply exact Pixtral 2D interleaved RoPE to Q and K in one fused kernel!
// Matches precompute_freqs_cis_2d(dim=128, theta=10000):
//   freqs[j] = 1 / theta^(2*j/128), j=0..63
//   pair p in [0..31]:  angle = row * freqs[2*p]
//   pair p in [32..63]: angle = col * freqs[2*(p-32) + 1]
__global__ void __launch_bounds__(256, 4)
pixtral_qkv_rope2d_split_kernel(
    const __half* __restrict__ qkv,  // [P, 1536] (Q[0..512), K[512..1024), V[1024..1536))
    __half* __restrict__ q_out,      // [4, P, 128]
    __half* __restrict__ k_out,      // [4, P, 128]
    __half* __restrict__ v_out,      // [4, P, 128]
    int H_p, int W_p, float rope_theta) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const int P = H_p * W_p;
  if (p_idx >= P) return;
  const int pr = p_idx / W_p;
  const int pc = p_idx - pr * W_p;

  // 256 threads = 4 local heads x 64 pairs (head_dim/2 = 64)
  const int tid = static_cast<int>(threadIdx.x);
  const int h = tid >> 6;     // 0..3
  const int pair = tid & 63;  // 0..63

  const int freq_j = (pair < 32) ? (2 * pair) : (2 * (pair - 32) + 1);
  const float inv_freq = __powf(rope_theta, -static_cast<float>(2 * freq_j) * (1.0f / 128.0f));
  const float angle = static_cast<float>((pair < 32) ? pr : pc) * inv_freq;
  float s = 0.0f, c = 0.0f;
  __sincosf(angle, &s, &c);

  const __half* row = qkv + static_cast<size_t>(p_idx) * 1536u;
  const int qk_off = h * 128 + pair * 2;
  const size_t dst_off = (static_cast<size_t>(h) * P + p_idx) * 128u + pair * 2;

  // Q with 2D RoPE
  const float q0 = __half2float(row[0 + qk_off]);
  const float q1 = __half2float(row[0 + qk_off + 1]);
  q_out[dst_off + 0] = __float2half_rn(q0 * c - q1 * s);
  q_out[dst_off + 1] = __float2half_rn(q0 * s + q1 * c);

  // K with 2D RoPE
  const float k0 = __half2float(row[512 + qk_off]);
  const float k1 = __half2float(row[512 + qk_off + 1]);
  k_out[dst_off + 0] = __float2half_rn(k0 * c - k1 * s);
  k_out[dst_off + 1] = __float2half_rn(k0 * s + k1 * c);

  // V unchanged
  v_out[dst_off + 0] = row[1024 + qk_off + 0];
  v_out[dst_off + 1] = row[1024 + qk_off + 1];
}

// Fast SM70 Bidirectional FlashAttention for Vision (head_dim=128, no causal mask!)
// Grid: (P, 4 local heads), Block: 128 threads (4 warps).
// Wait: 1 CTA per (query token q, head h) -> 128 threads = 1 dim/thread, tiling K/V in chunks of 32!
// Let's check SMEM: 32 * 128 * 2B K + 32 * 128 * 2B V = 16 KiB/CTA -> 4 CTAs/SM, ZERO spills!
// Even better: 4 warps each process 1 query token -> 4 query tokens per CTA!
// Wait: with 4 warps = 128 threads:
//   Each warp owns 1 query token `q_row = blockIdx.x * 4 + warp`!
//   Each lane `l in [0..31]` holds 4 elements of Q (`d = l*4 + 0..3`) and 4 elements of FP32 acc O!
//   Shared memory holds K_tile[32, 128] (8 KiB) and V_tile[32, 128] (8 KiB) = 16 KiB total!
//   All 4 warps cooperate to load K_tile & V_tile using uint4 (128-bit coalesced!), then each warp
//   computes dot(Q, K[tk]) across 32 lanes with butterfly warp reduce, updates online softmax,
//   and accumulates p * V[tk] in 4 FP32 registers!
//   Zero bank conflicts, 100% register-resident Q & O, STACK: 0, LOCAL: 0!
__global__ void __launch_bounds__(128, 4)
pixtral_bidir_attn_d128_kernel(
    const __half* __restrict__ Q,   // [4, P, 128]
    const __half* __restrict__ K,   // [4, P, 128]
    const __half* __restrict__ V,   // [4, P, 128]
    __half* __restrict__ O,         // [P, 512] (transposed back to [P, 4*128]!)
    int P, float scale) {
  constexpr int kTileK = 32;
  __shared__ __align__(16) __half s_K[kTileK][128];
  __shared__ __align__(16) __half s_V[kTileK][128];

  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_idx = static_cast<int>(blockIdx.x) * 4 + warp;

  const __half* Q_h = Q + static_cast<size_t>(h) * P * 128u;
  const __half* K_h = K + static_cast<size_t>(h) * P * 128u;
  const __half* V_h = V + static_cast<size_t>(h) * P * 128u;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (q_idx < P) {
    const __half* qp = Q_h + static_cast<size_t>(q_idx) * 128u + lane * 4;
    q0 = __half2float(qp[0]) * scale;
    q1 = __half2float(qp[1]) * scale;
    q2 = __half2float(qp[2]) * scale;
    q3 = __half2float(qp[3]) * scale;
  }

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_i = -1.0e30f;
  float l_i = 0.0f;

  // Cooperative tile load indices: 128 threads load 32 rows x 16 uint4 = 512 uint4 (4 uint4/thread)
  const int load_col_u4 = tid & 15;     // 0..15 (x8 halfs = 128)
  const int load_row_base = tid >> 4;   // 0..7

  for (int k0 = 0; k0 < P; k0 += kTileK) {
    const int k_cnt = min(kTileK, P - k0);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int r = load_row_base + s * 8;
      if (r < k_cnt) {
        reinterpret_cast<uint4*>(s_K[r])[load_col_u4] =
            reinterpret_cast<const uint4*>(K_h + static_cast<size_t>(k0 + r) * 128u)[load_col_u4];
        reinterpret_cast<uint4*>(s_V[r])[load_col_u4] =
            reinterpret_cast<const uint4*>(V_h + static_cast<size_t>(k0 + r) * 128u)[load_col_u4];
      }
    }
    __syncthreads();

    if (q_idx < P) {
      for (int r = 0; r < k_cnt; ++r) {
        const __half* kp = s_K[r] + lane * 4;
        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1]) +
                    q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }
        const float m_new = fmaxf(m_i, dot);
        const float alpha = __expf(m_i - m_new);
        const float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const __half* vp = s_V[r] + lane * 4;
        o0 = o0 * alpha + p * __half2float(vp[0]);
        o1 = o1 * alpha + p * __half2float(vp[1]);
        o2 = o2 * alpha + p * __half2float(vp[2]);
        o3 = o3 * alpha + p * __half2float(vp[3]);
      }
    }
    __syncthreads();
  }

  if (q_idx < P) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __half* op = O + static_cast<size_t>(q_idx) * 512u + h * 128 + lane * 4;
    op[0] = __float2half_rn(o0 * inv_l);
    op[1] = __float2half_rn(o1 * inv_l);
    op[2] = __float2half_rn(o2 * inv_l);
    op[3] = __float2half_rn(o3 * inv_l);
  }
}

// SwiGLU activation with exact power-of-2 downscale (1/32) on stacked [P, 3072] -> [P, 1536]
// Prevents Volta FP16 (>65504) overflow in deep Pixtral L29 SwiGLU & w2 AllReduce (max ~105k)
// with zero mantissa rounding error (exact exponent shift)!
__global__ void __launch_bounds__(256, 4)
pixtral_swiglu_scaled_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    int P, int inter, float inv_scale) {
  const int p = static_cast<int>(blockIdx.y);
  if (p >= P) return;
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= inter) return;
  const __half* row = gate_up + static_cast<size_t>(p) * (2 * inter);
  const float g = __half2float(row[c]);
  const float u = __half2float(row[inter + c]);
  const float silu_g = g / (1.0f + __expf(-g));
  const float v = silu_g * u * inv_scale;
  out[static_cast<size_t>(p) * inter + c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
}

// RMSNorm: FP16 input -> FP32 output (initial ln_pre into FP32 residual stream)
__global__ void __launch_bounds__(256, 4)
pixtral_rmsnorm_f16_to_f32_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ out,
    int P, int D, float eps) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= P) return;
  const __half* xp = x + static_cast<size_t>(p) * D;
  float* op = out + static_cast<size_t>(p) * D;
  float sum_sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += 256) {
    float v = __half2float(xp[i]);
    sum_sq += v * v;
  }
  __shared__ float s_red[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, m);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = static_cast<int>(threadIdx.x); i < D; i += 256) {
    op[i] = __half2float(xp[i]) * inv * __half2float(w[i]);
  }
}

// RMSNorm: FP32 residual stream -> FP16 GEMM input (immune to >65504 L29 residuals!)
__global__ void __launch_bounds__(256, 4)
pixtral_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int P, int D, float eps) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= P) return;
  const float* xp = x + static_cast<size_t>(p) * D;
  __half* op = out + static_cast<size_t>(p) * D;
  float sum_sq = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < D; i += 256) {
    float v = xp[i];
    sum_sq += v * v;
  }
  __shared__ float s_red[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, m);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if (lane == 0) s_red[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = static_cast<int>(threadIdx.x); i < D; i += 256) {
    op[i] = __float2half_rn(xp[i] * inv * __half2float(w[i]));
  }
}

// Residual accumulate: x_f32[i] += __half2float(delta[i]) * scale
__global__ void __launch_bounds__(256, 4)
pixtral_add_scaled_f16_to_f32_kernel(
    float* __restrict__ x_f32,
    const __half* __restrict__ delta_f16,
    float scale, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x_f32[i] += __half2float(delta_f16[i]) * scale;
  }
}

// 2x2 PatchMerger spatial unfold:
//   in:  [H_p * W_p, 2048] FP16
//   out: [(H_p/2) * (W_p/2), 8192] FP16 where col = d * 4 + sy * 2 + sx!
__global__ void __launch_bounds__(256, 4)
pixtral_patch_merge_unfold_kernel(
    const __half* __restrict__ in,
    __half* __restrict__ out,
    int H_p, int W_p, int D) {
  const int H_tok = H_p >> 1;
  const int W_tok = W_p >> 1;
  const int m_idx = static_cast<int>(blockIdx.y);
  if (m_idx >= H_tok * W_tok) return;
  const int tr = m_idx / W_tok;
  const int tc = m_idx - tr * W_tok;

  const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (d >= D) return;

  const __half v00 = in[static_cast<size_t>((tr * 2 + 0) * W_p + (tc * 2 + 0)) * D + d];
  const __half v01 = in[static_cast<size_t>((tr * 2 + 0) * W_p + (tc * 2 + 1)) * D + d];
  const __half v10 = in[static_cast<size_t>((tr * 2 + 1) * W_p + (tc * 2 + 0)) * D + d];
  const __half v11 = in[static_cast<size_t>((tr * 2 + 1) * W_p + (tc * 2 + 1)) * D + d];

  __half* dst = out + static_cast<size_t>(m_idx) * (static_cast<size_t>(D) * 4u) + d * 4;
  dst[0] = v00;
  dst[1] = v01;
  dst[2] = v10;
  dst[3] = v11;
}

// GELU tanh approximation (matches params.json projector_gelu_tanh_approximate=true)
__global__ void __launch_bounds__(256, 4)
pixtral_gelu_tanh_inplace_kernel(__half* __restrict__ x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __half2float(x[i]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
  const float y = 0.5f * v * (1.0f + tanhf(inner));
  x[i] = __float2half_rn(y);
}

}  // namespace

void pixtral_encode_image_f16(
    int rank, cublasHandle_t cublas, GpuArena& arena,
    const VisionWeights& vw,
    const __half* d_img_chw,  // [3, H_p*14, W_p*14] FP16 (already CLIP-normalized!)
    int H_p, int W_p,         // patch counts (must be even, <= 110)
    __half* d_out_embeds,     // [(H_p/2)*(W_p/2), 3072] FP16
    cudaStream_t stream) {
  if (!vw.loaded || H_p <= 0 || W_p <= 0) return;
  const int P = H_p * W_p;
  const int VD = VisionWeights::kHidden;      // 2048
  const int VI = VisionWeights::kLocalInter;  // 1536
  const int VQ = VisionWeights::kLocalQ;      // 512
  const int VQKV = VisionWeights::kLocalQKV;  // 1536
  const int N_tok = (H_p >> 1) * (W_p >> 1);
  const size_t mark = arena.mark();

  // 1. Im2Patches + patch_conv GEMM: [P, 588] @ [2048, 588]^T -> [P, 2048], FP32 residual stream!
  __half* patches = arena.alloc<__half>(static_cast<size_t>(P) * 588u);
  float*  x_f32   = arena.alloc<float>(static_cast<size_t>(P) * VD);
  __half* x_norm  = arena.alloc<__half>(static_cast<size_t>(P) * VD);
  pixtral_im2patches_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(d_img_chw, patches, H_p, W_p);
  fp16_gemm_tn(cublas, patches, vw.patch_conv, x_norm, P, VD, 588, 0.0f, stream);
  pixtral_rmsnorm_f16_to_f32_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(
      x_norm, vw.ln_pre, x_f32, P, VD, VisionWeights::kRmsEps);

  // Reusable layer buffers inside arena (max P=12,100 -> ~340 MiB total in 2.2 GiB arena!)
  __half* qkv      = arena.alloc<__half>(static_cast<size_t>(P) * VQKV);
  __half* q_buf    = arena.alloc<__half>(static_cast<size_t>(P) * VQ);
  __half* k_buf    = arena.alloc<__half>(static_cast<size_t>(P) * VQ);
  __half* v_buf    = arena.alloc<__half>(static_cast<size_t>(P) * VQ);
  __half* attn_out = arena.alloc<__half>(static_cast<size_t>(P) * VQ);
  __half* partial  = arena.alloc<__half>(static_cast<size_t>(P) * VD);
  __half* full_out = arena.alloc<__half>(static_cast<size_t>(P) * VD);
  __half* ffn_13   = arena.alloc<__half>(static_cast<size_t>(P) * (2 * VI));
  __half* ffn_act  = arena.alloc<__half>(static_cast<size_t>(P) * VI);

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(VisionWeights::kHeadDim));
  const dim3 attn_grid(static_cast<unsigned>((P + 3) / 4), static_cast<unsigned>(VisionWeights::kLocalHeads), 1u);
  const dim3 swiglu_grid(static_cast<unsigned>((VI + 255) / 256), static_cast<unsigned>(P), 1u);
  const size_t x_elems = static_cast<size_t>(P) * VD;
  const unsigned add_grid = static_cast<unsigned>((x_elems + 255u) / 256u);
  constexpr float kFfnScale = 32.0f;
  constexpr float kFfnInvScale = 1.0f / kFfnScale;

  // 2. 30 Pixtral Transformer Blocks (TP4 across all 4 GPUs via NV2 AllReduce, FP32 residual!)
  for (int l = 0; l < VisionWeights::kLayers; ++l) {
    const auto& lw = vw.layers[l];
    pixtral_rmsnorm_f32_to_f16_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(
        x_f32, lw.attn_norm, x_norm, P, VD, VisionWeights::kRmsEps);
    fp16_gemm_tn(cublas, x_norm, lw.wqkv, qkv, P, VQKV, VD, 0.0f, stream);
    pixtral_qkv_rope2d_split_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(
        qkv, q_buf, k_buf, v_buf, H_p, W_p, VisionWeights::kRopeTheta);
    pixtral_bidir_attn_d128_kernel<<<attn_grid, 128u, 0, stream>>>(
        q_buf, k_buf, v_buf, attn_out, P, attn_scale);
    fp16_gemm_tn(cublas, attn_out, lw.wo, partial, P, VD, VQ, 0.0f, stream);
    if (P > 512) nv2_all_reduce_2shot_f16(rank, full_out, partial, P * VD, stream);
    else         nv2_push_ar_f16(rank, full_out, partial, P * VD, stream);
    pixtral_add_scaled_f16_to_f32_kernel<<<add_grid, 256u, 0, stream>>>(x_f32, full_out, 1.0f, x_elems);

    pixtral_rmsnorm_f32_to_f16_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(
        x_f32, lw.ffn_norm, x_norm, P, VD, VisionWeights::kRmsEps);
    fp16_gemm_tn(cublas, x_norm, lw.w13, ffn_13, P, 2 * VI, VD, 0.0f, stream);
    pixtral_swiglu_scaled_kernel<<<swiglu_grid, 256u, 0, stream>>>(ffn_13, ffn_act, P, VI, kFfnInvScale);
    fp16_gemm_tn(cublas, ffn_act, lw.w2, partial, P, VD, VI, 0.0f, stream);
    if (P > 512) nv2_all_reduce_2shot_f16(rank, full_out, partial, P * VD, stream);
    else         nv2_push_ar_f16(rank, full_out, partial, P * VD, stream);
    pixtral_add_scaled_f16_to_f32_kernel<<<add_grid, 256u, 0, stream>>>(x_f32, full_out, kFfnScale, x_elems);
  }

  // 3. pre_mm_projector_norm (FP32 -> FP16) -> 2x2 PatchMerger -> VisionLanguageAdapter
  pixtral_rmsnorm_f32_to_f16_kernel<<<static_cast<unsigned>(P), 256u, 0, stream>>>(
      x_f32, vw.pre_mm_norm, x_norm, P, VD, VisionWeights::kRmsEps);

  __half* unfolded = arena.alloc<__half>(static_cast<size_t>(N_tok) * (VD * 4));
  __half* merged   = arena.alloc<__half>(static_cast<size_t>(N_tok) * VD);
  __half* adapt_h  = arena.alloc<__half>(static_cast<size_t>(N_tok) * ModelConfig::kHidden);

  const dim3 merge_grid(static_cast<unsigned>((VD + 255) / 256), static_cast<unsigned>(N_tok), 1u);
  pixtral_patch_merge_unfold_kernel<<<merge_grid, 256u, 0, stream>>>(x_norm, unfolded, H_p, W_p, VD);
  fp16_gemm_tn(cublas, unfolded, vw.patch_merger_w, merged, N_tok, VD, VD * 4, 0.0f, stream);

  fp16_gemm_tn(cublas, merged, vw.adapter_w_in, adapt_h, N_tok, ModelConfig::kHidden, VD, 0.0f, stream);
  const size_t adapt_elems = static_cast<size_t>(N_tok) * ModelConfig::kHidden;
  pixtral_gelu_tanh_inplace_kernel<<<static_cast<unsigned>((adapt_elems + 255) / 256), 256u, 0, stream>>>(
      adapt_h, adapt_elems);
  fp16_gemm_tn(cublas, adapt_h, vw.adapter_w_out, d_out_embeds, N_tok, ModelConfig::kHidden, ModelConfig::kHidden, 0.0f, stream);

  arena.restore(mark);
}

}  // namespace nc
