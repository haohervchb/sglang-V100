// Native Volta (SM70) Fused Kernels for Muse-Glimmer-1.5-30B (4x V100-SXM2 TP4).
//
// Zero-spill (100% STACK:0 LOCAL:0) kernels covering:
//   1. Fused weightless embed_norm + Gemma2 input_layernorm (1+w)
//   2. Standalone Gemma2 4-norm sandwich (post_norm(1+w, 1e-8) -> res += x -> next_norm)
//   3. Fused strided [Q, Gate, K, V] -> weightless QK-Norm + optional NeoX RoPE + FP16/FP8-E5M2 KV write
//   4. Fused GQA-8 (8 Q heads / 1 KV head, D=128) Split-K Paged Decode Attention + sigmoid(gate)
//      supporting both FP16 & FP8-E5M2 KV and both SWA-2048 (with SWAKVPool map) & full attention
//   5. Prefill helpers: strided sigmoid(gate)*attn_out and 32-row interleaved silu_mul
//   6. High-BW Exact FP16 Decode GEMV (M=1..4) & HMMA BM64xBN64xBK64 (M=5..64) with fused SiLU*Mul
//   7. High-BW Online W8A16 Packed GEMV (M=1..4), HMMA MB=1/2 (M=5..16), HMMA BM64xBN32 (M=17..64),
//      plus vectorized pack_w8_mma & dequant_packed_u8 (for cuBLASLt prefill).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace sglang::sm70_muse_glimmer {

// DirectPush NV2 Lamport epilogue state (registered once per process by Python after nv2.init)
struct DirectPushCtx {
  uint8_t* self_base = nullptr;
  uint8_t* p1_base = nullptr;
  uint8_t* p2_base = nullptr;
  uint8_t* p3_base = nullptr;
  const uint32_t* d_epoch = nullptr;
  size_t epoch_stride = 0;
};

static DirectPushCtx g_dp_ctx[8];

__device__ __forceinline__ uint32_t muse_clear_pos_zero_h2(uint32_t h2) {
  uint32_t lo = h2 & 0xFFFFu;
  uint32_t hi = h2 >> 16;
  if (lo == 0u) lo = 0x8000u;
  if (hi == 0u) hi = 0x8000u;
  return lo | (hi << 16);
}

__device__ __forceinline__ uint4 muse_clear_pos_zero_u4(uint4 v) {
  v.x = muse_clear_pos_zero_h2(v.x);
  v.y = muse_clear_pos_zero_h2(v.y);
  v.z = muse_clear_pos_zero_h2(v.z);
  v.w = muse_clear_pos_zero_h2(v.w);
  return v;
}

__device__ __forceinline__ void muse_st_vol_u4(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

__device__ __forceinline__ void direct_push_write_u4(
    const DirectPushCtx& dp, size_t epoch_off, size_t u4_idx, uint4 v, int rot = 0) {
  reinterpret_cast<uint4*>(dp.self_base + epoch_off)[u4_idx] = v;
  const uint4 v_nz = muse_clear_pos_zero_u4(v);
  uint4* const p1 = reinterpret_cast<uint4*>(dp.p1_base + epoch_off) + u4_idx;
  uint4* const p2 = reinterpret_cast<uint4*>(dp.p2_base + epoch_off) + u4_idx;
  uint4* const p3 = reinterpret_cast<uint4*>(dp.p3_base + epoch_off) + u4_idx;
  const int p0 = rot % 3;
  uint4* const d0 = (p0 == 0) ? p1 : ((p0 == 1) ? p2 : p3);
  uint4* const d1 = (p0 == 0) ? p2 : ((p0 == 1) ? p3 : p1);
  uint4* const d2 = (p0 == 0) ? p3 : ((p0 == 1) ? p1 : p2);
  muse_st_vol_u4(d0, v_nz);
  muse_st_vol_u4(d1, v_nz);
  muse_st_vol_u4(d2, v_nz);
}


// ============================================================================
// 4b. Native SM70 Split-KV DFlash-2 Draft Attention (ext_len <= 32, GQA <= 4, D=128)
//     Replaces 10-110ms Triton extend_attention_fwd on V100 with ~0.35ms zero-spill CUDA!
// ============================================================================
__device__ __forceinline__ float df_warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ int64_t df_ld_idx(const void* ptr, bool is_i64, int idx) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

template <bool IS_CAUSAL>
__global__ void __launch_bounds__(256, 3) dflash_draft_attn_stage1_kernel(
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
  constexpr int kMaxGroup = 4;
  constexpr int kD = 128;
  constexpr float kLog2e = 1.44269504088896340736f;

  const int split = static_cast<int>(blockIdx.x);
  const int bk = static_cast<int>(blockIdx.y);
  const int q_tile = static_cast<int>(blockIdx.z);
  const int b = bk / kv_heads;
  const int kvh = bk - b * kv_heads;
  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int d4 = lane * 4;
  const int qi = q_tile * 8 + warp;

  const int q_start = static_cast<int>(df_ld_idx(qo_indptr, qo_is_i64, b));
  const int ext_len = static_cast<int>(df_ld_idx(qo_indptr, qo_is_i64, b + 1)) - q_start;
  const int kv_start = static_cast<int>(df_ld_idx(kv_indptr, kv_ind_is_i64, b));
  const int prefix_len = static_cast<int>(df_ld_idx(kv_indptr, kv_ind_is_i64, b + 1)) - kv_start;
  const bool valid_q = (qi < ext_len);
  const int64_t q_row = static_cast<int64_t>(q_start + qi);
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
      q_reg[g][0] = f0.x * scale;
      q_reg[g][1] = f0.y * scale;
      q_reg[g][2] = f1.x * scale;
      q_reg[g][3] = f1.y * scale;
    } else {
      q_reg[g][0] = q_reg[g][1] = q_reg[g][2] = q_reg[g][3] = 0.0f;
    }
  }

  float m_g[kMaxGroup], l_g[kMaxGroup], o_g[kMaxGroup][4];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    m_g[g] = -1e30f;
    l_g[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_g[g][i] = 0.0f;
  }

  int eff_start = 0;
  if (window > 0 && prefix_len > window) {
    eff_start = prefix_len - window;
  }
  const int active_len = max(0, prefix_len - eff_start);
  const int chunk = max(8, ((active_len + splits - 1) / splits + 7) & ~7);
  const int s0 = eff_start + split * chunk;
  const int s1 = min(s0 + chunk, prefix_len);

  __shared__ __align__(16) __half sk[8][136];
  __shared__ __align__(16) __half sv[8][136];

  // Stage 1: Prefix KV from paged pool
  for (int base = s0; base < s1; base += 8) {
    const int load_pos = base + warp;
    if (load_pos < s1) {
      const int64_t loc = df_ld_idx(kv_indices, kv_idx_is_i64, kv_start + load_pos);
      *reinterpret_cast<uint2*>(&sk[warp][d4]) = __ldg(reinterpret_cast<const uint2*>(
          K_Buf + loc * stride_ks + kvh * stride_kh + d4));
      *reinterpret_cast<uint2*>(&sv[warp][d4]) = __ldg(reinterpret_cast<const uint2*>(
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
#pragma unroll
        for (int g = 0; g < kMaxGroup; ++g) {
          if (g < group) {
            const float dot = df_warp_sum_f32(
                q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y +
                q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y);
            const float m_new = fmaxf(m_g[g], dot);
            const float alpha = (m_g[g] <= -1e29f) ? 0.0f : exp2f((m_g[g] - m_new) * kLog2e);
            const float p = exp2f((dot - m_new) * kLog2e);
            l_g[g] = l_g[g] * alpha + p;
            m_g[g] = m_new;
            o_g[g][0] = o_g[g][0] * alpha + p * vf0.x;
            o_g[g][1] = o_g[g][1] * alpha + p * vf0.y;
            o_g[g][2] = o_g[g][2] * alpha + p * vf1.x;
            o_g[g][3] = o_g[g][3] * alpha + p * vf1.y;
          }
        }
      }
    }
    __syncthreads();
  }

  // Stage 2: Extend tokens (split 0 only)
  if (split == 0) {
    for (int eb = 0; eb < ext_len; eb += 8) {
      const int load_e = eb + warp;
      if (load_e < ext_len) {
        const int64_t erow = static_cast<int64_t>(q_start + load_e);
        *reinterpret_cast<uint2*>(&sk[warp][d4]) = __ldg(reinterpret_cast<const uint2*>(
            K_Ext + erow * stride_kt_ext + kvh * stride_kh_ext + d4));
        *reinterpret_cast<uint2*>(&sv[warp][d4]) = __ldg(reinterpret_cast<const uint2*>(
            V_Ext + erow * stride_vt_ext + kvh * stride_vh_ext + d4));
      }
      __syncthreads();

      const int n_valid = min(8, ext_len - eb);
      if (valid_q) {
        for (int e_off = 0; e_off < n_valid; ++e_off) {
          const int ek = eb + e_off;
          if constexpr (IS_CAUSAL) {
            if (ek > qi) break;
          }
          if (window > 0 && qi > ek + window) continue;
          const uint2 kv = *reinterpret_cast<const uint2*>(&sk[e_off][d4]);
          const uint2 vv = *reinterpret_cast<const uint2*>(&sv[e_off][d4]);
          const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
          const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
          const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
          const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);
#pragma unroll
          for (int g = 0; g < kMaxGroup; ++g) {
            if (g < group) {
              const float dot = df_warp_sum_f32(
                  q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y +
                  q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y);
              const float m_new = fmaxf(m_g[g], dot);
              const float alpha = (m_g[g] <= -1e29f) ? 0.0f : exp2f((m_g[g] - m_new) * kLog2e);
              const float p = exp2f((dot - m_new) * kLog2e);
              l_g[g] = l_g[g] * alpha + p;
              m_g[g] = m_new;
              o_g[g][0] = o_g[g][0] * alpha + p * vf0.x;
              o_g[g][1] = o_g[g][1] * alpha + p * vf0.y;
              o_g[g][2] = o_g[g][2] * alpha + p * vf1.x;
              o_g[g][3] = o_g[g][3] * alpha + p * vf1.y;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (valid_q) {
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        const int h = kvh * group + g;
        const int64_t slot = (q_row * heads + h) * splits + split;
        *reinterpret_cast<float4*>(Mid_O + slot * kD + d4) =
            make_float4(o_g[g][0], o_g[g][1], o_g[g][2], o_g[g][3]);
        if (lane == 0) {
          Mid_ML[slot * 2 + 0] = m_g[g];
          Mid_ML[slot * 2 + 1] = l_g[g];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128, 4) dflash_draft_attn_reduce_kernel(
    const float* __restrict__ Mid_O,
    const float* __restrict__ Mid_ML,
    __half* __restrict__ Y,
    int64_t stride_yt,
    int64_t stride_yh,
    int heads,
    int splits,
    float out_scale) {
  constexpr int kD = 128;
  constexpr float kLog2e = 1.44269504088896340736f;
  const int64_t q_row = static_cast<int64_t>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  const int64_t base = (q_row * heads + h) * splits;

  float m_max = -1e30f;
  for (int s = 0; s < splits; ++s) {
    const float ls = Mid_ML[(base + s) * 2 + 1];
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, Mid_ML[(base + s) * 2 + 0]);
    }
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float ls = Mid_ML[(base + s) * 2 + 1];
    if (ls <= 0.0f) continue;
    const float ms = Mid_ML[(base + s) * 2 + 0];
    const float w = exp2f((ms - m_max) * kLog2e);
    l_tot += ls * w;
    o_tot += Mid_O[(base + s) * kD + d] * w;
  }
  const float inv_l = (l_tot > 0.0f) ? (out_scale / l_tot) : 0.0f;
  Y[q_row * stride_yt + h * stride_yh + d] = __float2half_rn(o_tot * inv_l);
}


// ============================================================================
// Common SM70 helpers
// ============================================================================
__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float block_sum_f32_512(float v, float* smem_warps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum_f32(v);
  if (lane == 0) smem_warps[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < 16) ? smem_warps[lane] : 0.0f;
    total = warp_sum_f32(total);
    if (lane == 0) smem_warps[0] = total;
  }
  __syncthreads();
  return smem_warps[0];
}

// IEEE FP8 E5M2 conversion (same 5-bit exponent bias=15 as FP16!)
__device__ __forceinline__ uint8_t fp16_to_fp8_e5m2(uint16_t h) {
  const uint32_t sign = (h >> 8) & 0x80u;
  const uint32_t abs_h = h & 0x7FFFu;
  if (abs_h >= 0x7C00u) {
    // Inf or NaN
    return static_cast<uint8_t>(sign | ((abs_h > 0x7C00u) ? 0x7Fu : 0x7Cu));
  }
  // Round-to-nearest-even of low 8 mantissa bits; clamp overflow to max finite 0x7B (57344)
  const uint32_t rne = (abs_h >> 8) & 1u;
  uint32_t rounded = (abs_h + 0x7Fu + rne) >> 8;
  if (rounded > 0x7Bu) rounded = 0x7Bu;
  return static_cast<uint8_t>(sign | rounded);
}

__device__ __forceinline__ __half fp8_e5m2_to_fp16(uint8_t b) {
  uint16_t bits = static_cast<uint16_t>(b) << 8;
  return *reinterpret_cast<const __half*>(&bits);
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_fp16_u4(uint2 v8) {
  const uint32_t a = v8.x;
  const uint32_t b = v8.y;
  uint4 out;
  out.x = ((a & 0x000000FFu) << 8) | ((a & 0x0000FF00u) << 16);
  out.y = ((a & 0x00FF0000u) >> 8) | (a & 0xFF000000u);
  out.z = ((b & 0x000000FFu) << 8) | ((b & 0x0000FF00u) << 16);
  out.w = ((b & 0x00FF0000u) >> 8) | (b & 0xFF000000u);
  return out;
}

__device__ __forceinline__ int swiz32_w8(int row) {
  return (row >> 1) & 3;
}

#define MUSE_MMA_8N8K4(C, A0, A1, B0, B1)                                \
  asm volatile(                                                          \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                 \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                  \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                     \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),      \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                               \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

#define MUSE_MMA_8N8K4_RR(C, A0, A1, B0, B1)                             \
  asm volatile(                                                          \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                 \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                  \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                    \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),      \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                               \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void unpack_u8x4_mma(uint32_t u4, uint32_t& h0, uint32_t& h1) {
  const __half2 bias = __float2half2_rn(1152.0f);
  const uint32_t r0 = __byte_perm(u4, 0x64646464u, 0x4140);
  const uint32_t r1 = __byte_perm(u4, 0x64646464u, 0x4342);
  const __half2 t0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), bias);
  const __half2 t1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), bias);
  h0 = *reinterpret_cast<const uint32_t*>(&t0);
  h1 = *reinterpret_cast<const uint32_t*>(&t1);
}

// ============================================================================
// 1. Fused Weightless Embed-Norm + Gemma2 Input LayerNorm (H <= 8192, H % 8 == 0)
// ============================================================================
template <bool DO_EMBED_NORM, bool DO_INPUT_LN>
__global__ void __launch_bounds__(512, 2)
muse_embed_norm_input_ln_f16_kernel(
    __half* __restrict__ residual,
    __half* __restrict__ hidden_out,
    const __half* __restrict__ input_ln_w,
    int M, int H, float eps) {
  __shared__ float s_warps[16];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int h_u4 = H >> 3;
  uint4* res_row = reinterpret_cast<uint4*>(residual) + static_cast<size_t>(m) * h_u4;
  uint4* out_row = DO_INPUT_LN ? (reinterpret_cast<uint4*>(hidden_out) + static_cast<size_t>(m) * h_u4) : nullptr;
  const uint4* w_u4 = DO_INPUT_LN ? reinterpret_cast<const uint4*>(input_ln_w) : nullptr;

  float v[16];
  float ss1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 512 + tid;
    if (idx < h_u4) {
      const uint4 raw = res_row[idx];
      const __half2* hp = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(hp[j]);
        v[it * 8 + j * 2 + 0] = f.x;
        v[it * 8 + j * 2 + 1] = f.y;
        ss1 += f.x * f.x + f.y * f.y;
      }
    }
  }

  if constexpr (DO_EMBED_NORM) {
    const float total_ss1 = block_sum_f32_512(ss1, s_warps);
    const float inv1 = rsqrtf(total_ss1 / static_cast<float>(H) + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        __half2 out_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float a = v[it * 8 + j * 2 + 0] * inv1;
          const float b = v[it * 8 + j * 2 + 1] * inv1;
          out_h2[j] = __floats2half2_rn(a, b);
          if constexpr (DO_INPUT_LN) {
            const float2 q = __half22float2(out_h2[j]);
            v[it * 8 + j * 2 + 0] = q.x;
            v[it * 8 + j * 2 + 1] = q.y;
            ss2 += q.x * q.x + q.y * q.y;
          }
        }
        res_row[idx] = *reinterpret_cast<const uint4*>(out_h2);
      }
    }
    if constexpr (DO_INPUT_LN) {
      const float total_ss2 = block_sum_f32_512(ss2, s_warps);
      const float inv2 = rsqrtf(total_ss2 / static_cast<float>(H) + eps);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 512 + tid;
        if (idx < h_u4) {
          const uint4 wu = __ldg(w_u4 + idx);
          const __half2* wp = reinterpret_cast<const __half2*>(&wu);
          __half2 out_h2[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(wp[j]);
            const float a = v[it * 8 + j * 2 + 0] * inv2 * (1.0f + wf.x);
            const float b = v[it * 8 + j * 2 + 1] * inv2 * (1.0f + wf.y);
            out_h2[j] = __floats2half2_rn(a, b);
          }
          out_row[idx] = *reinterpret_cast<const uint4*>(out_h2);
        }
      }
    }
  } else if constexpr (DO_INPUT_LN) {
    const float total_ss1 = block_sum_f32_512(ss1, s_warps);
    const float inv1 = rsqrtf(total_ss1 / static_cast<float>(H) + eps);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const uint4 wu = __ldg(w_u4 + idx);
        const __half2* wp = reinterpret_cast<const __half2*>(&wu);
        __half2 out_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wp[j]);
          const float a = v[it * 8 + j * 2 + 0] * inv1 * (1.0f + wf.x);
          const float b = v[it * 8 + j * 2 + 1] * inv1 * (1.0f + wf.y);
          out_h2[j] = __floats2half2_rn(a, b);
        }
        out_row[idx] = *reinterpret_cast<const uint4*>(out_h2);
      }
    }
  }
}

// ============================================================================
// 2. Standalone Gemma2 Sandwich Norm (TP=1 / PCIe fallback)
//    post_norm(1+w, post_eps) -> residual += normed -> next_norm(next_gemma?1+w:w, next_eps)
// ============================================================================
template <bool NEXT_GEMMA>
__global__ void __launch_bounds__(512, 2)
muse_sandwich_norm_f16_kernel(
    const __half* __restrict__ x_in,
    __half* __restrict__ residual,
    __half* __restrict__ hidden_out,
    const __half* __restrict__ post_w,
    const __half* __restrict__ next_w,
    int M, int H, float post_eps, float next_eps) {
  __shared__ float s_warps[16];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int h_u4 = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x_in) + static_cast<size_t>(m) * h_u4;
  uint4* res_row = reinterpret_cast<uint4*>(residual) + static_cast<size_t>(m) * h_u4;
  uint4* out_row = reinterpret_cast<uint4*>(hidden_out) + static_cast<size_t>(m) * h_u4;
  const uint4* pw_u4 = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_w);

  float v[16];
  float ss1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 512 + tid;
    if (idx < h_u4) {
      const uint4 xu = x_row[idx];
      const __half2* hp = reinterpret_cast<const __half2*>(&xu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(hp[j]);
        v[it * 8 + j * 2 + 0] = f.x;
        v[it * 8 + j * 2 + 1] = f.y;
        ss1 += f.x * f.x + f.y * f.y;
      }
    }
  }
  const float inv1 = rsqrtf(block_sum_f32_512(ss1, s_warps) / static_cast<float>(H) + post_eps);

  float ss2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 512 + tid;
    if (idx < h_u4) {
      const uint4 ru = res_row[idx];
      const uint4 pwu = __ldg(pw_u4 + idx);
      const __half2* rp = reinterpret_cast<const __half2*>(&ru);
      const __half2* wp = reinterpret_cast<const __half2*>(&pwu);
      __half2 res_h2[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 rf = __half22float2(rp[j]);
        const float2 wf = __half22float2(wp[j]);
        const float a = rf.x + v[it * 8 + j * 2 + 0] * inv1 * (1.0f + wf.x);
        const float b = rf.y + v[it * 8 + j * 2 + 1] * inv1 * (1.0f + wf.y);
        res_h2[j] = __floats2half2_rn(a, b);
        const float2 rq = __half22float2(res_h2[j]);
        v[it * 8 + j * 2 + 0] = rq.x;
        v[it * 8 + j * 2 + 1] = rq.y;
        ss2 += rq.x * rq.x + rq.y * rq.y;
      }
      res_row[idx] = *reinterpret_cast<const uint4*>(res_h2);
    }
  }
  const float inv2 = rsqrtf(block_sum_f32_512(ss2, s_warps) / static_cast<float>(H) + next_eps);

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 512 + tid;
    if (idx < h_u4) {
      const uint4 nwu = __ldg(nw_u4 + idx);
      const __half2* wp = reinterpret_cast<const __half2*>(&nwu);
      __half2 out_h2[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = __half22float2(wp[j]);
        const float sx = NEXT_GEMMA ? (1.0f + wf.x) : wf.x;
        const float sy = NEXT_GEMMA ? (1.0f + wf.y) : wf.y;
        out_h2[j] = __floats2half2_rn(
            v[it * 8 + j * 2 + 0] * inv2 * sx,
            v[it * 8 + j * 2 + 1] * inv2 * sy);
      }
      out_row[idx] = *reinterpret_cast<const uint4*>(out_h2);
    }
  }
}

// ============================================================================
// 3. Fused Strided [Q, Gate, K, V] -> Weightless QK-Norm + NeoX RoPE + KV Write
//    qkvg: [M, 2*q_dim + 2*kv_dim] FP16, head_dim = 128
//    cos_sin_cache: [max_pos, 128] FP32 (first 64 = cos, last 64 = sin)
// ============================================================================
template <bool USE_ROPE, bool KV_FP8>
__global__ void __launch_bounds__(128, 4)
muse_qk_norm_rope_kv_write_strided_kernel(
    const __half* __restrict__ qkvg,
    __half* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const int64_t* __restrict__ out_cache_loc,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ full_to_swa_map,
    int M, int num_q_heads, int num_kv_heads, float eps) {
  const int warp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int heads_per_tok = num_q_heads + num_kv_heads;
  if (warp_id >= M * heads_per_tok) return;

  const int t = warp_id / heads_per_tok;
  const int h = warp_id - t * heads_per_tok;
  const int q_dim = num_q_heads * 128;
  const int kv_dim = num_kv_heads * 128;
  const int qkvg_stride = 2 * q_dim + 2 * kv_dim;
  const __half* row = qkvg + static_cast<size_t>(t) * qkvg_stride;

  const int d0 = lane;
  const int d1 = lane + 32;
  const int d2 = lane + 64;
  const int d3 = lane + 96;

  const bool is_q = (h < num_q_heads);
  const int kvh = h - num_q_heads;
  const __half* src = is_q ? (row + h * 128) : (row + 2 * q_dim + kvh * 128);

  float x0 = __half2float(src[d0]);
  float x1 = __half2float(src[d1]);
  float x2 = __half2float(src[d2]);
  float x3 = __half2float(src[d3]);

  const float sq = warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
  x0 *= inv;
  x1 *= inv;
  x2 *= inv;
  x3 *= inv;

  if constexpr (USE_ROPE) {
    const int64_t pos = positions[t];
    const float* cs = cos_sin_cache + static_cast<size_t>(pos) * 128;
    const float c0 = __ldg(cs + d0);
    const float s0 = __ldg(cs + 64 + d0);
    const float c1 = __ldg(cs + d1);
    const float s1 = __ldg(cs + 64 + d1);
    const float r0 = x0 * c0 - x2 * s0;
    const float r2 = x2 * c0 + x0 * s0;
    const float r1 = x1 * c1 - x3 * s1;
    const float r3 = x3 * c1 + x1 * s1;
    x0 = r0; x1 = r1; x2 = r2; x3 = r3;
  }

  if (is_q) {
    __half* dst = q_out + (static_cast<size_t>(t) * num_q_heads + h) * 128;
    dst[d0] = __float2half_rn(x0);
    dst[d1] = __float2half_rn(x1);
    dst[d2] = __float2half_rn(x2);
    dst[d3] = __float2half_rn(x3);
  } else {
    int64_t slot = out_cache_loc[t];
    if (slot < 0) return;
    if (full_to_swa_map != nullptr) {
      slot = static_cast<int64_t>(full_to_swa_map[slot]);
      if (slot < 0) return;
    }
    const __half* v_src = row + 2 * q_dim + kv_dim + kvh * 128;
    const __half kh0 = __float2half_rn(x0);
    const __half kh1 = __float2half_rn(x1);
    const __half kh2 = __float2half_rn(x2);
    const __half kh3 = __float2half_rn(x3);
    const __half vh0 = v_src[d0];
    const __half vh1 = v_src[d1];
    const __half vh2 = v_src[d2];
    const __half vh3 = v_src[d3];
    const size_t base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * 128;
    if constexpr (KV_FP8) {
      uint8_t* kd = reinterpret_cast<uint8_t*>(k_cache) + base;
      uint8_t* vd = reinterpret_cast<uint8_t*>(v_cache) + base;
      kd[d0] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&kh0));
      kd[d1] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&kh1));
      kd[d2] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&kh2));
      kd[d3] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&kh3));
      vd[d0] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&vh0));
      vd[d1] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&vh1));
      vd[d2] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&vh2));
      vd[d3] = fp16_to_fp8_e5m2(*reinterpret_cast<const uint16_t*>(&vh3));
    } else {
      __half* kd = reinterpret_cast<__half*>(k_cache) + base;
      __half* vd = reinterpret_cast<__half*>(v_cache) + base;
      kd[d0] = kh0; kd[d1] = kh1; kd[d2] = kh2; kd[d3] = kh3;
      vd[d0] = vh0; vd[d1] = vh1; vd[d2] = vh2; vd[d3] = vh3;
    }
  }
}

// ============================================================================
// 4. Fused GQA-8 (8 Q heads / 1 KV head, D=128) Split-K Paged Decode Attention
//    with inline sigmoid(gate) epilogue reading gate from strided qkvg!
// ============================================================================
template <bool KV_FP8, bool MULTI_SPLIT, bool VERIFY_MODE = false>
__global__ void __launch_bounds__(256, 4)
muse_paged_decode_gated_kernel(
    const __half* __restrict__ q,          // [B*q_len, 8, 128]
    const __half* __restrict__ qkvg,       // [B*q_len, qkvg_stride], gate at col 1024..2048
    __half* __restrict__ out,              // [B*q_len, 8, 128] (used when !MULTI_SPLIT)
    float* __restrict__ split_o,           // [B*q_len, num_splits, 8, 128] (MULTI_SPLIT)
    float* __restrict__ split_m,           // [B*q_len, num_splits, 8]
    float* __restrict__ split_l,           // [B*q_len, num_splits, 8]
    const void* __restrict__ k_cache,      // [num_slots, 1, 128]
    const void* __restrict__ v_cache,      // [num_slots, 1, 128]
    const int32_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ seq_lens,
    const int64_t* __restrict__ full_to_swa_map,
    int req_stride, int qkvg_stride, int num_splits, int sliding_window,
    float softmax_scale,
    const int64_t* __restrict__ out_cache_loc = nullptr,
    int q_len = 1) {
  constexpr int kTileT = 16;
  constexpr float kLog2e = 1.44269504088896340736f;

  // 2-stage double-buffered SMEM (16,384 B total -> 4-5 CTAs/SM with 100% carveout!)
  // Overlaps next-tile HBM2 KV loads with current-tile 4-token mini-batch softmax compute!
  __shared__ __align__(16) __half sK[2][kTileT][128];
  __shared__ __align__(16) __half sV[2][kTileT][128];
  __shared__ uint32_t sValidMask[2];

  const int b = static_cast<int>(blockIdx.x);
  const int s = MULTI_SPLIT ? static_cast<int>(blockIdx.y) : 0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // Q head 0..7
  const int lane = tid & 31;  // d = lane*4 .. lane*4+3

  const int seq_id = VERIFY_MODE ? (b / q_len) : b;
  const int qi = VERIFY_MODE ? (b - seq_id * q_len) : 0;
  const int prefix_len = seq_lens[seq_id];
  const int seq_len = VERIFY_MODE ? (prefix_len + qi + 1) : prefix_len;
  const int64_t req_idx = req_pool_indices[seq_id];
  const int kv_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
  const int kv_len = seq_len - kv_start;

  int t_begin = kv_start;
  int t_end = seq_len;
  if constexpr (MULTI_SPLIT) {
    int per_split = (kv_len + num_splits - 1) / num_splits;
    if (per_split > 16) per_split = ((per_split + 15) >> 4) << 4;
    t_begin = kv_start + s * per_split;
    t_end = min(seq_len, t_begin + per_split);
    if (t_begin >= t_end) {
      if (lane == 0) {
        const size_t ml_idx = (static_cast<size_t>(b) * num_splits + s) * 8 + warp;
        split_m[ml_idx] = -1e30f;
        split_l[ml_idx] = 0.0f;
      }
      return;
    }
  } else {
    if (kv_len <= 0) {
      *reinterpret_cast<uint2*>(out + (static_cast<size_t>(b) * 8 + warp) * 128 + lane * 4) = make_uint2(0u, 0u);
      return;
    }
  }

  const uint2 q_u2 = *reinterpret_cast<const uint2*>(
      q + (static_cast<size_t>(b) * 8 + warp) * 128 + lane * 4);
  const __half2* qh2 = reinterpret_cast<const __half2*>(&q_u2);
  const float2 qf0 = __half22float2(qh2[0]);
  const float2 qf1 = __half22float2(qh2[1]);
  const float q0 = qf0.x * softmax_scale;
  const float q1 = qf0.y * softmax_scale;
  const float q2 = qf1.x * softmax_scale;
  const float q3 = qf1.y * softmax_scale;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_i = -1e30f;
  float l_i = 0.0f;

  const int32_t* req_row = req_to_token + static_cast<size_t>(req_idx) * req_stride;
  const int64_t* ver_slots = VERIFY_MODE ? (out_cache_loc + static_cast<size_t>(seq_id) * q_len) : nullptr;
  const int load_t = tid >> 4;  // 0..15
  const int load_c = tid & 15;  // 0..15 (8 halfs = 1 uint4)
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  auto load_slot = [&](int pos) -> int32_t {
    int32_t sl;
    if constexpr (VERIFY_MODE) {
      sl = (pos < prefix_len) ? __ldg(req_row + pos)
                              : static_cast<int32_t>(__ldg(ver_slots + (pos - prefix_len)));
    } else {
      sl = __ldg(req_row + pos);
    }
    if (full_to_swa_map != nullptr && sl >= 0) {
      sl = static_cast<int32_t>(__ldg(full_to_swa_map + sl));
    }
    return sl;
  };

  auto fetch_tile = [&](int t0, int tn, uint4& k_reg, uint4& v_reg, uint32_t& mask_reg) {
    int32_t sl = (load_t < tn) ? load_slot(t0 + load_t) : -1;
    mask_reg = 0u;
    if (warp == 0) {
      int32_t sl_m = (lane < tn) ? load_slot(t0 + lane) : -1;
      mask_reg = __ballot_sync(0xffffffffu, sl_m >= 0);
    }
    k_reg = z4;
    v_reg = z4;
    if (sl >= 0) {
      const size_t base = static_cast<size_t>(sl) * 128 + static_cast<size_t>(load_c) * 8;
      if constexpr (KV_FP8) {
        k_reg = unpack_fp8x8_to_fp16_u4(__ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + base)));
        v_reg = unpack_fp8x8_to_fp16_u4(__ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + base)));
      } else {
        k_reg = __ldcs(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(k_cache) + base));
        v_reg = __ldcs(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(v_cache) + base));
      }
    }
  };

  auto store_tile = [&](int stg, uint4 k_reg, uint4 v_reg, uint32_t mask_reg) {
    *reinterpret_cast<uint4*>(&sK[stg][load_t][load_c * 8]) = k_reg;
    *reinterpret_cast<uint4*>(&sV[stg][load_t][load_c * 8]) = v_reg;
    if (tid == 0) sValidMask[stg] = mask_reg;
  };

  // Prologue: load first tile into stage 0
  uint4 rk, rv;
  uint32_t rmask;
  fetch_tile(t_begin, min(kTileT, t_end - t_begin), rk, rv, rmask);
  store_tile(0, rk, rv, rmask);
  __syncthreads();

  int cur = 0;
  for (int t0 = t_begin; t0 < t_end; t0 += kTileT) {
    const int tile_n = min(kTileT, t_end - t0);
    const int nt0 = t0 + kTileT;
    const bool has_next = (nt0 < t_end);
    uint4 nk = z4, nv = z4;
    uint32_t nmask = 0u;
    // Issue next tile's global loads BEFORE computing current tile -> overlaps HBM2 with ALU!
    if (has_next) {
      fetch_tile(nt0, min(kTileT, t_end - nt0), nk, nv, nmask);
    }

    const uint32_t valid_mask = sValidMask[cur];
    auto dot_k = [&](int k) -> float {
      const uint2 ku = *reinterpret_cast<const uint2*>(&sK[cur][k][lane * 4]);
      const __half2* kh = reinterpret_cast<const __half2*>(&ku);
      const float2 kf0 = __half22float2(kh[0]);
      const float2 kf1 = __half22float2(kh[1]);
      return warp_sum_f32(q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y);
    };
    auto acc_v = [&](int k, float p) {
      const uint2 vu = *reinterpret_cast<const uint2*>(&sV[cur][k][lane * 4]);
      const __half2* vh = reinterpret_cast<const __half2*>(&vu);
      const float2 vf0 = __half22float2(vh[0]);
      const float2 vf1 = __half22float2(vh[1]);
      o0 += p * vf0.x;
      o1 += p * vf0.y;
      o2 += p * vf1.x;
      o3 += p * vf1.y;
    };

    if (tile_n == kTileT && (valid_mask & 0xffffu) == 0xffffu) {
#pragma unroll
      for (int k = 0; k < kTileT; k += 4) {
        const float s0 = dot_k(k + 0);
        const float s1 = dot_k(k + 1);
        const float s2 = dot_k(k + 2);
        const float s3 = dot_k(k + 3);
        const float m4 = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m_i, m4);
        const float alpha = exp2f((m_i - m_new) * kLog2e);
        const float p0 = exp2f((s0 - m_new) * kLog2e);
        const float p1 = exp2f((s1 - m_new) * kLog2e);
        const float p2 = exp2f((s2 - m_new) * kLog2e);
        const float p3 = exp2f((s3 - m_new) * kLog2e);
        l_i = l_i * alpha + (p0 + p1 + p2 + p3);
        m_i = m_new;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        acc_v(k + 0, p0);
        acc_v(k + 1, p1);
        acc_v(k + 2, p2);
        acc_v(k + 3, p3);
      }
    } else {
      for (int k = 0; k < tile_n; ++k) {
        if (!((valid_mask >> k) & 1u)) continue;
        const float score = dot_k(k);
        const float m_new = fmaxf(m_i, score);
        const float alpha = exp2f((m_i - m_new) * kLog2e);
        const float p = exp2f((score - m_new) * kLog2e);
        l_i = l_i * alpha + p;
        m_i = m_new;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        acc_v(k, p);
      }
    }

    if (has_next) {
      cur ^= 1;
      store_tile(cur, nk, nv, nmask);
      __syncthreads();
    }
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

  if constexpr (MULTI_SPLIT) {
    const size_t o_base = ((static_cast<size_t>(b) * num_splits + s) * 8 + warp) * 128 + lane * 4;
    *reinterpret_cast<float4*>(split_o + o_base) = make_float4(o0, o1, o2, o3);
    if (lane == 0) {
      const size_t ml_idx = (static_cast<size_t>(b) * num_splits + s) * 8 + warp;
      split_m[ml_idx] = m_i;
      split_l[ml_idx] = l_i;
    }
  } else {
    const uint2 gu = *reinterpret_cast<const uint2*>(
        qkvg + static_cast<size_t>(b) * qkvg_stride + 1024 + warp * 128 + lane * 4);
    const __half2* gh = reinterpret_cast<const __half2*>(&gu);
    const float2 gf0 = __half22float2(gh[0]);
    const float2 gf1 = __half22float2(gh[1]);
    __half2 out_h2[2];
    out_h2[0] = __floats2half2_rn(o0 * fast_sigmoid(gf0.x), o1 * fast_sigmoid(gf0.y));
    out_h2[1] = __floats2half2_rn(o2 * fast_sigmoid(gf1.x), o3 * fast_sigmoid(gf1.y));
    *reinterpret_cast<uint2*>(out + (static_cast<size_t>(b) * 8 + warp) * 128 + lane * 4) =
        *reinterpret_cast<const uint2*>(out_h2);
  }
}


// ============================================================================
// Volta SM70 HMMA.884 Tensor-Core Shared-KV Flash-Verify Gated Attention (0 spills)
//
// Packs all 8 Q heads x up to 8 verify queries = 64 rows per CTA (2 CTAs per
// (seq_id, split) for q_len <= 16: CTA 0 = qi 0..7, CTA 1 = qi 8..15).
//   - 8 warps (256 threads), each warp handles 8 packed Q rows (= 1 verify query
//     x all 8 Q heads!). Every warp holds its ENTIRE O[8, 128] in 32 FP32 regs!
//   - Q @ K^T [8, 128] @ [32, 128]^T -> [8, 32] via MUSE_MMA_8N8K4 (Volta TC)
//   - Register-only online softmax over 32 cols via 3 butterfly shuffles (^2,^4,^8)
//   - P @ V   [8, 32]  @ [32, 128]   -> [8, 128] via MUSE_MMA_8N8K4_RR (Volta TC)
//   - KV tiles loaded ONCE per CTA into SMEM (L2-shared via __ldg across the 2 CTAs)
//   - SMEM = 39.4 KB -> 2 CTAs/SM, launch_bounds(256, 2) -> 0 bytes stack, 0 spills!
// ============================================================================
template <bool KV_FP8, bool MULTI_SPLIT>
__global__ void __launch_bounds__(256, 2)
muse_paged_verify_shared_kv_kernel(
    const __half* __restrict__ q,          // [B*q_len, 8, 128]
    const __half* __restrict__ qkvg,       // [B*q_len, qkvg_stride], gate at col 1024..2048
    __half* __restrict__ out,              // [B*q_len, 8, 128] (when !MULTI_SPLIT)
    float* __restrict__ split_o,           // [B*q_len, num_splits, 8, 128]
    float* __restrict__ split_m,           // [B*q_len, num_splits, 8]
    float* __restrict__ split_l,           // [B*q_len, num_splits, 8]
    const void* __restrict__ k_cache,      // [num_slots, 1, 128]
    const void* __restrict__ v_cache,      // [num_slots, 1, 128]
    const int32_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens,
    const int64_t* __restrict__ full_to_swa_map,
    int req_stride, int qkvg_stride, int num_splits, int sliding_window,
    float softmax_scale,
    const int64_t* __restrict__ out_cache_loc,
    int q_len) {
  constexpr int kTileN = 32;
  constexpr float kLog2e = 1.44269504088896340736f;

  __shared__ __align__(16) __half sQ[64][136];
  __shared__ __align__(16) __half sK[kTileN][136];
  __shared__ __align__(16) __half sV[kTileN][136];
  __shared__ __align__(16) __half sP[64][36];
  __shared__ uint32_t sValidMask;

  const int num_q_blocks = (q_len + 7) >> 3;  // 1 if q_len<=8, 2 if 9..16
  const int seq_id = static_cast<int>(blockIdx.x) / num_q_blocks;
  const int qb = static_cast<int>(blockIdx.x) - seq_id * num_q_blocks;
  const int s = MULTI_SPLIT ? static_cast<int>(blockIdx.y) : 0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7 -> qi = qb*8 + warp (all 8 Q heads of this query!)
  const int lane = tid & 31;

  const int qi = qb * 8 + warp;
  const bool valid_q = (qi < q_len);
  const int row = seq_id * q_len + qi;

  const int prefix_len = prefix_lens[seq_id];
  const int qi_first = qb * 8;
  const int qi_last = min(q_len - 1, qi_first + 7);
  const int seq_len_max = prefix_len + qi_last + 1;
  const int kv_start_min =
      (sliding_window > 0 && prefix_len + qi_first + 1 > sliding_window)
          ? (prefix_len + qi_first + 1 - sliding_window)
          : 0;
  const int kv_len_total = seq_len_max - kv_start_min;

  int t_begin = kv_start_min;
  int t_end = seq_len_max;
  if constexpr (MULTI_SPLIT) {
    int per_split = (kv_len_total + num_splits - 1) / num_splits;
    if (per_split > kTileN) per_split = ((per_split + kTileN - 1) / kTileN) * kTileN;
    t_begin = kv_start_min + s * per_split;
    t_end = min(seq_len_max, t_begin + per_split);
    if (t_begin >= t_end) {
      if (valid_q && lane < 8) {
        const size_t ml_idx = (static_cast<size_t>(row) * num_splits + s) * 8 + lane;
        split_m[ml_idx] = -1e30f;
        split_l[ml_idx] = 0.0f;
      }
      return;
    }
  } else {
    if (kv_len_total <= 0) {
      if (valid_q) {
        for (int h = 0; h < 8; ++h) {
          *reinterpret_cast<uint2*>(out + (static_cast<size_t>(row) * 8 + h) * 128 + lane * 4) = make_uint2(0u, 0u);
        }
      }
      return;
    }
  }

  // Load 64 rows x 128 cols of Q into sQ[64][136] (256 threads x 4 uint4 = 64*128 halfs).
  // Row r in 0..63 corresponds to local query (r >> 3) and Q head (r & 7).
  {
    const int q_base_row = (seq_id * q_len + qi_first) * 8;
    const int q_valid_rows = (qi_last - qi_first + 1) * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;  // 0..1023
      const int rr = idx >> 4;        // 0..63
      const int cc = idx & 15;        // 0..15 (x8 halfs)
      *reinterpret_cast<uint4*>(&sQ[rr][cc * 8]) =
          (rr < q_valid_rows)
              ? __ldg(reinterpret_cast<const uint4*>(q + static_cast<size_t>(q_base_row + rr) * 128 + cc * 8))
              : z4;
    }
  }

  const int q_lo =
      (sliding_window > 0 && prefix_len + qi + 1 > sliding_window) ? (prefix_len + qi + 1 - sliding_window) : 0;
  const int q_hi = prefix_len + qi;

  const int64_t req_idx = req_pool_indices[seq_id];
  const int32_t* req_row = req_to_token + static_cast<size_t>(req_idx) * req_stride;
  const int64_t* ver_slots = out_cache_loc + static_cast<size_t>(seq_id) * q_len;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // Thread mapping for KV loading: 256 threads -> 2 tiles of 16 rows x 16 cols (x8 halfs) = 32x128!
  const int kv_r0 = tid >> 4;      // 0..15
  const int kv_c = tid & 15;       // 0..15 (x8 halfs)

  auto load_slot = [&](int pos) -> int32_t {
    int32_t sl = (pos < prefix_len)
        ? __ldg(req_row + pos)
        : static_cast<int32_t>(__ldg(ver_slots + (pos - prefix_len)));
    if (full_to_swa_map != nullptr && sl >= 0) {
      sl = static_cast<int32_t>(__ldg(full_to_swa_map + sl));
    }
    return sl;
  };

  auto load_kv_tile = [&](int t0, int tn) {
    const int32_t sl0 = (kv_r0 < tn) ? load_slot(t0 + kv_r0) : -1;
    const int32_t sl1 = (kv_r0 + 16 < tn) ? load_slot(t0 + kv_r0 + 16) : -1;
    if (warp == 0) {
      const int32_t sl_m = (lane < tn) ? load_slot(t0 + lane) : -1;
      const uint32_t bm = __ballot_sync(0xffffffffu, sl_m >= 0);
      if (lane == 0) sValidMask = bm;
    }
    uint4 k0 = z4, v0 = z4, k1 = z4, v1 = z4;
    if (sl0 >= 0) {
      const size_t base = static_cast<size_t>(sl0) * 128 + static_cast<size_t>(kv_c) * 8;
      if constexpr (KV_FP8) {
        k0 = unpack_fp8x8_to_fp16_u4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + base)));
        v0 = unpack_fp8x8_to_fp16_u4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + base)));
      } else {
        k0 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(k_cache) + base));
        v0 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(v_cache) + base));
      }
    }
    if (sl1 >= 0) {
      const size_t base = static_cast<size_t>(sl1) * 128 + static_cast<size_t>(kv_c) * 8;
      if constexpr (KV_FP8) {
        k1 = unpack_fp8x8_to_fp16_u4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + base)));
        v1 = unpack_fp8x8_to_fp16_u4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + base)));
      } else {
        k1 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(k_cache) + base));
        v1 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(v_cache) + base));
      }
    }
    *reinterpret_cast<uint4*>(&sK[kv_r0][kv_c * 8]) = k0;
    *reinterpret_cast<uint4*>(&sV[kv_r0][kv_c * 8]) = v0;
    *reinterpret_cast<uint4*>(&sK[kv_r0 + 16][kv_c * 8]) = k1;
    *reinterpret_cast<uint4*>(&sV[kv_r0 + 16][kv_c * 8]) = v1;
  };

  // HMMA lane geometry for each warp's [8, 32] tile
  const int in_q = (lane & 3) | ((lane & 16) >> 2);  // 0..7
  const int b_grp = (lane >> 2) & 3;                 // 0..3
  const int k_row_n = b_grp * 8 + in_q;              // 0..31 (row in sK for row.col)
  const int v_k_off = lane & 3;                      // 0..3  (k-offset in sV for row.row)
  const int v_n_off = b_grp * 8 + ((lane & 16) >> 2);// 0,4,8,12,16,20,24,28 (col in 32-col strip)

  // Output element mapping of MUSE_MMA_8N8K4:
  //   c[0], c[1] -> (r_e, c32 + 0..1)
  //   c[4], c[5] -> (r_e, c32 + 4..5)
  //   c[2], c[3] -> (r_o, c32 + 0..1)
  //   c[6], c[7] -> (r_o, c32 + 4..5)
  const int r_e = ((lane & 16) >> 2) | (lane & 1);   // 0, 1, 4, 5 (Q head within warp)
  const int r_o = r_e + 2;                           // 2, 3, 6, 7 (Q head within warp)
  const int c32 = b_grp * 8 + (lane & 2);            // 0,2, 8,10, 16,18, 24,26
  const int w_row_base = warp * 8;

  // O[8, 128] held in 32 FP32 registers (4 strips of 32 cols)!
  float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
  float m_e = -1e30f, l_e = 0.0f;
  float m_o = -1e30f, l_o = 0.0f;

  // 8-lane reduction across lanes sharing r_e & r_o (vary bits 1, 2, 3 -> XOR 2, 4, 8)
  auto row8_max = [](float x) -> float {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
    return x;
  };
  auto row8_sum = [](float x) -> float {
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    return x;
  };

#pragma unroll 1
  for (int t0 = t_begin; t0 < t_end; t0 += kTileN) {
    const int tile_n = min(kTileN, t_end - t0);
    load_kv_tile(t0, tile_n);
    __syncthreads();

    if (valid_q) {
      // 1) S[8, 32] = Q_warp[8, 128] @ K_tile[32, 128]^T using Volta HMMA.884
      float sc[8] = {};
#pragma unroll
      for (int kk = 0; kk < 128; kk += 8) {
        const uint4 av = *reinterpret_cast<const uint4*>(&sQ[w_row_base + in_q][kk]);
        const uint4 bv = *reinterpret_cast<const uint4*>(&sK[k_row_n][kk]);
        MUSE_MMA_8N8K4(sc, av.x, av.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(sc, av.z, av.w, bv.z, bv.w);
      }

      // 2) Mask + scale + register-only online softmax over 32 columns!
      const uint32_t vmask = sValidMask;
      auto mask_score = [&](float val, int col) -> float {
        const int pos = t0 + col;
        const bool ok = (col < tile_n) && ((vmask >> col) & 1u) && (pos >= q_lo) && (pos <= q_hi);
        return ok ? (val * softmax_scale) : -1e30f;
      };
      const float se0 = mask_score(sc[0], c32 + 0);
      const float se1 = mask_score(sc[1], c32 + 1);
      const float se4 = mask_score(sc[4], c32 + 4);
      const float se5 = mask_score(sc[5], c32 + 5);
      const float so2 = mask_score(sc[2], c32 + 0);
      const float so3 = mask_score(sc[3], c32 + 1);
      const float so6 = mask_score(sc[6], c32 + 4);
      const float so7 = mask_score(sc[7], c32 + 5);

      const float mt_e = row8_max(fmaxf(fmaxf(se0, se1), fmaxf(se4, se5)));
      const float mt_o = row8_max(fmaxf(fmaxf(so2, so3), fmaxf(so6, so7)));

      const float mn_e = fmaxf(m_e, mt_e);
      const float mn_o = fmaxf(m_o, mt_o);
      const float alpha_e = (m_e <= -1e29f) ? 0.0f : exp2f((m_e - mn_e) * kLog2e);
      const float alpha_o = (m_o <= -1e29f) ? 0.0f : exp2f((m_o - mn_o) * kLog2e);

      const bool any_e = (mt_e > -1e29f);
      const bool any_o = (mt_o > -1e29f);
      const float pe0 = (any_e && se0 > -1e29f) ? exp2f((se0 - mn_e) * kLog2e) : 0.0f;
      const float pe1 = (any_e && se1 > -1e29f) ? exp2f((se1 - mn_e) * kLog2e) : 0.0f;
      const float pe4 = (any_e && se4 > -1e29f) ? exp2f((se4 - mn_e) * kLog2e) : 0.0f;
      const float pe5 = (any_e && se5 > -1e29f) ? exp2f((se5 - mn_e) * kLog2e) : 0.0f;
      const float po2 = (any_o && so2 > -1e29f) ? exp2f((so2 - mn_o) * kLog2e) : 0.0f;
      const float po3 = (any_o && so3 > -1e29f) ? exp2f((so3 - mn_o) * kLog2e) : 0.0f;
      const float po6 = (any_o && so6 > -1e29f) ? exp2f((so6 - mn_o) * kLog2e) : 0.0f;
      const float po7 = (any_o && so7 > -1e29f) ? exp2f((so7 - mn_o) * kLog2e) : 0.0f;

      if (any_e) {
        l_e = l_e * alpha_e + row8_sum(pe0 + pe1 + pe4 + pe5);
        m_e = mn_e;
        if (alpha_e != 1.0f) {
          o0[0] *= alpha_e; o0[1] *= alpha_e; o0[4] *= alpha_e; o0[5] *= alpha_e;
          o1[0] *= alpha_e; o1[1] *= alpha_e; o1[4] *= alpha_e; o1[5] *= alpha_e;
          o2[0] *= alpha_e; o2[1] *= alpha_e; o2[4] *= alpha_e; o2[5] *= alpha_e;
          o3[0] *= alpha_e; o3[1] *= alpha_e; o3[4] *= alpha_e; o3[5] *= alpha_e;
        }
      }
      if (any_o) {
        l_o = l_o * alpha_o + row8_sum(po2 + po3 + po6 + po7);
        m_o = mn_o;
        if (alpha_o != 1.0f) {
          o0[2] *= alpha_o; o0[3] *= alpha_o; o0[6] *= alpha_o; o0[7] *= alpha_o;
          o1[2] *= alpha_o; o1[3] *= alpha_o; o1[6] *= alpha_o; o1[7] *= alpha_o;
          o2[2] *= alpha_o; o2[3] *= alpha_o; o2[6] *= alpha_o; o2[7] *= alpha_o;
          o3[2] *= alpha_o; o3[3] *= alpha_o; o3[6] *= alpha_o; o3[7] *= alpha_o;
        }
      }

      // Write P[8, 32] into this warp's private slice of sP[w_row_base..+7][0..31] (warp-local sync!)
      *reinterpret_cast<__half2*>(&sP[w_row_base + r_e][c32 + 0]) = __floats2half2_rn(pe0, pe1);
      *reinterpret_cast<__half2*>(&sP[w_row_base + r_e][c32 + 4]) = __floats2half2_rn(pe4, pe5);
      *reinterpret_cast<__half2*>(&sP[w_row_base + r_o][c32 + 0]) = __floats2half2_rn(po2, po3);
      *reinterpret_cast<__half2*>(&sP[w_row_base + r_o][c32 + 4]) = __floats2half2_rn(po6, po7);
      __syncwarp();

      // 3) O[8, 128] += P_warp[8, 32] @ V_tile[32, 128] via Volta HMMA.884 (.row.row)!
#pragma unroll
      for (int kk = 0; kk < kTileN; kk += 4) {
        const uint2 pv = *reinterpret_cast<const uint2*>(&sP[w_row_base + in_q][kk]);
        const uint2 v0 = *reinterpret_cast<const uint2*>(&sV[kk + v_k_off][0 + v_n_off]);
        const uint2 v1 = *reinterpret_cast<const uint2*>(&sV[kk + v_k_off][32 + v_n_off]);
        const uint2 v2 = *reinterpret_cast<const uint2*>(&sV[kk + v_k_off][64 + v_n_off]);
        const uint2 v3 = *reinterpret_cast<const uint2*>(&sV[kk + v_k_off][96 + v_n_off]);
        MUSE_MMA_8N8K4_RR(o0, pv.x, pv.y, v0.x, v0.y);
        MUSE_MMA_8N8K4_RR(o1, pv.x, pv.y, v1.x, v1.y);
        MUSE_MMA_8N8K4_RR(o2, pv.x, pv.y, v2.x, v2.y);
        MUSE_MMA_8N8K4_RR(o3, pv.x, pv.y, v3.x, v3.y);
      }
    }
    __syncthreads();
  }

  if (!valid_q) return;

  // Store O[8, 128] -> split_o or gated out!
  const float inv_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;

  auto emit_strip = [&](int d_off, const float ox[8]) {
    if constexpr (MULTI_SPLIT) {
      const size_t base_e = ((static_cast<size_t>(row) * num_splits + s) * 8 + r_e) * 128 + d_off + c32;
      const size_t base_o = ((static_cast<size_t>(row) * num_splits + s) * 8 + r_o) * 128 + d_off + c32;
      *reinterpret_cast<float2*>(split_o + base_e + 0) = make_float2(ox[0] * inv_e, ox[1] * inv_e);
      *reinterpret_cast<float2*>(split_o + base_e + 4) = make_float2(ox[4] * inv_e, ox[5] * inv_e);
      *reinterpret_cast<float2*>(split_o + base_o + 0) = make_float2(ox[2] * inv_o, ox[3] * inv_o);
      *reinterpret_cast<float2*>(split_o + base_o + 4) = make_float2(ox[6] * inv_o, ox[7] * inv_o);
    } else {
      auto gate_store = [&](int h, int col, float v0, float v1) {
        const __half2 g = *reinterpret_cast<const __half2*>(
            qkvg + static_cast<size_t>(row) * qkvg_stride + 1024 + h * 128 + col);
        const float2 gf = __half22float2(g);
        *reinterpret_cast<__half2*>(out + (static_cast<size_t>(row) * 8 + h) * 128 + col) =
            __floats2half2_rn(v0 * fast_sigmoid(gf.x), v1 * fast_sigmoid(gf.y));
      };
      gate_store(r_e, d_off + c32 + 0, ox[0] * inv_e, ox[1] * inv_e);
      gate_store(r_e, d_off + c32 + 4, ox[4] * inv_e, ox[5] * inv_e);
      gate_store(r_o, d_off + c32 + 0, ox[2] * inv_o, ox[3] * inv_o);
      gate_store(r_o, d_off + c32 + 4, ox[6] * inv_o, ox[7] * inv_o);
    }
  };

  emit_strip(0, o0);
  emit_strip(32, o1);
  emit_strip(64, o2);
  emit_strip(96, o3);

  if constexpr (MULTI_SPLIT) {
    if (c32 == 0) {
      const size_t ml_e = (static_cast<size_t>(row) * num_splits + s) * 8 + r_e;
      const size_t ml_o = (static_cast<size_t>(row) * num_splits + s) * 8 + r_o;
      split_m[ml_e] = (l_e > 0.0f) ? m_e : -1e30f;
      split_l[ml_e] = l_e;
      split_m[ml_o] = (l_o > 0.0f) ? m_o : -1e30f;
      split_l[ml_o] = l_o;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
muse_paged_decode_gated_reduce_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const __half* __restrict__ qkvg,
    __half* __restrict__ out,
    int num_splits, int qkvg_stride) {
  constexpr float kLog2e = 1.44269504088896340736f;
  const int b = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  float m_max = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = split_m[(static_cast<size_t>(b) * num_splits + s) * 8 + warp];
    m_max = fmaxf(m_max, ms);
  }
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const size_t ml_idx = (static_cast<size_t>(b) * num_splits + s) * 8 + warp;
    const float ls = split_l[ml_idx];
    if (ls <= 0.0f) continue;
    const float ms = split_m[ml_idx];
    const float w = ls * exp2f((ms - m_max) * kLog2e);
    l_sum += w;
    const float4 os = *reinterpret_cast<const float4*>(
        split_o + (ml_idx * 128) + lane * 4);
    o0 += w * os.x;
    o1 += w * os.y;
    o2 += w * os.z;
    o3 += w * os.w;
  }
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const uint2 gu = *reinterpret_cast<const uint2*>(
      qkvg + static_cast<size_t>(b) * qkvg_stride + 1024 + warp * 128 + lane * 4);
  const __half2* gh = reinterpret_cast<const __half2*>(&gu);
  const float2 gf0 = __half22float2(gh[0]);
  const float2 gf1 = __half22float2(gh[1]);
  __half2 out_h2[2];
  out_h2[0] = __floats2half2_rn(o0 * inv_l * fast_sigmoid(gf0.x), o1 * inv_l * fast_sigmoid(gf0.y));
  out_h2[1] = __floats2half2_rn(o2 * inv_l * fast_sigmoid(gf1.x), o3 * inv_l * fast_sigmoid(gf1.y));
  *reinterpret_cast<uint2*>(out + (static_cast<size_t>(b) * 8 + warp) * 128 + lane * 4) =
      *reinterpret_cast<const uint2*>(out_h2);
}

// ============================================================================
// 5. Prefill Helpers: Strided Sigmoid*Mul & 32-Row Interleaved SiLU*Mul
// ============================================================================
__global__ void __launch_bounds__(256, 4)
muse_sigmoid_mul_strided_f16_kernel(
    __half* __restrict__ attn_out,      // [M, q_dim] in-place
    const __half* __restrict__ qkvg,    // [M, qkvg_stride], gate at [q_dim : 2*q_dim]
    int M, int q_dim, int qkvg_stride) {
  const int q_u4 = q_dim >> 3;
  const int s_u4 = qkvg_stride >> 3;
  const size_t total = static_cast<size_t>(M) * q_u4;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / q_u4);
  const int c = static_cast<int>(idx - static_cast<size_t>(m) * q_u4);
  uint4* dst = reinterpret_cast<uint4*>(attn_out) + idx;
  const uint4 av = *dst;
  const uint4 gv = reinterpret_cast<const uint4*>(qkvg)[static_cast<size_t>(m) * s_u4 + q_u4 + c];
  const __half2* ah = reinterpret_cast<const __half2*>(&av);
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  __half2 out[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 af = __half22float2(ah[j]);
    const float2 gf = __half22float2(gh[j]);
    out[j] = __floats2half2_rn(af.x * fast_sigmoid(gf.x), af.y * fast_sigmoid(gf.y));
  }
  *dst = *reinterpret_cast<const uint4*>(out);
}

// Input gate_up is [M, 2*inter] laid out in 32-col interleaved blocks: [g32, u32, g32, u32, ...]
__global__ void __launch_bounds__(256, 4)
muse_silu_mul_interleaved32_f16_kernel(
    const __half* __restrict__ gate_up, // [M, 2*inter]
    __half* __restrict__ out,           // [M, inter]
    int M, int inter) {
  const int inter_u4 = inter >> 3;      // inter / 8 (multiple of 4 since inter % 32 == 0)
  const size_t total = static_cast<size_t>(M) * inter_u4;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / inter_u4);
  const int c_u4 = static_cast<int>(idx - static_cast<size_t>(m) * inter_u4);
  const int blk32 = c_u4 >> 2;
  const int in_blk = c_u4 & 3;
  const uint4* src_row = reinterpret_cast<const uint4*>(gate_up) + static_cast<size_t>(m) * (2 * inter_u4);
  const uint4 gv = src_row[blk32 * 8 + in_blk];
  const uint4 uv = src_row[blk32 * 8 + 4 + in_blk];
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  const __half2* uh = reinterpret_cast<const __half2*>(&uv);
  __half2 res[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __half22float2(gh[j]);
    const float2 uf = __half22float2(uh[j]);
    res[j] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
  }
  reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(res);
}

// ============================================================================
// 6. High-BW Exact FP16 Decode GEMV (M=1..4) & HMMA BM64xBN64xBK64 (M=5..64)
//    Optional FUSE_SILU_MUL on 32-row interleaved [gate32, up32] weights!
// ============================================================================
template <int M_VAL, bool FUSE_SILU_MUL>
__global__ void __launch_bounds__(128, 4)
muse_fp16_gemv_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int N_out, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_out = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_out >= N_out) return;

  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);

  if constexpr (!FUSE_SILU_MUL) {
    const uint4* w_row = W4 + static_cast<size_t>(row_out) * k_u4;
    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wv = __ldcs(w_row + c);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wh[j]);
          const float2 xf = __half22float2(xh[j]);
          acc[m] += wf.x * xf.x + wf.y * xf.y;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const float sum = warp_sum_f32(acc[m]);
      if (lane == 0) Y[static_cast<size_t>(m) * N_out + row_out] = __float2half_rn(sum);
    }
  } else {
    // 32-row interleaved [gate32, up32]: row_out -> blk32*64 + in_blk (gate) and +32 (up)
    const int blk32 = row_out >> 5;
    const int in_blk = row_out & 31;
    const uint4* wg_row = W4 + static_cast<size_t>(blk32 * 64 + in_blk) * k_u4;
    const uint4* wu_row = W4 + static_cast<size_t>(blk32 * 64 + 32 + in_blk) * k_u4;
    float acc_g[M_VAL];
    float acc_u[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wgv = __ldcs(wg_row + c);
      const uint4 wuv = __ldcs(wu_row + c);
      const __half2* wgh = reinterpret_cast<const __half2*>(&wgv);
      const __half2* wuh = reinterpret_cast<const __half2*>(&wuv);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 xf = __half22float2(xh[j]);
          const float2 gf = __half22float2(wgh[j]);
          const float2 uf = __half22float2(wuh[j]);
          acc_g[m] += gf.x * xf.x + gf.y * xf.y;
          acc_u[m] += uf.x * xf.x + uf.y * xf.y;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const float g = warp_sum_f32(acc_g[m]);
      const float u = warp_sum_f32(acc_u[m]);
      if (lane == 0) Y[static_cast<size_t>(m) * N_out + row_out] = __float2half_rn(fast_silu(g) * u);
    }
  }
}

template <int M_VAL>
__global__ void __launch_bounds__(256, 3)
muse_fp16_gemv_direct_push_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    DirectPushCtx dp,
    int N_out, int K) {
  __shared__ __align__(16) __half s_out[M_VAL][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7 -> 8 contiguous rows = 1 exact uint4!
  const int lane = tid & 31;
  const int row_base = static_cast<int>(blockIdx.x) * 8;
  const int row_out = row_base + warp;
  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);

  float acc[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

  if (row_out < N_out) {
    const uint4* w_row = W4 + static_cast<size_t>(row_out) * k_u4;
    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wv = __ldcs(w_row + c);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wh[j]);
          const float2 xf = __half22float2(xh[j]);
          acc[m] += wf.x * xf.x + wf.y * xf.y;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    const float sum = warp_sum_f32(acc[m]);
    if (lane == 0) s_out[m][warp] = __float2half_rn(sum);
  }
  __syncthreads();
  if (tid < M_VAL && row_base + 8 <= N_out) {
    const uint32_t epoch = __ldg(dp.d_epoch);
    const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
    const size_t n_u4 = static_cast<size_t>(N_out >> 3);
    const size_t u4_idx = static_cast<size_t>(tid) * n_u4 + static_cast<size_t>(blockIdx.x);
    direct_push_write_u4(dp, epoch_off, u4_idx, *reinterpret_cast<const uint4*>(&s_out[tid][0]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
  }
}

// Zero-SMEM, zero-tail-wave Exact FP16 GEMV for M=5..16 (MAX_M=8 or 16)!
// At M<=16, V100 FP32 FMA (15.7 TFLOPS -> 14.4ms at M=16) is STILL below HBM2 ceiling (17.2ms)!
// 4 warps = 4 output rows/CTA (or 8 rows/CTA for DirectPush) -> 576..2496 CTAs, ZERO tail wave!
template <int MAX_M, bool FUSE_SILU_MUL>
__global__ void __launch_bounds__(128, 3)
muse_fp16_gemv_dyn_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N_out, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_out = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_out >= N_out) return;

  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);

  if constexpr (!FUSE_SILU_MUL) {
    const uint4* w_row = W4 + static_cast<size_t>(row_out) * k_u4;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wv = __ldcs(w_row + c);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const float2 wf0 = __half22float2(wh[0]);
      const float2 wf1 = __half22float2(wh[1]);
      const float2 wf2 = __half22float2(wh[2]);
      const float2 wf3 = __half22float2(wh[3]);
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
          const float2 xf0 = __half22float2(xh[0]);
          const float2 xf1 = __half22float2(xh[1]);
          const float2 xf2 = __half22float2(xh[2]);
          const float2 xf3 = __half22float2(xh[3]);
          acc[m] += wf0.x * xf0.x + wf0.y * xf0.y
                  + wf1.x * xf1.x + wf1.y * xf1.y
                  + wf2.x * xf2.x + wf2.y * xf2.y
                  + wf3.x * xf3.x + wf3.y * xf3.y;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const float sum = warp_sum_f32(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N_out + row_out] = __float2half_rn(sum);
      }
    }
  } else {
    const int blk32 = row_out >> 5;
    const int in_blk = row_out & 31;
    const uint4* wg_row = W4 + static_cast<size_t>(blk32 * 64 + in_blk) * k_u4;
    const uint4* wu_row = W4 + static_cast<size_t>(blk32 * 64 + 32 + in_blk) * k_u4;
    float acc_g[MAX_M];
    float acc_u[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wgv = __ldcs(wg_row + c);
      const uint4 wuv = __ldcs(wu_row + c);
      const __half2* wgh = reinterpret_cast<const __half2*>(&wgv);
      const __half2* wuh = reinterpret_cast<const __half2*>(&wuv);
      const float2 gf0 = __half22float2(wgh[0]);
      const float2 gf1 = __half22float2(wgh[1]);
      const float2 gf2 = __half22float2(wgh[2]);
      const float2 gf3 = __half22float2(wgh[3]);
      const float2 uf0 = __half22float2(wuh[0]);
      const float2 uf1 = __half22float2(wuh[1]);
      const float2 uf2 = __half22float2(wuh[2]);
      const float2 uf3 = __half22float2(wuh[3]);
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
          const float2 xf0 = __half22float2(xh[0]);
          const float2 xf1 = __half22float2(xh[1]);
          const float2 xf2 = __half22float2(xh[2]);
          const float2 xf3 = __half22float2(xh[3]);
          acc_g[m] += gf0.x * xf0.x + gf0.y * xf0.y
                    + gf1.x * xf1.x + gf1.y * xf1.y
                    + gf2.x * xf2.x + gf2.y * xf2.y
                    + gf3.x * xf3.x + gf3.y * xf3.y;
          acc_u[m] += uf0.x * xf0.x + uf0.y * xf0.y
                    + uf1.x * xf1.x + uf1.y * xf1.y
                    + uf2.x * xf2.x + uf2.y * xf2.y
                    + uf3.x * xf3.x + uf3.y * xf3.y;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const float g = warp_sum_f32(acc_g[m]);
        const float u = warp_sum_f32(acc_u[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N_out + row_out] = __float2half_rn(fast_silu(g) * u);
      }
    }
  }
}

template <int MAX_M>
__global__ void __launch_bounds__(256, 3)
muse_fp16_gemv_dyn_direct_push_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    DirectPushCtx dp,
    int M, int N_out, int K) {
  __shared__ __align__(16) __half s_out[MAX_M][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_base = static_cast<int>(blockIdx.x) * 8;
  const int row_out = row_base + warp;
  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  if (row_out < N_out) {
    const uint4* w_row = W4 + static_cast<size_t>(row_out) * k_u4;
    for (int c = lane; c < k_u4; c += 32) {
      const uint4 wv = __ldcs(w_row + c);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const float2 wf0 = __half22float2(wh[0]);
      const float2 wf1 = __half22float2(wh[1]);
      const float2 wf2 = __half22float2(wh[2]);
      const float2 wf3 = __half22float2(wh[3]);
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          const uint4 xv = __ldg(X4 + static_cast<size_t>(m) * k_u4 + c);
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
          const float2 xf0 = __half22float2(xh[0]);
          const float2 xf1 = __half22float2(xh[1]);
          const float2 xf2 = __half22float2(xh[2]);
          const float2 xf3 = __half22float2(xh[3]);
          acc[m] += wf0.x * xf0.x + wf0.y * xf0.y
                  + wf1.x * xf1.x + wf1.y * xf1.y
                  + wf2.x * xf2.x + wf2.y * xf2.y
                  + wf3.x * xf3.x + wf3.y * xf3.y;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      const float sum = warp_sum_f32(acc[m]);
      if (lane == 0) s_out[m][warp] = __float2half_rn(sum);
    }
  }
  __syncthreads();
  if (tid < M && row_base + 8 <= N_out) {
    const uint32_t epoch = __ldg(dp.d_epoch);
    const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
    const size_t n_u4 = static_cast<size_t>(N_out >> 3);
    const size_t u4_idx = static_cast<size_t>(tid) * n_u4 + static_cast<size_t>(blockIdx.x);
    direct_push_write_u4(dp, epoch_off, u4_idx, *reinterpret_cast<const uint4*>(&s_out[tid][0]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
  }
}

// Ultra-high-occupancy coalesced Exact FP16 HMMA BM=16, BN=32, BK=64 (64 thr = 2 M-warps x 1 N-warp,
// 12 KB SMEM -> 6-8 CTAs/SM, 72 CTAs on qkvg, 208 on o/down, 312 on gu with 16g+16u split!).
template <bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(64, 6)
muse_fp16_hmma_bm16_bn32_bk64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N_w, int K,
    DirectPushCtx dp = {}) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][16][32];  // 4,096 B
      __align__(16) __half sB[2][2][32][32];  // 8,192 B  (total = 12,288 B -> 8 CTAs/SM!)
    } t;
    __align__(16) __half sOut[16][32];        // 1,024 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int wm = tid >> 5;                        // 0..1 (8 M-rows each -> 16 total!)
  const int lane = tid & 31;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int num_k64 = K >> 6;
  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // A load: 64 threads x 2 uint4 = 16 x 64 halfs (100% coalesced along K!)
  const int a_r0 = tid >> 3;   // 0..7 (+0, +8)
  const int a_c = tid & 7;     // 0..7
  const int a_kh = a_c >> 2;
  const int a_k8 = a_c & 3;
  const int a_col0 = (a_k8 ^ swiz32_w8(a_r0)) * 8;
  const int a_col1 = (a_k8 ^ swiz32_w8(a_r0 + 8)) * 8;
  const bool a_ok0 = (m_base + a_r0) < M;
  const bool a_ok1 = (m_base + a_r0 + 8) < M;
  const size_t a_row0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0) : 0) * k_u4 + a_c;
  const size_t a_row1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 8) : 0) * k_u4 + a_c;

  // B load: 64 threads x 4 uint4 = 32 x 64 halfs (100% coalesced along K!)
  // For FUSE_SILU_MUL: blockIdx.x covers 16 output rows -> 16 gate rows [0..15] + 16 up rows [16..31]
  // inside the 32-row interleaved [g32, u32] layout!
  const int b_r0 = tid >> 3;   // 0..7
  const int b_c = tid & 7;     // 0..7
  const int b_kh = b_c >> 2;
  const int b_k8 = b_c & 3;
  const int b_col0 = (b_k8 ^ swiz32_w8(b_r0 + 0)) * 8;
  const int b_col1 = (b_k8 ^ swiz32_w8(b_r0 + 8)) * 8;
  const int b_col2 = (b_k8 ^ swiz32_w8(b_r0 + 16)) * 8;
  const int b_col3 = (b_k8 ^ swiz32_w8(b_r0 + 24)) * 8;

  int wr0, wr1, wr2, wr3;
  if constexpr (!FUSE_SILU_MUL) {
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    wr0 = n_base + b_r0 + 0;
    wr1 = n_base + b_r0 + 8;
    wr2 = n_base + b_r0 + 16;
    wr3 = n_base + b_r0 + 24;
  } else {
    const int b = static_cast<int>(blockIdx.x);
    const int blk32 = b >> 1;
    const int half16 = (b & 1) * 16;
    const int g_base = blk32 * 64 + half16;
    const int u_base = g_base + 32;
    wr0 = g_base + b_r0 + 0;
    wr1 = g_base + b_r0 + 8;
    wr2 = u_base + b_r0 + 0;
    wr3 = u_base + b_r0 + 8;
  }
  const bool b_ok0 = wr0 < N_w;
  const bool b_ok1 = wr1 < N_w;
  const bool b_ok2 = wr2 < N_w;
  const bool b_ok3 = wr3 < N_w;
  const size_t b_row0 = static_cast<size_t>(b_ok0 ? wr0 : 0) * k_u4 + b_c;
  const size_t b_row1 = static_cast<size_t>(b_ok1 ? wr1 : 0) * k_u4 + b_c;
  const size_t b_row2 = static_cast<size_t>(b_ok2 ? wr2 : 0) * k_u4 + b_c;
  const size_t b_row3 = static_cast<size_t>(b_ok3 ? wr3 : 0) * k_u4 + b_c;

  auto st_stage = [&](int stg, uint4 a0, uint4 a1, uint4 b0, uint4 b1, uint4 b2, uint4 b3) {
    *reinterpret_cast<uint4*>(&smem.t.sA[stg][a_kh][a_r0 + 0][a_col0]) = a0;
    *reinterpret_cast<uint4*>(&smem.t.sA[stg][a_kh][a_r0 + 8][a_col1]) = a1;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 0][b_col0]) = b0;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 8][b_col1]) = b1;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 16][b_col2]) = b2;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 24][b_col3]) = b3;
  };

  float c0[8] = {};
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int m_r0 = wm * 8 + in_q;
  const int n_r0 = ((lane >> 2) & 3) * 8 + in_q;
  const int sw_a = swiz32_w8(m_r0);
  const int sw_b = swiz32_w8(n_r0);

  st_stage(0,
      a_ok0 ? __ldg(X4 + a_row0) : z4,
      a_ok1 ? __ldg(X4 + a_row1) : z4,
      b_ok0 ? __ldcs(W4 + b_row0) : z4,
      b_ok1 ? __ldcs(W4 + b_row1) : z4,
      b_ok2 ? __ldcs(W4 + b_row2) : z4,
      b_ok3 ? __ldcs(W4 + b_row3) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb0 = z4, pb1 = z4, pb2 = z4, pb3 = z4;
    if (has_next) {
      const size_t o = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_row0 + o) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_row1 + o) : z4;
      pb0 = b_ok0 ? __ldcs(W4 + b_row0 + o) : z4;
      pb1 = b_ok1 ? __ldcs(W4 + b_row1 + o) : z4;
      pb2 = b_ok2 ? __ldcs(W4 + b_row2 + o) : z4;
      pb3 = b_ok3 ? __ldcs(W4 + b_row3 + o) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.t.sB[cur][h][n_r0][(kk ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0][(kk ^ sw_a) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      st_stage(cur, pa0, pa1, pb0, pb1, pb2, pb3);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int re = wm * 8 + r_e;
  const int ro = wm * 8 + r_o;
  *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 0]) = __floats2half2_rn(c0[0], c0[1]);
  *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 4]) = __floats2half2_rn(c0[4], c0[5]);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 0]) = __floats2half2_rn(c0[2], c0[3]);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 4]) = __floats2half2_rn(c0[6], c0[7]);
  __syncthreads();

  if constexpr (!FUSE_SILU_MUL) {
    // 64 threads = 16 rows x 4 uint4s (32 halfs)!
    const int out_r = tid >> 2;  // 0..15
    const int out_c8 = tid & 3;  // 0..3
    const int gc = static_cast<int>(blockIdx.x) * 32 + out_c8 * 8;
    if (m_base + out_r < M) {
      if (gc + 8 <= N_w) {
        if constexpr (DIRECT_PUSH) {
          const uint32_t epoch = __ldg(dp.d_epoch);
          const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
          const size_t n_u4 = static_cast<size_t>(N_w >> 3);
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r) * n_u4 + static_cast<size_t>(gc >> 3),
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        } else {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
        }
      } else if (gc < N_w) {
        for (int d = 0; d < 8 && gc + d < N_w; ++d)
          Y[static_cast<size_t>(m_base + out_r) * N_w + gc + d] = smem.sOut[out_r][out_c8 * 8 + d];
      }
    }
  } else {
    // 16 rows x 2 uint4s = 32 writes!
    const int N_out = N_w >> 1;
    if (tid < 32) {
      const int out_r = tid >> 1;  // 0..15
      const int out_c8 = tid & 1;  // 0..1
      const int gc = static_cast<int>(blockIdx.x) * 16 + out_c8 * 8;
      if (m_base + out_r < M && gc + 8 <= N_out) {
        const uint4 gu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
        const uint4 uu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][16 + out_c8 * 8]);
        const __half2* gh = reinterpret_cast<const __half2*>(&gu);
        const __half2* uh = reinterpret_cast<const __half2*>(&uu);
        __half2 res[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gf = __half22float2(gh[i]);
          const float2 uf = __half22float2(uh[i]);
          res[i] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
        }
        *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_out + gc) =
            *reinterpret_cast<const uint4*>(res);
      }
    }
  }
}

// Coalesced Exact FP16 HMMA BM=16, BN=64, BK=64 (128 thr = 2 M-warps x 2 N-warps, 20 KB SMEM -> 4 CTAs/SM, STACK:0!)
// Eliminates cuBLAS M=5..16 cliff on Exact FP16 with fused SiLU*Mul and DirectPush NV2 epilogue!
template <bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(128, 4)
muse_fp16_hmma_bm16_bn64_bk64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N_w, int K,
    DirectPushCtx dp = {}) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][16][32];  //  4,096 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B
    } t;
    __align__(16) __half sOut[16][64];        //  2,048 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..1 (8 M-rows each -> 16 total!)
  const int wn = warp & 1;     // 0..1 (32 N-cols each -> 64 total!)
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int num_k64 = K >> 6;
  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // A load: 128 threads x 1 uint4 = 16 x 64 halfs!
  const int a_r = tid >> 3;    // 0..15
  const int a_c = tid & 7;     // 0..7
  const int a_kh = a_c >> 2;
  const int a_k8 = a_c & 3;
  const int a_col = (a_k8 ^ swiz32_w8(a_r)) * 8;
  const bool a_ok = (m_base + a_r) < M;
  const size_t a_row = static_cast<size_t>(a_ok ? (m_base + a_r) : 0) * k_u4 + a_c;

  // B load: 128 threads x 4 uint4 = 64 x 64 halfs (100% coalesced along K!)
  const int b_r0 = tid >> 3;   // 0..15
  const int b_c = tid & 7;     // 0..7
  const int b_kh = b_c >> 2;
  const int b_k8 = b_c & 3;
  const int b_col = (b_k8 ^ swiz32_w8(b_r0)) * 8;
  const bool b_ok0 = (n_base + b_r0 + 0)  < N_w;
  const bool b_ok1 = (n_base + b_r0 + 16) < N_w;
  const bool b_ok2 = (n_base + b_r0 + 32) < N_w;
  const bool b_ok3 = (n_base + b_r0 + 48) < N_w;
  const size_t b_row0 = static_cast<size_t>(b_ok0 ? (n_base + b_r0 + 0)  : 0) * k_u4 + b_c;
  const size_t b_row1 = static_cast<size_t>(b_ok1 ? (n_base + b_r0 + 16) : 0) * k_u4 + b_c;
  const size_t b_row2 = static_cast<size_t>(b_ok2 ? (n_base + b_r0 + 32) : 0) * k_u4 + b_c;
  const size_t b_row3 = static_cast<size_t>(b_ok3 ? (n_base + b_r0 + 48) : 0) * k_u4 + b_c;

  auto st_stage = [&](int stg, uint4 a0, uint4 b0, uint4 b1, uint4 b2, uint4 b3) {
    *reinterpret_cast<uint4*>(&smem.t.sA[stg][a_kh][a_r][a_col])        = a0;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 0][b_col])  = b0;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 16][b_col]) = b1;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 32][b_col]) = b2;
    *reinterpret_cast<uint4*>(&smem.t.sB[stg][b_kh][b_r0 + 48][b_col]) = b3;
  };

  float c0[8] = {};
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int m_r0 = wm * 8 + in_q;
  const int n_r0 = wn * 32 + ((lane >> 2) & 3) * 8 + in_q;
  const int sw_a = swiz32_w8(m_r0);
  const int sw_b = swiz32_w8(n_r0);

  st_stage(0,
      a_ok ? __ldg(X4 + a_row) : z4,
      b_ok0 ? __ldcs(W4 + b_row0) : z4,
      b_ok1 ? __ldcs(W4 + b_row1) : z4,
      b_ok2 ? __ldcs(W4 + b_row2) : z4,
      b_ok3 ? __ldcs(W4 + b_row3) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pb0 = z4, pb1 = z4, pb2 = z4, pb3 = z4;
    if (has_next) {
      const size_t o = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok ? __ldg(X4 + a_row + o) : z4;
      pb0 = b_ok0 ? __ldcs(W4 + b_row0 + o) : z4;
      pb1 = b_ok1 ? __ldcs(W4 + b_row1 + o) : z4;
      pb2 = b_ok2 ? __ldcs(W4 + b_row2 + o) : z4;
      pb3 = b_ok3 ? __ldcs(W4 + b_row3 + o) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.t.sB[cur][h][n_r0][(kk ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0][(kk ^ sw_a) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      st_stage(cur, pa0, pb0, pb1, pb2, pb3);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c64 = wn * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
  const int re = wm * 8 + r_e;
  const int ro = wm * 8 + r_o;
  *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 0]) = __floats2half2_rn(c0[0], c0[1]);
  *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 4]) = __floats2half2_rn(c0[4], c0[5]);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 0]) = __floats2half2_rn(c0[2], c0[3]);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 4]) = __floats2half2_rn(c0[6], c0[7]);
  __syncthreads();

  if constexpr (!FUSE_SILU_MUL) {
    const int out_r = tid >> 3;  // 0..15
    const int out_c8 = tid & 7;  // 0..7
    const int gc = n_base + out_c8 * 8;
    if (m_base + out_r < M) {
      if (gc + 8 <= N_w) {
        if constexpr (DIRECT_PUSH) {
          const uint32_t epoch = __ldg(dp.d_epoch);
          const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
          const size_t n_u4 = static_cast<size_t>(N_w >> 3);
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r) * n_u4 + static_cast<size_t>(gc >> 3),
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        } else {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
        }
      } else if (gc < N_w) {
        for (int d = 0; d < 8 && gc + d < N_w; ++d)
          Y[static_cast<size_t>(m_base + out_r) * N_w + gc + d] = smem.sOut[out_r][out_c8 * 8 + d];
      }
    }
  } else {
    const int N_out = N_w >> 1;
    const int out_r = tid >> 2;  // 0..31 -> only 0..15 valid!
    const int out_c8 = tid & 3;  // 0..3
    const int gc = (n_base >> 1) + out_c8 * 8;
    if (out_r < 16 && m_base + out_r < M && gc + 8 <= N_out) {
      const uint4 gu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
      const uint4 uu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][32 + out_c8 * 8]);
      const __half2* gh = reinterpret_cast<const __half2*>(&gu);
      const __half2* uh = reinterpret_cast<const __half2*>(&uu);
      __half2 res[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 gf = __half22float2(gh[i]);
        const float2 uf = __half22float2(uh[i]);
        res[i] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
      }
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_out + gc) =
          *reinterpret_cast<const uint4*>(res);
    }
  }
}

template <bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(256, 3)
muse_fp16_hmma_bm64_bn64_bk64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N_w, int K,
    DirectPushCtx dp = {}) {
  union Buf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B
    } t;
    __align__(16) __half sOut[64][64];        //  8,192 B
  };
  __shared__ Buf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 -> M rows [wm*16 .. wm*16+15]
  const int wn = warp & 1;   // 0..1 -> N cols [wn*32 .. wn*32+31]
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int k_u4 = K >> 3;
  const int num_k64 = K >> 6;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int r0 = tid >> 3;   // 0..31
  const int xc = tid & 7;    // 0..7
  const int kh = xc >> 2;    // 0..1
  const int k8 = xc & 3;     // 0..3
  const int col_off0 = (k8 ^ swiz32_w8(r0)) * 8;
  const int col_off1 = (k8 ^ swiz32_w8(r0 + 32)) * 8;

  const bool a_ok0 = (m_base + r0)      < M;
  const bool a_ok1 = (m_base + r0 + 32) < M;
  const bool b_ok0 = (n_base + r0)      < N_w;
  const bool b_ok1 = (n_base + r0 + 32) < N_w;
  const uint4* const X4 = reinterpret_cast<const uint4*>(X);
  const uint4* const W4 = reinterpret_cast<const uint4*>(W);
  const size_t a_row0 = static_cast<size_t>(a_ok0 ? (m_base + r0)      : 0) * k_u4 + xc;
  const size_t a_row1 = static_cast<size_t>(a_ok1 ? (m_base + r0 + 32) : 0) * k_u4 + xc;
  const size_t b_row0 = static_cast<size_t>(b_ok0 ? (n_base + r0)      : 0) * k_u4 + xc;
  const size_t b_row1 = static_cast<size_t>(b_ok1 ? (n_base + r0 + 32) : 0) * k_u4 + xc;

  auto st_stage = [&](int s, uint4 a0, uint4 a1, uint4 b0, uint4 b1) {
    *reinterpret_cast<uint4*>(&smem.t.sA[s][kh][r0][col_off0])      = a0;
    *reinterpret_cast<uint4*>(&smem.t.sA[s][kh][r0 + 32][col_off1]) = a1;
    *reinterpret_cast<uint4*>(&smem.t.sB[s][kh][r0][col_off0])      = b0;
    *reinterpret_cast<uint4*>(&smem.t.sB[s][kh][r0 + 32][col_off1]) = b1;
  };

  float c0[8] = {}, c1[8] = {};
  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int m_r0 = wm * 16 + b_in_q;
  const int n_r0 = wn * 32 + ((lane >> 2) & 3) * 8 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b  = swiz32_w8(n_r0);

  st_stage(0, a_ok0 ? __ldg(X4 + a_row0) : z4, a_ok1 ? __ldg(X4 + a_row1) : z4,
              b_ok0 ? __ldcs(W4 + b_row0) : z4, b_ok1 ? __ldcs(W4 + b_row1) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb0 = z4, pb1 = z4;
    if (has_next) {
      const size_t o = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_row0 + o) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_row1 + o) : z4;
      pb0 = b_ok0 ? __ldcs(W4 + b_row0 + o) : z4;
      pb1 = b_ok1 ? __ldcs(W4 + b_row1 + o) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.t.sB[cur][h][n_r0][(kk ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0 + 8][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c1, av1.x, av1.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
        MUSE_MMA_8N8K4(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      st_stage(cur, pa0, pa1, pb0, pb1);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c64 = wn * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
  auto store_acc = [&](const float acc[8], int mr_off) {
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 0]) = __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 4]) = __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 0]) = __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 4]) = __floats2half2_rn(acc[6], acc[7]);
  };
  store_acc(c0, wm * 16 + 0);
  store_acc(c1, wm * 16 + 8);
  __syncthreads();

  if constexpr (!FUSE_SILU_MUL) {
    const int out_r0 = tid >> 3;  // 0..31
    const int out_c8 = tid & 7;   // 0..7 (8 cols per uint4 -> 64 cols)
    const int gc = n_base + out_c8 * 8;
    if (gc + 8 <= N_w) {
      if constexpr (DIRECT_PUSH) {
        const uint32_t epoch = __ldg(dp.d_epoch);
        const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
        const size_t n_u4 = static_cast<size_t>(N_w >> 3);
        const size_t c_u4 = static_cast<size_t>(gc >> 3);
        if (m_base + out_r0 < M) {
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r0) * n_u4 + c_u4,
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
        if (m_base + out_r0 + 32 < M) {
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r0 + 32) * n_u4 + c_u4,
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r0 + 32][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
      } else {
        if (m_base + out_r0 < M) {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]);
        }
        if (m_base + out_r0 + 32 < M) {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0 + 32) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r0 + 32][out_c8 * 8]);
        }
      }
    } else if (gc < N_w) {
      for (int d = 0; d < 8 && gc + d < N_w; ++d) {
        if (m_base + out_r0 < M)
          Y[static_cast<size_t>(m_base + out_r0) * N_w + gc + d] = smem.sOut[out_r0][out_c8 * 8 + d];
        if (m_base + out_r0 + 32 < M)
          Y[static_cast<size_t>(m_base + out_r0 + 32) * N_w + gc + d] = smem.sOut[out_r0 + 32][out_c8 * 8 + d];
      }
    }
  } else {
    // 32 gate cols in sOut[r][0..31], 32 up cols in sOut[r][32..63] -> Y[m, bx*32..+31]
    const int N_out = N_w >> 1;
    const int out_r0 = tid >> 2;  // 0..63
    const int out_c8 = tid & 3;   // 0..3 (4 uint4s = 32 cols!)
    const int gr = m_base + out_r0;
    if (gr < M) {
      const uint4 gv = *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]);
      const uint4 uv = *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][32 + out_c8 * 8]);
      const __half2* gh = reinterpret_cast<const __half2*>(&gv);
      const __half2* uh = reinterpret_cast<const __half2*>(&uv);
      __half2 res[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(gh[j]);
        const float2 uf = __half22float2(uh[j]);
        res[j] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
      }
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gr) * N_out + static_cast<int>(blockIdx.x) * 32 + out_c8 * 8) =
          *reinterpret_cast<const uint4*>(res);
    }
  }
}

// ============================================================================
// 7. High-BW Online W8A16 Packed Kernels:
//    - pack_w8_mma / dequant_packed_u8
//    - muse_w8_packed_gemv_kernel (M=1..4, optional FUSE_SILU_MUL!)
//    - muse_w8_bm64_bn32_hmma_kernel (M=5..64, 128 thr, 4 CTAs/SM, STACK:0)
//    - muse_w8_bm64_bn64_silu_mul_kernel (M=5..64, 256 thr, 2 CTAs/SM, fused SiLU*Mul!)
// ============================================================================
__global__ void muse_pack_w8_mma_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int nt = static_cast<int>(blockIdx.x);
  const int kt = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = nt * 32 + qp * 8 + r;
  const int num_kt = K >> 4;
  uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
  if (row < N) {
    v = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * K + kt * 16);
  }
  uint4* d = reinterpret_cast<uint4*>(dst + (static_cast<size_t>(nt) * num_kt + kt) * 512);
  d[lane] = v;
}

__global__ void __launch_bounds__(256, 4)
muse_dequant_packed_u8_kernel(
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ W_out,
    int N, int K) {
  __shared__ __align__(16) __half sm_w[32][128];
  const int num_k16 = K >> 4;
  const int nt = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kt_base = static_cast<int>(blockIdx.y) * 8;
  const int kt = kt_base + warp;

  if (kt < num_k16) {
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int local_row = qp * 8 + r;
    const int row = nt * 32 + local_row;
    const uint4 pw = __ldcs(
        reinterpret_cast<const uint4*>(W_pack + (static_cast<size_t>(nt) * num_k16 + kt) * 512) + lane);
    const __half2 sc = (row < N) ? __half2half2(__ldg(scales + row)) : __float2half2_rn(0.0f);
    uint32_t u[8];
    unpack_u8x4_mma(pw.x, u[0], u[1]);
    unpack_u8x4_mma(pw.y, u[2], u[3]);
    unpack_u8x4_mma(pw.z, u[4], u[5]);
    unpack_u8x4_mma(pw.w, u[6], u[7]);
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      h[i] = __hmul2(*reinterpret_cast<const __half2*>(&u[i]), sc);
    }
    __half* dst_s = &sm_w[local_row][warp * 16];
    *reinterpret_cast<uint4*>(dst_s + 0) = *reinterpret_cast<const uint4*>(&h[0]);
    *reinterpret_cast<uint4*>(dst_s + 8) = *reinterpret_cast<const uint4*>(&h[4]);
  }
  __syncthreads();

  const int max_c16 = min(8, num_k16 - kt_base) * 2;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c_u4 = idx & 15;
    const int row = nt * 32 + r;
    if (c_u4 < max_c16 && row < N) {
      const int col = (kt_base << 4) + (c_u4 << 3);
      *reinterpret_cast<uint4*>(W_out + static_cast<size_t>(row) * K + col) =
          *reinterpret_cast<const uint4*>(&sm_w[r][c_u4 << 3]);
    }
  }
}

// Packed W8A16 GEMV for M=1..4 operating directly on MMA-packed W_pack [N/32, K/16, 32, 16]!
// 4 warps/CTA split K; all 32 lanes read 512B contiguous W_pack & broadcast the same 16 X halfs!
template <int M_VAL, int WK, bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(WK * 32, 6)
muse_w8_packed_gemv_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int N_out, int K,
    DirectPushCtx dp = {}) {
  __shared__ float s_red[WK][32];
  __shared__ __align__(16) __half s_out[32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = static_cast<int>(blockIdx.x);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int local_row = qp * 8 + r;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);

  if constexpr (!FUSE_SILU_MUL) {
    const uint8_t* w_base = W_pack + static_cast<size_t>(nt) * num_k16 * 512;
    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int kt = warp; kt < num_k16; kt += WK) {
      const uint4 pw = __ldcs(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(kt) * 512) + lane);
      uint32_t u[8];
      unpack_u8x4_mma(pw.x, u[0], u[1]);
      unpack_u8x4_mma(pw.y, u[2], u[3]);
      unpack_u8x4_mma(pw.z, u[4], u[5]);
      unpack_u8x4_mma(pw.w, u[6], u[7]);
      const __half2* wh = reinterpret_cast<const __half2*>(u);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        const size_t x_off = static_cast<size_t>(m) * k_u4 + static_cast<size_t>(kt) * 2;
        const uint4 x0 = __ldg(X4 + x_off);
        const uint4 x1 = __ldg(X4 + x_off + 1);
        const __half2* xh0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* xh1 = reinterpret_cast<const __half2*>(&x1);
        __half2 p0 = __hmul2(wh[0], xh0[0]);
        p0 = __hfma2(wh[1], xh0[1], p0);
        p0 = __hfma2(wh[2], xh0[2], p0);
        p0 = __hfma2(wh[3], xh0[3], p0);
        __half2 p1 = __hmul2(wh[4], xh1[0]);
        p1 = __hfma2(wh[5], xh1[1], p1);
        p1 = __hfma2(wh[6], xh1[2], p1);
        p1 = __hfma2(wh[7], xh1[3], p1);
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        acc[m] += (f0.x + f0.y) + (f1.x + f1.y);
      }
    }
    const int row = nt * 32 + local_row;
    const float sc = (row < N_out) ? __half2float(__ldg(scales + row)) : 0.0f;
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      s_red[warp][local_row] = acc[m];
      __syncthreads();
      if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum += s_red[w][local_row];
        if constexpr (DIRECT_PUSH) {
          s_out[local_row] = __float2half_rn(sum * sc);
          __syncwarp();
          if (lane < 4 && (nt * 32 + lane * 8 + 8) <= N_out) {
            const uint32_t epoch = __ldg(dp.d_epoch);
            const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
            const size_t n_u4 = static_cast<size_t>(N_out >> 3);
            const size_t u4_idx = static_cast<size_t>(m) * n_u4 + static_cast<size_t>(nt * 4 + lane);
            direct_push_write_u4(dp, epoch_off, u4_idx, *reinterpret_cast<const uint4*>(&s_out[lane * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
          }
        } else {
          if (row < N_out) Y[static_cast<size_t>(m) * N_out + row] = __float2half_rn(sum * sc);
        }
      }
      if (m + 1 < M_VAL) __syncthreads();
    }
  } else {
    const uint8_t* wg_base = W_pack + static_cast<size_t>(nt * 2) * num_k16 * 512;
    const uint8_t* wu_base = W_pack + static_cast<size_t>(nt * 2 + 1) * num_k16 * 512;
    float acc_g[M_VAL];
    float acc_u[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int kt = warp; kt < num_k16; kt += WK) {
      const uint4 pwg = __ldcs(reinterpret_cast<const uint4*>(wg_base + static_cast<size_t>(kt) * 512) + lane);
      const uint4 pwu = __ldcs(reinterpret_cast<const uint4*>(wu_base + static_cast<size_t>(kt) * 512) + lane);
      uint32_t ug[8], uu[8];
      unpack_u8x4_mma(pwg.x, ug[0], ug[1]);
      unpack_u8x4_mma(pwg.y, ug[2], ug[3]);
      unpack_u8x4_mma(pwg.z, ug[4], ug[5]);
      unpack_u8x4_mma(pwg.w, ug[6], ug[7]);
      unpack_u8x4_mma(pwu.x, uu[0], uu[1]);
      unpack_u8x4_mma(pwu.y, uu[2], uu[3]);
      unpack_u8x4_mma(pwu.z, uu[4], uu[5]);
      unpack_u8x4_mma(pwu.w, uu[6], uu[7]);
      const __half2* wgh = reinterpret_cast<const __half2*>(ug);
      const __half2* wuh = reinterpret_cast<const __half2*>(uu);
#pragma unroll
      for (int m = 0; m < M_VAL; ++m) {
        const size_t x_off = static_cast<size_t>(m) * k_u4 + static_cast<size_t>(kt) * 2;
        const uint4 x0 = __ldg(X4 + x_off);
        const uint4 x1 = __ldg(X4 + x_off + 1);
        const __half2* xh0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* xh1 = reinterpret_cast<const __half2*>(&x1);
        __half2 g0 = __hmul2(wgh[0], xh0[0]);
        g0 = __hfma2(wgh[1], xh0[1], g0);
        g0 = __hfma2(wgh[2], xh0[2], g0);
        g0 = __hfma2(wgh[3], xh0[3], g0);
        __half2 g1 = __hmul2(wgh[4], xh1[0]);
        g1 = __hfma2(wgh[5], xh1[1], g1);
        g1 = __hfma2(wgh[6], xh1[2], g1);
        g1 = __hfma2(wgh[7], xh1[3], g1);
        const float2 fg0 = __half22float2(g0);
        const float2 fg1 = __half22float2(g1);
        acc_g[m] += (fg0.x + fg0.y) + (fg1.x + fg1.y);

        __half2 u0 = __hmul2(wuh[0], xh0[0]);
        u0 = __hfma2(wuh[1], xh0[1], u0);
        u0 = __hfma2(wuh[2], xh0[2], u0);
        u0 = __hfma2(wuh[3], xh0[3], u0);
        __half2 u1 = __hmul2(wuh[4], xh1[0]);
        u1 = __hfma2(wuh[5], xh1[1], u1);
        u1 = __hfma2(wuh[6], xh1[2], u1);
        u1 = __hfma2(wuh[7], xh1[3], u1);
        const float2 fu0 = __half22float2(u0);
        const float2 fu1 = __half22float2(u1);
        acc_u[m] += (fu0.x + fu0.y) + (fu1.x + fu1.y);
      }
    }
    const int row_out = nt * 32 + local_row;
    const float sc_g = (row_out < N_out) ? __half2float(__ldg(scales + nt * 64 + local_row)) : 0.0f;
    const float sc_u = (row_out < N_out) ? __half2float(__ldg(scales + nt * 64 + 32 + local_row)) : 0.0f;
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      s_red[warp][local_row] = acc_g[m];
      __syncthreads();
      float g_val = 0.0f;
      if (warp == 0) {
        float gs = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) gs += s_red[w][local_row];
        g_val = gs * sc_g;
      }
      __syncthreads();
      s_red[warp][local_row] = acc_u[m];
      __syncthreads();
      if (warp == 0 && row_out < N_out) {
        float us = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) us += s_red[w][local_row];
        const float u_val = us * sc_u;
        Y[static_cast<size_t>(m) * N_out + row_out] = __float2half_rn(fast_silu(g_val) * u_val);
      }
      if (m + 1 < M_VAL) __syncthreads();
    }
  }
}

// W8A16 HMMA BM=64, BN=32, BK=64 (128 thr, 4 CTAs/SM, STACK:0 LOCAL:0) for M=5..64!
template <bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(128, 4)
muse_w8_bm64_bn32_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N, int K,
    DirectPushCtx dp = {}) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][32][32];  //  8,192 B
    } tile;
    __align__(16) __half sOut[64][32];        //  4,096 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 64;
  const int n_base = bx * 32;
  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..15
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;  // 0..1
  const int a_k8 = a_xc & 3;   // 0..3
  const int a_sw = swiz32_w8(a_r0);
  const int a_col_off = (a_k8 ^ a_sw) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 16) < M;
  const bool a_ok2 = (m_base + a_r0 + 32) < M;
  const bool a_ok3 = (m_base + a_r0 + 48) < M;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const size_t a_ptr0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
  const size_t a_ptr1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 16) : 0) * k_u4 + a_xc;
  const size_t a_ptr2 = static_cast<size_t>(a_ok2 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;
  const size_t a_ptr3 = static_cast<size_t>(a_ok3 ? (m_base + a_r0 + 48) : 0) * k_u4 + a_xc;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_kh = warp >> 1;
  const int b_k8_base = (warp & 1) << 1;
  const uint8_t* b_pack_base = W_pack + static_cast<size_t>(bx) * num_k16 * 512;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 a2, uint4 a3, uint4 bp) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 16][a_col_off]) = a1;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 32][a_col_off]) = a2;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 48][a_col_off]) = a3;
    uint32_t u[8];
    unpack_u8x4_mma(bp.x, u[0], u[1]);
    unpack_u8x4_mma(bp.y, u[2], u[3]);
    unpack_u8x4_mma(bp.z, u[4], u[5]);
    unpack_u8x4_mma(bp.w, u[6], u[7]);
    __half* dst = &smem.tile.sB[stg][b_kh][b_row_smem][0];
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u[4], u[5], u[6], u[7]);
  };

  float c0[8] = {}, c1[8] = {};
  const int m_r0 = warp * 16 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);

  store_stage(0,
      a_ok0 ? __ldg(X4 + a_ptr0) : z4, a_ok1 ? __ldg(X4 + a_ptr1) : z4,
      a_ok2 ? __ldg(X4 + a_ptr2) : z4, a_ok3 ? __ldg(X4 + a_ptr3) : z4,
      __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(warp) * 512) + lane));
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pa2 = z4, pa3 = z4, pb = z4;
    if (has_next) {
      const size_t ao = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_ptr0 + ao) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_ptr1 + ao) : z4;
      pa2 = a_ok2 ? __ldg(X4 + a_ptr2 + ao) : z4;
      pa3 = a_ok3 ? __ldg(X4 + a_ptr3 + ao) : z4;
      pb = __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(nks * 4 + warp) * 512) + lane);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][b_row_smem][(kk ^ b_sw) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c1, av1.x, av1.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
        MUSE_MMA_8N8K4(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      store_stage(cur, pa0, pa1, pa2, pa3, pb);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const float sc0 = (n_base + c32 + 0 < N) ? __half2float(__ldg(scales + n_base + c32 + 0)) : 0.0f;
  const float sc1 = (n_base + c32 + 1 < N) ? __half2float(__ldg(scales + n_base + c32 + 1)) : 0.0f;
  const float sc4 = (n_base + c32 + 4 < N) ? __half2float(__ldg(scales + n_base + c32 + 4)) : 0.0f;
  const float sc5 = (n_base + c32 + 5 < N) ? __half2float(__ldg(scales + n_base + c32 + 5)) : 0.0f;
  auto store_acc = [&](const float acc[8], int mr_off) {
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 0]) = __floats2half2_rn(acc[0] * sc0, acc[1] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 4]) = __floats2half2_rn(acc[4] * sc4, acc[5] * sc5);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 0]) = __floats2half2_rn(acc[2] * sc0, acc[3] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 4]) = __floats2half2_rn(acc[6] * sc4, acc[7] * sc5);
  };
  store_acc(c0, warp * 16 + 0);
  store_acc(c1, warp * 16 + 8);
  __syncthreads();

  const int out_r0 = tid >> 2;  // 0..31
  const int out_c8 = tid & 3;   // 0..3 (4 uint4s = 32 cols!)
  const int gc = n_base + out_c8 * 8;
  if (gc + 8 <= N) {
    if constexpr (DIRECT_PUSH) {
      const uint32_t epoch = __ldg(dp.d_epoch);
      const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
      const size_t n_u4 = static_cast<size_t>(N >> 3);
      const size_t c_u4 = static_cast<size_t>(gc >> 3);
      if (m_base + out_r0 < M) {
        direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r0) * n_u4 + c_u4,
            *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
      }
      if (m_base + out_r0 + 32 < M) {
        direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r0 + 32) * n_u4 + c_u4,
            *reinterpret_cast<const uint4*>(&smem.sOut[out_r0 + 32][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
      }
    } else {
      if (m_base + out_r0 < M) {
        *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0) * N + gc) =
            *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]);
      }
      if (m_base + out_r0 + 32 < M) {
        *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0 + 32) * N + gc) =
            *reinterpret_cast<const uint4*>(&smem.sOut[out_r0 + 32][out_c8 * 8]);
      }
    }
  } else if (gc < N) {
    for (int d = 0; d < 8 && gc + d < N; ++d) {
      if (m_base + out_r0 < M)
        Y[static_cast<size_t>(m_base + out_r0) * N + gc + d] = smem.sOut[out_r0][out_c8 * 8 + d];
      if (m_base + out_r0 + 32 < M)
        Y[static_cast<size_t>(m_base + out_r0 + 32) * N + gc + d] = smem.sOut[out_r0 + 32][out_c8 * 8 + d];
    }
  }
}

// W8A16 HMMA BM=64, BN=64 (32 gate + 32 up) FUSED SiLU*Mul (256 thr, 2 CTAs/SM, STACK:0)!
__global__ void __launch_bounds__(256, 2)
muse_w8_bm64_bn64_silu_mul_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N_out, int K) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B (0..31=gate, 32..63=up)
    } tile;
    __align__(16) __half sOut[64][64];        //  8,192 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3 -> M rows [wm*16 .. wm*16+15]
  const int wn = warp & 1;     // 0=gate (0..31), 1=up (32..63)
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 64;
  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..31
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;
  const int a_k8 = a_xc & 3;
  const int a_col_off0 = (a_k8 ^ swiz32_w8(a_r0)) * 8;
  const int a_col_off1 = (a_k8 ^ swiz32_w8(a_r0 + 32)) * 8;
  const bool a_ok0 = (m_base + a_r0)      < M;
  const bool a_ok1 = (m_base + a_r0 + 32) < M;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const size_t a_ptr0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0)      : 0) * k_u4 + a_xc;
  const size_t a_ptr1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;

  // 8 warps load 2 N-tiles (gate = 2*bx, up = 2*bx+1) x 4 k16 tiles = 8 tiles per BK=64!
  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_local_r = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_ld_half = warp >> 2;         // 0=gate, 1=up
  const int b_ld_k16  = warp & 3;          // 0..3
  const int b_ld_kh   = b_ld_k16 >> 1;     // 0..1
  const int b_ld_k8   = (b_ld_k16 & 1) << 1;
  const int b_ld_row  = b_ld_half * 32 + b_local_r;
  const int b_ld_sw   = swiz32_w8(b_ld_row);
  const uint8_t* b_ld_base = W_pack + static_cast<size_t>(bx * 2 + b_ld_half) * num_k16 * 512;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 bp) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0][a_col_off0])      = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 32][a_col_off1]) = a1;
    uint32_t u[8];
    unpack_u8x4_mma(bp.x, u[0], u[1]);
    unpack_u8x4_mma(bp.y, u[2], u[3]);
    unpack_u8x4_mma(bp.z, u[4], u[5]);
    unpack_u8x4_mma(bp.w, u[6], u[7]);
    __half* dst = &smem.tile.sB[stg][b_ld_kh][b_ld_row][0];
    *reinterpret_cast<uint4*>(dst + ((b_ld_k8 + 0) ^ b_ld_sw) * 8) = make_uint4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<uint4*>(dst + ((b_ld_k8 + 1) ^ b_ld_sw) * 8) = make_uint4(u[4], u[5], u[6], u[7]);
  };

  float c0[8] = {}, c1[8] = {};
  const int m_r0 = wm * 16 + b_in_q;
  const int n_r0 = wn * 32 + b_local_r;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b  = swiz32_w8(n_r0);

  store_stage(0,
      a_ok0 ? __ldg(X4 + a_ptr0) : z4, a_ok1 ? __ldg(X4 + a_ptr1) : z4,
      __ldcs(reinterpret_cast<const uint4*>(b_ld_base + static_cast<size_t>(b_ld_k16) * 512) + lane));
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb = z4;
    if (has_next) {
      const size_t ao = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_ptr0 + ao) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_ptr1 + ao) : z4;
      pb = __ldcs(reinterpret_cast<const uint4*>(b_ld_base + static_cast<size_t>(nks * 4 + b_ld_k16) * 512) + lane);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][n_r0][(kk ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c1, av1.x, av1.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
        MUSE_MMA_8N8K4(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      store_stage(cur, pa0, pa1, pb);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c64 = wn * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
  const int sc_base = bx * 64 + c64;
  const float sc0 = __half2float(__ldg(scales + sc_base + 0));
  const float sc1 = __half2float(__ldg(scales + sc_base + 1));
  const float sc4 = __half2float(__ldg(scales + sc_base + 4));
  const float sc5 = __half2float(__ldg(scales + sc_base + 5));
  auto store_acc = [&](const float acc[8], int mr_off) {
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 0]) = __floats2half2_rn(acc[0] * sc0, acc[1] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[re][c64 + 4]) = __floats2half2_rn(acc[4] * sc4, acc[5] * sc5);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 0]) = __floats2half2_rn(acc[2] * sc0, acc[3] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][c64 + 4]) = __floats2half2_rn(acc[6] * sc4, acc[7] * sc5);
  };
  store_acc(c0, wm * 16 + 0);
  store_acc(c1, wm * 16 + 8);
  __syncthreads();

  const int out_r0 = tid >> 2;  // 0..63
  const int out_c8 = tid & 3;   // 0..3 -> 32 cols
  const int gr = m_base + out_r0;
  if (gr < M) {
    const uint4 gv = *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]);
    const uint4 uv = *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][32 + out_c8 * 8]);
    const __half2* gh = reinterpret_cast<const __half2*>(&gv);
    const __half2* uh = reinterpret_cast<const __half2*>(&uv);
    __half2 res[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __half22float2(gh[j]);
      const float2 uf = __half22float2(uh[j]);
      res[j] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
    }
    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gr) * N_out + bx * 32 + out_c8 * 8) =
        *reinterpret_cast<const uint4*>(res);
  }
}


// ============================================================================
// 6b. Zero-SMEM, Zero-Barrier Volta HMMA FP16 Kernel (M=5..32, raw row-major W)
//     Direct __ldcs FP16 loads into mma.m8n8k4 + optional fused SiLU*Mul!
// ============================================================================

// W8A16 HMMA BM=32, BN=64, BK=64 (128 thr = 2x2 warps, 4 CTAs/SM, single weight read at M=17..32, STACK:0!)
template <bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(128, 4)
muse_w8_bm32_bn64_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N_w, int K,
    DirectPushCtx dp = {}) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][32][32];  //  8,192 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B
    } tile;
    __align__(16) __half sOut[32][64];        //  4,096 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..1 (M half)
  const int wn = warp & 1;     // 0..1 (N half: 0=cols 0..31/gate, 1=cols 32..63/up)
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 32;
  const int n_tiles = (N_w + 31) >> 5;
  const int nt0 = bx * 2;
  const int nt1 = bx * 2 + 1;
  const bool has_nt1 = (nt1 < n_tiles);
  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..15
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;
  const int a_k8 = a_xc & 3;
  const int a_sw = swiz32_w8(a_r0);
  const int a_col_off = (a_k8 ^ a_sw) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 16) < M;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const size_t a_ptr0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
  const size_t a_ptr1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 16) : 0) * k_u4 + a_xc;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_kh = warp >> 1;
  const int b_k8_base = (warp & 1) << 1;
  const uint8_t* b_pack0 = W_pack + static_cast<size_t>(nt0) * num_k16 * 512;
  const uint8_t* b_pack1 = W_pack + static_cast<size_t>(has_nt1 ? nt1 : nt0) * num_k16 * 512;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 bp0, uint4 bp1) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 16][a_col_off]) = a1;
    uint32_t u0[8], u1[8];
    unpack_u8x4_mma(bp0.x, u0[0], u0[1]); unpack_u8x4_mma(bp0.y, u0[2], u0[3]);
    unpack_u8x4_mma(bp0.z, u0[4], u0[5]); unpack_u8x4_mma(bp0.w, u0[6], u0[7]);
    unpack_u8x4_mma(bp1.x, u1[0], u1[1]); unpack_u8x4_mma(bp1.y, u1[2], u1[3]);
    unpack_u8x4_mma(bp1.z, u1[4], u1[5]); unpack_u8x4_mma(bp1.w, u1[6], u1[7]);
    __half* dst0 = &smem.tile.sB[stg][b_kh][b_row_smem][0];
    __half* dst1 = &smem.tile.sB[stg][b_kh][32 + b_row_smem][0];
    *reinterpret_cast<uint4*>(dst0 + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u0[0], u0[1], u0[2], u0[3]);
    *reinterpret_cast<uint4*>(dst0 + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u0[4], u0[5], u0[6], u0[7]);
    *reinterpret_cast<uint4*>(dst1 + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u1[0], u1[1], u1[2], u1[3]);
    *reinterpret_cast<uint4*>(dst1 + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u1[4], u1[5], u1[6], u1[7]);
  };

  float c0[8] = {}, c1[8] = {};
  const int m_r0 = wm * 16 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);
  const int b_read_row = wn * 32 + b_row_smem;

  store_stage(0,
      a_ok0 ? __ldg(X4 + a_ptr0) : z4,
      a_ok1 ? __ldg(X4 + a_ptr1) : z4,
      __ldcs(reinterpret_cast<const uint4*>(b_pack0 + static_cast<size_t>(warp) * 512) + lane),
      has_nt1 ? __ldcs(reinterpret_cast<const uint4*>(b_pack1 + static_cast<size_t>(warp) * 512) + lane) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb0 = z4, pb1 = z4;
    if (has_next) {
      const size_t ao = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_ptr0 + ao) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_ptr1 + ao) : z4;
      const size_t bo = static_cast<size_t>(nks * 4 + warp) * 512;
      pb0 = __ldcs(reinterpret_cast<const uint4*>(b_pack0 + bo) + lane);
      pb1 = has_nt1 ? __ldcs(reinterpret_cast<const uint4*>(b_pack1 + bo) + lane) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][b_read_row][(kk ^ b_sw) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c1, av1.x, av1.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
        MUSE_MMA_8N8K4(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      store_stage(cur, pa0, pa1, pb0, pb1);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int col_s = wn * 32 + c32;
  const int sc_base = bx * 64 + col_s;
  const float sc0 = (sc_base + 0 < N_w) ? __half2float(__ldg(scales + sc_base + 0)) : 0.0f;
  const float sc1 = (sc_base + 1 < N_w) ? __half2float(__ldg(scales + sc_base + 1)) : 0.0f;
  const float sc4 = (sc_base + 4 < N_w) ? __half2float(__ldg(scales + sc_base + 4)) : 0.0f;
  const float sc5 = (sc_base + 5 < N_w) ? __half2float(__ldg(scales + sc_base + 5)) : 0.0f;
  auto store_acc = [&](const float acc[8], int mr_off) {
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    *reinterpret_cast<__half2*>(&smem.sOut[re][col_s + 0]) = __floats2half2_rn(acc[0] * sc0, acc[1] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[re][col_s + 4]) = __floats2half2_rn(acc[4] * sc4, acc[5] * sc5);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][col_s + 0]) = __floats2half2_rn(acc[2] * sc0, acc[3] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][col_s + 4]) = __floats2half2_rn(acc[6] * sc4, acc[7] * sc5);
  };
  store_acc(c0, wm * 16 + 0);
  store_acc(c1, wm * 16 + 8);
  __syncthreads();

  if constexpr (!FUSE_SILU_MUL) {
    const int out_r = tid >> 3;  // 0..15
    const int out_c8 = tid & 7;  // 0..7 (64 cols!)
    const int gc = bx * 64 + out_c8 * 8;
    if (gc + 8 <= N_w) {
      if constexpr (DIRECT_PUSH) {
        const uint32_t epoch = __ldg(dp.d_epoch);
        const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
        const size_t n_u4 = static_cast<size_t>(N_w >> 3);
        const size_t c_u4 = static_cast<size_t>(gc >> 3);
        if (m_base + out_r < M) {
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r) * n_u4 + c_u4,
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
        if (m_base + out_r + 16 < M) {
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(m_base + out_r + 16) * n_u4 + c_u4,
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r + 16][out_c8 * 8]), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
      } else {
        if (m_base + out_r < M) {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
        }
        if (m_base + out_r + 16 < M) {
          *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r + 16) * N_w + gc) =
              *reinterpret_cast<const uint4*>(&smem.sOut[out_r + 16][out_c8 * 8]);
        }
      }
    } else if (gc < N_w) {
      for (int d = 0; d < 8 && gc + d < N_w; ++d) {
        if (m_base + out_r < M)
          Y[static_cast<size_t>(m_base + out_r) * N_w + gc + d] = smem.sOut[out_r][out_c8 * 8 + d];
        if (m_base + out_r + 16 < M)
          Y[static_cast<size_t>(m_base + out_r + 16) * N_w + gc + d] = smem.sOut[out_r + 16][out_c8 * 8 + d];
      }
    }
  } else {
    const int N_out = N_w >> 1;
    const int out_r = tid >> 2;  // 0..31
    const int out_c8 = tid & 3;  // 0..3 (32 cols!)
    const int gc = bx * 32 + out_c8 * 8;
    if (m_base + out_r < M && gc + 8 <= N_out) {
      const uint4 gu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
      const uint4 uu = *reinterpret_cast<const uint4*>(&smem.sOut[out_r][32 + out_c8 * 8]);
      const __half2* gh = reinterpret_cast<const __half2*>(&gu);
      const __half2* uh = reinterpret_cast<const __half2*>(&uu);
      __half2 res[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 gf = __half22float2(gh[i]);
        const float2 uf = __half22float2(uh[i]);
        res[i] = __floats2half2_rn(fast_silu(gf.x) * uf.x, fast_silu(gf.y) * uf.y);
      }
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N_out + gc) =
          *reinterpret_cast<const uint4*>(res);
    }
  }
}


// W8A16 HMMA BM=32, BN=32, BK=64 (128 thr = 4 warps x 8 M-rows, 16 KB SMEM, 6 CTAs/SM, STACK:0!)
// Ideal for narrow-N matrices like qkvg (N=2304 -> 72x2 = 144 CTAs at M=64 instead of 72!).
__global__ void __launch_bounds__(128, 6)
muse_w8_bm32_bn32_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N, int K) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][32][32];  // 8,192 B
      __align__(16) __half sB[2][2][32][32];  // 8,192 B
    } tile;
    __align__(16) __half sOut[32][32];        // 2,048 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3 -> 8 M-rows each
  const int lane = tid & 31;
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 32;
  const int n_base = bx * 32;
  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..15
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;
  const int a_k8 = a_xc & 3;
  const int a_sw = swiz32_w8(a_r0);
  const int a_col_off = (a_k8 ^ a_sw) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 16) < M;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const size_t a_ptr0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
  const size_t a_ptr1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 16) : 0) * k_u4 + a_xc;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_kh = warp >> 1;
  const int b_k8_base = (warp & 1) << 1;
  const uint8_t* b_pack_base = W_pack + static_cast<size_t>(bx) * num_k16 * 512;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 bp) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 16][a_col_off]) = a1;
    uint32_t u[8];
    unpack_u8x4_mma(bp.x, u[0], u[1]); unpack_u8x4_mma(bp.y, u[2], u[3]);
    unpack_u8x4_mma(bp.z, u[4], u[5]); unpack_u8x4_mma(bp.w, u[6], u[7]);
    __half* dst = &smem.tile.sB[stg][b_kh][b_row_smem][0];
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u[4], u[5], u[6], u[7]);
  };

  float c0[8] = {};
  const int m_r0 = warp * 8 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);

  store_stage(0,
      a_ok0 ? __ldg(X4 + a_ptr0) : z4,
      a_ok1 ? __ldg(X4 + a_ptr1) : z4,
      __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(warp) * 512) + lane));
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb = z4;
    if (has_next) {
      const size_t ao = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_ptr0 + ao) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_ptr1 + ao) : z4;
      pb = __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(nks * 4 + warp) * 512) + lane);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][b_row_smem][(kk ^ b_sw) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      store_stage(cur, pa0, pa1, pb);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const float sc0 = (n_base + c32 + 0 < N) ? __half2float(__ldg(scales + n_base + c32 + 0)) : 0.0f;
  const float sc1 = (n_base + c32 + 1 < N) ? __half2float(__ldg(scales + n_base + c32 + 1)) : 0.0f;
  const float sc4 = (n_base + c32 + 4 < N) ? __half2float(__ldg(scales + n_base + c32 + 4)) : 0.0f;
  const float sc5 = (n_base + c32 + 5 < N) ? __half2float(__ldg(scales + n_base + c32 + 5)) : 0.0f;
  const int re = warp * 8 + r_e;
  const int ro = warp * 8 + r_o;
  *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 0]) = __floats2half2_rn(c0[0] * sc0, c0[1] * sc1);
  *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 4]) = __floats2half2_rn(c0[4] * sc4, c0[5] * sc5);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 0]) = __floats2half2_rn(c0[2] * sc0, c0[3] * sc1);
  *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 4]) = __floats2half2_rn(c0[6] * sc4, c0[7] * sc5);
  __syncthreads();

  const int out_r = tid >> 2;  // 0..31
  const int out_c8 = tid & 3;  // 0..3 (32 cols!)
  const int gc = n_base + out_c8 * 8;
  if (m_base + out_r < M) {
    if (gc + 8 <= N) {
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r) * N + gc) =
          *reinterpret_cast<const uint4*>(&smem.sOut[out_r][out_c8 * 8]);
    } else if (gc < N) {
      for (int d = 0; d < 8 && gc + d < N; ++d)
        Y[static_cast<size_t>(m_base + out_r) * N + gc + d] = smem.sOut[out_r][out_c8 * 8 + d];
    }
  }
}

// W8A16 HMMA BM=64, BN=64, BK=64 non-fused (256 thr = 4x2 warps, 3 CTAs/SM, 2x X reuse, STACK:0!)
__global__ void __launch_bounds__(256, 3)
muse_w8_bm64_bn64_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N, int K) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B
    } tile;
    __align__(16) __half sOut[64][64];        //  8,192 B
  };
  __shared__ SmemBuf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..3
  const int wn = warp & 1;     // 0..1
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 64;
  const int n_tiles = (N + 31) >> 5;
  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..31
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;
  const int a_k8 = a_xc & 3;
  const int a_sw = swiz32_w8(a_r0);
  const int a_col_off = (a_k8 ^ a_sw) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 32) < M;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const size_t a_ptr0 = static_cast<size_t>(a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
  const size_t a_ptr1 = static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_nt_sel = warp >> 2;  // 0 or 1
  const int b_k16 = warp & 3;      // 0..3
  const int b_kh = b_k16 >> 1;
  const int b_k8_base = (b_k16 & 1) << 1;
  const int b_nt = bx * 2 + b_nt_sel;
  const bool b_ok = (b_nt < n_tiles);
  const uint8_t* b_pack_base = W_pack + static_cast<size_t>(b_ok ? b_nt : bx * 2) * num_k16 * 512;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 bp) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 32][a_col_off]) = a1;
    uint32_t u[8];
    unpack_u8x4_mma(bp.x, u[0], u[1]); unpack_u8x4_mma(bp.y, u[2], u[3]);
    unpack_u8x4_mma(bp.z, u[4], u[5]); unpack_u8x4_mma(bp.w, u[6], u[7]);
    __half* dst = &smem.tile.sB[stg][b_kh][b_nt_sel * 32 + b_row_smem][0];
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u[4], u[5], u[6], u[7]);
  };

  float c0[8] = {}, c1[8] = {};
  const int m_r0 = wm * 16 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);
  const int b_read_row = wn * 32 + b_row_smem;

  store_stage(0,
      a_ok0 ? __ldg(X4 + a_ptr0) : z4,
      a_ok1 ? __ldg(X4 + a_ptr1) : z4,
      b_ok ? __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(b_k16) * 512) + lane) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb = z4;
    if (has_next) {
      const size_t ao = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_ptr0 + ao) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_ptr1 + ao) : z4;
      pb = b_ok ? __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(nks * 4 + b_k16) * 512) + lane) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][b_read_row][(kk ^ b_sw) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(kk ^ sw_a0) * 8]);
        MUSE_MMA_8N8K4(c0, av0.x, av0.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c1, av1.x, av1.y, bv.x, bv.y);
        MUSE_MMA_8N8K4(c0, av0.z, av0.w, bv.z, bv.w);
        MUSE_MMA_8N8K4(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      cur ^= 1;
      store_stage(cur, pa0, pa1, pb);
      __syncthreads();
    }
  }
  __syncthreads();

  const int r_e = ((lane & 16) >> 2) | (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int col_s = wn * 32 + c32;
  const int sc_base = bx * 64 + col_s;
  const float sc0 = (sc_base + 0 < N) ? __half2float(__ldg(scales + sc_base + 0)) : 0.0f;
  const float sc1 = (sc_base + 1 < N) ? __half2float(__ldg(scales + sc_base + 1)) : 0.0f;
  const float sc4 = (sc_base + 4 < N) ? __half2float(__ldg(scales + sc_base + 4)) : 0.0f;
  const float sc5 = (sc_base + 5 < N) ? __half2float(__ldg(scales + sc_base + 5)) : 0.0f;
  auto store_acc = [&](const float acc[8], int mr_off) {
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    *reinterpret_cast<__half2*>(&smem.sOut[re][col_s + 0]) = __floats2half2_rn(acc[0] * sc0, acc[1] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[re][col_s + 4]) = __floats2half2_rn(acc[4] * sc4, acc[5] * sc5);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][col_s + 0]) = __floats2half2_rn(acc[2] * sc0, acc[3] * sc1);
    *reinterpret_cast<__half2*>(&smem.sOut[ro][col_s + 4]) = __floats2half2_rn(acc[6] * sc4, acc[7] * sc5);
  };
  store_acc(c0, wm * 16 + 0);
  store_acc(c1, wm * 16 + 8);
  __syncthreads();

  const int out_r0 = tid >> 3;  // 0..31
  const int out_c8 = tid & 7;   // 0..7
  const int gc = bx * 64 + out_c8 * 8;
  if (gc + 8 <= N) {
    if (m_base + out_r0 < M) {
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0) * N + gc) =
          *reinterpret_cast<const uint4*>(&smem.sOut[out_r0][out_c8 * 8]);
    }
    if (m_base + out_r0 + 32 < M) {
      *reinterpret_cast<uint4*>(Y + static_cast<size_t>(m_base + out_r0 + 32) * N + gc) =
          *reinterpret_cast<const uint4*>(&smem.sOut[out_r0 + 32][out_c8 * 8]);
    }
  } else if (gc < N) {
    for (int d = 0; d < 8 && gc + d < N; ++d) {
      if (m_base + out_r0 < M)
        Y[static_cast<size_t>(m_base + out_r0) * N + gc + d] = smem.sOut[out_r0][out_c8 * 8 + d];
      if (m_base + out_r0 + 32 < M)
        Y[static_cast<size_t>(m_base + out_r0 + 32) * N + gc + d] = smem.sOut[out_r0 + 32][out_c8 * 8 + d];
    }
  }
}

template <int MB, int WK, bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(WK * 32, 4)
muse_fp16_nobarrier_hmma_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N_out, int K,
    DirectPushCtx dp = {}) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = 32;
  constexpr int NTHREADS = WK * 32;

  const int nt = static_cast<int>(blockIdx.x);
  const int m_block = static_cast<int>(blockIdx.y);
  const int m_base = m_block * M_TILE;
  const int tid = static_cast<int>(threadIdx.x);
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int local_n = qp * 8 + r;
  const int num_k16 = K >> 4;

  const __half* x_ptrs[MB];
  bool x_ok[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int mr = m_base + mb * 8 + r;
    x_ok[mb] = (mr < M);
    x_ptrs[mb] = X + static_cast<size_t>(x_ok[mb] ? mr : 0) * K;
  }

  if constexpr (!FUSE_SILU_MUL) {
    const int w_row = nt * 32 + local_n;
    const bool w_ok = (w_row < N_out);
    const __half* w_ptr = W + static_cast<size_t>(w_ok ? w_row : 0) * K;

    float c[MB][8];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k16 = wk; k16 < num_k16; k16 += WK) {
      const int k_off = k16 << 4;
      const uint4 b01 = w_ok ? __ldcs(reinterpret_cast<const uint4*>(w_ptr + k_off)) : z4;
      const uint4 b23 = w_ok ? __ldcs(reinterpret_cast<const uint4*>(w_ptr + k_off + 8)) : z4;
      const uint32_t* B0 = reinterpret_cast<const uint32_t*>(&b01);
      const uint32_t* B1 = reinterpret_cast<const uint32_t*>(&b23);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : z4;
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : z4;
        const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
        const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
        MUSE_MMA_8N8K4(c[mb], A0[0], A0[1], B0[0], B0[1]);
        MUSE_MMA_8N8K4(c[mb], A0[2], A0[3], B0[2], B0[3]);
        MUSE_MMA_8N8K4(c[mb], A1[0], A1[1], B1[0], B1[1]);
        MUSE_MMA_8N8K4(c[mb], A1[2], A1[3], B1[2], B1[3]);
      }
    }

    __shared__ float sRed[WK][M_TILE][N_TILE + 1];
    const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_row1 = c_row0 + 2;
    const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = c[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = c[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = c[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = c[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = c[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = c[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = c[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = c[mb][7];
    }
    __syncthreads();

    if constexpr (DIRECT_PUSH) {
      constexpr int TILE_U4 = M_TILE * 4;
      const uint32_t epoch = __ldg(dp.d_epoch);
      const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
      const size_t n_u4 = static_cast<size_t>(N_out >> 3);
      for (int e = tid; e < TILE_U4; e += NTHREADS) {
        const int mr = e >> 2;
        const int c8 = e & 3;
        const int gr = m_base + mr;
        const int gc = nt * 32 + c8 * 8;
        if (gr < M && gc + 8 <= N_out) {
          __half2 h2[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int w = 0; w < WK; ++w) {
              s0 += sRed[w][mr][c8 * 8 + p * 2 + 0];
              s1 += sRed[w][mr][c8 * 8 + p * 2 + 1];
            }
            h2[p] = __floats2half2_rn(s0, s1);
          }
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(gr) * n_u4 + static_cast<size_t>(gc >> 3),
              *reinterpret_cast<const uint4*>(h2), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
      }
    } else {
      constexpr int TILE_ELEMS = M_TILE * N_TILE;
      for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
        const int mr = e >> 5;
        const int nc = e & 31;
        const int gr = m_base + mr;
        const int gc = nt * 32 + nc;
        if (gr < M && gc < N_out) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
          Y[static_cast<size_t>(gr) * N_out + gc] = __float2half_rn(sum);
        }
      }
    }
  } else {
    // Interleaved [gate32, up32]: compute gate & up sharing X loads, fuse SiLU*Mul!
    const __half* wg_ptr = W + static_cast<size_t>(nt * 64 + local_n) * K;
    const __half* wu_ptr = W + static_cast<size_t>(nt * 64 + 32 + local_n) * K;
    float cg[MB][8], cu[MB][8];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) { cg[mb][i] = 0.0f; cu[mb][i] = 0.0f; }

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k16 = wk; k16 < num_k16; k16 += WK) {
      const int k_off = k16 << 4;
      const uint4 bg01 = __ldcs(reinterpret_cast<const uint4*>(wg_ptr + k_off));
      const uint4 bg23 = __ldcs(reinterpret_cast<const uint4*>(wg_ptr + k_off + 8));
      const uint4 bu01 = __ldcs(reinterpret_cast<const uint4*>(wu_ptr + k_off));
      const uint4 bu23 = __ldcs(reinterpret_cast<const uint4*>(wu_ptr + k_off + 8));
      const uint32_t* BG0 = reinterpret_cast<const uint32_t*>(&bg01);
      const uint32_t* BG1 = reinterpret_cast<const uint32_t*>(&bg23);
      const uint32_t* BU0 = reinterpret_cast<const uint32_t*>(&bu01);
      const uint32_t* BU1 = reinterpret_cast<const uint32_t*>(&bu23);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : z4;
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : z4;
        const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
        const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
        MUSE_MMA_8N8K4(cg[mb], A0[0], A0[1], BG0[0], BG0[1]);
        MUSE_MMA_8N8K4(cg[mb], A0[2], A0[3], BG0[2], BG0[3]);
        MUSE_MMA_8N8K4(cg[mb], A1[0], A1[1], BG1[0], BG1[1]);
        MUSE_MMA_8N8K4(cg[mb], A1[2], A1[3], BG1[2], BG1[3]);
        MUSE_MMA_8N8K4(cu[mb], A0[0], A0[1], BU0[0], BU0[1]);
        MUSE_MMA_8N8K4(cu[mb], A0[2], A0[3], BU0[2], BU0[3]);
        MUSE_MMA_8N8K4(cu[mb], A1[0], A1[1], BU1[0], BU1[1]);
        MUSE_MMA_8N8K4(cu[mb], A1[2], A1[3], BU1[2], BU1[3]);
      }
    }

    __shared__ float sRed[WK][M_TILE][N_TILE + 1];
    __shared__ float sGate[M_TILE][N_TILE];
    const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_row1 = c_row0 + 2;
    const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = cg[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = cg[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = cg[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = cg[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = cg[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = cg[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = cg[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = cg[mb][7];
    }
    __syncthreads();
    constexpr int TILE_ELEMS = M_TILE * N_TILE;
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
      sGate[mr][nc] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = cu[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = cu[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = cu[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = cu[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = cu[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = cu[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = cu[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = cu[mb][7];
    }
    __syncthreads();
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      const int gr = m_base + mr;
      const int gc = nt * 32 + nc;
      if (gr < M && gc < N_out) {
        float sum_u = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum_u += sRed[w][mr][nc];
        Y[static_cast<size_t>(gr) * N_out + gc] = __float2half_rn(fast_silu(sGate[mr][nc]) * sum_u);
      }
    }
  }
}

// ============================================================================
// 7b. Zero-SMEM, Zero-Barrier Volta HMMA W8A16 Kernel (M=2..32, MMA-packed W)
//     Direct __ldcs W_pack -> unpack_u8x4_mma -> mma.m8n8k4 + optional SiLU*Mul!
// ============================================================================
template <int MB, int WK, bool FUSE_SILU_MUL, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(WK * 32, 4)
muse_w8_nobarrier_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ Y,
    int M, int N_out, int K,
    DirectPushCtx dp = {}) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = 32;
  constexpr int NTHREADS = WK * 32;

  const int nt = static_cast<int>(blockIdx.x);
  const int m_block = static_cast<int>(blockIdx.y);
  const int m_base = m_block * M_TILE;
  const int tid = static_cast<int>(threadIdx.x);
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int num_k16 = K >> 4;

  const __half* x_ptrs[MB];
  bool x_ok[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int mr = m_base + mb * 8 + r;
    x_ok[mb] = (mr < M);
    x_ptrs[mb] = X + static_cast<size_t>(x_ok[mb] ? mr : 0) * K;
  }

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (!FUSE_SILU_MUL) {
    const uint8_t* W_base = W_pack + static_cast<size_t>(nt) * num_k16 * 512;
    float c[MB][8];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

    int k16 = wk;
    if (k16 < num_k16) {
      uint4 pw = __ldcs(reinterpret_cast<const uint4*>(W_base + static_cast<size_t>(k16) * 512) + lane);
      for (; k16 < num_k16; k16 += WK) {
        const int nxt = k16 + WK;
        uint4 nw;
        if (nxt < num_k16) {
          nw = __ldcs(reinterpret_cast<const uint4*>(W_base + static_cast<size_t>(nxt) * 512) + lane);
        }
        const int k_off = k16 << 4;
        uint32_t b[8];
        unpack_u8x4_mma(pw.x, b[0], b[1]);
        unpack_u8x4_mma(pw.y, b[2], b[3]);
        unpack_u8x4_mma(pw.z, b[4], b[5]);
        unpack_u8x4_mma(pw.w, b[6], b[7]);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : z4;
          const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : z4;
          const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
          const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
          MUSE_MMA_8N8K4(c[mb], A0[0], A0[1], b[0], b[1]);
          MUSE_MMA_8N8K4(c[mb], A0[2], A0[3], b[2], b[3]);
          MUSE_MMA_8N8K4(c[mb], A1[0], A1[1], b[4], b[5]);
          MUSE_MMA_8N8K4(c[mb], A1[2], A1[3], b[6], b[7]);
        }
        pw = nw;
      }
    }

    __shared__ float sRed[WK][M_TILE][N_TILE + 1];
    const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_row1 = c_row0 + 2;
    const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = c[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = c[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = c[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = c[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = c[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = c[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = c[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = c[mb][7];
    }
    __syncthreads();

    if constexpr (DIRECT_PUSH) {
      constexpr int TILE_U4 = M_TILE * 4;
      const uint32_t epoch = __ldg(dp.d_epoch);
      const size_t epoch_off = static_cast<size_t>(epoch) * dp.epoch_stride;
      const size_t n_u4 = static_cast<size_t>(N_out >> 3);
      for (int e = tid; e < TILE_U4; e += NTHREADS) {
        const int mr = e >> 2;
        const int c8 = e & 3;
        const int gr = m_base + mr;
        const int gc = nt * 32 + c8 * 8;
        if (gr < M && gc + 8 <= N_out) {
          const uint4 scu = __ldg(reinterpret_cast<const uint4*>(scales + gc));
          const __half2* sch = reinterpret_cast<const __half2*>(&scu);
          __half2 h2[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int w = 0; w < WK; ++w) {
              s0 += sRed[w][mr][c8 * 8 + p * 2 + 0];
              s1 += sRed[w][mr][c8 * 8 + p * 2 + 1];
            }
            const float2 scf = __half22float2(sch[p]);
            h2[p] = __floats2half2_rn(s0 * scf.x, s1 * scf.y);
          }
          direct_push_write_u4(dp, epoch_off, static_cast<size_t>(gr) * n_u4 + static_cast<size_t>(gc >> 3),
              *reinterpret_cast<const uint4*>(h2), static_cast<int>(blockIdx.x) + static_cast<int>(threadIdx.x >> 5));
        }
      }
    } else {
      constexpr int TILE_ELEMS = M_TILE * N_TILE;
      for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
        const int mr = e >> 5;
        const int nc = e & 31;
        const int gr = m_base + mr;
        const int gc = nt * 32 + nc;
        if (gr < M && gc < N_out) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
          Y[static_cast<size_t>(gr) * N_out + gc] = __float2half_rn(sum * __half2float(__ldg(scales + gc)));
        }
      }
    }
  } else {
    const uint8_t* Wg_base = W_pack + static_cast<size_t>(nt * 2) * num_k16 * 512;
    const uint8_t* Wu_base = W_pack + static_cast<size_t>(nt * 2 + 1) * num_k16 * 512;
    float cg[MB][8], cu[MB][8];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) { cg[mb][i] = 0.0f; cu[mb][i] = 0.0f; }

    for (int k16 = wk; k16 < num_k16; k16 += WK) {
      const uint4 pwg = __ldcs(reinterpret_cast<const uint4*>(Wg_base + static_cast<size_t>(k16) * 512) + lane);
      const uint4 pwu = __ldcs(reinterpret_cast<const uint4*>(Wu_base + static_cast<size_t>(k16) * 512) + lane);
      const int k_off = k16 << 4;
      uint32_t bg[8], bu[8];
      unpack_u8x4_mma(pwg.x, bg[0], bg[1]);
      unpack_u8x4_mma(pwg.y, bg[2], bg[3]);
      unpack_u8x4_mma(pwg.z, bg[4], bg[5]);
      unpack_u8x4_mma(pwg.w, bg[6], bg[7]);
      unpack_u8x4_mma(pwu.x, bu[0], bu[1]);
      unpack_u8x4_mma(pwu.y, bu[2], bu[3]);
      unpack_u8x4_mma(pwu.z, bu[4], bu[5]);
      unpack_u8x4_mma(pwu.w, bu[6], bu[7]);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : z4;
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : z4;
        const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
        const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
        MUSE_MMA_8N8K4(cg[mb], A0[0], A0[1], bg[0], bg[1]);
        MUSE_MMA_8N8K4(cg[mb], A0[2], A0[3], bg[2], bg[3]);
        MUSE_MMA_8N8K4(cg[mb], A1[0], A1[1], bg[4], bg[5]);
        MUSE_MMA_8N8K4(cg[mb], A1[2], A1[3], bg[6], bg[7]);
        MUSE_MMA_8N8K4(cu[mb], A0[0], A0[1], bu[0], bu[1]);
        MUSE_MMA_8N8K4(cu[mb], A0[2], A0[3], bu[2], bu[3]);
        MUSE_MMA_8N8K4(cu[mb], A1[0], A1[1], bu[4], bu[5]);
        MUSE_MMA_8N8K4(cu[mb], A1[2], A1[3], bu[6], bu[7]);
      }
    }

    __shared__ float sRed[WK][M_TILE][N_TILE + 1];
    __shared__ float sGate[M_TILE][N_TILE];
    const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_row1 = c_row0 + 2;
    const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = cg[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = cg[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = cg[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = cg[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = cg[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = cg[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = cg[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = cg[mb][7];
    }
    __syncthreads();
    constexpr int TILE_ELEMS = M_TILE * N_TILE;
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
      sGate[mr][nc] = sum * __half2float(__ldg(scales + nt * 64 + nc));
    }
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int ro = mb * 8;
      sRed[wk][ro + c_row0][c_col0 + 0] = cu[mb][0];
      sRed[wk][ro + c_row0][c_col0 + 1] = cu[mb][1];
      sRed[wk][ro + c_row1][c_col0 + 0] = cu[mb][2];
      sRed[wk][ro + c_row1][c_col0 + 1] = cu[mb][3];
      sRed[wk][ro + c_row0][c_col0 + 4] = cu[mb][4];
      sRed[wk][ro + c_row0][c_col0 + 5] = cu[mb][5];
      sRed[wk][ro + c_row1][c_col0 + 4] = cu[mb][6];
      sRed[wk][ro + c_row1][c_col0 + 5] = cu[mb][7];
    }
    __syncthreads();
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      const int gr = m_base + mr;
      const int gc = nt * 32 + nc;
      if (gr < M && gc < N_out) {
        float sum_u = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum_u += sRed[w][mr][nc];
        const float u_val = sum_u * __half2float(__ldg(scales + nt * 64 + 32 + nc));
        Y[static_cast<size_t>(gr) * N_out + gc] = __float2half_rn(fast_silu(sGate[mr][nc]) * u_val);
      }
    }
  }
}

template <typename Fn>
static inline void ensure_max_smem_carveout(Fn kernel, cudaStream_t stream, bool* flag_arr) {
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !flag_arr[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      flag_arr[dev] = true;
    }
  }
}

// ============================================================================
// C++ PyTorch Entrypoints
// ============================================================================
void embed_norm_input_ln_f16(
    torch::Tensor residual,
    c10::optional<torch::Tensor> hidden_out_opt,
    c10::optional<torch::Tensor> input_ln_w_opt,
    bool do_embed_norm,
    double eps) {
  c10::cuda::CUDAGuard guard(residual.device());
  const int M = static_cast<int>(residual.size(0));
  const int H = static_cast<int>(residual.size(1));
  TORCH_CHECK(H <= 8192 && (H & 7) == 0, "embed_norm_input_ln_f16 requires H <= 8192 and H%8==0");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  __half* res_ptr = reinterpret_cast<__half*>(residual.data_ptr());
  __half* out_ptr = hidden_out_opt.has_value() ? reinterpret_cast<__half*>(hidden_out_opt->data_ptr()) : nullptr;
  const __half* w_ptr = input_ln_w_opt.has_value() ? reinterpret_cast<const __half*>(input_ln_w_opt->data_ptr()) : nullptr;
  const bool do_ln = (out_ptr != nullptr && w_ptr != nullptr);
  if (do_embed_norm && do_ln) {
    muse_embed_norm_input_ln_f16_kernel<true, true><<<M, 512, 0, stream>>>(res_ptr, out_ptr, w_ptr, M, H, static_cast<float>(eps));
  } else if (do_embed_norm) {
    muse_embed_norm_input_ln_f16_kernel<true, false><<<M, 512, 0, stream>>>(res_ptr, nullptr, nullptr, M, H, static_cast<float>(eps));
  } else if (do_ln) {
    muse_embed_norm_input_ln_f16_kernel<false, true><<<M, 512, 0, stream>>>(res_ptr, out_ptr, w_ptr, M, H, static_cast<float>(eps));
  }
}

void sandwich_norm_f16(
    torch::Tensor x_in,
    torch::Tensor residual,
    torch::Tensor hidden_out,
    torch::Tensor post_w,
    torch::Tensor next_w,
    double post_eps,
    double next_eps,
    bool next_gemma) {
  c10::cuda::CUDAGuard guard(x_in.device());
  const int M = static_cast<int>(x_in.size(0));
  const int H = static_cast<int>(x_in.size(1));
  TORCH_CHECK(H <= 8192 && (H & 7) == 0);
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (next_gemma) {
    muse_sandwich_norm_f16_kernel<true><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(x_in.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        M, H, static_cast<float>(post_eps), static_cast<float>(next_eps));
  } else {
    muse_sandwich_norm_f16_kernel<false><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(x_in.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        M, H, static_cast<float>(post_eps), static_cast<float>(next_eps));
  }
}

void qk_norm_rope_kv_write_strided(
    torch::Tensor qkvg,
    torch::Tensor q_out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor out_cache_loc,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    c10::optional<torch::Tensor> full_to_swa_map_opt,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    bool use_rope,
    bool kv_is_fp8,
    double eps) {
  c10::cuda::CUDAGuard guard(qkvg.device());
  const int M = static_cast<int>(qkvg.size(0));
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int total_warps = M * static_cast<int>(num_q_heads + num_kv_heads);
  const int grid = (total_warps + 3) / 4;
  const int64_t* swa_map = full_to_swa_map_opt.has_value()
      ? full_to_swa_map_opt->data_ptr<int64_t>() : nullptr;
  const __half* qkvg_p = reinterpret_cast<const __half*>(qkvg.data_ptr());
  __half* q_p = reinterpret_cast<__half*>(q_out.data_ptr());
  void* kc_p = k_cache.data_ptr();
  void* vc_p = v_cache.data_ptr();
  const int64_t* loc_p = out_cache_loc.data_ptr<int64_t>();
  const int64_t* pos_p = positions.data_ptr<int64_t>();
  const float* cs_p = cos_sin_cache.data_ptr<float>();
  const float eps_f = static_cast<float>(eps);

  if (use_rope && kv_is_fp8) {
    muse_qk_norm_rope_kv_write_strided_kernel<true, true><<<grid, 128, 0, stream>>>(
        qkvg_p, q_p, kc_p, vc_p, loc_p, pos_p, cs_p, swa_map, M, num_q_heads, num_kv_heads, eps_f);
  } else if (use_rope && !kv_is_fp8) {
    muse_qk_norm_rope_kv_write_strided_kernel<true, false><<<grid, 128, 0, stream>>>(
        qkvg_p, q_p, kc_p, vc_p, loc_p, pos_p, cs_p, swa_map, M, num_q_heads, num_kv_heads, eps_f);
  } else if (!use_rope && kv_is_fp8) {
    muse_qk_norm_rope_kv_write_strided_kernel<false, true><<<grid, 128, 0, stream>>>(
        qkvg_p, q_p, kc_p, vc_p, loc_p, pos_p, cs_p, swa_map, M, num_q_heads, num_kv_heads, eps_f);
  } else {
    muse_qk_norm_rope_kv_write_strided_kernel<false, false><<<grid, 128, 0, stream>>>(
        qkvg_p, q_p, kc_p, vc_p, loc_p, pos_p, cs_p, swa_map, M, num_q_heads, num_kv_heads, eps_f);
  }
}

void paged_decode_gated_attn(
    torch::Tensor q,
    torch::Tensor qkvg,
    torch::Tensor out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor req_to_token,
    torch::Tensor req_pool_indices,
    torch::Tensor seq_lens,
    c10::optional<torch::Tensor> full_to_swa_map_opt,
    torch::Tensor split_o,
    torch::Tensor split_m,
    torch::Tensor split_l,
    int64_t num_splits,
    int64_t sliding_window,
    double softmax_scale,
    bool kv_is_fp8) {
  c10::cuda::CUDAGuard guard(q.device());
  const int B = static_cast<int>(q.size(0));
  if (B <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int req_stride = static_cast<int>(req_to_token.stride(0));
  const int qkvg_stride = static_cast<int>(qkvg.stride(0));
  const int ns = static_cast<int>(num_splits);
  const int sw = static_cast<int>(sliding_window);
  const float sc = static_cast<float>(softmax_scale);
  const int64_t* swa_map = full_to_swa_map_opt.has_value()
      ? full_to_swa_map_opt->data_ptr<int64_t>() : nullptr;

  const __half* q_p = reinterpret_cast<const __half*>(q.data_ptr());
  const __half* qkvg_p = reinterpret_cast<const __half*>(qkvg.data_ptr());
  __half* out_p = reinterpret_cast<__half*>(out.data_ptr());
  float* so_p = split_o.data_ptr<float>();
  float* sm_p = split_m.data_ptr<float>();
  float* sl_p = split_l.data_ptr<float>();
  const void* kc_p = k_cache.data_ptr();
  const void* vc_p = v_cache.data_ptr();
  const int32_t* r2t_p = req_to_token.data_ptr<int32_t>();
  const int64_t* rpi_p = req_pool_indices.data_ptr<int64_t>();
  const int32_t* slen_p = seq_lens.data_ptr<int32_t>();

  static bool attn_c[4][8] = {};
  if (ns <= 1) {
    if (kv_is_fp8) {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<true, false>, stream, attn_c[0]);
      muse_paged_decode_gated_kernel<true, false><<<B, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, slen_p, swa_map,
          req_stride, qkvg_stride, 1, sw, sc);
    } else {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<false, false>, stream, attn_c[1]);
      muse_paged_decode_gated_kernel<false, false><<<B, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, slen_p, swa_map,
          req_stride, qkvg_stride, 1, sw, sc);
    }
  } else {
    dim3 grid(B, ns);
    if (kv_is_fp8) {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<true, true>, stream, attn_c[2]);
      muse_paged_decode_gated_kernel<true, true><<<grid, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, slen_p, swa_map,
          req_stride, qkvg_stride, ns, sw, sc);
    } else {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<false, true>, stream, attn_c[3]);
      muse_paged_decode_gated_kernel<false, true><<<grid, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, slen_p, swa_map,
          req_stride, qkvg_stride, ns, sw, sc);
    }
    muse_paged_decode_gated_reduce_kernel<<<B, 256, 0, stream>>>(
        so_p, sm_p, sl_p, qkvg_p, out_p, ns, qkvg_stride);
  }
}

void paged_verify_gated_attn(
    torch::Tensor q,
    torch::Tensor qkvg,
    torch::Tensor out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor req_to_token,
    torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens,
    torch::Tensor out_cache_loc,
    c10::optional<torch::Tensor> full_to_swa_map_opt,
    torch::Tensor split_o,
    torch::Tensor split_m,
    torch::Tensor split_l,
    int64_t q_len,
    int64_t num_splits,
    int64_t sliding_window,
    double softmax_scale,
    bool kv_is_fp8) {
  c10::cuda::CUDAGuard guard(q.device());
  const int total_rows = static_cast<int>(q.size(0));
  if (total_rows <= 0 || q_len <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int req_stride = static_cast<int>(req_to_token.stride(0));
  const int qkvg_stride = static_cast<int>(qkvg.stride(0));
  const int ns = static_cast<int>(num_splits);
  const int sw = static_cast<int>(sliding_window);
  const int ql = static_cast<int>(q_len);
  const float sc = static_cast<float>(softmax_scale);
  const int64_t* swa_map = full_to_swa_map_opt.has_value()
      ? full_to_swa_map_opt->data_ptr<int64_t>() : nullptr;

  const __half* q_p = reinterpret_cast<const __half*>(q.data_ptr());
  const __half* qkvg_p = reinterpret_cast<const __half*>(qkvg.data_ptr());
  __half* out_p = reinterpret_cast<__half*>(out.data_ptr());
  float* so_p = split_o.data_ptr<float>();
  float* sm_p = split_m.data_ptr<float>();
  float* sl_p = split_l.data_ptr<float>();
  const void* kc_p = k_cache.data_ptr();
  const void* vc_p = v_cache.data_ptr();
  const int32_t* r2t_p = req_to_token.data_ptr<int32_t>();
  const int64_t* rpi_p = req_pool_indices.data_ptr<int64_t>();
  const int32_t* plen_p = prefix_lens.data_ptr<int32_t>();
  const int64_t* ocl_p = out_cache_loc.data_ptr<int64_t>();

  static bool ver_c[4][8] = {};
  static bool sh_c[4][8] = {};
  const bool use_shared_kv = (ql >= 2 && ql <= 16 && (total_rows % ql == 0));
  if (use_shared_kv) {
    const int bs = total_rows / ql;
    if (ns <= 1) {
      if (kv_is_fp8) {
        ensure_max_smem_carveout(muse_paged_verify_shared_kv_kernel<true, false>, stream, sh_c[0]);
        muse_paged_verify_shared_kv_kernel<true, false><<<bs * ((ql + 7) >> 3), 256, 0, stream>>>(
            q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
            req_stride, qkvg_stride, 1, sw, sc, ocl_p, ql);
      } else {
        ensure_max_smem_carveout(muse_paged_verify_shared_kv_kernel<false, false>, stream, sh_c[1]);
        muse_paged_verify_shared_kv_kernel<false, false><<<bs * ((ql + 7) >> 3), 256, 0, stream>>>(
            q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
            req_stride, qkvg_stride, 1, sw, sc, ocl_p, ql);
      }
    } else {
      dim3 grid(bs * ((ql + 7) >> 3), ns);
      if (kv_is_fp8) {
        ensure_max_smem_carveout(muse_paged_verify_shared_kv_kernel<true, true>, stream, sh_c[2]);
        muse_paged_verify_shared_kv_kernel<true, true><<<grid, 256, 0, stream>>>(
            q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
            req_stride, qkvg_stride, ns, sw, sc, ocl_p, ql);
      } else {
        ensure_max_smem_carveout(muse_paged_verify_shared_kv_kernel<false, true>, stream, sh_c[3]);
        muse_paged_verify_shared_kv_kernel<false, true><<<grid, 256, 0, stream>>>(
            q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
            req_stride, qkvg_stride, ns, sw, sc, ocl_p, ql);
      }
      muse_paged_decode_gated_reduce_kernel<<<total_rows, 256, 0, stream>>>(
          so_p, sm_p, sl_p, qkvg_p, out_p, ns, qkvg_stride);
    }
    return;
  }
  if (ns <= 1) {
    if (kv_is_fp8) {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<true, false, true>, stream, ver_c[0]);
      muse_paged_decode_gated_kernel<true, false, true><<<total_rows, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
          req_stride, qkvg_stride, 1, sw, sc, ocl_p, ql);
    } else {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<false, false, true>, stream, ver_c[1]);
      muse_paged_decode_gated_kernel<false, false, true><<<total_rows, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
          req_stride, qkvg_stride, 1, sw, sc, ocl_p, ql);
    }
  } else {
    dim3 grid(total_rows, ns);
    if (kv_is_fp8) {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<true, true, true>, stream, ver_c[2]);
      muse_paged_decode_gated_kernel<true, true, true><<<grid, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
          req_stride, qkvg_stride, ns, sw, sc, ocl_p, ql);
    } else {
      ensure_max_smem_carveout(muse_paged_decode_gated_kernel<false, true, true>, stream, ver_c[3]);
      muse_paged_decode_gated_kernel<false, true, true><<<grid, 256, 0, stream>>>(
          q_p, qkvg_p, out_p, so_p, sm_p, sl_p, kc_p, vc_p, r2t_p, rpi_p, plen_p, swa_map,
          req_stride, qkvg_stride, ns, sw, sc, ocl_p, ql);
    }
    muse_paged_decode_gated_reduce_kernel<<<total_rows, 256, 0, stream>>>(
        so_p, sm_p, sl_p, qkvg_p, out_p, ns, qkvg_stride);
  }
}

void sigmoid_mul_strided_f16(torch::Tensor attn_out, torch::Tensor qkvg) {
  c10::cuda::CUDAGuard guard(attn_out.device());
  const int M = static_cast<int>(attn_out.size(0));
  const int q_dim = static_cast<int>(attn_out.size(1));
  const int qkvg_stride = static_cast<int>(qkvg.stride(0));
  if (M <= 0) return;
  const int total_u4 = M * (q_dim >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  muse_sigmoid_mul_strided_f16_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<__half*>(attn_out.data_ptr()),
      reinterpret_cast<const __half*>(qkvg.data_ptr()),
      M, q_dim, qkvg_stride);
}

void silu_mul_interleaved32_f16(torch::Tensor gate_up, torch::Tensor out) {
  c10::cuda::CUDAGuard guard(gate_up.device());
  const int M = static_cast<int>(out.size(0));
  const int inter = static_cast<int>(out.size(1));
  if (M <= 0) return;
  const int total_u4 = M * (inter >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  muse_silu_mul_interleaved32_f16_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(gate_up.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()), M, inter);
}

void set_nv2_push_ptrs(
    int64_t dev_id,
    int64_t self_ptr,
    int64_t p1_ptr,
    int64_t p2_ptr,
    int64_t p3_ptr,
    int64_t d_epoch_ptr,
    int64_t epoch_stride) {
  TORCH_CHECK(dev_id >= 0 && dev_id < 8, "invalid dev_id");
  auto& dp = g_dp_ctx[dev_id];
  dp.self_base = reinterpret_cast<uint8_t*>(self_ptr);
  dp.p1_base = reinterpret_cast<uint8_t*>(p1_ptr);
  dp.p2_base = reinterpret_cast<uint8_t*>(p2_ptr);
  dp.p3_base = reinterpret_cast<uint8_t*>(p3_ptr);
  dp.d_epoch = reinterpret_cast<const uint32_t*>(d_epoch_ptr);
  dp.epoch_stride = static_cast<size_t>(epoch_stride);
}

void fp16_decode_linear(
    torch::Tensor x, torch::Tensor w, torch::Tensor y, bool fuse_silu_mul, bool direct_push) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N_w = static_cast<int>(w.size(0));
  const int N_out = fuse_silu_mul ? (N_w >> 1) : N_w;
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr());
  const __half* wp = reinterpret_cast<const __half*>(w.data_ptr());
  __half* yp = direct_push ? nullptr : reinterpret_cast<__half*>(y.data_ptr());
  const DirectPushCtx dp = direct_push ? g_dp_ctx[x.device().index()] : DirectPushCtx{};
  [[maybe_unused]] const bool use_wk8 = (N_out <= 4096) && (K >= 2048);

  if (M <= 4) {
    if (direct_push && !fuse_silu_mul) {
      const int grid = (N_out + 7) >> 3;
      if (M == 1) muse_fp16_gemv_direct_push_kernel<1><<<grid, 256, 0, stream>>>(xp, wp, dp, N_out, K);
      else if (M == 2) muse_fp16_gemv_direct_push_kernel<2><<<grid, 256, 0, stream>>>(xp, wp, dp, N_out, K);
      else if (M == 3) muse_fp16_gemv_direct_push_kernel<3><<<grid, 256, 0, stream>>>(xp, wp, dp, N_out, K);
      else muse_fp16_gemv_direct_push_kernel<4><<<grid, 256, 0, stream>>>(xp, wp, dp, N_out, K);
      return;
    }
    const int grid = (N_out + 3) / 4;
    if (!fuse_silu_mul) {
      if (M == 1) muse_fp16_gemv_kernel<1, false><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else if (M == 2) muse_fp16_gemv_kernel<2, false><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else if (M == 3) muse_fp16_gemv_kernel<3, false><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else muse_fp16_gemv_kernel<4, false><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
    } else {
      if (M == 1) muse_fp16_gemv_kernel<1, true><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else if (M == 2) muse_fp16_gemv_kernel<2, true><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else if (M == 3) muse_fp16_gemv_kernel<3, true><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
      else muse_fp16_gemv_kernel<4, true><<<grid, 128, 0, stream>>>(xp, wp, yp, N_out, K);
    }
    return;
  }

  if (M <= 8) {
    if (direct_push && !fuse_silu_mul) {
      muse_fp16_gemv_dyn_direct_push_kernel<8><<<(N_out + 7) / 8, 256, 0, stream>>>(xp, wp, dp, M, N_out, K);
    } else if (!fuse_silu_mul) {
      muse_fp16_gemv_dyn_kernel<8, false><<<(N_out + 3) / 4, 128, 0, stream>>>(xp, wp, yp, M, N_out, K);
    } else {
      muse_fp16_gemv_dyn_kernel<8, true><<<(N_out + 3) / 4, 128, 0, stream>>>(xp, wp, yp, M, N_out, K);
    }
    return;
  }
  static bool f16_32_0[8] = {}, f16_32_dp[8] = {}, f16_32_1[8] = {};
  if (M <= 16) {
    const int n_blocks = fuse_silu_mul ? ((N_out + 15) / 16) : ((N_w + 31) / 32);
    dim3 grid(n_blocks, (M + 15) / 16);
    if (direct_push && !fuse_silu_mul) {
      ensure_max_smem_carveout(muse_fp16_hmma_bm16_bn32_bk64_kernel<false, true>, stream, f16_32_dp);
      muse_fp16_hmma_bm16_bn32_bk64_kernel<false, true><<<grid, 64, 0, stream>>>(xp, wp, yp, M, N_w, K, dp);
    } else if (!fuse_silu_mul) {
      ensure_max_smem_carveout(muse_fp16_hmma_bm16_bn32_bk64_kernel<false, false>, stream, f16_32_0);
      muse_fp16_hmma_bm16_bn32_bk64_kernel<false, false><<<grid, 64, 0, stream>>>(xp, wp, yp, M, N_w, K);
    } else {
      ensure_max_smem_carveout(muse_fp16_hmma_bm16_bn32_bk64_kernel<true, false>, stream, f16_32_1);
      muse_fp16_hmma_bm16_bn32_bk64_kernel<true, false><<<grid, 64, 0, stream>>>(xp, wp, yp, M, N_w, K);
    }
    return;
  }

  static bool f16_c0[8] = {}, f16_c0_dp[8] = {}, f16_c1[8] = {};
  dim3 grid((N_w + 63) / 64, (M + 63) / 64);
  if (direct_push && !fuse_silu_mul) {
    ensure_max_smem_carveout(muse_fp16_hmma_bm64_bn64_bk64_kernel<false, true>, stream, f16_c0_dp);
    muse_fp16_hmma_bm64_bn64_bk64_kernel<false, true><<<grid, 256, 0, stream>>>(xp, wp, yp, M, N_w, K, dp);
  } else if (!fuse_silu_mul) {
    ensure_max_smem_carveout(muse_fp16_hmma_bm64_bn64_bk64_kernel<false, false>, stream, f16_c0);
    muse_fp16_hmma_bm64_bn64_bk64_kernel<false, false><<<grid, 256, 0, stream>>>(xp, wp, yp, M, N_w, K);
  } else {
    ensure_max_smem_carveout(muse_fp16_hmma_bm64_bn64_bk64_kernel<true, false>, stream, f16_c1);
    muse_fp16_hmma_bm64_bn64_bk64_kernel<true, false><<<grid, 256, 0, stream>>>(xp, wp, yp, M, N_w, K);
  }
}

torch::Tensor pack_w8_mma(torch::Tensor w_u8) {
  c10::cuda::CUDAGuard guard(w_u8.device());
  const int N = static_cast<int>(w_u8.size(0));
  const int K = static_cast<int>(w_u8.size(1));
  TORCH_CHECK((K & 63) == 0, "pack_w8_mma requires K % 64 == 0");
  const int N_pad = ((N + 31) >> 5) << 5;
  auto out = torch::empty({N_pad / 32, K / 16, 32, 16}, w_u8.options());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(N_pad / 32, K / 16);
  muse_pack_w8_mma_kernel<<<grid, 32, 0, stream>>>(
      w_u8.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), N, K);
  return out;
}

void dequant_packed_u8(torch::Tensor w_pack, torch::Tensor scales, torch::Tensor w_out) {
  c10::cuda::CUDAGuard guard(w_pack.device());
  const int N = static_cast<int>(w_out.size(0));
  const int K = static_cast<int>(w_out.size(1));
  const int n_tiles = (N + 31) >> 5;
  const int num_k16 = K >> 4;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(n_tiles, (num_k16 + 7) / 8);
  muse_dequant_packed_u8_kernel<<<grid, 256, 0, stream>>>(
      w_pack.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr()),
      reinterpret_cast<__half*>(w_out.data_ptr()), N, K);
}

namespace {
bool try_launch_w8_rows_sm70(
    const __half* xp, const uint8_t* wp, const __half* sp, __half* yp,
    const DirectPushCtx& dp, bool fuse_silu_mul, bool direct_push,
    int M, int N_out, int K, int dev, cudaStream_t stream);
}  // namespace

void w8a16_decode_linear(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor scales,
    torch::Tensor y, int64_t N_w, bool fuse_silu_mul, bool direct_push) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int Nw = static_cast<int>(N_w);
  const int N_out = fuse_silu_mul ? (Nw >> 1) : Nw;
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr());
  const uint8_t* wp = w_pack.data_ptr<uint8_t>();
  const __half* sp = reinterpret_cast<const __half*>(scales.data_ptr());
  __half* yp = direct_push ? nullptr : reinterpret_cast<__half*>(y.data_ptr());
  const DirectPushCtx dp = direct_push ? g_dp_ctx[x.device().index()] : DirectPushCtx{};
  [[maybe_unused]] const bool use_wk8 = (N_out <= 4096) && (K >= 2048);

  if (M == 1) {
    const int grid = (N_out + 31) >> 5;
    if (direct_push && !fuse_silu_mul) {
      muse_w8_packed_gemv_kernel<1, 4, false, true><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, N_out, K, dp);
    } else if (!fuse_silu_mul) {
      muse_w8_packed_gemv_kernel<1, 4, false, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, N_out, K);
    } else {
      muse_w8_packed_gemv_kernel<1, 4, true, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, N_out, K);
    }
    return;
  }
  if (M <= 8) {
    dim3 grid((N_out + 31) >> 5, 1);
    if (direct_push && !fuse_silu_mul) {
      muse_w8_nobarrier_hmma_kernel<1, 4, false, true><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K, dp);
    } else if (!fuse_silu_mul) {
      if (use_wk8) muse_w8_nobarrier_hmma_kernel<1, 8, false, false><<<grid, 256, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
      else muse_w8_nobarrier_hmma_kernel<1, 4, false, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
    } else {
      muse_w8_nobarrier_hmma_kernel<1, 4, true, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
    }
    return;
  }
  if (M >= 9 && M <= 192) {
    if (try_launch_w8_rows_sm70(xp, wp, sp, yp, dp, fuse_silu_mul, direct_push,
                                M, N_out, K, static_cast<int>(x.device().index()), stream)) {
      return;
    }
  }
  if (M <= 16) {
    dim3 grid((N_out + 31) >> 5, 1);
    if (direct_push && !fuse_silu_mul) {
      muse_w8_nobarrier_hmma_kernel<2, 4, false, true><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K, dp);
    } else if (!fuse_silu_mul) {
      if (use_wk8) muse_w8_nobarrier_hmma_kernel<2, 8, false, false><<<grid, 256, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
      else muse_w8_nobarrier_hmma_kernel<2, 4, false, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
    } else {
      muse_w8_nobarrier_hmma_kernel<2, 4, true, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
    }
    return;
  }
  static bool w8_c32_0[8] = {}, w8_c32_0_dp[8] = {}, w8_c32_1[8] = {};
  static bool w8_c64_32[8] = {}, w8_c64_64[8] = {}, w8_c64_s[8] = {};
  if (M <= 32) {
    if (!fuse_silu_mul && Nw < 4096) {
      dim3 grid((N_out + 31) >> 5, (M + 15) / 16);
      muse_w8_nobarrier_hmma_kernel<2, 8, false, false><<<grid, 256, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
    } else if (!fuse_silu_mul) {
      dim3 grid((Nw + 63) >> 6, (M + 31) >> 5);
      if (direct_push) {
        ensure_max_smem_carveout(muse_w8_bm32_bn64_hmma_kernel<false, true>, stream, w8_c32_0_dp);
        muse_w8_bm32_bn64_hmma_kernel<false, true><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K, dp);
      } else {
        ensure_max_smem_carveout(muse_w8_bm32_bn64_hmma_kernel<false, false>, stream, w8_c32_0);
        muse_w8_bm32_bn64_hmma_kernel<false, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K);
      }
    } else {
      ensure_max_smem_carveout(muse_w8_bm32_bn64_hmma_kernel<true, false>, stream, w8_c32_1);
      dim3 grid((N_out + 31) >> 5, (M + 31) >> 5);
      muse_w8_bm32_bn64_hmma_kernel<true, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K);
    }
    return;
  }
  if (!fuse_silu_mul) {
    if (Nw >= 16384 && !direct_push) {
      ensure_max_smem_carveout(muse_w8_bm64_bn64_hmma_kernel, stream, w8_c64_64);
      dim3 grid((Nw + 63) >> 6, (M + 63) >> 6);
      muse_w8_bm64_bn64_hmma_kernel<<<grid, 256, 0, stream>>>(xp, wp, sp, yp, M, Nw, K);
    } else if (Nw < 4096 && !direct_push) {
      ensure_max_smem_carveout(muse_w8_bm64_bn32_hmma_kernel<false>, stream, w8_c64_32);
      dim3 grid((Nw + 31) >> 5, (M + 63) >> 6);
      muse_w8_bm64_bn32_hmma_kernel<false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K);
    } else if (direct_push) {
      // For o/down (N=6656): BM32xBN64 grid=(104,2)=208 CTAs gives 2x X reuse + 2.6 waves!
      ensure_max_smem_carveout(muse_w8_bm32_bn64_hmma_kernel<false, true>, stream, w8_c32_0_dp);
      dim3 grid((Nw + 63) >> 6, (M + 31) >> 5);
      muse_w8_bm32_bn64_hmma_kernel<false, true><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K, dp);
    } else {
      ensure_max_smem_carveout(muse_w8_bm32_bn64_hmma_kernel<false, false>, stream, w8_c32_0);
      dim3 grid((Nw + 63) >> 6, (M + 31) >> 5);
      muse_w8_bm32_bn64_hmma_kernel<false, false><<<grid, 128, 0, stream>>>(xp, wp, sp, yp, M, Nw, K);
    }
  } else {
    ensure_max_smem_carveout(muse_w8_bm64_bn64_silu_mul_kernel, stream, w8_c64_s);
    dim3 grid((N_out + 31) >> 5, (M + 63) >> 6);
    muse_w8_bm64_bn64_silu_mul_kernel<<<grid, 256, 0, stream>>>(xp, wp, sp, yp, M, N_out, K);
  }
}

void w8a16_bm64_bn32_bench(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor scales,
    torch::Tensor y, int64_t N_w) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int Nw = static_cast<int>(N_w);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  static bool c[8] = {};
  ensure_max_smem_carveout(muse_w8_bm64_bn32_hmma_kernel<false>, stream, c);
  dim3 grid((Nw + 31) >> 5, (M + 63) >> 6);
  muse_w8_bm64_bn32_hmma_kernel<false><<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      w_pack.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr()),
      reinterpret_cast<__half*>(y.data_ptr()), M, Nw, K);
}


void dflash_draft_attn(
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
    torch::Tensor out,
    int64_t max_ext_len,
    double sm_scale,
    int64_t window,
    bool is_causal,
    double out_scale) {
  c10::cuda::CUDAGuard guard(q.device());
  const int tokens = static_cast<int>(q.size(0));
  if (tokens == 0) return;
  const int heads = static_cast<int>(q.size(1));
  const int kv_heads = static_cast<int>(k_buf.size(1));
  const int group = heads / kv_heads;
  const int batch = static_cast<int>(qo_indptr.size(0)) - 1;
  const int splits = static_cast<int>(mid_o.size(2));
  const int q_tiles = max(1, (static_cast<int>(max_ext_len) + 7) >> 3);
  const bool qo_is_i64 = (qo_indptr.scalar_type() == torch::kInt64);
  const bool kv_ind_is_i64 = (kv_indptr.scalar_type() == torch::kInt64);
  const bool kv_idx_is_i64 = (kv_indices.scalar_type() == torch::kInt64);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  dim3 grid1(splits, batch * kv_heads, q_tiles);
  if (is_causal) {
    dflash_draft_attn_stage1_kernel<true><<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const __half*>(k_ext.data_ptr()),
        reinterpret_cast<const __half*>(v_ext.data_ptr()),
        reinterpret_cast<const __half*>(k_buf.data_ptr()),
        reinterpret_cast<const __half*>(v_buf.data_ptr()),
        mid_o.data_ptr<float>(),
        mid_ml.data_ptr<float>(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        qo_is_i64, kv_ind_is_i64, kv_idx_is_i64,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        heads, kv_heads, group, splits, static_cast<int>(window), static_cast<float>(sm_scale));
  } else {
    dflash_draft_attn_stage1_kernel<false><<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const __half*>(k_ext.data_ptr()),
        reinterpret_cast<const __half*>(v_ext.data_ptr()),
        reinterpret_cast<const __half*>(k_buf.data_ptr()),
        reinterpret_cast<const __half*>(v_buf.data_ptr()),
        mid_o.data_ptr<float>(),
        mid_ml.data_ptr<float>(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        qo_is_i64, kv_ind_is_i64, kv_idx_is_i64,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1),
        heads, kv_heads, group, splits, static_cast<int>(window), static_cast<float>(sm_scale));
  }

  dim3 grid2(heads, tokens);
  dflash_draft_attn_reduce_kernel<<<grid2, 128, 0, stream>>>(
      mid_o.data_ptr<float>(),
      mid_ml.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr()),
      out.stride(0), out.stride(1),
      heads, splits, static_cast<float>(out_scale));
}



// ============================================================================
// 8. Stage 1: Transposed [K, N] W8A16 Dequant + Cached cuBLASLt(OP_N, OP_N)
//    Selects Volta SM70 s884gemm (algo_id=21, tile_id=24=256x128, ~108 TFLOPs
//    vs ~63-70 TFLOPs for PyTorch TN torch.mm). 0 spills.
// ============================================================================
__global__ void __launch_bounds__(128, 8)
muse_dequant_packed_u8_kn_kernel(
    const uint4* __restrict__ W_pack,
    const __half* __restrict__ scales,
    __half* __restrict__ W_kn,
    int N_off, int N_count, int ld_n, int K) {
  __shared__ __align__(16) uint32_t smem_u32[16][64];

  constexpr int kGroupsPerCta = 2;
  const int groups_k16 = K >> 4;
  const int g_start = static_cast<int>(blockIdx.y) * kGroupsPerCta;
  const int n_tiles = N_count >> 5;
  const int local_tile_base = static_cast<int>(blockIdx.x) * 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_tile = local_tile_base + warp;
  const bool tile_ok = (local_tile < n_tiles);
  const int tile = (N_off >> 5) + local_tile;

  const int r = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int is_odd = r & 1;
  const int col_pair_swz = (warp * 16 + (r >> 1)) ^ (is_odd << 4);

  const int c_u4 = tid & 15;
  const int r0 = tid >> 4;
  const int c_u4_swz = c_u4 ^ ((r0 & 1) << 2);
  const int local_col = local_tile_base * 32 + c_u4 * 8;
  const bool col_ok = (local_col < N_count);

  const int row = N_off + local_tile * 32 + r;
  const uint4* code_base = W_pack + static_cast<size_t>(tile) * groups_k16 * 32u + lane;
  const __half2 sc = (tile_ok && (local_tile * 32 + r) < N_count)
                         ? __half2half2(__ldg(scales + row))
                         : __float2half2_rn(0.0f);
  __half* out_base = W_kn + local_col;

  uint4 q_cur{};
  if (tile_ok && g_start < groups_k16) {
    q_cur = __ldcs(code_base + static_cast<size_t>(g_start) * 32u);
  }

#pragma unroll
  for (int gi = 0; gi < kGroupsPerCta; ++gi) {
    const int group = g_start + gi;
    if (group >= groups_k16) break;

    uint4 q_nxt{};
    if (gi + 1 < kGroupsPerCta && tile_ok && (group + 1) < groups_k16) {
      q_nxt = __ldcs(code_base + static_cast<size_t>(group + 1) * 32u);
    }

    if (tile_ok) {
      auto store_pair = [&](int j, __half2 h) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
        const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
        const uint32_t packed = (is_odd == 0) ? __byte_perm(u, peer, 0x5410u)
                                              : __byte_perm(peer, u, 0x7632u);
        smem_u32[is_odd + j * 2][col_pair_swz] = packed;
      };
      uint32_t u[8];
      unpack_u8x4_mma(q_cur.x, u[0], u[1]);
      unpack_u8x4_mma(q_cur.y, u[2], u[3]);
      unpack_u8x4_mma(q_cur.z, u[4], u[5]);
      unpack_u8x4_mma(q_cur.w, u[6], u[7]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&u[j]), sc);
        store_pair(j, hv);
      }
    }
    __syncthreads();

    if (col_ok) {
      const int k0 = group * 16 + r0;
      const int k1 = k0 + 8;
      const uint4 v0 = *reinterpret_cast<const uint4*>(&smem_u32[r0][c_u4_swz * 4]);
      const uint4 v1 = *reinterpret_cast<const uint4*>(&smem_u32[r0 + 8][c_u4_swz * 4]);
      if (k0 < K) {
        *reinterpret_cast<uint4*>(out_base + static_cast<size_t>(k0) * ld_n) = v0;
      }
      if (k1 < K) {
        *reinterpret_cast<uint4*>(out_base + static_cast<size_t>(k1) * ld_n) = v1;
      }
    }
    if (gi + 1 < kGroupsPerCta) {
      q_cur = q_nxt;
      __syncthreads();
    }
  }
}

namespace {
struct MuseLtNnKey {
  int32_t m_lt, n_lt, k_lt, lda, ldb, ldc;
  bool operator==(const MuseLtNnKey& o) const {
    return m_lt == o.m_lt && n_lt == o.n_lt && k_lt == o.k_lt &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};
struct MuseLtNnKeyHash {
  size_t operator()(const MuseLtNnKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.m_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.n_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.k_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.lda);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldb);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.ldc);
    return h;
  }
};
struct MuseLtNnPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr;
  cublasLtMatrixLayout_t lay_b = nullptr;
  cublasLtMatrixLayout_t lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool has_algo = false;
};
struct MuseLtNnDev {
  std::mutex mu;
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  std::unordered_map<MuseLtNnKey, MuseLtNnPlan, MuseLtNnKeyHash> plans;
};
MuseLtNnDev g_muse_lt_nn[16];

MuseLtNnPlan build_muse_lt_nn_plan(cublasLtHandle_t lt, size_t ws_bytes,
                                   int32_t m_lt, int32_t n_lt, int32_t k_lt,
                                   int32_t lda, int32_t ldb, int32_t ldc) {
  MuseLtNnPlan plan{};
  cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t op_n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n));
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
  cublasLtMatrixLayoutCreate(&plan.lay_a, CUDA_R_16F, static_cast<uint64_t>(m_lt), static_cast<uint64_t>(k_lt), lda);
  cublasLtMatrixLayoutCreate(&plan.lay_b, CUDA_R_16F, static_cast<uint64_t>(k_lt), static_cast<uint64_t>(n_lt), ldb);
  cublasLtMatrixLayoutCreate(&plan.lay_c, CUDA_R_16F, static_cast<uint64_t>(m_lt), static_cast<uint64_t>(n_lt), ldc);

  // Volta SM70 s884gemm id=21, tile_id=24 (256x128) -> ~108 TFLOPs!
  static constexpr int kTilesBig[4] = {24, 20, 18, 17};
  static constexpr int kTilesMid[4] = {20, 17, 18, 24};
  static constexpr int kTilesSmall[4] = {18, 17, 20, 24};
  const int* order = (m_lt >= 256 && n_lt >= 128) ? kTilesBig
                     : ((n_lt >= 128) ? kTilesMid : kTilesSmall);
  for (int ti = 0; ti < 4; ++ti) {
    cublasLtMatmulAlgo_t cand{};
    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                               CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21, &cand) != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    const uint32_t tile_u32 = static_cast<uint32_t>(order[ti]);
    const int32_t sk_one = 1;
    const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_u32, sizeof(tile_u32));
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk_one, sizeof(sk_one));
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_none, sizeof(red_none));
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                plan.lay_c, plan.lay_c, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
      plan.algo = cand;
      plan.has_algo = true;
      break;
    }
  }
  return plan;
}
}  // namespace

void dequant_packed_u8_kn(
    torch::Tensor w_pack, torch::Tensor scales, torch::Tensor w_kn,
    int64_t n_off, int64_t n_count) {
  c10::cuda::CUDAGuard guard(w_pack.device());
  const int K = static_cast<int>(w_kn.size(0));
  const int ld_n = static_cast<int>(w_kn.size(1));
  const int nc = static_cast<int>(n_count);
  const int no = static_cast<int>(n_off);
  TORCH_CHECK((nc & 31) == 0 && (no & 31) == 0 && (K & 15) == 0,
              "dequant_packed_u8_kn requires N_off/N_count % 32 == 0 and K % 16 == 0");
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int n_tiles = nc >> 5;
  const int k_groups = K >> 4;
  dim3 grid((n_tiles + 3) >> 2, (k_groups + 1) >> 1);
  muse_dequant_packed_u8_kn_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(w_pack.data_ptr<uint8_t>()),
      reinterpret_cast<const __half*>(scales.data_ptr()),
      reinterpret_cast<__half*>(w_kn.data_ptr()),
      no, nc, ld_n, K);
}

void cublaslt_matmul_nn_f16(
    torch::Tensor x, torch::Tensor w_kn, torch::Tensor out) {
  c10::cuda::CUDAGuard guard(x.device());
  const int dev = static_cast<int>(x.device().index());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w_kn.size(1));
  const int lda = static_cast<int>(w_kn.stride(0));
  const int ldb = static_cast<int>(x.stride(0));
  const int ldc = static_cast<int>(out.stride(0));
  if (M <= 0 || N <= 0 || K <= 0) return;

  auto& st = g_muse_lt_nn[dev & 15];
  MuseLtNnPlan plan{};
  bool transient = false;
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  const MuseLtNnKey key{N, M, K, lda, ldb, ldc};
  {
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.lt == nullptr) {
      TORCH_CHECK(cublasLtCreate(&st.lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
      st.ws_bytes = 32ULL * 1024ULL * 1024ULL;
      if (cudaMalloc(&st.ws, st.ws_bytes) != cudaSuccess) {
        st.ws = nullptr;
        st.ws_bytes = 0;
      }
    }
    lt = st.lt;
    ws = st.ws;
    ws_bytes = st.ws_bytes;
    auto it = st.plans.find(key);
    if (it != st.plans.end()) {
      plan = it->second;
    } else if (st.plans.size() < 512u) {
      plan = build_muse_lt_nn_plan(lt, ws_bytes, N, M, K, lda, ldb, ldc);
      st.plans.emplace(key, plan);
    } else {
      transient = true;
    }
  }
  if (transient) {
    plan = build_muse_lt_nn_plan(lt, ws_bytes, N, M, K, lda, ldb, ldc);
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  cublasStatus_t status = cublasLtMatmul(
      lt, plan.op_desc, &alpha,
      w_kn.data_ptr(), plan.lay_a,
      x.data_ptr(), plan.lay_b,
      &beta,
      out.data_ptr(), plan.lay_c,
      out.data_ptr(), plan.lay_c,
      plan.has_algo ? &plan.algo : nullptr, ws, ws_bytes, stream);
  if (status != CUBLAS_STATUS_SUCCESS && plan.has_algo) {
    status = cublasLtMatmul(
        lt, plan.op_desc, &alpha,
        w_kn.data_ptr(), plan.lay_a,
        x.data_ptr(), plan.lay_b,
        &beta,
        out.data_ptr(), plan.lay_c,
        out.data_ptr(), plan.lay_c,
        nullptr, ws, ws_bytes, stream);
  }
  if (transient) {
    if (plan.lay_c) cublasLtMatrixLayoutDestroy(plan.lay_c);
    if (plan.lay_b) cublasLtMatrixLayoutDestroy(plan.lay_b);
    if (plan.lay_a) cublasLtMatrixLayoutDestroy(plan.lay_a);
    if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
  }
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul(NN) failed: ", static_cast<int>(status));
}

// ============================================================================
// 9. Stage 2: Native Volta hmma.884 GQA-8 Direct-Paged Prefill Attention
//    BM=128 (16 tokens x 8 Q heads) x BN=96 KV keys, D=128, FP16 KV,
//    direct req_to_token (+ optional full_to_swa_map) -> ZERO gather copy!
//    Supports causal SWA-2048 & full attention + hybrid whole/split-K + optional
//    fused sigmoid(gate) epilogue. 0 spills.
// ============================================================================
namespace {

__device__ __forceinline__ float pf_fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ int32_t pf_swizzle_c4(int32_t row, int32_t c4) {
  const int32_t m = (row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) | ((row & 16) >> 2);
  return c4 ^ m;
}

__device__ __forceinline__ float pf_row_reduce_max_8(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
  return val;
}

__device__ __forceinline__ float pf_row_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
  return val;
}

struct PfMma8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
  __device__ __forceinline__ void zero() {
    v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f;
  }
  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  }
  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    v0 *= a_e; v1 *= a_e; v4 *= a_e; v5 *= a_e;
    v2 *= a_o; v3 *= a_o; v6 *= a_o; v7 *= a_o;
  }
  __device__ __forceinline__ void store_half_smem(
      __half* dst, int32_t stride, int32_t r_e, int32_t r_o, int32_t col_base,
      float inv_e, float inv_o) const {
    *reinterpret_cast<__half2*>(dst + r_e * stride + col_base + 0) = __floats2half2_rn(v0 * inv_e, v1 * inv_e);
    *reinterpret_cast<__half2*>(dst + r_e * stride + col_base + 4) = __floats2half2_rn(v4 * inv_e, v5 * inv_e);
    *reinterpret_cast<__half2*>(dst + r_o * stride + col_base + 0) = __floats2half2_rn(v2 * inv_o, v3 * inv_o);
    *reinterpret_cast<__half2*>(dst + r_o * stride + col_base + 4) = __floats2half2_rn(v6 * inv_o, v7 * inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(
      float* dst_e, float* dst_o, bool on_e, bool on_o, int32_t col_base) const {
    if (on_e) {
      *reinterpret_cast<float2*>(dst_e + col_base + 0) = make_float2(v0, v1);
      *reinterpret_cast<float2*>(dst_e + col_base + 4) = make_float2(v4, v5);
    }
    if (on_o) {
      *reinterpret_cast<float2*>(dst_o + col_base + 0) = make_float2(v2, v3);
      *reinterpret_cast<float2*>(dst_o + col_base + 4) = make_float2(v6, v7);
    }
  }
};

struct PfOAccum128 {
  PfMma8x32 t0, t1, t2, t3;
  __device__ __forceinline__ void zero() { t0.zero(); t1.zero(); t2.zero(); t3.zero(); }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o); t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o); t3.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_fp32_global(
      float* dst_e, float* dst_o, bool on_e, bool on_o, int32_t c0) const {
    t0.store_fp32_global(dst_e, dst_o, on_e, on_o, 0 + c0);
    t1.store_fp32_global(dst_e, dst_o, on_e, on_o, 32 + c0);
    t2.store_fp32_global(dst_e, dst_o, on_e, on_o, 64 + c0);
    t3.store_fp32_global(dst_e, dst_o, on_e, on_o, 96 + c0);
  }
};

__device__ __forceinline__ uint4 pf_mul_sigmoid_gate_u4(uint4 val, uint4 gate_v) {
  const __half2* vh = reinterpret_cast<const __half2*>(&val);
  const __half2* gh = reinterpret_cast<const __half2*>(&gate_v);
  uint32_t out_u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 vf = __half22float2(vh[i]);
    const float2 gf = __half22float2(gh[i]);
    const float sx = 1.0f / (1.0f + __expf(-gf.x));
    const float sy = 1.0f / (1.0f + __expf(-gf.y));
    const __half2 res = __floats2half2_rn(vf.x * sx, vf.y * sy);
    out_u[i] = *reinterpret_cast<const uint32_t*>(&res);
  }
  return make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
}

constexpr int32_t kPfD = 128;
constexpr int32_t kPfRows = 128;
constexpr int32_t kPfKeys = 96;
constexpr size_t kPfSmemBytes =
    (kPfRows * (kPfD + 8) + 2 * kPfKeys * kPfD + kPfRows * 40) * sizeof(__half) +
    2 * kPfKeys + 16;
static_assert(kPfSmemBytes <= 98304u, "SM70 allows 96 KiB SMEM");

__global__ __launch_bounds__(256, 1) void muse_paged_prefill_d128_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ qkvg,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ r2t_row,
    const int64_t* __restrict__ full_to_swa_map,
    float* __restrict__ o_partial,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    __half* __restrict__ output,
    int32_t q_len, int32_t kv_len, int32_t m_rows,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t qkvg_stride, int32_t q_dim,
    int32_t window, int32_t split_k, int32_t row0, int32_t part_rows,
    float scale_log2) {
  constexpr int32_t kNB = kPfKeys / 32;
  constexpr int32_t kPS = 40;
  constexpr int32_t kQS = kPfD + 8;
  constexpr int32_t kGroupRows = 64;
  constexpr int32_t kLdRows = 6;

  extern __shared__ __align__(16) unsigned char raw_smem[];
  __half* s_q = reinterpret_cast<__half*>(raw_smem);
  __half* s_k = s_q + kPfRows * kQS;
  __half* s_v = s_k + kPfKeys * kPfD;
  __half* s_p = s_v + kPfKeys * kPfD;
  uint8_t* s_valid = reinterpret_cast<uint8_t*>(s_p + kPfRows * kPS);
  int32_t* s_any_inv = reinterpret_cast<int32_t*>(s_valid + 2 * kPfKeys);

  // Longest causal tile first (LPT).
  const int32_t m_base =
      row0 + ((static_cast<int32_t>(gridDim.x) - 1 - static_cast<int32_t>(blockIdx.x)) << 7);
  if (m_base >= m_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t prefix_len = max(0, kv_len - q_len);

  auto row_hi_of = [&](int32_t row) -> int32_t {
    if (row >= m_rows) return 0;
    return min(kv_len, prefix_len + row / gqa_ratio + 1);
  };
  auto row_lo_of = [&](int32_t row) -> int32_t {
    return window > 0 ? max(0, prefix_len + row / gqa_ratio - window + 1) : 0;
  };
  const int32_t last_row = min(m_base + kPfRows - 1, m_rows - 1);
  const int32_t kv_from = (row_lo_of(row0) / kPfKeys) * kPfKeys;
  const int32_t kv_tiles = (kv_len - kv_from + kPfKeys - 1) / kPfKeys;
  const int32_t per_split = ((kv_tiles + split_k - 1) / split_k) * kPfKeys;
  const int32_t border = kv_from + static_cast<int32_t>(blockIdx.y) * per_split;
  const int32_t kv_lo = max(border, (row_lo_of(m_base) / kPfKeys) * kPfKeys);
  const int32_t kv_hi = min(row_hi_of(last_row), border + per_split);
  const int64_t part = static_cast<int64_t>(blockIdx.y) * part_rows + m_base - row0;
  if (kv_lo >= kv_hi) {
    if (split_k > 1 && tid < kPfRows && m_base + tid < m_rows) {
      m_partial[part + tid] = -FLT_MAX;
      l_partial[part + tid] = 0.0f;
    }
    return;
  }

#pragma unroll 1
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t g = tid + (i << 8);
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    const int32_t row = m_base + r;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (row < m_rows) {
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      raw = __ldg(reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(tok) * num_q_heads + qh) * kPfD + c8 * 8));
    }
    *reinterpret_cast<uint4*>(&s_q[r * kQS + c8 * 8]) = raw;
  }

  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t r_e0 = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t km = pf_swizzle_c4(k_row, 0);
  int32_t koff[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) koff[i] = (i ^ km) * 4;

  int32_t row_lo[4], row_hi[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t row = m_base + r_e0 + (i >> 1) * kGroupRows + (i & 1) * 2;
    row_lo[i] = row < m_rows ? row_lo_of(row) : 0;
    row_hi[i] = row < m_rows ? row_hi_of(row) : 0x7fffffff;
  }
  int32_t w_lo = max(max(row_lo[0], row_lo[1]), max(row_lo[2], row_lo[3]));
  int32_t w_hi = min(min(row_hi[0], row_hi[1]), min(row_hi[2], row_hi[3]));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_lo = max(w_lo, __shfl_xor_sync(0xFFFFFFFFu, w_lo, off));
    w_hi = min(w_hi, __shfl_xor_sync(0xFFFFFFFFu, w_hi, off));
  }

  PfOAccum128 o_acc0, o_acc1;
  o_acc0.zero();
  o_acc1.zero();
  float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int32_t lc8 = tid & 15;
  const int32_t lrow0 = tid >> 4;
  const int32_t m0 = pf_swizzle_c4(lrow0, 0);
  const int32_t st_col0 = (lc8 ^ (m0 >> 1)) * 8;
  const int32_t st_col1 = (lc8 ^ ((m0 >> 1) ^ 2)) * 8;
  const bool st_swap0 = (m0 & 1) != 0;

  uint4 k_reg[kLdRows];
  uint4 v_reg[kLdRows];

  auto slot_of = [&](int32_t kv_pos) -> int64_t {
    if (kv_pos >= kv_hi) return -1;
    int64_t slot = static_cast<int64_t>(__ldg(r2t_row + kv_pos));
    if (slot < 0) return -1;
    if (full_to_swa_map != nullptr) {
      slot = __ldg(full_to_swa_map + slot);
      if (slot < 0) return -1;
    }
    return slot * num_kv_heads + kv_head;
  };
  auto ld_kv = [&](const __half* cache, int64_t slot) -> uint4 {
    return __ldcg(reinterpret_cast<const uint4*>(cache + slot * kPfD + lc8 * 8));
  };
  auto prefetch = [&](int32_t kv_tile, int32_t buf) {
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t r = lrow0 + 16 * j;
      const int64_t slot = slot_of(kv_tile + r);
      if (slot >= 0) {
        k_reg[j] = ld_kv(k_cache, slot);
        v_reg[j] = ld_kv(v_cache, slot);
      } else {
        k_reg[j] = make_uint4(0u, 0u, 0u, 0u);
        v_reg[j] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (lc8 == 0) {
        s_valid[buf * kPfKeys + r] = slot >= 0 ? 1u : 0u;
        if (slot < 0) s_any_inv[buf] = 1;
      }
    }
  };

  if (tid == 0) s_any_inv[0] = 0;
  __syncthreads();
  prefetch(kv_lo, 0);
  int32_t cur_buf = 0;

  const int32_t v_k_sub = lane & 3;
  const int32_t pv_e = (((lane >> 2) & 3) * 2 + ((lane & 16) >> 4)) ^ (v_k_sub & 1);
  const int32_t pv_f = v_k_sub >> 1;
  const __half* q_ptr0 = s_q + q_row0 * kQS;
  const __half* q_ptr1 = s_q + (q_row0 + kGroupRows) * kQS;
  const __half* k_ptr = s_k + k_row * kPfD;
  const __half* v_ptr = s_v + v_k_sub * kPfD;
  const __half* p_ptr0 = s_p + q_row0 * kPS;
  const __half* p_ptr1 = s_p + (q_row0 + kGroupRows) * kPS;
  __half* p_row_w0 = s_p + r_e0 * kPS;

  for (int32_t kv_tile = kv_lo; kv_tile < kv_hi; kv_tile += kPfKeys) {
    __syncthreads();
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t so = (lrow0 + 16 * j) * kPfD + ((j & 1) ? st_col1 : st_col0);
      uint4 kv = k_reg[j];
      uint4 vv = v_reg[j];
      if (st_swap0) {
        kv = make_uint4(kv.z, kv.w, kv.x, kv.y);
        vv = make_uint4(vv.z, vv.w, vv.x, vv.y);
      }
      *reinterpret_cast<uint4*>(s_k + so) = kv;
      *reinterpret_cast<uint4*>(s_v + so) = vv;
    }
    if (tid == 0) s_any_inv[cur_buf ^ 1] = 0;
    __syncthreads();
    const bool tile_all_valid = (s_any_inv[cur_buf] == 0);
    if (kv_tile + kPfKeys < kv_hi) prefetch(kv_tile + kPfKeys, cur_buf ^ 1);

    PfMma8x32 s[2][kNB];
#pragma unroll
    for (int32_t b = 0; b < kNB; ++b) { s[0][b].zero(); s[1][b].zero(); }
#pragma unroll
    for (int32_t p = 0; p < kPfD / 4; ++p) {
      const uint2 qa0 = *reinterpret_cast<const uint2*>(q_ptr0 + p * 4);
      const uint2 qa1 = *reinterpret_cast<const uint2*>(q_ptr1 + p * 4);
      const int32_t ko = koff[p & 15] + (p & 16) * 4;
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        const uint2 kb = *reinterpret_cast<const uint2*>(k_ptr + b * 32 * kPfD + ko);
        s[0][b].mma_rc(qa0.x, qa0.y, kb.x, kb.y);
        s[1][b].mma_rc(qa1.x, qa1.y, kb.x, kb.y);
      }
    }

    const bool visible = tile_all_valid && (kv_tile >= w_lo) && (kv_tile + kPfKeys <= w_hi);
    auto step = [&](auto all_visible) {
      constexpr bool kAll = decltype(all_visible)::value;
      auto ok = [&](int32_t ri, int32_t col) {
        const int32_t kv = kv_tile + col;
        return (tile_all_valid || s_valid[cur_buf * kPfKeys + col] != 0u) &&
               kv >= row_lo[ri] && kv < row_hi[ri];
      };
      float alpha[4], m_now[4];
#pragma unroll
      for (int32_t ri = 0; ri < 4; ++ri) {
        float t = -FLT_MAX;
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
          const PfMma8x32& x = s[ri >> 1][b];
          const float v[4] = {(ri & 1) ? x.v2 : x.v0, (ri & 1) ? x.v3 : x.v1,
                              (ri & 1) ? x.v6 : x.v4, (ri & 1) ? x.v7 : x.v5};
          if constexpr (kAll) {
            t = fmaxf(t, fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
          } else {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              if (ok(ri, b * 32 + c0 + ((j < 2) ? j : j + 2))) t = fmaxf(t, v[j]);
            }
          }
        }
        t = pf_row_reduce_max_8(t);
        const bool has = kAll || t > -1e30f;
        m_now[ri] = has ? fmaxf(m_run[ri], t * scale_log2) : m_run[ri];
        alpha[ri] = has ? pf_fast_exp2(m_run[ri] - m_now[ri]) : 1.0f;
        m_run[ri] = m_now[ri];
        l_run[ri] *= alpha[ri];
      }
      const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) ||
                         (alpha[2] != 1.0f) || (alpha[3] != 1.0f);
      if (__any_sync(0xFFFFFFFFu, moved)) {
        o_acc0.scale_rows(alpha[0], alpha[1]);
        o_acc1.scale_rows(alpha[2], alpha[3]);
      }
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
#pragma unroll
        for (int32_t ri = 0; ri < 4; ++ri) {
          __half* p_row = p_row_w0 + (ri >> 1) * kGroupRows * kPS + (ri & 1) * 2 * kPS;
          const PfMma8x32& x = s[ri >> 1][b];
          const float v[4] = {(ri & 1) ? x.v2 : x.v0, (ri & 1) ? x.v3 : x.v1,
                              (ri & 1) ? x.v6 : x.v4, (ri & 1) ? x.v7 : x.v5};
          float p[4];
#pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            const bool on = kAll || ok(ri, b * 32 + c0 + ((j < 2) ? j : j + 2));
            p[j] = on ? pf_fast_exp2(fmaf(v[j], scale_log2, -m_now[ri])) : 0.0f;
          }
          l_run[ri] += (p[0] + p[1]) + (p[2] + p[3]);
          *reinterpret_cast<__half2*>(p_row + c0) = __floats2half2_rn(p[0], p[1]);
          *reinterpret_cast<__half2*>(p_row + c0 + 4) = __floats2half2_rn(p[2], p[3]);
        }
        __syncwarp();
#pragma unroll
        for (int32_t kt = 0; kt < 32; kt += 4) {
          const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
          const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
          const __half* vrow = v_ptr + (b * 32 + kt) * kPfD;
          const int32_t ce = pv_e ^ (((kt & 8) >> 2) | ((kt & 16) >> 2));
          const uint2 vb0 = *reinterpret_cast<const uint2*>(vrow + (ce | (pv_f << 3)) * 4);
          const uint2 vb1 = *reinterpret_cast<const uint2*>(vrow + (ce | ((1 ^ pv_f) << 3)) * 4);
          const uint2 vb2 = *reinterpret_cast<const uint2*>(vrow + (ce | (pv_f << 3) | 16) * 4);
          const uint2 vb3 = *reinterpret_cast<const uint2*>(vrow + (ce | ((1 ^ pv_f) << 3) | 16) * 4);
          o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
          o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
          o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
          o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
          o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
          o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
          o_acc0.t3.mma_rr(pa0.x, pa0.y, vb3.x, vb3.y);
          o_acc1.t3.mma_rr(pa1.x, pa1.y, vb3.x, vb3.y);
        }
        __syncwarp();
      }
    };
    if (visible) step(std::true_type{});
    else step(std::false_type{});
    cur_buf ^= 1;
  }

  float l_tot[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) l_tot[i] = pf_row_reduce_sum_8(l_run[i]);
  if (split_k > 1) {
#pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const int32_t re = r_e0 + g * kGroupRows;
      const bool on_e = m_base + re < m_rows, on_o = m_base + re + 2 < m_rows;
      float* o = o_partial + (part + re) * kPfD;
      (g == 0 ? o_acc0 : o_acc1).store_fp32_global(o, o + 2 * kPfD, on_e, on_o, c0);
      if (c0 == 0) {
        if (on_e) { m_partial[part + re] = m_run[g * 2]; l_partial[part + re] = l_tot[g * 2]; }
        if (on_o) { m_partial[part + re + 2] = m_run[g * 2 + 1]; l_partial[part + re + 2] = l_tot[g * 2 + 1]; }
      }
    }
    return;
  }
  float inv[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) inv[i] = (l_tot[i] > 0.0f) ? (1.0f / l_tot[i]) : 0.0f;
  __syncwarp();
#pragma unroll
  for (int32_t g = 0; g < 2; ++g) {
    const PfOAccum128& o = (g == 0) ? o_acc0 : o_acc1;
    const int32_t re = r_e0 + g * kGroupRows;
    o.t0.store_half_smem(s_q, kQS, re, re + 2, c0, inv[g * 2], inv[g * 2 + 1]);
    o.t1.store_half_smem(s_q, kQS, re, re + 2, 32 + c0, inv[g * 2], inv[g * 2 + 1]);
    o.t2.store_half_smem(s_q, kQS, re, re + 2, 64 + c0, inv[g * 2], inv[g * 2 + 1]);
    o.t3.store_half_smem(s_q, kQS, re, re + 2, 96 + c0, inv[g * 2], inv[g * 2 + 1]);
  }
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t idx = lane + 32 * i;
    const int32_t r = idx >> 4;
    const int32_t at = warp * 8 + (r & 7) + (r >> 3) * kGroupRows;
    const int32_t c8 = idx & 15;
    const int32_t row = m_base + at;
    if (row < m_rows) {
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      uint4 val = *reinterpret_cast<const uint4*>(&s_q[at * kQS + c8 * 8]);
      if (qkvg != nullptr) {
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(
            qkvg + static_cast<size_t>(tok) * qkvg_stride + q_dim + qh * kPfD + c8 * 8));
        val = pf_mul_sigmoid_gate_u4(val, gv);
      }
      __half* out = output + (static_cast<int64_t>(tok) * num_q_heads + qh) * kPfD + c8 * 8;
      *reinterpret_cast<uint4*>(out) = val;
    }
  }
}

__global__ __launch_bounds__(256, 4) void muse_paged_prefill_d128_combine_kernel(
    const float* __restrict__ o_partial,
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    const __half* __restrict__ qkvg,
    __half* __restrict__ output,
    int32_t row0, int32_t part_rows, int32_t split_k,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads,
    int32_t qkvg_stride, int32_t q_dim) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 + (static_cast<int32_t>(threadIdx.x) >> 4);
  const int32_t c8 = (static_cast<int32_t>(threadIdx.x) & 15) << 3;
  if (row >= part_rows) return;

  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * part_rows + row;
    if (__ldg(l_partial + at) > 0.0f) m_max = fmaxf(m_max, __ldg(m_partial + at));
  }
  float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 hi = lo;
  float l_sum = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * part_rows + row;
    const float l = __ldg(l_partial + at);
    if (l <= 0.0f) continue;
    const float m = __ldg(m_partial + at);
    const float w = (m == m_max) ? 1.0f : pf_fast_exp2(m - m_max);
    l_sum = fmaf(l, w, l_sum);
    const float4 x = __ldcs(reinterpret_cast<const float4*>(o_partial + at * kPfD + c8));
    const float4 y = __ldcs(reinterpret_cast<const float4*>(o_partial + at * kPfD + c8 + 4));
    lo.x = fmaf(x.x, w, lo.x); lo.y = fmaf(x.y, w, lo.y);
    lo.z = fmaf(x.z, w, lo.z); lo.w = fmaf(x.w, w, lo.w);
    hi.x = fmaf(y.x, w, hi.x); hi.y = fmaf(y.y, w, hi.y);
    hi.z = fmaf(y.z, w, hi.z); hi.w = fmaf(y.w, w, hi.w);
  }
  const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const __half2 h01 = __floats2half2_rn(lo.x * inv, lo.y * inv);
  const __half2 h23 = __floats2half2_rn(lo.z * inv, lo.w * inv);
  const __half2 h45 = __floats2half2_rn(hi.x * inv, hi.y * inv);
  const __half2 h67 = __floats2half2_rn(hi.z * inv, hi.w * inv);
  uint4 val = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
      *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));

  const int32_t at_row = row0 + row;
  const int32_t tok = at_row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (at_row - tok * gqa_ratio);
  if (qkvg != nullptr) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(
        qkvg + static_cast<size_t>(tok) * qkvg_stride + q_dim + qh * kPfD + c8));
    val = pf_mul_sigmoid_gate_u4(val, gv);
  }
  *reinterpret_cast<uint4*>(output + (static_cast<int64_t>(tok) * num_q_heads + qh) * kPfD + c8) = val;
}

}  // namespace

void paged_prefill_gated_attn_d128(
    torch::Tensor q,
    c10::optional<torch::Tensor> qkvg,
    torch::Tensor out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor r2t_row,
    c10::optional<torch::Tensor> full_to_swa_map,
    torch::Tensor ws_f32,
    int64_t q_len,
    int64_t kv_len,
    int64_t sliding_window,
    double softmax_scale) {
  c10::cuda::CUDAGuard guard(q.device());
  const int dev = static_cast<int>(q.device().index());
  const int32_t num_q_heads = static_cast<int32_t>(q.size(1));
  const int32_t num_kv_heads = static_cast<int32_t>(k_cache.size(1));
  const int32_t gqa = num_q_heads / num_kv_heads;
  const int32_t ql = static_cast<int32_t>(q_len);
  const int32_t kvl = static_cast<int32_t>(kv_len);
  const int32_t m_rows = ql * gqa;
  const int32_t m_tiles = (m_rows + 127) >> 7;
  const int32_t window = std::max<int32_t>(static_cast<int32_t>(sliding_window), 0);
  if (ql <= 0 || kvl <= 0) return;

  static std::atomic<uint32_t> smem_init{0u};
  const uint32_t bit = 1u << (dev & 31);
  if ((smem_init.load(std::memory_order_acquire) & bit) == 0u) {
    cudaFuncSetAttribute(muse_paged_prefill_d128_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kPfSmemBytes));
    cudaFuncSetAttribute(muse_paged_prefill_d128_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    smem_init.fetch_or(bit, std::memory_order_release);
  }

  auto kv_tiles_of = [&](int32_t rows) {
    const int32_t seen = window > 0 ? std::min(kvl, window - 1 + rows / gqa) : kvl;
    return (seen + kPfKeys - 1) / kPfKeys + (window > 0 ? 1 : 0);
  };
  const int32_t kv_tiles = kv_tiles_of(kPfRows);
  const size_t row_bytes = (static_cast<size_t>(kPfD) + 2u) * sizeof(float);
  const size_t ws_bytes = static_cast<size_t>(ws_f32.numel()) * sizeof(float);
  const bool can_split = ws_bytes > 0;
  constexpr int32_t kSms = 80;
  constexpr double kFixed = 2.5;
  const double q_tiles = static_cast<double>(ql) / kPfKeys;
  auto reads = [&](double t) {
    if (window > 0) return kv_tiles * 1.0;
    return std::max(1.0, kv_tiles - q_tiles * (1.0 - t / m_tiles));
  };
  auto unsplit = [&](int32_t n) {
    const int32_t rest = n % kSms;
    const double even = (n - rest) * reads(0.5 * (n + rest)) / kSms;
    return std::max(reads(n), even + (rest > 0 ? reads(rest) : 0.0)) +
           kFixed * ((n + kSms - 1) / kSms);
  };
  int32_t whole = 0, split_k = 1;
  double best = unsplit(m_tiles);
  for (int32_t head = 0; can_split && head < m_tiles; head += kSms) {
    const int32_t rest = m_tiles - head;
    const int32_t rest_rows = m_rows - (head << 7);
    const int32_t rest_kv = kv_tiles_of(rest_rows);
    const size_t fit = ws_bytes / (static_cast<size_t>(rest_rows) * row_bytes);
    const int32_t max_sk = std::min(std::min(rest_kv, 40), static_cast<int32_t>(std::min<size_t>(fit, 40u)));
    const double first = head > 0 ? unsplit(head) + 2.0 : 0.0;
    for (int32_t sk = 2; sk <= max_sk; ++sk) {
      const double waves = static_cast<double>((rest * sk + kSms - 1) / kSms);
      const double cost = first + waves * ((rest_kv + sk - 1) / sk + kFixed) +
                          (0.05 + rest_rows / 32768.0) * sk;
      if (cost < best) { best = cost; whole = head; split_k = sk; }
    }
  }

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* qp = reinterpret_cast<const __half*>(q.data_ptr());
  const __half* qkvgp = qkvg.has_value() ? reinterpret_cast<const __half*>(qkvg->data_ptr()) : nullptr;
  const int32_t qkvg_stride = qkvg.has_value() ? static_cast<int32_t>(qkvg->stride(0)) : 0;
  const int32_t q_dim = num_q_heads * kPfD;
  const __half* kp = reinterpret_cast<const __half*>(k_cache.data_ptr());
  const __half* vp = reinterpret_cast<const __half*>(v_cache.data_ptr());
  const int32_t* r2tp = r2t_row.data_ptr<int32_t>();
  const int64_t* swa_map = full_to_swa_map.has_value() ? full_to_swa_map->data_ptr<int64_t>() : nullptr;
  __half* outp = reinterpret_cast<__half*>(out.data_ptr());
  float* wsp = ws_f32.data_ptr<float>();
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = static_cast<float>(softmax_scale) * kLog2E;

  for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
    auto launch = [&](int32_t from, int32_t tiles, int32_t sk) {
      const int32_t row0 = from << 7;
      const int32_t rows = std::min(tiles << 7, m_rows - row0);
      float* o_part = (sk > 1) ? wsp : nullptr;
      float* m_part = (sk > 1) ? o_part + static_cast<size_t>(sk) * rows * kPfD : nullptr;
      float* l_part = (sk > 1) ? m_part + static_cast<size_t>(sk) * rows : nullptr;
      dim3 grid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(sk));
      muse_paged_prefill_d128_kernel<<<grid, 256, kPfSmemBytes, stream>>>(
          qp, qkvgp, kp, vp, r2tp, swa_map, o_part, m_part, l_part, outp,
          ql, kvl, m_rows, gqa, kvh, num_q_heads, num_kv_heads, qkvg_stride, q_dim,
          window, sk, row0, rows, scale_log2);
      if (sk > 1) {
        muse_paged_prefill_d128_combine_kernel<<<(rows + 15) / 16, 256, 0, stream>>>(
            o_part, m_part, l_part, qkvgp, outp, row0, rows, sk,
            gqa, kvh, num_q_heads, qkvg_stride, q_dim);
      }
    };
    if (whole > 0) launch(0, whole, 1);
    launch(whole, m_tiles - whole, split_k);
  }
}

// ============================================================================
// 10. Stage 3: Row-Streamed Per-Channel W8A16 HMMA (M = 9..192)
//     Double-buffered SMEM activation ring (256 K-elements, 1 barrier / 256 K),
//     2-ahead __ldcs weight streaming, ZERO K-loop scales, 128B full-cache-line
//     coalesced epilogue, fused SiLU*Mul (interleaved-32 layout), and 3-way
//     peer-rotated NVLink2 DirectPush! 0 spills.
// ============================================================================
namespace {

constexpr int kWrChunk = 16;             // K16 groups per chunk (256 K-elements)
constexpr int kWrPieces = 2 * kWrChunk;  // 16B vectors per row in a chunk
constexpr int kWrAhead = 2;
constexpr int kWrMaxRows = 64;

constexpr int wr_cmin(int a, int b) { return a < b ? a : b; }
constexpr int wr_cmax(int a, int b) { return a > b ? a : b; }
constexpr int wr_sum_tiles(int rt, int warps, bool gated) {
  return wr_cmin(rt, (gated ? 32 : 84) / warps);
}

struct WrMmaAcc8 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
  __device__ __forceinline__ void zero() {
    v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f;
  }
  __device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3), "+f"(v4), "+f"(v5), "+f"(v6), "+f"(v7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  }
  __device__ __forceinline__ void store_smem_32(float* dst, int lane) const {
    const int qp_col = ((lane >> 2) & 3) * 8;
    const int r_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[(r_base + 0) * 32 + c_base + 0] = v0;
    dst[(r_base + 0) * 32 + c_base + 1] = v1;
    dst[(r_base + 2) * 32 + c_base + 0] = v2;
    dst[(r_base + 2) * 32 + c_base + 1] = v3;
    dst[(r_base + 0) * 32 + c_base + 4] = v4;
    dst[(r_base + 0) * 32 + c_base + 5] = v5;
    dst[(r_base + 2) * 32 + c_base + 4] = v6;
    dst[(r_base + 2) * 32 + c_base + 5] = v7;
  }
};

__device__ __forceinline__ float wr_silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

template <int RT, int Units, int S, bool Gated, bool DirectPush>
__global__ __launch_bounds__(Units * S * 32, 1) void muse_w8a16_rows_sm70_kernel(
    const uint4* __restrict__ codes,
    const __half* __restrict__ scales,
    const uint4* __restrict__ a,
    __half* __restrict__ out,
    DirectPushCtx dp,
    int m, int n_out, int k) {
  static_assert(!(Gated && DirectPush));
  constexpr int C = Gated ? 2 : 1;
  constexpr int kWarps = Units * S;
  constexpr int kRows = RT * 8;
  constexpr int kSteps = kWrChunk / S;
  constexpr int kPass = (Gated || kSteps < 2) ? 2 : kSteps;
  constexpr int kPasses = kSteps / kPass;
  constexpr int kLoads = (kRows + kWarps - 1) / kWarps;
  constexpr int kLoadsPass = (kLoads + kPasses - 1) / kPasses;
  constexpr int kChunkVecs = kWrPieces * kRows;
  constexpr int kGroup = (RT == 8 && Units == 3)
                             ? 1
                             : ((RT == 8 || (RT >= 6 && Gated))
                                    ? 2
                                    : (RT == 7 ? 4 : RT));
  static_assert(kPass % kWrAhead == 0);

  extern __shared__ char smem[];
  __shared__ size_t s_epoch_off;
  if constexpr (DirectPush) {
    if (threadIdx.x == 0u) {
      const uint32_t ep = *dp.d_epoch;
      s_epoch_off = static_cast<size_t>(ep & 3u) * dp.epoch_stride;
    }
  }

  uint4* const ring = reinterpret_cast<uint4*>(smem);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned unit = warp / S;
  const unsigned s = warp % S;
  const unsigned tiles = static_cast<unsigned>(n_out) >> 5;
  const unsigned groups = static_cast<unsigned>(k) >> 4;
  const unsigned vecs = static_cast<unsigned>(k) >> 3;
  const unsigned row0 = blockIdx.y * kRows;
  const unsigned last_row = static_cast<unsigned>(m) - 1u;
  const int col_in_tile = (((lane >> 2) & 3) * 8) + (lane & 3) + ((lane & 16) ? 4 : 0);

  const uint4* code[C];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const size_t out_tile = static_cast<size_t>(min(blockIdx.x * Units + unit, tiles - 1u));
    // Interleaved-32 layout for Gated: gate at 2*out_tile, up at 2*out_tile+1.
    const size_t w_tile = Gated ? (out_tile * 2u + static_cast<size_t>(c)) : out_tile;
    code[c] = codes + (w_tile * groups + s) * 32u + lane;
  }

  auto row_of = [&](int load) {
    const unsigned r = warp + static_cast<unsigned>(load) * kWarps;
    return load == kLoads - 1 && r >= kRows ? r - kRows : r;
  };
  auto ring_at = [&](int load) {
    const unsigned r = row_of(load);
    return lane * kRows + (r & ~7u) + ((r ^ lane) & 7u);
  };
  auto input_at = [&](int load) {
    return min(row0 + row_of(load), last_row) * vecs + lane;
  };
  auto load_checked = [&](uint4& v, int load, unsigned piece) {
    v = make_uint4(0u, 0u, 0u, 0u);
    if (piece + lane < vecs) v = __ldg(a + (input_at(load) + piece));
  };

  uint4 q[kWrAhead][C];
  uint4 next[kLoadsPass];
  {
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) load_checked(v[i], i, 0u);
#pragma unroll
    for (int p = 0; p < kWrAhead; ++p) {
#pragma unroll
      for (int c = 0; c < C; ++c) {
        q[p][c] = __ldcs(code[c] + p * S * 32);
      }
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) ring[ring_at(i)] = v[i];
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) load_checked(next[i], i, kWrPieces);
  }
  __syncthreads();

  WrMmaAcc8 acc[RT][C];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c) acc[r][c].zero();
  }
  const int j8 = col_in_tile & 7;
  const uint4* const half0 = ring + (2 * s) * kRows + (j8 ^ static_cast<int>((2 * s) & 7u));
  const uint4* const half1 = ring + (2 * s + 1) * kRows + (j8 ^ static_cast<int>((2 * s + 1) & 7u));

  auto iterate = [&](unsigned it, auto near_end) __attribute__((always_inline)) {
    constexpr bool kNearEnd = decltype(near_end)::value;
    const unsigned chunk = it / kPasses;
    const int store0 = static_cast<int>(it % kPasses) * kLoadsPass;
    const int load0 = static_cast<int>((it + 1u) % kPasses) * kLoadsPass;
    const unsigned load_piece = ((it + 1u) / kPasses + 1u) * kWrPieces;
    const unsigned at = (chunk & 1u) * kChunkVecs + (it % kPasses) * (kPass * 2 * S * kRows);
    const unsigned other = ((chunk & 1u) ^ 1u) * kChunkVecs;
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) {
      if (store0 + i < kLoads) ring[ring_at(store0 + i) + other] = next[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) {
      if (load0 + i < kLoads) {
        if (kNearEnd) load_checked(next[i], load0 + i, load_piece);
        else next[i] = __ldg(a + (input_at(load0 + i) + load_piece));
      }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) code[c] += kPass * S * 32;
#pragma unroll
    for (int p = 0; p < kPass; ++p) {
      const unsigned group = (it * kPass + p) * S + s;
      if (kNearEnd && group >= groups) break;
      const int slot = p % kWrAhead;
      uint2 high[C];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        high[c] = make_uint2(q[slot][c].z, q[slot][c].w);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[C][4];
#pragma unroll
        for (int c = 0; c < C; ++c) {
          const uint2 q8 = (h == 0) ? make_uint2(q[slot][c].x, q[slot][c].y) : high[c];
          unpack_u8x4_mma(q8.x, w[c][0], w[c][1]);
          unpack_u8x4_mma(q8.y, w[c][2], w[c][3]);
        }
        if (h == 0) {
          constexpr int kBack = (kWrAhead - kPass) * S * 32;
#pragma unroll
          for (int c = 0; c < C; ++c) {
            if (!kNearEnd || group + kWrAhead * S < groups) {
              q[slot][c] = __ldcs(code[c] + (p * S * 32 + kBack));
            }
          }
        }
        const uint4* const from = (h == 0 ? half0 : half1) + at + p * (2 * S * kRows);
#pragma unroll
        for (int g = 0; g < RT; g += kGroup) {
          uint4 v[kGroup];
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
            if (g + r < RT) v[r] = from[(g + r) * 8];
          }
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
              if (g + r < RT) acc[g + r][c].mma(v[r].x, v[r].y, w[c][0], w[c][1]);
            }
          }
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
              if (g + r < RT) acc[g + r][c].mma(v[r].z, v[r].w, w[c][2], w[c][3]);
            }
          }
        }
      }
    }
    if (it % kPasses == kPasses - 1) __syncthreads();
  };

  const int whole = (static_cast<int>(groups / kWrChunk) - 1) * kPasses - 1;
  const unsigned all = ((groups + kWrChunk - 1u) / kWrChunk) * kPasses;
  unsigned it = 0;
#pragma unroll 1
  for (; static_cast<int>(it) < whole; ++it) iterate(it, std::false_type{});
#pragma unroll 1
  for (; it < all; ++it) iterate(it, std::true_type{});

  constexpr int kAtOnce = wr_sum_tiles(RT, kWarps, Gated);
  float4* const part = reinterpret_cast<float4*>(smem);

#pragma unroll
  for (int r0 = 0; r0 < RT; r0 += kAtOnce) {
    if (r0 > 0) __syncthreads();
#pragma unroll
    for (int r = 0; r < kAtOnce; ++r) {
#pragma unroll
      for (int c = 0; c < C; ++c) {
        if (r0 + r < RT) {
          acc[r0 + r][c].store_smem_32(
              reinterpret_cast<float*>(part + (((r * Units + unit) * C + c) * S + s) * 64),
              static_cast<int>(lane));
        }
      }
    }
    __syncthreads();

    auto sum_raw = [&](int element, int c) {
      const float4* const p = part + ((element >> 6) * C + c) * S * 64 + (element & 63);
      float4 v = p[0];
#pragma unroll
      for (int i = 1; i < S; ++i) {
        const float4 z = p[i * 64];
        v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
      }
      return v;
    };

    auto load_sc4 = [&](int sc_base) -> float4 {
      const uint2 h = __ldg(reinterpret_cast<const uint2*>(scales + sc_base));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
      return make_float4(lo.x, lo.y, hi.x, hi.y);
    };

    auto finalize_f4 = [&](int element, int col, int in_tile) -> uint2 {
      float4 f = sum_raw(element, 0);
      const int sc_gate_base = Gated ? (col * 2 + in_tile) : (col + in_tile);
      const float4 sc0 = load_sc4(sc_gate_base);
      f.x *= sc0.x; f.y *= sc0.y; f.z *= sc0.z; f.w *= sc0.w;
      if constexpr (Gated) {
        float4 up = sum_raw(element, 1);
        const float4 sc1 = load_sc4(col * 2 + 32 + in_tile);
        up.x *= sc1.x; up.y *= sc1.y; up.z *= sc1.z; up.w *= sc1.w;
        f.x = wr_silu_f32(f.x) * up.x;
        f.y = wr_silu_f32(f.y) * up.y;
        f.z = wr_silu_f32(f.z) * up.z;
        f.w = wr_silu_f32(f.w) * up.w;
      }
      const __half2 h0 = __floats2half2_rn(f.x, f.y);
      const __half2 h1 = __floats2half2_rn(f.z, f.w);
      return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1));
    };

    if constexpr (DirectPush) {
      constexpr int kRowU4 = Units * 4;
      constexpr int kTileU4 = Units * 32;
      const int elements_u4 = wr_cmin(kAtOnce, RT - r0) * kTileU4;
      const int n_u4 = n_out >> 3;
      const size_t epoch_off = s_epoch_off;
      const int rot = static_cast<int>(blockIdx.x) + static_cast<int>(warp);
#pragma unroll 1
      for (int e2 = threadIdx.x; e2 < elements_u4; e2 += kWarps * 32) {
        const int r_tile = e2 / kTileU4;
        const int rem = e2 - r_tile * kTileU4;
        const int row_in_8 = rem / kRowU4;
        const int col_u4 = rem - row_in_8 * kRowU4;
        const int u_idx = col_u4 >> 2;
        const int c8 = col_u4 & 3;
        const int tile = r_tile * Units + u_idx;
        const int row = static_cast<int>(row0) + (r0 + r_tile) * 8 + row_in_8;
        const int col = (static_cast<int>(blockIdx.x) * Units + u_idx) * 32;
        if (row >= m || col >= n_out) continue;
        const int e = (tile << 6) | (row_in_8 << 3) | (c8 << 1);
        const int in_tile = c8 * 8;
        const uint2 lo = finalize_f4(e, col, in_tile);
        const uint2 hi = finalize_f4(e + 1, col, in_tile + 4);
        const uint4 v = make_uint4(lo.x, lo.y, hi.x, hi.y);
        const size_t pack = static_cast<size_t>(row) * n_u4 + ((col + in_tile) >> 3);
        direct_push_write_u4(dp, epoch_off, pack, v, rot);
      }
    } else {
      constexpr int kRowU2 = Units * 8;
      constexpr int kTileU2 = Units * 64;
      const int elements = wr_cmin(kAtOnce, RT - r0) * kTileU2;
#pragma unroll 1
      for (int e_lin = threadIdx.x; e_lin < elements; e_lin += kWarps * 32) {
        const int r_tile = e_lin / kTileU2;
        const int rem = e_lin - r_tile * kTileU2;
        const int row_in_8 = rem / kRowU2;
        const int col_u2 = rem - row_in_8 * kRowU2;
        const int u_idx = col_u2 >> 3;
        const int c4 = col_u2 & 7;
        const int tile = r_tile * Units + u_idx;
        const int row = static_cast<int>(row0) + (r0 + r_tile) * 8 + row_in_8;
        const int col = (static_cast<int>(blockIdx.x) * Units + u_idx) * 32;
        if (row >= m || col >= n_out) continue;
        const int e = (tile << 6) | (row_in_8 << 3) | c4;
        const int in_tile = c4 * 4;
        const uint2 bits = finalize_f4(e, col, in_tile);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * n_out + col + in_tile) = bits;
      }
    }
  }
}

template <int RT, int Units, int S, bool Gated, bool DirectPush>
void launch_w8_rows_cfg(
    const uint4* codes, const __half* scales, const uint4* a, __half* out,
    const DirectPushCtx& dp, int m, int n_out, int k, int slices, int dev, cudaStream_t stream) {
  constexpr int kWarps = Units * S;
  constexpr int kSmem =
      wr_cmax(2 * kWrPieces * RT * 8 * 16,
              wr_sum_tiles(RT, kWarps, Gated) * kWarps * (Gated ? 2 : 1) * 1024);
  static_assert(kSmem <= 88 * 1024);
  static std::atomic<uint32_t> cfg_devs{0u};
  if (((cfg_devs.load(std::memory_order_relaxed) >> (dev & 31)) & 1u) == 0u) {
    cudaFuncSetAttribute(muse_w8a16_rows_sm70_kernel<RT, Units, S, Gated, DirectPush>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cfg_devs.fetch_or(1u << (dev & 31), std::memory_order_relaxed);
  }
  const int n_tiles = n_out >> 5;
  const dim3 grid((n_tiles + Units - 1) / Units, slices);
  muse_w8a16_rows_sm70_kernel<RT, Units, S, Gated, DirectPush>
      <<<grid, kWarps * 32, kSmem, stream>>>(codes, scales, a, out, dp, m, n_out, k);
}

template <int RT>
bool dispatch_w8_rows_rt(
    const uint4* codes, const __half* scales, const uint4* a, __half* out,
    const DirectPushCtx& dp, bool gated, bool direct_push,
    int m, int n_out, int k, int slices, int dev, cudaStream_t stream) {
  const int tiles = n_out >> 5;
  if (gated) {
    if (direct_push || tiles < 32 || tiles > 256) return false;
    launch_w8_rows_cfg<RT, 2, 4, true, false>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
    return true;
  }
  if (direct_push) {
    if (tiles <= 80) {
      launch_w8_rows_cfg<RT, 1, 8, false, true>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
    } else if (tiles <= 160) {
      launch_w8_rows_cfg<RT, 2, 4, false, true>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
    } else {
      launch_w8_rows_cfg<RT, 3, 4, false, true>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
    }
    return true;
  }
  if (tiles <= 80) {
    launch_w8_rows_cfg<RT, 1, 8, false, false>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
  } else if (tiles <= 160) {
    launch_w8_rows_cfg<RT, 2, 4, false, false>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
  } else {
    launch_w8_rows_cfg<RT, 3, 4, false, false>(codes, scales, a, out, dp, m, n_out, k, slices, dev, stream);
  }
  return true;
}

bool try_launch_w8_rows_sm70(
    const __half* xp, const uint8_t* wp, const __half* sp, __half* yp,
    const DirectPushCtx& dp, bool fuse_silu_mul, bool direct_push,
    int M, int N_out, int K, int dev, cudaStream_t stream) {
  if (M < 9 || M > 192 || (N_out & 31) != 0 || N_out < 1024 || (K & 127) != 0 || K < 256) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(xp) & 15u) != 0u) return false;
  if (!direct_push && (reinterpret_cast<uintptr_t>(yp) & 7u) != 0u) return false;
  const int tiles = N_out >> 5;
  if (fuse_silu_mul && (tiles < 32 || tiles > 256)) return false;
  // Support wide ungated matrices including 50528-row TP4 lm_head via Units=3, S=4.

  const int slices = (M + kWrMaxRows - 1) / kWrMaxRows;
  const int rows_per_slice = (M + slices - 1) / slices;
  const int rt = (rows_per_slice + 7) >> 3;
  const uint4* codes = reinterpret_cast<const uint4*>(wp);
  const uint4* a = reinterpret_cast<const uint4*>(xp);
  switch (rt) {
    case 2: return dispatch_w8_rows_rt<2>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 3: return dispatch_w8_rows_rt<3>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 4: return dispatch_w8_rows_rt<4>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 5: return dispatch_w8_rows_rt<5>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 6: return dispatch_w8_rows_rt<6>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 7: return dispatch_w8_rows_rt<7>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    case 8: return dispatch_w8_rows_rt<8>(codes, sp, a, yp, dp, fuse_silu_mul, direct_push, M, N_out, K, slices, dev, stream);
    default: return false;
  }
}

}  // namespace

void w8a16_rows_sm70_bench(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor scales,
    torch::Tensor y, int64_t N_w, bool fuse_silu_mul) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N_out = fuse_silu_mul ? static_cast<int>(N_w >> 1) : static_cast<int>(N_w);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool ok = try_launch_w8_rows_sm70(
      reinterpret_cast<const __half*>(x.data_ptr()),
      w_pack.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr()),
      reinterpret_cast<__half*>(y.data_ptr()),
      DirectPushCtx{}, fuse_silu_mul, false, M, N_out, K,
      static_cast<int>(x.device().index()), stream);
  TORCH_CHECK(ok, "w8a16_rows_sm70_bench unsupported shape");
}

}  // namespace sglang::sm70_muse_glimmer

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_nv2_push_ptrs", &sglang::sm70_muse_glimmer::set_nv2_push_ptrs);
  m.def("embed_norm_input_ln_f16", &sglang::sm70_muse_glimmer::embed_norm_input_ln_f16);
  m.def("sandwich_norm_f16", &sglang::sm70_muse_glimmer::sandwich_norm_f16);
  m.def("qk_norm_rope_kv_write_strided", &sglang::sm70_muse_glimmer::qk_norm_rope_kv_write_strided);
  m.def("paged_decode_gated_attn", &sglang::sm70_muse_glimmer::paged_decode_gated_attn);
  m.def("paged_verify_gated_attn", &sglang::sm70_muse_glimmer::paged_verify_gated_attn);
  m.def("dflash_draft_attn", &sglang::sm70_muse_glimmer::dflash_draft_attn);
  m.def("sigmoid_mul_strided_f16", &sglang::sm70_muse_glimmer::sigmoid_mul_strided_f16);
  m.def("silu_mul_interleaved32_f16", &sglang::sm70_muse_glimmer::silu_mul_interleaved32_f16);
  m.def("fp16_decode_linear", &sglang::sm70_muse_glimmer::fp16_decode_linear,
        py::arg("x"), py::arg("w"), py::arg("y"), py::arg("fuse_silu_mul") = false, py::arg("direct_push") = false);
  m.def("pack_w8_mma", &sglang::sm70_muse_glimmer::pack_w8_mma);
  m.def("dequant_packed_u8", &sglang::sm70_muse_glimmer::dequant_packed_u8);
  m.def("w8a16_decode_linear", &sglang::sm70_muse_glimmer::w8a16_decode_linear,
        py::arg("x"), py::arg("w_pack"), py::arg("scales"), py::arg("y"), py::arg("N_w"),
        py::arg("fuse_silu_mul") = false, py::arg("direct_push") = false);
  m.def("w8a16_bm64_bn32_bench", &sglang::sm70_muse_glimmer::w8a16_bm64_bn32_bench);
  m.def("dequant_packed_u8_kn", &sglang::sm70_muse_glimmer::dequant_packed_u8_kn);
  m.def("cublaslt_matmul_nn_f16", &sglang::sm70_muse_glimmer::cublaslt_matmul_nn_f16);
  m.def("paged_prefill_gated_attn_d128", &sglang::sm70_muse_glimmer::paged_prefill_gated_attn_d128);
  m.def("w8a16_rows_sm70_bench", &sglang::sm70_muse_glimmer::w8a16_rows_sm70_bench);
}
