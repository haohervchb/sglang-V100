// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) FP16 MoE Decode (Direct + Paired-2) and Double-Buffered
// PTX hmma.884 Grouped Prefill GEMM operating directly on raw row-major FP16 weights.
//
// Zero weight repacking, zero duplicate VRAM, 100% CUDA-graph safe:
//   - Decode M=1..11 (direct):
//       1) fp16_moe_decode_w13_silu_kernel : 16B coalesced uint4 loads, SMEM-cached x,
//          in-CTA gate+up SiLU fusion -> activated [M, topk, I]
//       2) fp16_moe_decode_w2_reduce_kernel: half-warp 16B coalesced w2 rows, fused
//          topk_weight * dot sum across all topk routes (+ optional shared_out) -> out [M, H]
//   - Decode M=12..64 (paired-2 expert reuse):
//       1) build_expert_pairs_kernel       : single-CTA SMEM grouping into (e, r0, r1) pairs
//       2) fp16_moe_decode_w13_paired2_kernel : 2x weight reuse on w13 + fused SiLU
//       3) fp16_moe_decode_w2_paired2_kernel  : 2x weight reuse on w2 * topk_weight
//       4) fp16_moe_reduce_topk_kernel        : vectorized top-k sum (+ optional shared_out)
//   - Prefill M>64 (Volta hmma.884 grouped GEMM, 3 CTAs/SM):
//       1) fp16_hmma_grouped_w13_silu_kernel : BM=64, BN_PAIR=64 (64 gate + 64 up), BK=32,
//          double-buffered SMEM, in-CTA SiLU*up -> activated [M*topk, I]
//       2) fp16_hmma_grouped_w2_kernel       : BM=64, BN=128, BK=32, fused topk_weight
//          scaling -> down_out [M, topk, H] (plugs directly into NV2 fused MoE-RS!)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace sglang::sm70_fp16_moe_v100 {

#define SM70_MMA_8N8K4_RC(C, A0, A1, B0, B1)                                 \
  asm volatile(                                                              \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                     \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                      \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                         \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),          \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                   \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ float dot_u4_f16(uint4 a, uint4 b) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
  }
  return acc;
}

// ============================================================================
// 1. Direct Decode w13 + Fused SiLU(gate) * up
//    Grid = (I / 4, M * topk), Block = 256 (8 warps = 4 gate/up pairs)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
fp16_moe_decode_w13_silu_kernel(
    const __half* __restrict__ x,          // [M, H]
    const __half* __restrict__ w13,        // [E, 2*I, H]
    const int32_t* __restrict__ topk_ids,  // [M, topk]
    __half* __restrict__ activated,        // [M * topk, I]
    int H,
    int I,
    int topk,
    int num_experts) {
  const int n_base = blockIdx.x * 4;
  const int route = blockIdx.y;
  const int token = route / topk;
  const int expert = __ldg(topk_ids + route);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int H_u4 = H >> 3;

  extern __shared__ uint4 s_x[];  // [H_u4]
  __shared__ float s_val[8];

  if (expert < 0 || expert >= num_experts) {
    if (tid < 4 && (n_base + tid) < I) {
      activated[(size_t)route * I + n_base + tid] = __float2half_rn(0.0f);
    }
    return;
  }

  const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)token * H);
  for (int i = tid; i < H_u4; i += 256) {
    s_x[i] = __ldg(x_row + i);
  }
  __syncthreads();

  const int pair_idx = warp >> 1;  // 0..3
  const int is_up = warp & 1;      // 0=gate, 1=up
  const int n_idx = n_base + pair_idx;
  float acc = 0.0f;
  if (n_idx < I) {
    const size_t w_row_idx = (size_t)expert * (2 * I) + (size_t)(is_up * I + n_idx);
    const uint4* w_row = reinterpret_cast<const uint4*>(w13 + w_row_idx * H);
    for (int k_u4 = lane; k_u4 < H_u4; k_u4 += 32) {
      acc += dot_u4_f16(__ldcs(w_row + k_u4), s_x[k_u4]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      s_val[warp] = acc;
    }
  }
  __syncthreads();

  if (tid < 4 && (n_base + tid) < I) {
    const float g = s_val[tid * 2];
    const float u = s_val[tid * 2 + 1];
    const float out_v = (g / (1.0f + __expf(-g))) * u;
    activated[(size_t)route * I + n_base + tid] = __float2half_rn(out_v);
  }
}

// ============================================================================
// 2. Direct Decode w2 + Fused topk_weight * dot Top-K Reduce (+ optional shared)
//    Grid = (H / 16, M), Block = 256 (16 half-warps = 16 output rows/CTA)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
fp16_moe_decode_w2_reduce_kernel(
    const __half* __restrict__ activated,     // [M, topk, I]
    const __half* __restrict__ w2,            // [E, H, I]
    const int32_t* __restrict__ topk_ids,     // [M, topk]
    const float* __restrict__ topk_weights,   // [M, topk]
    const __half* __restrict__ shared_out,    // [M, H] or nullptr
    __half* __restrict__ out,                 // [M, H]
    int H,
    int I,
    int topk,
    int num_experts) {
  const int h_base = blockIdx.x * 16;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int hw = tid >> 4;    // 0..15 (output row within CTA)
  const int sub = tid & 15;   // 0..15 (half-warp lane)
  const int I_u4 = I >> 3;

  extern __shared__ uint4 s_act[];  // [topk * I_u4]
  __shared__ int32_t s_eids[16];
  __shared__ float s_wts[16];

  const uint4* act_m = reinterpret_cast<const uint4*>(
      activated + (size_t)m * topk * I);
  const int total_act_u4 = topk * I_u4;
  for (int i = tid; i < total_act_u4; i += 256) {
    s_act[i] = __ldg(act_m + i);
  }
  if (tid < topk) {
    s_eids[tid] = __ldg(topk_ids + (size_t)m * topk + tid);
    s_wts[tid] = __ldg(topk_weights + (size_t)m * topk + tid);
  }
  __syncthreads();

  const int h = h_base + hw;
  if (h >= H) return;

  float total = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int e = s_eids[k];
    const float w = s_wts[k];
    if (e < 0 || e >= num_experts || w == 0.0f) continue;
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w2 + ((size_t)e * H + h) * I);
    const uint4* a_row = s_act + k * I_u4;
    float acc = 0.0f;
    for (int k_u4 = sub; k_u4 < I_u4; k_u4 += 16) {
      acc += dot_u4_f16(__ldcs(w_row + k_u4), a_row[k_u4]);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    }
    if (sub == 0) {
      total = fmaf(w, acc, total);
    }
  }

  if (sub == 0) {
    if (shared_out != nullptr) {
      total += __half2float(__ldg(shared_out + (size_t)m * H + h));
    }
    out[(size_t)m * H + h] = __float2half_rn(total);
  }
}

// ============================================================================
// 3. Paired-2 Expert Grouping & Paired Decode Kernels (M = 12..64)
//    Pairs routes hitting the same expert to cut weight HBM reads up to 2x!
// ============================================================================
__global__ void __launch_bounds__(256, 1)
build_expert_pairs_kernel(
    const int32_t* __restrict__ topk_ids,  // [num_routes]
    int32_t* __restrict__ pairs,           // [max_pairs, 3]: (expert, r0, r1)
    int32_t* __restrict__ pair_count,      // [1]
    int num_routes,
    int num_experts) {
  extern __shared__ int32_t s_ids[];  // [num_routes]
  __shared__ int32_t s_count;
  const int tid = threadIdx.x;
  if (tid == 0) s_count = 0;
  for (int i = tid; i < num_routes; i += 256) {
    s_ids[i] = topk_ids[i];
  }
  __syncthreads();

  for (int e = tid; e < num_experts; e += 256) {
    int r0 = -1;
    for (int r = 0; r < num_routes; ++r) {
      if (s_ids[r] == e) {
        if (r0 < 0) {
          r0 = r;
        } else {
          int idx = atomicAdd(&s_count, 1);
          pairs[idx * 3 + 0] = e;
          pairs[idx * 3 + 1] = r0;
          pairs[idx * 3 + 2] = r;
          r0 = -1;
        }
      }
    }
    if (r0 >= 0) {
      int idx = atomicAdd(&s_count, 1);
      pairs[idx * 3 + 0] = e;
      pairs[idx * 3 + 1] = r0;
      pairs[idx * 3 + 2] = -1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    pair_count[0] = s_count;
  }
}

__global__ void __launch_bounds__(256, 2)
fp16_moe_decode_w13_paired2_kernel(
    const __half* __restrict__ x,          // [M, H]
    const __half* __restrict__ w13,        // [E, 2*I, H]
    const int32_t* __restrict__ pairs,     // [max_pairs, 3]
    const int32_t* __restrict__ pair_count,
    __half* __restrict__ activated,        // [M * topk, I]
    int H,
    int I,
    int topk) {
  const int pair_idx = blockIdx.y;
  if (pair_idx >= pair_count[0]) return;
  const int n_base = blockIdx.x * 4;
  const int e = pairs[pair_idx * 3 + 0];
  const int r0 = pairs[pair_idx * 3 + 1];
  const int r1 = pairs[pair_idx * 3 + 2];
  const int t0 = r0 / topk;
  const int t1 = (r1 >= 0) ? (r1 / topk) : -1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int H_u4 = H >> 3;

  extern __shared__ uint4 s_x2[];  // [2 * H_u4]
  __shared__ float s_val0[8];
  __shared__ float s_val1[8];

  uint4* s_x0 = s_x2;
  uint4* s_x1 = s_x2 + H_u4;
  const uint4* x0_row = reinterpret_cast<const uint4*>(x + (size_t)t0 * H);
  for (int i = tid; i < H_u4; i += 256) {
    s_x0[i] = __ldg(x0_row + i);
  }
  if (t1 >= 0) {
    const uint4* x1_row = reinterpret_cast<const uint4*>(x + (size_t)t1 * H);
    for (int i = tid; i < H_u4; i += 256) {
      s_x1[i] = __ldg(x1_row + i);
    }
  }
  __syncthreads();

  const int p = warp >> 1;
  const int is_up = warp & 1;
  const int n_idx = n_base + p;
  if (n_idx < I) {
    const size_t w_row_idx = (size_t)e * (2 * I) + (size_t)(is_up * I + n_idx);
    const uint4* w_row = reinterpret_cast<const uint4*>(w13 + w_row_idx * H);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (t1 >= 0) {
      for (int k_u4 = lane; k_u4 < H_u4; k_u4 += 32) {
        const uint4 wv = __ldcs(w_row + k_u4);
        acc0 += dot_u4_f16(wv, s_x0[k_u4]);
        acc1 += dot_u4_f16(wv, s_x1[k_u4]);
      }
    } else {
      for (int k_u4 = lane; k_u4 < H_u4; k_u4 += 32) {
        const uint4 wv = __ldcs(w_row + k_u4);
        acc0 += dot_u4_f16(wv, s_x0[k_u4]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
      if (t1 >= 0) acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    if (lane == 0) {
      s_val0[warp] = acc0;
      if (t1 >= 0) s_val1[warp] = acc1;
    }
  }
  __syncthreads();

  if (tid < 4 && (n_base + tid) < I) {
    const float g0 = s_val0[tid * 2];
    const float u0 = s_val0[tid * 2 + 1];
    activated[(size_t)r0 * I + n_base + tid] = __float2half_rn((g0 / (1.0f + __expf(-g0))) * u0);
    if (r1 >= 0) {
      const float g1 = s_val1[tid * 2];
      const float u1 = s_val1[tid * 2 + 1];
      activated[(size_t)r1 * I + n_base + tid] = __float2half_rn((g1 / (1.0f + __expf(-g1))) * u1);
    }
  }
}

__global__ void __launch_bounds__(256, 2)
fp16_moe_decode_w2_paired2_kernel(
    const __half* __restrict__ activated,     // [M * topk, I]
    const __half* __restrict__ w2,            // [E, H, I]
    const float* __restrict__ topk_weights,   // [M * topk]
    const int32_t* __restrict__ pairs,        // [max_pairs, 3]
    const int32_t* __restrict__ pair_count,
    __half* __restrict__ down_out,            // [M * topk, H]
    int H,
    int I) {
  const int pair_idx = blockIdx.y;
  if (pair_idx >= pair_count[0]) return;
  const int h_base = blockIdx.x * 16;
  const int e = pairs[pair_idx * 3 + 0];
  const int r0 = pairs[pair_idx * 3 + 1];
  const int r1 = pairs[pair_idx * 3 + 2];
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int sub = tid & 15;
  const int I_u4 = I >> 3;

  extern __shared__ uint4 s_a2[];  // [2 * I_u4]
  uint4* s_a0 = s_a2;
  uint4* s_a1 = s_a2 + I_u4;
  const uint4* a0_row = reinterpret_cast<const uint4*>(activated + (size_t)r0 * I);
  for (int i = tid; i < I_u4; i += 256) {
    s_a0[i] = __ldg(a0_row + i);
  }
  if (r1 >= 0) {
    const uint4* a1_row = reinterpret_cast<const uint4*>(activated + (size_t)r1 * I);
    for (int i = tid; i < I_u4; i += 256) {
      s_a1[i] = __ldg(a1_row + i);
    }
  }
  __syncthreads();

  const int h = h_base + hw;
  if (h >= H) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w2 + ((size_t)e * H + h) * I);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if (r1 >= 0) {
    for (int k_u4 = sub; k_u4 < I_u4; k_u4 += 16) {
      const uint4 wv = __ldcs(w_row + k_u4);
      acc0 += dot_u4_f16(wv, s_a0[k_u4]);
      acc1 += dot_u4_f16(wv, s_a1[k_u4]);
    }
  } else {
    for (int k_u4 = sub; k_u4 < I_u4; k_u4 += 16) {
      const uint4 wv = __ldcs(w_row + k_u4);
      acc0 += dot_u4_f16(wv, s_a0[k_u4]);
    }
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off, 16);
    if (r1 >= 0) acc1 += __shfl_down_sync(0xffffffffu, acc1, off, 16);
  }
  if (sub == 0) {
    const float w0 = __ldg(topk_weights + r0);
    down_out[(size_t)r0 * H + h] = __float2half_rn(acc0 * w0);
    if (r1 >= 0) {
      const float w1 = __ldg(topk_weights + r1);
      down_out[(size_t)r1 * H + h] = __float2half_rn(acc1 * w1);
    }
  }
}

__global__ void __launch_bounds__(256, 2)
fp16_moe_reduce_topk_kernel(
    const __half* __restrict__ down_out,    // [M, topk, H]
    const __half* __restrict__ shared_out,  // [M, H] or nullptr
    __half* __restrict__ out,               // [M, H]
    int M,
    int topk,
    int H_u4) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const uint4* d_u4 = reinterpret_cast<const uint4*>(down_out);
  const uint4* s_u4 = reinterpret_cast<const uint4*>(shared_out);
  uint4* o_u4 = reinterpret_cast<uint4*>(out);

  for (int c = threadIdx.x; c < H_u4; c += 256) {
    float v[8] = {};
    if (s_u4 != nullptr) {
      uint4 sv = __ldg(s_u4 + (size_t)m * H_u4 + c);
      const __half2* sh = reinterpret_cast<const __half2*>(&sv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(sh[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
      }
    }
    const size_t base = (size_t)m * topk * H_u4 + c;
    for (int k = 0; k < topk; ++k) {
      uint4 dv = __ldg(d_u4 + base + (size_t)k * H_u4);
      const __half2* dh = reinterpret_cast<const __half2*>(&dv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(dh[j]);
        v[2 * j] += f.x;
        v[2 * j + 1] += f.y;
      }
    }
    uint4 packed;
    __half2* ph = reinterpret_cast<__half2*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ph[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
    }
    o_u4[(size_t)m * H_u4 + c] = packed;
  }
}

// ============================================================================
// 4. Native Volta (SM70) PTX hmma.884 Double-Buffered Grouped FP16 MoE Prefill
//    CTA = BM(64) x BN(128), BK=32, 4 warps = 128 threads, 3 CTAs/SM.
// ============================================================================
constexpr int kBM = 64;
constexpr int kBK = 32;
constexpr int kPad = 40;  // 32 + 8 FP16 padding for bank-free LDS

union alignas(128) PrefillSmem {
  struct {
    alignas(16) __half a[2][kBM * kPad];     // 10,240 B
    alignas(16) __half b[2][128 * kPad];     // 20,480 B
  } ab;
  float sGate[kBM * 64];                     // 16,384 B (reuses ab union for w13 SiLU)
};

// Prefill W13 + Fused in-CTA SiLU(gate) * up:
//   Each CTA computes 64 gate cols (wn=0) and 64 matching up cols (wn=1)
//   from w13 [E, 2*I, H], reading A once for both gate and up!
//   Grid = (ceil(I / 64), max_num_m_blocks), Block = 128.
__global__ void __launch_bounds__(128, 3)
fp16_hmma_grouped_w13_silu_kernel(
    const __half* __restrict__ A,                // [M, H]
    const __half* __restrict__ W13,              // [E, 2*I, H]
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    __half* __restrict__ activated,              // [M * topk, I]
    int num_valid_slots,
    int num_experts,
    int I,
    int H,
    int topk) {
  const int m_blk = blockIdx.y;
  const int n_blk = blockIdx.x;
  if (m_blk * kBM >= num_tokens_post_padded[0]) return;
  const int expert = expert_ids[m_blk];
  if (expert < 0 || expert >= num_experts) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..1
  const int wn = warp & 1;    // 0=gate, 1=up
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ PrefillSmem sm;
  __shared__ int32_t s_slots[kBM];
  if (tid < kBM) {
    s_slots[tid] = sorted_token_ids[m_blk * kBM + tid];
  }
  __syncthreads();

  const int n_base = n_blk * 64;
  const __half* W_exp = W13 + (size_t)expert * (2 * I) * H;

  // Coalesced loader: 128 threads, 4 threads per row (4 * 8 = 32 halfs = kBK), 32 rows/step
  const int l_row = tid >> 2;       // 0..31
  const int l_col = (tid & 3) * 8;  // 0, 8, 16, 24

  const int slot0 = s_slots[l_row];
  const int slot1 = s_slots[l_row + 32];
  const __half* A_ptr0 = (slot0 < num_valid_slots) ? (A + (size_t)(slot0 / topk) * H + l_col) : nullptr;
  const __half* A_ptr1 = (slot1 < num_valid_slots) ? (A + (size_t)(slot1 / topk) * H + l_col) : nullptr;

  // 4 B rows per thread: 2 gate rows (0..63), 2 up rows (64..127)
  const __half* B_ptr[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int br = l_row + it * 32;  // 0..127
    const int is_up = br >> 6;       // 0 or 1
    const int nr = n_base + (br & 63);
    B_ptr[it] = (nr < I) ? (W_exp + (size_t)(is_up * I + nr) * H + l_col) : nullptr;
  }

  float acc[4][2][8];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb)
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nb][i] = 0.0f;

  const int num_k = H >> 5;  // H / 32

  // Prologue k=0
  *reinterpret_cast<uint4*>(sm.ab.a[0] + l_row * kPad + l_col) =
      A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(sm.ab.a[0] + (l_row + 32) * kPad + l_col) =
      A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    *reinterpret_cast<uint4*>(sm.ab.b[0] + (l_row + it * 32) * kPad + l_col) =
        B_ptr[it] ? __ldcs(reinterpret_cast<const uint4*>(B_ptr[it])) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  for (int kt = 0; kt < num_k; ++kt) {
    const int st = kt & 1;
    const int nxt_st = st ^ 1;
    uint4 pa0, pa1, pb[4];
    if (kt + 1 < num_k) {
      const int k_off = (kt + 1) * kBK;
      pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_off)) : make_uint4(0, 0, 0, 0);
      pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_off)) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        pb[it] = B_ptr[it] ? __ldcs(reinterpret_cast<const uint4*>(B_ptr[it] + k_off)) : make_uint4(0, 0, 0, 0);
      }
    }

#pragma unroll
    for (int kk = 0; kk < kBK; kk += 8) {
      uint4 b01[2];
      b01[0] = *reinterpret_cast<const uint4*>(sm.ab.b[st] + (wn * 64 + 0 * 32 + qp * 8 + r) * kPad + kk);
      b01[1] = *reinterpret_cast<const uint4*>(sm.ab.b[st] + (wn * 64 + 1 * 32 + qp * 8 + r) * kPad + kk);
      const unsigned* B0 = reinterpret_cast<const unsigned*>(&b01[0]);
      const unsigned* B1 = reinterpret_cast<const unsigned*>(&b01[1]);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(sm.ab.a[st] + (wm * 32 + mb * 8 + r) * kPad + kk);
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        SM70_MMA_8N8K4_RC(acc[mb][0], A0[0], A0[1], B0[0], B0[1]);
        SM70_MMA_8N8K4_RC(acc[mb][0], A0[2], A0[3], B0[2], B0[3]);
        SM70_MMA_8N8K4_RC(acc[mb][1], A0[0], A0[1], B1[0], B1[1]);
        SM70_MMA_8N8K4_RC(acc[mb][1], A0[2], A0[3], B1[2], B1[3]);
      }
    }

    if (kt + 1 < num_k) {
      *reinterpret_cast<uint4*>(sm.ab.a[nxt_st] + l_row * kPad + l_col) = pa0;
      *reinterpret_cast<uint4*>(sm.ab.a[nxt_st] + (l_row + 32) * kPad + l_col) = pa1;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        *reinterpret_cast<uint4*>(sm.ab.b[nxt_st] + (l_row + it * 32) * kPad + l_col) = pb[it];
      }
      __syncthreads();
    }
  }

  // Fuse SiLU(gate) * up via SMEM union: wn=0 writes gate, wn=1 multiplies and stores FP16!
  __syncthreads();
  if (wn == 0) {
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int lrow = wm * 32 + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
          const int lcol = nb * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          sm.sGate[lrow * 64 + lcol] = acc[mb][nb][i];
        }
      }
    }
  }
  __syncthreads();
  if (wn == 1) {
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int lrow = wm * 32 + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
          const int slot = s_slots[lrow];
          const int lcol = nb * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          const int col = n_base + lcol;
          if (slot < num_valid_slots && col < I) {
            const float g = sm.sGate[lrow * 64 + lcol];
            const float u = acc[mb][nb][i];
            activated[(size_t)slot * I + col] = __float2half_rn((g / (1.0f + __expf(-g))) * u);
          }
        }
      }
    }
  }
}

// Prefill W2 + Fused topk_weight Scaling -> down_out [M * topk, H]:
//   Grid = (ceil(H / 128), max_num_m_blocks), Block = 128.
__global__ void __launch_bounds__(128, 3)
fp16_hmma_grouped_w2_kernel(
    const __half* __restrict__ activated,        // [M * topk, I]
    const __half* __restrict__ W2,               // [E, H, I]
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,      // [M * topk]
    __half* __restrict__ down_out,               // [M * topk, H]
    int num_valid_slots,
    int num_experts,
    int H,
    int I) {
  const int m_blk = blockIdx.y;
  const int n_blk = blockIdx.x;
  if (m_blk * kBM >= num_tokens_post_padded[0]) return;
  const int expert = expert_ids[m_blk];
  if (expert < 0 || expert >= num_experts) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..1
  const int wn = warp & 1;    // 0..1
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ PrefillSmem sm;
  __shared__ int32_t s_slots[kBM];
  __shared__ float s_wts[kBM];
  if (tid < kBM) {
    const int sl = sorted_token_ids[m_blk * kBM + tid];
    s_slots[tid] = sl;
    s_wts[tid] = (sl < num_valid_slots) ? __ldg(topk_weights + sl) : 0.0f;
  }
  __syncthreads();

  const int n_base = n_blk * 128;
  const __half* W_exp = W2 + (size_t)expert * H * I;

  const int l_row = tid >> 2;
  const int l_col = (tid & 3) * 8;

  const int slot0 = s_slots[l_row];
  const int slot1 = s_slots[l_row + 32];
  const __half* A_ptr0 = (slot0 < num_valid_slots) ? (activated + (size_t)slot0 * I + l_col) : nullptr;
  const __half* A_ptr1 = (slot1 < num_valid_slots) ? (activated + (size_t)slot1 * I + l_col) : nullptr;

  const __half* B_ptr[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int nr = n_base + l_row + it * 32;
    B_ptr[it] = (nr < H) ? (W_exp + (size_t)nr * I + l_col) : nullptr;
  }

  float acc[4][2][8];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb)
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][nb][i] = 0.0f;

  const int num_k = I >> 5;  // I / 32

  *reinterpret_cast<uint4*>(sm.ab.a[0] + l_row * kPad + l_col) =
      A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0)) : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(sm.ab.a[0] + (l_row + 32) * kPad + l_col) =
      A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1)) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    *reinterpret_cast<uint4*>(sm.ab.b[0] + (l_row + it * 32) * kPad + l_col) =
        B_ptr[it] ? __ldcs(reinterpret_cast<const uint4*>(B_ptr[it])) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  for (int kt = 0; kt < num_k; ++kt) {
    const int st = kt & 1;
    const int nxt_st = st ^ 1;
    uint4 pa0, pa1, pb[4];
    if (kt + 1 < num_k) {
      const int k_off = (kt + 1) * kBK;
      pa0 = A_ptr0 ? __ldg(reinterpret_cast<const uint4*>(A_ptr0 + k_off)) : make_uint4(0, 0, 0, 0);
      pa1 = A_ptr1 ? __ldg(reinterpret_cast<const uint4*>(A_ptr1 + k_off)) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        pb[it] = B_ptr[it] ? __ldcs(reinterpret_cast<const uint4*>(B_ptr[it] + k_off)) : make_uint4(0, 0, 0, 0);
      }
    }

#pragma unroll
    for (int kk = 0; kk < kBK; kk += 8) {
      uint4 b01[2];
      b01[0] = *reinterpret_cast<const uint4*>(sm.ab.b[st] + (wn * 64 + 0 * 32 + qp * 8 + r) * kPad + kk);
      b01[1] = *reinterpret_cast<const uint4*>(sm.ab.b[st] + (wn * 64 + 1 * 32 + qp * 8 + r) * kPad + kk);
      const unsigned* B0 = reinterpret_cast<const unsigned*>(&b01[0]);
      const unsigned* B1 = reinterpret_cast<const unsigned*>(&b01[1]);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(sm.ab.a[st] + (wm * 32 + mb * 8 + r) * kPad + kk);
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        SM70_MMA_8N8K4_RC(acc[mb][0], A0[0], A0[1], B0[0], B0[1]);
        SM70_MMA_8N8K4_RC(acc[mb][0], A0[2], A0[3], B0[2], B0[3]);
        SM70_MMA_8N8K4_RC(acc[mb][1], A0[0], A0[1], B1[0], B1[1]);
        SM70_MMA_8N8K4_RC(acc[mb][1], A0[2], A0[3], B1[2], B1[3]);
      }
    }

    if (kt + 1 < num_k) {
      *reinterpret_cast<uint4*>(sm.ab.a[nxt_st] + l_row * kPad + l_col) = pa0;
      *reinterpret_cast<uint4*>(sm.ab.a[nxt_st] + (l_row + 32) * kPad + l_col) = pa1;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        *reinterpret_cast<uint4*>(sm.ab.b[nxt_st] + (l_row + it * 32) * kPad + l_col) = pb[it];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = wm * 32 + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int slot = s_slots[lrow];
        const int col = n_base + wn * 64 + nb * 32 + qp * 8 +
                        ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (slot < num_valid_slots && col < H) {
          down_out[(size_t)slot * H + col] = __float2half_rn(acc[mb][nb][i] * s_wts[lrow]);
        }
      }
    }
  }
}

#undef SM70_MMA_8N8K4_RC

// ============================================================================
// Host Dispatch Wrappers
// ============================================================================
void decode_direct(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out_opt,
    torch::Tensor activated,
    torch::Tensor out) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w13.size(0));
  const int I = static_cast<int>(w2.size(2));
  const int topk = static_cast<int>(topk_ids.size(1));
  if (M == 0) return;

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const size_t smem_w13 = (size_t)(H >> 3) * sizeof(uint4);
  dim3 grid_w13((I + 3) / 4, M * topk);
  fp16_moe_decode_w13_silu_kernel<<<grid_w13, 256, smem_w13, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(w13.data_ptr()),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(activated.data_ptr()),
      H, I, topk, E);

  const size_t smem_w2 = (size_t)topk * (size_t)(I >> 3) * sizeof(uint4);
  dim3 grid_w2((H + 15) / 16, M);
  const __half* shared_ptr = shared_out_opt.has_value()
                                 ? reinterpret_cast<const __half*>(shared_out_opt->data_ptr())
                                 : nullptr;
  fp16_moe_decode_w2_reduce_kernel<<<grid_w2, 256, smem_w2, stream>>>(
      reinterpret_cast<const __half*>(activated.data_ptr()),
      reinterpret_cast<const __half*>(w2.data_ptr()),
      topk_ids.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      shared_ptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      H, I, topk, E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_paired2(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out_opt,
    torch::Tensor pairs_buf,
    torch::Tensor pair_count_buf,
    torch::Tensor activated,
    torch::Tensor down_out,
    torch::Tensor out) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w13.size(0));
  const int I = static_cast<int>(w2.size(2));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int num_routes = M * topk;
  const int max_pairs = static_cast<int>(pairs_buf.size(0));
  if (M == 0) return;

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  build_expert_pairs_kernel<<<1, 256, (size_t)num_routes * sizeof(int32_t), stream>>>(
      topk_ids.data_ptr<int32_t>(),
      pairs_buf.data_ptr<int32_t>(),
      pair_count_buf.data_ptr<int32_t>(),
      num_routes, E);

  const size_t smem_w13 = 2ull * (size_t)(H >> 3) * sizeof(uint4);
  dim3 grid_w13((I + 3) / 4, max_pairs);
  fp16_moe_decode_w13_paired2_kernel<<<grid_w13, 256, smem_w13, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(w13.data_ptr()),
      pairs_buf.data_ptr<int32_t>(),
      pair_count_buf.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(activated.data_ptr()),
      H, I, topk);

  const size_t smem_w2 = 2ull * (size_t)(I >> 3) * sizeof(uint4);
  dim3 grid_w2((H + 15) / 16, max_pairs);
  fp16_moe_decode_w2_paired2_kernel<<<grid_w2, 256, smem_w2, stream>>>(
      reinterpret_cast<const __half*>(activated.data_ptr()),
      reinterpret_cast<const __half*>(w2.data_ptr()),
      topk_weights.data_ptr<float>(),
      pairs_buf.data_ptr<int32_t>(),
      pair_count_buf.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(down_out.data_ptr()),
      H, I);

  const __half* shared_ptr = shared_out_opt.has_value()
                                 ? reinterpret_cast<const __half*>(shared_out_opt->data_ptr())
                                 : nullptr;
  fp16_moe_reduce_topk_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(down_out.data_ptr()),
      shared_ptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      M, topk, H >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_w13_silu(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded,
    torch::Tensor activated,
    int64_t topk) {
  c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w13.size(0));
  const int I = static_cast<int>(activated.size(1));
  const int max_m_blocks = static_cast<int>(expert_ids.size(0));
  if (M == 0 || max_m_blocks == 0) return;

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((I + 63) / 64, max_m_blocks);
  fp16_hmma_grouped_w13_silu_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(w13.data_ptr()),
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(activated.data_ptr()),
      M * static_cast<int>(topk), E, I, H, static_cast<int>(topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_w2(
    torch::Tensor activated,
    torch::Tensor w2,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded,
    torch::Tensor topk_weights,
    torch::Tensor down_out) {
  c10::cuda::CUDAGuard guard(activated.device());
  const int num_valid_slots = static_cast<int>(activated.size(0));
  const int I = static_cast<int>(activated.size(1));
  const int E = static_cast<int>(w2.size(0));
  const int H = static_cast<int>(w2.size(1));
  const int max_m_blocks = static_cast<int>(expert_ids.size(0));
  if (num_valid_slots == 0 || max_m_blocks == 0) return;

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((H + 127) / 128, max_m_blocks);
  fp16_hmma_grouped_w2_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(activated.data_ptr()),
      reinterpret_cast<const __half*>(w2.data_ptr()),
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      reinterpret_cast<__half*>(down_out.data_ptr()),
      num_valid_slots, E, H, I);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void reduce_topk(
    torch::Tensor down_out,
    c10::optional<torch::Tensor> shared_out_opt,
    torch::Tensor out) {
  c10::cuda::CUDAGuard guard(down_out.device());
  const int M = static_cast<int>(down_out.size(0));
  const int topk = static_cast<int>(down_out.size(1));
  const int H = static_cast<int>(down_out.size(2));
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* shared_ptr = shared_out_opt.has_value()
                                 ? reinterpret_cast<const __half*>(shared_out_opt->data_ptr())
                                 : nullptr;
  fp16_moe_reduce_topk_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(down_out.data_ptr()),
      shared_ptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      M, topk, H >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sglang::sm70_fp16_moe_v100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_direct", &sglang::sm70_fp16_moe_v100::decode_direct);
  m.def("decode_paired2", &sglang::sm70_fp16_moe_v100::decode_paired2);
  m.def("prefill_w13_silu", &sglang::sm70_fp16_moe_v100::prefill_w13_silu);
  m.def("prefill_w2", &sglang::sm70_fp16_moe_v100::prefill_w2);
  m.def("reduce_topk", &sglang::sm70_fp16_moe_v100::reduce_topk);
}
