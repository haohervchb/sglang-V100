#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace nc {
namespace {

// ============================================================================
// Pure-Volta (SM70) QPN4 INT4 Group-64 Persistent HMMA884 LM Head
// + Exact FP16 Stage-2 Candidate Certification (32 cands/rank = 128 globally!)
// Strictly ZERO local/stack spills (STACK: 0, LOCAL: 0), zero PTXAS LICM UB.
// ============================================================================

constexpr int kQpn4LmGridX = 320;  // 4 CTAs/SM x 80 SMs on Tesla V100

#define NC_QPN4_MMA_8N8K4(acc, a0, a1, b0, b1)                               \
  asm volatile(                                                              \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                     \
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "                                   \
      "{%8, %9}, {%10, %11}, "                                               \
      "{%0, %1, %2, %3, %4, %5, %6, %7};\n"                                  \
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),              \
        "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])               \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

// Offset-binary signed INT4 (u4 = qi + 8 in [0, 15]) -> exact FP16 in [-8, +7].
// Nibble layout in q: (k0,k2,k4,k6) in bits [0,4,8,12], (k1,k3,k5,k7) in [16,20,24,28].
__device__ __forceinline__ void qpn4_int4x8_to_half2x4(unsigned q, __half2 out[4]) {
  constexpr unsigned kMask = 0x000f000fu;
  constexpr unsigned kBias = 0x64006400u;
  const __half2 kOff = __float2half2_rn(1032.0f);
  const unsigned v0 = (q & kMask) | kBias;
  const unsigned v1 = ((q >> 4) & kMask) | kBias;
  const unsigned v2 = ((q >> 8) & kMask) | kBias;
  const unsigned v3 = ((q >> 12) & kMask) | kBias;
  out[0] = __hsub2(*reinterpret_cast<const __half2*>(&v0), kOff);
  out[1] = __hsub2(*reinterpret_cast<const __half2*>(&v1), kOff);
  out[2] = __hsub2(*reinterpret_cast<const __half2*>(&v2), kOff);
  out[3] = __hsub2(*reinterpret_cast<const __half2*>(&v3), kOff);
}

__device__ __forceinline__ void qpn4_insert_top4(
    float val, int32_t id,
    float& b1, int32_t& i1, float& b2, int32_t& i2,
    float& b3, int32_t& i3, float& b4, int32_t& i4) {
  if (val > b1 || (val == b1 && id < i1)) {
    b4 = b3; i4 = i3;
    b3 = b2; i3 = i2;
    b2 = b1; i2 = i1;
    b1 = val; i1 = id;
  } else if (val > b2 || (val == b2 && id < i2)) {
    b4 = b3; i4 = i3;
    b3 = b2; i3 = i2;
    b2 = val; i2 = id;
  } else if (val > b3 || (val == b3 && id < i3)) {
    b4 = b3; i4 = i3;
    b3 = val; i3 = id;
  } else if (val > b4 || (val == b4 && id < i4)) {
    b4 = val; i4 = id;
  }
}

__device__ __forceinline__ int qpn4_swiz32(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

// ============================================================================
// 1. Load-Time QPN4 Group-64 Symmetric Quantizer & HMMA884 Packer
//    src: [N, K] FP16 -> dst_codes: [N/32, K/32, 32] uint4, dst_scales: [K/64, N] FP16
// ============================================================================
__global__ void __launch_bounds__(64, 8)
qpn4_quant_pack_fp16_kernel(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    __half* __restrict__ dst_scales_f16,
    int n, int k) {
  __shared__ float s_wmax[2];
  __shared__ __align__(16) uint8_t s_u4[64];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb64  = static_cast<int>(blockIdx.y);
  const int tid   = static_cast<int>(threadIdx.x);  // 0..63
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  if (g_row >= n) return;

  const float v = __half2float(
      __ldg(src + static_cast<size_t>(g_row) * k + kb64 * 64 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(s_wmax[0], s_wmax[1]);
  const float scale = gmax * (1.0f / 7.0f);
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float clamped = isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb64) * n + g_row] = __float2half_rn(clamped);
  }

  int qi = __float2int_rn(v * inv_scale);
  if (qi < -7) qi = -7;
  if (qi > 7)  qi = 7;
  s_u4[tid] = static_cast<uint8_t>(qi + 8);
  __syncthreads();

  if (tid < 2) {
    const uint8_t* u_src = s_u4 + tid * 32;
    unsigned q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
#pragma unroll
    for (int lk = 0; lk < 8; ++lk) {
      const int sh = ((lk & 1) << 4) + ((lk >> 1) << 2);
      q0 |= (static_cast<unsigned>(u_src[lk + 0])  & 0xfu) << sh;
      q1 |= (static_cast<unsigned>(u_src[lk + 8])  & 0xfu) << sh;
      q2 |= (static_cast<unsigned>(u_src[lk + 16]) & 0xfu) << sh;
      q3 |= (static_cast<unsigned>(u_src[lk + 24]) & 0xfu) << sh;
    }
    const int tile = g_row >> 5;
    const int c = g_row & 31;
    const int q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
    const int groups_k32 = k >> 5;
    const int g32 = kb64 * 2 + tid;
    reinterpret_cast<uint4*>(dst_codes)
        [(static_cast<size_t>(tile) * groups_k32 + g32) * 32 + q_lane] =
            make_uint4(q0, q1, q2, q3);
  }
}

// ============================================================================
// 2. Stage-1 Persistent HMMA884 QPN4 LM Head (kK = 3072, M <= 16, 320 CTAs)
//    - 2-deep __ldcs prefetch, register-resident top-4 per CTA (RowGroups==1)
//    - Outputs part_val[4 * 320 * 64] & part_id[4 * 320 * 64] (indexed [slot][bid][row])
// ============================================================================
template <int RowGroups, int kK = 3072>
__global__ void __launch_bounds__(256, RowGroups <= 1 ? 4 : 3)
qpn4_lm_stage1_direct_kernel(
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ group_scales,
    const __half* __restrict__ input,
    float* __restrict__ part_val,   // [4, 320, 64]
    int32_t* __restrict__ part_id,  // [4, 320, 64]
    int n, int m, int vocab_offset) {
  static_assert((kK % 512) == 0);
  constexpr int kGroups32 = kK >> 5;       // 96
  constexpr int kKbPerWarp = (kK >> 6) / 8;// 6
  constexpr int kSmRows = (RowGroups > 1) ? (RowGroups * 8) : 1;
  constexpr int kPlaneStride = kQpn4LmGridX * 64;

  __shared__ __align__(16) float s_part[8][8][33];
  __shared__ float s_best_v[kSmRows], s_best_v2[kSmRows], s_best_v3[kSmRows], s_best_v4[kSmRows];
  __shared__ int32_t s_best_i[kSmRows], s_best_i2[kSmRows], s_best_i3[kSmRows], s_best_i4[kSmRows];

  const int bid = static_cast<int>(blockIdx.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  float reg_b1 = -3.402823466e+38f, reg_b2 = -3.402823466e+38f;
  float reg_b3 = -3.402823466e+38f, reg_b4 = -3.402823466e+38f;
  int32_t reg_i1 = 0x7fffffff, reg_i2 = 0x7fffffff;
  int32_t reg_i3 = 0x7fffffff, reg_i4 = 0x7fffffff;

  if constexpr (RowGroups > 1) {
    if (tid < RowGroups * 8) {
      s_best_v[tid]  = -3.402823466e+38f; s_best_i[tid]  = 0x7fffffff;
      s_best_v2[tid] = -3.402823466e+38f; s_best_i2[tid] = 0x7fffffff;
      s_best_v3[tid] = -3.402823466e+38f; s_best_i3[tid] = 0x7fffffff;
      s_best_v4[tid] = -3.402823466e+38f; s_best_i4[tid] = 0x7fffffff;
    }
    __syncthreads();
  }

  const int n_tiles32 = n >> 5;
  const int safe_row = (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += kQpn4LmGridX) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg)
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;

    const uint4* cp_tile =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * kGroups32 + warp * (kKbPerWarp * 2)) * 32 + lane;

#pragma unroll 1
    for (int kb_i = 0; kb_i < kKbPerWarp; ++kb_i) {
      const int kb64 = warp * kKbPerWarp + kb_i;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb64) * n + col_base + lane));

      float sub[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg)
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;

      uint4 q_cur = __ldcs(cp_tile + kb_i * 64);
#pragma unroll
      for (int h32 = 0; h32 < 2; ++h32) {
        uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (h32 == 0) q_nxt = __ldcs(cp_tile + kb_i * 64 + 32);
        const unsigned qw[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        q_cur = q_nxt;
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int k_base = kb64 * 64 + h32 * 32 + h16 * 16;
          __half2 bw[8];
          qpn4_int4x8_to_half2x4(qw[h16 * 2 + 0], bw + 0);
          qpn4_int4x8_to_half2x4(qw[h16 * 2 + 1], bw + 4);
          const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int mg = 0; mg < RowGroups; ++mg) {
            const int r_glob = row_tile_base + mg * 8 + row;
            const int r_eff = (r_glob < m) ? r_glob : safe_row;
            const __half* xp = input + static_cast<size_t>(r_eff) * kK + k_base;
            const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            NC_QPN4_MMA_8N8K4(sub[mg], in01.x, in01.y, b[0], b[1]);
            NC_QPN4_MMA_8N8K4(sub[mg], in01.z, in01.w, b[2], b[3]);
            NC_QPN4_MMA_8N8K4(sub[mg], in23.x, in23.y, b[4], b[5]);
            NC_QPN4_MMA_8N8K4(sub[mg], in23.z, in23.w, b[6], b[7]);
          }
        }
      }

      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int out_c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        s_part[warp][out_r][out_c] = tot[mg][i];
      }
      __syncthreads();
      const int out_row = row_tile_base + mg * 8 + warp;
      if (out_row < m) {
        const float orig_val =
            (s_part[0][warp][lane] + s_part[1][warp][lane]) +
            (s_part[2][warp][lane] + s_part[3][warp][lane]) +
            (s_part[4][warp][lane] + s_part[5][warp][lane]) +
            (s_part[6][warp][lane] + s_part[7][warp][lane]);
        const int32_t orig_id = vocab_offset + col_base + lane;
        float val = orig_val;
        int32_t id = orig_id;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
          if (ov > val || (ov == val && oi < id)) { val = ov; id = oi; }
        }
        if constexpr (RowGroups == 1) {
          if (val > reg_b4 || (val == reg_b4 && id < reg_i4)) {
            qpn4_insert_top4(val, id, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3, reg_i3, reg_b4, reg_i4);
            float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
            int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
            for (int ext = 0; ext < 3; ++ext) {
              float mv = cv; int32_t mi = ci;
#pragma unroll
              for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
              }
              if (!(mv > reg_b4 || (mv == reg_b4 && mi < reg_i4))) break;
              qpn4_insert_top4(mv, mi, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3, reg_i3, reg_b4, reg_i4);
              if (ci == mi) { cv = -3.402823466e+38f; ci = 0x7fffffff; }
            }
          }
        } else {
          const int s_r = mg * 8 + warp;
          float b4 = s_best_v4[s_r];
          int32_t i4 = s_best_i4[s_r];
          if (val > b4 || (val == b4 && id < i4)) {
            float b1 = s_best_v[s_r], b2 = s_best_v2[s_r], b3 = s_best_v3[s_r];
            int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r], i3 = s_best_i3[s_r];
            qpn4_insert_top4(val, id, b1, i1, b2, i2, b3, i3, b4, i4);
            float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
            int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
            for (int ext = 0; ext < 3; ++ext) {
              float mv = cv; int32_t mi = ci;
#pragma unroll
              for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
              }
              if (!(mv > b4 || (mv == b4 && mi < i4))) break;
              qpn4_insert_top4(mv, mi, b1, i1, b2, i2, b3, i3, b4, i4);
              if (ci == mi) { cv = -3.402823466e+38f; ci = 0x7fffffff; }
            }
            if (lane == 0) {
              s_best_v[s_r]  = b1; s_best_i[s_r]  = i1;
              s_best_v2[s_r] = b2; s_best_i2[s_r] = i2;
              s_best_v3[s_r] = b3; s_best_i3[s_r] = i3;
              s_best_v4[s_r] = b4; s_best_i4[s_r] = i4;
            }
          }
        }
      }
      if (mg + 1 < RowGroups || tile32 + kQpn4LmGridX < n_tiles32) {
        __syncthreads();
      }
    }
  }

  if constexpr (RowGroups == 1) {
    if (lane == 0) {
      const int out_row = row_tile_base + warp;
      if (out_row < m) {
        const int off = bid * 64 + out_row;
        part_val[0 * kPlaneStride + off] = reg_b1; part_id[0 * kPlaneStride + off] = reg_i1;
        part_val[1 * kPlaneStride + off] = reg_b2; part_id[1 * kPlaneStride + off] = reg_i2;
        part_val[2 * kPlaneStride + off] = reg_b3; part_id[2 * kPlaneStride + off] = reg_i3;
        part_val[3 * kPlaneStride + off] = reg_b4; part_id[3 * kPlaneStride + off] = reg_i4;
      }
    }
  } else {
    __syncthreads();
    if (tid < RowGroups * 8) {
      const int out_row = row_tile_base + tid;
      if (out_row < m) {
        const int off = bid * 64 + out_row;
        part_val[0 * kPlaneStride + off] = s_best_v[tid];  part_id[0 * kPlaneStride + off] = s_best_i[tid];
        part_val[1 * kPlaneStride + off] = s_best_v2[tid]; part_id[1 * kPlaneStride + off] = s_best_i2[tid];
        part_val[2 * kPlaneStride + off] = s_best_v3[tid]; part_id[2 * kPlaneStride + off] = s_best_i3[tid];
        part_val[3 * kPlaneStride + off] = s_best_v4[tid]; part_id[3 * kPlaneStride + off] = s_best_i4[tid];
      }
    }
  }
}

// ============================================================================
// 3. Stage-1 SMEM-Staged BM in {32, 64}, BN=128, BK=64 HMMA884 QPN4 LM Head
//    For M = 17..64 (and 65..128 in 2 passes): 4x less input L2 traffic, 0 spills!
// ============================================================================
__device__ __forceinline__ void qpn4_store_sb_tile(
    __half (&sB)[2][128][32], int kh, int row_smem, int sw_b_st, bool valid_b,
    uint4 pf_q, __half pf_sc) {
  __half* dst = &sB[kh][row_smem][0];
  if (valid_b) {
    const __half2 sc2 = __half2half2(pf_sc);
    const unsigned qw[4] = {pf_q.x, pf_q.y, pf_q.z, pf_q.w};
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      __half2 h[4];
      qpn4_int4x8_to_half2x4(qw[k8], h);
      h[0] = __hmul2(h[0], sc2);
      h[1] = __hmul2(h[1], sc2);
      h[2] = __hmul2(h[2], sc2);
      h[3] = __hmul2(h[3], sc2);
      *reinterpret_cast<uint4*>(dst + (k8 ^ sw_b_st) * 8) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&h[0]),
          *reinterpret_cast<const uint32_t*>(&h[1]),
          *reinterpret_cast<const uint32_t*>(&h[2]),
          *reinterpret_cast<const uint32_t*>(&h[3]));
    }
  } else {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      *reinterpret_cast<uint4*>(dst + (k8 ^ sw_b_st) * 8) = z4;
    }
  }
}

template <int BM>
__global__ void __launch_bounds__(256, 2)
qpn4_lm_stage1_tiled_kernel(
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ group_scales,
    const __half* __restrict__ input,
    float* __restrict__ part_val,   // [4, 320, 64]
    int32_t* __restrict__ part_id,  // [4, 320, 64]
    int n, int m, int k, int vocab_offset) {
  static_assert(BM == 32 || BM == 64);
  constexpr int kPartCols = (BM == 32) ? 130 : 66;
  constexpr int kPlaneStride = kQpn4LmGridX * 64;
  union SmemBuf {
    struct {
      alignas(16) __half sA[2][BM][32];
      alignas(16) __half sB[2][128][32];
    } tile;
    alignas(16) float sPart[BM][kPartCols];
  };
  __shared__ SmemBuf smem;
  __shared__ float s_best_v[BM], s_best_v2[BM], s_best_v3[BM], s_best_v4[BM];
  __shared__ int32_t s_best_i[BM], s_best_i2[BM], s_best_i3[BM], s_best_i4[BM];

  const int bid = static_cast<int>(blockIdx.x);
  const int gx = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;

  if (tid < BM) {
    s_best_v[tid]  = -3.402823466e+38f; s_best_i[tid]  = 0x7fffffff;
    s_best_v2[tid] = -3.402823466e+38f; s_best_i2[tid] = 0x7fffffff;
    s_best_v3[tid] = -3.402823466e+38f; s_best_i3[tid] = 0x7fffffff;
    s_best_v4[tid] = -3.402823466e+38f; s_best_i4[tid] = 0x7fffffff;
  }
  __syncthreads();

  const int n_tiles32 = n >> 5;
  const int n_tiles128 = (n_tiles32 + 3) >> 2;
  const int groups_k32 = k >> 5;
  const int num_k64 = k >> 6;
  const int k_u4 = k >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int ar0 = tid >> 3;
  const int xc = tid & 7;
  const int kh_a = xc >> 2;
  const int k8_a = xc & 3;
  const int sw_a_st = qpn4_swiz32(ar0);
  const int safe_ar0 = (ar0 < m) ? ar0 : (m - 1);
  const int safe_ar1 = ((ar0 + 32) < m) ? (ar0 + 32) : (m - 1);
  const uint4* const ap0 = reinterpret_cast<const uint4*>(input) + static_cast<size_t>(safe_ar0) * k_u4 + xc;
  const uint4* const ap1 = reinterpret_cast<const uint4*>(input) + static_cast<size_t>(safe_ar1) * k_u4 + xc;

  const int wt = w >> 1;
  const int kh = w & 1;
  const int col_b = ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3);
  const int row_smem = wt * 32 + col_b;
  const int sw_b_st = qpn4_swiz32(row_smem);

  const int wn = (BM == 32) ? (w >> 1) : ((w >= 4) ? 1 : 0);
  const int wm = (BM == 32) ? (w & 1) : (w - wn * 4);
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int a_r0 = wm * 16 + in_q;
  const int br0 = wn * ((BM == 32) ? 32 : 64) + ((lane >> 2) & 3) * 8 + in_q;
  const int sw_a0 = qpn4_swiz32(a_r0);
  const int sw_b = qpn4_swiz32(br0);

  for (int tile128 = bid; tile128 < n_tiles128; tile128 += gx) {
    const int tile32 = tile128 * 4 + wt;
    const bool valid_b = (tile32 < n_tiles32);
    const int safe_t32 = valid_b ? tile32 : 0;
    const int g_col = safe_t32 * 32 + col_b;
    const uint4* const c_base =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(safe_t32) * groups_k32 + kh) * 32u + lane;
    const __half* const s_col = group_scales + g_col;

    {
      const uint4 a0 = (ar0 < m) ? __ldg(ap0) : z4;
      *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a0;
      if constexpr (BM == 64) {
        const uint4 a1 = ((ar0 + 32) < m) ? __ldg(ap1) : z4;
        *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a1;
      }
      const uint4 pf_q = valid_b ? __ldcs(c_base) : z4;
      const __half pf_sc = valid_b ? __ldg(s_col) : __float2half_rn(0.0f);
      qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, pf_q, pf_sc);
    }
    __syncthreads();

    float c00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 a_pf0 = z4, a_pf1 = z4, q_pf = z4;
    __half sc_pf = __float2half_rn(0.0f);

#pragma unroll 1
    for (int ks = 0; ks < num_k64; ++ks) {
      const int nks = ks + 1;
      const bool has_next = (nks < num_k64);
      if (has_next) {
        const size_t a_off = static_cast<size_t>(nks) * 8u;
        a_pf0 = (ar0 < m) ? __ldg(ap0 + a_off) : z4;
        if constexpr (BM == 64) {
          a_pf1 = ((ar0 + 32) < m) ? __ldg(ap1 + a_off) : z4;
        }
        if (valid_b) {
          q_pf = __ldcs(c_base + static_cast<size_t>(nks) * 64u);
          sc_pf = __ldg(s_col + static_cast<size_t>(nks) * n);
        }
      }

#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
          const uint4 bv0 = *reinterpret_cast<const uint4*>(&smem.tile.sB[h][br0][(k8 ^ sw_b) * 8]);
          const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[h][a_r0][(k8 ^ sw_a0) * 8]);
          const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[h][a_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
          if constexpr (BM == 64) {
            const uint4 bv1 = *reinterpret_cast<const uint4*>(&smem.tile.sB[h][br0 + 32][(k8 ^ sw_b) * 8]);
            NC_QPN4_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
            NC_QPN4_MMA_8N8K4(c01, av0.x, av0.y, bv1.x, bv1.y);
            NC_QPN4_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
            NC_QPN4_MMA_8N8K4(c11, av1.x, av1.y, bv1.x, bv1.y);
            NC_QPN4_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
            NC_QPN4_MMA_8N8K4(c01, av0.z, av0.w, bv1.z, bv1.w);
            NC_QPN4_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
            NC_QPN4_MMA_8N8K4(c11, av1.z, av1.w, bv1.z, bv1.w);
          } else {
            NC_QPN4_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
            NC_QPN4_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
            NC_QPN4_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
            NC_QPN4_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
          }
        }
      }

      if (has_next) {
        __syncthreads();
        *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a_pf0;
        if constexpr (BM == 64) {
          *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a_pf1;
        }
        qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, q_pf, sc_pf);
        __syncthreads();
      }
    }

    const int quad = (lane >> 2) & 3;
    const int r_e_off = ((lane & 16) >> 2) + (lane & 1);
    const int col_in_32 = quad * 8 + (lane & 2);
    auto stage_acc = [&](const float acc[8], int f_idx, int sm_c) {
      const int re = wm * 16 + f_idx * 8 + r_e_off;
      const int ro = re + 2;
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 0]) = make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 4]) = make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 0]) = make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 4]) = make_float2(acc[6], acc[7]);
    };

    auto reduce_chunk32 = [&](int s_r, int sm_c0, int glob_c0) {
      const int gc = glob_c0 + lane;
      const float orig_val = (gc < n) ? smem.sPart[s_r][sm_c0 + lane] : -3.402823466e+38f;
      const int32_t orig_id = (gc < n) ? (vocab_offset + gc) : 0x7fffffff;
      float val = orig_val;
      int32_t id = orig_id;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
        if (ov > val || (ov == val && oi < id)) { val = ov; id = oi; }
      }
      float b4 = s_best_v4[s_r];
      int32_t i4 = s_best_i4[s_r];
      if (val > b4 || (val == b4 && id < i4)) {
        float b1 = s_best_v[s_r], b2 = s_best_v2[s_r], b3 = s_best_v3[s_r];
        int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r], i3 = s_best_i3[s_r];
        qpn4_insert_top4(val, id, b1, i1, b2, i2, b3, i3, b4, i4);
        float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
        int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
        for (int ext = 0; ext < 3; ++ext) {
          float mv = cv; int32_t mi = ci;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
          }
          if (!(mv > b4 || (mv == b4 && mi < i4))) break;
          qpn4_insert_top4(mv, mi, b1, i1, b2, i2, b3, i3, b4, i4);
          if (ci == mi) { cv = -3.402823466e+38f; ci = 0x7fffffff; }
        }
        if (lane == 0) {
          s_best_v[s_r]  = b1; s_best_i[s_r]  = i1;
          s_best_v2[s_r] = b2; s_best_i2[s_r] = i2;
          s_best_v3[s_r] = b3; s_best_i3[s_r] = i3;
          s_best_v4[s_r] = b4; s_best_i4[s_r] = i4;
        }
      }
    };

    const int tile_col0 = tile128 * 128;
    constexpr int kRowsPerWarp = BM / 8;
    if constexpr (BM == 32) {
      __syncthreads();
      stage_acc(c00, 0, wn * 32 + col_in_32);
      stage_acc(c10, 1, wn * 32 + col_in_32);
      __syncthreads();
#pragma unroll
      for (int u = 0; u < kRowsPerWarp; ++u) {
        const int s_r = w * kRowsPerWarp + u;
        if (s_r >= m) break;
#pragma unroll
        for (int c32 = 0; c32 < 4; ++c32) reduce_chunk32(s_r, c32 * 32, tile_col0 + c32 * 32);
      }
    } else {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wn == pass) {
          stage_acc(c00, 0, col_in_32);
          stage_acc(c01, 0, 32 + col_in_32);
          stage_acc(c10, 1, col_in_32);
          stage_acc(c11, 1, 32 + col_in_32);
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
          const int s_r = w * kRowsPerWarp + u;
          if (s_r >= m) break;
          reduce_chunk32(s_r, 0,  tile_col0 + pass * 64);
          reduce_chunk32(s_r, 32, tile_col0 + pass * 64 + 32);
        }
      }
    }
    if (tile128 + gx < n_tiles128) __syncthreads();
  }

  __syncthreads();
  if (tid < m && tid < BM) {
    const int off = bid * 64 + tid;
    part_val[0 * kPlaneStride + off] = s_best_v[tid];  part_id[0 * kPlaneStride + off] = s_best_i[tid];
    part_val[1 * kPlaneStride + off] = s_best_v2[tid]; part_id[1 * kPlaneStride + off] = s_best_i2[tid];
    part_val[2 * kPlaneStride + off] = s_best_v3[tid]; part_id[2 * kPlaneStride + off] = s_best_i3[tid];
    part_val[3 * kPlaneStride + off] = s_best_v4[tid]; part_id[3 * kPlaneStride + off] = s_best_i4[tid];
  }
}

// ============================================================================
// 4. Stage-2 Exact FP16 Certification (32 cands/rank = 128 globally across TP4!)
//    Stages row's activation in SMEM (6 KiB for K=3072), certifies 4 rows/warp
//    with 4-way interleaved __ldcs (100% safe non-null ptrs -> zero LICM UB!).
// ============================================================================
template <int kK = 3072>
__global__ void __launch_bounds__(256, 2)
qpn4_lm_certify_stage2_kernel(
    const __half* __restrict__ input,
    const __half* __restrict__ fp16_weight,
    const float* __restrict__ part_val,   // [4, 320, 64]
    const int32_t* __restrict__ part_id,  // [4, 320, 64]
    float* __restrict__ out_vals,         // [m]
    int32_t* __restrict__ out_ids,        // [m]
    int m, int n, int vocab_offset) {
  constexpr int kPlaneStride = kQpn4LmGridX * 64;
  constexpr int kKU4 = kK >> 3;  // 384 uint4 = 6144 B
  __shared__ __align__(16) uint4 s_x4[kKU4];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* const in_u4 = reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * kK);
#pragma unroll
  for (int idx = tid; idx < kKU4; idx += 256) {
    s_x4[idx] = __ldg(in_u4 + idx);
  }
  __syncthreads();

  const int b_base = warp * 40;
  const int off_l = (b_base + lane) * 64 + row;
  float v0 = part_val[0 * kPlaneStride + off_l]; int32_t id0 = part_id[0 * kPlaneStride + off_l];
  float v1 = part_val[1 * kPlaneStride + off_l]; int32_t id1 = part_id[1 * kPlaneStride + off_l];
  float v2 = part_val[2 * kPlaneStride + off_l]; int32_t id2 = part_id[2 * kPlaneStride + off_l];
  float v3 = part_val[3 * kPlaneStride + off_l]; int32_t id3 = part_id[3 * kPlaneStride + off_l];

  const int b_ex = b_base + 32 + (lane >> 2);
  const int p_ex = lane & 3;
  const int off_ex = p_ex * kPlaneStride + b_ex * 64 + row;
  float v4 = part_val[off_ex];
  int32_t id4 = part_id[off_ex];

  auto pick_next = [&]() -> int32_t {
    float mv = v0; int32_t mi = id0;
    if (v1 > mv || (v1 == mv && id1 < mi)) { mv = v1; mi = id1; }
    if (v2 > mv || (v2 == mv && id2 < mi)) { mv = v2; mi = id2; }
    if (v3 > mv || (v3 == mv && id3 < mi)) { mv = v3; mi = id3; }
    if (v4 > mv || (v4 == mv && id4 < mi)) { mv = v4; mi = id4; }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (id0 == mi) v0 = -3.402823466e+38f;
    if (id1 == mi) v1 = -3.402823466e+38f;
    if (id2 == mi) v2 = -3.402823466e+38f;
    if (id3 == mi) v3 = -3.402823466e+38f;
    if (id4 == mi) v4 = -3.402823466e+38f;
    return mi;
  };

  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3, const uint4& w4) -> float {
    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w4.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w4.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w4.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w4.w));
    dot = fmaf(x0.x, w0.x, dot); dot = fmaf(x0.y, w0.y, dot);
    dot = fmaf(x1.x, w1.x, dot); dot = fmaf(x1.y, w1.y, dot);
    dot = fmaf(x2.x, w2.x, dot); dot = fmaf(x2.y, w2.y, dot);
    dot = fmaf(x3.x, w3.x, dot); dot = fmaf(x3.y, w3.y, dot);
    return dot;
  };

  // Pick top-4 per warp (32 distinct exact FP16 rows certified per rank = 128 globally!)
  const int32_t mi0 = pick_next();
  const int32_t mi1 = pick_next();
  const int32_t mi2 = pick_next();
  const int32_t mi3 = pick_next();

  const int c0 = mi0 - vocab_offset;
  const int c1 = mi1 - vocab_offset;
  const int c2 = mi2 - vocab_offset;
  const int c3 = mi3 - vocab_offset;
  const bool ok0 = (mi0 != 0x7fffffff && c0 >= 0 && c0 < n);
  const bool ok1 = (mi1 != 0x7fffffff && c1 >= 0 && c1 < n);
  const bool ok2 = (mi2 != 0x7fffffff && c2 >= 0 && c2 < n);
  const bool ok3 = (mi3 != 0x7fffffff && c3 >= 0 && c3 < n);

  // Safe non-null pointers (clamped to row 0 when !ok) -> 0 PTXAS LICM UB!
  const uint4* w_u4_0 = reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(ok0 ? c0 : 0) * kK);
  const uint4* w_u4_1 = reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(ok1 ? c1 : 0) * kK);
  const uint4* w_u4_2 = reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(ok2 ? c2 : 0) * kK);
  const uint4* w_u4_3 = reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(ok3 ? c3 : 0) * kK);

  float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
#pragma unroll 4
  for (int idx = lane; idx < kKU4; idx += 32) {
    const uint4 w4_0 = __ldcs(w_u4_0 + idx);
    const uint4 w4_1 = __ldcs(w_u4_1 + idx);
    const uint4 w4_2 = __ldcs(w_u4_2 + idx);
    const uint4 w4_3 = __ldcs(w_u4_3 + idx);
    const uint4 x4 = s_x4[idx];
    const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&x4.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&x4.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&x4.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&x4.w));
    dot0 = acc_dot(dot0, x0, x1, x2, x3, w4_0);
    dot1 = acc_dot(dot1, x0, x1, x2, x3, w4_1);
    dot2 = acc_dot(dot2, x0, x1, x2, x3, w4_2);
    dot3 = acc_dot(dot3, x0, x1, x2, x3, w4_3);
  }

  float exact_best_v = -3.402823466e+38f;
  int32_t exact_best_i = 0x7fffffff;
  auto finish_one = [&](bool ok, float d, int32_t mi) {
    if (!ok) return;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) d += __shfl_xor_sync(0xffffffffu, d, mask);
    if (!isfinite(d)) return;  // W2 Non-finite logit guard
    const float ev = __half2float(__float2half_rn(d));
    if (!isfinite(ev)) return;
    if (ev > exact_best_v || (ev == exact_best_v && mi < exact_best_i)) {
      exact_best_v = ev;
      exact_best_i = mi;
    }
  };
  finish_one(ok0, dot0, mi0);
  finish_one(ok1, dot1, mi1);
  finish_one(ok2, dot2, mi2);
  finish_one(ok3, dot3, mi3);

  if (lane == 0) {
    s_wv[warp] = exact_best_v;
    s_wi[warp] = exact_best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -3.402823466e+38f;
    int32_t id = (lane < 8) ? s_wi[lane] : 0x7fffffff;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) {
      out_vals[row] = v;
      out_ids[row]  = id;
    }
  }
}

#undef NC_QPN4_MMA_8N8K4

}  // namespace

void qpn4_init_smem_carveout() {
  (void)cudaFuncSetAttribute(qpn4_lm_stage1_tiled_kernel<64>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void qpn4_quant_pack_fp16(
    const __half* src_fp16, uint8_t* dst_codes, __half* dst_scales_f16,
    int N, int K, cudaStream_t stream) {
  if (N <= 0 || K <= 0) return;
  dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(K >> 6), 1u);
  qpn4_quant_pack_fp16_kernel<<<grid, 64u, 0, stream>>>(
      src_fp16, dst_codes, dst_scales_f16, N, K);
}

void qpn4_lm_head_certify_argmax(
    int rank, GpuArena& arena,
    const __half* input_fp16,
    const uint8_t* codes, const __half* scales_f16,
    const __half* fp16_weight,
    int32_t* out_token_ids,
    int M, int N, int K, int vocab_offset,
    cudaStream_t stream) {
  if (M <= 0) return;
  const size_t mark = arena.mark();
  constexpr size_t kPartElems = 4ull * kQpn4LmGridX * 64ull;
  float*   part_val = arena.alloc<float>(kPartElems);
  int32_t* part_id  = arena.alloc<int32_t>(kPartElems);
  float*   loc_vals = arena.alloc<float>(static_cast<size_t>(M));
  int32_t* loc_ids  = arena.alloc<int32_t>(static_cast<size_t>(M));

  for (int m_off = 0; m_off < M; m_off += 64) {
    const int bm = std::min(64, M - m_off);
    const __half* ah = input_fp16 + static_cast<size_t>(m_off) * K;
    if (bm <= 8) {
      qpn4_lm_stage1_direct_kernel<1, 3072><<<dim3(kQpn4LmGridX, 1u, 1u), 256u, 0, stream>>>(
          codes, scales_f16, ah, part_val, part_id, N, bm, vocab_offset);
    } else if (bm <= 16) {
      qpn4_lm_stage1_direct_kernel<2, 3072><<<dim3(kQpn4LmGridX, 1u, 1u), 256u, 0, stream>>>(
          codes, scales_f16, ah, part_val, part_id, N, bm, vocab_offset);
    } else if (bm <= 32) {
      qpn4_lm_stage1_tiled_kernel<32><<<dim3(kQpn4LmGridX, 1u, 1u), 256u, 0, stream>>>(
          codes, scales_f16, ah, part_val, part_id, N, bm, K, vocab_offset);
    } else {
      qpn4_lm_stage1_tiled_kernel<64><<<dim3(kQpn4LmGridX, 1u, 1u), 256u, 0, stream>>>(
          codes, scales_f16, ah, part_val, part_id, N, bm, K, vocab_offset);
    }
    qpn4_lm_certify_stage2_kernel<3072><<<static_cast<unsigned>(bm), 256u, 0, stream>>>(
        ah, fp16_weight, part_val, part_id, loc_vals + m_off, loc_ids + m_off,
        bm, N, vocab_offset);
  }

  nv2_argmax_pairs_f32_i32(rank, loc_vals, loc_ids, out_token_ids, M, stream);
  arena.restore(mark);
}

}  // namespace nc
