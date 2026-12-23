#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace nc {
namespace {

// ============================================================================
// Pure-Volta (SM70) MXFP4 QPN HMMA884 Primitives (Zero Spills, Zero Atomics!)
// ============================================================================
#define NC_QPN_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ __half2 qpn_e8m0_to_half2(uint8_t b) {
  if (b == 255u) {
    return __half2half2(__ushort_as_half(0x7E00u));
  }
  const unsigned bits =
      (b == 0u) ? (1u << 22) : (static_cast<unsigned>(b) << 23);
  return __float2half2_rn(__uint_as_float(bits));
}

__device__ __forceinline__ void qpn_dequant8_tm(
    uint32_t q, __half2 sc2p,
    __half2& o0, __half2& o1, __half2& o2, __half2& o3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x0E000E00u;
  const uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpMant);
  const uint32_t v1 = ((q << 8)  & kSign) | ((q << 5) & kExpMant);
  const uint32_t v2 = ((q << 4)  & kSign) | ((q << 1) & kExpMant);
  const uint32_t v3 = (q         & kSign) | ((q >> 3) & kExpMant);
  o0 = __hmul2(*reinterpret_cast<const __half2*>(&v0), sc2p);
  o1 = __hmul2(*reinterpret_cast<const __half2*>(&v1), sc2p);
  o2 = __hmul2(*reinterpret_cast<const __half2*>(&v2), sc2p);
  o3 = __hmul2(*reinterpret_cast<const __half2*>(&v3), sc2p);
}

__device__ __forceinline__ uint32_t qpn_permute_nibbles_even_odd(uint32_t w) {
  return (w & 0x0000000Fu) | ((w & 0x00000F00u) >> 4) |
         ((w & 0x000F0000u) >> 8) | ((w & 0x0F000000u) >> 12) |
         ((w & 0x000000F0u) << 12) | ((w & 0x0000F000u) << 8) |
         ((w & 0x00F00000u) << 4) | (w & 0xF0000000u);
}

__device__ __forceinline__ float apply_clamped_relu2_inv(float x, float limit, float inv_limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf * inv_limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

__device__ __forceinline__ float apply_clamped_relu2(float x, float limit) {
  return apply_clamped_relu2_inv(x, limit, (limit > 0.0f) ? (1.0f / limit) : 0.0f);
}

__device__ __forceinline__ int fast_div_topk(int slot, int topk) {
  if (topk == 10) return slot / 10;
  if (topk == 8) return slot >> 3;
  if (topk == 4) return slot >> 2;
  return slot / topk;
}

__device__ __forceinline__ void mma_k8_qpn(
    float c[8], uint32_t qword, __half2 sc2, uint4 av) {
  __half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  NC_QPN_MMA_8N8K4(c, av.x, av.y,
                   *reinterpret_cast<const uint32_t*>(&b0),
                   *reinterpret_cast<const uint32_t*>(&b1));
  NC_QPN_MMA_8N8K4(c, av.z, av.w,
                   *reinterpret_cast<const uint32_t*>(&b2),
                   *reinterpret_cast<const uint32_t*>(&b3));
}

__device__ __forceinline__ void bm16_mma_k8_qpn_pair(
    float c0[8], float c1[8], bool has_g1,
    uint32_t qword, __half2 sc2, uint4 av0, uint4 av1) {
  __half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
  const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
  const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&b2);
  const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&b3);
  NC_QPN_MMA_8N8K4(c0, av0.x, av0.y, w0, w1);
  NC_QPN_MMA_8N8K4(c0, av0.z, av0.w, w2, w3);
  if (has_g1) {
    NC_QPN_MMA_8N8K4(c1, av1.x, av1.y, w0, w1);
    NC_QPN_MMA_8N8K4(c1, av1.z, av1.w, w2, w3);
  }
}

// ============================================================================
// 1. 2-Pass Load-Time QPN Prepack (Per-Expert E8M0 Rebase + Nibble Permute)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_qpn_find_e8m0_shift_kernel(
    const uint8_t* __restrict__ scales_in,
    int32_t* __restrict__ shifts_out,
    float* __restrict__ gscales_out,
    int num_experts,
    size_t elems_per_expert) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= num_experts) return;

  const uint8_t* ptr = scales_in + static_cast<size_t>(e) * elems_per_expert;
  int lo = 255;
  int hi = 0;
  for (size_t i = threadIdx.x; i < elems_per_expert; i += blockDim.x) {
    const int v = static_cast<int>(ptr[i]);
    if (v > 0 && v < 255) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  __shared__ int s_lo[8];
  __shared__ int s_hi[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) {
    s_lo[warp] = lo;
    s_hi[warp] = hi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int glo = 255;
    int ghi = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_lo[w] < glo) glo = s_lo[w];
      if (s_hi[w] > ghi) ghi = s_hi[w];
    }
    const int shift = (glo <= ghi) ? (142 - ghi) : 0;
    shifts_out[e] = shift;
    gscales_out[e] = ldexpf(1.0f, -shift);
  }
}

__global__ __launch_bounds__(128)
void moe_qpn_prepack_kernel(
    const uint8_t* __restrict__ codes_in,
    const uint8_t* __restrict__ scales_in,
    const int32_t* __restrict__ shifts,
    uint8_t* __restrict__ codes_out,
    uint8_t* __restrict__ scales_out,
    int num_experts, int N, int K) {
  const int e = static_cast<int>(blockIdx.y);
  if (e >= num_experts) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int n_tiles = N >> 5;
  const int G = K >> 4;
  const int SG = K >> 5;
  const int unit = static_cast<int>(blockIdx.x) * 4 + warp;
  if (unit >= n_tiles * G) return;

  const int tile = unit / G;
  const int cg = unit - tile * G;
  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = tile * 32 + col;

  const uint2 raw = *reinterpret_cast<const uint2*>(
      codes_in + (static_cast<size_t>(e) * N + row) * (K >> 1) +
      static_cast<size_t>(cg) * 8);
  const uint2 packed = make_uint2(qpn_permute_nibbles_even_odd(raw.x),
                                  qpn_permute_nibbles_even_odd(raw.y));
  const size_t dst_code_idx =
      ((static_cast<size_t>(e) * n_tiles + tile) * G + cg) * 32 + lane;
  reinterpret_cast<uint2*>(codes_out)[dst_code_idx] = packed;

  if ((cg & 1) == 0) {
    const int sg = cg >> 1;
    const uint8_t s = scales_in[(static_cast<size_t>(e) * N + row) * SG + sg];
    const int shift = shifts[e];
    uint8_t sr = 0u;
    if (s == 255u) {
      sr = 255u;
    } else if (s > 0u) {
      const int v = static_cast<int>(s) + shift;
      if (v >= 103) sr = static_cast<uint8_t>(v > 254 ? 254 : v);
    }
    const size_t dst_sc_idx =
        ((static_cast<size_t>(e) * n_tiles + tile) * SG + sg) * 32 + lane;
    scales_out[dst_sc_idx] = sr;
  }
}

// ============================================================================
// 2. Zero-Spill Route Planners:
//    - S <= 64 (M <= 6): 1-warp (32t) zero-barrier __match_any_sync!
//    - S >  64 (M = 7..2048): 1-CTA (512t) SMEM count + scan + scatter!
// ============================================================================
__global__ __launch_bounds__(32, 1)
void moe_qpn_route_plan_small_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ perm,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int S, int E, int ngroups_max) {
  const int lane = static_cast<int>(threadIdx.x);
  const uint32_t lt_mask = (1u << lane) - 1u;

  int32_t e0 = -1;
  if (lane < S) {
    const int32_t e = __ldg(expert_ids + lane);
    e0 = (e >= 0 && e < E) ? e : -1;
  }
  int32_t e1 = -1;
  const int S2 = (S > 32) ? (S - 32) : 0;
  if (lane < S2) {
    const int32_t e = __ldg(expert_ids + 32 + lane);
    e1 = (e >= 0 && e < E) ? e : -1;
  }

  const uint32_t valid0 = __ballot_sync(0xFFFFFFFFu, e0 >= 0);
  const uint32_t valid1 = __ballot_sync(0xFFFFFFFFu, e1 >= 0);
  const uint32_t m00 = __match_any_sync(0xFFFFFFFFu, e0) & valid0;
  const uint32_t m11 = __match_any_sync(0xFFFFFFFFu, e1) & valid1;

  uint32_t m01 = 0u;
  uint32_t m10 = 0u;
#pragma unroll 1
  for (int j = 0; j < S2; ++j) {
    const int32_t ej = __shfl_sync(0xFFFFFFFFu, e1, j);
    const bool hit = (ej >= 0) && (e0 == ej);
    const uint32_t hit0 = __ballot_sync(0xFFFFFFFFu, hit);
    if (hit) m01 |= (1u << j);
    if (lane == j) m10 = hit0;
  }

  const int first0 = (e0 >= 0) ? (__ffs(m00) - 1) : 0;
  const bool is_head0 = (e0 >= 0) && (first0 == lane);
  const int cnt0 = is_head0 ? (__popc(m00) + __popc(m01)) : 0;
  const int rank0 = __popc(m00 & lt_mask);

  const int first1_in_0 = (m10 != 0u) ? (__ffs(m10) - 1) : 0;
  const int first1_in_1 = (e1 >= 0) ? (__ffs(m11) - 1) : 0;
  const bool is_head1 = (e1 >= 0) && (m10 == 0u) && (first1_in_1 == lane);
  const int cnt1 = is_head1 ? __popc(m11) : 0;
  const int rank1 = __popc(m10) + __popc(m11 & lt_mask);

  int c0_inc = cnt0;
  int c1_inc = cnt1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n0 = __shfl_up_sync(0xFFFFFFFFu, c0_inc, off);
    const int n1 = __shfl_up_sync(0xFFFFFFFFu, c1_inc, off);
    if (lane >= off) { c0_inc += n0; c1_inc += n1; }
  }
  const int c0_exc = c0_inc - cnt0;
  const int c1_exc = c1_inc - cnt1;
  const int tot0 = __shfl_sync(0xFFFFFFFFu, c0_inc, 31);
  const int tot1 = __shfl_sync(0xFFFFFFFFu, c1_inc, 31);
  const int tot_pos = tot0 + tot1;

  const uint32_t heads0 = __ballot_sync(0xFFFFFFFFu, is_head0);
  const uint32_t heads1 = __ballot_sync(0xFFFFFFFFu, is_head1);
  const int ng0 = __popc(heads0);
  const int tot_ng = ng0 + __popc(heads1);

  const int base0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first0);
  const int b1_from_0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first1_in_0);
  const int b1_from_1 = __shfl_sync(0xFFFFFFFFu, c1_exc, first1_in_1);
  const int base1 = (m10 != 0u) ? b1_from_0 : (tot0 + b1_from_1);

  if (e0 >= 0) {
    perm[base0 + rank0] = lane;
    if (is_head0) {
      const int g = __popc(heads0 & lt_mask);
      gids[g] = e0;
      goff[g] = base0;
    }
  }
  if (e1 >= 0) {
    perm[base1 + rank1] = 32 + lane;
    if (is_head1) {
      const int g = ng0 + __popc(heads1 & lt_mask);
      gids[g] = e1;
      goff[g] = base1;
    }
  }
  for (int g = tot_ng + lane; g <= ngroups_max; g += 32) {
    goff[g] = tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

template <bool WriteInvPerm>
__global__ __launch_bounds__(512, 1)
void moe_qpn_route_plan_mid_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ perm,
    int32_t* __restrict__ inv_perm,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int32_t* __restrict__ tile_cnt_zero,
    int S, int E, int ngroups_max) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[16];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_cnt[tid] = 0;
  if (tid == 0 && tile_cnt_zero != nullptr) tile_cnt_zero[0] = 0;
  __syncthreads();

  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = __ldg(expert_ids + idx);
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  const int c = (tid < E) ? s_cnt[tid] : 0;
  const int act = (c > 0) ? 1 : 0;
  int a_inc = act;
  int c_inc = c;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
    const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
    if (lane >= off) { a_inc += na; c_inc += nc; }
  }
  if (lane == 31) {
    s_w_act[warp] = a_inc;
    s_w_cnt[warp] = c_inc;
  }
  __syncthreads();

  if (warp == 0) {
    const int wa = (lane < 16) ? s_w_act[lane] : 0;
    const int wc = (lane < 16) ? s_w_cnt[lane] : 0;
    int wa_inc = wa;
    int wc_inc = wc;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
      if (lane >= off) { wa_inc += na; wc_inc += nc; }
    }
    if (lane < 16) {
      s_w_act[lane] = wa_inc - wa;
      s_w_cnt[lane] = wc_inc - wc;
    }
    if (lane == 15) {
      s_tot_ng = wa_inc;
      s_tot_pos = wc_inc;
    }
  }
  __syncthreads();

  if (tid < E) {
    const int p_exc = s_w_cnt[warp] + c_inc - c;
    s_cur[tid] = p_exc;
    if (act) {
      const int g_exc = s_w_act[warp] + a_inc - act;
      gids[g_exc] = tid;
      goff[g_exc] = p_exc;
    }
  }
  for (int g = s_tot_ng + tid; g <= ngroups_max; g += 512) {
    goff[g] = s_tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
  __syncthreads();

  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = __ldg(expert_ids + idx);
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = idx;
      if constexpr (WriteInvPerm) inv_perm[idx] = pos;
    } else if constexpr (WriteInvPerm) {
      inv_perm[idx] = -1;
    }
  }
}

template <int BM>
__global__ __launch_bounds__(256, 4)
void moe_latent_build_mtiles_kernel(
    const int32_t* __restrict__ goff, int num_groups,
    int32_t* __restrict__ tile_grp, int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_cnt) {
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= num_groups) return;
  const int cnt = goff[g + 1] - goff[g];
  if (cnt <= 0) return;
  const int nt = (cnt + BM - 1) / BM;
  const int off = atomicAdd(tile_cnt, nt);
  for (int i = 0; i < nt; ++i) {
    tile_grp[off + i] = g;
    tile_base[off + i] = i * BM;
  }
}

// ============================================================================
// 3. Decode / Verify HMMA884 QPN Kernel (M <= 16, BM=8, BN=64, kSplit=2)
//    - 2-deep branch-free __ldcs ping-pong prefetch (K=768 & K=1024 both %128==0!)
//    - 2 KiB XOR-swizzled SMEM -> 7 CTAs/SM, 0 spills, 100% bit-exact!
// ============================================================================
template <bool IsW1, bool kPingPong>
__global__ __launch_bounds__(128, 7)
void moe_latent_qpn_decode_gemm_kernel(
    const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales,
    const __half* __restrict__ src_act,
    void* __restrict__ dst_out,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int N, int K, int topk, float clamp_limit) {
  __shared__ __align__(16) float cs[2][2][128];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int e = __ldg(gids + grp);
  const float ep_sc = __ldg(gscales + e) * 16384.0f;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t_loc = warp >> 1;
  const int ks = warp & 1;
  const int tile = (static_cast<int>(blockIdx.x) << 1) + t_loc;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int n_tiles = N >> 5;
  const int SG = K >> 5;
  const int n_iters = SG >> 1;
  const int sg_start = ks * n_iters;
  const size_t tile_sg_base =
      (static_cast<size_t>(e) * n_tiles + tile) * static_cast<size_t>(SG) +
      static_cast<size_t>(sg_start);
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) + tile_sg_base * 64u + lane;
  const uint8_t* sb = qscales + tile_sg_base * 32u + lane;

#pragma unroll 1
  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    const int si = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
    const int my_slot = __shfl_sync(0xFFFFFFFFu, si, (r < rows) ? r : 0);
    const int src_row = IsW1 ? fast_div_topk(my_slot, topk) : my_slot;
    const uint4* xr_u4 =
        reinterpret_cast<const uint4*>(src_act + static_cast<size_t>(src_row) * K) +
        (static_cast<size_t>(sg_start) << 2);

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;

    auto do_step = [&](uint2& cur0, uint2& cur1, uint8_t& cs0, auto pf_arg) {
      const uint4 a0 = __ldg(xr_u4 + 0);
      const uint4 a1 = __ldg(xr_u4 + 1);
      const __half2 sc2 = qpn_e8m0_to_half2(cs0);
      mma_k8_qpn(c, cur0.x, sc2, a0);
      const uint4 a2 = __ldg(xr_u4 + 2);
      mma_k8_qpn(c, cur0.y, sc2, a1);
      if constexpr (kPingPong) {
        if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
          cur0 = __ldcs(cb + 128);
          cs0 = __ldg(sb + 64);
        }
      } else {
        if (pf_arg) {
          cur0 = __ldcs(cb + 64);
          cs0 = __ldg(sb + 32);
        }
      }
      const uint4 a3 = __ldg(xr_u4 + 3);
      mma_k8_qpn(c, cur1.x, sc2, a2);
      mma_k8_qpn(c, cur1.y, sc2, a3);
      if constexpr (kPingPong) {
        if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
          cur1 = __ldcs(cb + 160);
          cb += 64;
          sb += 32;
        }
      } else {
        if (pf_arg) {
          cur1 = __ldcs(cb + 96);
          cb += 64;
          sb += 32;
        }
      }
      xr_u4 += 4;
    };

    if constexpr (kPingPong) {
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldg(sb);
      uint2 p0 = __ldcs(cb + 64);
      uint2 p1 = __ldcs(cb + 96);
      uint8_t ps0 = __ldg(sb + 32);
#pragma unroll 1
      for (int it = 0; it < n_iters - 2; it += 2) {
        do_step(q0, q1, s0, std::true_type{});
        do_step(p0, p1, ps0, std::true_type{});
      }
      do_step(q0, q1, s0, std::false_type{});
      do_step(p0, p1, ps0, std::false_type{});
      if (base + 8 < cnt) {
        cb -= static_cast<size_t>(n_iters - 2) * 64u;
        sb -= static_cast<size_t>(n_iters - 2) * 32u;
      }
    } else {
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldg(sb);
#pragma unroll 1
      for (int it = 0; it < n_iters; ++it) {
        do_step(q0, q1, s0, it + 1 < n_iters);
      }
      if (base + 8 < cnt) {
        cb -= static_cast<size_t>(n_iters - 1) * 64u;
        sb -= static_cast<size_t>(n_iters - 1) * 32u;
      }
    }

    const int qp = (lane >> 2) & 3;
    const int rl0 = lane & 1;
    const int rl2 = rl0 + 2;
    const int col0 = qp * 8 + (lane & 2);
    const int swz = rl0 << 2;
    const int my_row_off = (lane & 16) >> 2;
    float* wcs = cs[t_loc][ks];

#pragma unroll 1
    for (int row_off = 0; row_off < rows; row_off += 4) {
      if (base > 0 || row_off > 0) __syncthreads();
      const int pass_rows = min(4, rows - row_off);
      if (my_row_off == row_off) {
        if (rl0 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + (col0 ^ swz)) = make_float2(c[0], c[1]);
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + ((col0 + 4) ^ swz)) = make_float2(c[4], c[5]);
        }
        if (rl2 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + (col0 ^ swz)) = make_float2(c[2], c[3]);
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + ((col0 + 4) ^ swz)) = make_float2(c[6], c[7]);
        }
      }
      __syncthreads();

#pragma unroll 1
      for (int rl = ks; rl < pass_rows; rl += 2) {
        const int idx = rl * 32 + (lane ^ ((rl & 1) << 2));
        const float val = (cs[t_loc][0][idx] + cs[t_loc][1][idx]) * ep_sc;
        const int out_slot = __shfl_sync(0xFFFFFFFFu, si, row_off + rl);
        const size_t dst_idx = static_cast<size_t>(out_slot) * N +
                               static_cast<size_t>(tile) * 32u + lane;
        if constexpr (IsW1) {
          static_cast<__half*>(dst_out)[dst_idx] =
              __float2half_rn(apply_clamped_relu2(val, clamp_limit));
        } else {
          static_cast<float*>(dst_out)[dst_idx] = val;
        }
      }
    }
  }
}

// ============================================================================
// 4. Concurrent Decode / Verify BM=16 Single-Dequant Dual-Accum QPN Kernel
//    (M = 17..128): halves hot-expert weight reads at C=32..128, 0 spills!
// ============================================================================
template <bool IsW1>
__global__ __launch_bounds__(128, 4)
void moe_latent_qpn_decode_bm16_kernel(
    const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales,
    const __half* __restrict__ src_act,
    void* __restrict__ dst_out,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int N, int K, int topk, float clamp_limit) {
  __shared__ __align__(16) float cs[2][2][128];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int e = __ldg(gids + grp);
  const float ep_sc = __ldg(gscales + e) * 16384.0f;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t_loc = warp >> 1;
  const int ks = warp & 1;
  const int tile = (static_cast<int>(blockIdx.x) << 1) + t_loc;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int n_tiles = N >> 5;
  const int SG = K >> 5;
  const int n_iters = SG >> 1;
  const int sg_start = ks * n_iters;
  const size_t tile_sg_base =
      (static_cast<size_t>(e) * n_tiles + tile) * static_cast<size_t>(SG) +
      static_cast<size_t>(sg_start);
  const uint2* cb_base = reinterpret_cast<const uint2*>(qcodes) + tile_sg_base * 64u + lane;
  const uint8_t* sb_base = qscales + tile_sg_base * 32u + lane;

#pragma unroll 1
  for (int base = 0; base < cnt; base += 16) {
    const int total_rows = min(16, cnt - base);
    const int rows0 = min(8, total_rows);
    const int rows1 = max(0, total_rows - 8);
    const bool has_g1 = (rows1 > 0);

    const int si0 = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
    const int si1 = (has_g1 && lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
    const int my_slot0 = __shfl_sync(0xFFFFFFFFu, si0, (r < rows0) ? r : 0);
    const int my_slot1 = has_g1 ? __shfl_sync(0xFFFFFFFFu, si1, (r < rows1) ? r : 0) : 0;
    const int src_row0 = IsW1 ? fast_div_topk(my_slot0, topk) : my_slot0;
    const int src_row1 = has_g1 ? (IsW1 ? fast_div_topk(my_slot1, topk) : my_slot1) : 0;

    const uint4* xr0 =
        reinterpret_cast<const uint4*>(src_act + static_cast<size_t>(src_row0) * K) +
        (static_cast<size_t>(sg_start) << 2);
    const uint4* xr1 =
        has_g1 ? (reinterpret_cast<const uint4*>(src_act + static_cast<size_t>(src_row1) * K) +
                  (static_cast<size_t>(sg_start) << 2))
               : xr0;

    float c0[8], c1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    const uint2* cb = cb_base;
    const uint8_t* sb = sb_base;

    if (!has_g1 && (K & 127) == 0) {
      // Fast 2-deep ping-pong path for cnt <= 8 (~90% of experts at C=64: 0 branch/a1 overhead!)
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldg(sb);
      uint2 p0 = __ldcs(cb + 64);
      uint2 p1 = __ldcs(cb + 96);
      uint8_t ps0 = __ldg(sb + 32);
      auto step1 = [&](uint2& cur0, uint2& cur1, uint8_t& cs0, auto pf_tag) {
        const uint4 a0 = __ldg(xr0 + 0);
        const uint4 a1 = __ldg(xr0 + 1);
        const __half2 sc2 = qpn_e8m0_to_half2(cs0);
        mma_k8_qpn(c0, cur0.x, sc2, a0);
        const uint4 a2 = __ldg(xr0 + 2);
        mma_k8_qpn(c0, cur0.y, sc2, a1);
        if constexpr (decltype(pf_tag)::value) {
          cur0 = __ldcs(cb + 128);
          cs0 = __ldg(sb + 64);
        }
        const uint4 a3 = __ldg(xr0 + 3);
        mma_k8_qpn(c0, cur1.x, sc2, a2);
        mma_k8_qpn(c0, cur1.y, sc2, a3);
        if constexpr (decltype(pf_tag)::value) {
          cur1 = __ldcs(cb + 160);
          cb += 64;
          sb += 32;
        }
        xr0 += 4;
      };
#pragma unroll 1
      for (int it = 0; it < n_iters - 2; it += 2) {
        step1(q0, q1, s0, std::true_type{});
        step1(p0, p1, ps0, std::true_type{});
      }
      step1(q0, q1, s0, std::false_type{});
      step1(p0, p1, ps0, std::false_type{});
    } else if (has_g1) {
      // Single-dequant dual-accum BM=16 with 1-deep __ldcs prefetch for hot experts (cnt > 8)
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldg(sb);
#pragma unroll 1
      for (int it = 0; it < n_iters; ++it) {
        const bool has_nxt = (it + 1 < n_iters);
        const __half2 sc2 = qpn_e8m0_to_half2(s0);
        const uint4 a0_0 = __ldg(xr0 + 0), a1_0 = __ldg(xr1 + 0);
        bm16_mma_k8_qpn_pair(c0, c1, true, q0.x, sc2, a0_0, a1_0);
        const uint4 a0_1 = __ldg(xr0 + 1), a1_1 = __ldg(xr1 + 1);
        bm16_mma_k8_qpn_pair(c0, c1, true, q0.y, sc2, a0_1, a1_1);
        if (has_nxt) {
          q0 = __ldcs(cb + 64);
          s0 = __ldg(sb + 32);
        }
        const uint4 a0_2 = __ldg(xr0 + 2), a1_2 = __ldg(xr1 + 2);
        bm16_mma_k8_qpn_pair(c0, c1, true, q1.x, sc2, a0_2, a1_2);
        const uint4 a0_3 = __ldg(xr0 + 3), a1_3 = __ldg(xr1 + 3);
        bm16_mma_k8_qpn_pair(c0, c1, true, q1.y, sc2, a0_3, a1_3);
        if (has_nxt) {
          q1 = __ldcs(cb + 96);
          cb += 64;
          sb += 32;
        }
        xr0 += 4;
        xr1 += 4;
      }
    } else {
#pragma unroll 1
      for (int it = 0; it < n_iters; ++it) {
        const uint2 q0 = __ldcs(cb);
        const uint2 q1 = __ldcs(cb + 32);
        const uint8_t s0 = __ldg(sb);
        cb += 64;
        sb += 32;
        const __half2 sc2 = qpn_e8m0_to_half2(s0);
        mma_k8_qpn(c0, q0.x, sc2, __ldg(xr0 + 0));
        mma_k8_qpn(c0, q0.y, sc2, __ldg(xr0 + 1));
        mma_k8_qpn(c0, q1.x, sc2, __ldg(xr0 + 2));
        mma_k8_qpn(c0, q1.y, sc2, __ldg(xr0 + 3));
        xr0 += 4;
      }
    }

    const int qp = (lane >> 2) & 3;
    const int rl0 = lane & 1;
    const int rl2 = rl0 + 2;
    const int col0 = qp * 8 + (lane & 2);
    const int swz = rl0 << 2;
    const int my_row_off = (lane & 16) >> 2;
    float* wcs = cs[t_loc][ks];

    auto flush_group = [&](const float acc[8], int rows, int si_reg, bool need_pre_sync) {
#pragma unroll 1
      for (int row_off = 0; row_off < rows; row_off += 4) {
        if (need_pre_sync || row_off > 0) __syncthreads();
        const int pass_rows = min(4, rows - row_off);
        if (my_row_off == row_off) {
          if (rl0 < pass_rows) {
            *reinterpret_cast<float2*>(wcs + rl0 * 32 + (col0 ^ swz)) = make_float2(acc[0], acc[1]);
            *reinterpret_cast<float2*>(wcs + rl0 * 32 + ((col0 + 4) ^ swz)) = make_float2(acc[4], acc[5]);
          }
          if (rl2 < pass_rows) {
            *reinterpret_cast<float2*>(wcs + rl2 * 32 + (col0 ^ swz)) = make_float2(acc[2], acc[3]);
            *reinterpret_cast<float2*>(wcs + rl2 * 32 + ((col0 + 4) ^ swz)) = make_float2(acc[6], acc[7]);
          }
        }
        __syncthreads();

#pragma unroll 1
        for (int rl = ks; rl < pass_rows; rl += 2) {
          const int idx = rl * 32 + (lane ^ ((rl & 1) << 2));
          const float val = (cs[t_loc][0][idx] + cs[t_loc][1][idx]) * ep_sc;
          const int out_slot = __shfl_sync(0xFFFFFFFFu, si_reg, row_off + rl);
          const size_t dst_idx = static_cast<size_t>(out_slot) * N +
                                 static_cast<size_t>(tile) * 32u + lane;
          if constexpr (IsW1) {
            static_cast<__half*>(dst_out)[dst_idx] =
                __float2half_rn(apply_clamped_relu2(val, clamp_limit));
          } else {
            static_cast<float*>(dst_out)[dst_idx] = val;
          }
        }
      }
    };

    flush_group(c0, rows0, si0, base > 0);
    if (has_g1) flush_group(c1, rows1, si1, true);
  }
}

// ============================================================================
// 5. Prefill Adaptive-AMB BM=64 BN=128 BK=64 Volta HMMA884 QPN Kernel (M > 128)
//    - 128 thr, 4 CTAs/SM (96 KiB SMEM carveout), 0 spills, 2-pass FP32 W1 epi!
// ============================================================================
template <bool IsW1>
__global__ __launch_bounds__(128, 4)
void moe_latent_pf_bm64_kernel(
    const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales,
    const __half* __restrict__ src_act,
    __half* __restrict__ dst_out,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt,
    int N, int K, int topk, float clamp_limit) {
  constexpr int BM = 64;
  constexpr int WN = 4;
  constexpr int THREADS = 128;
  constexpr int AS_STRIDE = 72;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int n_tiles = N >> 5;
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = bx_n * WN + wn;
  const bool valid = (tn < n_tiles);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) __half As[2][BM][AS_STRIDE];
  __shared__ const __half* xrows[BM];
  __shared__ int32_t s_meta[3];

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      xrows[tid] = IsW1 ? (src_act + static_cast<size_t>(fast_div_topk(perm[pos], topk)) * K)
                        : (src_act + static_cast<size_t>(pos) * K);
    } else {
      xrows[tid] = nullptr;
    }
  }
  __syncthreads();

  {
    const int ac = (tid & 7) << 3;
    const int ar0 = tid >> 3;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int ar = ar0 + v * 16;
      const __half* p = xrows[ar];
      *reinterpret_cast<uint4*>(&As[0][ar][ac]) =
          (p != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p + ac))
                         : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t w_row = static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) + w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb = qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m)
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;

  const int n_ksteps = K >> 6;

  auto run_sub = [&](const __half* as_p, uint32_t qword, __half2 sca, auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    __half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
#pragma unroll
    for (int mb = 0; mb < AMB; ++mb) {
      const uint4 av = *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      NC_QPN_MMA_8N8K4(c0[mb], av.x, av.y, u0, u1);
      NC_QPN_MMA_8N8K4(c0[mb], av.z, av.w, u2, u3);
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    int cur = 0;
    uint2 qa0 = valid ? __ldg(cb) : make_uint2(0u, 0u);
    uint8_t sa0 = valid ? __ldg(sb) : 0u;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const bool has_nxt = (ks + 1 < n_ksteps);
      const int nxt_b = cur ^ 1;
      const int ac = (tid & 7) << 3;
      const int ar0 = tid >> 3;

      if (has_nxt) {
        constexpr int AMB = decltype(mb_tag)::value;
        const int nk = (ks + 1) << 6;
        const __half* p0 = xrows[ar0];
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0][ac]) =
            (p0 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p0 + nk + ac))
                            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (AMB > 2) {
          const __half* p1 = xrows[ar0 + 16];
          *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 16][ac]) =
              (p1 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p1 + nk + ac))
                              : make_uint4(0u, 0u, 0u, 0u);
        }
      }

      if (valid) {
        const __half2 sca0 = qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldg(cb + 32);
        const __half* as0 = &As[cur][r][0];
        run_sub(as0,      qa0.x, sca0, mb_tag);
        run_sub(as0 + 8,  qa0.y, sca0, mb_tag);
        qa0 = __ldg(cb + 64);
        sa0 = __ldg(sb + 32);
        run_sub(as0 + 16, qa1.x, sca0, mb_tag);
        run_sub(as0 + 24, qa1.y, sca0, mb_tag);
      }

      if (has_nxt) {
        constexpr int AMB = decltype(mb_tag)::value;
        const int nk = (ks + 1) << 6;
        if constexpr (AMB > 4) {
          const __half* p2 = xrows[ar0 + 32];
          *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 32][ac]) =
              (p2 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p2 + nk + ac))
                              : make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (AMB > 6) {
          const __half* p3 = xrows[ar0 + 48];
          *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 48][ac]) =
              (p3 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p3 + nk + ac))
                              : make_uint4(0u, 0u, 0u, 0u);
        }
      }

      if (valid) {
        const __half2 sca0 = qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldg(cb + 96);
        const __half* as1 = &As[cur][r][32];
        run_sub(as1,      qa0.x, sca0, mb_tag);
        run_sub(as1 + 8,  qa0.y, sca0, mb_tag);
        if (has_nxt) {
          qa0 = __ldg(cb + 128);
          sa0 = __ldg(sb + 64);
        }
        run_sub(as1 + 16, qa1.x, sca0, mb_tag);
        run_sub(as1 + 24, qa1.y, sca0, mb_tag);
      }
      cb += 128;
      sb += 64;
      if (has_nxt) {
        __syncthreads();
        cur = nxt_b;
      }
    }
  };

  if (rows > 48)      run_kloop(std::integral_constant<int, 8>{});
  else if (rows > 32) run_kloop(std::integral_constant<int, 6>{});
  else if (rows > 16) run_kloop(std::integral_constant<int, 4>{});
  else if (rows > 8)  run_kloop(std::integral_constant<int, 2>{});
  else                run_kloop(std::integral_constant<int, 1>{});

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wn_ep = tid >> 5;
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int bn_base = bx_n * 128;

  if constexpr (IsW1) {
    constexpr int CS_F32_STRIDE = 132;
    float* cs_f32 = reinterpret_cast<float*>(&As[0][0][0]);
    const int c_loc = wn_ep * 32 + qp_ep * 8;
    const int ac = lane * 4;
    const float inv_clamp = (clamp_limit > 0.0f) ? (1.0f / clamp_limit) : 0.0f;

    auto flush_w1_half = [&](auto mb_base_tag, int row_base, int pass_rows) {
      constexpr int MB_BASE = decltype(mb_base_tag)::value;
      __syncthreads();
      if (valid) {
#pragma unroll
        for (int mbl = 0; mbl < 4; ++mbl) {
          const int mb = MB_BASE + mbl;
          const int r0 = mbl * 8 + row_a;
          const int r2 = r0 + 2;
          if (r0 < pass_rows) {
            float* dst = cs_f32 + r0 * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a)     = make_float2(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) = make_float2(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
          }
          if (r2 < pass_rows) {
            float* dst = cs_f32 + r2 * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a)     = make_float2(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) = make_float2(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
          }
        }
      }
      __syncthreads();
      if (bn_base + ac < N) {
        for (int ar = wn_ep; ar < pass_rows; ar += WN) {
          const float4 v = *reinterpret_cast<const float4*>(cs_f32 + ar * CS_F32_STRIDE + ac);
          const __half2 h01 = __floats2half2_rn(apply_clamped_relu2_inv(v.x, clamp_limit, inv_clamp),
                                                apply_clamped_relu2_inv(v.y, clamp_limit, inv_clamp));
          const __half2 h23 = __floats2half2_rn(apply_clamped_relu2_inv(v.z, clamp_limit, inv_clamp),
                                                apply_clamped_relu2_inv(v.w, clamp_limit, inv_clamp));
          const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                          *reinterpret_cast<const uint32_t*>(&h23));
          *reinterpret_cast<uint2*>(
              dst_out + static_cast<size_t>(beg_base_ep + row_base + ar) * N + bn_base + ac) = packed;
        }
      }
    };

    flush_w1_half(std::integral_constant<int, 0>{}, 0, min(32, rows_ep));
    if (rows_ep > 32) {
      flush_w1_half(std::integral_constant<int, 4>{}, 32, rows_ep - 32);
    }
  } else {
    constexpr int CS_STRIDE = 136;
    __syncthreads();
    __half* cs = &As[0][0][0];
    if (valid) {
      const int c_loc = wn_ep * 32 + qp_ep * 8;
#pragma unroll
      for (int mb = 0; mb < 8; ++mb) {
        const int r0 = mb * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < rows_ep) {
          __half* dst = cs + r0 * CS_STRIDE + c_loc;
          *reinterpret_cast<__half2*>(dst + col_a)     = __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
          *reinterpret_cast<__half2*>(dst + col_a + 4) = __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
        }
        if (r2 < rows_ep) {
          __half* dst = cs + r2 * CS_STRIDE + c_loc;
          *reinterpret_cast<__half2*>(dst + col_a)     = __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
          *reinterpret_cast<__half2*>(dst + col_a + 4) = __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
        }
      }
    }
    __syncthreads();
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) * 8;
      if (bn_base + ac < N) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * N + bn_base + ac) =
            *reinterpret_cast<const uint4*>(cs + ar * CS_STRIDE + ac);
      }
    }
  }
}

__global__ __launch_bounds__(96, 8)
void moe_latent_route_sum_prefill_kernel(
    const __half* __restrict__ down_h,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ inv_perm,
    __half* __restrict__ output,
    int num_tokens, int top_k, int hidden_size) {
  const int col = (static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)) * 8;
  if (col >= hidden_size) return;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
      const size_t slot = base_slot + k;
      const int32_t row_idx = __ldg(inv_perm + slot);
      if (row_idx < 0) continue;
      const float w = __ldg(expert_weights + slot);
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(
          down_h + static_cast<size_t>(row_idx) * hidden_size + col));
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
      const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
      s0 = fmaf(w, a.x, s0); s1 = fmaf(w, a.y, s1);
      s2 = fmaf(w, b.x, s2); s3 = fmaf(w, b.y, s3);
      s4 = fmaf(w, c.x, s4); s5 = fmaf(w, c.y, s5);
      s6 = fmaf(w, d.x, s6); s7 = fmaf(w, d.y, s7);
    }
    const __half2 h0 = __floats2half2_rn(s0, s1);
    const __half2 h1 = __floats2half2_rn(s2, s3);
    const __half2 h2 = __floats2half2_rn(s4, s5);
    const __half2 h3 = __floats2half2_rn(s6, s7);
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(tok) * hidden_size + col) =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                   *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2),
                   *reinterpret_cast<const uint32_t*>(&h3));
  }
}

}  // namespace

void mxfp4_init_smem_carveout() {
  (void)cudaFuncSetAttribute(moe_latent_pf_bm64_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(moe_latent_pf_bm64_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void mxfp4_qpn_prepack(
    const uint8_t* raw_w, const uint8_t* raw_s,
    uint8_t* qcodes_out, uint8_t* qscales_out, float* gscales_out,
    int E, int N, int K,
    cudaStream_t stream) {
  int32_t* d_shifts = nullptr;
  CUDA_CHECK(cudaMalloc(&d_shifts, static_cast<size_t>(E) * sizeof(int32_t)));
  const size_t sc_per_e = static_cast<size_t>(N) * (K >> 5);
  moe_qpn_find_e8m0_shift_kernel<<<E, 256, 0, stream>>>(
      raw_s, d_shifts, gscales_out, E, sc_per_e);
  const int n_tiles = N >> 5;
  const int G = K >> 4;
  dim3 grid((n_tiles * G + 3) / 4, E);
  moe_qpn_prepack_kernel<<<grid, 128, 0, stream>>>(
      raw_w, raw_s, d_shifts, qcodes_out, qscales_out, E, N, K);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaFree(d_shifts));
}

void mxfp4_moe_forward_qpn_deferred(
    GpuArena& arena,
    const __half* x,
    const uint8_t* w1_q, const uint8_t* w1_s, const float* w1_g,
    const uint8_t* w2_q, const uint8_t* w2_s, const float* w2_g,
    const int32_t* topk_ids,
    float* out_down_f32,
    int M, int E, int H, int I, int top_k, float clamp_scale,
    cudaStream_t stream) {
  if (M <= 0) return;
  const size_t mark = arena.mark();
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);

  int32_t* perm = arena.alloc<int32_t>(S);
  int32_t* gids = arena.alloc<int32_t>(ngroups_max);
  int32_t* goff = arena.alloc<int32_t>(ngroups_max + 1);
  __half* inter_buf = arena.alloc<__half>(static_cast<size_t>(S) * I);

  if (S <= 64) {
    moe_qpn_route_plan_small_kernel<<<1, 32, 0, stream>>>(
        topk_ids, perm, gids, goff, S, E, ngroups_max);
  } else {
    moe_qpn_route_plan_mid_kernel<false><<<1, 512, 0, stream>>>(
        topk_ids, perm, nullptr, gids, goff, nullptr, S, E, ngroups_max);
  }

  const dim3 grid_w1(static_cast<unsigned>(I >> 6), static_cast<unsigned>(ngroups_max));
  const dim3 grid_w2(static_cast<unsigned>(H >> 6), static_cast<unsigned>(ngroups_max));

  // BM=8 (7 CTAs/SM, REG:72, 2-deep ping-pong) wins for M<=64 on 512-expert diverse routing (>97% cnt<=8);
  // BM=16 (4 CTAs/SM, single-dequant dual-accum) wins for M=65..128!
  if (M <= 64) {
    if ((H & 127) == 0) {
      moe_latent_qpn_decode_gemm_kernel<true, true><<<grid_w1, 128, 0, stream>>>(
          w1_q, w1_s, w1_g, x, inter_buf, perm, gids, goff, I, H, top_k, clamp_scale);
    } else {
      moe_latent_qpn_decode_gemm_kernel<true, false><<<grid_w1, 128, 0, stream>>>(
          w1_q, w1_s, w1_g, x, inter_buf, perm, gids, goff, I, H, top_k, clamp_scale);
    }
    if ((I & 127) == 0) {
      moe_latent_qpn_decode_gemm_kernel<false, true><<<grid_w2, 128, 0, stream>>>(
          w2_q, w2_s, w2_g, inter_buf, out_down_f32, perm, gids, goff, H, I, top_k, 0.0f);
    } else {
      moe_latent_qpn_decode_gemm_kernel<false, false><<<grid_w2, 128, 0, stream>>>(
          w2_q, w2_s, w2_g, inter_buf, out_down_f32, perm, gids, goff, H, I, top_k, 0.0f);
    }
  } else {
    moe_latent_qpn_decode_bm16_kernel<true><<<grid_w1, 128, 0, stream>>>(
        w1_q, w1_s, w1_g, x, inter_buf, perm, gids, goff, I, H, top_k, clamp_scale);
    moe_latent_qpn_decode_bm16_kernel<false><<<grid_w2, 128, 0, stream>>>(
        w2_q, w2_s, w2_g, inter_buf, out_down_f32, perm, gids, goff, H, I, top_k, 0.0f);
  }

  arena.restore(mark);
}

void mxfp4_moe_forward_qpn(
    GpuArena& arena,
    const __half* x,
    const uint8_t* w1_q, const uint8_t* w1_s, const float* w1_g,
    const uint8_t* w2_q, const uint8_t* w2_s, const float* w2_g,
    const int32_t* topk_ids,
    const float* topk_weights,
    __half* out,
    int M, int E, int H, int I, int top_k, float clamp_scale,
    cudaStream_t stream) {
  if (M <= 0) return;
  const size_t mark = arena.mark();
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const int mt64 = std::min(S, ngroups_max + (S + 63) / 64);

  int32_t* perm      = arena.alloc<int32_t>(S);
  int32_t* inv_perm  = arena.alloc<int32_t>(S);
  int32_t* gids      = arena.alloc<int32_t>(ngroups_max);
  int32_t* goff      = arena.alloc<int32_t>(ngroups_max + 1);
  int32_t* tile_grp  = arena.alloc<int32_t>(mt64);
  int32_t* tile_base = arena.alloc<int32_t>(mt64);
  int32_t* tile_cnt  = arena.alloc<int32_t>(1);
  __half*  inter_buf = arena.alloc<__half>(static_cast<size_t>(S) * I);
  __half*  down_buf  = arena.alloc<__half>(static_cast<size_t>(S) * H);

  moe_qpn_route_plan_mid_kernel<true><<<1, 512, 0, stream>>>(
      topk_ids, perm, inv_perm, gids, goff, tile_cnt, S, E, ngroups_max);
  moe_latent_build_mtiles_kernel<64><<<(ngroups_max + 255) / 256, 256, 0, stream>>>(
      goff, ngroups_max, tile_grp, tile_base, tile_cnt);

  const dim3 grid_w1(static_cast<unsigned>(((I >> 5) + 3) / 4), static_cast<unsigned>(mt64));
  moe_latent_pf_bm64_kernel<true><<<grid_w1, 128, 0, stream>>>(
      w1_q, w1_s, w1_g, x, inter_buf, perm, gids, goff,
      tile_grp, tile_base, tile_cnt, I, H, top_k, clamp_scale);

  const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4), static_cast<unsigned>(mt64));
  moe_latent_pf_bm64_kernel<false><<<grid_w2, 128, 0, stream>>>(
      w2_q, w2_s, w2_g, inter_buf, down_buf, perm, gids, goff,
      tile_grp, tile_base, tile_cnt, H, I, top_k, 0.0f);

  const dim3 grid_sum(static_cast<unsigned>((H / 8 + 95) / 96),
                      static_cast<unsigned>(std::min(M, 65535)));
  moe_latent_route_sum_prefill_kernel<<<grid_sum, 96, 0, stream>>>(
      down_buf, topk_weights, inv_perm, out, M, top_k, H);

  arena.restore(mark);
}

}  // namespace nc
