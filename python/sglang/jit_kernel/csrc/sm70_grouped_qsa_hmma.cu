// Native Volta (SM70) PTX hmma.884 grouped Page4 sparse prefill attention.
//
// Targets Qwen3.8-Flash-Next (HQ=6) and Qwen4-35B-A3B (HQ=4) QSA grouped Page4 prefill:
//   Q: (num_groups * 8, HQ, 256) FP16 -> 48 (HQ=6) or 32 (HQ=4) query rows per group
//   K/V: (num_blocks, 4, 1, 256) FP16 -> Page4 paged KV cache
//   block_table: (num_groups, max_num_blocks) int32
//   token_masks: (num_groups, max_num_blocks) uint32
//   seq_lens: (num_groups,) int32
//
// Design:
//   - HQ=6: 192 threads (6 warps), 3 x 16-row M-tiles, 47,872 B/CTA (2 CTAs/SM).
//   - HQ=4: 128 threads (4 warps), 2 x 16-row M-tiles, 37,376 B/CTA (2 CTAs/SM).
//   - 2 x 128-col D-halves: 2x K SMEM reuse in QK, 2x V SMEM reuse in PV,
//     4x P reuse, XOR-swizzled KV tile (1-way K, optimal 2-way V).
//   - Uses mma.sync.aligned.m8n8k4.row.col for QK^T and .row.row for P*V (no V transpose).
//   - Masks inactive KV tokens before global loads (NaN-safe for poisoned/reserved pages).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <optional>

namespace sglang::sm70_grouped_qsa_hmma {

constexpr int kHeadDim = 256;
constexpr int kBlockN = 32;
constexpr int kQStride = 264;
constexpr int kPStride = 40;
constexpr float kNegInf = -1.0e30f;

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

__device__ __forceinline__ void pair_barrier(int id) {
  asm volatile("bar.sync %0, 64;\n" :: "r"(id + 1) : "memory");
}

__device__ __forceinline__ float rmax8(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  return v;
}

__device__ __forceinline__ float rsum8(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  return v;
}

__device__ __forceinline__ int kv_swz_u4(int row, int u4_col) {
  const int sw = ((row & 3) << 1) | ((row >> 2) & 1);
  return u4_col ^ sw;
}

template <typename KvT>
struct KvRawType;
template <>
struct KvRawType<__half> {
  using type = uint4;
  static __device__ __forceinline__ uint4 zero() { return make_uint4(0u, 0u, 0u, 0u); }
  static __device__ __forceinline__ uint4 load(const __half* row_ptr, int lane) {
    return __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
  }
  static __device__ __forceinline__ uint4 to_fp16(uint4 v) { return v; }
};
template <>
struct KvRawType<uint8_t> {
  using type = uint2;
  static __device__ __forceinline__ uint2 zero() { return make_uint2(0u, 0u); }
  static __device__ __forceinline__ uint2 load(const uint8_t* row_ptr, int lane) {
    return __ldg(reinterpret_cast<const uint2*>(row_ptr) + lane);
  }
  static __device__ __forceinline__ uint4 to_fp16(uint2 p) {
    return make_uint4(
        __byte_perm(p.x, 0u, 0x1404u),
        __byte_perm(p.x, 0u, 0x3424u),
        __byte_perm(p.y, 0u, 0x1404u),
        __byte_perm(p.y, 0u, 0x3424u));
  }
};

template <typename KvT>
__device__ __forceinline__ uint4 qsa_load_kv8_as_fp16(const KvT* row_ptr, int lane) {
  return KvRawType<KvT>::to_fp16(KvRawType<KvT>::load(row_ptr, lane));
}

template <int kWarps, int kKvIters, typename KvT>
__device__ __forceinline__ void prefetch_kv(
    typename KvRawType<KvT>::type (&regs)[kKvIters],
    const KvT* __restrict__ cache,
    const int* __restrict__ pids,
    const uint32_t* __restrict__ masks,
    int t0,
    int vk,
    int64_t bs,
    int64_t ts,
    int warp,
    int lane) {
#pragma unroll
  for (int it = 0; it < kKvIters; ++it) {
    const int row = warp + it * kWarps;
    if (row < vk) {
      const int kv = t0 + row;
      const int pi = kv >> 2;
      const int tp = kv & 3;
      if ((__ldg(masks + pi) & (0x11111111u << tp)) != 0u) {
        const int pb = __ldg(pids + pi);
        regs[it] = KvRawType<KvT>::load(
            cache + static_cast<int64_t>(pb) * bs + static_cast<int64_t>(tp) * ts,
            lane);
      } else {
        regs[it] = KvRawType<KvT>::zero();
      }
    } else if (row < kBlockN) {
      regs[it] = KvRawType<KvT>::zero();
    }
  }
}

template <int kWarps, int kKvIters, typename KvT>
__device__ __forceinline__ void store_kv_swz(
    uint4* __restrict__ skv_u4,
    const typename KvRawType<KvT>::type (&regs)[kKvIters],
    int warp,
    int lane) {
#pragma unroll
  for (int it = 0; it < kKvIters; ++it) {
    const int row = warp + it * kWarps;
    if (row < kBlockN) {
      skv_u4[row * 32 + kv_swz_u4(row, lane)] = KvRawType<KvT>::to_fp16(regs[it]);
    }
  }
}

union alignas(16) M16Scratch {
  float red[16 * 32];
  struct {
    __half p[16 * kPStride];
    float ed[16];
    float inv[16];
  } pf;
};

template <int kHeadQ>
struct alignas(256) Smem {
  static constexpr int kRows = 8 * kHeadQ;
  static constexpr int kMTiles = kRows / 16;
  alignas(16) __half q[kRows * kQStride];
  alignas(16) uint4 kv[kBlockN * 32];
  M16Scratch mt[kMTiles];
};
static_assert(sizeof(Smem<6>) <= 49152, "Smem<6> must fit 2 CTAs/SM in Volta 96 KB SMEM");
static_assert(sizeof(Smem<4>) <= 49152, "Smem<4> must fit 2 CTAs/SM in Volta 96 KB SMEM");

template <int kHeadQ, typename KvT>
__global__ void __launch_bounds__(((8 * kHeadQ) / 16) * 64, 2)
grouped_sparse_page4_hmma_kernel(
    const __half* __restrict__ q,
    const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const uint32_t* __restrict__ token_masks,
    const int* __restrict__ seq_lens,
    __half* __restrict__ out,
    float* __restrict__ lse,
    int max_num_blocks,
    int64_t kbs,
    int64_t kts,
    int64_t vbs,
    int64_t vts,
    float qk_scale,
    int num_groups) {
  constexpr int kRows = 8 * kHeadQ;
  constexpr int kMTiles = kRows / 16;
  constexpr int kWarps = kMTiles * 2;
  constexpr int kThreads = kWarps * 32;
  constexpr int kKvIters = (kBlockN + kWarps - 1) / kWarps;

  const int g = blockIdx.x;
  if (g >= num_groups) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_tile = warp >> 1;
  const int d_half = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int rA = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int total_kv = seq_lens[g];
  if (total_kv <= 0) {
    for (int i = tid; i < kRows * kHeadDim; i += kThreads) {
      out[static_cast<int64_t>(g) * kRows * kHeadDim + i] = __float2half_rn(0.f);
    }
    if (tid < kRows) {
      lse[static_cast<int64_t>(g) * kRows + tid] = kNegInf;
    }
    return;
  }

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<Smem<kHeadQ>*>(raw);
  const int* pids = block_table + static_cast<int64_t>(g) * max_num_blocks;
  const uint32_t* masks = token_masks + static_cast<int64_t>(g) * max_num_blocks;
  const __half* qg = q + static_cast<int64_t>(g) * kRows * kHeadDim;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    reinterpret_cast<uint4*>(sm.q + (warp * 8 + it) * kQStride)[lane] =
        __ldg(reinterpret_cast<const uint4*>(qg + (warp * 8 + it) * kHeadDim) + lane);
  }

  const int lr0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int lr1 = lr0 + 2;
  uint32_t m_tok_mask = 0u;
  for (int rr = m_tile * 16; rr < m_tile * 16 + 16; ++rr) {
    m_tok_mask |= (0xFu << ((rr / kHeadQ) * 4));
  }

  float rmax[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
  float rsum[4] = {0.f, 0.f, 0.f, 0.f};
  float o[2][4][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) o[mb][nt][i] = 0.f;
    }
  }

  typename KvRawType<KvT>::type kvr[kKvIters];
  prefetch_kv<kWarps, kKvIters>(kvr, k_cache, pids, masks, 0, min(kBlockN, total_kv), kbs, kts, warp, lane);
  store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
  __syncthreads();

  auto& scratch = sm.mt[m_tile];
  const __half* q_row0 = sm.q + (m_tile * 16 + rA) * kQStride + d_half * 128;
  const __half* q_row1 = sm.q + (m_tile * 16 + 8 + rA) * kQStride + d_half * 128;
  const int k_row_idx = qp * 8 + rA;
  const uint4* k_row_u4 = sm.kv + k_row_idx * 32;
  const int k_swz = ((k_row_idx & 3) << 1) | ((k_row_idx >> 2) & 1);
  const int k_u4_base = d_half * 16;

  for (int t0 = 0; t0 < total_kv; t0 += kBlockN) {
    const int vk = min(kBlockN, total_kv - t0);
    const int vp = (vk + 3) >> 2;
    const uint32_t* tmask_ptr = masks + (t0 >> 2);
    uint32_t any_mask = 0u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < vp) any_mask |= __ldg(tmask_ptr + p);
    }
    const bool cta_act = (any_mask != 0u);
    const bool m_act = ((any_mask & m_tok_mask) != 0u);

    if (cta_act) {
      prefetch_kv<kWarps, kKvIters>(kvr, v_cache, pids, masks, t0, vk, vbs, vts, warp, lane);
    }

    if (m_act) {
      float sc[2][8];
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[mb][i] = 0.f;
      }

#pragma unroll 16
      for (int ku = 0; ku < 16; ++ku) {
        const uint4 qa0 = *reinterpret_cast<const uint4*>(q_row0 + ku * 8);
        const uint4 qa1 = *reinterpret_cast<const uint4*>(q_row1 + ku * 8);
        const uint4 kb0 = k_row_u4[(k_u4_base + ku) ^ k_swz];
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
        const unsigned* B = reinterpret_cast<const unsigned*>(&kb0);
        SM70_HMMA_RC(sc[0], A0[0], A0[1], B[0], B[1]);
        SM70_HMMA_RC(sc[1], A1[0], A1[1], B[0], B[1]);
        SM70_HMMA_RC(sc[0], A0[2], A0[3], B[2], B[3]);
        SM70_HMMA_RC(sc[1], A1[2], A1[3], B[2], B[3]);
      }

      if (d_half == 1) {
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          float* dst = scratch.red + (mb * 32 + lane) * 8;
          *reinterpret_cast<float4*>(dst) =
              make_float4(sc[mb][0], sc[mb][1], sc[mb][2], sc[mb][3]);
          *reinterpret_cast<float4*>(dst + 4) =
              make_float4(sc[mb][4], sc[mb][5], sc[mb][6], sc[mb][7]);
        }
        pair_barrier(m_tile);
        pair_barrier(m_tile);
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const float ed0 = scratch.pf.ed[mb * 8 + lr0];
          const float ed1 = scratch.pf.ed[mb * 8 + lr1];
          if (__any_sync(0xffffffffu, (ed0 != 1.f) || (ed1 != 1.f))) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
              o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
              o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
              o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
            }
          }
        }
      } else {
        pair_barrier(m_tile);
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const float* src = scratch.red + (mb * 32 + lane) * 8;
          const float4 p0 = *reinterpret_cast<const float4*>(src);
          const float4 p1 = *reinterpret_cast<const float4*>(src + 4);
          sc[mb][0] += p0.x; sc[mb][1] += p0.y; sc[mb][2] += p0.z; sc[mb][3] += p0.w;
          sc[mb][4] += p1.x; sc[mb][5] += p1.y; sc[mb][6] += p1.z; sc[mb][7] += p1.w;
        }
        const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
        const int c0 = base_col;
        const int c4 = c0 + 4;
        const uint32_t m_lo = ((c0 >> 2) < vp) ? __ldg(tmask_ptr + (c0 >> 2)) : 0u;
        const uint32_t m_hi = ((c4 >> 2) < vp) ? __ldg(tmask_ptr + (c4 >> 2)) : 0u;
        const int b_lo = c0 & 3;
        const int b_hi = c4 & 3;
        __half* my_p = scratch.pf.p;
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const int t0_i = (m_tile * 16 + mb * 8 + lr0) / kHeadQ;
          const int t1_i = (m_tile * 16 + mb * 8 + lr1) / kHeadQ;
          const float s00 = ((c0 < vk) && (m_lo & (1u << (t0_i * 4 + b_lo)))) ? sc[mb][0] * qk_scale : kNegInf;
          const float s01 = ((c0 + 1 < vk) && (m_lo & (1u << (t0_i * 4 + b_lo + 1)))) ? sc[mb][1] * qk_scale : kNegInf;
          const float s04 = ((c4 < vk) && (m_hi & (1u << (t0_i * 4 + b_hi)))) ? sc[mb][4] * qk_scale : kNegInf;
          const float s05 = ((c4 + 1 < vk) && (m_hi & (1u << (t0_i * 4 + b_hi + 1)))) ? sc[mb][5] * qk_scale : kNegInf;
          const float s10 = ((c0 < vk) && (m_lo & (1u << (t1_i * 4 + b_lo)))) ? sc[mb][2] * qk_scale : kNegInf;
          const float s11 = ((c0 + 1 < vk) && (m_lo & (1u << (t1_i * 4 + b_lo + 1)))) ? sc[mb][3] * qk_scale : kNegInf;
          const float s14 = ((c4 < vk) && (m_hi & (1u << (t1_i * 4 + b_hi)))) ? sc[mb][6] * qk_scale : kNegInf;
          const float s15 = ((c4 + 1 < vk) && (m_hi & (1u << (t1_i * 4 + b_hi + 1)))) ? sc[mb][7] * qk_scale : kNegInf;

          const float nm0 = fmaxf(rmax[mb * 2], rmax8(fmaxf(fmaxf(s00, s01), fmaxf(s04, s05))));
          const float nm1 = fmaxf(rmax[mb * 2 + 1], rmax8(fmaxf(fmaxf(s10, s11), fmaxf(s14, s15))));
          const float w00 = (s00 > kNegInf * 0.5f) ? __expf(fmaxf(s00 - nm0, -80.f)) : 0.f;
          const float w01 = (s01 > kNegInf * 0.5f) ? __expf(fmaxf(s01 - nm0, -80.f)) : 0.f;
          const float w04 = (s04 > kNegInf * 0.5f) ? __expf(fmaxf(s04 - nm0, -80.f)) : 0.f;
          const float w05 = (s05 > kNegInf * 0.5f) ? __expf(fmaxf(s05 - nm0, -80.f)) : 0.f;
          const float w10 = (s10 > kNegInf * 0.5f) ? __expf(fmaxf(s10 - nm1, -80.f)) : 0.f;
          const float w11 = (s11 > kNegInf * 0.5f) ? __expf(fmaxf(s11 - nm1, -80.f)) : 0.f;
          const float w14 = (s14 > kNegInf * 0.5f) ? __expf(fmaxf(s14 - nm1, -80.f)) : 0.f;
          const float w15 = (s15 > kNegInf * 0.5f) ? __expf(fmaxf(s15 - nm1, -80.f)) : 0.f;
          const float ts0 = rsum8((w00 + w01) + (w04 + w05));
          const float ts1 = rsum8((w10 + w11) + (w14 + w15));

          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0) =
              __halves2half2(__float2half_rn(w00), __float2half_rn(w01));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0 + 4) =
              __halves2half2(__float2half_rn(w04), __float2half_rn(w05));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0) =
              __halves2half2(__float2half_rn(w10), __float2half_rn(w11));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0 + 4) =
              __halves2half2(__float2half_rn(w14), __float2half_rn(w15));

          float ed0 = 1.f;
          float ed1 = 1.f;
          if (ts0 > 0.f) {
            ed0 = __expf(fmaxf(rmax[mb * 2] - nm0, -80.f));
            rsum[mb * 2] = rsum[mb * 2] * ed0 + ts0;
            rmax[mb * 2] = nm0;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
              o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
            }
          }
          if (ts1 > 0.f) {
            ed1 = __expf(fmaxf(rmax[mb * 2 + 1] - nm1, -80.f));
            rsum[mb * 2 + 1] = rsum[mb * 2 + 1] * ed1 + ts1;
            rmax[mb * 2 + 1] = nm1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
              o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
            }
          }
          if ((lane & 14) == 0) {
            scratch.pf.ed[mb * 8 + lr0] = ed0;
            scratch.pf.ed[mb * 8 + lr1] = ed1;
          }
        }
        pair_barrier(m_tile);
      }
    }

    const int nxt = t0 + kBlockN;
    const bool hn = (nxt < total_kv);
    if (cta_act) {
      __syncthreads();
      store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
      __syncthreads();
      if (hn) {
        prefetch_kv<kWarps, kKvIters>(
            kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt),
            kbs, kts, warp, lane);
      }

      if (m_act) {
        const __half* my_p = scratch.pf.p;
        const int kB_lane = lane & 3;
        const int v_u2_hi = (lane & 16) ? 1 : 0;
        const int v_u4_base = d_half * 16 + qp;
        const int v_swz_lo = (kB_lane << 1);
        const int v_swz_hi = (kB_lane << 1) | 1;
#pragma unroll
        for (int kk = 0; kk < kBlockN; kk += 8) {
          const uint4 pa0 = *reinterpret_cast<const uint4*>(my_p + rA * kPStride + kk);
          const uint4 pa1 = *reinterpret_cast<const uint4*>(my_p + (8 + rA) * kPStride + kk);
          const unsigned* P0 = reinterpret_cast<const unsigned*>(&pa0);
          const unsigned* P1 = reinterpret_cast<const unsigned*>(&pa1);
          const uint4* v0_row = sm.kv + (kk + kB_lane) * 32;
          const uint4* v1_row = sm.kv + (kk + 4 + kB_lane) * 32;
          uint2 vb[4];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint2* ptr =
                reinterpret_cast<const uint2*>(v0_row + ((v_u4_base + nt * 4) ^ v_swz_lo));
            vb[nt] = ptr[v_u2_hi];
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            SM70_HMMA_RR(o[0][nt], P0[0], P0[1], vb[nt].x, vb[nt].y);
            SM70_HMMA_RR(o[1][nt], P1[0], P1[1], vb[nt].x, vb[nt].y);
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint2* ptr =
                reinterpret_cast<const uint2*>(v1_row + ((v_u4_base + nt * 4) ^ v_swz_hi));
            vb[nt] = ptr[v_u2_hi];
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            SM70_HMMA_RR(o[0][nt], P0[2], P0[3], vb[nt].x, vb[nt].y);
            SM70_HMMA_RR(o[1][nt], P1[2], P1[3], vb[nt].x, vb[nt].y);
          }
        }
      }
      if (hn) {
        __syncthreads();
        store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
        __syncthreads();
      }
    } else if (hn) {
      prefetch_kv<kWarps, kKvIters>(
          kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt),
          kbs, kts, warp, lane);
      __syncthreads();
      store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
      __syncthreads();
    }
  }

  float inv[4];
  if (d_half == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      inv[i] = rsum[i] > 0.f ? 1.f / rsum[i] : 0.f;
    }
    if ((lane & 14) == 0) {
      scratch.pf.inv[lr0] = inv[0];
      scratch.pf.inv[lr1] = inv[1];
      scratch.pf.inv[8 + lr0] = inv[2];
      scratch.pf.inv[8 + lr1] = inv[3];
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr0] =
          rsum[0] > 0.f ? rmax[0] + logf(rsum[0]) : kNegInf;
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr1] =
          rsum[1] > 0.f ? rmax[1] + logf(rsum[1]) : kNegInf;
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + 8 + lr0] =
          rsum[2] > 0.f ? rmax[2] + logf(rsum[2]) : kNegInf;
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + 8 + lr1] =
          rsum[3] > 0.f ? rmax[3] + logf(rsum[3]) : kNegInf;
    }
    pair_barrier(m_tile);
  } else {
    pair_barrier(m_tile);
    inv[0] = scratch.pf.inv[lr0];
    inv[1] = scratch.pf.inv[lr1];
    inv[2] = scratch.pf.inv[8 + lr0];
    inv[3] = scratch.pf.inv[8 + lr1];
  }

  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    __half* r0 =
        out + (static_cast<int64_t>(g) * kRows + m_tile * 16 + mb * 8 + lr0) * kHeadDim +
        d_half * 128;
    __half* r1 =
        out + (static_cast<int64_t>(g) * kRows + m_tile * 16 + mb * 8 + lr1) * kHeadDim +
        d_half * 128;
    const float i0 = inv[mb * 2];
    const float i1 = inv[mb * 2 + 1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 32 + base_col;
      *reinterpret_cast<__half2*>(r0 + c0) =
          __halves2half2(__float2half_rn(o[mb][nt][0] * i0), __float2half_rn(o[mb][nt][1] * i0));
      *reinterpret_cast<__half2*>(r0 + c0 + 4) =
          __halves2half2(__float2half_rn(o[mb][nt][4] * i0), __float2half_rn(o[mb][nt][5] * i0));
      *reinterpret_cast<__half2*>(r1 + c0) =
          __halves2half2(__float2half_rn(o[mb][nt][2] * i1), __float2half_rn(o[mb][nt][3] * i1));
      *reinterpret_cast<__half2*>(r1 + c0 + 4) =
          __halves2half2(__float2half_rn(o[mb][nt][6] * i1), __float2half_rn(o[mb][nt][7] * i1));
    }
  }
}


// ---------------------------------------------------------------------------
// Group-12 (48 rows = 3 M16 tiles, 192 threads, 47,872 B -> 2 CTAs/SM) for HQ=4
// with fused GPU SMEM hash-dedup Page4 planner (no external planner needed).
// ---------------------------------------------------------------------------
constexpr int kG12HTSize = 8000;  // 8000 * 12 B = 96,000 B <= 98,304 B Volta max SMEM

__global__ void __launch_bounds__(1024, 1)
plan_g12_page4_kernel(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ blocks,
    const int32_t* __restrict__ seq_len_ptr,
    int32_t* __restrict__ out_pages,
    uint64_t* __restrict__ out_masks,
    int32_t* __restrict__ out_lens,
    int32_t* __restrict__ out_boffs,
    int rows,
    int width,
    int page_size,
    int num_pages16,
    int max_pages,
    int num_g12) {
  const int g = blockIdx.x;
  if (g >= num_g12) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;

  extern __shared__ char raw[];
  int32_t* ht_key = reinterpret_cast<int32_t*>(raw);
  uint32_t* ht_lo = reinterpret_cast<uint32_t*>(raw + kG12HTSize * sizeof(int32_t));
  uint32_t* ht_hi = reinterpret_cast<uint32_t*>(raw + kG12HTSize * (sizeof(int32_t) + sizeof(uint32_t)));
  __shared__ int s_out_cnt;

  {
    int4* ht_key4 = reinterpret_cast<int4*>(ht_key);
    uint4* ht_lo4 = reinterpret_cast<uint4*>(ht_lo);
    uint4* ht_hi4 = reinterpret_cast<uint4*>(ht_hi);
    constexpr int kHT4 = kG12HTSize / 4;
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < kHT4; i += 1024) {
      ht_key4[i] = neg1;
      ht_lo4[i] = zero4;
      ht_hi4[i] = zero4;
    }
  }
  if (tid == 0) s_out_cnt = 0;
  __syncthreads();

  const int total_seq_len = seq_len_ptr[0];
  const int row0 = g * 12;
  const int sub_pages = page_size >> 2;
  const bool p16_pow2 = (page_size == 16);

  // Native 32-bit SMEM atomicOr (no 64-bit CAS retry!) + read-before-CAS fast hit path.
  auto insert_p4_32 = [&](int phys_p4, int lr, uint32_t nib) __attribute__((always_inline)) {
    uint32_t b16 = __umulhi(
        static_cast<uint32_t>(phys_p4 >> 2) * 2654435761u,
        static_cast<uint32_t>(kG12HTSize >> 2));
    uint32_t slot = (b16 << 2) | (static_cast<uint32_t>(phys_p4) & 3u);
    const bool is_hi = (lr >= 8);
    const uint32_t bits32 = nib << ((lr & 7) * 4);
    for (int probe = 0; probe < kG12HTSize; ++probe) {
      int cur = ht_key[slot];
      if (cur != phys_p4) {
        int prev = atomicCAS(&ht_key[slot], -1, phys_p4);
        if (prev != -1 && prev != phys_p4) {
          slot = (slot + 1 == kG12HTSize) ? 0 : (slot + 1);
          continue;
        }
      }
      if (is_hi) {
        atomicOr(&ht_hi[slot], bits32);
      } else {
        atomicOr(&ht_lo[slot], bits32);
      }
      break;
    }
  };

  if (width == 512) {
    // Direct compressed block_indices [rows, 512] fast path (compress_ratio=4):
    // Eliminates expand_qsa_block_indices + 67 MB [rows, 2051] write/read!
    constexpr int total_b4 = 12 * 128;  // 1536 int4 loads across 1024 threads (~2 iters!)
    for (int it = tid; it < total_b4; it += 1024) {
      const int lr = it >> 7;
      const int col4 = (it & 127) << 2;
      const int r = row0 + lr;
      if (r >= rows) continue;
      const int visible = total_seq_len - rows + r + 1;
      if (visible <= 0) continue;
      const int4 b4 = __ldg(reinterpret_cast<const int4*>(
          indices + static_cast<int64_t>(r) * 512 + col4));
      const int bvals[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int b = bvals[k];
        if (b < 0) continue;
        const int tok0 = b << 2;
        if (tok0 >= visible) continue;
        const int log_p16 = p16_pow2 ? (b >> 2) : (tok0 / page_size);
        if (log_p16 < 0 || log_p16 >= num_pages16) continue;
        const int phys_p16 = __ldg(blocks + log_p16);
        if (phys_p16 < 0) continue;
        const int phys_p4 = p16_pow2
            ? (phys_p16 * 4 + (b & 3))
            : (phys_p16 * sub_pages + ((tok0 - log_p16 * page_size) >> 2));
        const uint32_t nib = (tok0 + 3 < visible)
            ? 0xFu
            : ((1u << (visible - tok0)) - 1u);
        insert_p4_32(phys_p4, lr, nib);
      }
    }
    if (tid < 12) {
      const int lr = tid;
      const int r = row0 + lr;
      if (r < rows) {
        const int visible = total_seq_len - rows + r + 1;
        const int tail_count = visible & 3;
        if (visible > 0 && tail_count > 0) {
          const int b = visible >> 2;
          const int tok0 = b << 2;
          const int log_p16 = p16_pow2 ? (b >> 2) : (tok0 / page_size);
          if (log_p16 >= 0 && log_p16 < num_pages16) {
            const int phys_p16 = __ldg(blocks + log_p16);
            if (phys_p16 >= 0) {
              const int phys_p4 = p16_pow2
                  ? (phys_p16 * 4 + (b & 3))
                  : (phys_p16 * sub_pages + ((tok0 - log_p16 * page_size) >> 2));
              const uint32_t nib = (1u << tail_count) - 1u;
              insert_p4_32(phys_p4, lr, nib);
            }
          }
        }
      }
    }
  } else {
    const int width4 = width >> 2;
    const int total_q4 = 12 * width4;
    const bool w4_512 = (width4 == 512);
    const bool aligned4 = ((width & 3) == 0);
    for (int it = tid; it < total_q4; it += 1024) {
      const int lr = w4_512 ? (it >> 9) : (it / width4);
      const int col4 = (w4_512 ? (it & 511) : (it % width4)) << 2;
      const int r = row0 + lr;
      if (r >= rows) continue;
      const int visible = total_seq_len - rows + r + 1;
      if (visible <= 0 || col4 >= visible) continue;
      const int32_t* row_ptr = indices + static_cast<int64_t>(r) * width + col4;
      int4 t4;
      if (aligned4 || ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        t4 = __ldg(reinterpret_cast<const int4*>(row_ptr));
      } else if ((reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u) {
        int2 a = __ldg(reinterpret_cast<const int2*>(row_ptr));
        int2 b = __ldg(reinterpret_cast<const int2*>(row_ptr + 2));
        t4 = make_int4(a.x, a.y, b.x, b.y);
      } else {
        t4.x = __ldg(row_ptr);
        t4.y = __ldg(row_ptr + 1);
        t4.z = __ldg(row_ptr + 2);
        t4.w = __ldg(row_ptr + 3);
      }
      if (t4.x >= 0 && ((t4.x & 3) == 0) && t4.y == t4.x + 1 &&
          t4.z == t4.x + 2 && t4.w == t4.x + 3 && t4.w < visible &&
          (col4 + 3) < visible) {
        const int log_p16 = p16_pow2 ? (t4.x >> 4) : (t4.x / page_size);
        if (log_p16 < num_pages16) {
          const int phys_p16 = __ldg(blocks + log_p16);
          if (phys_p16 >= 0) {
            const int in_p16 = p16_pow2 ? (t4.x & 15) : (t4.x - log_p16 * page_size);
            const int phys_p4 = phys_p16 * sub_pages + (in_p16 >> 2);
            insert_p4_32(phys_p4, lr, 0xFu);
          }
        }
      } else {
        const int vals[4] = {t4.x, t4.y, t4.z, t4.w};
        int p4s[4];
        uint32_t m4s[4];
        int n_uniq = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (col4 + k >= visible) break;
          const int tok = vals[k];
          if (tok < 0 || tok >= visible) continue;
          const int log_p16 = p16_pow2 ? (tok >> 4) : (tok / page_size);
          if (log_p16 < 0 || log_p16 >= num_pages16) continue;
          const int phys_p16 = __ldg(blocks + log_p16);
          if (phys_p16 < 0) continue;
          const int in_p16 = p16_pow2 ? (tok & 15) : (tok - log_p16 * page_size);
          const int phys_p4 = phys_p16 * sub_pages + (in_p16 >> 2);
          const uint32_t bit = 1u << (in_p16 & 3);
          bool merged = false;
          for (int u = 0; u < n_uniq; ++u) {
            if (p4s[u] == phys_p4) {
              m4s[u] |= bit;
              merged = true;
              break;
            }
          }
          if (!merged) {
            p4s[n_uniq] = phys_p4;
            m4s[n_uniq] = bit;
            ++n_uniq;
          }
        }
        for (int u = 0; u < n_uniq; ++u) {
          insert_p4_32(p4s[u], lr, m4s[u]);
        }
      }
    }
    const int tail_w = width & 3;
    if (tail_w != 0) {
      const int col_base = width4 << 2;
      const int total_tail = 12 * tail_w;
      if (tid < total_tail) {
        const int lr = tid / tail_w;
        const int col = col_base + (tid - lr * tail_w);
        const int r = row0 + lr;
        if (r < rows) {
          const int visible = total_seq_len - rows + r + 1;
          if (visible > 0 && col < visible) {
            const int tok = __ldg(indices + static_cast<int64_t>(r) * width + col);
            if (tok >= 0 && tok < visible) {
              const int log_p16 = p16_pow2 ? (tok >> 4) : (tok / page_size);
              if (log_p16 >= 0 && log_p16 < num_pages16) {
                const int phys_p16 = __ldg(blocks + log_p16);
                if (phys_p16 >= 0) {
                  const int in_p16 = p16_pow2 ? (tok & 15) : (tok - log_p16 * page_size);
                  const int phys_p4 = phys_p16 * sub_pages + (in_p16 >> 2);
                  insert_p4_32(phys_p4, lr, 1u << (in_p16 & 3));
                }
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  // Fast 7-bucket singleton-warp ballot compaction:
  //   b0     = multi-warp shared pages (popc(wmask) >= 2)
  //   b1..b6 = pure singleton-warp pages (only warp 0..5 active -> 5/6 warps skip QK+PV!)
  // Pass 2 uses warp-ballot compaction to preserve contiguous 16-token sub-page locality!
  __shared__ int s_bcnt[8];
  __shared__ int s_boff[8];
  if (tid < 8) {
    s_bcnt[tid] = 0;
    s_boff[tid] = 0;
  }
  __syncthreads();

  auto mask_to_wbucket = [](uint32_t lo, uint32_t hi) __attribute__((always_inline)) -> int {
    const int wm = ((lo & 0x000000FFu) != 0u ? 1 : 0) |
                   ((lo & 0x0000FF00u) != 0u ? 2 : 0) |
                   ((lo & 0x00FF0000u) != 0u ? 4 : 0) |
                   ((lo & 0xFF000000u) != 0u ? 8 : 0) |
                   ((hi & 0x000000FFu) != 0u ? 16 : 0) |
                   ((hi & 0x0000FF00u) != 0u ? 32 : 0);
    if (wm == 0) return 7;
    if ((wm & (wm - 1)) == 0) {
      return 1 + (__ffs(wm) - 1);
    }
    return 0;
  };

  {
    int lcnt[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < kG12HTSize; i += 1024) {
      const int k = ht_key[i];
      if (k >= 0) {
        const int b = mask_to_wbucket(ht_lo[i], ht_hi[i]);
        if (b < 7) lcnt[b] += 1;
      }
    }
#pragma unroll
    for (int bb = 0; bb < 7; ++bb) {
      int v = lcnt[bb];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0 && v != 0) {
        atomicAdd(&s_bcnt[bb], v);
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    int acc = 0;
#pragma unroll
    for (int bb = 0; bb < 7; ++bb) {
      s_boff[bb] = acc;
      if (out_boffs != nullptr) out_boffs[static_cast<int64_t>(g) * 8 + bb] = min(acc, max_pages);
      acc += s_bcnt[bb];
    }
    if (out_boffs != nullptr) out_boffs[static_cast<int64_t>(g) * 8 + 7] = min(acc, max_pages);
    s_out_cnt = acc;
  }
  __syncthreads();

  int32_t* po = out_pages + static_cast<int64_t>(g) * max_pages;
  uint64_t* mo = out_masks + static_cast<int64_t>(g) * max_pages;
  for (int base = 0; base < kG12HTSize; base += 1024) {
    const int i = base + tid;
    const int k = (i < kG12HTSize) ? ht_key[i] : -1;
    const uint32_t lo = (k >= 0) ? ht_lo[i] : 0u;
    const uint32_t hi = (k >= 0) ? ht_hi[i] : 0u;
    const int b = (k >= 0) ? mask_to_wbucket(lo, hi) : 7;
    if (__any_sync(0xffffffffu, b < 7)) {
#pragma unroll
      for (int bb = 0; bb < 7; ++bb) {
        const uint32_t m = __ballot_sync(0xffffffffu, b == bb);
        if (m != 0u) {
          int wbase = 0;
          if (lane == 0) {
            wbase = atomicAdd(&s_boff[bb], __popc(m));
          }
          wbase = __shfl_sync(0xffffffffu, wbase, 0);
          if (b == bb) {
            const int pos = wbase + __popc(m & ((1u << lane) - 1u));
            if (pos < max_pages) {
              po[pos] = k;
              mo[pos] = static_cast<uint64_t>(lo) |
                        (static_cast<uint64_t>(hi) << 32);
            }
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    out_lens[g] = min(s_out_cnt, max_pages) * 4;
  }
}
template <int kWarps, int kKvIters, typename KvT>
__device__ __forceinline__ void prefetch_kv64(
    typename KvRawType<KvT>::type (&regs)[kKvIters],
    const KvT* __restrict__ cache,
    const int* __restrict__ pids,
    const uint64_t* __restrict__ masks,
    int t0,
    int vk,
    int64_t bs,
    int64_t ts,
    int warp,
    int lane) {
#pragma unroll
  for (int it = 0; it < kKvIters; ++it) {
    const int row = warp + it * kWarps;
    if (row < vk) {
      const int kv = t0 + row;
      const int pi = kv >> 2;
      const int tp = kv & 3;
      if ((__ldg(masks + pi) & (0x0000111111111111ULL << tp)) != 0ULL) {
        const int pb = __ldg(pids + pi);
        regs[it] = KvRawType<KvT>::load(
            cache + static_cast<int64_t>(pb) * bs + static_cast<int64_t>(tp) * ts,
            lane);
      } else {
        regs[it] = KvRawType<KvT>::zero();
      }
    } else if (row < kBlockN) {
      regs[it] = KvRawType<KvT>::zero();
    }
  }
}

struct alignas(256) SmemG12H4 {
  static constexpr int kRows = 48;
  static constexpr int kMTiles = 3;
  alignas(16) __half q[kRows * kQStride];
  alignas(16) uint4 kv[kBlockN * 32];
  M16Scratch mt[kMTiles];
};
static_assert(sizeof(SmemG12H4) <= 49152, "SmemG12H4 must fit 2 CTAs/SM in Volta 96 KB SMEM");

template <typename KvT>
__global__ void __launch_bounds__(192, 2)
grouped_sparse_page4_hmma_g12_h4_kernel(
    const __half* __restrict__ q,
    const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const uint64_t* __restrict__ token_masks,
    const int* __restrict__ seq_lens,
    __half* __restrict__ out,
    float* __restrict__ lse,
    int max_num_blocks,
    int64_t kbs,
    int64_t kts,
    int64_t vbs,
    int64_t vts,
    float qk_scale,
    int num_groups,
    int total_q_rows) {
  constexpr int kHeadQ = 4;
  constexpr int kRows = 48;
  constexpr int kWarps = 6;
  constexpr int kThreads = 192;
  constexpr int kKvIters = 6;

  const int g = blockIdx.x;
  if (g >= num_groups) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_tile = warp >> 1;
  const int d_half = warp & 1;
  const int qp = (lane >> 2) & 3;
  const int rA = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int total_kv = seq_lens[g];
  const int valid_q_rows = min(kRows, max(0, total_q_rows - g * kRows));
  if (total_kv <= 0) {
    for (int i = tid; i < valid_q_rows * kHeadDim; i += kThreads) {
      out[static_cast<int64_t>(g) * kRows * kHeadDim + i] = __float2half_rn(0.f);
    }
    if (tid < valid_q_rows) {
      lse[static_cast<int64_t>(g) * kRows + tid] = kNegInf;
    }
    return;
  }

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemG12H4*>(raw);
  const int* pids = block_table + static_cast<int64_t>(g) * max_num_blocks;
  const uint64_t* masks = token_masks + static_cast<int64_t>(g) * max_num_blocks;
  const __half* qg = q + static_cast<int64_t>(g) * kRows * kHeadDim;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qr = warp * 8 + it;
    reinterpret_cast<uint4*>(sm.q + qr * kQStride)[lane] =
        (qr < valid_q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(qg + qr * kHeadDim) + lane)
            : make_uint4(0u, 0u, 0u, 0u);
  }

  const int lr0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int lr1 = lr0 + 2;
  uint64_t m_tok_mask = 0ULL;
  for (int rr = m_tile * 16; rr < m_tile * 16 + 16; ++rr) {
    m_tok_mask |= (0xFULL << ((rr / kHeadQ) * 4));
  }

  float rmax[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
  float rsum[4] = {0.f, 0.f, 0.f, 0.f};
  float o[2][4][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[mb][nt][i] = 0.f;

  typename KvRawType<KvT>::type kvr[kKvIters];
  prefetch_kv64<kWarps, kKvIters>(kvr, k_cache, pids, masks, 0, min(kBlockN, total_kv), kbs, kts, warp, lane);
  store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
  __syncthreads();

  auto& scratch = sm.mt[m_tile];
  const __half* q_row0 = sm.q + (m_tile * 16 + rA) * kQStride + d_half * 128;
  const __half* q_row1 = sm.q + (m_tile * 16 + 8 + rA) * kQStride + d_half * 128;
  const int k_row_idx = qp * 8 + rA;
  const uint4* k_row_u4 = sm.kv + k_row_idx * 32;
  const int k_swz = ((k_row_idx & 3) << 1) | ((k_row_idx >> 2) & 1);
  const int k_u4_base = d_half * 16;
  const float qk_scale_log2 = qk_scale * 1.4426950408889634f;

  for (int t0 = 0; t0 < total_kv; t0 += kBlockN) {
    const int vk = min(kBlockN, total_kv - t0);
    const int vp = (vk + 3) >> 2;
    const uint64_t* tmask_ptr = masks + (t0 >> 2);
    uint64_t any_mask = 0ULL;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (p < vp) any_mask |= __ldg(tmask_ptr + p);
    }
    const bool cta_act = (any_mask != 0ULL);
    const bool m_act = ((any_mask & m_tok_mask) != 0ULL);

    if (cta_act) {
      prefetch_kv64<kWarps, kKvIters>(kvr, v_cache, pids, masks, t0, vk, vbs, vts, warp, lane);
    }

    if (m_act) {
      float sc[2][8];
#pragma unroll
      for (int mb = 0; mb < 2; ++mb)
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[mb][i] = 0.f;

#pragma unroll 16
      for (int ku = 0; ku < 16; ++ku) {
        const uint4 qa0 = *reinterpret_cast<const uint4*>(q_row0 + ku * 8);
        const uint4 qa1 = *reinterpret_cast<const uint4*>(q_row1 + ku * 8);
        const uint4 kb0 = k_row_u4[(k_u4_base + ku) ^ k_swz];
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
        const unsigned* B = reinterpret_cast<const unsigned*>(&kb0);
        SM70_HMMA_RC(sc[0], A0[0], A0[1], B[0], B[1]);
        SM70_HMMA_RC(sc[1], A1[0], A1[1], B[0], B[1]);
        SM70_HMMA_RC(sc[0], A0[2], A0[3], B[2], B[3]);
        SM70_HMMA_RC(sc[1], A1[2], A1[3], B[2], B[3]);
      }

      if (d_half == 1) {
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          float* dst = scratch.red + (mb * 32 + lane) * 8;
          *reinterpret_cast<float4*>(dst) = make_float4(sc[mb][0], sc[mb][1], sc[mb][2], sc[mb][3]);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(sc[mb][4], sc[mb][5], sc[mb][6], sc[mb][7]);
        }
        pair_barrier(m_tile);
        pair_barrier(m_tile);
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const float ed0 = scratch.pf.ed[mb * 8 + lr0];
          const float ed1 = scratch.pf.ed[mb * 8 + lr1];
          if (__any_sync(0xffffffffu, (ed0 != 1.f) || (ed1 != 1.f))) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
              o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
              o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
              o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
            }
          }
        }
      } else {
        pair_barrier(m_tile);
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const float* src = scratch.red + (mb * 32 + lane) * 8;
          const float4 p0 = *reinterpret_cast<const float4*>(src);
          const float4 p1 = *reinterpret_cast<const float4*>(src + 4);
          sc[mb][0] += p0.x; sc[mb][1] += p0.y; sc[mb][2] += p0.z; sc[mb][3] += p0.w;
          sc[mb][4] += p1.x; sc[mb][5] += p1.y; sc[mb][6] += p1.z; sc[mb][7] += p1.w;
        }
        const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
        const int c0 = base_col, c4 = c0 + 4;
        const uint64_t m_lo = ((c0 >> 2) < vp) ? __ldg(tmask_ptr + (c0 >> 2)) : 0ULL;
        const uint64_t m_hi = ((c4 >> 2) < vp) ? __ldg(tmask_ptr + (c4 >> 2)) : 0ULL;
        const int b_lo = c0 & 3, b_hi = c4 & 3;
        __half* my_p = scratch.pf.p;
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const int t0_i = (m_tile * 16 + mb * 8 + lr0) / kHeadQ;
          const int t1_i = (m_tile * 16 + mb * 8 + lr1) / kHeadQ;
          const float s00 = ((c0 < vk) && (m_lo & (1ULL << (t0_i * 4 + b_lo)))) ? sc[mb][0] * qk_scale_log2 : kNegInf;
          const float s01 = ((c0 + 1 < vk) && (m_lo & (1ULL << (t0_i * 4 + b_lo + 1)))) ? sc[mb][1] * qk_scale_log2 : kNegInf;
          const float s04 = ((c4 < vk) && (m_hi & (1ULL << (t0_i * 4 + b_hi)))) ? sc[mb][4] * qk_scale_log2 : kNegInf;
          const float s05 = ((c4 + 1 < vk) && (m_hi & (1ULL << (t0_i * 4 + b_hi + 1)))) ? sc[mb][5] * qk_scale_log2 : kNegInf;
          const float s10 = ((c0 < vk) && (m_lo & (1ULL << (t1_i * 4 + b_lo)))) ? sc[mb][2] * qk_scale_log2 : kNegInf;
          const float s11 = ((c0 + 1 < vk) && (m_lo & (1ULL << (t1_i * 4 + b_lo + 1)))) ? sc[mb][3] * qk_scale_log2 : kNegInf;
          const float s14 = ((c4 < vk) && (m_hi & (1ULL << (t1_i * 4 + b_hi)))) ? sc[mb][6] * qk_scale_log2 : kNegInf;
          const float s15 = ((c4 + 1 < vk) && (m_hi & (1ULL << (t1_i * 4 + b_hi + 1)))) ? sc[mb][7] * qk_scale_log2 : kNegInf;

          const float nm0 = fmaxf(rmax[mb * 2], rmax8(fmaxf(fmaxf(s00, s01), fmaxf(s04, s05))));
          const float nm1 = fmaxf(rmax[mb * 2 + 1], rmax8(fmaxf(fmaxf(s10, s11), fmaxf(s14, s15))));
          const float em0 = (nm0 > kNegInf * 0.5f) ? nm0 : 0.f;
          const float em1 = (nm1 > kNegInf * 0.5f) ? nm1 : 0.f;
          const float w00 = exp2f(s00 - em0);
          const float w01 = exp2f(s01 - em0);
          const float w04 = exp2f(s04 - em0);
          const float w05 = exp2f(s05 - em0);
          const float w10 = exp2f(s10 - em1);
          const float w11 = exp2f(s11 - em1);
          const float w14 = exp2f(s14 - em1);
          const float w15 = exp2f(s15 - em1);
          const float ts0 = rsum8((w00 + w01) + (w04 + w05));
          const float ts1 = rsum8((w10 + w11) + (w14 + w15));

          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0) = __floats2half2_rn(w00, w01);
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0 + 4) = __floats2half2_rn(w04, w05);
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0) = __floats2half2_rn(w10, w11);
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0 + 4) = __floats2half2_rn(w14, w15);

          float ed0 = (ts0 > 0.f && nm0 != rmax[mb * 2]) ? exp2f(rmax[mb * 2] - nm0) : 1.f;
          float ed1 = (ts1 > 0.f && nm1 != rmax[mb * 2 + 1]) ? exp2f(rmax[mb * 2 + 1] - nm1) : 1.f;
          if (ts0 > 0.f) {
            rsum[mb * 2] = rsum[mb * 2] * ed0 + ts0;
            rmax[mb * 2] = nm0;
          }
          if (ts1 > 0.f) {
            rsum[mb * 2 + 1] = rsum[mb * 2 + 1] * ed1 + ts1;
            rmax[mb * 2 + 1] = nm1;
          }
          if (__any_sync(0xffffffffu, (ed0 != 1.f) || (ed1 != 1.f))) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
              o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
              o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
              o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
            }
          }
          if ((lane & 14) == 0) {
            scratch.pf.ed[mb * 8 + lr0] = ed0;
            scratch.pf.ed[mb * 8 + lr1] = ed1;
          }
        }
        pair_barrier(m_tile);
      }
    }

    const int nxt = t0 + kBlockN;
    const bool hn = (nxt < total_kv);
    if (cta_act) {
      __syncthreads();
      store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
      __syncthreads();
      if (hn) {
        prefetch_kv64<kWarps, kKvIters>(kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt), kbs, kts, warp, lane);
      }
      if (m_act) {
        const __half* my_p = scratch.pf.p;
        const int kB_lane = lane & 3;
        const int v_u2_hi = (lane & 16) ? 1 : 0;
        const int v_u4_base = d_half * 16 + qp;
        const int v_swz_lo = (kB_lane << 1);
        const int v_swz_hi = (kB_lane << 1) | 1;
#pragma unroll
        for (int kk = 0; kk < kBlockN; kk += 8) {
          const uint4 pa0 = *reinterpret_cast<const uint4*>(my_p + rA * kPStride + kk);
          const uint4 pa1 = *reinterpret_cast<const uint4*>(my_p + (8 + rA) * kPStride + kk);
          const unsigned* P0 = reinterpret_cast<const unsigned*>(&pa0);
          const unsigned* P1 = reinterpret_cast<const unsigned*>(&pa1);
          const uint4* v0_row = sm.kv + (kk + kB_lane) * 32;
          const uint4* v1_row = sm.kv + (kk + 4 + kB_lane) * 32;
          uint2 vb[4];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint2* ptr = reinterpret_cast<const uint2*>(v0_row + ((v_u4_base + nt * 4) ^ v_swz_lo));
            vb[nt] = ptr[v_u2_hi];
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            SM70_HMMA_RR(o[0][nt], P0[0], P0[1], vb[nt].x, vb[nt].y);
            SM70_HMMA_RR(o[1][nt], P1[0], P1[1], vb[nt].x, vb[nt].y);
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint2* ptr = reinterpret_cast<const uint2*>(v1_row + ((v_u4_base + nt * 4) ^ v_swz_hi));
            vb[nt] = ptr[v_u2_hi];
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            SM70_HMMA_RR(o[0][nt], P0[2], P0[3], vb[nt].x, vb[nt].y);
            SM70_HMMA_RR(o[1][nt], P1[2], P1[3], vb[nt].x, vb[nt].y);
          }
        }
      }
      if (hn) {
        __syncthreads();
        store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
        __syncthreads();
      }
    } else if (hn) {
      prefetch_kv64<kWarps, kKvIters>(kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt), kbs, kts, warp, lane);
      __syncthreads();
      store_kv_swz<kWarps, kKvIters, KvT>(sm.kv, kvr, warp, lane);
      __syncthreads();
    }
  }

  float inv[4];
  if (d_half == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) inv[i] = rsum[i] > 0.f ? 1.f / rsum[i] : 0.f;
    if ((lane & 14) == 0) {
      scratch.pf.inv[lr0] = inv[0];
      scratch.pf.inv[lr1] = inv[1];
      scratch.pf.inv[8 + lr0] = inv[2];
      scratch.pf.inv[8 + lr1] = inv[3];
      constexpr float kLn2 = 0.6931471805599453f;
      if (m_tile * 16 + lr0 < valid_q_rows)
        lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr0] = rsum[0] > 0.f ? rmax[0] * kLn2 + logf(rsum[0]) : kNegInf;
      if (m_tile * 16 + lr1 < valid_q_rows)
        lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr1] = rsum[1] > 0.f ? rmax[1] * kLn2 + logf(rsum[1]) : kNegInf;
      if (m_tile * 16 + 8 + lr0 < valid_q_rows)
        lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + 8 + lr0] = rsum[2] > 0.f ? rmax[2] * kLn2 + logf(rsum[2]) : kNegInf;
      if (m_tile * 16 + 8 + lr1 < valid_q_rows)
        lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + 8 + lr1] = rsum[3] > 0.f ? rmax[3] * kLn2 + logf(rsum[3]) : kNegInf;
    }
    pair_barrier(m_tile);
  } else {
    pair_barrier(m_tile);
    inv[0] = scratch.pf.inv[lr0];
    inv[1] = scratch.pf.inv[lr1];
    inv[2] = scratch.pf.inv[8 + lr0];
    inv[3] = scratch.pf.inv[8 + lr1];
  }

  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int row0_l = m_tile * 16 + mb * 8 + lr0;
    const int row1_l = m_tile * 16 + mb * 8 + lr1;
    __half* r0 = out + (static_cast<int64_t>(g) * kRows + row0_l) * kHeadDim + d_half * 128;
    __half* r1 = out + (static_cast<int64_t>(g) * kRows + row1_l) * kHeadDim + d_half * 128;
    const float i0 = inv[mb * 2];
    const float i1 = inv[mb * 2 + 1];
    if (row0_l < valid_q_rows) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 32 + base_col;
        *reinterpret_cast<__half2*>(r0 + c0) = __halves2half2(__float2half_rn(o[mb][nt][0] * i0), __float2half_rn(o[mb][nt][1] * i0));
        *reinterpret_cast<__half2*>(r0 + c0 + 4) = __halves2half2(__float2half_rn(o[mb][nt][4] * i0), __float2half_rn(o[mb][nt][5] * i0));
      }
    }
    if (row1_l < valid_q_rows) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 32 + base_col;
        *reinterpret_cast<__half2*>(r1 + c0) = __halves2half2(__float2half_rn(o[mb][nt][2] * i1), __float2half_rn(o[mb][nt][3] * i1));
        *reinterpret_cast<__half2*>(r1 + c0 + 4) = __halves2half2(__float2half_rn(o[mb][nt][6] * i1), __float2half_rn(o[mb][nt][7] * i1));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// High-throughput Full-D E5M2 Group-12 Page4 kernel (kBlockN = 64, 192 threads):
//   - 1 warp = 8 rows (2 tokens x 4 heads) x ALL D=256 (0 pair_barriers, 0 idle warps!)
//   - E5M2 stored directly in SMEM (16 KB = 64 keys -> 2x tile size, 1-way bank-conflict-free!)
//   - Pipelined SMEM pids/masks + inline PTX predicated LDG.E.64 (all 11 loads issued back-to-back!)
//   - 2-token skip granularity & independent 32-key half-tile skipping.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int e5_swz(int row) {
  return ((row & 3) << 2) | ((row >> 3) & 3);
}

__device__ __forceinline__ uint2 ldg_u2_pred(const uint2* ptr, bool pred) {
  uint2 r;
  const unsigned p = pred ? 1u : 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred %%p;\n\t"
      "setp.ne.u32 %%p, %3, 0;\n\t"
      "mov.b32 %0, 0;\n\t"
      "mov.b32 %1, 0;\n\t"
      "@%%p ld.global.nc.v2.u32 {%0, %1}, [%2];\n\t"
      "}\n"
      : "=r"(r.x), "=r"(r.y)
      : "l"(ptr), "r"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_u4_pred(const uint4* ptr, bool pred) {
  uint4 v;
  asm volatile(
      "{\n\t"
      " .reg .pred p;\n\t"
      " setp.ne.u32 p, %4, 0;\n\t"
      " mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0;\n\t"
      " @p ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "}\n\t"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(static_cast<int>(pred)), "l"(ptr));
  return v;
}


// ---------------------------------------------------------------------------
// Zero-spill, 2-barrier Full-D E5M2 Group-12 Page4 kernel (kBlockN = 32, 192 threads):
//   - 1 warp = 8 rows (2 tokens x 4 heads) x ALL D=256 (0 pair_barriers, 0 idle warps!)
//   - Separate 8 KB sm.k + 8 KB sm.v E5M2 buffers -> ONLY 2 __syncthreads() per tile!
//   - Only 6 kvr + 8 sc regs -> ~120 regs, ZERO register spills, 2 CTAs/SM!
//   - Pipelined SMEM pids/masks + inline PTX predicated LDG.E.64 (6 loads back-to-back!)
//   - 1-way bank-conflict-free Store, QK^T, and PV + 2-token warp skip granularity.
// ---------------------------------------------------------------------------
struct alignas(256) SmemG12H4E5N32 {
  static constexpr int kRows = 48;
  alignas(16) uint4 q[kRows * 32];             // 24,576 B (XOR swizzled by row & 7)
  alignas(16) uint2 k[kBlockN * 32];           //  8,192 B (E5M2, XOR swizzled by e5_swz(row))
  alignas(16) uint2 v[kBlockN * 32];           //  8,192 B (E5M2, separate from k -> 2 barriers!)
  alignas(16) __half p[6][8 * kPStride];       //  3,840 B (private per-warp P buffer)
  alignas(16) int32_t pids[2][8];              //     64 B
  alignas(16) uint64_t masks[2][8];            //    128 B
  uint32_t tok_act[2];                         //      8 B
};
static_assert(sizeof(SmemG12H4E5N32) <= 49152, "SmemG12H4E5N32 must fit 2 CTAs/SM in Volta 96 KB SMEM");

__global__ void __launch_bounds__(192, 2)
grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_table,
    const uint64_t* __restrict__ token_masks,
    const int* __restrict__ seq_lens,
    const int* __restrict__ bucket_offs,
    __half* __restrict__ out,
    float* __restrict__ lse,
    int max_num_blocks,
    int64_t kbs,
    int64_t kts,
    int64_t vbs,
    int64_t vts,
    float qk_scale,
    int num_groups,
    int total_q_rows) {
  constexpr int kRows = 48;
  constexpr int kWarps = 6;
  constexpr int kThreads = 192;
  constexpr int kKvIters = 6;

  const int g = blockIdx.x;
  if (g >= num_groups) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);
  const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
  const int lr1 = lr0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const int kB_lane = lane & 3;

  const int total_kv = seq_lens[g];
  const int valid_q_rows = min(kRows, max(0, total_q_rows - g * kRows));
  if (total_kv <= 0) {
    for (int i = tid; i < valid_q_rows * kHeadDim; i += kThreads) {
      out[static_cast<int64_t>(g) * kRows * kHeadDim + i] = __float2half_rn(0.f);
    }
    if (tid < valid_q_rows) {
      lse[static_cast<int64_t>(g) * kRows + tid] = kNegInf;
    }
    return;
  }

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemG12H4E5N32*>(raw);
  const int* pids_g = block_table + static_cast<int64_t>(g) * max_num_blocks;
  const uint64_t* masks_g = token_masks + static_cast<int64_t>(g) * max_num_blocks;
  const __half* qg = q + static_cast<int64_t>(g) * kRows * kHeadDim;

  const bool use_par_single = (bucket_offs != nullptr) && ((kbs & 15) == 0) && ((kts & 15) == 0);
  const int shared_kv = use_par_single
      ? min(total_kv, bucket_offs[static_cast<int64_t>(g) * 8 + 1] * 4)
      : total_kv;

  auto load_meta = [&](int st, int t_start) __attribute__((always_inline)) {
    if (warp == 0) {
      const int vk_m = min(kBlockN, shared_kv - t_start);
      const int vp_m = (vk_m + 3) >> 2;
      const int p0 = t_start >> 2;
      if (lane < 8) {
        sm.pids[st][lane] = (lane < vp_m) ? __ldg(pids_g + p0 + lane) : 0;
        sm.masks[st][lane] = (lane < vp_m) ? __ldg(masks_g + p0 + lane) : 0ULL;
      }
      const int pi = lane >> 2;
      const int tp = lane & 3;
      const uint64_t m = (pi < vp_m) ? __ldg(masks_g + p0 + pi) : 0ULL;
      const bool a = (lane < vk_m) && ((m & (0x0000111111111111ULL << tp)) != 0ULL);
      const uint32_t b = __ballot_sync(0xffffffffu, a);
      if (lane == 0) sm.tok_act[st] = b;
    }
  };

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qr = warp * 8 + it;
    sm.q[qr * 32 + (lane ^ (qr & 7))] =
        (qr < valid_q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(qg + qr * kHeadDim) + lane)
            : make_uint4(0u, 0u, 0u, 0u);
  }
  if (shared_kv > 0) {
    load_meta(0, 0);
  }
  __syncthreads();

  auto prefetch_kv_n32 = [&](uint2 (&regs)[kKvIters],
                             const uint8_t* __restrict__ cache,
                             int st,
                             int64_t bs,
                             int64_t ts) __attribute__((always_inline)) {
    const uint32_t ta = sm.tok_act[st];
#pragma unroll
    for (int it = 0; it < kKvIters; ++it) {
      const int row = warp + it * kWarps;
      const bool act = (row < kBlockN) && ((ta >> row) & 1u);
      const int pb = (row < kBlockN) ? sm.pids[st][row >> 2] : 0;
      const int tp = row & 3;
      const uint2* ptr = reinterpret_cast<const uint2*>(
                             cache + static_cast<int64_t>(pb) * bs + static_cast<int64_t>(tp) * ts) +
                         lane;
      regs[it] = ldg_u2_pred(ptr, act);
    }
  };

  auto store_kv_n32 = [&](uint2* __restrict__ dst, const uint2 (&regs)[kKvIters]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < kKvIters; ++it) {
      const int row = warp + it * kWarps;
      if (row < kBlockN) {
        dst[row * 32 + (lane ^ e5_swz(row))] = regs[it];
      }
    }
  };

  float rmax[2] = {kNegInf, kNegInf};
  float rsum[2] = {0.f, 0.f};
  float o[8][8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int i = 0; i < 8; ++i) o[nt][i] = 0.f;

  uint2 kvr[kKvIters];
  if (shared_kv > 0) {
    prefetch_kv_n32(kvr, k_cache, 0, kbs, kts);
    store_kv_n32(sm.k, kvr);
    if (kBlockN < shared_kv) {
      load_meta(1, kBlockN);
    }
    __syncthreads();
  }

  const uint64_t w_tok_mask = 0xFFULL << (warp * 8);
  const int tok_sh = (warp * 2 + hi16) * 4;
  const uint4* q_row_u4 = sm.q + (warp * 8 + rA) * 32;
  const int k_row0 = qp * 8 + rA;
  const int k_swz = e5_swz(k_row0);
  const uint2* k_ptr = sm.k + k_row0 * 32;
  __half* my_p = sm.p[warp];
  const float qk_scale_log2 = qk_scale * 1.4426950408889634f;

  const int p0_lo = base_col >> 2;
  const int p0_hi = (base_col + 4) >> 2;
  const int b_lo = base_col & 3;
  const int b_hi = (base_col + 4) & 3;

  for (int t0 = 0, step = 0; t0 < shared_kv; t0 += kBlockN, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int vk = min(kBlockN, shared_kv - t0);

    uint64_t any_mask = 0ULL;
#pragma unroll
    for (int p = 0; p < 8; ++p) any_mask |= sm.masks[cur][p];

    const bool cta_act = (any_mask != 0ULL);
    const bool w_act = ((any_mask & w_tok_mask) != 0ULL);

    if (cta_act) {
      prefetch_kv_n32(kvr, v_cache, cur, vbs, vts);
    }

    if (w_act) {
      float sc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
      for (int ku = 0; ku < 32; ++ku) {
        const uint4 qa = q_row_u4[ku ^ rA];
        const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
        const uint2 kb = k_ptr[ku ^ k_swz];
        SM70_HMMA_RC(sc, A[0], A[1], __byte_perm(kb.x, 0u, 0x1404u), __byte_perm(kb.x, 0u, 0x3424u));
        SM70_HMMA_RC(sc, A[2], A[3], __byte_perm(kb.y, 0u, 0x1404u), __byte_perm(kb.y, 0u, 0x3424u));
      }

      const uint32_t ml = static_cast<uint32_t>((sm.masks[cur][p0_lo] >> tok_sh) & 0xFu);
      const uint32_t mh = static_cast<uint32_t>((sm.masks[cur][p0_hi] >> tok_sh) & 0xFu);
      const bool v0 = (base_col < vk) && ((ml >> b_lo) & 1u);
      const bool v1 = (base_col + 1 < vk) && ((ml >> (b_lo + 1)) & 1u);
      const bool v4 = (base_col + 4 < vk) && ((mh >> b_hi) & 1u);
      const bool v5 = (base_col + 5 < vk) && ((mh >> (b_hi + 1)) & 1u);
      const float s00 = v0 ? sc[0] * qk_scale_log2 : kNegInf;
      const float s01 = v1 ? sc[1] * qk_scale_log2 : kNegInf;
      const float s04 = v4 ? sc[4] * qk_scale_log2 : kNegInf;
      const float s05 = v5 ? sc[5] * qk_scale_log2 : kNegInf;
      const float s10 = v0 ? sc[2] * qk_scale_log2 : kNegInf;
      const float s11 = v1 ? sc[3] * qk_scale_log2 : kNegInf;
      const float s14 = v4 ? sc[6] * qk_scale_log2 : kNegInf;
      const float s15 = v5 ? sc[7] * qk_scale_log2 : kNegInf;

      const float nm0 = fmaxf(rmax[0], rmax8(fmaxf(fmaxf(s00, s01), fmaxf(s04, s05))));
      const float nm1 = fmaxf(rmax[1], rmax8(fmaxf(fmaxf(s10, s11), fmaxf(s14, s15))));
      const float em0 = (nm0 > kNegInf * 0.5f) ? nm0 : 0.f;
      const float em1 = (nm1 > kNegInf * 0.5f) ? nm1 : 0.f;
      const float w00 = exp2f(s00 - em0);
      const float w01 = exp2f(s01 - em0);
      const float w04 = exp2f(s04 - em0);
      const float w05 = exp2f(s05 - em0);
      const float w10 = exp2f(s10 - em1);
      const float w11 = exp2f(s11 - em1);
      const float w14 = exp2f(s14 - em1);
      const float w15 = exp2f(s15 - em1);
      const float ts0 = rsum8((w00 + w01) + (w04 + w05));
      const float ts1 = rsum8((w10 + w11) + (w14 + w15));

      *reinterpret_cast<__half2*>(my_p + lr0 * kPStride + base_col) = __floats2half2_rn(w00, w01);
      *reinterpret_cast<__half2*>(my_p + lr0 * kPStride + base_col + 4) = __floats2half2_rn(w04, w05);
      *reinterpret_cast<__half2*>(my_p + lr1 * kPStride + base_col) = __floats2half2_rn(w10, w11);
      *reinterpret_cast<__half2*>(my_p + lr1 * kPStride + base_col + 4) = __floats2half2_rn(w14, w15);

      const float ed0 = (ts0 > 0.f && nm0 != rmax[0]) ? exp2f(rmax[0] - nm0) : 1.f;
      const float ed1 = (ts1 > 0.f && nm1 != rmax[1]) ? exp2f(rmax[1] - nm1) : 1.f;
      if (ts0 > 0.f) { rsum[0] = rsum[0] * ed0 + ts0; rmax[0] = nm0; }
      if (ts1 > 0.f) { rsum[1] = rsum[1] * ed1 + ts1; rmax[1] = nm1; }
      if (__any_sync(0xffffffffu, (ed0 != 1.f) || (ed1 != 1.f))) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o[nt][0] *= ed0; o[nt][1] *= ed0; o[nt][4] *= ed0; o[nt][5] *= ed0;
          o[nt][2] *= ed1; o[nt][3] *= ed1; o[nt][6] *= ed1; o[nt][7] *= ed1;
        }
      }
      __syncwarp();
    }

    const int nxt_t0 = t0 + kBlockN;
    const bool hn = (nxt_t0 < shared_kv);
    const int nxt2_t0 = t0 + 2 * kBlockN;
    const bool hn2 = (nxt2_t0 < shared_kv);

    // sm.v is already free from previous __syncthreads() -> store V directly!
    if (cta_act) {
      store_kv_n32(sm.v, kvr);
    }
    // Barrier #1: publishes sm.v AND confirms all warps finished reading sm.k & meta[cur]!
    __syncthreads();

    if (hn) {
      prefetch_kv_n32(kvr, k_cache, nxt, kbs, kts);
    }

    if (cta_act && w_act) {
#pragma unroll
      for (int kk = 0; kk < kBlockN; kk += 8) {
        const uint4 pa = *reinterpret_cast<const uint4*>(my_p + rA * kPStride + kk);
        const unsigned* P = reinterpret_cast<const unsigned*>(&pa);
        const int swz = (kB_lane << 2) | ((kk >> 3) & 3);
        const uint2* v0_row = sm.v + (kk + kB_lane) * 32;
        const uint2* v1_row = sm.v + (kk + 4 + kB_lane) * 32;
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          uint32_t vr[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nt = grp * 4 + j;
            vr[j] = reinterpret_cast<const uint32_t*>(v0_row + ((nt * 4 + qp) ^ swz))[hi16];
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nt = grp * 4 + j;
            SM70_HMMA_RR(o[nt], P[0], P[1], __byte_perm(vr[j], 0u, 0x1404u), __byte_perm(vr[j], 0u, 0x3424u));
          }
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          uint32_t vr[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nt = grp * 4 + j;
            vr[j] = reinterpret_cast<const uint32_t*>(v1_row + ((nt * 4 + qp) ^ swz))[hi16];
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nt = grp * 4 + j;
            SM70_HMMA_RR(o[nt], P[2], P[3], __byte_perm(vr[j], 0u, 0x1404u), __byte_perm(vr[j], 0u, 0x3424u));
          }
        }
      }
    }

    // sm.k & meta[cur] are already free after Barrier #1 -> store next K & meta[t0+64] directly!
    if (hn) {
      store_kv_n32(sm.k, kvr);
    }
    if (hn2) {
      load_meta(cur, nxt2_t0);
    }
    // Barrier #2: publishes sm.k & meta[t0+64] AND confirms all warps finished reading sm.v!
    if (hn) {
      __syncthreads();
    }
  }

  // Phase 2: Barrier-Free Parallel Warp-Private Singleton Streaming (b1..b6)!
  if (use_par_single) {
    if (shared_kv > 0) {
      __syncthreads();
    }
    const int sp_beg = bucket_offs[static_cast<int64_t>(g) * 8 + warp + 1];
    const int sp_end = bucket_offs[static_cast<int64_t>(g) * 8 + warp + 2];
    const int sp_pages = sp_end - sp_beg;
    if (sp_pages > 0) {
      static_assert(offsetof(SmemG12H4E5N32, v) == offsetof(SmemG12H4E5N32, k) + sizeof(SmemG12H4E5N32::k),
                    "sm.k and sm.v must be contiguous");
      uint2* my_v_buf0 = sm.k + warp * 256;
      uint2* my_v_buf1 = my_v_buf0 + 128;

      for (int p_off = 0; p_off < sp_pages; p_off += 8) {
        const int vp_w = min(8, sp_pages - p_off);
        const int vk_w = vp_w * 4;

        const int my_pid = (lane < vp_w) ? __ldg(pids_g + sp_beg + p_off + lane) : 0;
        const uint32_t my_m8 = (lane < vp_w)
            ? static_cast<uint32_t>((__ldg(masks_g + sp_beg + p_off + lane) >> (warp * 8)) & 0xFFu)
            : 0u;

        // 1. QK^T: direct-to-register uint4 K loads overlapped with HMMA_RC (zero SMEM for K!)
        const int k_pid = __shfl_sync(0xffffffffu, my_pid, k_row0 >> 2);
        const int k_tp = k_row0 & 3;
        const uint32_t k_m8 = __shfl_sync(0xffffffffu, my_m8, k_row0 >> 2);
        const bool k_act = (k_row0 < vk_w) && (((k_m8 | (k_m8 >> 4)) >> k_tp) & 1u);
        const uint4* k_tok_u4 = reinterpret_cast<const uint4*>(
            k_cache + static_cast<int64_t>(k_pid) * kbs + static_cast<int64_t>(k_tp) * kts);

        float sc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 kb_cur = ldg_u4_pred(k_tok_u4, k_act);
#pragma unroll 8
        for (int ku2 = 0; ku2 < 16; ++ku2) {
          uint4 kb_nxt;
          if (ku2 + 1 < 16) {
            kb_nxt = ldg_u4_pred(k_tok_u4 + ku2 + 1, k_act);
          }
          const uint4 qa0 = q_row_u4[(ku2 * 2) ^ rA];
          const uint4 qa1 = q_row_u4[(ku2 * 2 + 1) ^ rA];
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
          SM70_HMMA_RC(sc, A0[0], A0[1], __byte_perm(kb_cur.x, 0u, 0x1404u), __byte_perm(kb_cur.x, 0u, 0x3424u));
          SM70_HMMA_RC(sc, A0[2], A0[3], __byte_perm(kb_cur.y, 0u, 0x1404u), __byte_perm(kb_cur.y, 0u, 0x3424u));
          SM70_HMMA_RC(sc, A1[0], A1[1], __byte_perm(kb_cur.z, 0u, 0x1404u), __byte_perm(kb_cur.z, 0u, 0x3424u));
          SM70_HMMA_RC(sc, A1[2], A1[3], __byte_perm(kb_cur.w, 0u, 0x1404u), __byte_perm(kb_cur.w, 0u, 0x3424u));
          kb_cur = kb_nxt;
        }

        auto load_v_page4 = [&](int pi, uint2 (&vr)[4]) __attribute__((always_inline)) {
          const int v_pid = __shfl_sync(0xffffffffu, my_pid, pi);
          const uint32_t v_m8 = __shfl_sync(0xffffffffu, my_m8, pi);
          const uint32_t v_act4 = (pi < vp_w) ? ((v_m8 | (v_m8 >> 4)) & 0xFu) : 0u;
          const uint8_t* p_base = v_cache + static_cast<int64_t>(v_pid) * vbs;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const uint2* ptr = reinterpret_cast<const uint2*>(p_base + static_cast<int64_t>(r) * vts) + lane;
            vr[r] = ldg_u2_pred(ptr, (v_act4 >> r) & 1u);
          }
        };
        auto store_v_page4 = [&](uint2* dst, const uint2 (&vr)[4]) __attribute__((always_inline)) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            dst[r * 32 + (lane ^ (r << 2))] = vr[r];
          }
        };
        uint2 vr_buf[4];
        load_v_page4(0, vr_buf);

        // 2. Online Softmax
        const uint32_t m_lo8 = __shfl_sync(0xffffffffu, my_m8, p0_lo);
        const uint32_t m_hi8 = __shfl_sync(0xffffffffu, my_m8, p0_hi);
        const uint32_t ml = hi16 ? (m_lo8 >> 4) : (m_lo8 & 0xFu);
        const uint32_t mh = hi16 ? (m_hi8 >> 4) : (m_hi8 & 0xFu);
        const bool v0 = (base_col < vk_w) && ((ml >> b_lo) & 1u);
        const bool v1 = (base_col + 1 < vk_w) && ((ml >> (b_lo + 1)) & 1u);
        const bool v4 = (base_col + 4 < vk_w) && ((mh >> b_hi) & 1u);
        const bool v5 = (base_col + 5 < vk_w) && ((mh >> (b_hi + 1)) & 1u);
        const float s00 = v0 ? sc[0] * qk_scale_log2 : kNegInf;
        const float s01 = v1 ? sc[1] * qk_scale_log2 : kNegInf;
        const float s04 = v4 ? sc[4] * qk_scale_log2 : kNegInf;
        const float s05 = v5 ? sc[5] * qk_scale_log2 : kNegInf;
        const float s10 = v0 ? sc[2] * qk_scale_log2 : kNegInf;
        const float s11 = v1 ? sc[3] * qk_scale_log2 : kNegInf;
        const float s14 = v4 ? sc[6] * qk_scale_log2 : kNegInf;
        const float s15 = v5 ? sc[7] * qk_scale_log2 : kNegInf;

        const float nm0 = fmaxf(rmax[0], rmax8(fmaxf(fmaxf(s00, s01), fmaxf(s04, s05))));
        const float nm1 = fmaxf(rmax[1], rmax8(fmaxf(fmaxf(s10, s11), fmaxf(s14, s15))));
        const float em0 = (nm0 > kNegInf * 0.5f) ? nm0 : 0.f;
        const float em1 = (nm1 > kNegInf * 0.5f) ? nm1 : 0.f;
        const float w00 = exp2f(s00 - em0);
        const float w01 = exp2f(s01 - em0);
        const float w04 = exp2f(s04 - em0);
        const float w05 = exp2f(s05 - em0);
        const float w10 = exp2f(s10 - em1);
        const float w11 = exp2f(s11 - em1);
        const float w14 = exp2f(s14 - em1);
        const float w15 = exp2f(s15 - em1);
        const float ts0 = rsum8((w00 + w01) + (w04 + w05));
        const float ts1 = rsum8((w10 + w11) + (w14 + w15));

        *reinterpret_cast<__half2*>(my_p + lr0 * kPStride + base_col) = __floats2half2_rn(w00, w01);
        *reinterpret_cast<__half2*>(my_p + lr0 * kPStride + base_col + 4) = __floats2half2_rn(w04, w05);
        *reinterpret_cast<__half2*>(my_p + lr1 * kPStride + base_col) = __floats2half2_rn(w10, w11);
        *reinterpret_cast<__half2*>(my_p + lr1 * kPStride + base_col + 4) = __floats2half2_rn(w14, w15);

        const float ed0 = (rmax[0] > kNegInf * 0.5f && nm0 > rmax[0]) ? exp2f(rmax[0] - nm0) : 1.f;
        const float ed1 = (rmax[1] > kNegInf * 0.5f && nm1 > rmax[1]) ? exp2f(rmax[1] - nm1) : 1.f;
        if (ts0 > 0.f) { rsum[0] = rsum[0] * ed0 + ts0; rmax[0] = nm0; }
        if (ts1 > 0.f) { rsum[1] = rsum[1] * ed1 + ts1; rmax[1] = nm1; }
        if (__any_sync(0xffffffffu, (ed0 != 1.f) || (ed1 != 1.f))) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= ed0; o[nt][1] *= ed0; o[nt][4] *= ed0; o[nt][5] *= ed0;
            o[nt][2] *= ed1; o[nt][3] *= ed1; o[nt][6] *= ed1; o[nt][7] *= ed1;
          }
        }

        store_v_page4(my_v_buf0, vr_buf);
        __syncwarp();

        // 3. PV: double-buffered 4-row warp-private V streaming
        const int v_swz = kB_lane << 2;
        for (int pi = 0; pi < vp_w; ++pi) {
          uint2* cur_v = (pi & 1) ? my_v_buf1 : my_v_buf0;
          uint2* nxt_v = (pi & 1) ? my_v_buf0 : my_v_buf1;
          if (pi + 1 < vp_w) {
            load_v_page4(pi + 1, vr_buf);
          }
          const uint2 pa = *reinterpret_cast<const uint2*>(my_p + rA * kPStride + pi * 4);
          const uint2* v_row = cur_v + kB_lane * 32;
#pragma unroll
          for (int grp = 0; grp < 2; ++grp) {
            uint32_t vr4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int nt = grp * 4 + j;
              vr4[j] = reinterpret_cast<const uint32_t*>(v_row + ((nt * 4 + qp) ^ v_swz))[hi16];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int nt = grp * 4 + j;
              SM70_HMMA_RR(o[nt], pa.x, pa.y, __byte_perm(vr4[j], 0u, 0x1404u), __byte_perm(vr4[j], 0u, 0x3424u));
            }
          }
          if (pi + 1 < vp_w) {
            store_v_page4(nxt_v, vr_buf);
            __syncwarp();
          }
        }
      }
    }
  }

  const float inv0 = rsum[0] > 0.f ? 1.f / rsum[0] : 0.f;
  const float inv1 = rsum[1] > 0.f ? 1.f / rsum[1] : 0.f;
  const int row0_l = warp * 8 + lr0;
  const int row1_l = warp * 8 + lr1;
  if ((lane & 14) == 0) {
    constexpr float kLn2 = 0.6931471805599453f;
    if (row0_l < valid_q_rows) {
      lse[static_cast<int64_t>(g) * kRows + row0_l] =
          rsum[0] > 0.f ? rmax[0] * kLn2 + logf(rsum[0]) : kNegInf;
    }
    if (row1_l < valid_q_rows) {
      lse[static_cast<int64_t>(g) * kRows + row1_l] =
          rsum[1] > 0.f ? rmax[1] * kLn2 + logf(rsum[1]) : kNegInf;
    }
  }

  __half* r0 = out + (static_cast<int64_t>(g) * kRows + row0_l) * kHeadDim;
  __half* r1 = out + (static_cast<int64_t>(g) * kRows + row1_l) * kHeadDim;
  if (row0_l < valid_q_rows) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 32 + base_col;
      *reinterpret_cast<__half2*>(r0 + c0) = __floats2half2_rn(o[nt][0] * inv0, o[nt][1] * inv0);
      *reinterpret_cast<__half2*>(r0 + c0 + 4) = __floats2half2_rn(o[nt][4] * inv0, o[nt][5] * inv0);
    }
  }
  if (row1_l < valid_q_rows) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 32 + base_col;
      *reinterpret_cast<__half2*>(r1 + c0) = __floats2half2_rn(o[nt][2] * inv1, o[nt][3] * inv1);
      *reinterpret_cast<__half2*>(r1 + c0 + 4) = __floats2half2_rn(o[nt][6] * inv1, o[nt][7] * inv1);
    }
  }
}

#undef SM70_HMMA_RC
#undef SM70_HMMA_RR

}  // namespace sglang::sm70_grouped_qsa_hmma

bool sm70_grouped_sparse_page4_hmma_supported(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const std::optional<at::Tensor>& out_,
    const at::Tensor& block_table,
    const at::Tensor& token_masks,
    const at::Tensor& seq_lens,
    const at::Tensor& lse) {
  const char* env = std::getenv("SGLANG_SM70_QSA_HMMA");
  if (env != nullptr && env[0] == '0' && env[1] == '\0') {
    return false;
  }
  const bool kv_fp16 = (k_cache.scalar_type() == at::kHalf && v_cache.scalar_type() == at::kHalf);
  const bool kv_e5m2 = (k_cache.scalar_type() == at::kByte && v_cache.scalar_type() == at::kByte);
  if (!q.is_cuda() || q.scalar_type() != at::kHalf || (!kv_fp16 && !kv_e5m2)) {
    return false;
  }
  if (q.dim() != 3 || (q.size(1) != 6 && q.size(1) != 4) || q.size(2) != 256 ||
      (q.size(0) % 8) != 0) {
    return false;
  }
  if (k_cache.dim() != 4 || v_cache.dim() != 4 || k_cache.size(1) != 4 ||
      k_cache.size(2) != 1 || k_cache.size(3) != 256 ||
      v_cache.size(1) != 4 || v_cache.size(2) != 1 || v_cache.size(3) != 256) {
    return false;
  }
  if (!q.is_contiguous() || !block_table.is_contiguous() ||
      !token_masks.is_contiguous() || !seq_lens.is_contiguous() ||
      !lse.is_contiguous()) {
    return false;
  }
  if (k_cache.stride(3) != 1 || v_cache.stride(3) != 1 ||
      (k_cache.stride(0) % 8) != 0 || (k_cache.stride(1) % 8) != 0 ||
      (v_cache.stride(0) % 8) != 0 || (v_cache.stride(1) % 8) != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(q.data_ptr()) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 16) != 0) {
    return false;
  }
  const int64_t num_groups = q.size(0) / 8;
  if (block_table.dim() != 2 || token_masks.dim() != 2 || seq_lens.dim() != 1 ||
      block_table.size(0) != num_groups || token_masks.size(0) != num_groups ||
      block_table.size(1) != token_masks.size(1) || seq_lens.size(0) != num_groups) {
    return false;
  }
  if (block_table.scalar_type() != at::kInt || seq_lens.scalar_type() != at::kInt ||
      lse.scalar_type() != at::kFloat || lse.numel() < q.size(0) * q.size(1)) {
    return false;
  }
  if (token_masks.element_size() != 4) {
    return false;
  }
  if (out_.has_value()) {
    const auto& o = *out_;
    if (!o.is_cuda() || o.scalar_type() != at::kHalf || !o.is_contiguous() ||
        o.sizes() != q.sizes() ||
        (reinterpret_cast<uintptr_t>(o.data_ptr()) % 16) != 0) {
      return false;
    }
  }
  return true;
}

namespace {
template <int kHeadQ, typename KvT>
at::Tensor launch_grouped_sparse_page4_hmma_typed(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& token_masks,
    const at::Tensor& seq_lens,
    at::Tensor& lse,
    float softmax_scale,
    int num_groups) {
  const int dev = q.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  constexpr size_t kSmemBytes = sizeof(sglang::sm70_grouped_qsa_hmma::Smem<kHeadQ>);
  constexpr int kThreads = ((8 * kHeadQ) / 16) * 64;
  static bool configured[16] = {false};
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &status);
    if (status == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_kernel<kHeadQ, KvT>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmemBytes));
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_kernel<kHeadQ, KvT>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      configured[dev] = true;
    }
  }
  sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_kernel<kHeadQ, KvT><<<
      num_groups,
      kThreads,
      kSmemBytes,
      stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const KvT*>(k_cache.data_ptr()),
      reinterpret_cast<const KvT*>(v_cache.data_ptr()),
      block_table.data_ptr<int>(),
      reinterpret_cast<const uint32_t*>(token_masks.data_ptr()),
      seq_lens.data_ptr<int>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      lse.data_ptr<float>(),
      static_cast<int>(block_table.size(1)),
      k_cache.stride(0),
      k_cache.stride(1),
      v_cache.stride(0),
      v_cache.stride(1),
      softmax_scale,
      num_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace

at::Tensor sm70_grouped_sparse_page4_hmma_fwd(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    std::optional<at::Tensor>& out_,
    const at::Tensor& block_table,
    const at::Tensor& token_masks,
    const at::Tensor& seq_lens,
    at::Tensor& lse,
    float softmax_scale) {
  c10::cuda::CUDAGuard device_guard(q.device());
  at::Tensor out = out_.has_value() ? *out_ : at::empty_like(q);
  const int num_groups = static_cast<int>(seq_lens.size(0));
  if (num_groups <= 0) {
    return out;
  }
  const bool is_e5m2 = (k_cache.scalar_type() == at::kByte);
  if (q.size(1) == 6) {
    if (is_e5m2) {
      return launch_grouped_sparse_page4_hmma_typed<6, uint8_t>(
          q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
          softmax_scale, num_groups);
    }
    return launch_grouped_sparse_page4_hmma_typed<6, __half>(
        q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
        softmax_scale, num_groups);
  }
  if (is_e5m2) {
    return launch_grouped_sparse_page4_hmma_typed<4, uint8_t>(
        q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
        softmax_scale, num_groups);
  }
  return launch_grouped_sparse_page4_hmma_typed<4, __half>(
      q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
      softmax_scale, num_groups);
}



at::Tensor sm70_grouped_sparse_page4_hmma_g12_fwd(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& indices,
    const at::Tensor& blocks,
    const at::Tensor& seq_len,
    at::Tensor& pages12,
    at::Tensor& masks12,
    at::Tensor& lens12,
    at::Tensor& out,
    at::Tensor& lse,
    int page_size,
    int num_pages16,
    float softmax_scale) {
  c10::cuda::CUDAGuard device_guard(q.device());
  const int dev = q.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const int rows = static_cast<int>(q.size(0));
  const int num_g12 = (rows + 11) / 12;
  if (num_g12 <= 0) return out;

  constexpr size_t kPlanSmem =
      sglang::sm70_grouped_qsa_hmma::kG12HTSize * (sizeof(int32_t) + sizeof(uint64_t));
  constexpr size_t kAttnSmem = sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4);
  static bool configured_g12[16] = {false};
  if (dev >= 0 && dev < 16 && !configured_g12[dev]) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &status);
    if (status == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kPlanSmem));
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kAttnSmem));
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kAttnSmem));
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4E5N32)));
      cudaFuncSetAttribute(
          sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      configured_g12[dev] = true;
    }
  }

  static const bool use_par_single = []() {
    const char* e = std::getenv("SGLANG_SM70_QSA_PAR_SINGLE");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  at::Tensor boffs12;
  int32_t* boffs_ptr = nullptr;
  if (use_par_single && k_cache.scalar_type() == at::kByte) {
    boffs12 = at::empty({num_g12, 8}, lens12.options());
    boffs_ptr = boffs12.data_ptr<int32_t>();
  }

  sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel<<<num_g12, 1024, kPlanSmem, stream>>>(
      indices.data_ptr<int32_t>(),
      blocks.data_ptr<int32_t>(),
      seq_len.data_ptr<int32_t>(),
      pages12.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(masks12.data_ptr()),
      lens12.data_ptr<int32_t>(),
      boffs_ptr,
      rows,
      static_cast<int>(indices.size(1)),
      page_size,
      num_pages16,
      static_cast<int>(pages12.size(1)),
      num_g12);

  if (k_cache.scalar_type() == at::kByte) {
    static const int g12_mode = []() {
      const char* e = std::getenv("SGLANG_SM70_QSA_G12_MODE");
      if (e != nullptr) {
        if (e[0] == '0') return 0;  // legacy pair-barrier N32
        if (e[0] == '2') return 2;  // full-D N64
        return 1;                   // full-D dual-SMEM N32
      }
      return 1;
    }();
    if (g12_mode == 1) {
      sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel<<<
          num_g12, 192, sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4E5N32), stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_cache.data_ptr<uint8_t>(),
          v_cache.data_ptr<uint8_t>(),
          pages12.data_ptr<int32_t>(),
          reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
          lens12.data_ptr<int32_t>(),
          boffs_ptr,
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          lse.data_ptr<float>(),
          static_cast<int>(pages12.size(1)),
          k_cache.stride(0),
          k_cache.stride(1),
          v_cache.stride(0),
          v_cache.stride(1),
          softmax_scale,
          num_g12,
          static_cast<int>(q.size(0)) * 4);

    } else {
      sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t><<<
          num_g12, 192, kAttnSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        pages12.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
        lens12.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        lse.data_ptr<float>(),
        static_cast<int>(pages12.size(1)),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        softmax_scale,
        num_g12,
        static_cast<int>(q.size(0)) * 4);
    }
  } else {
    sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half><<<
        num_g12, 192, kAttnSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
        pages12.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
        lens12.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        lse.data_ptr<float>(),
        static_cast<int>(pages12.size(1)),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        softmax_scale,
        num_g12,
        static_cast<int>(q.size(0)) * 4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void sm70_grouped_sparse_page4_hmma_plan_g12(
    const at::Tensor& indices,
    const at::Tensor& blocks,
    const at::Tensor& seq_len,
    at::Tensor& pages12,
    at::Tensor& masks12,
    at::Tensor& lens12,
    int rows,
    int page_size,
    int num_pages16) {
  c10::cuda::CUDAGuard device_guard(indices.device());
  const int dev = indices.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const int num_g12 = (rows + 11) / 12;
  if (num_g12 <= 0) return;
  constexpr size_t kPlanSmem =
      sglang::sm70_grouped_qsa_hmma::kG12HTSize * (sizeof(int32_t) + sizeof(uint64_t));
  static bool configured_plan[16] = {false};
  if (dev >= 0 && dev < 16 && !configured_plan[dev]) {
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kPlanSmem));
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    configured_plan[dev] = true;
  }
  sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel<<<num_g12, 1024, kPlanSmem, stream>>>(
      indices.data_ptr<int32_t>(),
      blocks.data_ptr<int32_t>(),
      seq_len.data_ptr<int32_t>(),
      pages12.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(masks12.data_ptr()),
      lens12.data_ptr<int32_t>(),
      nullptr,
      rows,
      static_cast<int>(indices.size(1)),
      page_size,
      num_pages16,
      static_cast<int>(pages12.size(1)),
      num_g12);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor sm70_grouped_sparse_page4_hmma_attn_g12(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& pages12,
    const at::Tensor& masks12,
    const at::Tensor& lens12,
    at::Tensor& out,
    at::Tensor& lse,
    float softmax_scale) {
  c10::cuda::CUDAGuard device_guard(q.device());
  const int dev = q.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const int num_g12 = static_cast<int>(pages12.size(0));
  if (num_g12 <= 0) return out;
  constexpr size_t kAttnSmem = sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4);
  static bool configured_attn[16] = {false};
  if (dev >= 0 && dev < 16 && !configured_attn[dev]) {
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kAttnSmem));
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kAttnSmem));
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4E5N32)));
    cudaFuncSetAttribute(
        sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    configured_attn[dev] = true;
  }
  if (k_cache.scalar_type() == at::kByte) {
    static const int g12_mode = []() {
      const char* e = std::getenv("SGLANG_SM70_QSA_G12_MODE");
      if (e != nullptr) {
        if (e[0] == '0') return 0;  // legacy pair-barrier N32
        if (e[0] == '2') return 2;  // full-D N64
        return 1;                   // full-D dual-SMEM N32
      }
      return 1;
    }();
    if (g12_mode == 1) {
      sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_e5m2_n32_kernel<<<
          num_g12, 192, sizeof(sglang::sm70_grouped_qsa_hmma::SmemG12H4E5N32), stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_cache.data_ptr<uint8_t>(),
          v_cache.data_ptr<uint8_t>(),
          pages12.data_ptr<int32_t>(),
          reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
          lens12.data_ptr<int32_t>(),
          nullptr,
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          lse.data_ptr<float>(),
          static_cast<int>(pages12.size(1)),
          k_cache.stride(0),
          k_cache.stride(1),
          v_cache.stride(0),
          v_cache.stride(1),
          softmax_scale,
          num_g12,
          static_cast<int>(q.size(0)) * 4);

    } else {
      sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<uint8_t><<<
          num_g12, 192, kAttnSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        pages12.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
        lens12.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        lse.data_ptr<float>(),
        static_cast<int>(pages12.size(1)),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        softmax_scale,
        num_g12,
        static_cast<int>(q.size(0)) * 4);
    }
  } else {
    sglang::sm70_grouped_qsa_hmma::grouped_sparse_page4_hmma_g12_h4_kernel<__half><<<
        num_g12, 192, kAttnSmem, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
        pages12.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(masks12.data_ptr()),
        lens12.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        lse.data_ptr<float>(),
        static_cast<int>(pages12.size(1)),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        softmax_scale,
        num_g12,
        static_cast<int>(q.size(0)) * 4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

#ifdef SM70_GROUPED_QSA_HMMA_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("supported", &sm70_grouped_sparse_page4_hmma_supported,
        "Check if Volta SM70 hmma.884 grouped Page4 QSA supports these shapes");
  m.def("fwd", &sm70_grouped_sparse_page4_hmma_fwd,
        "Volta SM70 hmma.884 grouped Page4 sparse prefill attention (HQ=4 or HQ=6)");
  m.def("fwd_g12", &sm70_grouped_sparse_page4_hmma_g12_fwd,
        "Volta SM70 hmma.884 group-12 Page4 sparse prefill with fused GPU hash planner (HQ=4)");
  m.def("plan_g12", &sm70_grouped_sparse_page4_hmma_plan_g12,
        "Group-12 Page4 fused GPU hash planner");
  m.def("attn_g12", &sm70_grouped_sparse_page4_hmma_attn_g12,
        "Group-12 Page4 HMMA attention on pre-planned pages");
}
#endif
