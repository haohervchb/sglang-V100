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
__device__ __forceinline__ uint4 qsa_load_kv8_as_fp16(const KvT* row_ptr, int lane);

template <>
__device__ __forceinline__ uint4 qsa_load_kv8_as_fp16<__half>(const __half* row_ptr, int lane) {
  return __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
}

template <>
__device__ __forceinline__ uint4 qsa_load_kv8_as_fp16<uint8_t>(const uint8_t* row_ptr, int lane) {
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(row_ptr) + lane);
  return make_uint4(
      __byte_perm(p.x, 0u, 0x1404u),
      __byte_perm(p.x, 0u, 0x3424u),
      __byte_perm(p.y, 0u, 0x1404u),
      __byte_perm(p.y, 0u, 0x3424u));
}

template <int kWarps, int kKvIters, typename KvT>
__device__ __forceinline__ void prefetch_kv(
    uint4 (&regs)[kKvIters],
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
        regs[it] = qsa_load_kv8_as_fp16<KvT>(
            cache + static_cast<int64_t>(pb) * bs + static_cast<int64_t>(tp) * ts,
            lane);
      } else {
        regs[it] = make_uint4(0, 0, 0, 0);
      }
    } else if (row < kBlockN) {
      regs[it] = make_uint4(0, 0, 0, 0);
    }
  }
}

template <int kWarps, int kKvIters>
__device__ __forceinline__ void store_kv_swz(
    uint4* __restrict__ skv_u4,
    const uint4 (&regs)[kKvIters],
    int warp,
    int lane) {
#pragma unroll
  for (int it = 0; it < kKvIters; ++it) {
    const int row = warp + it * kWarps;
    if (row < kBlockN) {
      skv_u4[row * 32 + kv_swz_u4(row, lane)] = regs[it];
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

  uint4 kvr[kKvIters];
  prefetch_kv<kWarps, kKvIters>(kvr, k_cache, pids, masks, 0, min(kBlockN, total_kv), kbs, kts, warp, lane);
  store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
            o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
            o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
            o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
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
      store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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
        store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
        __syncthreads();
      }
    } else if (hn) {
      prefetch_kv<kWarps, kKvIters>(
          kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt),
          kbs, kts, warp, lane);
      __syncthreads();
      store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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

__global__ void __launch_bounds__(256, 1)
plan_g12_page4_kernel(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ blocks,
    const int32_t* __restrict__ seq_len_ptr,
    int32_t* __restrict__ out_pages,
    uint64_t* __restrict__ out_masks,
    int32_t* __restrict__ out_lens,
    int rows,
    int width,
    int page_size,
    int num_pages16,
    int max_pages,
    int num_g12) {
  const int g = blockIdx.x;
  if (g >= num_g12) return;
  const int tid = threadIdx.x;

  extern __shared__ char raw[];
  int32_t* ht_key = reinterpret_cast<int32_t*>(raw);
  uint64_t* ht_val = reinterpret_cast<uint64_t*>(raw + kG12HTSize * sizeof(int32_t));
  __shared__ int s_out_cnt;

  for (int i = tid; i < kG12HTSize; i += 256) {
    ht_key[i] = -1;
    ht_val[i] = 0ULL;
  }
  if (tid == 0) s_out_cnt = 0;
  __syncthreads();

  const int total_seq_len = seq_len_ptr[0];
  const int row0 = g * 12;
  const int sub_pages = page_size >> 2;
  const bool p16_pow2 = (page_size == 16);

  auto insert_p4 = [&](int phys_p4, uint64_t bits) __attribute__((always_inline)) {
    uint32_t b16 = __umulhi(
        static_cast<uint32_t>(phys_p4 >> 2) * 2654435761u,
        static_cast<uint32_t>(kG12HTSize >> 2));
    uint32_t slot = (b16 << 2) | (static_cast<uint32_t>(phys_p4) & 3u);
    for (int probe = 0; probe < kG12HTSize; ++probe) {
      int prev = atomicCAS(&ht_key[slot], -1, phys_p4);
      if (prev == -1 || prev == phys_p4) {
        atomicOr(
            reinterpret_cast<unsigned long long*>(&ht_val[slot]),
            static_cast<unsigned long long>(bits));
        break;
      }
      slot = (slot + 1 == kG12HTSize) ? 0 : (slot + 1);
    }
  };

  if ((width & 3) == 0) {
    const int width4 = width >> 2;
    const int total_q4 = 12 * width4;
    const bool w2048 = (width == 2048);
    for (int it = tid; it < total_q4; it += 256) {
      const int lr = w2048 ? (it >> 9) : (it / width4);
      const int col4 = (w2048 ? (it & 511) : (it % width4)) << 2;
      const int r = row0 + lr;
      if (r >= rows) continue;
      const int visible = total_seq_len - rows + r + 1;
      if (visible <= 0 || col4 >= visible) continue;
      const int4 t4 = __ldg(reinterpret_cast<const int4*>(
          indices + static_cast<int64_t>(r) * width + col4));
      if (t4.x >= 0 && ((t4.x & 3) == 0) && t4.y == t4.x + 1 &&
          t4.z == t4.x + 2 && t4.w == t4.x + 3 && t4.w < visible &&
          (col4 + 3) < visible) {
        const int log_p16 = p16_pow2 ? (t4.x >> 4) : (t4.x / page_size);
        if (log_p16 < num_pages16) {
          const int phys_p16 = __ldg(blocks + log_p16);
          if (phys_p16 >= 0) {
            const int in_p16 = p16_pow2 ? (t4.x & 15) : (t4.x - log_p16 * page_size);
            const int phys_p4 = phys_p16 * sub_pages + (in_p16 >> 2);
            insert_p4(phys_p4, 0xFULL << (lr * 4));
          }
        }
      } else {
        const int vals[4] = {t4.x, t4.y, t4.z, t4.w};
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
          insert_p4(phys_p4, 1ULL << (lr * 4 + (in_p16 & 3)));
        }
      }
    }
  } else {
    const int total_items = 12 * width;
    for (int it = tid; it < total_items; it += 256) {
      const int lr = it / width;
      const int col = it % width;
      const int r = row0 + lr;
      if (r >= rows) continue;
      const int visible = total_seq_len - rows + r + 1;
      if (visible <= 0 || col >= visible) continue;
      const int tok = __ldg(indices + static_cast<int64_t>(r) * width + col);
      if (tok < 0 || tok >= visible) continue;
      const int log_p16 = p16_pow2 ? (tok >> 4) : (tok / page_size);
      if (log_p16 < 0 || log_p16 >= num_pages16) continue;
      const int phys_p16 = __ldg(blocks + log_p16);
      if (phys_p16 < 0) continue;
      const int in_p16 = p16_pow2 ? (tok & 15) : (tok - log_p16 * page_size);
      const int phys_p4 = phys_p16 * sub_pages + (in_p16 >> 2);
      insert_p4(phys_p4, 1ULL << (lr * 4 + (in_p16 & 3)));
    }
  }
  __syncthreads();

  int32_t* po = out_pages + static_cast<int64_t>(g) * max_pages;
  uint64_t* mo = out_masks + static_cast<int64_t>(g) * max_pages;
  for (int i = tid; i < kG12HTSize; i += 256) {
    int k = ht_key[i];
    if (k >= 0) {
      int pos = atomicAdd(&s_out_cnt, 1);
      if (pos < max_pages) {
        po[pos] = k;
        mo[pos] = ht_val[i];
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
    uint4 (&regs)[kKvIters],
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
        regs[it] = qsa_load_kv8_as_fp16<KvT>(
            cache + static_cast<int64_t>(pb) * bs + static_cast<int64_t>(tp) * ts,
            lane);
      } else {
        regs[it] = make_uint4(0, 0, 0, 0);
      }
    } else if (row < kBlockN) {
      regs[it] = make_uint4(0, 0, 0, 0);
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
    int num_groups) {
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
  auto& sm = *reinterpret_cast<SmemG12H4*>(raw);
  const int* pids = block_table + static_cast<int64_t>(g) * max_num_blocks;
  const uint64_t* masks = token_masks + static_cast<int64_t>(g) * max_num_blocks;
  const __half* qg = q + static_cast<int64_t>(g) * kRows * kHeadDim;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    reinterpret_cast<uint4*>(sm.q + (warp * 8 + it) * kQStride)[lane] =
        __ldg(reinterpret_cast<const uint4*>(qg + (warp * 8 + it) * kHeadDim) + lane);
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

  uint4 kvr[kKvIters];
  prefetch_kv64<kWarps, kKvIters>(kvr, k_cache, pids, masks, 0, min(kBlockN, total_kv), kbs, kts, warp, lane);
  store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
            o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
            o[mb][nt][2] *= ed1; o[mb][nt][3] *= ed1;
            o[mb][nt][6] *= ed1; o[mb][nt][7] *= ed1;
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
          const float w00 = (s00 > kNegInf * 0.5f) ? exp2f(s00 - nm0) : 0.f;
          const float w01 = (s01 > kNegInf * 0.5f) ? exp2f(s01 - nm0) : 0.f;
          const float w04 = (s04 > kNegInf * 0.5f) ? exp2f(s04 - nm0) : 0.f;
          const float w05 = (s05 > kNegInf * 0.5f) ? exp2f(s05 - nm0) : 0.f;
          const float w10 = (s10 > kNegInf * 0.5f) ? exp2f(s10 - nm1) : 0.f;
          const float w11 = (s11 > kNegInf * 0.5f) ? exp2f(s11 - nm1) : 0.f;
          const float w14 = (s14 > kNegInf * 0.5f) ? exp2f(s14 - nm1) : 0.f;
          const float w15 = (s15 > kNegInf * 0.5f) ? exp2f(s15 - nm1) : 0.f;
          const float ts0 = rsum8((w00 + w01) + (w04 + w05));
          const float ts1 = rsum8((w10 + w11) + (w14 + w15));

          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0) = __halves2half2(__float2half_rn(w00), __float2half_rn(w01));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr0) * kPStride + c0 + 4) = __halves2half2(__float2half_rn(w04), __float2half_rn(w05));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0) = __halves2half2(__float2half_rn(w10), __float2half_rn(w11));
          *reinterpret_cast<__half2*>(my_p + (mb * 8 + lr1) * kPStride + c0 + 4) = __halves2half2(__float2half_rn(w14), __float2half_rn(w15));

          float ed0 = 1.f, ed1 = 1.f;
          if (ts0 > 0.f) {
            ed0 = exp2f(rmax[mb * 2] - nm0);
            rsum[mb * 2] = rsum[mb * 2] * ed0 + ts0;
            rmax[mb * 2] = nm0;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              o[mb][nt][0] *= ed0; o[mb][nt][1] *= ed0;
              o[mb][nt][4] *= ed0; o[mb][nt][5] *= ed0;
            }
          }
          if (ts1 > 0.f) {
            ed1 = exp2f(rmax[mb * 2 + 1] - nm1);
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
      store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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
        store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
        __syncthreads();
      }
    } else if (hn) {
      prefetch_kv64<kWarps, kKvIters>(kvr, k_cache, pids, masks, nxt, min(kBlockN, total_kv - nxt), kbs, kts, warp, lane);
      __syncthreads();
      store_kv_swz<kWarps, kKvIters>(sm.kv, kvr, warp, lane);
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
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr0] = rsum[0] > 0.f ? rmax[0] * kLn2 + logf(rsum[0]) : kNegInf;
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + lr1] = rsum[1] > 0.f ? rmax[1] * kLn2 + logf(rsum[1]) : kNegInf;
      lse[static_cast<int64_t>(g) * kRows + m_tile * 16 + 8 + lr0] = rsum[2] > 0.f ? rmax[2] * kLn2 + logf(rsum[2]) : kNegInf;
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
    __half* r0 = out + (static_cast<int64_t>(g) * kRows + m_tile * 16 + mb * 8 + lr0) * kHeadDim + d_half * 128;
    __half* r1 = out + (static_cast<int64_t>(g) * kRows + m_tile * 16 + mb * 8 + lr1) * kHeadDim + d_half * 128;
    const float i0 = inv[mb * 2];
    const float i1 = inv[mb * 2 + 1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 32 + base_col;
      *reinterpret_cast<__half2*>(r0 + c0) = __halves2half2(__float2half_rn(o[mb][nt][0] * i0), __float2half_rn(o[mb][nt][1] * i0));
      *reinterpret_cast<__half2*>(r0 + c0 + 4) = __halves2half2(__float2half_rn(o[mb][nt][4] * i0), __float2half_rn(o[mb][nt][5] * i0));
      *reinterpret_cast<__half2*>(r1 + c0) = __halves2half2(__float2half_rn(o[mb][nt][2] * i1), __float2half_rn(o[mb][nt][3] * i1));
      *reinterpret_cast<__half2*>(r1 + c0 + 4) = __halves2half2(__float2half_rn(o[mb][nt][6] * i1), __float2half_rn(o[mb][nt][7] * i1));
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
  const int num_g12 = rows / 12;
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
      configured_g12[dev] = true;
    }
  }

  sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel<<<num_g12, 256, kPlanSmem, stream>>>(
      indices.data_ptr<int32_t>(),
      blocks.data_ptr<int32_t>(),
      seq_len.data_ptr<int32_t>(),
      pages12.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(masks12.data_ptr()),
      lens12.data_ptr<int32_t>(),
      rows,
      static_cast<int>(indices.size(1)),
      page_size,
      num_pages16,
      static_cast<int>(pages12.size(1)),
      num_g12);

  if (k_cache.scalar_type() == at::kByte) {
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
        num_g12);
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
        num_g12);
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
  const int num_g12 = rows / 12;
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
  sglang::sm70_grouped_qsa_hmma::plan_g12_page4_kernel<<<num_g12, 256, kPlanSmem, stream>>>(
      indices.data_ptr<int32_t>(),
      blocks.data_ptr<int32_t>(),
      seq_len.data_ptr<int32_t>(),
      pages12.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(masks12.data_ptr()),
      lens12.data_ptr<int32_t>(),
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
    configured_attn[dev] = true;
  }
  if (k_cache.scalar_type() == at::kByte) {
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
        num_g12);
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
        num_g12);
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
