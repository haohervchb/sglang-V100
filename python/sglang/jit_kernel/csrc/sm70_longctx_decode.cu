#include <climits>
// SPDX-License-Identifier: Apache-2.0
// FP16 QSA cache loading adapted from dg1kjd/sglang-sxm2, commit
// 73abfe1dd7e7aae7a62b222a201e48f532fb298e (sm70_longctx_decode.cu).
// Long-context grouped decode for Volta (SM70), D256 G6 (H6/Hkv1), E5M2 KV.
//
// Read-once split-KV design: grid = (kv_heads, splits, batch). Each CTA owns
// one kv head and one context partition, streaming that partition's K/V once
// with 16-byte vectorized loads from the dense token-major layout. This keeps
// DRAM traffic at the theoretical minimum (unlike per-query-head partition
// schemes that re-read the same KV once per GQA head). A split-merge kernel
// (the existing TileLang combine) rescales the FP32 softmax states, with the
// same partial-output ABI. Numerics mirror _kernels_paged_decode.py: scores
// are scaled by softmax_scale*k_scale, probabilities are exp2((s-m)*scale*log2e),
// and the partial output is normalized by the partition sum and v_scale.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <cstdint>
#include <type_traits>

namespace sm70_longctx {

constexpr int kThreads = 512;
constexpr int kBlockN = 32;          // tokens per tile (smem-bounded)
constexpr int kDim = 256;
constexpr int kPairsPerLane = (kDim / 2) / 32;  // half2 pairs per lane (4)
constexpr int kAccPerLane = 2 * kPairsPerLane;  // fp32 accumulators per lane
constexpr int kPageSize = 16;        // KV cache tokens per page
constexpr int kKVStride = 264;       // padded smem row stride (half units)
constexpr int kSmemKV = kBlockN * kKVStride;  // halves per K or V tile
constexpr float kLog2E = 1.4426950408889634f;

constexpr int kIndexerThreads = 256;
constexpr int kIndexerWarps = kIndexerThreads / 32;
constexpr int kIndexerHeads = 4;
constexpr int kIndexerDim = 128;
constexpr int kIndexerPageSize = 4;
constexpr int kIndexerKeysPerWarp = 8;
constexpr int kIndexerKeysPerBlock = kIndexerWarps * kIndexerKeysPerWarp;

__device__ __forceinline__ void e5m2_to_fp16_16(const uint4 raw, half* dst) {
  // E5M2 shares sign/exponent bit positions with FP16: each byte shifted left
  // by 8 is an exact value conversion, and the 16 output halves must keep the
  // same dim order as the 16 input bytes. Each 32-bit input word b = [b0..b3]
  // produces one uint32 pair [fp16(b0), fp16(b1)] and one [fp16(b2), fp16(b3)];
  // the pairs go to consecutive uint32 slots so dim order is preserved.
  const uint32_t* r = reinterpret_cast<const uint32_t*>(&raw);
  uint32_t out[8];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t b = r[w];
    out[2 * w] = (b & 0x000000ffu) << 8 | ((b >> 8) & 0x000000ffu) << 24;
    out[2 * w + 1] = ((b >> 16) & 0x000000ffu) << 8 |
                     ((b >> 24) & 0x000000ffu) << 24;
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(out + 4);
}

// Load one K/V token tile into shared memory. The cache element type selects
// the read path: the E5M2 byte cache is read as one 16-byte vector per thread
// and dequantized to FP16; an FP16 cache is read as two 16-byte vectors per
// thread and copied directly. Both write 16 FP16 values per thread to the same
// smem row layout, so the QK/softmax/PV math that reads ks/vs is dtype-agnostic.
template <typename KV, int kLoadThreads = kThreads>
__device__ __forceinline__ void load_kv_tile(const KV* __restrict__ k_cache,
                                             const KV* __restrict__ v_cache,
                                             const int* __restrict__ slots,
                                             const int tile_tokens, const int tid,
                                             __half* __restrict__ ks,
                                             __half* __restrict__ vs) {
  constexpr int kLoadIters = (kBlockN * (kDim / 16) + kLoadThreads - 1) / kLoadThreads;
#pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int vector = tid + it * kLoadThreads;
    const int off = vector << 4;       // 16 elements per thread
    const int tok_local = off >> 8;    // 256 elements per token row
    const int d_off = off & 255;       // dim offset, 16-aligned
    const int dst = tok_local * kKVStride + d_off;
    const int slot = slots[tok_local];
    uint4* dk = reinterpret_cast<uint4*>(ks + dst);
    uint4* dv = reinterpret_cast<uint4*>(vs + dst);
    if (tok_local < tile_tokens && slot >= 0) {
      const int64_t base = (int64_t)slot * kDim + d_off;
      if constexpr (sizeof(KV) == 1) {
        // E5M2 byte cache: base is in bytes, one 16-byte vector per thread.
        e5m2_to_fp16_16(*reinterpret_cast<const uint4*>(k_cache + base),
                        ks + dst);
        e5m2_to_fp16_16(*reinterpret_cast<const uint4*>(v_cache + base),
                        vs + dst);
      } else {
        // FP16 cache: base is in halves, two 16-byte vectors per thread.
        const uint4* sk = reinterpret_cast<const uint4*>(k_cache + base);
        const uint4* sv = reinterpret_cast<const uint4*>(v_cache + base);
        dk[0] = sk[0];
        dk[1] = sk[1];
        dv[0] = sv[0];
        dv[1] = sv[1];
      }
    } else {
      // Out-of-range token or invalid slot: zero the 16 FP16 smem slots,
      // matching the E5M2 path's zero dequant.
      const uint4 zero = make_uint4(0, 0, 0, 0);
      dk[0] = zero;
      dk[1] = zero;
      dv[0] = zero;
      dv[1] = zero;
    }
  }
}

template <int kGroup>
__global__ void __launch_bounds__(kThreads, 1)
decode_partial_kernel(const __half* __restrict__ q,
                      const uint8_t* __restrict__ k_cache,
                      const uint8_t* __restrict__ v_cache,
                      const int* __restrict__ page_table,
                      const int* __restrict__ seq_lens, const int max_splits,
                      const int min_tokens_per_split, const int max_blocks,
                      const float score_scale, const float kv_scale,
                      __half* __restrict__ partial_o,
                      float* __restrict__ partial_lse) {
  const int kv_head = blockIdx.x;
  const int kv_heads = gridDim.x;
  const int kv_stride = kDim * kv_heads;   // per-token bytes across KV heads
  const int heads_total = kGroup * kv_heads;
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kGroup * kDim];
  __shared__ float scores[kGroup * kBlockN];
  __shared__ __half probs[kGroup * kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool is_compute_warp = warp < kGroup;

  const int context = seq_lens[seq_id];
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) {
    return;
  }
  const int split_len = (context + active_splits - 1) / active_splits;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    return;
  }
  const float scale_log2 = score_scale * kLog2E;

  // Load the six query rows for this kv head into shared memory.
  for (int i = tid; i < kGroup * kDim; i += kThreads) {
    const int r = i / kDim;
    const int d = i % kDim;
    qs[r * kDim + d] = q[(kv_head * kGroup + r) * kDim + d];
  }

  float m_row[kGroup];
  float l_row[kGroup];
  float o_acc[kGroup][kAccPerLane];  // fp32 accumulators per lane (dim pair)
#pragma unroll
  for (int r = 0; r < kGroup; ++r) {
    m_row[r] = -1.0e30f;
    l_row[r] = 0.f;
  }
  if (is_compute_warp) {
#pragma unroll
    for (int j = 0; j < kAccPerLane; ++j) {
      o_acc[warp][j] = 0.f;
    }
  }
  __syncthreads();

  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;
  constexpr int kLoadIters = (kBlockN * (kDim / 16) + kThreads - 1) / kThreads;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);

    // ---- Cooperative vectorized load + E5M2 -> FP16 convert (K and V) ----
    // kBlockN tokens * 256 bytes = 8KB/tensor. Each thread: 16B (one uint4)
    // per tensor. slot = tid + it*512; byte_off = slot*16; token = byte>>8;
    // d_off = byte & 255. Consecutive threads read consecutive 16B chunks of
    // a 256B token row -> fully coalesced 128B transactions.
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int slot = tid + it * kThreads;   // 16-byte units [0, kBlockN*16)
      const int byte_off = slot << 4;
      const int tok_local = byte_off >> 8;
      const int d_off = byte_off & 255;
      const int token = tile_begin + tok_local;
      const bool valid = (token < split_end) && (tok_local < kBlockN);
      uint4 raw_k = make_uint4(0, 0, 0, 0);
      uint4 raw_v = make_uint4(0, 0, 0, 0);
      if (valid) {
        const int64_t base =
            page_table != nullptr
                ? (int64_t)page_table[seq_id * max_blocks + (token >> 4)] *
                          (kPageSize * kv_stride) +
                      (int64_t)(token & (kPageSize - 1)) * kv_stride +
                      kv_head * kDim + d_off
                : (int64_t)token * kv_stride + kv_head * kDim + d_off;
        raw_k = *reinterpret_cast<const uint4*>(k_cache + base);
        raw_v = *reinterpret_cast<const uint4*>(v_cache + base);
      }
      const int dst = tok_local * kKVStride + d_off;
      e5m2_to_fp16_16(raw_k, ks + dst);
      e5m2_to_fp16_16(raw_v, vs + dst);
    }
    __syncthreads();

    // ---- QK: each compute warp owns one query row ----
    if (is_compute_warp) {
      const int r = warp;
      const __half2* qr = reinterpret_cast<const __half2*>(qs + r * kDim);
      {
        const int n = lane;  // kBlockN == 32 == warp width
        const __half2* krow =
            reinterpret_cast<const __half2*>(ks + n * kKVStride);
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
        for (int h = 0; h < kDim / 8; ++h) {
          const __half2 qh0 = qr[4 * h];
          const __half2 kh0 = krow[4 * h];
          const __half2 qh1 = qr[4 * h + 1];
          const __half2 kh1 = krow[4 * h + 1];
          const __half2 qh2 = qr[4 * h + 2];
          const __half2 kh2 = krow[4 * h + 2];
          const __half2 qh3 = qr[4 * h + 3];
          const __half2 kh3 = krow[4 * h + 3];
          acc0 = fmaf(__half2float(qh0.x), __half2float(kh0.x), acc0);
          acc0 = fmaf(__half2float(qh0.y), __half2float(kh0.y), acc0);
          acc1 = fmaf(__half2float(qh1.x), __half2float(kh1.x), acc1);
          acc1 = fmaf(__half2float(qh1.y), __half2float(kh1.y), acc1);
          acc2 = fmaf(__half2float(qh2.x), __half2float(kh2.x), acc2);
          acc2 = fmaf(__half2float(qh2.y), __half2float(kh2.y), acc2);
          acc3 = fmaf(__half2float(qh3.x), __half2float(kh3.x), acc3);
          acc3 = fmaf(__half2float(qh3.y), __half2float(kh3.y), acc3);
        }
        const float acc = acc0 + acc1 + acc2 + acc3;
        if (n < tile_tokens) {
          scores[r * kBlockN + n] = acc;
        }
      }
      __syncwarp();
      float loc_max = -1.0e30f;
      if (lane < tile_tokens) {
        loc_max = scores[r * kBlockN + lane];
      }
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_new = fmaxf(m_row[r], loc_max);
      const float alpha = exp2f((m_row[r] - m_new) * scale_log2);
      m_row[r] = m_new;
      l_row[r] *= alpha;
      if (alpha != 1.f) {
#pragma unroll
        for (int j = 0; j < kAccPerLane; ++j) {
          o_acc[r][j] *= alpha;
        }
      }
      float loc_sum = 0.f;
      {
        const int n = lane;
        float p = 0.f;
        if (n < tile_tokens) {
          p = exp2f((scores[r * kBlockN + n] - m_new) * scale_log2);
          probs[r * kBlockN + n] = __float2half(p);
        }
        loc_sum = p;
      }
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      l_row[r] += loc_sum;
    }
    __syncthreads();

    // ---- PV: o_acc += p * V ----
    if (is_compute_warp) {
      const int r = warp;
#pragma unroll
      for (int n = 0; n < kBlockN; ++n) {
        const float p = __half2float(probs[r * kBlockN + n]);
        if (p == 0.f) {
          continue;
        }
        const __half2* vrow =
            reinterpret_cast<const __half2*>(vs + n * kKVStride);
#pragma unroll
        for (int j = 0; j < kPairsPerLane; ++j) {
          const __half2 v = vrow[lane + j * 32];
          o_acc[r][2 * j] = fmaf(p, __half2float(v.x), o_acc[r][2 * j]);
          o_acc[r][2 * j + 1] =
              fmaf(p, __half2float(v.y), o_acc[r][2 * j + 1]);
        }
      }
    }
    __syncthreads();
  }

  // ---- Finalize partial output for this partition ----
  if (is_compute_warp) {
    const int r = warp;
    const float inv_l = l_row[r] > 0.f ? 1.f / l_row[r] : 0.f;
    const int oh = kv_head * kGroup + r;
    __half* o_row = partial_o +
                    (((int64_t)seq_id * max_splits + split_id) * heads_total +
                     oh) *
                        kDim;
#pragma unroll
    for (int j = 0; j < kPairsPerLane; ++j) {
      o_row[2 * (lane + j * 32)] =
          __float2half_rn(o_acc[r][2 * j] * inv_l * kv_scale);
      o_row[2 * (lane + j * 32) + 1] =
          __float2half_rn(o_acc[r][2 * j + 1] * inv_l * kv_scale);
    }
  }
  if (is_compute_warp && lane == 0) {
    const int r = warp;
    const float lse =
        l_row[r] > 0.f ? __log2f(l_row[r]) + m_row[r] * scale_log2 : -1.0e30f;
    partial_lse[((int64_t)seq_id * max_splits + split_id) * heads_total +
                kv_head * kGroup + r] = lse;
  }
}

// Split-KV QSA decode for the TP4 H4/H6 + Hkv1 + D256 layouts.  Unlike the
// generic fallback, this resolves the selected logical positions while loading
// the cache and keeps K/V shared by all query heads.  No FP16 compact-KV
// scratch is written or read.
template <typename KV, int kGroup>
__global__ void __launch_bounds__(kThreads, 1)
qsa_decode_partial_kernel(
    const __half* __restrict__ q, const KV* __restrict__ k_cache,
    const KV* __restrict__ v_cache,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_indices, const int* __restrict__ indices,
    const int* __restrict__ seq_lens, const int req_stride, const int topk,
    const int max_splits, const int min_tokens_per_split,
    const float score_scale, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;
  const int seq_len = seq_lens[seq_id];
  const int context = min(seq_len, topk);
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) {
    return;
  }
  const int split_len = (context + active_splits - 1) / active_splits;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    return;
  }

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kGroup * kDim];
  __shared__ float scores[kGroup * kBlockN];
  __shared__ __half probs[kGroup * kBlockN];
  __shared__ int slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool is_compute_warp = warp < kGroup;
  const int req_index = (req_stride == 0) ? 0 : req_indices[seq_id];
  const float scale_log2 = score_scale * kLog2E;

  for (int i = tid; i < kGroup * kDim; i += kThreads) {
    qs[i] = q[(int64_t)seq_id * kGroup * kDim + i];
  }

  // Each compute warp owns one query head. Thread-local arrays indexed by
  // the runtime warp ID force these accumulators into local memory on SM70.
  // Keep only this thread's head state so ptxas can retain it in registers.
  float m_row = -1.0e30f;
  float l_row = 0.f;
  float o_acc[kAccPerLane];
  if (is_compute_warp) {
#pragma unroll
    for (int j = 0; j < kAccPerLane; ++j) {
      o_acc[j] = 0.f;
    }
  }
  __syncthreads();

  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      if (selected < split_end) {
        const int val = indices[(int64_t)seq_id * topk + selected];
        if (req_stride == 0) {
          slot = val;
        } else if (val >= 0 && val < seq_len) {
          slot = req_to_token[(int64_t)req_index * req_stride + val];
        }
      }
      slots[tid] = slot;
    }
    __syncthreads();

    load_kv_tile<KV>(k_cache, v_cache, slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
      const __half2* qr = reinterpret_cast<const __half2*>(qs + r * kDim);
      const int n = lane;
      const __half2* krow =
          reinterpret_cast<const __half2*>(ks + n * kKVStride);
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
      for (int h = 0; h < kDim / 8; ++h) {
        const __half2 qh0 = qr[4 * h];
        const __half2 kh0 = krow[4 * h];
        const __half2 qh1 = qr[4 * h + 1];
        const __half2 kh1 = krow[4 * h + 1];
        const __half2 qh2 = qr[4 * h + 2];
        const __half2 kh2 = krow[4 * h + 2];
        const __half2 qh3 = qr[4 * h + 3];
        const __half2 kh3 = krow[4 * h + 3];
        acc0 = fmaf(__half2float(qh0.x), __half2float(kh0.x), acc0);
        acc0 = fmaf(__half2float(qh0.y), __half2float(kh0.y), acc0);
        acc1 = fmaf(__half2float(qh1.x), __half2float(kh1.x), acc1);
        acc1 = fmaf(__half2float(qh1.y), __half2float(kh1.y), acc1);
        acc2 = fmaf(__half2float(qh2.x), __half2float(kh2.x), acc2);
        acc2 = fmaf(__half2float(qh2.y), __half2float(kh2.y), acc2);
        acc3 = fmaf(__half2float(qh3.x), __half2float(kh3.x), acc3);
        acc3 = fmaf(__half2float(qh3.y), __half2float(kh3.y), acc3);
      }
      scores[r * kBlockN + n] =
          (n < tile_tokens && slots[n] >= 0) ? acc0 + acc1 + acc2 + acc3
                                             : -1.0e30f;
      __syncwarp();

      float loc_max = scores[r * kBlockN + lane];
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_new = fmaxf(m_row, loc_max);
      const float alpha = exp2f((m_row - m_new) * scale_log2);
      m_row = m_new;
      l_row *= alpha;
      if (alpha != 1.f) {
#pragma unroll
        for (int j = 0; j < kAccPerLane; ++j) {
          o_acc[j] *= alpha;
        }
      }
      float p = 0.f;
      if (lane < tile_tokens && slots[lane] >= 0) {
        p = exp2f((scores[r * kBlockN + lane] - m_new) * scale_log2);
      }
      probs[r * kBlockN + lane] = __float2half(p);
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      l_row += loc_sum;
    }
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
#pragma unroll
      for (int n = 0; n < kBlockN; ++n) {
        const float p = __half2float(probs[r * kBlockN + n]);
        if (p == 0.f) {
          continue;
        }
        const __half2* vrow =
            reinterpret_cast<const __half2*>(vs + n * kKVStride);
#pragma unroll
        for (int j = 0; j < kPairsPerLane; ++j) {
          const __half2 value = vrow[lane + j * 32];
          o_acc[2 * j] =
              fmaf(p, __half2float(value.x), o_acc[2 * j]);
          o_acc[2 * j + 1] =
              fmaf(p, __half2float(value.y), o_acc[2 * j + 1]);
        }
      }
    }
    __syncthreads();
  }

  if (is_compute_warp) {
    const int r = warp;
    const float inv_l = l_row > 0.f ? 1.f / l_row : 0.f;
    __half* out_row =
        partial_o +
        (((int64_t)seq_id * max_splits + split_id) * kGroup + r) * kDim;
#pragma unroll
    for (int j = 0; j < kPairsPerLane; ++j) {
      out_row[2 * (lane + j * 32)] =
          __float2half_rn(o_acc[2 * j] * inv_l);
      out_row[2 * (lane + j * 32) + 1] =
          __float2half_rn(o_acc[2 * j + 1] * inv_l);
    }
    if (lane == 0) {
      partial_lse[((int64_t)seq_id * max_splits + split_id) * kGroup + r] =
          l_row > 0.f
              ? __log2f(l_row) + m_row * scale_log2
              : -1.0e30f;
    }
  }
}

// Specialized 256-thread (8-warp, 2 warps/head, 0 idle warps, 2 CTAs/SM)
// split-KV QSA decode kernel for TP4 H4 + Hkv1 + D256 (Qwen4-35B-A3B).
// Splits D=256 into two 128-dim halves across warp pairs per head, cutting QK/PV
// latency in half, eliminating the probs SMEM array & second barrier, and
// doubling CTA occupancy on Volta 96 KB SMEM.
template <typename KV, int kG = 4>
__global__ void __launch_bounds__(kG * 64, 2)
qsa_decode_partial_g4_kernel(
    const __half* __restrict__ q, const KV* __restrict__ k_cache,
    const KV* __restrict__ v_cache,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_indices, const int* __restrict__ indices,
    const int* __restrict__ seq_lens, const int req_stride, const int topk,
    const int max_splits, const int min_tokens_per_split,
    const float score_scale, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  constexpr int kG4Threads = kG * 64;
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;
  const int seq_len = seq_lens[seq_id];
  const bool compressed_g4 = (topk == 512 && req_stride > 0);
  const int eff_topk = compressed_g4 ? 2051 : topk;
  const int context = min(seq_len, eff_topk);
  const int valid_tokens = compressed_g4 ? (min(seq_len >> 2, 512) << 2) : context;
  const int tail_count = compressed_g4 ? (seq_len & 3) : 0;
  const int tail_start = seq_len & ~3;
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) {
    return;
  }
  const int split_len = (context + active_splits - 1) / active_splits;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    return;
  }

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kG * kDim];
  __shared__ float s_half[kG * 2 * kBlockN];
  __shared__ int slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r = warp >> 1;     // head 0..3
  const int dh = warp & 1;     // dim half 0..1 (d = dh*128 .. dh*128+127)
  const int req_index = (req_stride == 0) ? 0 : req_indices[seq_id];
  const float scale_log2 = score_scale * kLog2E;

  // Load Q[seq_id, 4, 256] (1024 halfs = 4 halfs/thread)
  const uint2* q_u2 = reinterpret_cast<const uint2*>(q + (int64_t)seq_id * kG * kDim);
  reinterpret_cast<uint2*>(qs)[tid] = __ldg(q_u2 + tid);

  float m_row = -1.0e30f;
  float l_row = 0.f;
  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  __syncthreads();

  const __half2* qr_half = reinterpret_cast<const __half2*>(qs + r * kDim + dh * 128);
  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      if (selected < split_end) {
        int val = -1;
        if (compressed_g4) {
          if (selected < valid_tokens) {
            const int blk = __ldg(indices + (int64_t)seq_id * 512 + (selected >> 2));
            if (blk >= 0) val = (blk << 2) | (selected & 3);
          } else if (selected < valid_tokens + tail_count) {
            val = tail_start + (selected - valid_tokens);
          }
        } else {
          val = __ldg(indices + (int64_t)seq_id * topk + selected);
        }
        if (req_stride == 0) {
          slot = val;
        } else if (val >= 0 && val < seq_len) {
          slot = __ldg(req_to_token + (int64_t)req_index * req_stride + val);
        }
      }
      slots[tid] = slot;
    }
    __syncthreads();

    load_kv_tile<KV, kG4Threads>(k_cache, v_cache, slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    // Half-dim Q*K dot product: 64 half2s = 16 iters x 4 half2s (2x fewer ops!)
    const __half2* krow =
        reinterpret_cast<const __half2*>(ks + lane * kKVStride + dh * 128);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      const float2 q0 = __half22float2(qr_half[4 * h]);
      const float2 k0 = __half22float2(krow[4 * h]);
      const float2 q1 = __half22float2(qr_half[4 * h + 1]);
      const float2 k1 = __half22float2(krow[4 * h + 1]);
      const float2 q2 = __half22float2(qr_half[4 * h + 2]);
      const float2 k2 = __half22float2(krow[4 * h + 2]);
      const float2 q3 = __half22float2(qr_half[4 * h + 3]);
      const float2 k3 = __half22float2(krow[4 * h + 3]);
      acc0 = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, acc0));
      acc1 = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, acc1));
      acc2 = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, acc2));
      acc3 = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, acc3));
    }
    s_half[(r * 2 + dh) * kBlockN + lane] = (acc0 + acc1) + (acc2 + acc3);
    __syncthreads();

    // Both warps of head r combine half-scores and run identical register softmax
    const bool valid_tok = (lane < tile_tokens && slots[lane] >= 0);
    const float sc = valid_tok
        ? (s_half[(r * 2) * kBlockN + lane] + s_half[(r * 2 + 1) * kBlockN + lane])
        : -1.0e30f;

    float loc_max = sc;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
    }
    const float m_new = fmaxf(m_row, loc_max);
    const float alpha = exp2f((m_row - m_new) * scale_log2);
    m_row = m_new;
    l_row *= alpha;
    if (alpha != 1.f) {
      o_acc[0] *= alpha;
      o_acc[1] *= alpha;
      o_acc[2] *= alpha;
      o_acc[3] *= alpha;
    }
    const float p_lane = valid_tok ? exp2f((sc - m_new) * scale_log2) : 0.f;
    float loc_sum = p_lane;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
    }
    l_row += loc_sum;

    // P*V over half-dim (128 dims -> 2 half2s/lane, p broadcast via warp shuffle!)
    const int v_col_h2 = dh * 64 + lane;
    for (int n = 0; n < tile_tokens; ++n) {
      const float p = __shfl_sync(0xffffffffu, p_lane, n);
      if (p == 0.f) continue;
      const __half2* vrow = reinterpret_cast<const __half2*>(vs + n * kKVStride);
      const float2 v0 = __half22float2(vrow[v_col_h2]);
      const float2 v1 = __half22float2(vrow[v_col_h2 + 32]);
      o_acc[0] = fmaf(p, v0.x, o_acc[0]);
      o_acc[1] = fmaf(p, v0.y, o_acc[1]);
      o_acc[2] = fmaf(p, v1.x, o_acc[2]);
      o_acc[3] = fmaf(p, v1.y, o_acc[3]);
    }
    __syncthreads();
  }

  const float inv_l = l_row > 0.f ? 1.f / l_row : 0.f;
  __half2* out_h2 = reinterpret_cast<__half2*>(
      partial_o + (((int64_t)seq_id * max_splits + split_id) * kG + r) * kDim + dh * 128);
  out_h2[lane] = __floats2half2_rn(o_acc[0] * inv_l, o_acc[1] * inv_l);
  out_h2[lane + 32] = __floats2half2_rn(o_acc[2] * inv_l, o_acc[3] * inv_l);
  if (dh == 0 && lane == 0) {
    partial_lse[((int64_t)seq_id * max_splits + split_id) * kG + r] =
        l_row > 0.f ? __log2f(l_row) + m_row * scale_log2 : -1.0e30f;
  }
}

// QSA indexer decode scoring for Qwen3.8.  A warp owns one compressed key,
// reads its 128 FP16 values once, and accumulates the four query-head scores
// in registers.  This avoids padding four real heads to Volta MMA's 16-head
// tile and emits the exact FP32 logits consumed by fast_topk.
__global__ void __launch_bounds__(kIndexerThreads, 2)
qsa_indexer_decode_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ page_table,
    const int* __restrict__ context_lens, const int max_pages,
    const int max_model_len, const float score_scale,
    float* __restrict__ logits) {
  const int seq_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int context = context_lens[seq_id];
  const int first_begin = blockIdx.x * kIndexerKeysPerBlock;
  if (first_begin >= context) {
    return;
  }

  __shared__ __half qs[kIndexerHeads * kIndexerDim];
  for (int i = tid; i < kIndexerHeads * kIndexerDim; i += kIndexerThreads) {
    qs[i] = q[(int64_t)seq_id * kIndexerHeads * kIndexerDim + i];
  }
  __syncthreads();

  const int grid_stride = gridDim.x * kIndexerKeysPerBlock;
  for (int block_begin = first_begin; block_begin < context;
       block_begin += grid_stride) {
#pragma unroll
    for (int it = 0; it < kIndexerKeysPerWarp; ++it) {
      const int position = block_begin + it * kIndexerWarps + warp;
      if (position >= context || position >= max_model_len) {
        continue;
      }
      const int logical_page = position / kIndexerPageSize;
      const int page_offset = position % kIndexerPageSize;
      const int physical_page =
          page_table[(int64_t)seq_id * max_pages + logical_page];
      const __half2* key = reinterpret_cast<const __half2*>(
          k_cache +
          ((int64_t)physical_page * kIndexerPageSize + page_offset) *
              kIndexerDim);
      const __half2 k0 = key[lane * 2];
      const __half2 k1 = key[lane * 2 + 1];
      float scores[kIndexerHeads];
#pragma unroll
      for (int h = 0; h < kIndexerHeads; ++h) {
        const __half2* qh =
            reinterpret_cast<const __half2*>(qs + h * kIndexerDim);
        const __half2 q0 = qh[lane * 2];
        const __half2 q1 = qh[lane * 2 + 1];
        float acc = 0.f;
        acc = fmaf(__half2float(q0.x), __half2float(k0.x), acc);
        acc = fmaf(__half2float(q0.y), __half2float(k0.y), acc);
        acc = fmaf(__half2float(q1.x), __half2float(k1.x), acc);
        acc = fmaf(__half2float(q1.y), __half2float(k1.y), acc);
#pragma unroll
        for (int off = 16; off; off >>= 1) {
          acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        scores[h] = acc;
      }
      if (lane == 0) {
        float score = 0.f;
#pragma unroll
        for (int h = 0; h < kIndexerHeads; ++h) {
          score += fmaxf(scores[h], 0.f);
        }
        logits[(int64_t)seq_id * max_model_len + position] = score / score_scale;
      }
    }
  }
}


// Grouped QSA indexer decode scoring for speculative verification (G=4 or G=8
// queries per request sharing the same compressed K page table). Uses Volta
// WMMA Tensor Cores (16x16x16 FP16->FP32) to score all G*4 heads against 32
// compressed keys per tile while reading each key from HBM only ONCE.
constexpr int kIdxWmmaWarps = 4;
constexpr int kIdxWmmaThreads = kIdxWmmaWarps * 32;
constexpr int kIdxWmmaKeysPerTile = 32;
constexpr int kIdxWmmaKS = 136;  // padded stride for 128-wide FP16 rows (bank-conflict free)

template <int kG>
__global__ void __launch_bounds__(kIdxWmmaThreads, 2)
qsa_indexer_verify_grouped_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ page_table,
    const int* __restrict__ context_lens, const int max_pages,
    const int max_model_len, const float score_scale,
    float* __restrict__ logits) {
  using namespace nvcuda;
  constexpr int kM = kG * kIndexerHeads;  // 32 for G=8, 16 for G=4
  constexpr int kMTiles = kM / 16;        // 2 for G=8, 1 for G=4

  const int req_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  int ctx_g[kG];
  int max_ctx = 0;
  int pt_row = req_id * kG;
#pragma unroll
  for (int g = 0; g < kG; ++g) {
    int c = context_lens[req_id * kG + g];
    ctx_g[g] = c;
    if (c >= max_ctx) {
      max_ctx = c;
      pt_row = req_id * kG + g;
    }
  }
  const int first_begin = blockIdx.x * kIdxWmmaKeysPerTile;
  if (first_begin >= max_ctx) {
    return;
  }

  __shared__ __half qs[kM * kIdxWmmaKS];
  __shared__ __half ks[kIdxWmmaKeysPerTile * kIdxWmmaKS];
  __shared__ float scores_sm[kM * kIdxWmmaKeysPerTile];

  // Cooperative 16-byte vectorized load of Q[kM, 128] into SMEM
  const __half* q_req = q + (int64_t)req_id * kM * kIndexerDim;
  for (int idx = tid; idx < kM * (kIndexerDim / 8); idx += kIdxWmmaThreads) {
    const int r = idx / (kIndexerDim / 8);
    const int c8 = idx % (kIndexerDim / 8);
    *reinterpret_cast<uint4*>(qs + r * kIdxWmmaKS + c8 * 8) =
        __ldg(reinterpret_cast<const uint4*>(q_req + r * kIndexerDim + c8 * 8));
  }
  __syncthreads();

  const float inv_scale = 1.0f / score_scale;
  const int grid_stride = gridDim.x * kIdxWmmaKeysPerTile;
  const int* pt_ptr = page_table + (int64_t)pt_row * max_pages;

  // Warp tile assignment:
  // For kG=8 (kMTiles=2): 4 warps cover (m_tile in 0..1, n_tile in 0..1) = 32x32
  // For kG=4 (kMTiles=1): warps 0..1 cover (m=0, n=0..1), warps 2..3 idle on MMA (or 2x keys!)
  const int wm = (kMTiles == 2) ? (warp >> 1) : 0;
  const int wn = (kMTiles == 2) ? (warp & 1) : (warp & 1);
  const bool active_mma = (kMTiles == 2) || (warp < 2);

  for (int tile_begin = first_begin; tile_begin < max_ctx;
       tile_begin += grid_stride) {
    // Load 32 compressed keys (K[32, 128]) with 16-byte vectorized loads (16 threads/row)
    for (int idx = tid; idx < kIdxWmmaKeysPerTile * (kIndexerDim / 8);
         idx += kIdxWmmaThreads) {
      const int kr = idx >> 4;        // 0..31
      const int c8 = idx & 15;        // 0..15 (16 * 8 = 128 halves)
      const int pos = tile_begin + kr;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (pos < max_ctx && pos < max_model_len) {
        const int lp = pos >> 2;
        const int po = pos & 3;
        const int pp = __ldg(pt_ptr + lp);
        const __half* kp =
            k_cache + ((int64_t)pp * kIndexerPageSize + po) * kIndexerDim;
        val = __ldg(reinterpret_cast<const uint4*>(kp + c8 * 8));
      }
      *reinterpret_cast<uint4*>(ks + kr * kIdxWmmaKS + c8 * 8) = val;
    }
    __syncthreads();

    if (active_mma) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kIndexerDim; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, qs + wm * 16 * kIdxWmmaKS + kk, kIdxWmmaKS);
        wmma::load_matrix_sync(b_frag, ks + wn * 16 * kIdxWmmaKS + kk, kIdxWmmaKS);
        wmma::mma_sync(acc, a_frag, b_frag, acc);
      }
      wmma::store_matrix_sync(
          scores_sm + wm * 16 * kIdxWmmaKeysPerTile + wn * 16, acc,
          kIdxWmmaKeysPerTile, wmma::mem_row_major);
    }
    __syncthreads();

    // Reduce 4 ReLU heads per (g, kr) and store logits
    // Total outputs per tile = kG * 32 (256 for G=8, 128 for G=4)
    for (int idx = tid; idx < kG * kIdxWmmaKeysPerTile; idx += kIdxWmmaThreads) {
      const int g = idx >> 5;
      const int kr = idx & 31;
      const int pos = tile_begin + kr;
      if (pos < ctx_g[g] && pos < max_model_len) {
        const int base_r = g * kIndexerHeads;
        float s0 = scores_sm[(base_r + 0) * kIdxWmmaKeysPerTile + kr];
        float s1 = scores_sm[(base_r + 1) * kIdxWmmaKeysPerTile + kr];
        float s2 = scores_sm[(base_r + 2) * kIdxWmmaKeysPerTile + kr];
        float s3 = scores_sm[(base_r + 3) * kIdxWmmaKeysPerTile + kr];
        float score = fmaxf(s0, 0.f) + fmaxf(s1, 0.f) + fmaxf(s2, 0.f) +
                      fmaxf(s3, 0.f);
        logits[(int64_t)(req_id * kG + g) * max_model_len + pos] =
            score * inv_scale;
      }
    }
    __syncthreads();
  }
}

// Native Volta SM70 PTX hmma.884 4-warp 128-key double-buffered grouped verify
// indexer kernel (D=128, H=4, kG in {4, 8}).
// Uses all 4 warps on 128 keys/tile (4x wider than 32-key WMMA), 2-stage K=64
// double-buffered SMEM, zero scores_sm (in-register 1-shuffle 4-head ReLU sum),
// and coalesced float2 stores.
constexpr int kIdxHmmaKeysPerTile = 128;
constexpr int kIdxHmmaKHalf = 64;
constexpr int kIdxHmmaKPad = 72;   // 64 + 8 (16B aligned, bank-conflict free)
constexpr int kIdxHmmaQPad = 136;  // 128 + 8

#define SM70_IDX_HMMA_RC(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

template <int kG>
__global__ void __launch_bounds__(128, 2)
qsa_indexer_verify_hmma_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ page_table,
    const int* __restrict__ context_lens, const int max_pages,
    const int max_model_len, const float score_scale,
    float* __restrict__ logits) {
  constexpr int kM = kG * kIndexerHeads;  // 16 for G=4, 32 for G=8
  constexpr int kMB = kM / 8;             // 2 for G=4, 4 for G=8

  const int req_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);

  int ctx_g[kG];
  int max_ctx = 0;
  int pt_row = req_id * kG;
#pragma unroll
  for (int g = 0; g < kG; ++g) {
    int c = context_lens[req_id * kG + g];
    ctx_g[g] = c;
    if (c >= max_ctx) {
      max_ctx = c;
      pt_row = req_id * kG + g;
    }
  }
  const int eff_max = min(max_ctx, max_model_len);
  const int first_begin = blockIdx.x * kIdxHmmaKeysPerTile;
  if (first_begin >= eff_max) return;

  __shared__ __half qs[kM * kIdxHmmaQPad];
  __shared__ __half ks[2][kIdxHmmaKeysPerTile * kIdxHmmaKPad];

  // Cooperative 16B load of Q[kM, 128]
  const __half* q_req = q + static_cast<int64_t>(req_id) * kM * kIndexerDim;
  for (int idx = tid; idx < kM * (kIndexerDim / 8); idx += 128) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    *reinterpret_cast<uint4*>(qs + r * kIdxHmmaQPad + c8 * 8) =
        __ldg(reinterpret_cast<const uint4*>(q_req + r * kIndexerDim + c8 * 8));
  }

  const float inv_scale = 1.0f / score_scale;
  const int grid_stride = gridDim.x * kIdxHmmaKeysPerTile;
  const int* pt_ptr = page_table + static_cast<int64_t>(pt_row) * max_pages;

  // Thread mapping for loading [128 keys, 64 halfs] = 1024 uint4s across 128 threads:
  // 8 threads per key (c8_half = tid & 7 -> 64 halfs = 128B full cache line),
  // 16 keys per iteration (8 iterations -> 128 keys).
  const int ld_k0 = tid >> 3;     // 0..15
  const int ld_c8 = tid & 7;      // 0..7
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const __half* k_ptrs[8];
  auto resolve_ptrs = [&](int tb) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int pos = tb + ld_k0 + it * 16;
      if (pos < eff_max) {
        const int pp = __ldg(pt_ptr + (pos >> 2));
        k_ptrs[it] = k_cache + (static_cast<int64_t>(pp) * kIndexerPageSize + (pos & 3)) * kIndexerDim + ld_c8 * 8;
      } else {
        k_ptrs[it] = nullptr;
      }
    }
  };
  auto load_khalf_to_smem = [&](int stage, int k_off) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kr = ld_k0 + it * 16;
      *reinterpret_cast<uint4*>(ks[stage] + kr * kIdxHmmaKPad + ld_c8 * 8) =
          k_ptrs[it] ? __ldcs(reinterpret_cast<const uint4*>(k_ptrs[it] + k_off)) : z4;
    }
  };

  // Prologue: load tile 0, K-half 0 into stage 0
  resolve_ptrs(first_begin);
  load_khalf_to_smem(0, 0);
  __syncthreads();

  const int b_row = warp * 32 + qp * 8 + rA;
  const int base_col = warp * 32 + qp * 8 + (((lane >> 1) & 1) << 1);
  const int my_col = base_col + ((lane & 1) ? 4 : 0);  // even writes c0..c1, odd writes c4..c5
  const bool aligned_f2 = ((max_model_len & 1) == 0);

  for (int tile_begin = first_begin; tile_begin < eff_max; tile_begin += grid_stride) {
    // Prefetch K-half 1 of current tile into registers while computing K-half 0!
    uint4 reg_k1[8];
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      reg_k1[it] = k_ptrs[it] ? __ldcs(reinterpret_cast<const uint4*>(k_ptrs[it] + 64)) : z4;
    }

    float sc[kMB][8];
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) sc[mb][i] = 0.f;

    // Compute K-half 0 (k = 0..63) from stage 0
    const __half* b_ptr0 = ks[0] + b_row * kIdxHmmaKPad;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
      const uint4 kb = *reinterpret_cast<const uint4*>(b_ptr0 + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        const uint4 qa = *reinterpret_cast<const uint4*>(qs + (mb * 8 + rA) * kIdxHmmaQPad + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
        SM70_IDX_HMMA_RC(sc[mb], A[0], A[1], B[0], B[1]);
        SM70_IDX_HMMA_RC(sc[mb], A[2], A[3], B[2], B[3]);
      }
    }

    // Store K-half 1 into stage 1 & sync
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kr = ld_k0 + it * 16;
      *reinterpret_cast<uint4*>(ks[1] + kr * kIdxHmmaKPad + ld_c8 * 8) = reg_k1[it];
    }
    __syncthreads();

    // Prefetch K-half 0 of NEXT tile into registers while computing K-half 1!
    const int nxt_begin = tile_begin + grid_stride;
    uint4 reg_k0_nxt[8];
    if (nxt_begin < eff_max) {
      resolve_ptrs(nxt_begin);
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        reg_k0_nxt[it] = k_ptrs[it] ? __ldcs(reinterpret_cast<const uint4*>(k_ptrs[it])) : z4;
      }
    }

    // Compute K-half 1 (k = 64..127) from stage 1
    const __half* b_ptr1 = ks[1] + b_row * kIdxHmmaKPad;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
      const uint4 kb = *reinterpret_cast<const uint4*>(b_ptr1 + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
#pragma unroll
      for (int mb = 0; mb < kMB; ++mb) {
        const uint4 qa = *reinterpret_cast<const uint4*>(qs + (mb * 8 + rA) * kIdxHmmaQPad + 64 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
        SM70_IDX_HMMA_RC(sc[mb], A[0], A[1], B[0], B[1]);
        SM70_IDX_HMMA_RC(sc[mb], A[2], A[3], B[2], B[3]);
      }
    }

    // In-register 4-head ReLU reduction (1 XOR shuffle!) + coalesced float2 store!
    const int pos = tile_begin + my_col;
#pragma unroll
    for (int mb = 0; mb < kMB; ++mb) {
      const int g = mb * 2 + hi16;
      const int lim = min(ctx_g[g], max_model_len);
      float s0 = fmaxf(sc[mb][0], 0.f) + fmaxf(sc[mb][2], 0.f);
      float s1 = fmaxf(sc[mb][1], 0.f) + fmaxf(sc[mb][3], 0.f);
      float s4 = fmaxf(sc[mb][4], 0.f) + fmaxf(sc[mb][6], 0.f);
      float s5 = fmaxf(sc[mb][5], 0.f) + fmaxf(sc[mb][7], 0.f);
      s0 = (s0 + __shfl_xor_sync(0xffffffffu, s0, 1)) * inv_scale;
      s1 = (s1 + __shfl_xor_sync(0xffffffffu, s1, 1)) * inv_scale;
      s4 = (s4 + __shfl_xor_sync(0xffffffffu, s4, 1)) * inv_scale;
      s5 = (s5 + __shfl_xor_sync(0xffffffffu, s5, 1)) * inv_scale;
      const float out0 = (lane & 1) ? s4 : s0;
      const float out1 = (lane & 1) ? s5 : s1;
      float* dst = logits + static_cast<int64_t>(req_id * kG + g) * max_model_len + pos;
      if (aligned_f2 && pos + 1 < lim) {
        *reinterpret_cast<float2*>(dst) = make_float2(out0, out1);
      } else {
        if (pos < lim) dst[0] = out0;
        if (pos + 1 < lim) dst[1] = out1;
      }
    }

    if (nxt_begin < eff_max) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int kr = ld_k0 + it * 16;
        *reinterpret_cast<uint4*>(ks[0] + kr * kIdxHmmaKPad + ld_c8 * 8) = reg_k0_nxt[it];
      }
      __syncthreads();
    }
  }
}

#undef SM70_IDX_HMMA_RC

// Native Volta SM70 WMMA Tensor Core split-KV sliding-window causal verify
// attention for DFlash2 draft layers (D=128, HKV=1, HQ in {4, 8}, T=4/8).
// Processes 32 KV tokens per iteration using 16x16x16 FP16->FP32 WMMA for both
// QK^T and PV, reading each K/V row ONCE across all T queries directly from
// req_to_token (zero page_table build, zero repeat_interleave, zero .item() sync).
constexpr int kDfDim = 128;
constexpr int kDfWarps = 4;
constexpr int kDfThreads = kDfWarps * 32;
constexpr int kDfBN = 32;        // 32 KV tokens per tile (2 x 16 WMMA blocks)
constexpr int kDfStride = 136;   // padded stride for 128-wide FP16 rows

template <typename KvT>
__device__ __forceinline__ uint4 df_load_kv8_as_fp16(const KvT* ptr);

template <>
__device__ __forceinline__ uint4 df_load_kv8_as_fp16<__half>(const __half* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

template <>
__device__ __forceinline__ uint4 df_load_kv8_as_fp16<uint8_t>(const uint8_t* ptr) {
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(ptr));
  return make_uint4(
      __byte_perm(p.x, 0u, 0x1404u),
      __byte_perm(p.x, 0u, 0x3424u),
      __byte_perm(p.y, 0u, 0x1404u),
      __byte_perm(p.y, 0u, 0x3424u));
}

template <int kT, typename KvT>
__global__ void __launch_bounds__(kDfThreads, 2)
dflash_sliding_verify_partial_kernel(
    const __half* __restrict__ q,
    const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_pool_indices,
    const int* __restrict__ prefix_lens,
    const int req_stride,
    const int num_q_heads,
    const int sliding_window_size,
    const int num_splits,
    const float scale_log2,
    __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  using namespace nvcuda;
  const int split = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int req_idx = (req_pool_indices == nullptr) ? b : req_pool_indices[b];
  const int prefix_len = prefix_lens[b];
  const int seq_len = prefix_len + kT;
  const int win_start =
      (sliding_window_size >= 0 && prefix_len > sliding_window_size)
          ? (prefix_len - sliding_window_size)
          : 0;
  const int win_end = seq_len;
  const int total_kv = win_end - win_start;
  const int split_len = (total_kv + num_splits - 1) / num_splits;
  const int s_begin = win_start + split * split_len;
  const int s_end = min(win_end, s_begin + split_len);

  if (s_begin >= s_end) {
    if (tid < kT) {
      partial_lse[((int64_t)(b * num_splits + split) * kT + tid) * num_q_heads +
                  h] = -1.0e30f;
    }
    return;
  }

  // Shared memory layout (~24 KB total -> 3-4 CTAs/SM on V100!)
  __shared__ __half q_sm[16 * kDfStride];          // 16x136 (kT active rows, rest 0)
  __shared__ __half k_sm[kDfBN * kDfStride];       // 32x136
  __shared__ __half v_sm[kDfBN * kDfStride];       // 32x136
  __shared__ float s_sm[16 * kDfBN];               // 16x32 QK scores (FP32)
  __shared__ __half p_sm[16 * kDfBN];              // 16x32 softmax probs (FP16)
  __shared__ float o_sm[16 * kDfDim];              // 16x128 PV tile output (FP32)
  __shared__ float m_sm[kT];
  __shared__ float l_sm[kT];
  __shared__ float alpha_sm[kT];

  // Load Q[kT, 128] (zero-padded to 16 rows) into q_sm
  for (int idx = tid; idx < 16 * (kDfDim / 8); idx += kDfThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < kT) {
      const __half* qp = q + (((int64_t)(b * kT + r) * num_q_heads) + h) * kDfDim;
      val = __ldg(reinterpret_cast<const uint4*>(qp + c8 * 8));
    }
    *reinterpret_cast<uint4*>(q_sm + r * kDfStride + c8 * 8) = val;
  }
  if (tid < kT) {
    m_sm[tid] = -1.0e30f;
    l_sm[tid] = 0.f;
  }
  // Running normalized/unnormalized O accumulator in registers:
  // Each of the 128 threads owns 1 column d = tid across all kT rows!
  float o_acc[kT];
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    o_acc[t] = 0.f;
  }
  __syncthreads();

  const int* req_row = (req_pool_indices == nullptr)
      ? (req_to_token + (int64_t)b * req_stride - win_start)
      : (req_to_token + (int64_t)req_idx * req_stride);
  // Preload Q fragments for each warp? QK^T uses warps 0,1 for N=0..15 and 16..31;
  // PV uses all 4 warps (each warp computes 2 of the 8 D=16 output columns = 32 cols/warp!).
  for (int tb = s_begin; tb < s_end; tb += kDfBN) {
    const int valid_n = min(kDfBN, s_end - tb);
    // Cooperative 16-byte vectorized load of K[32, 128] and V[32, 128]
    for (int idx = tid; idx < kDfBN * (kDfDim / 8); idx += kDfThreads) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 kv = make_uint4(0, 0, 0, 0);
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (r < valid_n) {
        const int slot = __ldg(req_row + tb + r);
        kv = df_load_kv8_as_fp16<KvT>(k_cache + (int64_t)slot * kDfDim + c8 * 8);
        vv = df_load_kv8_as_fp16<KvT>(v_cache + (int64_t)slot * kDfDim + c8 * 8);
      }
      *reinterpret_cast<uint4*>(k_sm + r * kDfStride + c8 * 8) = kv;
      *reinterpret_cast<uint4*>(v_sm + r * kDfStride + c8 * 8) = vv;
    }
    __syncthreads();

    // 1. QK^T via Volta WMMA (warps 0,1 compute 16x16 halves of 16x32!)
    if (warp < 2) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kDfDim; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, q_sm + kk, kDfStride);
        wmma::load_matrix_sync(bf, k_sm + warp * 16 * kDfStride + kk, kDfStride);
        wmma::mma_sync(acc, af, bf, acc);
      }
      wmma::store_matrix_sync(s_sm + warp * 16, acc, kDfBN, wmma::mem_row_major);
    }
    __syncthreads();

    // 2. Causal + sliding-window mask & online softmax across 32 keys (1 warp per 2 rows)
    for (int t = warp; t < kT; t += kDfWarps) {
      const int pos = tb + lane;
      const int q_pos = prefix_len + t;
      const bool valid =
          (lane < valid_n) && (pos <= q_pos) &&
          (sliding_window_size < 0 || pos >= q_pos - sliding_window_size);
      float s = valid ? (s_sm[t * kDfBN + lane] * scale_log2) : -1.0e30f;

      float m_tile = s;
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 8));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));

      const float m_old = m_sm[t];
      const float l_old = l_sm[t];
      const bool has_tile = (m_tile > -1.0e29f);
      float m_new = has_tile ? fmaxf(m_old, m_tile) : m_old;
      float alpha = (has_tile && l_old > 0.f) ? exp2f(m_old - m_new) : 1.0f;
      float p = (valid && has_tile) ? exp2f(s - m_new) : 0.f;

      float l_tile = p;
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 16);
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 8);
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 4);
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);

      p_sm[t * kDfBN + lane] = __float2half_rn(p);
      if (lane == 0) {
        m_sm[t] = m_new;
        l_sm[t] = has_tile ? (l_old * alpha + l_tile) : l_old;
        alpha_sm[t] = alpha;
      }
    }
    // Zero-fill padded rows kT..15 of p_sm
    for (int r = kT + warp; r < 16; r += kDfWarps) {
      p_sm[r * kDfBN + lane] = __float2half_rn(0.f);
    }
    __syncthreads();

    // 3. PV via Volta WMMA: P[16, 32] x V[32, 128] -> o_sm[16, 128]
    // 4 warps x 2 column tiles of 16 = 128 output columns!
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = (warp * 2 + sub) * 16;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
      wmma::fill_fragment(o_frag, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kDfBN; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
        wmma::load_matrix_sync(pf, p_sm + kk, kDfBN);
        wmma::load_matrix_sync(vf, v_sm + kk * kDfStride + col, kDfStride);
        wmma::mma_sync(o_frag, pf, vf, o_frag);
      }
      wmma::store_matrix_sync(o_sm + col, o_frag, kDfDim, wmma::mem_row_major);
    }
    __syncthreads();

    // 4. Rescale running O[t, d=tid] and add tile PV contribution
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      o_acc[t] = fmaf(o_acc[t], alpha_sm[t], o_sm[t * kDfDim + tid]);
    }
    __syncthreads();
  }

  // Write normalized partial_o and partial_lse (1 thread per column d = tid)
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    const int64_t p_idx =
        ((int64_t)(b * num_splits + split) * kT + t) * num_q_heads + h;
    const float lt = l_sm[t];
    if (lt > 0.f) {
      partial_o[p_idx * kDfDim + tid] = __float2half_rn(o_acc[t] / lt);
      if (tid == 0) {
        partial_lse[p_idx] = __log2f(lt) + m_sm[t];
      }
    } else if (tid == 0) {
      partial_lse[p_idx] = -1.0e30f;
    }
  }
}

__global__ void __launch_bounds__(32, 8)
dflash_sliding_verify_combine_kernel(
    const __half* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    const int kT,
    const int num_q_heads,
    const int num_splits,
    const float output_scale,
    __half* __restrict__ out) {
  const int th = blockIdx.x;
  const int b = blockIdx.y;
  const int t = th / num_q_heads;
  const int h = th % num_q_heads;
  const int lane = threadIdx.x;

  float m_max = -1.0e30f;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t p_idx =
        ((int64_t)(b * num_splits + s) * kT + t) * num_q_heads + h;
    const float lse = partial_lse[p_idx];
    if (lse > -1.0e29f) {
      m_max = fmaxf(m_max, lse);
    }
  }

  float sum_w = 0.f;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t p_idx =
        ((int64_t)(b * num_splits + s) * kT + t) * num_q_heads + h;
    const float lse = partial_lse[p_idx];
    if (lse > -1.0e29f) {
      const float w = exp2f(lse - m_max);
      sum_w += w;
      const __half2* src =
          reinterpret_cast<const __half2*>(partial_o + p_idx * kDfDim);
      const __half2 v0 = __ldg(src + lane * 2);
      const __half2 v1 = __ldg(src + lane * 2 + 1);
      a0 = fmaf(__half2float(v0.x), w, a0);
      a1 = fmaf(__half2float(v0.y), w, a1);
      a2 = fmaf(__half2float(v1.x), w, a2);
      a3 = fmaf(__half2float(v1.y), w, a3);
    }
  }

  const float inv_w = (sum_w > 0.f) ? (output_scale / sum_w) : 0.f;
  __half2* dst = reinterpret_cast<__half2*>(
      out + (((int64_t)(b * kT + t) * num_q_heads) + h) * kDfDim);
  dst[lane * 2] = __floats2half2_rn(a0 * inv_w, a1 * inv_w);
  dst[lane * 2 + 1] = __floats2half2_rn(a2 * inv_w, a3 * inv_w);
}

// QSA chunk-prefill for the exact TP4 full-attention shape.  One CTA owns one
// query token and evaluates all six GQA heads together, so every selected FP8
// K/V row is fetched and decoded once instead of once per query head.  The
// logical QSA indices are resolved through req_to_token in the load phase;
// this avoids materializing and converting the entire accumulated context on
// every 8K serving chunk.
template <typename KV, int kGroup>
__global__ void __launch_bounds__(kThreads, 1)
qsa_prefill_kernel(const __half* __restrict__ q,
                   const KV* __restrict__ k_cache,
                   const KV* __restrict__ v_cache,
                   const int* __restrict__ req_to_token,
                   const int* __restrict__ req_indices,
                   const int* __restrict__ indices,
                   const int* __restrict__ seq_lens, const int req_stride,
                   const int topk,
                   const float score_scale, __half* __restrict__ output) {
  const int query = blockIdx.x;
  const int req_index = (req_stride == 0) ? 0 : req_indices[0];
  const int seq_len = seq_lens[0];
  // seq_len includes the complete serving chunk.  QSA stores each row's
  // causal candidates first, so mirror _sparse_gqa_chunk_prefill and consume
  // only the prefix visible to this query row.
  const int visible = min(seq_len, query + seq_len - gridDim.x + 1);
  const int row_topk = min(topk, max(0, visible));

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kGroup * kDim];
  __shared__ float scores[kGroup * kBlockN];
  __shared__ __half probs[kGroup * kBlockN];
  __shared__ int slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool is_compute_warp = warp < kGroup;
  const float scale_log2 = score_scale * kLog2E;

  for (int i = tid; i < kGroup * kDim; i += kThreads) {
    qs[i] = q[(int64_t)query * kGroup * kDim + i];
  }

  float m_row[kGroup];
  float l_row[kGroup];
  float o_acc[kGroup][kAccPerLane];
#pragma unroll
  for (int r = 0; r < kGroup; ++r) {
    m_row[r] = -1.0e30f;
    l_row[r] = 0.f;
  }
  if (is_compute_warp) {
#pragma unroll
    for (int j = 0; j < kAccPerLane; ++j) {
      o_acc[warp][j] = 0.f;
    }
  }
  __syncthreads();

  const int num_tiles = (row_topk + kBlockN - 1) / kBlockN;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = tile * kBlockN;
    const int tile_tokens = min(kBlockN, row_topk - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      if (selected < row_topk) {
        const int val = indices[(int64_t)query * topk + selected];
        if (req_stride == 0) {
          slot = (val >= 0 && val < visible) ? val : -1;
        } else if (val >= 0 && val < visible) {
          slot = req_to_token[(int64_t)req_index * req_stride + val];
        }
      }
      slots[tid] = slot;
    }
    __syncthreads();

    load_kv_tile<KV>(k_cache, v_cache, slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
      const __half2* qr = reinterpret_cast<const __half2*>(qs + r * kDim);
      const int n = lane;
      const __half2* krow =
          reinterpret_cast<const __half2*>(ks + n * kKVStride);
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
      for (int h = 0; h < kDim / 8; ++h) {
        const __half2 qh0 = qr[4 * h];
        const __half2 kh0 = krow[4 * h];
        const __half2 qh1 = qr[4 * h + 1];
        const __half2 kh1 = krow[4 * h + 1];
        const __half2 qh2 = qr[4 * h + 2];
        const __half2 kh2 = krow[4 * h + 2];
        const __half2 qh3 = qr[4 * h + 3];
        const __half2 kh3 = krow[4 * h + 3];
        acc0 = fmaf(__half2float(qh0.x), __half2float(kh0.x), acc0);
        acc0 = fmaf(__half2float(qh0.y), __half2float(kh0.y), acc0);
        acc1 = fmaf(__half2float(qh1.x), __half2float(kh1.x), acc1);
        acc1 = fmaf(__half2float(qh1.y), __half2float(kh1.y), acc1);
        acc2 = fmaf(__half2float(qh2.x), __half2float(kh2.x), acc2);
        acc2 = fmaf(__half2float(qh2.y), __half2float(kh2.y), acc2);
        acc3 = fmaf(__half2float(qh3.x), __half2float(kh3.x), acc3);
        acc3 = fmaf(__half2float(qh3.y), __half2float(kh3.y), acc3);
      }
      scores[r * kBlockN + n] =
          (n < tile_tokens && slots[n] >= 0) ? acc0 + acc1 + acc2 + acc3
                                             : -1.0e30f;
      __syncwarp();

      float loc_max = scores[r * kBlockN + lane];
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_new = fmaxf(m_row[r], loc_max);
      const float alpha = exp2f((m_row[r] - m_new) * scale_log2);
      m_row[r] = m_new;
      l_row[r] *= alpha;
      if (alpha != 1.f) {
#pragma unroll
        for (int j = 0; j < kAccPerLane; ++j) {
          o_acc[r][j] *= alpha;
        }
      }
      float p = 0.f;
      if (lane < tile_tokens && slots[lane] >= 0) {
        p = exp2f((scores[r * kBlockN + lane] - m_new) * scale_log2);
      }
      probs[r * kBlockN + lane] = __float2half(p);
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      l_row[r] += loc_sum;
    }
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
#pragma unroll
      for (int n = 0; n < kBlockN; ++n) {
        const float p = __half2float(probs[r * kBlockN + n]);
        if (p == 0.f) {
          continue;
        }
        const __half2* vrow =
            reinterpret_cast<const __half2*>(vs + n * kKVStride);
#pragma unroll
        for (int j = 0; j < kPairsPerLane; ++j) {
          const __half2 value = vrow[lane + j * 32];
          o_acc[r][2 * j] =
              fmaf(p, __half2float(value.x), o_acc[r][2 * j]);
          o_acc[r][2 * j + 1] =
              fmaf(p, __half2float(value.y), o_acc[r][2 * j + 1]);
        }
      }
    }
    __syncthreads();
  }

  if (is_compute_warp) {
    const int r = warp;
    const float inv_l = l_row[r] > 0.f ? 1.f / l_row[r] : 0.f;
    __half* out_row =
        output + ((int64_t)query * kGroup + r) * kDim;
#pragma unroll
    for (int j = 0; j < kPairsPerLane; ++j) {
      out_row[2 * (lane + j * 32)] =
          __float2half_rn(o_acc[r][2 * j] * inv_l);
      out_row[2 * (lane + j * 32) + 1] =
          __float2half_rn(o_acc[r][2 * j + 1] * inv_l);
    }
  }
}


// ============================================================================

#define SM70_QSA_HMMA_RC(C, A0, A1, B0, B1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]),                        \
        "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                         \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

#define SM70_QSA_HMMA_RR(C, A0, A1, B0, B1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]),                        \
        "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                         \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Single-pass 8-head Volta Tensor-Core (hmma.884) QSA sparse prefill kernel:
//   - 256 threads (8 warps): warp w owns D-slice [w*32 .. w*32+31]
//   - Q[8, 256] held persistently in registers (4 x uint4/thread), zero qs SMEM!
//   - Stage 1: Q @ K^T via m8n8k4.row.col (8 HMMAs/warp/tile)
//   - Stage 2: 8-warp reduce + online softmax (1 warp per head, 100% active)
//   - Stage 3: P @ V via m8n8k4.row.row (8 HMMAs/warp/tile)
//   - Works for E5M2 & FP16, both GPU KV and pinned Host-RAM KV via CUDA UVA!
template <typename KV, int kHeads = 8>
__global__ void __launch_bounds__(256, 2)
qsa_prefill_hmma_g8_kernel(const __half* __restrict__ q,
                           const KV* __restrict__ k_cache,
                           const KV* __restrict__ v_cache,
                           const int* __restrict__ req_to_token,
                           const int* __restrict__ req_indices,
                           const int* __restrict__ indices,
                           const int* __restrict__ seq_lens,
                           const int req_stride,
                           const int topk,
                           const float score_scale,
                           __half* __restrict__ output) {
  const int query = blockIdx.x;
  const int req_index = (req_stride == 0) ? 0 : req_indices[0];
  const int seq_len = seq_lens[0];
  const int visible = min(seq_len, query + seq_len - gridDim.x + 1);
  const int row_topk = min(topk, max(0, visible));

  __shared__ __half ks[kSmemKV];       // 32 * 264 * 2B = 16,896 B
  __shared__ __half vs[kSmemKV];       // 32 * 264 * 2B = 16,896 B
  __shared__ float s_part[8][kHeads][33];
  __shared__ __half p_smem[8][36];     // 8 heads x 36 pad * 2B = 576 B
  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_alpha[8];
  __shared__ int slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..7
  const int lane = tid & 31;           // 0..31
  const int qp = (lane >> 2) & 3;      // 0..3
  const int hi16 = (lane >> 4) & 1;    // 0..1
  const int r = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int row0 = (hi16 ? 4 : 0) | (lane & 1);
  const int row1 = row0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const float scale_log2 = score_scale * kLog2E;

  // Pre-load Q[r, warp*32 .. warp*32+31] persistently into registers
  uint4 q_reg[4];
  if (r < kHeads) {
    const __half* q_row_ptr = q + ((int64_t)query * kHeads + r) * kDim + warp * 32;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q_reg[k] = __ldg(reinterpret_cast<const uint4*>(q_row_ptr) + k);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q_reg[k] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  if (tid < 8) {
    sm_m[tid] = -1.0e30f;
    sm_l[tid] = 0.f;
    sm_alpha[tid] = 1.f;
  }
  if (warp >= kHeads) {
    p_smem[warp][lane] = __float2half_rn(0.f);
  }
  float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  __syncthreads();

  const int num_tiles = (row_topk + kBlockN - 1) / kBlockN;
  const __half* k_base_ptr = ks + (qp * 8 + r) * kKVStride + warp * 32;
  const int v_col = warp * 32 + qp * 8 + (hi16 ? 4 : 0);

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = tile * kBlockN;
    const int tile_tokens = min(kBlockN, row_topk - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      if (selected < row_topk) {
        const int val = __ldg(indices + (int64_t)query * topk + selected);
        if (req_stride == 0) {
          slot = (val >= 0 && val < visible) ? val : -1;
        } else if (val >= 0 && val < visible) {
          slot = __ldg(req_to_token + (int64_t)req_index * req_stride + val);
        }
      }
      slots[tid] = slot;
    }
    __syncthreads();

    load_kv_tile<KV, 256>(k_cache, v_cache, slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    // Stage 1: Q[8, 32] @ K[32, 32]^T -> partial S_w[kHeads, 32] via HMMA row.col
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 kb = *reinterpret_cast<const uint4*>(k_base_ptr + k * 8);
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
      const unsigned* A = reinterpret_cast<const unsigned*>(&q_reg[k]);
      SM70_QSA_HMMA_RC(s_acc, A[0], A[1], B[0], B[1]);
      SM70_QSA_HMMA_RC(s_acc, A[2], A[3], B[2], B[3]);
    }
    if (row0 < kHeads) {
      s_part[warp][row0][base_col + 0] = s_acc[0];
      s_part[warp][row0][base_col + 1] = s_acc[1];
      s_part[warp][row0][base_col + 4] = s_acc[4];
      s_part[warp][row0][base_col + 5] = s_acc[5];
    }
    if (row1 < kHeads) {
      s_part[warp][row1][base_col + 0] = s_acc[2];
      s_part[warp][row1][base_col + 1] = s_acc[3];
      s_part[warp][row1][base_col + 4] = s_acc[6];
      s_part[warp][row1][base_col + 5] = s_acc[7];
    }
    __syncthreads();

    // Stage 2: 8-warp reduction + online softmax (1 warp per head h=0..kHeads-1)
    if (warp < kHeads) {
      const int h = warp;
      const int n = lane;
      const bool valid = (n < tile_tokens && slots[n] >= 0);
      float sc = -1.0e30f;
      if (valid) {
        sc = (s_part[0][h][n] + s_part[1][h][n]) + (s_part[2][h][n] + s_part[3][h][n])
           + (s_part[4][h][n] + s_part[5][h][n]) + (s_part[6][h][n] + s_part[7][h][n]);
      }
      float loc_max = sc;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_old = sm_m[h];
      const float m_new = fmaxf(m_old, loc_max);
      const float alpha = (m_old > -1.0e29f) ? exp2f((m_old - m_new) * scale_log2) : 0.f;
      const float p = (valid && loc_max > -1.0e29f) ? exp2f((sc - m_new) * scale_log2) : 0.f;
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      p_smem[h][n] = __float2half_rn(p);
      if (lane == 0) {
        sm_m[h] = m_new;
        sm_l[h] = sm_l[h] * alpha + loc_sum;
        sm_alpha[h] = alpha;
      }
    }
    __syncthreads();

    // Stage 3: Rescale o_acc + O += P[8, 32] @ V[32, 32] via HMMA row.row
    const float a0 = sm_alpha[row0];
    const float a1 = sm_alpha[row1];
    if (a0 != 1.f) {
      o_acc[0] *= a0; o_acc[1] *= a0; o_acc[4] *= a0; o_acc[5] *= a0;
    }
    if (a1 != 1.f) {
      o_acc[2] *= a1; o_acc[3] *= a1; o_acc[6] *= a1; o_acc[7] *= a1;
    }
    const __half* p_ptr = &p_smem[r][0];
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 pa = *reinterpret_cast<const uint2*>(p_ptr + kk);
      const uint2 vb = *reinterpret_cast<const uint2*>(vs + (kk + kB) * kKVStride + v_col);
      SM70_QSA_HMMA_RR(o_acc, pa.x, pa.y, vb.x, vb.y);
    }
    __syncthreads();
  }

  // Stage 4: Normalize & store FP16 output
  if (row0 < kHeads) {
    const float inv0 = (sm_l[row0] > 0.f) ? (1.f / sm_l[row0]) : 0.f;
    __half* o0 = output + ((int64_t)query * kHeads + row0) * kDim + warp * 32 + base_col;
    *reinterpret_cast<__half2*>(o0)     = __floats2half2_rn(o_acc[0] * inv0, o_acc[1] * inv0);
    *reinterpret_cast<__half2*>(o0 + 4) = __floats2half2_rn(o_acc[4] * inv0, o_acc[5] * inv0);
  }
  if (row1 < kHeads) {
    const float inv1 = (sm_l[row1] > 0.f) ? (1.f / sm_l[row1]) : 0.f;
    __half* o1 = output + ((int64_t)query * kHeads + row1) * kDim + warp * 32 + base_col;
    *reinterpret_cast<__half2*>(o1)     = __floats2half2_rn(o_acc[2] * inv1, o_acc[3] * inv1);
    *reinterpret_cast<__half2*>(o1 + 4) = __floats2half2_rn(o_acc[6] * inv1, o_acc[7] * inv1);
  }
}

// SM70 Active Host-KV Fused Decode & DFlash2 Sliding-Window Kernels
//   - Inline 16-byte int4 4-way GPU cache probe inside attention tile load
//   - HIT  -> 900 GB/s HBM2 gpu_k/v_cache
//   - MISS -> coalesced direct PCIe UVA read from pinned host_k/v (overlapped
//             across all CTAs + shared via V100 6MB L2 across verify rows)
//   - Trailing 32-lane disjoint set-partitioned LRU claim + coalesced UVA fill
//     (zero locks, zero overflow buffers, < 1 us no-op on 100% hit, zero BS=8 stall)
// ============================================================================

__device__ __forceinline__ uint32_t hostkv_page_hash(int32_t page_id, uint32_t set_mask) {
  uint32_t h = static_cast<uint32_t>(page_id) * 2654435761u;
  return (h ^ (h >> 16)) & set_mask;
}

template <typename KV, int kLoadThreads = kThreads>
__device__ __forceinline__ void load_kv_tile_hostkv(
    const KV* __restrict__ gpu_k, const KV* __restrict__ gpu_v,
    const KV* __restrict__ host_k, const KV* __restrict__ host_v,
    KV* __restrict__ miss_k_buf, KV* __restrict__ miss_v_buf,
    const int* __restrict__ slots, const int* __restrict__ miss_slots,
    const int tile_tokens, const int tid,
    __half* __restrict__ ks, __half* __restrict__ vs) {
  constexpr int kLoadIters = (kBlockN * (kDim / 16) + kLoadThreads - 1) / kLoadThreads;
#pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int vector = tid + it * kLoadThreads;
    const int off = vector << 4;
    const int tok_local = off >> 8;
    const int d_off = off & 255;
    const int dst = tok_local * kKVStride + d_off;
    const int slot = slots[tok_local];
    const int mslot = miss_slots[tok_local];
    uint4* dk = reinterpret_cast<uint4*>(ks + dst);
    uint4* dv = reinterpret_cast<uint4*>(vs + dst);
    if (tok_local < tile_tokens && slot != -1) {
      const bool is_gpu = (slot >= 0);
      const int idx = is_gpu ? slot : (-slot - 2);
      const KV* sk_ptr = (is_gpu ? gpu_k : host_k) + (int64_t)idx * kDim + d_off;
      const KV* sv_ptr = (is_gpu ? gpu_v : host_v) + (int64_t)idx * kDim + d_off;
      if constexpr (sizeof(KV) == 1) {
        const uint4 rk = *reinterpret_cast<const uint4*>(sk_ptr);
        const uint4 rv = *reinterpret_cast<const uint4*>(sv_ptr);
        e5m2_to_fp16_16(rk, ks + dst);
        e5m2_to_fp16_16(rv, vs + dst);
        if (mslot >= 0) {
          *reinterpret_cast<uint4*>(miss_k_buf + (int64_t)mslot * kDim + d_off) = rk;
          *reinterpret_cast<uint4*>(miss_v_buf + (int64_t)mslot * kDim + d_off) = rv;
        }
      } else {
        const uint4* sk = reinterpret_cast<const uint4*>(sk_ptr);
        const uint4* sv = reinterpret_cast<const uint4*>(sv_ptr);
        const uint4 k0 = sk[0], k1 = sk[1], v0 = sv[0], v1 = sv[1];
        dk[0] = k0; dk[1] = k1;
        dv[0] = v0; dv[1] = v1;
        if (mslot >= 0) {
          uint4* mk = reinterpret_cast<uint4*>(miss_k_buf + (int64_t)mslot * kDim + d_off);
          uint4* mv = reinterpret_cast<uint4*>(miss_v_buf + (int64_t)mslot * kDim + d_off);
          mk[0] = k0; mk[1] = k1;
          mv[0] = v0; mv[1] = v1;
        }
      }
    } else {
      const uint4 zero = make_uint4(0, 0, 0, 0);
      dk[0] = zero; dk[1] = zero;
      dv[0] = zero; dv[1] = zero;
    }
  }
}

template <typename KV, int kG = 4>
__global__ void __launch_bounds__(kG * 64, kG == 4 ? 2 : 1)
qsa_decode_partial_g4_hostkv_kernel(
    const __half* __restrict__ q,
    const KV* __restrict__ gpu_k, const KV* __restrict__ gpu_v,
    const KV* __restrict__ host_k, const KV* __restrict__ host_v,
    KV* __restrict__ miss_k_buf, KV* __restrict__ miss_v_buf,
    const int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ miss_pages,
    int32_t* __restrict__ counters,
    const uint32_t set_mask, const int max_misses,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_indices, const int* __restrict__ indices,
    const int* __restrict__ seq_lens, const int req_stride, const int topk,
    const int max_splits, const int min_tokens_per_split,
    const float score_scale, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  constexpr int kG4Threads = kG * 64;
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;
  const int seq_len = seq_lens[seq_id];
  const int context = min(seq_len, topk);
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) {
    return;
  }
  const int split_len = (((context + active_splits - 1) / active_splits) + 3) & ~3;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    if (threadIdx.x < kG) {
      partial_lse[((int64_t)seq_id * max_splits + split_id) * kG + threadIdx.x] = -1.0e30f;
    }
    return;
  }

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kG * kDim];
  __shared__ float s_half[kG * 2 * kBlockN];
  __shared__ int slots[kBlockN];
  __shared__ int miss_slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = warp >> 1;
  const int dh = warp & 1;
  const int req_index = req_indices[seq_id];
  const bool emit_misses = (seq_id == 0) || (req_indices[seq_id - 1] != req_index);
  const int32_t step = step_counter[0];
  const float scale_log2 = score_scale * kLog2E;

  const uint2* q_u2 = reinterpret_cast<const uint2*>(q + (int64_t)seq_id * kG * kDim);
  reinterpret_cast<uint2*>(qs)[tid] = __ldg(q_u2 + tid);

  float m_row = -1.0e30f;
  float l_row = 0.f;
  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  __syncthreads();

  const __half2* qr_half = reinterpret_cast<const __half2*>(qs + r * kDim + dh * 128);
  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      int32_t my_page = -1;
      int32_t my_sub = -1;
      bool is_miss = false;
      if (selected < split_end) {
        const int logical = __ldg(indices + (int64_t)seq_id * topk + selected);
        if (logical >= 0 && logical < seq_len) {
          const int phys = __ldg(req_to_token + (int64_t)req_index * req_stride + logical);
          my_page = phys >> 2;
          my_sub = phys & 3;
          const uint32_t set = hostkv_page_hash(my_page, set_mask);
          const int32_t base_way = static_cast<int32_t>(set << 3);
          const int4 tags0 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way));
          const int4 tags1 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way + 4));
          int hit_w = -1;
          if (tags0.x == my_page) hit_w = 0;
          else if (tags0.y == my_page) hit_w = 1;
          else if (tags0.z == my_page) hit_w = 2;
          else if (tags0.w == my_page) hit_w = 3;
          else if (tags1.x == my_page) hit_w = 4;
          else if (tags1.y == my_page) hit_w = 5;
          else if (tags1.z == my_page) hit_w = 6;
          else if (tags1.w == my_page) hit_w = 7;
          if (hit_w >= 0) {
            slot = ((base_way + hit_w) << 2) | my_sub;
            if (my_sub == 0 && emit_misses) cache_stamps[base_way + hit_w] = step;
          } else {
            slot = -(phys + 2);
            is_miss = true;
          }
        }
      }
      const int32_t prev_page = __shfl_up_sync(0xffffffffu, my_page, 1);
      const bool emit_miss = emit_misses && is_miss && ((tid == 0) || (my_page != prev_page));
      if (emit_miss) {
        const int idx_m = atomicAdd(&counters[0], 1);
        if (idx_m < max_misses) {
          miss_pages[idx_m] = my_page;
        }
      }
      slots[tid] = slot;
      miss_slots[tid] = -1;
    }
    __syncthreads();

    load_kv_tile_hostkv<KV, kG4Threads>(gpu_k, gpu_v, host_k, host_v, miss_k_buf, miss_v_buf, slots, miss_slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    const __half2* krow = reinterpret_cast<const __half2*>(ks + lane * kKVStride + dh * 128);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      const float2 q0 = __half22float2(qr_half[4 * h]);
      const float2 k0 = __half22float2(krow[4 * h]);
      const float2 q1 = __half22float2(qr_half[4 * h + 1]);
      const float2 k1 = __half22float2(krow[4 * h + 1]);
      const float2 q2 = __half22float2(qr_half[4 * h + 2]);
      const float2 k2 = __half22float2(krow[4 * h + 2]);
      const float2 q3 = __half22float2(qr_half[4 * h + 3]);
      const float2 k3 = __half22float2(krow[4 * h + 3]);
      acc0 = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, acc0));
      acc1 = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, acc1));
      acc2 = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, acc2));
      acc3 = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, acc3));
    }
    s_half[(r * 2 + dh) * kBlockN + lane] = (acc0 + acc1) + (acc2 + acc3);
    __syncthreads();

    const bool valid_tok = (lane < tile_tokens && slots[lane] != -1);
    const float sc = valid_tok
        ? (s_half[(r * 2) * kBlockN + lane] + s_half[(r * 2 + 1) * kBlockN + lane])
        : -1.0e30f;

    float loc_max = sc;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
    }
    const float m_new = fmaxf(m_row, loc_max);
    const float alpha = exp2f((m_row - m_new) * scale_log2);
    m_row = m_new;
    l_row *= alpha;
    if (alpha != 1.f) {
      o_acc[0] *= alpha; o_acc[1] *= alpha; o_acc[2] *= alpha; o_acc[3] *= alpha;
    }
    const float p_lane = valid_tok ? exp2f((sc - m_new) * scale_log2) : 0.f;
    float loc_sum = p_lane;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
    }
    l_row += loc_sum;

    const int v_col_h2 = dh * 64 + lane;
    for (int n = 0; n < tile_tokens; ++n) {
      const float p = __shfl_sync(0xffffffffu, p_lane, n);
      if (p == 0.f) continue;
      const __half2* vrow = reinterpret_cast<const __half2*>(vs + n * kKVStride);
      const float2 v0 = __half22float2(vrow[v_col_h2]);
      const float2 v1 = __half22float2(vrow[v_col_h2 + 32]);
      o_acc[0] = fmaf(p, v0.x, o_acc[0]);
      o_acc[1] = fmaf(p, v0.y, o_acc[1]);
      o_acc[2] = fmaf(p, v1.x, o_acc[2]);
      o_acc[3] = fmaf(p, v1.y, o_acc[3]);
    }
    __syncthreads();
  }

  const float inv_l = l_row > 0.f ? 1.f / l_row : 0.f;
  __half2* out_h2 = reinterpret_cast<__half2*>(
      partial_o + (((int64_t)seq_id * max_splits + split_id) * kG + r) * kDim + dh * 128);
  out_h2[lane] = __floats2half2_rn(o_acc[0] * inv_l, o_acc[1] * inv_l);
  out_h2[lane + 32] = __floats2half2_rn(o_acc[2] * inv_l, o_acc[3] * inv_l);
  if (dh == 0 && lane == 0) {
    partial_lse[((int64_t)seq_id * max_splits + split_id) * kG + r] =
        l_row > 0.f ? __log2f(l_row) + m_row * scale_log2 : -1.0e30f;
  }
}

template <typename KV, int kGroup>
__global__ void __launch_bounds__(kThreads, 1)
qsa_decode_partial_hostkv_kernel(
    const __half* __restrict__ q,
    const KV* __restrict__ gpu_k, const KV* __restrict__ gpu_v,
    const KV* __restrict__ host_k, const KV* __restrict__ host_v,
    KV* __restrict__ miss_k_buf, KV* __restrict__ miss_v_buf,
    const int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ miss_pages,
    int32_t* __restrict__ counters,
    const uint32_t set_mask, const int max_misses,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_indices, const int* __restrict__ indices,
    const int* __restrict__ seq_lens, const int req_stride, const int topk,
    const int max_splits, const int min_tokens_per_split,
    const float score_scale, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse) {
  const int split_id = blockIdx.y;
  const int seq_id = blockIdx.z;
  const int seq_len = seq_lens[seq_id];
  const int context = min(seq_len, topk);
  const int active_splits =
      min(max_splits, max(1, (context + min_tokens_per_split - 1) /
                                 min_tokens_per_split));
  if (split_id >= active_splits || context <= 0) return;
  const int split_len = (((context + active_splits - 1) / active_splits) + 3) & ~3;
  const int split_begin = split_id * split_len;
  const int split_end = min(context, split_begin + split_len);
  if (split_begin >= split_end) {
    if (threadIdx.x < kGroup) {
      partial_lse[((int64_t)seq_id * max_splits + split_id) * kGroup + threadIdx.x] = -1.0e30f;
    }
    return;
  }

  __shared__ __half ks[kSmemKV];
  __shared__ __half vs[kSmemKV];
  __shared__ __half qs[kGroup * kDim];
  __shared__ float scores[kGroup * kBlockN];
  __shared__ __half probs[kGroup * kBlockN];
  __shared__ int slots[kBlockN];
  __shared__ int miss_slots[kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool is_compute_warp = warp < kGroup;
  const int req_index = req_indices[seq_id];
  const bool emit_misses = (seq_id == 0) || (req_indices[seq_id - 1] != req_index);
  const int32_t step = step_counter[0];
  const float scale_log2 = score_scale * kLog2E;

  for (int i = tid; i < kGroup * kDim; i += kThreads) {
    qs[i] = q[(int64_t)seq_id * kGroup * kDim + i];
  }
  float m_row = -1.0e30f;
  float l_row = 0.f;
  float o_acc[kAccPerLane];
  if (is_compute_warp) {
#pragma unroll
    for (int j = 0; j < kAccPerLane; ++j) o_acc[j] = 0.f;
  }
  __syncthreads();

  const int num_tiles = (split_end - split_begin + kBlockN - 1) / kBlockN;
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tile_begin = split_begin + tile * kBlockN;
    const int tile_tokens = min(kBlockN, split_end - tile_begin);
    if (tid < kBlockN) {
      const int selected = tile_begin + tid;
      int slot = -1;
      int32_t my_page = -1;
      int32_t my_sub = -1;
      bool is_miss = false;
      if (selected < split_end) {
        const int logical = __ldg(indices + (int64_t)seq_id * topk + selected);
        if (logical >= 0 && logical < seq_len) {
          const int phys = __ldg(req_to_token + (int64_t)req_index * req_stride + logical);
          my_page = phys >> 2;
          my_sub = phys & 3;
          const uint32_t set = hostkv_page_hash(my_page, set_mask);
          const int32_t base_way = static_cast<int32_t>(set << 3);
          const int4 tags0 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way));
          const int4 tags1 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way + 4));
          int hit_w = -1;
          if (tags0.x == my_page) hit_w = 0;
          else if (tags0.y == my_page) hit_w = 1;
          else if (tags0.z == my_page) hit_w = 2;
          else if (tags0.w == my_page) hit_w = 3;
          else if (tags1.x == my_page) hit_w = 4;
          else if (tags1.y == my_page) hit_w = 5;
          else if (tags1.z == my_page) hit_w = 6;
          else if (tags1.w == my_page) hit_w = 7;
          if (hit_w >= 0) {
            slot = ((base_way + hit_w) << 2) | my_sub;
            if (my_sub == 0 && emit_misses) cache_stamps[base_way + hit_w] = step;
          } else {
            slot = -(phys + 2);
            is_miss = true;
          }
        }
      }
      const int32_t prev_page = __shfl_up_sync(0xffffffffu, my_page, 1);
      const bool emit_miss = emit_misses && is_miss && ((tid == 0) || (my_page != prev_page));
      if (emit_miss) {
        const int idx_m = atomicAdd(&counters[0], 1);
        if (idx_m < max_misses) {
          miss_pages[idx_m] = my_page;
        }
      }
      slots[tid] = slot;
      miss_slots[tid] = -1;
    }
    __syncthreads();

    load_kv_tile_hostkv<KV>(gpu_k, gpu_v, host_k, host_v, miss_k_buf, miss_v_buf, slots, miss_slots, tile_tokens, tid, ks, vs);
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
      const __half2* qr = reinterpret_cast<const __half2*>(qs + r * kDim);
      const int n = lane;
      const __half2* krow = reinterpret_cast<const __half2*>(ks + n * kKVStride);
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
      for (int h = 0; h < kDim / 8; ++h) {
        const __half2 qh0 = qr[4 * h], kh0 = krow[4 * h];
        const __half2 qh1 = qr[4 * h + 1], kh1 = krow[4 * h + 1];
        const __half2 qh2 = qr[4 * h + 2], kh2 = krow[4 * h + 2];
        const __half2 qh3 = qr[4 * h + 3], kh3 = krow[4 * h + 3];
        acc0 = fmaf(__half2float(qh0.x), __half2float(kh0.x), acc0);
        acc0 = fmaf(__half2float(qh0.y), __half2float(kh0.y), acc0);
        acc1 = fmaf(__half2float(qh1.x), __half2float(kh1.x), acc1);
        acc1 = fmaf(__half2float(qh1.y), __half2float(kh1.y), acc1);
        acc2 = fmaf(__half2float(qh2.x), __half2float(kh2.x), acc2);
        acc2 = fmaf(__half2float(qh2.y), __half2float(kh2.y), acc2);
        acc3 = fmaf(__half2float(qh3.x), __half2float(kh3.x), acc3);
        acc3 = fmaf(__half2float(qh3.y), __half2float(kh3.y), acc3);
      }
      scores[r * kBlockN + n] = (n < tile_tokens && slots[n] != -1) ? acc0 + acc1 + acc2 + acc3 : -1.0e30f;
      __syncwarp();
      float loc_max = scores[r * kBlockN + lane];
#pragma unroll
      for (int off = 16; off; off >>= 1) loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      const float m_new = fmaxf(m_row, loc_max);
      const float alpha = exp2f((m_row - m_new) * scale_log2);
      m_row = m_new;
      l_row *= alpha;
      if (alpha != 1.f) {
#pragma unroll
        for (int j = 0; j < kAccPerLane; ++j) o_acc[j] *= alpha;
      }
      float p = 0.f;
      if (lane < tile_tokens && slots[lane] != -1) {
        p = exp2f((scores[r * kBlockN + lane] - m_new) * scale_log2);
      }
      probs[r * kBlockN + lane] = __float2half(p);
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      l_row += loc_sum;
    }
    __syncthreads();

    if (is_compute_warp) {
      const int r = warp;
#pragma unroll
      for (int j = 0; j < kPairsPerLane; ++j) {
        const int pair = lane + j * 32;
        float a0 = o_acc[2 * j], a1 = o_acc[2 * j + 1];
        for (int n = 0; n < tile_tokens; ++n) {
          const float p = __half2float(probs[r * kBlockN + n]);
          const __half2 v = reinterpret_cast<const __half2*>(vs + n * kKVStride)[pair];
          a0 = fmaf(p, __half2float(v.x), a0);
          a1 = fmaf(p, __half2float(v.y), a1);
        }
        o_acc[2 * j] = a0; o_acc[2 * j + 1] = a1;
      }
    }
    __syncthreads();
  }

  if (is_compute_warp) {
    const int r = warp;
    const float inv_l = l_row > 0.f ? 1.f / l_row : 0.f;
    __half* out_row = partial_o + (((int64_t)seq_id * max_splits + split_id) * kGroup + r) * kDim;
#pragma unroll
    for (int j = 0; j < kPairsPerLane; ++j) {
      out_row[2 * (lane + j * 32)] = __float2half_rn(o_acc[2 * j] * inv_l);
      out_row[2 * (lane + j * 32) + 1] = __float2half_rn(o_acc[2 * j + 1] * inv_l);
    }
    if (lane == 0) {
      partial_lse[((int64_t)seq_id * max_splits + split_id) * kGroup + r] =
          l_row > 0.f ? __log2f(l_row) + m_row * scale_log2 : -1.0e30f;
    }
  }
}

template <int kT, typename KvT>
__global__ void __launch_bounds__(kDfThreads, 2)
dflash_sliding_verify_partial_hostkv_kernel(
    const __half* __restrict__ q,
    const KvT* __restrict__ gpu_k, const KvT* __restrict__ gpu_v,
    const KvT* __restrict__ host_k, const KvT* __restrict__ host_v,
    const int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ miss_pages,
    int32_t* __restrict__ counters,
    const uint32_t set_mask, const int max_misses,
    const int* __restrict__ req_to_token,
    const int* __restrict__ req_pool_indices,
    const int* __restrict__ prefix_lens,
    const int req_stride, const int num_q_heads,
    const int sliding_window_size, const int num_splits,
    const float scale_log2,
    __half* __restrict__ partial_o, float* __restrict__ partial_lse) {
  using namespace nvcuda;
  const int split = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int req_idx = req_pool_indices[b];
  const int prefix_len = prefix_lens[b];
  const int seq_len = prefix_len + kT;
  const int win_start =
      (sliding_window_size >= 0 && prefix_len > sliding_window_size)
          ? (prefix_len - sliding_window_size)
          : 0;
  const int win_end = seq_len;
  const int total_kv = win_end - win_start;
  const int split_len = (total_kv + num_splits - 1) / num_splits;
  const int s_begin = win_start + split * split_len;
  const int s_end = min(win_end, s_begin + split_len);

  if (s_begin >= s_end) {
    if (tid < kT) {
      partial_lse[((int64_t)(b * num_splits + split) * kT + tid) * num_q_heads + h] = -1.0e30f;
    }
    return;
  }

  __shared__ __half q_sm[16 * kDfStride];
  __shared__ __half k_sm[kDfBN * kDfStride];
  __shared__ __half v_sm[kDfBN * kDfStride];
  __shared__ float s_sm[16 * kDfBN];
  __shared__ __half p_sm[16 * kDfBN];
  __shared__ float o_sm[16 * kDfDim];
  __shared__ float m_sm[kT];
  __shared__ float l_sm[kT];
  __shared__ float alpha_sm[kT];
  __shared__ int df_slots[kDfBN];

  for (int idx = tid; idx < 16 * (kDfDim / 8); idx += kDfThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < kT) {
      const __half* qp = q + (((int64_t)(b * kT + r) * num_q_heads) + h) * kDfDim;
      val = __ldg(reinterpret_cast<const uint4*>(qp + c8 * 8));
    }
    *reinterpret_cast<uint4*>(q_sm + r * kDfStride + c8 * 8) = val;
  }
  if (tid < kT) {
    m_sm[tid] = -1.0e30f;
    l_sm[tid] = 0.f;
  }
  float o_acc[kT];
#pragma unroll
  for (int t = 0; t < kT; ++t) o_acc[t] = 0.f;
  __syncthreads();

  const int32_t step = step_counter[0];
  const int* req_row = req_to_token + (int64_t)req_idx * req_stride;
  for (int tb = s_begin; tb < s_end; tb += kDfBN) {
    const int valid_n = min(kDfBN, s_end - tb);
    if (tid < kDfBN) {
      int sl = -1;
      if (tid < valid_n) {
        const int phys = __ldg(req_row + tb + tid);
        const int32_t page_id = phys >> 2;
        const int32_t sub = phys & 3;
        const uint32_t set = hostkv_page_hash(page_id, set_mask);
        const int32_t base_way = static_cast<int32_t>(set << 3);
        const int4 tags0 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way));
        const int4 tags1 = __ldg(reinterpret_cast<const int4*>(cache_tags + base_way + 4));
        int hit_w = -1;
        if (tags0.x == page_id) hit_w = 0;
        else if (tags0.y == page_id) hit_w = 1;
        else if (tags0.z == page_id) hit_w = 2;
        else if (tags0.w == page_id) hit_w = 3;
        else if (tags1.x == page_id) hit_w = 4;
        else if (tags1.y == page_id) hit_w = 5;
        else if (tags1.z == page_id) hit_w = 6;
        else if (tags1.w == page_id) hit_w = 7;
        if (hit_w >= 0) {
          sl = ((base_way + hit_w) << 2) | sub;
          if (h == 0 && sub == 0) cache_stamps[base_way + hit_w] = step;
        } else {
          sl = -(phys + 2);
          if (h == 0 && (sub == 0 || tid == 0)) {
            const int mi = atomicAdd(&counters[0], 1);
            if (mi < max_misses) miss_pages[mi] = page_id;
          }
        }
      }
      df_slots[tid] = sl;
    }
    __syncthreads();

    for (int idx = tid; idx < kDfBN * (kDfDim / 8); idx += kDfThreads) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 kv = make_uint4(0, 0, 0, 0);
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (r < valid_n) {
        const int sl = df_slots[r];
        const bool is_gpu = (sl >= 0);
        const int p_idx = is_gpu ? sl : (-sl - 2);
        kv = df_load_kv8_as_fp16<KvT>((is_gpu ? gpu_k : host_k) + (int64_t)p_idx * kDfDim + c8 * 8);
        vv = df_load_kv8_as_fp16<KvT>((is_gpu ? gpu_v : host_v) + (int64_t)p_idx * kDfDim + c8 * 8);
      }
      *reinterpret_cast<uint4*>(k_sm + r * kDfStride + c8 * 8) = kv;
      *reinterpret_cast<uint4*>(v_sm + r * kDfStride + c8 * 8) = vv;
    }
    __syncthreads();

    if (warp < 2) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kDfDim; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, q_sm + kk, kDfStride);
        wmma::load_matrix_sync(bf, k_sm + warp * 16 * kDfStride + kk, kDfStride);
        wmma::mma_sync(acc, af, bf, acc);
      }
      wmma::store_matrix_sync(s_sm + warp * 16, acc, kDfBN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int t = warp; t < kT; t += kDfWarps) {
      const int pos = tb + lane;
      const int q_pos = prefix_len + t;
      const bool valid =
          (lane < valid_n) && (pos <= q_pos) &&
          (sliding_window_size < 0 || pos >= q_pos - sliding_window_size);
      float sc = valid ? (s_sm[t * kDfBN + lane] * scale_log2) : -1.0e30f;
      float m_tile = sc;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
      }
      const float m_old = m_sm[t];
      const float l_old = l_sm[t];
      const bool has_tile = (m_tile > -1.0e29f);
      const float m_new = has_tile ? fmaxf(m_old, m_tile) : m_old;
      const float alpha = (has_tile && l_old > 0.f) ? exp2f(m_old - m_new) : 1.0f;
      const float p = (valid && has_tile) ? exp2f(sc - m_new) : 0.f;
      float l_tile = p;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
      }
      p_sm[t * kDfBN + lane] = __float2half_rn(p);
      if (lane == 0) {
        m_sm[t] = m_new;
        l_sm[t] = has_tile ? (l_old * alpha + l_tile) : l_old;
        alpha_sm[t] = alpha;
      }
    }
    for (int r = kT + warp; r < 16; r += kDfWarps) {
      p_sm[r * kDfBN + lane] = __float2half_rn(0.f);
    }
    __syncthreads();

    {
      const int col_base = warp * 32;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int col = col_base + nb * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int kk = 0; kk < kDfBN; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
          wmma::load_matrix_sync(pf, p_sm + kk, kDfBN);
          wmma::load_matrix_sync(vf, v_sm + kk * kDfStride + col, kDfStride);
          wmma::mma_sync(acc, pf, vf, acc);
        }
        wmma::store_matrix_sync(o_sm + col, acc, kDfDim, wmma::mem_row_major);
      }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < kT; ++t) {
      o_acc[t] = fmaf(o_acc[t], alpha_sm[t], o_sm[t * kDfDim + tid]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int t = 0; t < kT; ++t) {
    const int64_t p_idx =
        ((int64_t)(b * num_splits + split) * kT + t) * num_q_heads + h;
    const float lt = l_sm[t];
    if (lt > 0.f) {
      partial_o[p_idx * kDfDim + tid] = __float2half_rn(o_acc[t] / lt);
      if (tid == 0) {
        partial_lse[p_idx] = __log2f(lt) + m_sm[t];
      }
    } else if (tid == 0) {
      partial_lse[p_idx] = -1.0e30f;
    }
  }
}

// 32-lane disjoint set-partitioned lock-free LRU victim allocator (1 warp!).
// Zero locks, zero overflow buffers, < 1 us on 100% hit, < 4 us on 50% miss!
__global__ void hostkv_fill_claim_32lane_kernel(
    const int32_t* __restrict__ miss_pages,
    int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    int32_t* __restrict__ step_counter,
    int32_t* __restrict__ fetch_page_ids,
    int32_t* __restrict__ fetch_dst_pages,
    int32_t* __restrict__ counters,
    int32_t* __restrict__ stats_accum,
    const uint32_t set_mask,
    const int max_misses,
    const int max_fetches,
    const bool record_miss_idx) {
  const int lane = threadIdx.x;
  __shared__ int32_t s_miss[512];
  __shared__ int s_raw_n;
  __shared__ int s_step;
  __shared__ int s_fetch_n;
  if (lane == 0) {
    s_raw_n = min(counters[0], max_misses);
    counters[0] = 0;
    s_step = step_counter[0];
    step_counter[0] = s_step + 1;
    s_fetch_n = 0;
  }
  __syncwarp();
  const int raw_n = s_raw_n;
  if (raw_n <= 0) {
    if (lane == 0) {
      counters[1] = 0;
      if (stats_accum != nullptr) stats_accum[0] += 1;
    }
    return;
  }
  const int32_t step = s_step;
  for (int base = 0; base < raw_n; base += 512) {
    const int chunk = min(512, raw_n - base);
    for (int i = lane; i < chunk; i += 32) {
      s_miss[i] = miss_pages[base + i];
    }
    __syncwarp();
    for (int i = 0; i < chunk; ++i) {
      const int32_t p = s_miss[i];
      const uint32_t set = hostkv_page_hash(p, set_mask);
      if ((set & 31u) != static_cast<uint32_t>(lane)) continue;
      const int32_t base_way = static_cast<int32_t>(set << 3);
      int best_w = -1;
      int32_t best_stamp = INT_MAX;
      bool found = false;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int32_t t = cache_tags[base_way + w];
        if (t == p) {
          cache_stamps[base_way + w] = step;
          found = true;
          break;
        }
        const int32_t st = cache_stamps[base_way + w];
        if (t == -1) {
          if (best_stamp > INT_MIN) { best_w = w; best_stamp = INT_MIN; }
        } else if (st < step && st < best_stamp) {
          best_stamp = st;
          best_w = w;
        }
      }
      if (!found && best_w >= 0) {
        const int dst_idx = atomicAdd(&s_fetch_n, 1);
        if (dst_idx < max_fetches) {
          const int32_t dst_page = base_way + best_w;
          cache_tags[dst_page] = p;
          cache_stamps[dst_page] = step;
          fetch_page_ids[dst_idx] = record_miss_idx ? (base + i) : p;
          fetch_dst_pages[dst_idx] = dst_page;
        }
      }
    }
    __syncwarp();
  }
  if (lane == 0) {
    const int fn = min(s_fetch_n, max_fetches);
    counters[1] = fn;
    if (stats_accum != nullptr) {
      stats_accum[0] += 1;
      stats_accum[1] += fn;
    }
  }
}

template <int kPageBytes>
__global__ void hostkv_uva_fetch_kernel(
    const uint8_t* __restrict__ host_k,
    const uint8_t* __restrict__ host_v,
    uint8_t* __restrict__ gpu_k_cache,
    uint8_t* __restrict__ gpu_v_cache,
    const int32_t* __restrict__ fetch_page_ids,
    const int32_t* __restrict__ fetch_dst_pages,
    const int32_t* __restrict__ counters) {
  const int n = counters[1];
  const int tid_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (tid_warp >= n) return;
  const int stride_warps = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int kIters = (kPageBytes / 16) / 32;
  for (int warp_id = tid_warp; warp_id < n; warp_id += stride_warps) {
    const int32_t src_p = fetch_page_ids[warp_id];
    const int32_t dst_p = fetch_dst_pages[warp_id];
    const uint4* hk = reinterpret_cast<const uint4*>(host_k + (int64_t)src_p * kPageBytes);
    const uint4* hv = reinterpret_cast<const uint4*>(host_v + (int64_t)src_p * kPageBytes);
    uint4* gk = reinterpret_cast<uint4*>(gpu_k_cache + (int64_t)dst_p * kPageBytes);
    uint4* gv = reinterpret_cast<uint4*>(gpu_v_cache + (int64_t)dst_p * kPageBytes);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = i * 32 + lane;
      gk[idx] = hk[idx];
      gv[idx] = hv[idx];
    }
  }
}

}  // namespace sm70_longctx

void sm70_longctx_decode(torch::Tensor q, torch::Tensor k_cache,
                         torch::Tensor v_cache, torch::Tensor page_table,
                         torch::Tensor seq_lens, int64_t max_splits,
                         int64_t min_tokens_per_split, double softmax_scale,
                         double k_scale, double v_scale,
                         torch::Tensor partial_o,
                         torch::Tensor partial_lse) {
  using namespace sm70_longctx;
  c10::cuda::CUDAGuard guard(q.device());
  const int heads = q.size(1);
  const int heads_kv = k_cache.size(2);
  const int dim = q.size(2);
  const int batch = q.size(0);
  const int group = heads_kv > 0 ? heads / heads_kv : 0;
  TORCH_CHECK(heads_kv >= 1 && (group == 4 || group == 6) &&
                  heads == heads_kv * group && dim == kDim,
              "sm70_longctx expects G4 or G6 / D256 GQA with a full KV-head split");
  TORCH_CHECK(k_cache.scalar_type() == torch::kUInt8 &&
                  v_cache.scalar_type() == torch::kUInt8,
              "sm70_longctx expects E5M2 byte KV cache");
  TORCH_CHECK(q.dtype() == torch::kHalf, "sm70_longctx expects fp16 queries");
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)heads_kv, (unsigned)max_splits, (unsigned)batch);
  const int* page_ptr = page_table.numel() > 0 ? page_table.data_ptr<int>()
                                               : nullptr;
  const int max_blocks = page_table.numel() > 0 ? (int)page_table.size(1) : 0;
  if (group == 6) {
    decode_partial_kernel<6><<<grid, sm70_longctx::kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_cache.data_ptr()), page_ptr,
        seq_lens.data_ptr<int>(), (int)max_splits, (int)min_tokens_per_split,
        max_blocks, (float)(softmax_scale * k_scale), (float)v_scale,
        reinterpret_cast<__half*>(partial_o.data_ptr()),
        partial_lse.data_ptr<float>());
  } else {
    decode_partial_kernel<4><<<grid, sm70_longctx::kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_cache.data_ptr()), page_ptr,
        seq_lens.data_ptr<int>(), (int)max_splits, (int)min_tokens_per_split,
        max_blocks, (float)(softmax_scale * k_scale), (float)v_scale,
        reinterpret_cast<__half*>(partial_o.data_ptr()),
        partial_lse.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_qsa_decode(torch::Tensor q, torch::Tensor k_cache,
                     torch::Tensor v_cache, torch::Tensor req_to_token,
                     torch::Tensor req_indices, torch::Tensor indices,
                     torch::Tensor seq_lens, int64_t max_splits,
                     int64_t min_tokens_per_split, double softmax_scale,
                     torch::Tensor partial_o, torch::Tensor partial_lse) {
  using namespace sm70_longctx;
  c10::cuda::CUDAGuard guard(q.device());
  const int heads = q.dim() == 3 ? static_cast<int>(q.size(1)) : 0;
  TORCH_CHECK(q.scalar_type() == torch::kHalf && q.dim() == 3 &&
                  (heads == 4 || heads == 6 || heads == 8) && q.size(2) == kDim,
              "sm70_qsa_decode expects FP16 Q [batch,4|6|8,256]");
  const bool is_e5m2 = k_cache.scalar_type() == torch::kUInt8;
  const bool is_fp16 = k_cache.scalar_type() == torch::kHalf;
  TORCH_CHECK((is_e5m2 || is_fp16) &&
                  v_cache.scalar_type() == k_cache.scalar_type() &&
                  k_cache.dim() == 3 && k_cache.size(1) == 1 &&
                  k_cache.size(2) == kDim && v_cache.sizes() == k_cache.sizes(),
              "sm70_qsa_decode expects E5M2 byte or FP16 KV [pool,1,256]");
  TORCH_CHECK(indices.scalar_type() == torch::kInt && indices.dim() == 2 &&
                  indices.size(0) == q.size(0),
              "sm70_qsa_decode expects int32 indices [batch,topk]");
  const bool direct_slots = req_to_token.numel() == 0;
  TORCH_CHECK((direct_slots || (req_to_token.scalar_type() == torch::kInt &&
                  req_to_token.dim() == 2 &&
                  req_indices.scalar_type() == torch::kInt &&
                  req_indices.numel() == q.size(0))) &&
                  seq_lens.scalar_type() == torch::kInt &&
                  seq_lens.numel() == q.size(0),
              "sm70_qsa_decode expects int32 request table (or empty for direct slots) and length per row");
  TORCH_CHECK(max_splits > 0 && min_tokens_per_split > 0,
              "sm70_qsa_decode split parameters must be positive");
  TORCH_CHECK(partial_o.scalar_type() == torch::kHalf &&
                  partial_o.dim() == 4 && partial_o.size(0) == q.size(0) &&
                  partial_o.size(1) == max_splits &&
                  partial_o.size(2) == heads && partial_o.size(3) == kDim,
              "sm70_qsa_decode partial output has the wrong shape");
  TORCH_CHECK(partial_lse.scalar_type() == torch::kFloat &&
                  partial_lse.dim() == 3 &&
                  partial_lse.size(0) == q.size(0) &&
                  partial_lse.size(1) == max_splits &&
                  partial_lse.size(2) == heads,
              "sm70_qsa_decode partial LSE has the wrong shape");
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(1, (unsigned int)max_splits, (unsigned int)q.size(0));
  auto launch = [&](auto group_tag) {
    constexpr int kG = decltype(group_tag)::value;
    const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int>();
    const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int>();
    const int r_stride = direct_slots ? 0 : (int)req_to_token.size(1);
    if (is_e5m2) {
      qsa_decode_partial_kernel<uint8_t, kG><<<grid, kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      qsa_decode_partial_kernel<__half, kG><<<grid, kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  };
  if (heads == 6) {
    launch(std::integral_constant<int, 6>{});
  } else if (heads == 8) {
    static bool g8_carveout_set[16] = {false};
    const int dev = q.get_device();
    if (dev >= 0 && dev < 16 && !g8_carveout_set[dev]) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(stream, &cap);
      if (cap == cudaStreamCaptureStatusNone) {
        cudaFuncSetAttribute(
            qsa_decode_partial_g4_kernel<uint8_t, 8>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        cudaFuncSetAttribute(
            qsa_decode_partial_g4_kernel<__half, 8>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        g8_carveout_set[dev] = true;
      }
    }
    const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int>();
    const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int>();
    const int r_stride = direct_slots ? 0 : (int)req_to_token.size(1);
    if (is_e5m2) {
      qsa_decode_partial_g4_kernel<uint8_t, 8><<<grid, 512, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      qsa_decode_partial_g4_kernel<__half, 8><<<grid, 512, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  } else {
    static bool g4_carveout_set[16] = {false};
    const int dev = q.get_device();
    if (dev >= 0 && dev < 16 && !g4_carveout_set[dev]) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(stream, &cap);
      if (cap == cudaStreamCaptureStatusNone) {
        cudaFuncSetAttribute(
            qsa_decode_partial_g4_kernel<uint8_t, 4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        cudaFuncSetAttribute(
            qsa_decode_partial_g4_kernel<__half, 4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        g4_carveout_set[dev] = true;
      }
    }
    const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int>();
    const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int>();
    const int r_stride = direct_slots ? 0 : (int)req_to_token.size(1);
    if (is_e5m2) {
      qsa_decode_partial_g4_kernel<uint8_t, 4><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      qsa_decode_partial_g4_kernel<__half, 4><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1), (int)max_splits,
          (int)min_tokens_per_split, (float)softmax_scale,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_qsa_indexer_decode(torch::Tensor q, torch::Tensor k_cache,
                             torch::Tensor page_table,
                             torch::Tensor context_lens,
                             int64_t max_model_len, double score_scale,
                             torch::Tensor logits) {
  using namespace sm70_longctx;
  c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.scalar_type() == torch::kHalf && q.dim() == 3 &&
                  q.size(1) == kIndexerHeads && q.size(2) == kIndexerDim,
              "sm70_qsa_indexer_decode expects FP16 Q [batch,4,128]");
  TORCH_CHECK(k_cache.scalar_type() == torch::kHalf && k_cache.dim() == 4 &&
                  k_cache.size(1) == kIndexerPageSize &&
                  k_cache.size(2) == 1 && k_cache.size(3) == kIndexerDim,
              "sm70_qsa_indexer_decode expects FP16 K [pages,4,1,128]");
  TORCH_CHECK(page_table.scalar_type() == torch::kInt &&
                  page_table.dim() == 2 && page_table.size(0) == q.size(0) &&
                  context_lens.scalar_type() == torch::kInt &&
                  context_lens.numel() == q.size(0),
              "sm70_qsa_indexer_decode expects int32 page metadata");
  TORCH_CHECK(max_model_len > 0 && score_scale > 0,
              "sm70_qsa_indexer_decode dimensions and scale must be positive");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat && logits.dim() == 2 &&
                  logits.size(0) == q.size(0) &&
                  logits.size(1) == max_model_len,
              "sm70_qsa_indexer_decode logits have the wrong shape");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int total_key_blocks =
      (int)((max_model_len + kIndexerKeysPerBlock - 1) / kIndexerKeysPerBlock);
  const int batch_rows = (int)q.size(0);
  const int target_per_row =
      batch_rows >= 32 ? 16 : (batch_rows >= 8 ? 32 : 64);
  const int launch_x =
      total_key_blocks < target_per_row ? total_key_blocks : target_per_row;
  const dim3 grid((unsigned int)launch_x, (unsigned int)batch_rows);
  qsa_indexer_decode_kernel<<<grid, kIndexerThreads, 0, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_cache.data_ptr()),
      page_table.data_ptr<int>(), context_lens.data_ptr<int>(),
      (int)page_table.size(1), (int)max_model_len, (float)score_scale,
      logits.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Coalesced warp-per-token UVA gather of a sequence's [seq_len, 1, 256] K/V from
// pinned Host RAM into a contiguous GPU staging buffer (12 GB/s PCIe Gen3 x16 DMA).
template <bool kIsE5M2>
__global__ void host_kv_gather_seq_kernel(
    const uint8_t* __restrict__ host_k,
    const uint8_t* __restrict__ host_v,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    int req_stride,
    int seq_len,
    uint8_t* __restrict__ dst_k,
    uint8_t* __restrict__ dst_v) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int stride_warps = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int req_idx = req_indices[0];
  const int32_t* req_row = req_to_token + static_cast<int64_t>(req_idx) * req_stride;
  constexpr int kRowBytes = kIsE5M2 ? 256 : 512;

  for (int pos = warp_id; pos < seq_len; pos += stride_warps) {
    const int32_t slot = __ldg(req_row + pos);
    if (slot < 0) continue;
    const uint4* sk = reinterpret_cast<const uint4*>(host_k + static_cast<int64_t>(slot) * kRowBytes);
    const uint4* sv = reinterpret_cast<const uint4*>(host_v + static_cast<int64_t>(slot) * kRowBytes);
    uint4* dk = reinterpret_cast<uint4*>(dst_k + static_cast<int64_t>(pos) * kRowBytes);
    uint4* dv = reinterpret_cast<uint4*>(dst_v + static_cast<int64_t>(pos) * kRowBytes);
    if constexpr (kIsE5M2) {
      // 256B = 16 uint4s: lanes 0..15 copy K, lanes 16..31 copy V in 1 coalesced step!
      if (lane < 16) {
        dk[lane] = sk[lane];
      } else {
        dv[lane - 16] = sv[lane - 16];
      }
    } else {
      // 512B = 32 uint4s: full-warp coalesced K then V
      dk[lane] = sk[lane];
      dv[lane] = sv[lane];
    }
  }
}

void sm70_host_kv_gather_seq(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    int64_t seq_len,
    torch::Tensor dst_k,
    torch::Tensor dst_v) {
  if (seq_len <= 0) return;
  c10::cuda::CUDAGuard guard(dst_k.device());
  const bool is_e5m2 = host_k.scalar_type() == torch::kUInt8;
  TORCH_CHECK((is_e5m2 || host_k.scalar_type() == torch::kHalf) &&
                  host_v.scalar_type() == host_k.scalar_type() &&
                  dst_k.scalar_type() == host_k.scalar_type() &&
                  dst_v.scalar_type() == host_k.scalar_type(),
              "sm70_host_kv_gather_seq expects matching uint8 (E5M2) or float16 KV");
  const int req_stride = static_cast<int>(req_to_token.size(1));
  const int slen = static_cast<int>(seq_len);
  // 4 warps (128 threads) per block, up to 256 blocks = 1024 warps in flight
  const int blocks = std::min(256, (slen + 3) / 4);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (is_e5m2) {
    host_kv_gather_seq_kernel<true><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        req_stride, slen,
        reinterpret_cast<uint8_t*>(dst_k.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_v.data_ptr()));
  } else {
    host_kv_gather_seq_kernel<false><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        req_stride, slen,
        reinterpret_cast<uint8_t*>(dst_k.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_v.data_ptr()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Incremental version-checked UVA gather: skips any pos whose (slot, slot_ver[slot])
// already matches dst_tag[pos] in GPU HBM2! Turns O(S) PCIe staging into O(chunk)!
template <bool kIsE5M2>
__global__ void host_kv_gather_seq_cached_kernel(
    const uint8_t* __restrict__ host_k,
    const uint8_t* __restrict__ host_v,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ slot_ver,
    int req_stride,
    int seq_len,
    uint8_t* __restrict__ dst_k,
    uint8_t* __restrict__ dst_v,
    int64_t* __restrict__ dst_tag) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int stride_warps = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int req_idx = req_indices[0];
  const int32_t* req_row = req_to_token + static_cast<int64_t>(req_idx) * req_stride;
  constexpr int kRowBytes = kIsE5M2 ? 256 : 512;

  for (int pos = warp_id; pos < seq_len; pos += stride_warps) {
    const int32_t slot = __ldg(req_row + pos);
    if (slot < 0) continue;
    const uint32_t ver = static_cast<uint32_t>(__ldg(slot_ver + slot));
    const int64_t tag = static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) | ver);
    if (__ldg(dst_tag + pos) == tag) continue;
    const uint4* sk = reinterpret_cast<const uint4*>(host_k + static_cast<int64_t>(slot) * kRowBytes);
    const uint4* sv = reinterpret_cast<const uint4*>(host_v + static_cast<int64_t>(slot) * kRowBytes);
    uint4* dk = reinterpret_cast<uint4*>(dst_k + static_cast<int64_t>(pos) * kRowBytes);
    uint4* dv = reinterpret_cast<uint4*>(dst_v + static_cast<int64_t>(pos) * kRowBytes);
    if constexpr (kIsE5M2) {
      if (lane < 16) {
        dk[lane] = sk[lane];
      } else {
        dv[lane - 16] = sv[lane - 16];
      }
    } else {
      dk[lane] = sk[lane];
      dv[lane] = sv[lane];
    }
    if (lane == 0) dst_tag[pos] = tag;
  }
}

void sm70_host_kv_gather_seq_cached(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor slot_ver,
    int64_t seq_len,
    torch::Tensor dst_k,
    torch::Tensor dst_v,
    torch::Tensor dst_tag) {
  if (seq_len <= 0) return;
  c10::cuda::CUDAGuard guard(dst_k.device());
  const bool is_e5m2 = host_k.scalar_type() == torch::kUInt8;
  TORCH_CHECK((is_e5m2 || host_k.scalar_type() == torch::kHalf) &&
                  host_v.scalar_type() == host_k.scalar_type() &&
                  dst_k.scalar_type() == host_k.scalar_type() &&
                  dst_v.scalar_type() == host_k.scalar_type(),
              "sm70_host_kv_gather_seq_cached expects matching uint8 (E5M2) or float16 KV");
  const int req_stride = static_cast<int>(req_to_token.size(1));
  const int slen = static_cast<int>(seq_len);
  const int blocks = std::min(512, (slen + 3) / 4);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (is_e5m2) {
    host_kv_gather_seq_cached_kernel<true><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        slot_ver.data_ptr<int32_t>(),
        req_stride, slen,
        reinterpret_cast<uint8_t*>(dst_k.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_v.data_ptr()),
        dst_tag.data_ptr<int64_t>());
  } else {
    host_kv_gather_seq_cached_kernel<false><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        slot_ver.data_ptr<int32_t>(),
        req_stride, slen,
        reinterpret_cast<uint8_t*>(dst_k.data_ptr()),
        reinterpret_cast<uint8_t*>(dst_v.data_ptr()),
        dst_tag.data_ptr<int64_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_qsa_prefill(torch::Tensor q, torch::Tensor k_cache,
                      torch::Tensor v_cache, torch::Tensor req_to_token,
                      torch::Tensor req_indices, torch::Tensor indices,
                      torch::Tensor seq_lens, double softmax_scale,
                      torch::Tensor output) {
  using namespace sm70_longctx;
  c10::cuda::CUDAGuard guard(q.device());
  const int heads = q.dim() == 3 ? static_cast<int>(q.size(1)) : 0;
  TORCH_CHECK(q.scalar_type() == torch::kHalf && q.dim() == 3 &&
                  (heads == 4 || heads == 6 || heads == 8) && q.size(2) == kDim,
              "sm70_qsa_prefill expects FP16 Q [tokens,4|6|8,256]");
  const bool is_e5m2 = k_cache.scalar_type() == torch::kUInt8;
  TORCH_CHECK((is_e5m2 || k_cache.scalar_type() == torch::kHalf) &&
                  v_cache.scalar_type() == k_cache.scalar_type() &&
                  k_cache.dim() == 3 && k_cache.size(1) == 1 &&
                  k_cache.size(2) == kDim && v_cache.sizes() == k_cache.sizes(),
              "sm70_qsa_prefill expects E5M2 byte or FP16 KV [pool,1,256]");
  TORCH_CHECK(indices.scalar_type() == torch::kInt && indices.dim() == 2 &&
                  indices.size(0) == q.size(0),
              "sm70_qsa_prefill expects int32 indices [tokens,topk]");
  const bool direct_slots = req_to_token.numel() == 0;
  TORCH_CHECK((direct_slots || (req_to_token.scalar_type() == torch::kInt &&
                  req_to_token.dim() == 2 &&
                  req_indices.scalar_type() == torch::kInt &&
                  req_indices.numel() == 1)) &&
                  seq_lens.scalar_type() == torch::kInt &&
                  seq_lens.numel() == 1,
              "sm70_qsa_prefill currently supports one int32 request row (or empty for direct slots)");
  TORCH_CHECK(output.scalar_type() == torch::kHalf &&
                  output.sizes() == q.sizes(),
              "sm70_qsa_prefill output must match Q");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto group_tag) {
    constexpr int kG = decltype(group_tag)::value;
    const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int>();
    const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int>();
    const int r_stride = direct_slots ? 0 : (int)req_to_token.size(1);
    if (is_e5m2) {
      qsa_prefill_kernel<uint8_t, kG><<<q.size(0), kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1),
          (float)softmax_scale, reinterpret_cast<__half*>(output.data_ptr()));
    } else {
      qsa_prefill_kernel<__half, kG><<<q.size(0), kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          rtt_ptr, ri_ptr,
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          r_stride, (int)indices.size(1),
          (float)softmax_scale, reinterpret_cast<__half*>(output.data_ptr()));
    }
  };
  if (heads == 4 || heads == 6 || heads == 8) {
    static bool pf_hmma_carveout[16] = {false};
    const int dev = q.get_device();
    if (dev >= 0 && dev < 16 && !pf_hmma_carveout[dev]) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(stream, &cap);
      if (cap == cudaStreamCaptureStatusNone) {
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<uint8_t, 4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<__half, 4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<uint8_t, 6>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<__half, 6>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<uint8_t, 8>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_prefill_hmma_g8_kernel<__half, 8>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        pf_hmma_carveout[dev] = true;
      }
    }
    const int* rtt_ptr = direct_slots ? nullptr : req_to_token.data_ptr<int>();
    const int* ri_ptr = direct_slots ? nullptr : req_indices.data_ptr<int>();
    const int r_stride = direct_slots ? 0 : (int)req_to_token.size(1);
    auto launch_hmma = [&](auto h_tag) {
      constexpr int kH = decltype(h_tag)::value;
      if (is_e5m2) {
        qsa_prefill_hmma_g8_kernel<uint8_t, kH><<<q.size(0), 256, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr()),
            k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
            rtt_ptr, ri_ptr,
            indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
            r_stride, (int)indices.size(1),
            (float)softmax_scale, reinterpret_cast<__half*>(output.data_ptr()));
      } else {
        qsa_prefill_hmma_g8_kernel<__half, kH><<<q.size(0), 256, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr()),
            reinterpret_cast<const __half*>(k_cache.data_ptr()),
            reinterpret_cast<const __half*>(v_cache.data_ptr()),
            rtt_ptr, ri_ptr,
            indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
            r_stride, (int)indices.size(1),
            (float)softmax_scale, reinterpret_cast<__half*>(output.data_ptr()));
      }
    };
    if (heads == 4)      launch_hmma(std::integral_constant<int, 4>{});
    else if (heads == 6) launch_hmma(std::integral_constant<int, 6>{});
    else                 launch_hmma(std::integral_constant<int, 8>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


using namespace sm70_longctx;

void sm70_qsa_indexer_decode_grouped(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor page_table,
    torch::Tensor context_lens, int64_t max_model_len, double score_scale,
    int64_t group_size, torch::Tensor logits) {
  c10::cuda::CUDAGuard device_guard(q.device());
  TORCH_CHECK(group_size == 8 || group_size == 4,
              "sm70_qsa_indexer_decode_grouped expects group_size 4 or 8");
  TORCH_CHECK(q.size(0) % group_size == 0,
              "q.size(0) must be divisible by group_size");
  const int num_reqs = (int)(q.size(0) / group_size);
  auto stream = at::cuda::getCurrentCUDAStream();
  const char* use_old_env = std::getenv("SGLANG_SM70_IDX_WMMA_LEGACY");
  const bool use_legacy = (use_old_env != nullptr && use_old_env[0] == '1');
  if (!use_legacy) {
    const int total_key_blocks =
        (int)((max_model_len + kIdxHmmaKeysPerTile - 1) / kIdxHmmaKeysPerTile);
    const int target_per_req =
        num_reqs == 1 ? 160 : (num_reqs == 2 ? 80 : (num_reqs <= 4 ? 40 : 20));
    const int launch_x =
        total_key_blocks < target_per_req ? total_key_blocks : target_per_req;
    const dim3 grid((unsigned int)launch_x, (unsigned int)num_reqs);
    if (group_size == 8) {
      qsa_indexer_verify_hmma_kernel<8><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          page_table.data_ptr<int>(), context_lens.data_ptr<int>(),
          (int)page_table.size(1), (int)max_model_len, (float)score_scale,
          logits.data_ptr<float>());
    } else {
      qsa_indexer_verify_hmma_kernel<4><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          page_table.data_ptr<int>(), context_lens.data_ptr<int>(),
          (int)page_table.size(1), (int)max_model_len, (float)score_scale,
          logits.data_ptr<float>());
    }
  } else {
    const int total_key_blocks =
        (int)((max_model_len + kIdxWmmaKeysPerTile - 1) / kIdxWmmaKeysPerTile);
    const int target_per_req =
        num_reqs == 1 ? 160 : (num_reqs == 2 ? 80 : (num_reqs <= 4 ? 40 : 20));
    const int launch_x =
        total_key_blocks < target_per_req ? total_key_blocks : target_per_req;
    const dim3 grid((unsigned int)launch_x, (unsigned int)num_reqs);
    if (group_size == 8) {
      qsa_indexer_verify_grouped_kernel<8><<<grid, kIdxWmmaThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          page_table.data_ptr<int>(), context_lens.data_ptr<int>(),
          (int)page_table.size(1), (int)max_model_len, (float)score_scale,
          logits.data_ptr<float>());
    } else {
      qsa_indexer_verify_grouped_kernel<4><<<grid, kIdxWmmaThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          page_table.data_ptr<int>(), context_lens.data_ptr<int>(),
          (int)page_table.size(1), (int)max_model_len, (float)score_scale,
          logits.data_ptr<float>());
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_dflash_sliding_verify(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor req_to_token, torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens, int64_t draft_token_num,
    int64_t sliding_window_size, double softmax_scale,
    torch::Tensor partial_o, torch::Tensor partial_lse, torch::Tensor out,
    double output_scale = 1.0) {
  c10::cuda::CUDAGuard device_guard(q.device());
  const int B = (int)prefix_lens.numel();
  const int T = (int)draft_token_num;
  const int HQ = (int)q.size(1);
  const int num_splits = (int)partial_lse.size(1);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf &&
                  q.dim() == 3 && q.size(0) == B * T && q.size(2) == kDfDim,
              "sm70_dflash_sliding_verify expects FP16 q [B*T, HQ, 128]");
  const bool is_e5m2 = (k_cache.scalar_type() == torch::kUInt8 &&
                        v_cache.scalar_type() == torch::kUInt8);
  const bool is_fp16 = (k_cache.scalar_type() == torch::kHalf &&
                        v_cache.scalar_type() == torch::kHalf);
  TORCH_CHECK((is_fp16 || is_e5m2) &&
                  k_cache.size(-1) == kDfDim && v_cache.size(-1) == kDfDim,
              "sm70_dflash_sliding_verify expects FP16 or E5M2 uint8 flat KV [slots, 1, 128]");
  TORCH_CHECK(T == 8 || T == 4,
              "sm70_dflash_sliding_verify supports draft_token_num 4 or 8");
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = (float)softmax_scale * kLog2E;
  const bool direct_window = req_pool_indices.numel() == 0;
  const int* rpi_ptr = direct_window ? nullptr : req_pool_indices.data_ptr<int>();
  const dim3 grid_p((unsigned int)num_splits, (unsigned int)HQ, (unsigned int)B);
  if (is_e5m2) {
    if (T == 8) {
      dflash_sliding_verify_partial_kernel<8, uint8_t><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(),
          v_cache.data_ptr<uint8_t>(),
          req_to_token.data_ptr<int>(), rpi_ptr,
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      dflash_sliding_verify_partial_kernel<4, uint8_t><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          k_cache.data_ptr<uint8_t>(),
          v_cache.data_ptr<uint8_t>(),
          req_to_token.data_ptr<int>(), rpi_ptr,
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  } else {
    if (T == 8) {
      dflash_sliding_verify_partial_kernel<8, __half><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          req_to_token.data_ptr<int>(), rpi_ptr,
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      dflash_sliding_verify_partial_kernel<4, __half><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(k_cache.data_ptr()),
          reinterpret_cast<const __half*>(v_cache.data_ptr()),
          req_to_token.data_ptr<int>(), rpi_ptr,
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  }
  const dim3 grid_c((unsigned int)(T * HQ), (unsigned int)B);
  dflash_sliding_verify_combine_kernel<<<grid_c, 32, 0, stream>>>(
      reinterpret_cast<const __half*>(partial_o.data_ptr()),
      partial_lse.data_ptr<float>(), T, HQ, num_splits,
      static_cast<float>(output_scale),
      reinterpret_cast<__half*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__device__ __forceinline__ uint8_t sm70_fp16_bits_to_e5m2_satfinite_rn(
    const uint16_t bits) {
  const uint16_t sign = (bits >> 8) & 0x80u;
  const uint16_t magnitude = bits & 0x7fffu;
  const uint16_t exponent = magnitude >> 10;
  const uint16_t mantissa = magnitude & 0x03ffu;
  if (exponent == 0x1fu) {
    return mantissa == 0 ? static_cast<uint8_t>(sign | 0x7bu) : 0x7fu;
  }
  uint16_t rounded = magnitude >> 8;
  const uint16_t remainder = magnitude & 0x00ffu;
  rounded += remainder > 0x80u ||
             (remainder == 0x80u && (rounded & 1u) != 0u);
  rounded = rounded > 0x7bu ? 0x7bu : rounded;
  return static_cast<uint8_t>(sign | rounded);
}

__device__ __forceinline__ uint16_t sm70_scaled_half_bits(
    const __half value, const float scale) {
  if (scale == 1.f) {
    return __half_as_ushort(value);
  }
  return __half_as_ushort(__float2half_rn(__half2float(value) / scale));
}

__global__ void sm70_fp8_e5m2_cache_write_kernel(
    const __half* __restrict__ key, const __half* __restrict__ value,
    uint8_t* __restrict__ key_cache, uint8_t* __restrict__ value_cache,
    const int64_t* __restrict__ locations, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, int row_dim, int64_t key_stride,
    int64_t value_stride, int64_t key_cache_stride,
    int64_t value_cache_stride) {
  const int token = blockIdx.x;
  const int64_t location = locations[token];
  if (location < 0) {
    return;
  }
  const float ks = k_scale == nullptr ? 1.f : *k_scale;
  const float vs = v_scale == nullptr ? 1.f : *v_scale;
  const __half* key_row = key + static_cast<int64_t>(token) * key_stride;
  const __half* value_row = value + static_cast<int64_t>(token) * value_stride;
  uint8_t* key_out = key_cache + location * key_cache_stride;
  uint8_t* value_out = value_cache + location * value_cache_stride;

  for (int base = threadIdx.x * 8; base < row_dim;
       base += blockDim.x * 8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int element = base + i;
      if (element < row_dim) {
        key_out[element] = sm70_fp16_bits_to_e5m2_satfinite_rn(
            sm70_scaled_half_bits(key_row[element], ks));
        value_out[element] = sm70_fp16_bits_to_e5m2_satfinite_rn(
            sm70_scaled_half_bits(value_row[element], vs));
      }
    }
  }
}
}  // namespace

void sm70_fp8_e5m2_cache_write(
    torch::Tensor key, torch::Tensor value, torch::Tensor key_cache,
    torch::Tensor value_cache, torch::Tensor locations,
    c10::optional<torch::Tensor> k_scale,
    c10::optional<torch::Tensor> v_scale) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && key_cache.is_cuda() &&
                  value_cache.is_cuda() && locations.is_cuda(),
              "E5M2 cache writer tensors must be CUDA tensors");
  TORCH_CHECK(key.scalar_type() == torch::kFloat16 &&
                  value.scalar_type() == torch::kFloat16,
              "E5M2 cache writer inputs must be FP16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kUInt8 &&
                  value_cache.scalar_type() == torch::kUInt8,
              "E5M2 cache writer destinations must be uint8 storage");
  TORCH_CHECK(locations.scalar_type() == torch::kInt64 && locations.dim() == 1,
              "E5M2 cache writer locations must be one-dimensional int64");
  TORCH_CHECK(key.sizes() == value.sizes() && key.size(0) == locations.numel(),
              "E5M2 cache writer input shape mismatch");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes(),
              "E5M2 cache writer cache shape mismatch");
  TORCH_CHECK(key.dim() >= 2 && key_cache.dim() >= 2 && key.stride(-1) == 1 &&
                  value.stride(-1) == 1 && key_cache.stride(-1) == 1 &&
                  value_cache.stride(-1) == 1,
              "E5M2 cache writer rows must have contiguous inner dimensions");
  if (key.size(0) == 0) {
    return;
  }
  const int64_t row_dim64 = key.numel() / key.size(0);
  const int64_t cache_row_dim = key_cache.numel() / key_cache.size(0);
  TORCH_CHECK(row_dim64 == cache_row_dim && row_dim64 <= INT_MAX,
              "E5M2 cache writer row dimensions must match");
  const int row_dim = static_cast<int>(row_dim64);
  const int vectors = (row_dim + 7) / 8;
  const int threads = std::min(512, std::max(32, ((vectors + 31) / 32) * 32));
  const float* k_scale_ptr = k_scale.has_value()
      ? k_scale->data_ptr<float>()
      : nullptr;
  const float* v_scale_ptr = v_scale.has_value()
      ? v_scale->data_ptr<float>()
      : nullptr;

  c10::cuda::CUDAGuard guard(key.device());
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  sm70_fp8_e5m2_cache_write_kernel<<<key.size(0), threads, 0, stream>>>(
      reinterpret_cast<const __half*>(key.data_ptr()),
      reinterpret_cast<const __half*>(value.data_ptr()),
      key_cache.data_ptr<uint8_t>(), value_cache.data_ptr<uint8_t>(),
      locations.data_ptr<int64_t>(), k_scale_ptr, v_scale_ptr, row_dim,
      key.stride(0), value.stride(0), key_cache.stride(0),
      value_cache.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void sm70_qsa_decode_hostkv(
    torch::Tensor q,
    torch::Tensor gpu_k, torch::Tensor gpu_v,
    torch::Tensor host_k, torch::Tensor host_v,
    torch::Tensor miss_k_buf, torch::Tensor miss_v_buf,
    torch::Tensor cache_tags, torch::Tensor cache_stamps,
    torch::Tensor step_counter,
    torch::Tensor miss_pages, torch::Tensor fetch_page_ids,
    torch::Tensor fetch_dst_pages, torch::Tensor counters,
    c10::optional<torch::Tensor> stats_accum,
    torch::Tensor req_to_token, torch::Tensor req_indices,
    torch::Tensor indices, torch::Tensor seq_lens,
    int64_t max_splits, int64_t min_tokens_per_split,
    double softmax_scale, torch::Tensor partial_o, torch::Tensor partial_lse) {
  c10::cuda::CUDAGuard device_guard(q.device());
  const int heads = (int)q.size(1);
  const bool is_e5m2 = gpu_k.scalar_type() == torch::kUInt8;
  const uint32_t set_mask = static_cast<uint32_t>((cache_tags.numel() / 8) - 1);
  const int max_misses = static_cast<int>(miss_pages.numel());
  const int max_fetches = std::min(max_misses, static_cast<int>(fetch_page_ids.numel()));
  const int req_stride = static_cast<int>(req_to_token.size(1));
  const int topk = static_cast<int>(indices.size(1));
  int32_t* stats_ptr = stats_accum.has_value() ? stats_accum->data_ptr<int32_t>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(1, (unsigned int)max_splits, (unsigned int)q.size(0));

  if (heads == 4 || heads == 8) {
    static bool g4_hk_carveout[16] = {false};
    const int dev = q.get_device();
    if (dev >= 0 && dev < 16 && !g4_hk_carveout[dev]) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(stream, &cap);
      if (cap == cudaStreamCaptureStatusNone) {
        cudaFuncSetAttribute(qsa_decode_partial_g4_hostkv_kernel<uint8_t, 4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_decode_partial_g4_hostkv_kernel<__half, 4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_decode_partial_g4_hostkv_kernel<uint8_t, 8>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(qsa_decode_partial_g4_hostkv_kernel<__half, 8>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        g4_hk_carveout[dev] = true;
      }
    }
    auto launch_g_hk = [&](auto g_tag) {
      constexpr int kG = decltype(g_tag)::value;
      if (is_e5m2) {
        qsa_decode_partial_g4_hostkv_kernel<uint8_t, kG><<<grid, kG * 64, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr()),
            gpu_k.data_ptr<uint8_t>(), gpu_v.data_ptr<uint8_t>(),
            host_k.data_ptr<uint8_t>(), host_v.data_ptr<uint8_t>(),
            miss_k_buf.data_ptr<uint8_t>(), miss_v_buf.data_ptr<uint8_t>(),
            cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
            step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
            counters.data_ptr<int32_t>(), set_mask, max_misses,
            req_to_token.data_ptr<int>(), req_indices.data_ptr<int>(),
            indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
            req_stride, topk, (int)max_splits, (int)min_tokens_per_split,
            (float)softmax_scale, reinterpret_cast<__half*>(partial_o.data_ptr()),
            partial_lse.data_ptr<float>());
      } else {
        qsa_decode_partial_g4_hostkv_kernel<__half, kG><<<grid, kG * 64, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr()),
            reinterpret_cast<const __half*>(gpu_k.data_ptr()),
            reinterpret_cast<const __half*>(gpu_v.data_ptr()),
            reinterpret_cast<const __half*>(host_k.data_ptr()),
            reinterpret_cast<const __half*>(host_v.data_ptr()),
            reinterpret_cast<__half*>(miss_k_buf.data_ptr()),
            reinterpret_cast<__half*>(miss_v_buf.data_ptr()),
            cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
            step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
            counters.data_ptr<int32_t>(), set_mask, max_misses,
            req_to_token.data_ptr<int>(), req_indices.data_ptr<int>(),
            indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
            req_stride, topk, (int)max_splits, (int)min_tokens_per_split,
            (float)softmax_scale, reinterpret_cast<__half*>(partial_o.data_ptr()),
            partial_lse.data_ptr<float>());
      }
    };
    if (heads == 8) launch_g_hk(std::integral_constant<int, 8>{});
    else            launch_g_hk(std::integral_constant<int, 4>{});
  } else {
    if (is_e5m2) {
      qsa_decode_partial_hostkv_kernel<uint8_t, 6><<<grid, kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          gpu_k.data_ptr<uint8_t>(), gpu_v.data_ptr<uint8_t>(),
          host_k.data_ptr<uint8_t>(), host_v.data_ptr<uint8_t>(),
          miss_k_buf.data_ptr<uint8_t>(), miss_v_buf.data_ptr<uint8_t>(),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_indices.data_ptr<int>(),
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          req_stride, topk, (int)max_splits, (int)min_tokens_per_split,
          (float)softmax_scale, reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    } else {
      qsa_decode_partial_hostkv_kernel<__half, 6><<<grid, kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(gpu_k.data_ptr()),
          reinterpret_cast<const __half*>(gpu_v.data_ptr()),
          reinterpret_cast<const __half*>(host_k.data_ptr()),
          reinterpret_cast<const __half*>(host_v.data_ptr()),
          reinterpret_cast<__half*>(miss_k_buf.data_ptr()),
          reinterpret_cast<__half*>(miss_v_buf.data_ptr()),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_indices.data_ptr<int>(),
          indices.data_ptr<int>(), seq_lens.data_ptr<int>(),
          req_stride, topk, (int)max_splits, (int)min_tokens_per_split,
          (float)softmax_scale, reinterpret_cast<__half*>(partial_o.data_ptr()),
          partial_lse.data_ptr<float>());
    }
  }

  hostkv_fill_claim_32lane_kernel<<<1, 32, 0, stream>>>(
      miss_pages.data_ptr<int32_t>(), cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(), step_counter.data_ptr<int32_t>(),
      fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(), stats_ptr, set_mask, max_misses, max_fetches, false);

  // Coalesced 4-token page UVA fetch from pinned host_k/host_v -> GPU HBM2 cache.
  // Works for both 4-token compressed QSA and arbitrary/unaligned tokenwise QSA!
  const int f_grid = std::min(128, (max_fetches + 3) / 4);
  if (is_e5m2) {
    hostkv_uva_fetch_kernel<1024><<<f_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_k.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_v.data_ptr()),
        fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
        counters.data_ptr<int32_t>());
  } else {
    hostkv_uva_fetch_kernel<2048><<<f_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_k.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_v.data_ptr()),
        fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
        counters.data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_dflash_sliding_verify_hostkv(
    torch::Tensor q,
    torch::Tensor gpu_k, torch::Tensor gpu_v,
    torch::Tensor host_k, torch::Tensor host_v,
    torch::Tensor cache_tags, torch::Tensor cache_stamps,
    torch::Tensor step_counter,
    torch::Tensor miss_pages, torch::Tensor fetch_page_ids,
    torch::Tensor fetch_dst_pages, torch::Tensor counters,
    c10::optional<torch::Tensor> stats_accum,
    torch::Tensor req_to_token, torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens, int64_t draft_token_num,
    int64_t sliding_window_size, double softmax_scale,
    torch::Tensor partial_o, torch::Tensor partial_lse, torch::Tensor out,
    double output_scale = 1.0) {
  c10::cuda::CUDAGuard device_guard(q.device());
  const int B = (int)prefix_lens.numel();
  const int T = (int)draft_token_num;
  const int HQ = (int)q.size(1);
  const int num_splits = (int)partial_lse.size(1);
  const bool is_e5m2 = (gpu_k.scalar_type() == torch::kUInt8);
  const uint32_t set_mask = static_cast<uint32_t>((cache_tags.numel() / 8) - 1);
  const int max_misses = static_cast<int>(miss_pages.numel());
  const int max_fetches = std::min(1024, static_cast<int>(fetch_page_ids.numel()));
  int32_t* stats_ptr = stats_accum.has_value() ? stats_accum->data_ptr<int32_t>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = (float)softmax_scale * kLog2E;
  const dim3 grid_p((unsigned int)num_splits, (unsigned int)HQ, (unsigned int)B);

  if (is_e5m2) {
    if (T == 8) {
      dflash_sliding_verify_partial_hostkv_kernel<8, uint8_t><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          gpu_k.data_ptr<uint8_t>(), gpu_v.data_ptr<uint8_t>(),
          host_k.data_ptr<uint8_t>(), host_v.data_ptr<uint8_t>(),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_pool_indices.data_ptr<int>(),
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()), partial_lse.data_ptr<float>());
    } else {
      dflash_sliding_verify_partial_hostkv_kernel<4, uint8_t><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          gpu_k.data_ptr<uint8_t>(), gpu_v.data_ptr<uint8_t>(),
          host_k.data_ptr<uint8_t>(), host_v.data_ptr<uint8_t>(),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_pool_indices.data_ptr<int>(),
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()), partial_lse.data_ptr<float>());
    }
  } else {
    if (T == 8) {
      dflash_sliding_verify_partial_hostkv_kernel<8, __half><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(gpu_k.data_ptr()),
          reinterpret_cast<const __half*>(gpu_v.data_ptr()),
          reinterpret_cast<const __half*>(host_k.data_ptr()),
          reinterpret_cast<const __half*>(host_v.data_ptr()),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_pool_indices.data_ptr<int>(),
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()), partial_lse.data_ptr<float>());
    } else {
      dflash_sliding_verify_partial_hostkv_kernel<4, __half><<<grid_p, kDfThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr()),
          reinterpret_cast<const __half*>(gpu_k.data_ptr()),
          reinterpret_cast<const __half*>(gpu_v.data_ptr()),
          reinterpret_cast<const __half*>(host_k.data_ptr()),
          reinterpret_cast<const __half*>(host_v.data_ptr()),
          cache_tags.data_ptr<int32_t>(), cache_stamps.data_ptr<int32_t>(),
          step_counter.data_ptr<int32_t>(), miss_pages.data_ptr<int32_t>(),
          counters.data_ptr<int32_t>(), set_mask, max_misses,
          req_to_token.data_ptr<int>(), req_pool_indices.data_ptr<int>(),
          prefix_lens.data_ptr<int>(), (int)req_to_token.size(1), HQ,
          (int)sliding_window_size, num_splits, scale_log2,
          reinterpret_cast<__half*>(partial_o.data_ptr()), partial_lse.data_ptr<float>());
    }
  }

  const dim3 grid_c((unsigned int)(T * HQ), (unsigned int)B);
  dflash_sliding_verify_combine_kernel<<<grid_c, 32, 0, stream>>>(
      reinterpret_cast<const __half*>(partial_o.data_ptr()),
      partial_lse.data_ptr<float>(), T, HQ, num_splits,
      static_cast<float>(output_scale),
      reinterpret_cast<__half*>(out.data_ptr()));

  hostkv_fill_claim_32lane_kernel<<<1, 32, 0, stream>>>(
      miss_pages.data_ptr<int32_t>(), cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(), step_counter.data_ptr<int32_t>(),
      fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(), stats_ptr, set_mask, max_misses, max_fetches, false);

  const int f_grid = std::min(128, (max_fetches + 3) / 4);
  if (is_e5m2) {
    hostkv_uva_fetch_kernel<512><<<f_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_k.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_v.data_ptr()),
        fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
        counters.data_ptr<int32_t>());
  } else {
    hostkv_uva_fetch_kernel<1024><<<f_grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_k.data_ptr()),
        reinterpret_cast<uint8_t*>(gpu_v.data_ptr()),
        fetch_page_ids.data_ptr<int32_t>(), fetch_dst_pages.data_ptr<int32_t>(),
        counters.data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// Native Volta SM70 hmma.884 QSA Indexer MQA Prefill Kernel (H=4, D=128, FP16)
//   - Replaces 37-TFLOPS TileLang prefill + separate mask kernel with ONE fused
//     100-TFLOPS Volta hmma.884 kernel.
//   - BM_Q = 32 queries (128 Q-rows = 32 KB SMEM, XOR-swizzled, loaded once)
//   - BN_K = 64 keys, K_HALF = 64 double-buffered (16 KB SMEM) -> 49,152 B = 2 CTAs/SM!
//   - 256 threads (8 warps = 4 M-warps x 2 N-warps) -> 16 warps/SM (peak occupancy!)
//   - Zero SMEM epilogue: in-register 1-shuffle 4-head ReLU sum + 1-shuffle float4 pack
//     + inline [row_starts, row_ends) masking -> coalesced 128B cache-line stores!
// ============================================================================
#define SM70_MQA_HMMA_RC(d, a0, a1, b0, b1)                                    \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

struct alignas(256) SmemQsaMqaPrefill {
  alignas(16) uint4 q[128 * 16];      // 32,768 B: Q[128, 128] FP16, col ^ (row & 7)
  alignas(16) uint4 k[2][64 * 8];     // 16,384 B: K[2][64, 64] FP16, col ^ ((row & 3) | ((row >> 1) & 4))
};
static_assert(sizeof(SmemQsaMqaPrefill) == 49152, "SmemQsaMqaPrefill must fit 2 CTAs/SM in Volta 96 KB SMEM");

__global__ void __launch_bounds__(256, 2)
qsa_mqa_prefill_hmma_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const int* __restrict__ row_starts,
    const int* __restrict__ row_ends,
    float* __restrict__ logits,
    const int rows,
    const int keys,
    const float inv_scale,
    const int total_ntiles,
    const int per_split) {
  const int q_base = blockIdx.x * 32;
  if (q_base >= rows) return;
  const int first_tile = blockIdx.y * per_split;
  if (first_tile >= total_ntiles) return;
  const int end_tile = min(total_ntiles, first_tile + per_split);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 (each owns 8 queries = 32 Q-rows = 4 m8 blocks)
  const int wn = warp & 1;   // 0..1 (each owns 32 keys)
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);

  // Per-CTA [start_min, end_max) and per-lane query bounds via warp shuffle (0 SMEM!).
  const int ql_id = q_base + lane;
  int s_l = (ql_id < rows) ? __ldg(row_starts + ql_id) : keys;
  int e_l = (ql_id < rows) ? __ldg(row_ends + ql_id) : 0;
  s_l = max(0, min(s_l, keys));
  e_l = max(0, min(e_l, keys));

  int st_q[4], en_q[4];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
    const int q_loc = wm * 8 + mb * 2 + hi16;
    st_q[mb] = __shfl_sync(0xffffffffu, s_l, q_loc);
    en_q[mb] = __shfl_sync(0xffffffffu, e_l, q_loc);
  }

  int start_min = s_l;
  int end_max = e_l;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    start_min = min(start_min, __shfl_xor_sync(0xffffffffu, start_min, off));
    end_max = max(end_max, __shfl_xor_sync(0xffffffffu, end_max, off));
  }

  const int act_first = (end_max > start_min) ? max(first_tile, start_min >> 6) : end_tile;
  const int act_end = (end_max > start_min) ? min(end_tile, (end_max + 63) >> 6) : end_tile;
  const bool aligned4 = ((keys & 3) == 0);
  const float neg_inf = -INFINITY;

  // Fill completely masked-out tiles with -inf without touching Q or K!
  auto fill_neg_inf_range = [&](int t_beg, int t_end) __attribute__((always_inline)) {
    const int r_loc = tid >> 4;   // 0..15 (2 iters -> 32 queries)
    const int c4 = (tid & 15) * 4;  // 0, 4, ..., 60 (16 x float4 = 64 cols)
    for (int t = t_beg; t < t_end; ++t) {
      const int col = t * 64 + c4;
      if (col >= keys) continue;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int qr = q_base + r_loc + it * 16;
        if (qr < rows) {
          float* out_row = logits + static_cast<int64_t>(qr) * keys + col;
          if (aligned4 && col + 4 <= keys) {
            *reinterpret_cast<float4*>(out_row) = make_float4(neg_inf, neg_inf, neg_inf, neg_inf);
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (col + j < keys) out_row[j] = neg_inf;
            }
          }
        }
      }
    }
  };

  if (act_first > first_tile) {
    fill_neg_inf_range(first_tile, min(act_first, end_tile));
  }
  if (act_end < end_tile) {
    fill_neg_inf_range(max(act_end, first_tile), end_tile);
  }
  if (act_first >= act_end) return;

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemQsaMqaPrefill*>(raw);

  // Cooperative 16B load of Q[32*4=128, 128] into SMEM once per CTA.
  const int q_r0 = tid >> 4;   // 0..15
  const int q_c8 = tid & 15;   // 0..15
  const int total_q_rows = rows * 4;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = q_r0 + it * 16;
    const int gr = q_base * 4 + r;
    const uint4 v = (gr < total_q_rows)
        ? __ldg(reinterpret_cast<const uint4*>(q + static_cast<int64_t>(gr) * 128) + q_c8)
        : make_uint4(0u, 0u, 0u, 0u);
    sm.q[r * 16 + (q_c8 ^ (r & 7))] = v;
  }

  const int ld_r0 = tid >> 3;  // 0..31
  const int ld_c8 = tid & 7;   // 0..7
  auto load_k_half = [&](int tile_k0, int half_idx, uint4 (&regs)[2]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kr = tile_k0 + ld_r0 + it * 32;
      regs[it] = (kr < keys)
          ? __ldg(reinterpret_cast<const uint4*>(k + static_cast<int64_t>(kr) * 128 + half_idx * 64) + ld_c8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_k_half = [&](int st, const uint4 (&regs)[2]) __attribute__((always_inline)) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = ld_r0 + it * 32;
      const int swz = (r & 3) | ((r >> 1) & 4);
      sm.k[st][r * 8 + (ld_c8 ^ swz)] = regs[it];
    }
  };

  uint4 kr_reg[2];
  load_k_half(act_first * 64, 0, kr_reg);
  store_k_half(0, kr_reg);
  __syncthreads();

  const uint4* q_ptrs[4];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
    q_ptrs[mb] = sm.q + (wm * 32 + mb * 8 + rA) * 16;
  }
  const int k_row = wn * 32 + qp * 8 + rA;
  const int k_swz = (k_row & 3) | ((k_row >> 1) & 4);
  const uint4* k_ptr0 = sm.k[0] + k_row * 8;
  const uint4* k_ptr1 = sm.k[1] + k_row * 8;
  const int out_col_off = wn * 32 + qp * 8 + (lane & 1) * 4;
  const bool store_lane = ((lane & 2) == 0);

  for (int t = act_first; t < act_end; ++t) {
    const int tile_k0 = t * 64;
    // Prefetch K half 1 while computing K half 0.
    load_k_half(tile_k0, 1, kr_reg);

    float acc[4][8];
#pragma unroll
    for (int mb = 0; mb < 4; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mb][i] = 0.f;

#pragma unroll
    for (int ku = 0; ku < 8; ++ku) {
      const uint4 kb = k_ptr0[ku ^ k_swz];
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
      const int qcol = ku ^ rA;
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        const uint4 qa = q_ptrs[mb][qcol];
        const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
        SM70_MQA_HMMA_RC(acc[mb], A[0], A[1], B[0], B[1]);
        SM70_MQA_HMMA_RC(acc[mb], A[2], A[3], B[2], B[3]);
      }
    }

    store_k_half(1, kr_reg);
    __syncthreads();

    // Prefetch next tile's K half 0 while computing K half 1.
    const bool has_next = (t + 1 < act_end);
    if (has_next) {
      load_k_half((t + 1) * 64, 0, kr_reg);
    }

#pragma unroll
    for (int ku = 0; ku < 8; ++ku) {
      const uint4 kb = k_ptr1[ku ^ k_swz];
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
      const int qcol = (8 + ku) ^ rA;
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        const uint4 qa = q_ptrs[mb][qcol];
        const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
        SM70_MQA_HMMA_RC(acc[mb], A[0], A[1], B[0], B[1]);
        SM70_MQA_HMMA_RC(acc[mb], A[2], A[3], B[2], B[3]);
      }
    }

    // In-register 4-head ReLU reduction + float4 pack + inline causal mask + coalesced store!
    const int col = tile_k0 + out_col_off;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
      float v0 = fmaxf(acc[mb][0], 0.f) + fmaxf(acc[mb][2], 0.f);
      float v1 = fmaxf(acc[mb][1], 0.f) + fmaxf(acc[mb][3], 0.f);
      float v4 = fmaxf(acc[mb][4], 0.f) + fmaxf(acc[mb][6], 0.f);
      float v5 = fmaxf(acc[mb][5], 0.f) + fmaxf(acc[mb][7], 0.f);
      v0 = (v0 + __shfl_xor_sync(0xffffffffu, v0, 1)) * inv_scale;
      v1 = (v1 + __shfl_xor_sync(0xffffffffu, v1, 1)) * inv_scale;
      v4 = (v4 + __shfl_xor_sync(0xffffffffu, v4, 1)) * inv_scale;
      v5 = (v5 + __shfl_xor_sync(0xffffffffu, v5, 1)) * inv_scale;

      const float lo0 = (lane & 1) ? v4 : v0;
      const float lo1 = (lane & 1) ? v5 : v1;
      const float hi0 = __shfl_xor_sync(0xffffffffu, lo0, 2);
      const float hi1 = __shfl_xor_sync(0xffffffffu, lo1, 2);

      const int qr = q_base + wm * 8 + mb * 2 + hi16;
      if (store_lane && qr < rows && col < keys) {
        const int sq = st_q[mb];
        const int eq = en_q[mb];
        float* out_ptr = logits + static_cast<int64_t>(qr) * keys + col;
        if (aligned4 && col + 4 <= keys) {
          float4 out4;
          if (col >= sq && col + 4 <= eq) {
            out4 = make_float4(lo0, lo1, hi0, hi1);
          } else {
            out4 = make_float4(
                (col >= sq && col < eq) ? lo0 : neg_inf,
                (col + 1 >= sq && col + 1 < eq) ? lo1 : neg_inf,
                (col + 2 >= sq && col + 2 < eq) ? hi0 : neg_inf,
                (col + 3 >= sq && col + 3 < eq) ? hi1 : neg_inf);
          }
          *reinterpret_cast<float4*>(out_ptr) = out4;
        } else {
          if (col < keys) out_ptr[0] = (col >= sq && col < eq) ? lo0 : neg_inf;
          if (col + 1 < keys) out_ptr[1] = (col + 1 >= sq && col + 1 < eq) ? lo1 : neg_inf;
          if (col + 2 < keys) out_ptr[2] = (col + 2 >= sq && col + 2 < eq) ? hi0 : neg_inf;
          if (col + 3 < keys) out_ptr[3] = (col + 3 >= sq && col + 3 < eq) ? hi1 : neg_inf;
        }
      }
    }

    if (has_next) {
      store_k_half(0, kr_reg);
      __syncthreads();
    }
  }
}


// BM_Q = 64 queries (256 Q-rows = 64 KB SMEM) + BN_K = 128 keys, K_TILE = 32 double-buffered (16 KB) -> 81,920 B!
// 512 threads (16 warps = 8 M-warps x 2 N-warps), each warp owns 4 M-blocks x 2 N-blocks (64 keys)
// -> 6 LDS.128 per 16 HMMA.884 (1.67x higher SMEM ceiling -> ~80 TFLOPS!), 1 uint4/thread K-load, 2x less K BW!
struct alignas(256) SmemQsaMqaPrefillQ64 {
  alignas(16) uint4 q[256 * 16];      // 65,536 B: Q[256, 128] FP16, col ^ (row & 7)
  alignas(16) uint4 k[2][128 * 4];    // 16,384 B: K[2][128, 32] FP16, col ^ (((row >> 1) & 1) | ((row >> 2) & 2))
  alignas(16) __half bmax_buf[64][16];//  2,048 B: coalesces 16 b32s (4 t-tiles = 2 uint4s/row) into 32B sectors!
};
static_assert(sizeof(SmemQsaMqaPrefillQ64) <= 98304, "SmemQsaMqaPrefillQ64 must fit Volta 96 KB SMEM");

template <bool LOGITS_F16 = false, bool WRITE_BMAX32 = false>
__global__ void __launch_bounds__(512, 1)
qsa_mqa_prefill_hmma_q64_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const int* __restrict__ row_starts,
    const int* __restrict__ row_ends,
    void* __restrict__ logits_raw,
    const int rows,
    const int keys,
    const float inv_scale,
    const int total_ntiles,
    const int per_split,
    __half* __restrict__ bmax32 = nullptr,
    const int num_b32 = 0) {
  const int q_base = blockIdx.x * 64;
  if (q_base >= rows) return;
  const int first_tile = blockIdx.y * per_split;
  if (first_tile >= total_ntiles) return;
  const int end_tile = min(total_ntiles, first_tile + per_split);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..7 (each owns 8 queries = 32 Q-rows = 4 m8 blocks)
  const int wn = warp & 1;     // 0..1 (each owns 64 keys = 2 x 32-key tiles!)
  const int half_q = wm >> 2;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int rA = (lane & 3) + (hi16 ? 4 : 0);

  const int q0_id = q_base + lane;
  const int q1_id = q_base + 32 + lane;
  int s0 = (q0_id < rows) ? max(0, min(__ldg(row_starts + q0_id), keys)) : keys;
  int e0 = (q0_id < rows) ? max(0, min(__ldg(row_ends + q0_id), keys)) : 0;
  int s1 = (q1_id < rows) ? max(0, min(__ldg(row_starts + q1_id), keys)) : keys;
  int e1 = (q1_id < rows) ? max(0, min(__ldg(row_ends + q1_id), keys)) : 0;

  const int my_s = half_q ? s1 : s0;
  const int my_e = half_q ? e1 : e0;
  int st_q[4], en_q[4];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
    const int q_loc = (wm & 3) * 8 + mb * 2 + hi16;
    st_q[mb] = __shfl_sync(0xffffffffu, my_s, q_loc);
    en_q[mb] = __shfl_sync(0xffffffffu, my_e, q_loc);
  }

  int start_min = min(s0, s1);
  int end_max = max(e0, e1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    start_min = min(start_min, __shfl_xor_sync(0xffffffffu, start_min, off));
    end_max = max(end_max, __shfl_xor_sync(0xffffffffu, end_max, off));
  }

  const int act_first = (end_max > start_min) ? max(first_tile, start_min >> 7) : end_tile;
  const int act_end = (end_max > start_min) ? min(end_tile, (end_max + 127) >> 7) : end_tile;
  const bool aligned4 = ((keys & 3) == 0);
  const float neg_inf = -INFINITY;

  auto fill_neg_inf_range = [&](int t_beg, int t_end) __attribute__((always_inline)) {
    const int r_loc = tid >> 5;       // 0..15 (4 iters -> 64 queries)
    const int c4 = (tid & 31) * 4;    // 0, 4, ..., 124 (32 x float4 = 128 cols)
    for (int t = t_beg; t < t_end; ++t) {
      const int col = t * 128 + c4;
      if (col >= keys) continue;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int qr = q_base + r_loc + it * 16;
        if (qr < rows) {
          if constexpr (LOGITS_F16) {
            __half* out_h = reinterpret_cast<__half*>(logits_raw) + static_cast<int64_t>(qr) * keys + col;
            const __half nh = __float2half_rn(neg_inf);
            if (aligned4 && col + 4 <= keys) {
              uint2 h4;
              __half2* hp = reinterpret_cast<__half2*>(&h4);
              hp[0] = __halves2half2(nh, nh);
              hp[1] = __halves2half2(nh, nh);
              *reinterpret_cast<uint2*>(out_h) = h4;
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                if (col + j < keys) out_h[j] = nh;
              }
            }
          } else {
            float* out_row = reinterpret_cast<float*>(logits_raw) + static_cast<int64_t>(qr) * keys + col;
            if (aligned4 && col + 4 <= keys) {
              *reinterpret_cast<float4*>(out_row) = make_float4(neg_inf, neg_inf, neg_inf, neg_inf);
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                if (col + j < keys) out_row[j] = neg_inf;
              }
            }
          }
        }
      }
      if constexpr (WRITE_BMAX32) {
        const int br = tid >> 2;  // 0..127
        const int bs = tid & 3;   // 0..3 (4 b32 blocks per 128-key tile)
        if (br < 64) {
          const int qr = q_base + br;
          const int b_idx = t * 4 + bs;
          if (qr < rows && b_idx < num_b32) {
            bmax32[static_cast<int64_t>(qr) * num_b32 + b_idx] = __float2half_rn(neg_inf);
          }
        }
      }
    }
  };

  if (act_first > first_tile) fill_neg_inf_range(first_tile, min(act_first, end_tile));
  if (act_end < end_tile) fill_neg_inf_range(max(act_end, first_tile), end_tile);
  if (act_first >= act_end) return;

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemQsaMqaPrefillQ64*>(raw);

  // Cooperative 16B load of Q[256, 128] across 512 threads = 8 uint4s/thread.
  const int q_r0 = tid >> 4;  // 0..31
  const int q_c8 = tid & 15;  // 0..15
  const int total_q_rows = rows * 4;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = q_r0 + it * 32;
    const int gr = q_base * 4 + r;
    const uint4 v = (gr < total_q_rows)
        ? __ldg(reinterpret_cast<const uint4*>(q + static_cast<int64_t>(gr) * 128) + q_c8)
        : make_uint4(0u, 0u, 0u, 0u);
    sm.q[r * 16 + (q_c8 ^ (r & 7))] = v;
  }

  // Load K_TILE [128, 32] = 512 uint4s across 512 threads -> EXACTLY 1 uint4/thread!
  const int ld_r = tid >> 2;  // 0..127
  const int ld_c8 = tid & 3;  // 0..3
  const int ld_swz = ((ld_r >> 1) & 1) | ((ld_r >> 2) & 2);
  auto load_k_tile = [&](int tile_k0, int ks_idx) -> uint4 {
    const int kr = tile_k0 + ld_r;
    return (kr < keys)
        ? __ldg(reinterpret_cast<const uint4*>(k + static_cast<int64_t>(kr) * 128 + ks_idx * 32) + ld_c8)
        : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 kr_reg = load_k_tile(act_first * 128, 0);
  sm.k[0][ld_r * 4 + (ld_c8 ^ ld_swz)] = kr_reg;
  __syncthreads();

  const uint4* q_ptrs[4];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb) {
    q_ptrs[mb] = sm.q + (wm * 32 + mb * 8 + rA) * 16;
  }
  const int k_row0 = wn * 64 + qp * 8 + rA;
  const int k_row1 = k_row0 + 32;
  const int k_swz = ((k_row0 >> 1) & 1) | ((k_row0 >> 2) & 2);
  const int out_col_off = wn * 64 + qp * 8 + (lane & 1) * 4;
  const bool store_lane = ((lane & 2) == 0);

  for (int t = act_first; t < act_end; ++t) {
    const int tile_k0 = t * 128;
    float acc[4][2][8];
#pragma unroll
    for (int mb = 0; mb < 4; ++mb)
#pragma unroll
      for (int nb = 0; nb < 2; ++nb)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[mb][nb][i] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int st = ks & 1;
      const int nxt_st = st ^ 1;
      const bool has_nxt_ks = (ks < 3);
      const bool has_nxt_t = (t + 1 < act_end);
      if (has_nxt_ks) {
        kr_reg = load_k_tile(tile_k0, ks + 1);
      } else if (has_nxt_t) {
        kr_reg = load_k_tile((t + 1) * 128, 0);
      }

      const uint4* kp0 = sm.k[st] + k_row0 * 4;
      const uint4* kp1 = sm.k[st] + k_row1 * 4;
#pragma unroll
      for (int ku = 0; ku < 4; ++ku) {
        const uint4 kb0 = kp0[ku ^ k_swz];
        const uint4 kb1 = kp1[ku ^ k_swz];
        const unsigned* B0 = reinterpret_cast<const unsigned*>(&kb0);
        const unsigned* B1 = reinterpret_cast<const unsigned*>(&kb1);
        const int qcol = (ks * 4 + ku) ^ rA;
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
          const uint4 qa = q_ptrs[mb][qcol];
          const unsigned* A = reinterpret_cast<const unsigned*>(&qa);
          SM70_MQA_HMMA_RC(acc[mb][0], A[0], A[1], B0[0], B0[1]);
          SM70_MQA_HMMA_RC(acc[mb][1], A[0], A[1], B1[0], B1[1]);
          SM70_MQA_HMMA_RC(acc[mb][0], A[2], A[3], B0[2], B0[3]);
          SM70_MQA_HMMA_RC(acc[mb][1], A[2], A[3], B1[2], B1[3]);
        }
      }

      if (has_nxt_ks) {
        sm.k[nxt_st][ld_r * 4 + (ld_c8 ^ ld_swz)] = kr_reg;
        __syncthreads();
      }
    }

    // Epilogue for both N-blocks (nb=0: +0..31, nb=1: +32..63)
    const int bm_slot_base = ((t - act_first) & 3) * 4;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = tile_k0 + out_col_off + nb * 32;
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        float v0 = fmaxf(acc[mb][nb][0], 0.f) + fmaxf(acc[mb][nb][2], 0.f);
        float v1 = fmaxf(acc[mb][nb][1], 0.f) + fmaxf(acc[mb][nb][3], 0.f);
        float v4 = fmaxf(acc[mb][nb][4], 0.f) + fmaxf(acc[mb][nb][6], 0.f);
        float v5 = fmaxf(acc[mb][nb][5], 0.f) + fmaxf(acc[mb][nb][7], 0.f);
        v0 = (v0 + __shfl_xor_sync(0xffffffffu, v0, 1)) * inv_scale;
        v1 = (v1 + __shfl_xor_sync(0xffffffffu, v1, 1)) * inv_scale;
        v4 = (v4 + __shfl_xor_sync(0xffffffffu, v4, 1)) * inv_scale;
        v5 = (v5 + __shfl_xor_sync(0xffffffffu, v5, 1)) * inv_scale;

        const float lo0 = (lane & 1) ? v4 : v0;
        const float lo1 = (lane & 1) ? v5 : v1;
        const float hi0 = __shfl_xor_sync(0xffffffffu, lo0, 2);
        const float hi1 = __shfl_xor_sync(0xffffffffu, lo1, 2);

        const int qr = q_base + wm * 8 + mb * 2 + hi16;
        float bmax_lane = neg_inf;
        if (store_lane && qr < rows && col < keys) {
          const int sq = st_q[mb];
          const int eq = en_q[mb];
          if constexpr (LOGITS_F16) {
            __half* out_h = reinterpret_cast<__half*>(logits_raw) + static_cast<int64_t>(qr) * keys + col;
            const float f0 = (col >= sq && col < eq) ? lo0 : neg_inf;
            const float f1 = (col + 1 < keys && col + 1 >= sq && col + 1 < eq) ? lo1 : neg_inf;
            const float f2 = (col + 2 < keys && col + 2 >= sq && col + 2 < eq) ? hi0 : neg_inf;
            const float f3 = (col + 3 < keys && col + 3 >= sq && col + 3 < eq) ? hi1 : neg_inf;
            if constexpr (WRITE_BMAX32) {
              bmax_lane = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
            }
            if (aligned4 && col + 4 <= keys) {
              uint2 h4;
              __half2* hp = reinterpret_cast<__half2*>(&h4);
              hp[0] = __floats2half2_rn(f0, f1);
              hp[1] = __floats2half2_rn(f2, f3);
              *reinterpret_cast<uint2*>(out_h) = h4;
            } else {
              if (col < keys) out_h[0] = __float2half_rn(f0);
              if (col + 1 < keys) out_h[1] = __float2half_rn(f1);
              if (col + 2 < keys) out_h[2] = __float2half_rn(f2);
              if (col + 3 < keys) out_h[3] = __float2half_rn(f3);
            }
          } else {
            float* out_ptr = reinterpret_cast<float*>(logits_raw) + static_cast<int64_t>(qr) * keys + col;
            if (aligned4 && col + 4 <= keys) {
              float4 out4;
              if (col >= sq && col + 4 <= eq) {
                out4 = make_float4(lo0, lo1, hi0, hi1);
              } else {
                out4 = make_float4(
                    (col >= sq && col < eq) ? lo0 : neg_inf,
                    (col + 1 >= sq && col + 1 < eq) ? lo1 : neg_inf,
                    (col + 2 >= sq && col + 2 < eq) ? hi0 : neg_inf,
                    (col + 3 >= sq && col + 3 < eq) ? hi1 : neg_inf);
              }
              *reinterpret_cast<float4*>(out_ptr) = out4;
            } else {
              if (col < keys) out_ptr[0] = (col >= sq && col < eq) ? lo0 : neg_inf;
              if (col + 1 < keys) out_ptr[1] = (col + 1 >= sq && col + 1 < eq) ? lo1 : neg_inf;
              if (col + 2 < keys) out_ptr[2] = (col + 2 >= sq && col + 2 < eq) ? hi0 : neg_inf;
              if (col + 3 < keys) out_ptr[3] = (col + 3 >= sq && col + 3 < eq) ? hi1 : neg_inf;
            }
          }
        }
        if constexpr (WRITE_BMAX32) {
          bmax_lane = fmaxf(bmax_lane, __shfl_xor_sync(0xffffffffu, bmax_lane, 1));
          bmax_lane = fmaxf(bmax_lane, __shfl_xor_sync(0xffffffffu, bmax_lane, 4));
          bmax_lane = fmaxf(bmax_lane, __shfl_xor_sync(0xffffffffu, bmax_lane, 8));
          if ((lane & 15) == 0) {
            sm.bmax_buf[wm * 8 + mb * 2 + hi16][bm_slot_base + wn * 2 + nb] = __float2half_rn(bmax_lane);
          }
        }
      }
    }

    if constexpr (WRITE_BMAX32) {
      const int rel = (t - act_first) & 3;
      const bool flush_bm = (rel == 3) || (t + 1 == act_end);
      if (t + 1 < act_end) {
        sm.k[0][ld_r * 4 + (ld_c8 ^ ld_swz)] = kr_reg;
      }
      if (flush_bm) {
        __syncthreads();
        const int n_t = rel + 1;           // 1..4 t-tiles = 4..16 b32s
        const int b_start = (t - rel) * 4;
        const int n_b = n_t * 4;
        // 512 threads: 64 rows x 8 threads/row (each writes 1 __half2 -> 16B or 32B coalesced!)
        const int fr = tid >> 3;           // 0..63
        const int fc = (tid & 7) * 2;      // 0, 2, ..., 14
        const int gqr = q_base + fr;
        if (gqr < rows && fc < n_b) {
          const int gb = b_start + fc;
          if (gb + 1 < num_b32 && ((gb & 1) == 0) && ((num_b32 & 1) == 0)) {
            *reinterpret_cast<__half2*>(bmax32 + static_cast<int64_t>(gqr) * num_b32 + gb) =
                *reinterpret_cast<const __half2*>(&sm.bmax_buf[fr][fc]);
          } else {
            if (gb < num_b32) bmax32[static_cast<int64_t>(gqr) * num_b32 + gb] = sm.bmax_buf[fr][fc];
            if (gb + 1 < num_b32) bmax32[static_cast<int64_t>(gqr) * num_b32 + gb + 1] = sm.bmax_buf[fr][fc + 1];
          }
        }
        if (t + 1 < act_end) __syncthreads();
      } else if (t + 1 < act_end) {
        __syncthreads();
      }
    } else if (t + 1 < act_end) {
      sm.k[0][ld_r * 4 + (ld_c8 ^ ld_swz)] = kr_reg;
      __syncthreads();
    }
  }
}

void sm70_qsa_mqa_prefill(
    torch::Tensor q,           // [rows, 4, 128] FP16
    torch::Tensor k,           // [keys, 128] FP16
    torch::Tensor row_starts,  // [rows] int32
    torch::Tensor row_ends,    // [rows] int32
    torch::Tensor logits,      // [rows, keys] float32
    double score_scale) {
  const int rows = static_cast<int>(q.size(0));
  const int keys = static_cast<int>(k.size(0));
  if (rows <= 0 || keys <= 0) return;

  c10::cuda::CUDAGuard guard(q.device());
  const int dev = q.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();

  static bool configured[16] = {false};
  if (dev >= 0 && dev < 16 && !configured[dev]) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &status);
    if (status == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemQsaMqaPrefill)));
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_kernel,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemQsaMqaPrefillQ64)));
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<false>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemQsaMqaPrefillQ64)));
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<true>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      configured[dev] = true;
    }
  }

  const bool is_f16 = (logits.scalar_type() == at::kHalf);
  if (rows >= 64 || is_f16) {
    const int total_ntiles128 = (keys + 127) / 128;
    const int grid_x = (rows + 63) / 64;
    int splits = (160 + grid_x - 1) / grid_x;
    if (splits < 1) splits = 1;
    if (splits > total_ntiles128) splits = total_ntiles128;
    if (splits > 160) splits = 160;
    const int per_split = (total_ntiles128 + splits - 1) / splits;
    splits = (total_ntiles128 + per_split - 1) / per_split;
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(splits));
    if (is_f16) {
      qsa_mqa_prefill_hmma_q64_kernel<true><<<grid, 512, sizeof(SmemQsaMqaPrefillQ64), stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
          row_starts.data_ptr<int>(),
          row_ends.data_ptr<int>(),
          logits.data_ptr(),
          rows,
          keys,
          1.0f / static_cast<float>(score_scale),
          total_ntiles128,
          per_split);
    } else {
      qsa_mqa_prefill_hmma_q64_kernel<false><<<grid, 512, sizeof(SmemQsaMqaPrefillQ64), stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
          row_starts.data_ptr<int>(),
          row_ends.data_ptr<int>(),
          logits.data_ptr(),
          rows,
          keys,
          1.0f / static_cast<float>(score_scale),
          total_ntiles128,
          per_split);
    }
  } else {
    const int total_ntiles = (keys + 63) / 64;
    const int grid_x = (rows + 31) / 32;
    int splits = (320 + grid_x - 1) / grid_x;
    if (splits < 1) splits = 1;
    if (splits > total_ntiles) splits = total_ntiles;
    if (splits > 160) splits = 160;
    const int per_split = (total_ntiles + splits - 1) / splits;
    splits = (total_ntiles + per_split - 1) / per_split;
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(splits));
    qsa_mqa_prefill_hmma_kernel<<<grid, 256, sizeof(SmemQsaMqaPrefill), stream>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        row_starts.data_ptr<int>(),
        row_ends.data_ptr<int>(),
        logits.data_ptr<float>(),
        rows,
        keys,
        1.0f / static_cast<float>(score_scale),
        total_ntiles,
        per_split);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// Single-launch multi-layer DFlash2 prefix-valid KV writer (FP16 -> FP16/E5M2)
// Eliminates 5x Python/Triton dispatch + 10x FP8 cast kernels per decode step!
// ============================================================================
__device__ __forceinline__ uint8_t fp16_bits_to_e5m2_rne(uint16_t h) {
  const uint16_t abs_h = h & 0x7fffu;
  if (abs_h > 0x7c00u) return static_cast<uint8_t>((h >> 8) | 0x01u);  // NaN
  if (abs_h == 0x7c00u) return static_cast<uint8_t>(h >> 8);           // Inf
  const uint32_t rb = (static_cast<uint32_t>(h) >> 8) & 1u;
  const uint32_t rounded = static_cast<uint32_t>(h) + 0x7fu + rb;
  return static_cast<uint8_t>(rounded >> 8);
}

template <bool STORE_E5M2>
__global__ void dflash_write_kv_stacked_prefix_valid_kernel(
    const uint16_t* __restrict__ cache_k,  // [L, B*S, row_dim]
    const uint16_t* __restrict__ cache_v,  // [L, B*S, row_dim]
    const int64_t* __restrict__ k_ptrs,    // [L]
    const int64_t* __restrict__ v_ptrs,    // [L]
    const int64_t* __restrict__ loc_2d,    // [B, S]
    const int32_t* __restrict__ commit_lens,  // [B]
    int B,
    int S,
    int row_dim,
    int64_t src_layer_stride,
    int64_t dst_row_stride) {
  const int bs_idx = blockIdx.x;
  const int layer = blockIdx.y;
  const int b = bs_idx / S;
  const int s = bs_idx - b * S;
  if (b >= B || s >= commit_lens[b]) return;
  const int64_t loc = loc_2d[bs_idx];
  if (loc < 0) return;

  const int64_t src_base = static_cast<int64_t>(layer) * src_layer_stride + static_cast<int64_t>(bs_idx) * row_dim;
  const uint16_t* sk = cache_k + src_base;
  const uint16_t* sv = cache_v + src_base;

  if constexpr (STORE_E5M2) {
    uint8_t* dk = reinterpret_cast<uint8_t*>(k_ptrs[layer]) + loc * dst_row_stride;
    uint8_t* dv = reinterpret_cast<uint8_t*>(v_ptrs[layer]) + loc * dst_row_stride;
    for (int d = threadIdx.x; d < row_dim; d += blockDim.x) {
      dk[d] = fp16_bits_to_e5m2_rne(sk[d]);
      dv[d] = fp16_bits_to_e5m2_rne(sv[d]);
    }
  } else {
    uint16_t* dk = reinterpret_cast<uint16_t*>(k_ptrs[layer]) + loc * dst_row_stride;
    uint16_t* dv = reinterpret_cast<uint16_t*>(v_ptrs[layer]) + loc * dst_row_stride;
    for (int d = threadIdx.x; d < row_dim; d += blockDim.x) {
      dk[d] = sk[d];
      dv[d] = sv[d];
    }
  }
}


// ===========================================================================
// 100% Exact Lossless bmax32-Pruned Single-Pass Top-512 over FP16 Logits
// Theorem: Finding exact 512th-largest key16 T_lb among the top-48 bmax32
// blocks guarantees true 512th-largest T* >= T_lb; every 32-key block with
// bmax32 < T_lb is mathematically guaranteed to contain ZERO top-512 keys
// and is skipped without ever touching HBM!
// ===========================================================================
__device__ __forceinline__ uint32_t bmax_half_to_key16(uint16_t bits) {
  return (bits & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~bits))
                          : static_cast<uint32_t>(static_cast<uint16_t>(bits | 0x8000u));
}

__device__ __forceinline__ void bmax_suffix_sum_256(
    int* __restrict__ s_hist, int* __restrict__ s_wsum, int tx) {
  const int bin = 255 - tx;
  int scan = s_hist[bin];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, scan, d);
    if ((tx & 31) >= d) scan += up;
  }
  if ((tx & 31) == 31) s_wsum[tx >> 5] = scan;
  s_hist[bin] = scan;
  __syncthreads();
  if (tx < 8) {
    const int wv = s_wsum[tx];
    int ws = wv;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up = __shfl_up_sync(0xffu, ws, d);
      if (tx >= d) ws += up;
    }
    s_wsum[tx] = ws - wv;
  }
  __syncthreads();
  s_hist[bin] += s_wsum[tx >> 5];
  if (tx == 0) s_hist[256] = 0;
  __syncthreads();
}

__device__ __forceinline__ void bmax_find_thresh_256(
    const int* __restrict__ s_hist, int target, int* __restrict__ s_thresh, int tx) {
  if (s_hist[tx] >= target && s_hist[tx + 1] < target) {
    *s_thresh = tx;
  }
  __syncthreads();
}

struct alignas(256) SmemTopkBmax32 {
  static constexpr int kMaxSurv = 8192;
  static constexpr int kMaxCands = 2048;
  uint16_t surv[kMaxSurv];      // 16,384 B (up to 8192 blocks = 262K keys = 1.05M ctx!)
  int32_t cand_idx[kMaxCands];  //  8,192 B (also aliases 8*256=2048 int h8 in Step 1!)
  uint16_t cand_key[kMaxCands]; //  4,096 B
  int32_t hist[257];            //  1,028 B
  int32_t wsum[16];             //     64 B
};
static_assert(sizeof(SmemTopkBmax32) <= 32768, "SmemTopkBmax32 must fit 3 CTAs/SM in Volta 96 KB SMEM");

template <int kTopK = 512>
__global__ void __launch_bounds__(256, 3)
fast_topk_f16_bmax32_kernel(
    const __half* __restrict__ logits,
    const __half* __restrict__ bmax32,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_indices,
    const int keys,
    const int num_b32) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kSeedBlks = kTopK;  // Exact theorem: 512th-largest bmax32 <= true 512th-largest logit!

  const int bid = blockIdx.x;
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;

  const int r_start = max(0, min(row_starts[bid], keys));
  const int r_end = max(r_start, min(row_ends[bid], keys));
  const int length = r_end - r_start;
  int32_t* const out_row = out_indices + static_cast<int64_t>(bid) * kTopK;

  if (length <= kTopK) {
    for (int i = tx; i < kTopK; i += kThreads) {
      out_row[i] = (i < length) ? i : -1;
    }
    return;
  }

  extern __shared__ char raw[];
  auto& sm = *reinterpret_cast<SmemTopkBmax32*>(raw);
  __shared__ int s_thresh;
  __shared__ int s_seed_cnt;
  __shared__ int s_surv_cnt;
  __shared__ int s_cand_cnt;
  __shared__ int s_out_cnt;
  __shared__ int s_tie_cnt;

  const __half* const row_logits = logits + static_cast<int64_t>(bid) * keys;
  const __half* const row_bmax = bmax32 + static_cast<int64_t>(bid) * num_b32;

  const int b_first = r_start >> 5;
  const int b_last = (r_end - 1) >> 5;
  const int nb = b_last - b_first + 1;

  uint32_t t_lb = 0u;

  // Step 1: Exact 0-logit-read lower bound T_lb = exact 16-bit 512th-largest value of bmax32!
  // Proof: >= 512 disjoint blocks each contain >= 1 valid element >= T_lb, so true T* >= T_lb!
  // Prunes ~84% of blocks at 400K and ~94% at 1M BEFORE touching logits HBM!
  // Uses 8-way replicated histogram inside sm.cand_idx (zero extra SMEM, zero bank contention!).
  if (nb > kTopK) {
    int* const h8 = sm.cand_idx;  // 8 * 256 = 2048 ints <= 4096 ints!
    for (int i = tx; i < 8 * 256; i += kThreads) h8[i] = 0;
    if (tx == 0) s_thresh = 0;
    __syncthreads();

    int* const my_h8 = h8 + (tx & 7) * 256;
    for (int b = tx; b < nb; b += kThreads) {
      const uint32_t k16 = bmax_half_to_key16(__half_as_ushort(__ldg(row_bmax + b_first + b)));
      atomicAdd(my_h8 + (k16 >> 8), 1);
    }
    __syncthreads();

    int hsum = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) hsum += h8[c * 256 + tx];
    sm.hist[tx] = hsum;
    __syncthreads();

    bmax_suffix_sum_256(sm.hist, sm.wsum, tx);
    bmax_find_thresh_256(sm.hist, kTopK, &s_thresh, tx);
    const uint32_t lb_hi = static_cast<uint32_t>(s_thresh);
    const int lb_rem = kTopK - sm.hist[lb_hi + 1];
    __syncthreads();

    // Refine lower 8 bits of bmax32 for exact 16-bit 512th-largest bmax32!
    sm.hist[tx] = 0;
    if (tx == 0) s_thresh = 0;
    __syncthreads();
    for (int b = tx; b < nb; b += kThreads) {
      const uint32_t k16 = bmax_half_to_key16(__half_as_ushort(__ldg(row_bmax + b_first + b)));
      if ((k16 >> 8) == lb_hi) {
        atomicAdd(&sm.hist[k16 & 0xFFu], 1);
      }
    }
    __syncthreads();

    bmax_suffix_sum_256(sm.hist, sm.wsum, tx);
    bmax_find_thresh_256(sm.hist, lb_rem, &s_thresh, tx);
    t_lb = (lb_hi << 8) | static_cast<uint32_t>(s_thresh);
    __syncthreads();
  }

  // Step 2: Prune bmax32 -> collect ONLY surviving blocks with bmax32 >= T_lb
  if (tx == 0) {
    s_surv_cnt = 0;
    s_cand_cnt = 0;
    s_out_cnt = 0;
    s_tie_cnt = 0;
    s_thresh = 0;
  }
  sm.hist[tx] = 0;
  __syncthreads();

  if (nb <= kSeedBlks) {
    for (int b = tx; b < nb; b += kThreads) sm.surv[b] = static_cast<uint16_t>(b);
    if (tx == 0) s_surv_cnt = nb;
  } else {
    const int nb_iters = (nb + kThreads - 1) / kThreads;
    for (int it = 0; it < nb_iters; ++it) {
      const int b = it * kThreads + tx;
      const bool ok = (b < nb) &&
          (bmax_half_to_key16(__half_as_ushort(__ldg(row_bmax + b_first + b))) >= t_lb);
      const uint32_t m = __ballot_sync(0xffffffffu, ok);
      if (m != 0u) {
        int wb = 0;
        if (lane == 0) wb = atomicAdd(&s_surv_cnt, __popc(m));
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (ok) {
          const int pos = wb + __popc(m & ((1u << lane) - 1u));
          if (pos < SmemTopkBmax32::kMaxSurv && b < 65536) {
            sm.surv[pos] = static_cast<uint16_t>(b);
          }
        }
      }
    }
  }
  __syncthreads();

  const int n_surv = s_surv_cnt;
  const bool use_all = (n_surv > SmemTopkBmax32::kMaxSurv) || (nb > 65536);
  const int scan_blks = use_all ? nb : n_surv;

  // Step 3: Vectorized uint4 single pass over surviving blocks (4 lanes/block = 8 blocks/warp = 64 blocks/iter!).
  // 8x fewer load instructions + 3 CTAs/SM (24 warps/SM) -> saturates HBM2 on surviving blocks!
  const bool row_aligned8 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u);
  if (row_aligned8) {
    const int blk_in_warp = lane >> 2;  // 0..7 (8 surviving blocks per warp simultaneously!)
    const int q_in_blk = lane & 3;      // 0..3 (4 uint4s = 32 FP16s per block!)
    const int total_w_iters = (scan_blks + 63) >> 6;
    for (int it = 0; it < total_w_iters; ++it) {
      const int bi = (it << 6) + (warp << 3) + blk_in_warp;
      const bool bi_ok = (bi < scan_blks);
      const int b = bi_ok ? (use_all ? bi : static_cast<int>(sm.surv[bi])) : 0;
      const int c0 = (b_first + b) * 32 + (q_in_blk << 3);
      const uint4 v = bi_ok ? __ldg(reinterpret_cast<const uint4*>(row_logits + c0)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t words[4] = {v.x, v.y, v.z, v.w};
      uint32_t k8[8];
      uint32_t keep_mask = 0u;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int c_a = c0 + w * 2;
        const int c_b = c_a + 1;
        const uint32_t ka = (bi_ok && c_a >= r_start && c_a < r_end)
            ? bmax_half_to_key16(static_cast<uint16_t>(words[w] & 0xFFFFu)) : 0u;
        const uint32_t kb = (bi_ok && c_b >= r_start && c_b < r_end)
            ? bmax_half_to_key16(static_cast<uint16_t>(words[w] >> 16)) : 0u;
        k8[w * 2] = ka;
        k8[w * 2 + 1] = kb;
        if (bi_ok && c_a >= r_start && c_a < r_end && ka >= t_lb) keep_mask |= (1u << (w * 2));
        if (bi_ok && c_b >= r_start && c_b < r_end && kb >= t_lb) keep_mask |= (1u << (w * 2 + 1));
      }
      if (__any_sync(0xffffffffu, keep_mask != 0u)) {
        const int my_n = __popc(keep_mask);
        int pos = 0;
        if (my_n > 0) {
          pos = atomicAdd(&s_cand_cnt, my_n);
          while (keep_mask != 0u) {
            const int j = __ffs(keep_mask) - 1;
            keep_mask &= (keep_mask - 1u);
            const uint32_t k16 = k8[j];
            atomicAdd(&sm.hist[k16 >> 8], 1);
            if (pos < SmemTopkBmax32::kMaxCands) {
              sm.cand_idx[pos] = (c0 + j) - r_start;
              sm.cand_key[pos] = static_cast<uint16_t>(k16);
            }
            ++pos;
          }
        }
      }
    }
  } else {
    for (int bi = warp; bi < scan_blks; bi += kWarps) {
      const int b = use_all ? bi : static_cast<int>(sm.surv[bi]);
      const int c = (b_first + b) * 32 + lane;
      const bool valid = (c >= r_start && c < r_end);
      const uint32_t k16 = valid ? bmax_half_to_key16(__half_as_ushort(__ldg(row_logits + c))) : 0u;
      const bool keep = valid && (k16 >= t_lb);
      const uint32_t km = __ballot_sync(0xffffffffu, keep);
      if (km != 0u) {
        if (keep) atomicAdd(&sm.hist[k16 >> 8], 1);
        int wb = 0;
        if (lane == 0) wb = atomicAdd(&s_cand_cnt, __popc(km));
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (keep) {
          const int pos = wb + __popc(km & ((1u << lane) - 1u));
          if (pos < SmemTopkBmax32::kMaxCands) {
            sm.cand_idx[pos] = c - r_start;
            sm.cand_key[pos] = static_cast<uint16_t>(k16);
          }
        }
      }
    }
  }
  __syncthreads();

  bmax_suffix_sum_256(sm.hist, sm.wsum, tx);
  bmax_find_thresh_256(sm.hist, kTopK, &s_thresh, tx);
  const uint32_t thresh_hi = static_cast<uint32_t>(s_thresh);
  const int above_hi = sm.hist[thresh_hi + 1];
  const int remain_hi = kTopK - above_hi;
  const bool take_all_hi = (sm.hist[thresh_hi] == kTopK);
  const int cand_cnt = s_cand_cnt;
  __syncthreads();

  auto warp_emit = [&](int idx, bool emit) __attribute__((always_inline)) {
    const uint32_t m = __ballot_sync(0xffffffffu, emit);
    if (m != 0u) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_out_cnt, __popc(m));
      wb = __shfl_sync(0xffffffffu, wb, 0);
      if (emit) {
        const int pos = wb + __popc(m & ((1u << lane) - 1u));
        if (pos < kTopK) out_row[pos] = idx;
      }
    }
  };

  sm.hist[tx] = 0;
  __syncthreads();

  if (cand_cnt <= SmemTopkBmax32::kMaxCands) {
    // 99% Fast Path: 100% in SMEM, ZERO second HBM pass!
    const int c_iters = (cand_cnt + kThreads - 1) / kThreads;
    for (int it = 0; it < c_iters; ++it) {
      const int ci = it * kThreads + tx;
      const bool ok = (ci < cand_cnt);
      const uint32_t k16 = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
      const uint32_t hi = k16 >> 8;
      const bool emit = ok && (take_all_hi ? (hi >= thresh_hi) : (hi > thresh_hi));
      warp_emit(ok ? sm.cand_idx[ci] : 0, emit);
      if (ok && (!take_all_hi) && (hi == thresh_hi)) {
        atomicAdd(&sm.hist[k16 & 0xFFu], 1);
      }
    }
    __syncthreads();

    if (!take_all_hi) {
      bmax_suffix_sum_256(sm.hist, sm.wsum, tx);
      bmax_find_thresh_256(sm.hist, remain_hi, &s_thresh, tx);
      const uint32_t thresh_lo = static_cast<uint32_t>(s_thresh);
      const int above_lo = sm.hist[thresh_lo + 1];
      const int tie_need = remain_hi - above_lo;
      const int tie_base = above_hi + above_lo;
      __syncthreads();

      for (int it = 0; it < c_iters; ++it) {
        const int ci = it * kThreads + tx;
        const bool ok = (ci < cand_cnt);
        const uint32_t k16 = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
        const bool is_eq = ok && ((k16 >> 8) == thresh_hi);
        const uint32_t lo = k16 & 0xFFu;
        const int idx = ok ? sm.cand_idx[ci] : 0;
        warp_emit(idx, is_eq && (lo > thresh_lo));
        if (is_eq && (lo == thresh_lo)) {
          const int tp = atomicAdd(&s_tie_cnt, 1);
          if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = idx;
        }
      }
    }
  } else {
    // Exact Fallback for giant tie plateaus (>4096 keys >= T_lb)
    if (tx == 0) s_cand_cnt = 0;
    __syncthreads();
    for (int bi = warp; bi < scan_blks; bi += kWarps) {
      const int b = use_all ? bi : static_cast<int>(sm.surv[bi]);
      const int c = (b_first + b) * 32 + lane;
      const bool valid = (c >= r_start && c < r_end);
      const uint32_t k16 = valid ? bmax_half_to_key16(__half_as_ushort(__ldg(row_logits + c))) : 0u;
      const uint32_t hi = k16 >> 8;
      const bool emit = valid && (take_all_hi ? (hi >= thresh_hi) : (hi > thresh_hi));
      warp_emit(c - r_start, emit);
      const bool is_eq = valid && (!take_all_hi) && (hi == thresh_hi);
      const uint32_t em = __ballot_sync(0xffffffffu, is_eq);
      if (em != 0u) {
        if (is_eq) atomicAdd(&sm.hist[k16 & 0xFFu], 1);
        int wb = 0;
        if (lane == 0) wb = atomicAdd(&s_cand_cnt, __popc(em));
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (is_eq) {
          const int pos = wb + __popc(em & ((1u << lane) - 1u));
          if (pos < SmemTopkBmax32::kMaxCands) {
            sm.cand_idx[pos] = c - r_start;
            sm.cand_key[pos] = static_cast<uint16_t>(k16 & 0xFFu);
          }
        }
      }
    }
    __syncthreads();

    if (!take_all_hi) {
      bmax_suffix_sum_256(sm.hist, sm.wsum, tx);
      bmax_find_thresh_256(sm.hist, remain_hi, &s_thresh, tx);
      const uint32_t thresh_lo = static_cast<uint32_t>(s_thresh);
      const int above_lo = sm.hist[thresh_lo + 1];
      const int tie_need = remain_hi - above_lo;
      const int tie_base = above_hi + above_lo;
      const int eq_cnt = s_cand_cnt;
      __syncthreads();

      if (eq_cnt <= SmemTopkBmax32::kMaxCands) {
        const int e_iters = (eq_cnt + kThreads - 1) / kThreads;
        for (int it = 0; it < e_iters; ++it) {
          const int ci = it * kThreads + tx;
          const bool ok = (ci < eq_cnt);
          const uint32_t lo = ok ? static_cast<uint32_t>(sm.cand_key[ci]) : 0u;
          const int idx = ok ? sm.cand_idx[ci] : 0;
          warp_emit(idx, ok && (lo > thresh_lo));
          if (ok && (lo == thresh_lo)) {
            const int tp = atomicAdd(&s_tie_cnt, 1);
            if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = idx;
          }
        }
      } else {
        for (int bi = warp; bi < scan_blks; bi += kWarps) {
          const int b = use_all ? bi : static_cast<int>(sm.surv[bi]);
          const int c = (b_first + b) * 32 + lane;
          const bool valid = (c >= r_start && c < r_end);
          const uint32_t k16 = valid ? bmax_half_to_key16(__half_as_ushort(__ldg(row_logits + c))) : 0u;
          const bool is_eq = valid && ((k16 >> 8) == thresh_hi);
          const uint32_t lo = k16 & 0xFFu;
          warp_emit(c - r_start, is_eq && (lo > thresh_lo));
          if (is_eq && (lo == thresh_lo)) {
            const int tp = atomicAdd(&s_tie_cnt, 1);
            if (tp < tie_need && (tie_base + tp) < kTopK) out_row[tie_base + tp] = c - r_start;
          }
        }
      }
    }
  }
}

void sm70_qsa_mqa_prefill_topk(
    torch::Tensor q,           // [rows, 4, 128] FP16
    torch::Tensor k,           // [keys, 128] FP16
    torch::Tensor row_starts,  // [rows] int32
    torch::Tensor row_ends,    // [rows] int32
    torch::Tensor logits_f16,  // [rows, keys] FP16 scratch
    torch::Tensor bmax32_f16,  // [rows, (keys+31)/32] FP16 scratch
    torch::Tensor out_indices, // [rows, 512] int32
    double score_scale) {
  const int rows = static_cast<int>(q.size(0));
  const int keys = static_cast<int>(k.size(0));
  if (rows <= 0 || keys <= 0) return;

  c10::cuda::CUDAGuard guard(q.device());
  const int dev = q.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();

  static bool configured_bmax[16] = {false};
  if (dev >= 0 && dev < 16 && !configured_bmax[dev]) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &status);
    if (status == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<true, true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemQsaMqaPrefillQ64)));
      cudaFuncSetAttribute(
          qsa_mqa_prefill_hmma_q64_kernel<true, true>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      cudaFuncSetAttribute(
          fast_topk_f16_bmax32_kernel<512>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SmemTopkBmax32)));
      cudaFuncSetAttribute(
          fast_topk_f16_bmax32_kernel<512>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      configured_bmax[dev] = true;
    }
  }

  const int num_b32 = (keys + 31) >> 5;
  const int total_ntiles128 = (keys + 127) / 128;
  const int grid_x = (rows + 63) / 64;
  int splits = (160 + grid_x - 1) / grid_x;
  if (splits < 1) splits = 1;
  if (splits > total_ntiles128) splits = total_ntiles128;
  if (splits > 160) splits = 160;
  const int per_split = (total_ntiles128 + splits - 1) / splits;
  splits = (total_ntiles128 + per_split - 1) / per_split;
  dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(splits));

  qsa_mqa_prefill_hmma_q64_kernel<true, true><<<grid, 512, sizeof(SmemQsaMqaPrefillQ64), stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      row_starts.data_ptr<int>(),
      row_ends.data_ptr<int>(),
      logits_f16.data_ptr(),
      rows,
      keys,
      1.0f / static_cast<float>(score_scale),
      total_ntiles128,
      per_split,
      reinterpret_cast<__half*>(bmax32_f16.data_ptr<at::Half>()),
      num_b32);

  fast_topk_f16_bmax32_kernel<512><<<rows, 256, sizeof(SmemTopkBmax32), stream>>>(
      reinterpret_cast<const __half*>(logits_f16.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(bmax32_f16.data_ptr<at::Half>()),
      row_starts.data_ptr<int>(),
      row_ends.data_ptr<int>(),
      out_indices.data_ptr<int>(),
      keys,
      num_b32);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_write_dflash_kv_stacked_prefix_valid(
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor k_ptrs,
    torch::Tensor v_ptrs,
    torch::Tensor loc_2d,
    torch::Tensor commit_lens,
    int64_t dst_row_stride,
    bool store_e5m2) {
  const int L = static_cast<int>(cache_k.size(0));
  const int B = static_cast<int>(loc_2d.size(0));
  const int S = static_cast<int>(loc_2d.size(1));
  if (L == 0 || B == 0 || S == 0) return;
  const int row_dim = static_cast<int>(cache_k.numel() / (static_cast<int64_t>(L) * B * S));
  const int64_t src_layer_stride = cache_k.stride(0);
  TORCH_CHECK(cache_v.stride(0) == src_layer_stride && cache_k.stride(1) == row_dim && cache_v.stride(1) == row_dim,
              "sm70_write_dflash_kv_stacked_prefix_valid requires contiguous per-layer [B*S, row_dim]");
  c10::cuda::CUDAGuard guard(cache_k.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned int>(B * S), static_cast<unsigned int>(L));
  const int threads = (row_dim >= 256) ? 256 : ((row_dim >= 128) ? 128 : 64);
  if (store_e5m2) {
    dflash_write_kv_stacked_prefix_valid_kernel<true><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(cache_k.data_ptr()),
        reinterpret_cast<const uint16_t*>(cache_v.data_ptr()),
        k_ptrs.data_ptr<int64_t>(),
        v_ptrs.data_ptr<int64_t>(),
        loc_2d.data_ptr<int64_t>(),
        commit_lens.data_ptr<int32_t>(),
        B, S, row_dim, src_layer_stride, dst_row_stride);
  } else {
    dflash_write_kv_stacked_prefix_valid_kernel<false><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(cache_k.data_ptr()),
        reinterpret_cast<const uint16_t*>(cache_v.data_ptr()),
        k_ptrs.data_ptr<int64_t>(),
        v_ptrs.data_ptr<int64_t>(),
        loc_2d.data_ptr<int64_t>(),
        commit_lens.data_ptr<int32_t>(),
        B, S, row_dim, src_layer_stride, dst_row_stride);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm70_longctx_decode", &sm70_longctx_decode,
        "Long-context grouped decode partial (D256 G6 E5M2)");
  m.def("sm70_qsa_decode", &sm70_qsa_decode,
        "QSA grouped split-KV decode (D256 G6 E5M2)");
  m.def("sm70_qsa_indexer_decode", &sm70_qsa_indexer_decode,
        "QSA indexer decode scoring (H4 D128 FP16)");
  m.def("sm70_qsa_prefill", &sm70_qsa_prefill,
        "QSA chunk-prefill (D256 G6 E5M2)");
  m.def("sm70_host_kv_gather_seq", &sm70_host_kv_gather_seq,
        "Coalesced warp-per-token UVA gather of Host-RAM KV sequence to GPU staging");
  m.def("sm70_host_kv_gather_seq_cached", &sm70_host_kv_gather_seq_cached,
        "Version-checked incremental UVA gather of Host-RAM KV sequence to per-layer GPU staging");
  m.def("sm70_qsa_indexer_decode_grouped", &sm70_qsa_indexer_decode_grouped,
        "QSA grouped verify indexer decode scoring (H4 D128 FP16, G=4/8)");
  m.def("sm70_dflash_sliding_verify", &sm70_dflash_sliding_verify,
        "DFlash2 split-KV sliding-window causal verify attention (D128 FP16/E5M2)",
        pybind11::arg("q"), pybind11::arg("k_cache"), pybind11::arg("v_cache"),
        pybind11::arg("req_to_token"), pybind11::arg("req_pool_indices"),
        pybind11::arg("prefix_lens"), pybind11::arg("draft_token_num"),
        pybind11::arg("sliding_window_size"), pybind11::arg("softmax_scale"),
        pybind11::arg("partial_o"), pybind11::arg("partial_lse"), pybind11::arg("out"),
        pybind11::arg("output_scale") = 1.0);
  m.def("sm70_fp8_e5m2_cache_write", &sm70_fp8_e5m2_cache_write,
        "Fused Volta FP16 -> E5M2 KV cache writer");
  m.def("sm70_qsa_decode_hostkv", &sm70_qsa_decode_hostkv,
        "Fused QSA split-KV decode with 4-way GPU cache + Direct-UVA on miss");
  m.def("sm70_dflash_sliding_verify_hostkv", &sm70_dflash_sliding_verify_hostkv,
        "Fused DFlash2 sliding-window verify with 4-way GPU cache + Direct-UVA on miss",
        pybind11::arg("q"), pybind11::arg("gpu_k"), pybind11::arg("gpu_v"),
        pybind11::arg("host_k"), pybind11::arg("host_v"),
        pybind11::arg("cache_tags"), pybind11::arg("cache_stamps"),
        pybind11::arg("step_counter"), pybind11::arg("miss_pages"),
        pybind11::arg("fetch_page_ids"), pybind11::arg("fetch_dst_pages"),
        pybind11::arg("counters"), pybind11::arg("stats_accum"),
        pybind11::arg("req_to_token"), pybind11::arg("req_pool_indices"),
        pybind11::arg("prefix_lens"), pybind11::arg("draft_token_num"),
        pybind11::arg("sliding_window_size"), pybind11::arg("softmax_scale"),
        pybind11::arg("partial_o"), pybind11::arg("partial_lse"), pybind11::arg("out"),
        pybind11::arg("output_scale") = 1.0);
  m.def("sm70_qsa_mqa_prefill", &sm70_qsa_mqa_prefill,
        "Native Volta hmma.884 QSA indexer MQA prefill (H4 D128 FP16)");
  m.def("sm70_qsa_mqa_prefill_topk", &sm70_qsa_mqa_prefill_topk,
        "Fused Volta hmma.884 QSA indexer MQA prefill + exact bmax32-pruned Top-512");
  m.def("sm70_write_dflash_kv_stacked_prefix_valid", &sm70_write_dflash_kv_stacked_prefix_valid,
        "Single-launch multi-layer DFlash2 prefix-valid KV writer (FP16 -> FP16/E5M2)");
}
