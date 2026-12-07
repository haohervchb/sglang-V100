// Roofline-saturating vectorized fast top-k for Volta (SM70) and newer GPUs:
//   - 8-way bank-replicated SMEM 256-bin FP16 coarse histogram + register
//     zero/-inf fast-skip (eliminates SMEM atomic bank contention completely)
//   - 16-byte float4 coalesced loads + warp __any_sync skip in collect pass
//   - 100% exact 32-bit float refinement (handles arbitrary ties & distributions)
//   - Self-resetting multi-CTA Split-K mode for small-batch long-context decode
//     (saturates all 80 V100 SMs; 100% CUDA-graph safe, zero cudaMemsetAsync)
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kRadix8 = 256;
constexpr uint32_t kHistCopies = 8;      // 8 * 256 * 4B = 8 KB SMEM
constexpr uint32_t kSingleThreads = 512;
constexpr uint32_t kSplitThreads = 256;
constexpr int kSingleSmemCands = 4096;
constexpr int kRefineSmemCands = 4096;
constexpr int kSplitMaxCands = 32768;
constexpr int kMetaStride = 8;  // [thresh8, remain, out_cnt, cand_cnt, min_u, max_u, take_all1, pad]

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

struct FastTopKSplitKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int32_t* __restrict__ d_hist;            // [B, 2048] (uses first 256 per row; self-resetting)
  int32_t* __restrict__ d_done;            // [B]       (zero-initialized, self-resetting)
  uint32_t* __restrict__ d_meta;           // [B, kMetaStride]
  int32_t* __restrict__ d_cands;           // [B, kSplitMaxCands]
  int64_t input_stride;
  int32_t splits;
};

SGL_DEVICE uint32_t convert_to_uint8(float x) {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                        : static_cast<uint16_t>(bits | 0x8000u);
  return static_cast<uint32_t>(key >> 8);
}

SGL_DEVICE uint32_t convert_to_uint32(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Fast 2-barrier descending suffix sum over 256 bins (works for BLOCK_SIZE >= 256).
// After return: s_hist[b] = sum_{j=b}^{255} count[j], s_hist[256] = 0.
template <int BLOCK_SIZE>
SGL_DEVICE void suffix_sum_256(int* __restrict__ s_hist, int* __restrict__ s_warp_sums, int tx) {
  if (tx < 256) {
    const int bin = 255 - tx;
    const int val = s_hist[bin];
    int scan = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, scan, d);
      if ((tx & 31) >= d) scan += up;
    }
    if ((tx & 31) == 31) {
      s_warp_sums[tx >> 5] = scan;
    }
    s_hist[bin] = scan;
  }
  __syncthreads();

  if (tx < 8) {
    const int wv = s_warp_sums[tx];
    int ws = wv;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up = __shfl_up_sync(0xffu, ws, d);
      if (tx >= d) ws += up;
    }
    s_warp_sums[tx] = ws - wv;
  }
  __syncthreads();

  if (tx < 256) {
    const int bin = 255 - tx;
    s_hist[bin] += s_warp_sums[tx >> 5];
  }
  if (tx == 0) {
    s_hist[256] = 0;
  }
  __syncthreads();
}

template <int BLOCK_SIZE>
SGL_DEVICE void find_threshold_256(
    const int* __restrict__ s_hist, int target, int* __restrict__ s_thresh, int tx) {
  if (tx < 256) {
    if (s_hist[tx] >= target && s_hist[tx + 1] < target) {
      *s_thresh = tx;
    }
  }
  __syncthreads();
}

template <int BLOCK_SIZE>
SGL_DEVICE void warp_emit_idx(
    int* __restrict__ dst, int* __restrict__ counter, int idx_val, bool pred) {
  const unsigned m = __ballot_sync(0xffffffffu, pred);
  if (!m) return;
  const int lane = threadIdx.x & 31;
  const int leader = __ffs(m) - 1;
  int base = 0;
  if (lane == leader) {
    base = ::atomicAdd(counter, __popc(m));
  }
  base = __shfl_sync(m, base, leader);
  if (pred) {
    const int off = __popc(m & ((1u << lane) - 1u));
    dst[base + off] = idx_val;
  }
}

template <int BLOCK_SIZE>
SGL_DEVICE void warp_emit_cand(
    int* __restrict__ dst,
    int* __restrict__ counter,
    int cap,
    uint32_t* __restrict__ min_u_ptr,
    uint32_t* __restrict__ max_u_ptr,
    int idx_val,
    uint32_t u_val,
    bool pred) {
  const unsigned m = __ballot_sync(0xffffffffu, pred);
  if (!m) return;
  const int lane = threadIdx.x & 31;
  const int leader = __ffs(m) - 1;
  int base = 0;
  if (lane == leader) {
    base = ::atomicAdd(counter, __popc(m));
  }
  base = __shfl_sync(m, base, leader);

  uint32_t lmin = pred ? u_val : 0xffffffffu;
  uint32_t lmax = pred ? u_val : 0u;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, d));
    lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, d));
  }
  if (lane == leader) {
    ::atomicMin(min_u_ptr, lmin);
    ::atomicMax(max_u_ptr, lmax);
  }
  if (pred) {
    const int pos = base + __popc(m & ((1u << lane) - 1u));
    if (pos < cap) {
      dst[pos] = idx_val;
    }
  }
}

template <int kTopK, int BLOCK_SIZE>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const int tx = threadIdx.x;
  for (int i = tx; i < kTopK; i += BLOCK_SIZE) {
    indice[i] = (i < length) ? i : -1;
  }
}

// 8-way bank-replicated histogram pass over [c_begin, c_end) into s_h8[8][256],
// then reduced into s_hist[0..255].
template <int BLOCK_SIZE>
SGL_DEVICE void hist8_range_f4(
    const float* __restrict__ base,
    int c_begin,
    int c_end,
    int* __restrict__ s_h8,  // [8 * 256] zeroed on entry
    int* __restrict__ s_hist,
    int tx) {
  int* const my_h = s_h8 + (tx & 7) * 256;
  const int len = c_end - c_begin;
  if (len > 0) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base + c_begin);
    const int misalign = static_cast<int>((addr >> 2) & 3u);
    const int head = min(len, (4 - misalign) & 3);
    if (tx < head) {
      ::atomicAdd(&my_h[convert_to_uint8(__ldg(base + c_begin + tx))], 1);
    }

    const int vec_start = c_begin + head;
    const int rem = c_end - vec_start;
    const int vec_cnt = rem >> 2;
    const float4* __restrict__ f4_ptr = reinterpret_cast<const float4*>(base + vec_start);

    int zero_cnt = 0;
    int ninf_cnt = 0;
    for (int vi = tx; vi < vec_cnt; vi += BLOCK_SIZE) {
      const float4 v = __ldg(f4_ptr + vi);
      // Fast-path +0.0f (bits==0) and -inf (bits==0xff800000) in registers!
      const uint32_t ix = __float_as_uint(v.x);
      const uint32_t iy = __float_as_uint(v.y);
      const uint32_t iz = __float_as_uint(v.z);
      const uint32_t iw = __float_as_uint(v.w);
      if (ix == 0u) ++zero_cnt; else if (ix == 0xff800000u) ++ninf_cnt; else ::atomicAdd(&my_h[convert_to_uint8(v.x)], 1);
      if (iy == 0u) ++zero_cnt; else if (iy == 0xff800000u) ++ninf_cnt; else ::atomicAdd(&my_h[convert_to_uint8(v.y)], 1);
      if (iz == 0u) ++zero_cnt; else if (iz == 0xff800000u) ++ninf_cnt; else ::atomicAdd(&my_h[convert_to_uint8(v.z)], 1);
      if (iw == 0u) ++zero_cnt; else if (iw == 0xff800000u) ++ninf_cnt; else ::atomicAdd(&my_h[convert_to_uint8(v.w)], 1);
    }

    if (zero_cnt) ::atomicAdd(&my_h[128], zero_cnt);  // +0.0f -> FP16 0x0000 -> key 0x8000 -> bin 128
    if (ninf_cnt) ::atomicAdd(&my_h[3], ninf_cnt);    // -inf -> FP16 0xfc00 -> key 0x03ff -> bin 3

    const int tail_start = vec_start + (vec_cnt << 2);
    const int tail = c_end - tail_start;
    if (tx < tail) {
      ::atomicAdd(&my_h[convert_to_uint8(__ldg(base + tail_start + tx))], 1);
    }
  }
  __syncthreads();

  if (tx < 256) {
    int sum = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      sum += s_h8[c * 256 + tx];
    }
    s_hist[tx] = sum;
  }
  __syncthreads();
}

// Vectorized 16-byte aligned collect pass with warp __any_sync skip!
template <int BLOCK_SIZE>
SGL_DEVICE void collect8_range_f4(
    const float* __restrict__ base,
    int c_begin,
    int c_end,
    uint32_t thresh8,
    bool take_all1,
    int* __restrict__ indice,
    int* __restrict__ out_cnt_ptr,
    int* __restrict__ cands,
    int* __restrict__ cand_cnt_ptr,
    int cand_cap,
    uint32_t* __restrict__ min_u_ptr,
    uint32_t* __restrict__ max_u_ptr,
    int tx) {
  const int len = c_end - c_begin;
  if (len <= 0) return;

  auto handle_one = [&](int idx, float val, bool ok) __attribute__((always_inline)) {
    const uint32_t bin = ok ? convert_to_uint8(val) : 0u;
    const bool gt = ok && (take_all1 ? (bin >= thresh8) : (bin > thresh8));
    warp_emit_idx<BLOCK_SIZE>(indice, out_cnt_ptr, idx, gt);
    if (!take_all1) {
      const bool eq = ok && (bin == thresh8);
      const uint32_t u = eq ? convert_to_uint32(val) : 0u;
      warp_emit_cand<BLOCK_SIZE>(
          cands, cand_cnt_ptr, cand_cap, min_u_ptr, max_u_ptr, idx, u, eq);
    }
  };

  const uintptr_t addr = reinterpret_cast<uintptr_t>(base + c_begin);
  const int misalign = static_cast<int>((addr >> 2) & 3u);
  const int head = min(len, (4 - misalign) & 3);
  if (head > 0) {
    const bool ok = (tx < head);
    const int idx = c_begin + tx;
    handle_one(idx, ok ? __ldg(base + idx) : 0.f, ok);
  }

  const int vec_start = c_begin + head;
  const int rem = c_end - vec_start;
  const int vec_cnt = rem >> 2;
  const float4* __restrict__ f4_ptr = reinterpret_cast<const float4*>(base + vec_start);

  for (int vbase = 0; vbase < vec_cnt; vbase += BLOCK_SIZE) {
    const int vi = vbase + tx;
    const bool ok = (vi < vec_cnt);
    const int idx0 = vec_start + (vi << 2);
    const float4 v = ok ? __ldg(f4_ptr + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
    const uint32_t b0 = ok ? convert_to_uint8(v.x) : 0u;
    const uint32_t b1 = ok ? convert_to_uint8(v.y) : 0u;
    const uint32_t b2 = ok ? convert_to_uint8(v.z) : 0u;
    const uint32_t b3 = ok ? convert_to_uint8(v.w) : 0u;
    const bool any_hit = ok && ((b0 >= thresh8) || (b1 >= thresh8) || (b2 >= thresh8) || (b3 >= thresh8));
    if (__any_sync(0xffffffffu, any_hit)) {
      const bool g0 = ok && (take_all1 ? (b0 >= thresh8) : (b0 > thresh8));
      const bool g1 = ok && (take_all1 ? (b1 >= thresh8) : (b1 > thresh8));
      const bool g2 = ok && (take_all1 ? (b2 >= thresh8) : (b2 > thresh8));
      const bool g3 = ok && (take_all1 ? (b3 >= thresh8) : (b3 > thresh8));
      if (__any_sync(0xffffffffu, g0 || g1 || g2 || g3)) {
        warp_emit_idx<BLOCK_SIZE>(indice, out_cnt_ptr, idx0 + 0, g0);
        warp_emit_idx<BLOCK_SIZE>(indice, out_cnt_ptr, idx0 + 1, g1);
        warp_emit_idx<BLOCK_SIZE>(indice, out_cnt_ptr, idx0 + 2, g2);
        warp_emit_idx<BLOCK_SIZE>(indice, out_cnt_ptr, idx0 + 3, g3);
      }
      if (!take_all1) {
        const bool e0 = ok && (b0 == thresh8);
        const bool e1 = ok && (b1 == thresh8);
        const bool e2 = ok && (b2 == thresh8);
        const bool e3 = ok && (b3 == thresh8);
        if (__any_sync(0xffffffffu, e0 || e1 || e2 || e3)) {
          warp_emit_cand<BLOCK_SIZE>(cands, cand_cnt_ptr, cand_cap, min_u_ptr, max_u_ptr, idx0 + 0, e0 ? convert_to_uint32(v.x) : 0u, e0);
          warp_emit_cand<BLOCK_SIZE>(cands, cand_cnt_ptr, cand_cap, min_u_ptr, max_u_ptr, idx0 + 1, e1 ? convert_to_uint32(v.y) : 0u, e1);
          warp_emit_cand<BLOCK_SIZE>(cands, cand_cnt_ptr, cand_cap, min_u_ptr, max_u_ptr, idx0 + 2, e2 ? convert_to_uint32(v.z) : 0u, e2);
          warp_emit_cand<BLOCK_SIZE>(cands, cand_cnt_ptr, cand_cap, min_u_ptr, max_u_ptr, idx0 + 3, e3 ? convert_to_uint32(v.w) : 0u, e3);
        }
      }
    }
  }

  const int tail_start = vec_start + (vec_cnt << 2);
  const int tail = c_end - tail_start;
  if (tail > 0) {
    const bool ok = (tx < tail);
    const int idx = tail_start + tx;
    handle_one(idx, ok ? __ldg(base + idx) : 0.f, ok);
  }
}

// Exact 32-bit 4-byte radix refinement (skipping constant top bytes automatically!).
// Guaranteed 100% exact on arbitrary float32 distributions, ties, and >cand_cap inputs.
template <int BLOCK_SIZE>
SGL_DEVICE void refine_32bit(
    const float* __restrict__ base,
    int length,
    int* __restrict__ indice,
    int out_cnt,
    int remain,
    uint32_t thresh8,
    const int* __restrict__ cand_ptr,
    int cand_cnt,
    int cand_cap,
    uint32_t min_u,
    uint32_t max_u,
    int* __restrict__ s_hist,
    int* __restrict__ s_warp_sums,
    int* __restrict__ s_buf0,
    int* __restrict__ s_buf1) {
  if (remain <= 0) return;
  const int tx = threadIdx.x;

  if (min_u == max_u && cand_cnt >= remain && cand_cap >= remain) {
    for (int i = tx; i < remain; i += BLOCK_SIZE) {
      indice[out_cnt + i] = cand_ptr[i];
    }
    __syncthreads();
    return;
  }

  __shared__ int s_out;
  __shared__ int s_thresh;
  __shared__ int s_next_cnt;
  __shared__ uint32_t s_next_min;
  __shared__ uint32_t s_next_max;
  __shared__ int s_tie_rem;

  if (tx == 0) s_out = out_cnt;
  __syncthreads();

  const int* cur_ptr = cand_ptr;
  int cur_cnt = cand_cnt;
  int cur_cap = cand_cap;
  uint32_t cur_min = min_u;
  uint32_t cur_max = max_u;
  int cur_remain = remain;
  uint32_t matched_prefix = 0u;
  int matched_bits = 0;  // top matched bits of uint32 u (for >cur_cap fallback)

  int buf_sel = 0;
  for (int round = 0; round < 4; ++round) {
    const int shift = 24 - round * 8;
    // Skip bytes where all candidates already have identical bits!
    if (((cur_min ^ cur_max) >> shift) == 0u) {
      matched_prefix |= (cur_min & (0xffu << shift));
      matched_bits += 8;
      continue;
    }

    if (tx <= 256) s_hist[tx] = 0;
    if (tx == 0) {
      s_next_cnt = 0;
      s_next_min = 0xffffffffu;
      s_next_max = 0u;
    }
    __syncthreads();

    const bool use_buf = (cur_cnt <= cur_cap);
    const uint32_t prefix_mask = matched_bits == 0 ? 0u : (0xffffffffu << (32 - matched_bits));

    if (use_buf) {
      for (int i = tx; i < cur_cnt; i += BLOCK_SIZE) {
        const uint32_t u = convert_to_uint32(__ldg(base + cur_ptr[i]));
        ::atomicAdd(&s_hist[(u >> shift) & 0xffu], 1);
      }
    } else {
      for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        const float val = __ldg(base + idx);
        if (convert_to_uint8(val) == thresh8) {
          const uint32_t u = convert_to_uint32(val);
          if ((u & prefix_mask) == matched_prefix) {
            ::atomicAdd(&s_hist[(u >> shift) & 0xffu], 1);
          }
        }
      }
    }
    __syncthreads();

    suffix_sum_256<BLOCK_SIZE>(s_hist, s_warp_sums, tx);
    find_threshold_256<BLOCK_SIZE>(s_hist, cur_remain, &s_thresh, tx);

    const uint32_t th = static_cast<uint32_t>(s_thresh);
    const int above = s_hist[th + 1];
    const int next_rem = cur_remain - above;
    const bool take_all = (s_hist[th] == cur_remain);
    const bool is_last = (round == 3);
    if (tx == 0 && is_last) {
      s_tie_rem = next_rem;
    }
    __syncthreads();

    int* next_buf = (buf_sel == 0) ? s_buf0 : s_buf1;
    buf_sel ^= 1;

    if (use_buf) {
      for (int base_i = 0; base_i < cur_cnt; base_i += BLOCK_SIZE) {
        const int i = base_i + tx;
        const bool ok = (i < cur_cnt);
        const int idx = ok ? cur_ptr[i] : 0;
        const uint32_t u = ok ? convert_to_uint32(__ldg(base + idx)) : 0u;
        const uint32_t bin = (u >> shift) & 0xffu;
        const bool gt = ok && (take_all ? (bin >= th) : (bin > th));
        warp_emit_idx<BLOCK_SIZE>(indice, &s_out, idx, gt);
        if (!take_all) {
          const bool eq = ok && (bin == th);
          if (is_last) {
            if (eq && ::atomicSub(&s_tie_rem, 1) > 0) {
              indice[::atomicAdd(&s_out, 1)] = idx;
            }
          } else {
            warp_emit_cand<BLOCK_SIZE>(
                next_buf, &s_next_cnt, kRefineSmemCands, &s_next_min, &s_next_max, idx, u, eq);
          }
        }
      }
    } else {
      for (int base_i = 0; base_i < length; base_i += BLOCK_SIZE) {
        const int idx = base_i + tx;
        const bool ok = (idx < length);
        const float val = ok ? __ldg(base + idx) : 0.f;
        const bool in_b = ok && (convert_to_uint8(val) == thresh8);
        const uint32_t u = in_b ? convert_to_uint32(val) : 0u;
        const bool match = in_b && ((u & prefix_mask) == matched_prefix);
        const uint32_t bin = (u >> shift) & 0xffu;
        const bool gt = match && (take_all ? (bin >= th) : (bin > th));
        warp_emit_idx<BLOCK_SIZE>(indice, &s_out, idx, gt);
        if (!take_all) {
          const bool eq = match && (bin == th);
          if (is_last) {
            if (eq && ::atomicSub(&s_tie_rem, 1) > 0) {
              indice[::atomicAdd(&s_out, 1)] = idx;
            }
          } else {
            warp_emit_cand<BLOCK_SIZE>(
                next_buf, &s_next_cnt, kRefineSmemCands, &s_next_min, &s_next_max, idx, u, eq);
          }
        }
      }
    }
    __syncthreads();

    if (take_all || is_last || next_rem <= 0) return;

    cur_ptr = next_buf;
    cur_cnt = s_next_cnt;
    cur_cap = kRefineSmemCands;
    cur_min = s_next_min;
    cur_max = s_next_max;
    cur_remain = next_rem;
    matched_prefix |= (th << shift);
    matched_bits += 8;

    if (cur_min == cur_max && cur_cnt >= cur_remain && cur_cap >= cur_remain) {
      const int base_out = s_out;
      for (int i = tx; i < cur_remain; i += BLOCK_SIZE) {
        indice[base_out + i] = cur_ptr[i];
      }
      __syncthreads();
      return;
    }
  }
}

// ============================================================================
// Single-CTA per row kernel (prefill B > 32 or short L_buf < 4096).
// 512 threads, ~41 KB SMEM -> 2 CTAs/SM on V100.
// ============================================================================
struct alignas(128) SingleCtaSmem {
  union {
    int h8[kHistCopies * kRadix8];
    int buf1[kRefineSmemCands];  // reused during refinement after h8 is done!
  } u;
  int hist[kRadix8 + 1];
  int warp_sums[16];
  int cands[kSingleSmemCands];
};

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(kSingleThreads, 2) void fast_topk_kernel(
    const FastTopKParams __grid_constant__ params) {
  device::PDLWaitPrimary<kUsePDL>();

  const uint64_t bid = static_cast<uint64_t>(blockIdx.x);
  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[bid];
  const int length = params.lengths[bid];
  int32_t* const indice = params.indices + bid * kTopK;
  const float* const base = params.input + bid * params.input_stride + row_start;

  if (length <= kTopK) {
    naive_topk<kTopK, kSingleThreads>(indice, length);
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  extern __shared__ char raw_smem[];
  auto& sm = *reinterpret_cast<SingleCtaSmem*>(raw_smem);
  __shared__ int s_thresh8;
  __shared__ int s_out_cnt;
  __shared__ int s_cand_cnt;
  __shared__ uint32_t s_min_u;
  __shared__ uint32_t s_max_u;

  const int tx = threadIdx.x;
  for (int i = tx; i < static_cast<int>(kHistCopies * kRadix8); i += kSingleThreads) {
    sm.u.h8[i] = 0;
  }
  if (tx == 0) {
    s_out_cnt = 0;
    s_cand_cnt = 0;
    s_min_u = 0xffffffffu;
    s_max_u = 0u;
  }
  __syncthreads();

  hist8_range_f4<kSingleThreads>(base, 0, length, sm.u.h8, sm.hist, tx);
  suffix_sum_256<kSingleThreads>(sm.hist, sm.warp_sums, tx);
  find_threshold_256<kSingleThreads>(sm.hist, kTopK, &s_thresh8, tx);

  const uint32_t thresh8 = static_cast<uint32_t>(s_thresh8);
  const int above1 = sm.hist[thresh8 + 1];
  const int remain1 = kTopK - above1;
  const bool take_all1 = (sm.hist[thresh8] == kTopK);
  __syncthreads();

  collect8_range_f4<kSingleThreads>(
      base,
      0,
      length,
      thresh8,
      take_all1,
      indice,
      &s_out_cnt,
      sm.cands,
      &s_cand_cnt,
      kSingleSmemCands,
      &s_min_u,
      &s_max_u,
      tx);
  __syncthreads();

  if (!take_all1) {
    refine_32bit<kSingleThreads>(
        base,
        length,
        indice,
        s_out_cnt,
        remain1,
        thresh8,
        sm.cands,
        s_cand_cnt,
        kSingleSmemCands,
        s_min_u,
        s_max_u,
        sm.hist,
        sm.warp_sums,
        sm.u.buf1,
        sm.cands);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Multi-CTA 80-SM Split-K TopK for small-batch long-context decode (B <= 32).
// Only 256 bins per row in d_hist -> 8x faster global flush & suffix sum!
// ============================================================================
template <int kTopK>
__global__ __launch_bounds__(kSplitThreads, 6) void fast_topk_splitk_hist_kernel(
    const FastTopKSplitKParams __grid_constant__ params) {
  const int b = blockIdx.y;
  const int s = blockIdx.x;
  const int splits = params.splits;
  const int tx = threadIdx.x;
  const int length = params.lengths[b];

  if (length <= kTopK) {
    if (s == 0) {
      naive_topk<kTopK, kSplitThreads>(params.indices + static_cast<uint64_t>(b) * kTopK, length);
    }
    return;
  }

  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[b];
  const float* const base = params.input + static_cast<uint64_t>(b) * params.input_stride + row_start;

  __shared__ int s_h8[kHistCopies * kRadix8];  // 8 KB -> 8+ CTAs/SM!
  __shared__ int s_hist[kRadix8 + 1];
  __shared__ int s_warp_sums[8];
  __shared__ int s_is_last;
  __shared__ int s_thresh8;

  for (int i = tx; i < static_cast<int>(kHistCopies * kRadix8); i += kSplitThreads) {
    s_h8[i] = 0;
  }
  __syncthreads();

  const int chunk = (length + splits - 1) / splits;
  const int c_begin = s * chunk;
  const int c_end = min(length, c_begin + chunk);

  hist8_range_f4<kSplitThreads>(base, c_begin, c_end, s_h8, s_hist, tx);

  int32_t* const g_hist = params.d_hist + static_cast<size_t>(b) * kRadix8;
  if (s_hist[tx] > 0) {
    ::atomicAdd(g_hist + tx, s_hist[tx]);
  }
  __threadfence();
  __syncthreads();

  if (tx == 0) {
    const int prev = ::atomicAdd(&params.d_done[b], 1);
    s_is_last = (prev == splits - 1) ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) return;

  s_hist[tx] = g_hist[tx];
  g_hist[tx] = 0;
  if (tx == 0) {
    params.d_done[b] = 0;
  }
  __syncthreads();

  suffix_sum_256<kSplitThreads>(s_hist, s_warp_sums, tx);
  find_threshold_256<kSplitThreads>(s_hist, kTopK, &s_thresh8, tx);

  if (tx == 0) {
    const uint32_t thresh8 = static_cast<uint32_t>(s_thresh8);
    const int above1 = s_hist[thresh8 + 1];
    const int remain1 = kTopK - above1;
    const uint32_t take_all1 = (s_hist[thresh8] == kTopK) ? 1u : 0u;
    uint32_t* const meta = params.d_meta + static_cast<size_t>(b) * kMetaStride;
    meta[0] = thresh8;
    meta[1] = static_cast<uint32_t>(remain1);
    meta[2] = 0u;
    meta[3] = 0u;
    meta[4] = 0xffffffffu;
    meta[5] = 0u;
    meta[6] = take_all1;
  }
}

template <int kTopK>
__global__ __launch_bounds__(kSplitThreads, 3) void fast_topk_splitk_collect_kernel(
    const FastTopKSplitKParams __grid_constant__ params) {
  const int b = blockIdx.y;
  const int s = blockIdx.x;
  const int splits = params.splits;
  const int tx = threadIdx.x;
  const int length = params.lengths[b];
  if (length <= kTopK) return;

  const int row_start = params.row_starts == nullptr ? 0 : params.row_starts[b];
  const float* const base = params.input + static_cast<uint64_t>(b) * params.input_stride + row_start;
  int32_t* const indice = params.indices + static_cast<uint64_t>(b) * kTopK;
  uint32_t* const meta = params.d_meta + static_cast<size_t>(b) * kMetaStride;
  int32_t* const g_cands = params.d_cands + static_cast<size_t>(b) * kSplitMaxCands;

  const uint32_t thresh8 = meta[0];
  const int remain1 = static_cast<int>(meta[1]);
  const bool take_all1 = (meta[6] != 0u);

  const int chunk = (length + splits - 1) / splits;
  const int c_begin = s * chunk;
  const int c_end = min(length, c_begin + chunk);

  if (c_begin < c_end) {
    collect8_range_f4<kSplitThreads>(
        base,
        c_begin,
        c_end,
        thresh8,
        take_all1,
        indice,
        reinterpret_cast<int*>(&meta[2]),
        g_cands,
        reinterpret_cast<int*>(&meta[3]),
        kSplitMaxCands,
        &meta[4],
        &meta[5],
        tx);
  }
  __threadfence();
  __syncthreads();

  __shared__ int s_is_last;
  if (tx == 0) {
    const int prev = ::atomicAdd(&params.d_done[b], 1);
    s_is_last = (prev == splits - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tx == 0) {
    params.d_done[b] = 0;
  }
  if (take_all1) return;

  extern __shared__ char raw_smem[];
  int* const s_hist = reinterpret_cast<int*>(raw_smem);
  int* const s_warp_sums = s_hist + (kRadix8 + 1);
  int* const s_buf0 = s_warp_sums + 16;
  int* const s_buf1 = s_buf0 + kRefineSmemCands;

  refine_32bit<kSplitThreads>(
      base,
      length,
      indice,
      static_cast<int>(meta[2]),
      remain1,
      thresh8,
      g_cands,
      static_cast<int>(meta[3]),
      kSplitMaxCands,
      meta[4],
      meta[5],
      s_hist,
      s_warp_sums,
      s_buf0,
      s_buf1);
}

}  // namespace fast_topk_detail

template <int kTopK, bool kUsePDL>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;
  static constexpr auto splitk_hist = fast_topk_detail::fast_topk_splitk_hist_kernel<kTopK>;
  static constexpr auto splitk_collect = fast_topk_detail::fast_topk_splitk_collect_kernel<kTopK>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_starts);
    TensorMatcher({B, kTopK})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    if (num_rows == 0) return;
    LaunchKernel(
        num_rows,
        fast_topk_detail::kSingleThreads,
        device.unwrap(),
        sizeof(fast_topk_detail::SingleCtaSmem))
        .enable_pdl(kUsePDL)(kernel, params);
  }

  static void
  run_splitk(
      const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView d_hist,
      const tvm::ffi::TensorView d_done,
      const tvm::ffi::TensorView d_meta,
      const tvm::ffi::TensorView d_cands,
      int64_t splits_in) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_starts);
    TensorMatcher({B, kTopK})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const uint32_t num_rows = static_cast<uint32_t>(B.unwrap());
    if (num_rows == 0) return;
    const uint32_t splits = static_cast<uint32_t>(splits_in);

    const auto params = fast_topk_detail::FastTopKSplitKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .d_hist = static_cast<int32_t*>(d_hist.data_ptr()),
        .d_done = static_cast<int32_t*>(d_done.data_ptr()),
        .d_meta = static_cast<uint32_t*>(d_meta.data_ptr()),
        .d_cands = static_cast<int32_t*>(d_cands.data_ptr()),
        .input_stride = S.unwrap(),
        .splits = static_cast<int32_t>(splits),
    };

    const dim3 grid(splits, num_rows, 1);
    const size_t collect_smem =
        (fast_topk_detail::kRadix8 + 1 + 16 + 2 * fast_topk_detail::kRefineSmemCands) * sizeof(int);
    LaunchKernel(grid, fast_topk_detail::kSplitThreads, device.unwrap(), 0)(
        splitk_hist, params);
    LaunchKernel(grid, fast_topk_detail::kSplitThreads, device.unwrap(), collect_smem)(
        splitk_collect, params);
  }
};

}  // namespace sglang
