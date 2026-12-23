// SM70 (Tesla V100) Active QSA Host-RAM KV Pool + 4-Way Set-Associative GPU Page Cache.
//
// Keeps the full 1M+ token KV pool in pinned Host RAM (zero-copy CUDA UVA) while
// maintaining a small 4-way set-associative GPU HBM2 page cache (page = 4 tokens).
// Supports:
//   1. Coherent UVA write + GPU cache write-through (FP16 -> FP8 E5M2 or FP16, D=256/128)
//   2. Prefix-valid UVA write + write-through (DFlash2 spec-v2 overlap commits)
//   3. 100% CUDA-Graph-compatible 4-way LRU resolve + deduped UVA miss fetch for:
//      - QSA sparse decode & DFlash2 target verify (topk indices, D=256)
//      - DFlash2 sliding-window verify (window <= 2048+T, D=128)
//   4. Lock-free 2-pass unique-page GPU staging for QSA g12 chunked prefill.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace sm70_host_kv {

constexpr int kPageTokens = 4;
constexpr int kWays = 8;

__device__ __forceinline__ uint32_t page_hash(int32_t page_id, uint32_t set_mask) {
  uint32_t h = static_cast<uint32_t>(page_id) * 2654435761u;
  return (h ^ (h >> 16)) & set_mask;
}

__device__ __forceinline__ uint8_t fp16_bits_to_e5m2_satfinite_rn(const uint16_t bits) {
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

__device__ __forceinline__ uint16_t scaled_half_bits(const __half value, const float scale) {
  if (scale == 1.f) {
    return __half_as_ushort(value);
  }
  return __half_as_ushort(__float2half_rn(__half2float(value) / scale));
}

// ---------------------------------------------------------------------------
// 1. Coherent UVA Write + GPU Cache Write-Through (E5M2 & FP16)
// ---------------------------------------------------------------------------

template <bool kIsE5M2, bool kPrefixValid>
__global__ void host_kv_write_kernel(
    const __half* __restrict__ src_k,
    const __half* __restrict__ src_v,
    uint8_t* __restrict__ host_k,
    uint8_t* __restrict__ host_v,
    uint8_t* __restrict__ gpu_k_cache,
    uint8_t* __restrict__ gpu_v_cache,
    const int32_t* __restrict__ cache_tags,
    const int64_t* __restrict__ locations,
    const int32_t* __restrict__ commit_lens,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    int row_dim,
    int block_size,
    uint32_t set_mask,
    int64_t src_k_stride,
    int64_t src_v_stride,
    int64_t cache_row_bytes,
    int32_t* __restrict__ slot_ver) {
  const int token = blockIdx.x;
  if constexpr (kPrefixValid) {
    const int bid = token / block_size;
    const int row = token - bid * block_size;
    if (row >= commit_lens[bid]) {
      return;
    }
  }
  const int64_t loc = locations[token];
  if (loc < 0) {
    return;
  }
  if (threadIdx.x == 0 && slot_ver != nullptr) {
    int32_t nv = slot_ver[loc] + 1;
    if (nv <= 0) nv = 1;
    slot_ver[loc] = nv;
  }

  // Probe 4-way GPU cache for coherent write-through on hit
  const int32_t page_id = static_cast<int32_t>(loc >> 2);
  const int32_t sub = static_cast<int32_t>(loc & 3);
  int32_t gpu_slot = -1;
  if (gpu_k_cache != nullptr && cache_tags != nullptr) {
    const uint32_t set = page_hash(page_id, set_mask);
    const int32_t base_way = static_cast<int32_t>(set * kWays);
#pragma unroll
    for (int w = 0; w < kWays; ++w) {
      if (cache_tags[base_way + w] == page_id) {
        gpu_slot = ((base_way + w) << 2) | sub;
        break;
      }
    }
  }

  const __half* k_in = src_k + static_cast<int64_t>(token) * src_k_stride;
  const __half* v_in = src_v + static_cast<int64_t>(token) * src_v_stride;
  uint8_t* hk_out = host_k + loc * cache_row_bytes;
  uint8_t* hv_out = host_v + loc * cache_row_bytes;
  uint8_t* gk_out = gpu_slot >= 0 ? (gpu_k_cache + static_cast<int64_t>(gpu_slot) * cache_row_bytes) : nullptr;
  uint8_t* gv_out = gpu_slot >= 0 ? (gpu_v_cache + static_cast<int64_t>(gpu_slot) * cache_row_bytes) : nullptr;

  if constexpr (kIsE5M2) {
    const float ks = k_scale == nullptr ? 1.f : *k_scale;
    const float vs = v_scale == nullptr ? 1.f : *v_scale;
    // Each thread packs 8 FP16 -> 8 E5M2 bytes (1 uint64_t coalesced PCIe write!)
    const int num_chunks = row_dim >> 3;
    for (int c = threadIdx.x; c < num_chunks; c += blockDim.x) {
      const int base = c << 3;
      uint64_t pk = 0;
      uint64_t pv = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint8_t bk = fp16_bits_to_e5m2_satfinite_rn(scaled_half_bits(k_in[base + i], ks));
        const uint8_t bv = fp16_bits_to_e5m2_satfinite_rn(scaled_half_bits(v_in[base + i], vs));
        pk |= static_cast<uint64_t>(bk) << (i * 8);
        pv |= static_cast<uint64_t>(bv) << (i * 8);
      }
      reinterpret_cast<uint64_t*>(hk_out)[c] = pk;
      reinterpret_cast<uint64_t*>(hv_out)[c] = pv;
      if (gk_out != nullptr) {
        reinterpret_cast<uint64_t*>(gk_out)[c] = pk;
        reinterpret_cast<uint64_t*>(gv_out)[c] = pv;
      }
    }
  } else {
    // FP16 path: each thread copies 8 FP16 = 16 bytes (uint4)
    const int num_chunks = row_dim >> 3;
    for (int c = threadIdx.x; c < num_chunks; c += blockDim.x) {
      const uint4 vk = reinterpret_cast<const uint4*>(k_in)[c];
      const uint4 vv = reinterpret_cast<const uint4*>(v_in)[c];
      reinterpret_cast<uint4*>(hk_out)[c] = vk;
      reinterpret_cast<uint4*>(hv_out)[c] = vv;
      if (gk_out != nullptr) {
        reinterpret_cast<uint4*>(gk_out)[c] = vk;
        reinterpret_cast<uint4*>(gv_out)[c] = vv;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. CUDA-Graph-Compatible 4-Way LRU Cache Resolve + UVA Miss Fetch
// ---------------------------------------------------------------------------

__global__ void begin_step_kernel(
    int32_t* __restrict__ step_counter,
    int32_t* __restrict__ counters) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int32_t s = step_counter[0] + 1;
    if (s <= 0) s = 1;
    step_counter[0] = s;
    counters[0] = 0;  // raw_miss_count
    counters[1] = 0;  // fetch_count
    counters[2] = 0;  // overflow_count
  }
}

__global__ void qsa_probe_kernel(
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ resolved_slots,
    int32_t* __restrict__ raw_miss_pages,
    int32_t* __restrict__ counters,
    int batch,
    int topk,
    int req_stride,
    uint32_t set_mask,
    int max_raw_misses) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  if (seq >= batch || tid >= topk) return;

  const int seq_len = seq_lens[seq];
  const int out_idx = seq * topk + tid;
  if (tid >= seq_len) {
    resolved_slots[out_idx] = -1;
    return;
  }
  const int logical = indices[out_idx];
  if (logical < 0 || logical >= seq_len) {
    resolved_slots[out_idx] = -1;
    return;
  }
  const int req_idx = req_indices[seq];
  const int32_t* req_row = req_to_token + static_cast<int64_t>(req_idx) * req_stride;
  const int32_t phys = req_row[logical];
  const int32_t page_id = phys >> 2;
  const int32_t sub = phys & 3;
  const uint32_t set = page_hash(page_id, set_mask);
  const int32_t base_way = static_cast<int32_t>(set * kWays);
  const int32_t step = step_counter[0];

#pragma unroll
  for (int w = 0; w < kWays; ++w) {
    if (cache_tags[base_way + w] == page_id) {
      cache_stamps[base_way + w] = step;
      resolved_slots[out_idx] = ((base_way + w) << 2) | sub;
      return;
    }
  }

  // Miss: encode -(phys + 2) for patch pass
  resolved_slots[out_idx] = -(phys + 2);
  bool emit = (tid == 0) || ((tid & 3) == 0);
  if (!emit) {
    const int prev_l = indices[out_idx - 1];
    if (prev_l < 0 || prev_l >= seq_len || (req_row[prev_l] >> 2) != page_id) {
      emit = true;
    }
  }
  if (emit) {
    const int idx = atomicAdd(&counters[0], 1);
    if (idx < max_raw_misses) {
      raw_miss_pages[idx] = page_id;
    }
  }
}

__global__ void window_probe_kernel(
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ resolved_slots,
    int32_t* __restrict__ raw_miss_pages,
    int32_t* __restrict__ counters,
    int batch,
    int draft_tokens,
    int sliding_window_size,
    int win_stride,
    int req_stride,
    uint32_t set_mask,
    int max_raw_misses) {
  const int off = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (b >= batch || off >= win_stride) return;

  const int prefix_len = prefix_lens[b];
  const int seq_len = prefix_len + draft_tokens;
  const int win_start =
      (sliding_window_size >= 0 && prefix_len > sliding_window_size)
          ? (prefix_len - sliding_window_size)
          : 0;
  const int win_len = seq_len - win_start;
  const int out_idx = b * win_stride + off;
  if (off >= win_len) {
    resolved_slots[out_idx] = 0;
    return;
  }

  const int req_idx = req_pool_indices[b];
  const int32_t* req_row = req_to_token + static_cast<int64_t>(req_idx) * req_stride;
  const int pos = win_start + off;
  const int32_t phys = req_row[pos];
  const int32_t page_id = phys >> 2;
  const int32_t sub = phys & 3;
  const uint32_t set = page_hash(page_id, set_mask);
  const int32_t base_way = static_cast<int32_t>(set * kWays);
  const int32_t step = step_counter[0];

#pragma unroll
  for (int w = 0; w < kWays; ++w) {
    if (cache_tags[base_way + w] == page_id) {
      cache_stamps[base_way + w] = step;
      resolved_slots[out_idx] = ((base_way + w) << 2) | sub;
      return;
    }
  }

  resolved_slots[out_idx] = -(phys + 2);
  bool emit = (off == 0) || (sub == 0);
  if (!emit) {
    if ((req_row[pos - 1] >> 2) != page_id) {
      emit = true;
    }
  }
  if (emit) {
    const int idx = atomicAdd(&counters[0], 1);
    if (idx < max_raw_misses) {
      raw_miss_pages[idx] = page_id;
    }
  }
}

// Single-thread deterministic LRU victim allocator + dedup + overflow fallback.
// Zero spinlocks, zero race conditions, < 0.3 us on normal 10-25 misses!
__global__ void alloc_victims_kernel(
    const int32_t* __restrict__ raw_miss_pages,
    int32_t* __restrict__ cache_tags,
    int32_t* __restrict__ cache_stamps,
    const int32_t* __restrict__ step_counter,
    int32_t* __restrict__ fetch_page_ids,
    int32_t* __restrict__ fetch_dst_pages,
    int32_t* __restrict__ overflow_keys,
    int32_t* __restrict__ overflow_slots,
    int32_t* __restrict__ counters,
    int32_t* __restrict__ stats_accum,
    int num_cache_pages,
    uint32_t set_mask,
    int max_raw_misses,
    int max_fetches,
    int max_overflow) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int raw_n = min(counters[0], max_raw_misses);
  if (raw_n <= 0) {
    if (stats_accum != nullptr) stats_accum[0] += 1;  // calls
    return;
  }

  const int32_t step = step_counter[0];
  int fetch_n = 0;
  int ov_n = 0;

  for (int i = 0; i < raw_n; ++i) {
    const int32_t p = raw_miss_pages[i];
    const uint32_t set = page_hash(p, set_mask);
    const int32_t base_way = static_cast<int32_t>(set * kWays);

    // 1. Already present (dedup across batch/verify rows)?
    bool found = false;
    int best_w = -1;
    uint32_t max_age = 0;
#pragma unroll
    for (int w = 0; w < kWays; ++w) {
      const int32_t tag = cache_tags[base_way + w];
      if (tag == p) {
        cache_stamps[base_way + w] = step;
        found = true;
        break;
      }
      const int32_t st = cache_stamps[base_way + w];
      if (st != step) {
        // Unused slot (tag == -1) wins immediately; else largest (step - st) = true LRU!
        const uint32_t age = (tag < 0) ? 0xffffffffu : static_cast<uint32_t>(step - st);
        if (best_w < 0 || age > max_age) {
          best_w = w;
          max_age = age;
        }
      }
    }
    if (found) continue;

    if (best_w >= 0) {
      const int32_t dst_page = base_way + best_w;
      cache_tags[dst_page] = p;
      cache_stamps[dst_page] = step;
      if (fetch_n < max_fetches) {
        fetch_page_ids[fetch_n] = p;
        fetch_dst_pages[fetch_n] = dst_page;
        fetch_n++;
      }
    } else {
      // Rare 5-way same-step set conflict -> dedup & place in overflow scratch!
      bool in_ov = false;
      for (int j = 0; j < ov_n; ++j) {
        if (overflow_keys[j] == p) {
          in_ov = true;
          break;
        }
      }
      if (!in_ov && ov_n < max_overflow && fetch_n < max_fetches) {
        const int32_t dst_page = num_cache_pages + ov_n;
        overflow_keys[ov_n] = p;
        overflow_slots[ov_n] = dst_page;
        ov_n++;
        fetch_page_ids[fetch_n] = p;
        fetch_dst_pages[fetch_n] = dst_page;
        fetch_n++;
      }
    }
  }

  counters[1] = fetch_n;
  counters[2] = ov_n;
  if (stats_accum != nullptr) {
    stats_accum[0] += 1;        // total calls
    stats_accum[1] += fetch_n;  // total unique fetched pages
    stats_accum[2] += ov_n;     // total overflow allocations
  }
}

// Coalesced warp-per-page UVA fetch from pinned Host RAM -> GPU cache.
// Page size = 4 tokens * row_bytes (D=256 E5M2 -> 1024 B K + 1024 B V; D=128 E5M2 -> 512 B K + 512 B V).
template <int kPageBytes>
__global__ void uva_fetch_pages_kernel(
    const uint8_t* __restrict__ host_k,
    const uint8_t* __restrict__ host_v,
    uint8_t* __restrict__ gpu_k_cache,
    uint8_t* __restrict__ gpu_v_cache,
    const int32_t* __restrict__ fetch_page_ids,
    const int32_t* __restrict__ fetch_dst_pages,
    const int32_t* __restrict__ counters,
    int explicit_count) {
  const int n = (counters != nullptr) ? counters[1] : explicit_count;
  const int tid_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int stride_warps = (gridDim.x * blockDim.x) >> 5;
  if (tid_warp >= n) return;
  const int lane = threadIdx.x & 31;

  constexpr int kU4PerPage = kPageBytes / 16;  // 64 for D256-E5M2, 32 for D128-E5M2, 128 for D256-FP16
  constexpr int kIters = kU4PerPage / 32;
  for (int warp_id = tid_warp; warp_id < n; warp_id += stride_warps) {
    const int32_t src_p = fetch_page_ids[warp_id];
    const int32_t dst_p = fetch_dst_pages != nullptr ? fetch_dst_pages[warp_id] : warp_id;

    const uint4* hk = reinterpret_cast<const uint4*>(host_k + static_cast<int64_t>(src_p) * kPageBytes);
    const uint4* hv = reinterpret_cast<const uint4*>(host_v + static_cast<int64_t>(src_p) * kPageBytes);
    uint4* gk = reinterpret_cast<uint4*>(gpu_k_cache + static_cast<int64_t>(dst_p) * kPageBytes);
    uint4* gv = reinterpret_cast<uint4*>(gpu_v_cache + static_cast<int64_t>(dst_p) * kPageBytes);

#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = i * 32 + lane;
      gk[idx] = hk[idx];
      gv[idx] = hv[idx];
    }
  }
}

__global__ void patch_resolved_kernel(
    int32_t* __restrict__ resolved_slots,
    const int32_t* __restrict__ cache_tags,
    const int32_t* __restrict__ overflow_keys,
    const int32_t* __restrict__ overflow_slots,
    const int32_t* __restrict__ counters,
    int total_elems,
    uint32_t set_mask) {
  if (counters[0] == 0) return;  // Fast exit on 100% cache hit!
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int32_t val = resolved_slots[idx];
  if (val >= -1) return;

  const int32_t phys = -val - 2;
  const int32_t page_id = phys >> 2;
  const int32_t sub = phys & 3;
  const uint32_t set = page_hash(page_id, set_mask);
  const int32_t base_way = static_cast<int32_t>(set * kWays);

#pragma unroll
  for (int w = 0; w < kWays; ++w) {
    if (cache_tags[base_way + w] == page_id) {
      resolved_slots[idx] = ((base_way + w) << 2) | sub;
      return;
    }
  }
  const int ov_n = counters[2];
  for (int j = 0; j < ov_n; ++j) {
    if (overflow_keys[j] == page_id) {
      resolved_slots[idx] = (overflow_slots[j] << 2) | sub;
      return;
    }
  }
  resolved_slots[idx] = -1;
}

// ---------------------------------------------------------------------------
// 3. Lock-Free 2-Pass Unique-Page Staging for QSA g12 Chunked Prefill
// ---------------------------------------------------------------------------

__global__ void stage_g12_insert_kernel(
    const int32_t* __restrict__ pages12,
    const int32_t* __restrict__ lens12,
    int32_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_vals,
    int32_t* __restrict__ unique_pages,
    int32_t* __restrict__ unique_count,
    int num_groups,
    int pages_stride,
    uint32_t ht_mask,
    int max_staged_pages) {
  const int g = blockIdx.y;
  if (g >= num_groups) return;
  const int len = min(lens12[g] >> 2, pages_stride);
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= len) return;

  if (*((volatile int32_t*)unique_count) > max_staged_pages) return;
  const int32_t p = pages12[static_cast<int64_t>(g) * pages_stride + j];
  if (p < 0) return;

  uint32_t h = page_hash(p, ht_mask);
  for (uint32_t probe = 0; probe <= ht_mask; ++probe) {
    if ((probe & 15u) == 15u && *((volatile int32_t*)unique_count) > max_staged_pages) return;
    const uint32_t slot = (h + probe) & ht_mask;
    const int32_t cur = ht_keys[slot];
    if (cur == p) return;
    if (cur == -1) {
      const int32_t old = atomicCAS(&ht_keys[slot], -1, p);
      if (old == p) return;
      if (old == -1) {
        const int32_t u = atomicAdd(unique_count, 1);
        ht_vals[slot] = u;
        if (u < max_staged_pages) {
          unique_pages[u] = p;
        }
        return;
      }
    }
  }
}

__global__ void stage_g12_remap_kernel(
    int32_t* __restrict__ pages12,
    const int32_t* __restrict__ lens12,
    const int32_t* __restrict__ ht_keys,
    const int32_t* __restrict__ ht_vals,
    const int32_t* __restrict__ unique_count,
    int num_groups,
    int pages_stride,
    uint32_t ht_mask,
    int max_staged_pages) {
  if (unique_count[0] > max_staged_pages) return;
  const int g = blockIdx.y;
  if (g >= num_groups) return;
  const int len = min(lens12[g] >> 2, pages_stride);
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= len) return;

  const int64_t off = static_cast<int64_t>(g) * pages_stride + j;
  const int32_t p = pages12[off];
  if (p < 0) return;

  uint32_t h = page_hash(p, ht_mask);
  for (uint32_t probe = 0; probe <= ht_mask; ++probe) {
    const uint32_t slot = (h + probe) & ht_mask;
    if (ht_keys[slot] == p) {
      pages12[off] = ht_vals[slot];
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Host Launch Wrappers
// ---------------------------------------------------------------------------

void dispatch_uva_fetch(
    const uint8_t* host_k,
    const uint8_t* host_v,
    uint8_t* gpu_k_cache,
    uint8_t* gpu_v_cache,
    const int32_t* fetch_page_ids,
    const int32_t* fetch_dst_pages,
    const int32_t* counters,
    int explicit_count,
    int max_warps,
    int page_bytes,
    cudaStream_t stream) {
  if (max_warps <= 0) return;
  constexpr int kWarpsPerBlock = 4;
  const int grid = (max_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int threads = kWarpsPerBlock * 32;
  if (page_bytes == 1024) {
    uva_fetch_pages_kernel<1024><<<grid, threads, 0, stream>>>(
        host_k, host_v, gpu_k_cache, gpu_v_cache,
        fetch_page_ids, fetch_dst_pages, counters, explicit_count);
  } else if (page_bytes == 512) {
    uva_fetch_pages_kernel<512><<<grid, threads, 0, stream>>>(
        host_k, host_v, gpu_k_cache, gpu_v_cache,
        fetch_page_ids, fetch_dst_pages, counters, explicit_count);
  } else if (page_bytes == 2048) {
    uva_fetch_pages_kernel<2048><<<grid, threads, 0, stream>>>(
        host_k, host_v, gpu_k_cache, gpu_v_cache,
        fetch_page_ids, fetch_dst_pages, counters, explicit_count);
  } else {
    TORCH_CHECK(false, "Unsupported page_bytes for SM70 UVA fetch: ", page_bytes);
  }
}

void sm70_host_kv_write(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor gpu_k_cache,
    torch::Tensor gpu_v_cache,
    torch::Tensor cache_tags,
    torch::Tensor locations,
    c10::optional<torch::Tensor> k_scale,
    c10::optional<torch::Tensor> v_scale,
    c10::optional<torch::Tensor> commit_lens,
    int64_t block_size,
    c10::optional<torch::Tensor> slot_ver = c10::nullopt) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && locations.is_cuda(),
              "sm70_host_kv_write inputs/locations must be CUDA tensors");
  TORCH_CHECK(host_k.is_pinned() || host_k.is_cuda(),
              "sm70_host_kv_write host_k must be pinned CPU or CUDA");
  TORCH_CHECK(host_v.is_pinned() || host_v.is_cuda(),
              "sm70_host_kv_write host_v must be pinned CPU or CUDA");
  if (key.size(0) == 0) return;

  c10::cuda::CUDAGuard guard(key.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const bool is_e5m2 = host_k.scalar_type() == torch::kUInt8;
  const int64_t row_dim64 = key.numel() / key.size(0);
  TORCH_CHECK(row_dim64 % 8 == 0, "row_dim must be a multiple of 8");
  const int row_dim = static_cast<int>(row_dim64);
  const int64_t cache_row_bytes = row_dim * (is_e5m2 ? 1 : 2);
  const int num_sets = static_cast<int>(cache_tags.numel() / kWays);
  const uint32_t set_mask = static_cast<uint32_t>(num_sets - 1);
  const int threads = std::min(128, std::max(32, row_dim >> 3));

  const float* ks_ptr = k_scale.has_value() ? k_scale->data_ptr<float>() : nullptr;
  const float* vs_ptr = v_scale.has_value() ? v_scale->data_ptr<float>() : nullptr;
  const int32_t* cl_ptr = commit_lens.has_value() ? commit_lens->data_ptr<int32_t>() : nullptr;
  uint8_t* gk_ptr = gpu_k_cache.numel() > 0 ? reinterpret_cast<uint8_t*>(gpu_k_cache.data_ptr()) : nullptr;
  uint8_t* gv_ptr = gpu_v_cache.numel() > 0 ? reinterpret_cast<uint8_t*>(gpu_v_cache.data_ptr()) : nullptr;
  const int32_t* tags_ptr = cache_tags.numel() > 0 ? cache_tags.data_ptr<int32_t>() : nullptr;
  int32_t* sver_ptr = (slot_ver.has_value() && slot_ver->numel() > 0) ? slot_ver->data_ptr<int32_t>() : nullptr;

  auto launch = [&](auto e5m2_tag, auto pv_tag) {
    host_kv_write_kernel<decltype(e5m2_tag)::value, decltype(pv_tag)::value><<<
        static_cast<unsigned int>(key.size(0)), threads, 0, stream>>>(
        reinterpret_cast<const __half*>(key.data_ptr()),
        reinterpret_cast<const __half*>(value.data_ptr()),
        reinterpret_cast<uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<uint8_t*>(host_v.data_ptr()),
        gk_ptr, gv_ptr, tags_ptr,
        locations.data_ptr<int64_t>(), cl_ptr, ks_ptr, vs_ptr,
        row_dim, static_cast<int>(block_size), set_mask,
        key.stride(0), value.stride(0), cache_row_bytes, sver_ptr);
  };

  if (is_e5m2) {
    if (cl_ptr != nullptr) launch(std::true_type{}, std::true_type{});
    else launch(std::true_type{}, std::false_type{});
  } else {
    if (cl_ptr != nullptr) launch(std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_host_kv_resolve_qsa(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor gpu_k_cache,
    torch::Tensor gpu_v_cache,
    torch::Tensor cache_tags,
    torch::Tensor cache_stamps,
    torch::Tensor step_counter,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor indices,
    torch::Tensor seq_lens,
    torch::Tensor resolved_slots,
    torch::Tensor raw_miss_pages,
    torch::Tensor fetch_page_ids,
    torch::Tensor fetch_dst_pages,
    torch::Tensor overflow_keys,
    torch::Tensor overflow_slots,
    torch::Tensor counters,
    c10::optional<torch::Tensor> stats_accum) {
  c10::cuda::CUDAGuard guard(indices.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const int batch = static_cast<int>(indices.size(0));
  const int topk = static_cast<int>(indices.size(1));
  const int req_stride = static_cast<int>(req_to_token.size(1));
  const int num_cache_pages = static_cast<int>(cache_tags.numel());
  const int num_sets = num_cache_pages / kWays;
  const uint32_t set_mask = static_cast<uint32_t>(num_sets - 1);
  const int max_raw = static_cast<int>(raw_miss_pages.numel());
  const int max_fetch = static_cast<int>(fetch_page_ids.numel());
  const int max_ov = static_cast<int>(overflow_keys.numel());
  const int page_bytes = static_cast<int>(host_k.stride(0) * host_k.element_size() * kPageTokens);
  int32_t* stats_ptr = stats_accum.has_value() ? stats_accum->data_ptr<int32_t>() : nullptr;

  begin_step_kernel<<<1, 1, 0, stream>>>(
      step_counter.data_ptr<int32_t>(), counters.data_ptr<int32_t>());

  dim3 probe_grid((topk + 127) / 128, batch);
  qsa_probe_kernel<<<probe_grid, 128, 0, stream>>>(
      req_to_token.data_ptr<int32_t>(),
      req_indices.data_ptr<int32_t>(),
      indices.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(),
      step_counter.data_ptr<int32_t>(),
      resolved_slots.data_ptr<int32_t>(),
      raw_miss_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      batch, topk, req_stride, set_mask, max_raw);

  alloc_victims_kernel<<<1, 1, 0, stream>>>(
      raw_miss_pages.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(),
      step_counter.data_ptr<int32_t>(),
      fetch_page_ids.data_ptr<int32_t>(),
      fetch_dst_pages.data_ptr<int32_t>(),
      overflow_keys.data_ptr<int32_t>(),
      overflow_slots.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      stats_ptr,
      num_cache_pages, set_mask, max_raw, max_fetch, max_ov);

  const int max_warps = std::min(max_fetch, batch * ((topk + 3) / 4 + 4));
  dispatch_uva_fetch(
      reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
      reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
      reinterpret_cast<uint8_t*>(gpu_k_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(gpu_v_cache.data_ptr()),
      fetch_page_ids.data_ptr<int32_t>(),
      fetch_dst_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      0, max_warps, page_bytes, stream);

  const int total_elems = batch * topk;
  patch_resolved_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      resolved_slots.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      overflow_keys.data_ptr<int32_t>(),
      overflow_slots.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      total_elems, set_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_host_kv_resolve_window(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor gpu_k_cache,
    torch::Tensor gpu_v_cache,
    torch::Tensor cache_tags,
    torch::Tensor cache_stamps,
    torch::Tensor step_counter,
    torch::Tensor req_to_token,
    torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens,
    int64_t draft_tokens,
    int64_t sliding_window_size,
    torch::Tensor resolved_slots,
    torch::Tensor raw_miss_pages,
    torch::Tensor fetch_page_ids,
    torch::Tensor fetch_dst_pages,
    torch::Tensor overflow_keys,
    torch::Tensor overflow_slots,
    torch::Tensor counters,
    c10::optional<torch::Tensor> stats_accum) {
  c10::cuda::CUDAGuard guard(prefix_lens.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const int batch = static_cast<int>(prefix_lens.numel());
  const int win_stride = static_cast<int>(resolved_slots.size(1));
  const int req_stride = static_cast<int>(req_to_token.size(1));
  const int num_cache_pages = static_cast<int>(cache_tags.numel());
  const int num_sets = num_cache_pages / kWays;
  const uint32_t set_mask = static_cast<uint32_t>(num_sets - 1);
  const int max_raw = static_cast<int>(raw_miss_pages.numel());
  const int max_fetch = static_cast<int>(fetch_page_ids.numel());
  const int max_ov = static_cast<int>(overflow_keys.numel());
  const int page_bytes = static_cast<int>(host_k.stride(0) * host_k.element_size() * kPageTokens);
  int32_t* stats_ptr = stats_accum.has_value() ? stats_accum->data_ptr<int32_t>() : nullptr;

  begin_step_kernel<<<1, 1, 0, stream>>>(
      step_counter.data_ptr<int32_t>(), counters.data_ptr<int32_t>());

  dim3 probe_grid((win_stride + 127) / 128, batch);
  window_probe_kernel<<<probe_grid, 128, 0, stream>>>(
      req_to_token.data_ptr<int32_t>(),
      req_pool_indices.data_ptr<int32_t>(),
      prefix_lens.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(),
      step_counter.data_ptr<int32_t>(),
      resolved_slots.data_ptr<int32_t>(),
      raw_miss_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      batch, static_cast<int>(draft_tokens), static_cast<int>(sliding_window_size),
      win_stride, req_stride, set_mask, max_raw);

  alloc_victims_kernel<<<1, 1, 0, stream>>>(
      raw_miss_pages.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      cache_stamps.data_ptr<int32_t>(),
      step_counter.data_ptr<int32_t>(),
      fetch_page_ids.data_ptr<int32_t>(),
      fetch_dst_pages.data_ptr<int32_t>(),
      overflow_keys.data_ptr<int32_t>(),
      overflow_slots.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      stats_ptr,
      num_cache_pages, set_mask, max_raw, max_fetch, max_ov);

  const int max_warps = std::min(max_fetch, batch * ((win_stride + 3) / 4 + 4));
  dispatch_uva_fetch(
      reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
      reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
      reinterpret_cast<uint8_t*>(gpu_k_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(gpu_v_cache.data_ptr()),
      fetch_page_ids.data_ptr<int32_t>(),
      fetch_dst_pages.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      0, max_warps, page_bytes, stream);

  const int total_elems = batch * win_stride;
  patch_resolved_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      resolved_slots.data_ptr<int32_t>(),
      cache_tags.data_ptr<int32_t>(),
      overflow_keys.data_ptr<int32_t>(),
      overflow_slots.data_ptr<int32_t>(),
      counters.data_ptr<int32_t>(),
      total_elems, set_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t sm70_host_kv_stage_g12(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor pages12,
    torch::Tensor lens12,
    torch::Tensor ht_keys,
    torch::Tensor ht_vals,
    torch::Tensor unique_pages,
    torch::Tensor unique_count,
    torch::Tensor staged_k,
    torch::Tensor staged_v) {
  c10::cuda::CUDAGuard guard(pages12.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const int num_groups = static_cast<int>(pages12.size(0));
  const int pages_stride = static_cast<int>(pages12.size(1));
  const uint32_t ht_mask = static_cast<uint32_t>(ht_keys.numel() - 1);
  const int max_staged = static_cast<int>(staged_k.size(0));
  const int page_bytes = static_cast<int>(host_k.stride(0) * host_k.element_size() * kPageTokens);

  cudaMemsetAsync(ht_keys.data_ptr<int32_t>(), 0xFF,
                  static_cast<size_t>(ht_keys.numel()) * sizeof(int32_t), stream);
  cudaMemsetAsync(unique_count.data_ptr<int32_t>(), 0,
                  sizeof(int32_t), stream);

  dim3 grid((pages_stride + 255) / 256, num_groups);
  stage_g12_insert_kernel<<<grid, 256, 0, stream>>>(
      pages12.data_ptr<int32_t>(),
      lens12.data_ptr<int32_t>(),
      ht_keys.data_ptr<int32_t>(),
      ht_vals.data_ptr<int32_t>(),
      unique_pages.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      num_groups, pages_stride, ht_mask, max_staged);

  stage_g12_remap_kernel<<<grid, 256, 0, stream>>>(
      pages12.data_ptr<int32_t>(),
      lens12.data_ptr<int32_t>(),
      ht_keys.data_ptr<int32_t>(),
      ht_vals.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      num_groups, pages_stride, ht_mask, max_staged);

  // Sync the 4-byte unique_count (prefill is eager, not CUDA-graphed)
  int32_t u_host = 0;
  cudaMemcpyAsync(&u_host, unique_count.data_ptr<int32_t>(), sizeof(int32_t),
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  if (u_host > 0 && u_host <= max_staged) {
    dispatch_uva_fetch(
        reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
        reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
        reinterpret_cast<uint8_t*>(staged_k.data_ptr()),
        reinterpret_cast<uint8_t*>(staged_v.data_ptr()),
        unique_pages.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        u_host, u_host, page_bytes, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return static_cast<int64_t>(u_host);
}


int64_t sm70_host_kv_stage_g12_plan(
    torch::Tensor pages12,
    torch::Tensor lens12,
    torch::Tensor ht_keys,
    torch::Tensor ht_vals,
    torch::Tensor unique_pages,
    torch::Tensor unique_count,
    int64_t max_staged_pages) {
  c10::cuda::CUDAGuard guard(pages12.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const int num_groups = static_cast<int>(pages12.size(0));
  const int pages_stride = static_cast<int>(pages12.size(1));
  const uint32_t ht_mask = static_cast<uint32_t>(ht_keys.numel() - 1);
  const int max_staged = static_cast<int>(max_staged_pages);

  cudaMemsetAsync(ht_keys.data_ptr<int32_t>(), 0xFF,
                  static_cast<size_t>(ht_keys.numel()) * sizeof(int32_t), stream);
  cudaMemsetAsync(unique_count.data_ptr<int32_t>(), 0,
                  sizeof(int32_t), stream);

  dim3 grid((pages_stride + 255) / 256, num_groups);
  stage_g12_insert_kernel<<<grid, 256, 0, stream>>>(
      pages12.data_ptr<int32_t>(),
      lens12.data_ptr<int32_t>(),
      ht_keys.data_ptr<int32_t>(),
      ht_vals.data_ptr<int32_t>(),
      unique_pages.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      num_groups, pages_stride, ht_mask, max_staged);

  stage_g12_remap_kernel<<<grid, 256, 0, stream>>>(
      pages12.data_ptr<int32_t>(),
      lens12.data_ptr<int32_t>(),
      ht_keys.data_ptr<int32_t>(),
      ht_vals.data_ptr<int32_t>(),
      unique_count.data_ptr<int32_t>(),
      num_groups, pages_stride, ht_mask, max_staged);

  int32_t u_host = 0;
  cudaMemcpyAsync(&u_host, unique_count.data_ptr<int32_t>(), sizeof(int32_t),
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return static_cast<int64_t>(u_host);
}

void sm70_host_kv_stage_g12_fetch(
    torch::Tensor host_k,
    torch::Tensor host_v,
    torch::Tensor unique_pages,
    torch::Tensor staged_k,
    torch::Tensor staged_v,
    int64_t num_unique) {
  if (num_unique <= 0) return;
  c10::cuda::CUDAGuard guard(staged_k.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int page_bytes = static_cast<int>(host_k.stride(0) * host_k.element_size() * kPageTokens);
  const int u = static_cast<int>(num_unique);
  dispatch_uva_fetch(
      reinterpret_cast<const uint8_t*>(host_k.data_ptr()),
      reinterpret_cast<const uint8_t*>(host_v.data_ptr()),
      reinterpret_cast<uint8_t*>(staged_k.data_ptr()),
      reinterpret_cast<uint8_t*>(staged_v.data_ptr()),
      unique_pages.data_ptr<int32_t>(),
      nullptr,
      nullptr,
      u, u, page_bytes, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm70_host_kv

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("write", &sm70_host_kv::sm70_host_kv_write,
        "Coherent UVA write + 4-way GPU cache write-through (E5M2/FP16, optional prefix_valid)",
        pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("host_k"), pybind11::arg("host_v"),
        pybind11::arg("gpu_k_cache"), pybind11::arg("gpu_v_cache"),
        pybind11::arg("cache_tags"), pybind11::arg("locations"),
        pybind11::arg("k_scale") = c10::nullopt,
        pybind11::arg("v_scale") = c10::nullopt,
        pybind11::arg("commit_lens") = c10::nullopt,
        pybind11::arg("block_size") = 1,
        pybind11::arg("slot_ver") = c10::nullopt);
  m.def("resolve_qsa", &sm70_host_kv::sm70_host_kv_resolve_qsa,
        "CUDA-Graph-compatible 4-way LRU QSA sparse decode cache resolve + UVA miss fetch");
  m.def("resolve_window", &sm70_host_kv::sm70_host_kv_resolve_window,
        "CUDA-Graph-compatible 4-way LRU sliding-window cache resolve + UVA miss fetch");
  m.def("stage_g12_plan", &sm70_host_kv::sm70_host_kv_stage_g12_plan,
        "Plan & remap unique Page4 IDs for g12 prefill");
  m.def("stage_g12_fetch", &sm70_host_kv::sm70_host_kv_stage_g12_fetch,
        "Coalesced UVA fetch of planned unique Page4 blocks into exact-sized GPU staging buffer");
  m.def("stage_g12", &sm70_host_kv::sm70_host_kv_stage_g12,
        "Lock-free 2-pass unique-page GPU staging for QSA g12 prefill");
}
