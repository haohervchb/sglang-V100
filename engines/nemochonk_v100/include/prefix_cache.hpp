#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "config.hpp"

namespace nc {

// ============================================================================
// ZDR-Safe Volatile Memory Zeroing (prevents compiler elision)
// ============================================================================
void secure_zero(void* ptr, size_t nbytes) noexcept;

// ============================================================================
// Pure C++20 RFC 7693 BLAKE2b-128 Incremental Cryptographic Hasher (zero deps)
// Used for per-API-key isolated prefix cache keys & vision image keys.
// ============================================================================
struct Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const Hash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
  bool operator!=(const Hash128& o) const noexcept { return !(*this == o); }
};

struct Hash128Hasher {
  size_t operator()(const Hash128& k) const noexcept {
    uint64_t x = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<size_t>(x);
  }
};

class Blake2b128 {
 public:
  Blake2b128();
  void reset();
  void update(const void* data, size_t len);
  Hash128 finalize() const;  // Non-destructive snapshot (allows incremental chained checkpoints!)

  static Hash128 hash_bytes(const void* data, size_t len);

 private:
  void compress(const uint8_t block[128], bool last);
  uint64_t h_[8]{};
  uint64_t t_[2]{};
  uint8_t buf_[128]{};
  size_t buflen_ = 0;
};

// Binding of a multimodal image into a prompt token stream (for collision-free prefix hashing)
struct ImagePrefixBinding {
  int32_t at = 0;      // First [IMG] token position in prompt
  int32_t n = 0;       // Total image span length (h * (w + 1))
  Hash128 img_hash{};  // Cryptographic BLAKE2b-128 of encoded/pixel image content
};

// Exact per-rank byte sizes for NemoChonk DCP4+INT8 KV + 32-layer GDP recurrent state:
//   Each DSA layer (8 Target + 1 MTP = 9 layers total):
//     K_e5m2 (256 B) + V_e5m2 (256 B) + idx_k_i8 (128 B) + idx_k_sc (8 B) = 648 B / local token.
//   Total 9 layers = 5,832 B / local token (same across all 4 ranks -> 5,832 B/global tok total!).
//   32 GDP layers per rank:
//     32 * (6 * 64 * 128 * 2 B SSM + 3 * 4224 * 2 B Conv) = 32 * 123,648 B = 3,956,736 B (~3.77 MiB/rank).
struct KvBlobLayout {
  static constexpr int kNumDsaSaveLayers = ModelConfig::kNumDsaLayers + 1;  // 8 Target + 1 MTP = 9
  static constexpr size_t kLayerKBytes   = 256;
  static constexpr size_t kLayerVBytes   = 256;
  static constexpr size_t kLayerI8Bytes  = 128;
  static constexpr size_t kLayerScBytes  = 8;
  static constexpr size_t kBytesPerLayerTok = kLayerKBytes + kLayerVBytes + kLayerI8Bytes + kLayerScBytes;  // 648
  static constexpr size_t kBytesPerLocalTok = kNumDsaSaveLayers * kBytesPerLayerTok;  // 5832

  static constexpr size_t kGdpSsmBytesPerLayer  = static_cast<size_t>(ModelConfig::kGdpLocalHeads) * 64 * 128 * 2;  // 98304
  static constexpr size_t kGdpConvBytesPerLayer = static_cast<size_t>(3) * ModelConfig::kGdpLocalQKV * 2;           // 25344
  static constexpr size_t kGdpBytesPerRank      = ModelConfig::kNumGdpLayers * (kGdpSsmBytesPerLayer + kGdpConvBytesPerLayer);  // 3,956,736

  // Number of local tokens owned by `rank` in global sequence [0..seq_len)
  static inline int rank_local_tokens(int seq_len, int rank) noexcept {
    if (seq_len <= rank) return 0;
    return ((seq_len - 1 - rank) >> 2) + 1;
  }

  // Within a rank's packed KV buffer for `n_local` local tokens, byte offset of layer `l` (0..8):
  //   [K: n_local*256][V: n_local*256][I8: n_local*128][Sc: n_local*8]
  static inline size_t layer_stride_bytes(int n_local) noexcept {
    return static_cast<size_t>(n_local) * kBytesPerLayerTok;
  }
  static inline size_t rank_kv_bytes(int n_local) noexcept {
    return static_cast<size_t>(n_local) * kBytesPerLocalTok;
  }
};

// ============================================================================
// 1. Volatile Host RAM KV Swap Blob (Active-Request Offload for 1M x Multi-Concurrency)
//    Explicitly zeroed via secure_zero() on destruction (W3 ZDR compliance).
// ============================================================================
struct HostKvSwapBlob {
  int seq_len = 0;
  bool has_mtp_kv = false;
  std::array<int, 4> local_cnt{0, 0, 0, 0};
  std::array<std::vector<uint8_t>, 4> rank_kv;
  std::array<std::vector<uint8_t>, 4> rank_gdp;
  size_t total_bytes = 0;

  HostKvSwapBlob() = default;
  ~HostKvSwapBlob();
  HostKvSwapBlob(const HostKvSwapBlob&) = delete;
  HostKvSwapBlob& operator=(const HostKvSwapBlob&) = delete;
  HostKvSwapBlob(HostKvSwapBlob&&) noexcept = default;
  HostKvSwapBlob& operator=(HostKvSwapBlob&&) noexcept = default;

  void allocate(int seq, bool with_mtp);
  void wipe_and_free();
};

// Tracks volatile Host RAM budget for active swapped-out requests (zero disk/SSD!).
class KvSwapPool {
 public:
  explicit KvSwapPool(size_t max_bytes = 100ull << 30);

  void set_budget(size_t max_bytes);
  size_t budget_bytes() const noexcept { return max_bytes_.load(std::memory_order_relaxed); }
  size_t used_bytes() const noexcept { return used_bytes_.load(std::memory_order_relaxed); }
  uint64_t total_swaps_out() const noexcept { return swaps_out_.load(std::memory_order_relaxed); }
  uint64_t total_swaps_in() const noexcept { return swaps_in_.load(std::memory_order_relaxed); }

  bool can_fit(int seq_len) const noexcept;
  std::unique_ptr<HostKvSwapBlob> alloc_blob(int seq_len, bool with_mtp);
  void free_blob(std::unique_ptr<HostKvSwapBlob>& blob);

 private:
  std::atomic<size_t> max_bytes_{100ull << 30};
  std::atomic<size_t> used_bytes_{0};
  std::atomic<uint64_t> swaps_out_{0};
  std::atomic<uint64_t> swaps_in_{0};
};

// ============================================================================
// 2. Hybrid DSA+GDP Volatile Host RAM Prefix Cache (Per-API-Key Isolated, ZDR!)
//    - Keyed by BLAKE2b-128(cache_scope || prompt_tokens[0..P) || image_bindings).
//    - Zero prompt tokens stored inside cache entries (ZDR!).
//    - Zero disk/SSD spill (strictly volatile RAM; explicit_bzero on LRU eviction).
// ============================================================================
struct PrefixCacheEntry {
  Hash128 key{};
  int prefix_len = 0;       // Always multiple of 4, >= 64
  bool has_mtp_kv = false;  // True iff MTP KV [0..P-1) + last_target_h[P-1] are valid
  std::array<std::vector<uint8_t>, 4> rank_kv;
  std::array<std::vector<uint8_t>, 4> rank_gdp;
  std::vector<uint16_t> last_target_h;  // [3072] FP16 target hidden at position P-1 (6 KiB)
  size_t total_bytes = 0;

  ~PrefixCacheEntry();
};

struct PrefixCacheStats {
  size_t used_bytes = 0;
  size_t max_bytes = 0;
  size_t entries = 0;
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t cached_tokens_total = 0;
  uint64_t evictions = 0;
};

class VolatilePrefixCache {
 public:
  explicit VolatilePrefixCache(size_t max_bytes = 90ull << 30, size_t max_entries = 16384);
  ~VolatilePrefixCache();

  void configure(size_t max_bytes, size_t max_entries = 16384);
  bool enabled() const noexcept { return max_bytes_ > 0; }

  // Compute exact cryptographic BLAKE2b-128 key for `(cache_scope, tokens[0..len), images_in_prefix)`.
  static Hash128 compute_key(const std::string& cache_scope,
                             const int32_t* tokens,
                             int len,
                             const std::vector<ImagePrefixBinding>& images);

  // Find longest cached prefix `P <= max_len` (P multiple of 4) for this `cache_scope`.
  // Single O(max_len) incremental hash pass checking only lengths currently in the cache!
  std::shared_ptr<const PrefixCacheEntry> lookup_longest(
      const std::string& cache_scope,
      const int32_t* tokens,
      int max_len,
      const std::vector<ImagePrefixBinding>& images);

  bool contains(Hash128 key) const;

  // Insert a completed entry (evicts LRU entries with secure_zero if over budget).
  void insert(std::shared_ptr<PrefixCacheEntry> entry);

  // Clear all entries with ZDR secure_zero.
  void clear();

  PrefixCacheStats stats() const;

 private:
  void evict_until_fits_locked(size_t need_bytes);

  mutable std::mutex mu_;
  size_t max_bytes_ = 90ull << 30;
  size_t max_entries_ = 16384;
  size_t used_bytes_ = 0;

  std::list<Hash128> lru_;  // front = MRU, back = LRU
  struct Slot {
    std::shared_ptr<PrefixCacheEntry> entry;
    std::list<Hash128>::iterator lru_it;
  };
  std::unordered_map<Hash128, Slot, Hash128Hasher> map_;
  // Refcount of currently-cached prefix lengths so lookup_longest only probes active lengths!
  std::unordered_map<int, int> len_counts_;
  std::set<int> active_lens_;

  uint64_t lookups_ = 0;
  uint64_t hits_ = 0;
  uint64_t cached_tokens_total_ = 0;
  uint64_t evictions_ = 0;
};

// ============================================================================
// 3. Per-API-Key Volatile Host RAM Vision Embedding LRU Cache (64 images, ZDR!)
//    Keyed by BLAKE2b-128(cache_scope || image_hash || grid_h || grid_w).
// ============================================================================
struct VisionEmbedEntry {
  Hash128 key{};
  int n_img_tokens = 0;           // h_tok * w_tok (number of [IMG] token positions)
  std::vector<uint16_t> embeds;   // [n_img_tokens * 3072] FP16 (aligned to LLM hidden dim)
  size_t total_bytes = 0;

  ~VisionEmbedEntry();
};

class VolatileVisionCache {
 public:
  explicit VolatileVisionCache(size_t max_entries = 64, size_t max_bytes = 512ull << 20);
  ~VolatileVisionCache();

  static Hash128 make_key(const std::string& cache_scope, Hash128 img_hash, int grid_h, int grid_w);

  std::shared_ptr<const VisionEmbedEntry> get(Hash128 key);
  void put(std::shared_ptr<VisionEmbedEntry> entry);
  void clear();

  size_t size() const;
  uint64_t hits() const;
  uint64_t misses() const;

 private:
  mutable std::mutex mu_;
  size_t max_entries_ = 64;
  size_t max_bytes_ = 512ull << 20;
  size_t used_bytes_ = 0;

  std::list<Hash128> lru_;
  struct Slot {
    std::shared_ptr<VisionEmbedEntry> entry;
    std::list<Hash128>::iterator lru_it;
  };
  std::unordered_map<Hash128, Slot, Hash128Hasher> map_;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
};

}  // namespace nc
