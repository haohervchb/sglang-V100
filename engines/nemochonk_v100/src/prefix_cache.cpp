#include "prefix_cache.hpp"

#include <algorithm>
#include <cstring>

namespace nc {

void secure_zero(void* ptr, size_t nbytes) noexcept {
  if (!ptr || nbytes == 0) return;
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))
  explicit_bzero(ptr, nbytes);
#else
  volatile uint8_t* p = reinterpret_cast<volatile uint8_t*>(ptr);
  for (size_t i = 0; i < nbytes; ++i) p[i] = 0;
#endif
}

// ============================================================================
// RFC 7693 BLAKE2b-128 Implementation (16-byte digest, zero external deps)
// ============================================================================
namespace {

static constexpr uint64_t kB2IV[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull,
    0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
    0x510e527fade682d1ull, 0x9b05688c2b3e6c1full,
    0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull,
};

static constexpr uint8_t kB2Sigma[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

inline uint64_t rotr64(uint64_t x, unsigned n) noexcept {
  return (x >> n) | (x << (64u - n));
}

inline uint64_t load64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void b2_g(uint64_t v[16], int a, int b, int c, int d, uint64_t x, uint64_t y) noexcept {
  v[a] = v[a] + v[b] + x;
  v[d] = rotr64(v[d] ^ v[a], 32);
  v[c] = v[c] + v[d];
  v[b] = rotr64(v[b] ^ v[c], 24);
  v[a] = v[a] + v[b] + y;
  v[d] = rotr64(v[d] ^ v[a], 16);
  v[c] = v[c] + v[d];
  v[b] = rotr64(v[b] ^ v[c], 63);
}

}  // namespace

Blake2b128::Blake2b128() { reset(); }

void Blake2b128::reset() {
  for (int i = 0; i < 8; ++i) h_[i] = kB2IV[i];
  // Parameter block: digest length = 16 bytes, fanout = 1, depth = 1
  h_[0] ^= 0x01010000ull ^ 16ull;
  t_[0] = 0;
  t_[1] = 0;
  buflen_ = 0;
}

void Blake2b128::compress(const uint8_t block[128], bool last) {
  uint64_t m[16];
  for (int i = 0; i < 16; ++i) m[i] = load64_le(block + i * 8);

  uint64_t v[16];
  for (int i = 0; i < 8; ++i) {
    v[i] = h_[i];
    v[i + 8] = kB2IV[i];
  }
  v[12] ^= t_[0];
  v[13] ^= t_[1];
  if (last) v[14] = ~v[14];

  for (int r = 0; r < 12; ++r) {
    const uint8_t* s = kB2Sigma[r];
    b2_g(v, 0, 4, 8,  12, m[s[0]],  m[s[1]]);
    b2_g(v, 1, 5, 9,  13, m[s[2]],  m[s[3]]);
    b2_g(v, 2, 6, 10, 14, m[s[4]],  m[s[5]]);
    b2_g(v, 3, 7, 11, 15, m[s[6]],  m[s[7]]);
    b2_g(v, 0, 5, 10, 15, m[s[8]],  m[s[9]]);
    b2_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
    b2_g(v, 2, 7, 8,  13, m[s[12]], m[s[13]]);
    b2_g(v, 3, 4, 9,  14, m[s[14]], m[s[15]]);
  }

  for (int i = 0; i < 8; ++i) h_[i] ^= v[i] ^ v[i + 8];
}

void Blake2b128::update(const void* data, size_t len) {
  const uint8_t* in = static_cast<const uint8_t*>(data);
  while (len > 0) {
    if (buflen_ == 128) {
      t_[0] += 128;
      if (t_[0] < 128) ++t_[1];
      compress(buf_, false);
      buflen_ = 0;
    }
    const size_t take = std::min(len, 128 - buflen_);
    std::memcpy(buf_ + buflen_, in, take);
    buflen_ += take;
    in += take;
    len -= take;
  }
}

Hash128 Blake2b128::finalize() const {
  Blake2b128 copy = *this;
  copy.t_[0] += copy.buflen_;
  if (copy.t_[0] < copy.buflen_) ++copy.t_[1];
  if (copy.buflen_ < 128) {
    std::memset(copy.buf_ + copy.buflen_, 0, 128 - copy.buflen_);
  }
  copy.compress(copy.buf_, true);
  return Hash128{copy.h_[0], copy.h_[1]};
}

Hash128 Blake2b128::hash_bytes(const void* data, size_t len) {
  Blake2b128 h;
  h.update(data, len);
  return h.finalize();
}

// ============================================================================
// 1. HostKvSwapBlob & KvSwapPool
// ============================================================================
HostKvSwapBlob::~HostKvSwapBlob() {
  wipe_and_free();
}

void HostKvSwapBlob::allocate(int seq, bool with_mtp) {
  wipe_and_free();
  seq_len = seq;
  has_mtp_kv = with_mtp;
  total_bytes = 0;
  for (int r = 0; r < 4; ++r) {
    local_cnt[r] = KvBlobLayout::rank_local_tokens(seq_len, r);
    const size_t kv_b = KvBlobLayout::rank_kv_bytes(local_cnt[r]);
    rank_kv[r].resize(kv_b);
    rank_gdp[r].resize(KvBlobLayout::kGdpBytesPerRank);
    total_bytes += kv_b + KvBlobLayout::kGdpBytesPerRank;
  }
}

void HostKvSwapBlob::wipe_and_free() {
  for (int r = 0; r < 4; ++r) {
    if (!rank_kv[r].empty()) {
      secure_zero(rank_kv[r].data(), rank_kv[r].size());
      std::vector<uint8_t>().swap(rank_kv[r]);
    }
    if (!rank_gdp[r].empty()) {
      secure_zero(rank_gdp[r].data(), rank_gdp[r].size());
      std::vector<uint8_t>().swap(rank_gdp[r]);
    }
    local_cnt[r] = 0;
  }
  seq_len = 0;
  has_mtp_kv = false;
  total_bytes = 0;
}

KvSwapPool::KvSwapPool(size_t max_bytes) : max_bytes_(max_bytes) {}

void KvSwapPool::set_budget(size_t max_bytes) {
  max_bytes_.store(max_bytes, std::memory_order_relaxed);
}

bool KvSwapPool::can_fit(int seq_len) const noexcept {
  size_t need = 4ull * KvBlobLayout::kGdpBytesPerRank;
  for (int r = 0; r < 4; ++r) {
    need += KvBlobLayout::rank_kv_bytes(KvBlobLayout::rank_local_tokens(seq_len, r));
  }
  return used_bytes_.load(std::memory_order_relaxed) + need <= max_bytes_.load(std::memory_order_relaxed);
}

std::unique_ptr<HostKvSwapBlob> KvSwapPool::alloc_blob(int seq_len, bool with_mtp) {
  size_t need = 4ull * KvBlobLayout::kGdpBytesPerRank;
  for (int r = 0; r < 4; ++r) {
    need += KvBlobLayout::rank_kv_bytes(KvBlobLayout::rank_local_tokens(seq_len, r));
  }
  size_t cur = used_bytes_.load(std::memory_order_relaxed);
  if (cur + need > max_bytes_.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  auto blob = std::make_unique<HostKvSwapBlob>();
  blob->allocate(seq_len, with_mtp);
  used_bytes_.fetch_add(blob->total_bytes, std::memory_order_relaxed);
  swaps_out_.fetch_add(1, std::memory_order_relaxed);
  return blob;
}

void KvSwapPool::free_blob(std::unique_ptr<HostKvSwapBlob>& blob) {
  if (!blob) return;
  const size_t b = blob->total_bytes;
  blob->wipe_and_free();
  blob.reset();
  used_bytes_.fetch_sub(b, std::memory_order_relaxed);
  swaps_in_.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// 2. VolatilePrefixCache
// ============================================================================
PrefixCacheEntry::~PrefixCacheEntry() {
  for (int r = 0; r < 4; ++r) {
    if (!rank_kv[r].empty()) secure_zero(rank_kv[r].data(), rank_kv[r].size());
    if (!rank_gdp[r].empty()) secure_zero(rank_gdp[r].data(), rank_gdp[r].size());
  }
  if (!last_target_h.empty()) {
    secure_zero(last_target_h.data(), last_target_h.size() * sizeof(uint16_t));
  }
}

VolatilePrefixCache::VolatilePrefixCache(size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries) {}

VolatilePrefixCache::~VolatilePrefixCache() {
  clear();
}

void VolatilePrefixCache::configure(size_t max_bytes, size_t max_entries) {
  std::lock_guard<std::mutex> lk(mu_);
  max_bytes_ = max_bytes;
  max_entries_ = max_entries;
  evict_until_fits_locked(0);
}

namespace {

void hash_scope_header(Blake2b128& h, const std::string& cache_scope) {
  // Domain separator + length-prefixed scope ensures zero cross-tenant / cross-namespace collision!
  static constexpr char kDom[8] = {'N', 'C', 'P', 'F', 'X', '0', '0', '1'};
  h.update(kDom, 8);
  const uint32_t slen = static_cast<uint32_t>(cache_scope.size());
  h.update(&slen, sizeof(slen));
  if (slen > 0) h.update(cache_scope.data(), slen);
}

// Advance incremental hash from token position `cur_pos` to `target_pos`,
// folding any image binding whose start `at` falls in `[cur_pos, target_pos)`
// right before hashing that image's span!
void hash_advance(Blake2b128& h,
                  const int32_t* tokens,
                  int& cur_pos,
                  int target_pos,
                  const std::vector<ImagePrefixBinding>& images,
                  size_t& img_idx) {
  while (cur_pos < target_pos) {
    int next_stop = target_pos;
    bool fold_img = false;
    while (img_idx < images.size() && images[img_idx].at < cur_pos) ++img_idx;
    if (img_idx < images.size() && images[img_idx].at < target_pos) {
      if (images[img_idx].at == cur_pos) {
        fold_img = true;
      } else {
        next_stop = images[img_idx].at;
      }
    }
    if (fold_img) {
      static constexpr uint32_t kImgTag = 0x494D4750u;  // "IMGP"
      h.update(&kImgTag, sizeof(kImgTag));
      h.update(&images[img_idx].at, sizeof(int32_t));
      h.update(&images[img_idx].n, sizeof(int32_t));
      h.update(&images[img_idx].img_hash.lo, sizeof(uint64_t));
      h.update(&images[img_idx].img_hash.hi, sizeof(uint64_t));
      ++img_idx;
      continue;
    }
    const int n = next_stop - cur_pos;
    h.update(tokens + cur_pos, static_cast<size_t>(n) * sizeof(int32_t));
    cur_pos = next_stop;
  }
}

}  // namespace

Hash128 VolatilePrefixCache::compute_key(const std::string& cache_scope,
                                         const int32_t* tokens,
                                         int len,
                                         const std::vector<ImagePrefixBinding>& images) {
  Blake2b128 h;
  hash_scope_header(h, cache_scope);
  int cur = 0;
  size_t img_i = 0;
  hash_advance(h, tokens, cur, len, images, img_i);
  return h.finalize();
}

std::shared_ptr<const PrefixCacheEntry> VolatilePrefixCache::lookup_longest(
    const std::string& cache_scope,
    const int32_t* tokens,
    int max_len,
    const std::vector<ImagePrefixBinding>& images) {
  if (max_len < 64) return nullptr;
  max_len &= ~3;

  // Snapshot active lengths <= max_len under brief lock so hashing runs lock-free!
  std::vector<int> cand_lens;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++lookups_;
    if (max_bytes_ == 0 || active_lens_.empty()) return nullptr;
    cand_lens.reserve(active_lens_.size());
    for (int len : active_lens_) {
      if (len > max_len) break;
      cand_lens.push_back(len);
    }
  }
  if (cand_lens.empty()) return nullptr;

  // Single O(max_len) incremental hash pass computing keys at all active cached lengths!
  Blake2b128 h;
  hash_scope_header(h, cache_scope);
  int cur = 0;
  size_t img_i = 0;
  std::vector<std::pair<int, Hash128>> probes;
  probes.reserve(cand_lens.size());
  for (int len : cand_lens) {
    // Ensure we never split an image span across a prefix boundary!
    bool splits_image = false;
    for (const auto& im : images) {
      if (len > im.at && len < im.at + im.n) {
        splits_image = true;
        break;
      }
    }
    hash_advance(h, tokens, cur, len, images, img_i);
    if (!splits_image) {
      probes.emplace_back(len, h.finalize());
    }
  }

  // Probe from longest prefix down to shortest and promote winner to MRU!
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = probes.rbegin(); it != probes.rend(); ++it) {
    auto mit = map_.find(it->second);
    if (mit != map_.end() && mit->second.entry && mit->second.entry->prefix_len == it->first) {
      lru_.splice(lru_.begin(), lru_, mit->second.lru_it);
      ++hits_;
      cached_tokens_total_ += static_cast<uint64_t>(mit->second.entry->prefix_len);
      return mit->second.entry;
    }
  }
  return nullptr;
}

bool VolatilePrefixCache::contains(Hash128 key) const {
  std::lock_guard<std::mutex> lk(mu_);
  return map_.find(key) != map_.end();
}

void VolatilePrefixCache::evict_until_fits_locked(size_t need_bytes) {
  while (!lru_.empty() &&
         ((used_bytes_ + need_bytes > max_bytes_) || (map_.size() >= max_entries_ && need_bytes > 0))) {
    Hash128 victim_key = lru_.back();
    lru_.pop_back();
    auto it = map_.find(victim_key);
    if (it != map_.end()) {
      const int plen = it->second.entry ? it->second.entry->prefix_len : 0;
      const size_t b = it->second.entry ? it->second.entry->total_bytes : 0;
      used_bytes_ = (used_bytes_ >= b) ? (used_bytes_ - b) : 0;
      if (plen > 0) {
        auto lit = len_counts_.find(plen);
        if (lit != len_counts_.end()) {
          if (--(lit->second) <= 0) {
            len_counts_.erase(lit);
            active_lens_.erase(plen);
          }
        }
      }
      map_.erase(it);  // Releases shared_ptr; ~PrefixCacheEntry runs secure_zero once last reader drops it!
      ++evictions_;
    }
  }
}

void VolatilePrefixCache::insert(std::shared_ptr<PrefixCacheEntry> entry) {
  if (!entry || entry->prefix_len < 64) return;
  std::lock_guard<std::mutex> lk(mu_);
  if (max_bytes_ == 0 || entry->total_bytes > max_bytes_) return;

  auto existing = map_.find(entry->key);
  if (existing != map_.end()) {
    // Already cached: touch MRU (upgrade to has_mtp_kv if new entry has MTP and old didn't)
    if (entry->has_mtp_kv && !existing->second.entry->has_mtp_kv) {
      used_bytes_ = used_bytes_ - existing->second.entry->total_bytes + entry->total_bytes;
      existing->second.entry = std::move(entry);
    }
    lru_.splice(lru_.begin(), lru_, existing->second.lru_it);
    return;
  }

  evict_until_fits_locked(entry->total_bytes);
  if (used_bytes_ + entry->total_bytes > max_bytes_) return;

  const Hash128 k = entry->key;
  const int plen = entry->prefix_len;
  const size_t b = entry->total_bytes;
  lru_.push_front(k);
  map_.emplace(k, Slot{std::move(entry), lru_.begin()});
  used_bytes_ += b;
  if (++len_counts_[plen] == 1) active_lens_.insert(plen);
}

void VolatilePrefixCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  map_.clear();
  lru_.clear();
  len_counts_.clear();
  active_lens_.clear();
  used_bytes_ = 0;
}

PrefixCacheStats VolatilePrefixCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  PrefixCacheStats s;
  s.used_bytes = used_bytes_;
  s.max_bytes = max_bytes_;
  s.entries = map_.size();
  s.lookups = lookups_;
  s.hits = hits_;
  s.cached_tokens_total = cached_tokens_total_;
  s.evictions = evictions_;
  return s;
}

// ============================================================================
// 3. VolatileVisionCache
// ============================================================================
VisionEmbedEntry::~VisionEmbedEntry() {
  if (!embeds.empty()) {
    secure_zero(embeds.data(), embeds.size() * sizeof(uint16_t));
  }
}

VolatileVisionCache::VolatileVisionCache(size_t max_entries, size_t max_bytes)
    : max_entries_(max_entries), max_bytes_(max_bytes) {}

VolatileVisionCache::~VolatileVisionCache() {
  clear();
}

Hash128 VolatileVisionCache::make_key(const std::string& cache_scope, Hash128 img_hash, int grid_h, int grid_w) {
  Blake2b128 h;
  static constexpr char kDom[8] = {'N', 'C', 'V', 'I', 'S', '0', '0', '1'};
  h.update(kDom, 8);
  const uint32_t slen = static_cast<uint32_t>(cache_scope.size());
  h.update(&slen, sizeof(slen));
  if (slen > 0) h.update(cache_scope.data(), slen);
  h.update(&img_hash.lo, sizeof(uint64_t));
  h.update(&img_hash.hi, sizeof(uint64_t));
  h.update(&grid_h, sizeof(int));
  h.update(&grid_w, sizeof(int));
  return h.finalize();
}

std::shared_ptr<const VisionEmbedEntry> VolatileVisionCache::get(Hash128 key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = map_.find(key);
  if (it == map_.end()) {
    ++misses_;
    return nullptr;
  }
  ++hits_;
  lru_.splice(lru_.begin(), lru_, it->second.lru_it);
  return it->second.entry;
}

void VolatileVisionCache::put(std::shared_ptr<VisionEmbedEntry> entry) {
  if (!entry || entry->total_bytes == 0 || entry->total_bytes > max_bytes_) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto existing = map_.find(entry->key);
  if (existing != map_.end()) {
    lru_.splice(lru_.begin(), lru_, existing->second.lru_it);
    return;
  }
  while (!lru_.empty() && (map_.size() >= max_entries_ || used_bytes_ + entry->total_bytes > max_bytes_)) {
    Hash128 vk = lru_.back();
    lru_.pop_back();
    auto it = map_.find(vk);
    if (it != map_.end()) {
      used_bytes_ -= it->second.entry->total_bytes;
      map_.erase(it);
    }
  }
  Hash128 k = entry->key;
  used_bytes_ += entry->total_bytes;
  lru_.push_front(k);
  map_.emplace(k, Slot{std::move(entry), lru_.begin()});
}

void VolatileVisionCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  map_.clear();
  lru_.clear();
  used_bytes_ = 0;
}

size_t VolatileVisionCache::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return map_.size();
}

uint64_t VolatileVisionCache::hits() const {
  std::lock_guard<std::mutex> lk(mu_);
  return hits_;
}

uint64_t VolatileVisionCache::misses() const {
  std::lock_guard<std::mutex> lk(mu_);
  return misses_;
}

}  // namespace nc
