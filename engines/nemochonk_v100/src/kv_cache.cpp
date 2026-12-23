#include "kv_cache.hpp"
#include "common.hpp"
#include <cstdio>

namespace nc {

void GpuKvPool::init(int rank_id, int max_toks, int max_r, int max_seq) {
  rank = rank_id;
  max_tokens = (max_toks + 3) & ~3;
  local_max_tokens = max_tokens / 4;
  max_reqs = max_r;
  max_seq_len = (max_seq + 3) & ~3;
  local_max_seq = max_seq_len / 4;
  total_bytes = 0;
  CUDA_CHECK(cudaSetDevice(rank));

  auto alloc_dev = [&](void** ptr, size_t bytes) {
    CUDA_CHECK(cudaMalloc(ptr, bytes));
    total_bytes += bytes;
  };

  // 8 Target DSA layers (DCP4 sharded!): E5M2 K/V + INT8 Indexer K (136 B/tok!)
  const size_t e5m2_bytes  = static_cast<size_t>(local_max_tokens) * 256;
  const size_t idx_i8_b    = static_cast<size_t>(local_max_tokens) * 128;
  const size_t idx_sc_b    = static_cast<size_t>(local_max_tokens) * 2 * sizeof(float);
  for (int l = 0; l < ModelConfig::kNumDsaLayers; ++l) {
    alloc_dev(reinterpret_cast<void**>(&k_e5m2[l]),   e5m2_bytes);
    alloc_dev(reinterpret_cast<void**>(&v_e5m2[l]),   e5m2_bytes);
    alloc_dev(reinterpret_cast<void**>(&idx_k_i8[l]), idx_i8_b);
    alloc_dev(reinterpret_cast<void**>(&idx_k_sc[l]), idx_sc_b);
  }

  // 1 MTP DSA layer (DCP4 sharded!): E5M2 K/V + INT8 Indexer K
  alloc_dev(reinterpret_cast<void**>(&mtp_k),        e5m2_bytes);
  alloc_dev(reinterpret_cast<void**>(&mtp_v),        e5m2_bytes);
  alloc_dev(reinterpret_cast<void**>(&mtp_idx_k_i8), idx_i8_b);
  alloc_dev(reinterpret_cast<void**>(&mtp_idx_k_sc), idx_sc_b);

  // Per-rank unit-stride request-to-token table (128 MiB/GPU vs 512 MiB!)
  const size_t rtt_bytes = static_cast<size_t>(max_reqs) * local_max_seq * sizeof(int32_t);
  alloc_dev(reinterpret_cast<void**>(&req_to_tok), rtt_bytes);
  CUDA_CHECK(cudaMemset(req_to_tok, 0xff, rtt_bytes));

  // 32 GDP layers: SSM + Conv1d states + deferred ping-pong verify replay buffers
  const size_t ssm_per_slot   = static_cast<size_t>(ModelConfig::kGdpLocalHeads) * 64 * 128 * sizeof(__half);
  const size_t conv_per_slot  = static_cast<size_t>(3) * ModelConfig::kGdpLocalQKV * sizeof(__half);
  const size_t ssm_bytes      = static_cast<size_t>(max_reqs) * ssm_per_slot;
  const size_t conv_bytes     = static_cast<size_t>(max_reqs) * conv_per_slot;
  const size_t chist_bytes    = static_cast<size_t>(2) * max_verify_batch * verify_k *
                                ModelConfig::kGdpLocalQKV * sizeof(__half);
  const size_t rbuf_bytes     = static_cast<size_t>(2) * max_verify_batch * verify_k *
                                ModelConfig::kGdpLocalHeads * kGdpRbufHeadFloats * sizeof(float);

  for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
    alloc_dev(reinterpret_cast<void**>(&ssm_states[l]), ssm_bytes);
    alloc_dev(reinterpret_cast<void**>(&conv_states[l]), conv_bytes);
    alloc_dev(reinterpret_cast<void**>(&conv_hist[l]), chist_bytes);
    alloc_dev(reinterpret_cast<void**>(&rbuf_kv[l]), rbuf_bytes);
    CUDA_CHECK(cudaMemset(ssm_states[l], 0, ssm_bytes));
    CUDA_CHECK(cudaMemset(conv_states[l], 0, conv_bytes));
  }

  const size_t o_scr_bytes = static_cast<size_t>(max_verify_batch) * verify_k *
                             ModelConfig::kGdpLocalHeads * 64 * sizeof(float);
  const size_t done_bytes  = static_cast<size_t>(max_reqs) * ModelConfig::kGdpLocalHeads * sizeof(uint32_t);
  alloc_dev(reinterpret_cast<void**>(&gdp_o_scratch), o_scr_bytes);
  alloc_dev(reinterpret_cast<void**>(&gdp_conv_done), done_bytes);
  alloc_dev(reinterpret_cast<void**>(&gdp_norm_done), done_bytes);
  CUDA_CHECK(cudaMemset(gdp_conv_done, 0, done_bytes));
  CUDA_CHECK(cudaMemset(gdp_norm_done, 0, done_bytes));

  if (rank == 0) {
    fprintf(stderr, "[KV] Allocated 100%% HBM2 DCP4+INT8 pool: %d global tokens (%d/GPU, %.2f GiB/GPU), %d req/GDP slots\n",
            max_tokens, local_max_tokens, total_bytes / (1024.0 * 1024.0 * 1024.0), max_reqs);
  }
}

void GpuKvPool::zero_gdp_slot(int req_id, cudaStream_t stream) {
  if (req_id < 0 || req_id >= max_reqs) return;
  const size_t ssm_elems  = static_cast<size_t>(ModelConfig::kGdpLocalHeads) * 64 * 128;
  const size_t conv_elems = static_cast<size_t>(3) * ModelConfig::kGdpLocalQKV;
  for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
    CUDA_CHECK(cudaMemsetAsync(ssm_states[l] + static_cast<size_t>(req_id) * ssm_elems,
                               0, ssm_elems * sizeof(__half), stream));
    CUDA_CHECK(cudaMemsetAsync(conv_states[l] + static_cast<size_t>(req_id) * conv_elems,
                               0, conv_elems * sizeof(__half), stream));
  }
}

void GpuKvPool::destroy() {
  CUDA_CHECK(cudaSetDevice(rank));
  for (int l = 0; l < ModelConfig::kNumDsaLayers; ++l) {
    if (k_e5m2[l])   cudaFree(k_e5m2[l]);
    if (v_e5m2[l])   cudaFree(v_e5m2[l]);
    if (idx_k_i8[l]) cudaFree(idx_k_i8[l]);
    if (idx_k_sc[l]) cudaFree(idx_k_sc[l]);
  }
  if (mtp_k)        cudaFree(mtp_k);
  if (mtp_v)        cudaFree(mtp_v);
  if (mtp_idx_k_i8) cudaFree(mtp_idx_k_i8);
  if (mtp_idx_k_sc) cudaFree(mtp_idx_k_sc);
  if (req_to_tok)   cudaFree(req_to_tok);
  for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
    if (ssm_states[l]) cudaFree(ssm_states[l]);
    if (conv_states[l]) cudaFree(conv_states[l]);
    if (conv_hist[l]) cudaFree(conv_hist[l]);
    if (rbuf_kv[l]) cudaFree(rbuf_kv[l]);
  }
  if (gdp_o_scratch) cudaFree(gdp_o_scratch);
  if (gdp_conv_done) cudaFree(gdp_conv_done);
  if (gdp_norm_done) cudaFree(gdp_norm_done);
}

void KvAllocator::init(int local_usable_per_rank, int max_reqs) {
  std::lock_guard<std::mutex> lk(mu_);
  local_usable_ = local_usable_per_rank;
  max_reqs_ = max_reqs;
  for (int r = 0; r < 4; ++r) {
    free_toks_[r].resize(local_usable_);
    // Pop from back => allocate 0, 1, 2, ... sequentially for optimal L2 locality!
    for (int i = 0; i < local_usable_; ++i) free_toks_[r][i] = local_usable_ - 1 - i;
  }
  free_reqs_.resize(max_reqs);
  for (int i = 0; i < max_reqs; ++i) free_reqs_[i] = max_reqs - 1 - i;
}

int KvAllocator::alloc_req() {
  std::lock_guard<std::mutex> lk(mu_);
  if (free_reqs_.empty()) return -1;
  int id = free_reqs_.back();
  free_reqs_.pop_back();
  return id;
}

void KvAllocator::free_req(int req_id) {
  if (req_id < 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  free_reqs_.push_back(req_id);
}

bool KvAllocator::alloc_tokens_for_pos(int pos0, int n, std::vector<int32_t>& out) {
  std::lock_guard<std::mutex> lk(mu_);
  int need[4] = {0, 0, 0, 0};
  for (int t = 0; t < n; ++t) ++need[(pos0 + t) & 3];
  for (int r = 0; r < 4; ++r) {
    if (static_cast<int>(free_toks_[r].size()) < need[r]) return false;
  }
  out.reserve(out.size() + n);
  for (int t = 0; t < n; ++t) {
    const int r = (pos0 + t) & 3;
    out.push_back(free_toks_[r].back());
    free_toks_[r].pop_back();
  }
  return true;
}

void KvAllocator::free_tokens_for_pos(int pos0, const int32_t* toks, int n) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int t = 0; t < n; ++t) {
    const int r = (pos0 + t) & 3;
    free_toks_[r].push_back(toks[t]);
  }
}

int KvAllocator::free_token_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  size_t m = free_toks_[0].size();
  for (int r = 1; r < 4; ++r) m = std::min(m, free_toks_[r].size());
  return static_cast<int>(m) * 4;
}

int KvAllocator::free_req_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int>(free_reqs_.size());
}

}  // namespace nc
