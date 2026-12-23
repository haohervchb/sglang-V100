#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

#include "config.hpp"

namespace nc {

struct GpuKvPool {
  int rank = 0;
  int max_tokens = 1048576;     // Global 1M context across 4x V100 GPUs (DCP4!)
  int local_max_tokens = 262144;// Local 1/4 shard per GPU (pos % 4 == rank)
  int max_reqs = 128;           // Up to C=128 concurrent requests (1 GDP slot/req!)
  int max_seq_len = 1048576;    // Global max sequence length
  int local_max_seq = 262144;   // Local per-rank sequence table length (max_seq_len / 4)
  int max_verify_batch = 16;    // Up to C=16 speculative verify batch
  int verify_k = 4;             // MTP-3 => 1 + 3 = 4 tokens/step

  // Target 8 DSA layers (DCP4 sharded!):
  //   E5M2 K/V [local_max_tokens, 256] + INT8 Indexer K [local_max_tokens, 128] + FP32 scales [local_max_tokens, 2]
  std::array<uint8_t*, ModelConfig::kNumDsaLayers> k_e5m2{};
  std::array<uint8_t*, ModelConfig::kNumDsaLayers> v_e5m2{};
  std::array<int8_t*,  ModelConfig::kNumDsaLayers> idx_k_i8{};
  std::array<float*,   ModelConfig::kNumDsaLayers> idx_k_sc{};

  // MTP 1 DSA layer (DCP4 sharded!):
  //   E5M2 K/V [local_max_tokens, 256] + INT8 Indexer K [local_max_tokens, 128] + FP32 scales [local_max_tokens, 2]
  uint8_t* mtp_k = nullptr;
  uint8_t* mtp_v = nullptr;
  int8_t*  mtp_idx_k_i8 = nullptr;
  float*   mtp_idx_k_sc = nullptr;

  // Per-rank unit-stride logical->local-slot table on GPU: [max_reqs, local_max_seq] (128 MiB/GPU!)
  // Entry (rid, k) holds local_slot for global position pos = (k << 2) | rank.
  int32_t* req_to_tok = nullptr;

  // 32 GDP layers: 1 slot per request (ZERO 3x Radix tax!)
  // ssm_states[l]:  [max_reqs, 6, 64, 128] FP16
  // conv_states[l]: [max_reqs, 3, 4224]    FP16
  std::array<__half*, ModelConfig::kNumGdpLayers> ssm_states{};
  std::array<__half*, ModelConfig::kNumGdpLayers> conv_states{};

  // Deferred ping-pong GDP verify replay buffers (replaces 241.5 MiB inter_ssm/inter_conv -> 123.8 MiB!):
  //   conv_hist[l]: [2 sides, max_verify_batch, verify_k, 4224] FP16
  //   rbuf_kv[l]:   [2 sides, max_verify_batch, verify_k, 6, 580] FP32
  //                 (580 = 3*128 K_norm + 3*64 V + 4 (alpha, b0, b1, b2))
  static constexpr int kGdpRbufHeadFloats = 580;
  std::array<__half*, ModelConfig::kNumGdpLayers> conv_hist{};
  std::array<float*,  ModelConfig::kNumGdpLayers> rbuf_kv{};

  // Shared L2-coherent GDP 3-in-1 scratch & self-resetting CTA counters (zero cudaMemset!)
  float*    gdp_o_scratch = nullptr;  // [max_verify_batch * verify_k, 6, 64] FP32 (96 KiB)
  uint32_t* gdp_conv_done = nullptr;  // [max_reqs * 6] uint32 (3 KiB, zeroed at init)
  uint32_t* gdp_norm_done = nullptr;  // [max_reqs * 6] uint32 (3 KiB, zeroed at init)

  size_t total_bytes = 0;

  void init(int rank_id, int max_toks = 1048576, int max_r = 128, int max_seq = 1048576);
  void zero_gdp_slot(int req_id, cudaStream_t stream);
  void destroy();
};

// Host-side DCP4 4-shard allocator: position `pos` gets a local slot from rank (pos & 3)'s pool [0..local_usable)
class KvAllocator {
 public:
  void init(int local_usable_per_rank, int max_reqs);
  int alloc_req();
  void free_req(int req_id);
  bool alloc_tokens_for_pos(int pos0, int n, std::vector<int32_t>& out);
  void free_tokens_for_pos(int pos0, const int32_t* toks, int n);
  int free_token_count() const;
  int free_req_count() const;
  int capacity_tokens() const { return local_usable_ * 4; }
  int capacity_reqs() const { return max_reqs_; }

 private:
  mutable std::mutex mu_;
  int local_usable_ = 0;
  int max_reqs_ = 0;
  std::array<std::vector<int32_t>, 4> free_toks_;
  std::vector<int32_t> free_reqs_;
};

}  // namespace nc
