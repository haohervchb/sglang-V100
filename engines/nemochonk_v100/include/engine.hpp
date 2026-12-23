#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "config.hpp"
#include "guided_decoder.hpp"
#include "kv_cache.hpp"
#include "prefix_cache.hpp"
#include "weights.hpp"

namespace nc {

class TekkenTokenizer;

struct EngineConfig {
  std::string model_dir;
  int max_kv_tokens = 2097152;   // 2M global Hot HBM2 KV pool (~3.5 GiB/GPU -> ~8.5 GiB free VRAM!)
  int max_reqs = 128;            // 128 HBM2 resident GDP/req slots (up to 256+ total w/ RAM offload!)
  int max_total_reqs = 256;      // Total concurrent admitted requests (HBM2 + Volatile RAM swapped)
  int prefill_chunk = 12288;     // Optimal SM70 chunked prefill size
  bool enable_mtp = true;        // Built-in sequential MTP-3 speculative decoding
  int mtp_max_batch = 8;         // Use MTP-3 for C=1..8 unconstrained; base decode for higher C / guided
  bool enable_graphs = true;     // CUDA Graph capture for decode & MTP verify/draft
  size_t prefix_cache_gib = 90;  // Volatile Host RAM Hybrid DSA+GDP prefix cache (0=off, ZERO disk/SSD!)
  size_t kv_offload_gib = 100;   // Volatile Host RAM KV swap budget (0=off -> up to ~17.5M swapped tokens!)
  size_t vision_cache_images = 64; // Volatile Host RAM per-API-key LRU vision embedding cache
  bool enable_rep_breaker = true;  // [THINK]-aware O(1) repetition circuit breaker
};

struct VisionImageInput {
  int32_t at = 0;                 // First token index of image span in prompt_ids
  int32_t n = 0;                  // Total image span length: grid_h * (grid_w + 1)
  int32_t grid_h = 0;             // Merged LLM token rows (H_px / 28)
  int32_t grid_w = 0;             // Merged LLM token cols (W_px / 28)
  Hash128 img_hash{};             // Cryptographic BLAKE2b-128 of image content (for cache + prefix binding)
  std::vector<uint16_t> rgb_chw_f16; // Optional CLIP-normalized [3, grid_h*28, grid_w*28] FP16 pixels (wiped after encode!)
};

struct GenRequest {
  uint64_t req_uid = 0;
  std::string external_id;
  std::string cache_scope;        // Per-API-key account_id for strict ZDR tenant isolation
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> stop_ids;
  std::vector<VisionImageInput> images;
  std::string guided_spec;        // Compact GuidedRequestSpec wire JSON (empty = unconstrained)
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  bool ignore_eos = false;
  uint64_t seed = 0;
  int priority = 0;

  // Populated by engine before first token callback (exact cached prefix length!)
  std::atomic<int> cached_tokens_hit{0};

  // Optional accepted callback (fires once vision encode completes & request enters active scheduling)
  std::function<void(int prompt_tokens)> on_accepted;

  // Callback invoked from scheduler thread whenever new token(s) are generated
  // finish_reason: "" | "stop" | "length" | "cancelled" | "engine_failure"
  std::function<void(const std::vector<int32_t>& new_ids, bool finished, const std::string& finish_reason)> on_tokens;
  std::atomic<bool> cancelled{false};
};

struct EngineStats {
  int active_reqs = 0;
  int swapped_reqs = 0;
  int waiting_reqs = 0;
  int free_kv_tokens = 0;
  int capacity_kv_tokens = 0;
  uint64_t total_prefill_tokens = 0;
  uint64_t total_decode_tokens = 0;
  uint64_t total_mtp_steps = 0;
  uint64_t total_mtp_accepted = 0;
  size_t prefix_cache_bytes = 0;
  size_t prefix_cache_entries = 0;
  uint64_t prefix_cache_hits = 0;
  uint64_t prefix_cache_lookups = 0;
  uint64_t prefix_cached_tokens_total = 0;
  size_t kv_swap_bytes = 0;
  uint64_t kv_swaps_out = 0;
  uint64_t kv_swaps_in = 0;
  uint64_t vision_cache_hits = 0;
  uint64_t vision_cache_misses = 0;
  uint64_t nan_guard_trips = 0;
  uint64_t rep_breaker_trips = 0;
  bool vision_loaded = false;
  bool draining = false;
};

class Engine {
 public:
  Engine();
  ~Engine();

  void init(const EngineConfig& cfg, const TekkenTokenizer* tok = nullptr);
  void shutdown();

  // Validate guided_spec wire JSON upfront (returns false + error message on bad schema)
  bool validate_guided_spec(const std::string& wire_spec, std::string& err_msg);

  // Thread-safe request submission (returns unique request ID)
  uint64_t submit(std::shared_ptr<GenRequest> req);
  void begin_drain();
  bool is_draining() const noexcept { return draining_.load(std::memory_order_relaxed); }
  bool vision_ready() const noexcept { return weights_[0].vision.loaded; }
  EngineStats stats() const;

 private:
  struct ActiveReq;
  struct StepCmd;
  struct RankWorker;

  void scheduler_loop();
  void worker_loop(int rank);
  void dispatch_and_wait();

  // Rank-side execution methods (run on all 4 GPU worker threads in lockstep)
  void rank_capture_graphs(RankWorker& rw);
  void rank_run_prefill(RankWorker& rw);
  void rank_run_decode(RankWorker& rw);
  void rank_run_mtp_round(RankWorker& rw);
  void rank_run_flush_gdp_replay(RankWorker& rw);
  void rank_run_mtp_prefill(RankWorker& rw);
  void rank_zero_slots(RankWorker& rw);
  void rank_run_vision_encode(RankWorker& rw);
  void rank_run_kv_export(RankWorker& rw);
  void rank_run_kv_import(RankWorker& rw);
  void rank_run_guided_resample(RankWorker& rw);

  // Core forward pass primitives (shared between eager execution & CUDA graph capture)
  void forward_target_body(
      RankWorker& rw, int M, bool use_sp4, bool is_prefill, bool is_verify,
      int verify_B, int verify_K, int num_seqs, int max_seqlen, bool has_any_prefix,
      int max_ctx_cap,
      const int32_t* d_in_ids, const int32_t* d_cache_locs,
      const int32_t* d_req_ids, const int32_t* d_tok_req_ids, const int32_t* d_seq_lens,
      const int32_t* d_cu_seqlens, const uint8_t* d_has_init,
      const int64_t* d_cu_exp, const int64_t* d_chunk_idx, const int64_t* d_chunk_off,
      int nt_total,
      const std::vector<int>& h_seq_starts,
      const std::vector<int>& h_seq_lens_chunk,
      const std::vector<int>& h_seq_total_lens,
      const std::vector<int>& h_seq_req_ids,
      __half* d_out_hidden,
      const __half* d_vis_embeds = nullptr,
      const int32_t* d_vis_indices = nullptr,
      int n_vis_toks = 0);

  void forward_mtp_layer(
      RankWorker& rw, int M, int B_out, bool is_prefill, int max_ctx_cap,
      const int32_t* d_in_ids, const __half* d_target_h,
      const int32_t* d_cache_locs, const int32_t* d_write_lens,
      const int32_t* d_req_ids, const int32_t* d_seq_lens,
      const int32_t* d_tail_idx,
      int num_seqs, int max_seqlen, bool has_any_prefix, const int32_t* d_cu_seqlens,
      const std::vector<int>& h_seq_starts,
      const std::vector<int>& h_seq_lens_chunk,
      const std::vector<int>& h_seq_total_lens,
      const std::vector<int>& h_seq_req_ids,
      __half* d_out_hidden, int32_t* d_out_tokens,
      const __half* d_vis_embeds = nullptr,
      const int32_t* d_vis_indices = nullptr,
      int n_vis_toks = 0);

  // Helper: CPU top-p/temperature sampling from 4x top-64 candidates (returns -2 on NaN!)
  int32_t sample_from_top64(int batch_idx, float temp, float top_p, int top_k, uint64_t& rng_state);

  EngineConfig cfg_;
  std::array<GpuWeights, 4> weights_{};
  std::array<GpuKvPool, 4> kv_{};
  KvAllocator kv_alloc_;

  // Commercial Volatile-RAM Subsystems (ZERO disk/SSD persistence, ZDR wipe on evict!)
  VolatilePrefixCache prefix_cache_;
  KvSwapPool kv_swap_pool_;
  VolatileVisionCache vision_cache_;
  GuidedVocabIndex guided_vocab_;
  GuidedGrammarCache guided_grammars_{128};

  std::array<std::unique_ptr<RankWorker>, 4> workers_;
  std::array<std::thread, 4> worker_threads_;
  std::thread sched_thread_;

  SpinBarrier barrier_start_{5}; // 1 scheduler + 4 GPU workers
  SpinBarrier barrier_done_{5};
  std::atomic<bool> stop_{false};
  std::atomic<bool> draining_{false};
  std::unique_ptr<StepCmd> cmd_;

  mutable std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::queue<std::shared_ptr<GenRequest>> waiting_;
  std::atomic<uint64_t> next_uid_{1};

  // Live metrics
  std::atomic<int> stat_active_{0};
  std::atomic<int> stat_swapped_{0};
  std::atomic<int> stat_waiting_{0};
  std::atomic<uint64_t> stat_prefill_toks_{0};
  std::atomic<uint64_t> stat_decode_toks_{0};
  std::atomic<uint64_t> stat_mtp_steps_{0};
  std::atomic<uint64_t> stat_mtp_acc_{0};
  std::atomic<uint64_t> stat_nan_trips_{0};
  std::atomic<uint64_t> stat_rep_trips_{0};
};

}  // namespace nc
