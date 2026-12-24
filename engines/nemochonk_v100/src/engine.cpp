#include "engine.hpp"
#include "kernels.cuh"
#include "repetition_breaker.hpp"
#include "tekken.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <numeric>
#include <stdexcept>

namespace nc {

namespace {

static constexpr float kGdpScale = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr int kDecodeBuckets[] = {1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 128};
static constexpr int kVerifyBuckets[] = {1, 2, 4, 8, 12, 16};
static constexpr int kKvDmaChunkLocal = 8192;   // 8192 local toks/rank = 32K global toks (~45.5 MiB staging in arena)
static constexpr int kSwapQuantumSteps = 24;    // Fair decode steps before rotating long swapped requests

inline int pick_decode_bucket(int b) {
  for (int c : kDecodeBuckets) {
    if (b <= c) return c;
  }
  return 0;
}

inline int pick_verify_bucket(int b) {
  for (int c : kVerifyBuckets) {
    if (b <= c) return c;
  }
  return 0;
}

inline int pick_ctx_bucket(int max_seq) {
  if (max_seq <= 2048) return 2048;
  if (max_seq <= 16384) return 16384;
  if (max_seq <= 131072) return 131072;
  if (max_seq <= ModelConfig::kMaxPos) return ModelConfig::kMaxPos;
  return 0;
}

inline float rand_uniform01(uint64_t& s) {
  if (s == 0) s = 0x9e3779b97f4a7c15ull;
  s ^= s >> 12;
  s ^= s << 25;
  s ^= s >> 27;
  uint64_t v = s * 0x2545F4914F6CDD1Dull;
  return static_cast<float>((v >> 40) & 0xFFFFFFu) / 16777216.0f;
}

inline bool is_stop_id(const GenRequest& req, int32_t tok) noexcept {
  for (int32_t s : req.stop_ids) {
    if (s == tok) return true;
  }
  return false;
}

}  // namespace

struct Engine::ActiveReq {
  std::shared_ptr<GenRequest> req;
  int req_id = -1;                // 0..max_reqs-1 when HBM-resident, -1 when swapped to RAM
  int mtp_scratch[2] = {-1, -1};  // 2 dedicated fixed KV slots for MTP draft steps 1 & 2

  std::vector<int32_t> kv_slots;  // Allocated physical HBM2 KV slots while HBM-resident
  int prompt_len = 0;
  int prefilled = 0;              // Prompt tokens prefilled so far
  int seq_len = 0;                // Current valid KV length (target)
  int generated = 0;              // Output tokens generated so far
  int32_t last_token = 0;         // Last accepted token (input to next decode/verify)

  // MTP-3 state + deferred GDP ping-pong replay metadata
  bool mtp_ready = false;         // True iff MTP KV is synced up to seq_len - 1 and drafts valid
  bool mtp_kv_valid = false;      // True iff MTP KV has been populated for [0..seq_len-1)
  int32_t drafts[3] = {0, 0, 0};  // 3 speculative draft tokens following last_token
  int replay_slot = -1;           // 0..15 allocated while in MTP verify mode
  int pending_gdp_replay = 0;     // 0..4 accepted tokens awaiting deferred GDP state replay
  int replay_side = 0;            // 0/1 ping-pong side to WRITE on next verify (side^1 to READ)

  // Volatile RAM Prefix Cache & Checkpointing state
  int cached_tokens = 0;
  std::shared_ptr<const PrefixCacheEntry> pending_restore;
  bool retried_uncached = false;
  bool save_prefix_disabled = false;
  std::vector<int> ckpt_positions;  // Sorted ascending multiples of 4 to save during prefill
  size_t next_ckpt_idx = 0;
  std::vector<ImagePrefixBinding> img_bindings;

  // Multimodal Vision Embeddings (cached per image span, shared_ptr into VolatileVisionCache)
  struct SpanEmbed {
    int32_t at = 0;
    int32_t n = 0;
    std::shared_ptr<const VisionEmbedEntry> entry;
  };
  std::vector<SpanEmbed> vision_spans;
  bool vision_encoded = false;

  // Active-Request RAM KV Offload Swap blob (non-null iff swapped out to Host RAM!)
  std::unique_ptr<HostKvSwapBlob> swap_blob;
  bool swapped_was_prefilling = false;
  int steps_since_swap = 0;

  // Commercial Guided Decoding + [THINK]-aware Repetition Breaker
  GuidedDecoder guided;
  RepetitionCircuitBreaker rep_breaker;

  uint64_t rng = 0;
  uint32_t samp_step = 0;
  double submit_ms = 0.0;
};

enum class CmdKind : uint8_t {
  NONE = 0,
  STOP,
  CAPTURE_GRAPHS,
  ZERO_SLOTS,
  PREFILL,
  DECODE,
  MTP_ROUND,
  FLUSH_GDP_REPLAY,
  MTP_PREFILL,
  VISION_ENCODE,
  KV_EXPORT,
  KV_IMPORT,
  GUIDED_RESAMPLE
};

struct GraphKey {
  int kind; // 0=decode_greedy, 1=decode_sample, 20=mtp_round_greedy, 21=mtp_round_sample
  int B;
  int ctx_cap;
  bool operator==(const GraphKey& o) const {
    return kind == o.kind && B == o.B && ctx_cap == o.ctx_cap;
  }
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& k) const {
    return (static_cast<size_t>(k.kind) << 20) ^ (static_cast<size_t>(k.B) << 12) ^ static_cast<size_t>(k.ctx_cap);
  }
};

struct Engine::StepCmd {
  CmdKind kind = CmdKind::NONE;

  // ZERO_SLOTS
  std::vector<int> zero_req_ids;

  // PREFILL / MTP_PREFILL
  int M = 0;
  int num_seqs = 0;
  int max_seqlen = 0;
  int max_ctx = 0;
  bool has_any_prefix = false;
  bool need_sampling = false;
  bool run_mtp_kv_only = false;
  std::vector<int32_t> in_ids;
  std::vector<int32_t> cache_locs;
  std::vector<int32_t> seq_req_ids;
  std::vector<int32_t> tok_req_ids;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> cu_seqlens;
  std::vector<uint8_t> has_init;
  std::vector<int64_t> cu_exp;
  std::vector<int64_t> chunk_idx;
  std::vector<int64_t> chunk_off;
  int nt_total = 0;
  std::vector<int> seq_starts;
  std::vector<int> seq_lens_chunk;
  std::vector<int> seq_total_lens;
  std::vector<int> seq_kv_pos0;
  std::vector<int32_t> tail_indices;
  int num_finished_prompts = 0;

  // Multimodal scatter for current PREFILL / MTP_PREFILL chunk
  std::vector<uint16_t> vis_chunk_embeds;   // [n_vis_toks * 3072] FP16
  std::vector<int32_t>  vis_chunk_indices;  // [n_vis_toks] row index inside [0..M)
  std::vector<uint16_t> mtp_vis_embeds;     // Shifted +1 vision embeds for MTP_PREFILL
  std::vector<int32_t>  mtp_vis_indices;

  // DECODE / MTP_ROUND / FLUSH_GDP_REPLAY
  int B = 0;
  int B_pad = 0;
  int ctx_cap = 0;
  int K = 1;
  std::vector<int32_t> replay_slots;
  std::vector<int32_t> replay_ns;
  std::vector<int32_t> replay_sides;
  std::vector<float>    samp_temp;
  std::vector<float>    samp_topp;
  std::vector<int32_t>  samp_topk;
  std::vector<uint32_t> samp_seed_lo;
  std::vector<uint32_t> samp_seed_hi;
  std::vector<uint32_t> samp_step;

  // MTP_ROUND / MTP_PREFILL
  std::vector<int32_t> ext_req_ids;
  std::vector<int32_t> ext_seq_lens;
  std::vector<int32_t> draft_scratch0;
  std::vector<int32_t> draft_scratch1;
  std::vector<int32_t> draft_seq_len1;
  std::vector<int32_t> draft_seq_len2;
  std::vector<int32_t> mtp_next_ids;

  // VISION_ENCODE
  const uint16_t* vis_in_rgb_f16 = nullptr;
  int vis_H_p = 0;
  int vis_W_p = 0;
  std::vector<uint16_t> vis_out_embeds;  // Populated by Rank 0

  // KV_EXPORT / KV_IMPORT (shared by Prefix Cache Save/Restore AND Active KV RAM Swap!)
  int kv_req_id = -1;
  int kv_seq_len = 0;
  bool kv_include_mtp = false;
  bool kv_save_last_h = false;
  int kv_last_h_row = 0;                // Row inside rw.d_hidden_out to copy for last_target_h
  const int32_t* kv_global_slots = nullptr;
  std::array<uint8_t*, 4> kv_host_bufs{};
  std::array<uint8_t*, 4> gdp_host_bufs{};
  uint16_t* last_h_host_buf = nullptr;  // [3072] FP16 (Rank 0 only)
  // Optional 1-token MTP bridge during KV_IMPORT (prefix restore with has_mtp_kv=true)
  bool kv_run_mtp_bridge = false;
  int32_t kv_bridge_next_tok = 0;
  int32_t kv_bridge_slot = -1;
  const uint16_t* kv_bridge_h_f16 = nullptr;

  // GUIDED_RESAMPLE (runs ONLY on violating rows using still-resident rw.d_hidden_out!)
  int resample_R = 0;
  bool resample_need_sampling = false;
  std::vector<int32_t> resample_hidden_rows;
  std::vector<uint64_t> resample_masks_flat;  // [R * 4096] uint64 (full 262144-bit vocab mask per row)
  std::vector<float>    resample_temp;
  std::vector<float>    resample_topp;
  std::vector<int32_t>  resample_topk;
  std::vector<uint32_t> resample_seed_lo;
  std::vector<uint32_t> resample_seed_hi;
  std::vector<uint32_t> resample_step;
  std::vector<int32_t>  resample_out_tokens;

  // Outputs populated by Rank 0 (or all 4 ranks for prefill top-64 sampling)
  std::vector<int32_t> out_tokens;
  std::vector<int32_t> out_drafts;
  std::vector<int32_t> out_n_acc;
  std::array<std::vector<float>, 4>   top64_vals;
  std::array<std::vector<int32_t>, 4> top64_ids;
};

struct Engine::RankWorker {
  int rank = 0;
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  W8A16Workspace w8ws;
  GpuArena arena;

  static constexpr int kMaxTokMeta = 16384;
  int32_t* d_in_ids      = nullptr;
  int32_t* d_cache_locs  = nullptr;
  int32_t* d_seq_req_ids = nullptr;
  int32_t* d_tok_req_ids = nullptr;
  int32_t* d_seq_lens    = nullptr;
  int32_t* d_cu_seqlens  = nullptr;
  uint8_t* d_has_init    = nullptr;
  int64_t* d_cu_exp      = nullptr;
  int64_t* d_chunk_idx   = nullptr;
  int64_t* d_chunk_off   = nullptr;
  int32_t* d_tail_idx     = nullptr;
  int32_t* d_accept_idx   = nullptr;
  int32_t* d_dec_meta     = nullptr;  // Single-DMA contiguous decode metadata (1536 i32)
  int32_t* d_mtp_meta     = nullptr;  // Single-DMA contiguous MTP_ROUND metadata (512 i32, B <= 16)
  int32_t* d_replay_slots = nullptr;
  int32_t* d_replay_ns    = nullptr;
  int32_t* d_replay_sides = nullptr;

  int32_t*  dec_in_ids()      const { return d_dec_meta + 0; }
  int32_t*  dec_cache_locs()  const { return d_dec_meta + 128; }
  int32_t*  dec_seq_req_ids() const { return d_dec_meta + 256; }
  int32_t*  dec_tok_req_ids() const { return d_dec_meta + 384; }
  int32_t*  dec_seq_lens()    const { return d_dec_meta + 512; }
  float*    dec_temp()        const { return reinterpret_cast<float*>(d_dec_meta + 640); }
  float*    dec_topp()        const { return reinterpret_cast<float*>(d_dec_meta + 768); }
  int32_t*  dec_topk()        const { return d_dec_meta + 896; }
  uint32_t* dec_seed_lo()     const { return reinterpret_cast<uint32_t*>(d_dec_meta + 1024); }
  uint32_t* dec_seed_hi()     const { return reinterpret_cast<uint32_t*>(d_dec_meta + 1152); }
  uint32_t* dec_step()        const { return reinterpret_cast<uint32_t*>(d_dec_meta + 1280); }

  int32_t*  mtp_in_ids()      const { return d_mtp_meta + 0; }
  int32_t*  mtp_cache_locs()  const { return d_mtp_meta + 64; }
  int32_t*  mtp_tok_req_ids() const { return d_mtp_meta + 128; }
  int32_t*  mtp_seq_lens()    const { return d_mtp_meta + 192; }
  int32_t*  mtp_seq_req_ids() const { return d_mtp_meta + 256; }
  int32_t*  mtp_replay_slots()const { return d_mtp_meta + 272; }
  int32_t*  mtp_replay_ns()   const { return d_mtp_meta + 288; }
  int32_t*  mtp_replay_sides()const { return d_mtp_meta + 304; }
  int32_t*  mtp_ext_req_ids() const { return d_mtp_meta + 320; }
  int32_t*  mtp_d0_loc()      const { return d_mtp_meta + 336; }
  int32_t*  mtp_d1_loc()      const { return d_mtp_meta + 352; }
  float*    mtp_temp()        const { return reinterpret_cast<float*>(d_mtp_meta + 368); }
  float*    mtp_topp()        const { return reinterpret_cast<float*>(d_mtp_meta + 384); }
  int32_t*  mtp_topk()        const { return d_mtp_meta + 400; }
  uint32_t* mtp_seed_lo()     const { return reinterpret_cast<uint32_t*>(d_mtp_meta + 416); }
  uint32_t* mtp_seed_hi()     const { return reinterpret_cast<uint32_t*>(d_mtp_meta + 432); }
  uint32_t* mtp_step()        const { return reinterpret_cast<uint32_t*>(d_mtp_meta + 448); }

  __half*  d_hidden_out   = nullptr;
  __half*  d_logits_buf   = nullptr;
  int32_t* d_out_tokens   = nullptr;
  __half*  d_mtp_h_in     = nullptr;
  __half*  d_mtp_h_out    = nullptr;
  int32_t* d_mtp_toks_in  = nullptr;
  int32_t* d_mtp_toks_out = nullptr;
  int32_t* d_mtp_d0_len   = nullptr;
  int32_t* d_mtp_d1_len   = nullptr;
  int32_t* d_mtp_ext_ids  = nullptr;
  int32_t* d_mtp_ext_locs = nullptr;
  int32_t* d_mtp_tail_idx = nullptr;
  int32_t* d_mtp_ext_lens = nullptr;
  int32_t* d_round_out    = nullptr;

  float*    d_top64_vals    = nullptr;
  int32_t*  d_top64_ids     = nullptr;
  uint32_t* d_top64_loc     = nullptr;
  uint32_t* d_top64_ag      = nullptr;

  // Guided resample GPU buffers (8 KiB/row x 128 = 1 MiB)
  uint64_t* d_guided_masks  = nullptr;
  uint8_t*  d_guided_active = nullptr;

  int32_t* h_pin_i32       = nullptr;
  float*   h_pin_f32       = nullptr;
  int32_t* h_pin_meta[2]   = {nullptr, nullptr};
  int      meta_parity     = 0;

  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graphs;

  void init(int r) {
    rank = r;
    CUDA_CHECK(cudaSetDevice(rank));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH));

    w8ws.init(static_cast<size_t>(ModelConfig::kGdpLocalQKVGate) * ModelConfig::kHidden);
    mxfp4_init_smem_carveout();
    qpn4_init_smem_carveout();
    dcp4_init_smem_carveout();
    arena.init(2200ull * 1024 * 1024);

    CUDA_CHECK(cudaMalloc(&d_in_ids,      kMaxTokMeta * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cache_locs,  kMaxTokMeta * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_req_ids, 256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_req_ids, kMaxTokMeta * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_lens,    kMaxTokMeta * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cu_seqlens,  256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_has_init,    256 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_cu_exp,      256 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_chunk_idx,   8192 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_chunk_off,   256 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_tail_idx,     256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_accept_idx,   64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dec_meta,     1536 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_meta,     512 * sizeof(int32_t)));
    d_replay_slots = mtp_replay_slots();
    d_replay_ns    = mtp_replay_ns();
    d_replay_sides = mtp_replay_sides();

    CUDA_CHECK(cudaMalloc(&d_hidden_out,  static_cast<size_t>(kMaxTokMeta) * ModelConfig::kHidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_logits_buf,  static_cast<size_t>(128) * ModelConfig::kLocalVocab * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_tokens,  256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_h_in,    64ull * ModelConfig::kHidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mtp_h_out,   64ull * ModelConfig::kHidden * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mtp_toks_in, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_toks_out,64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_d0_len,   64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_d1_len,   64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_ext_ids,  64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_ext_locs, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_tail_idx, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mtp_ext_lens, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_round_out,    256 * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_top64_vals,   128 * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top64_ids,    128 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top64_loc,    128ull * 132u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_top64_ag,     4ull * 128ull * 132u * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&d_guided_masks,  128ull * (ModelConfig::kLocalVocab / 64) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_guided_active, 128 * sizeof(uint8_t)));

    CUDA_CHECK(cudaHostAlloc(&h_pin_i32,     65536 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pin_f32,     16384 * sizeof(float),   cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pin_meta[0], 2048 * sizeof(int32_t),  cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pin_meta[1], 2048 * sizeof(int32_t),  cudaHostAllocDefault));
  }

  void destroy() {
    CUDA_CHECK(cudaSetDevice(rank));
    for (auto& kv : graphs) cudaGraphExecDestroy(kv.second);
    graphs.clear();
    w8ws.destroy();
    arena.free_all();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    df(d_in_ids); df(d_cache_locs); df(d_seq_req_ids); df(d_tok_req_ids);
    df(d_seq_lens); df(d_cu_seqlens); df(d_has_init); df(d_cu_exp);
    df(d_chunk_idx); df(d_chunk_off); df(d_tail_idx); df(d_accept_idx);
    df(d_dec_meta); df(d_mtp_meta);
    d_replay_slots = d_replay_ns = d_replay_sides = nullptr;
    df(d_hidden_out); df(d_logits_buf); df(d_out_tokens);
    df(d_mtp_h_in); df(d_mtp_h_out); df(d_mtp_toks_in); df(d_mtp_toks_out);
    df(d_mtp_d0_len); df(d_mtp_d1_len);
    df(d_mtp_ext_ids); df(d_mtp_ext_locs); df(d_mtp_tail_idx); df(d_mtp_ext_lens);
    df(d_round_out);
    df(d_top64_vals); df(d_top64_ids); df(d_top64_loc); df(d_top64_ag);
    df(d_guided_masks); df(d_guided_active);
    if (h_pin_i32) cudaFreeHost(h_pin_i32);
    if (h_pin_f32) cudaFreeHost(h_pin_f32);
    if (h_pin_meta[0]) cudaFreeHost(h_pin_meta[0]);
    if (h_pin_meta[1]) cudaFreeHost(h_pin_meta[1]);
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
  }
};

Engine::Engine() = default;
Engine::~Engine() { shutdown(); }

void Engine::init(const EngineConfig& cfg, const TekkenTokenizer* tok) {
  cfg_ = cfg;
  cmd_ = std::make_unique<StepCmd>();

  // Configure volatile RAM caches (strictly RAM-only, ZERO disk/SSD, ZDR wipe on evict!)
  prefix_cache_.configure(cfg_.prefix_cache_gib << 30, 16384);
  kv_swap_pool_.set_budget(cfg_.kv_offload_gib << 30);
  if (tok) {
    const double tg0 = now_ms();
    guided_vocab_.build_from_tekken(*tok);
    fprintf(stderr, "[Guided] Built Tekken v15 GuidedVocabIndex (%zu vocab, %.1f MiB) in %.0f ms\n",
            guided_vocab_.vocab_size(), guided_vocab_.memory_bytes() / 1048576.0, now_ms() - tg0);
  }

  const int local_max_kv = ((cfg_.max_kv_tokens + 3) & ~3) / 4;
  const int local_usable = local_max_kv - 2 * cfg_.max_reqs;
  kv_alloc_.init(local_usable, cfg_.max_reqs);

  fprintf(stderr, "[Engine] Initializing NV2 P2P across 4x V100 GPUs...\n");
  nv2_init_all();

  fprintf(stderr, "[Engine] Loading language + Pixtral vision weights from %s...\n", cfg_.model_dir.c_str());
  load_weights_all_gpus(cfg_.model_dir, weights_);

  std::array<std::exception_ptr, 4> errs{};
  std::vector<std::thread> init_th;
  for (int r = 0; r < 4; ++r) {
    init_th.emplace_back([&, r]() {
      try {
        // Max single-sequence context is ALWAYS ModelConfig::kMaxPos (1M), even when global HBM2 pool is 2M+!
        kv_[r].init(r, cfg_.max_kv_tokens, cfg_.max_reqs, ModelConfig::kMaxPos);
        workers_[r] = std::make_unique<RankWorker>();
        workers_[r]->init(r);
      } catch (...) {
        errs[r] = std::current_exception();
      }
    });
  }
  for (auto& t : init_th) t.join();
  for (int r = 0; r < 4; ++r) if (errs[r]) std::rethrow_exception(errs[r]);

  stop_.store(false);
  draining_.store(false);
  for (int r = 0; r < 4; ++r) {
    worker_threads_[r] = std::thread(&Engine::worker_loop, this, r);
  }

  if (cfg_.enable_graphs) {
    const double tg0 = now_ms();
    cmd_->kind = CmdKind::CAPTURE_GRAPHS;
    dispatch_and_wait();
    fprintf(stderr, "[Engine] Captured all Decode & MTP-3 CUDA graphs in %.2f s\n",
            (now_ms() - tg0) / 1000.0);
  }

  for (int r = 0; r < 4; ++r) {
    size_t free_b = 0, tot_b = 0;
    CUDA_CHECK(cudaSetDevice(r));
    CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    if (r == 0) {
      fprintf(stderr,
              "[Engine] GPU 0 VRAM: %.2f / %.2f GiB used (%.2f GiB free | HBM2 Hot KV=%d | RAM Prefix=%zu GiB | RAM Offload=%zu GiB | Vision=%s)\n",
              (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, free_b / 1073741824.0,
              cfg_.max_kv_tokens, cfg_.prefix_cache_gib, cfg_.kv_offload_gib,
              weights_[0].vision.loaded ? "Pixtral-30L TP4 FP16" : "OFF");
    }
  }

  sched_thread_ = std::thread(&Engine::scheduler_loop, this);
  fprintf(stderr, "[Engine] Commercial ZDR NemoChonk-95B 4xV100 engine READY!\n");
}

void Engine::shutdown() {
  if (stop_.exchange(true)) return;
  q_cv_.notify_all();
  if (sched_thread_.joinable()) sched_thread_.join();
  if (worker_threads_[0].joinable()) {
    cmd_->kind = CmdKind::STOP;
    dispatch_and_wait();
    for (int r = 0; r < 4; ++r) {
      if (worker_threads_[r].joinable()) worker_threads_[r].join();
    }
  }
  prefix_cache_.clear();
  vision_cache_.clear();
  for (int r = 0; r < 4; ++r) {
    if (workers_[r]) workers_[r]->destroy();
    kv_[r].destroy();
    weights_[r].destroy();
  }
  nv2_destroy_all();
}

bool Engine::validate_guided_spec(const std::string& wire_spec, std::string& err_msg) {
  if (wire_spec.empty()) return true;
  if (!guided_vocab_.ready()) {
    err_msg = "guided decoding vocab index is not initialized";
    return false;
  }
  CompiledGuidedGrammar g;
  return guided_grammars_.get_or_compile(wire_spec, guided_vocab_, g, err_msg);
}

void Engine::begin_drain() {
  draining_.store(true, std::memory_order_relaxed);
  q_cv_.notify_all();
}

uint64_t Engine::submit(std::shared_ptr<GenRequest> req) {
  const uint64_t uid = next_uid_.fetch_add(1);
  req->req_uid = uid;
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    waiting_.push(std::move(req));
    stat_waiting_.store(static_cast<int>(waiting_.size()));
  }
  q_cv_.notify_one();
  return uid;
}

EngineStats Engine::stats() const {
  EngineStats s;
  s.active_reqs = stat_active_.load();
  s.swapped_reqs = stat_swapped_.load();
  s.waiting_reqs = stat_waiting_.load();
  s.free_kv_tokens = kv_alloc_.free_token_count();
  s.capacity_kv_tokens = kv_alloc_.capacity_tokens();
  s.total_prefill_tokens = stat_prefill_toks_.load();
  s.total_decode_tokens = stat_decode_toks_.load();
  s.total_mtp_steps = stat_mtp_steps_.load();
  s.total_mtp_accepted = stat_mtp_acc_.load();
  const auto ps = prefix_cache_.stats();
  s.prefix_cache_bytes = ps.used_bytes;
  s.prefix_cache_entries = ps.entries;
  s.prefix_cache_hits = ps.hits;
  s.prefix_cache_lookups = ps.lookups;
  s.prefix_cached_tokens_total = ps.cached_tokens_total;
  s.kv_swap_bytes = kv_swap_pool_.used_bytes();
  s.kv_swaps_out = kv_swap_pool_.total_swaps_out();
  s.kv_swaps_in = kv_swap_pool_.total_swaps_in();
  s.vision_cache_hits = vision_cache_.hits();
  s.vision_cache_misses = vision_cache_.misses();
  s.nan_guard_trips = stat_nan_trips_.load();
  s.rep_breaker_trips = stat_rep_trips_.load();
  s.vision_loaded = weights_[0].vision.loaded;
  s.draining = draining_.load();
  return s;
}

void Engine::dispatch_and_wait() {
  barrier_start_.wait();
  barrier_done_.wait();
}

void Engine::worker_loop(int rank) {
  CUDA_CHECK(cudaSetDevice(rank));
  RankWorker& rw = *workers_[rank];
  for (;;) {
    barrier_start_.wait();
    CmdKind k = cmd_->kind;
    if (k == CmdKind::STOP) {
      barrier_done_.wait();
      break;
    }
    try {
      switch (k) {
        case CmdKind::CAPTURE_GRAPHS:       rank_capture_graphs(rw); break;
        case CmdKind::ZERO_SLOTS:           rank_zero_slots(rw); break;
        case CmdKind::PREFILL:              rank_run_prefill(rw); break;
        case CmdKind::DECODE:               rank_run_decode(rw); break;
        case CmdKind::MTP_ROUND:            rank_run_mtp_round(rw); break;
        case CmdKind::FLUSH_GDP_REPLAY:     rank_run_flush_gdp_replay(rw); break;
        case CmdKind::MTP_PREFILL:          rank_run_mtp_prefill(rw); break;
        case CmdKind::VISION_ENCODE:        rank_run_vision_encode(rw); break;
        case CmdKind::KV_EXPORT:            rank_run_kv_export(rw); break;
        case CmdKind::KV_IMPORT:            rank_run_kv_import(rw); break;
        case CmdKind::GUIDED_RESAMPLE:      rank_run_guided_resample(rw); break;
        default: break;
      }
    } catch (const std::exception& ex) {
      fprintf(stderr, "[Rank %d] FATAL in cmd=%d: %s\n", rank, static_cast<int>(k), ex.what());
      fflush(stderr);
      std::_Exit(1);
    }
    barrier_done_.wait();
  }
}

void Engine::rank_zero_slots(RankWorker& rw) {
  for (int rid : cmd_->zero_req_ids) {
    kv_[rw.rank].zero_gdp_slot(rid, rw.stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(rw.stream));
}

void Engine::rank_run_vision_encode(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  cudaStream_t st = rw.stream;
  const int H_p = c.vis_H_p;
  const int W_p = c.vis_W_p;
  const int N_tok = (H_p >> 1) * (W_p >> 1);
  const size_t img_elems = 3ull * (H_p * 14) * (W_p * 14);
  const size_t out_elems = static_cast<size_t>(N_tok) * ModelConfig::kHidden;

  rw.arena.reset();
  __half* d_img = rw.arena.alloc<__half>(img_elems);
  __half* d_out = rw.arena.alloc<__half>(out_elems);

  CUDA_CHECK(cudaMemcpyAsync(d_img, c.vis_in_rgb_f16, img_elems * sizeof(__half), cudaMemcpyHostToDevice, st));
  pixtral_encode_image_f16(rank, rw.cublas, rw.arena, W.vision, d_img, H_p, W_p, d_out, st);
  if (rank == 0) {
    cmd_->vis_out_embeds.resize(out_elems);
    CUDA_CHECK(cudaMemcpyAsync(cmd_->vis_out_embeds.data(), d_out, out_elems * sizeof(__half), cudaMemcpyDeviceToHost, st));
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::rank_run_kv_export(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int rid = c.kv_req_id;
  const int seq_len = c.kv_seq_len;
  const int n_local = KvBlobLayout::rank_local_tokens(seq_len, rank);
  const int n_layers = c.kv_include_mtp ? KvBlobLayout::kNumDsaSaveLayers : ModelConfig::kNumDsaLayers;

  rw.arena.reset();

  // 1. Export all 32 GDP layers' (ssm, conv) states (~3.77 MiB/rank)
  uint8_t* gdp_dst = c.gdp_host_bufs[rank];
  if (gdp_dst && rid >= 0) {
    const size_t ssm_b  = KvBlobLayout::kGdpSsmBytesPerLayer;
    const size_t conv_b = KvBlobLayout::kGdpConvBytesPerLayer;
    for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(
          gdp_dst,
          reinterpret_cast<const uint8_t*>(KV.ssm_states[l]) + static_cast<size_t>(rid) * ssm_b,
          ssm_b, cudaMemcpyDeviceToHost, st));
      gdp_dst += ssm_b;
      CUDA_CHECK(cudaMemcpyAsync(
          gdp_dst,
          reinterpret_cast<const uint8_t*>(KV.conv_states[l]) + static_cast<size_t>(rid) * conv_b,
          conv_b, cudaMemcpyDeviceToHost, st));
      gdp_dst += conv_b;
    }
  }

  // 2. Export optional last_target_h (6 KiB on Rank 0) for bit-exact MTP prefix resume
  if (rank == 0 && c.kv_save_last_h && c.last_h_host_buf != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(
        c.last_h_host_buf,
        rw.d_hidden_out + static_cast<size_t>(c.kv_last_h_row) * ModelConfig::kHidden,
        static_cast<size_t>(ModelConfig::kHidden) * sizeof(__half),
        cudaMemcpyDeviceToHost, st));
  }

  // 3. Export DCP4 local KV tokens in chunked coalesced batches via kv_pack_dcp4_layer
  uint8_t* kv_dst_base = c.kv_host_bufs[rank];
  if (kv_dst_base && n_local > 0) {
    int32_t* d_slots_chunk = rw.arena.alloc<int32_t>(kKvDmaChunkLocal);
    uint8_t* d_pack_buf    = rw.arena.alloc<uint8_t>(static_cast<size_t>(kKvDmaChunkLocal) * KvBlobLayout::kBytesPerLayerTok);
    std::vector<int32_t> h_slots(kKvDmaChunkLocal);

    for (int l0 = 0; l0 < n_local; l0 += kKvDmaChunkLocal) {
      const int cnt = std::min(kKvDmaChunkLocal, n_local - l0);
      for (int i = 0; i < cnt; ++i) {
        h_slots[i] = c.kv_global_slots[(l0 + i) * 4 + rank];
      }
      CUDA_CHECK(cudaMemcpyAsync(d_slots_chunk, h_slots.data(), static_cast<size_t>(cnt) * 4, cudaMemcpyHostToDevice, st));
      const size_t layer_chunk_b = static_cast<size_t>(cnt) * KvBlobLayout::kBytesPerLayerTok;
      for (int l = 0; l < n_layers; ++l) {
        const uint8_t* sk = (l < ModelConfig::kNumDsaLayers) ? KV.k_e5m2[l]   : KV.mtp_k;
        const uint8_t* sv = (l < ModelConfig::kNumDsaLayers) ? KV.v_e5m2[l]   : KV.mtp_v;
        const int8_t*  si = (l < ModelConfig::kNumDsaLayers) ? KV.idx_k_i8[l] : KV.mtp_idx_k_i8;
        const float*   ss = (l < ModelConfig::kNumDsaLayers) ? KV.idx_k_sc[l] : KV.mtp_idx_k_sc;
        kv_pack_dcp4_layer(d_slots_chunk, cnt, sk, sv, si, ss, d_pack_buf, st);

        // Layout per chunk: [layer l][chunk l0] -> store contiguously per chunk so unpack is 1:1!
        // Buffer layout: for each chunk l0, for each layer l in [0..9):
        //   chunk_off = l0 * kBytesPerLocalTok + l * (cnt * 648)
        // Wait: even simpler, store layer-major across chunks at fixed stride n_local!
        // Let's lay out per-layer chunk-packed sequentially:
        //   chunk base = kv_dst_base + l0 * kBytesPerLocalTok + l * cnt * 648
        uint8_t* dst_ptr = kv_dst_base +
                           static_cast<size_t>(l0) * KvBlobLayout::kBytesPerLocalTok +
                           static_cast<size_t>(l) * layer_chunk_b;
        CUDA_CHECK(cudaMemcpyAsync(dst_ptr, d_pack_buf, layer_chunk_b, cudaMemcpyDeviceToHost, st));
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::rank_run_kv_import(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int rid = c.kv_req_id;
  const int seq_len = c.kv_seq_len;
  const int n_local = KvBlobLayout::rank_local_tokens(seq_len, rank);
  const int n_layers = c.kv_include_mtp ? KvBlobLayout::kNumDsaSaveLayers : ModelConfig::kNumDsaLayers;

  rw.arena.reset();

  // 1. Restore all 32 GDP layers' (ssm, conv) states
  const uint8_t* gdp_src = c.gdp_host_bufs[rank];
  if (gdp_src && rid >= 0) {
    const size_t ssm_b  = KvBlobLayout::kGdpSsmBytesPerLayer;
    const size_t conv_b = KvBlobLayout::kGdpConvBytesPerLayer;
    for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(
          reinterpret_cast<uint8_t*>(KV.ssm_states[l]) + static_cast<size_t>(rid) * ssm_b,
          gdp_src, ssm_b, cudaMemcpyHostToDevice, st));
      gdp_src += ssm_b;
      CUDA_CHECK(cudaMemcpyAsync(
          reinterpret_cast<uint8_t*>(KV.conv_states[l]) + static_cast<size_t>(rid) * conv_b,
          gdp_src, conv_b, cudaMemcpyHostToDevice, st));
      gdp_src += conv_b;
    }
  }

  // 2. Restore DCP4 local KV tokens + populate KV.req_to_tok[rid][0..n_local)!
  const uint8_t* kv_src_base = c.kv_host_bufs[rank];
  if (kv_src_base && n_local > 0) {
    int32_t* d_slots_chunk = rw.arena.alloc<int32_t>(kKvDmaChunkLocal);
    uint8_t* d_pack_buf    = rw.arena.alloc<uint8_t>(static_cast<size_t>(kKvDmaChunkLocal) * KvBlobLayout::kBytesPerLayerTok);
    std::vector<int32_t> h_slots(kKvDmaChunkLocal);

    for (int l0 = 0; l0 < n_local; l0 += kKvDmaChunkLocal) {
      const int cnt = std::min(kKvDmaChunkLocal, n_local - l0);
      for (int i = 0; i < cnt; ++i) {
        h_slots[i] = c.kv_global_slots[(l0 + i) * 4 + rank];
      }
      CUDA_CHECK(cudaMemcpyAsync(d_slots_chunk, h_slots.data(), static_cast<size_t>(cnt) * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(
          KV.req_to_tok + static_cast<size_t>(rid) * KV.local_max_seq + l0,
          h_slots.data(), static_cast<size_t>(cnt) * 4, cudaMemcpyHostToDevice, st));

      const size_t layer_chunk_b = static_cast<size_t>(cnt) * KvBlobLayout::kBytesPerLayerTok;
      for (int l = 0; l < n_layers; ++l) {
        const uint8_t* src_ptr = kv_src_base +
                                 static_cast<size_t>(l0) * KvBlobLayout::kBytesPerLocalTok +
                                 static_cast<size_t>(l) * layer_chunk_b;
        CUDA_CHECK(cudaMemcpyAsync(d_pack_buf, src_ptr, layer_chunk_b, cudaMemcpyHostToDevice, st));
        uint8_t* dk = (l < ModelConfig::kNumDsaLayers) ? KV.k_e5m2[l]   : KV.mtp_k;
        uint8_t* dv = (l < ModelConfig::kNumDsaLayers) ? KV.v_e5m2[l]   : KV.mtp_v;
        int8_t*  di = (l < ModelConfig::kNumDsaLayers) ? KV.idx_k_i8[l] : KV.mtp_idx_k_i8;
        float*   ds = (l < ModelConfig::kNumDsaLayers) ? KV.idx_k_sc[l] : KV.mtp_idx_k_sc;
        kv_unpack_dcp4_layer(d_slots_chunk, cnt, d_pack_buf, dk, dv, di, ds, st);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }

  // 3. Optional 1-token MTP bridge at pos P-1 (makes MTP KV bit-exact for [0..P) on restored prefixes!)
  if (c.kv_run_mtp_bridge && c.kv_bridge_h_f16 != nullptr && c.kv_bridge_slot >= 0) {
    int32_t h_id = c.kv_bridge_next_tok;
    int32_t h_loc = c.kv_bridge_slot;
    int32_t h_len = seq_len;  // pos = P-1 -> write_len = P
    int32_t h_rid = rid;
    CUDA_CHECK(cudaMemcpyAsync(rw.d_in_ids, &h_id, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_cache_locs, &h_loc, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_seq_lens, &h_len, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_seq_req_ids, &h_rid, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_h_in, c.kv_bridge_h_f16,
                               static_cast<size_t>(ModelConfig::kHidden) * sizeof(__half),
                               cudaMemcpyHostToDevice, st));
    forward_mtp_layer(rw, 1, 0, true, seq_len,
                      rw.d_in_ids, rw.d_mtp_h_in, rw.d_cache_locs, rw.d_seq_lens,
                      rw.d_seq_req_ids, rw.d_seq_lens, nullptr,
                      0, 0, false, nullptr, {}, {}, {}, {},
                      nullptr, nullptr);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::rank_run_guided_resample(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  cudaStream_t st = rw.stream;
  const int R = c.resample_R;
  if (R <= 0) return;
  const int H = ModelConfig::kHidden;
  const int local_V = ModelConfig::kLocalVocab;
  const int local_words = local_V / 64;  // 1024 uint64s = 8 KiB/row!
  const int total_words = ModelConfig::kVocabSize / 64;  // 4096 uint64s

  rw.arena.reset();
  CUDA_CHECK(cudaMemcpyAsync(rw.d_tail_idx, c.resample_hidden_rows.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice, st));
  __half* sel_h = rw.arena.alloc<__half>(static_cast<size_t>(R) * H);
  gather_rows_f16(rw.d_hidden_out, rw.d_tail_idx, sel_h, R, H, st);
  fp16_gemm_tn(rw.cublas, sel_h, W.lm_head, rw.d_logits_buf, R, local_V, H, 0.0f, st);

  // Extract this rank's 8 KiB/row quarter of the full 32 KiB vocab bitmask
  std::vector<uint64_t> local_masks(static_cast<size_t>(R) * local_words);
  std::vector<uint8_t>  active_flags(static_cast<size_t>(R), 1u);
  const int word_off = rank * local_words;
  for (int i = 0; i < R; ++i) {
    std::memcpy(local_masks.data() + static_cast<size_t>(i) * local_words,
                c.resample_masks_flat.data() + static_cast<size_t>(i) * total_words + word_off,
                static_cast<size_t>(local_words) * sizeof(uint64_t));
  }
  CUDA_CHECK(cudaMemcpyAsync(rw.d_guided_masks, local_masks.data(), local_masks.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_guided_active, active_flags.data(), active_flags.size(), cudaMemcpyHostToDevice, st));
  apply_guided_mask_f16(rw.d_logits_buf, rw.d_guided_masks, rw.d_guided_active, R, local_V, st);

  if (!c.resample_need_sampling) {
    nv2_argmax_vocab_shard_f16(rank, rw.d_logits_buf, rw.d_out_tokens, R, local_V, st);
  } else {
    int32_t* pm = rw.h_pin_meta[rw.meta_parity];
    rw.meta_parity ^= 1;
    std::memcpy(pm + 640,  c.resample_temp.data(),    static_cast<size_t>(R) * 4);
    std::memcpy(pm + 768,  c.resample_topp.data(),    static_cast<size_t>(R) * 4);
    std::memcpy(pm + 896,  c.resample_topk.data(),    static_cast<size_t>(R) * 4);
    std::memcpy(pm + 1024, c.resample_seed_lo.data(), static_cast<size_t>(R) * 4);
    std::memcpy(pm + 1152, c.resample_seed_hi.data(), static_cast<size_t>(R) * 4);
    std::memcpy(pm + 1280, c.resample_step.data(),    static_cast<size_t>(R) * 4);
    CUDA_CHECK(cudaMemcpyAsync(rw.d_dec_meta + 640, pm + 640, (640u + static_cast<size_t>(R)) * 4, cudaMemcpyHostToDevice, st));

    local_topk64_packed_f16(rw.d_logits_buf, rw.d_top64_loc, rw.dec_temp(), R, 1, local_V, rank * local_V, st);
    nv2_all_gather_f16(rank, reinterpret_cast<__half*>(rw.d_top64_ag),
                       reinterpret_cast<const __half*>(rw.d_top64_loc), R * 264, st);
    tp_merge_topk64_sample_gpu(rw.d_top64_ag, rw.dec_temp(), rw.dec_topp(), rw.dec_topk(),
                               rw.dec_seed_lo(), rw.dec_seed_hi(), rw.dec_step(),
                               rw.d_out_tokens, R, st);
  }

  if (rank == 0) {
    CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_out_tokens, static_cast<size_t>(R) * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cmd_->resample_out_tokens.assign(rw.h_pin_i32, rw.h_pin_i32 + R);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

void Engine::forward_target_body(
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
    const __half* d_vis_embeds,
    const int32_t* d_vis_indices,
    int n_vis_toks) {
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int H = ModelConfig::kHidden;
  const size_t base_mark = rw.arena.mark();
  const Nv2DirectPush dp = nv2_get_direct_push(rank);

  const int m_shard = use_sp4 ? ((M + 3) / 4) : M;
  const int m_pad = use_sp4 ? (m_shard * 4) : M;
  const int lo = use_sp4 ? (rank * m_shard) : 0;

  __half* emb_part = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* hidden   = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  vocab_parallel_embed_f16(d_in_ids, W.tok_embeddings, emb_part, M, H,
                           rank * ModelConfig::kLocalVocab, ModelConfig::kLocalVocab, st);
  if (use_sp4) nv2_all_reduce_2shot_f16(rank, hidden, emb_part, M * H, st);
  else         nv2_push_ar_f16(rank, hidden, emb_part, M * H, st);

  // Multimodal Vision Seam: overwrite [IMG] token rows with Pixtral embeddings (0 cost on text requests!)
  if (n_vis_toks > 0 && d_vis_embeds != nullptr && d_vis_indices != nullptr) {
    scatter_vision_embeds_f16(hidden, d_vis_embeds, d_vis_indices, n_vis_toks, H, st);
  }

  __half* streams       = rw.arena.alloc<__half>(static_cast<size_t>(m_shard) * ModelConfig::kWideHidden);
  __half* normed_mixer  = rw.arena.alloc<__half>(static_cast<size_t>(m_pad) * H);
  __half* normed_sc     = rw.arena.alloc<__half>(static_cast<size_t>(m_shard) * H);
  __half* ffn_normed    = rw.arena.alloc<__half>(static_cast<size_t>(m_pad) * H);
  __half* mixer_partial = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* ffn_p1        = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* ffn_p2        = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);

  init_wide_streams_f16(hidden, streams, M, H, lo, m_shard, st);

  const auto& b0 = W.blocks[0];
  const float*  b0_sc_r = (b0.spec.ffn == FfnKind::MOE) ? W.moe[b0.spec.moe_idx].shortcut_read_logit : nullptr;
  const __half* b0_sc_w = (b0.spec.ffn == FfnKind::MOE) ? W.moe[b0.spec.moe_idx].shortcut_norm : nullptr;
  if (use_sp4) {
    __half* nm_s = rw.arena.alloc<__half>(static_cast<size_t>(m_shard) * H);
    wide_residual_write_read_rmsnorm_f16(
        streams, nullptr, nullptr, nullptr,
        b0.attn_conn.read_logit, b0.attn_conn.norm_w, nm_s,
        b0_sc_r, b0_sc_w, b0_sc_r ? normed_sc : nullptr,
        m_shard, H, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
    nv2_all_gather_f16(rank, normed_mixer, nm_s, m_shard * H, st);
  } else {
    wide_residual_write_read_rmsnorm_f16(
        streams, nullptr, nullptr, nullptr,
        b0.attn_conn.read_logit, b0.attn_conn.norm_w, normed_mixer,
        b0_sc_r, b0_sc_w, b0_sc_r ? normed_sc : nullptr,
        M, H, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
  }

  const size_t blk_mark = rw.arena.mark();
  static const bool dbg_nan = (getenv("NEMOCHONK_DEBUG_NAN") != nullptr);

  for (int b = 0; b < ModelConfig::kNumBlocks; ++b) {
    rw.arena.restore(blk_mark);
    const auto& blk = W.blocks[b];

    bool mixer_did_dp = false;
    if (blk.spec.mixer == MixerKind::GDP) {
      const int gidx = blk.spec.gdp_idx;
      const auto& gw = W.gdp[gidx];
      __half* qkv_gate   = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kGdpLocalQKVGate);
      __half* decay_beta = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kGdpLocalDecayBeta);
      __half* normed_o   = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kGdpLocalOut);

      w8a16_plus_fp16_aux(rw.cublas, rw.w8ws, normed_mixer,
                          gw.wqkv_gate.q, gw.wqkv_gate.s, qkv_gate, ModelConfig::kGdpLocalQKVGate,
                          gw.w_decay_beta, decay_beta, ModelConfig::kGdpLocalDecayBeta,
                          M, H, gw.wqkv_gate.packed, st);

      if (is_prefill) {
        __half* mixed_qkv = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kGdpLocalQKV);
        __half* core_out  = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kGdpLocalOut);
        causal_conv1d_silu_prefill_f16(
            qkv_gate, gw.conv1d_w, KV.conv_states[gidx],
            d_req_ids, d_cu_seqlens, d_has_init, mixed_qkv,
            num_seqs, max_seqlen, ModelConfig::kGdpLocalQKV, ModelConfig::kGdpLocalQKVGate, st);
        gdp_prefill_3hh_f16(
            rw.arena, mixed_qkv, decay_beta, gw.A_log, gw.dt_bias,
            KV.ssm_states[gidx], d_req_ids, d_cu_seqlens,
            d_cu_exp, d_chunk_idx, d_chunk_off,
            num_seqs, M, nt_total, ModelConfig::kGdpLocalHeads, ModelConfig::kGdpLocalDecayBeta,
            kGdpScale, core_out, st);
        rmsnorm_gated_mamba2_f16(
            core_out, qkv_gate + ModelConfig::kGdpLocalQKV, gw.o_norm_w, normed_o,
            M, ModelConfig::kGdpLocalOut, ModelConfig::kGdpHeadV, ModelConfig::kRmsEps,
            ModelConfig::kGdpLocalQKVGate, st);
      } else if (is_verify) {
        gdp_verify_fused_3in1_f16(
            qkv_gate, decay_beta, gw.conv1d_w, gw.A_log, gw.dt_bias, gw.o_norm_w,
            KV.conv_states[gidx], KV.ssm_states[gidx], KV.conv_hist[gidx], KV.rbuf_kv[gidx],
            KV.gdp_o_scratch, KV.gdp_conv_done, KV.gdp_norm_done,
            d_req_ids, rw.d_replay_slots, rw.d_replay_ns, rw.d_replay_sides,
            normed_o, verify_B, verify_K, kGdpScale, ModelConfig::kRmsEps, st);
      } else {
        gdp_decode_fused_3in1_f16(
            qkv_gate, decay_beta, gw.conv1d_w, gw.A_log, gw.dt_bias, gw.o_norm_w,
            KV.conv_states[gidx], KV.ssm_states[gidx],
            KV.gdp_o_scratch, KV.gdp_conv_done, KV.gdp_norm_done,
            d_req_ids, normed_o, M, kGdpScale, ModelConfig::kRmsEps, st);
      }
      if (!use_sp4) {
        mixer_did_dp = w8a16_linear_directpush(
            rw.cublas, rw.w8ws, normed_o, gw.o_proj.q, gw.o_proj.s,
            mixer_partial, nullptr, dp, M, H, ModelConfig::kGdpLocalOut, gw.o_proj.packed, st);
      } else {
        w8a16_linear(rw.cublas, rw.w8ws, normed_o, gw.o_proj.q, gw.o_proj.s,
                     mixer_partial, M, H, ModelConfig::kGdpLocalOut, gw.o_proj.packed, 0.0f, st);
      }
    } else {
      const int didx = blk.spec.dsa_idx;
      const auto& dw = W.dsa[didx];
      __half* qkv      = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kDsaLocalQKV);
      __half* idx_kw   = rw.arena.alloc<__half>(static_cast<size_t>(M) * 132);
      __half* attn_out = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kDsaLocalQ);

      w8a16_plus_fp16_aux(rw.cublas, rw.w8ws, normed_mixer,
                          dw.qkv_proj.q, dw.qkv_proj.s, qkv, ModelConfig::kDsaLocalQKV,
                          dw.idx_wk_w, idx_kw, 132, M, H, dw.qkv_proj.packed, st);
      if (dbg_nan && is_prefill) {
        const int bad_qkv = debug_count_nonfinite_f16(
            qkv, static_cast<int64_t>(M) * ModelConfig::kDsaLocalQKV, st);
        if (bad_qkv > 0) {
          fprintf(stderr, "[DBG-NaN] rank=%d block=%d DSA-qkv bad=%d\n", rank, b, bad_qkv);
        }
        const int large_qkv = debug_count_large_f16(
            qkv, static_cast<int64_t>(M) * ModelConfig::kDsaLocalQKV, 57344.0f, st);
        if (large_qkv > 0) {
          fprintf(stderr, "[DBG-LARGE] rank=%d block=%d DSA-qkv |v|>57344 count=%d\n", rank, b, large_qkv);
        }
      }
      kv_write_e5m2_dcp4(qkv, d_cache_locs, d_seq_lens, KV.k_e5m2[didx], KV.v_e5m2[didx],
                         M, ModelConfig::kDsaLocalQKV, ModelConfig::kDsaLocalQ,
                         ModelConfig::kDsaLocalQ + ModelConfig::kDsaHeadDim, rank, st);
      indexer_k_norm_write_i8_dcp4(idx_kw, dw.idx_k_norm_w, dw.idx_k_norm_b,
                                   d_cache_locs, d_seq_lens, KV.idx_k_i8[didx], KV.idx_k_sc[didx],
                                   M, 132, ModelConfig::kIdxNormEps, rank, st);

      if (is_prefill) {
        if (!has_any_prefix && max_seqlen <= cfg_.prefill_chunk) {
          flash_dense_d256_prefill_f16(qkv, d_cu_seqlens, attn_out,
                                       num_seqs, max_seqlen, ModelConfig::kDsaLocalQKV,
                                       ModelConfig::kDsaScale, st);
        } else {
          for (int s = 0; s < num_seqs; ++s) {
            const int s_off = h_seq_starts[s];
            const int s_len = h_seq_lens_chunk[s];
            const int s_tot = h_seq_total_lens[s];
            const int s_rid = h_seq_req_ids[s];
            dcp4_dsa_prefill_prefix_e5m2(
                rank, rw.arena, rw.cublas,
                qkv + static_cast<size_t>(s_off) * ModelConfig::kDsaLocalQKV,
                normed_mixer + static_cast<size_t>(s_off) * H,
                idx_kw + static_cast<size_t>(s_off) * 132,
                dw.idx_q_norm_w, dw.idx_q_norm_b, dw.idx_wq_b,
                KV.k_e5m2[didx], KV.v_e5m2[didx], KV.idx_k_i8[didx], KV.idx_k_sc[didx],
                KV.req_to_tok, KV.local_max_seq, s_rid, d_seq_lens + s_off,
                attn_out + static_cast<size_t>(s_off) * ModelConfig::kDsaLocalQ,
                s_len, s_tot, ModelConfig::kDsaLocalQKV,
                ModelConfig::kIdxNormEps, ModelConfig::kIdxWeightsScale, ModelConfig::kDsaScale, st);
          }
        }
      } else if (is_verify && verify_K == 4) {
        int32_t* local_slots = nullptr;
        int32_t* local_cnt   = nullptr;
        if (max_ctx_cap > ModelConfig::kDsaTopK) {
          local_slots = rw.arena.alloc<int32_t>(static_cast<size_t>(M) * ModelConfig::kDsaTopK);
          local_cnt   = rw.arena.alloc<int32_t>(M);
          __half* q_idx = rw.arena.alloc<__half>(static_cast<size_t>(M) * 512);
          layernorm_fp16_gemm_tn(rw.cublas, rw.arena, normed_mixer,
                                 dw.idx_q_norm_w, dw.idx_q_norm_b, dw.idx_wq_b,
                                 q_idx, M, 512, H, ModelConfig::kIdxNormEps, st);
          dcp4_dsa_indexer_select(
              rank, rw.arena, q_idx, idx_kw, KV.idx_k_i8[didx], KV.idx_k_sc[didx],
              KV.req_to_tok, d_tok_req_ids, d_seq_lens, local_slots, local_cnt,
              M, 132, KV.local_max_seq, max_ctx_cap, ModelConfig::kIdxWeightsScale, st);
        }
        dcp4_dsa_verify_rt4_hmma_e5m2(
            rank, rw.arena, qkv, KV.k_e5m2[didx], KV.v_e5m2[didx],
            KV.req_to_tok, d_req_ids, d_seq_lens, local_slots, local_cnt,
            attn_out, verify_B, ModelConfig::kDsaLocalQKV, KV.local_max_seq, max_ctx_cap,
            ModelConfig::kDsaScale, st);
      } else {
        int32_t* local_slots = rw.arena.alloc<int32_t>(static_cast<size_t>(M) * ModelConfig::kDsaTopK);
        int32_t* local_cnt   = rw.arena.alloc<int32_t>(M);
        __half*  q_idx       = nullptr;
        if (max_ctx_cap > ModelConfig::kDsaTopK) {
          q_idx = rw.arena.alloc<__half>(static_cast<size_t>(M) * 512);
          layernorm_fp16_gemm_tn(rw.cublas, rw.arena, normed_mixer,
                                 dw.idx_q_norm_w, dw.idx_q_norm_b, dw.idx_wq_b,
                                 q_idx, M, 512, H, ModelConfig::kIdxNormEps, st);
        }
        dcp4_dsa_indexer_select(
            rank, rw.arena, q_idx, idx_kw, KV.idx_k_i8[didx], KV.idx_k_sc[didx],
            KV.req_to_tok, d_tok_req_ids, d_seq_lens, local_slots, local_cnt,
            M, 132, KV.local_max_seq, max_ctx_cap, ModelConfig::kIdxWeightsScale, st);
        dcp4_dsa_decode_mqa16_e5m2(
            rank, rw.arena, qkv, KV.k_e5m2[didx], KV.v_e5m2[didx],
            local_slots, local_cnt, attn_out, M, ModelConfig::kDsaLocalQKV, max_ctx_cap, ModelConfig::kDsaScale, st);
      }
      if (dbg_nan && is_prefill) {
        int64_t bad_idx[8] = {0};
        const int bad_attn = debug_find_nonfinite_f16(
            attn_out, static_cast<int64_t>(M) * ModelConfig::kDsaLocalQ, bad_idx, st);
        if (bad_attn > 0) {
          fprintf(stderr, "[DBG-NaN] rank=%d block=%d DSA-attn_out bad=%d (max_seqlen=%d prefix=%d)\n",
                  rank, b, bad_attn, max_seqlen, static_cast<int>(has_any_prefix));
          for (int j = 0; j < 4 && j < bad_attn; ++j) {
            fprintf(stderr, "[DBG-ROW] rank=%d block=%d idx=%lld row=%lld col=%lld\n",
                    rank, b, static_cast<long long>(bad_idx[j]),
                    static_cast<long long>(bad_idx[j] / ModelConfig::kDsaLocalQ),
                    static_cast<long long>(bad_idx[j] % ModelConfig::kDsaLocalQ));
          }
        }
      }

      if (!use_sp4) {
        mixer_did_dp = w8a16_linear_directpush(
            rw.cublas, rw.w8ws, attn_out, dw.o_proj.q, dw.o_proj.s,
            mixer_partial, nullptr, dp, M, H, ModelConfig::kDsaLocalQ, dw.o_proj.packed, st);
      } else {
        w8a16_linear(rw.cublas, rw.w8ws, attn_out, dw.o_proj.q, dw.o_proj.s,
                     mixer_partial, M, H, ModelConfig::kDsaLocalQ, dw.o_proj.packed, 0.0f, st);
      }
    }

    const bool is_last = (b == ModelConfig::kNumBlocks - 1);
    const float*  nr1  = is_last ? W.final_read_logit : W.blocks[b + 1].attn_conn.read_logit;
    const __half* nw1  = is_last ? W.final_norm_w     : W.blocks[b + 1].attn_conn.norm_w;
    const float*  nr2  = (!is_last && W.blocks[b + 1].spec.ffn == FfnKind::MOE)
                             ? W.moe[W.blocks[b + 1].spec.moe_idx].shortcut_read_logit : nullptr;
    const __half* nw2  = (!is_last && W.blocks[b + 1].spec.ffn == FfnKind::MOE)
                             ? W.moe[W.blocks[b + 1].spec.moe_idx].shortcut_norm : nullptr;
    __half* next_out1  = is_last ? d_out_hidden : normed_mixer;
    __half* next_out2  = nr2 ? normed_sc : nullptr;

    if (blk.spec.ffn == FfnKind::NONE) {
      if (use_sp4) {
        nv2_2shot_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            nr1, nw1, next_out1, nr2, nw2, next_out2,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
      } else {
        nv2_push_ar_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            nr1, nw1, next_out1, nr2, nw2, next_out2,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st, mixer_did_dp);
      }
    } else if (blk.spec.ffn == FfnKind::DENSE) {
      if (use_sp4) {
        nv2_2shot_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            blk.ffn_conn.read_logit, blk.ffn_conn.norm_w, ffn_normed,
            nullptr, nullptr, nullptr,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
      } else {
        nv2_push_ar_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            blk.ffn_conn.read_logit, blk.ffn_conn.norm_w, ffn_normed,
            nullptr, nullptr, nullptr,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st, mixer_did_dp);
      }
      const auto& dn = W.dense[blk.spec.dense_idx];
      __half* inter = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLocalDenseInter);
      w8a16_linear(rw.cublas, rw.w8ws, ffn_normed, dn.w1.q, dn.w1.s,
                   inter, M, ModelConfig::kLocalDenseInter, H, dn.w1.packed, ModelConfig::kClampScale, st);
      if (use_sp4) {
        w8a16_linear(rw.cublas, rw.w8ws, inter, dn.w2.q, dn.w2.s,
                     ffn_p1, M, H, ModelConfig::kLocalDenseInter, dn.w2.packed, 0.0f, st);
        nv2_2shot_wide_write_read_rmsnorm_f16(
            rank, ffn_p1, nullptr, streams,
            blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
            nr1, nw1, next_out1, nr2, nw2, next_out2,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
      } else {
        bool ffn_did_dp = w8a16_linear_directpush(
            rw.cublas, rw.w8ws, inter, dn.w2.q, dn.w2.s,
            ffn_p1, nullptr, dp, M, H, ModelConfig::kLocalDenseInter, dn.w2.packed, st);
        nv2_push_ar_wide_write_read_rmsnorm_f16(
            rank, ffn_p1, nullptr, streams,
            blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
            nr1, nw1, next_out1, nr2, nw2, next_out2,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st, ffn_did_dp);
      }
    } else {
      if (use_sp4) {
        nv2_2shot_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            blk.ffn_conn.read_logit, blk.ffn_conn.norm_w, ffn_normed,
            nullptr, nullptr, nullptr,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
      } else {
        nv2_push_ar_wide_write_read_rmsnorm_f16(
            rank, mixer_partial, nullptr, streams,
            blk.attn_conn.write_logit, blk.attn_conn.ret_logit,
            blk.ffn_conn.read_logit, blk.ffn_conn.norm_w, ffn_normed,
            nullptr, nullptr, nullptr,
            M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st, mixer_did_dp);
      }

      const auto& mw = W.moe[blk.spec.moe_idx];
      __half* sh_inter = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLocalSharedInter);
      w8a16_linear(rw.cublas, rw.w8ws, ffn_normed, mw.shared_w1.q, mw.shared_w1.s,
                   sh_inter, M, ModelConfig::kLocalSharedInter, H, mw.shared_w1.packed, ModelConfig::kClampScale, st);
      if (use_sp4 || M > 128) {
        w8a16_linear(rw.cublas, rw.w8ws, sh_inter, mw.shared_w2.q, mw.shared_w2.s,
                     ffn_p1, M, H, ModelConfig::kLocalSharedInter, mw.shared_w2.packed, 0.0f, st);
      }

      const __half* sc_full = normed_sc;
      if (use_sp4) {
        __half* sc_ag = rw.arena.alloc<__half>(static_cast<size_t>(m_pad) * H);
        nv2_all_gather_f16(rank, sc_ag, normed_sc, m_shard * H, st);
        sc_full = sc_ag;
      }

      __half*  down_shard = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLocalLatent);
      __half*  r_logits   = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLocalExperts);
      __half*  routed_in  = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLatent);
      float*   tk_w_full  = rw.arena.alloc<float>(static_cast<size_t>(M) * ModelConfig::kTopK);
      int32_t* tk_id_full = rw.arena.alloc<int32_t>(static_cast<size_t>(M) * ModelConfig::kTopK);

      w8a16_plus_fp16_aux(rw.cublas, rw.w8ws, sc_full,
                          mw.down_proj.q, mw.down_proj.s, down_shard, ModelConfig::kLocalLatent,
                          mw.gate, r_logits, ModelConfig::kLocalExperts,
                          M, H, mw.down_proj.packed, st);
      nv2_sharded_down_ag_and_router_top10_f16(
          rank, down_shard, r_logits, mw.router_biases,
          routed_in, tk_w_full, tk_id_full, M, ModelConfig::kRoutedScale, st);

      __half* routed_shard = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLocalLatent);

      if (!use_sp4 && M <= 128) {
        float* down_f32 = rw.arena.alloc<float>(static_cast<size_t>(M) * ModelConfig::kTopK * ModelConfig::kLatent);
        mxfp4_moe_forward_qpn_deferred(
            rw.arena, routed_in,
            mw.experts.w1_q, mw.experts.w1_s, mw.experts.w1_g,
            mw.experts.w2_q, mw.experts.w2_s, mw.experts.w2_g,
            tk_id_full, down_f32,
            M, ModelConfig::kNumExperts, ModelConfig::kLatent,
            ModelConfig::kLocalExpertInter, ModelConfig::kTopK, ModelConfig::kClampScale, st);
        nv2_push_ar_moe_route_sum_rmsnorm_slice_f16(
            rank, down_f32, tk_id_full, tk_w_full, mw.routed_norm, routed_shard,
            M, ModelConfig::kNumExperts, ModelConfig::kTopK,
            rank * ModelConfig::kLocalLatent, ModelConfig::kLocalLatent, ModelConfig::kRmsEps, st);
        if (mw.shared_w2.packed && mw.up_proj.packed) {
          bool ffn_did_dp = w8a16_kconcat_directpush(
              rw.cublas, rw.w8ws,
              sh_inter, mw.shared_w2.q, mw.shared_w2.s, ModelConfig::kLocalSharedInter,
              routed_shard, mw.up_proj.q, mw.up_proj.s, ModelConfig::kLocalLatent,
              ffn_p1, dp, M, H, st);
          nv2_push_ar_wide_write_read_rmsnorm_f16(
              rank, ffn_p1, nullptr, streams,
              blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
              nr1, nw1, next_out1, nr2, nw2, next_out2,
              M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st, ffn_did_dp);
        } else {
          w8a16_linear(rw.cublas, rw.w8ws, routed_shard, mw.up_proj.q, mw.up_proj.s,
                       ffn_p2, M, H, ModelConfig::kLocalLatent, mw.up_proj.packed, 0.0f, st);
          nv2_push_ar_wide_write_read_rmsnorm_f16(
              rank, ffn_p1, ffn_p2, streams,
              blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
              nr1, nw1, next_out1, nr2, nw2, next_out2,
              M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
        }
      } else {
        __half* routed_local = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kLatent);
        mxfp4_moe_forward_qpn(
            rw.arena, routed_in,
            mw.experts.w1_q, mw.experts.w1_s, mw.experts.w1_g,
            mw.experts.w2_q, mw.experts.w2_s, mw.experts.w2_g,
            tk_id_full, tk_w_full, routed_local,
            M, ModelConfig::kNumExperts, ModelConfig::kLatent,
            ModelConfig::kLocalExpertInter, ModelConfig::kTopK, ModelConfig::kClampScale, st);
        if (use_sp4) {
          nv2_2shot_rmsnorm_slice_f16(rank, routed_local, mw.routed_norm, routed_shard,
                                      M, rank * ModelConfig::kLocalLatent, ModelConfig::kLocalLatent,
                                      ModelConfig::kRmsEps, st);
          w8a16_linear(rw.cublas, rw.w8ws, routed_shard, mw.up_proj.q, mw.up_proj.s,
                       ffn_p1, M, H, ModelConfig::kLocalLatent, mw.up_proj.packed, 0.0f, st, 1.0f);
          nv2_2shot_wide_write_read_rmsnorm_f16(
              rank, ffn_p1, nullptr, streams,
              blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
              nr1, nw1, next_out1, nr2, nw2, next_out2,
              M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
        } else {
          nv2_push_ar_rmsnorm_slice_f16(rank, routed_local, mw.routed_norm, routed_shard,
                                        M, rank * ModelConfig::kLocalLatent, ModelConfig::kLocalLatent,
                                        ModelConfig::kRmsEps, st);
          w8a16_linear(rw.cublas, rw.w8ws, routed_shard, mw.up_proj.q, mw.up_proj.s,
                       ffn_p2, M, H, ModelConfig::kLocalLatent, mw.up_proj.packed, 0.0f, st);
          nv2_push_ar_wide_write_read_rmsnorm_f16(
              rank, ffn_p1, ffn_p2, streams,
              blk.ffn_conn.write_logit, blk.ffn_conn.ret_logit,
              nr1, nw1, next_out1, nr2, nw2, next_out2,
              M, ModelConfig::kRmsEps, ModelConfig::kRmsEps, ModelConfig::kWideMaxForget, st);
        }
      }
    }
    if (dbg_nan) {
      const int bad = debug_count_nonfinite_f16(
          streams, static_cast<int64_t>(m_shard) * ModelConfig::kWideHidden, st);
      if (bad > 0) {
        fprintf(stderr, "[DBG-NaN] rank=%d block=%d mixer=%s ffn=%d M=%d bad=%d\n",
                rank, b, blk.spec.mixer == MixerKind::GDP ? "GDP" : "DSA",
                static_cast<int>(blk.spec.ffn), M, bad);
      }
    }
  }

  rw.arena.restore(base_mark);
}

void Engine::forward_mtp_layer(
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
    const __half* d_vis_embeds,
    const int32_t* d_vis_indices,
    int n_vis_toks) {
  (void)is_prefill; (void)num_seqs; (void)max_seqlen; (void)has_any_prefix;
  (void)d_cu_seqlens; (void)h_seq_starts; (void)h_seq_lens_chunk;
  (void)h_seq_total_lens; (void)h_seq_req_ids;

  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  const auto& Mtp = W.mtp;
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int H = ModelConfig::kHidden;
  const bool big = (M > 512);
  const size_t mark = rw.arena.mark();
  const Nv2DirectPush dp = nv2_get_direct_push(rank);

  __half* emb_part    = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* emb         = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* e_in_s      = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kMtpInputShard);
  __half* x_part      = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* x           = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);
  __half* normed_attn = rw.arena.alloc<__half>(static_cast<size_t>(M) * H);

  vocab_parallel_embed_f16(d_in_ids, W.tok_embeddings, emb_part, M, H,
                           rank * ModelConfig::kLocalVocab, ModelConfig::kLocalVocab, st);
  if (big) nv2_all_reduce_2shot_f16(rank, emb, emb_part, M * H, st);
  else     nv2_push_ar_f16(rank, emb, emb_part, M * H, st);

  if (n_vis_toks > 0 && d_vis_embeds != nullptr && d_vis_indices != nullptr) {
    scatter_vision_embeds_f16(emb, d_vis_embeds, d_vis_indices, n_vis_toks, H, st);
  }

  if (rank < 2) {
    rmsnorm_half_slice_f16(emb, Mtp.norm_e, e_in_s, M, H, (rank & 1) * ModelConfig::kMtpInputShard, ModelConfig::kRmsEps, st);
  } else {
    rmsnorm_half_slice_f16(d_target_h, Mtp.norm_h, e_in_s, M, H, (rank & 1) * ModelConfig::kMtpInputShard, ModelConfig::kRmsEps, st);
  }
  if (big) {
    w8a16_linear(rw.cublas, rw.w8ws, e_in_s, Mtp.eagle_linear.q, Mtp.eagle_linear.s,
                 x_part, M, H, ModelConfig::kMtpInputShard, Mtp.eagle_linear.packed, 0.0f, st);
    nv2_all_reduce_2shot_f16(rank, x, x_part, M * H, st);
    rmsnorm_f16(x, Mtp.attn_norm, normed_attn, M, H, ModelConfig::kRmsEps, st);
  } else {
    bool eh_dp = w8a16_linear_directpush(rw.cublas, rw.w8ws, e_in_s, Mtp.eagle_linear.q, Mtp.eagle_linear.s,
                                         x_part, nullptr, dp, M, H, ModelConfig::kMtpInputShard,
                                         Mtp.eagle_linear.packed, st);
    nv2_push_ar_rmsnorm_f16(rank, x_part, nullptr, x, Mtp.attn_norm, normed_attn, M, ModelConfig::kRmsEps, st, eh_dp);
  }

  __half* qkv    = rw.arena.alloc<__half>(static_cast<size_t>(M) * ModelConfig::kDsaLocalQKV);
  __half* idx_kw = rw.arena.alloc<__half>(static_cast<size_t>(M) * 132);
  w8a16_plus_fp16_aux(rw.cublas, rw.w8ws, normed_attn,
                      Mtp.dsa.qkv_proj.q, Mtp.dsa.qkv_proj.s, qkv, ModelConfig::kDsaLocalQKV,
                      Mtp.dsa.idx_wk_w, idx_kw, 132, M, H, Mtp.dsa.qkv_proj.packed, st);
  kv_write_e5m2_dcp4(qkv, d_cache_locs, d_write_lens, KV.mtp_k, KV.mtp_v,
                     M, ModelConfig::kDsaLocalQKV, ModelConfig::kDsaLocalQ,
                     ModelConfig::kDsaLocalQ + ModelConfig::kDsaHeadDim, rank, st);
  indexer_k_norm_write_i8_dcp4(idx_kw, Mtp.dsa.idx_k_norm_w, Mtp.dsa.idx_k_norm_b,
                               d_cache_locs, d_write_lens, KV.mtp_idx_k_i8, KV.mtp_idx_k_sc,
                               M, 132, ModelConfig::kIdxNormEps, rank, st);

  if (B_out <= 0) {
    rw.arena.restore(mark);
    return;
  }

  const __half* q_use  = qkv;
  const __half* na_use = normed_attn;
  const __half* kw_use = idx_kw;
  __half*       res_use = x;
  int q_stride_use  = ModelConfig::kDsaLocalQKV;
  int kw_stride_use = 132;
  if (d_tail_idx != nullptr) {
    __half* q_t  = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kDsaLocalQKV);
    __half* na_t = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);
    __half* kw_t = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * 132);
    __half* x_t  = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);
    gather_rows_f16(qkv,         d_tail_idx, q_t,  B_out, ModelConfig::kDsaLocalQKV, st);
    gather_rows_f16(normed_attn, d_tail_idx, na_t, B_out, H, st);
    gather_rows_f16(idx_kw,      d_tail_idx, kw_t, B_out, 132, st);
    gather_rows_f16(x,           d_tail_idx, x_t,  B_out, H, st);
    q_use = q_t; na_use = na_t; kw_use = kw_t; res_use = x_t;
  }

  __half* sc_normed = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);
  rmsnorm_f16(res_use, Mtp.moe.shortcut_norm, sc_normed, B_out, H, ModelConfig::kRmsEps, st);

  int32_t* local_slots = rw.arena.alloc<int32_t>(static_cast<size_t>(B_out) * ModelConfig::kDsaTopK);
  int32_t* local_cnt   = rw.arena.alloc<int32_t>(B_out);
  __half*  q_idx       = nullptr;
  if (max_ctx_cap > ModelConfig::kDsaTopK) {
    q_idx = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * 512);
    layernorm_fp16_gemm_tn(rw.cublas, rw.arena, na_use,
                           Mtp.dsa.idx_q_norm_w, Mtp.dsa.idx_q_norm_b, Mtp.dsa.idx_wq_b,
                           q_idx, B_out, 512, H, ModelConfig::kIdxNormEps, st);
  }
  dcp4_dsa_indexer_select(
      rank, rw.arena, q_idx, kw_use, KV.mtp_idx_k_i8, KV.mtp_idx_k_sc,
      KV.req_to_tok, d_req_ids, d_seq_lens, local_slots, local_cnt,
      B_out, kw_stride_use, KV.local_max_seq, max_ctx_cap, ModelConfig::kIdxWeightsScale, st);

  __half* attn_out = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kDsaLocalQ);
  __half* o_part   = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);
  __half* ffn_in   = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);

  dcp4_dsa_decode_mqa16_e5m2(
      rank, rw.arena, q_use, KV.mtp_k, KV.mtp_v,
      local_slots, local_cnt, attn_out, B_out, q_stride_use, max_ctx_cap, ModelConfig::kDsaScale, st);
  bool mtp_o_dp = w8a16_linear_directpush(rw.cublas, rw.w8ws, attn_out, Mtp.dsa.o_proj.q, Mtp.dsa.o_proj.s,
                                          o_part, nullptr, dp, B_out, H, ModelConfig::kDsaLocalQ,
                                          Mtp.dsa.o_proj.packed, st);
  nv2_push_ar_rmsnorm_f16(rank, o_part, res_use, res_use, Mtp.ffn_norm, ffn_in, B_out, ModelConfig::kRmsEps, st, mtp_o_dp);

  const auto& mw = Mtp.moe;
  __half* sh_inter = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLocalSharedInter);
  __half* p1       = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);
  __half* p2       = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * H);

  w8a16_linear(rw.cublas, rw.w8ws, ffn_in, mw.shared_w1.q, mw.shared_w1.s,
               sh_inter, B_out, ModelConfig::kLocalSharedInter, H, mw.shared_w1.packed, ModelConfig::kClampScale, st);

  __half*  down_shard   = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLocalLatent);
  __half*  r_logits     = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLocalExperts);
  float*   tk_w         = rw.arena.alloc<float>(static_cast<size_t>(B_out) * ModelConfig::kTopK);
  int32_t* tk_id        = rw.arena.alloc<int32_t>(static_cast<size_t>(B_out) * ModelConfig::kTopK);
  __half*  routed_in    = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLatent);
  __half*  routed_local = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLatent);
  __half*  routed_shard = rw.arena.alloc<__half>(static_cast<size_t>(B_out) * ModelConfig::kLocalLatent);

  w8a16_plus_fp16_aux(rw.cublas, rw.w8ws, sc_normed,
                      mw.down_proj.q, mw.down_proj.s, down_shard, ModelConfig::kLocalLatent,
                      mw.gate, r_logits, ModelConfig::kLocalExperts,
                      B_out, H, mw.down_proj.packed, st);
  nv2_sharded_down_ag_and_router_top10_f16(
      rank, down_shard, r_logits, mw.router_biases,
      routed_in, tk_w, tk_id, B_out, ModelConfig::kRoutedScale, st);
  if (B_out <= 128) {
    float* down_f32 = rw.arena.alloc<float>(static_cast<size_t>(B_out) * ModelConfig::kTopK * ModelConfig::kLatent);
    mxfp4_moe_forward_qpn_deferred(
        rw.arena, routed_in,
        mw.experts.w1_q, mw.experts.w1_s, mw.experts.w1_g,
        mw.experts.w2_q, mw.experts.w2_s, mw.experts.w2_g,
        tk_id, down_f32,
        B_out, ModelConfig::kNumExperts, ModelConfig::kLatent,
        ModelConfig::kLocalExpertInter, ModelConfig::kTopK, ModelConfig::kClampScale, st);
    nv2_push_ar_moe_route_sum_rmsnorm_slice_f16(
        rank, down_f32, tk_id, tk_w, mw.routed_norm, routed_shard,
        B_out, ModelConfig::kNumExperts, ModelConfig::kTopK,
        rank * ModelConfig::kLocalLatent, ModelConfig::kLocalLatent, ModelConfig::kRmsEps, st);
  } else {
    mxfp4_moe_forward_qpn(
        rw.arena, routed_in,
        mw.experts.w1_q, mw.experts.w1_s, mw.experts.w1_g,
        mw.experts.w2_q, mw.experts.w2_s, mw.experts.w2_g,
        tk_id, tk_w, routed_local,
        B_out, ModelConfig::kNumExperts, ModelConfig::kLatent,
        ModelConfig::kLocalExpertInter, ModelConfig::kTopK, ModelConfig::kClampScale, st);
    nv2_push_ar_rmsnorm_slice_f16(rank, routed_local, mw.routed_norm, routed_shard,
                                  B_out, rank * ModelConfig::kLocalLatent, ModelConfig::kLocalLatent,
                                  ModelConfig::kRmsEps, st);
  }
  if (B_out <= 128 && mw.shared_w2.packed && mw.up_proj.packed) {
    bool mtp_ffn_dp = w8a16_kconcat_directpush(
        rw.cublas, rw.w8ws,
        sh_inter, mw.shared_w2.q, mw.shared_w2.s, ModelConfig::kLocalSharedInter,
        routed_shard, mw.up_proj.q, mw.up_proj.s, ModelConfig::kLocalLatent,
        p1, dp, B_out, H, st);
    nv2_push_ar_rmsnorm_f16(rank, p1, res_use, nullptr, Mtp.norm, d_out_hidden, B_out, ModelConfig::kRmsEps, st, mtp_ffn_dp);
  } else {
    w8a16_linear(rw.cublas, rw.w8ws, sh_inter, mw.shared_w2.q, mw.shared_w2.s,
                 p1, B_out, H, ModelConfig::kLocalSharedInter, mw.shared_w2.packed, 0.0f, st);
    w8a16_linear(rw.cublas, rw.w8ws, routed_shard, mw.up_proj.q, mw.up_proj.s,
                 p2, B_out, H, ModelConfig::kLocalLatent, mw.up_proj.packed, 0.0f, st);
    add_f16(p1, p2, p1, B_out * H, st);
    nv2_push_ar_rmsnorm_f16(rank, p1, res_use, nullptr, Mtp.norm, d_out_hidden, B_out, ModelConfig::kRmsEps, st, false);
  }

  qpn4_lm_head_certify_argmax(
      rank, rw.arena, d_out_hidden,
      W.lm_head_qpn4.q, W.lm_head_qpn4.s, W.lm_head,
      d_out_tokens, B_out, ModelConfig::kLocalVocab, H,
      rank * ModelConfig::kLocalVocab, st);

  rw.arena.restore(mark);
}

void Engine::rank_capture_graphs(RankWorker& rw) {
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int H = ModelConfig::kHidden;
  std::vector<int> empty_v;

  std::vector<int32_t> dec_init(1536, 0);
  for (int i = 0; i < 128; ++i) {
    dec_init[128 + i] = -1;
    dec_init[256 + i] = -1;
    dec_init[512 + i] = 1;
    float one = 1.0f;
    std::memcpy(&dec_init[768 + i], &one, 4);
  }
  std::vector<int32_t> mtp_init(512, 0);
  for (int i = 0; i < 64; ++i) {
    mtp_init[64 + i] = -1;
    mtp_init[192 + i] = 1;
  }
  for (int i = 0; i < 16; ++i) {
    mtp_init[256 + i] = -1;
    mtp_init[336 + i] = -1;
    mtp_init[352 + i] = -1;
    float one = 1.0f;
    std::memcpy(&mtp_init[384 + i], &one, 4);
  }
  CUDA_CHECK(cudaMemcpyAsync(rw.d_dec_meta, dec_init.data(), dec_init.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_meta, mtp_init.data(), mtp_init.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemsetAsync(rw.d_mtp_h_in, 0, 64ull * H * sizeof(__half), st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  auto run_decode_body = [&](int B, int ctx_cap, bool do_sample) {
    rw.arena.reset();
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.dec_tok_req_ids(), rw.dec_seq_lens(), rw.dec_cache_locs(), B, KV.local_max_seq, rank, st);
    forward_target_body(rw, B, false, false, false, 0, 1, 0, 0, false, ctx_cap,
                        rw.dec_in_ids(), rw.dec_cache_locs(), rw.dec_seq_req_ids(), rw.dec_tok_req_ids(), rw.dec_seq_lens(),
                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        empty_v, empty_v, empty_v, empty_v, rw.d_hidden_out);
    if (!do_sample) {
      qpn4_lm_head_certify_argmax(
          rank, rw.arena, rw.d_hidden_out,
          W.lm_head_qpn4.q, W.lm_head_qpn4.s, W.lm_head,
          rw.d_out_tokens, B, ModelConfig::kLocalVocab, H,
          rank * ModelConfig::kLocalVocab, st);
    } else {
      fp16_gemm_tn(rw.cublas, rw.d_hidden_out, W.lm_head, rw.d_logits_buf,
                   B, ModelConfig::kLocalVocab, H, 0.0f, st);
      local_topk64_packed_f16(
          rw.d_logits_buf, rw.d_top64_loc, rw.dec_temp(),
          B, 1, ModelConfig::kLocalVocab, rank * ModelConfig::kLocalVocab, st);
      nv2_all_gather_f16(
          rank, reinterpret_cast<__half*>(rw.d_top64_ag),
          reinterpret_cast<const __half*>(rw.d_top64_loc), B * 264, st);
      tp_merge_topk64_sample_gpu(
          rw.d_top64_ag, rw.dec_temp(), rw.dec_topp(), rw.dec_topk(),
          rw.dec_seed_lo(), rw.dec_seed_hi(), rw.dec_step(),
          rw.d_out_tokens, B, st);
    }
  };

  auto run_mtp_round_body = [&](int B, int ctx_cap, bool do_sample) {
    rw.arena.reset();
    const int M = B * 4;
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_tok_req_ids(), rw.mtp_seq_lens(), rw.mtp_cache_locs(), M, KV.local_max_seq, rank, st);
    forward_target_body(rw, M, false, false, true, B, 4, 0, 0, false, ctx_cap,
                        rw.mtp_in_ids(), rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_tok_req_ids(), rw.mtp_seq_lens(),
                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        empty_v, empty_v, empty_v, empty_v, rw.d_hidden_out);
    if (!do_sample) {
      qpn4_lm_head_certify_argmax(
          rank, rw.arena, rw.d_hidden_out,
          W.lm_head_qpn4.q, W.lm_head_qpn4.s, W.lm_head,
          rw.d_out_tokens, M, ModelConfig::kLocalVocab, H,
          rank * ModelConfig::kLocalVocab, st);
      mtp_greedy_prep_sync(
          rw.mtp_in_ids(), rw.d_out_tokens, rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_seq_lens(),
          rw.d_accept_idx, rw.d_mtp_ext_ids, rw.d_mtp_ext_locs, rw.d_mtp_tail_idx,
          rw.d_mtp_ext_lens, rw.d_mtp_d0_len, rw.d_mtp_d1_len, rw.d_round_out, B, st);
    } else {
      fp16_gemm_tn(rw.cublas, rw.d_hidden_out, W.lm_head, rw.d_logits_buf,
                   M, ModelConfig::kLocalVocab, H, 0.0f, st);
      local_topk64_packed_f16(
          rw.d_logits_buf, rw.d_top64_loc, rw.mtp_temp(),
          M, 4, ModelConfig::kLocalVocab, rank * ModelConfig::kLocalVocab, st);
      nv2_all_gather_f16(
          rank, reinterpret_cast<__half*>(rw.d_top64_ag),
          reinterpret_cast<const __half*>(rw.d_top64_loc), M * 264, st);
      mtp_rejection_prep_sync(
          rw.d_top64_ag, rw.mtp_in_ids(), rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_seq_lens(),
          rw.mtp_temp(), rw.mtp_topp(), rw.mtp_topk(), rw.mtp_seed_lo(), rw.mtp_seed_hi(), rw.mtp_step(),
          rw.d_accept_idx, rw.d_mtp_ext_ids, rw.d_mtp_ext_locs, rw.d_mtp_tail_idx,
          rw.d_mtp_ext_lens, rw.d_mtp_d0_len, rw.d_mtp_d1_len, rw.d_round_out, B, st);
    }
    forward_mtp_layer(rw, M, B, false, ctx_cap,
                      rw.d_mtp_ext_ids, rw.d_hidden_out, rw.d_mtp_ext_locs, rw.mtp_seq_lens(),
                      rw.mtp_ext_req_ids(), rw.d_mtp_ext_lens, rw.d_mtp_tail_idx,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_in, rw.d_round_out + M);
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_ext_req_ids(), rw.d_mtp_d0_len, rw.mtp_d0_loc(), B, KV.local_max_seq, rank, st);
    forward_mtp_layer(rw, B, B, false, ctx_cap,
                      rw.d_round_out + M, rw.d_mtp_h_in, rw.mtp_d0_loc(), rw.d_mtp_d0_len,
                      rw.mtp_ext_req_ids(), rw.d_mtp_d0_len, nullptr,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_out, rw.d_round_out + M + B);
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_ext_req_ids(), rw.d_mtp_d1_len, rw.mtp_d1_loc(), B, KV.local_max_seq, rank, st);
    forward_mtp_layer(rw, B, B, false, ctx_cap,
                      rw.d_round_out + M + B, rw.d_mtp_h_out, rw.mtp_d1_loc(), rw.d_mtp_d1_len,
                      rw.mtp_ext_req_ids(), rw.d_mtp_d1_len, nullptr,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_in, rw.d_round_out + M + 2 * B);
  };

  run_decode_body(1, 2048, false);
  run_decode_body(1, 2048, true);
  run_decode_body(1, 16384, false);
  if (cfg_.enable_mtp) {
    run_mtp_round_body(1, 2048, false);
    run_mtp_round_body(1, 2048, true);
    run_mtp_round_body(1, 16384, false);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  auto capture_one = [&](GraphKey key, auto&& fn) {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    fn();
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    rw.graphs[key] = exec;
  };

  for (int B : kDecodeBuckets) {
    capture_one({0, B, 2048},   [&]() { run_decode_body(B, 2048,   false); });
    capture_one({0, B, 16384},  [&]() { run_decode_body(B, 16384,  false); });
    capture_one({0, B, 131072}, [&]() { run_decode_body(B, 131072, false); });
    capture_one({1, B, 2048},   [&]() { run_decode_body(B, 2048,   true); });
    capture_one({1, B, 16384},  [&]() { run_decode_body(B, 16384,  true); });
    capture_one({1, B, 131072}, [&]() { run_decode_body(B, 131072, true); });
    if (B <= 64) {
      capture_one({0, B, ModelConfig::kMaxPos}, [&]() { run_decode_body(B, ModelConfig::kMaxPos, false); });
      capture_one({1, B, ModelConfig::kMaxPos}, [&]() { run_decode_body(B, ModelConfig::kMaxPos, true); });
    }
  }

  if (cfg_.enable_mtp) {
    for (int B : kVerifyBuckets) {
      capture_one({20, B, 2048},  [&]() { run_mtp_round_body(B, 2048,  false); });
      capture_one({20, B, 16384}, [&]() { run_mtp_round_body(B, 16384, false); });
      capture_one({21, B, 2048},  [&]() { run_mtp_round_body(B, 2048,  true); });
      capture_one({21, B, 16384}, [&]() { run_mtp_round_body(B, 16384, true); });
      if (B <= 8) {
        capture_one({20, B, 131072},              [&]() { run_mtp_round_body(B, 131072,              false); });
        capture_one({21, B, 131072},              [&]() { run_mtp_round_body(B, 131072,              true); });
        capture_one({20, B, ModelConfig::kMaxPos}, [&]() { run_mtp_round_body(B, ModelConfig::kMaxPos, false); });
        capture_one({21, B, ModelConfig::kMaxPos}, [&]() { run_mtp_round_body(B, ModelConfig::kMaxPos, true); });
      }
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::rank_run_prefill(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int H = ModelConfig::kHidden;

  rw.arena.reset();
  CUDA_CHECK(cudaMemcpyAsync(rw.d_in_ids,      c.in_ids.data(),      c.M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_cache_locs,  c.cache_locs.data(),  c.M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_seq_req_ids, c.seq_req_ids.data(), c.num_seqs * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_seq_lens,    c.seq_lens.data(),    c.M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_cu_seqlens,  c.cu_seqlens.data(),  (c.num_seqs + 1) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_has_init,    c.has_init.data(),    c.num_seqs, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_cu_exp,      c.cu_exp.data(),      (c.num_seqs + 1) * 8, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_chunk_idx,   c.chunk_idx.data(),   c.chunk_idx.size() * 8, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_chunk_off,   c.chunk_off.data(),   (c.num_seqs + 1) * 8, cudaMemcpyHostToDevice, st));

  // Optional multimodal vision embeddings for this chunk
  __half*  d_vis_emb = nullptr;
  int32_t* d_vis_idx = nullptr;
  const int n_vis = static_cast<int>(c.vis_chunk_indices.size());
  if (n_vis > 0) {
    d_vis_emb = rw.arena.alloc<__half>(static_cast<size_t>(n_vis) * H);
    d_vis_idx = rw.arena.alloc<int32_t>(static_cast<size_t>(n_vis));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_emb, c.vis_chunk_embeds.data(), static_cast<size_t>(n_vis) * H * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_idx, c.vis_chunk_indices.data(), static_cast<size_t>(n_vis) * 4, cudaMemcpyHostToDevice, st));
  }

  int pin_off = 0;
  for (int s = 0; s < c.num_seqs; ++s) {
    const int rid = c.seq_req_ids[s];
    const int pos0 = c.seq_kv_pos0[s];
    const int s_off = c.seq_starts[s];
    const int s_len = c.seq_lens_chunk[s];
    const int first_t = (rank - (pos0 & 3)) & 3;
    if (first_t >= s_len) continue;
    const int lpos0 = (pos0 + first_t) >> 2;
    const int cnt = ((s_len - 1 - first_t) >> 2) + 1;
    int32_t* dst_pin = rw.h_pin_i32 + pin_off;
    for (int k = 0; k < cnt; ++k) dst_pin[k] = c.cache_locs[s_off + first_t + k * 4];
    CUDA_CHECK(cudaMemcpyAsync(
        KV.req_to_tok + static_cast<size_t>(rid) * KV.local_max_seq + lpos0,
        dst_pin, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    pin_off += cnt;
  }

  const bool use_sp4 = (c.M > 512);
  forward_target_body(rw, c.M, use_sp4, true, false, 0, 1,
                      c.num_seqs, c.max_seqlen, c.has_any_prefix, c.max_ctx,
                      rw.d_in_ids, rw.d_cache_locs, rw.d_seq_req_ids, nullptr, rw.d_seq_lens,
                      rw.d_cu_seqlens, rw.d_has_init, rw.d_cu_exp, rw.d_chunk_idx, rw.d_chunk_off,
                      c.nt_total, c.seq_starts, c.seq_lens_chunk, c.seq_total_lens, c.seq_req_ids,
                      rw.d_hidden_out, d_vis_emb, d_vis_idx, n_vis);

  if (c.num_finished_prompts > 0) {
    const int nf = c.num_finished_prompts;
    CUDA_CHECK(cudaMemcpyAsync(rw.d_tail_idx, c.tail_indices.data(), nf * 4, cudaMemcpyHostToDevice, st));
    __half* tail_h = rw.arena.alloc<__half>(static_cast<size_t>(nf) * H);
    gather_rows_f16(rw.d_hidden_out, rw.d_tail_idx, tail_h, nf, H, st);
    fp16_gemm_tn(rw.cublas, tail_h, W.lm_head, rw.d_logits_buf, nf, ModelConfig::kLocalVocab, H, 0.0f, st);
    if (!c.need_sampling) {
      nv2_argmax_vocab_shard_f16(rank, rw.d_logits_buf, rw.d_out_tokens, nf, ModelConfig::kLocalVocab, st);
      if (rank == 0) {
        CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_out_tokens, nf * 4, cudaMemcpyDeviceToHost, st));
      }
    } else {
      vocab_top64_shard_f16(rw.d_logits_buf, rw.d_top64_vals, rw.d_top64_ids,
                            nf, ModelConfig::kLocalVocab, rank * ModelConfig::kLocalVocab, st);
      CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_f32, rw.d_top64_vals, nf * 64 * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_top64_ids,  nf * 64 * 4, cudaMemcpyDeviceToHost, st));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  if (c.num_finished_prompts > 0) {
    const int nf = c.num_finished_prompts;
    if (!c.need_sampling) {
      if (rank == 0) {
        cmd_->out_tokens.assign(rw.h_pin_i32, rw.h_pin_i32 + nf);
      }
    } else {
      cmd_->top64_vals[rank].assign(rw.h_pin_f32, rw.h_pin_f32 + nf * 64);
      cmd_->top64_ids[rank].assign(rw.h_pin_i32, rw.h_pin_i32 + nf * 64);
    }
  }
}

void Engine::rank_run_mtp_prefill(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  cudaStream_t st = rw.stream;

  rw.arena.reset();
  CUDA_CHECK(cudaMemcpyAsync(rw.d_in_ids, c.mtp_next_ids.data(), c.M * 4, cudaMemcpyHostToDevice, st));

  __half*  d_vis_emb = nullptr;
  int32_t* d_vis_idx = nullptr;
  const int n_vis = static_cast<int>(c.mtp_vis_indices.size());
  if (n_vis > 0) {
    d_vis_emb = rw.arena.alloc<__half>(static_cast<size_t>(n_vis) * ModelConfig::kHidden);
    d_vis_idx = rw.arena.alloc<int32_t>(static_cast<size_t>(n_vis));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_emb, c.mtp_vis_embeds.data(), static_cast<size_t>(n_vis) * ModelConfig::kHidden * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_idx, c.mtp_vis_indices.data(), static_cast<size_t>(n_vis) * 4, cudaMemcpyHostToDevice, st));
  }

  int B_out = c.run_mtp_kv_only ? 0 : c.num_finished_prompts;
  int32_t* d_tail = nullptr;
  int32_t* d_req_tail = rw.d_seq_req_ids;
  int32_t* d_len_tail = rw.d_mtp_ext_lens;
  if (B_out > 0) {
    CUDA_CHECK(cudaMemcpyAsync(rw.d_tail_idx, c.tail_indices.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    d_tail = rw.d_tail_idx;
    CUDA_CHECK(cudaMemcpyAsync(rw.d_tok_req_ids, c.ext_req_ids.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_ext_lens, c.ext_seq_lens.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    d_req_tail = rw.d_tok_req_ids;
  }

  forward_mtp_layer(rw, c.M, B_out, true, c.max_ctx,
                    rw.d_in_ids, rw.d_hidden_out, rw.d_cache_locs, rw.d_seq_lens, d_req_tail, d_len_tail,
                    d_tail, 0, 0, false, nullptr, {}, {}, {}, {},
                    rw.d_mtp_h_out, rw.d_mtp_toks_out, d_vis_emb, d_vis_idx, n_vis);

  if (B_out > 0) {
    if (rank == 0) {
      CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_mtp_toks_out, B_out * 4, cudaMemcpyDeviceToHost, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(rw.d_cache_locs, c.draft_scratch0.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_d0_len, c.draft_seq_len1.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    scatter_req_to_tok_dcp4(kv_[rank].req_to_tok, d_req_tail, rw.d_mtp_d0_len, rw.d_cache_locs, B_out, kv_[rank].local_max_seq, rank, st);
    forward_mtp_layer(rw, B_out, B_out, false, c.max_ctx + 2,
                      rw.d_mtp_toks_out, rw.d_mtp_h_out, rw.d_cache_locs, rw.d_mtp_d0_len, d_req_tail, rw.d_mtp_d0_len,
                      nullptr, 0, 0, false, nullptr, {}, {}, {}, {},
                      rw.d_mtp_h_in, rw.d_mtp_toks_in);
    if (rank == 0) {
      CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32 + B_out, rw.d_mtp_toks_in, B_out * 4, cudaMemcpyDeviceToHost, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(rw.d_cache_locs, c.draft_scratch1.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_d1_len, c.draft_seq_len2.data(), B_out * 4, cudaMemcpyHostToDevice, st));
    scatter_req_to_tok_dcp4(kv_[rank].req_to_tok, d_req_tail, rw.d_mtp_d1_len, rw.d_cache_locs, B_out, kv_[rank].local_max_seq, rank, st);
    forward_mtp_layer(rw, B_out, B_out, false, c.max_ctx + 2,
                      rw.d_mtp_toks_in, rw.d_mtp_h_in, rw.d_cache_locs, rw.d_mtp_d1_len, d_req_tail, rw.d_mtp_d1_len,
                      nullptr, 0, 0, false, nullptr, {}, {}, {}, {},
                      rw.d_mtp_h_out, rw.d_mtp_toks_out);
    if (rank == 0) {
      CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32 + 2 * B_out, rw.d_mtp_toks_out, B_out * 4, cudaMemcpyDeviceToHost, st));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (B_out > 0 && rank == 0) {
    cmd_->out_drafts.resize(B_out * 3);
    for (int i = 0; i < B_out; ++i) {
      cmd_->out_drafts[i * 3 + 0] = rw.h_pin_i32[i];
      cmd_->out_drafts[i * 3 + 1] = rw.h_pin_i32[B_out + i];
      cmd_->out_drafts[i * 3 + 2] = rw.h_pin_i32[2 * B_out + i];
    }
  }
}

void Engine::rank_run_decode(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int B_pad = c.B_pad;
  const int H = ModelConfig::kHidden;

  int32_t* pm = rw.h_pin_meta[rw.meta_parity];
  rw.meta_parity ^= 1;
  std::memcpy(pm + 0,   c.in_ids.data(),      static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 128, c.cache_locs.data(),  static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 256, c.seq_req_ids.data(), static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 384, c.tok_req_ids.data(), static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 512, c.seq_lens.data(),    static_cast<size_t>(B_pad) * 4);
  size_t dma_i32 = 512u + static_cast<size_t>(B_pad);
  if (c.need_sampling) {
    std::memcpy(pm + 640,  c.samp_temp.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 768,  c.samp_topp.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 896,  c.samp_topk.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 1024, c.samp_seed_lo.data(), static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 1152, c.samp_seed_hi.data(), static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 1280, c.samp_step.data(),    static_cast<size_t>(B_pad) * 4);
    dma_i32 = 1280u + static_cast<size_t>(B_pad);
  }
  CUDA_CHECK(cudaMemcpyAsync(rw.d_dec_meta, pm, dma_i32 * sizeof(int32_t), cudaMemcpyHostToDevice, st));

  GraphKey gkey{c.need_sampling ? 1 : 0, B_pad, c.ctx_cap};
  auto it = cfg_.enable_graphs ? rw.graphs.find(gkey) : rw.graphs.end();
  if (it != rw.graphs.end()) {
    CUDA_CHECK(cudaGraphLaunch(it->second, st));
  } else {
    rw.arena.reset();
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.dec_tok_req_ids(), rw.dec_seq_lens(), rw.dec_cache_locs(), B_pad, KV.local_max_seq, rank, st);
    forward_target_body(rw, B_pad, false, false, false, 0, 1, 0, 0, false, c.max_ctx,
                        rw.dec_in_ids(), rw.dec_cache_locs(), rw.dec_seq_req_ids(), rw.dec_tok_req_ids(), rw.dec_seq_lens(),
                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        {}, {}, {}, {}, rw.d_hidden_out);
    if (!c.need_sampling) {
      qpn4_lm_head_certify_argmax(
          rank, rw.arena, rw.d_hidden_out,
          W.lm_head_qpn4.q, W.lm_head_qpn4.s, W.lm_head,
          rw.d_out_tokens, B_pad, ModelConfig::kLocalVocab, H,
          rank * ModelConfig::kLocalVocab, st);
    } else {
      fp16_gemm_tn(rw.cublas, rw.d_hidden_out, W.lm_head, rw.d_logits_buf,
                   B_pad, ModelConfig::kLocalVocab, H, 0.0f, st);
      local_topk64_packed_f16(
          rw.d_logits_buf, rw.d_top64_loc, rw.dec_temp(),
          B_pad, 1, ModelConfig::kLocalVocab, rank * ModelConfig::kLocalVocab, st);
      nv2_all_gather_f16(
          rank, reinterpret_cast<__half*>(rw.d_top64_ag),
          reinterpret_cast<const __half*>(rw.d_top64_loc), B_pad * 264, st);
      tp_merge_topk64_sample_gpu(
          rw.d_top64_ag, rw.dec_temp(), rw.dec_topp(), rw.dec_topk(),
          rw.dec_seed_lo(), rw.dec_seed_hi(), rw.dec_step(),
          rw.d_out_tokens, B_pad, st);
    }
  }

  if (rank == 0) {
    CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_out_tokens, c.B * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cmd_->out_tokens.assign(rw.h_pin_i32, rw.h_pin_i32 + c.B);
  }
}

void Engine::rank_run_flush_gdp_replay(RankWorker& rw) {
  const auto& c = *cmd_;
  GpuKvPool& KV = kv_[rw.rank];
  cudaStream_t st = rw.stream;
  const int B = c.B;
  if (B <= 0) return;

  CUDA_CHECK(cudaMemcpyAsync(rw.d_seq_req_ids,  c.seq_req_ids.data(),  B * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_replay_slots, c.replay_slots.data(), B * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_replay_ns,    c.replay_ns.data(),    B * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(rw.d_replay_sides, c.replay_sides.data(), B * 4, cudaMemcpyHostToDevice, st));

  for (int l = 0; l < ModelConfig::kNumGdpLayers; ++l) {
    gdp_verify_fused_3in1_f16(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        KV.conv_states[l], KV.ssm_states[l], KV.conv_hist[l], KV.rbuf_kv[l],
        KV.gdp_o_scratch, KV.gdp_conv_done, KV.gdp_norm_done,
        rw.d_seq_req_ids, rw.d_replay_slots, rw.d_replay_ns, rw.d_replay_sides,
        nullptr, B, 0, kGdpScale, ModelConfig::kRmsEps, st);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void Engine::rank_run_mtp_round(RankWorker& rw) {
  const auto& c = *cmd_;
  const int rank = rw.rank;
  const GpuWeights& W = weights_[rank];
  GpuKvPool& KV = kv_[rank];
  cudaStream_t st = rw.stream;
  const int B = c.B;
  const int B_pad = c.B_pad;
  const int M_pad = B_pad * 4;
  const int H = ModelConfig::kHidden;

  int32_t* pm = rw.h_pin_meta[rw.meta_parity];
  rw.meta_parity ^= 1;
  std::memcpy(pm + 0,   c.in_ids.data(),         static_cast<size_t>(M_pad) * 4);
  std::memcpy(pm + 64,  c.cache_locs.data(),     static_cast<size_t>(M_pad) * 4);
  std::memcpy(pm + 128, c.tok_req_ids.data(),    static_cast<size_t>(M_pad) * 4);
  std::memcpy(pm + 192, c.seq_lens.data(),       static_cast<size_t>(M_pad) * 4);
  std::memcpy(pm + 256, c.seq_req_ids.data(),    static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 272, c.replay_slots.data(),   static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 288, c.replay_ns.data(),      static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 304, c.replay_sides.data(),   static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 320, c.ext_req_ids.data(),    static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 336, c.draft_scratch0.data(), static_cast<size_t>(B_pad) * 4);
  std::memcpy(pm + 352, c.draft_scratch1.data(), static_cast<size_t>(B_pad) * 4);
  size_t dma_i32 = 352u + static_cast<size_t>(B_pad);
  if (c.need_sampling) {
    std::memcpy(pm + 368, c.samp_temp.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 384, c.samp_topp.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 400, c.samp_topk.data(),    static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 416, c.samp_seed_lo.data(), static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 432, c.samp_seed_hi.data(), static_cast<size_t>(B_pad) * 4);
    std::memcpy(pm + 448, c.samp_step.data(),    static_cast<size_t>(B_pad) * 4);
    dma_i32 = 448u + static_cast<size_t>(B_pad);
  }
  CUDA_CHECK(cudaMemcpyAsync(rw.d_mtp_meta, pm, dma_i32 * sizeof(int32_t), cudaMemcpyHostToDevice, st));

  GraphKey gkey{c.need_sampling ? 21 : 20, B_pad, c.ctx_cap};
  auto it = cfg_.enable_graphs ? rw.graphs.find(gkey) : rw.graphs.end();
  if (it != rw.graphs.end()) {
    CUDA_CHECK(cudaGraphLaunch(it->second, st));
  } else {
    rw.arena.reset();
    std::vector<int> empty_v;
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_tok_req_ids(), rw.mtp_seq_lens(), rw.mtp_cache_locs(), M_pad, KV.local_max_seq, rank, st);
    forward_target_body(rw, M_pad, false, false, true, B_pad, 4, 0, 0, false, c.max_ctx,
                        rw.mtp_in_ids(), rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_tok_req_ids(), rw.mtp_seq_lens(),
                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        empty_v, empty_v, empty_v, empty_v, rw.d_hidden_out);
    if (!c.need_sampling) {
      qpn4_lm_head_certify_argmax(
          rank, rw.arena, rw.d_hidden_out,
          W.lm_head_qpn4.q, W.lm_head_qpn4.s, W.lm_head,
          rw.d_out_tokens, M_pad, ModelConfig::kLocalVocab, H,
          rank * ModelConfig::kLocalVocab, st);
      mtp_greedy_prep_sync(
          rw.mtp_in_ids(), rw.d_out_tokens, rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_seq_lens(),
          rw.d_accept_idx, rw.d_mtp_ext_ids, rw.d_mtp_ext_locs, rw.d_mtp_tail_idx,
          rw.d_mtp_ext_lens, rw.d_mtp_d0_len, rw.d_mtp_d1_len, rw.d_round_out, B_pad, st);
    } else {
      fp16_gemm_tn(rw.cublas, rw.d_hidden_out, W.lm_head, rw.d_logits_buf,
                   M_pad, ModelConfig::kLocalVocab, H, 0.0f, st);
      local_topk64_packed_f16(
          rw.d_logits_buf, rw.d_top64_loc, rw.mtp_temp(),
          M_pad, 4, ModelConfig::kLocalVocab, rank * ModelConfig::kLocalVocab, st);
      nv2_all_gather_f16(
          rank, reinterpret_cast<__half*>(rw.d_top64_ag),
          reinterpret_cast<const __half*>(rw.d_top64_loc), M_pad * 264, st);
      mtp_rejection_prep_sync(
          rw.d_top64_ag, rw.mtp_in_ids(), rw.mtp_cache_locs(), rw.mtp_seq_req_ids(), rw.mtp_seq_lens(),
          rw.mtp_temp(), rw.mtp_topp(), rw.mtp_topk(), rw.mtp_seed_lo(), rw.mtp_seed_hi(), rw.mtp_step(),
          rw.d_accept_idx, rw.d_mtp_ext_ids, rw.d_mtp_ext_locs, rw.d_mtp_tail_idx,
          rw.d_mtp_ext_lens, rw.d_mtp_d0_len, rw.d_mtp_d1_len, rw.d_round_out, B_pad, st);
    }
    forward_mtp_layer(rw, M_pad, B_pad, false, c.max_ctx,
                      rw.d_mtp_ext_ids, rw.d_hidden_out, rw.d_mtp_ext_locs, rw.mtp_seq_lens(),
                      rw.mtp_ext_req_ids(), rw.d_mtp_ext_lens, rw.d_mtp_tail_idx,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_in, rw.d_round_out + M_pad);
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_ext_req_ids(), rw.d_mtp_d0_len, rw.mtp_d0_loc(), B_pad, KV.local_max_seq, rank, st);
    forward_mtp_layer(rw, B_pad, B_pad, false, c.max_ctx,
                      rw.d_round_out + M_pad, rw.d_mtp_h_in, rw.mtp_d0_loc(), rw.d_mtp_d0_len,
                      rw.mtp_ext_req_ids(), rw.d_mtp_d0_len, nullptr,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_out, rw.d_round_out + M_pad + B_pad);
    scatter_req_to_tok_dcp4(KV.req_to_tok, rw.mtp_ext_req_ids(), rw.d_mtp_d1_len, rw.mtp_d1_loc(), B_pad, KV.local_max_seq, rank, st);
    forward_mtp_layer(rw, B_pad, B_pad, false, c.max_ctx,
                      rw.d_round_out + M_pad + B_pad, rw.d_mtp_h_out, rw.mtp_d1_loc(), rw.d_mtp_d1_len,
                      rw.mtp_ext_req_ids(), rw.d_mtp_d1_len, nullptr,
                      0, 0, false, nullptr, empty_v, empty_v, empty_v, empty_v,
                      rw.d_mtp_h_in, rw.d_round_out + M_pad + 2 * B_pad);
  }

  if (rank == 0) {
    CUDA_CHECK(cudaMemcpyAsync(rw.h_pin_i32, rw.d_round_out, static_cast<size_t>(B_pad) * 8 * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cmd_->out_tokens.assign(rw.h_pin_i32, rw.h_pin_i32 + B * 4);
    cmd_->out_drafts.resize(B * 3);
    cmd_->out_n_acc.resize(B);
    for (int i = 0; i < B; ++i) {
      cmd_->out_drafts[i * 3 + 0] = rw.h_pin_i32[M_pad + i];
      cmd_->out_drafts[i * 3 + 1] = rw.h_pin_i32[M_pad + B_pad + i];
      cmd_->out_drafts[i * 3 + 2] = rw.h_pin_i32[M_pad + 2 * B_pad + i];
      cmd_->out_n_acc[i]          = rw.h_pin_i32[B_pad * 7 + i];
    }
  }
}

int32_t Engine::sample_from_top64(int b, float temp, float top_p, int top_k, uint64_t& rng) {
  struct Cand { float v; int32_t id; };
  Cand cands[256];
  int n = 0;
  for (int r = 0; r < 4; ++r) {
    const float* vp = cmd_->top64_vals[r].data() + b * 64;
    const int32_t* ip = cmd_->top64_ids[r].data() + b * 64;
    for (int k = 0; k < 64; ++k) {
      if (ip[k] >= 0 && std::isfinite(vp[k])) {
        cands[n++] = {vp[k], ip[k]};
      }
    }
  }
  if (n == 0) return ModelConfig::kNonFiniteLogitToken;  // W2 Non-finite guard!
  std::sort(cands, cands + n, [](const Cand& a, const Cand& b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
  });
  if (temp <= 1e-5f) return cands[0].id;
  if (top_k > 0 && top_k < n) n = top_k;

  const float max_v = cands[0].v;
  const float inv_t = 1.0f / temp;
  float probs[256];
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    probs[i] = std::exp((cands[i].v - max_v) * inv_t);
    sum += probs[i];
  }
  if (!std::isfinite(sum) || sum <= 0.0f) return ModelConfig::kNonFiniteLogitToken;
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < n; ++i) probs[i] *= inv_sum;

  int keep = n;
  if (top_p > 0.0f && top_p < 1.0f) {
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
      cum += probs[i];
      if (cum >= top_p) { keep = i + 1; break; }
    }
  }
  float psum = 0.0f;
  for (int i = 0; i < keep; ++i) psum += probs[i];
  float u = rand_uniform01(rng) * psum;
  float acc = 0.0f;
  for (int i = 0; i < keep; ++i) {
    acc += probs[i];
    if (u <= acc) return cands[i].id;
  }
  return cands[keep - 1].id;
}

void Engine::scheduler_loop() {
  std::vector<std::unique_ptr<ActiveReq>> prefilling;
  std::vector<std::unique_ptr<ActiveReq>> decoding;
  std::deque<std::unique_ptr<ActiveReq>> swapped;

  const int local_usable = ((cfg_.max_kv_tokens + 3) & ~3) / 4 - 2 * cfg_.max_reqs;

  std::vector<int> free_replay_slots(16);
  for (int i = 0; i < 16; ++i) free_replay_slots[i] = 15 - i;
  auto alloc_replay_slot = [&]() -> int {
    if (free_replay_slots.empty()) return -1;
    int s = free_replay_slots.back();
    free_replay_slots.pop_back();
    return s;
  };
  auto free_replay_slot = [&](int& rs) {
    if (rs >= 0) {
      free_replay_slots.push_back(rs);
      rs = -1;
    }
  };

  auto flush_gdp_for = [&](const std::vector<ActiveReq*>& reqs) {
    std::vector<ActiveReq*> to_flush;
    for (ActiveReq* ar : reqs) {
      if (ar->pending_gdp_replay > 0) to_flush.push_back(ar);
      else if (ar->replay_slot >= 0) free_replay_slot(ar->replay_slot);
    }
    if (to_flush.empty()) return;
    auto& fc = *cmd_;
    fc.kind = CmdKind::FLUSH_GDP_REPLAY;
    fc.B = static_cast<int>(to_flush.size());
    fc.seq_req_ids.resize(fc.B);
    fc.replay_slots.resize(fc.B);
    fc.replay_ns.resize(fc.B);
    fc.replay_sides.resize(fc.B);
    for (int i = 0; i < fc.B; ++i) {
      fc.seq_req_ids[i]  = to_flush[i]->req_id;
      fc.replay_slots[i] = to_flush[i]->replay_slot;
      fc.replay_ns[i]    = to_flush[i]->pending_gdp_replay;
      fc.replay_sides[i] = to_flush[i]->replay_side;
    }
    dispatch_and_wait();
    for (ActiveReq* ar : to_flush) {
      ar->pending_gdp_replay = 0;
      free_replay_slot(ar->replay_slot);
    }
  };

  auto save_prefix_checkpoint = [&](ActiveReq* ar, int P, bool save_last_h, int last_h_row) {
    if (!prefix_cache_.enabled() || ar->save_prefix_disabled) return;
    P &= ~3;
    if (P < 64 || P > ar->seq_len || P > ar->prompt_len) return;
    // Never save a boundary that cuts through an image span
    for (const auto& ib : ar->img_bindings) {
      if (P > ib.at && P < ib.at + ib.n) return;
    }
    const Hash128 key = VolatilePrefixCache::compute_key(
        ar->req->cache_scope, ar->req->prompt_ids.data(), P, ar->img_bindings);
    if (prefix_cache_.contains(key)) return;

    auto entry = std::make_shared<PrefixCacheEntry>();
    entry->key = key;
    entry->prefix_len = P;
    entry->has_mtp_kv = ar->mtp_kv_valid && save_last_h;
    entry->total_bytes = 0;
    const int n_local = P >> 2;
    const size_t kv_b = KvBlobLayout::rank_kv_bytes(n_local);
    for (int r = 0; r < 4; ++r) {
      entry->rank_kv[r].resize(kv_b);
      entry->rank_gdp[r].resize(KvBlobLayout::kGdpBytesPerRank);
      entry->total_bytes += kv_b + KvBlobLayout::kGdpBytesPerRank;
    }
    if (entry->has_mtp_kv) {
      entry->last_target_h.resize(ModelConfig::kHidden);
      entry->total_bytes += entry->last_target_h.size() * sizeof(uint16_t);
    }

    auto& c = *cmd_;
    c.kind = CmdKind::KV_EXPORT;
    c.kv_req_id = ar->req_id;
    c.kv_seq_len = P;
    c.kv_include_mtp = entry->has_mtp_kv;
    c.kv_save_last_h = entry->has_mtp_kv;
    c.kv_last_h_row = last_h_row;
    c.kv_global_slots = ar->kv_slots.data();
    for (int r = 0; r < 4; ++r) {
      c.kv_host_bufs[r] = entry->rank_kv[r].data();
      c.gdp_host_bufs[r] = entry->rank_gdp[r].data();
    }
    c.last_h_host_buf = entry->has_mtp_kv ? entry->last_target_h.data() : nullptr;
    dispatch_and_wait();

    prefix_cache_.insert(std::move(entry));
  };

  auto release_req = [&](std::unique_ptr<ActiveReq>& ar) {
    if (!ar) return;
    free_replay_slot(ar->replay_slot);
    ar->pending_gdp_replay = 0;
    if (!ar->kv_slots.empty()) {
      kv_alloc_.free_tokens_for_pos(0, ar->kv_slots.data(), static_cast<int>(ar->kv_slots.size()));
      ar->kv_slots.clear();
    }
    if (ar->req_id >= 0) {
      kv_alloc_.free_req(ar->req_id);
      ar->req_id = -1;
    }
    if (ar->swap_blob) {
      kv_swap_pool_.free_blob(ar->swap_blob);
    }
    // ZDR: wipe any raw pixel buffers if still attached
    if (ar->req) {
      for (auto& im : ar->req->images) {
        if (!im.rgb_chw_f16.empty()) {
          secure_zero(im.rgb_chw_f16.data(), im.rgb_chw_f16.size() * sizeof(uint16_t));
          std::vector<uint16_t>().swap(im.rgb_chw_f16);
        }
      }
    }
    ar.reset();
  };

  // Swap out one HBM-resident victim request to Volatile Host RAM (4-rank lockstep!)
  auto swap_out_one_victim = [&](ActiveReq* protected_ar) -> bool {
    if (kv_swap_pool_.budget_bytes() == 0) return false;
    // Prefer swapping out a decoding request with largest KV (or longest time since swap); fallback to prefilling!
    int best_idx = -1;
    bool from_decoding = true;
    int best_score = -1;
    for (int i = 0; i < static_cast<int>(decoding.size()); ++i) {
      ActiveReq* ar = decoding[i].get();
      if (ar == protected_ar || ar->seq_len <= 0) continue;
      if (!kv_swap_pool_.can_fit(ar->seq_len)) continue;
      const int score = ar->seq_len + (ar->steps_since_swap >= kSwapQuantumSteps ? 1000000 : 0);
      if (score > best_score) { best_score = score; best_idx = i; from_decoding = true; }
    }
    if (best_idx < 0) {
      for (int i = static_cast<int>(prefilling.size()) - 1; i >= 0; --i) {
        ActiveReq* ar = prefilling[i].get();
        if (ar == protected_ar || ar->seq_len <= 0) continue;
        if (!kv_swap_pool_.can_fit(ar->seq_len)) continue;
        best_idx = i;
        from_decoding = false;
        break;
      }
    }
    if (best_idx < 0) return false;

    std::unique_ptr<ActiveReq> victim;
    if (from_decoding) {
      victim = std::move(decoding[best_idx]);
      decoding.erase(decoding.begin() + best_idx);
    } else {
      victim = std::move(prefilling[best_idx]);
      prefilling.erase(prefilling.begin() + best_idx);
    }

    flush_gdp_for({victim.get()});
    auto blob = kv_swap_pool_.alloc_blob(victim->seq_len, false);
    if (!blob) {
      // Budget raced: put back
      if (from_decoding) decoding.push_back(std::move(victim));
      else prefilling.push_back(std::move(victim));
      return false;
    }

    auto& c = *cmd_;
    c.kind = CmdKind::KV_EXPORT;
    c.kv_req_id = victim->req_id;
    c.kv_seq_len = victim->seq_len;
    c.kv_include_mtp = false;
    c.kv_save_last_h = false;
    c.kv_global_slots = victim->kv_slots.data();
    for (int r = 0; r < 4; ++r) {
      c.kv_host_bufs[r] = blob->rank_kv[r].data();
      c.gdp_host_bufs[r] = blob->rank_gdp[r].data();
    }
    c.last_h_host_buf = nullptr;
    dispatch_and_wait();

    // Release HBM2 KV slots & req_id immediately!
    kv_alloc_.free_tokens_for_pos(0, victim->kv_slots.data(), static_cast<int>(victim->kv_slots.size()));
    victim->kv_slots.clear();
    kv_alloc_.free_req(victim->req_id);
    victim->req_id = -1;
    victim->mtp_ready = false;
    victim->mtp_kv_valid = false;
    victim->steps_since_swap = 0;
    victim->swapped_was_prefilling = !from_decoding;
    victim->swap_blob = std::move(blob);
    swapped.push_back(std::move(victim));
    return true;
  };

  auto ensure_hbm_room = [&](int need_toks, bool need_req_slot, ActiveReq* protected_ar) -> bool {
    while ((kv_alloc_.free_token_count() < need_toks) || (need_req_slot && kv_alloc_.free_req_count() < 1)) {
      if (!swap_out_one_victim(protected_ar)) return false;
    }
    return true;
  };

  auto try_swap_in_front = [&]() -> bool {
    if (swapped.empty()) return false;
    // Prune cancelled entries at front of swapped queue
    while (!swapped.empty() && swapped.front()->req->cancelled.load(std::memory_order_relaxed)) {
      auto dead = std::move(swapped.front());
      swapped.pop_front();
      if (dead->req->on_tokens) dead->req->on_tokens({}, true, "cancelled");
      release_req(dead);
    }
    if (swapped.empty()) return false;

    ActiveReq* cand = swapped.front().get();
    const int need_toks = cand->seq_len + 64;
    // Check if either HBM2 already has room OR active decoding reqs have exceeded swap quantum
    bool force_rotate = false;
    for (const auto& ar : decoding) {
      if (ar->steps_since_swap >= kSwapQuantumSteps) { force_rotate = true; break; }
    }
    if (kv_alloc_.free_token_count() < need_toks || kv_alloc_.free_req_count() < 1) {
      if (!force_rotate && !decoding.empty()) return false;
      if (!ensure_hbm_room(need_toks, true, nullptr)) return false;
    }

    auto ar = std::move(swapped.front());
    swapped.pop_front();
    int rid = kv_alloc_.alloc_req();
    if (rid < 0) {
      swapped.push_front(std::move(ar));
      return false;
    }
    std::vector<int32_t> new_slots;
    if (!kv_alloc_.alloc_tokens_for_pos(0, ar->seq_len, new_slots)) {
      kv_alloc_.free_req(rid);
      swapped.push_front(std::move(ar));
      return false;
    }
    ar->req_id = rid;
    ar->mtp_scratch[0] = local_usable + rid * 2;
    ar->mtp_scratch[1] = ar->mtp_scratch[0] + 1;
    ar->kv_slots = std::move(new_slots);

    auto& c = *cmd_;
    c.kind = CmdKind::KV_IMPORT;
    c.kv_req_id = rid;
    c.kv_seq_len = ar->seq_len;
    c.kv_include_mtp = ar->swap_blob->has_mtp_kv;
    c.kv_global_slots = ar->kv_slots.data();
    for (int r = 0; r < 4; ++r) {
      c.kv_host_bufs[r] = ar->swap_blob->rank_kv[r].data();
      c.gdp_host_bufs[r] = ar->swap_blob->rank_gdp[r].data();
    }
    c.kv_run_mtp_bridge = false;
    dispatch_and_wait();

    kv_swap_pool_.free_blob(ar->swap_blob);  // ZDR wipe immediately after H2D!
    ar->steps_since_swap = 0;
    if (ar->swapped_was_prefilling) prefilling.push_back(std::move(ar));
    else decoding.push_back(std::move(ar));
    return true;
  };

  // Encode all multimodal images for a request (using per-API-key VolatileVisionCache LRU)
  auto encode_vision_for_req = [&](ActiveReq* ar) {
    if (ar->vision_encoded || ar->req->images.empty()) {
      ar->vision_encoded = true;
      return;
    }
    ar->vision_spans.clear();
    ar->vision_spans.reserve(ar->req->images.size());
    for (auto& im : ar->req->images) {
      const Hash128 vkey = VolatileVisionCache::make_key(ar->req->cache_scope, im.img_hash, im.grid_h, im.grid_w);
      auto cached = vision_cache_.get(vkey);
      if (!cached && weights_[0].vision.loaded && !im.rgb_chw_f16.empty() && im.grid_h > 0 && im.grid_w > 0) {
        auto& c = *cmd_;
        c.kind = CmdKind::VISION_ENCODE;
        c.vis_in_rgb_f16 = im.rgb_chw_f16.data();
        c.vis_H_p = im.grid_h * 2;
        c.vis_W_p = im.grid_w * 2;
        c.vis_out_embeds.clear();
        dispatch_and_wait();

        auto entry = std::make_shared<VisionEmbedEntry>();
        entry->key = vkey;
        entry->n_img_tokens = im.grid_h * im.grid_w;
        entry->embeds = std::move(c.vis_out_embeds);
        entry->total_bytes = entry->embeds.size() * sizeof(uint16_t);
        vision_cache_.put(entry);
        cached = entry;
      }
      // Strict ZDR: immediately zero & release raw pixel buffer once encoded!
      if (!im.rgb_chw_f16.empty()) {
        secure_zero(im.rgb_chw_f16.data(), im.rgb_chw_f16.size() * sizeof(uint16_t));
        std::vector<uint16_t>().swap(im.rgb_chw_f16);
      }
      if (cached) {
        ar->vision_spans.push_back({im.at, im.n, std::move(cached)});
      }
    }
    ar->vision_encoded = true;
  };

  // Compute optimal checkpoint boundaries for a prompt (System+Tools, geometric mid, Prompt-End!)
  // Skip checkpointing short text-only prompts (<512 tok): fresh batched prefill is faster than
  // 2-pass splitting + 4-GPU PCIe GDP/KV export, while preserving multimodal image-prefix caching (>=64).
  auto compute_ckpt_positions = [&](ActiveReq* ar) {
    ar->ckpt_positions.clear();
    ar->next_ckpt_idx = 0;
    const int min_cache_len = ar->img_bindings.empty() ? 512 : 64;
    if (!prefix_cache_.enabled() || ar->prompt_len < min_cache_len) return;
    std::vector<int> pts;
    // 1. System prompt + tools + model_settings boundary (first [INST] token 3)
    for (int i = 0; i < ar->prompt_len; ++i) {
      if (ar->req->prompt_ids[i] == ModelConfig::kTokInst) {
        int b = i & ~3;
        if (b >= 64) pts.push_back(b);
        break;
      }
    }
    // 2. Bounded geometric mid-prompt checkpoints ({16K, 64K, 256K}) instead of O(N^2) linear 16K stride:
    //    Eliminates 180 GiB of redundant PCIe D2H traffic on 1M prompts while keeping long RAG reuse!
    for (int b : {16384, 65536, 262144}) {
      if (b < (ar->prompt_len & ~3) - 4096) pts.push_back(b);
    }
    // 3. Prompt-end boundary (BEFORE trailing [THINK][/THINK] for non-thinking OR prompt-end for thinking -> 99%+ multi-turn hits!)
    int snap_end = ar->prompt_len;
    if (snap_end >= 2 &&
        ar->req->prompt_ids[snap_end - 2] == ModelConfig::kTokThink &&
        ar->req->prompt_ids[snap_end - 1] == ModelConfig::kTokThinkEnd) {
      snap_end -= 2;
    }
    int p_snap = snap_end & ~3;
    if (p_snap >= 64) pts.push_back(p_snap);

    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    // Filter out boundaries <= cached_tokens or inside an image span
    for (int p : pts) {
      if (p <= ar->cached_tokens) continue;
      bool in_img = false;
      for (const auto& ib : ar->img_bindings) {
        if (p > ib.at && p < ib.at + ib.n) { in_img = true; break; }
      }
      if (!in_img) ar->ckpt_positions.push_back(p);
    }
  };

  // Helper: collect vision embeds overlapping chunk [pos0 .. pos0+take) inside a prompt
  auto collect_chunk_vision = [&](const ActiveReq* ar, int pos0, int take, int chunk_row_off,
                                  int token_shift, std::vector<uint16_t>& out_emb,
                                  std::vector<int32_t>& out_idx) {
    if (ar->vision_spans.empty()) return;
    const int H = ModelConfig::kHidden;
    for (const auto& sp : ar->vision_spans) {
      const int sp_end = sp.at + sp.n;
      const int p_lo = pos0 + token_shift;
      const int p_hi = pos0 + take + token_shift;
      if (sp_end <= p_lo || sp.at >= p_hi) continue;
      // Count how many [IMG] tokens precede max(sp.at, p_lo) within this image span
      int img_ord = 0;
      const int scan_start = std::max(sp.at, p_lo);
      const int scan_end = std::min(sp_end, p_hi);
      for (int p = sp.at; p < scan_start; ++p) {
        if (ar->req->prompt_ids[p] == ModelConfig::kTokImg) ++img_ord;
      }
      for (int p = scan_start; p < scan_end; ++p) {
        if (ar->req->prompt_ids[p] == ModelConfig::kTokImg) {
          if (img_ord < sp.entry->n_img_tokens) {
            const int local_t = (p - token_shift) - pos0;
            if (local_t >= 0 && local_t < take) {
              out_idx.push_back(chunk_row_off + local_t);
              const uint16_t* src = sp.entry->embeds.data() + static_cast<size_t>(img_ord) * H;
              out_emb.insert(out_emb.end(), src, src + H);
            }
          }
          ++img_ord;
        }
      }
    }
  };

  auto check_cancel_and_prune = [&](std::vector<std::unique_ptr<ActiveReq>>& vec) {
    for (auto it = vec.begin(); it != vec.end();) {
      if ((*it)->req->cancelled.load(std::memory_order_relaxed)) {
        if ((*it)->req->on_tokens) (*it)->req->on_tokens({}, true, "cancelled");
        release_req(*it);
        it = vec.erase(it);
      } else {
        ++it;
      }
    }
  };

  // Run GPU-masked guided resampling ONLY for requests whose unconstrained token violated their grammar!
  auto enforce_guided_batch = [&](const std::vector<ActiveReq*>& reqs,
                                  const std::vector<int32_t>& hidden_rows,
                                  std::vector<int32_t>& toks) {
    std::vector<int> violators;
    for (int i = 0; i < static_cast<int>(reqs.size()); ++i) {
      ActiveReq* ar = reqs[i];
      if (!ar->guided.active()) continue;
      if (toks[i] < 0) continue;  // Preserve W2 -2 NaN sentinel!
      if (!ar->guided.is_token_allowed(toks[i])) {
        violators.push_back(i);
      }
    }
    if (violators.empty()) return;

    const int R = static_cast<int>(violators.size());
    const size_t total_words = ModelConfig::kVocabSize / 64;
    auto& c = *cmd_;
    c.kind = CmdKind::GUIDED_RESAMPLE;
    c.resample_R = R;
    c.resample_need_sampling = false;
    c.resample_hidden_rows.resize(R);
    c.resample_masks_flat.resize(static_cast<size_t>(R) * total_words);
    c.resample_temp.resize(R);
    c.resample_topp.resize(R);
    c.resample_topk.resize(R);
    c.resample_seed_lo.resize(R);
    c.resample_seed_hi.resize(R);
    c.resample_step.resize(R);

    for (int j = 0; j < R; ++j) {
      const int idx = violators[j];
      ActiveReq* ar = reqs[idx];
      c.resample_hidden_rows[j] = hidden_rows[idx];
      auto mask = ar->guided.get_allowed_mask();
      if (mask && mask->size() >= total_words) {
        std::memcpy(c.resample_masks_flat.data() + static_cast<size_t>(j) * total_words,
                    mask->data(), total_words * sizeof(uint64_t));
      } else {
        std::memset(c.resample_masks_flat.data() + static_cast<size_t>(j) * total_words,
                    0xFF, total_words * sizeof(uint64_t));
      }
      c.resample_temp[j] = ar->req->temperature;
      c.resample_topp[j] = ar->req->top_p;
      c.resample_topk[j] = ar->req->top_k;
      c.resample_seed_lo[j] = static_cast<uint32_t>(ar->rng & 0xFFFFFFFFull);
      c.resample_seed_hi[j] = static_cast<uint32_t>(ar->rng >> 32);
      c.resample_step[j] = ar->samp_step++;
      if (ar->req->temperature > 1e-5f) c.resample_need_sampling = true;
    }

    dispatch_and_wait();
    for (int j = 0; j < R; ++j) {
      toks[violators[j]] = c.resample_out_tokens[j];
    }
  };

  int decode_ticks_since_prefill = 0;

  while (!stop_.load(std::memory_order_relaxed)) {
    // 1. Admit new requests from waiting_ queue (with Volatile RAM KV Swap if HBM2 is full!)
    {
      std::unique_lock<std::mutex> lk(q_mu_);
      stat_active_.store(static_cast<int>(prefilling.size() + decoding.size()));
      stat_swapped_.store(static_cast<int>(swapped.size()));
      if (prefilling.empty() && decoding.empty() && swapped.empty() && waiting_.empty()) {
        q_cv_.wait(lk, [&]() { return stop_.load() || !waiting_.empty(); });
        if (stop_.load()) break;
      }
      while (!waiting_.empty() &&
             static_cast<int>(prefilling.size() + decoding.size() + swapped.size()) < cfg_.max_total_reqs) {
        auto r = waiting_.front();
        if (r->cancelled.load()) {
          waiting_.pop();
          if (r->on_tokens) r->on_tokens({}, true, "cancelled");
          continue;
        }
        // Reserve room (will swap out victims outside q_mu_ if needed!)
        if (kv_alloc_.free_req_count() < 1 && swapped.size() >= static_cast<size_t>(cfg_.max_total_reqs - cfg_.max_reqs)) {
          break;
        }
        waiting_.pop();
        lk.unlock();

        auto ar = std::make_unique<ActiveReq>();
        ar->req = std::move(r);
        ar->prompt_len = static_cast<int>(ar->req->prompt_ids.size());
        if (ar->prompt_len == 0) {
          ar->req->prompt_ids.push_back(ModelConfig::kTokBos);
          ar->prompt_len = 1;
        }
        ar->rng = ar->req->seed ? ar->req->seed : (ar->req->req_uid * 2654435761ull + 1337ull);
        ar->submit_ms = now_ms();

        // Build image prefix bindings for collision-free multimodal prefix hashing
        ar->img_bindings.reserve(ar->req->images.size());
        for (const auto& im : ar->req->images) {
          ar->img_bindings.push_back({im.at, im.n, im.img_hash});
        }

        // Compile GuidedDecoder if requested
        if (!ar->req->guided_spec.empty() && guided_vocab_.ready()) {
          CompiledGuidedGrammar cg;
          std::string gerr;
          if (guided_grammars_.get_or_compile(ar->req->guided_spec, guided_vocab_, cg, gerr)) {
            ar->guided = GuidedDecoder(&guided_vocab_, std::move(cg));
          } else {
            if (ar->req->on_tokens) ar->req->on_tokens({}, true, "engine_failure");
            lk.lock();
            continue;
          }
        }

        // Lookup Volatile RAM Prefix Cache BEFORE allocating KV (strict per-API-key cache_scope!)
        const int min_lookup_len = ar->img_bindings.empty() ? 516 : 68;
        if (prefix_cache_.enabled() && ar->prompt_len >= min_lookup_len) {
          auto hit = prefix_cache_.lookup_longest(
              ar->req->cache_scope, ar->req->prompt_ids.data(), ar->prompt_len - 1, ar->img_bindings);
          if (hit) {
            ar->pending_restore = std::move(hit);
            ar->cached_tokens = ar->pending_restore->prefix_len;
            ar->req->cached_tokens_hit.store(ar->cached_tokens, std::memory_order_relaxed);
          }
        }
        compute_ckpt_positions(ar.get());

        // Encode any uncached multimodal images BEFORE firing on_accepted (matches gateway vision slot contract!)
        encode_vision_for_req(ar.get());

        // Ensure HBM2 room for prefix + first prefill chunk (swapping out idle/long victims to RAM if needed!)
        const int need_min = ar->cached_tokens + std::min(ar->prompt_len - ar->cached_tokens, cfg_.prefill_chunk) + 64;
        if (!ensure_hbm_room(need_min, true, nullptr)) {
          // Put back at head? Just park as waiting if even RAM swap is full — otherwise allocate!
          lk.lock();
          waiting_.push(std::move(ar->req));
          break;
        }

        int rid = kv_alloc_.alloc_req();
        if (rid < 0) {
          lk.lock();
          waiting_.push(std::move(ar->req));
          break;
        }
        ar->req_id = rid;
        ar->mtp_scratch[0] = local_usable + rid * 2;
        ar->mtp_scratch[1] = ar->mtp_scratch[0] + 1;

        if (ar->req->on_accepted) {
          ar->req->on_accepted(ar->prompt_len);
        }

        // Restore matched prefix from Volatile Host RAM into HBM2 immediately (~8 ms for 64K!)
        if (ar->pending_restore) {
          const int P = ar->pending_restore->prefix_len;
          std::vector<int32_t> pslots;
          if (kv_alloc_.alloc_tokens_for_pos(0, P, pslots)) {
            ar->kv_slots = std::move(pslots);
            auto& c = *cmd_;
            c.kind = CmdKind::KV_IMPORT;
            c.kv_req_id = rid;
            c.kv_seq_len = P;
            c.kv_include_mtp = ar->pending_restore->has_mtp_kv;
            c.kv_global_slots = ar->kv_slots.data();
            for (int r = 0; r < 4; ++r) {
              c.kv_host_bufs[r] = const_cast<uint8_t*>(ar->pending_restore->rank_kv[r].data());
              c.gdp_host_bufs[r] = const_cast<uint8_t*>(ar->pending_restore->rank_gdp[r].data());
            }
            const bool can_bridge = ar->pending_restore->has_mtp_kv &&
                                    !ar->pending_restore->last_target_h.empty() &&
                                    P < ar->prompt_len &&
                                    ar->req->prompt_ids[P] != ModelConfig::kTokImg;
            c.kv_run_mtp_bridge = can_bridge;
            c.kv_bridge_next_tok = can_bridge ? ar->req->prompt_ids[P] : 0;
            c.kv_bridge_slot = can_bridge ? ar->kv_slots[P - 1] : -1;
            c.kv_bridge_h_f16 = can_bridge ? ar->pending_restore->last_target_h.data() : nullptr;
            dispatch_and_wait();

            ar->prefilled = P;
            ar->seq_len = P;
            ar->mtp_kv_valid = can_bridge;
          } else {
            ar->cached_tokens = 0;
            ar->req->cached_tokens_hit.store(0, std::memory_order_relaxed);
          }
          ar->pending_restore.reset();
        }

        prefilling.push_back(std::move(ar));
        lk.lock();
      }
      stat_waiting_.store(static_cast<int>(waiting_.size()));
    }

    // 2. Prune cancelled requests across all queues
    check_cancel_and_prune(prefilling);
    check_cancel_and_prune(decoding);
    while (!swapped.empty() && swapped.front()->req->cancelled.load(std::memory_order_relaxed)) {
      auto dead = std::move(swapped.front());
      swapped.pop_front();
      if (dead->req->on_tokens) dead->req->on_tokens({}, true, "cancelled");
      release_req(dead);
    }

    // 3. Swap back in any Host-RAM-offloaded requests whose turn has arrived!
    if (!swapped.empty()) {
      try_swap_in_front();
    }

    stat_active_.store(static_cast<int>(prefilling.size() + decoding.size()));
    stat_swapped_.store(static_cast<int>(swapped.size()));

    if (prefilling.empty() && decoding.empty()) {
      if (!swapped.empty()) continue;
      continue;
    }

    // 4. Prefill pass (with checkpoint splitting & multimodal scatter!)
    bool do_prefill = !prefilling.empty() && (decoding.empty() || decode_ticks_since_prefill >= 2);
    if (do_prefill) {
      decode_ticks_since_prefill = 0;

      cmd_->zero_req_ids.clear();
      std::vector<ActiveReq*> batch;
      std::vector<int> chunk_lens;
      std::vector<bool> hits_ckpt;
      int total_toks = 0;

      // Pre-ensure HBM2 room for front prefill request BEFORE iterating `prefilling`
      // (swap_out_one_victim may erase from `prefilling` if `decoding` is empty).
      if (!prefilling.empty()) {
        ActiveReq* front_ar = prefilling.front().get();
        int front_need = std::min(front_ar->prompt_len - front_ar->prefilled, cfg_.prefill_chunk);
        if (kv_alloc_.free_token_count() < front_need) {
          ensure_hbm_room(front_need + 64, false, front_ar);
        }
      }

      bool batch_has_prefix = false;
      for (auto& ar : prefilling) {
        if (total_toks >= cfg_.prefill_chunk || batch.size() >= 128) break;
        const bool ar_has_prefix = (ar->prefilled > 0);
        if (!batch.empty() && ar_has_prefix != batch_has_prefix) continue;

        int rem = ar->prompt_len - ar->prefilled;
        int take = std::min(rem, cfg_.prefill_chunk - total_toks);

        // Clamp chunk to hit next prefix checkpoint boundary cleanly!
        bool will_ckpt = false;
        while (ar->next_ckpt_idx < ar->ckpt_positions.size() &&
               ar->ckpt_positions[ar->next_ckpt_idx] <= ar->prefilled) {
          ++ar->next_ckpt_idx;
        }
        int next_b = -1;
        if (ar->next_ckpt_idx < ar->ckpt_positions.size()) {
          next_b = ar->ckpt_positions[ar->next_ckpt_idx];
          if (next_b <= ar->prefilled + take) {
            take = next_b - ar->prefilled;
            will_ckpt = true;
          }
        }

        // Avoid splitting a short prompt across chunk boundaries just to fill a tiny chunk tail:
        // if this request is not hitting a checkpoint, wouldn't finish in this chunk, and its
        // whole remainder (or next checkpoint) fits in one chunk, defer it cleanly to the next chunk.
        const int target_end = (next_b > 0) ? (next_b - ar->prefilled) : rem;
        if (!batch.empty() && !will_ckpt && take < rem && target_end <= cfg_.prefill_chunk) {
          break;
        }

        if (kv_alloc_.free_token_count() < total_toks + take) break;
        if (batch.empty()) batch_has_prefix = ar_has_prefix;
        if (ar->prefilled == 0) cmd_->zero_req_ids.push_back(ar->req_id);
        batch.push_back(ar.get());
        chunk_lens.push_back(take);
        hits_ckpt.push_back(will_ckpt);
        total_toks += take;
      }

      if (batch.empty()) {
        do_prefill = false;
      } else {
        if (!cmd_->zero_req_ids.empty()) {
          cmd_->kind = CmdKind::ZERO_SLOTS;
          dispatch_and_wait();
        }

        auto& c = *cmd_;
        c.kind = CmdKind::PREFILL;
        c.M = total_toks;
        c.num_seqs = static_cast<int>(batch.size());
        c.max_seqlen = 0;
        c.max_ctx = 0;
        c.has_any_prefix = false;
        c.need_sampling = false;
        c.in_ids.clear(); c.cache_locs.clear(); c.seq_req_ids.clear();
        c.seq_lens.clear(); c.cu_seqlens.clear(); c.has_init.clear();
        c.cu_exp.clear(); c.chunk_idx.clear(); c.chunk_off.clear();
        c.seq_starts.clear(); c.seq_lens_chunk.clear(); c.seq_total_lens.clear();
        c.seq_kv_pos0.clear(); c.tail_indices.clear();
        c.vis_chunk_embeds.clear(); c.vis_chunk_indices.clear();

        c.cu_seqlens.push_back(0);
        c.cu_exp.push_back(0);
        c.chunk_off.push_back(0);
        int nt_total = 0;
        int cur_off = 0;
        std::vector<ActiveReq*> finished_prompts;
        std::vector<int32_t> finished_hidden_rows;
        std::vector<int> ckpt_hidden_rows(batch.size(), -1);

        for (size_t i = 0; i < batch.size(); ++i) {
          ActiveReq* ar = batch[i];
          const int take = chunk_lens[i];
          const int pos0 = ar->prefilled;
          std::vector<int32_t> new_slots;
          kv_alloc_.alloc_tokens_for_pos(pos0, take, new_slots);
          ar->kv_slots.insert(ar->kv_slots.end(), new_slots.begin(), new_slots.end());

          // Collect any multimodal vision embeddings overlapping [pos0..pos0+take)
          collect_chunk_vision(ar, pos0, take, cur_off, 0, c.vis_chunk_embeds, c.vis_chunk_indices);

          c.seq_starts.push_back(cur_off);
          c.seq_lens_chunk.push_back(take);
          c.seq_total_lens.push_back(pos0 + take);
          c.seq_kv_pos0.push_back(pos0);
          c.seq_req_ids.push_back(ar->req_id);
          c.has_init.push_back(pos0 > 0 ? 1 : 0);
          if (pos0 > 0) c.has_any_prefix = true;
          c.max_seqlen = std::max(c.max_seqlen, take);
          c.max_ctx = std::max(c.max_ctx, pos0 + take);

          for (int t = 0; t < take; ++t) {
            c.in_ids.push_back(ar->req->prompt_ids[pos0 + t]);
            c.cache_locs.push_back(new_slots[t]);
            c.seq_lens.push_back(pos0 + t + 1);
          }

          const int exp_len = take * 3;
          const int nt = (exp_len + 63) / 64;
          for (int ci = 0; ci < nt; ++ci) {
            c.chunk_idx.push_back(static_cast<int64_t>(i));
            c.chunk_idx.push_back(static_cast<int64_t>(ci));
          }
          nt_total += nt;
          cur_off += take;
          c.cu_seqlens.push_back(cur_off);
          c.cu_exp.push_back(static_cast<int64_t>(cur_off) * 3);
          c.chunk_off.push_back(nt_total);

          ar->prefilled += take;
          ar->seq_len = ar->prefilled;
          if (hits_ckpt[i]) ckpt_hidden_rows[i] = cur_off - 1;
          if (ar->prefilled >= ar->prompt_len) {
            c.tail_indices.push_back(cur_off - 1);
            finished_prompts.push_back(ar);
            finished_hidden_rows.push_back(cur_off - 1);
            if (ar->req->temperature > 1e-5f) c.need_sampling = true;
          }
        }
        c.nt_total = nt_total;
        c.num_finished_prompts = static_cast<int>(finished_prompts.size());

        dispatch_and_wait();
        stat_prefill_toks_.fetch_add(total_toks);

        // Extract unconstrained first tokens
        std::vector<int32_t> first_toks(finished_prompts.size(), 0);
        for (size_t i = 0; i < finished_prompts.size(); ++i) {
          ActiveReq* ar = finished_prompts[i];
          first_toks[i] = c.need_sampling
                              ? sample_from_top64(static_cast<int>(i), ar->req->temperature,
                                                  ar->req->top_p, ar->req->top_k, ar->rng)
                              : c.out_tokens[i];
        }

        // Enforce Guided Decoding on any violating finished prompt (uses still-resident rw.d_hidden_out!)
        if (!finished_prompts.empty()) {
          enforce_guided_batch(finished_prompts, finished_hidden_rows, first_toks);
        }

        // Run MTP_PREFILL when eligible (adaptive cap: up to mtp_max_batch<=16 for ctx<=4K, <=8 for long ctx)
        const int eff_mtp_pf_max = (c.max_ctx <= 4096) ? cfg_.mtp_max_batch : std::min(cfg_.mtp_max_batch, 8);
        bool can_mtp_batch = cfg_.enable_mtp &&
                             static_cast<int>(decoding.size() + prefilling.size()) <= eff_mtp_pf_max;
        if (can_mtp_batch) {
          for (size_t i = 0; i < batch.size(); ++i) {
            if (batch[i]->cached_tokens > 0 && !batch[i]->mtp_kv_valid) {
              can_mtp_batch = false;
              break;
            }
          }
          for (int32_t t : first_toks) {
            if (t < 0) { can_mtp_batch = false; break; }
          }
        }

        if (can_mtp_batch) {
          c.kind = CmdKind::MTP_PREFILL;
          c.mtp_next_ids.resize(c.M);
          c.mtp_vis_embeds.clear();
          c.mtp_vis_indices.clear();
          int fin_i = 0;
          for (size_t i = 0; i < batch.size(); ++i) {
            ActiveReq* ar = batch[i];
            const int s_off = c.seq_starts[i];
            const int s_len = c.seq_lens_chunk[i];
            const int pos0 = c.seq_kv_pos0[i];
            const bool is_fin = (ar->prefilled >= ar->prompt_len);
            collect_chunk_vision(ar, pos0, s_len, s_off, 1, c.mtp_vis_embeds, c.mtp_vis_indices);
            for (int t = 0; t < s_len; ++t) {
              int p = pos0 + t;
              if (p + 1 < ar->prompt_len) c.mtp_next_ids[s_off + t] = ar->req->prompt_ids[p + 1];
              else c.mtp_next_ids[s_off + t] = first_toks[fin_i];
            }
            if (is_fin) ++fin_i;
            ar->mtp_kv_valid = true;
          }
          c.run_mtp_kv_only = finished_prompts.empty();
          c.ext_req_ids.clear(); c.ext_seq_lens.clear();
          c.draft_scratch0.clear(); c.draft_scratch1.clear();
          c.draft_seq_len1.clear(); c.draft_seq_len2.clear();
          for (ActiveReq* ar : finished_prompts) {
            c.ext_req_ids.push_back(ar->req_id);
            c.ext_seq_lens.push_back(ar->seq_len);
            c.draft_scratch0.push_back(ar->mtp_scratch[0]);
            c.draft_scratch1.push_back(ar->mtp_scratch[1]);
            c.draft_seq_len1.push_back(ar->seq_len + 1);
            c.draft_seq_len2.push_back(ar->seq_len + 2);
          }
          dispatch_and_wait();
          for (size_t i = 0; i < finished_prompts.size(); ++i) {
            ActiveReq* ar = finished_prompts[i];
            ar->drafts[0] = c.out_drafts[i * 3 + 0];
            ar->drafts[1] = c.out_drafts[i * 3 + 1];
            ar->drafts[2] = c.out_drafts[i * 3 + 2];
            ar->mtp_ready = !ar->guided.active();
          }
        }

        // Save Volatile RAM Prefix Checkpoints for any request that hit a boundary (zero extra compute!)
        for (size_t i = 0; i < batch.size(); ++i) {
          if (hits_ckpt[i] && ckpt_hidden_rows[i] >= 0) {
            ActiveReq* ar = batch[i];
            // Only skip saving if this finished prompt tripped W2 NaN guard!
            bool tripped_nan = false;
            for (size_t f = 0; f < finished_prompts.size(); ++f) {
              if (finished_prompts[f] == ar && first_toks[f] < 0) { tripped_nan = true; break; }
            }
            if (!tripped_nan) {
              save_prefix_checkpoint(ar, ar->prefilled, /*save_last_h=*/true, ckpt_hidden_rows[i]);
            }
            ++ar->next_ckpt_idx;
          }
        }

        // Process finished prompts (W2 NaN guard, guided advance, stop_ids, rep_breaker, emit first token!)
        for (size_t i = 0; i < finished_prompts.size(); ++i) {
          ActiveReq* ar = finished_prompts[i];
          const int32_t tok = first_toks[i];

          // W2 Non-Finite Logit Guard!
          if (tok < 0 || tok >= ModelConfig::kVocabSize) {
            stat_nan_trips_.fetch_add(1, std::memory_order_relaxed);
            fprintf(stderr, "[W2] Non-finite prefill logit uid=%llu seq=%d cached=%d retried=%d\n",
                    static_cast<unsigned long long>(ar->req->req_uid), ar->seq_len,
                    ar->cached_tokens, ar->retried_uncached ? 1 : 0);
            ar->save_prefix_disabled = true;
            if (ar->cached_tokens > 0 && !ar->retried_uncached) {
              // Single uncached retry (W2 contract!)
              ar->retried_uncached = true;
              ar->cached_tokens = 0;
              ar->req->cached_tokens_hit.store(0, std::memory_order_relaxed);
              kv_alloc_.free_tokens_for_pos(0, ar->kv_slots.data(), static_cast<int>(ar->kv_slots.size()));
              ar->kv_slots.clear();
              ar->prefilled = 0;
              ar->seq_len = 0;
              ar->generated = 0;
              ar->mtp_ready = false;
              ar->mtp_kv_valid = false;
              ar->ckpt_positions.clear();
              continue;
            }
            // Uncached prefill failure -> abort cleanly without billing or caching
            if (ar->req->on_tokens) ar->req->on_tokens({}, true, "engine_failure");
            for (auto it = prefilling.begin(); it != prefilling.end(); ++it) {
              if (it->get() == ar) { release_req(*it); prefilling.erase(it); break; }
            }
            continue;
          }

          if (ar->guided.active()) ar->guided.advance(tok);
          if (cfg_.enable_rep_breaker) ar->rep_breaker.feed(tok);

          ar->last_token = tok;
          const bool hit_stop_id = is_stop_id(*ar->req, tok);
          const bool is_eos = (!ar->req->ignore_eos && tok == ModelConfig::kTokEos);
          const bool dropped_term = hit_stop_id || is_eos;
          if (!dropped_term) ar->generated = 1;
          const bool hit_len = (!dropped_term && ar->generated >= ar->req->max_tokens);
          const bool done = dropped_term || hit_len;
          std::string reason = is_eos ? "eos" : (hit_stop_id ? "stop" : (hit_len ? "length" : ""));
          // Per protocol.py: neither EOS nor stop_ids token is delivered (matches exact billed output_tokens!)
          std::vector<int32_t> deliver;
          if (!dropped_term) {
            deliver.push_back(tok);
            stat_decode_toks_.fetch_add(1);
          }
          if (ar->req->on_tokens) ar->req->on_tokens(deliver, done, reason);

          for (auto it = prefilling.begin(); it != prefilling.end(); ++it) {
            if (it->get() == ar) {
              if (done) {
                release_req(*it);
                prefilling.erase(it);
              } else {
                decoding.push_back(std::move(*it));
                prefilling.erase(it);
              }
              break;
            }
          }
        }
      }
    }

    if (do_prefill || decoding.empty()) continue;

    // 5. Decode / MTP-3 Speculative Verify Pass (adaptive: B<=16 for ctx<=4K, B<=8 for long ctx)
    ++decode_ticks_since_prefill;
    const int B = static_cast<int>(decoding.size());
    int max_ctx_dec = 0;
    for (const auto& ar : decoding) max_ctx_dec = std::max(max_ctx_dec, ar->seq_len + 6);
    const int eff_mtp_max = (max_ctx_dec <= 4096) ? cfg_.mtp_max_batch : std::min(cfg_.mtp_max_batch, 8);
    bool use_mtp = cfg_.enable_mtp && (B <= eff_mtp_max);
    if (use_mtp) {
      for (const auto& ar : decoding) {
        if (!ar->mtp_ready ||
            ar->guided.active() ||
            !ar->req->stop_ids.empty() ||
            ar->req->max_tokens - ar->generated <= 1 ||
            kv_alloc_.free_token_count() < B * 4 + 16) {
          use_mtp = false;
          break;
        }
      }
    }

    if (use_mtp) {
      for (auto& ar : decoding) {
        if (ar->replay_slot < 0) {
          ar->replay_slot = alloc_replay_slot();
          if (ar->replay_slot < 0) { use_mtp = false; break; }
        }
      }
    }

    if (use_mtp) {
      const int B_pad = pick_verify_bucket(B);
      int max_ctx = 0;
      bool need_samp = false;
      for (const auto& ar : decoding) {
        max_ctx = std::max(max_ctx, ar->seq_len + 6);
        if (ar->req->temperature > 1e-5f) need_samp = true;
      }
      const int ctx_cap = pick_ctx_bucket(max_ctx);

      auto& c = *cmd_;
      c.kind = CmdKind::MTP_ROUND;
      c.B = B;
      c.B_pad = (B_pad > 0) ? B_pad : B;
      c.ctx_cap = ctx_cap;
      c.max_ctx = max_ctx;
      c.K = 4;
      c.need_sampling = need_samp;

      const int M_pad = c.B_pad * 4;
      c.in_ids.assign(M_pad, 0);
      c.cache_locs.assign(M_pad, -1);
      c.seq_req_ids.assign(c.B_pad, -1);
      c.tok_req_ids.assign(M_pad, 0);
      c.seq_lens.assign(M_pad, 1);
      c.replay_slots.assign(c.B_pad, 0);
      c.replay_ns.assign(c.B_pad, 0);
      c.replay_sides.assign(c.B_pad, 0);
      c.ext_req_ids.assign(c.B_pad, 0);
      c.draft_scratch0.assign(c.B_pad, -1);
      c.draft_scratch1.assign(c.B_pad, -1);
      if (need_samp) {
        c.samp_temp.assign(c.B_pad, 0.0f);
        c.samp_topp.assign(c.B_pad, 1.0f);
        c.samp_topk.assign(c.B_pad, 0);
        c.samp_seed_lo.assign(c.B_pad, 0u);
        c.samp_seed_hi.assign(c.B_pad, 0u);
        c.samp_step.assign(c.B_pad, 0u);
      }

      std::vector<std::vector<int32_t>> cand_slots(B);
      for (int b = 0; b < B; ++b) {
        ActiveReq* ar = decoding[b].get();
        kv_alloc_.alloc_tokens_for_pos(ar->seq_len, 4, cand_slots[b]);
        c.seq_req_ids[b] = ar->req_id;
        c.ext_req_ids[b] = ar->req_id;
        c.replay_slots[b] = ar->replay_slot;
        c.replay_ns[b] = ar->pending_gdp_replay;
        c.replay_sides[b] = ar->replay_side;
        c.draft_scratch0[b] = ar->mtp_scratch[0];
        c.draft_scratch1[b] = ar->mtp_scratch[1];
        if (need_samp) {
          c.samp_temp[b]    = ar->req->temperature;
          c.samp_topp[b]    = ar->req->top_p;
          c.samp_topk[b]    = ar->req->top_k;
          c.samp_seed_lo[b] = static_cast<uint32_t>(ar->rng & 0xFFFFFFFFull);
          c.samp_seed_hi[b] = static_cast<uint32_t>(ar->rng >> 32);
          c.samp_step[b]    = ar->samp_step++;
        }
        int32_t toks[4] = {ar->last_token, ar->drafts[0], ar->drafts[1], ar->drafts[2]};
        for (int k = 0; k < 4; ++k) {
          int idx = b * 4 + k;
          c.in_ids[idx] = toks[k];
          c.cache_locs[idx] = cand_slots[b][k];
          c.tok_req_ids[idx] = ar->req_id;
          c.seq_lens[idx] = ar->seq_len + k + 1;
        }
      }

      dispatch_and_wait();

      std::vector<std::vector<int32_t>> accepted_per_req(B);
      std::vector<bool> req_done(B, false);
      std::vector<std::string> req_reason(B);

      for (int b = 0; b < B; ++b) {
        ActiveReq* ar = decoding[b].get();
        ar->steps_since_swap += 1;
        int n_acc = std::clamp(c.out_n_acc[b], 1, 4);
        int32_t acc_toks[4] = {
            c.out_tokens[b * 4 + 0], c.out_tokens[b * 4 + 1],
            c.out_tokens[b * 4 + 2], c.out_tokens[b * 4 + 3]
        };
        int rem_budget = ar->req->max_tokens - ar->generated;
        if (n_acc > rem_budget) n_acc = rem_budget;

        int valid_acc = 0;
        for (int k = 0; k < n_acc; ++k) {
          const int32_t t = acc_toks[k];
          // W2 Non-Finite Logit Guard during MTP!
          if (t < 0 || t >= ModelConfig::kVocabSize) {
            stat_nan_trips_.fetch_add(1, std::memory_order_relaxed);
            fprintf(stderr, "[W2] Non-finite MTP decode logit uid=%llu seq=%d\n",
                    static_cast<unsigned long long>(ar->req->req_uid), ar->seq_len + k);
            ar->save_prefix_disabled = true;
            req_done[b] = true;
            req_reason[b] = "engine_failure";
            break;
          }
          if (!ar->req->ignore_eos && t == ModelConfig::kTokEos) {
            req_done[b] = true;
            req_reason[b] = "eos";
            break;
          }
          accepted_per_req[b].push_back(t);
          ++valid_acc;
          if (cfg_.enable_rep_breaker && ar->rep_breaker.feed(t)) {
            stat_rep_trips_.fetch_add(1, std::memory_order_relaxed);
            req_done[b] = true;
            req_reason[b] = "length";
            break;
          }
        }
        if (!req_done[b] && ar->generated + valid_acc >= ar->req->max_tokens) {
          req_done[b] = true;
          req_reason[b] = "length";
        }
        if (!req_done[b] && ar->seq_len + valid_acc + 4 >= ModelConfig::kMaxPos) {
          req_done[b] = true;
          req_reason[b] = "length";
        }

        ar->pending_gdp_replay = req_done[b] ? 0 : valid_acc;
        ar->replay_side ^= 1;

        for (int k = 0; k < valid_acc; ++k) ar->kv_slots.push_back(cand_slots[b][k]);
        if (valid_acc < 4) {
          kv_alloc_.free_tokens_for_pos(ar->seq_len + valid_acc, cand_slots[b].data() + valid_acc, 4 - valid_acc);
        }
        ar->seq_len += valid_acc;
        ar->generated += valid_acc;
        if (valid_acc > 0) ar->last_token = acc_toks[valid_acc - 1];
        if (!req_done[b]) {
          ar->drafts[0] = c.out_drafts[b * 3 + 0];
          ar->drafts[1] = c.out_drafts[b * 3 + 1];
          ar->drafts[2] = c.out_drafts[b * 3 + 2];
        }

        stat_mtp_steps_.fetch_add(1);
        stat_mtp_acc_.fetch_add(valid_acc);
        stat_decode_toks_.fetch_add(valid_acc);
      }

      for (int b = 0; b < B; ++b) {
        ActiveReq* ar = decoding[b].get();
        if (ar->req->on_tokens) ar->req->on_tokens(accepted_per_req[b], req_done[b], req_reason[b]);
      }
      for (int b = B - 1; b >= 0; --b) {
        if (req_done[b]) {
          release_req(decoding[b]);
          decoding.erase(decoding.begin() + b);
        }
      }
    } else {
      // Flush any deferred MTP GDP replay before base DECODE
      std::vector<ActiveReq*> dec_ptrs;
      dec_ptrs.reserve(B);
      for (auto& ar : decoding) dec_ptrs.push_back(ar.get());
      flush_gdp_for(dec_ptrs);

      // Ensure HBM2 KV room for all B decode steps (swap out victim to Volatile RAM instead of ever truncating!)
      if (kv_alloc_.free_token_count() < B + 8) {
        if (!ensure_hbm_room(B + 64, false, nullptr)) {
          // Even Host RAM offload exhausted (extreme safety backstop): end oldest cleanly
          auto& ar = decoding.front();
          if (ar->req->on_tokens) ar->req->on_tokens({}, true, "engine_failure");
          release_req(ar);
          decoding.erase(decoding.begin());
          continue;
        }
        continue;  // Re-evaluate batch size B after swapping out a victim!
      }

      const int B_pad = pick_decode_bucket(B);
      int max_ctx = 0;
      bool need_samp = false;
      for (const auto& ar : decoding) {
        max_ctx = std::max(max_ctx, ar->seq_len + 1);
        if (ar->req->temperature > 1e-5f) need_samp = true;
      }
      const int ctx_cap = pick_ctx_bucket(max_ctx);

      auto& c = *cmd_;
      c.kind = CmdKind::DECODE;
      c.B = B;
      c.B_pad = (B_pad > 0) ? B_pad : B;
      c.ctx_cap = ctx_cap;
      c.max_ctx = max_ctx;
      c.need_sampling = need_samp;

      c.in_ids.assign(c.B_pad, 0);
      c.cache_locs.assign(c.B_pad, -1);
      c.seq_req_ids.assign(c.B_pad, -1);
      c.tok_req_ids.assign(c.B_pad, 0);
      c.seq_lens.assign(c.B_pad, 1);
      if (need_samp) {
        c.samp_temp.assign(c.B_pad, 0.0f);
        c.samp_topp.assign(c.B_pad, 1.0f);
        c.samp_topk.assign(c.B_pad, 0);
        c.samp_seed_lo.assign(c.B_pad, 0u);
        c.samp_seed_hi.assign(c.B_pad, 0u);
        c.samp_step.assign(c.B_pad, 0u);
      }

      std::vector<int32_t> new_slot;
      new_slot.reserve(1);
      for (int b = 0; b < B; ++b) {
        ActiveReq* ar = decoding[b].get();
        new_slot.clear();
        kv_alloc_.alloc_tokens_for_pos(ar->seq_len, 1, new_slot);
        ar->kv_slots.push_back(new_slot[0]);
        ar->seq_len += 1;
        ar->mtp_ready = false;
        ar->mtp_kv_valid = false;
        ar->steps_since_swap += 1;
        c.in_ids[b] = ar->last_token;
        c.cache_locs[b] = new_slot[0];
        c.seq_req_ids[b] = ar->req_id;
        c.tok_req_ids[b] = ar->req_id;
        c.seq_lens[b] = ar->seq_len;
        if (need_samp) {
          c.samp_temp[b]    = ar->req->temperature;
          c.samp_topp[b]    = ar->req->top_p;
          c.samp_topk[b]    = ar->req->top_k;
          c.samp_seed_lo[b] = static_cast<uint32_t>(ar->rng & 0xFFFFFFFFull);
          c.samp_seed_hi[b] = static_cast<uint32_t>(ar->rng >> 32);
          c.samp_step[b]    = ar->samp_step++;
        }
      }

      dispatch_and_wait();

      std::vector<int32_t> dec_toks = c.out_tokens;
      std::vector<int32_t> dec_rows(B);
      std::iota(dec_rows.begin(), dec_rows.end(), 0);
      enforce_guided_batch(dec_ptrs, dec_rows, dec_toks);

      for (int b = B - 1; b >= 0; --b) {
        ActiveReq* ar = decoding[b].get();
        const int32_t tok = dec_toks[b];
        if (tok < 0 || tok >= ModelConfig::kVocabSize) {
          stat_nan_trips_.fetch_add(1, std::memory_order_relaxed);
          fprintf(stderr, "[W2] Non-finite decode logit uid=%llu seq=%d\n",
                  static_cast<unsigned long long>(ar->req->req_uid), ar->seq_len);
          ar->save_prefix_disabled = true;
          if (ar->req->on_tokens) ar->req->on_tokens({}, true, "engine_failure");
          release_req(decoding[b]);
          decoding.erase(decoding.begin() + b);
          continue;
        }

        if (ar->guided.active()) ar->guided.advance(tok);

        const bool hit_stop_id = is_stop_id(*ar->req, tok);
        const bool is_eos = (!ar->req->ignore_eos && tok == ModelConfig::kTokEos);
        const bool dropped_term = hit_stop_id || is_eos;
        const bool hit_rep = (cfg_.enable_rep_breaker && !dropped_term && ar->rep_breaker.feed(tok));
        if (hit_rep) stat_rep_trips_.fetch_add(1, std::memory_order_relaxed);

        ar->last_token = tok;
        if (!dropped_term) ar->generated += 1;
        const bool hit_len = (!dropped_term && (ar->generated >= ar->req->max_tokens || ar->seq_len + 2 >= ModelConfig::kMaxPos));
        const bool done = dropped_term || hit_rep || hit_len;
        std::string reason = is_eos ? "eos" : (hit_stop_id ? "stop" : ((hit_rep || hit_len) ? "length" : ""));

        std::vector<int32_t> deliver;
        if (!dropped_term) {
          deliver.push_back(tok);
          stat_decode_toks_.fetch_add(1);
        }
        if (ar->req->on_tokens) ar->req->on_tokens(deliver, done, reason);
        if (done) {
          release_req(decoding[b]);
          decoding.erase(decoding.begin() + b);
        }
      }
    }
  }

  for (auto& ar : prefilling) release_req(ar);
  for (auto& ar : decoding) release_req(ar);
  while (!swapped.empty()) {
    auto ar = std::move(swapped.front());
    swapped.pop_front();
    release_req(ar);
  }
}

}  // namespace nc
