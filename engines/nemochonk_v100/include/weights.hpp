#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"

namespace nc {

struct W8Linear {
  uint8_t* q = nullptr;   // [N, K] MMA-packed uint8 (+128)
  __half*  s = nullptr;   // [N] FP16 per-row scales
  int N = 0;
  int K = 0;
  bool packed = true;
};

struct Qpn4Linear {
  uint8_t* q = nullptr;   // [N/32, K/32, 32] uint4 (HMMA884 INT4 group-64!)
  __half*  s = nullptr;   // [K/64, N] FP16 per-64 scales
  int N = 0;
  int K = 0;
};

struct Mxfp4Experts {
  uint8_t* w1_q = nullptr; // [E, I/32, L/16, 32] uint2 (QPN HMMA884 layout!)
  uint8_t* w1_s = nullptr; // [E, I/32, L/32, 32] uint8 (rebased E8M0)
  float*   w1_g = nullptr; // [E] FP32 per-expert global scale
  uint8_t* w2_q = nullptr; // [E, L/32, I/16, 32] uint2 (QPN HMMA884 layout!)
  uint8_t* w2_s = nullptr; // [E, L/32, I/32, 32] uint8 (rebased E8M0)
  float*   w2_g = nullptr; // [E] FP32 per-expert global scale
};

struct WideConnWeights {
  float*  read_logit  = nullptr; // [3] FP32
  float*  write_logit = nullptr; // [3] FP32
  float*  ret_logit   = nullptr; // [3] FP32
  __half* norm_w      = nullptr; // [3072] FP16
};

struct GdpWeights {
  W8Linear wqkv_gate;            // [4608, 3072]
  __half*  w_decay_beta = nullptr; // [24, 3072] FP16
  __half*  conv1d_w     = nullptr; // [4224, 4] FP16
  float*   A_log        = nullptr; // [6] FP32
  float*   dt_bias      = nullptr; // [6] FP32
  __half*  o_norm_w     = nullptr; // [384] FP16
  W8Linear o_proj;               // [3072, 384]
};

struct DsaWeights {
  W8Linear qkv_proj;             // [1536, 3072]
  W8Linear o_proj;               // [3072, 1024]
  __half*  idx_q_norm_w = nullptr; // [3072] FP16
  __half*  idx_q_norm_b = nullptr; // [3072] FP16
  __half*  idx_wq_b     = nullptr; // [512, 3072] FP16
  __half*  idx_wk_w     = nullptr; // [132, 3072] FP16
  __half*  idx_k_norm_w = nullptr; // [128] FP16
  __half*  idx_k_norm_b = nullptr; // [128] FP16
};

struct DenseFfnWeights {
  W8Linear w1;                   // [3072, 3072]
  W8Linear w2;                   // [3072, 3072]
};

struct MoeWeights {
  __half*  gate          = nullptr; // [128, 3072] FP16 (TP4 row-sharded!)
  float*   router_biases = nullptr; // [128] FP32 (TP4 sharded!)
  W8Linear down_proj;               // [192, 3072] W8 packed (TP4 row-sharded!)
  __half*  routed_norm   = nullptr; // [768] FP16
  W8Linear up_proj;                 // [3072, 192]
  W8Linear shared_w1;               // [1024, 3072]
  W8Linear shared_w2;               // [3072, 1024]
  Mxfp4Experts experts;
  __half*  shortcut_norm       = nullptr; // [3072] FP16
  float*   shortcut_read_logit = nullptr; // [3] FP32 (null on MTP)
};

struct BlockWeights {
  BlockSpec spec{};
  WideConnWeights attn_conn{};
  WideConnWeights ffn_conn{};
};

struct MtpWeights {
  __half*  norm_e    = nullptr;  // [3072]
  __half*  norm_h    = nullptr;  // [3072]
  __half*  norm      = nullptr;  // [3072]
  __half*  attn_norm = nullptr;  // [3072]
  __half*  ffn_norm  = nullptr;  // [3072]
  W8Linear eagle_linear;         // [3072, 1536] (TP4 row-parallel on 6144!)
  DsaWeights dsa{};
  MoeWeights moe{};
};

struct VisionLayerWeights {
  __half* attn_norm = nullptr;  // [2048]
  __half* wqkv      = nullptr;  // [1536, 2048] stacked TP4 row-sharded wq[512], wk[512], wv[512]
  __half* wo        = nullptr;  // [2048, 512]  TP4 col-sharded
  __half* ffn_norm  = nullptr;  // [2048]
  __half* w13       = nullptr;  // [3072, 2048] stacked TP4 row-sharded w1[1536], w3[1536]
  __half* w2        = nullptr;  // [2048, 1536] TP4 col-sharded
};

struct VisionWeights {
  static constexpr int kHidden = 2048;
  static constexpr int kInter = 6144;
  static constexpr int kLocalInter = kInter / ModelConfig::kTP;  // 1536
  static constexpr int kLayers = 30;
  static constexpr int kHeads = 16;
  static constexpr int kLocalHeads = kHeads / ModelConfig::kTP;  // 4
  static constexpr int kHeadDim = 128;
  static constexpr int kLocalQ = kLocalHeads * kHeadDim;         // 512
  static constexpr int kLocalQKV = 3 * kLocalQ;                  // 1536
  static constexpr int kPatchSize = 14;
  static constexpr int kMergeSize = 2;
  static constexpr int kMaxImageSize = 1540;
  static constexpr float kRopeTheta = 10000.0f;
  static constexpr float kRmsEps = 1e-5f;

  bool loaded = false;
  __half* patch_conv = nullptr;         // [2048, 588] (3*14*14)
  __half* ln_pre = nullptr;             // [2048]
  std::array<VisionLayerWeights, kLayers> layers{};
  __half* pre_mm_norm = nullptr;        // [2048]
  __half* patch_merger_w = nullptr;     // [2048, 8192]
  __half* adapter_w_in = nullptr;       // [3072, 2048]
  __half* adapter_w_out = nullptr;      // [3072, 3072]
};

struct GpuWeights {
  int rank = 0;
  __half*    tok_embeddings   = nullptr; // [65536, 3072] FP16
  __half*    lm_head          = nullptr; // [65536, 3072] FP16 (exact Stage-2 certify + T>0 sampling)
  Qpn4Linear lm_head_qpn4{};             // [65536, 3072] QPN4 INT4 group-64 (102 MiB/GPU -> 3.8x less HBM!)
  float*   final_read_logit = nullptr; // [3] FP32
  __half*  final_norm_w     = nullptr; // [3072] FP16

  std::array<BlockWeights,    ModelConfig::kNumBlocks>      blocks{};
  std::array<GdpWeights,      ModelConfig::kNumGdpLayers>   gdp{};
  std::array<DsaWeights,      ModelConfig::kNumDsaLayers>   dsa{};
  std::array<DenseFfnWeights, ModelConfig::kNumDenseLayers> dense{};
  std::array<MoeWeights,      ModelConfig::kNumMoeLayers>   moe{};
  MtpWeights mtp{};
  VisionWeights vision{};

  std::vector<void*> allocs;
  size_t total_bytes = 0;

  void* gpu_alloc(size_t bytes);
  void destroy();
};

// Parallel mmap loader: loads all 4 safetensors shards onto GPUs 0..3 concurrently.
void load_weights_all_gpus(const std::string& model_dir, std::array<GpuWeights, 4>& weights);

}  // namespace nc
