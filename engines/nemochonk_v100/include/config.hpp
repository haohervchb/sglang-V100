#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace nc {

// Exact Mistral 5 / NemoChonk-Nano-95B-A7B-Preview architecture constants (TP=4 on 4x V100)
struct ModelConfig {
  static constexpr int kTP = 4;
  static constexpr int kHidden = 3072;
  static constexpr int kNumResiduals = 3;
  static constexpr int kWideHidden = kNumResiduals * kHidden;  // 9216
  static constexpr float kWideMaxForget = 0.1f;
  static constexpr float kRmsEps = 1e-5f;
  static constexpr int kVocabSize = 262144;
  static constexpr int kLocalVocab = kVocabSize / kTP;         // 65536
  static constexpr int kMaxPos = 1048576;                      // 1M context

  // 72 sublayers fused into 40 decoder blocks:
  // Pattern: M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
  static constexpr int kNumSublayers = 72;
  static constexpr int kNumBlocks = 40;
  static constexpr int kNumGdpLayers = 32;
  static constexpr int kNumDsaLayers = 8;
  static constexpr int kNumMoeLayers = 28;
  static constexpr int kNumDenseLayers = 4;

  // GDP (Gated Delta Product, 3-Householder)
  static constexpr int kGdpHeads = 24;
  static constexpr int kGdpLocalHeads = kGdpHeads / kTP;       // 6
  static constexpr int kGdpHeadK = 128;
  static constexpr int kGdpHeadV = 64;
  static constexpr int kGdpHH = 3;
  static constexpr int kGdpConvK = 4;
  static constexpr int kGdpLocalQ = kGdpLocalHeads * kGdpHeadK;              // 768
  static constexpr int kGdpLocalK = kGdpLocalHeads * kGdpHH * kGdpHeadK;     // 2304
  static constexpr int kGdpLocalV = kGdpLocalHeads * kGdpHH * kGdpHeadV;     // 1152
  static constexpr int kGdpLocalOut = kGdpLocalHeads * kGdpHeadV;            // 384
  static constexpr int kGdpLocalQKV = kGdpLocalQ + kGdpLocalK + kGdpLocalV;  // 4224
  static constexpr int kGdpLocalQKVGate = kGdpLocalQKV + kGdpLocalOut;       // 4608
  static constexpr int kGdpLocalDecayBeta = kGdpLocalHeads * (1 + kGdpHH);   // 24 (6 decay + 18 beta)

  // DSA (NoPE Sparse MQA + 4-head Lightning Indexer)
  static constexpr int kDsaHeads = 16;
  static constexpr int kDsaLocalHeads = kDsaHeads / kTP;       // 4
  static constexpr int kDsaKvHeads = 1;
  static constexpr int kDsaHeadDim = 256;
  static constexpr int kDsaLocalQ = kDsaLocalHeads * kDsaHeadDim;            // 1024
  static constexpr int kDsaLocalQKV = kDsaLocalQ + 2 * kDsaHeadDim;          // 1536
  static constexpr int kDsaTopK = 2048;
  static constexpr float kDsaScale = 0.0625f;                  // 1 / sqrt(256)
  static constexpr int kIdxHeads = 4;
  static constexpr int kIdxHeadDim = 128;
  static constexpr int kIdxQDim = kIdxHeads * kIdxHeadDim;     // 512
  static constexpr float kIdxNormEps = 1e-6f;
  static constexpr float kIdxWeightsScale = 0.04419417382415922f;  // 128^-0.5 * 4^-0.5

  // LatentMoE (MXFP4) + Dense ClampedReLU2 FFN
  static constexpr int kNumExperts = 512;
  static constexpr int kLocalExperts = kNumExperts / kTP;      // 128
  static constexpr int kTopK = 10;
  static constexpr int kLatent = 768;
  static constexpr int kLocalLatent = kLatent / kTP;           // 192
  static constexpr int kExpertInter = 4096;
  static constexpr int kLocalExpertInter = kExpertInter / kTP; // 1024
  static constexpr int kSharedInter = 4096;
  static constexpr int kLocalSharedInter = kSharedInter / kTP; // 1024
  static constexpr int kDenseInter = 12288;
  static constexpr int kLocalDenseInter = kDenseInter / kTP;   // 3072
  static constexpr float kRoutedScale = 3.16f;
  static constexpr float kClampScale = 16.0f;

  // Built-in MTP-3 Drafter (1 layer: DSA + Shortcut LatentMoE)
  static constexpr int kMtpDepth = 3;
  static constexpr int kMtpInputShard = (2 * kHidden) / kTP;   // 1536

  // Special token IDs (Tekken v15)
  static constexpr int32_t kTokBos = 1;
  static constexpr int32_t kTokEos = 2;
  static constexpr int32_t kTokInst = 3;
  static constexpr int32_t kTokInstEnd = 4;
  static constexpr int32_t kTokAvailTools = 5;
  static constexpr int32_t kTokAvailToolsEnd = 6;
  static constexpr int32_t kTokToolResults = 7;
  static constexpr int32_t kTokToolResultsEnd = 8;
  static constexpr int32_t kTokToolCalls = 9;
  static constexpr int32_t kTokImg = 10;
  static constexpr int32_t kTokPad = 11;
  static constexpr int32_t kTokImgBreak = 12;
  static constexpr int32_t kTokImgEnd = 13;
  static constexpr int32_t kTokSys = 17;
  static constexpr int32_t kTokSysEnd = 18;
  static constexpr int32_t kTokArgs = 32;
  static constexpr int32_t kTokCallId = 33;
  static constexpr int32_t kTokThink = 34;
  static constexpr int32_t kTokThinkEnd = 35;
  static constexpr int32_t kTokModelSettings = 36;
  static constexpr int32_t kTokModelSettingsEnd = 37;
  static constexpr int32_t kNonFiniteLogitToken = -2;
};

enum class MixerKind : uint8_t { GDP = 0, DSA = 1 };
enum class FfnKind   : uint8_t { NONE = 0, DENSE = 1, MOE = 2 };

struct BlockSpec {
  int block_idx;
  int attn_sublayer;   // sublayer index in safetensors for mixer
  int ffn_sublayer;    // sublayer index in safetensors for FFN (-1 if NONE)
  MixerKind mixer;
  FfnKind ffn;
  int gdp_idx;         // 0..31 if GDP else -1
  int dsa_idx;         // 0..7  if DSA else -1
  int moe_idx;         // 0..27 if MOE else -1
  int dense_idx;       // 0..3  if DENSE else -1
};

inline std::array<BlockSpec, ModelConfig::kNumBlocks> build_block_specs() {
  static constexpr const char* kPat =
      "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
  std::array<BlockSpec, ModelConfig::kNumBlocks> specs{};
  int b = -1, gdp_i = 0, dsa_i = 0, moe_i = 0, dns_i = 0;
  for (int sub = 0; sub < ModelConfig::kNumSublayers; ++sub) {
    char c = kPat[sub];
    if (c == 'M' || c == '*') {
      ++b;
      specs[b].block_idx = b;
      specs[b].attn_sublayer = sub;
      specs[b].ffn_sublayer = -1;
      specs[b].ffn = FfnKind::NONE;
      specs[b].moe_idx = -1;
      specs[b].dense_idx = -1;
      if (c == 'M') {
        specs[b].mixer = MixerKind::GDP;
        specs[b].gdp_idx = gdp_i++;
        specs[b].dsa_idx = -1;
      } else {
        specs[b].mixer = MixerKind::DSA;
        specs[b].gdp_idx = -1;
        specs[b].dsa_idx = dsa_i++;
      }
    } else if (c == 'E') {
      specs[b].ffn = FfnKind::MOE;
      specs[b].ffn_sublayer = sub;
      specs[b].moe_idx = moe_i++;
    } else if (c == '-') {
      specs[b].ffn = FfnKind::DENSE;
      specs[b].ffn_sublayer = sub;
      specs[b].dense_idx = dns_i++;
    }
  }
  return specs;
}

}  // namespace nc
