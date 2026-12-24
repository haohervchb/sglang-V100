#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

#include "common.hpp"

namespace nc {

// ============================================================================
// 1. Single-Process Full-Mesh NVLink NV2 P2P Collectives (ZERO NCCL, ZERO IPC!)
// ============================================================================
constexpr size_t kNv2PullSlotBytes = 80ull * 1024 * 1024;  // 80 MB (supports M<=13652, H=3072)
constexpr size_t kNv2PushRankBytes = 3ull * 1024 * 1024;   // 3 MB/rank (supports M<=512)
constexpr int kNv2PushEpochs = 4;                          // 4-slot ring (slot = gen & 3)

// Zero-spill DirectPush mailbox passed into producer GEMM epilogues (4 scalar ptrs = 32B)
struct Nv2DirectPush {
  uint8_t* tx1;            // peer (rank+1)&3 base + rank * kNv2PushRankBytes
  uint8_t* tx2;            // peer (rank+2)&3 base + rank * kNv2PushRankBytes
  uint8_t* tx3;            // peer (rank+3)&3 base + rank * kNv2PushRankBytes
  const uint32_t* push_gen;
};

void nv2_init_all();     // Call once from main thread; enables P2P across GPUs 0..3 & allocates arenas
void nv2_destroy_all();
Nv2DirectPush nv2_get_direct_push(int rank);

void nv2_push_ar_f16(int rank, __half* out, const __half* inp, int numel, cudaStream_t stream,
                     bool recv_only = false);
void nv2_all_reduce_2shot_f16(int rank, __half* out, const __half* inp, int numel, cudaStream_t stream);
void nv2_all_gather_f16(int rank, __half* out_full, const __half* inp_shard, int shard_numel, cudaStream_t stream);

void nv2_push_ar_wide_write_read_rmsnorm_f16(
    int rank,
    const __half* partial1,
    const __half* partial2,   // nullable
    __half* streams,          // [M, 9216]
    const float* write_logit,
    const float* retention_logit,
    const float* read_logit1,
    const __half* norm_w1,
    __half* out1,             // [M, 3072]
    const float* read_logit2, // nullable
    const __half* norm_w2,    // nullable
    __half* out2,             // nullable [M, 3072]
    int M, float eps1, float eps2, float max_forget,
    cudaStream_t stream,
    bool recv_only = false);

void nv2_push_ar_rmsnorm_slice_f16(
    int rank,
    const __half* partial,    // [M, 768]
    const __half* norm_w,     // [768]
    __half* out_slice,        // [M, 192]
    int M, int slice_start, int slice_len, float eps,
    cudaStream_t stream,
    bool recv_only = false);

// Fused MoE Deferred FP32 Route-Sum (10 slots) + 1-Stage NV2 AR + Latent RMSNorm(768) + Slice(192)!
// Split-H S=3 (32 thr/CTA, 0 syncs) for M<=16, Full-Row (96 thr/CTA) for M=17..128!
void nv2_push_ar_moe_route_sum_rmsnorm_slice_f16(
    int rank,
    const float* down_f32,      // [M * top_k, 768] FP32 deferred W2 partials
    const int32_t* topk_ids,    // [M, top_k]
    const float* topk_weights,  // [M, top_k]
    const __half* norm_w,       // [768]
    __half* out_slice,          // [M, 192]
    int M, int E, int top_k,
    int slice_start, int slice_len, float eps,
    cudaStream_t stream);

void nv2_2shot_wide_write_read_rmsnorm_f16(
    int rank,
    const __half* partial1,   // [M, 3072]
    const __half* partial2,   // nullable [M, 3072]
    __half* streams_shard,    // [M_shard, 9216]
    const float* write_logit,
    const float* retention_logit,
    const float* read_logit1,
    const __half* norm_w1,
    __half* out1_full,        // [M, 3072]
    const float* read_logit2, // nullable
    const __half* norm_w2,    // nullable
    __half* out2_shard,       // nullable [M_shard, 3072]
    int M, float eps1, float eps2, float max_forget,
    cudaStream_t stream);

void nv2_2shot_rmsnorm_slice_f16(
    int rank,
    const __half* partial,    // [M, 768]
    const __half* norm_w,     // [768]
    __half* out_slice,        // [M, 192]
    int M, int slice_start, int slice_len, float eps,
    cudaStream_t stream);

// Ultra-fast 4-way NV2 global argmax over vocab-sharded [M, 65536] FP16 logits!
void nv2_argmax_vocab_shard_f16(
    int rank,
    const __half* local_logits,  // [M, local_V]
    int32_t* out_token_ids,      // [M] global token IDs
    int M, int local_V,
    cudaStream_t stream);

// 1-Hop NV2 LL global argmax over pre-reduced per-rank (float val, int32 gid) pairs (~2 us!)
void nv2_argmax_pairs_f32_i32(
    int rank,
    const float* local_vals,     // [M]
    const int32_t* local_ids,    // [M] global token IDs
    int32_t* out_token_ids,      // [M] global token IDs
    int M,
    cudaStream_t stream);

// Fused 1-stage NV2 Push-AR (DirectPush-compatible) + optional residual add + RMSNorm(3072)
// - res_in != null: sum = AR(partial) + res_in; else sum = AR(partial)
// - sum_out != null: stores sum to sum_out (may alias res_in for in-place residual update!)
void nv2_push_ar_rmsnorm_f16(
    int rank,
    const __half* partial,       // [M, 3072]
    const __half* res_in,        // nullable [M, 3072]
    __half* sum_out,             // nullable [M, 3072] (may alias res_in)
    const __half* norm_w,        // [3072]
    __half* norm_out,            // [M, 3072]
    int M, float eps,
    cudaStream_t stream,
    bool recv_only = false);

// Fused 1-Hop NV2 LL (M<=128) / 1-Barrier Pull (M>128) Sharded MoE Down-Proj AllGather
// ([M, 192] -> [M, 768]) + Sharded Router Top-10 Merge ([M, 128] -> global Top-10)!
void nv2_sharded_down_ag_and_router_top10_f16(
    int rank,
    const __half* down_shard,      // [M, 192] FP16
    const __half* r_logits_shard,  // [M, 128] FP16
    const float* router_biases,    // [128] FP32
    __half* routed_in_full,        // [M, 768] FP16
    float* topk_weights,           // [M, 10] FP32
    int32_t* topk_ids,             // [M, 10] int32
    int M, float routed_scale, cudaStream_t stream);

// ============================================================================
// 2. SM70 W8A16 Dense Linear + cuBLAS (Zero PyTorch!)
// ============================================================================
struct W8A16Workspace {
  float* partials = nullptr;   // 1536 * 1024 floats (6 MB)
  int32_t* counters = nullptr; // 4096 ints
  float* y_f32 = nullptr;      // 32 * 8192 floats (1 MB)
  __half* dequant = nullptr;   // max N*K (e.g. 65536*3072 = 402 MB? No, 4608*3072 = 28 MB! lm_head is FP16!)
  void init(size_t max_dequant_elems);
  void destroy();
};

void w8a16_quantize_and_pack(
    const __half* w_fp16,     // [N, K] on GPU
    uint8_t* w_packed_u8,     // [N, K] on GPU (packed MMA layout if pack_mma=true)
    __half* scales,           // [N] on GPU
    int N, int K, bool pack_mma,
    cudaStream_t stream);

void w8a16_linear(
    cublasHandle_t cublas,
    W8A16Workspace& ws,
    const __half* x,          // [M, K]
    const uint8_t* w_u8,      // [N, K]
    const __half* scales,     // [N]
    __half* out,              // [M, N]
    int M, int N, int K,
    bool packed,
    float clamp_scale,        // >0 fuses ClampedReLU2 for M<=128 packed!
    cudaStream_t stream,
    float beta = 0.0f);       // optional FP16 accumulation (beta=1.0f) for prefill M>64

// DirectPush W8A16 linear: writes local out[M, N] AND pushes escaped uint4s straight into NV2 peer mailboxes!
// Returns true iff DirectPush was emitted (consumer should set recv_only=true).
bool w8a16_linear_directpush(
    cublasHandle_t cublas,
    W8A16Workspace& ws,
    const __half* x,
    const uint8_t* w_u8,
    const __half* scales,
    __half* out,
    const __half* add_in,     // nullable [M, N] residual to add before storing & pushing!
    const Nv2DirectPush& dp,
    int M, int N, int K,
    bool packed,
    cudaStream_t stream);

// K-concat Dual-A W8A16 GEMM + DirectPush:
//   out[M, N] = x0[M, K0] @ w0[N, K0]^T + x1[M, K1] @ w1[N, K1]^T  (+ DirectPush to NV2 peers!)
// Fuses MoE shared_w2 (K0=1024) + up_proj (K1=192) into 1 launch!
bool w8a16_kconcat_directpush(
    cublasHandle_t cublas,
    W8A16Workspace& ws,
    const __half* x0, const uint8_t* w0_u8, const __half* s0, int K0,
    const __half* x1, const uint8_t* w1_u8, const __half* s1, int K1,
    __half* out,
    const Nv2DirectPush& dp,
    int M, int N,
    cudaStream_t stream);

// Fused W8A16 primary GEMM + small FP16 aux GEMM sharing the same input X (saves 40 launches/step:
// GDP wqkv_gate+w_decay_beta [32x] and DSA qkv_proj+idx_wk_w [8x]!)
void w8a16_plus_fp16_aux(
    cublasHandle_t cublas,
    W8A16Workspace& ws,
    const __half* x,
    const uint8_t* w_u8, const __half* scales, __half* out_main, int N_main,
    const __half* w_aux_fp16, __half* out_aux, int N_aux,
    int M, int K, bool packed,
    cudaStream_t stream);

// On-the-fly LayerNorm(x, gamma, beta) + FP16 GEMM(x_ln, w^T) for DSA idx_wq_b (M<=16, K=3072, N=512)
void layernorm_fp16_gemm_tn(
    cublasHandle_t cublas,
    GpuArena& arena,
    const __half* x, const __half* gamma, const __half* beta,
    const __half* w_fp16, __half* out,
    int M, int N, int K, float eps,
    cudaStream_t stream);

// Plain FP16 GEMM using cached cuBLASLt (algo_id=21, banning INPLACE) / cuBLAS fallback:
// out[M, N] = x[M, K] @ w[N, K]^T (+ optional beta * out)
void fp16_gemm_tn(
    cublasHandle_t cublas,
    const __half* x, const __half* w, __half* out,
    int M, int N, int K,
    float beta,
    cudaStream_t stream);

// ============================================================================
// 2B. SM70 QPN4 INT4 Group-64 Persistent HMMA884 LM Head + FP16 Certification
// ============================================================================
void qpn4_init_smem_carveout();

void qpn4_quant_pack_fp16(
    const __half* src_fp16,      // [N, K]
    uint8_t* dst_codes,          // [N/32, K/32, 32] uint4
    __half* dst_scales_f16,      // [K/64, N]
    int N, int K,
    cudaStream_t stream);

// Exact FP16-certified greedy argmax across TP4 (Stage-1 QPN4 + Stage-2 FP16 Top-32/rank + 1-hop NV2 LL!)
void qpn4_lm_head_certify_argmax(
    int rank, GpuArena& arena,
    const __half* input_fp16,    // [M, K]
    const uint8_t* codes,        // [N/32, K/32, 32] uint4
    const __half* scales_f16,    // [K/64, N]
    const __half* fp16_weight,   // [N, K]
    int32_t* out_token_ids,      // [M] global token IDs
    int M, int N, int K, int vocab_offset,
    cudaStream_t stream);

// ============================================================================
// 3. SM70 MXFP4 QPN HMMA884 LatentMoE (BM=8 / BM=16 / BM=64, Zero Spills!)
// ============================================================================
void mxfp4_qpn_prepack(
    const uint8_t* raw_w, const uint8_t* raw_s,
    uint8_t* qcodes_out, uint8_t* qscales_out, float* gscales_out,
    int E, int N, int K,
    cudaStream_t stream);

void mxfp4_init_smem_carveout();

// Deferred-FP32 decode/verify path (M <= 128): outputs down_f32 [M * top_k, H] FP32
// straight into nv2_push_ar_moe_route_sum_rmsnorm_slice_f16!
void mxfp4_moe_forward_qpn_deferred(
    GpuArena& arena,
    const __half* x,             // [M, 768]
    const uint8_t* w1_q, const uint8_t* w1_s, const float* w1_g,
    const uint8_t* w2_q, const uint8_t* w2_s, const float* w2_g,
    const int32_t* topk_ids,     // [M, 10]
    float* out_down_f32,         // [M * 10, 768] FP32
    int M, int E, int H, int I, int top_k, float clamp_scale,
    cudaStream_t stream);

// Prefill path (M > 128): BM=64 BN=128 BK=64 adaptive-AMB HMMA884 QPN -> FP16 [M, 768]
void mxfp4_moe_forward_qpn(
    GpuArena& arena,
    const __half* x,             // [M, 768]
    const uint8_t* w1_q, const uint8_t* w1_s, const float* w1_g,
    const uint8_t* w2_q, const uint8_t* w2_s, const float* w2_g,
    const int32_t* topk_ids,     // [M, 10]
    const float* topk_weights,   // [M, 10]
    __half* out,                 // [M, 768]
    int M, int E, int H, int I, int top_k, float clamp_scale,
    cudaStream_t stream);

// ============================================================================
// 4. SM70 NemoChonk Primitives (WideRes, Norms, Conv1d, GDP 3hh, Indexer, QSA)
// ============================================================================
void vocab_parallel_embed_f16(
    const int32_t* input_ids, const __half* embed_w, __half* out,
    int M, int H, int vocab_start, int local_V,
    cudaStream_t stream);

void rmsnorm_f16(
    const __half* x, const __half* w, __half* out,
    int M, int H, float eps, cudaStream_t stream);

void rmsnorm_add_f16(
    const __half* x, __half* residual, const __half* w, __half* out,
    int M, int H, float eps, cudaStream_t stream);

void layernorm_f16(
    const __half* x, const __half* w, const __half* b, __half* out,
    int M, int H, float eps, cudaStream_t stream);

void add_f16(const __half* a, const __half* b, __half* out, int numel, cudaStream_t stream);
void clamped_relu2_f16(const __half* x, __half* out, int numel, float clamp_scale, cudaStream_t stream);
void small_n_linear_f16(const __half* x, const __half* w, __half* out, int M, int N, int K, cudaStream_t stream);

void wide_residual_write_read_rmsnorm_f16(
    __half* streams,           // [M, 9216]
    const __half* update,      // nullable [M, 3072]
    const float* write_logit,  // nullable [3]
    const float* ret_logit,    // nullable [3]
    const float* read_logit1,  // [3]
    const __half* norm_w1,     // [3072]
    __half* out1,              // [M, 3072]
    const float* read_logit2,  // nullable [3]
    const __half* norm_w2,     // nullable [3072]
    __half* out2,              // nullable [M, 3072]
    int M, int H, float eps1, float eps2, float max_forget,
    cudaStream_t stream);

void rmsnorm_gated_mamba2_f16(
    const __half* x, const __half* z, const __half* w, __half* out,
    int M, int H, int group_size, float eps, int z_stride,
    cudaStream_t stream);

// Causal Depthwise Conv1d (width=4) + SiLU for GDP local_qkv_dim=4224
// conv_state: [max_slots, 3, D] FP16 (last 3 raw inputs per slot!)
void causal_conv1d_silu_prefill_f16(
    const __half* qkv_in,      // [T, qkv_stride] (strided row from wqkv_gate!)
    const __half* conv_w,      // [D, 4]
    __half* conv_states,       // [max_slots, 3, D]
    const int32_t* slot_ids,   // [num_seqs]
    const int32_t* cu_seqlens, // [num_seqs + 1]
    const uint8_t* has_init,   // [num_seqs] (1 if continuing from prefix, 0 if fresh)
    __half* qkv_out,           // [T, D] contiguous
    int num_seqs, int T, int D, int qkv_stride,
    cudaStream_t stream);

void causal_conv1d_silu_decode_f16(
    const __half* qkv_in,      // [B, qkv_stride]
    const __half* conv_w,      // [D, 4]
    __half* conv_states,       // [max_slots, 3, D]
    const int32_t* slot_ids,   // [B]
    __half* qkv_out,           // [B, D]
    int B, int D, int qkv_stride,
    cudaStream_t stream);

void causal_conv1d_silu_verify_f16(
    const __half* qkv_in,      // [B * K, qkv_stride]
    const __half* conv_w,      // [D, 4]
    __half* conv_states,       // [max_slots, 3, D] (read-only during verify; saved in inter_conv)
    __half* inter_conv,        // [B, K, 3, D] snapshots after each verify step 0..K-1!
    const int32_t* slot_ids,   // [B]
    __half* qkv_out,           // [B * K, D]
    int B, int K, int D, int qkv_stride,
    cudaStream_t stream);

// Commit accepted MTP verify state (conv + ssm) for batch B using accepted_pos[b] in 0..K-1
void gdp_commit_verify_state_f16(
    __half* conv_states, const __half* inter_conv,
    __half* ssm_states,  const __half* inter_ssm,
    const int32_t* slot_ids, const int32_t* accept_idx,
    int B, int K, int D_conv, int ssm_elems_per_slot,
    cudaStream_t stream);

// GDP 3-Householder Decode, Verify, and Full Chunked Prefill
void gdp_decode_3hh_f16(
    const __half* mixed_qkv,   // [B, 4224]
    const __half* decay,       // [B, 24] (first 6 cols)
    const __half* beta,        // [B, 24] (last 18 cols)
    const float* A_log,        // [6]
    const float* dt_bias,      // [6]
    __half* ssm_states,        // [max_slots, 6, 64, 128]
    const int32_t* slot_ids,   // [B]
    __half* out,               // [B, 384]
    int B, int HV, int db_stride, float scale,
    cudaStream_t stream);

void gdp_verify_3hh_f16(
    const __half* mixed_qkv,   // [B * K, 4224]
    const __half* decay_beta,  // [B * K, 24]
    const float* A_log,        // [6]
    const float* dt_bias,      // [6]
    __half* ssm_states,        // [max_slots, 6, 64, 128]
    __half* inter_ssm,         // [B, K, 6, 64, 128]
    const int32_t* slot_ids,   // [B]
    __half* out,               // [B * K, 384]
    int B, int K, int HV, int db_stride, float scale,
    cudaStream_t stream);

// Fused 3-in-1 GDP Decode (Conv1D+SiLU + 3-HH Recurrence + Gated RMSNorm -> 1 launch/layer!)
// Zero atomics & zero scratch for B>=9 (GRID_X=1, 512 thr); adaptive GRID_X=8/4/2 for B=1..8!
void gdp_decode_fused_3in1_f16(
    const __half* qkv_gate,     // [B, 4608] (Q[768], K[2304], V[1152], Z[384])
    const __half* decay_beta,   // [B, 24]   (decay[6], beta[18])
    const __half* conv_w,       // [4224, 4]
    const float* A_log,         // [6]
    const float* dt_bias,       // [6]
    const __half* o_norm_w,     // [384]
    __half* conv_states,        // [max_reqs, 3, 4224]
    __half* ssm_states,         // [max_reqs, 6, 64, 128]
    float* o_scratch,           // [max_verify_batch*4, 6, 64] (used only when B<=8)
    uint32_t* conv_done,        // [max_reqs * 6] self-resetting
    uint32_t* norm_done,        // [max_reqs * 6] self-resetting
    const int32_t* slot_ids,    // [B]
    __half* normed_o,           // [B, 384]
    int B, float scale, float rms_eps,
    cudaStream_t stream);

// Fused 3-in-1 GDP Verify + Deferred Ping-Pong Replay (or Flush-only when Tc == 0)!
// Eliminates ALL 32 gdp_commit_verify_state_f16 launches & 241.5 MiB inter_ssm/inter_conv writes!
void gdp_verify_fused_3in1_f16(
    const __half* qkv_gate,     // [B * 4, 4608] (nullable when Tc == 0)
    const __half* decay_beta,   // [B * 4, 24]   (nullable when Tc == 0)
    const __half* conv_w,       // [4224, 4]     (nullable when Tc == 0)
    const float* A_log,         // [6]           (nullable when Tc == 0)
    const float* dt_bias,       // [6]           (nullable when Tc == 0)
    const __half* o_norm_w,     // [384]         (nullable when Tc == 0)
    __half* conv_states,        // [max_reqs, 3, 4224]
    __half* ssm_states,         // [max_reqs, 6, 64, 128]
    __half* conv_hist,          // [2, 16, 4, 4224]
    float* rbuf_kv,             // [2, 16, 4, 6, 580]
    float* o_scratch,           // [16 * 4, 6, 64]
    uint32_t* conv_done,        // [max_reqs * 6]
    uint32_t* norm_done,        // [max_reqs * 6]
    const int32_t* slot_ids,    // [B]
    const int32_t* replay_slots,// [B] (0..15)
    const int32_t* replay_ns,   // [B] (0..4)
    const int32_t* replay_sides,// [B] (0 or 1: side to WRITE; side^1 is side to READ)
    __half* normed_o,           // [B * 4, 384] (nullable when Tc == 0)
    int B, int Tc, float scale, float rms_eps,
    cudaStream_t stream);

void gdp_prefill_3hh_f16(
    GpuArena& arena,
    const __half* mixed_qkv,   // [T, 4224]
    const __half* decay_beta,  // [T, 24]
    const float* A_log,        // [6]
    const float* dt_bias,      // [6]
    __half* ssm_states,        // [max_slots, 6, 64, 128]
    const int32_t* slot_ids,   // [num_seqs]
    const int32_t* cu_seqlens, // [num_seqs + 1] (unexpanded token offsets)
    const int64_t* cu_exp,     // [num_seqs + 1] (3x expanded offsets)
    const int64_t* chunk_idx,  // [nt_total, 2]
    const int64_t* chunk_off,  // [num_seqs + 1]
    int num_seqs, int T, int nt_total, int HV, int db_stride, float scale,
    __half* out,               // [T, 384]
    cudaStream_t stream);

// Lightning Indexer + KV Write + Dense/Sparse QSA Attention (100% HBM2 1M!)
void kv_write_e5m2_f16(
    const __half* qkv,         // [M, 1536] (K at offset 1024, V at offset 1280)
    const int32_t* cache_locs, // [M]
    uint8_t* k_cache, uint8_t* v_cache,
    int M, int qkv_stride, int k_off, int v_off,
    cudaStream_t stream);

void kv_write_fp16(
    const __half* qkv,
    const int32_t* cache_locs,
    __half* k_cache, __half* v_cache,
    int M, int qkv_stride, int k_off, int v_off,
    cudaStream_t stream);

void indexer_k_norm_write_f16(
    const __half* k_raw,       // [M, 132] (strided! first 128 cols are K)
    const __half* gamma, const __half* beta,
    const int32_t* cache_locs, // [M]
    __half* k_cache,           // [max_tokens, 128]
    int M, int k_stride, float eps,
    cudaStream_t stream);

void gather_index_k_f16(
    const __half* k_cache,     // [max_tokens, 128]
    const int32_t* req_to_tok, // [max_reqs, max_seq] or [slen] direct table
    int req_id, int req_stride, int slen,
    __half* k_seq_out,         // [slen, 128]
    cudaStream_t stream);

void indexer_short_topk(
    const int32_t* row_ends, int32_t* out_idx,
    int rows, int topk, cudaStream_t stream);

void indexer_topk2048_bmax16(
    GpuArena& arena,
    const __half* q,           // [C, 4, 128]
    const __half* k_seq,       // [S, 128]
    const float* w_scaled,     // [C, 4]
    const int32_t* row_ends,   // [C]
    int32_t* out_idx,          // [C, 2048]
    int C, int S,
    cudaStream_t stream);

void indexer_decode_topk2048(
    GpuArena& arena,
    const __half* q,           // [B, 4, 128]
    const __half* w_raw,       // [B, 132] (strided, w at offset 128!)
    const __half* k_cache,     // [max_tokens, 128]
    const int32_t* req_to_tok, // [max_reqs, max_seq]
    const int32_t* req_ids,    // [B]
    const int32_t* row_ends,   // [B] (causal limit = pos + 1)
    int32_t* out_idx,          // [B, 2048]
    int B, int w_stride, int req_stride, int max_seq_cap, float weights_scale,
    cudaStream_t stream);

// Native SM70 HMMA Causal FlashAttention-2 D=256 (4Q/1KV, FP16) for no-prefix dense prefill <=12K!
void flash_dense_d256_prefill_f16(
    const __half* qkv,         // [T, 1536] (Q=[0..1024), K=[1024..1280), V=[1280..1536))
    const int32_t* cu_seqlens, // [num_seqs + 1]
    __half* out,               // [T, 1024]
    int num_seqs, int max_seqlen, int qkv_stride, float scale,
    cudaStream_t stream);

// Pipelined Grouped-4 QSA Sparse Prefill (H=4, D=256, E5M2 or FP16, direct HBM2 1M!)
void qsa_prefill_grouped4(
    GpuArena& arena,
    const __half* q,           // [M, 4, 256] (can pass strided? contiguous [M, 1024])
    const void* k_cache, const void* v_cache, bool is_e5m2,
    const int32_t* req_to_tok, int req_stride,
    const int32_t* req_ids,
    const int32_t* indices,    // [M, 2048]
    const int32_t* seq_lens,   // [1]
    __half* out,               // [M, 4, 256]
    int M, int topk, float scale,
    cudaStream_t stream);

// Split-KV QSA Decode / Verify directly from 1M HBM2 (E5M2 or FP16, ZERO PCIe!)
void qsa_decode_hbm(
    GpuArena& arena,
    const __half* q,           // [B, 4, 256] (strided from qkv_stride!)
    const void* k_cache, const void* v_cache, bool is_e5m2,
    const int32_t* req_to_tok, int req_stride,
    const int32_t* req_ids,    // [B]
    const int32_t* indices,    // [B, 2048]
    const int32_t* seq_lens,   // [B]
    __half* out,               // [B, 4, 256]
    int B, int q_stride, int topk, float scale,
    cudaStream_t stream);

// Pack [M, 10] int32 + [M, 10] float32 <-> [M, 40] fp16 for NV2 SP4 all_gather
void pack_topk_f16(const int32_t* ids, const float* w, __half* packed, int M, cudaStream_t stream);
void unpack_topk_f16(const __half* packed, int32_t* ids, float* w, int M, cudaStream_t stream);

// Extract Q [M, 1024] contiguous from [M, 1536] strided qkv
void slice_strided_f16(const __half* src, __half* dst, int M, int src_stride, int col_off, int cols, cudaStream_t stream);
// Gather rows by int32 index: dst[i, :] = src[idx[i], :]
void gather_rows_f16(const __half* src, const int32_t* idx, __half* dst, int num_idx, int H, cudaStream_t stream);
// Scale w[C, 4] from strided [C, 132] fp16 -> float32[C, 4] * scale
void extract_scale_idx_w(const __half* kw, float* w_out, int C, int stride, float scale, cudaStream_t stream);
// Repeat [M, H] -> [M, 3*H] (for residual_streams init)
void init_wide_streams_f16(const __half* hidden, __half* streams, int M, int H, int lo_row, int m_shard, cudaStream_t stream);
// Concat shard of [norm_e, norm_h] for MTP eagle_linear (TP4 row-parallel input)
void slice_mtp_eagle_in_f16(const __half* norm_e, const __half* norm_h, __half* out_shard, int M, int H, int rank, cudaStream_t stream);
// Fused RMSNorm(H=3072) + half-width slice [col_off .. col_off + H/2) for Half-Rank TP4 mtp.eh_proj!
void rmsnorm_half_slice_f16(const __half* x, const __half* w, __half* out_half, int M, int H, int col_off, float eps, cudaStream_t stream);
// 1-CTA GPU greedy draft-vs-verify match -> populates all MTP Extend/Draft metadata directly on GPU (0 host sync!)
void mtp_greedy_prep_sync(
    const int32_t* d_in_ids,       // [B_pad * 4]
    const int32_t* d_out_tokens,   // [B_pad * 4]
    const int32_t* d_cache_locs,   // [B_pad * 4]
    const int32_t* d_seq_req_ids,  // [B_pad]
    const int32_t* d_seq_lens,     // [B_pad * 4]
    int32_t* d_accept_idx,         // [B_pad]
    int32_t* d_mtp_ext_ids,        // [B_pad * 4]
    int32_t* d_mtp_ext_locs,       // [B_pad * 4]
    int32_t* d_mtp_tail_idx,       // [B_pad]
    int32_t* d_mtp_ext_lens,       // [B_pad]
    int32_t* d_mtp_d0_len,         // [B_pad]
    int32_t* d_mtp_d1_len,         // [B_pad]
    int32_t* d_round_out,          // [B_pad * 8]: [0..4B)=out_toks, [4B..7B)=drafts, [7B..8B)=n_acc
    int B_pad,
    cudaStream_t stream);

// Bit-exact 512-thread 1-2 pass Radix FP16 Local Top-64 + exact FP32 local LSE packed as 132 u32/row
// (528 B = 264 halfs = 33 uint4 -> directly compatible with nv2_all_gather_f16!).
void local_topk64_packed_f16(
    const __half* local_logits,    // [M, local_V]
    uint32_t* out_packed,          // [M, 132]: [0..64)=f32 vals, [64..128)=i32 global ids, [128]=f32 lse
    const float* temps,            // [num_seqs] (nullable -> temp=1.0)
    int M, int rows_per_seq, int local_V, int vocab_start,
    cudaStream_t stream);

// GPU TP4 Top-64 merge + exact global LSE + temp/top_k/top_p + Philox-4x32-10 sampling (B CTAs x 128 thr)
void tp_merge_topk64_sample_gpu(
    const uint32_t* gathered_packed, // [4, B, 132] from nv2_all_gather_f16
    const float* temps,              // [B]
    const float* top_ps,             // [B]
    const int32_t* top_ks,           // [B]
    const uint32_t* seed_lo,         // [B]
    const uint32_t* seed_hi,         // [B]
    const uint32_t* steps,           // [B]
    int32_t* out_tokens,             // [B]
    int B,
    cudaStream_t stream);

// GPU TP4 Top-64 merge + exact Leviathan one-hot rejection sampling -> populates all MTP Extend/Draft metadata!
void mtp_rejection_prep_sync(
    const uint32_t* gathered_packed, // [4, B_pad * 4, 132]
    const int32_t* d_in_ids,         // [B_pad * 4]
    const int32_t* d_cache_locs,     // [B_pad * 4]
    const int32_t* d_seq_req_ids,    // [B_pad]
    const int32_t* d_seq_lens,       // [B_pad * 4]
    const float* temps,              // [B_pad]
    const float* top_ps,             // [B_pad]
    const int32_t* top_ks,           // [B_pad]
    const uint32_t* seed_lo,         // [B_pad]
    const uint32_t* seed_hi,         // [B_pad]
    const uint32_t* steps,           // [B_pad]
    int32_t* d_accept_idx,           // [B_pad]
    int32_t* d_mtp_ext_ids,          // [B_pad * 4]
    int32_t* d_mtp_ext_locs,         // [B_pad * 4]
    int32_t* d_mtp_tail_idx,         // [B_pad]
    int32_t* d_mtp_ext_lens,         // [B_pad]
    int32_t* d_mtp_d0_len,           // [B_pad]
    int32_t* d_mtp_d1_len,           // [B_pad]
    int32_t* d_round_out,            // [B_pad * 8]
    int B_pad,
    cudaStream_t stream);
// Pad/slice copy helpers
void zero_fill_bytes(void* ptr, size_t bytes, cudaStream_t stream);
// Graph-safe scatter: req_to_tok[req_ids[i] * req_stride + (seq_lens[i] - 1)] = cache_locs[i]
void scatter_req_to_tok(
    int32_t* req_to_tok, const int32_t* req_ids, const int32_t* seq_lens,
    const int32_t* cache_locs, int M, int req_stride, cudaStream_t stream);

// Fast per-rank top-64 (logit, global_id) extractor for temperature/top-p sampling (512 B/req D2H!)
void vocab_top64_shard_f16(
    const __half* local_logits, float* out_vals, int32_t* out_ids,
    int M, int local_V, int vocab_start, cudaStream_t stream);

// ============================================================================
// 8. DCP4 Sharded DSA: 1-RTT NV2 LL Q-AG & Split-K+LL+LSE Combine,
//    INT8 Per-64 Indexer + Bit-Exact blk_max Top-K + Union-Token RT4 HMMA884
// ============================================================================
void nv2_dcp4_ll_allgather_q_f16(
    int rank, const __half* qkv, __half* q_full, int M, int qkv_stride, cudaStream_t stream);

void nv2_dcp4_splitk_reduce_ll_combine_f16(
    int rank, const __half* split_o, const float* split_lse, __half* out_local,
    int M, int num_splits, cudaStream_t stream);

void dcp4_init_smem_carveout();

void scatter_req_to_tok_dcp4(
    int32_t* req_to_tok, const int32_t* req_ids, const int32_t* seq_lens,
    const int32_t* cache_locs, int M, int local_req_stride, int rank, cudaStream_t stream);

void kv_write_e5m2_dcp4(
    const __half* qkv, const int32_t* cache_locs, const int32_t* seq_lens,
    uint8_t* k_cache, uint8_t* v_cache, int M, int qkv_stride, int k_off, int v_off,
    int rank, cudaStream_t stream);

void indexer_k_norm_write_i8_dcp4(
    const __half* k_raw, const __half* gamma, const __half* beta,
    const int32_t* cache_locs, const int32_t* seq_lens,
    int8_t* k_cache_i8, float* k_cache_sc, int M, int k_stride, float eps,
    int rank, cudaStream_t stream);

// Computes pre-compacted local physical slots owned by `rank` (out_local_slots[M, 2048], out_local_cnt[M])
void dcp4_dsa_indexer_select(
    int rank, GpuArena& arena,
    const __half* q_idx,          // [M, 4, 128] (nullable when max_ctx_cap <= 2048!)
    const __half* idx_kw,         // [M, kw_stride] (weights at +128..131; nullable if <= 2048)
    const int8_t* idx_k_i8,       // [local_max_tokens, 128]
    const float*  idx_k_sc,       // [local_max_tokens, 2]
    const int32_t* req_to_tok,    // [max_reqs, local_req_stride]
    const int32_t* tok_req_ids,   // [M]
    const int32_t* seq_lens,      // [M]
    int32_t* out_local_slots,     // [M, 2048]
    int32_t* out_local_cnt,       // [M]
    int M, int kw_stride, int local_req_stride, int max_ctx_cap, float weights_scale,
    cudaStream_t stream);

// Single-token-per-req DCP4 MQA-16 E5M2 Decode (B = 1..128)
void dcp4_dsa_decode_mqa16_e5m2(
    int rank, GpuArena& arena,
    const __half* qkv, const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int32_t* local_slots, const int32_t* local_cnt,
    __half* attn_out, int B, int qkv_stride, int max_ctx_cap, float scale, cudaStream_t stream);

// Multi-token Union-Dedup RT=4 Q-in-Registers HMMA884 DCP4 E5M2 Verify (M = verify_B * 4)
void dcp4_dsa_verify_rt4_hmma_e5m2(
    int rank, GpuArena& arena,
    const __half* qkv, const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int32_t* req_to_tok, const int32_t* seq_req_ids, const int32_t* seq_lens,
    const int32_t* local_slots, const int32_t* local_cnt,
    __half* attn_out, int verify_B, int qkv_stride, int local_req_stride, int max_ctx_cap,
    float scale, cudaStream_t stream);

// Chunked-prefill prefix DCP4 sparse attention for one sequence of length s_len (total context s_tot)
void dcp4_dsa_prefill_prefix_e5m2(
    int rank, GpuArena& arena, cublasHandle_t cublas,
    const __half* qkv_seq,        // [s_len, qkv_stride]
    const __half* normed_seq,     // [s_len, 3072]
    const __half* idx_kw_seq,     // [s_len, 132]
    const __half* idx_q_norm_w, const __half* idx_q_norm_b, const __half* idx_wq_b,
    const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int8_t* idx_k_i8, const float* idx_k_sc,
    const int32_t* req_to_tok, int local_req_stride, int req_id,
    const int32_t* seq_lens_seq,  // [s_len]
    __half* attn_out_seq,         // [s_len, 1024]
    int s_len, int s_tot, int qkv_stride, float idx_norm_eps, float idx_w_scale, float attn_scale,
    cudaStream_t stream);

// ============================================================================
// 9. Commercial Extensions: DCP4 KV Pack/Unpack (RAM Offload & Prefix Cache),
//    Multimodal Vision Embed Scatter, and GPU Guided Bitmask Filter
// ============================================================================
// Pack C scattered local KV slots for 1 DSA layer into contiguous staging buffer:
//   dst_packed layout: [K: C*256B][V: C*256B][I8: C*128B][Sc: C*8B] (total C*648B)
void kv_pack_dcp4_layer(
    const int32_t* d_local_slots, int C,
    const uint8_t* src_k, const uint8_t* src_v,
    const int8_t* src_i8, const float* src_sc,
    uint8_t* dst_packed, cudaStream_t stream);

// Unpack C contiguous local KV tokens for 1 DSA layer back into scattered HBM slots
void kv_unpack_dcp4_layer(
    const int32_t* d_local_slots, int C,
    const uint8_t* src_packed,
    uint8_t* dst_k, uint8_t* dst_v,
    int8_t* dst_i8, float* dst_sc, cudaStream_t stream);

// Overwrite hidden[d_vis_indices[i], 0..H) with d_vis_embeds[i, 0..H) for multimodal prefill
void scatter_vision_embeds_f16(
    __half* hidden, const __half* d_vis_embeds, const int32_t* d_vis_indices,
    int n_vis, int H, cudaStream_t stream);

// Mask local logits[b, v] to -65504.0 whenever bit v in d_bitmasks[b, v>>6] is 0 (0 overhead if d_row_active[b]==0)
void apply_guided_mask_f16(
    __half* local_logits, const uint64_t* d_bitmasks, const uint8_t* d_row_active,
    int B, int local_V, cudaStream_t stream);

struct VisionWeights;

// Full 30-layer TP4 Pixtral ViT + PatchMerger + VisionLanguageAdapter on 4x V100 (~20 ms/img!)
void pixtral_encode_image_f16(
    int rank, cublasHandle_t cublas, GpuArena& arena,
    const VisionWeights& vw,
    const __half* d_img_chw,  // [3, H_p*14, W_p*14] FP16 (CLIP-normalized)
    int H_p, int W_p,         // even patch dims <= 110
    __half* d_out_embeds,     // [(H_p/2)*(W_p/2), 3072] FP16
    cudaStream_t stream);

// Debug-only (NEMOCHONK_DEBUG_NAN): synchronously count non-finite FP16 values.
int debug_count_nonfinite_f16(const __half* p, int64_t n, cudaStream_t stream);
// Debug-only: synchronously count |values| above threshold (E5M2 range check).
int debug_count_large_f16(const __half* p, int64_t n, float threshold, cudaStream_t stream);
// Debug-only: count non-finite and return up to 8 first bad linear indices.
int debug_find_nonfinite_f16(const __half* p, int64_t n, int64_t* out8, cudaStream_t stream);

}  // namespace nc
