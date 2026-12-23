#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace nc {
namespace {

// ============================================================================
// DirectPush Helpers (0x7F7F sentinel escape + staggered 3-peer NVLink stores)
// ============================================================================
constexpr uint16_t kDpSentinel = 0x7F7Fu;
constexpr uint16_t kDpEscape   = 0x7E00u;
constexpr size_t   kDpEpochBytes = 4ull * kNv2PushRankBytes;

__device__ __forceinline__ uint32_t dp_ld_cv_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void dp_st_vol_v4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint16_t dp_escape_u16(uint16_t bits) {
  return (bits == kDpSentinel) ? kDpEscape : bits;
}

__device__ __forceinline__ uint32_t dp_escape_u32(uint32_t w) {
  const uint16_t lo = dp_escape_u16(static_cast<uint16_t>(w & 0xFFFFu));
  const uint16_t hi = dp_escape_u16(static_cast<uint16_t>(w >> 16));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint4 dp_escape_u4(uint4 v) {
  constexpr uint32_t kSent2 = 0x7F7F7F7Fu;
  if (__builtin_expect((__vcmpeq2(v.x, kSent2) | __vcmpeq2(v.y, kSent2) |
                        __vcmpeq2(v.z, kSent2) | __vcmpeq2(v.w, kSent2)) != 0u, 0)) {
    v.x = dp_escape_u32(v.x);
    v.y = dp_escape_u32(v.y);
    v.z = dp_escape_u32(v.z);
    v.w = dp_escape_u32(v.w);
  }
  return v;
}

__device__ __forceinline__ void dp_push_staggered_u4(
    uint4 pack_v4, size_t pack_idx, int stagger_key,
    uint4* tx1, uint4* tx2, uint4* tx3) {
  const int p0 = stagger_key % 3;
  uint4* d0 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx3);
  uint4* d1 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx3 : tx1);
  uint4* d2 = (p0 == 0) ? tx3 : ((p0 == 1) ? tx1 : tx2);
  dp_st_vol_v4(d0 + pack_idx, pack_v4);
  dp_st_vol_v4(d1 + pack_idx, pack_v4);
  dp_st_vol_v4(d2 + pack_idx, pack_v4);
}

// Warp-uniform escaped FP16 -> uint4 shuffle-pack & staggered NVLink DirectPush store.
// Assumes 8 consecutive lanes hold 8 consecutive columns of the SAME row `gr`.
__device__ __forceinline__ void dp_pack_and_push_warp_u16(
    uint16_t esc_bits, bool valid, int gr, int gc, int N,
    uint4* tx1, uint4* tx2, uint4* tx3) {
  const uint32_t hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(esc_bits), 1);
  const uint32_t w0 = static_cast<uint32_t>(esc_bits) | (hi << 16);
  const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 2);
  const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 4);
  const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 6);
  if (valid && ((gc & 7) == 0)) {
    const size_t pack = static_cast<size_t>(gr) * (N >> 3) + static_cast<size_t>(gc >> 3);
    dp_push_staggered_u4(make_uint4(w0, w1, w2, w3), pack, (gc >> 5) + gr, tx1, tx2, tx3);
  }
}

// ============================================================================
// Cached Per-Device cuBLASLt TN (OP_T, OP_N, FP32-accum) Engine (SM70)
//   Deterministically picks algo_id=21 (s884gemm), bans REDUCTION_SCHEME_INPLACE!
// ============================================================================
struct LtTnKey {
  int dev, m_lt, n_lt, k_lt, has_beta;
  bool operator==(const LtTnKey& o) const {
    return dev == o.dev && m_lt == o.m_lt && n_lt == o.n_lt && k_lt == o.k_lt && has_beta == o.has_beta;
  }
};
struct LtTnKeyHash {
  size_t operator()(const LtTnKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.m_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.n_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.k_lt);
    h = (h * 1315423911ULL) ^ static_cast<size_t>(s.has_beta);
    return h;
  }
};
struct LtTnPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr;
  cublasLtMatrixLayout_t lay_b = nullptr;
  cublasLtMatrixLayout_t lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool has_algo = false;
};
struct LtDevState {
  std::mutex mu;
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  std::unordered_map<LtTnKey, LtTnPlan, LtTnKeyHash> plans;
};
static LtDevState g_lt_devs[8];

inline LtTnPlan build_lt_tn_plan(cublasLtHandle_t lt, size_t ws_bytes,
                                 int dev, int n, int m, int k) {
  LtTnPlan plan{};
  // Row-major out[m, n] = x[m, k] @ w[n, k]^T <=> Col-major out^T[n, m] = w^T[k, n]^T @ x^T[k, m]
  cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t op_t = CUBLAS_OP_T;
  const cublasOperation_t op_n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
  cublasLtMatrixLayoutCreate(&plan.lay_a, CUDA_R_16F, static_cast<uint64_t>(k), static_cast<uint64_t>(n), k);
  cublasLtMatrixLayoutCreate(&plan.lay_b, CUDA_R_16F, static_cast<uint64_t>(k), static_cast<uint64_t>(m), k);
  cublasLtMatrixLayoutCreate(&plan.lay_c, CUDA_R_16F, static_cast<uint64_t>(n), static_cast<uint64_t>(m), n);

  struct TileCand { int tile_id; int stages_id; };
  static constexpr TileCand kSmallM[] = {{5, 14}, {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr TileCand kMidM[]   = {{11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr TileCand kMedM[]   = {{15, 0}, {17, 0}, {20, 0}};
  static constexpr TileCand kLargeM[] = {{20, 0}, {18, 0}, {17, 0}, {15, 0}};

  const TileCand* cands = kLargeM;
  int num_cands = 4;
  if (m <= 16) { cands = kSmallM; num_cands = 5; }
  else if (m <= 64 && n < 16384) { cands = kMidM; num_cands = 4; }
  else if (m <= 128) { cands = kMedM; num_cands = 3; }
  else if (n <= 512) {
    const long large_ctas = static_cast<long>((n + 127) / 128) * ((m + 127) / 128);
    if (2 * large_ctas < 80) { cands = kMedM; num_cands = 3; }
  }
  (void)dev;

  cublasLtMatmulAlgo_t base{};
  if (m > 8 && cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                                      CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21, &base) == CUBLAS_STATUS_SUCCESS) {
    const int sk = 1;
    const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
    for (int i = 0; i < num_cands; ++i) {
      cublasLtMatmulAlgo_t cand = base;
      int tid = cands[i].tile_id;
      int sid = cands[i].stages_id;
      if (cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid)) != CUBLAS_STATUS_SUCCESS) continue;
      if (sid > 0) cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof(sid));
      cublasLtMatmulHeuristicResult_t chk{};
      if (cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_none, sizeof(red_none)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.lay_a, plan.lay_b, plan.lay_c, plan.lay_c, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
          chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
        plan.algo = cand;
        plan.has_algo = true;
        break;
      }
    }
  }
  if (!plan.has_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    cublasLtMatmulHeuristicResult_t heur[16];
    int n_found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                       plan.lay_c, plan.lay_c, pref, 16, heur, &n_found) == CUBLAS_STATUS_SUCCESS) {
      for (int i = 0; i < n_found; ++i) {
        if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ws_bytes) {
          plan.algo = heur[i].algo;
          plan.has_algo = true;
          break;
        }
      }
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  return plan;
}

inline void destroy_lt_tn_plan(const LtTnPlan& plan) {
  if (plan.lay_c) cublasLtMatrixLayoutDestroy(plan.lay_c);
  if (plan.lay_b) cublasLtMatrixLayoutDestroy(plan.lay_b);
  if (plan.lay_a) cublasLtMatrixLayoutDestroy(plan.lay_a);
  if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
}

// Native Volta (SM70) online W8A16 dense linear & HyperConnection kernels.
//
// Weight layout:
//   w_u8:   [N, K] uint8  (symmetric per-row INT8 stored as q + 128, q in [-127, 127])
//   scales: [N]    fp16   (row scale amax / 127.0)
//
// Kernels:
//   1. w8a16_gemv_kernel        (M = 1..4, general N >= 512 or K < 2048)
//   2. w8a16_gemv_splitk_kernel (M = 1..4, small N < 512 && K >= 2048, 128 threads/row)
//   3. w8a16_gemv_smallk_kernel (M = 1..4, K < 512 e.g. shared_expert down K=160/320)
//   4. w8a16_hc_down_silu_kernel(M = 1..8, fused HC down + /hc + SiLU, 128 threads/row)
//   5. w8a16_hc_up_reduce_kernel(M = 1..8, fused HC up + sigmoid + mul x_norm + mean)
//   6. w8a16_hmma_kernel        (M = 5..64, software-pipelined mma.sync.m8n8k4.row.col
//                                with deterministic self-resetting split-K)
//   7. hc_sigmoid_mul_mean_kernel (M = 9..64 epilogue for w8a16_hmma HC up)
//   8. dequant_u8_to_f16_kernel (M > 64 prefill -> cuBLAS FP16 Tensor Cores)

#include <cuda_fp16.h>

#include <cstdint>


#define W8_HMMA_RC(C, A0, A1, B0, B1)                                         \
  asm volatile(                                                               \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                      \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                          \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),           \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                    \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Unpack 4 uint8 (int8 + 128) into 2 half2s: 2 Volta instructions per half2.
// IEEE-754 FP16 exponent 0x64 => 1024 + byte; subtracting 1152.0 gives byte - 128.
__device__ __forceinline__ void unpack_u8x4(uint32_t u4, __half2& h0, __half2& h1) {
  const __half2 bias = __float2half2_rn(1152.0f);
  const uint32_t r0 = __byte_perm(u4, 0x64646464u, 0x4140);
  const uint32_t r1 = __byte_perm(u4, 0x64646464u, 0x4342);
  h0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), bias);
  h1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), bias);
}

__device__ __forceinline__ uint4 unpack_u8x8_to_u4(uint2 u2) {
  __half2 h[4];
  unpack_u8x4(u2.x, h[0], h[1]);
  unpack_u8x4(u2.y, h[2], h[3]);
  return *reinterpret_cast<const uint4*>(h);
}

// ============================================================================
// 1. General W8A16 GEMV for M = 1..4 (1 warp per output row, 4 warps/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_kernel(const __half* __restrict__ x,
                  const uint8_t* __restrict__ w_u8,
                  const __half* __restrict__ scales,
                  const __half* __restrict__ bias,
                  __half* __restrict__ out,
                  int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = lane; ku < k_u4; ku += 32) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  const float sc = __half2float(scales[n]);
  const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) out[(int64_t)m * N + n] = __float2half_rn(v * sc + b);
    }
  }
}

// ============================================================================
// 2. Small-N Tall-K W8A16 GEMV for M = 1..4 (128 threads = 4 warps per row)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_splitk_kernel(const __half* __restrict__ x,
                         const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         const __half* __restrict__ bias,
                         __half* __restrict__ out,
                         int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 128) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  __shared__ float s_red[4][M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    const float sc = __half2float(scales[n]);
    const float b = bias ? __half2float(bias[n]) : 0.0f;
    out[(int64_t)tid * N + n] = __float2half_rn(tot * sc + b);
  }
}

// ============================================================================
// 3. Small-K W8A16 GEMV for M = 1..4, K < 512 (8 threads/row, 16 rows/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_gemv_smallk_kernel(const __half* __restrict__ x,
                         const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         const __half* __restrict__ bias,
                         __half* __restrict__ out,
                         int M, int N, int K) {
  const int sub = threadIdx.x >> 3;   // 0..15
  const int lane8 = threadIdx.x & 7;  // 0..7
  const int n = blockIdx.x * 16 + sub;
  if (n >= N) return;

  const uint2* w_row = reinterpret_cast<const uint2*>(w_u8 + (int64_t)n * K);
  const int k_u2 = K >> 3;  // K / 8
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = lane8; ku < k_u2; ku += 8) {
    const uint2 qw = __ldcs(w_row + ku);
    __half2 wv[4];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    const int k_off = ku << 3;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        acc[m] += __low2float(s0) + __high2float(s0);
      }
    }
  }

  const float sc = __half2float(scales[n]);
  const float b = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_down_sync(0xffffffffu, v, 4, 8);
      v += __shfl_down_sync(0xffffffffu, v, 2, 8);
      v += __shfl_down_sync(0xffffffffu, v, 1, 8);
      if (lane8 == 0) out[(int64_t)m * N + n] = __float2half_rn(v * sc + b);
    }
  }
}

// ============================================================================
// 4. Fused W8A16 HC Down + /hc + SiLU (M = 1..8, 128 threads = 1 row/CTA)
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_hc_down_silu_kernel(const __half* __restrict__ x_norm,
                          const uint8_t* __restrict__ w_down_u8,
                          const __half* __restrict__ s_down,
                          __half* __restrict__ out_down,
                          int M, int N, int K, float inv_hc) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* w_row = reinterpret_cast<const uint4*>(w_down_u8 + (int64_t)n * K);
  const int k_u4 = K >> 4;
  float acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

  for (int ku = tid; ku < k_u4; ku += 128) {
    const uint4 qw = __ldcs(w_row + ku);
    __half2 wv[8];
    unpack_u8x4(qw.x, wv[0], wv[1]);
    unpack_u8x4(qw.y, wv[2], wv[3]);
    unpack_u8x4(qw.z, wv[4], wv[5]);
    unpack_u8x4(qw.w, wv[6], wv[7]);
    const int k_off = ku << 4;
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_norm + (int64_t)m * K + k_off));
        const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_norm + (int64_t)m * K + k_off + 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
        __half2 s0 = __hmul2(x0[0], wv[0]);
        s0 = __hfma2(x0[1], wv[1], s0);
        s0 = __hfma2(x0[2], wv[2], s0);
        s0 = __hfma2(x0[3], wv[3], s0);
        __half2 s1 = __hmul2(x1[0], wv[4]);
        s1 = __hfma2(x1[1], wv[5], s1);
        s1 = __hfma2(x1[2], wv[6], s1);
        s1 = __hfma2(x1[3], wv[7], s1);
        const __half2 st = __hadd2(s0, s1);
        acc[m] += __low2float(st) + __high2float(st);
      }
    }
  }

  __shared__ float s_red[4][M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    float v = tot * (__half2float(s_down[n]) * inv_hc);
    float sv = v / (1.0f + __expf(-v));
    out_down[(int64_t)tid * N + n] = __float2half_rn(sv);
  }
}

// ============================================================================
// 5. Fused W8A16 HC Up + sigmoid + mul x_norm + mean(dim=hc) (M = 1..8)
//    down: [M, R] fp16 (R <= 512, R % 8 == 0, loaded once into SMEM!)
//    w_up_u8: [hc * H, R] uint8, s_up: [hc * H] fp16
//    x_norm: [M, hc * H] fp16 -> out: [M, H] fp16
//    16 hidden cols/CTA, 8 threads/col (coalesced 64B loads along R).
// ============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4)
w8a16_hc_up_reduce_kernel(const __half* __restrict__ down,
                          const __half* __restrict__ x_norm,
                          const uint8_t* __restrict__ w_up_u8,
                          const __half* __restrict__ s_up,
                          __half* __restrict__ out,
                          int M, int H, int R, int hc) {
  extern __shared__ __half s_down[];  // [M * R]
  const int tid = threadIdx.x;
  const int total_u4 = (M * R) >> 3;
  for (int i = tid; i < total_u4; i += 128) {
    reinterpret_cast<uint4*>(s_down)[i] = __ldg(reinterpret_cast<const uint4*>(down) + i);
  }
  __syncthreads();

  const int sub = tid >> 3;   // 0..15
  const int lane8 = tid & 7;  // 0..7
  const int h = blockIdx.x * 16 + sub;
  if (h >= H) return;

  const int r_u2 = R >> 3;
  const int hcH = hc * H;
  float out_acc[M_STATIC];
#pragma unroll
  for (int m = 0; m < M_STATIC; ++m) out_acc[m] = 0.0f;

  for (int b = 0; b < hc; ++b) {
    const int row_idx = b * H + h;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_up_u8 + (int64_t)row_idx * R);
    float acc[M_STATIC];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int ru = lane8; ru < r_u2; ru += 8) {
      const uint2 qw = __ldcs(w_row + ru);
      __half2 wv[4];
      unpack_u8x4(qw.x, wv[0], wv[1]);
      unpack_u8x4(qw.y, wv[2], wv[3]);
      const int r_off = ru << 3;
#pragma unroll
      for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
          const uint4 da = *reinterpret_cast<const uint4*>(s_down + m * R + r_off);
          const __half2* d0 = reinterpret_cast<const __half2*>(&da);
          __half2 s0 = __hmul2(d0[0], wv[0]);
          s0 = __hfma2(d0[1], wv[1], s0);
          s0 = __hfma2(d0[2], wv[2], s0);
          s0 = __hfma2(d0[3], wv[3], s0);
          acc[m] += __low2float(s0) + __high2float(s0);
        }
      }
    }

    const float sc = __half2float(s_up[row_idx]);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) {
        float v = acc[m];
        v += __shfl_down_sync(0xffffffffu, v, 4, 8);
        v += __shfl_down_sync(0xffffffffu, v, 2, 8);
        v += __shfl_down_sync(0xffffffffu, v, 1, 8);
        if (lane8 == 0) {
          float g = 1.0f / (1.0f + __expf(-(v * sc)));
          float xv = __half2float(__ldg(x_norm + (int64_t)m * hcH + row_idx));
          out_acc[m] += g * xv;
        }
      }
    }
  }

  if (lane8 == 0) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
      if (m < M) out[(int64_t)m * H + h] = __float2half_rn(out_acc[m] * inv_hc);
    }
  }
}

// ============================================================================
// 6. Software-Pipelined Volta SM70 W8A16 hmma.884 GEMM (M = 5..64)
//    EPILOGUE == 0: out = acc * scales[col] (+ bias[col])
//    EPILOGUE == 1: out = silu(acc * scales[col] * extra_scale)
// ============================================================================
template <int MB, int WARPS_N, int WARPS_K, int K_TILE, int SPLIT_K_CTA, int EPILOGUE>
__global__ void __launch_bounds__(WARPS_N * WARPS_K * 32)
w8a16_hmma_kernel(const __half* __restrict__ X,
                  const uint8_t* __restrict__ W_u8,
                  const __half* __restrict__ scales,
                  const __half* __restrict__ bias,
                  __half* __restrict__ Y,
                  float* __restrict__ partials,
                  int* __restrict__ counters,
                  int M, int N, int K, float extra_scale) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WARPS_N * 32;
  constexpr int K_PAD  = K_TILE + 8;
  constexpr int NTHREADS = WARPS_N * WARPS_K * 32;
  constexpr int VECS_PER_ROW = K_TILE / 8;
  constexpr int ROWS_PER_STEP = NTHREADS / VECS_PER_ROW;
  constexpr int W_ITERS = (N_TILE + ROWS_PER_STEP - 1) / ROWS_PER_STEP;
  constexpr int X_ITERS = (M_TILE + ROWS_PER_STEP - 1) / ROWS_PER_STEP;

  const int n_block = blockIdx.x;
  const int m_block = blockIdx.y;
  const int sk_cta  = blockIdx.z;
  const int tid     = threadIdx.x;
  const int warp    = tid >> 5;
  const int lane    = tid & 31;
  const int wn      = warp % WARPS_N;
  const int wk      = warp / WARPS_N;
  const int qp      = (lane >> 2) & 3;
  const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int m_base = m_block * M_TILE;
  const int n_base = n_block * N_TILE;

  union Smem {
    struct {
      __half sW[N_TILE * K_PAD];
      __half sX[M_TILE * K_PAD];
    } st;
    float sRed[WARPS_K > 1 ? WARPS_K * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  const int num_k_tiles = K / K_TILE;
  const int kt_start = (num_k_tiles * sk_cta) / SPLIT_K_CTA;
  const int kt_end   = (num_k_tiles * (sk_cta + 1)) / SPLIT_K_CTA;

  const int load_col_vec = tid & (VECS_PER_ROW - 1);
  const int load_row_0   = tid / VECS_PER_ROW;

  const uint8_t* w_row_ptrs[W_ITERS];
  bool w_row_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int nr = n_base + dr;
    w_row_ok[it] = (dr < N_TILE && nr < N);
    w_row_ptrs[it] = W_u8 + (size_t)(w_row_ok[it] ? nr : 0) * K + load_col_vec * 8;
  }
  const __half* x_row_ptrs[X_ITERS];
  bool x_row_ok[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = load_row_0 + it * ROWS_PER_STEP;
    int mr = m_base + dr;
    x_row_ok[it] = (dr < M_TILE && mr < M);
    x_row_ptrs[it] = X + (size_t)(x_row_ok[it] ? mr : 0) * K + load_col_vec * 8;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  constexpr int WK_K = K_TILE / WARPS_K;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;

  uint2 rW[W_ITERS];
  uint4 rX[X_ITERS];

  if (kt_start < kt_end) {
    const int k_off = kt_start * K_TILE;
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < N_TILE) {
        uint2 raw = w_row_ok[it]
                        ? __ldcs(reinterpret_cast<const uint2*>(w_row_ptrs[it] + k_off))
                        : make_uint2(0x80808080u, 0x80808080u);
        *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
            unpack_u8x8_to_u4(raw);
      }
    }
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      int dr = load_row_0 + it * ROWS_PER_STEP;
      if (dr < M_TILE) {
        *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + load_col_vec * 8) =
            x_row_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                         : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
  }

  for (int kt = kt_start; kt < kt_end; ++kt) {
    if (kt + 1 < kt_end) {
      const int k_off = (kt + 1) * K_TILE;
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        rW[it] = w_row_ok[it]
                     ? __ldcs(reinterpret_cast<const uint2*>(w_row_ptrs[it] + k_off))
                     : make_uint2(0x80808080u, 0x80808080u);
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        rX[it] = x_row_ok[it]
                     ? __ldg(reinterpret_cast<const uint4*>(x_row_ptrs[it] + k_off))
                     : make_uint4(0, 0, 0, 0);
      }
    }

    const __half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(
            smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        W8_HMMA_RC(c[mb], A[0], A[1], B[0], B[1]);
        W8_HMMA_RC(c[mb], A[2], A[3], B[2], B[3]);
      }
    }

    if (kt + 1 < kt_end) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < N_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sW + dr * K_PAD + load_col_vec * 8) =
              unpack_u8x8_to_u4(rW[it]);
        }
      }
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        int dr = load_row_0 + it * ROWS_PER_STEP;
        if (dr < M_TILE) {
          *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + load_col_vec * 8) = rX[it];
        }
      }
      __syncthreads();
    }
  }

  auto finish = [&](int row, int col, float acc) {
    float v = acc * __half2float(scales[col]);
    if constexpr (EPILOGUE == 1) {
      v *= extra_scale;
      v = v / (1.0f + __expf(-v));
    } else if (bias) {
      v += __half2float(bias[col]);
    }
    Y[(size_t)row * N + col] = __float2half_rn(v);
  };

  if constexpr (WARPS_K == 1 && SPLIT_K_CTA == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = m_base + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int col = n_base + wn * 32 + qp * 8 +
                        ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < M && col < N) finish(row, col, c[mb][i]);
      }
    }
    return;
  }

  // Reduce across WARPS_K in SMEM if WARPS_K > 1
  if constexpr (WARPS_K > 1) {
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int lcol = wn * 32 + qp * 8 +
                         ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem.sRed[(wk * M_TILE + lrow) * N_TILE + lcol] = c[mb][i];
      }
    }
    __syncthreads();
  }

  if constexpr (SPLIT_K_CTA == 1) {
    constexpr int TOTAL = M_TILE * N_TILE;
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      const int lrow = idx / N_TILE;
      const int lcol = idx - lrow * N_TILE;
      const int row = m_base + lrow;
      const int col = n_base + lcol;
      if (row < M && col < N) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < WARPS_K; ++k) acc += smem.sRed[k * TOTAL + idx];
        finish(row, col, acc);
      }
    }
    return;
  }

  // SPLIT_K_CTA > 1: deterministic last-block reduction with self-resetting counters
  constexpr int TOTAL = M_TILE * N_TILE;
  const int tile_id = m_block * gridDim.x + n_block;
  float* my_part = partials + ((size_t)tile_id * SPLIT_K_CTA + sk_cta) * TOTAL;

  if constexpr (WARPS_K == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int lcol = wn * 32 + qp * 8 +
                         ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        my_part[lrow * N_TILE + lcol] = c[mb][i];
      }
    }
  } else {
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < WARPS_K; ++k) acc += smem.sRed[k * TOTAL + idx];
      my_part[idx] = acc;
    }
  }

  __threadfence();
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) {
    int old = atomicAdd(counters + tile_id, 1);
    is_last = (old == SPLIT_K_CTA - 1);
  }
  __syncthreads();

  if (is_last) {
    const float* base_part = partials + (size_t)tile_id * SPLIT_K_CTA * TOTAL;
    for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
      const int lrow = idx / N_TILE;
      const int lcol = idx - lrow * N_TILE;
      const int row = m_base + lrow;
      const int col = n_base + lcol;
      if (row < M && col < N) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < SPLIT_K_CTA; ++s) acc += base_part[(size_t)s * TOTAL + idx];
        finish(row, col, acc);
      }
    }
    __syncthreads();
    if (tid == 0) counters[tile_id] = 0;
  }
}

// ============================================================================

// ============================================================================
// 6b. Wide-K (K_TILE=128, 16-byte uint4 W loads) W8A16 HMMA for large-N vocab
//     (N >= 16384, K % 128 == 0, SK=1). Halves K-loop iterations & barriers and
//     loads full 128B cache lines per row: 182us (M=12), 227us (M=24), 330us (M=48).
// ============================================================================
template <int MB, int WN, int WK>
__global__ void __launch_bounds__(WN * WK * 32)
w8a16_hmma_k128_kernel(const __half* __restrict__ X,
                       const uint8_t* __restrict__ W_u8,
                       const __half* __restrict__ scales,
                       const __half* __restrict__ bias,
                       __half* __restrict__ Y,
                       int M, int N, int K) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = WN * 32;
  constexpr int K_TILE = 128;
  constexpr int K_PAD = K_TILE + 8;
  constexpr int NTHREADS = WN * WK * 32;
  constexpr int W_ROWS_STEP = NTHREADS / 8;
  constexpr int W_ITERS = (N_TILE + W_ROWS_STEP - 1) / W_ROWS_STEP;
  constexpr int X_ROWS_STEP = NTHREADS / 16;
  constexpr int X_ITERS = (M_TILE + X_ROWS_STEP - 1) / X_ROWS_STEP;

  const int n_base = blockIdx.x * N_TILE;
  const int m_base = blockIdx.y * M_TILE;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WN;
  const int wk = warp / WN;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  union Smem {
    struct {
      __half sW[N_TILE * K_PAD];
      __half sX[M_TILE * K_PAD];
    } st;
    float sRed[WK > 1 ? WK * M_TILE * N_TILE : 1];
  };
  __shared__ Smem smem;

  const int w_col = tid & 7;
  const int w_r0  = tid >> 3;
  const int x_col = tid & 15;
  const int x_r0  = tid >> 4;

  const uint8_t* w_ptrs[W_ITERS];
  bool w_ok[W_ITERS];
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    int dr = w_r0 + it * W_ROWS_STEP;
    int nr = n_base + dr;
    w_ok[it] = (dr < N_TILE && nr < N);
    w_ptrs[it] = W_u8 + (size_t)(w_ok[it] ? nr : 0) * K + w_col * 16;
  }
  const __half* x_ptrs[X_ITERS];
  bool x_ok[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = x_r0 + it * X_ROWS_STEP;
    int mr = m_base + dr;
    x_ok[it] = (dr < M_TILE && mr < M);
    x_ptrs[it] = X + (size_t)(x_ok[it] ? mr : 0) * K + x_col * 8;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  constexpr int WK_K = K_TILE / WK;
  const int wk_k0 = wk * WK_K;
  const int w_srow = wn * 32 + qp * 8 + r;
  const int num_kt = K / K_TILE;

  uint4 rW[W_ITERS];
  uint4 rX[X_ITERS];

  auto store_w_smem = [&](int it, uint4 qw) {
    int dr = w_r0 + it * W_ROWS_STEP;
    if (dr < N_TILE) {
      __half2 h[8];
      unpack_u8x4(qw.x, h[0], h[1]);
      unpack_u8x4(qw.y, h[2], h[3]);
      unpack_u8x4(qw.z, h[4], h[5]);
      unpack_u8x4(qw.w, h[6], h[7]);
      __half* dst = smem.st.sW + dr * K_PAD + w_col * 16;
      *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(&h[0]);
      *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&h[4]);
    }
  };

#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    uint4 qw = w_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_ptrs[it]))
                        : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    store_w_smem(it, qw);
  }
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    int dr = x_r0 + it * X_ROWS_STEP;
    if (dr < M_TILE) {
      *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col * 8) =
          x_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[it])) : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  for (int kt = 0; kt < num_kt; ++kt) {
    if (kt + 1 < num_kt) {
      const int k_off = (kt + 1) * K_TILE;
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it)
        rW[it] = w_ok[it] ? __ldcs(reinterpret_cast<const uint4*>(w_ptrs[it] + k_off))
                          : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it)
        rX[it] = x_ok[it] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[it] + k_off))
                          : make_uint4(0, 0, 0, 0);
    }
    const __half* sW_row = smem.st.sW + w_srow * K_PAD + wk_k0;
#pragma unroll
    for (int kk = 0; kk < WK_K; kk += 8) {
      uint4 b01 = *reinterpret_cast<const uint4*>(sW_row + kk);
      const unsigned* B = reinterpret_cast<const unsigned*>(&b01);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint4 a01 = *reinterpret_cast<const uint4*>(
            smem.st.sX + (mb * 8 + r) * K_PAD + wk_k0 + kk);
        const unsigned* A = reinterpret_cast<const unsigned*>(&a01);
        W8_HMMA_RC(c[mb], A[0], A[1], B[0], B[1]);
        W8_HMMA_RC(c[mb], A[2], A[3], B[2], B[3]);
      }
    }
    if (kt + 1 < num_kt) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < W_ITERS; ++it) store_w_smem(it, rW[it]);
#pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        int dr = x_r0 + it * X_ROWS_STEP;
        if (dr < M_TILE) *reinterpret_cast<uint4*>(smem.st.sX + dr * K_PAD + x_col * 8) = rX[it];
      }
      __syncthreads();
    }
  }

  auto finish = [&](int row, int col, float acc) {
    float v = acc * __half2float(scales[col]);
    if (bias) v += __half2float(bias[col]);
    Y[(size_t)row * N + col] = __float2half_rn(v);
  };

  if constexpr (WK == 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = m_base + mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int col = n_base + wn * 32 + qp * 8 +
                        ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < M && col < N) finish(row, col, c[mb][i]);
      }
    }
    return;
  }

  __syncthreads();
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = mb * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int lcol = wn * 32 + qp * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem.sRed[(wk * M_TILE + lrow) * N_TILE + lcol] = c[mb][i];
    }
  }
  __syncthreads();

  constexpr int TOTAL = M_TILE * N_TILE;
  for (int idx = tid; idx < TOTAL; idx += NTHREADS) {
    const int lrow = idx / N_TILE;
    const int lcol = idx - lrow * N_TILE;
    const int row = m_base + lrow;
    const int col = n_base + lcol;
    if (row < M && col < N) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < WK; ++k) acc += smem.sRed[k * TOTAL + idx];
      finish(row, col, acc);
    }
  }
}

template <int MB, int WN, int WK>
void launch_hmma_k128(const __half* x, const uint8_t* w, const __half* sc, const __half* b,
                      __half* y, int M, int N, int K, cudaStream_t stream) {
  dim3 grid((N + WN * 32 - 1) / (WN * 32), (M + MB * 8 - 1) / (MB * 8));
  dim3 block(WN * WK * 32);
  w8a16_hmma_k128_kernel<MB, WN, WK><<<grid, block, 0, stream>>>(x, w, sc, b, y, M, N, K);
}

// 7. Fused sigmoid(up) * x_norm -> mean(dim=hc) for M = 9..64 HC up
// ============================================================================
__global__ void __launch_bounds__(256, 4)
hc_sigmoid_mul_mean_kernel(const __half* __restrict__ up,
                           const __half* __restrict__ x_norm,
                           __half* __restrict__ out,
                           int M, int H, int hc) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)M * H;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / H);
  const int h = static_cast<int>(idx - (int64_t)m * H);
  const int64_t base = (int64_t)m * hc * H + h;
  float sum = 0.0f;
  for (int b = 0; b < hc; ++b) {
    const int64_t off = base + (int64_t)b * H;
    const float u = __half2float(__ldg(up + off));
    const float x = __half2float(__ldg(x_norm + off));
    sum += (1.0f / (1.0f + __expf(-u))) * x;
  }
  out[idx] = __float2half_rn(sum / static_cast<float>(hc));
}

// ============================================================================
// 8. Fast W8A16 -> FP16 Dequantizer (820 GB/s, for M > 64 prefill + cuBLAS)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
dequant_u8_to_f16_kernel(const uint8_t* __restrict__ w_u8,
                         const __half* __restrict__ scales,
                         __half* __restrict__ w_f16,
                         int N, int K) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int k_u4 = K >> 4;
  const int64_t total = (int64_t)N * k_u4;
  if (idx >= total) return;
  const int n = static_cast<int>(idx / k_u4);
  const __half2 sc = __half2half2(scales[n]);
  const uint4 qw = __ldcs(reinterpret_cast<const uint4*>(w_u8) + idx);
  __half2 v[8];
  unpack_u8x4(qw.x, v[0], v[1]);
  unpack_u8x4(qw.y, v[2], v[3]);
  unpack_u8x4(qw.z, v[4], v[5]);
  unpack_u8x4(qw.w, v[6], v[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __hmul2(v[i], sc);
  uint4* dst = reinterpret_cast<uint4*>(w_f16) + idx * 2;
  dst[0] = *reinterpret_cast<const uint4*>(&v[0]);
  dst[1] = *reinterpret_cast<const uint4*>(&v[4]);
}

// ============================================================================
// Host Launchers
// ============================================================================

template <int MB, int WN, int WK, int KT, int SK, int EPI>
void launch_hmma(const __half* x, const uint8_t* w, const __half* sc, const __half* b,
                 __half* y, float* partials, int* counters,
                 int M, int N, int K, float extra_scale, cudaStream_t stream) {
  dim3 grid((N + WN * 32 - 1) / (WN * 32), (M + MB * 8 - 1) / (MB * 8), SK);
  dim3 block(WN * WK * 32);
  w8a16_hmma_kernel<MB, WN, WK, KT, SK, EPI><<<grid, block, 0, stream>>>(
      x, w, sc, b, y, partials, counters, M, N, K, extra_scale);
}






// ============================================================================
// Direct-to-Register Zero-Barrier Packed W8A16 HMMA (SM70)
//   W_pack layout: [N/32, K/16, 32, 16] uint8 matching Volta mma.m8n8k4.row.col
//   Zero sW/sX SMEM and zero __syncthreads() inside the K-loop; __ldcs streams
//   W straight to registers while keeping Volta L1 cache pure for X.
// ============================================================================
__device__ __forceinline__ void unpack_u8x4_mma(uint32_t u4, uint32_t& h0, uint32_t& h1) {
  const __half2 bias = __float2half2_rn(1152.0f);
  const uint32_t r0 = __byte_perm(u4, 0x64646464u, 0x4140);
  const uint32_t r1 = __byte_perm(u4, 0x64646464u, 0x4342);
  const __half2 t0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), bias);
  const __half2 t1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), bias);
  h0 = *reinterpret_cast<const uint32_t*>(&t0);
  h1 = *reinterpret_cast<const uint32_t*>(&t1);
}

__global__ void pack_w8_mma_kernel(const uint8_t* __restrict__ src,
                                   uint8_t* __restrict__ dst,
                                   int N, int K) {
  const int nt = blockIdx.x;
  const int kt = blockIdx.y;
  const int lane = threadIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = nt * 32 + qp * 8 + r;
  const uint4 v = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * K + kt * 16);
  const int num_kt = K >> 4;
  uint4* d = reinterpret_cast<uint4*>(dst + (static_cast<size_t>(nt) * num_kt + kt) * 512);
  d[lane] = v;
}

__global__ void __launch_bounds__(256, 4)
dequant_packed_u8_to_f16_kernel(const uint8_t* __restrict__ W_pack,
                                const __half* __restrict__ scales,
                                __half* __restrict__ W_out,
                                int N, int K) {
  // Stage 32 rows x 128 cols (8 k16 tiles) in SMEM -> 100% coalesced 256B row stores!
  __shared__ __align__(16) __half sm_w[32][128];
  const int num_k16 = K >> 4;
  const int nt = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kt_base = blockIdx.y * 8;
  const int kt = kt_base + warp;

  if (kt < num_k16) {
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int local_row = qp * 8 + r;
    const int row = nt * 32 + local_row;

    const uint4 pw = __ldcs(
        reinterpret_cast<const uint4*>(W_pack + (static_cast<size_t>(nt) * num_k16 + kt) * 512) + lane);
    const __half2 sc = __half2half2(__ldg(scales + row));

    uint32_t u[8];
    unpack_u8x4_mma(pw.x, u[0], u[1]);
    unpack_u8x4_mma(pw.y, u[2], u[3]);
    unpack_u8x4_mma(pw.z, u[4], u[5]);
    unpack_u8x4_mma(pw.w, u[6], u[7]);

    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      h[i] = __hmul2(*reinterpret_cast<const __half2*>(&u[i]), sc);
    }
    __half* dst_s = &sm_w[local_row][warp * 16];
    *reinterpret_cast<uint4*>(dst_s + 0) = *reinterpret_cast<const uint4*>(&h[0]);
    *reinterpret_cast<uint4*>(dst_s + 8) = *reinterpret_cast<const uint4*>(&h[4]);
  }
  __syncthreads();

  // 256 threads write 32 rows x 16 uint4s = 512 uint4s (16 consecutive threads = 1 row!)
  const int max_c16 = min(8, num_k16 - kt_base) * 2; // valid uint4s per row (<= 16)
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c_u4 = idx & 15;
    if (c_u4 < max_c16) {
      const int row = nt * 32 + r;
      const int col = (kt_base << 4) + (c_u4 << 3);
      *reinterpret_cast<uint4*>(W_out + static_cast<size_t>(row) * K + col) =
          *reinterpret_cast<const uint4*>(&sm_w[r][c_u4 << 3]);
    }
  }
}

template <int MB, int WK, int SK, int MIN_BLKS = 4, bool DIRECT_PUSH = false>
__global__ void __launch_bounds__(WK * 32, MIN_BLKS)
w8_nobarrier_hmma_kernel(const __half* __restrict__ X,
                         const uint8_t* __restrict__ W_pack,
                         const __half* __restrict__ scales,
                         const __half* __restrict__ add_in,
                         __half* __restrict__ Y,
                         float* __restrict__ partials,
                         int* __restrict__ counters,
                         Nv2DirectPush dp,
                         int M, int N, int K,
                         float clamp_scale, float inv_clamp_scale) {
  constexpr int M_TILE = MB * 8;
  constexpr int N_TILE = 32;
  constexpr int NTHREADS = WK * 32;

  const int nt = blockIdx.x;
  const int m_block = blockIdx.y;
  const int sk_cta = (SK > 1) ? blockIdx.z : 0;
  const int m_base = m_block * M_TILE;
  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ uint32_t s_dp_slot;
  if constexpr (DIRECT_PUSH) {
    if (tid == 0) s_dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;
  }

  const int num_k16 = K >> 4;
  const int k16_per_sk = num_k16 / SK;
  const int k16_sk0 = sk_cta * k16_per_sk;
  const int k16_sk1 = (sk_cta + 1 == SK) ? num_k16 : (k16_sk0 + k16_per_sk);

  const uint8_t* W_base = W_pack + static_cast<size_t>(nt) * num_k16 * 512;

  const __half* x_ptrs[MB];
  bool x_ok[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int mr = m_base + mb * 8 + r;
    x_ok[mb] = (mr < M);
    x_ptrs[mb] = X + static_cast<size_t>(x_ok[mb] ? mr : 0) * K;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  int k16 = k16_sk0 + wk;
  if (k16 < k16_sk1) {
    uint4 pw = __ldcs(reinterpret_cast<const uint4*>(W_base + static_cast<size_t>(k16) * 512) + lane);
    for (; k16 < k16_sk1; k16 += WK) {
      const int nxt_k16 = k16 + WK;
      uint4 nw;
      if (nxt_k16 < k16_sk1) {
        nw = __ldcs(reinterpret_cast<const uint4*>(W_base + static_cast<size_t>(nxt_k16) * 512) + lane);
      }
      const int k_off = k16 << 4;
      uint32_t b[8];
      unpack_u8x4_mma(pw.x, b[0], b[1]);
      unpack_u8x4_mma(pw.y, b[2], b[3]);
      unpack_u8x4_mma(pw.z, b[4], b[5]);
      unpack_u8x4_mma(pw.w, b[6], b[7]);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
        const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
        W8_HMMA_RC(c[mb], A0[0], A0[1], b[0], b[1]);
        W8_HMMA_RC(c[mb], A0[2], A0[3], b[2], b[3]);
        W8_HMMA_RC(c[mb], A1[0], A1[1], b[4], b[5]);
        W8_HMMA_RC(c[mb], A1[2], A1[3], b[6], b[7]);
      }
      pw = nw;
    }
  }

  __shared__ float sRed[WK][M_TILE][N_TILE + 1];
  const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int c_row1 = c_row0 + 2;
  const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int ro = mb * 8;
    sRed[wk][ro + c_row0][c_col0 + 0] = c[mb][0];
    sRed[wk][ro + c_row0][c_col0 + 1] = c[mb][1];
    sRed[wk][ro + c_row1][c_col0 + 0] = c[mb][2];
    sRed[wk][ro + c_row1][c_col0 + 1] = c[mb][3];
    sRed[wk][ro + c_row0][c_col0 + 4] = c[mb][4];
    sRed[wk][ro + c_row0][c_col0 + 5] = c[mb][5];
    sRed[wk][ro + c_row1][c_col0 + 4] = c[mb][6];
    sRed[wk][ro + c_row1][c_col0 + 5] = c[mb][7];
  }
  __syncthreads();

  uint4* dp_tx1 = nullptr;
  uint4* dp_tx2 = nullptr;
  uint4* dp_tx3 = nullptr;
  if constexpr (DIRECT_PUSH) {
    const size_t ep_off = static_cast<size_t>(s_dp_slot) * kDpEpochBytes;
    dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
    dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
    dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);
  }

  constexpr int TILE_ELEMS = M_TILE * N_TILE;
  if constexpr (SK == 1) {
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      const int gr = m_base + mr;
      const int gc = nt * 32 + nc;
      const bool valid = (gr < M && gc < N);
      uint16_t esc_bits = 0u;
      if (valid) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
        float val = sum * __half2float(scales[gc]);
        if (add_in != nullptr) val += __half2float(add_in[static_cast<size_t>(gr) * N + gc]);
        if (clamp_scale > 0.0f) {
          if (val > 0.0f) { const float cv = clamp_scale * tanhf(val * inv_clamp_scale); val = cv * cv; }
          else { val = 0.0f; }
        }
        const __half vh = __float2half_rn(val);
        Y[static_cast<size_t>(gr) * N + gc] = vh;
        if constexpr (DIRECT_PUSH) esc_bits = dp_escape_u16(__half_as_ushort(vh));
      }
      if constexpr (DIRECT_PUSH) {
        dp_pack_and_push_warp_u16(esc_bits, valid, gr, gc, N, dp_tx1, dp_tx2, dp_tx3);
      }
    }
  } else {
    const int n_tiles = N >> 5;
    const int tile_id = m_block * n_tiles + nt;
    float* p_dst = partials + (static_cast<size_t>(tile_id) * SK + sk_cta) * TILE_ELEMS;
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 5;
      const int nc = e & 31;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
      p_dst[e] = sum;
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_done;
    if (tid == 0) s_done = atomicAdd(counters + tile_id, 1);
    __syncthreads();
    if (s_done == SK - 1) {
      if (tid == 0) counters[tile_id] = 0;
      const float* p_base = partials + static_cast<size_t>(tile_id) * SK * TILE_ELEMS;
      for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
        const int mr = e >> 5;
        const int nc = e & 31;
        const int gr = m_base + mr;
        const int gc = nt * 32 + nc;
        const bool valid = (gr < M && gc < N);
        uint16_t esc_bits = 0u;
        if (valid) {
          float sum = 0.0f;
#pragma unroll
          for (int s = 0; s < SK; ++s) sum += p_base[s * TILE_ELEMS + e];
          float val = sum * __half2float(scales[gc]);
          if (add_in != nullptr) val += __half2float(add_in[static_cast<size_t>(gr) * N + gc]);
          if (clamp_scale > 0.0f) {
            if (val > 0.0f) { const float cv = clamp_scale * tanhf(val * inv_clamp_scale); val = cv * cv; }
            else { val = 0.0f; }
          }
          const __half vh = __float2half_rn(val);
          Y[static_cast<size_t>(gr) * N + gc] = vh;
          if constexpr (DIRECT_PUSH) esc_bits = dp_escape_u16(__half_as_ushort(vh));
        }
        if constexpr (DIRECT_PUSH) {
          dp_pack_and_push_warp_u16(esc_bits, valid, gr, gc, N, dp_tx1, dp_tx2, dp_tx3);
        }
      }
    }
  }
}

template <int MB, int WK, int SK, int MIN_BLKS = 4, bool DIRECT_PUSH = false>
void launch_hmma_packed(const __half* x, const uint8_t* w, const __half* sc,
                        const __half* add_in, __half* y, float* partials, int* counters,
                        const Nv2DirectPush& dp, int M, int N, int K, float cs, float inv_cs,
                        cudaStream_t stream) {
  dim3 grid(N / 32, (M + MB * 8 - 1) / (MB * 8), SK);
  w8_nobarrier_hmma_kernel<MB, WK, SK, MIN_BLKS, DIRECT_PUSH><<<grid, WK * 32, 0, stream>>>(
      x, w, sc, add_in, y, partials, counters, dp, M, N, K, cs, inv_cs);
}

// ============================================================================
// 8. Single-kernel 2N-reuse W8A16 HMMA (BN=64, optional DirectPush & FP16 Aux tail!)
// ============================================================================
template <int MB, int WK, int SK, int MIN_BLKS = 4, bool DIRECT_PUSH = false, bool HAS_AUX = false>
__global__ void __launch_bounds__(WK * 32, MIN_BLKS)
w8_nb_2n_fused_kernel(const __half* __restrict__ X,
                      const uint8_t* __restrict__ W_pack,
                      const __half* __restrict__ scales,
                      const __half* __restrict__ add_in,
                      __half* __restrict__ Y,
                      const __half* __restrict__ W_aux_fp16,
                      __half* __restrict__ Y_aux,
                      float* __restrict__ Y_f32,
                      int* __restrict__ counters,
                      Nv2DirectPush dp,
                      int M, int N, int N_aux, int K,
                      float clamp_scale, float inv_clamp_scale) {
  constexpr int M_TILE = MB * 8;
  constexpr int NTHREADS = WK * 32;
  const int n_blk = blockIdx.x;
  const int n_main_blks = N >> 6;
  const bool is_aux = HAS_AUX && (n_blk >= n_main_blks);
  const int nt0 = n_blk * 2;
  const int nt1 = nt0 + 1;
  const int m_block = blockIdx.y;
  const int sk_cta = (SK > 1) ? blockIdx.z : 0;
  const int m_base = m_block * M_TILE;
  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ uint32_t s_dp_slot;
  if constexpr (DIRECT_PUSH) {
    if (tid == 0) s_dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;
  }

  const int num_k16 = K >> 4;
  const int total_slices = SK * WK;
  const int slice_id = sk_cta * WK + wk;
  const int k16_0 = (num_k16 * slice_id) / total_slices;
  const int k16_1 = (num_k16 * (slice_id + 1)) / total_slices;

  const __half* x_ptrs[MB];
  bool x_ok[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int mr = m_base + mb * 8 + r;
    x_ok[mb] = (mr < M);
    x_ptrs[mb] = X + static_cast<size_t>(x_ok[mb] ? mr : 0) * K;
  }

  float c0[MB][8], c1[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) { c0[mb][i] = 0.0f; c1[mb][i] = 0.0f; }

  if (!is_aux) {
    const uint8_t* W0 = W_pack + static_cast<size_t>(nt0) * num_k16 * 512;
    const uint8_t* W1 = W_pack + static_cast<size_t>(nt1) * num_k16 * 512;
    if (k16_0 < k16_1) {
      uint4 pw0 = __ldcs(reinterpret_cast<const uint4*>(W0 + static_cast<size_t>(k16_0) * 512) + lane);
      uint4 pw1 = __ldcs(reinterpret_cast<const uint4*>(W1 + static_cast<size_t>(k16_0) * 512) + lane);
      for (int k16 = k16_0; k16 < k16_1; ++k16) {
        uint4 nw0, nw1;
        if (k16 + 1 < k16_1) {
          nw0 = __ldcs(reinterpret_cast<const uint4*>(W0 + static_cast<size_t>(k16 + 1) * 512) + lane);
          nw1 = __ldcs(reinterpret_cast<const uint4*>(W1 + static_cast<size_t>(k16 + 1) * 512) + lane);
        }
        const int k_off = k16 << 4;
        uint32_t b0[8], b1[8];
        unpack_u8x4_mma(pw0.x, b0[0], b0[1]); unpack_u8x4_mma(pw0.y, b0[2], b0[3]);
        unpack_u8x4_mma(pw0.z, b0[4], b0[5]); unpack_u8x4_mma(pw0.w, b0[6], b0[7]);
        unpack_u8x4_mma(pw1.x, b1[0], b1[1]); unpack_u8x4_mma(pw1.y, b1[2], b1[3]);
        unpack_u8x4_mma(pw1.z, b1[4], b1[5]); unpack_u8x4_mma(pw1.w, b1[6], b1[7]);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&a01);
          const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&a23);
          W8_HMMA_RC(c0[mb], A0[0], A0[1], b0[0], b0[1]); W8_HMMA_RC(c1[mb], A0[0], A0[1], b1[0], b1[1]);
          W8_HMMA_RC(c0[mb], A0[2], A0[3], b0[2], b0[3]); W8_HMMA_RC(c1[mb], A0[2], A0[3], b1[2], b1[3]);
          W8_HMMA_RC(c0[mb], A1[0], A1[1], b0[4], b0[5]); W8_HMMA_RC(c1[mb], A1[0], A1[1], b1[4], b1[5]);
          W8_HMMA_RC(c0[mb], A1[2], A1[3], b0[6], b0[7]); W8_HMMA_RC(c1[mb], A1[2], A1[3], b1[6], b1[7]);
        }
        pw0 = nw0; pw1 = nw1;
      }
    }
  } else if constexpr (HAS_AUX) {
    const int aux_c0 = (n_blk - n_main_blks) * 64 + qp * 8 + r;
    const int aux_c1 = aux_c0 + 32;
    const bool ok0 = (aux_c0 < N_aux);
    const bool ok1 = (aux_c1 < N_aux);
    const __half* w0_row = W_aux_fp16 + static_cast<size_t>(ok0 ? aux_c0 : 0) * K;
    const __half* w1_row = W_aux_fp16 + static_cast<size_t>(ok1 ? aux_c1 : 0) * K;
    for (int k16 = k16_0; k16 < k16_1; ++k16) {
      const int k_off = k16 << 4;
      const uint4 w0a = ok0 ? __ldcs(reinterpret_cast<const uint4*>(w0_row + k_off))     : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w0b = ok0 ? __ldcs(reinterpret_cast<const uint4*>(w0_row + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w1a = ok1 ? __ldcs(reinterpret_cast<const uint4*>(w1_row + k_off))     : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w1b = ok1 ? __ldcs(reinterpret_cast<const uint4*>(w1_row + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x_ptrs[mb] + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
        W8_HMMA_RC(c0[mb], a01.x, a01.y, w0a.x, w0a.y); W8_HMMA_RC(c1[mb], a01.x, a01.y, w1a.x, w1a.y);
        W8_HMMA_RC(c0[mb], a01.z, a01.w, w0a.z, w0a.w); W8_HMMA_RC(c1[mb], a01.z, a01.w, w1a.z, w1a.w);
        W8_HMMA_RC(c0[mb], a23.x, a23.y, w0b.x, w0b.y); W8_HMMA_RC(c1[mb], a23.x, a23.y, w1b.x, w1b.y);
        W8_HMMA_RC(c0[mb], a23.z, a23.w, w0b.z, w0b.w); W8_HMMA_RC(c1[mb], a23.z, a23.w, w1b.z, w1b.w);
      }
    }
  }

  const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int c_row1 = c_row0 + 2;
  const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  __shared__ float sRed[WK][M_TILE][65];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int ro = mb * 8;
    sRed[wk][ro + c_row0][c_col0 + 0] = c0[mb][0]; sRed[wk][ro + c_row0][c_col0 + 1] = c0[mb][1];
    sRed[wk][ro + c_row1][c_col0 + 0] = c0[mb][2]; sRed[wk][ro + c_row1][c_col0 + 1] = c0[mb][3];
    sRed[wk][ro + c_row0][c_col0 + 4] = c0[mb][4]; sRed[wk][ro + c_row0][c_col0 + 5] = c0[mb][5];
    sRed[wk][ro + c_row1][c_col0 + 4] = c0[mb][6]; sRed[wk][ro + c_row1][c_col0 + 5] = c0[mb][7];
    sRed[wk][ro + c_row0][32 + c_col0 + 0] = c1[mb][0]; sRed[wk][ro + c_row0][32 + c_col0 + 1] = c1[mb][1];
    sRed[wk][ro + c_row1][32 + c_col0 + 0] = c1[mb][2]; sRed[wk][ro + c_row1][32 + c_col0 + 1] = c1[mb][3];
    sRed[wk][ro + c_row0][32 + c_col0 + 4] = c1[mb][4]; sRed[wk][ro + c_row0][32 + c_col0 + 5] = c1[mb][5];
    sRed[wk][ro + c_row1][32 + c_col0 + 4] = c1[mb][6]; sRed[wk][ro + c_row1][32 + c_col0 + 5] = c1[mb][7];
  }
  __syncthreads();

  uint4* dp_tx1 = nullptr;
  uint4* dp_tx2 = nullptr;
  uint4* dp_tx3 = nullptr;
  if constexpr (DIRECT_PUSH) {
    const size_t ep_off = static_cast<size_t>(s_dp_slot) * kDpEpochBytes;
    dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
    dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
    dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);
  }

  constexpr int TILE_ELEMS = M_TILE * 64;
  const int stride_f32 = static_cast<int>(gridDim.x) * 64;
  if constexpr (SK == 1) {
    if (!is_aux) {
      for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
        const int mr = e >> 6;
        const int nc = e & 63;
        const int gr = m_base + mr;
        const int gc = nt0 * 32 + nc;
        uint16_t esc_bits = 0u;
        bool dp_valid = false;
        if (gr < M && gc < N) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
          float val = sum * __half2float(scales[gc]);
          if (add_in != nullptr) val += __half2float(add_in[static_cast<size_t>(gr) * N + gc]);
          if (clamp_scale > 0.0f) {
            if (val > 0.0f) { const float cv = clamp_scale * tanhf(val * inv_clamp_scale); val = cv * cv; }
            else { val = 0.0f; }
          }
          const __half vh = __float2half_rn(val);
          Y[static_cast<size_t>(gr) * N + gc] = vh;
          if constexpr (DIRECT_PUSH) { esc_bits = dp_escape_u16(__half_as_ushort(vh)); dp_valid = true; }
        }
        if constexpr (DIRECT_PUSH) {
          dp_pack_and_push_warp_u16(esc_bits, dp_valid, gr, gc, N, dp_tx1, dp_tx2, dp_tx3);
        }
      }
    } else if constexpr (HAS_AUX) {
      for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
        const int mr = e >> 6;
        const int nc = e & 63;
        const int gr = m_base + mr;
        const int aux_c = (n_blk - n_main_blks) * 64 + nc;
        if (gr < M && aux_c < N_aux) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
          Y_aux[static_cast<size_t>(gr) * N_aux + aux_c] = __float2half_rn(sum);
        }
      }
    }
  } else {
    const int tile_id = m_block * static_cast<int>(gridDim.x) + n_blk;
    for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
      const int mr = e >> 6;
      const int nc = e & 63;
      const int gr = m_base + mr;
      const int gc_pad = nt0 * 32 + nc;
      const bool ok_cell = (!is_aux) ? (gr < M && gc_pad < N)
                                     : (gr < M && ((n_blk - n_main_blks) * 64 + nc) < N_aux);
      if (ok_cell) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
        atomicAdd(Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad, sum);
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_done;
    if (tid == 0) s_done = atomicAdd(counters + tile_id, 1);
    __syncthreads();
    if (s_done == SK - 1) {
      if (tid == 0) counters[tile_id] = 0;
      if (!is_aux) {
        for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
          const int mr = e >> 6;
          const int nc = e & 63;
          const int gr = m_base + mr;
          const int gc_pad = nt0 * 32 + nc;
          uint16_t esc_bits = 0u;
          bool dp_valid = false;
          if (gr < M && gc_pad < N) {
            float* ptr = Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad;
            float sum = *ptr;
            *ptr = 0.0f;
            float val = sum * __half2float(scales[gc_pad]);
            if (add_in != nullptr) val += __half2float(add_in[static_cast<size_t>(gr) * N + gc_pad]);
            if (clamp_scale > 0.0f) {
              if (val > 0.0f) { const float cv = clamp_scale * tanhf(val * inv_clamp_scale); val = cv * cv; }
              else { val = 0.0f; }
            }
            const __half vh = __float2half_rn(val);
            Y[static_cast<size_t>(gr) * N + gc_pad] = vh;
            if constexpr (DIRECT_PUSH) { esc_bits = dp_escape_u16(__half_as_ushort(vh)); dp_valid = true; }
          }
          if constexpr (DIRECT_PUSH) {
            dp_pack_and_push_warp_u16(esc_bits, dp_valid, gr, gc_pad, N, dp_tx1, dp_tx2, dp_tx3);
          }
        }
      } else if constexpr (HAS_AUX) {
        for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
          const int mr = e >> 6;
          const int nc = e & 63;
          const int gr = m_base + mr;
          const int gc_pad = nt0 * 32 + nc;
          const int aux_c = (n_blk - n_main_blks) * 64 + nc;
          if (gr < M && aux_c < N_aux) {
            float* ptr = Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad;
            float sum = *ptr;
            *ptr = 0.0f;
            Y_aux[static_cast<size_t>(gr) * N_aux + aux_c] = __float2half_rn(sum);
          }
        }
      }
    }
  }
}

template <int MB, int WK, int SK, int MIN_BLKS = 4, bool DIRECT_PUSH = false, bool HAS_AUX = false>
void launch_hmma_2n_fused(const __half* x, const uint8_t* w, const __half* sc,
                          const __half* add_in, __half* y, const __half* w_aux, __half* y_aux,
                          float* y_f32, int* counters, const Nv2DirectPush& dp,
                          int M, int N, int N_aux, int K, float cs, float inv_cs,
                          cudaStream_t stream) {
  const int n_blks = (N / 64) + (HAS_AUX ? ((N_aux + 63) / 64) : 0);
  dim3 grid(n_blks, (M + MB * 8 - 1) / (MB * 8), SK);
  w8_nb_2n_fused_kernel<MB, WK, SK, MIN_BLKS, DIRECT_PUSH, HAS_AUX><<<grid, WK * 32, 0, stream>>>(
      x, w, sc, add_in, y, w_aux, y_aux, y_f32, counters, dp, M, N, N_aux, K, cs, inv_cs);
}

// ============================================================================
// 8b. Fused K-Concat Dual-A W8A16 GEMM + DirectPush (MoE shared_w2 + up_proj!)
//     out[M, N] = x0[M, K0] @ w0[N, K0]^T + x1[M, K1] @ w1[N, K1]^T
//     Single launch, zero partials/atomics, DirectPush straight to NV2 peers!
// ============================================================================
template <int MB, int WK, int MIN_BLKS = 4>
__global__ void __launch_bounds__(WK * 32, MIN_BLKS)
w8_kconcat_dual_a_dp_kernel(
    const __half* __restrict__ X0, const uint8_t* __restrict__ W0_pack, const __half* __restrict__ S0, int K0,
    const __half* __restrict__ X1, const uint8_t* __restrict__ W1_pack, const __half* __restrict__ S1, int K1,
    __half* __restrict__ Y,
    Nv2DirectPush dp,
    int M, int N) {
  constexpr int M_TILE = MB * 8;
  constexpr int NTHREADS = WK * 32;
  const int nt = blockIdx.x;
  const int m_block = blockIdx.y;
  const int m_base = m_block * M_TILE;
  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ uint32_t s_dp_slot;
  if (tid == 0) s_dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;

  const int num_k16_0 = K0 >> 4;
  const int num_k16_1 = K1 >> 4;
  const uint8_t* W0_base = W0_pack + static_cast<size_t>(nt) * num_k16_0 * 512;
  const uint8_t* W1_base = W1_pack + static_cast<size_t>(nt) * num_k16_1 * 512;

  const __half* x0_ptrs[MB];
  const __half* x1_ptrs[MB];
  bool x_ok[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int mr = m_base + mb * 8 + r;
    x_ok[mb] = (mr < M);
    x0_ptrs[mb] = X0 + static_cast<size_t>(x_ok[mb] ? mr : 0) * K0;
    x1_ptrs[mb] = X1 + static_cast<size_t>(x_ok[mb] ? mr : 0) * K1;
  }

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  // Phase 1: X0 @ W0^T
  int k16 = wk;
  if (k16 < num_k16_0) {
    uint4 pw = __ldcs(reinterpret_cast<const uint4*>(W0_base + static_cast<size_t>(k16) * 512) + lane);
    for (; k16 < num_k16_0; k16 += WK) {
      const int nxt = k16 + WK;
      uint4 nw;
      if (nxt < num_k16_0) nw = __ldcs(reinterpret_cast<const uint4*>(W0_base + static_cast<size_t>(nxt) * 512) + lane);
      const int k_off = k16 << 4;
      uint32_t b[8];
      unpack_u8x4_mma(pw.x, b[0], b[1]); unpack_u8x4_mma(pw.y, b[2], b[3]);
      unpack_u8x4_mma(pw.z, b[4], b[5]); unpack_u8x4_mma(pw.w, b[6], b[7]);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x0_ptrs[mb] + k_off))     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x0_ptrs[mb] + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
        W8_HMMA_RC(c[mb], a01.x, a01.y, b[0], b[1]);
        W8_HMMA_RC(c[mb], a01.z, a01.w, b[2], b[3]);
        W8_HMMA_RC(c[mb], a23.x, a23.y, b[4], b[5]);
        W8_HMMA_RC(c[mb], a23.z, a23.w, b[6], b[7]);
      }
      pw = nw;
    }
  }

  __shared__ float sRed[WK][M_TILE][33];
  const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int c_row1 = c_row0 + 2;
  const int c_col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int gc_base = nt * 32 + c_col0;
  const float sc0_0 = __half2float(__ldg(S0 + gc_base + 0));
  const float sc0_1 = __half2float(__ldg(S0 + gc_base + 1));
  const float sc0_4 = __half2float(__ldg(S0 + gc_base + 4));
  const float sc0_5 = __half2float(__ldg(S0 + gc_base + 5));
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int ro = mb * 8;
    sRed[wk][ro + c_row0][c_col0 + 0] = c[mb][0] * sc0_0;
    sRed[wk][ro + c_row0][c_col0 + 1] = c[mb][1] * sc0_1;
    sRed[wk][ro + c_row1][c_col0 + 0] = c[mb][2] * sc0_0;
    sRed[wk][ro + c_row1][c_col0 + 1] = c[mb][3] * sc0_1;
    sRed[wk][ro + c_row0][c_col0 + 4] = c[mb][4] * sc0_4;
    sRed[wk][ro + c_row0][c_col0 + 5] = c[mb][5] * sc0_5;
    sRed[wk][ro + c_row1][c_col0 + 4] = c[mb][6] * sc0_4;
    sRed[wk][ro + c_row1][c_col0 + 5] = c[mb][7] * sc0_5;
  }

  // Phase 2: X1 @ W1^T
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  k16 = wk;
  if (k16 < num_k16_1) {
    uint4 pw = __ldcs(reinterpret_cast<const uint4*>(W1_base + static_cast<size_t>(k16) * 512) + lane);
    for (; k16 < num_k16_1; k16 += WK) {
      const int nxt = k16 + WK;
      uint4 nw;
      if (nxt < num_k16_1) nw = __ldcs(reinterpret_cast<const uint4*>(W1_base + static_cast<size_t>(nxt) * 512) + lane);
      const int k_off = k16 << 4;
      uint32_t b[8];
      unpack_u8x4_mma(pw.x, b[0], b[1]); unpack_u8x4_mma(pw.y, b[2], b[3]);
      unpack_u8x4_mma(pw.z, b[4], b[5]); unpack_u8x4_mma(pw.w, b[6], b[7]);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 a01 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x1_ptrs[mb] + k_off))     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 = x_ok[mb] ? __ldg(reinterpret_cast<const uint4*>(x1_ptrs[mb] + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
        W8_HMMA_RC(c[mb], a01.x, a01.y, b[0], b[1]);
        W8_HMMA_RC(c[mb], a01.z, a01.w, b[2], b[3]);
        W8_HMMA_RC(c[mb], a23.x, a23.y, b[4], b[5]);
        W8_HMMA_RC(c[mb], a23.z, a23.w, b[6], b[7]);
      }
      pw = nw;
    }
  }

  const float sc1_0 = __half2float(__ldg(S1 + gc_base + 0));
  const float sc1_1 = __half2float(__ldg(S1 + gc_base + 1));
  const float sc1_4 = __half2float(__ldg(S1 + gc_base + 4));
  const float sc1_5 = __half2float(__ldg(S1 + gc_base + 5));
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int ro = mb * 8;
    sRed[wk][ro + c_row0][c_col0 + 0] += c[mb][0] * sc1_0;
    sRed[wk][ro + c_row0][c_col0 + 1] += c[mb][1] * sc1_1;
    sRed[wk][ro + c_row1][c_col0 + 0] += c[mb][2] * sc1_0;
    sRed[wk][ro + c_row1][c_col0 + 1] += c[mb][3] * sc1_1;
    sRed[wk][ro + c_row0][c_col0 + 4] += c[mb][4] * sc1_4;
    sRed[wk][ro + c_row0][c_col0 + 5] += c[mb][5] * sc1_5;
    sRed[wk][ro + c_row1][c_col0 + 4] += c[mb][6] * sc1_4;
    sRed[wk][ro + c_row1][c_col0 + 5] += c[mb][7] * sc1_5;
  }
  __syncthreads();

  const size_t ep_off = static_cast<size_t>(s_dp_slot) * kDpEpochBytes;
  uint4* dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
  uint4* dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
  uint4* dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);

  constexpr int TILE_ELEMS = M_TILE * 32;
  for (int e = tid; e < TILE_ELEMS; e += NTHREADS) {
    const int mr = e >> 5;
    const int nc = e & 31;
    const int gr = m_base + mr;
    const int gc = nt * 32 + nc;
    const bool valid = (gr < M && gc < N);
    uint16_t esc_bits = 0u;
    if (valid) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += sRed[w][mr][nc];
      const __half vh = __float2half_rn(sum);
      Y[static_cast<size_t>(gr) * N + gc] = vh;
      esc_bits = dp_escape_u16(__half_as_ushort(vh));
    }
    dp_pack_and_push_warp_u16(esc_bits, valid, gr, gc, N, dp_tx1, dp_tx2, dp_tx3);
  }
}

// ============================================================================
// 8c. XOR-Swizzled SMEM-Staged Volta HMMA884 W8A16 GEMM (BM=64, BN=128, BK=64)
//     256 threads (2x4 warp grid), 24 KiB SMEM -> 2 CTAs/SM, 0 bank conflicts, 0 spills!
//     Accelerates M=33..128 (C=48..128) with zero HBM dequant round-trip + DirectPush!
// ============================================================================
__device__ __forceinline__ int swiz32_w8(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

template <bool DIRECT_PUSH>
__global__ void __launch_bounds__(256, 2)
w8_tiled_bm64_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    const __half* __restrict__ add_in,
    __half* __restrict__ Y,
    Nv2DirectPush dp,
    int M, int N, int K,
    float clamp_scale, float inv_clamp_scale) {
  union SmemBuf {
    struct {
      __align__(16) __half sA[2][64][32];
      __align__(16) __half sB[2][128][32];
    } tile;
    __align__(16) __half sOut[64][128];
  };
  __shared__ SmemBuf smem;
  __shared__ uint32_t s_dp_slot;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 64;
  const int n_base = bx * 128;

  if constexpr (DIRECT_PUSH) {
    if (tid == 0) s_dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;
  }

  const int num_k64 = K >> 6;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;

  // A-loader coordinates (256 threads = 32 rows x 8 uint4s = 64 halves; 2 passes for 64 rows!)
  const int a_r0 = tid >> 3;   // 0..31
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;  // 0..1
  const int a_k8 = a_xc & 3;   // 0..3
  const int a_sw0 = swiz32_w8(a_r0);
  const int a_sw1 = swiz32_w8(a_r0 + 32);
  const bool a_ok0 = (m_base + a_r0) < M;
  const bool a_ok1 = (m_base + a_r0 + 32) < M;
  const uint4* a_ptr0 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok0 ? (m_base + a_r0) : 0) * k_u4 + a_xc;
  const uint4* a_ptr1 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;

  // B-loader coordinates (8 warps: wt = warp>>1 in 0..3, kh = warp&1 in 0..1)
  const int b_wt = warp >> 1;
  const int b_kh = warp & 1;
  const int b_nt = bx * 4 + b_wt;
  const bool b_ok = (b_nt * 32) < N;
  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = b_wt * 32 + ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const uint8_t* b_base = b_ok ? (W_pack + static_cast<size_t>(b_nt) * num_k16 * 512) : nullptr;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  auto store_b_smem = [&](uint4 q0, uint4 q1) {
    __half* dst = &smem.tile.sB[b_kh][b_row_smem][0];
    if (b_ok) {
      uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
      unpack_u8x4_mma(q0.x, u0, u1); unpack_u8x4_mma(q0.y, u2, u3);
      unpack_u8x4_mma(q0.z, u4, u5); unpack_u8x4_mma(q0.w, u6, u7);
      *reinterpret_cast<uint4*>(dst + (0 ^ b_sw) * 8) = make_uint4(u0, u1, u2, u3);
      *reinterpret_cast<uint4*>(dst + (1 ^ b_sw) * 8) = make_uint4(u4, u5, u6, u7);
      unpack_u8x4_mma(q1.x, u0, u1); unpack_u8x4_mma(q1.y, u2, u3);
      unpack_u8x4_mma(q1.z, u4, u5); unpack_u8x4_mma(q1.w, u6, u7);
      *reinterpret_cast<uint4*>(dst + (2 ^ b_sw) * 8) = make_uint4(u0, u1, u2, u3);
      *reinterpret_cast<uint4*>(dst + (3 ^ b_sw) * 8) = make_uint4(u4, u5, u6, u7);
    } else {
      *reinterpret_cast<uint4*>(dst + (0 ^ b_sw) * 8) = z4;
      *reinterpret_cast<uint4*>(dst + (1 ^ b_sw) * 8) = z4;
      *reinterpret_cast<uint4*>(dst + (2 ^ b_sw) * 8) = z4;
      *reinterpret_cast<uint4*>(dst + (3 ^ b_sw) * 8) = z4;
    }
  };

  // Prologue load tile 0
  if (num_k64 > 0) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[a_kh][a_r0][(a_k8 ^ a_sw0) * 8])      = a_ok0 ? __ldg(a_ptr0) : z4;
    *reinterpret_cast<uint4*>(&smem.tile.sA[a_kh][a_r0 + 32][(a_k8 ^ a_sw1) * 8]) = a_ok1 ? __ldg(a_ptr1) : z4;
    uint4 pq0 = z4, pq1 = z4;
    if (b_ok) {
      const int k16_0 = b_kh * 2;
      pq0 = __ldcs(reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(k16_0) * 512) + lane);
      pq1 = __ldcs(reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(k16_0 + 1) * 512) + lane);
    }
    store_b_smem(pq0, pq1);
  }
  __syncthreads();

  float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};

  // Compute coordinates: 4 row-warps (wm=0..3, 16 rows each) x 2 col-warps (wn=0..1, 64 cols each)
  const int wn = warp >> 2;
  const int wm = warp & 3;
  const int m_r0 = wm * 16 + b_in_q;
  const int n_r0 = wn * 64 + ((lane >> 2) & 3) * 8 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b  = swiz32_w8(n_r0);

  uint4 pf_a0 = z4, pf_a1 = z4, pf_b0 = z4, pf_b1 = z4;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    if (has_next) {
      const size_t a_off = static_cast<size_t>(nks) * 8u;
      pf_a0 = a_ok0 ? __ldg(a_ptr0 + a_off) : z4;
      pf_a1 = a_ok1 ? __ldg(a_ptr1 + a_off) : z4;
      if (b_ok) {
        const int nk16 = nks * 4 + b_kh * 2;
        pf_b0 = __ldcs(reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(nk16) * 512) + lane);
        pf_b1 = __ldcs(reinterpret_cast<const uint4*>(b_base + static_cast<size_t>(nk16 + 1) * 512) + lane);
      }
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const uint4 bv0 = *reinterpret_cast<const uint4*>(&smem.tile.sB[h][n_r0][(k8 ^ sw_b) * 8]);
        const uint4 bv1 = *reinterpret_cast<const uint4*>(&smem.tile.sB[h][n_r0 + 32][(k8 ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[h][m_r0][(k8 ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[h][m_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
        W8_HMMA_RC(c00, av0.x, av0.y, bv0.x, bv0.y);
        W8_HMMA_RC(c01, av0.x, av0.y, bv1.x, bv1.y);
        W8_HMMA_RC(c10, av1.x, av1.y, bv0.x, bv0.y);
        W8_HMMA_RC(c11, av1.x, av1.y, bv1.x, bv1.y);
        W8_HMMA_RC(c00, av0.z, av0.w, bv0.z, bv0.w);
        W8_HMMA_RC(c01, av0.z, av0.w, bv1.z, bv1.w);
        W8_HMMA_RC(c10, av1.z, av1.w, bv0.z, bv0.w);
        W8_HMMA_RC(c11, av1.z, av1.w, bv1.z, bv1.w);
      }
    }

    if (has_next) {
      __syncthreads();
      *reinterpret_cast<uint4*>(&smem.tile.sA[a_kh][a_r0][(a_k8 ^ a_sw0) * 8])      = pf_a0;
      *reinterpret_cast<uint4*>(&smem.tile.sA[a_kh][a_r0 + 32][(a_k8 ^ a_sw1) * 8]) = pf_a1;
      store_b_smem(pf_b0, pf_b1);
      __syncthreads();
    }
  }

  // Epilogue: scale + optional ClampedReLU2/add_in -> stage into smem.sOut[64][128]
  __syncthreads();
  const int qp = (lane >> 2) & 3;
  const int r_e = ((lane & 16) >> 2) + (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = qp * 8 + (lane & 2);

  auto apply_act = [&](float v, int gr, int gc) -> __half {
    if (add_in != nullptr && gr < M && gc < N) {
      v += __half2float(add_in[static_cast<size_t>(gr) * N + gc]);
    }
    if (clamp_scale > 0.0f) {
      if (v > 0.0f) { const float cv = clamp_scale * tanhf(v * inv_clamp_scale); v = cv * cv; }
      else { v = 0.0f; }
    }
    return __float2half_rn(v);
  };

  auto stage_quad = [&](const float acc[8], int mr_off, int nc_off) {
    const int gc0 = n_base + nc_off + c32;
    if (gc0 >= N) return;
    const float sc0 = __half2float(__ldg(scales + gc0 + 0));
    const float sc1 = __half2float(__ldg(scales + gc0 + 1));
    const float sc4 = __half2float(__ldg(scales + gc0 + 4));
    const float sc5 = __half2float(__ldg(scales + gc0 + 5));
    const int re = mr_off + r_e;
    const int ro = mr_off + r_o;
    const int gre = m_base + re;
    const int gro = m_base + ro;
    *reinterpret_cast<__half2*>(&smem.sOut[re][nc_off + c32 + 0]) =
        __halves2half2(apply_act(acc[0] * sc0, gre, gc0 + 0), apply_act(acc[1] * sc1, gre, gc0 + 1));
    *reinterpret_cast<__half2*>(&smem.sOut[re][nc_off + c32 + 4]) =
        __halves2half2(apply_act(acc[4] * sc4, gre, gc0 + 4), apply_act(acc[5] * sc5, gre, gc0 + 5));
    *reinterpret_cast<__half2*>(&smem.sOut[ro][nc_off + c32 + 0]) =
        __halves2half2(apply_act(acc[2] * sc0, gro, gc0 + 0), apply_act(acc[3] * sc1, gro, gc0 + 1));
    *reinterpret_cast<__half2*>(&smem.sOut[ro][nc_off + c32 + 4]) =
        __halves2half2(apply_act(acc[6] * sc4, gro, gc0 + 4), apply_act(acc[7] * sc5, gro, gc0 + 5));
  };

  stage_quad(c00, wm * 16 + 0, wn * 64 + 0);
  stage_quad(c01, wm * 16 + 0, wn * 64 + 32);
  stage_quad(c10, wm * 16 + 8, wn * 64 + 0);
  stage_quad(c11, wm * 16 + 8, wn * 64 + 32);
  __syncthreads();

  uint4* dp_tx1 = nullptr;
  uint4* dp_tx2 = nullptr;
  uint4* dp_tx3 = nullptr;
  if constexpr (DIRECT_PUSH) {
    const size_t ep_off = static_cast<size_t>(s_dp_slot) * kDpEpochBytes;
    dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
    dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
    dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);
  }

  // Coalesced 128B uint4 writeout (+ DirectPush if enabled!): 64 * 16 = 1024 uint4s / 256 thr = 4 iters
  const int col_u4 = tid & 15;  // 0..15 (16 uint4s = 128 cols)
  const int row0   = tid >> 4;  // 0..15
  const int n_u4 = N >> 3;
  const int gc_u4 = (n_base >> 3) + col_u4;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int lr = row0 + it * 16;
    const int gr = m_base + lr;
    if (gr < M && gc_u4 < n_u4) {
      const uint4 v = *reinterpret_cast<const uint4*>(&smem.sOut[lr][col_u4 << 3]);
      const size_t pack = static_cast<size_t>(gr) * n_u4 + gc_u4;
      reinterpret_cast<uint4*>(Y)[pack] = v;
      if constexpr (DIRECT_PUSH) {
        dp_push_staggered_u4(dp_escape_u4(v), pack, (gc_u4 >> 2) + gr, dp_tx1, dp_tx2, dp_tx3);
      }
    }
  }
}

// ============================================================================
// 8c2. Double-Buffered XOR-Swizzled Volta HMMA884 W8A16 GEMM (BM=64, BN=32, BK=64)
//      128 thr (4 warps), 24 KiB SMEM -> 4 CTAs/SM @ 100% carveout, 0 spills,
//      1 __syncthreads()/BK=64, 1.0x W HBM2 read, optional Split-K + FP16 Aux + DirectPush!
// ============================================================================
template <bool DIRECT_PUSH, bool HAS_AUX, int SK>
__global__ void __launch_bounds__(128, 4)
w8_tiled_bm64_bn32_hmma_kernel(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W_pack,
    const __half* __restrict__ scales,
    const __half* __restrict__ add_in,
    __half* __restrict__ Y,
    const __half* __restrict__ W_aux_fp16,
    __half* __restrict__ Y_aux,
    float* __restrict__ Y_f32,
    int* __restrict__ counters,
    Nv2DirectPush dp,
    int M, int N, int N_aux, int K,
    float clamp_scale, float inv_clamp_scale) {
  union SmemBuf32DB {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B: [stage][kh][row][col]
      __align__(16) __half sB[2][2][32][32];  //  8,192 B: [stage][kh][row][col]
    } tile;
    __align__(16) float  sF32[64][32];        //  8,192 B
    __align__(16) __half sOut[64][32];        //  4,096 B
  };
  __shared__ SmemBuf32DB smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sk_cta = (SK > 1) ? static_cast<int>(blockIdx.z) : 0;
  const int n_main_blks = N >> 5;
  const bool is_aux = HAS_AUX && (bx >= n_main_blks);
  const int m_base = by * 64;
  const int n_base = bx * 32;
  const int aux_base = (bx - n_main_blks) * 32;

  uint32_t dp_slot = 0u;
  if constexpr (DIRECT_PUSH) {
    if (!is_aux) dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;
  }

  const int num_k64 = K >> 6;
  const int ks_0 = (SK > 1) ? ((num_k64 * sk_cta) / SK) : 0;
  const int ks_1 = (SK > 1) ? ((num_k64 * (sk_cta + 1)) / SK) : num_k64;
  const int num_k16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int a_r0 = tid >> 3;   // 0..15
  const int a_xc = tid & 7;    // 0..7
  const int a_kh = a_xc >> 2;  // 0..1
  const int a_k8 = a_xc & 3;   // 0..3
  const int a_sw = swiz32_w8(a_r0);
  const int a_col_off = (a_k8 ^ a_sw) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 16) < M;
  const bool a_ok2 = (m_base + a_r0 + 32) < M;
  const bool a_ok3 = (m_base + a_r0 + 48) < M;
  const uint4* a_ptr0 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
  const uint4* a_ptr1 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok1 ? (m_base + a_r0 + 16) : 0) * k_u4 + a_xc;
  const uint4* a_ptr2 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok2 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;
  const uint4* a_ptr3 = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(a_ok3 ? (m_base + a_r0 + 48) : 0) * k_u4 + a_xc;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_kh = warp >> 1;
  const int b_k8_base = (warp & 1) << 1;
  const uint8_t* b_pack_base = (!is_aux) ? (W_pack + static_cast<size_t>(bx) * num_k16 * 512) : nullptr;

  const bool aux_ok0 = is_aux && ((aux_base + a_r0) < N_aux);
  const bool aux_ok1 = is_aux && ((aux_base + a_r0 + 16) < N_aux);
  const uint4* b_aux_ptr0 = aux_ok0 ? (reinterpret_cast<const uint4*>(W_aux_fp16) + static_cast<size_t>(aux_base + a_r0) * k_u4 + a_xc) : nullptr;
  const uint4* b_aux_ptr1 = aux_ok1 ? (reinterpret_cast<const uint4*>(W_aux_fp16) + static_cast<size_t>(aux_base + a_r0 + 16) * k_u4 + a_xc) : nullptr;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 a2, uint4 a3, uint4 b0, uint4 b1) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 16][a_col_off]) = a1;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 32][a_col_off]) = a2;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 48][a_col_off]) = a3;
    if (!is_aux) {
      __half* dst = &smem.tile.sB[stg][b_kh][b_row_smem][0];
      uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
      unpack_u8x4_mma(b0.x, u0, u1); unpack_u8x4_mma(b0.y, u2, u3);
      unpack_u8x4_mma(b0.z, u4, u5); unpack_u8x4_mma(b0.w, u6, u7);
      *reinterpret_cast<uint4*>(dst + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u0, u1, u2, u3);
      *reinterpret_cast<uint4*>(dst + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u4, u5, u6, u7);
    } else if constexpr (HAS_AUX) {
      *reinterpret_cast<uint4*>(&smem.tile.sB[stg][a_kh][a_r0 + 0][a_col_off])  = b0;
      *reinterpret_cast<uint4*>(&smem.tile.sB[stg][a_kh][a_r0 + 16][a_col_off]) = b1;
    }
  };

  float c0[8] = {}, c1[8] = {};
  const int m_r0 = warp * 16 + b_in_q;
  const int n_r0 = b_row_smem;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b  = b_sw;

  if (ks_0 < ks_1) {
    if (!is_aux) {
      {
        const size_t a_off0 = static_cast<size_t>(ks_0) * 8u;
        const uint4 p_a0 = a_ok0 ? __ldg(a_ptr0 + a_off0) : z4;
        const uint4 p_a1 = a_ok1 ? __ldg(a_ptr1 + a_off0) : z4;
        const uint4 p_a2 = a_ok2 ? __ldg(a_ptr2 + a_off0) : z4;
        const uint4 p_a3 = a_ok3 ? __ldg(a_ptr3 + a_off0) : z4;
        const uint4 p_b0 = __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(ks_0 * 4 + warp) * 512) + lane);
        store_stage(0, p_a0, p_a1, p_a2, p_a3, p_b0, z4);
      }
      __syncthreads();
      int cur = 0;
#pragma unroll 1
      for (int ks = ks_0; ks < ks_1; ++ks) {
        const int nks = ks + 1;
        const bool has_next = (nks < ks_1);
        uint4 pf_a0 = z4, pf_a1 = z4, pf_a2 = z4, pf_a3 = z4, pf_b0 = z4;
        if (has_next) {
          const size_t a_off = static_cast<size_t>(nks) * 8u;
          pf_a0 = a_ok0 ? __ldg(a_ptr0 + a_off) : z4;
          pf_a1 = a_ok1 ? __ldg(a_ptr1 + a_off) : z4;
          pf_a2 = a_ok2 ? __ldg(a_ptr2 + a_off) : z4;
          pf_a3 = a_ok3 ? __ldg(a_ptr3 + a_off) : z4;
          pf_b0 = __ldcs(reinterpret_cast<const uint4*>(b_pack_base + static_cast<size_t>(nks * 4 + warp) * 512) + lane);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int k8 = 0; k8 < 4; ++k8) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][n_r0][(k8 ^ sw_b) * 8]);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(k8 ^ sw_a0) * 8]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
            W8_HMMA_RC(c0, av0.x, av0.y, bv.x, bv.y);
            W8_HMMA_RC(c1, av1.x, av1.y, bv.x, bv.y);
            W8_HMMA_RC(c0, av0.z, av0.w, bv.z, bv.w);
            W8_HMMA_RC(c1, av1.z, av1.w, bv.z, bv.w);
          }
        }
        if (has_next) {
          const int nxt = cur ^ 1;
          store_stage(nxt, pf_a0, pf_a1, pf_a2, pf_a3, pf_b0, z4);
          __syncthreads();
          cur = nxt;
        }
      }
    } else if constexpr (HAS_AUX) {
      {
        const size_t a_off0 = static_cast<size_t>(ks_0) * 8u;
        const uint4 p_a0 = a_ok0 ? __ldg(a_ptr0 + a_off0) : z4;
        const uint4 p_a1 = a_ok1 ? __ldg(a_ptr1 + a_off0) : z4;
        const uint4 p_a2 = a_ok2 ? __ldg(a_ptr2 + a_off0) : z4;
        const uint4 p_a3 = a_ok3 ? __ldg(a_ptr3 + a_off0) : z4;
        const uint4 p_b0 = aux_ok0 ? __ldcs(b_aux_ptr0 + a_off0) : z4;
        const uint4 p_b1 = aux_ok1 ? __ldcs(b_aux_ptr1 + a_off0) : z4;
        store_stage(0, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1);
      }
      __syncthreads();
      int cur = 0;
#pragma unroll 1
      for (int ks = ks_0; ks < ks_1; ++ks) {
        const int nks = ks + 1;
        const bool has_next = (nks < ks_1);
        uint4 pf_a0 = z4, pf_a1 = z4, pf_a2 = z4, pf_a3 = z4, pf_b0 = z4, pf_b1 = z4;
        if (has_next) {
          const size_t a_off = static_cast<size_t>(nks) * 8u;
          pf_a0 = a_ok0 ? __ldg(a_ptr0 + a_off) : z4;
          pf_a1 = a_ok1 ? __ldg(a_ptr1 + a_off) : z4;
          pf_a2 = a_ok2 ? __ldg(a_ptr2 + a_off) : z4;
          pf_a3 = a_ok3 ? __ldg(a_ptr3 + a_off) : z4;
          pf_b0 = aux_ok0 ? __ldcs(b_aux_ptr0 + a_off) : z4;
          pf_b1 = aux_ok1 ? __ldcs(b_aux_ptr1 + a_off) : z4;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int k8 = 0; k8 < 4; ++k8) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][n_r0][(k8 ^ sw_b) * 8]);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(k8 ^ sw_a0) * 8]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
            W8_HMMA_RC(c0, av0.x, av0.y, bv.x, bv.y);
            W8_HMMA_RC(c1, av1.x, av1.y, bv.x, bv.y);
            W8_HMMA_RC(c0, av0.z, av0.w, bv.z, bv.w);
            W8_HMMA_RC(c1, av1.z, av1.w, bv.z, bv.w);
          }
        }
        if (has_next) {
          const int nxt = cur ^ 1;
          store_stage(nxt, pf_a0, pf_a1, pf_a2, pf_a3, pf_b0, pf_b1);
          __syncthreads();
          cur = nxt;
        }
      }
    }
  }

  __syncthreads();
  const int qp = (lane >> 2) & 3;
  const int r_e = ((lane & 16) >> 2) + (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = qp * 8 + (lane & 2);

  auto apply_act = [&](float v, int gr, int gc) -> __half {
    if (add_in != nullptr && gr < M && gc < N) {
      v += __half2float(add_in[static_cast<size_t>(gr) * N + gc]);
    }
    if (clamp_scale > 0.0f) {
      if (v > 0.0f) { const float cv = clamp_scale * tanhf(v * inv_clamp_scale); v = cv * cv; }
      else { v = 0.0f; }
    }
    return __float2half_rn(v);
  };

  auto emit_main_sout = [&]() {
    uint4* dp_tx1 = nullptr;
    uint4* dp_tx2 = nullptr;
    uint4* dp_tx3 = nullptr;
    if constexpr (DIRECT_PUSH) {
      const size_t ep_off = static_cast<size_t>(dp_slot) * kDpEpochBytes;
      dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
      dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
      dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);
    }
    const int col_u4 = tid & 3;
    const int row0   = tid >> 2;  // 0..31
    const int n_u4 = N >> 3;
    const int gc_u4 = (n_base >> 3) + col_u4;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int lr = row0 + it * 32;
      const int gr = m_base + lr;
      if (gr < M && gc_u4 < n_u4) {
        const uint4 v = *reinterpret_cast<const uint4*>(&smem.sOut[lr][col_u4 << 3]);
        const size_t pack = static_cast<size_t>(gr) * n_u4 + gc_u4;
        reinterpret_cast<uint4*>(Y)[pack] = v;
        if constexpr (DIRECT_PUSH) {
          dp_push_staggered_u4(dp_escape_u4(v), pack, (gc_u4 >> 2) + gr, dp_tx1, dp_tx2, dp_tx3);
        }
      }
    }
  };

  if constexpr (SK == 1) {
    if (!is_aux) {
      const int gc0 = n_base + c32;
      const float sc0 = __half2float(__ldg(scales + gc0 + 0));
      const float sc1 = __half2float(__ldg(scales + gc0 + 1));
      const float sc4 = __half2float(__ldg(scales + gc0 + 4));
      const float sc5 = __half2float(__ldg(scales + gc0 + 5));
      auto stage_m = [&](const float acc[8], int mr_off) {
        const int re = mr_off + r_e;
        const int ro = mr_off + r_o;
        const int gre = m_base + re;
        const int gro = m_base + ro;
        *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 0]) =
            __halves2half2(apply_act(acc[0] * sc0, gre, gc0 + 0), apply_act(acc[1] * sc1, gre, gc0 + 1));
        *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 4]) =
            __halves2half2(apply_act(acc[4] * sc4, gre, gc0 + 4), apply_act(acc[5] * sc5, gre, gc0 + 5));
        *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 0]) =
            __halves2half2(apply_act(acc[2] * sc0, gro, gc0 + 0), apply_act(acc[3] * sc1, gro, gc0 + 1));
        *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 4]) =
            __halves2half2(apply_act(acc[6] * sc4, gro, gc0 + 4), apply_act(acc[7] * sc5, gro, gc0 + 5));
      };
      stage_m(c0, warp * 16 + 0);
      stage_m(c1, warp * 16 + 8);
      __syncthreads();
      emit_main_sout();
    } else if constexpr (HAS_AUX) {
      auto stage_aux = [&](const float acc[8], int mr_off) {
        const int re = mr_off + r_e;
        const int ro = mr_off + r_o;
        *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 0]) = __floats2half2_rn(acc[0], acc[1]);
        *reinterpret_cast<__half2*>(&smem.sOut[re][c32 + 4]) = __floats2half2_rn(acc[4], acc[5]);
        *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 0]) = __floats2half2_rn(acc[2], acc[3]);
        *reinterpret_cast<__half2*>(&smem.sOut[ro][c32 + 4]) = __floats2half2_rn(acc[6], acc[7]);
      };
      stage_aux(c0, warp * 16 + 0);
      stage_aux(c1, warp * 16 + 8);
      __syncthreads();
      if ((N_aux & 3) == 0) {
        const int col_u2 = tid & 7;
        const int row0   = tid >> 3;
        const int ac = aux_base + (col_u2 << 2);
        if (ac < N_aux) {
#pragma unroll
          for (int it = 0; it < 4; ++it) {
            const int lr = row0 + it * 16;
            const int gr = m_base + lr;
            if (gr < M) {
              *reinterpret_cast<uint2*>(Y_aux + static_cast<size_t>(gr) * N_aux + ac) =
                  *reinterpret_cast<const uint2*>(&smem.sOut[lr][col_u2 << 2]);
            }
          }
        }
      } else {
        const int col = tid & 31;
        const int row0 = tid >> 5;
        const int ac = aux_base + col;
        if (ac < N_aux) {
          for (int it = 0; it < 16; ++it) {
            const int lr = row0 + it * 4;
            const int gr = m_base + lr;
            if (gr < M) Y_aux[static_cast<size_t>(gr) * N_aux + ac] = smem.sOut[lr][col];
          }
        }
      }
    }
  } else {
    // Split-K > 1: stage FP32 into smem.sF32[64][32], coalesced atomicAdd to Y_f32, last CTA writes out!
    auto stage_f32 = [&](const float acc[8], int mr_off) {
      const int re = mr_off + r_e;
      const int ro = mr_off + r_o;
      *reinterpret_cast<float2*>(&smem.sF32[re][c32 + 0]) = make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&smem.sF32[re][c32 + 4]) = make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&smem.sF32[ro][c32 + 0]) = make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&smem.sF32[ro][c32 + 4]) = make_float2(acc[6], acc[7]);
    };
    stage_f32(c0, warp * 16 + 0);
    stage_f32(c1, warp * 16 + 8);
    __syncthreads();

    const int stride_f32 = static_cast<int>(gridDim.x) * 32;
    const int lc = tid & 31;
    const int row0 = tid >> 5;  // 0..3
    const int gc_pad = n_base + lc;
    const bool col_ok = (!is_aux) ? (gc_pad < N) : ((aux_base + lc) < N_aux);
    if (col_ok) {
#pragma unroll
      for (int it = 0; it < 16; ++it) {
        const int lr = row0 + it * 4;
        const int gr = m_base + lr;
        if (gr < M) {
          atomicAdd(Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad, smem.sF32[lr][lc]);
        }
      }
    }
    __threadfence();
    __syncthreads();
    const int tile_id = by * static_cast<int>(gridDim.x) + bx;
    int* const s_done_ptr = reinterpret_cast<int*>(&smem.sF32[0][0]);
    if (tid == 0) *s_done_ptr = atomicAdd(counters + tile_id, 1);
    __syncthreads();
    const int done = *s_done_ptr;
    __syncthreads();
    if (done == SK - 1) {
      if (tid == 0) counters[tile_id] = 0;
      if (!is_aux) {
        const float sc = (gc_pad < N) ? __half2float(__ldg(scales + gc_pad)) : 0.0f;
        // Write final FP16 into smem.sOut[64][32] (note: sOut overlaps sF32, so read Y_f32 -> write sOut after sync!)
        if (gc_pad < N) {
#pragma unroll
          for (int it = 0; it < 16; ++it) {
            const int lr = row0 + it * 4;
            const int gr = m_base + lr;
            if (gr < M) {
              float* ptr = Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad;
              const float sum = *ptr;
              *ptr = 0.0f;
              smem.sOut[lr][lc] = apply_act(sum * sc, gr, gc_pad);
            }
          }
        }
        __syncthreads();
        emit_main_sout();
      } else if constexpr (HAS_AUX) {
        const int ac = aux_base + lc;
        if (ac < N_aux) {
#pragma unroll
          for (int it = 0; it < 16; ++it) {
            const int lr = row0 + it * 4;
            const int gr = m_base + lr;
            if (gr < M) {
              float* ptr = Y_f32 + static_cast<size_t>(gr) * stride_f32 + gc_pad;
              const float sum = *ptr;
              *ptr = 0.0f;
              Y_aux[static_cast<size_t>(gr) * N_aux + ac] = __float2half_rn(sum);
            }
          }
        }
      }
    }
  }
}

template <bool DIRECT_PUSH, bool HAS_AUX, int SK>
void launch_w8_bm64_bn32(
    const __half* x, const uint8_t* w, const __half* sc, const __half* add_in, __half* y,
    const __half* w_aux, __half* y_aux, float* y_f32, int* counters, const Nv2DirectPush& dp,
    int M, int N, int N_aux, int K, float cs, float inv_cs, cudaStream_t stream) {
  static bool carveout_set[8] = {false};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !carveout_set[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<DIRECT_PUSH, HAS_AUX, SK>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_set[dev] = true;
    }
  }
  const int n_blks = (N >> 5) + (HAS_AUX ? ((N_aux + 31) >> 5) : 0);
  dim3 grid(n_blks, (M + 63) / 64, SK);
  w8_tiled_bm64_bn32_hmma_kernel<DIRECT_PUSH, HAS_AUX, SK><<<grid, 128, 0, stream>>>(
      x, w, sc, add_in, y, w_aux, y_aux, y_f32, counters, dp, M, N, N_aux, K, cs, inv_cs);
}

// ============================================================================
// 8c3. 100% Bit-Exact FP16 LM-Head GEMM (BM=64, BN=64, BK=64, 256 thr, 3 CTAs/SM)
//      128B/row coalesced __ldcs W loads + XOR-swizzled double-buffered SMEM (32 KiB)
//      Beats all cuBLAS/cuBLASLt algos on SM70 for M=17..64, N=65536 (0.78ms vs 1.38ms)!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
fp16_lm_head_bm64_bn64_bk64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N, int K) {
  union Buf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][64][32];  // 16,384 B
    } t;
    __align__(16) __half sOut[64][64];        //  8,192 B
  };
  __shared__ Buf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 -> M rows [wm*16 .. wm*16+15]
  const int wn = warp & 1;   // 0..1 -> N cols [wn*32 .. wn*32+31]
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int k_u4 = K >> 3;
  const int num_k64 = K >> 6;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int r0 = tid >> 3;   // 0..31
  const int xc = tid & 7;    // 0..7 (8 threads x 16B = 128B coalesced per row!)
  const int kh = xc >> 2;    // 0..1
  const int k8 = xc & 3;     // 0..3
  const int col_off0 = (k8 ^ swiz32_w8(r0)) * 8;
  const int col_off1 = (k8 ^ swiz32_w8(r0 + 32)) * 8;

  const bool a_ok0 = (m_base + r0)      < M;
  const bool a_ok1 = (m_base + r0 + 32) < M;
  const bool b_ok0 = (n_base + r0)      < N;
  const bool b_ok1 = (n_base + r0 + 32) < N;
  const uint4* const X4 = reinterpret_cast<const uint4*>(X);
  const uint4* const W4 = reinterpret_cast<const uint4*>(W);
  const size_t a_row0 = static_cast<size_t>(a_ok0 ? (m_base + r0)      : 0) * k_u4 + xc;
  const size_t a_row1 = static_cast<size_t>(a_ok1 ? (m_base + r0 + 32) : 0) * k_u4 + xc;
  const size_t b_row0 = static_cast<size_t>(b_ok0 ? (n_base + r0)      : 0) * k_u4 + xc;
  const size_t b_row1 = static_cast<size_t>(b_ok1 ? (n_base + r0 + 32) : 0) * k_u4 + xc;

  auto st_stage = [&](int s, uint4 a0, uint4 a1, uint4 b0, uint4 b1) {
    *reinterpret_cast<uint4*>(&smem.t.sA[s][kh][r0][col_off0])      = a0;
    *reinterpret_cast<uint4*>(&smem.t.sA[s][kh][r0 + 32][col_off1]) = a1;
    *reinterpret_cast<uint4*>(&smem.t.sB[s][kh][r0][col_off0])      = b0;
    *reinterpret_cast<uint4*>(&smem.t.sB[s][kh][r0 + 32][col_off1]) = b1;
  };

  float c0[8] = {}, c1[8] = {};
  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int m_r0 = wm * 16 + b_in_q;
  const int n_r0 = wn * 32 + ((lane >> 2) & 3) * 8 + b_in_q;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b  = swiz32_w8(n_r0);

  st_stage(0, a_ok0 ? __ldg(X4 + a_row0) : z4, a_ok1 ? __ldg(X4 + a_row1) : z4,
              b_ok0 ? __ldcs(W4 + b_row0) : z4, b_ok1 ? __ldcs(W4 + b_row1) : z4);
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    uint4 pa0 = z4, pa1 = z4, pb0 = z4, pb1 = z4;
    if (has_next) {
      const size_t o = static_cast<size_t>(nks) * 8u;
      pa0 = a_ok0 ? __ldg(X4 + a_row0 + o) : z4;
      pa1 = a_ok1 ? __ldg(X4 + a_row1 + o) : z4;
      pb0 = b_ok0 ? __ldcs(W4 + b_row0 + o) : z4;
      pb1 = b_ok1 ? __ldcs(W4 + b_row1 + o) : z4;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.t.sB[cur][h][n_r0][(kk ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0][(kk ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.t.sA[cur][h][m_r0 + 8][(kk ^ (sw_a0 ^ 2)) * 8]);
        W8_HMMA_RC(c0, av0.x, av0.y, bv.x, bv.y);
        W8_HMMA_RC(c1, av1.x, av1.y, bv.x, bv.y);
        W8_HMMA_RC(c0, av0.z, av0.w, bv.z, bv.w);
        W8_HMMA_RC(c1, av1.z, av1.w, bv.z, bv.w);
      }
    }
    if (has_next) {
      const int nxt = cur ^ 1;
      st_stage(nxt, pa0, pa1, pb0, pb1);
      __syncthreads();
      cur = nxt;
    }
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r_e = ((lane & 16) >> 2) + (lane & 1);
  const int r_o = r_e + 2;
  const int c32 = wn * 32 + qp * 8 + (lane & 2);
  auto st_m = [&](const float acc[8], int mr) {
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_e][c32 + 0]) = __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_e][c32 + 4]) = __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_o][c32 + 0]) = __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_o][c32 + 4]) = __floats2half2_rn(acc[6], acc[7]);
  };
  st_m(c0, wm * 16 + 0);
  st_m(c1, wm * 16 + 8);
  __syncthreads();

  const int col_u4 = tid & 7;
  const int row0   = tid >> 3;
  const int n_u4 = N >> 3;
  const int gc_u4 = (n_base >> 3) + col_u4;
  if (gc_u4 < n_u4) {
    if (m_base + row0 < M) {
      reinterpret_cast<uint4*>(Y)[static_cast<size_t>(m_base + row0) * n_u4 + gc_u4] =
          *reinterpret_cast<const uint4*>(&smem.sOut[row0][col_u4 << 3]);
    }
    if (m_base + row0 + 32 < M) {
      reinterpret_cast<uint4*>(Y)[static_cast<size_t>(m_base + row0 + 32) * n_u4 + gc_u4] =
          *reinterpret_cast<const uint4*>(&smem.sOut[row0 + 32][col_u4 << 3]);
    }
  }
}

// ============================================================================
// 8c4. Fused BM=64 BN=32 BK=64 K-Concat W8A16 GEMM + DirectPush (M = 33..64)
//      Fuses MoE shared_w2 (K0=1024) + up_proj (K1=192) + NV2 DirectPush into 1 launch!
//      128 thr, 24 KiB SMEM -> 4 CTAs/SM @ 100% carveout, 0 spills, 0 tmp HBM2 bounce!
// ============================================================================
template <bool DIRECT_PUSH>
__global__ void __launch_bounds__(128, 4)
w8_kconcat_bm64_bn32_dp_kernel(
    const __half* __restrict__ X0, const uint8_t* __restrict__ W0_pack, const __half* __restrict__ S0, int K0,
    const __half* __restrict__ X1, const uint8_t* __restrict__ W1_pack, const __half* __restrict__ S1, int K1,
    __half* __restrict__ Y, Nv2DirectPush dp, int M, int N) {
  union Buf {
    struct {
      __align__(16) __half sA[2][2][64][32];  // 16,384 B
      __align__(16) __half sB[2][2][32][32];  //  8,192 B
    } tile;
    __align__(16) __half sOut[64][32];        //  4,096 B
  };
  __shared__ Buf smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int m_base = by * 64;
  const int n_base = bx * 32;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int a_r0 = tid >> 3;
  const int a_xc = tid & 7;
  const int a_kh = a_xc >> 2;
  const int a_k8 = a_xc & 3;
  const int a_col_off = (a_k8 ^ swiz32_w8(a_r0)) * 8;
  const bool a_ok0 = (m_base + a_r0 + 0)  < M;
  const bool a_ok1 = (m_base + a_r0 + 16) < M;
  const bool a_ok2 = (m_base + a_r0 + 32) < M;
  const bool a_ok3 = (m_base + a_r0 + 48) < M;

  const int b_in_q = (lane & 3) | ((lane & 16) >> 2);
  const int b_row_smem = ((lane >> 2) & 3) * 8 + b_in_q;
  const int b_sw = swiz32_w8(b_row_smem);
  const int b_kh = warp >> 1;
  const int b_k8_base = (warp & 1) << 1;

  auto store_stage = [&](int stg, uint4 a0, uint4 a1, uint4 a2, uint4 a3, uint4 b0) {
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 0][a_col_off])  = a0;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 16][a_col_off]) = a1;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 32][a_col_off]) = a2;
    *reinterpret_cast<uint4*>(&smem.tile.sA[stg][a_kh][a_r0 + 48][a_col_off]) = a3;
    __half* dst = &smem.tile.sB[stg][b_kh][b_row_smem][0];
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    unpack_u8x4_mma(b0.x, u0, u1); unpack_u8x4_mma(b0.y, u2, u3);
    unpack_u8x4_mma(b0.z, u4, u5); unpack_u8x4_mma(b0.w, u6, u7);
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 0) ^ b_sw) * 8) = make_uint4(u0, u1, u2, u3);
    *reinterpret_cast<uint4*>(dst + ((b_k8_base + 1) ^ b_sw) * 8) = make_uint4(u4, u5, u6, u7);
  };

  const int m_r0 = warp * 16 + b_in_q;
  const int n_r0 = b_row_smem;
  const int sw_a0 = swiz32_w8(m_r0);
  const int sw_b = b_sw;

  auto run_leg = [&](const __half* X, const uint8_t* Wp, int K, float c0[8], float c1[8]) {
    const int num_k64 = K >> 6;
    const int num_k16 = K >> 4;
    const int k_u4 = K >> 3;
    const uint4* const X4 = reinterpret_cast<const uint4*>(X);
    const int r0_off = (a_ok0 ? (m_base + a_r0 + 0)  : 0) * k_u4 + a_xc;
    const int r1_off = (a_ok1 ? (m_base + a_r0 + 16) : 0) * k_u4 + a_xc;
    const int r2_off = (a_ok2 ? (m_base + a_r0 + 32) : 0) * k_u4 + a_xc;
    const int r3_off = (a_ok3 ? (m_base + a_r0 + 48) : 0) * k_u4 + a_xc;
    const uint8_t* const bp = Wp + static_cast<size_t>(bx) * num_k16 * 512;

    store_stage(0, a_ok0 ? __ldg(X4 + r0_off) : z4, a_ok1 ? __ldg(X4 + r1_off) : z4,
                a_ok2 ? __ldg(X4 + r2_off) : z4, a_ok3 ? __ldg(X4 + r3_off) : z4,
                __ldcs(reinterpret_cast<const uint4*>(bp + static_cast<size_t>(warp) * 512) + lane));
    __syncthreads();
    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < num_k64; ++ks) {
      const int nks = ks + 1;
      const bool has_next = (nks < num_k64);
      uint4 pa0 = z4, pa1 = z4, pa2 = z4, pa3 = z4, pb0 = z4;
      if (has_next) {
        const int o = nks * 8;
        pa0 = a_ok0 ? __ldg(X4 + r0_off + o) : z4;
        pa1 = a_ok1 ? __ldg(X4 + r1_off + o) : z4;
        pa2 = a_ok2 ? __ldg(X4 + r2_off + o) : z4;
        pa3 = a_ok3 ? __ldg(X4 + r3_off + o) : z4;
        pb0 = __ldcs(reinterpret_cast<const uint4*>(bp + static_cast<size_t>(nks * 4 + warp) * 512) + lane);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
          const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.tile.sB[cur][h][n_r0][(k8 ^ sw_b) * 8]);
          const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0][(k8 ^ sw_a0) * 8]);
          const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.tile.sA[cur][h][m_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
          W8_HMMA_RC(c0, av0.x, av0.y, bv.x, bv.y);
          W8_HMMA_RC(c1, av1.x, av1.y, bv.x, bv.y);
          W8_HMMA_RC(c0, av0.z, av0.w, bv.z, bv.w);
          W8_HMMA_RC(c1, av1.z, av1.w, bv.z, bv.w);
        }
      }
      if (has_next) {
        const int nxt = cur ^ 1;
        store_stage(nxt, pa0, pa1, pa2, pa3, pb0);
        __syncthreads();
        cur = nxt;
      }
    }
  };

  float c0[8] = {}, c1[8] = {};
  run_leg(X0, W0_pack, K0, c0, c1);
  const int qp = (lane >> 2) & 3;
  const int c32 = qp * 8 + (lane & 2);
  const int gc0 = n_base + c32;
  const float s0_0 = __half2float(__ldg(S0 + gc0 + 0));
  const float s0_1 = __half2float(__ldg(S0 + gc0 + 1));
  const float s0_4 = __half2float(__ldg(S0 + gc0 + 4));
  const float s0_5 = __half2float(__ldg(S0 + gc0 + 5));
  auto scale_acc = [](float a[8], float x0, float x1, float x4, float x5) {
    a[0] *= x0; a[1] *= x1; a[2] *= x0; a[3] *= x1;
    a[4] *= x4; a[5] *= x5; a[6] *= x4; a[7] *= x5;
  };
  scale_acc(c0, s0_0, s0_1, s0_4, s0_5);
  scale_acc(c1, s0_0, s0_1, s0_4, s0_5);

  __syncthreads();
  float d0[8] = {}, d1[8] = {};
  run_leg(X1, W1_pack, K1, d0, d1);
  const float s1_0 = __half2float(__ldg(S1 + gc0 + 0));
  const float s1_1 = __half2float(__ldg(S1 + gc0 + 1));
  const float s1_4 = __half2float(__ldg(S1 + gc0 + 4));
  const float s1_5 = __half2float(__ldg(S1 + gc0 + 5));
  auto add_scaled = [](float a[8], const float b[8], float x0, float x1, float x4, float x5) {
    a[0] = fmaf(b[0], x0, a[0]); a[1] = fmaf(b[1], x1, a[1]);
    a[2] = fmaf(b[2], x0, a[2]); a[3] = fmaf(b[3], x1, a[3]);
    a[4] = fmaf(b[4], x4, a[4]); a[5] = fmaf(b[5], x5, a[5]);
    a[6] = fmaf(b[6], x4, a[6]); a[7] = fmaf(b[7], x5, a[7]);
  };
  add_scaled(c0, d0, s1_0, s1_1, s1_4, s1_5);
  add_scaled(c1, d1, s1_0, s1_1, s1_4, s1_5);

  __syncthreads();
  const int r_e = ((lane & 16) >> 2) + (lane & 1);
  const int r_o = r_e + 2;
  auto st_m = [&](const float acc[8], int mr) {
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_e][c32 + 0]) = __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_e][c32 + 4]) = __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_o][c32 + 0]) = __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(&smem.sOut[mr + r_o][c32 + 4]) = __floats2half2_rn(acc[6], acc[7]);
  };
  st_m(c0, warp * 16 + 0);
  st_m(c1, warp * 16 + 8);
  __syncthreads();

  uint4* dp_tx1 = nullptr; uint4* dp_tx2 = nullptr; uint4* dp_tx3 = nullptr;
  if constexpr (DIRECT_PUSH) {
    const uint32_t dp_slot = (dp_ld_cv_u32(dp.push_gen) + 1u) & 3u;
    const size_t ep_off = static_cast<size_t>(dp_slot) * kDpEpochBytes;
    dp_tx1 = reinterpret_cast<uint4*>(dp.tx1 + ep_off);
    dp_tx2 = reinterpret_cast<uint4*>(dp.tx2 + ep_off);
    dp_tx3 = reinterpret_cast<uint4*>(dp.tx3 + ep_off);
  }
  const int col_u4 = tid & 3;
  const int row0 = tid >> 2;
  const int n_u4 = N >> 3;
  const int gc_u4 = (n_base >> 3) + col_u4;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int lr = row0 + it * 32;
    const int gr = m_base + lr;
    if (gr < M && gc_u4 < n_u4) {
      const uint4 v = *reinterpret_cast<const uint4*>(&smem.sOut[lr][col_u4 << 3]);
      const size_t pack = static_cast<size_t>(gr) * n_u4 + gc_u4;
      reinterpret_cast<uint4*>(Y)[pack] = v;
      if constexpr (DIRECT_PUSH) {
        dp_push_staggered_u4(dp_escape_u4(v), pack, (gc_u4 >> 2) + gr, dp_tx1, dp_tx2, dp_tx3);
      }
    }
  }
}

// ============================================================================
// 8d. On-The-Fly LayerNorm(K=3072) + FP16 HMMA884 GEMM (M<=16, TileCols=16)
//     Fuses DSA layernorm_f16 + idx_wq_b[512, 3072] into 1 launch (zero q_ln HBM!)
// ============================================================================
template <int MB>
__global__ void __launch_bounds__(256, 3)
layernorm_fp16_hmma_m16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N, int K, float eps) {
  constexpr int M_TILE = MB * 8;
  __shared__ float s_mean[M_TILE];
  __shared__ float s_inv_std[M_TILE];
  __shared__ float s_part[16][M_TILE * 16];  // 16 sub-warps x (8 or 16) x 16 = 8..16 KiB

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int n_base = static_cast<int>(blockIdx.x) * 16;
  const int k_u4 = K >> 3;

  // Step 1: Compute per-row mean & inv_std (1 warp per row; MB=2 loops 2 rows per warp)
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int lr = mb * 8 + warp;
    const int gr = m_base + lr;
    if (gr < M) {
      const uint4* xrow = reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * K);
      float s1 = 0.0f, s2 = 0.0f;
      for (int i = lane; i < k_u4; i += 32) {
        const uint4 v = __ldg(xrow + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        s1 += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
        s2 = fmaf(f3.y, f3.y, fmaf(f3.x, f3.x, fmaf(f2.y, f2.y, fmaf(f2.x, f2.x,
             fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, fmaf(f0.x, f0.x, s2))))))));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
        s2 += __shfl_xor_sync(0xffffffffu, s2, off);
      }
      if (lane == 0) {
        const float mean = s1 / static_cast<float>(K);
        const float var = fmaxf(s2 / static_cast<float>(K) - mean * mean, 0.0f);
        s_mean[lr] = mean;
        s_inv_std[lr] = rsqrtf(var + eps);
      }
    } else if (lane == 0) {
      s_mean[lr] = 0.0f;
      s_inv_std[lr] = 0.0f;
    }
  }
  __syncthreads();

  // Step 2: 8 warps x 2 sub-warps = 16 K-splits over TileCols=16 (quad 0..1 = split 0, quad 2..3 = split 1)
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);  // 0..15
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int w_col = n_base + (quad & 1) * 8 + in_q;
  const bool w_ok = (w_col < N);
  const __half* w_row = W + static_cast<size_t>(w_ok ? w_col : 0) * K;

  const int num_k16 = K >> 4;
  const int g_begin = (num_k16 * split) / 16;
  const int g_end   = (num_k16 * (split + 1)) / 16;

  float c[MB][8];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mb][i] = 0.0f;

  auto ln_u4 = [](uint4 vx, uint4 vg, uint4 vb, float mean, float inv_s) -> uint4 {
    auto norm2 = [&](uint32_t xw, uint32_t gw, uint32_t bw) -> uint32_t {
      const float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&xw));
      const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gw));
      const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&bw));
      const __half2 h = __floats2half2_rn(fmaf((fx.x - mean) * inv_s, fg.x, fb.x),
                                          fmaf((fx.y - mean) * inv_s, fg.y, fb.y));
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    return make_uint4(norm2(vx.x, vg.x, vb.x), norm2(vx.y, vg.y, vb.y),
                      norm2(vx.z, vg.z, vb.z), norm2(vx.w, vg.w, vb.w));
  };

  for (int g = g_begin; g < g_end; ++g) {
    const int k_off = g << 4;
    const uint4 wa = w_ok ? __ldcs(reinterpret_cast<const uint4*>(w_row + k_off))     : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wb = w_ok ? __ldcs(reinterpret_cast<const uint4*>(w_row + k_off + 8)) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ga = __ldg(reinterpret_cast<const uint4*>(gamma + k_off));
    const uint4 gb = __ldg(reinterpret_cast<const uint4*>(gamma + k_off + 8));
    const uint4 ba = __ldg(reinterpret_cast<const uint4*>(beta + k_off));
    const uint4 bb = __ldg(reinterpret_cast<const uint4*>(beta + k_off + 8));
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int lr = mb * 8 + in_q;
      const int gr = m_base + lr;
      uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a23 = make_uint4(0u, 0u, 0u, 0u);
      if (gr < M) {
        const float mu = s_mean[lr];
        const float is = s_inv_std[lr];
        a01 = ln_u4(__ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * K + k_off)),     ga, ba, mu, is);
        a23 = ln_u4(__ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * K + k_off + 8)), gb, bb, mu, is);
      }
      W8_HMMA_RC(c[mb], a01.x, a01.y, wa.x, wa.y);
      W8_HMMA_RC(c[mb], a01.z, a01.w, wa.z, wa.w);
      W8_HMMA_RC(c[mb], a23.x, a23.y, wb.x, wb.y);
      W8_HMMA_RC(c[mb], a23.z, a23.w, wb.z, wb.w);
    }
  }

  const int c_row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int c_row1 = c_row0 + 2;
  const int c_col0 = (quad & 1) * 8 + (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int ro = mb * 8;
    s_part[split][(ro + c_row0) * 16 + c_col0 + 0] = c[mb][0];
    s_part[split][(ro + c_row0) * 16 + c_col0 + 1] = c[mb][1];
    s_part[split][(ro + c_row1) * 16 + c_col0 + 0] = c[mb][2];
    s_part[split][(ro + c_row1) * 16 + c_col0 + 1] = c[mb][3];
    s_part[split][(ro + c_row0) * 16 + c_col0 + 4] = c[mb][4];
    s_part[split][(ro + c_row0) * 16 + c_col0 + 5] = c[mb][5];
    s_part[split][(ro + c_row1) * 16 + c_col0 + 4] = c[mb][6];
    s_part[split][(ro + c_row1) * 16 + c_col0 + 5] = c[mb][7];
  }
  __syncthreads();

  constexpr int TOTAL = M_TILE * 16;
  for (int e = tid; e < TOTAL; e += 256) {
    const int lr = e >> 4;
    const int nc = e & 15;
    const int gr = m_base + lr;
    const int gc = n_base + nc;
    if (gr < M && gc < N) {
      float sum = 0.0f;
#pragma unroll
      for (int s = 0; s < 16; ++s) sum += s_part[s][e];
      Y[static_cast<size_t>(gr) * N + gc] = __float2half_rn(sum);
    }
  }
}



// Online FP16 -> symmetric per-row uint8 (+128) quantization kernel (1 block/row, 256 threads)
__global__ void __launch_bounds__(256, 4)
quantize_row_w8_kernel(const __half* __restrict__ w_fp16,
                       uint8_t* __restrict__ w_u8,
                       __half* __restrict__ scales,
                       int N, int K) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const int tid = threadIdx.x;
  const __half* rptr = w_fp16 + static_cast<size_t>(row) * K;
  float amax = 0.0f;
  for (int k = tid; k < K; k += 256) {
    amax = fmaxf(amax, fabsf(__half2float(rptr[k])));
  }
  // Warp + block max reduce
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = amax;
  __syncthreads();
  if (tid < 8) {
    float v = sm[tid];
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xff, v, off));
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float scale = fmaxf(sm[0] / 127.0f, 1e-6f);
  const __half scale_h = __float2half_rn(scale);
  const float inv_s = 1.0f / __half2float(scale_h);
  if (tid == 0) scales[row] = scale_h;
  uint8_t* dptr = w_u8 + static_cast<size_t>(row) * K;
  for (int k = tid; k < K; k += 256) {
    float q = rintf(__half2float(rptr[k]) * inv_s);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    dptr[k] = static_cast<uint8_t>(static_cast<int>(q) + 128);
  }
}

__global__ void __launch_bounds__(256, 4)
w8_clamped_relu2_inplace_kernel(__half* __restrict__ x, int64_t n, float cs, float inv_cs) {
  auto act = [&](float v) -> float {
    if (v > 0.0f) {
      float c = cs * tanhf(v * inv_cs);
      return c * c;
    }
    return 0.0f;
  };
  const int64_t n_u4 = n >> 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_u4) {
    uint4 u = reinterpret_cast<const uint4*>(x)[idx];
    auto proc2 = [&](uint32_t w) -> uint32_t {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
      const __half2 h = __floats2half2_rn(act(f.x), act(f.y));
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    u.x = proc2(u.x); u.y = proc2(u.y); u.z = proc2(u.z); u.w = proc2(u.w);
    reinterpret_cast<uint4*>(x)[idx] = u;
  } else if (idx == n_u4) {
    for (int64_t i = n_u4 << 3; i < n; ++i) {
      x[i] = __float2half_rn(act(__half2float(x[i])));
    }
  }
}

}  // namespace

void W8A16Workspace::init(size_t max_dequant_elems) {
  CUDA_CHECK(cudaMalloc(&partials, 1536ull * 1024 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&counters, 8192ull * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(counters, 0, 8192ull * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&y_f32, 64ull * 8192 * sizeof(float)));
  CUDA_CHECK(cudaMemset(y_f32, 0, 64ull * 8192 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dequant, max_dequant_elems * sizeof(__half)));
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, false, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, false, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<true, false, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<true, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<true, false, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<true, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, true, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, true, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, true, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_tiled_bm64_bn32_hmma_kernel<false, true, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(fp16_lm_head_bm64_bn64_bk64_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_kconcat_bm64_bn32_dp_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(w8_kconcat_bm64_bn32_dp_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void W8A16Workspace::destroy() {
  if (partials) cudaFree(partials);
  if (counters) cudaFree(counters);
  if (y_f32) cudaFree(y_f32);
  if (dequant) cudaFree(dequant);
  partials = nullptr; counters = nullptr; y_f32 = nullptr; dequant = nullptr;
}

void w8a16_quantize_and_pack(
    const __half* w_fp16, uint8_t* w_packed_u8, __half* scales,
    int N, int K, bool pack_mma, cudaStream_t stream) {
  if (!pack_mma) {
    quantize_row_w8_kernel<<<N, 256, 0, stream>>>(w_fp16, w_packed_u8, scales, N, K);
    return;
  }
  uint8_t* tmp_u8 = nullptr;
  CUDA_CHECK(cudaMalloc(&tmp_u8, static_cast<size_t>(N) * K));
  quantize_row_w8_kernel<<<N, 256, 0, stream>>>(w_fp16, tmp_u8, scales, N, K);
  dim3 grid(N / 32, K / 16);
  pack_w8_mma_kernel<<<grid, 32, 0, stream>>>(tmp_u8, w_packed_u8, N, K);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaFree(tmp_u8));
}

struct ScopedRelaxedCapture {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  ScopedRelaxedCapture() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev = mode;
    }
  }
  ~ScopedRelaxedCapture() {
    cudaStreamCaptureMode mode = prev;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
};

void fp16_gemm_tn(
    cublasHandle_t cublas,
    const __half* x, const __half* w, __half* out,
    int M, int N, int K, float beta, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;

  // Fast 100% bit-exact FP16 LM-head path (M=17..64, N>=32768): 0.78ms vs 1.38ms cuBLASLt!
  if (beta == 0.0f && M > 16 && M <= 64 && N >= 32768 && (N & 63) == 0 && (K & 63) == 0) {
    dim3 grid(static_cast<unsigned>(N >> 6), 1u);
    fp16_lm_head_bm64_bn64_bk64_kernel<<<grid, 256, 0, stream>>>(x, w, out, M, N, K);
    return;
  }

  const float alpha = 1.0f;

  // Use cached per-device cuBLASLt TN plan (algo_id=21, banning REDUCTION_SCHEME_INPLACE!)
  const bool tc_aligned = ((N & 7) == 0 && (K & 7) == 0);
  int dev = 0;
  if (tc_aligned && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 8) {
    auto& st = g_lt_devs[dev];
    LtTnPlan plan{};
    bool transient = false;
    bool lt_ok = true;
    {
      std::lock_guard<std::mutex> lk(st.mu);
      if (st.lt == nullptr) {
        ScopedRelaxedCapture relax;
        if (cublasLtCreate(&st.lt) == CUBLAS_STATUS_SUCCESS) {
          st.ws_bytes = 8ull * 1024 * 1024;
          if (cudaMalloc(&st.ws, st.ws_bytes) != cudaSuccess) {
            st.ws = nullptr;
            st.ws_bytes = 0;
          }
        } else {
          lt_ok = false;
        }
      }
      if (lt_ok && st.lt != nullptr) {
        const LtTnKey key{dev, N, M, K, (beta != 0.0f) ? 1 : 0};
        auto it = st.plans.find(key);
        if (it != st.plans.end()) {
          plan = it->second;
        } else if (st.plans.size() < 512u) {
          ScopedRelaxedCapture relax;
          plan = build_lt_tn_plan(st.lt, st.ws_bytes, dev, N, M, K);
          st.plans.emplace(key, plan);
        } else {
          transient = true;
        }
      }
    }
    if (lt_ok && st.lt != nullptr) {
      if (transient) {
        ScopedRelaxedCapture relax;
        plan = build_lt_tn_plan(st.lt, st.ws_bytes, dev, N, M, K);
      }
      if (plan.has_algo) {
        cublasStatus_t stat = cublasLtMatmul(
            st.lt, plan.op_desc, &alpha, w, plan.lay_a, x, plan.lay_b, &beta,
            out, plan.lay_c, out, plan.lay_c, &plan.algo, st.ws, st.ws_bytes, stream);
        if (transient) {
          ScopedRelaxedCapture relax;
          destroy_lt_tn_plan(plan);
        }
        if (stat == CUBLAS_STATUS_SUCCESS) return;
      } else if (transient) {
        ScopedRelaxedCapture relax;
        destroy_lt_tn_plan(plan);
      }
    }
  }

  CUBLAS_CHECK(cublasSetStream(cublas, stream));
  CUBLAS_CHECK(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      w, CUDA_R_16F, K,
      x, CUDA_R_16F, K,
      &beta,
      out, CUDA_R_16F, N,
      CUBLAS_COMPUTE_32F,
      tc_aligned ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
}

template <bool DIRECT_PUSH>
static bool w8a16_linear_impl(
    cublasHandle_t cublas, W8A16Workspace& ws,
    const __half* x, const uint8_t* w_u8, const __half* scales,
    const __half* add_in, __half* out, const Nv2DirectPush& dp,
    int M, int N, int K, bool packed, float clamp_scale, cudaStream_t stream,
    float beta = 0.0f) {
  if (M <= 0) return false;
  const float cs = clamp_scale;
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;

  // M = 65..128 packed with K % 64 == 0: XOR-swizzled SMEM-staged BM=64, BN=128, BK=64 HMMA884!
  if (packed && beta == 0.0f && M > 64 && M <= 128 && (K & 63) == 0 && (N & 31) == 0) {
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    w8_tiled_bm64_hmma_kernel<DIRECT_PUSH><<<grid, 256, 0, stream>>>(
        x, w_u8, scales, add_in, out, dp, M, N, K, cs, inv_cs);
    return DIRECT_PUSH;
  }

  // M = 33..64 packed with N >= 1024 & K % 64 == 0: Double-Buffered BM=64 BN=32 HMMA884!
  if (packed && beta == 0.0f && M > 32 && M <= 64 && N >= 1024 && (K & 63) == 0 && (N & 31) == 0 &&
      static_cast<int64_t>(M) * N <= 64LL * 8192LL) {
    if (N <= 1024 && K >= 2048) {
      launch_w8_bm64_bn32<DIRECT_PUSH, false, 4>(
          x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (N <= 1536 && K >= 1024) {
      launch_w8_bm64_bn32<DIRECT_PUSH, false, 3>(
          x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (!DIRECT_PUSH && N <= 3072 && K >= 2048) {
      launch_w8_bm64_bn32<DIRECT_PUSH, false, 3>(
          x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else {
      launch_w8_bm64_bn32<DIRECT_PUSH, false, 1>(
          x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    }
    return DIRECT_PUSH;
  }

  if (M > 64 || !packed || beta != 0.0f) {
    if (packed) {
      dim3 grid(N / 32, (K / 16 + 7) / 8);
      dequant_packed_u8_to_f16_kernel<<<grid, 256, 0, stream>>>(w_u8, scales, ws.dequant, N, K);
    } else {
      const int64_t total = static_cast<int64_t>(N) * (K >> 4);
      dequant_u8_to_f16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(w_u8, scales, ws.dequant, N, K);
    }
    fp16_gemm_tn(cublas, x, ws.dequant, out, M, N, K, beta, stream);
    if (add_in != nullptr) add_f16(out, add_in, out, M * N, stream);
    if (cs > 0.0f) {
      const int64_t tot = static_cast<int64_t>(M) * N;
      const int64_t n_vec = (tot >> 3) + ((tot & 7) ? 1 : 0);
      w8_clamped_relu2_inplace_kernel<<<(n_vec + 255) / 256, 256, 0, stream>>>(out, tot, cs, inv_cs);
    }
    return false;
  }

  const int num_k16 = K >> 4;
  const bool can_2n = ((N & 63) == 0)
                      && (static_cast<int64_t>(M) * static_cast<int64_t>(N) <= 32LL * 8192LL)
                      && (static_cast<int64_t>((N >> 6) * ((M + 15) / 16)) <= 4096LL);
  if (M <= 8) {
    if (can_2n && N >= 3072 && K >= 1024 && num_k16 >= 16) {
      launch_hmma_2n_fused<1, 4, 4, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (K < 512) {
      if (K >= 384) launch_hmma_packed<1, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
      else          launch_hmma_packed<1, 4, 1, 4, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else if (N <= 1536 && K >= 1024) {
      launch_hmma_packed<1, 4, 4, 4, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else {
      launch_hmma_packed<1, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    }
  } else if (M <= 16) {
    if (can_2n && K < 384 && num_k16 >= 4) {
      launch_hmma_2n_fused<2, 4, 1, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (K < 512) {
      if (K >= 384) launch_hmma_packed<2, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
      else          launch_hmma_packed<2, 4, 1, 4, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else if (can_2n && N <= 3072 && K >= 2048 && num_k16 >= 32) {
      launch_hmma_2n_fused<2, 4, 8, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (can_2n && K >= 1024 && num_k16 >= 16) {
      launch_hmma_2n_fused<2, 4, 4, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (N <= 1536 && K >= 1024) {
      launch_hmma_packed<2, 4, 4, 4, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else {
      launch_hmma_packed<2, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    }
  } else {  // M = 17..32 (or M = 33..64 when K % 64 != 0)
    if (M <= 32 && can_2n && K < 512 && num_k16 >= 4) {
      launch_hmma_2n_fused<2, 4, 1, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (M <= 32 && can_2n && N <= 1024 && K >= 2048 && num_k16 >= 32) {
      launch_hmma_2n_fused<2, 4, 8, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (M <= 32 && can_2n && K >= 1024 && num_k16 >= 8) {
      launch_hmma_2n_fused<2, 4, 2, 4, DIRECT_PUSH, false>(x, w_u8, scales, add_in, out, nullptr, nullptr, ws.y_f32, ws.counters, dp, M, N, 0, K, cs, inv_cs, stream);
    } else if (K < 512) {
      if (K >= 384) launch_hmma_packed<4, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
      else          launch_hmma_packed<4, 4, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else if (N <= 1536 && K >= 1024) {
      launch_hmma_packed<4, 4, 4, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else if (N <= 6144 && K >= 2048) {
      launch_hmma_packed<4, 4, 2, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    } else {
      launch_hmma_packed<4, 8, 1, 2, DIRECT_PUSH>(x, w_u8, scales, add_in, out, ws.partials, ws.counters, dp, M, N, K, cs, inv_cs, stream);
    }
  }
  return DIRECT_PUSH;
}

void w8a16_linear(
    cublasHandle_t cublas, W8A16Workspace& ws,
    const __half* x, const uint8_t* w_u8, const __half* scales, __half* out,
    int M, int N, int K, bool packed, float clamp_scale, cudaStream_t stream, float beta) {
  Nv2DirectPush dummy{};
  (void)w8a16_linear_impl<false>(cublas, ws, x, w_u8, scales, nullptr, out, dummy, M, N, K, packed, clamp_scale, stream, beta);
}

bool w8a16_linear_directpush(
    cublasHandle_t cublas, W8A16Workspace& ws,
    const __half* x, const uint8_t* w_u8, const __half* scales,
    __half* out, const __half* add_in, const Nv2DirectPush& dp,
    int M, int N, int K, bool packed, cudaStream_t stream) {
  if (M <= 0 || M > 128 || !packed) {
    Nv2DirectPush dummy{};
    (void)w8a16_linear_impl<false>(cublas, ws, x, w_u8, scales, add_in, out, dummy, M, N, K, packed, 0.0f, stream);
    return false;
  }
  return w8a16_linear_impl<true>(cublas, ws, x, w_u8, scales, add_in, out, dp, M, N, K, packed, 0.0f, stream);
}

bool w8a16_kconcat_directpush(
    cublasHandle_t cublas, W8A16Workspace& ws,
    const __half* x0, const uint8_t* w0_u8, const __half* s0, int K0,
    const __half* x1, const uint8_t* w1_u8, const __half* s1, int K1,
    __half* out, const Nv2DirectPush& dp,
    int M, int N, cudaStream_t stream) {
  if (M <= 0) return false;
  if (M <= 8) {
    dim3 grid(N / 32, 1);
    w8_kconcat_dual_a_dp_kernel<1, 4, 4><<<grid, 128, 0, stream>>>(
        x0, w0_u8, s0, K0, x1, w1_u8, s1, K1, out, dp, M, N);
    return true;
  }
  if (M <= 16) {
    dim3 grid(N / 32, 1);
    w8_kconcat_dual_a_dp_kernel<2, 4, 4><<<grid, 128, 0, stream>>>(
        x0, w0_u8, s0, K0, x1, w1_u8, s1, K1, out, dp, M, N);
    return true;
  }
  if (M <= 32) {
    dim3 grid(N / 32, (M + 15) / 16);
    w8_kconcat_dual_a_dp_kernel<2, 4, 4><<<grid, 128, 0, stream>>>(
        x0, w0_u8, s0, K0, x1, w1_u8, s1, K1, out, dp, M, N);
    return true;
  }
  // M = 33..64: single-launch fused BM=64 BN=32 K-concat + DirectPush (0 tmp HBM2 bounce, 96 CTAs!)
  if (M <= 64 && (N & 31) == 0 && (K0 & 63) == 0 && (K1 & 63) == 0) {
    dim3 grid(static_cast<unsigned>(N >> 5), 1u);
    w8_kconcat_bm64_bn32_dp_kernel<true><<<grid, 128, 0, stream>>>(
        x0, w0_u8, s0, K0, x1, w1_u8, s1, K1, out, dp, M, N);
    return true;
  }
  if (M <= 128) {
    __half* tmp = ws.dequant;
    Nv2DirectPush dummy{};
    (void)w8a16_linear_impl<false>(cublas, ws, x0, w0_u8, s0, nullptr, tmp, dummy, M, N, K0, true, 0.0f, stream);
    return w8a16_linear_impl<true>(cublas, ws, x1, w1_u8, s1, tmp, out, dp, M, N, K1, true, 0.0f, stream);
  }
  return false;
}

void w8a16_plus_fp16_aux(
    cublasHandle_t cublas, W8A16Workspace& ws,
    const __half* x,
    const uint8_t* w_u8, const __half* scales, __half* out_main, int N_main,
    const __half* w_aux_fp16, __half* out_aux, int N_aux,
    int M, int K, bool packed, cudaStream_t stream) {
  if (M <= 0) return;

  // M = 33..64: single-pass BM=64 BN=32 W8+Aux:
  //   - MoE down_proj[192]+gate[128]: 10 blks x SK=8 = 80 CTAs (1 full wave, 1x weight read vs 4x!)
  //   - DSA qkv_proj[1536]+idx_wk[132]: 53 blks x SK=3 = 159 CTAs
  //   - GDP wqkv_gate[4608]+decay_beta[24]: 145 blks x SK=1 (0 atomics!)
  if (packed && M > 32 && M <= 64 && N_main >= 192 && (N_main & 31) == 0 && (K & 63) == 0) {
    const int n_blks = (N_main >> 5) + ((N_aux + 31) >> 5);
    if (static_cast<int64_t>(M) * (n_blks * 32) <= 64LL * 8192LL && n_blks <= 8192) {
      Nv2DirectPush dummy{};
      if (n_blks <= 16 && K >= 2048) {
        launch_w8_bm64_bn32<false, true, 8>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      } else if (N_main <= 2048 && K >= 2048) {
        launch_w8_bm64_bn32<false, true, 3>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      } else {
        launch_w8_bm64_bn32<false, true, 1>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      }
      return;
    }
  }

  const int n_aux_pad = (N_aux + 63) & ~63;
  const int n_tot_pad = N_main + n_aux_pad;
  const int num_k16 = K >> 4;
  const bool can_fused = packed && (M <= 64) && ((N_main & 63) == 0) && (K >= 1024) && (num_k16 >= 16) &&
                         (static_cast<int64_t>(M) * n_tot_pad <= 64LL * 8192LL) &&
                         (static_cast<int64_t>((n_tot_pad >> 6) * ((M + 15) / 16)) <= 8192LL);
  if (can_fused) {
    Nv2DirectPush dummy{};
    if (M <= 8) {
      if (n_tot_pad <= 512 && K >= 2048 && num_k16 >= 64) {
        // Sharded MoE down_proj[192] + gate[128] = 5 BN=64 blocks x SK=16 = 80 CTAs (exact 1 full wave!)
        launch_hmma_2n_fused<1, 4, 16, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      } else {
        launch_hmma_2n_fused<1, 4, 4, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      }
    } else if (M <= 16) {
      if (N_main <= 3072 && K >= 2048 && num_k16 >= 32) {
        launch_hmma_2n_fused<2, 4, 8, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      } else {
        launch_hmma_2n_fused<2, 4, 4, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      }
    } else {
      // M = 17..64 (for M=33..64 this handles small-N MoE down_proj[192]+gate[128]: 5 blks x 4 m_blks x SK=4 = 80 CTAs!)
      if (n_tot_pad <= 512 && K >= 2048 && num_k16 >= 16) {
        launch_hmma_2n_fused<2, 4, 4, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      } else {
        launch_hmma_2n_fused<2, 4, 2, 4, false, true>(
            x, w_u8, scales, nullptr, out_main, w_aux_fp16, out_aux,
            ws.y_f32, ws.counters, dummy, M, N_main, N_aux, K, 0.0f, 0.0f, stream);
      }
    }
    return;
  }

  w8a16_linear(cublas, ws, x, w_u8, scales, out_main, M, N_main, K, packed, 0.0f, stream);
  if (M <= 16 && N_aux <= 132) {
    small_n_linear_f16(x, w_aux_fp16, out_aux, M, N_aux, K, stream);
  } else {
    fp16_gemm_tn(cublas, x, w_aux_fp16, out_aux, M, N_aux, K, 0.0f, stream);
  }
}

void layernorm_fp16_gemm_tn(
    cublasHandle_t cublas, GpuArena& arena,
    const __half* x, const __half* gamma, const __half* beta,
    const __half* w_fp16, __half* out,
    int M, int N, int K, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  if (M <= 16 && (N & 15) == 0 && (K & 15) == 0) {
    if (M <= 8) {
      dim3 grid(N / 16, 1);
      layernorm_fp16_hmma_m16_kernel<1><<<grid, 256, 0, stream>>>(
          x, gamma, beta, w_fp16, out, M, N, K, eps);
    } else {
      dim3 grid(N / 16, 1);
      layernorm_fp16_hmma_m16_kernel<2><<<grid, 256, 0, stream>>>(
          x, gamma, beta, w_fp16, out, M, N, K, eps);
    }
    return;
  }
  const size_t mark = arena.mark();
  __half* x_ln = arena.alloc<__half>(static_cast<size_t>(M) * K);
  layernorm_f16(x, gamma, beta, x_ln, M, K, eps, stream);
  fp16_gemm_tn(cublas, x_ln, w_fp16, out, M, N, K, 0.0f, stream);
  arena.restore(mark);
}

}  // namespace nc
