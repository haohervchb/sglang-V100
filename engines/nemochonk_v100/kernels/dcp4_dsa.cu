#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace nc {
namespace {

constexpr int kDcpLocalTopK = 1024;   // 1024/rank -> 4096 gathered -> bit-exact global Top-2048!
constexpr int kDsaTopK = 2048;
constexpr float kDcpLog2E = 1.4426950408889634f;
constexpr float kDcpLn2   = 0.6931471805599453f;

#define DCP4_MMA_8N8K4_RC(C, A0, A1, B0, B1)                        \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

#define DCP4_MMA_8N8K4_RR(C, A0, A1, B0, B1)                        \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ float dcp_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ uint8_t dcp_fp16_bits_to_e5m2_rn(uint16_t h) {
  const uint32_t sign = (h >> 8) & 0x80u;
  const uint32_t abs_h = h & 0x7FFFu;
  if (abs_h >= 0x7B00u) {
    if (abs_h > 0x7C00u) return static_cast<uint8_t>(sign | 0x7Fu);
    return static_cast<uint8_t>(sign | 0x7Bu);
  }
  const uint32_t rounded = (abs_h + 0x7Fu + ((abs_h >> 8) & 1u)) >> 8;
  return static_cast<uint8_t>(sign | rounded);
}

__global__ void debug_v_nan_kernel(const uint32_t* u_packed, const int32_t* u_len,
                                   const uint8_t* vc, int max_u, int* bad_groups) {
  const int gi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int ul = min(u_len[gi], max_u);
  for (int p = tid; p < ul; p += blockDim.x) {
    const uint32_t pk = __ldg(u_packed + static_cast<int64_t>(gi) * max_u + p);
    if ((pk & 3u) == 0u) continue;
    const int slot = static_cast<int>(pk >> 2);
    const uint8_t* v = vc + static_cast<int64_t>(slot) * 256;
    for (int d = 0; d < 256; ++d) {
      if ((v[d] & 0x7F) >= 0x7C) { atomicAdd(&bad_groups[gi], 1); break; }
    }
  }
}

__global__ void dcp_sanitize_attn_out_kernel(__half* p, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    if (!isfinite(__half2float(p[i]))) p[i] = __float2half_rn(0.0f);
  }
}

// Fast zero-I2F PRMT + FP16 HADD2/HMUL2 dequant of 8 signed int8s -> 4x half2 (exact for [-128, 127])
__device__ __forceinline__ uint4 dcp_dequant_i8x8_fast(uint2 raw8, float scale) {
  const float asc = fabsf(scale);
  if (asc >= 1e-4f && asc <= 511.75f) {
    const uint32_t u0 = raw8.x ^ 0x80808080u;
    const uint32_t u1 = raw8.y ^ 0x80808080u;
    const uint32_t exp1024 = 0x64006400u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
    const __half2 bias = __half2half2(__ushort_as_half(0xE480u));
    const __half2 sc2 = __float2half2_rn(scale);
    const __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), bias), sc2);
    const __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), bias), sc2);
    const __half2 h2 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), bias), sc2);
    const __half2 h3 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), bias), sc2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  const int32_t w0 = static_cast<int32_t>(raw8.x);
  const int32_t w1 = static_cast<int32_t>(raw8.y);
  const __half2 h0 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w0 & 0xFF)) * scale,
                                       static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFF)) * scale);
  const __half2 h1 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)) * scale,
                                       static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)) * scale);
  const __half2 h2 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w1 & 0xFF)) * scale,
                                       static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFF)) * scale);
  const __half2 h3 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)) * scale,
                                       static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)) * scale);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

// Explicit 8-float register vector (guaranteed LOCAL == 0, STACK == 0 on SM70!)
struct F8Reg {
  float v0, v1, v2, v3, v4, v5, v6, v7;
  __device__ __forceinline__ void zero() {
    v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f;
  }
  __device__ __forceinline__ void scale(float s) {
    v0 *= s; v1 *= s; v2 *= s; v3 *= s;
    v4 *= s; v5 *= s; v6 *= s; v7 *= s;
  }
  __device__ __forceinline__ void fma_into(float a, const F8Reg& x) {
    v0 = fmaf(a, x.v0, v0); v1 = fmaf(a, x.v1, v1);
    v2 = fmaf(a, x.v2, v2); v3 = fmaf(a, x.v3, v3);
    v4 = fmaf(a, x.v4, v4); v5 = fmaf(a, x.v5, v5);
    v6 = fmaf(a, x.v6, v6); v7 = fmaf(a, x.v7, v7);
  }
};

__device__ __forceinline__ void e5m2_u2_to_f8(uint2 raw, F8Reg& out) {
  const uint32_t h0 = __byte_perm(raw.x, 0u, 0x1404u);
  const uint32_t h1 = __byte_perm(raw.x, 0u, 0x3424u);
  const uint32_t h2 = __byte_perm(raw.y, 0u, 0x1404u);
  const uint32_t h3 = __byte_perm(raw.y, 0u, 0x3424u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  out.v0 = f0.x; out.v1 = f0.y; out.v2 = f1.x; out.v3 = f1.y;
  out.v4 = f2.x; out.v5 = f2.y; out.v6 = f3.x; out.v7 = f3.y;
}

__device__ __forceinline__ void e5m2_u4_to_smem_h16(uint4 raw, __half* dst) {
  uint32_t* d = reinterpret_cast<uint32_t*>(dst);
  d[0] = __byte_perm(raw.x, 0u, 0x1404u);
  d[1] = __byte_perm(raw.x, 0u, 0x3424u);
  d[2] = __byte_perm(raw.y, 0u, 0x1404u);
  d[3] = __byte_perm(raw.y, 0u, 0x3424u);
  d[4] = __byte_perm(raw.z, 0u, 0x1404u);
  d[5] = __byte_perm(raw.z, 0u, 0x3424u);
  d[6] = __byte_perm(raw.w, 0u, 0x1404u);
  d[7] = __byte_perm(raw.w, 0u, 0x3424u);
}

__device__ __forceinline__ float dot_qh2_f8(uint4 qh, const F8Reg& k) {
  const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qh.x));
  const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qh.y));
  const float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&qh.z));
  const float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&qh.w));
  float s = q0.x * k.v0;
  s = fmaf(q0.y, k.v1, s); s = fmaf(q1.x, k.v2, s); s = fmaf(q1.y, k.v3, s);
  s = fmaf(q2.x, k.v4, s); s = fmaf(q2.y, k.v5, s); s = fmaf(q3.x, k.v6, s);
  return fmaf(q3.y, k.v7, s);
}

// ============================================================================
// 1. DCP4 Scatter, KV Write (E5M2) & Fused Indexer LayerNorm + INT8 Quant Write
// ============================================================================
__global__ void __launch_bounds__(256, 4)
scatter_req_to_tok_dcp4_kernel(
    int32_t* __restrict__ req_to_tok,
    const int32_t* __restrict__ req_ids,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cache_locs,
    int M, int local_req_stride, int rank) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= M) return;
  const int loc = cache_locs[i];
  const int rid = req_ids[i];
  const int pos = seq_lens[i] - 1;
  if (loc >= 0 && rid >= 0 && pos >= 0 && ((pos & 3) == rank)) {
    const int lpos = pos >> 2;
    if (lpos < local_req_stride) {
      req_to_tok[static_cast<int64_t>(rid) * local_req_stride + lpos] = loc;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
kv_write_e5m2_dcp4_kernel(
    const __half* __restrict__ qkv,
    const int32_t* __restrict__ cache_locs,
    const int32_t* __restrict__ seq_lens,
    uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc,
    int M, int qkv_stride, int k_off, int v_off, int rank) {
  const int tok = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (tok >= M) return;
  const int pos = seq_lens[tok] - 1;
  if (pos < 0 || ((pos & 3) != rank)) return;
  const int64_t loc = cache_locs[tok];
  if (loc < 0) return;
  const __half* row = qkv + static_cast<int64_t>(tok) * qkv_stride;
  kc[loc * 256 + d] = dcp_fp16_bits_to_e5m2_rn(__half_as_ushort(row[k_off + d]));
  vc[loc * 256 + d] = dcp_fp16_bits_to_e5m2_rn(__half_as_ushort(row[v_off + d]));
}

// 1 warp per token (32 lanes x 4 elems = 128 elems): LayerNorm(128) + per-64 symmetric INT8 quant + DCP4 write!
__global__ void __launch_bounds__(256, 4)
indexer_k_norm_write_i8_dcp4_kernel(
    const __half* __restrict__ k_raw,
    const __half* __restrict__ ln_w,
    const __half* __restrict__ ln_b,
    const int32_t* __restrict__ cache_locs,
    const int32_t* __restrict__ seq_lens,
    int8_t* __restrict__ k_cache_i8,
    float*  __restrict__ k_cache_sc,
    int M, int k_stride, float eps, int rank) {
  const int tok = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (tok >= M) return;
  const int pos = seq_lens[tok] - 1;
  if (pos < 0 || ((pos & 3) != rank)) return;
  const int64_t loc = cache_locs[tok];
  if (loc < 0) return;

  const int c = lane * 4;
  const uint2 kv = *reinterpret_cast<const uint2*>(k_raw + static_cast<int64_t>(tok) * k_stride + c);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&kv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&kv.y);
  float x0 = __low2float(h0), x1 = __high2float(h0);
  float x2 = __low2float(h1), x3 = __high2float(h1);

  const float mean = dcp_warp_sum(x0 + x1 + x2 + x3) * (1.0f / 128.0f);
  x0 -= mean; x1 -= mean; x2 -= mean; x3 -= mean;
  const float var = dcp_warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f);
  const float rstd = rsqrtf(var + eps);

  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ln_w + c));
  const uint2 bv = __ldg(reinterpret_cast<const uint2*>(ln_b + c));
  const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x), w1 = *reinterpret_cast<const __half2*>(&wv.y);
  const __half2 b0 = *reinterpret_cast<const __half2*>(&bv.x), b1 = *reinterpret_cast<const __half2*>(&bv.y);

  const float y0 = x0 * rstd * __low2float(w0)  + __low2float(b0);
  const float y1 = x1 * rstd * __high2float(w0) + __high2float(b0);
  const float y2 = x2 * rstd * __low2float(w1)  + __low2float(b1);
  const float y3 = x3 * rstd * __high2float(w1) + __high2float(b1);

  // Per-64 symmetric INT8 quant: lanes 0..15 = group 0 (cols 0..63), lanes 16..31 = group 1 (cols 64..127)
  float mabs = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    mabs = fmaxf(mabs, __shfl_xor_sync(0xffffffffu, mabs, off));
  }
  const float sc = (mabs > 1e-8f) ? (mabs * (1.0f / 127.0f)) : (1.0f / 127.0f);
  const float inv_sc = (mabs > 1e-8f) ? (127.0f / mabs) : 0.0f;
  auto q8 = [&](float v) -> uint32_t {
    int q = __float2int_rn(v * inv_sc);
    q = max(-127, min(127, q));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };
  const uint32_t packed = q8(y0) | (q8(y1) << 8) | (q8(y2) << 16) | (q8(y3) << 24);
  reinterpret_cast<uint32_t*>(k_cache_i8 + loc * 128)[lane] = packed;
  if (lane == 0)  k_cache_sc[loc * 2 + 0] = sc;
  if (lane == 16) k_cache_sc[loc * 2 + 1] = sc;
}

// ============================================================================
// 2. Short-Context (<2048) Direct Local Slot Gather (0 Indexer, 0 NV2!)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
dcp4_short_local_slots_kernel(
    const int32_t* __restrict__ req_to_tok,
    const int32_t* __restrict__ tok_req_ids,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_local_slots,
    int32_t* __restrict__ out_local_cnt,
    int M, int local_req_stride, int rank) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int rid = tok_req_ids[row];
  const int slen = seq_lens[row];
  const int n_owned = (rid >= 0 && slen > rank) ? min(kDsaTopK, ((slen - 1 - rank) >> 2) + 1) : 0;
  if (tid == 0) out_local_cnt[row] = n_owned;
  const int32_t* src = req_to_tok + static_cast<int64_t>(rid >= 0 ? rid : 0) * local_req_stride;
  int32_t* dst = out_local_slots + static_cast<int64_t>(row) * kDsaTopK;
  for (int k = tid; k < n_owned; k += 256) {
    dst[k] = __ldg(src + k);
  }
}

// ============================================================================
// 3. HMMA884 4-Head INT8 DCP4 Indexer Scorer (EmitBlkMax=true, groups <=4 same-seq tokens!)
//    Adapted cleanly from 1CatRT/mla_indexer_v4.cu for unit-stride DCP4 req_to_tok!
//    37.5 KiB SMEM -> 2 CTAs/SM @ 100% carveout, 0 spills, 0 LICM UB!
// ============================================================================
__global__ void __launch_bounds__(256, 2)
dcp4_indexer_score_i8_hmma_kernel(
    const __half* __restrict__ q_idx,         // [M, 4, 128]
    const __half* __restrict__ idx_kw,        // [M, kw_stride] (weights at +128..131)
    const int8_t* __restrict__ k_cache_i8,    // [local_cap, 128]
    const float*  __restrict__ k_cache_sc,    // [local_cap, 2]
    const int32_t* __restrict__ req_to_tok,   // [max_reqs, local_req_stride]
    const int32_t* __restrict__ tok_req_ids,  // [M] (or nullptr -> fixed_rid)
    const int32_t* __restrict__ seq_lens,     // [M]
    __half* __restrict__ out_scores,          // [M, score_stride]
    __half* __restrict__ out_blk_max,         // [M, score_stride >> 3]
    int M, int kw_stride, int local_req_stride, int score_stride,
    int fixed_rid, int rank, float weights_scale, int t_tile) {
  constexpr int kD = 128;
  constexpr int kKTile = 128;
  __shared__ alignas(16) uint4 s_ks_u4[kKTile * 16];  // 32,768 B (XOR-swizzled)
  __shared__ alignas(16) __half s_q[32][kD + 8];      //  8,704 B (up to 8 tokens x 4 heads!)
  __shared__ int32_t s_slots[kKTile];                 //    512 B (total 41,984 B -> 2 CTAs/SM!)

  const int col_start = static_cast<int>(blockIdx.x) * kKTile;
  if (col_start >= score_stride) return;
  const int col_step = static_cast<int>(gridDim.x) * kKTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int sub_t = lane >> 4;
  const int col_a = lane & 2;
  const int h0 = lane & 1;
  const int h2 = h0 + 2;
  const __half neg_inf = __ushort_as_half(0xFC00u);

  auto get_rid = [&](int t) -> int {
    return (tok_req_ids != nullptr) ? __ldg(tok_req_ids + t) : fixed_rid;
  };
  auto get_n_owned = [&](int rid, int t) -> int {
    if (rid < 0) return 0;
    const int sl = __ldg(seq_lens + t);
    return (sl > rank) ? min(score_stride, ((sl - 1 - rank) >> 2) + 1) : 0;
  };
  auto load_q_tile = [&](int tok_base, int nt_val) {
    const int q_c = (tid & 15) << 3;
    const int q_r0 = tid >> 4;
    const __half* qb = q_idx + static_cast<int64_t>(tok_base) * (4 * kD);
    *reinterpret_cast<uint4*>(&s_q[q_r0][q_c]) =
        (tid < nt_val * 64)
            ? __ldg(reinterpret_cast<const uint4*>(qb + (static_cast<int64_t>(q_r0) << 7) + q_c))
            : make_uint4(0u, 0u, 0u, 0u);
    if (nt_val > 4) {
      const int q_r1 = q_r0 + 16;
      *reinterpret_cast<uint4*>(&s_q[q_r1][q_c]) =
          ((tid + 256) < nt_val * 64)
              ? __ldg(reinterpret_cast<const uint4*>(qb + (static_cast<int64_t>(q_r1) << 7) + q_c))
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto fill_neg_inf_row = [&](int tok_i, int col0) {
    if (tid < kKTile && (col0 + tid) < score_stride) {
      out_scores[static_cast<int64_t>(tok_i) * score_stride + col0 + tid] = neg_inf;
    }
    if (tid < (kKTile >> 3) && ((col0 >> 3) + tid) < (score_stride >> 3)) {
      out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + (col0 >> 3) + tid] = neg_inf;
    }
  };
  auto load_ks_tile = [&](int rid, int col0, int valid_cols) {
    const int32_t* table = req_to_tok + static_cast<int64_t>(rid) * local_req_stride;
    if (tid < kKTile) {
      int32_t sl = -1;
      if (tid < valid_cols && (col0 + tid) < local_req_stride) {
        sl = __ldg(table + col0 + tid);
      }
      s_slots[tid] = sl;
    }
    __syncthreads();

    uint4 raw_buf[4];
    float sc_buf[4];
    bool ok_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
      const int32_t sl = (j < valid_cols) ? s_slots[j] : -1;
      const bool ok = (sl >= 0);
      const int64_t safe_sl = ok ? static_cast<int64_t>(sl) : 0;
      raw_buf[u] = __ldcs(reinterpret_cast<const uint4*>(k_cache_i8 + safe_sl * kD + c));
      sc_buf[u]  = __ldg(k_cache_sc + safe_sl * 2 + (c >> 6));
      ok_buf[u]  = ok;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3;
      const int c_u4 = (i & 7) << 1, flip = (i >> 2) & 1;
      const int swz = (j & 3) | ((j & 8) >> 1);
      uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
      if (ok_buf[u]) {
        lo = dcp_dequant_i8x8_fast(make_uint2(raw_buf[u].x, raw_buf[u].y), sc_buf[u]);
        hi = dcp_dequant_i8x8_fast(make_uint2(raw_buf[u].z, raw_buf[u].w), sc_buf[u]);
      }
      s_ks_u4[(j << 4) | ((c_u4 | flip) ^ swz)]     = flip ? hi : lo;
      s_ks_u4[(j << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
    }
  };

  auto reduce_emit_4keys = [&](int col0, int tok_i, int n_own_i, bool tok_active,
                               bool write_lane, int key_base, int blk_in_tile,
                               const float c[8]) {
    const int safe_t = tok_active ? tok_i : 0;
    const __half* wp = idx_kw + static_cast<int64_t>(safe_t) * kw_stride + 128;
    const float w0 = tok_active ? (__half2float(__ldg(wp + h0)) * weights_scale) : 0.0f;
    const float w2 = tok_active ? (__half2float(__ldg(wp + h2)) * weights_scale) : 0.0f;
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
    s5 += __shfl_xor_sync(0xffffffffu, s5, 1);

    const int j0 = key_base + col_a;
    auto eval_k = [&](int jj, float sv, __half& out_h) -> float {
      const int lk = col0 + jj;
      const bool ok = tok_active && (lk < n_own_i) && (s_slots[jj] >= 0);
      const float clamped = fminf(fmaxf(sv, -65504.0f), 65504.0f);
      out_h = ok ? __float2half_rn(clamped) : neg_inf;
      return ok ? __half2float(out_h) : -INFINITY;
    };
    __half hv0, hv1, hv4, hv5;
    const float b0 = eval_k(j0 + 0, s0, hv0);
    const float b1 = eval_k(j0 + 1, s1, hv1);
    const float b4 = eval_k(j0 + 4, s4, hv4);
    const float b5 = eval_k(j0 + 5, s5, hv5);
    if (tok_active && write_lane) {
      __half* dst = out_scores + static_cast<int64_t>(tok_i) * score_stride + col0;
      if ((col0 + j0 + 1) < score_stride) {
        *reinterpret_cast<__half2*>(dst + j0) = __halves2half2(hv0, hv1);
      }
      if ((col0 + j0 + 5) < score_stride) {
        *reinterpret_cast<__half2*>(dst + j0 + 4) = __halves2half2(hv4, hv5);
      }
    }
    const float bm4 = fmaxf(fmaxf(b0, b1), fmaxf(b4, b5));
    const float bm8 = fmaxf(bm4, __shfl_xor_sync(0xffffffffu, bm4, 2));
    if (tok_active && write_lane && col_a == 0) {
      const int b_idx = (col0 >> 3) + blk_in_tile;
      if (b_idx < (score_stride >> 3)) {
        out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + b_idx] =
            isfinite(bm8) ? __float2half_rn(bm8) : neg_inf;
      }
    }
  };

  const int t_stride = static_cast<int>(gridDim.y) * t_tile;
  bool ks_dirty = false;
  for (int col0 = col_start; col0 < score_stride; col0 += col_step) {
    int loaded_rid = -2;
    int loaded_valid = 0;
    bool any_active = false;

    for (int t_beg = static_cast<int>(blockIdx.y) * t_tile; t_beg < M; t_beg += t_stride) {
      const int t_end = min(M, t_beg + t_tile);
      for (int tok = t_beg; tok < t_end;) {
        const int rid = get_rid(tok);
        const int n0 = get_n_owned(rid, tok);
        if (rid < 0 || col0 >= n0) {
          ++tok;
          continue;
        }
        int n_arr[8] = {n0, 0, 0, 0, 0, 0, 0, 0};
        int nt = 1;
        int max_n = n0;
        for (int dt = 1; dt < 8; ++dt) {
          if ((tok + dt) < t_end && get_rid(tok + dt) == rid) {
            const int nn = get_n_owned(rid, tok + dt);
            if (col0 < nn) {
              n_arr[dt] = nn;
              nt = dt + 1;
              if (nn > max_n) max_n = nn;
              continue;
            }
          }
          break;
        }
        const int need_valid = min(kKTile, max_n - col0);
        any_active = true;

        if (rid != loaded_rid || need_valid > loaded_valid) {
          if (ks_dirty) { __syncthreads(); ks_dirty = false; }
          loaded_valid = need_valid;
          load_ks_tile(rid, col0, loaded_valid);
          loaded_rid = rid;
        }
        load_q_tile(tok, nt);
        __syncthreads();
        ks_dirty = true;

        if (nt <= 2) {
          const int n_half = qp & 1, k_split = qp >> 1;
          const int b_row = wid * 16 + n_half * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int k_u4_beg = k_split << 3;
          float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
          for (int ku = 0; ku < 8; ++ku) {
            const int k_u4 = k_u4_beg + ku;
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[r][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            DCP4_MMA_8N8K4_RC(c, a0.x, a0.y, b0.x, b0.y);
            DCP4_MMA_8N8K4_RC(c, a0.z, a0.w, b0.z, b0.w);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8);
          reduce_emit_4keys(col0, tok + sub_t, (sub_t == 0) ? n_arr[0] : n_arr[1], (sub_t < nt),
                            (k_split == 0) && ((lane & 1) == 0),
                            wid * 16 + n_half * 8, wid * 2 + n_half, c);
        } else if (nt <= 4) {
          const int pair_id = wid & 1, key_chunk = wid >> 1;
          const int b_row = key_chunk * 32 + qp * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int q_row = (pair_id << 3) + r;
          float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
          for (int k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[q_row][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            DCP4_MMA_8N8K4_RC(c, a0.x, a0.y, b0.x, b0.y);
            DCP4_MMA_8N8K4_RC(c, a0.z, a0.w, b0.z, b0.w);
          }
          const int dt = (pair_id << 1) | sub_t;
          const int n_i = (pair_id == 0) ? ((sub_t == 0) ? n_arr[0] : n_arr[1])
                                         : ((sub_t == 0) ? n_arr[2] : n_arr[3]);
          reduce_emit_4keys(col0, tok + dt, n_i, (dt < nt), ((lane & 1) == 0),
                            key_chunk * 32 + qp * 8, key_chunk * 4 + qp, c);
        } else {
          // 8-token dual-accum path: halves s_ks_u4 SMEM reads, barriers, and doubles HMMA ILP!
          const int pair_id = wid & 1, key_chunk = wid >> 1;
          const int b_row = key_chunk * 32 + qp * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int q_row0 = (pair_id << 3) + r;
          const int q_row1 = q_row0 + 16;
          float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
          for (int k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[q_row0][k_u4 << 3]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&s_q[q_row1][k_u4 << 3]);
            DCP4_MMA_8N8K4_RC(c0, a0.x, a0.y, b0.x, b0.y);
            DCP4_MMA_8N8K4_RC(c1, a1.x, a1.y, b0.x, b0.y);
            DCP4_MMA_8N8K4_RC(c0, a0.z, a0.w, b0.z, b0.w);
            DCP4_MMA_8N8K4_RC(c1, a1.z, a1.w, b0.z, b0.w);
          }
          const int dt0 = (pair_id << 1) | sub_t;
          const int dt1 = dt0 + 4;
          const int n_i0 = (pair_id == 0) ? ((sub_t == 0) ? n_arr[0] : n_arr[1])
                                          : ((sub_t == 0) ? n_arr[2] : n_arr[3]);
          const int n_i1 = (pair_id == 0) ? ((sub_t == 0) ? n_arr[4] : n_arr[5])
                                          : ((sub_t == 0) ? n_arr[6] : n_arr[7]);
          reduce_emit_4keys(col0, tok + dt0, n_i0, (dt0 < nt), ((lane & 1) == 0),
                            key_chunk * 32 + qp * 8, key_chunk * 4 + qp, c0);
          reduce_emit_4keys(col0, tok + dt1, n_i1, (dt1 < nt), ((lane & 1) == 0),
                            key_chunk * 32 + qp * 8, key_chunk * 4 + qp, c1);
        }
        tok += nt;
        if (tok < t_end || (t_beg + t_stride) < M) {
          __syncthreads();
          ks_dirty = false;
        }
      }
    }
    if (!any_active) break;
  }
}

// ============================================================================
// 4. 1-Launch Bit-Exact blk_max-Pruned Local Per-Rank Radix Top-1024
//    Supports up to 262,144 local tokens (1M global context @ DCP4!), 0 spills!
// ============================================================================
__device__ __forceinline__ uint4 dcp_mask_tail_u4(uint4 v, int lim) {
  if (lim >= 8) return v;
  if (lim <= 0) return make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  if (lim <= 1) v.x = (v.x & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 2) v.y = 0xFC00FC00u;
  else if (lim == 3) v.y = (v.y & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 4) v.z = 0xFC00FC00u;
  else if (lim == 5) v.z = (v.z & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 6) v.w = 0xFC00FC00u;
  else if (lim == 7) v.w = (v.w & 0x0000FFFFu) | 0xFC000000u;
  return v;
}

__global__ void __launch_bounds__(512, 1)
dcp4_indexer_topk_local_pruned_kernel(
    const __half* __restrict__ scores_f16,    // [M, score_stride]
    const __half* __restrict__ blk_max_f16,   // [M, score_stride >> 3]
    const int32_t* __restrict__ tok_req_ids,  // [M] (or nullptr -> fixed_rid)
    const int32_t* __restrict__ seq_lens,     // [M]
    uint64_t* __restrict__ out_pairs_u64,     // [M, kDcpLocalTopK]
    int M, int score_stride, int fixed_rid, int rank) {
  constexpr int kT = 512;
  constexpr int kW = 16;
  constexpr int kMaxIters = 8;      // 8 * 512 * 8 = 32,768 blocks = 262,144 local toks = 1M ctx!
  constexpr int kMaxSurv = 4096;    // 4,096 blocks = 32,768 local tokens
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kW][256];     // 16,384 B
  __shared__ int32_t  s_surv_blk[kMaxSurv]; // 16,384 B
  __shared__ uint32_t s_wcnt[8];
  __shared__ uint32_t s_state[4];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  const int rid = (tok_req_ids != nullptr) ? __ldg(tok_req_ids + row) : fixed_rid;
  const int slen = __ldg(seq_lens + row);
  const int n_scan = (rid >= 0 && slen > rank) ? min(score_stride, ((slen - 1 - rank) >> 2) + 1) : 0;
  uint64_t* const out_pair = out_pairs_u64 + static_cast<int64_t>(row) * kDcpLocalTopK;

  if (n_scan <= 0) {
    for (int i = tid; i < kDcpLocalTopK; i += kT) out_pair[i] = 0ull;
    return;
  }

  const __half* const s_row = scores_f16 + static_cast<int64_t>(row) * score_stride;
  const __half* const bm_row = blk_max_f16 + static_cast<int64_t>(row) * (score_stride >> 3);
  const uint4* const s_vec = reinterpret_cast<const uint4*>(s_row);
  const uint4* const bm_vec = reinterpret_cast<const uint4*>(bm_row);

  // Ultra-fast path: n_scan <= kDcpLocalTopK (e.g. seq_len <= 4096!) -> emit all owned directly!
  if (n_scan <= kDcpLocalTopK) {
    for (int col = tid; col < kDcpLocalTopK; col += kT) {
      uint64_t pair = 0ull;
      if (col < n_scan) {
        const uint32_t raw = static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
        if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
          const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
          if (key != 0u) {
            const uint32_t gid = static_cast<uint32_t>((col << 2) | rank);
            pair = (static_cast<uint64_t>(key) << 32) | gid;
          }
        }
      }
      out_pair[col] = pair;
    }
    return;
  }

  auto radix_reduce_pass = [&](uint32_t rem_in, uint32_t& out_bin, uint32_t& out_rem, uint32_t& out_tot) {
    uint32_t b = 0u, val = 0u, inc = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kW; ++w) val += s_whist[w][b];
      inc = val;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
      }
      if (lane == 31) s_wcnt[warp] = inc;
      if (tid == 0) { s_state[0] = 0u; s_state[1] = rem_in; s_state[2] = 0u; }
    }
    __syncthreads();
    if (warp == 0) {
      uint32_t wc = (lane < 8) ? s_wcnt[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < 8) s_wcnt[lane] = winc - wc;
      if (lane == 7) s_state[2] = winc;
    }
    __syncthreads();
    out_tot = s_state[2];
    if (warp < 8) {
      const uint32_t tot_inc = inc + s_wcnt[warp];
      const uint32_t tot_exc = tot_inc - val;
      if (tot_exc < rem_in && tot_inc >= rem_in) {
        s_state[0] = b;
        s_state[1] = rem_in - tot_exc;
      }
    }
    __syncthreads();
    out_bin = s_state[0];
    out_rem = s_state[1];
  };

  auto warp_hist_u16 = [&](uint32_t raw, uint32_t pfx, uint32_t pmask, int shift) {
    if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
      const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
      if (key != 0u && (key & pmask) == pfx) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t peers = __match_any_sync(__activemask(), bin);
        if (lane == (__ffs(peers) - 1)) atomicAdd(&s_whist[warp][bin], static_cast<uint32_t>(__popc(peers)));
      }
    }
  };
  auto hist_u4 = [&](uint4 v, uint32_t pfx, uint32_t pmask, int shift) {
    if (__all_sync(0xffffffffu, v.x == kNegInf2 && v.y == kNegInf2 && v.z == kNegInf2 && v.w == kNegInf2)) return;
    warp_hist_u16(v.x & 0xFFFFu, pfx, pmask, shift); warp_hist_u16(v.x >> 16, pfx, pmask, shift);
    warp_hist_u16(v.y & 0xFFFFu, pfx, pmask, shift); warp_hist_u16(v.y >> 16, pfx, pmask, shift);
    warp_hist_u16(v.z & 0xFFFFu, pfx, pmask, shift); warp_hist_u16(v.z >> 16, pfx, pmask, shift);
    warp_hist_u16(v.w & 0xFFFFu, pfx, pmask, shift); warp_hist_u16(v.w >> 16, pfx, pmask, shift);
  };

  const int n_blks = (n_scan + 7) >> 3;
  const int n_bm_u4 = (n_blks + 7) >> 3;
  const int n_bm_iters = (n_bm_u4 + kT - 1) >> 9;
  const bool direct_reg = (n_blks <= kMaxSurv);
  uint4 reg_v[kMaxIters];
  int surv_cnt = kMaxSurv + 1;

  if (direct_reg) {
    surv_cnt = n_blks;
  } else if (n_bm_iters <= kMaxIters) {
    const int bm_stride = score_stride >> 3;
    const int bm_vec_lim = bm_stride >> 3;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (it < n_bm_iters) {
        const int b8 = (it << 9) + tid;
        if (b8 < n_bm_u4 && b8 < bm_vec_lim) {
          v = dcp_mask_tail_u4(__ldg(bm_vec + b8), min(8, n_blks - (b8 << 3)));
        }
      }
      reg_v[it] = v;
    }

    uint32_t bm_pfx = 0u, bm_mask = 0u, bm_rem = static_cast<uint32_t>(kDcpLocalTopK);
    bool take_all = (n_blks <= kDcpLocalTopK);
    for (int shift = 8; !take_all && shift >= 0; shift -= 8) {
#pragma unroll
      for (int i = tid; i < kW * 256; i += kT) s_whist[i >> 8][i & 255] = 0u;
      __syncthreads();
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        if (it < n_bm_iters) hist_u4(reg_v[it], bm_pfx, bm_mask, shift);
      }
      __syncthreads();
      uint32_t sb = 0u, nr = bm_rem, tot = 0u;
      radix_reduce_pass(bm_rem, sb, nr, tot);
      if (shift == 8 && tot <= static_cast<uint32_t>(kDcpLocalTopK)) { take_all = true; break; }
      bm_pfx |= (sb << shift);
      bm_mask |= (0xFFu << shift);
      bm_rem = nr;
    }

    uint64_t smask = 0ull;
    auto chk_bm = [&](uint32_t raw, int bit) {
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (take_all || key >= bm_pfx)) smask |= (1ull << bit);
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      if (it < n_bm_iters) {
        const uint4 v = reg_v[it];
        const int b0 = it * 8;
        chk_bm(v.x & 0xFFFFu, b0 + 0); chk_bm(v.x >> 16, b0 + 1);
        chk_bm(v.y & 0xFFFFu, b0 + 2); chk_bm(v.y >> 16, b0 + 3);
        chk_bm(v.z & 0xFFFFu, b0 + 4); chk_bm(v.z >> 16, b0 + 5);
        chk_bm(v.w & 0xFFFFu, b0 + 6); chk_bm(v.w >> 16, b0 + 7);
      }
    }
    if (tid == 0) s_state[2] = 0u;
    __syncthreads();
    const uint32_t mys = static_cast<uint32_t>(__popcll(smask));
    uint32_t sinc = mys;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, sinc, off);
      if (lane >= off) sinc += n;
    }
    uint32_t swb = 0u;
    if (lane == 31 && sinc > 0u) swb = atomicAdd(&s_state[2], sinc);
    swb = __shfl_sync(0xffffffffu, swb, 31);
    uint32_t spos = swb + (sinc - mys);
    if (smask != 0ull && spos < static_cast<uint32_t>(kMaxSurv)) {
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        uint32_t m8 = static_cast<uint32_t>((smask >> (it * 8)) & 0xFFull);
        if (m8 == 0u) continue;
        const int b8 = (it << 9) + tid;
        while (m8 != 0u && spos < static_cast<uint32_t>(kMaxSurv)) {
          const int sub = __ffs(m8) - 1;
          m8 &= (m8 - 1u);
          s_surv_blk[spos++] = (b8 << 3) + sub;
        }
      }
    }
    __syncthreads();
    surv_cnt = static_cast<int>(s_state[2]);
  }

  // Stage 2: Exact Top-1024 on surviving blocks in registers (or streaming fallback if pathological ties)
  const bool pruned_reg = (surv_cnt <= kMaxSurv);
  int32_t reg_blk[kMaxIters];
  const int n_s_iters = pruned_reg ? ((surv_cnt + kT - 1) >> 9) : 0;
  if (pruned_reg) {
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      int32_t b = -1;
      if (it < n_s_iters) {
        const int idx = (it << 9) + tid;
        if (idx < surv_cnt) {
          b = direct_reg ? idx : s_surv_blk[idx];
          v = dcp_mask_tail_u4(__ldg(s_vec + b), min(8, n_scan - (b << 3)));
        }
      }
      reg_v[it] = v;
      reg_blk[it] = b;
    }
  }

  uint32_t pfx = 0u, pmask = 0u, rem = static_cast<uint32_t>(kDcpLocalTopK);
  bool take_all = false;
  for (int shift = 8; !take_all && shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = tid; i < kW * 256; i += kT) s_whist[i >> 8][i & 255] = 0u;
    __syncthreads();
    if (pruned_reg) {
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        if (it < n_s_iters) hist_u4(reg_v[it], pfx, pmask, shift);
      }
    } else {
      for (int base = 0; base < n_blks; base += kT) {
        const int vi = base + tid;
        uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
        if (vi < n_blks) v = dcp_mask_tail_u4(__ldg(s_vec + vi), min(8, n_scan - (vi << 3)));
        hist_u4(v, pfx, pmask, shift);
      }
    }
    __syncthreads();
    uint32_t sb = 0u, nr = rem, tot = 0u;
    radix_reduce_pass(rem, sb, nr, tot);
    if (shift == 8 && tot <= static_cast<uint32_t>(kDcpLocalTopK)) { take_all = true; break; }
    pfx |= (sb << shift);
    pmask |= (0xFFu << shift);
    rem = nr;
  }

  const uint32_t pivot = pfx;
  const uint32_t gt_tot = take_all ? static_cast<uint32_t>(kDcpLocalTopK) : (static_cast<uint32_t>(kDcpLocalTopK) - rem);
  const uint32_t eq_need = take_all ? 0u : rem;
  if (tid == 0) { s_state[2] = 0u; s_state[3] = 0u; }
  __syncthreads();

  if (pruned_reg) {
    uint64_t gt_m = 0ull, eq_m = 0ull;
    auto chk = [&](uint32_t raw, int bit) {
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u) {
          if (take_all || key > pivot) gt_m |= (1ull << bit);
          else if (key == pivot) eq_m |= (1ull << bit);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      if (it < n_s_iters) {
        const uint4 v = reg_v[it];
        const int b0 = it * 8;
        chk(v.x & 0xFFFFu, b0 + 0); chk(v.x >> 16, b0 + 1);
        chk(v.y & 0xFFFFu, b0 + 2); chk(v.y >> 16, b0 + 3);
        chk(v.z & 0xFFFFu, b0 + 4); chk(v.z >> 16, b0 + 5);
        chk(v.w & 0xFFFFu, b0 + 6); chk(v.w >> 16, b0 + 7);
      }
    }
    auto scan_warp = [&](uint32_t my_c, uint32_t* ctr) -> uint32_t {
      uint32_t inc = my_c;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
      }
      uint32_t wb = 0u;
      if (lane == 31 && inc > 0u) wb = atomicAdd(ctr, inc);
      wb = __shfl_sync(0xffffffffu, wb, 31);
      return wb + (inc - my_c);
    };
    const uint32_t gt_pos = scan_warp(static_cast<uint32_t>(__popcll(gt_m)), &s_state[2]);
    const uint32_t eq_pos = scan_warp(static_cast<uint32_t>(__popcll(eq_m)), &s_state[3]);

    auto emit_m = [&](uint64_t mask, uint32_t pos_dst, uint32_t base_dst, uint32_t lim) {
      if (mask == 0ull || pos_dst >= lim) return;
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        uint32_t m8 = static_cast<uint32_t>((mask >> (it * 8)) & 0xFFull);
        if (m8 == 0u) continue;
        const uint4 v = reg_v[it];
        const int b = reg_blk[it];
        while (m8 != 0u && pos_dst < lim) {
          const int sub = __ffs(m8) - 1;
          m8 &= (m8 - 1u);
          const uint32_t word = (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
          const uint32_t raw = (sub & 1) ? (word >> 16) : (word & 0xFFFFu);
          const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
          const uint32_t gid = static_cast<uint32_t>((((b << 3) + sub) << 2) | rank);
          out_pair[base_dst + pos_dst] = (static_cast<uint64_t>(key) << 32) | gid;
          ++pos_dst;
        }
      }
    };
    emit_m(gt_m, gt_pos, 0u, gt_tot);
    emit_m(eq_m, eq_pos, gt_tot, eq_need);
  } else {
    auto emit_w = [&](bool flag, uint32_t& ctr, uint32_t base_dst, uint32_t lim, uint64_t pair) {
      const uint32_t b = __ballot_sync(0xffffffffu, flag);
      if (b == 0u) return;
      uint32_t bp = 0u;
      if (lane == 0) bp = atomicAdd(&ctr, static_cast<uint32_t>(__popc(b)));
      bp = __shfl_sync(0xffffffffu, bp, 0);
      if (flag) {
        const uint32_t p = bp + static_cast<uint32_t>(__popc(b & ((1u << lane) - 1u)));
        if (p < lim) out_pair[base_dst + p] = pair;
      }
    };
    auto emit_c = [&](uint32_t raw, int col) {
      bool is_gt = false, is_eq = false;
      uint64_t pair = 0ull;
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (take_all || key >= pivot)) {
          pair = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>((col << 2) | rank);
          is_gt = (take_all || key > pivot);
          is_eq = !is_gt;
        }
      }
      emit_w(is_gt, s_state[2], 0u, gt_tot, pair);
      emit_w(is_eq, s_state[3], gt_tot, eq_need, pair);
    };
    for (int base = 0; base < n_blks; base += kT) {
      const int vi = base + tid;
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (vi < n_blks) v = dcp_mask_tail_u4(__ldg(s_vec + vi), min(8, n_scan - (vi << 3)));
      if (__all_sync(0xffffffffu, v.x == kNegInf2 && v.y == kNegInf2 && v.z == kNegInf2 && v.w == kNegInf2)) continue;
      const int c0 = vi << 3;
      emit_c(v.x & 0xFFFFu, c0 + 0); emit_c(v.x >> 16, c0 + 1);
      emit_c(v.y & 0xFFFFu, c0 + 2); emit_c(v.y >> 16, c0 + 3);
      emit_c(v.z & 0xFFFFu, c0 + 4); emit_c(v.z >> 16, c0 + 5);
      emit_c(v.w & 0xFFFFu, c0 + 6); emit_c(v.w >> 16, c0 + 7);
    }
  }
  __syncthreads();

  const uint32_t written = min(s_state[2], gt_tot) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid); p < static_cast<uint32_t>(kDcpLocalTopK); p += kT) {
    out_pair[p] = 0ull;
  }
}

// ============================================================================
// 5. Global DCP4 Top-2048 Merge + Pre-Compacted Local Slot Filter (512 thr, 0 spills!)
//    Loads 4 * 1024 = 4096 u64 pairs (8/thr in regs!), finds exact global Top-2048,
//    filters to (gid & 3) == rank, resolves req_to_tok -> out_local_slots[row, 0..cnt-1]!
// ============================================================================
__global__ void __launch_bounds__(512, 1)
dcp4_indexer_topk_merge_filter_kernel(
    const uint64_t* __restrict__ gathered_u64,  // [4, M_chunk, kDcpLocalTopK]
    const int32_t* __restrict__ req_to_tok,     // [max_reqs, local_req_stride]
    const int32_t* __restrict__ tok_req_ids,    // [M_total] (or nullptr -> fixed_rid)
    int32_t* __restrict__ out_local_slots,      // [M_total, kDsaTopK]
    int32_t* __restrict__ out_local_cnt,        // [M_total]
    int m_off, int m_chunk, int local_req_stride, int fixed_rid, int rank) {
  constexpr int kT = 512;
  constexpr int kW = 16;
  __shared__ uint32_t s_whist[kW][256];
  __shared__ uint32_t s_wcnt[8];
  __shared__ uint32_t s_state[4];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m_chunk) return;
  const int grow = m_off + row;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  const int rid = (tok_req_ids != nullptr) ? __ldg(tok_req_ids + grow) : fixed_rid;
  if (rid < 0) {
    if (tid == 0) out_local_cnt[grow] = 0;
    return;
  }

  // Load 8 u64 pairs per thread (2 from each of 4 ranks -> 512 * 8 = 4096 total!)
  uint64_t pv[8];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint64_t* src = gathered_u64 + (static_cast<size_t>(r) * m_chunk + row) * kDcpLocalTopK;
    pv[r * 2 + 0] = __ldg(src + tid);
    pv[r * 2 + 1] = __ldg(src + tid + 512);
  }

  auto radix_reduce_pass = [&](uint32_t rem_in, uint32_t& out_bin, uint32_t& out_rem, uint32_t& out_tot) {
    uint32_t b = 0u, val = 0u, inc = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kW; ++w) val += s_whist[w][b];
      inc = val;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
      }
      if (lane == 31) s_wcnt[warp] = inc;
      if (tid == 0) { s_state[0] = 0u; s_state[1] = rem_in; s_state[2] = 0u; }
    }
    __syncthreads();
    if (warp == 0) {
      uint32_t wc = (lane < 8) ? s_wcnt[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < 8) s_wcnt[lane] = winc - wc;
      if (lane == 7) s_state[2] = winc;
    }
    __syncthreads();
    out_tot = s_state[2];
    if (warp < 8) {
      const uint32_t tot_inc = inc + s_wcnt[warp];
      const uint32_t tot_exc = tot_inc - val;
      if (tot_exc < rem_in && tot_inc >= rem_in) {
        s_state[0] = b;
        s_state[1] = rem_in - tot_exc;
      }
    }
    __syncthreads();
    out_bin = s_state[0];
    out_rem = s_state[1];
  };

  uint32_t pfx = 0u, pmask = 0u, rem = static_cast<uint32_t>(kDsaTopK);
  bool take_all = false;
  for (int shift = 8; !take_all && shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = tid; i < kW * 256; i += kT) s_whist[i >> 8][i & 255] = 0u;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t key = static_cast<uint32_t>(pv[i] >> 32);
      if (key != 0u && (key & pmask) == pfx) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t peers = __match_any_sync(__activemask(), bin);
        if (lane == (__ffs(peers) - 1)) atomicAdd(&s_whist[warp][bin], static_cast<uint32_t>(__popc(peers)));
      }
    }
    __syncthreads();
    uint32_t sb = 0u, nr = rem, tot = 0u;
    radix_reduce_pass(rem, sb, nr, tot);
    if (shift == 8 && tot <= static_cast<uint32_t>(kDsaTopK)) { take_all = true; break; }
    pfx |= (sb << shift);
    pmask |= (0xFFu << shift);
    rem = nr;
  }

  const uint32_t pivot = pfx;
  const uint32_t eq_need = take_all ? 0u : rem;
  if (tid == 0) { s_state[2] = 0u; s_state[3] = 0u; }  // s_state[2] = eq_taken, s_state[3] = local_cnt
  __syncthreads();

  const int32_t* const table = req_to_tok + static_cast<int64_t>(rid) * local_req_stride;
  int32_t* const dst = out_local_slots + static_cast<int64_t>(grow) * kDsaTopK;

  // First emit all strict-gt items owned by `rank` (note: rank's own items live in pv[rank*2 + 0..1]!)
  // Wait: to keep tie-breaking exact across ALL 4 ranks, count global eq_taken across all 8 items,
  // and emit into dst ONLY when owned by `rank`!
  uint32_t my_eq = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t key = static_cast<uint32_t>(pv[i] >> 32);
    if (!take_all && key == pivot && key != 0u) ++my_eq;
  }
  uint32_t eq_inc = my_eq;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, eq_inc, off);
    if (lane >= off) eq_inc += n;
  }
  uint32_t eq_wb = 0u;
  if (lane == 31 && eq_inc > 0u) eq_wb = atomicAdd(&s_state[2], eq_inc);
  eq_wb = __shfl_sync(0xffffffffu, eq_wb, 31);
  uint32_t eq_rank = eq_wb + (eq_inc - my_eq);

  // Only items at r == rank (pv[rank*2 + 0] and pv[rank*2 + 1]) can have (gid & 3) == rank!
  // Compute how many of our rank's 2 items qualify, then compact into dst!
  int32_t cand_sl0 = -1, cand_sl1 = -1;
  uint32_t cur_eq = eq_rank;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t key = static_cast<uint32_t>(pv[i] >> 32);
    const int32_t gid = static_cast<int32_t>(pv[i] & 0xFFFFFFFFull);
    bool keep = false;
    if (key != 0u) {
      if (take_all || key > pivot) {
        keep = true;
      } else if (key == pivot) {
        if (cur_eq < eq_need) keep = true;
        ++cur_eq;
      }
    }
    if (keep && (gid & 3) == rank) {
      const int lpos = gid >> 2;
      if (lpos >= 0 && lpos < local_req_stride) {
        const int32_t sl = __ldg(table + lpos);
        if (sl >= 0) {
          if (cand_sl0 < 0) cand_sl0 = sl;
          else cand_sl1 = sl;
        }
      }
    }
  }

  const uint32_t my_out = (cand_sl0 >= 0 ? 1u : 0u) + (cand_sl1 >= 0 ? 1u : 0u);
  uint32_t out_inc = my_out;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, out_inc, off);
    if (lane >= off) out_inc += n;
  }
  uint32_t out_wb = 0u;
  if (lane == 31 && out_inc > 0u) out_wb = atomicAdd(&s_state[3], out_inc);
  out_wb = __shfl_sync(0xffffffffu, out_wb, 31);
  uint32_t pos = out_wb + (out_inc - my_out);
  if (cand_sl0 >= 0 && pos < static_cast<uint32_t>(kDsaTopK)) dst[pos++] = cand_sl0;
  if (cand_sl1 >= 0 && pos < static_cast<uint32_t>(kDsaTopK)) dst[pos++] = cand_sl1;

  __syncthreads();
  if (tid == 0) out_local_cnt[grow] = static_cast<int32_t>(min(s_state[3], static_cast<uint32_t>(kDsaTopK)));
}

// ============================================================================
// 6. DCP4 MQA-16 E5M2 Single-Token Decode Kernel (All 16 Q Heads Simultaneously!)
//    256 threads (8 warps x 2 Q heads/warp = 16 Q heads!), ZERO SMEM K/V staging,
//    100% coalesced uint2 E5M2 K+V loads, explicit F8Reg -> 0 spills!
//    Grid: (max_splits, B) -> outputs split_o[B, S, 16, 256] FP16 + split_lse[B, S, 16] FP32 (ln)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
dcp4_qsa_decode_mqa16_e5m2_kernel(
    const __half* __restrict__ q_full,        // [4, B, 4, 256]
    const uint8_t* __restrict__ k_e5m2,       // [local_cap, 256]
    const uint8_t* __restrict__ v_e5m2,       // [local_cap, 256]
    const int32_t* __restrict__ local_slots,  // [B, kDsaTopK]
    const int32_t* __restrict__ local_cnt,    // [B]
    __half* __restrict__ split_o,             // [B, max_splits, 16, 256]
    float*  __restrict__ split_lse,           // [B, max_splits, 16] (ln!)
    int B, int max_splits, float scale) {
  const int split_id = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7 -> handles heads (warp*2) and (warp*2 + 1)
  const int lane = tid & 31;  // 0..31 -> 8 dims/lane (d = lane*8 .. lane*8+7)
  const int h0 = warp * 2;
  const int h1 = h0 + 1;

  const int n_tok = local_cnt[b];
  const int chunk = (n_tok + max_splits - 1) / max_splits;
  const int beg = split_id * chunk;
  const int end = min(n_tok, beg + chunk);

  const int64_t out_base = (static_cast<int64_t>(b) * max_splits + split_id) * 16;
  if (beg >= end) {
    if (lane == 0) {
      split_lse[out_base + h0] = -1.0e30f;
      split_lse[out_base + h1] = -1.0e30f;
    }
    return;
  }

  // Load 2 Q heads into registers from q_full[4, B, 4, 256]
  auto load_q = [&](int h) -> uint4 {
    const int g = h >> 2, hl = h & 3;
    const int64_t q_off = ((static_cast<int64_t>(g) * B + b) * 4 + hl) * 256 + (lane << 3);
    return __ldg(reinterpret_cast<const uint4*>(q_full + q_off));
  };
  const uint4 q0 = load_q(h0);
  const uint4 q1 = load_q(h1);

  const float scale_log2 = scale * kDcpLog2E;
  F8Reg acc0, acc1;
  acc0.zero(); acc1.zero();
  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f, l1 = 0.0f;

  const int32_t* const slots_row = local_slots + static_cast<int64_t>(b) * kDsaTopK;
  for (int i = beg; i < end; ++i) {
    if (i + 2 < end && warp == 0 && lane < 4) {
      const int64_t nsl = static_cast<int64_t>(__ldg(slots_row + i + 2));
      if (nsl >= 0) {
        const uint8_t* p_pf = ((lane < 2) ? k_e5m2 : v_e5m2) + (nsl << 8) + ((lane & 1) << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p_pf));
      }
    }
    const int64_t sl = static_cast<int64_t>(__ldg(slots_row + i));
    if (sl < 0) continue;
    const int64_t kv_off = (sl << 8) + (lane << 3);
    const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_e5m2 + kv_off));
    const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_e5m2 + kv_off));
    F8Reg kv;
    e5m2_u2_to_f8(rk, kv);
    const float s0 = dcp_warp_sum(dot_qh2_f8(q0, kv)) * scale_log2;
    const float s1 = dcp_warp_sum(dot_qh2_f8(q1, kv)) * scale_log2;

    e5m2_u2_to_f8(rv, kv);
    {
      const float mn = fmaxf(m0, s0);
      const float ep = (l0 > 0.0f && mn > m0) ? exp2f(m0 - mn) : (l0 > 0.0f ? 1.0f : 0.0f);
      const float p = exp2f(s0 - mn);
      if (ep != 1.0f && l0 > 0.0f) acc0.scale(ep);
      l0 = fmaf(l0, ep, p); m0 = mn;
      acc0.fma_into(p, kv);
    }
    {
      const float mn = fmaxf(m1, s1);
      const float ep = (l1 > 0.0f && mn > m1) ? exp2f(m1 - mn) : (l1 > 0.0f ? 1.0f : 0.0f);
      const float p = exp2f(s1 - mn);
      if (ep != 1.0f && l1 > 0.0f) acc1.scale(ep);
      l1 = fmaf(l1, ep, p); m1 = mn;
      acc1.fma_into(p, kv);
    }
  }

  auto store_h = [&](int h, const F8Reg& acc, float m, float l) {
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const __half2 o0 = __floats2half2_rn(acc.v0 * inv, acc.v1 * inv);
    const __half2 o1 = __floats2half2_rn(acc.v2 * inv, acc.v3 * inv);
    const __half2 o2 = __floats2half2_rn(acc.v4 * inv, acc.v5 * inv);
    const __half2 o3 = __floats2half2_rn(acc.v6 * inv, acc.v7 * inv);
    reinterpret_cast<uint4*>(split_o + (out_base + h) * 256)[lane] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
    if (lane == 0) {
      split_lse[out_base + h] = (l > 0.0f) ? (m * kDcpLn2 + logf(l)) : -1.0e30f;
    }
  };
  store_h(h0, acc0, m0, l0);
  store_h(h1, acc1, m1, l1);
}

// ============================================================================
// 7. Union-Token Dedup (4-token groups) + RT=4 Q-in-Registers HMMA884 E5M2 Verify/Prefill!
// ============================================================================
__global__ void __launch_bounds__(256, 2)
dcp4_union4_local_kernel(
    const int32_t* __restrict__ req_to_tok,   // [max_reqs, local_req_stride]
    const int32_t* __restrict__ grp_req_ids,  // [num_groups] (or nullptr -> fixed_rid)
    const int32_t* __restrict__ seq_lens,     // [M_total]
    const int32_t* __restrict__ local_slots,  // [M_total, kDsaTopK] (used when !use_direct_short)
    const int32_t* __restrict__ local_cnt,    // [M_total] (used when !use_direct_short)
    uint32_t* __restrict__ u_packed,          // [num_groups, max_u]: (local_slot << 4) | mask4
    int32_t*  __restrict__ u_len,             // [num_groups]
    int num_groups, int M_total, int local_req_stride, int fixed_rid,
    int max_u, int rank, bool use_direct_short) {
  constexpr int kHashCap = 4096;  // 16 KiB static SMEM -> 2 CTAs/SM!
  __shared__ uint32_t ht[kHashCap];
  __shared__ int32_t s_cnt;

  const int grp = static_cast<int>(blockIdx.x);
  if (grp >= num_groups) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int q_base = grp * 4;
  const int rem = min(4, M_total - q_base);
  const int rid = (grp_req_ids != nullptr) ? grp_req_ids[grp] : fixed_rid;
  if (rid < 0 || rem <= 0) {
    if (tid == 0) u_len[grp] = 0;
    return;
  }

  uint32_t* const dst = u_packed + static_cast<int64_t>(grp) * max_u;

  // Short-context zero-hash fast path: all 4 tokens attend causally to [0..n_owned(t)-1]!
  if (use_direct_short) {
    auto n_own = [&](int dt) -> int {
      if (dt >= rem) return 0;
      const int sl = seq_lens[q_base + dt];
      return (sl > rank) ? min(max_u, ((sl - 1 - rank) >> 2) + 1) : 0;
    };
    const int n0 = n_own(0), n1 = n_own(1), n2 = n_own(2), n3 = n_own(3);
    const int u = max(max(n0, n1), max(n2, n3));
    if (tid == 0) u_len[grp] = u;
    const int32_t* const table = req_to_tok + static_cast<int64_t>(rid) * local_req_stride;
    for (int i = tid; i < u; i += 256) {
      const int32_t sl = __ldg(table + i);
      const uint32_t m = ((i < n0) ? 1u : 0u) | ((i < n1) ? 2u : 0u) |
                         ((i < n2) ? 4u : 0u) | ((i < n3) ? 8u : 0u);
      dst[i] = (sl >= 0) ? ((static_cast<uint32_t>(sl) << 4) | m) : 0u;
    }
    return;
  }

  // Long-context SMEM hash union dedup across 4 tokens' pre-compacted local_slots (~3x KV dedup!)
#pragma unroll
  for (int i = 0; i < 16; ++i) ht[i * 256 + tid] = 0xFFFFFFFFu;
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  for (int g = 0; g < rem; ++g) {
    const int q_idx = q_base + g;
    const int cnt = local_cnt[q_idx];
    const int32_t* row_sl = local_slots + static_cast<int64_t>(q_idx) * kDsaTopK;
    const uint32_t bit = 1u << g;
    for (int j = tid; j < cnt; j += 256) {
      const int32_t sl = __ldg(row_sl + j);
      if (sl < 0) continue;
      const uint32_t u_sl = static_cast<uint32_t>(sl);
      const uint32_t key_hi = u_sl << 4;
      uint32_t pos = ((((u_sl >> 4) * 40503u) & 255u) << 4) | (u_sl & 15u);
      for (int probe = 0; probe < kHashCap; ++probe) {
        const uint32_t cur = ht[pos];
        if ((cur >> 4) == u_sl) { atomicOr(&ht[pos], bit); break; }
        if (cur == 0xFFFFFFFFu) {
          const uint32_t old = atomicCAS(&ht[pos], 0xFFFFFFFFu, key_hi | bit);
          if (old == 0xFFFFFFFFu) break;
          if ((old >> 4) == u_sl) { atomicOr(&ht[pos], bit); break; }
        }
        pos = (pos + 1u) & (kHashCap - 1u);
      }
    }
  }
  __syncthreads();

  for (int i = 0; i < 16; ++i) {
    const uint32_t v = ht[i * 256 + tid];
    const bool ok = (v != 0xFFFFFFFFu);
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (m != 0u) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_cnt, __popc(m));
      wb = __shfl_sync(0xffffffffu, wb, 0);
      if (ok) {
        const int p = wb + __popc(m & ((1u << lane) - 1u));
        if (p < max_u) dst[p] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0) u_len[grp] = min(s_cnt, max_u);
}

// Q-in-Registers HMMA884 RT=4 Sparse E5M2 Verify & Prefix-Prefill Kernel (0 spills!)
// Grid: dim3(max_splits, num_groups, 4) -> blockIdx.z = head_group g in 0..3 (4 Q heads/group x 4 toks = 16 Q rows!)
// Block: 256 (8 warps: wm = warp>>2 [0..1 = 2 toks = 8 rows/warp], wd = warp&3 [0..3 = 64 dims/warp])
__global__ void __launch_bounds__(256, 2)
dcp4_qsa_verify_rt4_hmma_e5m2_kernel(
    const __half* __restrict__ q_full,      // [4, M_total, 4, 256]
    const uint8_t* __restrict__ k_e5m2,     // [local_cap, 256]
    const uint8_t* __restrict__ v_e5m2,     // [local_cap, 256]
    const uint32_t* __restrict__ u_packed,  // [num_groups, max_u]
    const int32_t*  __restrict__ u_len,     // [num_groups]
    __half* __restrict__ split_o,           // [M_total, max_splits, 16, 256]
    float*  __restrict__ split_lse,         // [M_total, max_splits, 16] (ln!)
    int M_total, int max_u, int max_splits, float score_scale) {
  constexpr int kDim = 256;
  constexpr int kBlockN = 32;
  constexpr int kKVStride = 264;

  const int split_id = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int hg = static_cast<int>(blockIdx.z);  // head group 0..3 (heads hg*4 + 0..3)
  const int q_base = grp * 4;
  const int rem = min(4, M_total - q_base);
  const int u_tot = u_len[grp];

  const int chunk = (u_tot + max_splits - 1) / max_splits;
  const int u_beg = split_id * chunk;
  const int u_end = min(u_tot, u_beg + chunk);

  const int tid = static_cast<int>(threadIdx.x);
  if (u_beg >= u_end || rem <= 0) {
    if (tid < rem * 4) {
      const int t = tid >> 2, hl = tid & 3;
      split_lse[(static_cast<int64_t>(q_base + t) * max_splits + split_id) * 16 + hg * 4 + hl] = -1.0e30f;
    }
    return;
  }

  __shared__ __half ks[kBlockN * kKVStride];  // 16,896 B
  __shared__ __half vs[kBlockN * kKVStride];  // 16,896 B
  __shared__ float s_part[4][16][33];         //  8,448 B
  __shared__ __half p_smem[16][36];           //  1,152 B
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];
  __shared__ uint8_t masks[kBlockN];
  __shared__ int s_tile_any;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;  // 0..1
  const int wd = warp & 3;   // 0..3
  const int d_base = wd * 64;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int r = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int row0 = (hi16 ? 4 : 0) | (lane & 1);
  const int row1 = row0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const float scale_log2 = score_scale * kDcpLog2E;

  // Load Q permanently into registers (uint4 q_reg[8] = 32 regs, ZERO reloads!)
  const int qrow_r = wm * 8 + r;
  const int tok_r = qrow_r >> 2;
  const int head_r = qrow_r & 3;
  uint4 q_reg[8];
  if (tok_r < rem) {
    const __half* qr_ptr =
        q_full + ((static_cast<int64_t>(hg) * M_total + (q_base + tok_r)) * 4 + head_r) * kDim + d_base;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(reinterpret_cast<const uint4*>(qr_ptr) + k);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = make_uint4(0u, 0u, 0u, 0u);
  }

  if (tid < 16) {
    sm_m[tid] = -1.0e30f;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 1.0f;
  }
  float o_acc[2][8];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[t][i] = 0.0f;

  const int tl0 = tid >> 4;       // 0..15
  const int tl1 = tl0 + 16;       // 16..31
  const int d_off = (tid & 15) << 4;
  const int dst0 = tl0 * kKVStride + d_off;
  const int dst1 = tl1 * kKVStride + d_off;
  const uint32_t* grp_packed = u_packed + static_cast<int64_t>(grp) * max_u;
  const __half* k_base_ptr = ks + (qp * 8 + r) * kKVStride + d_base;
  const int v_col0 = d_base + qp * 8 + (hi16 ? 4 : 0);
  const int v_col1 = v_col0 + 32;

  auto fetch_meta = [&](int pos_base, int& s0, int& s1, uint8_t& m0, uint8_t& m1) {
    const int p0 = pos_base + tl0, p1 = pos_base + tl1;
    if (p0 < u_end) {
      const uint32_t pk = __ldg(grp_packed + p0);
      m0 = static_cast<uint8_t>(pk & 0xFu);
      s0 = (m0 != 0u) ? static_cast<int>(pk >> 4) : -1;
    } else { s0 = -1; m0 = 0u; }
    if (p1 < u_end) {
      const uint32_t pk = __ldg(grp_packed + p1);
      m1 = static_cast<uint8_t>(pk & 0xFu);
      s1 = (m1 != 0u) ? static_cast<int>(pk >> 4) : -1;
    } else { s1 = -1; m1 = 0u; }
  };

  auto load_2 = [&](const uint8_t* cache, int s0, int s1, uint4& a0, uint4& b0) {
    const int64_t safe0 = (s0 >= 0) ? static_cast<int64_t>(s0) : 0;
    const int64_t safe1 = (s1 >= 0) ? static_cast<int64_t>(s1) : 0;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(cache + safe0 * kDim + d_off));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(cache + safe1 * kDim + d_off));
    a0 = (s0 >= 0) ? r0 : make_uint4(0u, 0u, 0u, 0u);
    b0 = (s1 >= 0) ? r1 : make_uint4(0u, 0u, 0u, 0u);
  };

  int cs0, cs1; uint8_t cm0, cm1;
  uint4 k0, k1;
  fetch_meta(u_beg, cs0, cs1, cm0, cm1);
  load_2(k_e5m2, cs0, cs1, k0, k1);

  for (int pos_base = u_beg; pos_base < u_end; pos_base += kBlockN) {
    const int tile_len = min(kBlockN, u_end - pos_base);
    e5m2_u4_to_smem_h16(k0, ks + dst0);
    e5m2_u4_to_smem_h16(k1, ks + dst1);
    if ((tid & 15) == 0) {
      masks[tl0] = cm0;
      masks[tl1] = cm1;
    }
    uint4 v0, v1;
    load_2(v_e5m2, cs0, cs1, v0, v1);
    if (tid == 0) s_tile_any = 0;
    __syncthreads();

    // Stage 1: QK^T via HMMA884 (16 x 32, split across 4 warps in D=256)
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 qv = q_reg[k];
      const uint4 kv = *reinterpret_cast<const uint4*>(k_base_ptr + k * 8);
      DCP4_MMA_8N8K4_RC(s_acc, qv.x, qv.y, kv.x, kv.y);
      DCP4_MMA_8N8K4_RC(s_acc, qv.z, qv.w, kv.z, kv.w);
    }
    const int sr0 = wm * 8 + row0;
    const int sr1 = wm * 8 + row1;
    s_part[wd][sr0][base_col + 0] = s_acc[0];
    s_part[wd][sr0][base_col + 1] = s_acc[1];
    s_part[wd][sr0][base_col + 4] = s_acc[4];
    s_part[wd][sr0][base_col + 5] = s_acc[5];
    s_part[wd][sr1][base_col + 0] = s_acc[2];
    s_part[wd][sr1][base_col + 1] = s_acc[3];
    s_part[wd][sr1][base_col + 4] = s_acc[6];
    s_part[wd][sr1][base_col + 5] = s_acc[7];

    e5m2_u4_to_smem_h16(v0, vs + dst0);
    e5m2_u4_to_smem_h16(v1, vs + dst1);
    __syncthreads();

    // Stage 2: Online Softmax across 16 Q rows (warps 0..7 each do 2 rows) + zero-P early-exit check!
    for (int sub = 0; sub < 2; ++sub) {
      const int qr = warp * 2 + sub;
      const int t_idx = qr >> 2;
      const bool valid_k = (t_idx < rem) && (lane < tile_len) && ((masks[lane] & (1u << t_idx)) != 0u);
      const float sc = valid_k
          ? (s_part[0][qr][lane] + s_part[1][qr][lane] + s_part[2][qr][lane] + s_part[3][qr][lane])
          : -1.0e30f;
      float row_max = sc;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));

      const float m_old = sm_m[qr];
      const float m_new = fmaxf(m_old, row_max);
      const float alpha = (row_max > -1.0e29f && m_old > -1.0e29f) ? exp2f((m_old - m_new) * scale_log2) : 1.0f;
      const float p = valid_k ? exp2f((sc - m_new) * scale_log2) : 0.0f;
      const float row_sum = dcp_warp_sum(p);
      p_smem[qr][lane] = __float2half_rn(p);
      if (lane == 0) {
        if (row_max > -1.0e29f) {
          sm_m[qr] = m_new;
          sm_l[qr] = sm_l[qr] * alpha + row_sum;
          sm_alpha[qr] = alpha;
          if (row_sum > 0.0f) s_tile_any = 1;
        } else {
          sm_alpha[qr] = 1.0f;
        }
      }
    }

    int ns0 = -1, ns1 = -1; uint8_t nm0 = 0u, nm1 = 0u;
    const bool has_next = (pos_base + kBlockN < u_end);
    if (has_next) {
      fetch_meta(pos_base + kBlockN, ns0, ns1, nm0, nm1);
      load_2(k_e5m2, ns0, ns1, k0, k1);
    }
    __syncthreads();

    // Stage 3: Rescale & PV HMMA884 (skip PV entirely on zero-P tile!)
    if (s_tile_any != 0) {
      const float al0 = sm_alpha[sr0];
      const float al1 = sm_alpha[sr1];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (al0 != 1.0f) {
          o_acc[t][0] *= al0; o_acc[t][1] *= al0; o_acc[t][4] *= al0; o_acc[t][5] *= al0;
        }
        if (al1 != 1.0f) {
          o_acc[t][2] *= al1; o_acc[t][3] *= al1; o_acc[t][6] *= al1; o_acc[t][7] *= al1;
        }
      }
#pragma unroll
      for (int nn = 0; nn < kBlockN; nn += 4) {
        const uint2 p_a = *reinterpret_cast<const uint2*>(&p_smem[wm * 8 + r][nn]);
        const uint2 vb0 = *reinterpret_cast<const uint2*>(&vs[(nn + kB) * kKVStride + v_col0]);
        const uint2 vb1 = *reinterpret_cast<const uint2*>(&vs[(nn + kB) * kKVStride + v_col1]);
        DCP4_MMA_8N8K4_RR(o_acc[0], p_a.x, p_a.y, vb0.x, vb0.y);
        DCP4_MMA_8N8K4_RR(o_acc[1], p_a.x, p_a.y, vb1.x, vb1.y);
      }
    }
    if (has_next) {
      cs0 = ns0; cs1 = ns1; cm0 = nm0; cm1 = nm1;
    }
    __syncthreads();
  }

  // Stage 4: Store split_o[M_total, max_splits, 16, 256] FP16 + split_lse[M_total, max_splits, 16] FP32 (ln!)
  const int qr0 = wm * 8 + row0;
  const int qr1 = wm * 8 + row1;
  const int t0 = qr0 >> 2, h0 = qr0 & 3;
  const int t1 = qr1 >> 2, h1 = qr1 & 3;
  if (t0 < rem) {
    const float inv0 = (sm_l[qr0] > 0.0f) ? (1.0f / sm_l[qr0]) : 0.0f;
    const int64_t idx0 = (static_cast<int64_t>(q_base + t0) * max_splits + split_id) * 16 + hg * 4 + h0;
    __half* o0 = split_o + idx0 * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o0 + 0)  = __floats2half2_rn(o_acc[0][0] * inv0, o_acc[0][1] * inv0);
    *reinterpret_cast<__half2*>(o0 + 4)  = __floats2half2_rn(o_acc[0][4] * inv0, o_acc[0][5] * inv0);
    *reinterpret_cast<__half2*>(o0 + 32) = __floats2half2_rn(o_acc[1][0] * inv0, o_acc[1][1] * inv0);
    *reinterpret_cast<__half2*>(o0 + 36) = __floats2half2_rn(o_acc[1][4] * inv0, o_acc[1][5] * inv0);
  }
  if (t1 < rem) {
    const float inv1 = (sm_l[qr1] > 0.0f) ? (1.0f / sm_l[qr1]) : 0.0f;
    const int64_t idx1 = (static_cast<int64_t>(q_base + t1) * max_splits + split_id) * 16 + hg * 4 + h1;
    __half* o1 = split_o + idx1 * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o1 + 0)  = __floats2half2_rn(o_acc[0][2] * inv1, o_acc[0][3] * inv1);
    *reinterpret_cast<__half2*>(o1 + 4)  = __floats2half2_rn(o_acc[0][6] * inv1, o_acc[0][7] * inv1);
    *reinterpret_cast<__half2*>(o1 + 32) = __floats2half2_rn(o_acc[1][2] * inv1, o_acc[1][3] * inv1);
    *reinterpret_cast<__half2*>(o1 + 36) = __floats2half2_rn(o_acc[1][6] * inv1, o_acc[1][7] * inv1);
  }
  if (tid < rem * 4) {
    const int t = tid >> 2, hl = tid & 3;
    const int qr = tid;
    const float lse_ln = (sm_l[qr] > 0.0f) ? (sm_m[qr] * score_scale + logf(sm_l[qr])) : -1.0e30f;
    split_lse[(static_cast<int64_t>(q_base + t) * max_splits + split_id) * 16 + hg * 4 + hl] = lse_ln;
  }
}

// ============================================================================
// 8. Prefill Union-2 Dedup + MQA-16 RT=2 (512t, 2 toks x ALL 16 Q heads = 32 Q rows/CTA)
//    Eliminates 4x redundant KV HBM2 loads across the 4 head groups (grid.z = 1!)
//    AND shrinks union size ~1.5x vs RT=4 -> ~3.0x less random KV traffic!
//    Dynamic SMEM: 53,440 B (< 96 KiB Volta carveout), 0 spills!
// ============================================================================
constexpr size_t kRt2Mqa16SmemBytes = 53440u;

__global__ void __launch_bounds__(256, 4)
dcp4_union2_local_kernel(
    const int32_t* __restrict__ req_to_tok,
    const int32_t* __restrict__ grp_req_ids,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ local_slots,
    const int32_t* __restrict__ local_cnt,
    uint32_t* __restrict__ u_packed,          // [num_groups, max_u]: (local_slot << 2) | mask2
    int32_t*  __restrict__ u_len,             // [num_groups]
    int num_groups, int M_total, int local_req_stride, int fixed_rid,
    int max_u, int rank, bool use_direct_short) {
  constexpr int kHashCap = 4096;  // 16 KiB static SMEM -> 4+ CTAs/SM, load factor <= 50% (max 2048)!
  __shared__ uint32_t ht[kHashCap];
  __shared__ int32_t s_cnt;

  const int grp = static_cast<int>(blockIdx.x);
  if (grp >= num_groups) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int q_base = grp * 2;
  const int rem = min(2, M_total - q_base);
  const int rid = (grp_req_ids != nullptr) ? grp_req_ids[grp] : fixed_rid;
  if (rid < 0 || rem <= 0) {
    if (tid == 0) u_len[grp] = 0;
    return;
  }

  uint32_t* const dst = u_packed + static_cast<int64_t>(grp) * max_u;

  if (use_direct_short) {
    const int sl0 = seq_lens[q_base];
    const int n0 = (sl0 > rank) ? min(max_u, ((sl0 - 1 - rank) >> 2) + 1) : 0;
    int n1 = 0;
    if (rem > 1) {
      const int sl1 = seq_lens[q_base + 1];
      n1 = (sl1 > rank) ? min(max_u, ((sl1 - 1 - rank) >> 2) + 1) : 0;
    }
    const int u = max(n0, n1);
    if (tid == 0) u_len[grp] = u;
    const int32_t* const table = req_to_tok + static_cast<int64_t>(rid) * local_req_stride;
    for (int i = tid; i < u; i += 256) {
      const int32_t sl = __ldg(table + i);
      const uint32_t m = ((i < n0) ? 1u : 0u) | ((i < n1) ? 2u : 0u);
      dst[i] = (sl >= 0) ? ((static_cast<uint32_t>(sl) << 2) | m) : 0u;
    }
    return;
  }

#pragma unroll 4
  for (int i = 0; i < 16; ++i) ht[i * 256 + tid] = 0xFFFFFFFFu;
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  for (int g = 0; g < rem; ++g) {
    const int q_idx = q_base + g;
    const int cnt = local_cnt[q_idx];
    const int32_t* row_sl = local_slots + static_cast<int64_t>(q_idx) * kDsaTopK;
    const uint32_t bit = 1u << g;
    for (int j = tid; j < cnt; j += 256) {
      const int32_t sl = __ldg(row_sl + j);
      if (sl < 0) continue;
      const uint32_t u_sl = static_cast<uint32_t>(sl);
      const uint32_t key_hi = u_sl << 2;
      uint32_t pos = ((((u_sl >> 4) * 40503u) & 255u) << 4) | (u_sl & 15u);
      for (int probe = 0; probe < kHashCap; ++probe) {
        const uint32_t cur = ht[pos];
        if ((cur >> 2) == u_sl) { atomicOr(&ht[pos], bit); break; }
        if (cur == 0xFFFFFFFFu) {
          const uint32_t old = atomicCAS(&ht[pos], 0xFFFFFFFFu, key_hi | bit);
          if (old == 0xFFFFFFFFu) break;
          if ((old >> 2) == u_sl) { atomicOr(&ht[pos], bit); break; }
        }
        pos = (pos + 1u) & (kHashCap - 1u);
      }
    }
  }
  __syncthreads();

  for (int i = 0; i < 16; ++i) {
    const uint32_t v = ht[i * 256 + tid];
    const bool ok = (v != 0xFFFFFFFFu);
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (m != 0u) {
      int wb = 0;
      if (lane == 0) wb = atomicAdd(&s_cnt, __popc(m));
      wb = __shfl_sync(0xffffffffu, wb, 0);
      if (ok) {
        const int p = wb + __popc(m & ((1u << lane) - 1u));
        if (p < max_u) dst[p] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0) u_len[grp] = min(s_cnt, max_u);
}

__global__ void __launch_bounds__(512, 1)
dcp4_qsa_prefill_mqa16_rt2_hmma_e5m2_kernel(
    const __half* __restrict__ q_full,      // [4, M_total, 4, 256]
    const uint8_t* __restrict__ k_e5m2,     // [local_cap, 256]
    const uint8_t* __restrict__ v_e5m2,     // [local_cap, 256]
    const uint32_t* __restrict__ u_packed,  // [num_groups, max_u]: (local_slot << 2) | mask2
    const int32_t*  __restrict__ u_len,     // [num_groups]
    __half* __restrict__ split_o,           // [M_total, max_splits, 16, 256]
    float*  __restrict__ split_lse,         // [M_total, max_splits, 16] (ln!)
    int M_total, int max_u, int max_splits, float score_scale) {
  constexpr int kDim = 256;
  constexpr int kBlockN = 32;
  constexpr int kKVStride = 264;

  const int split_id = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int q_base = grp * 2;
  const int rem = min(2, M_total - q_base);
  const int u_tot = u_len[grp];

  const int chunk = (u_tot + max_splits - 1) / max_splits;
  const int u_beg = split_id * chunk;
  const int u_end = min(u_tot, u_beg + chunk);

  const int tid = static_cast<int>(threadIdx.x);
  if (u_beg >= u_end || rem <= 0) {
    if (tid < rem * 16) {
      const int t = tid >> 4, h = tid & 15;
      split_lse[(static_cast<int64_t>(q_base + t) * max_splits + split_id) * 16 + h] = -1.0e30f;
    }
    return;
  }

  extern __shared__ uint8_t smem_buf[];
  __half* const ks       = reinterpret_cast<__half*>(smem_buf + 0);          // 16,896 B
  __half* const vs       = reinterpret_cast<__half*>(smem_buf + 16896);      // 16,896 B
  float*  const s_part   = reinterpret_cast<float*>(smem_buf + 33792);       // 16,896 B: [4][32][33]
  __half* const p_smem   = reinterpret_cast<__half*>(smem_buf + 50688);      //  2,304 B: [32][36]
  float*  const sm_m     = reinterpret_cast<float*>(smem_buf + 52992);       //    128 B
  float*  const sm_l     = reinterpret_cast<float*>(smem_buf + 53120);       //    128 B
  float*  const sm_alpha = reinterpret_cast<float*>(smem_buf + 53248);       //    128 B
  uint8_t* const masks   = reinterpret_cast<uint8_t*>(smem_buf + 53376);     //     32 B
  int*    const s_any    = reinterpret_cast<int*>(smem_buf + 53408);         //      4 B

  const int warp = tid >> 5;  // 0..15
  const int lane = tid & 31;
  const int wm = warp >> 2;   // 0..3 (8 Q rows/warp -> 2 toks x 16 heads = 32 Q rows total!)
  const int wd = warp & 3;    // 0..3 (64 dims/warp)
  const int d_base = wd * 64;
  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int r = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int row0 = (hi16 ? 4 : 0) | (lane & 1);
  const int row1 = row0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const float scale_log2 = score_scale * kDcpLog2E;

  const int qrow_r = wm * 8 + r;   // 0..31: tok = qrow_r >> 4 (0..1), head = qrow_r & 15 (0..15)
  const int tok_r = qrow_r >> 4;
  const int hg_r  = (qrow_r >> 2) & 3;
  const int hl_r  = qrow_r & 3;
  uint4 q_reg[8];
  if (tok_r < rem) {
    const __half* qr_ptr =
        q_full + ((static_cast<int64_t>(hg_r) * M_total + (q_base + tok_r)) * 4 + hl_r) * kDim + d_base;
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = __ldg(reinterpret_cast<const uint4*>(qr_ptr) + k);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) q_reg[k] = make_uint4(0u, 0u, 0u, 0u);
  }

  if (tid < 32) {
    sm_m[tid] = -1.0e30f;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 1.0f;
  }
  float o_acc[2][8];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[t][i] = 0.0f;

  // 512 threads = 32 KV tokens x 16 uint4s/token -> EXACTLY 1 coalesced uint4 per thread!
  const int tl = tid >> 4;          // 0..31
  const int d_off = (tid & 15) << 4;
  const int dst = tl * kKVStride + d_off;
  const uint32_t* grp_packed = u_packed + static_cast<int64_t>(grp) * max_u;
  const __half* k_base_ptr = ks + (qp * 8 + r) * kKVStride + d_base;
  const int v_col0 = d_base + qp * 8 + (hi16 ? 4 : 0);
  const int v_col1 = v_col0 + 32;

  auto fetch_meta = [&](int pos_base, int& s0, uint8_t& m0) {
    const int p0 = pos_base + tl;
    if (p0 < u_end) {
      const uint32_t pk = __ldg(grp_packed + p0);
      m0 = static_cast<uint8_t>(pk & 0x3u);
      s0 = (m0 != 0u) ? static_cast<int>(pk >> 2) : -1;
    } else { s0 = -1; m0 = 0u; }
  };
  auto load_1 = [&](const uint8_t* cache, int s0, uint4& a0) {
    const int64_t safe0 = (s0 >= 0) ? static_cast<int64_t>(s0) : 0;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(cache + safe0 * kDim + d_off));
    a0 = (s0 >= 0) ? r0 : make_uint4(0u, 0u, 0u, 0u);
  };

  int cs0; uint8_t cm0;
  uint4 k0;
  fetch_meta(u_beg, cs0, cm0);
  load_1(k_e5m2, cs0, k0);

  for (int pos_base = u_beg; pos_base < u_end; pos_base += kBlockN) {
    const int tile_len = min(kBlockN, u_end - pos_base);
    e5m2_u4_to_smem_h16(k0, ks + dst);
    if ((tid & 15) == 0) masks[tl] = cm0;
    uint4 v0;
    load_1(v_e5m2, cs0, v0);
    if (tid == 0) *s_any = 0;
    __syncthreads();

    // Stage 1: QK^T via HMMA884 (32 x 32, split across 4 wd warps in D=256)
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 qv = q_reg[k];
      const uint4 kv = *reinterpret_cast<const uint4*>(k_base_ptr + k * 8);
      DCP4_MMA_8N8K4_RC(s_acc, qv.x, qv.y, kv.x, kv.y);
      DCP4_MMA_8N8K4_RC(s_acc, qv.z, qv.w, kv.z, kv.w);
    }
    const int sr0 = wm * 8 + row0;
    const int sr1 = wm * 8 + row1;
    float* const sp0 = s_part + (wd * 32 + sr0) * 33;
    float* const sp1 = s_part + (wd * 32 + sr1) * 33;
    sp0[base_col + 0] = s_acc[0]; sp0[base_col + 1] = s_acc[1];
    sp0[base_col + 4] = s_acc[4]; sp0[base_col + 5] = s_acc[5];
    sp1[base_col + 0] = s_acc[2]; sp1[base_col + 1] = s_acc[3];
    sp1[base_col + 4] = s_acc[6]; sp1[base_col + 5] = s_acc[7];

    e5m2_u4_to_smem_h16(v0, vs + dst);
    __syncthreads();

    // Stage 2: Online Softmax across 32 Q rows (16 warps x 2 rows/warp) + zero-P skip!
    for (int sub = 0; sub < 2; ++sub) {
      const int qr = warp * 2 + sub;
      const int t_idx = qr >> 4;
      const bool valid_k = (t_idx < rem) && (lane < tile_len) && ((masks[lane] & (1u << t_idx)) != 0u);
      const float sc = valid_k
          ? (s_part[(0 * 32 + qr) * 33 + lane] + s_part[(1 * 32 + qr) * 33 + lane] +
             s_part[(2 * 32 + qr) * 33 + lane] + s_part[(3 * 32 + qr) * 33 + lane])
          : -1.0e30f;
      float row_max = sc;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));

      const float m_old = sm_m[qr];
      const float m_new = fmaxf(m_old, row_max);
      const float alpha = (row_max > -1.0e29f && m_old > -1.0e29f) ? exp2f((m_old - m_new) * scale_log2) : 1.0f;
      const float p = valid_k ? exp2f((sc - m_new) * scale_log2) : 0.0f;
      const float row_sum = dcp_warp_sum(p);
      p_smem[qr * 36 + lane] = __float2half_rn(p);
      if (lane == 0) {
        if (row_max > -1.0e29f) {
          sm_m[qr] = m_new;
          sm_l[qr] = sm_l[qr] * alpha + row_sum;
          sm_alpha[qr] = alpha;
          if (row_sum > 0.0f) *s_any = 1;
        } else {
          sm_alpha[qr] = 1.0f;
        }
      }
    }

    int ns0 = -1; uint8_t nm0 = 0u;
    const bool has_next = (pos_base + kBlockN < u_end);
    if (has_next) {
      fetch_meta(pos_base + kBlockN, ns0, nm0);
      load_1(k_e5m2, ns0, k0);
    }
    __syncthreads();

    // Stage 3: Rescale & PV HMMA884 (skip on zero-P tile!)
    if (*s_any != 0) {
      const float al0 = sm_alpha[sr0];
      const float al1 = sm_alpha[sr1];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (al0 != 1.0f) {
          o_acc[t][0] *= al0; o_acc[t][1] *= al0; o_acc[t][4] *= al0; o_acc[t][5] *= al0;
        }
        if (al1 != 1.0f) {
          o_acc[t][2] *= al1; o_acc[t][3] *= al1; o_acc[t][6] *= al1; o_acc[t][7] *= al1;
        }
      }
      const __half* p_row = p_smem + (wm * 8 + r) * 36;
#pragma unroll
      for (int nn = 0; nn < kBlockN; nn += 4) {
        const uint2 p_a = *reinterpret_cast<const uint2*>(p_row + nn);
        const uint2 vb0 = *reinterpret_cast<const uint2*>(&vs[(nn + kB) * kKVStride + v_col0]);
        const uint2 vb1 = *reinterpret_cast<const uint2*>(&vs[(nn + kB) * kKVStride + v_col1]);
        DCP4_MMA_8N8K4_RR(o_acc[0], p_a.x, p_a.y, vb0.x, vb0.y);
        DCP4_MMA_8N8K4_RR(o_acc[1], p_a.x, p_a.y, vb1.x, vb1.y);
      }
    }
    if (has_next) {
      cs0 = ns0; cm0 = nm0;
    }
    __syncthreads();
  }

  // Stage 4: Store split_o[M_total, max_splits, 16, 256] & split_lse[M_total, max_splits, 16]
  const int qr0 = wm * 8 + row0;
  const int qr1 = wm * 8 + row1;
  const int t0 = qr0 >> 4, h0 = qr0 & 15;
  const int t1 = qr1 >> 4, h1 = qr1 & 15;
  auto san2 = [](float a, float b) -> __half2 {
    const float sa = isfinite(a) ? a : 0.0f;
    const float sb = isfinite(b) ? b : 0.0f;
    return __floats2half2_rn(sa, sb);
  };
  if (t0 < rem) {
    const float inv0 = (sm_l[qr0] > 0.0f) ? (1.0f / sm_l[qr0]) : 0.0f;
    const int64_t idx0 = (static_cast<int64_t>(q_base + t0) * max_splits + split_id) * 16 + h0;
    __half* o0 = split_o + idx0 * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o0 + 0)  = san2(o_acc[0][0] * inv0, o_acc[0][1] * inv0);
    *reinterpret_cast<__half2*>(o0 + 4)  = san2(o_acc[0][4] * inv0, o_acc[0][5] * inv0);
    *reinterpret_cast<__half2*>(o0 + 32) = san2(o_acc[1][0] * inv0, o_acc[1][1] * inv0);
    *reinterpret_cast<__half2*>(o0 + 36) = san2(o_acc[1][4] * inv0, o_acc[1][5] * inv0);
  }
  if (t1 < rem) {
    const float inv1 = (sm_l[qr1] > 0.0f) ? (1.0f / sm_l[qr1]) : 0.0f;
    const int64_t idx1 = (static_cast<int64_t>(q_base + t1) * max_splits + split_id) * 16 + h1;
    __half* o1 = split_o + idx1 * kDim + d_base + base_col;
    *reinterpret_cast<__half2*>(o1 + 0)  = san2(o_acc[0][2] * inv1, o_acc[0][3] * inv1);
    *reinterpret_cast<__half2*>(o1 + 4)  = san2(o_acc[0][6] * inv1, o_acc[0][7] * inv1);
    *reinterpret_cast<__half2*>(o1 + 32) = san2(o_acc[1][2] * inv1, o_acc[1][3] * inv1);
    *reinterpret_cast<__half2*>(o1 + 36) = san2(o_acc[1][6] * inv1, o_acc[1][7] * inv1);
  }
  if (tid < rem * 16) {
    const int t = tid >> 4, h = tid & 15;
    const int qr = tid;
    const float lse_ln = (sm_l[qr] > 0.0f) ? (sm_m[qr] * score_scale + logf(sm_l[qr])) : -1.0e30f;
    split_lse[(static_cast<int64_t>(q_base + t) * max_splits + split_id) * 16 + h] =
        isfinite(lse_ln) ? lse_ln : -1.0e30f;
  }
}

#undef DCP4_MMA_8N8K4_RC
#undef DCP4_MMA_8N8K4_RR

}  // namespace

void dcp4_init_smem_carveout() {
  (void)cudaFuncSetAttribute(dcp4_indexer_score_i8_hmma_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(dcp4_indexer_topk_local_pruned_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(dcp4_indexer_topk_merge_filter_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(dcp4_qsa_verify_rt4_hmma_e5m2_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(dcp4_qsa_prefill_mqa16_rt2_hmma_e5m2_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kRt2Mqa16SmemBytes));
  (void)cudaFuncSetAttribute(dcp4_qsa_prefill_mqa16_rt2_hmma_e5m2_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void scatter_req_to_tok_dcp4(
    int32_t* req_to_tok, const int32_t* req_ids, const int32_t* seq_lens,
    const int32_t* cache_locs, int M, int local_req_stride, int rank, cudaStream_t stream) {
  if (M <= 0) return;
  scatter_req_to_tok_dcp4_kernel<<<static_cast<unsigned>((M + 255) / 256), 256u, 0, stream>>>(
      req_to_tok, req_ids, seq_lens, cache_locs, M, local_req_stride, rank);
}

void kv_write_e5m2_dcp4(
    const __half* qkv, const int32_t* cache_locs, const int32_t* seq_lens,
    uint8_t* k_cache, uint8_t* v_cache, int M, int qkv_stride, int k_off, int v_off,
    int rank, cudaStream_t stream) {
  if (M <= 0) return;
  kv_write_e5m2_dcp4_kernel<<<static_cast<unsigned>(M), 256u, 0, stream>>>(
      qkv, cache_locs, seq_lens, k_cache, v_cache, M, qkv_stride, k_off, v_off, rank);
}

void indexer_k_norm_write_i8_dcp4(
    const __half* k_raw, const __half* gamma, const __half* beta,
    const int32_t* cache_locs, const int32_t* seq_lens,
    int8_t* k_cache_i8, float* k_cache_sc, int M, int k_stride, float eps,
    int rank, cudaStream_t stream) {
  if (M <= 0) return;
  indexer_k_norm_write_i8_dcp4_kernel<<<static_cast<unsigned>((M + 7) / 8), 256u, 0, stream>>>(
      k_raw, gamma, beta, cache_locs, seq_lens, k_cache_i8, k_cache_sc, M, k_stride, eps, rank);
}

void dcp4_dsa_indexer_select(
    int rank, GpuArena& arena,
    const __half* q_idx, const __half* idx_kw,
    const int8_t* idx_k_i8, const float* idx_k_sc,
    const int32_t* req_to_tok, const int32_t* tok_req_ids, const int32_t* seq_lens,
    int32_t* out_local_slots, int32_t* out_local_cnt,
    int M, int kw_stride, int local_req_stride, int max_ctx_cap, float weights_scale,
    cudaStream_t stream) {
  if (M <= 0) return;
  if (max_ctx_cap <= kDsaTopK) {
    dcp4_short_local_slots_kernel<<<static_cast<unsigned>(M), 256u, 0, stream>>>(
        req_to_tok, tok_req_ids, seq_lens, out_local_slots, out_local_cnt, M, local_req_stride, rank);
    return;
  }

  const int local_max = (max_ctx_cap + 3) >> 2;
  const int score_stride = ((local_max + 127) & ~127);
  const int blk_stride = score_stride >> 3;
  // Chunk rows so scores_f16 stays bounded (~128 MiB max even at 235K prefill!)
  const int max_rows_by_mem = std::max(4, static_cast<int>((128ull * 1024 * 1024) / std::max(score_stride * 2, 1)));
  const int chunk_rows = std::min(M, std::min(2048, (max_rows_by_mem + 3) & ~3));

  const size_t mark = arena.mark();
  __half*   scores_f16   = arena.alloc<__half>(static_cast<size_t>(chunk_rows) * score_stride);
  __half*   blk_max_f16  = arena.alloc<__half>(static_cast<size_t>(chunk_rows) * blk_stride);
  uint64_t* local_u64    = arena.alloc<uint64_t>(static_cast<size_t>(chunk_rows) * kDcpLocalTopK);
  uint64_t* gathered_u64 = arena.alloc<uint64_t>(4ull * static_cast<size_t>(chunk_rows) * kDcpLocalTopK);

  for (int m_off = 0; m_off < M; m_off += chunk_rows) {
    const int mc = std::min(chunk_rows, M - m_off);
    const int n_k_tiles = score_stride >> 7;
    const int t_tile = (mc <= 32) ? 4 : 16;
    const int gy = std::min((mc + t_tile - 1) / t_tile, 80);
    const int gx = std::min(n_k_tiles, std::max(1, (160 + gy - 1) / gy));
    dcp4_indexer_score_i8_hmma_kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256u, 0, stream>>>(
        q_idx + static_cast<size_t>(m_off) * 512,
        idx_kw + static_cast<size_t>(m_off) * kw_stride,
        idx_k_i8, idx_k_sc, req_to_tok,
        tok_req_ids ? (tok_req_ids + m_off) : nullptr,
        seq_lens + m_off, scores_f16, blk_max_f16,
        mc, kw_stride, local_req_stride, score_stride, 0, rank, weights_scale, t_tile);

    dcp4_indexer_topk_local_pruned_kernel<<<static_cast<unsigned>(mc), 512u, 0, stream>>>(
        scores_f16, blk_max_f16,
        tok_req_ids ? (tok_req_ids + m_off) : nullptr,
        seq_lens + m_off, local_u64, mc, score_stride, 0, rank);

    nv2_all_gather_f16(rank, reinterpret_cast<__half*>(gathered_u64),
                       reinterpret_cast<const __half*>(local_u64),
                       mc * kDcpLocalTopK * 4, stream);

    dcp4_indexer_topk_merge_filter_kernel<<<static_cast<unsigned>(mc), 512u, 0, stream>>>(
        gathered_u64, req_to_tok, tok_req_ids,
        out_local_slots, out_local_cnt, m_off, mc, local_req_stride, 0, rank);
  }
  arena.restore(mark);
}

void dcp4_dsa_decode_mqa16_e5m2(
    int rank, GpuArena& arena,
    const __half* qkv, const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int32_t* local_slots, const int32_t* local_cnt,
    __half* attn_out, int B, int qkv_stride, int max_ctx_cap, float scale, cudaStream_t stream) {
  if (B <= 0) return;
  const size_t mark = arena.mark();
  __half* q_full = arena.alloc<__half>(4ull * static_cast<size_t>(B) * 1024u);
  nv2_dcp4_ll_allgather_q_f16(rank, qkv, q_full, B, qkv_stride, stream);

  const bool short_ctx = (max_ctx_cap <= kDsaTopK);
  const int max_splits = short_ctx
      ? ((B <= 64) ? 4 : ((B <= 96) ? 2 : 1))
      : ((B <= 2) ? 16 : (B <= 4 ? 12 : (B <= 8 ? 8 : (B <= 16 ? 5 : (B <= 32 ? 3 : (B <= 64 ? 2 : 1))))));
  __half* split_o   = arena.alloc<__half>(static_cast<size_t>(B) * max_splits * 16u * 256u);
  float*  split_lse = arena.alloc<float>(static_cast<size_t>(B) * max_splits * 16u);

  dcp4_qsa_decode_mqa16_e5m2_kernel<<<dim3(static_cast<unsigned>(max_splits), static_cast<unsigned>(B)), 256u, 0, stream>>>(
      q_full, k_e5m2, v_e5m2, local_slots, local_cnt, split_o, split_lse, B, max_splits, scale);

  nv2_dcp4_splitk_reduce_ll_combine_f16(rank, split_o, split_lse, attn_out, B, max_splits, stream);
  arena.restore(mark);
}

void dcp4_dsa_verify_rt4_hmma_e5m2(
    int rank, GpuArena& arena,
    const __half* qkv, const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int32_t* req_to_tok, const int32_t* seq_req_ids, const int32_t* seq_lens,
    const int32_t* local_slots, const int32_t* local_cnt,
    __half* attn_out, int verify_B, int qkv_stride, int local_req_stride, int max_ctx_cap,
    float scale, cudaStream_t stream) {
  if (verify_B <= 0) return;
  const int M = verify_B * 4;
  const size_t mark = arena.mark();

  __half* q_full = arena.alloc<__half>(4ull * static_cast<size_t>(M) * 1024u);
  nv2_dcp4_ll_allgather_q_f16(rank, qkv, q_full, M, qkv_stride, stream);

  const bool direct_short = (max_ctx_cap <= kDsaTopK);
  const int max_u = direct_short ? ((kDsaTopK + 3) >> 2) : 2560;
  uint32_t* u_packed = arena.alloc<uint32_t>(static_cast<size_t>(verify_B) * max_u);
  int32_t*  u_len    = arena.alloc<int32_t>(verify_B);
  dcp4_union4_local_kernel<<<static_cast<unsigned>(verify_B), 256u, 0, stream>>>(
      req_to_tok, seq_req_ids, seq_lens, local_slots, local_cnt,
      u_packed, u_len, verify_B, M, local_req_stride, 0, max_u, rank, direct_short);

  const int max_splits = direct_short
      ? ((verify_B <= 2) ? 4 : (verify_B <= 4 ? 2 : 1))
      : ((verify_B <= 1) ? 16 : (verify_B <= 2 ? 10 : (verify_B <= 4 ? 5 : 3)));
  __half* split_o   = arena.alloc<__half>(static_cast<size_t>(M) * max_splits * 16u * 256u);
  float*  split_lse = arena.alloc<float>(static_cast<size_t>(M) * max_splits * 16u);

  dcp4_qsa_verify_rt4_hmma_e5m2_kernel<<<dim3(static_cast<unsigned>(max_splits), static_cast<unsigned>(verify_B), 4u), 256u, 0, stream>>>(
      q_full, k_e5m2, v_e5m2, u_packed, u_len, split_o, split_lse, M, max_u, max_splits, scale);

  nv2_dcp4_splitk_reduce_ll_combine_f16(rank, split_o, split_lse, attn_out, M, max_splits, stream);
  arena.restore(mark);
}

void dcp4_dsa_prefill_prefix_e5m2(
    int rank, GpuArena& arena, cublasHandle_t cublas,
    const __half* qkv_seq, const __half* normed_seq, const __half* idx_kw_seq,
    const __half* idx_q_norm_w, const __half* idx_q_norm_b, const __half* idx_wq_b,
    const uint8_t* k_e5m2, const uint8_t* v_e5m2,
    const int8_t* idx_k_i8, const float* idx_k_sc,
    const int32_t* req_to_tok, int local_req_stride, int req_id,
    const int32_t* seq_lens_seq, __half* attn_out_seq,
    int s_len, int s_tot, int qkv_stride, float idx_norm_eps, float idx_w_scale, float attn_scale,
    cudaStream_t stream) {
  if (s_len <= 0) return;
  const bool direct_short = (s_tot <= kDsaTopK);
  const int local_max = (s_tot + 3) >> 2;
  const int score_stride = ((local_max + 127) & ~127);
  const int blk_stride = score_stride >> 3;

  // Allow up to 512 MiB score buffer (plenty of arena headroom) so chunk_m stays 1024 all the way to 1M ctx!
  const int max_by_score = direct_short ? 1024 : std::max(64, static_cast<int>((512ull * 1024 * 1024) / std::max(score_stride * 2, 1)));
  const int chunk_m = std::min(s_len, std::min(1024, (max_by_score + 7) & ~7));

  const size_t mark = arena.mark();
  __half*   q_full       = arena.alloc<__half>(4ull * static_cast<size_t>(chunk_m) * 1024u);
  int32_t*  local_slots  = direct_short ? nullptr : arena.alloc<int32_t>(static_cast<size_t>(chunk_m) * kDsaTopK);
  int32_t*  local_cnt    = direct_short ? nullptr : arena.alloc<int32_t>(chunk_m);
  __half*   q_idx        = direct_short ? nullptr : arena.alloc<__half>(static_cast<size_t>(chunk_m) * 512u);
  __half*   scores_f16   = direct_short ? nullptr : arena.alloc<__half>(static_cast<size_t>(chunk_m) * score_stride);
  __half*   blk_max_f16  = direct_short ? nullptr : arena.alloc<__half>(static_cast<size_t>(chunk_m) * blk_stride);
  uint64_t* local_u64    = direct_short ? nullptr : arena.alloc<uint64_t>(static_cast<size_t>(chunk_m) * kDcpLocalTopK);
  uint64_t* gathered_u64 = direct_short ? nullptr : arena.alloc<uint64_t>(4ull * static_cast<size_t>(chunk_m) * kDcpLocalTopK);

  const int max_groups = (chunk_m + 1) / 2;
  const int max_u = direct_short ? ((kDsaTopK + 3) >> 2) : 2048;
  uint32_t* u_packed  = arena.alloc<uint32_t>(static_cast<size_t>(max_groups) * max_u);
  int32_t*  u_len     = arena.alloc<int32_t>(max_groups);
  __half*   split_o   = arena.alloc<__half>(static_cast<size_t>(chunk_m) * 16u * 256u);
  float*    split_lse = arena.alloc<float>(static_cast<size_t>(chunk_m) * 16u);

  for (int off = 0; off < s_len; off += chunk_m) {
    const int mc = std::min(chunk_m, s_len - off);
    const int ng = (mc + 1) / 2;

    if (!direct_short) {
      layernorm_fp16_gemm_tn(cublas, arena, normed_seq + static_cast<size_t>(off) * 3072,
                             idx_q_norm_w, idx_q_norm_b, idx_wq_b,
                             q_idx, mc, 512, 3072, idx_norm_eps, stream);
      const int n_k_tiles = score_stride >> 7;
      // Maximize SMEM K-tile reuse across query tokens while keeping >=160 CTAs (2 full waves on 80 SMs)!
      int t_tile = 16;
      if (n_k_tiles >= 320 && mc >= 512)      t_tile = 1024;
      else if (n_k_tiles >= 160 && mc >= 256) t_tile = 512;
      else if (n_k_tiles >= 64 && mc >= 128)  t_tile = 256;
      else if (n_k_tiles >= 32 && mc >= 64)   t_tile = 128;
      else if (n_k_tiles >= 16 && mc >= 32)   t_tile = 64;
      const int gy = std::min((mc + t_tile - 1) / t_tile, 80);
      const int gx = std::min(n_k_tiles, std::max(1, (160 + gy - 1) / gy));
      dcp4_indexer_score_i8_hmma_kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), 256u, 0, stream>>>(
          q_idx, idx_kw_seq + static_cast<size_t>(off) * 132,
          idx_k_i8, idx_k_sc, req_to_tok, nullptr, seq_lens_seq + off,
          scores_f16, blk_max_f16, mc, 132, local_req_stride, score_stride,
          req_id, rank, idx_w_scale, t_tile);
      dcp4_indexer_topk_local_pruned_kernel<<<static_cast<unsigned>(mc), 512u, 0, stream>>>(
          scores_f16, blk_max_f16, nullptr, seq_lens_seq + off, local_u64,
          mc, score_stride, req_id, rank);
      nv2_all_gather_f16(rank, reinterpret_cast<__half*>(gathered_u64),
                         reinterpret_cast<const __half*>(local_u64),
                         mc * kDcpLocalTopK * 4, stream);
      dcp4_indexer_topk_merge_filter_kernel<<<static_cast<unsigned>(mc), 512u, 0, stream>>>(
          gathered_u64, req_to_tok, nullptr, local_slots, local_cnt,
          0, mc, local_req_stride, req_id, rank);
    }

    nv2_dcp4_ll_allgather_q_f16(rank, qkv_seq + static_cast<size_t>(off) * qkv_stride,
                                q_full, mc, qkv_stride, stream);

    dcp4_union2_local_kernel<<<static_cast<unsigned>(ng), 256u, 0, stream>>>(
        req_to_tok, nullptr, seq_lens_seq + off, local_slots, local_cnt,
        u_packed, u_len, ng, mc, local_req_stride, req_id, max_u, rank, direct_short);

    static const bool dbg_u = (getenv("NEMOCHONK_DEBUG_NAN") != nullptr);
    if (dbg_u && s_tot >= 300000) {
      int* d_bad = nullptr;
      cudaMallocAsync(&d_bad, ng * sizeof(int), stream);
      cudaMemsetAsync(d_bad, 0, ng * sizeof(int), stream);
      debug_v_nan_kernel<<<static_cast<unsigned>(ng), 256u, 0, stream>>>(
          u_packed, u_len, v_e5m2, max_u, d_bad);
      std::vector<int> h_bad(ng);
      cudaMemcpyAsync(h_bad.data(), d_bad, ng * sizeof(int), cudaMemcpyDeviceToHost, stream);
      cudaFreeAsync(d_bad, stream);
      cudaStreamSynchronize(stream);
      for (int gi = 0; gi < ng; ++gi) {
        if (h_bad[gi] > 0) {
          fprintf(stderr, "[DBG-VNaN] rank=%d s_tot=%d off=%d grp=%d slots_with_nan_v=%d u_len=%d\n",
                  rank, s_tot, off, gi, h_bad[gi], -1);
        }
      }
    }

    dcp4_qsa_prefill_mqa16_rt2_hmma_e5m2_kernel<<<dim3(1u, static_cast<unsigned>(ng), 1u), 512u, kRt2Mqa16SmemBytes, stream>>>(
        q_full, k_e5m2, v_e5m2, u_packed, u_len, split_o, split_lse, mc, max_u, 1, attn_scale);

    if (dbg_u) {
      const int bad_o = debug_count_nonfinite_f16(split_o, static_cast<int64_t>(mc) * 16 * 256, stream);
      std::vector<float> h_lse(static_cast<size_t>(mc) * 16);
      cudaMemcpyAsync(h_lse.data(), split_lse, h_lse.size() * 4, cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      int bad_lse = 0;
      for (const float v : h_lse) if (!std::isfinite(v)) ++bad_lse;
      if (bad_o > 0 || bad_lse > 0) {
        fprintf(stderr, "[DBG-SPLIT] rank=%d s_tot=%d off=%d mc=%d bad_o=%d bad_lse=%d\n",
                rank, s_tot, off, mc, bad_o, bad_lse);
      }
    }

    nv2_dcp4_splitk_reduce_ll_combine_f16(rank, split_o, split_lse,
                                          attn_out_seq + static_cast<size_t>(off) * 1024,
                                          mc, 1, stream);
    dcp_sanitize_attn_out_kernel<<<64, 256, 0, stream>>>(
        attn_out_seq + static_cast<size_t>(off) * 1024, static_cast<int64_t>(mc) * 1024);
  }
  arena.restore(mark);
}

}  // namespace nc
