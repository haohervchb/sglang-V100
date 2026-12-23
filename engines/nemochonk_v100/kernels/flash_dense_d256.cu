#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace nc {
namespace {

#define SM70_FA_HMMA_RR(d, a0, a1, b0, b1)                                     \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

#define SM70_FA_HMMA_RC(d, a0, a1, b0, b1)                                     \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),                        \
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])                         \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))

// High-throughput Volta SM70 HMMA Causal FlashAttention-2 for D=256, 4 Q-heads / 1 KV-head.
// 4 warps (128 threads), 2 CTAs/SM (44.9 KB SMEM/CTA <= 48 KB, ZERO register spill!):
//   - BQ = 8 query tokens (= 32 Q-rows), BN = 32 KV tokens
//   - wm = warp >> 1 (0..1, each warp owns 16 Q-rows = 2 m8 passes mb=0..1 -> 2x K/V reuse & 2x HMMA ILP!)
//   - wd = warp & 1  (0..1, each warp owns 128 dims = 4 n32 tiles -> 8 independent O accumulators!)
__global__ void __launch_bounds__(128, 2)
flash_dense_d256_causal_f16_kernel(
    const __half* __restrict__ qkv,        // [T, qkv_stride], Q=[0..1024), K=[1024..1280), V=[1280..1536)
    const int32_t* __restrict__ cu_seqlens,// [num_seqs + 1]
    __half* __restrict__ out,              // [T, 1024]
    int qkv_stride,
    float score_scale) {
  constexpr int kDim = 256;
  constexpr int kBQ = 8;        // 8 tokens = 32 Q-rows
  constexpr int kBN = 32;       // 32 KV tokens
  constexpr int kStride = 264;  // 8-half pad for zero bank conflicts
  constexpr float kLog2E = 1.4426950408889634f;

  const int seq_id = blockIdx.y;
  const int seq_start = cu_seqlens[seq_id];
  const int seq_end = cu_seqlens[seq_id + 1];
  const int seq_len = seq_end - seq_start;
  const int num_q_blocks = (seq_len + kBQ - 1) / kBQ;
  if (blockIdx.x >= num_q_blocks) return;

  const int q_blk = num_q_blocks - 1 - static_cast<int>(blockIdx.x);
  const int q_base = q_blk * kBQ;
  const int rem = min(kBQ, seq_len - q_base);
  const int max_kv_len = q_base + rem;
  const int num_tiles = (max_kv_len + kBN - 1) / kBN;

  __shared__ __half qs[32 * kStride];      // 16,896 B
  __shared__ __half kv[kBN * kStride];     // 16,896 B (staged K then V!)
  __shared__ float s_part[2][32][33];      //  8,448 B
  __shared__ __half p_smem[32][36];        //  2,304 B
  __shared__ float sm_m[32];
  __shared__ float sm_l[32];
  __shared__ float sm_alpha[32];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;           // 0..3
  const int lane = tid & 31;
  const int wm = warp >> 1;            // 0..1 (16 Q-rows / warp = mb 0..1)
  const int wd = warp & 1;             // 0..1 (128 dims / warp)
  const int d_base = wd * 128;

  const int qp = (lane >> 2) & 3;
  const int hi16 = (lane >> 4) & 1;
  const int r = (lane & 3) + (hi16 ? 4 : 0);
  const int kB = lane & 3;
  const int row0 = (hi16 ? 4 : 0) | (lane & 1);
  const int row1 = row0 + 2;
  const int base_col = qp * 8 + (((lane >> 1) & 1) << 1);
  const float scale_log2 = score_scale * kLog2E;

  const int t_row = tid >> 4;          // 0..7
  const int d_off = (tid & 15) << 4;   // 0, 16, ..., 240

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int qrow = it * 8 + t_row;
    const int tok = qrow >> 2;
    const int head = qrow & 3;
    uint4* dst = reinterpret_cast<uint4*>(qs + qrow * kStride + d_off);
    if (tok < rem) {
      const uint4* src = reinterpret_cast<const uint4*>(
          qkv + static_cast<int64_t>(seq_start + q_base + tok) * qkv_stride + head * kDim + d_off);
      dst[0] = __ldg(src);
      dst[1] = __ldg(src + 1);
    } else {
      dst[0] = make_uint4(0u,0u,0u,0u);
      dst[1] = make_uint4(0u,0u,0u,0u);
    }
  }

  if (tid < 32) {
    sm_m[tid] = -1.0e30f;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 1.0f;
  }

  float o_acc[2][4][8];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb)
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[mb][t][i] = 0.0f;

  const __half* k_seq_base = qkv + static_cast<int64_t>(seq_start) * qkv_stride + 1024 + d_off;
  const __half* v_seq_base = qkv + static_cast<int64_t>(seq_start) * qkv_stride + 1280 + d_off;

  auto load_tile_to_regs = [&](const __half* seq_base, int tb, uint4 r0[4], uint4 r1[4]) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int p = tb + it * 8 + t_row;
      if (p < max_kv_len) {
        const uint4* ptr = reinterpret_cast<const uint4*>(seq_base + static_cast<int64_t>(p) * qkv_stride);
        r0[it] = __ldg(ptr);
        r1[it] = __ldg(ptr + 1);
      } else {
        r0[it] = make_uint4(0u,0u,0u,0u);
        r1[it] = make_uint4(0u,0u,0u,0u);
      }
    }
  };

  auto store_regs_to_kv = [&](const uint4 r0[4], const uint4 r1[4]) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      uint4* dst = reinterpret_cast<uint4*>(kv + (it * 8 + t_row) * kStride + d_off);
      dst[0] = r0[it];
      dst[1] = r1[it];
    }
  };

  const __half* q0_ptr = qs + (wm * 16 + 0 + r) * kStride + d_base;
  const __half* q1_ptr = qs + (wm * 16 + 8 + r) * kStride + d_base;
  const __half* k_base_ptr = kv + (qp * 8 + r) * kStride + d_base;
  const int v_col_base = d_base + qp * 8 + (hi16 ? 4 : 0);

  if (num_tiles > 0) {
    uint4 kr0[4], kr1[4];
    load_tile_to_regs(k_seq_base, 0, kr0, kr1);
    store_regs_to_kv(kr0, kr1);
  }
  __syncthreads();

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int tb = tile * kBN;
    const bool is_causal_tile = (tile == num_tiles - 1);

    uint4 vr0[4], vr1[4];
    load_tile_to_regs(v_seq_base, tb, vr0, vr1);

    float s_acc[2][8];
#pragma unroll
    for (int mb = 0; mb < 2; ++mb)
#pragma unroll
      for (int i = 0; i < 8; ++i) s_acc[mb][i] = 0.f;

#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint4 kb = *reinterpret_cast<const uint4*>(k_base_ptr + k * 8);
      const uint4 qa0 = *reinterpret_cast<const uint4*>(q0_ptr + k * 8);
      const uint4 qa1 = *reinterpret_cast<const uint4*>(q1_ptr + k * 8);
      const unsigned* B = reinterpret_cast<const unsigned*>(&kb);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&qa0);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&qa1);
      SM70_FA_HMMA_RC(s_acc[0], A0[0], A0[1], B[0], B[1]);
      SM70_FA_HMMA_RC(s_acc[1], A1[0], A1[1], B[0], B[1]);
      SM70_FA_HMMA_RC(s_acc[0], A0[2], A0[3], B[2], B[3]);
      SM70_FA_HMMA_RC(s_acc[1], A1[2], A1[3], B[2], B[3]);
    }
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
      const int qr0 = wm * 16 + mb * 8 + row0;
      const int qr1 = wm * 16 + mb * 8 + row1;
      s_part[wd][qr0][base_col + 0] = s_acc[mb][0]; s_part[wd][qr0][base_col + 1] = s_acc[mb][1];
      s_part[wd][qr0][base_col + 4] = s_acc[mb][4]; s_part[wd][qr0][base_col + 5] = s_acc[mb][5];
      s_part[wd][qr1][base_col + 0] = s_acc[mb][2]; s_part[wd][qr1][base_col + 1] = s_acc[mb][3];
      s_part[wd][qr1][base_col + 4] = s_acc[mb][6]; s_part[wd][qr1][base_col + 5] = s_acc[mb][7];
    }
    __syncthreads();

    // Commit V[tile] into kv (reusing K SMEM buffer!)
    store_regs_to_kv(vr0, vr1);

#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
      const int qrow = warp * 8 + ri;
      const int tok = qrow >> 2;
      const int n = lane;
      const bool valid = is_causal_tile
                             ? ((tok < rem) && (tb + n <= q_base + tok))
                             : (tok < rem);
      const float sc = valid ? (s_part[0][qrow][n] + s_part[1][qrow][n]) : -1.0e30f;
      float loc_max = sc;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, off));
      }
      const float m_old = sm_m[qrow];
      const float m_new = fmaxf(m_old, loc_max);
      const float alpha = (m_old > -1.0e29f) ? exp2f((m_old - m_new) * scale_log2) : 0.f;
      const float p = (valid && loc_max > -1.0e29f) ? exp2f((sc - m_new) * scale_log2) : 0.f;
      float loc_sum = p;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
      }
      p_smem[qrow][n] = __float2half_rn(p);
      if (lane == 0) {
        sm_m[qrow] = m_new;
        sm_l[qrow] = sm_l[qrow] * alpha + loc_sum;
        sm_alpha[qrow] = alpha;
      }
    }
    __syncthreads();

    uint4 kr0[4], kr1[4];
    if (tile + 1 < num_tiles) {
      load_tile_to_regs(k_seq_base, tb + kBN, kr0, kr1);
    }

#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
      const int qr0 = wm * 16 + mb * 8 + row0;
      const int qr1 = wm * 16 + mb * 8 + row1;
      const float a0 = sm_alpha[qr0];
      const float a1 = sm_alpha[qr1];
      if (a0 != 1.0f) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          o_acc[mb][t][0] *= a0; o_acc[mb][t][1] *= a0; o_acc[mb][t][4] *= a0; o_acc[mb][t][5] *= a0;
        }
      }
      if (a1 != 1.0f) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          o_acc[mb][t][2] *= a1; o_acc[mb][t][3] *= a1; o_acc[mb][t][6] *= a1; o_acc[mb][t][7] *= a1;
        }
      }
    }
    const __half* p0_ptr = &p_smem[wm * 16 + 0 + r][0];
    const __half* p1_ptr = &p_smem[wm * 16 + 8 + r][0];
#pragma unroll
    for (int kk = 0; kk < 32; kk += 4) {
      const uint2 pa0 = *reinterpret_cast<const uint2*>(p0_ptr + kk);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(p1_ptr + kk);
      const __half* v_row = kv + (kk + kB) * kStride + v_col_base;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint2 vb = *reinterpret_cast<const uint2*>(v_row + t * 32);
        SM70_FA_HMMA_RR(o_acc[0][t], pa0.x, pa0.y, vb.x, vb.y);
        SM70_FA_HMMA_RR(o_acc[1][t], pa1.x, pa1.y, vb.x, vb.y);
      }
    }

    if (tile + 1 < num_tiles) {
      __syncthreads();
      store_regs_to_kv(kr0, kr1);
      __syncthreads();
    }
  }

#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int qr0 = wm * 16 + mb * 8 + row0;
    const int t0 = qr0 >> 2;
    const int h0 = qr0 & 3;
    if (t0 < rem) {
      const float inv0 = (sm_l[qr0] > 0.f) ? (1.0f / sm_l[qr0]) : 0.f;
      __half* o0 = out + (static_cast<int64_t>(seq_start + q_base + t0) * 4 + h0) * kDim + d_base + base_col;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        *reinterpret_cast<__half2*>(o0 + t * 32 + 0) =
            __halves2half2(__float2half_rn(o_acc[mb][t][0] * inv0), __float2half_rn(o_acc[mb][t][1] * inv0));
        *reinterpret_cast<__half2*>(o0 + t * 32 + 4) =
            __halves2half2(__float2half_rn(o_acc[mb][t][4] * inv0), __float2half_rn(o_acc[mb][t][5] * inv0));
      }
    }
    const int qr1 = wm * 16 + mb * 8 + row1;
    const int t1 = qr1 >> 2;
    const int h1 = qr1 & 3;
    if (t1 < rem) {
      const float inv1 = (sm_l[qr1] > 0.f) ? (1.0f / sm_l[qr1]) : 0.f;
      __half* o1 = out + (static_cast<int64_t>(seq_start + q_base + t1) * 4 + h1) * kDim + d_base + base_col;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        *reinterpret_cast<__half2*>(o1 + t * 32 + 0) =
            __halves2half2(__float2half_rn(o_acc[mb][t][2] * inv1), __float2half_rn(o_acc[mb][t][3] * inv1));
        *reinterpret_cast<__half2*>(o1 + t * 32 + 4) =
            __halves2half2(__float2half_rn(o_acc[mb][t][6] * inv1), __float2half_rn(o_acc[mb][t][7] * inv1));
      }
    }
  }
}

}  // namespace

void flash_dense_d256_prefill_f16(
    const __half* qkv,
    const int32_t* cu_seqlens,
    __half* out,
    int num_seqs, int max_seqlen, int qkv_stride, float scale,
    cudaStream_t stream) {
  if (num_seqs <= 0 || max_seqlen <= 0) return;
  static bool carveout_set[8] = {false};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 8 && !carveout_set[dev]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(
          flash_dense_d256_causal_f16_kernel,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          100);
      carveout_set[dev] = true;
    }
  }
  const int max_q_blocks = (max_seqlen + 7) / 8;
  dim3 grid(max_q_blocks, num_seqs);
  flash_dense_d256_causal_f16_kernel<<<grid, 128, 0, stream>>>(
      qkv, cu_seqlens, out, qkv_stride, scale);
}

}  // namespace nc
