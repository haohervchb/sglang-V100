#include "kernels.cuh"
#include "common.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace nc {
namespace {

constexpr int kNumGPU = 4;
constexpr int kPullSlots = 3;
constexpr size_t kPullSlotBytes = kNv2PullSlotBytes;
constexpr int kPullCTAs = 80;

constexpr int kPushEpochs = kNv2PushEpochs;  // 4-slot ring: slot = gen & 3
constexpr size_t kPushRankBytes = kNv2PushRankBytes;
constexpr size_t kPushEpochBytes = static_cast<size_t>(kNumGPU) * kPushRankBytes;
constexpr int kPushMaxCTAs = 64;

constexpr uint16_t kPushSentinel = 0x7F7Fu;
constexpr uint16_t kPushEscape = 0x7E00u;
constexpr uint32_t kPushSentinel2 = 0x7F7F7F7Fu;

constexpr int kSplitHMaxM = 16;
constexpr int kTop1xMaxRows = 1024;
constexpr size_t kTop1xSlotStrideU4 = static_cast<size_t>(kNumGPU) * kTop1xMaxRows;

constexpr int kShLlMaxRows = 128;
constexpr int kShLlRowStrideU4 = 64;  // 48 down_proj + 10 candA + 5 candB + 1 pad
constexpr size_t kShLlRankStrideU4 = static_cast<size_t>(kShLlMaxRows) * kShLlRowStrideU4;
constexpr size_t kShLlSlotStrideU4 = static_cast<size_t>(kNumGPU) * kShLlRankStrideU4;

// DCP4 1-RTT NV2 LL arena (2 parity banks x 4 peers x 80 CTAs x 132 u4 = 1.35 MiB/GPU!)
constexpr int kDcpLlMaxCtas = 80;
constexpr size_t kDcpLlSlotU4 = 132u;  // 4 heads x (32 u4 O + 1 u4 LSE) = 132 u4; Q AG = 128 u4
constexpr size_t kDcpLlChanU4 = static_cast<size_t>(kDcpLlMaxCtas) * kDcpLlSlotU4;
constexpr size_t kDcpLlBankU4 = static_cast<size_t>(kNumGPU) * kDcpLlChanU4;

// Zero-spill pre-rotated scalar pointer structs (NO runtime-indexed pointer arrays -> STACK: 0!)
struct PullPtrs {
  uint8_t* d_self;
  uint8_t* d_p1;
  uint8_t* d_p2;
  uint8_t* d_p3;
  uint32_t* f_self;
  uint32_t* f_p1;
  uint32_t* f_p2;
  uint32_t* f_p3;
  uint32_t* local_arrive;
};

struct PeerPushPtrs {
  uint8_t* push1;
  uint8_t* push2;
  uint8_t* push3;
  uint8_t* poll1;
  uint8_t* poll2;
  uint8_t* poll3;
  uint32_t* push_gen;
  uint32_t* push_done_counter;
  // Split-H L2 reduction scratch (4-slot ring matching push_gen & 3, max M=16, 2 norms)
  float* sh_sq;       // [4][16][2]
  uint32_t* sh_cnt;   // [4][16]
  float* sh_inv;      // [4][16][2]
  uint32_t* sh_rdy;   // [4][16]
};

struct Top1xPtrs {
  uint4* buf_self;
  uint4* buf_p1;
  uint4* buf_p2;
  uint4* buf_p3;
  uint32_t* seq_ptr;
};

struct ShLlPtrs {
  uint4* buf_self;
  uint4* buf_p1;
  uint4* buf_p2;
  uint4* buf_p3;
  uint32_t* seq_ptr;
};

struct DcpLlPtrs {
  uint4* buf_r0;
  uint4* buf_r1;
  uint4* buf_r2;
  uint4* buf_r3;
  uint32_t* parity_ptr;
};

// Single-process 4-GPU NV2 global arena (direct UVA peer pointers — ZERO IPC, ZERO NCCL!)
struct RankState {
  void* pull_data = nullptr;
  uint32_t* pull_flags = nullptr;
  uint32_t* local_arrive = nullptr;
  uint32_t* pull_step = nullptr;

  void* push_data = nullptr;
  uint32_t* push_gen = nullptr;
  uint32_t* push_done_counter = nullptr;
  float* sh_sq = nullptr;
  uint32_t* sh_cnt = nullptr;
  float* sh_inv = nullptr;
  uint32_t* sh_rdy = nullptr;

  uint4* top1x_buf = nullptr;
  uint32_t* top1x_seq = nullptr;

  uint4* sh_ll_buf = nullptr;
  uint32_t* sh_ll_seq = nullptr;

  uint4* dcp_ll_buf = nullptr;
  uint32_t* dcp_ll_parity = nullptr;
};

struct NV2Global {
  bool initialized = false;
  RankState r[kNumGPU];
};
static NV2Global g_nv2;

inline PullPtrs make_pull_ptrs(int rank) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  PullPtrs p;
  p.d_self = static_cast<uint8_t*>(g_nv2.r[rank].pull_data);
  p.d_p1   = static_cast<uint8_t*>(g_nv2.r[p1].pull_data);
  p.d_p2   = static_cast<uint8_t*>(g_nv2.r[p2].pull_data);
  p.d_p3   = static_cast<uint8_t*>(g_nv2.r[p3].pull_data);
  p.f_self = g_nv2.r[rank].pull_flags;
  p.f_p1   = g_nv2.r[p1].pull_flags;
  p.f_p2   = g_nv2.r[p2].pull_flags;
  p.f_p3   = g_nv2.r[p3].pull_flags;
  p.local_arrive = g_nv2.r[rank].local_arrive;
  return p;
}

inline PeerPushPtrs make_peer_push_ptrs(int rank) {
  PeerPushPtrs p;
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  uint8_t* self_base = static_cast<uint8_t*>(g_nv2.r[rank].push_data);
  p.push1 = static_cast<uint8_t*>(g_nv2.r[p1].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  p.push2 = static_cast<uint8_t*>(g_nv2.r[p2].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  p.push3 = static_cast<uint8_t*>(g_nv2.r[p3].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  p.poll1 = self_base + static_cast<size_t>(p1) * kPushRankBytes;
  p.poll2 = self_base + static_cast<size_t>(p2) * kPushRankBytes;
  p.poll3 = self_base + static_cast<size_t>(p3) * kPushRankBytes;
  p.push_gen = g_nv2.r[rank].push_gen;
  p.push_done_counter = g_nv2.r[rank].push_done_counter;
  p.sh_sq  = g_nv2.r[rank].sh_sq;
  p.sh_cnt = g_nv2.r[rank].sh_cnt;
  p.sh_inv = g_nv2.r[rank].sh_inv;
  p.sh_rdy = g_nv2.r[rank].sh_rdy;
  return p;
}

inline Top1xPtrs make_top1x_ptrs(int rank) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  Top1xPtrs p;
  p.buf_self = g_nv2.r[rank].top1x_buf;
  p.buf_p1   = g_nv2.r[p1].top1x_buf;
  p.buf_p2   = g_nv2.r[p2].top1x_buf;
  p.buf_p3   = g_nv2.r[p3].top1x_buf;
  p.seq_ptr  = g_nv2.r[rank].top1x_seq;
  return p;
}

inline ShLlPtrs make_sh_ll_ptrs(int rank) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  ShLlPtrs p;
  p.buf_self = g_nv2.r[rank].sh_ll_buf;
  p.buf_p1   = g_nv2.r[p1].sh_ll_buf;
  p.buf_p2   = g_nv2.r[p2].sh_ll_buf;
  p.buf_p3   = g_nv2.r[p3].sh_ll_buf;
  p.seq_ptr  = g_nv2.r[rank].sh_ll_seq;
  return p;
}

// ============================================================================
// SM70 PTX Helpers (noclobber parallel NVLink loads + L2-coherent cv/cg)
// ============================================================================
__device__ __forceinline__ uint4 ld_vol_v4_noclob(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_vol_v4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_v4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr)
               : "memory");
}

__device__ __forceinline__ void st_cg_v4_noclob(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

__device__ __forceinline__ void st_cg_v4(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float ld_cv_f32(const float* ptr) {
  float v;
  asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ void st_cg_f32(float* ptr, float v) {
  asm volatile("st.release.gpu.global.f32 [%1], %0;" : : "f"(v), "l"(ptr) : "memory");
}

// ============================================================================
// 0x7F7F Sentinel Escape & 3-Peer Parallel Recv + Pairwise-Symmetric Reduction
// ============================================================================
__device__ __forceinline__ bool push_has_sentinel_u4(uint4 b) {
  return (__vcmpeq2(b.x, kPushSentinel2) | __vcmpeq2(b.y, kPushSentinel2) |
          __vcmpeq2(b.z, kPushSentinel2) | __vcmpeq2(b.w, kPushSentinel2)) != 0u;
}

__device__ __forceinline__ uint32_t push_escape_u32(uint32_t w) {
  if ((w & 0xFFFFu) == kPushSentinel) {
    w = (w & 0xFFFF0000u) | static_cast<uint32_t>(kPushEscape);
  }
  if ((w >> 16) == kPushSentinel) {
    w = (w & 0x0000FFFFu) | (static_cast<uint32_t>(kPushEscape) << 16);
  }
  return w;
}

__device__ __forceinline__ uint4 push_escape_sentinel_u4(uint4 b) {
  if (__builtin_expect(push_has_sentinel_u4(b), 0)) {
    b.x = push_escape_u32(b.x);
    b.y = push_escape_u32(b.y);
    b.z = push_escape_u32(b.z);
    b.w = push_escape_u32(b.w);
  }
  return b;
}

__device__ __forceinline__ void recv_peers3_and_reset_u4(
    uint4* rx1, uint4* rx2, uint4* rx3, uint4& v1, uint4& v2, uint4& v3) {
  const uint4 kEmpty = make_uint4(kPushSentinel2, kPushSentinel2, kPushSentinel2, kPushSentinel2);
  v1 = ld_vol_v4_noclob(rx1);
  v2 = ld_vol_v4_noclob(rx2);
  v3 = ld_vol_v4_noclob(rx3);
  if (__builtin_expect(push_has_sentinel_u4(v1) | push_has_sentinel_u4(v2) |
                       push_has_sentinel_u4(v3), 0)) {
    uint32_t arrived = 0u;
    if (!push_has_sentinel_u4(v1)) { arrived |= 1u; st_cg_v4_noclob(rx1, kEmpty); }
    if (!push_has_sentinel_u4(v2)) { arrived |= 2u; st_cg_v4_noclob(rx2, kEmpty); }
    if (!push_has_sentinel_u4(v3)) { arrived |= 4u; st_cg_v4_noclob(rx3, kEmpty); }
    while (arrived != 7u) {
      if ((arrived & 1u) == 0u) {
        v1 = ld_vol_v4(rx1);
        if (!push_has_sentinel_u4(v1)) { arrived |= 1u; st_cg_v4(rx1, kEmpty); }
      }
      if ((arrived & 2u) == 0u) {
        v2 = ld_vol_v4(rx2);
        if (!push_has_sentinel_u4(v2)) { arrived |= 2u; st_cg_v4(rx2, kEmpty); }
      }
      if ((arrived & 4u) == 0u) {
        v3 = ld_vol_v4(rx3);
        if (!push_has_sentinel_u4(v3)) { arrived |= 4u; st_cg_v4(rx3, kEmpty); }
      }
    }
  } else {
    st_cg_v4_noclob(rx1, kEmpty);
    st_cg_v4_noclob(rx2, kEmpty);
    st_cg_v4_noclob(rx3, kEmpty);
  }
}

__device__ __forceinline__ uint32_t next_push_gen(const uint32_t* gen_ptr) {
  uint32_t g = ld_cv_u32(gen_ptr) + 1u;
  return (g == 0u) ? 4u : g;
}

__device__ __forceinline__ void commit_push_gen(
    uint32_t* gen_ptr, uint32_t* done_ctr, uint32_t gen) {
  if (threadIdx.x == 0u) {
    if (gridDim.x == 1u) {
      st_cg_u32(gen_ptr, gen);
    } else if (atomicAdd(done_ctr, 1u) == gridDim.x - 1u) {
      st_cg_u32(done_ctr, 0u);
      st_cg_u32(gen_ptr, gen);
    }
  }
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 hadd2_u4(uint4 a, uint4 b) {
  return make_uint4(
      h2_to_u32(__hadd2(u32_to_h2(a.x), u32_to_h2(b.x))),
      h2_to_u32(__hadd2(u32_to_h2(a.y), u32_to_h2(b.y))),
      h2_to_u32(__hadd2(u32_to_h2(a.z), u32_to_h2(b.z))),
      h2_to_u32(__hadd2(u32_to_h2(a.w), u32_to_h2(b.w))));
}

// Pairwise-symmetric FP32 reduction: (w0 + w2) + (w1 + w3) where w_k is (rank+k)&3.
// 100% bit-identical across ALL 4 TP ranks without rank branching!
__device__ __forceinline__ uint32_t reduce4_sym_h2_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  const float2 f0 = __half22float2(u32_to_h2(w0));
  const float2 f1 = __half22float2(u32_to_h2(w1));
  const float2 f2 = __half22float2(u32_to_h2(w2));
  const float2 f3 = __half22float2(u32_to_h2(w3));
  const float x = __fadd_rn(__fadd_rn(f0.x, f2.x), __fadd_rn(f1.x, f3.x));
  const float y = __fadd_rn(__fadd_rn(f0.y, f2.y), __fadd_rn(f1.y, f3.y));
  return h2_to_u32(__floats2half2_rn(x, y));
}

__device__ __forceinline__ uint4 reduce4_sym_u4(uint4 a, uint4 b, uint4 c, uint4 d) {
  return make_uint4(
      reduce4_sym_h2_u32(a.x, b.x, c.x, d.x),
      reduce4_sym_h2_u32(a.y, b.y, c.y, d.y),
      reduce4_sym_h2_u32(a.z, b.z, c.z, d.z),
      reduce4_sym_h2_u32(a.w, b.w, c.w, d.w));
}

__device__ __forceinline__ float2 reduce4_sym_to_f2(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  return __half22float2(u32_to_h2(reduce4_sym_h2_u32(w0, w1, w2, w3)));
}

__device__ __forceinline__ float ml5_fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t norm_h2_plain(float c0, float c1, uint32_t gam, float inv_rms) {
  const float2 fg = __half22float2(u32_to_h2(gam));
  return h2_to_u32(__floats2half2_rn(c0 * inv_rms * fg.x, c1 * inv_rms * fg.y));
}

// Zero-spill single-word Wide-Res step (processes 1 half2 = 2 elements in pure registers!)
template <bool DO_READ2>
__device__ __forceinline__ void wide_res_word_step(
    uint32_t u_h2,
    uint32_t& s0_w, uint32_t& s1_w, uint32_t& s2_w,
    const float* s_w, const float* s_ret, const float* s_r1, const float* s_r2,
    float& m1_a, float& m1_b, float& sq1,
    float& m2_a, float& m2_b, float& sq2) {
  const float2 u = __half22float2(u32_to_h2(u_h2));
  const float2 sx0 = __half22float2(u32_to_h2(s0_w));
  const float2 sx1 = __half22float2(u32_to_h2(s1_w));
  const float2 sx2 = __half22float2(u32_to_h2(s2_w));

  const __half2 hnx0 = __floats2half2_rn(fmaf(u.x, s_w[0], sx0.x * s_ret[0]),
                                         fmaf(u.y, s_w[0], sx0.y * s_ret[0]));
  const __half2 hnx1 = __floats2half2_rn(fmaf(u.x, s_w[1], sx1.x * s_ret[1]),
                                         fmaf(u.y, s_w[1], sx1.y * s_ret[1]));
  const __half2 hnx2 = __floats2half2_rn(fmaf(u.x, s_w[2], sx2.x * s_ret[2]),
                                         fmaf(u.y, s_w[2], sx2.y * s_ret[2]));
  s0_w = h2_to_u32(hnx0);
  s1_w = h2_to_u32(hnx1);
  s2_w = h2_to_u32(hnx2);

  const float2 fx0 = __half22float2(hnx0);
  const float2 fx1 = __half22float2(hnx1);
  const float2 fx2 = __half22float2(hnx2);

  m1_a = fmaf(fx2.x, s_r1[2], fmaf(fx1.x, s_r1[1], fx0.x * s_r1[0]));
  m1_b = fmaf(fx2.y, s_r1[2], fmaf(fx1.y, s_r1[1], fx0.y * s_r1[0]));
  sq1 = fmaf(m1_b, m1_b, fmaf(m1_a, m1_a, sq1));

  if constexpr (DO_READ2) {
    m2_a = fmaf(fx2.x, s_r2[2], fmaf(fx1.x, s_r2[1], fx0.x * s_r2[0]));
    m2_b = fmaf(fx2.y, s_r2[2], fmaf(fx1.y, s_r2[1], fx0.y * s_r2[0]));
    sq2 = fmaf(m2_b, m2_b, fmaf(m2_a, m2_a, sq2));
  }
}

// ============================================================================
// 1. Zero-Spill Full Grid-Wide Cross-GPU Barrier (for 2-shot Prefill collectives)
// ============================================================================
__device__ __forceinline__ void grid_p2p_barrier(
    const PullPtrs& ptrs, int rank, uint32_t step) {
  const uint32_t slot = step % kPullSlots;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t old = atomicAdd(ptrs.local_arrive + slot, 1u);
    if (old == static_cast<uint32_t>(kPullCTAs - 1)) {
      ptrs.local_arrive[slot] = 0u;
      __threadfence_system();
      st_vol_u32(ptrs.f_self + rank, step);
      st_vol_u32(ptrs.f_p1   + rank, step);
      st_vol_u32(ptrs.f_p2   + rank, step);
      st_vol_u32(ptrs.f_p3   + rank, step);
    }
  }
  if (threadIdx.x < kNumGPU) {
    while (ld_vol_u32(ptrs.f_self + threadIdx.x) < step) {}
  }
  __syncthreads();
}

// ============================================================================
// 2. NV2 Full-Mesh 1-Barrier PUSH AllGather (Zero Spill! 100% posted NV2 writes + local HBM reads)
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_all_gather_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t shard_u4) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = static_cast<size_t>(slot) * kPullSlotBytes;

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* dst = reinterpret_cast<uint4*>(out);
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;
  const bool use_push = (static_cast<size_t>(shard_u4) * 64ull <= kPullSlotBytes);

  uint4* dst_self = dst + static_cast<size_t>(rank) * shard_u4;
  if (use_push) {
    uint4* tx1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot_off) + static_cast<size_t>(rank) * shard_u4;
    uint4* tx2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot_off) + static_cast<size_t>(rank) * shard_u4;
    uint4* tx3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot_off) + static_cast<size_t>(rank) * shard_u4;
    for (uint32_t i = tid; i < shard_u4; i += stride) {
      const uint4 v = src[i];
      dst_self[i] = v;
      tx1[i] = v;
      tx2[i] = v;
      tx3[i] = v;
    }
    grid_p2p_barrier(ptrs, rank, step);
    const int p1 = (rank + 1) & 3;
    const int p2 = (rank + 2) & 3;
    const int p3 = (rank + 3) & 3;
    const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p1) * shard_u4;
    const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p2) * shard_u4;
    const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p3) * shard_u4;
    uint4* d1 = dst + static_cast<size_t>(p1) * shard_u4;
    uint4* d2 = dst + static_cast<size_t>(p2) * shard_u4;
    uint4* d3 = dst + static_cast<size_t>(p3) * shard_u4;
    for (uint32_t i = tid; i < shard_u4; i += stride) {
      d1[i] = s1[i];
      d2[i] = s2[i];
      d3[i] = s3[i];
    }
  } else {
    uint4* my_slot = reinterpret_cast<uint4*>(ptrs.d_self + slot_off);
    for (uint32_t i = tid; i < shard_u4; i += stride) {
      const uint4 v = src[i];
      my_slot[i] = v;
      dst_self[i] = v;
    }
    grid_p2p_barrier(ptrs, rank, step);
    const int p1 = (rank + 1) & 3;
    const int p2 = (rank + 2) & 3;
    const int p3 = (rank + 3) & 3;
    const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_p1 + slot_off);
    const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_p2 + slot_off);
    const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_p3 + slot_off);
    uint4* d1 = dst + static_cast<size_t>(p1) * shard_u4;
    uint4* d2 = dst + static_cast<size_t>(p2) * shard_u4;
    uint4* d3 = dst + static_cast<size_t>(p3) * shard_u4;
    for (uint32_t i = tid; i < shard_u4; i += stride) {
      d1[i] = s1[i];
      d2[i] = s2[i];
      d3[i] = s3[i];
    }
  }

  if (threadIdx.x == 0) d_step[blockIdx.x] = step + 1u;
}

// ============================================================================
// 3. NV2 Full-Mesh 2-Shot AllReduce (Zero Spill + Pairwise Symmetric!)
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_all_reduce_2shot_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t total_u4) {
  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = static_cast<size_t>(slot1) * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = static_cast<size_t>(slot2) * kPullSlotBytes;

  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;
  const uint32_t base_chunk = (total_u4 + kNumGPU - 1u) / kNumGPU;
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;

  const uint32_t p1_s = min(static_cast<uint32_t>(p1) * base_chunk, total_u4);
  const uint32_t p1_n = min(p1_s + base_chunk, total_u4) - p1_s;
  const uint32_t p2_s = min(static_cast<uint32_t>(p2) * base_chunk, total_u4);
  const uint32_t p2_n = min(p2_s + base_chunk, total_u4) - p2_s;
  const uint32_t p3_s = min(static_cast<uint32_t>(p3) * base_chunk, total_u4);
  const uint32_t p3_n = min(p3_s + base_chunk, total_u4) - p3_s;
  const uint32_t max_n = max(p1_n, max(p2_n, p3_n));

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot1_off) + static_cast<size_t>(rank) * base_chunk;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot1_off) + static_cast<size_t>(rank) * base_chunk;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot1_off) + static_cast<size_t>(rank) * base_chunk;
  for (uint32_t i = tid; i < max_n; i += stride) {
    if (i < p1_n) d1[i] = src[p1_s + i];
    if (i < p2_n) d2[i] = src[p2_s + i];
    if (i < p3_n) d3[i] = src[p3_s + i];
  }
  grid_p2p_barrier(ptrs, rank, step1);

  const uint32_t my_start = min(static_cast<uint32_t>(rank) * base_chunk, total_u4);
  const uint32_t my_len = min(my_start + base_chunk, total_u4) - my_start;
  const uint4* s0 = src + my_start;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p1) * base_chunk;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p2) * base_chunk;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p3) * base_chunk;
  uint4* dst = reinterpret_cast<uint4*>(out);
  uint4* q1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot2_off) + static_cast<size_t>(rank) * base_chunk;
  uint4* q2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot2_off) + static_cast<size_t>(rank) * base_chunk;
  uint4* q3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot2_off) + static_cast<size_t>(rank) * base_chunk;
  for (uint32_t i = tid; i < my_len; i += stride) {
    const uint4 res = reduce4_sym_u4(s0[i], s1[i], s2[i], s3[i]);
    dst[my_start + i] = res;
    q1[i] = res;
    q2[i] = res;
    q3[i] = res;
  }
  grid_p2p_barrier(ptrs, rank, step2);

  const uint4* r1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p1) * base_chunk;
  const uint4* r2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p2) * base_chunk;
  const uint4* r3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p3) * base_chunk;
  for (uint32_t i = tid; i < max_n; i += stride) {
    if (i < p1_n) dst[p1_s + i] = r1[i];
    if (i < p2_n) dst[p2_s + i] = r2[i];
    if (i < p3_n) dst[p3_s + i] = r3[i];
  }

  if (threadIdx.x == 0) d_step[blockIdx.x] = step2 + 1u;
}

// ============================================================================
// 4. Zero-Barrier 1-Stage 0x7F7F Sentinel-Push / DirectPush-Recv Plain AR (FP16)
// ============================================================================
template <bool RECV_ONLY>
__global__ void __launch_bounds__(256, 2)
nv2_push_ar_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    PeerPushPtrs ptrs,
    uint32_t total_u4) {
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const size_t epoch_off = static_cast<size_t>(gen & 3u) * kPushEpochBytes;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* dst = reinterpret_cast<uint4*>(out);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);

  if constexpr (!RECV_ONLY) {
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    if (total_u4 <= stride) {
      if (tid < total_u4) {
        const uint4 my_raw = src[tid];
        const uint4 esc = push_escape_sentinel_u4(my_raw);
        st_vol_v4(push1 + tid, esc);
        st_vol_v4(push2 + tid, esc);
        st_vol_v4(push3 + tid, esc);
        uint4 v1, v2, v3;
        recv_peers3_and_reset_u4(poll1 + tid, poll2 + tid, poll3 + tid, v1, v2, v3);
        dst[tid] = reduce4_sym_u4(esc, v1, v2, v3);
      }
    } else {
      for (uint32_t i = tid; i < total_u4; i += stride) {
        const uint4 esc = push_escape_sentinel_u4(src[i]);
        st_vol_v4(push1 + i, esc);
        st_vol_v4(push2 + i, esc);
        st_vol_v4(push3 + i, esc);
      }
      for (uint32_t i = tid; i < total_u4; i += stride) {
        const uint4 esc = push_escape_sentinel_u4(src[i]);
        uint4 v1, v2, v3;
        recv_peers3_and_reset_u4(poll1 + i, poll2 + i, poll3 + i, v1, v2, v3);
        dst[i] = reduce4_sym_u4(esc, v1, v2, v3);
      }
    }
  } else {
    for (uint32_t i = tid; i < total_u4; i += stride) {
      const uint4 esc = push_escape_sentinel_u4(src[i]);
      uint4 v1, v2, v3;
      recv_peers3_and_reset_u4(poll1 + i, poll2 + i, poll3 + i, v1, v2, v3);
      dst[i] = reduce4_sym_u4(esc, v1, v2, v3);
    }
  }

  __syncthreads();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}


// ============================================================================
// 5a. Split-H Zero-Barrier 1-Stage Wide-Res AR + Dual RMSNorm (M <= 12, H=3072)
//     S=12 (32 thr/CTA, 0 __syncthreads()!) for M=1..6 -> 12..72 CTAs on 80 SMs!
//     S=6  (64 thr/CTA)                     for M=7..12 -> 42..72 CTAs on 80 SMs!
// ============================================================================
template <int H, int SPLITS, bool RECV_ONLY, bool HAS_P2, bool DO_READ2>
__global__ void __launch_bounds__((H / 8) / SPLITS, (SPLITS == 12) ? 4 : 2)
nv2_push_ar_wide_res_splith_kernel(
    const __half* __restrict__ partial1,
    const __half* __restrict__ partial2,
    __half* __restrict__ streams,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1,
    const __half* __restrict__ norm_w1,
    __half* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __half* __restrict__ norm_w2,
    __half* __restrict__ out2,
    PeerPushPtrs ptrs,
    int M,
    float eps1,
    float eps2,
    float max_forget) {
  constexpr int kHU4 = H >> 3;
  constexpr int kThreads = kHU4 / SPLITS;  // 32 (SPLITS=12) or 64 (SPLITS=6)
  static_assert(kThreads == 32 || kThreads == 64);

  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const uint32_t slot = gen & 3u;
  const size_t epoch_off = static_cast<size_t>(slot) * kPushEpochBytes;

  const int tok = static_cast<int>(blockIdx.x) / SPLITS;
  const int seg = static_cast<int>(blockIdx.x) - tok * SPLITS;
  const int tid = static_cast<int>(threadIdx.x);
  const int col = seg * kThreads + tid;

  __shared__ float s_w[3];
  __shared__ float s_ret[3];
  __shared__ float s_r1[3];
  __shared__ float s_r2[3];
  __shared__ float s_warp_sq[4];
  __shared__ float s_inv[2];

  if (tid < 3) {
    s_w[tid]   = 2.0f * ml5_fast_sigmoid(__ldg(write_logit + tid));
    s_ret[tid] = 1.0f - max_forget * ml5_fast_sigmoid(-__ldg(retention_logit + tid));
    s_r1[tid]  = ml5_fast_sigmoid(__ldg(read_logit1 + tid));
    if constexpr (DO_READ2) s_r2[tid] = ml5_fast_sigmoid(__ldg(read_logit2 + tid));
  }
  if constexpr (kThreads == 32) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  const uint32_t offset = static_cast<uint32_t>(tok) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(col);
  const uint4* p1_u4 = reinterpret_cast<const uint4*>(partial1);
  uint4 raw = p1_u4[offset];
  if constexpr (!RECV_ONLY && HAS_P2) {
    raw = hadd2_u4(raw, reinterpret_cast<const uint4*>(partial2)[offset]);
  }
  const uint4 own_esc = push_escape_sentinel_u4(raw);

  if constexpr (!RECV_ONLY) {
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push1 + epoch_off) + offset, own_esc);
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push2 + epoch_off) + offset, own_esc);
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push3 + epoch_off) + offset, own_esc);
  }

  // Overlap local 3-stream HBM loads behind NVLink flight
  uint4* st_u4 = reinterpret_cast<uint4*>(streams);
  const size_t st_base = static_cast<size_t>(tok) * static_cast<size_t>(3 * kHU4) + static_cast<size_t>(col);
  uint4 x0_u4 = __ldg(st_u4 + st_base + 0 * kHU4);
  uint4 x1_u4 = __ldg(st_u4 + st_base + 1 * kHU4);
  uint4 x2_u4 = __ldg(st_u4 + st_base + 2 * kHU4);

  uint4 v1, v2, v3;
  recv_peers3_and_reset_u4(
      reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
      v1, v2, v3);

  const uint4 upd = reduce4_sym_u4(own_esc, v1, v2, v3);

  float m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7;
  float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
  float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
  float sq1 = 0.0f, sq2 = 0.0f;

  wide_res_word_step<DO_READ2>(upd.x, x0_u4.x, x1_u4.x, x2_u4.x, s_w, s_ret, s_r1, s_r2,
                               m1_0, m1_1, sq1, m2_0, m2_1, sq2);
  wide_res_word_step<DO_READ2>(upd.y, x0_u4.y, x1_u4.y, x2_u4.y, s_w, s_ret, s_r1, s_r2,
                               m1_2, m1_3, sq1, m2_2, m2_3, sq2);
  wide_res_word_step<DO_READ2>(upd.z, x0_u4.z, x1_u4.z, x2_u4.z, s_w, s_ret, s_r1, s_r2,
                               m1_4, m1_5, sq1, m2_4, m2_5, sq2);
  wide_res_word_step<DO_READ2>(upd.w, x0_u4.w, x1_u4.w, x2_u4.w, s_w, s_ret, s_r1, s_r2,
                               m1_6, m1_7, sq1, m2_6, m2_7, sq2);

  st_u4[st_base + 0 * kHU4] = x0_u4;
  st_u4[st_base + 1 * kHU4] = x1_u4;
  st_u4[st_base + 2 * kHU4] = x2_u4;

  // Warp reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
    if constexpr (DO_READ2) sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
  }
  if constexpr (kThreads == 64) {
    if ((tid & 31) == 0) {
      s_warp_sq[tid >> 5] = sq1;
      if constexpr (DO_READ2) s_warp_sq[2 + (tid >> 5)] = sq2;
    }
    __syncthreads();
    if (tid == 0) {
      sq1 = s_warp_sq[0] + s_warp_sq[1];
      if constexpr (DO_READ2) sq2 = s_warp_sq[2] + s_warp_sq[3];
    }
  }

  // Cross-CTA L2 reduction over SPLITS CTAs for this token
  float ir1 = 0.0f, ir2 = 0.0f;
  if (tid == 0) {
    const int base_idx = static_cast<int>(slot) * kSplitHMaxM + tok;
    float* sq_ptr = ptrs.sh_sq + base_idx * 2;
    float* inv_ptr = ptrs.sh_inv + base_idx * 2;
    uint32_t* cnt_ptr = ptrs.sh_cnt + base_idx;
    uint32_t* rdy_ptr = ptrs.sh_rdy + base_idx;

    atomicAdd(sq_ptr + 0, sq1);
    if constexpr (DO_READ2) atomicAdd(sq_ptr + 1, sq2);
    __threadfence();
    uint32_t old = atomicAdd(cnt_ptr, 1u);
    if (old == static_cast<uint32_t>(SPLITS - 1)) {
      __threadfence();
      const float tot1 = ld_cv_f32(sq_ptr + 0);
      st_cg_f32(sq_ptr + 0, 0.0f);
      ir1 = rsqrtf(tot1 * (1.0f / static_cast<float>(H)) + eps1);
      st_cg_f32(inv_ptr + 0, ir1);
      if constexpr (DO_READ2) {
        const float tot2 = ld_cv_f32(sq_ptr + 1);
        st_cg_f32(sq_ptr + 1, 0.0f);
        ir2 = rsqrtf(tot2 * (1.0f / static_cast<float>(H)) + eps2);
        st_cg_f32(inv_ptr + 1, ir2);
      }
      st_cg_u32(cnt_ptr, 0u);
      __threadfence();
      st_cg_u32(rdy_ptr, gen);
    } else {
      while (ld_cv_u32(rdy_ptr) != gen) {}
      ir1 = ld_cv_f32(inv_ptr + 0);
      if constexpr (DO_READ2) ir2 = ld_cv_f32(inv_ptr + 1);
    }
    if constexpr (kThreads == 64) {
      s_inv[0] = ir1;
      if constexpr (DO_READ2) s_inv[1] = ir2;
    }
  }
  if constexpr (kThreads == 32) {
    ir1 = __shfl_sync(0xffffffffu, ir1, 0);
    if constexpr (DO_READ2) ir2 = __shfl_sync(0xffffffffu, ir2, 0);
  } else {
    __syncthreads();
    ir1 = s_inv[0];
    if constexpr (DO_READ2) ir2 = s_inv[1];
  }

  const uint4 gam1_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w1) + col);
  reinterpret_cast<uint4*>(out1)[offset] = make_uint4(
      norm_h2_plain(m1_0, m1_1, gam1_u4.x, ir1),
      norm_h2_plain(m1_2, m1_3, gam1_u4.y, ir1),
      norm_h2_plain(m1_4, m1_5, gam1_u4.z, ir1),
      norm_h2_plain(m1_6, m1_7, gam1_u4.w, ir1));

  if constexpr (DO_READ2) {
    const uint4 gam2_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w2) + col);
    reinterpret_cast<uint4*>(out2)[offset] = make_uint4(
        norm_h2_plain(m2_0, m2_1, gam2_u4.x, ir2),
        norm_h2_plain(m2_2, m2_3, gam2_u4.y, ir2),
        norm_h2_plain(m2_4, m2_5, gam2_u4.z, ir2),
        norm_h2_plain(m2_6, m2_7, gam2_u4.w, ir2));
  }

  if constexpr (kThreads == 32) {
    __syncwarp();
  } else {
    __syncthreads();
  }
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

// ============================================================================
// 5b. Full-Row Zero-Barrier 1-Stage Wide-Res AR + Dual RMSNorm (M > 12, Zero Spill!)
// ============================================================================
template <int H, bool RECV_ONLY, bool HAS_P2, bool DO_READ2>
__global__ void __launch_bounds__(H / 8, 2)
nv2_push_ar_wide_write_read_rmsnorm_kernel(
    const __half* __restrict__ partial1,
    const __half* __restrict__ partial2,
    __half* __restrict__ streams,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1,
    const __half* __restrict__ norm_w1,
    __half* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __half* __restrict__ norm_w2,
    __half* __restrict__ out2,
    PeerPushPtrs ptrs,
    int M,
    float eps1,
    float eps2,
    float max_forget) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const size_t epoch_off = static_cast<size_t>(gen & 3u) * kPushEpochBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_w[3];
  __shared__ float s_ret[3];
  __shared__ float s_r1[3];
  __shared__ float s_r2[3];
  __shared__ float s_warp1[kWarps];
  __shared__ float s_warp2[kWarps];

  if (tid < 3) {
    s_w[tid]   = 2.0f * ml5_fast_sigmoid(__ldg(write_logit + tid));
    s_ret[tid] = 1.0f - max_forget * ml5_fast_sigmoid(-__ldg(retention_logit + tid));
    s_r1[tid]  = ml5_fast_sigmoid(__ldg(read_logit1 + tid));
    if constexpr (DO_READ2) s_r2[tid] = ml5_fast_sigmoid(__ldg(read_logit2 + tid));
  }
  __syncthreads();

  const uint4* p1_u4 = reinterpret_cast<const uint4*>(partial1);
  uint4* st_u4 = reinterpret_cast<uint4*>(streams);

  // Push all rows assigned to this CTA before polling so multi-row M>64 rides 1 NVLink RTT!
  if constexpr (!RECV_ONLY) {
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
      const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
      uint4 raw = p1_u4[offset];
      if constexpr (HAS_P2) raw = hadd2_u4(raw, reinterpret_cast<const uint4*>(partial2)[offset]);
      const uint4 esc = push_escape_sentinel_u4(raw);
      st_vol_v4(push1 + offset, esc);
      st_vol_v4(push2 + offset, esc);
      st_vol_v4(push3 + offset, esc);
    }
  }

  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
    uint4 raw = p1_u4[offset];
    if constexpr (!RECV_ONLY && HAS_P2) {
      raw = hadd2_u4(raw, reinterpret_cast<const uint4*>(partial2)[offset]);
    }
    const uint4 own_esc = push_escape_sentinel_u4(raw);

    const size_t st_base = static_cast<size_t>(m) * static_cast<size_t>(3 * kHU4) + static_cast<size_t>(tid);
    uint4 x0_u4 = __ldg(st_u4 + st_base + 0 * kHU4);
    uint4 x1_u4 = __ldg(st_u4 + st_base + 1 * kHU4);
    uint4 x2_u4 = __ldg(st_u4 + st_base + 2 * kHU4);

    uint4 v1, v2, v3;
    recv_peers3_and_reset_u4(
        reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
        v1, v2, v3);

    const uint4 upd = reduce4_sym_u4(own_esc, v1, v2, v3);

    float m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7;
    float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
    float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
    float sq1 = 0.0f, sq2 = 0.0f;

    wide_res_word_step<DO_READ2>(upd.x, x0_u4.x, x1_u4.x, x2_u4.x, s_w, s_ret, s_r1, s_r2,
                                 m1_0, m1_1, sq1, m2_0, m2_1, sq2);
    wide_res_word_step<DO_READ2>(upd.y, x0_u4.y, x1_u4.y, x2_u4.y, s_w, s_ret, s_r1, s_r2,
                                 m1_2, m1_3, sq1, m2_2, m2_3, sq2);
    wide_res_word_step<DO_READ2>(upd.z, x0_u4.z, x1_u4.z, x2_u4.z, s_w, s_ret, s_r1, s_r2,
                                 m1_4, m1_5, sq1, m2_4, m2_5, sq2);
    wide_res_word_step<DO_READ2>(upd.w, x0_u4.w, x1_u4.w, x2_u4.w, s_w, s_ret, s_r1, s_r2,
                                 m1_6, m1_7, sq1, m2_6, m2_7, sq2);

    st_u4[st_base + 0 * kHU4] = x0_u4;
    st_u4[st_base + 1 * kHU4] = x1_u4;
    st_u4[st_base + 2 * kHU4] = x2_u4;

    // 1-barrier XOR block reduction (saves 1 __syncthreads() per token!)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
      if constexpr (DO_READ2) sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
    }
    if (lane == 0) {
      s_warp1[warp] = sq1;
      if constexpr (DO_READ2) s_warp2[warp] = sq2;
    }
    __syncthreads();

    float tot1 = (lane < kWarps) ? s_warp1[lane] : 0.0f;
    float tot2 = (DO_READ2 && lane < kWarps) ? s_warp2[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tot1 += __shfl_xor_sync(0xffffffffu, tot1, off);
      if constexpr (DO_READ2) tot2 += __shfl_xor_sync(0xffffffffu, tot2, off);
    }

    const float ir1 = rsqrtf(tot1 * (1.0f / static_cast<float>(H)) + eps1);
    const uint4 gam1_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w1) + tid);
    reinterpret_cast<uint4*>(out1)[offset] = make_uint4(
        norm_h2_plain(m1_0, m1_1, gam1_u4.x, ir1),
        norm_h2_plain(m1_2, m1_3, gam1_u4.y, ir1),
        norm_h2_plain(m1_4, m1_5, gam1_u4.z, ir1),
        norm_h2_plain(m1_6, m1_7, gam1_u4.w, ir1));

    if constexpr (DO_READ2) {
      const float ir2 = rsqrtf(tot2 * (1.0f / static_cast<float>(H)) + eps2);
      const uint4 gam2_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w2) + tid);
      reinterpret_cast<uint4*>(out2)[offset] = make_uint4(
          norm_h2_plain(m2_0, m2_1, gam2_u4.x, ir2),
          norm_h2_plain(m2_2, m2_3, gam2_u4.y, ir2),
          norm_h2_plain(m2_4, m2_5, gam2_u4.z, ir2),
          norm_h2_plain(m2_6, m2_7, gam2_u4.w, ir2));
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }

  __syncthreads();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}


// ============================================================================
// 5c. Split-H (S=3, 32 thr/CTA, 0 syncs) & Full-Row AR + RMSNorm + TP Slice (H=768 -> 192)
// ============================================================================
template <int H, bool RECV_ONLY>
__global__ void __launch_bounds__(32, 4)
nv2_push_ar_rmsnorm_slice_splith3_kernel(
    const __half* __restrict__ partial,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PeerPushPtrs ptrs,
    int M,
    int slice_start_u4,
    int slice_len_u4,
    float eps) {
  constexpr int kHU4 = H >> 3;  // 96
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const uint32_t slot = gen & 3u;
  const size_t epoch_off = static_cast<size_t>(slot) * kPushEpochBytes;

  const int tok = static_cast<int>(blockIdx.x) / 3;
  const int seg = static_cast<int>(blockIdx.x) - tok * 3;
  const int lane = static_cast<int>(threadIdx.x);
  const int col = seg * 32 + lane;
  const uint32_t offset = static_cast<uint32_t>(tok) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(col);

  const uint4 own_esc = push_escape_sentinel_u4(reinterpret_cast<const uint4*>(partial)[offset]);
  if constexpr (!RECV_ONLY) {
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push1 + epoch_off) + offset, own_esc);
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push2 + epoch_off) + offset, own_esc);
    st_vol_v4(reinterpret_cast<uint4*>(ptrs.push3 + epoch_off) + offset, own_esc);
  }

  const bool in_slice = (col >= slice_start_u4 && col < slice_start_u4 + slice_len_u4);
  const uint4 gam_u4 = in_slice ? __ldg(reinterpret_cast<const uint4*>(norm_w) + col)
                                : make_uint4(0u, 0u, 0u, 0u);

  uint4 v1, v2, v3;
  recv_peers3_and_reset_u4(
      reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
      v1, v2, v3);

  const float2 u0 = reduce4_sym_to_f2(own_esc.x, v1.x, v2.x, v3.x);
  const float2 u1 = reduce4_sym_to_f2(own_esc.y, v1.y, v2.y, v3.y);
  const float2 u2 = reduce4_sym_to_f2(own_esc.z, v1.z, v2.z, v3.z);
  const float2 u3 = reduce4_sym_to_f2(own_esc.w, v1.w, v2.w, v3.w);
  float sq = fmaf(u3.y, u3.y, fmaf(u3.x, u3.x, fmaf(u2.y, u2.y, fmaf(u2.x, u2.x,
             fmaf(u1.y, u1.y, fmaf(u1.x, u1.x, fmaf(u0.y, u0.y, u0.x * u0.x)))))));

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);

  float ir = 0.0f;
  if (lane == 0) {
    const int base_idx = static_cast<int>(slot) * kSplitHMaxM + tok;
    float* sq_ptr = ptrs.sh_sq + base_idx * 2;
    float* inv_ptr = ptrs.sh_inv + base_idx * 2;
    uint32_t* cnt_ptr = ptrs.sh_cnt + base_idx;
    uint32_t* rdy_ptr = ptrs.sh_rdy + base_idx;
    atomicAdd(sq_ptr, sq);
    __threadfence();
    uint32_t old = atomicAdd(cnt_ptr, 1u);
    if (old == 2u) {
      __threadfence();
      const float tot = ld_cv_f32(sq_ptr);
      st_cg_f32(sq_ptr, 0.0f);
      st_cg_u32(cnt_ptr, 0u);
      ir = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
      st_cg_f32(inv_ptr, ir);
      __threadfence();
      st_cg_u32(rdy_ptr, gen);
    } else {
      while (ld_cv_u32(rdy_ptr) != gen) {}
      ir = ld_cv_f32(inv_ptr);
    }
  }
  ir = __shfl_sync(0xffffffffu, ir, 0);

  if (in_slice) {
    reinterpret_cast<uint4*>(out_slice)[static_cast<size_t>(tok) * slice_len_u4 + (col - slice_start_u4)] =
        make_uint4(norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
                   norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
                   norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
                   norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
  }
  __syncwarp();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

template <int H, bool RECV_ONLY>
__global__ void __launch_bounds__(H / 8, 4)
nv2_push_ar_rmsnorm_slice_kernel(
    const __half* __restrict__ partial,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PeerPushPtrs ptrs,
    int M,
    int slice_start_u4,
    int slice_len_u4,
    float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const size_t epoch_off = static_cast<size_t>(gen & 3u) * kPushEpochBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* p_u4 = reinterpret_cast<const uint4*>(partial);
  uint4* o_u4 = reinterpret_cast<uint4*>(out_slice);
  const bool in_slice = (tid >= slice_start_u4 && tid < slice_start_u4 + slice_len_u4);

  if constexpr (!RECV_ONLY) {
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
      const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
      const uint4 esc = push_escape_sentinel_u4(p_u4[offset]);
      st_vol_v4(push1 + offset, esc);
      st_vol_v4(push2 + offset, esc);
      st_vol_v4(push3 + offset, esc);
    }
  }

  const uint4 gam_u4 = in_slice ? __ldg(reinterpret_cast<const uint4*>(norm_w) + tid)
                                : make_uint4(0u, 0u, 0u, 0u);
  __shared__ float s_warp[kWarps];

  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
    const uint4 own_esc = push_escape_sentinel_u4(p_u4[offset]);

    uint4 v1, v2, v3;
    recv_peers3_and_reset_u4(
        reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
        v1, v2, v3);

    const float2 u0 = reduce4_sym_to_f2(own_esc.x, v1.x, v2.x, v3.x);
    const float2 u1 = reduce4_sym_to_f2(own_esc.y, v1.y, v2.y, v3.y);
    const float2 u2 = reduce4_sym_to_f2(own_esc.z, v1.z, v2.z, v3.z);
    const float2 u3 = reduce4_sym_to_f2(own_esc.w, v1.w, v2.w, v3.w);
    float sq = fmaf(u3.y, u3.y, fmaf(u3.x, u3.x, fmaf(u2.y, u2.y, fmaf(u2.x, u2.x,
               fmaf(u1.y, u1.y, fmaf(u1.x, u1.x, fmaf(u0.y, u0.y, u0.x * u0.x)))))));

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float ir = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);

    if (in_slice) {
      o_u4[static_cast<size_t>(m) * slice_len_u4 + (tid - slice_start_u4)] = make_uint4(
          norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
          norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
          norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
          norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }

  __syncthreads();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

// ============================================================================
// 5d. Fused Deferred-FP32 MoE Route-Sum (top_k=10) + 1-Stage NV2 Push AR +
//     Latent RMSNorm(768) + TP4 Slice(192)! (Split-H S=3 for M<=16, 96t for M>16)
// ============================================================================
__device__ __forceinline__ uint4 pack_f8_to_u4(
    float s0, float s1, float s2, float s3,
    float s4, float s5, float s6, float s7) {
  return make_uint4(
      h2_to_u32(__floats2half2_rn(s0, s1)),
      h2_to_u32(__floats2half2_rn(s2, s3)),
      h2_to_u32(__floats2half2_rn(s4, s5)),
      h2_to_u32(__floats2half2_rn(s6, s7)));
}

__device__ __forceinline__ uint4 moe_route_sum_8_f32_to_u4(
    const float* __restrict__ down_f32,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int tok, int col_u4, int E, int top_k, int H, int lane) {
  const size_t base_slot = static_cast<size_t>(tok) * top_k;
  const size_t stride_f4 = static_cast<size_t>(H >> 2);
  int32_t ke = -1;
  float kw = 0.0f;
  if (lane < top_k) {
    const int32_t e = __ldg(topk_ids + base_slot + lane);
    if (e >= 0 && e < E) {
      ke = e;
      kw = __ldg(topk_weights + base_slot + lane);
    }
  }
  const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, ke >= 0);
  const float4* bp = reinterpret_cast<const float4*>(down_f32) +
                     base_slot * stride_f4 + static_cast<size_t>(col_u4) * 2u;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

  auto fma8 = [&](float w, float4 lo, float4 hi) {
    s0 = fmaf(w, lo.x, s0); s1 = fmaf(w, lo.y, s1);
    s2 = fmaf(w, lo.z, s2); s3 = fmaf(w, lo.w, s3);
    s4 = fmaf(w, hi.x, s4); s5 = fmaf(w, hi.y, s5);
    s6 = fmaf(w, hi.z, s6); s7 = fmaf(w, hi.w, s7);
  };

  if (top_k == 10 && valid_mask == 0x3FFu) {
    // Explicit scalars (no array indexing -> 0 local/stack spills!)
    const float w0 = __shfl_sync(0xFFFFFFFFu, kw, 0);
    const float w1 = __shfl_sync(0xFFFFFFFFu, kw, 1);
    const float w2 = __shfl_sync(0xFFFFFFFFu, kw, 2);
    const float w3 = __shfl_sync(0xFFFFFFFFu, kw, 3);
    const float w4 = __shfl_sync(0xFFFFFFFFu, kw, 4);
    const float w5 = __shfl_sync(0xFFFFFFFFu, kw, 5);
    const float w6 = __shfl_sync(0xFFFFFFFFu, kw, 6);
    const float w7 = __shfl_sync(0xFFFFFFFFu, kw, 7);
    const float w8 = __shfl_sync(0xFFFFFFFFu, kw, 8);
    const float w9 = __shfl_sync(0xFFFFFFFFu, kw, 9);

    float4 lo = __ldg(bp);                  float4 hi = __ldg(bp + 1u);
    float4 nlo = __ldg(bp + 1 * stride_f4); float4 nhi = __ldg(bp + 1 * stride_f4 + 1u);
    fma8(w0, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 2 * stride_f4); nhi = __ldg(bp + 2 * stride_f4 + 1u);
    fma8(w1, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 3 * stride_f4); nhi = __ldg(bp + 3 * stride_f4 + 1u);
    fma8(w2, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 4 * stride_f4); nhi = __ldg(bp + 4 * stride_f4 + 1u);
    fma8(w3, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 5 * stride_f4); nhi = __ldg(bp + 5 * stride_f4 + 1u);
    fma8(w4, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 6 * stride_f4); nhi = __ldg(bp + 6 * stride_f4 + 1u);
    fma8(w5, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 7 * stride_f4); nhi = __ldg(bp + 7 * stride_f4 + 1u);
    fma8(w6, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 8 * stride_f4); nhi = __ldg(bp + 8 * stride_f4 + 1u);
    fma8(w7, lo, hi); lo = nlo; hi = nhi;
    nlo = __ldg(bp + 9 * stride_f4); nhi = __ldg(bp + 9 * stride_f4 + 1u);
    fma8(w8, lo, hi);
    fma8(w9, nlo, nhi);
  } else {
    for (int k = 0; k < top_k; ++k) {
      const float wk = __shfl_sync(0xFFFFFFFFu, kw, k);
      if ((valid_mask >> k) & 1u) {
        const float4 lo = __ldg(bp + static_cast<size_t>(k) * stride_f4);
        const float4 hi = __ldg(bp + static_cast<size_t>(k) * stride_f4 + 1u);
        fma8(wk, lo, hi);
      }
    }
  }
  return pack_f8_to_u4(s0, s1, s2, s3, s4, s5, s6, s7);
}

template <int H>
__global__ void __launch_bounds__(32, 4)
nv2_push_ar_moe_route_sum_rmsnorm_slice_splith3_kernel(
    const float* __restrict__ down_f32,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PeerPushPtrs ptrs,
    int M, int E, int top_k,
    int slice_start_u4, int slice_len_u4, float eps) {
  constexpr int kHU4 = H >> 3;  // 96
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const uint32_t slot = gen & 3u;
  const size_t epoch_off = static_cast<size_t>(slot) * kPushEpochBytes;

  const int tok = static_cast<int>(blockIdx.x) / 3;
  const int seg = static_cast<int>(blockIdx.x) - tok * 3;
  const int lane = static_cast<int>(threadIdx.x);
  const int col = seg * 32 + lane;
  const uint32_t offset = static_cast<uint32_t>(tok) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(col);

  const uint4 own_esc = push_escape_sentinel_u4(
      moe_route_sum_8_f32_to_u4(down_f32, topk_ids, topk_weights, tok, col, E, top_k, H, lane));
  st_vol_v4(reinterpret_cast<uint4*>(ptrs.push1 + epoch_off) + offset, own_esc);
  st_vol_v4(reinterpret_cast<uint4*>(ptrs.push2 + epoch_off) + offset, own_esc);
  st_vol_v4(reinterpret_cast<uint4*>(ptrs.push3 + epoch_off) + offset, own_esc);

  const bool in_slice = (col >= slice_start_u4 && col < slice_start_u4 + slice_len_u4);
  const uint4 gam_u4 = in_slice ? __ldg(reinterpret_cast<const uint4*>(norm_w) + col)
                                : make_uint4(0u, 0u, 0u, 0u);

  uint4 v1, v2, v3;
  recv_peers3_and_reset_u4(
      reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
      reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
      v1, v2, v3);

  const float2 u0 = reduce4_sym_to_f2(own_esc.x, v1.x, v2.x, v3.x);
  const float2 u1 = reduce4_sym_to_f2(own_esc.y, v1.y, v2.y, v3.y);
  const float2 u2 = reduce4_sym_to_f2(own_esc.z, v1.z, v2.z, v3.z);
  const float2 u3 = reduce4_sym_to_f2(own_esc.w, v1.w, v2.w, v3.w);
  float sq = fmaf(u3.y, u3.y, fmaf(u3.x, u3.x, fmaf(u2.y, u2.y, fmaf(u2.x, u2.x,
             fmaf(u1.y, u1.y, fmaf(u1.x, u1.x, fmaf(u0.y, u0.y, u0.x * u0.x)))))));

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);

  float ir = 0.0f;
  if (lane == 0) {
    const int base_idx = static_cast<int>(slot) * kSplitHMaxM + tok;
    float* sq_ptr = ptrs.sh_sq + base_idx * 2;
    float* inv_ptr = ptrs.sh_inv + base_idx * 2;
    uint32_t* cnt_ptr = ptrs.sh_cnt + base_idx;
    uint32_t* rdy_ptr = ptrs.sh_rdy + base_idx;
    atomicAdd(sq_ptr, sq);
    __threadfence();
    uint32_t old = atomicAdd(cnt_ptr, 1u);
    if (old == 2u) {
      __threadfence();
      const float tot = ld_cv_f32(sq_ptr);
      st_cg_f32(sq_ptr, 0.0f);
      st_cg_u32(cnt_ptr, 0u);
      ir = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
      st_cg_f32(inv_ptr, ir);
      __threadfence();
      st_cg_u32(rdy_ptr, gen);
    } else {
      while (ld_cv_u32(rdy_ptr) != gen) {}
      ir = ld_cv_f32(inv_ptr);
    }
  }
  ir = __shfl_sync(0xffffffffu, ir, 0);

  if (in_slice) {
    reinterpret_cast<uint4*>(out_slice)[static_cast<size_t>(tok) * slice_len_u4 + (col - slice_start_u4)] =
        make_uint4(norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
                   norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
                   norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
                   norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
  }
  __syncwarp();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

template <int H>
__global__ void __launch_bounds__(H / 8, 4)
nv2_push_ar_moe_route_sum_rmsnorm_slice_kernel(
    const float* __restrict__ down_f32,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PeerPushPtrs ptrs,
    int M, int E, int top_k,
    int slice_start_u4, int slice_len_u4, float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const size_t epoch_off = static_cast<size_t>(gen & 3u) * kPushEpochBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  uint4* o_u4 = reinterpret_cast<uint4*>(out_slice);
  const bool in_slice = (tid >= slice_start_u4 && tid < slice_start_u4 + slice_len_u4);
  const uint4 gam_u4 = in_slice ? __ldg(reinterpret_cast<const uint4*>(norm_w) + tid)
                                : make_uint4(0u, 0u, 0u, 0u);
  __shared__ float s_warp[kWarps];

  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);

  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
    const uint4 own_esc = push_escape_sentinel_u4(
        moe_route_sum_8_f32_to_u4(down_f32, topk_ids, topk_weights, m, tid, E, top_k, H, lane));
    st_vol_v4(push1 + offset, own_esc);
    st_vol_v4(push2 + offset, own_esc);
    st_vol_v4(push3 + offset, own_esc);

    uint4 v1, v2, v3;
    recv_peers3_and_reset_u4(
        reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
        v1, v2, v3);

    const float2 u0 = reduce4_sym_to_f2(own_esc.x, v1.x, v2.x, v3.x);
    const float2 u1 = reduce4_sym_to_f2(own_esc.y, v1.y, v2.y, v3.y);
    const float2 u2 = reduce4_sym_to_f2(own_esc.z, v1.z, v2.z, v3.z);
    const float2 u3 = reduce4_sym_to_f2(own_esc.w, v1.w, v2.w, v3.w);
    float sq = fmaf(u3.y, u3.y, fmaf(u3.x, u3.x, fmaf(u2.y, u2.y, fmaf(u2.x, u2.x,
               fmaf(u1.y, u1.y, fmaf(u1.x, u1.x, fmaf(u0.y, u0.y, u0.x * u0.x)))))));

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float ir = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);

    if (in_slice) {
      o_u4[static_cast<size_t>(m) * slice_len_u4 + (tid - slice_start_u4)] = make_uint4(
          norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
          norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
          norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
          norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }

  __syncthreads();
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

// ============================================================================
// 6a. Zero-Spill 2-Shot Full-Mesh NV2 SP4 Wide-Residual + RMSNorm (Prefill)
// ============================================================================
template <int H, bool HAS_P2, bool DO_READ2>
__global__ void __launch_bounds__(H / 8, 2)
nv2_2shot_wide_write_read_rmsnorm_kernel(
    const __half* __restrict__ partial1,
    const __half* __restrict__ partial2,
    __half* __restrict__ streams_shard,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1,
    const __half* __restrict__ norm_w1,
    __half* __restrict__ out1_full,
    const float* __restrict__ read_logit2,
    const __half* __restrict__ norm_w2,
    __half* __restrict__ out2_shard,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M,
    int M_shard,
    float eps1,
    float eps2,
    float max_forget) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = static_cast<size_t>(slot1) * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = static_cast<size_t>(slot2) * kPullSlotBytes;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const size_t shard_u4 = static_cast<size_t>(M_shard) * kHU4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* p1_u4 = reinterpret_cast<const uint4*>(partial1);
  const uint4* p2_u4 = HAS_P2 ? reinterpret_cast<const uint4*>(partial2) : nullptr;

  uint4* d1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot1_off) + static_cast<size_t>(rank) * shard_u4;

  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    const size_t dst_off = static_cast<size_t>(r) * kHU4 + tid;
    uint4 v1 = (m1 < M) ? p1_u4[static_cast<size_t>(m1) * kHU4 + tid] : z4;
    uint4 v2 = (m2 < M) ? p1_u4[static_cast<size_t>(m2) * kHU4 + tid] : z4;
    uint4 v3 = (m3 < M) ? p1_u4[static_cast<size_t>(m3) * kHU4 + tid] : z4;
    if constexpr (HAS_P2) {
      if (m1 < M) v1 = hadd2_u4(v1, p2_u4[static_cast<size_t>(m1) * kHU4 + tid]);
      if (m2 < M) v2 = hadd2_u4(v2, p2_u4[static_cast<size_t>(m2) * kHU4 + tid]);
      if (m3 < M) v3 = hadd2_u4(v3, p2_u4[static_cast<size_t>(m3) * kHU4 + tid]);
    }
    d1[dst_off] = v1;
    d2[dst_off] = v2;
    d3[dst_off] = v3;
  }

  __shared__ float s_w[3];
  __shared__ float s_ret[3];
  __shared__ float s_r1[3];
  __shared__ float s_r2[3];
  __shared__ float s_warp1[kWarps];
  __shared__ float s_warp2[kWarps];

  if (tid < 3) {
    s_w[tid]   = 2.0f * ml5_fast_sigmoid(__ldg(write_logit + tid));
    s_ret[tid] = 1.0f - max_forget * ml5_fast_sigmoid(-__ldg(retention_logit + tid));
    s_r1[tid]  = ml5_fast_sigmoid(__ldg(read_logit1 + tid));
    if constexpr (DO_READ2) s_r2[tid] = ml5_fast_sigmoid(__ldg(read_logit2 + tid));
  }

  grid_p2p_barrier(ptrs, rank, step1);

  const uint4* s1_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p1) * shard_u4;
  const uint4* s2_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p2) * shard_u4;
  const uint4* s3_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p3) * shard_u4;
  // Phase 2 PUSH directly to peers' slot2[rank*shard_u4..] -> zero NVLink pulls!
  uint4* tx1_2 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot2_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* tx2_2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot2_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* tx3_2 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot2_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* st_u4 = reinterpret_cast<uint4*>(streams_shard);
  uint4* o1_u4 = reinterpret_cast<uint4*>(out1_full);
  uint4* o2_u4 = DO_READ2 ? reinterpret_cast<uint4*>(out2_shard) : nullptr;

  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m0 = rank * M_shard + r;
    const size_t r_off = static_cast<size_t>(r) * kHU4 + tid;
    if (m0 >= M) {
      tx1_2[r_off] = z4;
      tx2_2[r_off] = z4;
      tx3_2[r_off] = z4;
      if constexpr (DO_READ2) o2_u4[r_off] = z4;
      continue;
    }

    const size_t m0_off = static_cast<size_t>(m0) * kHU4 + tid;
    uint4 v0 = p1_u4[m0_off];
    if constexpr (HAS_P2) v0 = hadd2_u4(v0, p2_u4[m0_off]);
    const uint4 upd = reduce4_sym_u4(v0, s1_base[r_off], s2_base[r_off], s3_base[r_off]);

    const size_t st_base = static_cast<size_t>(r) * static_cast<size_t>(3 * kHU4) + tid;
    uint4 x0_u4 = __ldg(st_u4 + st_base + 0 * kHU4);
    uint4 x1_u4 = __ldg(st_u4 + st_base + 1 * kHU4);
    uint4 x2_u4 = __ldg(st_u4 + st_base + 2 * kHU4);

    float m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7;
    float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
    float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
    float sq1 = 0.0f, sq2 = 0.0f;

    wide_res_word_step<DO_READ2>(upd.x, x0_u4.x, x1_u4.x, x2_u4.x, s_w, s_ret, s_r1, s_r2,
                                 m1_0, m1_1, sq1, m2_0, m2_1, sq2);
    wide_res_word_step<DO_READ2>(upd.y, x0_u4.y, x1_u4.y, x2_u4.y, s_w, s_ret, s_r1, s_r2,
                                 m1_2, m1_3, sq1, m2_2, m2_3, sq2);
    wide_res_word_step<DO_READ2>(upd.z, x0_u4.z, x1_u4.z, x2_u4.z, s_w, s_ret, s_r1, s_r2,
                                 m1_4, m1_5, sq1, m2_4, m2_5, sq2);
    wide_res_word_step<DO_READ2>(upd.w, x0_u4.w, x1_u4.w, x2_u4.w, s_w, s_ret, s_r1, s_r2,
                                 m1_6, m1_7, sq1, m2_6, m2_7, sq2);

    st_u4[st_base + 0 * kHU4] = x0_u4;
    st_u4[st_base + 1 * kHU4] = x1_u4;
    st_u4[st_base + 2 * kHU4] = x2_u4;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
      if constexpr (DO_READ2) sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
    }
    if (lane == 0) {
      s_warp1[warp] = sq1;
      if constexpr (DO_READ2) s_warp2[warp] = sq2;
    }
    __syncthreads();

    float tot1 = (lane < kWarps) ? s_warp1[lane] : 0.0f;
    float tot2 = (DO_READ2 && lane < kWarps) ? s_warp2[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tot1 += __shfl_xor_sync(0xffffffffu, tot1, off);
      if constexpr (DO_READ2) tot2 += __shfl_xor_sync(0xffffffffu, tot2, off);
    }

    const float ir1 = rsqrtf(tot1 * (1.0f / static_cast<float>(H)) + eps1);
    const uint4 gam1_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w1) + tid);
    const uint4 y1_u4 = make_uint4(
        norm_h2_plain(m1_0, m1_1, gam1_u4.x, ir1),
        norm_h2_plain(m1_2, m1_3, gam1_u4.y, ir1),
        norm_h2_plain(m1_4, m1_5, gam1_u4.z, ir1),
        norm_h2_plain(m1_6, m1_7, gam1_u4.w, ir1));
    o1_u4[m0_off] = y1_u4;
    tx1_2[r_off] = y1_u4;
    tx2_2[r_off] = y1_u4;
    tx3_2[r_off] = y1_u4;

    if constexpr (DO_READ2) {
      const float ir2 = rsqrtf(tot2 * (1.0f / static_cast<float>(H)) + eps2);
      const uint4 gam2_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w2) + tid);
      o2_u4[r_off] = make_uint4(
          norm_h2_plain(m2_0, m2_1, gam2_u4.x, ir2),
          norm_h2_plain(m2_2, m2_3, gam2_u4.y, ir2),
          norm_h2_plain(m2_4, m2_5, gam2_u4.z, ir2),
          norm_h2_plain(m2_6, m2_7, gam2_u4.w, ir2));
    }
    if (r + kPullCTAs < M_shard) __syncthreads();
  }

  grid_p2p_barrier(ptrs, rank, step2);

  // 100% LOCAL HBM2 copy from self slot2 into out1_full!
  const uint4* ls1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p1) * shard_u4;
  const uint4* ls2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p2) * shard_u4;
  const uint4* ls3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p3) * shard_u4;
  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const size_t r_off = static_cast<size_t>(r) * kHU4 + tid;
    const uint4 g1 = ls1[r_off];
    const uint4 g2 = ls2[r_off];
    const uint4 g3 = ls3[r_off];
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    if (m1 < M) o1_u4[static_cast<size_t>(m1) * kHU4 + tid] = g1;
    if (m2 < M) o1_u4[static_cast<size_t>(m2) * kHU4 + tid] = g2;
    if (m3 < M) o1_u4[static_cast<size_t>(m3) * kHU4 + tid] = g3;
  }

  if (tid == 0) d_step[blockIdx.x] = step1 + 2u;
}

// ============================================================================
// 6b. Zero-Spill 2-Shot Full-Mesh NV2 AR + RMSNorm + Column-Slice (Prefill H=768 -> 192)
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 8, 4)
nv2_2shot_rmsnorm_slice_kernel(
    const __half* __restrict__ partial,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M,
    int M_shard,
    int slice_start_u4,
    int slice_len_u4,
    float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = static_cast<size_t>(slot1) * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = static_cast<size_t>(slot2) * kPullSlotBytes;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const size_t shard_u4 = static_cast<size_t>(M_shard) * kHU4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* p_u4 = reinterpret_cast<const uint4*>(partial);
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot1_off) + static_cast<size_t>(rank) * shard_u4;

  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    const size_t dst_off = static_cast<size_t>(r) * kHU4 + tid;
    d1[dst_off] = (m1 < M) ? p_u4[static_cast<size_t>(m1) * kHU4 + tid] : z4;
    d2[dst_off] = (m2 < M) ? p_u4[static_cast<size_t>(m2) * kHU4 + tid] : z4;
    d3[dst_off] = (m3 < M) ? p_u4[static_cast<size_t>(m3) * kHU4 + tid] : z4;
  }

  grid_p2p_barrier(ptrs, rank, step1);

  __shared__ float s_warp[kWarps];
  const uint4 gam_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
  const bool in_my_slice = (tid >= slice_start_u4) && (tid < slice_start_u4 + slice_len_u4);

  const uint4* s1_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p1) * shard_u4;
  const uint4* s2_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p2) * shard_u4;
  const uint4* s3_base = reinterpret_cast<const uint4*>(ptrs.d_self + slot1_off) + static_cast<size_t>(p3) * shard_u4;
  // Exact 1-to-1 targeted PUSH: each column tid belongs to owner = tid / slice_len_u4 -> 3x less NVLink traffic!
  const int owner = tid / slice_len_u4;
  const int c_owner = tid - owner * slice_len_u4;
  const size_t slice_shard_u4 = static_cast<size_t>(M_shard) * slice_len_u4;
  uint8_t* dst_peer_bytes = (owner == rank) ? ptrs.d_self : ((owner == p1) ? ptrs.d_p1 : ((owner == p2) ? ptrs.d_p2 : ptrs.d_p3));
  uint4* tx_owner = reinterpret_cast<uint4*>(dst_peer_bytes + slot2_off) + static_cast<size_t>(rank) * slice_shard_u4;
  uint4* o_u4 = reinterpret_cast<uint4*>(out_slice);

  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m0 = rank * M_shard + r;
    const size_t r_off = static_cast<size_t>(r) * kHU4 + tid;
    if (m0 >= M) continue;
    const uint4 v0 = p_u4[static_cast<size_t>(m0) * kHU4 + tid];
    const uint4 v1 = s1_base[r_off];
    const uint4 v2 = s2_base[r_off];
    const uint4 v3 = s3_base[r_off];
    const float2 u0 = reduce4_sym_to_f2(v0.x, v1.x, v2.x, v3.x);
    const float2 u1 = reduce4_sym_to_f2(v0.y, v1.y, v2.y, v3.y);
    const float2 u2 = reduce4_sym_to_f2(v0.z, v1.z, v2.z, v3.z);
    const float2 u3 = reduce4_sym_to_f2(v0.w, v1.w, v2.w, v3.w);
    float sq = fmaf(u3.y, u3.y, fmaf(u3.x, u3.x, fmaf(u2.y, u2.y, fmaf(u2.x, u2.x,
               fmaf(u1.y, u1.y, fmaf(u1.x, u1.x, fmaf(u0.y, u0.y, u0.x * u0.x)))))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float ir = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
    const uint4 y_u4 = make_uint4(
        norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
        norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
        norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
        norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
    if (in_my_slice) {
      o_u4[static_cast<size_t>(m0) * slice_len_u4 + (tid - slice_start_u4)] = y_u4;
    } else {
      tx_owner[static_cast<size_t>(r) * slice_len_u4 + c_owner] = y_u4;
    }
    if (r + kPullCTAs < M_shard) __syncthreads();
  }

  grid_p2p_barrier(ptrs, rank, step2);

  if (in_my_slice) {
    const int c_dst = tid - slice_start_u4;
    const uint4* ls1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p1) * slice_shard_u4;
    const uint4* ls2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p2) * slice_shard_u4;
    const uint4* ls3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot2_off) + static_cast<size_t>(p3) * slice_shard_u4;
    for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
      const size_t src_off = static_cast<size_t>(r) * slice_len_u4 + c_dst;
      const int m1 = p1 * M_shard + r;
      const int m2 = p2 * M_shard + r;
      const int m3 = p3 * M_shard + r;
      if (m1 < M) o_u4[static_cast<size_t>(m1) * slice_len_u4 + c_dst] = ls1[src_off];
      if (m2 < M) o_u4[static_cast<size_t>(m2) * slice_len_u4 + c_dst] = ls2[src_off];
      if (m3 < M) o_u4[static_cast<size_t>(m3) * slice_len_u4 + c_dst] = ls3[src_off];
    }
  }

  if (tid == 0) d_step[blockIdx.x] = step1 + 2u;
}

// ============================================================================
// 7. 1-Hop NV2 LL Top-1x Vocab Argmax (Zero __threadfence_system(), Zero Spill!)
//    Exchanges torn-write-safe 16B LL packets {v_bits, tag, g_id, tag} across
//    4-slot ring directly over NVLink!
// ============================================================================
__device__ __forceinline__ uint2 poll_top1x_ll(const uint4* addr, uint32_t tag) {
  uint4 pv;
  do {
    pv = ld_vol_v4(addr);
  } while (pv.y != tag || pv.w != tag);
  return make_uint2(pv.x, pv.z);
}

__global__ void __launch_bounds__(256, 2)
nv2_argmax_vocab_shard_kernel(
    const __half* __restrict__ local_logits,
    int32_t* __restrict__ out_ids,
    Top1xPtrs ptrs,
    int rank,
    int M,
    int local_V) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const __half2* row_h2 = reinterpret_cast<const __half2*>(
      local_logits + static_cast<size_t>(row) * local_V);
  const int n2 = local_V >> 1;

  float best_v = -3.402823466e+38f;
  int best_i = -2;  // W2 Non-finite logit guard
  for (int i = tid; i < n2; i += 256) {
    const __half2 h = __ldg(row_h2 + i);
    const float v0 = __low2float(h);
    const float v1 = __high2float(h);
    if (isfinite(v0) && (best_i < 0 || v0 > best_v)) { best_v = v0; best_i = i * 2; }
    if (isfinite(v1) && (best_i < 0 || v1 > best_v)) { best_v = v1; best_i = i * 2 + 1; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? sv[lane] : -3.402823466e+38f;
    int idx = (lane < 8) ? si[lane] : -2;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
      if (oi >= 0 && (idx < 0 || ov > v || (ov == v && oi < idx))) { v = ov; idx = oi; }
    }
    if (lane == 0) {
      uint32_t tag = ld_cv_u32(ptrs.seq_ptr + row) + 1u;
      if (tag == 0u) tag = 4u;
      st_cg_u32(ptrs.seq_ptr + row, tag);

      const uint32_t slot = tag & 3u;
      const size_t slot_off = static_cast<size_t>(slot) * kTop1xSlotStrideU4;
      const int32_t g_id_i = (idx >= 0) ? (rank * local_V + idx) : -2;
      const uint32_t g_id = static_cast<uint32_t>(g_id_i);
      const uint32_t v_bits = __float_as_uint(v);
      const uint4 pkt = make_uint4(v_bits, tag, g_id, tag);
      const size_t own_off = slot_off + static_cast<size_t>(rank) * kTop1xMaxRows + row;

      // 1-hop LL push to all 3 peers (torn-write-safe dual tag -> zero __threadfence_system()!)
      st_vol_v4(ptrs.buf_p1 + own_off, pkt);
      st_vol_v4(ptrs.buf_p2 + own_off, pkt);
      st_vol_v4(ptrs.buf_p3 + own_off, pkt);

      const int p1 = (rank + 1) & 3;
      const int p2 = (rank + 2) & 3;
      const int p3 = (rank + 3) & 3;
      const uint4* base_self = ptrs.buf_self + slot_off + row;
      const uint2 r1 = poll_top1x_ll(base_self + static_cast<size_t>(p1) * kTop1xMaxRows, tag);
      const uint2 r2 = poll_top1x_ll(base_self + static_cast<size_t>(p2) * kTop1xMaxRows, tag);
      const uint2 r3 = poll_top1x_ll(base_self + static_cast<size_t>(p3) * kTop1xMaxRows, tag);

      float bv = v;
      int32_t bi = g_id_i;
      auto cmp = [&](uint2 r) {
        const float pv = __uint_as_float(r.x);
        const int32_t pid = static_cast<int32_t>(r.y);
        if (pid >= 0 && isfinite(pv) && (bi < 0 || pv > bv || (pv == bv && pid < bi))) { bv = pv; bi = pid; }
      };
      cmp(r1); cmp(r2); cmp(r3);
      out_ids[row] = (bi >= 0 && isfinite(bv)) ? bi : -2;
    }
  }
}

// 1-Hop NV2 LL global argmax over pre-reduced per-rank (float val, int32 gid) pairs (~2 us!)
__global__ void __launch_bounds__(128, 4)
nv2_argmax_pairs_ll_kernel(
    const float* __restrict__ local_vals,
    const int32_t* __restrict__ local_ids,
    int32_t* __restrict__ out_ids,
    Top1xPtrs ptrs,
    int rank,
    int M) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= M) return;

  uint32_t tag = ld_cv_u32(ptrs.seq_ptr + row) + 1u;
  if (tag == 0u) tag = 4u;
  st_cg_u32(ptrs.seq_ptr + row, tag);

  const uint32_t slot = tag & 3u;
  const size_t slot_off = static_cast<size_t>(slot) * kTop1xSlotStrideU4;
  const float v = local_vals[row];
  const int32_t g_id = local_ids[row];
  const uint4 pkt = make_uint4(__float_as_uint(v), tag, static_cast<uint32_t>(g_id), tag);
  const size_t own_off = slot_off + static_cast<size_t>(rank) * kTop1xMaxRows + row;

  st_vol_v4(ptrs.buf_p1 + own_off, pkt);
  st_vol_v4(ptrs.buf_p2 + own_off, pkt);
  st_vol_v4(ptrs.buf_p3 + own_off, pkt);

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint4* base_self = ptrs.buf_self + slot_off + row;
  const uint2 r1 = poll_top1x_ll(base_self + static_cast<size_t>(p1) * kTop1xMaxRows, tag);
  const uint2 r2 = poll_top1x_ll(base_self + static_cast<size_t>(p2) * kTop1xMaxRows, tag);
  const uint2 r3 = poll_top1x_ll(base_self + static_cast<size_t>(p3) * kTop1xMaxRows, tag);

  auto is_valid_pair = [](float val, int32_t id) -> bool {
    return id >= 0 && id != 0x7fffffff && isfinite(val);
  };
  float bv = is_valid_pair(v, g_id) ? v : -3.402823466e+38f;
  int32_t bi = is_valid_pair(v, g_id) ? g_id : -2;
  auto cmp = [&](uint2 r) {
    const float pv = __uint_as_float(r.x);
    const int32_t pid = static_cast<int32_t>(r.y);
    if (is_valid_pair(pv, pid) && (bi < 0 || pv > bv || (pv == bv && pid < bi))) { bv = pv; bi = pid; }
  };
  cmp(r1); cmp(r2); cmp(r3);
  out_ids[row] = bi;
}

// Fused 1-Stage NV2 Push-AR (DirectPush-compatible) + optional residual add + RMSNorm(3072)!
// Eliminates 9 separate norm/add launches per MTP-3 round!
template <int H, bool RECV_ONLY, bool HAS_RES, bool WRITE_SUM>
__global__ void __launch_bounds__(H / 8, 2)
nv2_push_ar_rmsnorm_kernel(
    const __half* __restrict__ partial,
    const __half* __restrict__ res_in,
    __half* __restrict__ sum_out,
    const __half* __restrict__ norm_w,
    __half* __restrict__ norm_out,
    PeerPushPtrs ptrs,
    int M, float eps) {
  constexpr int kHU4 = H >> 3;       // 384
  constexpr int kWarps = kHU4 >> 5;  // 12
  const uint32_t gen = next_push_gen(ptrs.push_gen);
  const size_t epoch_off = static_cast<size_t>(gen & 3u) * kPushEpochBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_warp[kWarps];

  const uint4* p_u4 = reinterpret_cast<const uint4*>(partial);
  if constexpr (!RECV_ONLY) {
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
      const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
      const uint4 esc = push_escape_sentinel_u4(p_u4[offset]);
      st_vol_v4(push1 + offset, esc);
      st_vol_v4(push2 + offset, esc);
      st_vol_v4(push3 + offset, esc);
    }
  }

  const uint4 gam_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const uint32_t offset = static_cast<uint32_t>(m) * static_cast<uint32_t>(kHU4) + static_cast<uint32_t>(tid);
    const uint4 own_esc = push_escape_sentinel_u4(p_u4[offset]);
    uint4 res_u4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HAS_RES) {
      res_u4 = reinterpret_cast<const uint4*>(res_in)[offset];
    }

    uint4 v1, v2, v3;
    recv_peers3_and_reset_u4(
        reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off) + offset,
        reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off) + offset,
        v1, v2, v3);

    uint4 ar_u4 = reduce4_sym_u4(own_esc, v1, v2, v3);
    if constexpr (HAS_RES) {
      ar_u4 = hadd2_u4(ar_u4, res_u4);
    }
    if constexpr (WRITE_SUM) {
      reinterpret_cast<uint4*>(sum_out)[offset] = ar_u4;
    }

    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ar_u4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ar_u4.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ar_u4.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&ar_u4.w));
    float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
               fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
      if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
    }
    __syncthreads();
    const float ir = s_warp[0];
    reinterpret_cast<uint4*>(norm_out)[offset] = make_uint4(
        norm_h2_plain(f0.x, f0.y, gam_u4.x, ir),
        norm_h2_plain(f1.x, f1.y, gam_u4.y, ir),
        norm_h2_plain(f2.x, f2.y, gam_u4.z, ir),
        norm_h2_plain(f3.x, f3.y, gam_u4.w, ir));
    __syncthreads();
  }
  commit_push_gen(ptrs.push_gen, ptrs.push_done_counter, gen);
}

// ============================================================================
// 8. Fused 1-Hop NV2 LL Sharded Down-Proj AllGather + Router Top-10 Merge!
//    - M <= 128: 1-hop LL 4-slot ring (192 thr/CTA, 1 CTA/tok, 0 spills, 1 RTT!)
//    - M >  128: 1-barrier Pull over pull_data (80 CTAs, handles M <= 2048!)
// ============================================================================
__device__ __forceinline__ void local_top10_of_128(
    const __half* __restrict__ logit_row,
    const float* __restrict__ bias_128,
    int rank, int lane,
    float& out_sel, float& out_prob, int32_t& out_gid) {
  const float l0 = __half2float(__ldg(logit_row + lane + 0));
  const float l1 = __half2float(__ldg(logit_row + lane + 32));
  const float l2 = __half2float(__ldg(logit_row + lane + 64));
  const float l3 = __half2float(__ldg(logit_row + lane + 96));
  const float p0 = ml5_fast_sigmoid(l0);
  const float p1 = ml5_fast_sigmoid(l1);
  const float p2 = ml5_fast_sigmoid(l2);
  const float p3 = ml5_fast_sigmoid(l3);
  float s0 = p0 + __ldg(bias_128 + lane + 0);
  float s1 = p1 + __ldg(bias_128 + lane + 32);
  float s2 = p2 + __ldg(bias_128 + lane + 64);
  float s3 = p3 + __ldg(bias_128 + lane + 96);

  out_sel = -1.0e38f;
  out_prob = 0.0f;
  out_gid = 0;
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    float lv = s0; int le = lane;      float lp = p0;
    if (s1 > lv) { lv = s1; le = lane + 32; lp = p1; }
    if (s2 > lv) { lv = s2; le = lane + 64; lp = p2; }
    if (s3 > lv) { lv = s3; le = lane + 96; lp = p3; }
    float mv = lv; int me = le;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
      const int oe   = __shfl_xor_sync(0xffffffffu, me, off);
      if (ov > mv || (ov == mv && oe < me)) { mv = ov; me = oe; }
    }
    const int win_lane = me & 31;
    const float win_prob = __shfl_sync(0xffffffffu, lp, win_lane);
    if (lane == win_lane) {
      const int wi = me >> 5;
      if (wi == 0) s0 = -1.0e38f;
      else if (wi == 1) s1 = -1.0e38f;
      else if (wi == 2) s2 = -1.0e38f;
      else s3 = -1.0e38f;
    }
    if (lane == k) {
      out_sel = mv;
      out_prob = win_prob;
      out_gid = rank * 128 + me;
    }
  }
}

__device__ __forceinline__ void merge_top10_of_40(
    const float* s_sel, const float* s_prob, const int32_t* s_gid,
    int lane, float routed_scale,
    float* __restrict__ out_w, int32_t* __restrict__ out_id) {
  float c0 = s_sel[lane];
  float q0 = s_prob[lane];
  int32_t g0 = s_gid[lane];
  float c1 = (lane < 8) ? s_sel[lane + 32] : -1.0e38f;
  float q1 = (lane < 8) ? s_prob[lane + 32] : 0.0f;
  int32_t g1 = (lane < 8) ? s_gid[lane + 32] : 1000000;

  int32_t my_id = 0;
  float my_p = 0.0f;
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    float lv = c0; int32_t lg = g0; float lp = q0;
    if (c1 > lv || (c1 == lv && g1 < lg)) { lv = c1; lg = g1; lp = q1; }
    float mv = lv; int32_t mg = lg;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
      const int32_t og = __shfl_xor_sync(0xffffffffu, mg, off);
      if (ov > mv || (ov == mv && og < mg)) { mv = ov; mg = og; }
    }
    // Broadcast winning prob from whichever lane holds mg
    const float cand_p = (lg == mg) ? lp : 0.0f;
    float wp = cand_p;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wp += __shfl_xor_sync(0xffffffffu, wp, off);
    if (g0 == mg) c0 = -1.0e38f;
    if (g1 == mg) c1 = -1.0e38f;
    if (lane == k) { my_id = mg; my_p = wp; }
  }

  float sum_p = (lane < 10) ? my_p : 0.0f;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) sum_p += __shfl_xor_sync(0xffffffffu, sum_p, off);
  if (lane < 10) {
    const float inv_s = (sum_p > 1e-12f) ? (routed_scale / sum_p) : 0.0f;
    out_id[lane] = my_id;
    out_w[lane]  = my_p * inv_s;
  }
}

__global__ void __launch_bounds__(192, 4)
nv2_ll_down_ag_and_router_top10_kernel(
    const __half* __restrict__ down_shard,      // [M, 192]
    const __half* __restrict__ r_logits_shard,  // [M, 128]
    const float* __restrict__ router_biases,    // [128]
    __half* __restrict__ routed_in_full,        // [M, 768]
    float* __restrict__ topk_weights,           // [M, 10]
    int32_t* __restrict__ topk_ids,             // [M, 10]
    ShLlPtrs ptrs,
    int rank,
    int M,
    float routed_scale) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= M) return;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ uint32_t s_tag;
  __shared__ float s_sel[40];
  __shared__ float s_prob[40];
  __shared__ int32_t s_gid[40];

  if (tid == 0) {
    uint32_t t = ld_cv_u32(ptrs.seq_ptr + tok) + 1u;
    if (t == 0u) t = 4u;
    s_tag = t;
  }
  __syncthreads();

  const uint32_t tag = s_tag;
  const uint32_t slot = tag & 3u;
  const size_t slot_off = static_cast<size_t>(slot) * kShLlSlotStrideU4;
  const size_t own_row_off = slot_off + static_cast<size_t>(rank) * kShLlRankStrideU4 +
                             static_cast<size_t>(tok) * kShLlRowStrideU4;

  if (tid < 32) {
    // Warp 0: Local Top-10 of 128 -> 1-hop LL push + poll -> Global Top-10 of 40!
    const int lane = tid;
    float my_sel, my_prob;
    int32_t my_gid;
    local_top10_of_128(r_logits_shard + static_cast<size_t>(tok) * 128,
                       router_biases, rank, lane, my_sel, my_prob, my_gid);
    if (lane < 10) {
      s_sel[lane]  = my_sel;
      s_prob[lane] = my_prob;
      s_gid[lane]  = my_gid;
      const uint4 pkt_a = make_uint4(__float_as_uint(my_sel), tag, static_cast<uint32_t>(my_gid), tag);
      const size_t off_a = own_row_off + 48u + static_cast<size_t>(lane);
      st_vol_v4(ptrs.buf_p1 + off_a, pkt_a);
      st_vol_v4(ptrs.buf_p2 + off_a, pkt_a);
      st_vol_v4(ptrs.buf_p3 + off_a, pkt_a);
    }
    const float pe = __shfl_sync(0xffffffffu, my_prob, (lane < 5) ? (lane * 2) : 0);
    const float po = __shfl_sync(0xffffffffu, my_prob, (lane < 5) ? (lane * 2 + 1) : 0);
    if (lane < 5) {
      const uint4 pkt_b = make_uint4(__float_as_uint(pe), tag, __float_as_uint(po), tag);
      const size_t off_b = own_row_off + 58u + static_cast<size_t>(lane);
      st_vol_v4(ptrs.buf_p1 + off_b, pkt_b);
      st_vol_v4(ptrs.buf_p2 + off_b, pkt_b);
      st_vol_v4(ptrs.buf_p3 + off_b, pkt_b);
    }

    const uint4* self_slot = ptrs.buf_self + slot_off + static_cast<size_t>(tok) * kShLlRowStrideU4;
    if (lane < 30) {
      const int pidx = lane / 10;
      const int ck = lane - pidx * 10;
      const int pr = (rank + 1 + pidx) & 3;
      const uint2 ra = poll_top1x_ll(self_slot + static_cast<size_t>(pr) * kShLlRankStrideU4 + 48u + ck, tag);
      s_sel[10 + lane] = __uint_as_float(ra.x);
      s_gid[10 + lane] = static_cast<int32_t>(ra.y);
    }
    if (lane < 15) {
      const int pidx = lane / 5;
      const int pk = lane - pidx * 5;
      const int pr = (rank + 1 + pidx) & 3;
      const uint2 rb = poll_top1x_ll(self_slot + static_cast<size_t>(pr) * kShLlRankStrideU4 + 58u + pk, tag);
      s_prob[10 + pidx * 10 + pk * 2 + 0] = __uint_as_float(rb.x);
      s_prob[10 + pidx * 10 + pk * 2 + 1] = __uint_as_float(rb.y);
    }
    __syncwarp();

    merge_top10_of_40(s_sel, s_prob, s_gid, lane, routed_scale,
                      topk_weights + static_cast<size_t>(tok) * 10,
                      topk_ids + static_cast<size_t>(tok) * 10);
  } else if (tid < 176) {
    // Warps 1..5 (144 threads): push 48 uint2s of down_proj + poll 3x48 peer uint2s in parallel!
    const int idx = tid - 32;  // 0..143
    uint2* full_u2 = reinterpret_cast<uint2*>(routed_in_full) + static_cast<size_t>(tok) * 192;
    if (idx < 48) {
      const uint2 v = reinterpret_cast<const uint2*>(down_shard)[static_cast<size_t>(tok) * 48 + idx];
      full_u2[static_cast<size_t>(rank) * 48 + idx] = v;
      const uint4 pkt = make_uint4(v.x, tag, v.y, tag);
      const size_t off_d = own_row_off + static_cast<size_t>(idx);
      st_vol_v4(ptrs.buf_p1 + off_d, pkt);
      st_vol_v4(ptrs.buf_p2 + off_d, pkt);
      st_vol_v4(ptrs.buf_p3 + off_d, pkt);
    }
    const int pidx = idx / 48;         // 0, 1, 2
    const int j = idx - pidx * 48;     // 0..47
    const int pr = (rank + 1 + pidx) & 3;
    const uint4* self_slot = ptrs.buf_self + slot_off + static_cast<size_t>(tok) * kShLlRowStrideU4;
    const uint2 rv = poll_top1x_ll(self_slot + static_cast<size_t>(pr) * kShLlRankStrideU4 + j, tag);
    full_u2[static_cast<size_t>(pr) * 48 + j] = rv;
  }

  __syncthreads();
  if (tid == 0) st_cg_u32(ptrs.seq_ptr + tok, tag);
}

// Prefill path (M > 128, up to M <= 16384): 1-barrier 100% PUSH + 4-warp parallel (0 per-tok syncs!)
// Per-rank region in pull_data[slot]: rank * M * 34 uint4s = 4 * M * 544 B (26.7 MiB @ M=12288 << 80 MiB!)
__global__ void __launch_bounds__(256, 2)
nv2_pull_down_ag_and_router_top10_kernel(
    const __half* __restrict__ down_shard,      // [M, 192]
    const __half* __restrict__ r_logits_shard,  // [M, 128]
    const float* __restrict__ router_biases,    // [128]
    __half* __restrict__ routed_in_full,        // [M, 768]
    float* __restrict__ topk_weights,           // [M, 10]
    int32_t* __restrict__ topk_ids,             // [M, 10]
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M,
    float routed_scale) {
  constexpr int kRowU4 = 34;  // 24 (down_proj 192 halfs) + 10 (top10 {sel, prob, gid, 0})
  constexpr int kWarps = 8;
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = static_cast<size_t>(slot) * kPullSlotBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const size_t rank_stride = static_cast<size_t>(M) * kRowU4;

  uint4* tx0 = reinterpret_cast<uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* tx1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot_off)   + static_cast<size_t>(rank) * rank_stride;
  uint4* tx2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot_off)   + static_cast<size_t>(rank) * rank_stride;
  uint4* tx3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot_off)   + static_cast<size_t>(rank) * rank_stride;
  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_shard);
  uint4* full_u4 = reinterpret_cast<uint4*>(routed_in_full);

  // Phase 1: 8 warps in parallel — each warp owns 1 token, computes local Top-10 and PUSHES down_proj + Top-10 to all 3 peers!
  const int tok_step = kPullCTAs * kWarps;
  for (int tok = static_cast<int>(blockIdx.x) * kWarps + wid; tok < M; tok += tok_step) {
    const size_t row_off = static_cast<size_t>(tok) * kRowU4;
    float my_sel, my_prob;
    int32_t my_gid;
    local_top10_of_128(r_logits_shard + static_cast<size_t>(tok) * 128,
                       router_biases, rank, lane, my_sel, my_prob, my_gid);
    if (lane < 10) {
      const uint4 c = make_uint4(__float_as_uint(my_sel), __float_as_uint(my_prob),
                                 static_cast<uint32_t>(my_gid), 0u);
      tx0[row_off + 24 + lane] = c;
      tx1[row_off + 24 + lane] = c;
      tx2[row_off + 24 + lane] = c;
      tx3[row_off + 24 + lane] = c;
    }
    if (lane < 24) {
      const uint4 v = down_u4[static_cast<size_t>(tok) * 24 + lane];
      full_u4[static_cast<size_t>(tok) * 96 + static_cast<size_t>(rank) * 24 + lane] = v;
      tx1[row_off + lane] = v;
      tx2[row_off + lane] = v;
      tx3[row_off + lane] = v;
    }
  }

  grid_p2p_barrier(ptrs, rank, step);

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint4* s0 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(rank) * rank_stride;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p1) * rank_stride;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p2) * rank_stride;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p3) * rank_stride;

  __shared__ float s_sel[kWarps][40];
  __shared__ float s_prob[kWarps][40];
  __shared__ int32_t s_gid[kWarps][40];

  // Phase 2: 100% LOCAL HBM2 reads + 8 warps independently merging Top-10 & scattering down_proj (ZERO __syncthreads()!)
  for (int tok = static_cast<int>(blockIdx.x) * kWarps + wid; tok < M; tok += tok_step) {
    const size_t row_off = static_cast<size_t>(tok) * kRowU4;
    if (lane < 24) {
      const size_t fo = static_cast<size_t>(tok) * 96;
      full_u4[fo + static_cast<size_t>(p1) * 24 + lane] = s1[row_off + lane];
      full_u4[fo + static_cast<size_t>(p2) * 24 + lane] = s2[row_off + lane];
      full_u4[fo + static_cast<size_t>(p3) * 24 + lane] = s3[row_off + lane];
    }
    if (lane < 10) {
      const uint4 c0 = s0[row_off + 24 + lane];
      const uint4 c1 = s1[row_off + 24 + lane];
      const uint4 c2 = s2[row_off + 24 + lane];
      const uint4 c3 = s3[row_off + 24 + lane];
      s_sel[wid][0  + lane] = __uint_as_float(c0.x); s_prob[wid][0  + lane] = __uint_as_float(c0.y); s_gid[wid][0  + lane] = static_cast<int32_t>(c0.z);
      s_sel[wid][10 + lane] = __uint_as_float(c1.x); s_prob[wid][10 + lane] = __uint_as_float(c1.y); s_gid[wid][10 + lane] = static_cast<int32_t>(c1.z);
      s_sel[wid][20 + lane] = __uint_as_float(c2.x); s_prob[wid][20 + lane] = __uint_as_float(c2.y); s_gid[wid][20 + lane] = static_cast<int32_t>(c2.z);
      s_sel[wid][30 + lane] = __uint_as_float(c3.x); s_prob[wid][30 + lane] = __uint_as_float(c3.y); s_gid[wid][30 + lane] = static_cast<int32_t>(c3.z);
    }
    __syncwarp();
    merge_top10_of_40(s_sel[wid], s_prob[wid], s_gid[wid], lane, routed_scale,
                      topk_weights + static_cast<size_t>(tok) * 10,
                      topk_ids + static_cast<size_t>(tok) * 10);
  }

  if (tid == 0) d_step[blockIdx.x] = step + 1u;
}

inline DcpLlPtrs make_dcp_ll_ptrs(int rank) {
  DcpLlPtrs p;
  p.buf_r0 = g_nv2.r[0].dcp_ll_buf;
  p.buf_r1 = g_nv2.r[1].dcp_ll_buf;
  p.buf_r2 = g_nv2.r[2].dcp_ll_buf;
  p.buf_r3 = g_nv2.r[3].dcp_ll_buf;
  p.parity_ptr = g_nv2.r[rank].dcp_ll_parity;
  return p;
}

__device__ __forceinline__ uint4* dcp_rank_buf(const DcpLlPtrs& p, int r) {
  return (r == 0) ? p.buf_r0 : ((r == 1) ? p.buf_r1 : ((r == 2) ? p.buf_r2 : p.buf_r3));
}

__device__ __forceinline__ uint32_t dcp_esc_u32(uint32_t v) {
  return (v == 0xFFFFFFFFu) ? 0xFFFFFFFEu : v;
}

__device__ __forceinline__ uint4 dcp_esc_u4(uint4 v) {
  return make_uint4(dcp_esc_u32(v.x), dcp_esc_u32(v.y), dcp_esc_u32(v.z), dcp_esc_u32(v.w));
}

__device__ __forceinline__ void dcp_st_vol_u4(uint4* dst, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 dcp_poll_clear_u4(uint4* src) {
  uint4 v;
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
  } while (v.x == 0xFFFFFFFFu || v.y == 0xFFFFFFFFu || v.z == 0xFFFFFFFFu || v.w == 0xFFFFFFFFu);
  const uint4 kEmpty = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  dcp_st_vol_u4(src, kEmpty);
  return v;
}

// 1-RTT NV2 LL Q AllGather: qkv[m_off..m_off+m_chunk, qkv_stride] -> q_full[4, M_total, 4, 256]
__global__ void __launch_bounds__(128, 4)
nv2_dcp4_ll_allgather_q_f16_kernel(
    const __half* __restrict__ qkv,
    __half* __restrict__ q_full,
    DcpLlPtrs p, int self, int m_off, int m_chunk, int M_total, int qkv_stride) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= m_chunk) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int gtok = m_off + tok;

  uint32_t parity;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(parity) : "l"(p.parity_ptr + tok) : "memory");
  parity &= 1u;
  const size_t bank_off = static_cast<size_t>(parity) * kDcpLlBankU4;
  const size_t loc = static_cast<size_t>(tok) * kDcpLlSlotU4 + static_cast<size_t>(tid);

  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
      qkv + static_cast<size_t>(gtok) * qkv_stride) + tid);
  const uint4 q_esc = dcp_esc_u4(qv);

  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  const size_t tx_off = bank_off + static_cast<size_t>(self) * kDcpLlChanU4 + loc;
  dcp_st_vol_u4(dcp_rank_buf(p, p1) + tx_off, q_esc);
  dcp_st_vol_u4(dcp_rank_buf(p, p2) + tx_off, q_esc);
  dcp_st_vol_u4(dcp_rank_buf(p, p3) + tx_off, q_esc);

  uint4* const dst_u4 = reinterpret_cast<uint4*>(q_full);
  dst_u4[(static_cast<size_t>(self) * M_total + gtok) * 128u + tid] = qv;

  uint4* const mine = dcp_rank_buf(p, self) + bank_off;
  dst_u4[(static_cast<size_t>(p1) * M_total + gtok) * 128u + tid] =
      dcp_poll_clear_u4(mine + static_cast<size_t>(p1) * kDcpLlChanU4 + loc);
  dst_u4[(static_cast<size_t>(p2) * M_total + gtok) * 128u + tid] =
      dcp_poll_clear_u4(mine + static_cast<size_t>(p2) * kDcpLlChanU4 + loc);
  dst_u4[(static_cast<size_t>(p3) * M_total + gtok) * 128u + tid] =
      dcp_poll_clear_u4(mine + static_cast<size_t>(p3) * kDcpLlChanU4 + loc);

  __syncthreads();
  if (tid == 0) p.parity_ptr[tok] = parity ^ 1u;
}

// 1-Launch Bulk NV2 PUSH Q AllGather for Prefill (M > 80, replaces 13+ sequential LL launches!)
__global__ void __launch_bounds__(128, 4)
nv2_dcp4_bulk_allgather_q_f16_kernel(
    const __half* __restrict__ qkv,
    __half* __restrict__ q_full,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M,
    int qkv_stride) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = static_cast<size_t>(slot) * kPullSlotBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const size_t rank_stride = static_cast<size_t>(M) * 128u;

  uint4* tx1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* tx2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* tx3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* dst_u4 = reinterpret_cast<uint4*>(q_full);

  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += kPullCTAs) {
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
        qkv + static_cast<size_t>(tok) * qkv_stride) + tid);
    const size_t ro = static_cast<size_t>(tok) * 128u + tid;
    dst_u4[(static_cast<size_t>(rank) * M + tok) * 128u + tid] = qv;
    tx1[ro] = qv;
    tx2[ro] = qv;
    tx3[ro] = qv;
  }

  grid_p2p_barrier(ptrs, rank, step);

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p1) * rank_stride;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p2) * rank_stride;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p3) * rank_stride;
  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += kPullCTAs) {
    const size_t ro = static_cast<size_t>(tok) * 128u + tid;
    dst_u4[(static_cast<size_t>(p1) * M + tok) * 128u + tid] = s1[ro];
    dst_u4[(static_cast<size_t>(p2) * M + tok) * 128u + tid] = s2[ro];
    dst_u4[(static_cast<size_t>(p3) * M + tok) * 128u + tid] = s3[ro];
  }

  if (tid == 0) d_step[blockIdx.x] = step + 1u;
}

// 1-Launch Bulk NV2 Targeted-PUSH DCP4 Combine for Prefill (num_splits == 1, M > 80)
// Layout per token per sender rank in peer's slot: [128 uint4s O (4 heads x 256 f16)] + [1 uint4 LSE (4 floats)]
__global__ void __launch_bounds__(128, 4)
nv2_dcp4_bulk_combine_sp1_f16_kernel(
    const __half* __restrict__ split_o,    // [M, 1, 16, 256]
    const float*  __restrict__ split_lse,  // [M, 1, 16]
    __half* __restrict__ out_local,        // [M, 4, 256]
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M) {
  constexpr size_t kTokU4 = 129u;
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = static_cast<size_t>(slot) * kPullSlotBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int hl = tid >> 5;   // 0..3
  const int sub = tid & 31;  // 0..31 (8 f16 = 1 uint4 per thread, 32*8 = 256 dims!)
  const size_t rank_stride = static_cast<size_t>(M) * kTokU4;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  uint4* tx1 = reinterpret_cast<uint4*>(ptrs.d_p1 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* tx2 = reinterpret_cast<uint4*>(ptrs.d_p2 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  uint4* tx3 = reinterpret_cast<uint4*>(ptrs.d_p3 + slot_off) + static_cast<size_t>(rank) * rank_stride;
  const uint4* o_u4 = reinterpret_cast<const uint4*>(split_o);

  // Phase 1: Targeted PUSH — send each peer ONLY its 4 owned heads + 4 LSE floats!
  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += kPullCTAs) {
    const size_t ro = static_cast<size_t>(tok) * kTokU4;
    const size_t tok_o = static_cast<size_t>(tok) * 512u;
    tx1[ro + tid] = o_u4[tok_o + static_cast<size_t>(p1) * 128u + tid];
    tx2[ro + tid] = o_u4[tok_o + static_cast<size_t>(p2) * 128u + tid];
    tx3[ro + tid] = o_u4[tok_o + static_cast<size_t>(p3) * 128u + tid];
    if (tid < 3) {
      const int pr = (tid == 0) ? p1 : ((tid == 1) ? p2 : p3);
      uint4* tx = (tid == 0) ? tx1 : ((tid == 1) ? tx2 : tx3);
      const float* lp = split_lse + static_cast<size_t>(tok) * 16u + static_cast<size_t>(pr) * 4u;
      tx[ro + 128u] = make_uint4(__float_as_uint(lp[0]), __float_as_uint(lp[1]),
                                 __float_as_uint(lp[2]), __float_as_uint(lp[3]));
    }
  }

  grid_p2p_barrier(ptrs, rank, step);

  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p1) * rank_stride;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p2) * rank_stride;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.d_self + slot_off) + static_cast<size_t>(p3) * rank_stride;
  uint4* dst_u4 = reinterpret_cast<uint4*>(out_local);

  // Phase 2: 100% LOCAL HBM2 reads + exact 4-shard LSE combine!
  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += kPullCTAs) {
    const size_t ro = static_cast<size_t>(tok) * kTokU4;
    const float l0 = split_lse[static_cast<size_t>(tok) * 16u + static_cast<size_t>(rank) * 4u + hl];
    const float l1 = reinterpret_cast<const float*>(s1 + ro + 128u)[hl];
    const float l2 = reinterpret_cast<const float*>(s2 + ro + 128u)[hl];
    const float l3 = reinterpret_cast<const float*>(s3 + ro + 128u)[hl];
    float mx = -1e30f;
    if (l0 > -1e20f) mx = fmaxf(mx, l0);
    if (l1 > -1e20f) mx = fmaxf(mx, l1);
    if (l2 > -1e20f) mx = fmaxf(mx, l2);
    if (l3 > -1e20f) mx = fmaxf(mx, l3);
    const float w0 = (l0 > -1e20f) ? expf(l0 - mx) : 0.0f;
    const float w1 = (l1 > -1e20f) ? expf(l1 - mx) : 0.0f;
    const float w2 = (l2 > -1e20f) ? expf(l2 - mx) : 0.0f;
    const float w3 = (l3 > -1e20f) ? expf(l3 - mx) : 0.0f;
    const float z = w0 + w1 + w2 + w3;
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    const float c0 = w0 * inv_z, c1 = w1 * inv_z, c2 = w2 * inv_z, c3 = w3 * inv_z;

    const uint4 v0 = o_u4[static_cast<size_t>(tok) * 512u + static_cast<size_t>(rank) * 128u + tid];
    const uint4 v1 = s1[ro + tid];
    const uint4 v2 = s2[ro + tid];
    const uint4 v3 = s3[ro + tid];
    auto blend = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
      float rx = 0.0f, ry = 0.0f;
      if (c0 > 0.0f) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
        rx = fmaf(c0, f0.x, rx); ry = fmaf(c0, f0.y, ry);
      }
      if (c1 > 0.0f) {
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
        rx = fmaf(c1, f1.x, rx); ry = fmaf(c1, f1.y, ry);
      }
      if (c2 > 0.0f) {
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
        rx = fmaf(c2, f2.x, rx); ry = fmaf(c2, f2.y, ry);
      }
      if (c3 > 0.0f) {
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
        rx = fmaf(c3, f3.x, rx); ry = fmaf(c3, f3.y, ry);
      }
      const __half2 res = __floats2half2_rn(rx, ry);
      return *reinterpret_cast<const uint32_t*>(&res);
    };
    dst_u4[static_cast<size_t>(tok) * 128u + tid] = make_uint4(
        blend(v0.x, v1.x, v2.x, v3.x),
        blend(v0.y, v1.y, v2.y, v3.y),
        blend(v0.z, v1.z, v2.z, v3.z),
        blend(v0.w, v1.w, v2.w, v3.w));
  }

  if (tid == 0) d_step[blockIdx.x] = step + 1u;
}

// Super-Fused Split-K Reduce + 1-RTT NV2 LL O+LSE Exchange + 4-Shard LSE Combine (H_local=4, D=256!)
template <int kHeadsPerCta>
__global__ void __launch_bounds__(128, 4)
nv2_dcp4_splitk_reduce_ll_combine_kernel(
    const __half* __restrict__ split_o,
    const float*  __restrict__ split_lse,
    __half* __restrict__ out_local,
    DcpLlPtrs p, int self, int m_off, int m_chunk, int num_splits) {
  static_assert(kHeadsPerCta == 1 || kHeadsPerCta == 4);
  constexpr int kGroups = 4 / kHeadsPerCta;
  __shared__ float s_w[4][32];
  __shared__ float s_inv_z[4];
  __shared__ float s_lse_g[kHeadsPerCta][4];
  __shared__ float s_peer_lse[kHeadsPerCta][4];
  __shared__ float s_peer_w[kHeadsPerCta][4];
  __shared__ float s_peer_inv_z[kHeadsPerCta];

  const int tok = static_cast<int>(blockIdx.x);
  const int g_blk = static_cast<int>(blockIdx.y);
  if (tok >= m_chunk || g_blk >= kGroups) return;
  const int gtok = m_off + tok;
  const int tid = static_cast<int>(threadIdx.x);
  const int g = tid >> 5;
  const int sub = tid & 31;
  const int h0 = g_blk * kHeadsPerCta;
  const int q_id = tok * kGroups + g_blk;
  const size_t base_s = static_cast<size_t>(gtok) * num_splits;

  uint32_t parity;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(parity) : "l"(p.parity_ptr + q_id) : "memory");
  parity &= 1u;
  const size_t bank_off = static_cast<size_t>(parity) * kDcpLlBankU4;
  const size_t base_loc = static_cast<size_t>(q_id) * kDcpLlSlotU4;
  uint4* const mine = dcp_rank_buf(p, self) + bank_off;

  uint4 own_out[kHeadsPerCta];
#pragma unroll
  for (int kh = 0; kh < kHeadsPerCta; ++kh) {
    const int hl = h0 + kh;
    const int h = (g << 2) | hl;
    if (sub == 0) {
      float g_max = -1e30f;
      for (int s = 0; s < num_splits; ++s) {
        const float lv = split_lse[(base_s + s) * 16u + h];
        if (lv > -1e20f) g_max = fmaxf(g_max, lv);
      }
      float z = 0.0f;
      for (int s = 0; s < num_splits; ++s) {
        const float lv = split_lse[(base_s + s) * 16u + h];
        const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
        s_w[g][s] = w;
        z += w;
      }
      s_lse_g[kh][g] = (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
      s_inv_z[g] = (z > 0.0f) ? (1.0f / z) : 0.0f;
    }
    __syncwarp();

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int s = 0; s < num_splits; ++s) {
      const float w = s_w[g][s];
      if (w == 0.0f) continue;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(
          split_o + ((base_s + s) * 16u + h) * 256u) + sub);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
      a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
      a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
      a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
    }
    const float inv = s_inv_z[g];
    const __half2 oh0 = __floats2half2_rn(a0 * inv, a1 * inv);
    const __half2 oh1 = __floats2half2_rn(a2 * inv, a3 * inv);
    const __half2 oh2 = __floats2half2_rn(a4 * inv, a5 * inv);
    const __half2 oh3 = __floats2half2_rn(a6 * inv, a7 * inv);
    const uint4 out_v = make_uint4(
        *reinterpret_cast<const uint32_t*>(&oh0), *reinterpret_cast<const uint32_t*>(&oh1),
        *reinterpret_cast<const uint32_t*>(&oh2), *reinterpret_cast<const uint32_t*>(&oh3));
    own_out[kh] = out_v;

    if (g != self) {
      uint4* const peer_dst = dcp_rank_buf(p, g) + bank_off +
                              static_cast<size_t>(self) * kDcpLlChanU4 +
                              base_loc + static_cast<size_t>(kh) * 33u;
      dcp_st_vol_u4(peer_dst + sub, dcp_esc_u4(out_v));
      if (sub == 0) {
        dcp_st_vol_u4(peer_dst + 32u,
                      make_uint4(dcp_esc_u32(__float_as_uint(s_lse_g[kh][g])), 0u, 0u, 0u));
      }
    }
  }

  if (g == self && sub < 4) {
#pragma unroll
    for (int kh = 0; kh < kHeadsPerCta; ++kh) {
      float lv = s_lse_g[kh][self];
      if (sub != self) {
        const size_t lloc = static_cast<size_t>(sub) * kDcpLlChanU4 + base_loc +
                            static_cast<size_t>(kh) * 33u + 32u;
        const uint4 lp = dcp_poll_clear_u4(mine + lloc);
        lv = __uint_as_float(lp.x);
      }
      s_peer_lse[kh][sub] = lv;
    }
  }
  __syncthreads();

  if (g == self && sub < kHeadsPerCta) {
    const int kh = sub;
    float g_max = -1e30f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (s_peer_lse[kh][s] > -1e20f) g_max = fmaxf(g_max, s_peer_lse[kh][s]);
    }
    float z = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float w = (s_peer_lse[kh][s] > -1e20f) ? expf(s_peer_lse[kh][s] - g_max) : 0.0f;
      s_peer_w[kh][s] = w;
      z += w;
    }
    s_peer_inv_z[kh] = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  if (g == self) {
#pragma unroll
    for (int kh = 0; kh < kHeadsPerCta; ++kh) {
      const size_t h_base = base_loc + static_cast<size_t>(kh) * 33u;
      const uint4 pv0 = (self == 0) ? own_out[kh] : dcp_poll_clear_u4(mine + 0ull * kDcpLlChanU4 + h_base + sub);
      const uint4 pv1 = (self == 1) ? own_out[kh] : dcp_poll_clear_u4(mine + 1ull * kDcpLlChanU4 + h_base + sub);
      const uint4 pv2 = (self == 2) ? own_out[kh] : dcp_poll_clear_u4(mine + 2ull * kDcpLlChanU4 + h_base + sub);
      const uint4 pv3 = (self == 3) ? own_out[kh] : dcp_poll_clear_u4(mine + 3ull * kDcpLlChanU4 + h_base + sub);

      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, c4 = 0.f, c5 = 0.f, c6 = 0.f, c7 = 0.f;
      auto acc_s = [&](uint4 v, float w) {
        if (w == 0.0f) return;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        c0 = fmaf(w, f0.x, c0); c1 = fmaf(w, f0.y, c1);
        c2 = fmaf(w, f1.x, c2); c3 = fmaf(w, f1.y, c3);
        c4 = fmaf(w, f2.x, c4); c5 = fmaf(w, f2.y, c5);
        c6 = fmaf(w, f3.x, c6); c7 = fmaf(w, f3.y, c7);
      };
      acc_s(pv0, s_peer_w[kh][0]);
      acc_s(pv1, s_peer_w[kh][1]);
      acc_s(pv2, s_peer_w[kh][2]);
      acc_s(pv3, s_peer_w[kh][3]);

      const float inv = s_peer_inv_z[kh];
      const __half2 r0 = __floats2half2_rn(c0 * inv, c1 * inv);
      const __half2 r1 = __floats2half2_rn(c2 * inv, c3 * inv);
      const __half2 r2 = __floats2half2_rn(c4 * inv, c5 * inv);
      const __half2 r3 = __floats2half2_rn(c6 * inv, c7 * inv);
      reinterpret_cast<uint4*>(out_local + (static_cast<size_t>(gtok) * 4u + (h0 + kh)) * 256u)[sub] =
          make_uint4(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1),
                     *reinterpret_cast<const uint32_t*>(&r2), *reinterpret_cast<const uint32_t*>(&r3));
    }
  }
  __syncthreads();
  if (tid == 0) p.parity_ptr[q_id] = parity ^ 1u;
}

void preload_p2p_kernels_on_current_device() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, nv2_all_gather_f16_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_all_reduce_2shot_f16_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_f16_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_f16_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, false, false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, false, false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, false, true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, false, true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, true,  false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 12, true,  false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  false, false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  false, false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  false, true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  false, true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  true,  false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_res_splith_kernel<3072, 6,  true,  false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true,  false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true,  false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_slice_splith3_kernel<768, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_slice_splith3_kernel<768, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_slice_kernel<768, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_slice_kernel<768, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_moe_route_sum_rmsnorm_slice_splith3_kernel<768>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_moe_route_sum_rmsnorm_slice_kernel<768>);
  (void)cudaFuncGetAttributes(&attr, nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, false>);
  (void)cudaFuncGetAttributes(&attr, nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_2shot_rmsnorm_slice_kernel<768>);
  (void)cudaFuncGetAttributes(&attr, nv2_argmax_vocab_shard_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_argmax_pairs_ll_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, false, false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, true,  false, true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, false, true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, true,  true,  true>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, false, true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_push_ar_rmsnorm_kernel<3072, true,  true,  false>);
  (void)cudaFuncGetAttributes(&attr, nv2_ll_down_ag_and_router_top10_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_pull_down_ag_and_router_top10_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_dcp4_ll_allgather_q_f16_kernel);
  (void)cudaFuncGetAttributes(&attr, nv2_dcp4_splitk_reduce_ll_combine_kernel<1>);
  (void)cudaFuncGetAttributes(&attr, nv2_dcp4_splitk_reduce_ll_combine_kernel<4>);
}

}  // namespace

void nv2_init_all() {
  if (g_nv2.initialized) return;
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  if (ndev < kNumGPU) throw std::runtime_error("Need 4 V100 GPUs for NV2 TP4!");

  for (int r = 0; r < kNumGPU; ++r) {
    CUDA_CHECK(cudaSetDevice(r));
    for (int p = 0; p < kNumGPU; ++p) {
      if (p == r) continue;
      int can = 0;
      CUDA_CHECK(cudaDeviceCanAccessPeer(&can, r, p));
      if (!can) throw std::runtime_error("NVLink P2P access unavailable between GPUs");
      cudaError_t err = cudaDeviceEnablePeerAccess(p, 0);
      if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(err);
      cudaGetLastError();
    }
    auto& st = g_nv2.r[r];
    CUDA_CHECK(cudaMalloc(&st.pull_data, kPullSlots * kPullSlotBytes));
    CUDA_CHECK(cudaMalloc(&st.pull_flags, kNumGPU * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.pull_flags, 0, kNumGPU * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&st.local_arrive, kPullSlots * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.local_arrive, 0, kPullSlots * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&st.pull_step, kPullCTAs * sizeof(uint32_t)));
    std::vector<uint32_t> ones(kPullCTAs, 1u);
    CUDA_CHECK(cudaMemcpy(st.pull_step, ones.data(), kPullCTAs * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // 4-slot 0x7F7F sentinel push arena
    CUDA_CHECK(cudaMalloc(&st.push_data, static_cast<size_t>(kPushEpochs) * kPushEpochBytes));
    CUDA_CHECK(cudaMemset(st.push_data, 0x7F, static_cast<size_t>(kPushEpochs) * kPushEpochBytes));
    CUDA_CHECK(cudaMalloc(&st.push_gen, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.push_gen, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&st.push_done_counter, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.push_done_counter, 0, sizeof(uint32_t)));

    // Split-H L2 reduction scratch (4-slot ring)
    CUDA_CHECK(cudaMalloc(&st.sh_sq,  static_cast<size_t>(kPushEpochs) * kSplitHMaxM * 2 * sizeof(float)));
    CUDA_CHECK(cudaMemset(st.sh_sq,  0, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.sh_cnt, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.sh_cnt, 0, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&st.sh_inv, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * 2 * sizeof(float)));
    CUDA_CHECK(cudaMemset(st.sh_inv, 0, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.sh_rdy, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.sh_rdy, 0, static_cast<size_t>(kPushEpochs) * kSplitHMaxM * sizeof(uint32_t)));

    // 1-hop LL Top-1x argmax buffer (4-slot ring, zero-initialized -> tag 0 is empty!)
    CUDA_CHECK(cudaMalloc(&st.top1x_buf, 4ull * kTop1xSlotStrideU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(st.top1x_buf, 0, 4ull * kTop1xSlotStrideU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&st.top1x_seq, static_cast<size_t>(kTop1xMaxRows) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.top1x_seq, 0, static_cast<size_t>(kTop1xMaxRows) * sizeof(uint32_t)));

    // 1-hop LL Sharded Down-Proj AG + Router Top-10 buffer (4-slot ring, 2 MiB/GPU)
    CUDA_CHECK(cudaMalloc(&st.sh_ll_buf, 4ull * kShLlSlotStrideU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(st.sh_ll_buf, 0, 4ull * kShLlSlotStrideU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&st.sh_ll_seq, static_cast<size_t>(kShLlMaxRows) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.sh_ll_seq, 0, static_cast<size_t>(kShLlMaxRows) * sizeof(uint32_t)));

    // DCP4 1-RTT LL arena (2 parity banks x 4 peers x 80 CTAs x 132 u4 = 1.35 MiB/GPU, 0xFF empty!)
    CUDA_CHECK(cudaMalloc(&st.dcp_ll_buf, 2ull * kDcpLlBankU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(st.dcp_ll_buf, 0xFF, 2ull * kDcpLlBankU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&st.dcp_ll_parity, static_cast<size_t>(kDcpLlMaxCtas) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(st.dcp_ll_parity, 0, static_cast<size_t>(kDcpLlMaxCtas) * sizeof(uint32_t)));

    // Preload ALL P2P kernels eagerly so CUDA 12 lazy loading never stalls peer polling
    preload_p2p_kernels_on_current_device();
  }
  g_nv2.initialized = true;
}

void nv2_destroy_all() {
  if (!g_nv2.initialized) return;
  for (int r = 0; r < kNumGPU; ++r) {
    cudaSetDevice(r);
    auto& st = g_nv2.r[r];
    cudaFree(st.pull_data);
    cudaFree(st.pull_flags);
    cudaFree(st.local_arrive);
    cudaFree(st.pull_step);
    cudaFree(st.push_data);
    cudaFree(st.push_gen);
    cudaFree(st.push_done_counter);
    cudaFree(st.sh_sq);
    cudaFree(st.sh_cnt);
    cudaFree(st.sh_inv);
    cudaFree(st.sh_rdy);
    cudaFree(st.top1x_buf);
    cudaFree(st.top1x_seq);
    cudaFree(st.sh_ll_buf);
    cudaFree(st.sh_ll_seq);
    cudaFree(st.dcp_ll_buf);
    cudaFree(st.dcp_ll_parity);
    st = RankState{};
  }
  g_nv2.initialized = false;
}

Nv2DirectPush nv2_get_direct_push(int rank) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  Nv2DirectPush dp;
  dp.tx1 = static_cast<uint8_t*>(g_nv2.r[p1].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  dp.tx2 = static_cast<uint8_t*>(g_nv2.r[p2].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  dp.tx3 = static_cast<uint8_t*>(g_nv2.r[p3].push_data) + static_cast<size_t>(rank) * kPushRankBytes;
  dp.push_gen = g_nv2.r[rank].push_gen;
  return dp;
}

void nv2_push_ar_f16(int rank, __half* out, const __half* inp, int numel, cudaStream_t stream,
                     bool recv_only) {
  const uint32_t total_u4 = static_cast<uint32_t>(numel >> 3);
  if (total_u4 == 0) return;
  const uint32_t grid = std::min<uint32_t>((total_u4 + 255u) / 256u, static_cast<uint32_t>(kPushMaxCTAs));
  auto ptrs = make_peer_push_ptrs(rank);
  if (recv_only) {
    nv2_push_ar_f16_kernel<true><<<grid, 256, 0, stream>>>(inp, out, ptrs, total_u4);
  } else {
    nv2_push_ar_f16_kernel<false><<<grid, 256, 0, stream>>>(inp, out, ptrs, total_u4);
  }
}

void nv2_all_reduce_2shot_f16(int rank, __half* out, const __half* inp, int numel, cudaStream_t stream) {
  const uint32_t total_u4 = static_cast<uint32_t>(numel >> 3);
  if (total_u4 == 0) return;
  nv2_all_reduce_2shot_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      inp, out, make_pull_ptrs(rank), g_nv2.r[rank].pull_step, rank, total_u4);
}

void nv2_all_gather_f16(int rank, __half* out_full, const __half* inp_shard, int shard_numel, cudaStream_t stream) {
  const uint32_t shard_u4 = static_cast<uint32_t>(shard_numel >> 3);
  if (shard_u4 == 0) return;
  nv2_all_gather_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      inp_shard, out_full, make_pull_ptrs(rank), g_nv2.r[rank].pull_step, rank, shard_u4);
}

void nv2_push_ar_wide_write_read_rmsnorm_f16(
    int rank, const __half* partial1, const __half* partial2, __half* streams,
    const float* write_logit, const float* retention_logit,
    const float* read_logit1, const __half* norm_w1, __half* out1,
    const float* read_logit2, const __half* norm_w2, __half* out2,
    int M, float eps1, float eps2, float max_forget, cudaStream_t stream,
    bool recv_only) {
  if (M <= 0) return;
  auto ptrs = make_peer_push_ptrs(rank);
  const bool has_p2 = (!recv_only) && (partial2 != nullptr);
  const bool do_r2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);

  if (M <= 6) {
    const int grid = M * 12;
    if (recv_only) {
      if (!do_r2) {
        nv2_push_ar_wide_res_splith_kernel<3072, 12, true, false, false><<<grid, 32, 0, stream>>>(
            partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
            nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
      } else {
        nv2_push_ar_wide_res_splith_kernel<3072, 12, true, false, true><<<grid, 32, 0, stream>>>(
            partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
            read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
      }
    } else if (!has_p2 && !do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 12, false, false, false><<<grid, 32, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
    } else if (!has_p2 && do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 12, false, false, true><<<grid, 32, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
    } else if (has_p2 && !do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 12, false, true, false><<<grid, 32, 0, stream>>>(
          partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
    } else {
      nv2_push_ar_wide_res_splith_kernel<3072, 12, false, true, true><<<grid, 32, 0, stream>>>(
          partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
    }
    return;
  }

  if (M <= 12) {
    const int grid = M * 6;
    if (recv_only) {
      if (!do_r2) {
        nv2_push_ar_wide_res_splith_kernel<3072, 6, true, false, false><<<grid, 64, 0, stream>>>(
            partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
            nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
      } else {
        nv2_push_ar_wide_res_splith_kernel<3072, 6, true, false, true><<<grid, 64, 0, stream>>>(
            partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
            read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
      }
    } else if (!has_p2 && !do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 6, false, false, false><<<grid, 64, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
    } else if (!has_p2 && do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 6, false, false, true><<<grid, 64, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
    } else if (has_p2 && !do_r2) {
      nv2_push_ar_wide_res_splith_kernel<3072, 6, false, true, false><<<grid, 64, 0, stream>>>(
          partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
    } else {
      nv2_push_ar_wide_res_splith_kernel<3072, 6, false, true, true><<<grid, 64, 0, stream>>>(
          partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
    }
    return;
  }

  const int grid = std::min(M, kPushMaxCTAs);
  if (recv_only) {
    if (!do_r2) {
      nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true, false, false><<<grid, 384, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
    } else {
      nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true, false, true><<<grid, 384, 0, stream>>>(
          partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
          read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
    }
  } else if (!has_p2 && !do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, false, false><<<grid, 384, 0, stream>>>(
        partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
        nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
  } else if (!has_p2 && do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, false, true><<<grid, 384, 0, stream>>>(
        partial1, nullptr, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
        read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
  } else if (has_p2 && !do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, true, false><<<grid, 384, 0, stream>>>(
        partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
        nullptr, nullptr, nullptr, ptrs, M, eps1, eps2, max_forget);
  } else {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, true, true><<<grid, 384, 0, stream>>>(
        partial1, partial2, streams, write_logit, retention_logit, read_logit1, norm_w1, out1,
        read_logit2, norm_w2, out2, ptrs, M, eps1, eps2, max_forget);
  }
}

void nv2_push_ar_rmsnorm_slice_f16(
    int rank, const __half* partial, const __half* norm_w, __half* out_slice,
    int M, int slice_start, int slice_len, float eps, cudaStream_t stream,
    bool recv_only) {
  if (M <= 0) return;
  auto ptrs = make_peer_push_ptrs(rank);
  if (M <= 16) {
    if (recv_only) {
      nv2_push_ar_rmsnorm_slice_splith3_kernel<768, true><<<M * 3, 32, 0, stream>>>(
          partial, norm_w, out_slice, ptrs, M, slice_start >> 3, slice_len >> 3, eps);
    } else {
      nv2_push_ar_rmsnorm_slice_splith3_kernel<768, false><<<M * 3, 32, 0, stream>>>(
          partial, norm_w, out_slice, ptrs, M, slice_start >> 3, slice_len >> 3, eps);
    }
    return;
  }
  const int grid = std::min(M, kPushMaxCTAs);
  if (recv_only) {
    nv2_push_ar_rmsnorm_slice_kernel<768, true><<<grid, 96, 0, stream>>>(
        partial, norm_w, out_slice, ptrs, M, slice_start >> 3, slice_len >> 3, eps);
  } else {
    nv2_push_ar_rmsnorm_slice_kernel<768, false><<<grid, 96, 0, stream>>>(
        partial, norm_w, out_slice, ptrs, M, slice_start >> 3, slice_len >> 3, eps);
  }
}

void nv2_push_ar_moe_route_sum_rmsnorm_slice_f16(
    int rank,
    const float* down_f32,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __half* norm_w,
    __half* out_slice,
    int M, int E, int top_k,
    int slice_start, int slice_len, float eps,
    cudaStream_t stream) {
  if (M <= 0) return;
  auto ptrs = make_peer_push_ptrs(rank);
  if (M <= 16) {
    nv2_push_ar_moe_route_sum_rmsnorm_slice_splith3_kernel<768><<<M * 3, 32, 0, stream>>>(
        down_f32, topk_ids, topk_weights, norm_w, out_slice, ptrs,
        M, E, top_k, slice_start >> 3, slice_len >> 3, eps);
    return;
  }
  const int grid = std::min(M, kPushMaxCTAs);
  nv2_push_ar_moe_route_sum_rmsnorm_slice_kernel<768><<<grid, 96, 0, stream>>>(
      down_f32, topk_ids, topk_weights, norm_w, out_slice, ptrs,
      M, E, top_k, slice_start >> 3, slice_len >> 3, eps);
}

void nv2_2shot_wide_write_read_rmsnorm_f16(
    int rank, const __half* partial1, const __half* partial2, __half* streams_shard,
    const float* write_logit, const float* retention_logit,
    const float* read_logit1, const __half* norm_w1, __half* out1_full,
    const float* read_logit2, const __half* norm_w2, __half* out2_shard,
    int M, float eps1, float eps2, float max_forget, cudaStream_t stream) {
  if (M <= 0) return;
  const int M_shard = (M + 3) / 4;
  auto ptrs = make_pull_ptrs(rank);
  const bool has_p2 = (partial2 != nullptr);
  const bool do_r2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2_shard != nullptr);
  if (!has_p2 && !do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, false><<<kPullCTAs, 384, 0, stream>>>(
        partial1, partial2, streams_shard, write_logit, retention_logit, read_logit1, norm_w1, out1_full,
        read_logit2, norm_w2, out2_shard, ptrs, g_nv2.r[rank].pull_step, rank, M, M_shard, eps1, eps2, max_forget);
  } else if (!has_p2 && do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, true><<<kPullCTAs, 384, 0, stream>>>(
        partial1, partial2, streams_shard, write_logit, retention_logit, read_logit1, norm_w1, out1_full,
        read_logit2, norm_w2, out2_shard, ptrs, g_nv2.r[rank].pull_step, rank, M, M_shard, eps1, eps2, max_forget);
  } else if (has_p2 && !do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true, false><<<kPullCTAs, 384, 0, stream>>>(
        partial1, partial2, streams_shard, write_logit, retention_logit, read_logit1, norm_w1, out1_full,
        read_logit2, norm_w2, out2_shard, ptrs, g_nv2.r[rank].pull_step, rank, M, M_shard, eps1, eps2, max_forget);
  } else {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true, true><<<kPullCTAs, 384, 0, stream>>>(
        partial1, partial2, streams_shard, write_logit, retention_logit, read_logit1, norm_w1, out1_full,
        read_logit2, norm_w2, out2_shard, ptrs, g_nv2.r[rank].pull_step, rank, M, M_shard, eps1, eps2, max_forget);
  }
}

void nv2_2shot_rmsnorm_slice_f16(
    int rank, const __half* partial, const __half* norm_w, __half* out_slice,
    int M, int slice_start, int slice_len, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  const int M_shard = (M + 3) / 4;
  nv2_2shot_rmsnorm_slice_kernel<768><<<kPullCTAs, 96, 0, stream>>>(
      partial, norm_w, out_slice, make_pull_ptrs(rank), g_nv2.r[rank].pull_step,
      rank, M, M_shard, slice_start >> 3, slice_len >> 3, eps);
}

void nv2_argmax_vocab_shard_f16(
    int rank, const __half* local_logits, int32_t* out_token_ids,
    int M, int local_V, cudaStream_t stream) {
  if (M <= 0) return;
  nv2_argmax_vocab_shard_kernel<<<M, 256, 0, stream>>>(
      local_logits, out_token_ids, make_top1x_ptrs(rank), rank, M, local_V);
}

void nv2_argmax_pairs_f32_i32(
    int rank, const float* local_vals, const int32_t* local_ids,
    int32_t* out_token_ids, int M, cudaStream_t stream) {
  if (M <= 0) return;
  const int blocks = (M + 127) / 128;
  nv2_argmax_pairs_ll_kernel<<<blocks, 128, 0, stream>>>(
      local_vals, local_ids, out_token_ids, make_top1x_ptrs(rank), rank, M);
}

void nv2_push_ar_rmsnorm_f16(
    int rank, const __half* partial, const __half* res_in, __half* sum_out,
    const __half* norm_w, __half* norm_out, int M, float eps,
    cudaStream_t stream, bool recv_only) {
  if (M <= 0) return;
  auto ptrs = make_peer_push_ptrs(rank);
  const int grid = std::min(M, kPushMaxCTAs);
  const bool has_res = (res_in != nullptr);
  const bool wr_sum = (sum_out != nullptr);
  if (!has_res && wr_sum) {
    if (recv_only) nv2_push_ar_rmsnorm_kernel<3072, true,  false, true><<<grid, 384, 0, stream>>>(partial, nullptr, sum_out, norm_w, norm_out, ptrs, M, eps);
    else           nv2_push_ar_rmsnorm_kernel<3072, false, false, true><<<grid, 384, 0, stream>>>(partial, nullptr, sum_out, norm_w, norm_out, ptrs, M, eps);
  } else if (has_res && wr_sum) {
    if (recv_only) nv2_push_ar_rmsnorm_kernel<3072, true,  true,  true><<<grid, 384, 0, stream>>>(partial, res_in, sum_out, norm_w, norm_out, ptrs, M, eps);
    else           nv2_push_ar_rmsnorm_kernel<3072, false, true,  true><<<grid, 384, 0, stream>>>(partial, res_in, sum_out, norm_w, norm_out, ptrs, M, eps);
  } else {
    if (recv_only) nv2_push_ar_rmsnorm_kernel<3072, true,  true,  false><<<grid, 384, 0, stream>>>(partial, res_in, nullptr, norm_w, norm_out, ptrs, M, eps);
    else           nv2_push_ar_rmsnorm_kernel<3072, false, true,  false><<<grid, 384, 0, stream>>>(partial, res_in, nullptr, norm_w, norm_out, ptrs, M, eps);
  }
}

void nv2_sharded_down_ag_and_router_top10_f16(
    int rank,
    const __half* down_shard,
    const __half* r_logits_shard,
    const float* router_biases,
    __half* routed_in_full,
    float* topk_weights,
    int32_t* topk_ids,
    int M, float routed_scale, cudaStream_t stream) {
  if (M <= 0) return;
  if (M <= kShLlMaxRows) {
    nv2_ll_down_ag_and_router_top10_kernel<<<M, 192, 0, stream>>>(
        down_shard, r_logits_shard, router_biases, routed_in_full,
        topk_weights, topk_ids, make_sh_ll_ptrs(rank), rank, M, routed_scale);
  } else {
    nv2_pull_down_ag_and_router_top10_kernel<<<kPullCTAs, 256, 0, stream>>>(
        down_shard, r_logits_shard, router_biases, routed_in_full,
        topk_weights, topk_ids, make_pull_ptrs(rank), g_nv2.r[rank].pull_step,
        rank, M, routed_scale);
  }
}

void nv2_dcp4_ll_allgather_q_f16(
    int rank, const __half* qkv, __half* q_full, int M, int qkv_stride, cudaStream_t stream) {
  if (M <= 0) return;
  if (M > kDcpLlMaxCtas && static_cast<size_t>(M) * 4ull * 2048ull <= kPullSlotBytes) {
    nv2_dcp4_bulk_allgather_q_f16_kernel<<<kPullCTAs, 128u, 0, stream>>>(
        qkv, q_full, make_pull_ptrs(rank), g_nv2.r[rank].pull_step, rank, M, qkv_stride);
    return;
  }
  auto ptrs = make_dcp_ll_ptrs(rank);
  for (int m_off = 0; m_off < M; m_off += kDcpLlMaxCtas) {
    const int mc = std::min(kDcpLlMaxCtas, M - m_off);
    nv2_dcp4_ll_allgather_q_f16_kernel<<<static_cast<unsigned>(mc), 128u, 0, stream>>>(
        qkv, q_full, ptrs, rank, m_off, mc, M, qkv_stride);
  }
}

void nv2_dcp4_splitk_reduce_ll_combine_f16(
    int rank, const __half* split_o, const float* split_lse, __half* out_local,
    int M, int num_splits, cudaStream_t stream) {
  if (M <= 0) return;
  if (num_splits == 1 && M > kDcpLlMaxCtas && static_cast<size_t>(M) * 4ull * 129ull * 16ull <= kPullSlotBytes) {
    nv2_dcp4_bulk_combine_sp1_f16_kernel<<<kPullCTAs, 128u, 0, stream>>>(
        split_o, split_lse, out_local, make_pull_ptrs(rank), g_nv2.r[rank].pull_step, rank, M);
    return;
  }
  auto ptrs = make_dcp_ll_ptrs(rank);
  if (M <= 20) {
    nv2_dcp4_splitk_reduce_ll_combine_kernel<1><<<dim3(static_cast<unsigned>(M), 4u, 1u), 128u, 0, stream>>>(
        split_o, split_lse, out_local, ptrs, rank, 0, M, num_splits);
    return;
  }
  for (int m_off = 0; m_off < M; m_off += kDcpLlMaxCtas) {
    const int mc = std::min(kDcpLlMaxCtas, M - m_off);
    nv2_dcp4_splitk_reduce_ll_combine_kernel<4><<<dim3(static_cast<unsigned>(mc), 1u, 1u), 128u, 0, stream>>>(
        split_o, split_lse, out_local, ptrs, rank, m_off, mc, num_splits);
  }
}

}  // namespace nc
