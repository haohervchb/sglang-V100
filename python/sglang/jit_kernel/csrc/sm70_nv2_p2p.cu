// Native Volta (SM70) 4-GPU Full-Mesh NV2 (300 GB/s) Direct P2P Collectives
// and Fused Branch-Sharded HyperConnection Kernels.
//
// Designed for 4x Tesla V100-SXM2 (NV2 all-to-all mesh: 3 direct peers x 50 GB/s
// unidirectional = 150 GB/s uni / 300 GB/s bi per GPU).
//
// Lockstep, race-free, 100% CUDA-graph safe (device-side per-CTA counters):
//   1) Pull/Ring-Slot Region (3 slots x 24 MB = 72 MB/GPU, constant 80 CTAs):
//      - nv2_reduce_scatter_f16   : [T, H] -> [T/4, H], 1 grid-barrier 3-peer pull
//      - nv2_all_gather_f16       : [T/4, H] -> [T, H], 1 grid-barrier 3-peer pull
//      - nv2_all_reduce_2shot_f16 : [T, H] -> [T, H], full-mesh RS+AG up to 24 MB
//   2) Lamport 1-Shot Push Region (3 epochs x 4 peers x 2 MB = 24 MB/GPU, constant 32 CTAs):
//      - nv2_push_ar_f16                 : ultra-low-latency 1-shot push AR
//      - nv2_push_ar_hc_down_gate_f16    : fused AR([M, 328]) + silu(/4) + 2*sig(/4)
//      - nv2_push_ar_branch_combine_norm : fused AR([M, 2560]) + res + gate*y + GemmaRMSNorm

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace sglang::sm70_nv2_p2p {

constexpr int kNumGPU = 4;
constexpr int kPullSlots = 3;
constexpr int kZcSlots = 2;
constexpr int kTotalPullDataSlots = kPullSlots + kZcSlots;
constexpr size_t kPullSlotBytes = 80ull * 1024 * 1024;  // 80 MB (> 12288*3072*2B = 75.50 MB)
constexpr int kPullCTAs = 80;                            // Constant 1 CTA per SM on V100

constexpr int kPushEpochs = 3;
constexpr size_t kPushRankBytes = 3ull * 1024 * 1024;    // 3 MB per rank per epoch (supports M<=512 Branch-HC)
constexpr int kPushCTAs = 64;                            // Constant across ALL Lamport push ops (80% of V100 80 SMs)

#define SM70_NV2_MMA_8N8K4(C, A0, A1, B0, B1)                                \
  asm volatile(                                                              \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                     \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                      \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                        \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),          \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                                   \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

struct NV2Context {
  int rank = -1;
  int world_size = 4;

  // Owned local buffers
  void* local_pull_data = nullptr;      // [kPullSlots * kPullSlotBytes]
  uint32_t* local_pull_flags = nullptr; // [kNumGPU] monotonic step per peer
  uint32_t* d_local_arrive = nullptr;   // [kPullSlots] local grid arrive counter
  uint32_t* d_pull_step = nullptr;      // [kPullCTAs] per-CTA monotonic step (init 1)
  uint64_t zc_toggle = 0;

  void* local_push_data = nullptr;      // [kPushEpochs * kNumGPU * kPushRankBytes]
  uint32_t* d_push_epoch = nullptr;     // [kPushCTAs] per-CTA epoch in {0,1,2} (init 0)

  // Local-only scratch for single-launch fused Branch-HC down_gate + up_mul (M<=8)
  float* d_hc_kpart = nullptr;          // [33 * 8 * 8] FP32 k_half=1 partials
  uint32_t* d_hc_kflag = nullptr;       // [33] monotonic generation flags
  __half* d_hc_down_silu = nullptr;     // [8 * 256] L2-hot Stage-1 down_silu
  uint32_t* d_hc_s1_done = nullptr;     // [1] monotonic Stage-1 barrier counter
  uint32_t* d_hc_gen = nullptr;         // [kPushCTAs] per-CTA monotonic gen (init 1)

  // Mapped peer pointers (index = peer rank 0..3)
  void* peer_pull_data[kNumGPU] = {};
  uint32_t* peer_pull_flags[kNumGPU] = {};
  void* peer_push_data[kNumGPU] = {};

  // Static read-only Branch-HC weight arena (zero-barrier direct NV2 pulls)
  void* local_weight_arena = nullptr;
  void* peer_weight_arena[kNumGPU] = {};
  int weight_arena_blocks = 0;
  int weight_arena_h = 2560;
  int weight_arena_d = 320;

  bool initialized = false;
};

static NV2Context g_ctx;

// ============================================================================
// Low-level SM70 PTX P2P helpers
// ============================================================================
__device__ __forceinline__ uint4 ld_cg_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_vol_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_vol_u4(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_vol_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%1], %0;" : : "r"(v), "l"(ptr));
}

__device__ __forceinline__ uint32_t clear_pos_zero_h2(uint32_t h2) {
  uint32_t lo = h2 & 0xFFFFu;
  uint32_t hi = h2 >> 16;
  if (lo == 0u) lo = 0x8000u;
  if (hi == 0u) hi = 0x8000u;
  return lo | (hi << 16);
}

__device__ __forceinline__ uint4 clear_pos_zero_u4(uint4 v) {
  v.x = clear_pos_zero_h2(v.x);
  v.y = clear_pos_zero_h2(v.y);
  v.z = clear_pos_zero_h2(v.z);
  v.w = clear_pos_zero_h2(v.w);
  return v;
}

__device__ __forceinline__ bool has_pos_zero_u4(uint4 v) {
  return ((v.x & 0xFFFFu) == 0u) || ((v.x >> 16) == 0u) ||
         ((v.y & 0xFFFFu) == 0u) || ((v.y >> 16) == 0u) ||
         ((v.z & 0xFFFFu) == 0u) || ((v.z >> 16) == 0u) ||
         ((v.w & 0xFFFFu) == 0u) || ((v.w >> 16) == 0u);
}

__device__ __forceinline__ void push3_only(
    uint4* const (&push_p)[kNumGPU], int rank, uint32_t offset, uint4 my_v) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  st_vol_u4(push_p[p1] + offset, my_v);
  st_vol_u4(push_p[p2] + offset, my_v);
  st_vol_u4(push_p[p3] + offset, my_v);
}

__device__ __forceinline__ void poll3_clear3_canonical(
    uint4* const (&poll_p)[kNumGPU], int rank, uint32_t offset, uint4 my_v,
    uint4& v0, uint4& v1, uint4& v2, uint4& v3) {
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  uint4 r1, r2, r3;
  while (true) {
    r1 = ld_vol_u4(poll_p[p1] + offset);
    r2 = ld_vol_u4(poll_p[p2] + offset);
    r3 = ld_vol_u4(poll_p[p3] + offset);
    if (!has_pos_zero_u4(r1) && !has_pos_zero_u4(r2) && !has_pos_zero_u4(r3)) {
      break;
    }
  }
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  st_vol_u4(poll_p[p1] + offset, z4);
  st_vol_u4(poll_p[p2] + offset, z4);
  st_vol_u4(poll_p[p3] + offset, z4);
  if (rank == 0)      { v0 = my_v; v1 = r1;   v2 = r2;   v3 = r3;   }
  else if (rank == 1) { v0 = r3;   v1 = my_v; v2 = r1;   v3 = r2;   }
  else if (rank == 2) { v0 = r2;   v1 = r3;   v2 = my_v; v3 = r1;   }
  else                { v0 = r1;   v1 = r2;   v2 = r3;   v3 = my_v; }
}

__device__ __forceinline__ uint4 add_4_f16_u4(uint4 a, uint4 b, uint4 c, uint4 d) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  const __half2* hc = reinterpret_cast<const __half2*>(&c);
  const __half2* hd = reinterpret_cast<const __half2*>(&d);
  uint4 out;
  __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    float2 fc = __half22float2(hc[i]);
    float2 fd = __half22float2(hd[i]);
    ho[i] = __floats2half2_rn(fa.x + fb.x + fc.x + fd.x,
                              fa.y + fb.y + fc.y + fd.y);
  }
  return out;
}

__device__ __forceinline__ uint4 add_4_f16_u4_fp32_mean(uint4 a, uint4 b, uint4 c, uint4 d) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  const __half2* hc = reinterpret_cast<const __half2*>(&c);
  const __half2* hd = reinterpret_cast<const __half2*>(&d);
  uint4 out;
  __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    float2 fc = __half22float2(hc[i]);
    float2 fd = __half22float2(hd[i]);
    ho[i] = __floats2half2_rn((fa.x + fb.x + fc.x + fd.x) * 0.25f,
                              (fa.y + fb.y + fc.y + fd.y) * 0.25f);
  }
  return out;
}

struct PullPtrs {
  uint8_t* data[kNumGPU];
  uint32_t* flags[kNumGPU];
  uint32_t* local_arrive;
};

// Full grid-wide cross-GPU barrier across all kPullCTAs on all 4 GPUs!
// Ensures ALL kPullCTAs on ALL 4 GPUs have completed prior stores before ANY
// CTA reads peer data. 100% deadlock-free because kPullCTAs <= 80 fits
// concurrently (1 CTA/SM on 80-SM V100!).
__device__ __forceinline__ void grid_p2p_barrier(
    const PullPtrs& ptrs, int rank, uint32_t step) {
  const uint32_t slot = step % kPullSlots;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t old = atomicAdd(ptrs.local_arrive + slot, 1u);
    if (old == (uint32_t)(kPullCTAs - 1)) {
      ptrs.local_arrive[slot] = 0u;
      __threadfence_system();
#pragma unroll
      for (int p = 0; p < kNumGPU; ++p) {
        st_vol_u32(ptrs.flags[p] + rank, step);
      }
    }
  }
  if (threadIdx.x < kNumGPU) {
    while (ld_vol_u32(ptrs.flags[rank] + threadIdx.x) < step) {
    }
  }
  __syncthreads();
}

// ============================================================================
// 1. NV2 Full-Mesh 1-Barrier ReduceScatter (FP16, up to 24 MB input)
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_reduce_scatter_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t total_u4) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t shard_u4 = total_u4 >> 2;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;

  // Stage 1: Direct 3-peer NV2 Push from inp -> peer[p]'s rank-indexed shard!
  // Zero local 21MB copy: only 15.7MB leaves over NV2 across all 6 bricks!
  const uint4* src = reinterpret_cast<const uint4*>(inp);
  const uint4* src1 = src + (size_t)p1 * shard_u4;
  const uint4* src2 = src + (size_t)p2 * shard_u4;
  const uint4* src3 = src + (size_t)p3 * shard_u4;
  uint4* dst1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot_off) + (size_t)rank * shard_u4;
  uint4* dst2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot_off) + (size_t)rank * shard_u4;
  uint4* dst3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot_off) + (size_t)rank * shard_u4;

  for (uint32_t i = tid; i < shard_u4; i += stride) {
    const uint4 v1 = src1[i];
    const uint4 v2 = src2[i];
    const uint4 v3 = src3[i];
    dst1[i] = v1;
    dst2[i] = v2;
    dst3[i] = v3;
  }

  grid_p2p_barrier(ptrs, rank, step);

  // Stage 2: 100% local HBM reduction (800 GB/s!) of my own inp shard + 3 pushed shards!
  const uint4* s0 = src + (size_t)rank * shard_u4;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
  uint4* dst = reinterpret_cast<uint4*>(out);

  for (uint32_t i = tid; i < shard_u4; i += stride) {
    dst[i] = add_4_f16_u4(s0[i], s1[i], s2[i], s3[i]);
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

// ============================================================================
// 2. NV2 Full-Mesh 1-Barrier AllGather (FP16, up to 6 MB shard -> 24 MB out)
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
  const size_t slot_off = (size_t)slot * kPullSlotBytes;

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* my_slot = reinterpret_cast<uint4*>(ptrs.data[rank] + slot_off);
  uint4* dst = reinterpret_cast<uint4*>(out);
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;

  uint4* dst_self = dst + (size_t)rank * shard_u4;
  for (uint32_t i = tid; i < shard_u4; i += stride) {
    const uint4 v = src[i];
    my_slot[i] = v;
    dst_self[i] = v;
  }

  grid_p2p_barrier(ptrs, rank, step);

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[p1] + slot_off);
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[p2] + slot_off);
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[p3] + slot_off);
  uint4* d1 = dst + (size_t)p1 * shard_u4;
  uint4* d2 = dst + (size_t)p2 * shard_u4;
  uint4* d3 = dst + (size_t)p3 * shard_u4;

  for (uint32_t i = tid; i < shard_u4; i += stride) {
    const uint4 v1 = s1[i];
    const uint4 v2 = s2[i];
    const uint4 v3 = s3[i];
    d1[i] = v1;
    d2[i] = v2;
    d3[i] = v3;
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

// ============================================================================
// 3. NV2 Full-Mesh 2-Shot AllReduce (FP16, up to 24 MB, replaces NCCL RING_LL!)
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
  const size_t slot1_off = (size_t)slot1 * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = (size_t)slot2 * kPullSlotBytes;

  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;
  const uint32_t base_chunk = (total_u4 + kNumGPU - 1u) / kNumGPU;
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;

  const uint32_t p1_s = min((uint32_t)p1 * base_chunk, total_u4);
  const uint32_t p1_n = min(p1_s + base_chunk, total_u4) - p1_s;
  const uint32_t p2_s = min((uint32_t)p2 * base_chunk, total_u4);
  const uint32_t p2_n = min(p2_s + base_chunk, total_u4) - p2_s;
  const uint32_t p3_s = min((uint32_t)p3 * base_chunk, total_u4);
  const uint32_t p3_n = min(p3_s + base_chunk, total_u4) - p3_s;
  const uint32_t max_n = max(p1_n, max(p2_n, p3_n));

  // Shot 1: Direct 3-peer NV2 Push Reduce-Scatter (eliminates full-tensor local slot1 copy!)
  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot1_off) + (size_t)rank * base_chunk;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot1_off) + (size_t)rank * base_chunk;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot1_off) + (size_t)rank * base_chunk;
  for (uint32_t i = tid; i < max_n; i += stride) {
    if (i < p1_n) d1[i] = src[p1_s + i];
    if (i < p2_n) d2[i] = src[p2_s + i];
    if (i < p3_n) d3[i] = src[p3_s + i];
  }
  grid_p2p_barrier(ptrs, rank, step1);

  // Shot 2: 100% local HBM reduction + direct 3-peer NV2 Push All-Gather
  const uint32_t my_start = min((uint32_t)rank * base_chunk, total_u4);
  const uint32_t my_len = min(my_start + base_chunk, total_u4) - my_start;
  const uint4* s0 = src + my_start;
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p1 * base_chunk;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p2 * base_chunk;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p3 * base_chunk;
  uint4* dst = reinterpret_cast<uint4*>(out);
  uint4* q1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot2_off) + (size_t)rank * base_chunk;
  uint4* q2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot2_off) + (size_t)rank * base_chunk;
  uint4* q3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot2_off) + (size_t)rank * base_chunk;
  for (uint32_t i = tid; i < my_len; i += stride) {
    const uint4 res = add_4_f16_u4(s0[i], s1[i], s2[i], s3[i]);
    dst[my_start + i] = res;
    q1[i] = res;
    q2[i] = res;
    q3[i] = res;
  }
  grid_p2p_barrier(ptrs, rank, step2);

  // Local HBM copy of peer reduced shards into out
  const uint4* r1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot2_off) + (size_t)p1 * base_chunk;
  const uint4* r2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot2_off) + (size_t)p2 * base_chunk;
  const uint4* r3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot2_off) + (size_t)p3 * base_chunk;
  for (uint32_t i = tid; i < max_n; i += stride) {
    if (i < p1_n) dst[p1_s + i] = r1[i];
    if (i < p2_n) dst[p2_s + i] = r2[i];
    if (i < p3_n) dst[p3_s + i] = r3[i];
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step2 + 1u;
  }
}

// ============================================================================
// 4. Lamport 1-Shot Push AllReduce (FP16, constant kPushCTAs=32, 3 epochs)
// ============================================================================
struct PushPtrs {
  uint8_t* data[kNumGPU];
};

// Zero-spill 3-peer pointer struct (pre-indexed on host -> ZERO runtime array index -> STACK:0!)
struct PeerPushPtrs {
  uint8_t* push1;
  uint8_t* push2;
  uint8_t* push3;
  uint8_t* poll1;
  uint8_t* poll2;
  uint8_t* poll3;
};

__device__ __forceinline__ __half2 u32_to_h2(uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t add4_h2_fp32(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  float2 fa = __half22float2(u32_to_h2(a));
  float2 fb = __half22float2(u32_to_h2(b));
  float2 fc = __half22float2(u32_to_h2(c));
  float2 fd = __half22float2(u32_to_h2(d));
  return h2_to_u32(__floats2half2_rn(fa.x + fb.x + fc.x + fd.x,
                                     fa.y + fb.y + fc.y + fd.y));
}

__device__ __forceinline__ uint4 add4_u4_nospill(uint4 a, uint4 b, uint4 c, uint4 d) {
  return make_uint4(
      add4_h2_fp32(a.x, b.x, c.x, d.x),
      add4_h2_fp32(a.y, b.y, c.y, d.y),
      add4_h2_fp32(a.z, b.z, c.z, d.z),
      add4_h2_fp32(a.w, b.w, c.w, d.w));
}

__device__ __forceinline__ uint32_t silu_div4_h2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  float2 fa = __half22float2(u32_to_h2(a));
  float2 fb = __half22float2(u32_to_h2(b));
  float2 fc = __half22float2(u32_to_h2(c));
  float2 fd = __half22float2(u32_to_h2(d));
  float x0 = (fa.x + fb.x + fc.x + fd.x) * 0.25f;
  float x1 = (fa.y + fb.y + fc.y + fd.y) * 0.25f;
  return h2_to_u32(__floats2half2_rn(x0 / (1.0f + __expf(-x0)),
                                     x1 / (1.0f + __expf(-x1))));
}

__device__ __forceinline__ uint4 silu_div4_u4_nospill(uint4 a, uint4 b, uint4 c, uint4 d) {
  return make_uint4(
      silu_div4_h2(a.x, b.x, c.x, d.x),
      silu_div4_h2(a.y, b.y, c.y, d.y),
      silu_div4_h2(a.z, b.z, c.z, d.z),
      silu_div4_h2(a.w, b.w, c.w, d.w));
}

__device__ __forceinline__ float gate_extract_nospill(uint4 a, uint4 b, uint4 c, uint4 d, int rank) {
  uint32_t ua = (rank < 2) ? a.x : a.y;
  uint32_t ub = (rank < 2) ? b.x : b.y;
  uint32_t uc = (rank < 2) ? c.x : c.y;
  uint32_t ud = (rank < 2) ? d.x : d.y;
  float2 fa = __half22float2(u32_to_h2(ua));
  float2 fb = __half22float2(u32_to_h2(ub));
  float2 fc = __half22float2(u32_to_h2(uc));
  float2 fd = __half22float2(u32_to_h2(ud));
  float gsum = ((rank & 1) == 0) ? (fa.x + fb.x + fc.x + fd.x)
                                 : (fa.y + fb.y + fc.y + fd.y);
  return 2.0f / (1.0f + __expf(-(gsum * 0.25f)));
}


__global__ void __launch_bounds__(256, 2)
nv2_push_ar_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    uint32_t total_u4) {
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kPushCTAs * 256u;

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);
  uint4* dst = reinterpret_cast<uint4*>(out);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  if (total_u4 <= stride) {
    if (tid < total_u4) {
      const uint4 my_raw = src[tid];
      const uint4 v = clear_pos_zero_u4(my_raw);
      st_vol_u4(push1 + tid, v);
      st_vol_u4(push2 + tid, v);
      st_vol_u4(push3 + tid, v);
      uint4 v1, v2, v3;
      while (true) {
        v1 = ld_vol_u4(poll1 + tid);
        v2 = ld_vol_u4(poll2 + tid);
        v3 = ld_vol_u4(poll3 + tid);
        if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
      }
      st_vol_u4(poll1 + tid, z4);
      st_vol_u4(poll2 + tid, z4);
      st_vol_u4(poll3 + tid, z4);
      dst[tid] = add4_u4_nospill(my_raw, v1, v2, v3);
    }
  } else {
    for (uint32_t i = tid; i < total_u4; i += stride) {
      const uint4 v = clear_pos_zero_u4(src[i]);
      st_vol_u4(push1 + i, v);
      st_vol_u4(push2 + i, v);
      st_vol_u4(push3 + i, v);
    }
    for (uint32_t i = tid; i < total_u4; i += stride) {
      const uint4 my_raw = src[i];
      uint4 v1, v2, v3;
      while (true) {
        v1 = ld_vol_u4(poll1 + i);
        v2 = ld_vol_u4(poll2 + i);
        v3 = ld_vol_u4(poll3 + i);
        if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
      }
      st_vol_u4(poll1 + i, z4);
      st_vol_u4(poll2 + i, z4);
      st_vol_u4(poll3 + i, z4);
      dst[i] = add4_u4_nospill(my_raw, v1, v2, v3);
    }
  }

  if (threadIdx.x == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 5. FUSED Lamport 1-Shot Push AR on Branch-HC Down+Gate [M, D+8] ->
//    out_down_silu [M, D] FP16 + out_gate_r [M] FP32
// ============================================================================
template <int D>
__global__ void __launch_bounds__(256, 2)
nv2_push_ar_hc_down_gate_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ out_down_silu,
    float* __restrict__ out_gate_r,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M,
    uint32_t kStrideU4) {
  constexpr int kDU4 = D >> 3;
  const uint32_t total_u4 = (uint32_t)M * kStrideU4;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kPushCTAs * 256u;

  if (tid < total_u4) {
    const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
    uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
    uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);
    const uint4* src = reinterpret_cast<const uint4*>(inp);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 first_v = z4;
    for (uint32_t i = tid; i < total_u4; i += stride) {
      const uint4 raw = src[i];
      if (i == tid) first_v = raw;
      const uint4 v = clear_pos_zero_u4(raw);
      st_vol_u4(push1 + i, v);
      st_vol_u4(push2 + i, v);
      st_vol_u4(push3 + i, v);
    }

    for (uint32_t i = tid; i < total_u4; i += stride) {
      const uint4 v0 = (i == tid) ? first_v : src[i];
      uint4 v1, v2, v3;
      while (true) {
        v1 = ld_vol_u4(poll1 + i);
        v2 = ld_vol_u4(poll2 + i);
        v3 = ld_vol_u4(poll3 + i);
        if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
      }
      st_vol_u4(poll1 + i, z4);
      st_vol_u4(poll2 + i, z4);
      st_vol_u4(poll3 + i, z4);

      const int m = (int)(i / kStrideU4);
      const int c_u4 = (int)(i - (uint32_t)m * kStrideU4);
      if (c_u4 < kDU4) {
        reinterpret_cast<uint4*>(out_down_silu + (size_t)m * D)[c_u4] =
            silu_div4_u4_nospill(v0, v1, v2, v3);
      } else if (out_gate_r != nullptr) {
        out_gate_r[m] = gate_extract_nospill(v0, v1, v2, v3, rank);
      }
    }
  }

  if (threadIdx.x == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 6. FUSED Lamport 1-Shot Push AR + Branch-r HC Combine + Gemma RMSNorm
//    Constant kPushCTAs=32, loops m = blockIdx.x; m < M; m += 32.
//    (H/8) threads/CTA = exact 1 uint4 (8 halfs) per thread across H!
// ============================================================================
__device__ __forceinline__ uint32_t combine_h2_sq(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t r, float g, float& sq_sum) {
  float2 fa = __half22float2(u32_to_h2(a));
  float2 fb = __half22float2(u32_to_h2(b));
  float2 fc = __half22float2(u32_to_h2(c));
  float2 fd = __half22float2(u32_to_h2(d));
  float2 fr = __half22float2(u32_to_h2(r));
  float b0 = __half2float(__float2half_rn(fa.x + fb.x + fc.x + fd.x));
  float b1 = __half2float(__float2half_rn(fa.y + fb.y + fc.y + fd.y));
  float c0 = __half2float(__float2half_rn(fr.x + g * b0));
  float c1 = __half2float(__float2half_rn(fr.y + g * b1));
  sq_sum += c0 * c0 + c1 * c1;
  return h2_to_u32(__floats2half2_rn(c0, c1));
}

__device__ __forceinline__ uint32_t norm_h2_gemma(uint32_t c, uint32_t gam, float inv_rms) {
  float2 fc = __half22float2(u32_to_h2(c));
  float2 fg = __half22float2(u32_to_h2(gam));
  return h2_to_u32(__floats2half2_rn(fc.x * inv_rms * (1.0f + fg.x),
                                     fc.y * inv_rms * (1.0f + fg.y)));
}

template <int H>
__global__ void __launch_bounds__(H / 8, 2)
nv2_push_ar_branch_combine_norm_kernel(
    const __half* __restrict__ block_out_partial,
    const __half* __restrict__ res_r,
    const float* __restrict__ gate_r,
    const __half* __restrict__ gamma_r,
    __half* __restrict__ out_res_r,
    __half* __restrict__ out_normed_r,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int M,
    float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const int tid = threadIdx.x;
  if ((int)blockIdx.x >= M) {
    if (tid == 0) {
      d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
    }
    return;
  }

  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4 first_my = z4;
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 raw = reinterpret_cast<const uint4*>(block_out_partial)[offset];
    if (m == (int)blockIdx.x) first_my = raw;
    const uint4 my_in = clear_pos_zero_u4(raw);
    st_vol_u4(push1 + offset, my_in);
    st_vol_u4(push2 + offset, my_in);
    st_vol_u4(push3 + offset, my_in);
  }

  uint4 gam_u4 = z4;
  if (out_normed_r != nullptr && gamma_r != nullptr) {
    gam_u4 = __ldg(reinterpret_cast<const uint4*>(gamma_r) + tid);
  }

  __shared__ float s_warp[kWarps];
  __shared__ float s_inv_rms;

  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 v0 = (m == (int)blockIdx.x)
                         ? first_my
                         : reinterpret_cast<const uint4*>(block_out_partial)[offset];
    const uint4 r_raw = __ldg(reinterpret_cast<const uint4*>(res_r) + offset);
    const float g = __ldg(gate_r + m);

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + offset);
      v2 = ld_vol_u4(poll2 + offset);
      v3 = ld_vol_u4(poll3 + offset);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + offset, z4);
    st_vol_u4(poll2 + offset, z4);
    st_vol_u4(poll3 + offset, z4);

    float sq_sum = 0.0f;
    uint4 comb_u4 = make_uint4(
        combine_h2_sq(v0.x, v1.x, v2.x, v3.x, r_raw.x, g, sq_sum),
        combine_h2_sq(v0.y, v1.y, v2.y, v3.y, r_raw.y, g, sq_sum),
        combine_h2_sq(v0.z, v1.z, v2.z, v3.z, r_raw.z, g, sq_sum),
        combine_h2_sq(v0.w, v1.w, v2.w, v3.w, r_raw.w, g, sq_sum));
    reinterpret_cast<uint4*>(out_res_r)[offset] = comb_u4;

    if (out_normed_r != nullptr) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, off);
      }
      if (lane == 0) s_warp[warp] = sq_sum;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_warp[w];
        s_inv_rms = rsqrtf(tot * (1.0f / (float)H) + eps);
      }
      __syncthreads();

      const float inv_rms = s_inv_rms;
      uint4 norm_u4 = make_uint4(
          norm_h2_gemma(comb_u4.x, gam_u4.x, inv_rms),
          norm_h2_gemma(comb_u4.y, gam_u4.y, inv_rms),
          norm_h2_gemma(comb_u4.z, gam_u4.z, inv_rms),
          norm_h2_gemma(comb_u4.w, gam_u4.w, inv_rms));
      reinterpret_cast<uint4*>(out_normed_r)[offset] = norm_u4;
      if (m + kPushCTAs < M) __syncthreads();
    }
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

__device__ __forceinline__ uint4 add_4_f16_u4_fp32(uint4 a, uint4 b, uint4 c, uint4 d) {
  uint4 out;
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  const __half2* hc = reinterpret_cast<const __half2*>(&c);
  const __half2* hd = reinterpret_cast<const __half2*>(&d);
  __half2* ho = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    float2 fc = __half22float2(hc[i]);
    float2 fd = __half22float2(hd[i]);
    ho[i] = __floats2half2_rn(fa.x + fb.x + fc.x + fd.x,
                              fa.y + fb.y + fc.y + fd.y);
  }
  return out;
}

__device__ __forceinline__ float dot_u4_f16(uint4 a, uint4 b) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  __half2 s = __hmul2(ha[0], hb[0]);
  s = __hfma2(ha[1], hb[1], s);
  s = __hfma2(ha[2], hb[2], s);
  s = __hfma2(ha[3], hb[3], s);
  float2 f = __half22float2(s);
  return f.x + f.y;
}

// ============================================================================
// 7. Branch-HC Entry: Slice branch r from [M, 4*H] + Gemma RMSNorm ->
//    out_res_r [M, H], out_normed_r [M, H]. Grid = M, Block = H/8.
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 8, 2)
nv2_branch_hc_enter_kernel(
    const __half* __restrict__ full_hidden,
    const __half* __restrict__ gamma_r,
    __half* __restrict__ out_res_r,
    __half* __restrict__ out_normed_r,
    int rank,
    float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4 r_u4 = reinterpret_cast<const uint4*>(
      full_hidden + (size_t)m * (4 * H) + (size_t)rank * H)[tid];
  reinterpret_cast<uint4*>(out_res_r + (size_t)m * H)[tid] = r_u4;

  const uint4 gam_u4 = __ldg(reinterpret_cast<const uint4*>(gamma_r) + tid);
  const __half2* hr = reinterpret_cast<const __half2*>(&r_u4);
  const __half2* hg = reinterpret_cast<const __half2*>(&gam_u4);

  float vals[8];
  float sq_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fr = __half22float2(hr[j]);
    vals[2 * j] = fr.x;
    vals[2 * j + 1] = fr.y;
    sq_sum += fr.x * fr.x + fr.y * fr.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, off);
  }
  __shared__ float s_warp[kWarps];
  __shared__ float s_inv_rms;
  if (lane == 0) s_warp[warp] = sq_sum;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_warp[w];
    s_inv_rms = rsqrtf(tot * (1.0f / (float)H) + eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  uint4 norm_u4;
  __half2* hn = reinterpret_cast<__half2*>(&norm_u4);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fg = __half22float2(hg[j]);
    hn[j] = __floats2half2_rn(vals[2 * j] * inv_rms * (1.0f + fg.x),
                              vals[2 * j + 1] * inv_rms * (1.0f + fg.y));
  }
  reinterpret_cast<uint4*>(out_normed_r + (size_t)m * H)[tid] = norm_u4;
}

// ============================================================================
// 8. FUSED M=1..4 Branch-HC Down+Gate GEMV + Lamport NV2 Push AR + SiLU/4 + Gate
//    Constant kPushCTAs = 32, Block = 256 (8 warps = 1 warp/row per 8-row group).
// ============================================================================
template <int M_FIXED, int H, int D>
__global__ void __launch_bounds__(256, 1)
nv2_branch_hc_down_gate_gemv_push_ar_kernel(
    const __half* __restrict__ x_norm_r,       // [M, H]
    const __half* __restrict__ w_down_gate_r,  // [D or D+8, H]
    __half* __restrict__ out_down_silu,        // [M, D]
    float* __restrict__ out_gate_r,            // [M] or nullptr
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int stride_u4) {
  constexpr int kHU4 = H >> 3;
  constexpr int kDU4 = D >> 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm_r);
  __shared__ uint4 s_x[M_FIXED][kHU4];
  __shared__ __half s_row[2][M_FIXED][8];
  for (int idx = tid; idx < M_FIXED * kHU4; idx += 256) {
    s_x[idx / kHU4][idx % kHU4] = __ldg(x_u4 + idx);
  }
  __syncthreads();

#pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int c_u4 = (int)blockIdx.x + iter * kPushCTAs;
    if (c_u4 < stride_u4) {
      const int row = c_u4 * 8 + warp;
      const uint4* w_row = reinterpret_cast<const uint4*>(w_down_gate_r + (size_t)row * H);
      float acc[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

      for (int k_u4 = lane; k_u4 < kHU4; k_u4 += 32) {
        const uint4 wv = __ldcs(w_row + k_u4);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
          acc[m] += dot_u4_f16(wv, s_x[m][k_u4]);
        }
      }
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        }
        if (lane == 0) {
          s_row[iter][m][warp] = __float2half_rn(acc[m]);
        }
      }
    }
    __syncthreads();
    if (c_u4 < stride_u4 && tid < M_FIXED) {
      uint4 v = *reinterpret_cast<const uint4*>(&s_row[iter][tid][0]);
      v = clear_pos_zero_u4(v);
      const uint32_t offset = (uint32_t)tid * (uint32_t)stride_u4 + (uint32_t)c_u4;
#pragma unroll
      for (int p = 0; p < kNumGPU; ++p) {
        st_vol_u4(push_p[p] + offset, v);
      }
    }
  }

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int c_u4 = (int)blockIdx.x + iter * kPushCTAs;
    if (c_u4 < stride_u4 && tid < M_FIXED) {
      const int m = tid;
      const uint32_t offset = (uint32_t)m * (uint32_t)stride_u4 + (uint32_t)c_u4;
      uint4 v0, v1, v2, v3;
      while (true) {
        v0 = ld_vol_u4(poll_p[0] + offset);
        v1 = ld_vol_u4(poll_p[1] + offset);
        v2 = ld_vol_u4(poll_p[2] + offset);
        v3 = ld_vol_u4(poll_p[3] + offset);
        if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
            !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
          break;
        }
      }
      st_vol_u4(poll_p[0] + offset, z4);
      st_vol_u4(poll_p[1] + offset, z4);
      st_vol_u4(poll_p[2] + offset, z4);
      st_vol_u4(poll_p[3] + offset, z4);

      const __half2* ha = reinterpret_cast<const __half2*>(&v0);
      const __half2* hb = reinterpret_cast<const __half2*>(&v1);
      const __half2* hc = reinterpret_cast<const __half2*>(&v2);
      const __half2* hd = reinterpret_cast<const __half2*>(&v3);

      if (c_u4 < kDU4) {
        uint4 out_v;
        __half2* ho = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 fa = __half22float2(ha[j]);
          float2 fb = __half22float2(hb[j]);
          float2 fc = __half22float2(hc[j]);
          float2 fd = __half22float2(hd[j]);
          float x0 = (fa.x + fb.x + fc.x + fd.x) * 0.25f;
          float x1 = (fa.y + fb.y + fc.y + fd.y) * 0.25f;
          ho[j] = __floats2half2_rn(x0 / (1.0f + __expf(-x0)),
                                    x1 / (1.0f + __expf(-x1)));
        }
        reinterpret_cast<uint4*>(out_down_silu + (size_t)m * D)[c_u4] = out_v;
      } else if (out_gate_r != nullptr) {
        const int j = rank >> 1;
        float2 fa = __half22float2(ha[j]);
        float2 fb = __half22float2(hb[j]);
        float2 fc = __half22float2(hc[j]);
        float2 fd = __half22float2(hd[j]);
        float gsum = ((rank & 1) == 0) ? (fa.x + fb.x + fc.x + fd.x)
                                       : (fa.y + fb.y + fc.y + fd.y);
        float gv = gsum * 0.25f;
        out_gate_r[m] = 2.0f / (1.0f + __expf(-gv));
      }
    }
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 9. FUSED M=1..4 Branch-HC Up GEMV + sigmoid(up)*x_norm_r/4 + Lamport Push AR
//    Constant kPushCTAs = 32, Block = 256 (8 warps). Each CTA owns H/32 cols.
// ============================================================================
template <int M_FIXED, int H, int D>
__global__ void __launch_bounds__(256, 2)
nv2_branch_hc_up_mul_push_ar_gemv_kernel(
    const __half* __restrict__ down_silu,  // [M, D]
    const __half* __restrict__ w_up_r,     // [H, D]
    const __half* __restrict__ x_norm_r,   // [M, H]
    __half* __restrict__ out_mixed,        // [M, H]
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank) {
  constexpr int kHU4 = H >> 3;
  constexpr int kDU4 = D >> 3;
  constexpr int kGroups = kHU4 / kPushCTAs;
  constexpr int kRowsPerCTA = kGroups * 8;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t epoch = d_epoch[b];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  __shared__ uint4 s_down[M_FIXED][kDU4];
  __shared__ __half s_out[kGroups][M_FIXED][8];

  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_silu);
  for (int i = tid; i < M_FIXED * kDU4; i += 256) {
    s_down[i / kDU4][i % kDU4] = down_u4[i];
  }
  __syncthreads();

#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const int row = b * kRowsPerCTA + g * 8 + warp;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_up_r + (size_t)row * D);
    float acc[M_FIXED];
    const uint4 w0 = __ldg(w_row + lane);
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      acc[m] = dot_u4_f16(w0, s_down[m][lane]);
    }
    if constexpr (kDU4 > 32) {
      if (lane < (kDU4 - 32)) {
        const uint4 w1 = __ldg(w_row + 32 + lane);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
          acc[m] += dot_u4_f16(w1, s_down[m][32 + lane]);
        }
      }
    }
    float my_acc = 0.0f;
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float sum = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
      }
      if (lane == m) my_acc = sum;
    }
    if (lane < M_FIXED) {
      const float xv = __half2float(__ldg(x_norm_r + (size_t)lane * H + row));
      const float sig = 1.0f / (1.0f + __expf(-my_acc));
      s_out[g][lane][warp] = __float2half_rn(sig * xv * 0.25f);
    }
  }
  __syncthreads();

  if (tid < M_FIXED * kGroups) {
    const int m = tid / kGroups;
    const int g = tid - m * kGroups;
    uint4 v = *reinterpret_cast<const uint4*>(&s_out[g][m][0]);
    v = clear_pos_zero_u4(v);
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)(b * kGroups + g);
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) {
      st_vol_u4(push_p[p] + offset, v);
    }
  }

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if (tid < M_FIXED * kGroups) {
    const int m = tid / kGroups;
    const int g = tid - m * kGroups;
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)(b * kGroups + g);
    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
        break;
      }
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);
    reinterpret_cast<uint4*>(out_mixed)[offset] = add_4_f16_u4_fp32(v0, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[b] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 8b. FUSED M=4..8 Volta hmma.884 Branch-HC Down+Gate + Lamport NV2 Push AR
//     Constant kPushCTAs = 64, 8 warps/CTA (256 threads).
//     Each active CTA (blockIdx.x < stride_u4 <= 41) owns 8 output rows in 1 pass
//     (zero iter=1 serialization on CTA 0!). The 4 independent Volta quadpairs
//     split K by 4 -> 1 hmma.884 instruction computes 8x8x16 per warp!
// ============================================================================
template <int M_FIXED, int H, int D>
__global__ void __launch_bounds__(256, 3)
nv2_branch_hc_down_gate_hmma_push_ar_kernel(
    const __half* __restrict__ x_norm_r,       // [M, H]
    const __half* __restrict__ w_down_gate_r,  // [D or D+8, H]
    __half* __restrict__ out_down_silu,        // [M, D]
    float* __restrict__ out_gate_r,            // [M] or nullptr
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int stride_u4) {
  constexpr int kDU4 = D >> 3;
  constexpr int kKTile = 512;
  constexpr int kKPad = kKTile + 8;  // 520 (bank-conflict free, 16B aligned)
  constexpr int kNumKT = H / kKTile; // 4 for H=2048, 5 for H=2560
  const int c_u4 = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const uint32_t epoch = d_epoch[c_u4];
  if (c_u4 >= stride_u4) {
    if (tid == 0) {
      d_epoch[c_u4] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
    }
    return;
  }

  const int warp = tid >> 5;           // 0..7 (each warp handles 64 K-elems)
  const int lane = tid & 31;           // 0..31
  const int qp = (lane >> 2) & 3;      // 0..3 (splits 16 K-elems -> 4/qp)
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);  // 0..7
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  // 2-stage double-buffered SMEM (33.3 KB <= 48 KB static SMEM) cuts K-loop
  // barriers from 15 down to 4 while doubling per-tile HMMA ILP!
  union Smem {
    struct {
      __half sX[2][8 * kKPad];
      __half sW[2][8 * kKPad];
    } st;
    float sRed[8 * 64];
  };
  __shared__ Smem smem;
  __shared__ __half s_row[M_FIXED][8];

  const int load_row = tid >> 5;       // 0..7
  const int load_col_u4 = tid & 31;    // 0..31 (2 uint4s/lane -> 64 uint4s = 512 halfs)
  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(c_u4 * 8 + load_row) * H) + load_col_u4;
  const uint4* x_ptr = reinterpret_cast<const uint4*>(
      x_norm_r + (size_t)(load_row < M_FIXED ? load_row : 0) * H) + load_col_u4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // Prefetch tile 0 into stage 0
  *reinterpret_cast<uint4*>(smem.st.sW[0] + load_row * kKPad + load_col_u4 * 8) = __ldcs(w_ptr);
  *reinterpret_cast<uint4*>(smem.st.sW[0] + load_row * kKPad + (load_col_u4 + 32) * 8) = __ldcs(w_ptr + 32);
  *reinterpret_cast<uint4*>(smem.st.sX[0] + load_row * kKPad + load_col_u4 * 8) =
      (load_row < M_FIXED) ? __ldg(x_ptr) : z4;
  *reinterpret_cast<uint4*>(smem.st.sX[0] + load_row * kKPad + (load_col_u4 + 32) * 8) =
      (load_row < M_FIXED) ? __ldg(x_ptr + 32) : z4;
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int wk_k0 = warp * 64 + qp * 4;

#pragma unroll
  for (int kt = 0; kt < kNumKT; ++kt) {
    const int stage = kt & 1;
    const int nstage = stage ^ 1;
    uint4 rW0, rW1, rX0, rX1;
    if (kt + 1 < kNumKT) {
      const int next_u4 = (kt + 1) * 64;
      rW0 = __ldcs(w_ptr + next_u4);
      rW1 = __ldcs(w_ptr + next_u4 + 32);
      rX0 = (load_row < M_FIXED) ? __ldg(x_ptr + next_u4) : z4;
      rX1 = (load_row < M_FIXED) ? __ldg(x_ptr + next_u4 + 32) : z4;
    }

    const __half* ax0 = smem.st.sX[stage] + r * kKPad + wk_k0;
    const __half* bx0 = smem.st.sW[stage] + r * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      const uint2 a = *reinterpret_cast<const uint2*>(ax0 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(bx0 + kk);
      SM70_NV2_MMA_8N8K4(c, a.x, a.y, b.x, b.y);
    }

    if (kt + 1 < kNumKT) {
      *reinterpret_cast<uint4*>(smem.st.sW[nstage] + load_row * kKPad + load_col_u4 * 8) = rW0;
      *reinterpret_cast<uint4*>(smem.st.sW[nstage] + load_row * kKPad + (load_col_u4 + 32) * 8) = rW1;
      *reinterpret_cast<uint4*>(smem.st.sX[nstage] + load_row * kKPad + load_col_u4 * 8) = rX0;
      *reinterpret_cast<uint4*>(smem.st.sX[nstage] + load_row * kKPad + (load_col_u4 + 32) * 8) = rX1;
      __syncthreads();
    }
  }

  // Sum the 4 quadpairs (qp = 0..3) within each warp
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 4);
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8);
  }
  __syncthreads();

  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int lcol = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      smem.sRed[warp * 64 + lrow * 8 + lcol] = c[i];
    }
  }
  __syncthreads();

  if (tid < M_FIXED * 8) {
    const int m = tid >> 3;
    const int col = tid & 7;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += smem.sRed[w * 64 + m * 8 + col];
    }
    s_row[m][col] = __float2half_rn(sum);
  }
  __syncthreads();

  if (tid < M_FIXED) {
    const int m = tid;
    uint4 v = *reinterpret_cast<const uint4*>(&s_row[m][0]);
    v = clear_pos_zero_u4(v);
    const uint32_t offset = (uint32_t)m * (uint32_t)stride_u4 + (uint32_t)c_u4;
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) {
      st_vol_u4(push_p[p] + offset, v);
    }

    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
        break;
      }
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);

    const __half2* ha = reinterpret_cast<const __half2*>(&v0);
    const __half2* hb = reinterpret_cast<const __half2*>(&v1);
    const __half2* hc = reinterpret_cast<const __half2*>(&v2);
    const __half2* hd = reinterpret_cast<const __half2*>(&v3);

    if (c_u4 < kDU4) {
      uint4 out_v;
      __half2* ho = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fa = __half22float2(ha[j]);
        float2 fb = __half22float2(hb[j]);
        float2 fc = __half22float2(hc[j]);
        float2 fd = __half22float2(hd[j]);
        float x0 = (fa.x + fb.x + fc.x + fd.x) * 0.25f;
        float x1 = (fa.y + fb.y + fc.y + fd.y) * 0.25f;
        ho[j] = __floats2half2_rn(x0 / (1.0f + __expf(-x0)),
                                  x1 / (1.0f + __expf(-x1)));
      }
      reinterpret_cast<uint4*>(out_down_silu + (size_t)m * D)[c_u4] = out_v;
    } else if (out_gate_r != nullptr) {
      const int j = rank >> 1;
      float2 fa = __half22float2(ha[j]);
      float2 fb = __half22float2(hb[j]);
      float2 fc = __half22float2(hc[j]);
      float2 fd = __half22float2(hd[j]);
      float gsum = ((rank & 1) == 0) ? (fa.x + fb.x + fc.x + fd.x)
                                     : (fa.y + fb.y + fc.y + fd.y);
      float gv = gsum * 0.25f;
      out_gate_r[m] = 2.0f / (1.0f + __expf(-gv));
    }
  }

  if (tid == 0) {
    d_epoch[c_u4] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 9b. FUSED M=4..8 Volta hmma.884 Branch-HC Up + sigmoid*x/4 + Lamport NV2 Push AR
//     Constant kPushCTAs = 64, 4 warps/CTA (128 threads), H=2048, D=256.
//     Each CTA owns 32 output rows (= 1 exact 8x32 hmma.884 tile!).
//     4 warps split K=256 into 4x64 -> 16 hmma.884 ops/warp, ZERO warp shuffles!
// ============================================================================
template <int M_FIXED, int H, int D>
__global__ void __launch_bounds__(128, 4)
nv2_branch_hc_up_mul_hmma_push_ar_kernel(
    const __half* __restrict__ down_silu,  // [M, D]
    const __half* __restrict__ w_up_r,     // [H, D]
    const __half* __restrict__ x_norm_r,   // [M, H]
    __half* __restrict__ out_mixed,        // [M, H]
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank) {
  static_assert(H == 2048 && D == 256, "HMMA up_mul specialized for H=2048, D=256");
  constexpr int kHU4 = H >> 3;        // 256
  constexpr int kGroups = 4;          // 32 rows / CTA = 4 uint4s / token
  constexpr int kKTile = 64;
  constexpr int kKPad = kKTile + 8;   // 72
  constexpr int kXPad = D + 8;        // 264
  const int b = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;        // 0..127
  const int warp = tid >> 5;          // 0..3
  const int lane = tid & 31;          // 0..31
  const int qp = (lane >> 2) & 3;     // 0..3 -> 32 output rows!
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);  // 0..7
  const uint32_t epoch = d_epoch[b];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  __shared__ __half sX[8 * kXPad];    // 4.2 KB: full [M, 256] loaded ONCE
  union SmemW {
    __half sW[32 * kKPad];            // 4.6 KB: [32, 64] weight tile
    float sRed[4 * 8 * 32];           // 4.1 KB: 4-warp reduction
  };
  __shared__ SmemW sw;
  __shared__ __half s_out[M_FIXED][32];

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_silu);
  // Load all [8, 256] (256 uint4s) -> 2 uint4s per thread!
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * 128;
    const int m = idx >> 5;           // 0..7
    const int c_u4 = idx & 31;        // 0..31
    *reinterpret_cast<uint4*>(sX + m * kXPad + c_u4 * 8) =
        (m < M_FIXED) ? __ldg(down_u4 + m * 32 + c_u4) : z4;
  }

  // Load W tile 0: [32, 64] = 256 uint4s -> 2 uint4s per thread!
  const int w_col_u4 = tid & 7;       // 0..7 (8 uint4s = 64 halfs)
  const int w_row0 = tid >> 3;        // 0..15
  const int row_base = b * 32;
  const uint4* w_ptr0 = reinterpret_cast<const uint4*>(w_up_r + (size_t)(row_base + w_row0) * D) + w_col_u4;
  const uint4* w_ptr1 = reinterpret_cast<const uint4*>(w_up_r + (size_t)(row_base + w_row0 + 16) * D) + w_col_u4;

  *reinterpret_cast<uint4*>(sw.sW + w_row0 * kKPad + w_col_u4 * 8) = __ldcs(w_ptr0);
  *reinterpret_cast<uint4*>(sw.sW + (w_row0 + 16) * kKPad + w_col_u4 * 8) = __ldcs(w_ptr1);
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int w_srow = qp * 8 + r;
  const int wk_k0 = warp * 16;

#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    uint4 rw0, rw1;
    if (kt < 3) {
      const int next_u4 = (kt + 1) * 8;
      rw0 = __ldcs(w_ptr0 + next_u4);
      rw1 = __ldcs(w_ptr1 + next_u4);
    }

    const __half* ax_base = sX + r * kXPad + kt * kKTile + wk_k0;
    const __half* bx_base = sw.sW + w_srow * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 16; kk += 8) {
      const uint4 a01 = *reinterpret_cast<const uint4*>(ax_base + kk);
      const uint4 b01 = *reinterpret_cast<const uint4*>(bx_base + kk);
      SM70_NV2_MMA_8N8K4(c, a01.x, a01.y, b01.x, b01.y);
      SM70_NV2_MMA_8N8K4(c, a01.z, a01.w, b01.z, b01.w);
    }

    if (kt < 3) {
      __syncthreads();
      *reinterpret_cast<uint4*>(sw.sW + w_row0 * kKPad + w_col_u4 * 8) = rw0;
      *reinterpret_cast<uint4*>(sw.sW + (w_row0 + 16) * kKPad + w_col_u4 * 8) = rw1;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lrow = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int lcol = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    sw.sRed[(warp * 8 + lrow) * 32 + lcol] = c[i];
  }
  __syncthreads();

  // Reduce 4 warps + fused sigmoid(acc) * x_norm_r[m, row] * 0.25f
  constexpr int kTotalOut = M_FIXED * 32;
  for (int idx = tid; idx < kTotalOut; idx += 128) {
    const int m = idx >> 5;
    const int lc = idx & 31;
    const float acc = sw.sRed[(0 * 8 + m) * 32 + lc] +
                      sw.sRed[(1 * 8 + m) * 32 + lc] +
                      sw.sRed[(2 * 8 + m) * 32 + lc] +
                      sw.sRed[(3 * 8 + m) * 32 + lc];
    const float xv = __half2float(__ldg(x_norm_r + (size_t)m * H + row_base + lc));
    const float sig = 1.0f / (1.0f + __expf(-acc));
    s_out[m][lc] = __float2half_rn(sig * xv * 0.25f);
  }
  __syncthreads();

  // Lamport NV2 Push AR for M_FIXED * 4 uint4s (<= 32 uint4s -> 1 warp!)
  if (tid < M_FIXED * kGroups) {
    const int m = tid >> 2;
    const int g = tid & 3;
    uint4 v = *reinterpret_cast<const uint4*>(&s_out[m][g * 8]);
    v = clear_pos_zero_u4(v);
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)(b * kGroups + g);
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) {
      st_vol_u4(push_p[p] + offset, v);
    }

    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
        break;
      }
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);
    reinterpret_cast<uint4*>(out_mixed)[offset] = add_4_f16_u4_fp32(v0, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[b] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 10. FUSED M=5..512 sigmoid(up_r) * x_norm_r / 4 + Lamport NV2 Push AR
//     Constant kPushCTAs = 32, Block = H/8 (1 uint4/thread across H).
// ============================================================================
// ============================================================================
// Lever #3A: Fused M=9..64 HMMA Branch-HC Down+Gate + Lamport Push-AR
//   64 CTAs = 2 M-halves (<=32 rows each) x 32 D-tiles (8 cols each = 256).
//   CTAs with c_u4==0 also compute the 4 gate rows [256..259] reusing sX!
//   256 threads = 4 M-warps x 2 K-warps, 28.5 KB SMEM -> 3 CTAs/SM!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
nv2_branch_hc_down_gate_hmma_m64_push_ar_kernel(
    const __half* __restrict__ x_norm_r,       // [M, 2048]
    const __half* __restrict__ w_down_gate_r,  // [256 or 264, 2048]
    __half* __restrict__ out_down_silu,        // [M, 256]
    float* __restrict__ out_gate_r,            // [M] or nullptr
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M,
    int stride_u4) {
  constexpr int H = 2048;
  constexpr int D = 256;
  constexpr int kDU4 = 32;
  constexpr int kKTile = 128;
  constexpr int kKPad = 136;
  constexpr int kNumKT = H / kKTile;  // 16

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const uint32_t epoch = d_epoch[bid];
  const int c_u4 = bid & 31;       // 0..31
  const int m_half = bid >> 5;     // 0..1
  const int m0 = m_half * 32;
  const int m_cnt = min(32, max(0, M - m0));
  if (m_cnt <= 0) {
    if (tid == 0) {
      d_epoch[bid] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
    }
    return;
  }

  const bool do_gate = (c_u4 == 0 && out_gate_r != nullptr && stride_u4 > kDU4);
  const int warp = tid >> 5;       // 0..7
  const int lane = tid & 31;       // 0..31
  const int wm = warp >> 1;        // 0..3 (8 M-rows each -> 32 rows)
  const int wk = warp & 1;         // 0..1 (64 K-elems each per 128-K tile)
  const int qp = (lane >> 2) & 3;  // 0..3 (16 K-elems each -> 4x k=4 HMMA!)
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  union SmemM64 {
    struct {
      __half sX[2][32 * kKPad];   // 17,408 B
      __half sW[2][8 * kKPad];    //  4,352 B
      __half sWg[2][8 * kKPad];   //  4,352 B
    } st;
    struct {
      float sRed[2][32 * 8];      //  2,048 B
      float sRedG[2][32 * 8];     //  2,048 B
    } rd;
  };
  __shared__ SmemM64 smem;
  __shared__ __half s_row[32][8];
  __shared__ __half s_row_g[32][8];

  // Cooperative load: 256 threads load [32, 128] = 512 uint4s (2 uint4s/thread)
  // and [8, 128] = 128 uint4s (tid < 128 loads 1 uint4/thread)!
  const int x_r0 = tid >> 4;          // 0..15
  const int x_c_u4 = tid & 15;        // 0..15 (16 uint4s = 128 halfs)
  const int w_r = tid >> 4;           // 0..7 when tid < 128
  const int w_c_u4 = tid & 15;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* x_ptr0 = reinterpret_cast<const uint4*>(
      x_norm_r + (size_t)(m0 + min(x_r0, m_cnt - 1)) * H) + x_c_u4;
  const uint4* x_ptr1 = reinterpret_cast<const uint4*>(
      x_norm_r + (size_t)(m0 + min(x_r0 + 16, m_cnt - 1)) * H) + x_c_u4;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(c_u4 * 8 + (w_r & 7)) * H) + w_c_u4;
  const uint4* wg_ptr = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(256 + (w_r & 7)) * H) + w_c_u4;

  // Prefetch tile 0
  *reinterpret_cast<uint4*>(smem.st.sX[0] + x_r0 * kKPad + x_c_u4 * 8) =
      (x_r0 < m_cnt) ? __ldg(x_ptr0) : z4;
  *reinterpret_cast<uint4*>(smem.st.sX[0] + (x_r0 + 16) * kKPad + x_c_u4 * 8) =
      (x_r0 + 16 < m_cnt) ? __ldg(x_ptr1) : z4;
  if (tid < 128) {
    *reinterpret_cast<uint4*>(smem.st.sW[0] + w_r * kKPad + w_c_u4 * 8) = __ldcs(w_ptr);
    if (do_gate) {
      *reinterpret_cast<uint4*>(smem.st.sWg[0] + w_r * kKPad + w_c_u4 * 8) = __ldcs(wg_ptr);
    }
  }
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int wk_k0 = wk * 64 + qp * 4;

#pragma unroll
  for (int kt = 0; kt < kNumKT; ++kt) {
    const int stage = kt & 1;
    const int nstage = stage ^ 1;
    uint4 rX0, rX1, rW, rWg;
    if (kt + 1 < kNumKT) {
      const int nu4 = (kt + 1) * 16;
      rX0 = (x_r0 < m_cnt) ? __ldg(x_ptr0 + nu4) : z4;
      rX1 = (x_r0 + 16 < m_cnt) ? __ldg(x_ptr1 + nu4) : z4;
      if (tid < 128) {
        rW = __ldcs(w_ptr + nu4);
        if (do_gate) rWg = __ldcs(wg_ptr + nu4);
      }
    }

    const __half* ax = smem.st.sX[stage] + (wm * 8 + r) * kKPad + wk_k0;
    const __half* bx = smem.st.sW[stage] + r * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      const uint2 a = *reinterpret_cast<const uint2*>(ax + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(bx + kk);
      SM70_NV2_MMA_8N8K4(c, a.x, a.y, b.x, b.y);
      if (do_gate) {
        const uint2 bg = *reinterpret_cast<const uint2*>(smem.st.sWg[stage] + r * kKPad + wk_k0 + kk);
        SM70_NV2_MMA_8N8K4(cg, a.x, a.y, bg.x, bg.y);
      }
    }

    if (kt + 1 < kNumKT) {
      *reinterpret_cast<uint4*>(smem.st.sX[nstage] + x_r0 * kKPad + x_c_u4 * 8) = rX0;
      *reinterpret_cast<uint4*>(smem.st.sX[nstage] + (x_r0 + 16) * kKPad + x_c_u4 * 8) = rX1;
      if (tid < 128) {
        *reinterpret_cast<uint4*>(smem.st.sW[nstage] + w_r * kKPad + w_c_u4 * 8) = rW;
        if (do_gate) {
          *reinterpret_cast<uint4*>(smem.st.sWg[nstage] + w_r * kKPad + w_c_u4 * 8) = rWg;
        }
      }
      __syncthreads();
    }
  }

  // Sum 4 quadpairs within each warp
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 4);
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8);
  }
  if (do_gate) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 4);
      cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 8);
    }
  }
  __syncthreads();

  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lrow = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int lcol = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      smem.rd.sRed[wk][(wm * 8 + lrow) * 8 + lcol] = c[i];
      if (do_gate) {
        smem.rd.sRedG[wk][(wm * 8 + lrow) * 8 + lcol] = cg[i];
      }
    }
  }
  __syncthreads();

  // 256 threads reduce [32, 8] across 2 K-warps (exact 1 elem/thread!)
  {
    const int m_loc = tid >> 3;
    const int col = tid & 7;
    if (m_loc < m_cnt) {
      s_row[m_loc][col] = __float2half_rn(smem.rd.sRed[0][tid] + smem.rd.sRed[1][tid]);
      if (do_gate) {
        s_row_g[m_loc][col] = __float2half_rn(smem.rd.sRedG[0][tid] + smem.rd.sRedG[1][tid]);
      }
    }
  }
  __syncthreads();

  // Lamport Push-AR for all m_cnt rows (<= 32 threads!)
  if (tid < m_cnt) {
    const int m = m0 + tid;
    uint4 v = clear_pos_zero_u4(*reinterpret_cast<const uint4*>(&s_row[tid][0]));
    const uint32_t offset = (uint32_t)m * (uint32_t)stride_u4 + (uint32_t)c_u4;
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) st_vol_u4(push_p[p] + offset, v);

    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);

    const __half2* ha = reinterpret_cast<const __half2*>(&v0);
    const __half2* hb = reinterpret_cast<const __half2*>(&v1);
    const __half2* hc = reinterpret_cast<const __half2*>(&v2);
    const __half2* hd = reinterpret_cast<const __half2*>(&v3);
    uint4 out_v;
    __half2* ho = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fa = __half22float2(ha[j]);
      float2 fb = __half22float2(hb[j]);
      float2 fc = __half22float2(hc[j]);
      float2 fd = __half22float2(hd[j]);
      float x0 = (fa.x + fb.x + fc.x + fd.x) * 0.25f;
      float x1 = (fa.y + fb.y + fc.y + fd.y) * 0.25f;
      ho[j] = __floats2half2_rn(x0 / (1.0f + __expf(-x0)), x1 / (1.0f + __expf(-x1)));
    }
    reinterpret_cast<uint4*>(out_down_silu + (size_t)m * D)[c_u4] = out_v;

    if (do_gate) {
      uint4 vg = clear_pos_zero_u4(*reinterpret_cast<const uint4*>(&s_row_g[tid][0]));
      const uint32_t goff = (uint32_t)m * (uint32_t)stride_u4 + (uint32_t)kDU4;
#pragma unroll
      for (int p = 0; p < kNumGPU; ++p) st_vol_u4(push_p[p] + goff, vg);
      while (true) {
        v0 = ld_vol_u4(poll_p[0] + goff);
        v1 = ld_vol_u4(poll_p[1] + goff);
        v2 = ld_vol_u4(poll_p[2] + goff);
        v3 = ld_vol_u4(poll_p[3] + goff);
        if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
            !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
      }
      st_vol_u4(poll_p[0] + goff, z4);
      st_vol_u4(poll_p[1] + goff, z4);
      st_vol_u4(poll_p[2] + goff, z4);
      st_vol_u4(poll_p[3] + goff, z4);

      const int j = rank >> 1;
      float2 fa = __half22float2(reinterpret_cast<const __half2*>(&v0)[j]);
      float2 fb = __half22float2(reinterpret_cast<const __half2*>(&v1)[j]);
      float2 fc = __half22float2(reinterpret_cast<const __half2*>(&v2)[j]);
      float2 fd = __half22float2(reinterpret_cast<const __half2*>(&v3)[j]);
      float gsum = ((rank & 1) == 0) ? (fa.x + fb.x + fc.x + fd.x)
                                     : (fa.y + fb.y + fc.y + fd.y);
      out_gate_r[m] = 2.0f / (1.0f + __expf(-(gsum * 0.25f)));
    }
  }

  if (tid == 0) {
    d_epoch[bid] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// Lever #3B: Fused M=9..64 HMMA Branch-HC Up+SigMul + Lamport Push-AR
//   64 CTAs = 64 x 32-col tiles (= 2048 H exact!).
//   256 threads = 8 M-warps (8 rows each -> ALL M<=64 rows, ZERO K-reduction!).
//   42.0 KB SMEM -> 2 CTAs/SM (16 warps/SM)! Exact 1 uint4/thread NV2 push at M=64!
// ============================================================================
__device__ __forceinline__ uint32_t sigmul_h2(float u0, float u1, uint32_t x_u32) {
  float2 xf = __half22float2(u32_to_h2(x_u32));
  return h2_to_u32(__floats2half2_rn((1.0f / (1.0f + __expf(-u0))) * xf.x * 0.25f,
                                     (1.0f / (1.0f + __expf(-u1))) * xf.y * 0.25f));
}

__global__ void __launch_bounds__(256, 2)
nv2_branch_hc_up_mul_hmma_m64_push_ar_kernel(
    const __half* __restrict__ down_silu,
    const __half* __restrict__ w_up_r,
    const __half* __restrict__ x_norm_r,
    __half* __restrict__ out_mixed,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int M) {
  constexpr int H = 2048;
  constexpr int D = 256;
  constexpr int kHU4 = 256;
  constexpr int kXPad = 264;
  constexpr int kKTile = 64;
  constexpr int kKPad = 72;

  const int b = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  union SmemUpM64 {
    __half sX[64 * kXPad];
    float sOut[64][32];
  };
  __shared__ SmemUpM64 sx;
  __shared__ __half sW[2][32 * kKPad];

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_silu);
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 256;
    const int m = idx >> 5;
    const int c_u4 = idx & 31;
    *reinterpret_cast<uint4*>(sx.sX + m * kXPad + c_u4 * 8) =
        (m < M) ? __ldg(down_u4 + m * 32 + c_u4) : z4;
  }

  const int w_row = tid >> 3;
  const int w_col_u4 = tid & 7;
  const int row_base = b * 32;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      w_up_r + (size_t)(row_base + w_row) * D) + w_col_u4;
  *reinterpret_cast<uint4*>(sW[0] + w_row * kKPad + w_col_u4 * 8) = __ldcs(w_ptr);
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const bool warp_active = (warp * 8 < M);
  const int w_srow = qp * 8 + r;
  const __half* ax_row = sx.sX + (warp * 8 + r) * kXPad;

#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    const int st = kt & 1;
    const int nst = st ^ 1;
    uint4 rw;
    if (kt < 3) rw = __ldcs(w_ptr + (kt + 1) * 8);
    if (warp_active) {
      const __half* ax = ax_row + kt * kKTile;
      const __half* bx = sW[st] + w_srow * kKPad;
#pragma unroll
      for (int kk = 0; kk < 64; kk += 8) {
        const uint4 a01 = *reinterpret_cast<const uint4*>(ax + kk);
        const uint4 b01 = *reinterpret_cast<const uint4*>(bx + kk);
        SM70_NV2_MMA_8N8K4(c, a01.x, a01.y, b01.x, b01.y);
        SM70_NV2_MMA_8N8K4(c, a01.z, a01.w, b01.z, b01.w);
      }
    }
    if (kt < 3) {
      *reinterpret_cast<uint4*>(sW[nst] + w_row * kKPad + w_col_u4 * 8) = rw;
      __syncthreads();
    }
  }
  __syncthreads();

  if (warp_active) {
    const int hi16 = (lane >> 4) & 1;
    const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
    const int lr1 = lr0 + 2;
    const int c0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int m0 = warp * 8 + lr0;
    const int m1 = warp * 8 + lr1;
    if (m0 < M) {
      sx.sOut[m0][c0]     = c[0]; sx.sOut[m0][c0 + 1] = c[1];
      sx.sOut[m0][c0 + 4] = c[4]; sx.sOut[m0][c0 + 5] = c[5];
    }
    if (m1 < M) {
      sx.sOut[m1][c0]     = c[2]; sx.sOut[m1][c0 + 1] = c[3];
      sx.sOut[m1][c0 + 4] = c[6]; sx.sOut[m1][c0 + 5] = c[7];
    }
  }
  __syncthreads();

  const uint32_t epoch = d_epoch[b];

  if (tid < M * 4) {
    const int m = tid >> 2;
    const int g = tid & 3;
    const uint32_t out_off = (uint32_t)m * kHU4 + (uint32_t)(b * 4 + g);
    const uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(x_norm_r) + out_off);
    const float* up_p = &sx.sOut[m][g * 8];
    const uint4 my_v = make_uint4(
        sigmul_h2(up_p[0], up_p[1], x_u4.x),
        sigmul_h2(up_p[2], up_p[3], x_u4.y),
        sigmul_h2(up_p[4], up_p[5], x_u4.z),
        sigmul_h2(up_p[6], up_p[7], x_u4.w));

    const uint4 v_send = clear_pos_zero_u4(my_v);
    const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
    const uint32_t p2p_off = (uint32_t)b * (uint32_t)(M * 4) + (uint32_t)tid;
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
    uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
    uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
    uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);

    st_vol_u4(push1 + p2p_off, v_send);
    st_vol_u4(push2 + p2p_off, v_send);
    st_vol_u4(push3 + p2p_off, v_send);

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + p2p_off);
      v2 = ld_vol_u4(poll2 + p2p_off);
      v3 = ld_vol_u4(poll3 + p2p_off);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + p2p_off, z4);
    st_vol_u4(poll2 + p2p_off, z4);
    st_vol_u4(poll3 + p2p_off, z4);
    reinterpret_cast<uint4*>(out_mixed)[out_off] = add4_u4_nospill(my_v, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[b] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// Wave 4B: Single-Launch 64-CTA Fused Branch-HC down_gate + up_mul (M=4..8, STACK:0!)
//   - Gate NV2 poll deferred AFTER Stage-1 barrier -> overlapped with Stage-2 NV2!
// ============================================================================
template <int M_FIXED>
__global__ void __launch_bounds__(256, 1)
nv2_branch_hc_down_up_hmma_push_ar_kernel(
    const __half* __restrict__ x_norm_r,
    const __half* __restrict__ w_down_gate_r,
    const __half* __restrict__ w_up_r,
    __half* __restrict__ out_mixed,
    float* __restrict__ out_gate_r,
    float* __restrict__ d_hc_kpart,
    uint32_t* __restrict__ d_hc_kflag,
    __half* __restrict__ d_hc_down_silu,
    uint32_t* __restrict__ d_hc_s1_done,
    uint32_t* __restrict__ d_hc_gen,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    bool do_gate) {
  constexpr int H = 2048;
  constexpr int D = 256;
  constexpr int kHU4 = 256;
  constexpr int kKPad = 520;
  constexpr int kUpPad = 264;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int c_u4 = bid & 31;
  const int k_half = bid >> 5;
  const bool my_gate = (c_u4 == 0 && do_gate && out_gate_r != nullptr);
  const uint32_t ep0 = d_epoch[bid];
  const uint32_t ep1 = (ep0 + 1u == (uint32_t)kPushEpochs) ? 0u : (ep0 + 1u);
  const uint32_t ep2 = (ep1 + 1u == (uint32_t)kPushEpochs) ? 0u : (ep1 + 1u);
  const uint32_t gen = d_hc_gen[bid];
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  union SmemDU {
    struct {
      __half sX[2][8 * kKPad];
      __half sW[2][8 * kKPad];
      __half sWg[8 * kKPad];
    } st1;
    struct {
      float sRed[8 * 64];
      float sRedG[8 * 64];
    } rd1;
    struct {
      __half sWup[32 * kUpPad];
      __half sDown[8 * kUpPad];
      __half sOut[8][32];
    } st2;
  };
  __shared__ SmemDU smem;
  __shared__ __half s_row[M_FIXED][8];
  __shared__ __half s_row_g[M_FIXED][8];

  const int load_row = tid >> 5;
  const int load_col_u4 = tid & 31;
  const int k_base_u4 = k_half * 128;

  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(c_u4 * 8 + load_row) * H) + k_base_u4 + load_col_u4;
  const uint4* wg_ptr = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(256 + load_row) * H) + k_base_u4 + load_col_u4;
  const uint4* x_ptr = reinterpret_cast<const uint4*>(
      x_norm_r + (size_t)(load_row < M_FIXED ? load_row : 0) * H) + k_base_u4 + load_col_u4;

  *reinterpret_cast<uint4*>(smem.st1.sW[0] + load_row * kKPad + load_col_u4 * 8) = __ldcs(w_ptr);
  *reinterpret_cast<uint4*>(smem.st1.sW[0] + load_row * kKPad + (load_col_u4 + 32) * 8) = __ldcs(w_ptr + 32);
  *reinterpret_cast<uint4*>(smem.st1.sX[0] + load_row * kKPad + load_col_u4 * 8) =
      (load_row < M_FIXED) ? __ldg(x_ptr) : z4;
  *reinterpret_cast<uint4*>(smem.st1.sX[0] + load_row * kKPad + (load_col_u4 + 32) * 8) =
      (load_row < M_FIXED) ? __ldg(x_ptr + 32) : z4;
  if (my_gate) {
    *reinterpret_cast<uint4*>(smem.st1.sWg + load_row * kKPad + load_col_u4 * 8) = __ldcs(wg_ptr);
    *reinterpret_cast<uint4*>(smem.st1.sWg + load_row * kKPad + (load_col_u4 + 32) * 8) = __ldcs(wg_ptr + 32);
  }
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int wk_k0 = warp * 64 + qp * 4;

  {
    uint4 rW0 = __ldcs(w_ptr + 64);
    uint4 rW1 = __ldcs(w_ptr + 96);
    uint4 rX0 = (load_row < M_FIXED) ? __ldg(x_ptr + 64) : z4;
    uint4 rX1 = (load_row < M_FIXED) ? __ldg(x_ptr + 96) : z4;
    uint4 rWg0, rWg1;
    if (my_gate) {
      rWg0 = __ldcs(wg_ptr + 64);
      rWg1 = __ldcs(wg_ptr + 96);
    }

    const __half* ax0 = smem.st1.sX[0] + r * kKPad + wk_k0;
    const __half* bx0 = smem.st1.sW[0] + r * kKPad + wk_k0;
    const __half* bg0 = smem.st1.sWg + r * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      const uint2 a = *reinterpret_cast<const uint2*>(ax0 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(bx0 + kk);
      SM70_NV2_MMA_8N8K4(c, a.x, a.y, b.x, b.y);
      if (my_gate) {
        const uint2 bg = *reinterpret_cast<const uint2*>(bg0 + kk);
        SM70_NV2_MMA_8N8K4(cg, a.x, a.y, bg.x, bg.y);
      }
    }

    *reinterpret_cast<uint4*>(smem.st1.sW[1] + load_row * kKPad + load_col_u4 * 8) = rW0;
    *reinterpret_cast<uint4*>(smem.st1.sW[1] + load_row * kKPad + (load_col_u4 + 32) * 8) = rW1;
    *reinterpret_cast<uint4*>(smem.st1.sX[1] + load_row * kKPad + load_col_u4 * 8) = rX0;
    *reinterpret_cast<uint4*>(smem.st1.sX[1] + load_row * kKPad + (load_col_u4 + 32) * 8) = rX1;
    __syncthreads();
    if (my_gate) {
      *reinterpret_cast<uint4*>(smem.st1.sWg + load_row * kKPad + load_col_u4 * 8) = rWg0;
      *reinterpret_cast<uint4*>(smem.st1.sWg + load_row * kKPad + (load_col_u4 + 32) * 8) = rWg1;
      __syncthreads();
    }
  }

  {
    const __half* ax1 = smem.st1.sX[1] + r * kKPad + wk_k0;
    const __half* bx1 = smem.st1.sW[1] + r * kKPad + wk_k0;
    const __half* bg1 = smem.st1.sWg + r * kKPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      const uint2 a = *reinterpret_cast<const uint2*>(ax1 + kk);
      const uint2 b = *reinterpret_cast<const uint2*>(bx1 + kk);
      SM70_NV2_MMA_8N8K4(c, a.x, a.y, b.x, b.y);
      if (my_gate) {
        const uint2 bg = *reinterpret_cast<const uint2*>(bg1 + kk);
        SM70_NV2_MMA_8N8K4(cg, a.x, a.y, bg.x, bg.y);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 4);
    c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8);
  }
  if (my_gate) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 4);
      cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 8);
    }
  }

  __syncthreads();
  if (qp == 0) {
    const int hi16 = (lane >> 4) & 1;
    const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
    const int lr1 = lr0 + 2;
    const int lc0 = ((lane >> 1) & 1) << 1;
    smem.rd1.sRed[warp * 64 + lr0 * 8 + lc0]     = c[0];
    smem.rd1.sRed[warp * 64 + lr0 * 8 + lc0 + 1] = c[1];
    smem.rd1.sRed[warp * 64 + lr1 * 8 + lc0]     = c[2];
    smem.rd1.sRed[warp * 64 + lr1 * 8 + lc0 + 1] = c[3];
    smem.rd1.sRed[warp * 64 + lr0 * 8 + lc0 + 4] = c[4];
    smem.rd1.sRed[warp * 64 + lr0 * 8 + lc0 + 5] = c[5];
    smem.rd1.sRed[warp * 64 + lr1 * 8 + lc0 + 4] = c[6];
    smem.rd1.sRed[warp * 64 + lr1 * 8 + lc0 + 5] = c[7];
    if (my_gate) {
      smem.rd1.sRedG[warp * 64 + lr0 * 8 + lc0]     = cg[0];
      smem.rd1.sRedG[warp * 64 + lr0 * 8 + lc0 + 1] = cg[1];
      smem.rd1.sRedG[warp * 64 + lr1 * 8 + lc0]     = cg[2];
      smem.rd1.sRedG[warp * 64 + lr1 * 8 + lc0 + 1] = cg[3];
      smem.rd1.sRedG[warp * 64 + lr0 * 8 + lc0 + 4] = cg[4];
      smem.rd1.sRedG[warp * 64 + lr0 * 8 + lc0 + 5] = cg[5];
      smem.rd1.sRedG[warp * 64 + lr1 * 8 + lc0 + 4] = cg[6];
      smem.rd1.sRedG[warp * 64 + lr1 * 8 + lc0 + 5] = cg[7];
    }
  }
  __syncthreads();

  uint4 my_v = z4;
  uint4 my_vg = z4;
  const size_t ep0_off = (size_t)ep0 * kNumGPU * kPushRankBytes;

  if (k_half == 1) {
    if (tid < M_FIXED * 8) {
      const int m = tid >> 3;
      const int col = tid & 7;
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem.rd1.sRed[w * 64 + m * 8 + col];
      d_hc_kpart[c_u4 * 64 + m * 8 + col] = sum;
      if (my_gate) {
        float sumg = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sumg += smem.rd1.sRedG[w * 64 + m * 8 + col];
        d_hc_kpart[32 * 64 + m * 8 + col] = sumg;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) st_vol_u32(&d_hc_kflag[c_u4], gen);
  } else {
    if (tid == 0) {
      while (ld_vol_u32(&d_hc_kflag[c_u4]) != gen) {}
    }
    __syncthreads();
    if (tid < M_FIXED * 8) {
      const int m = tid >> 3;
      const int col = tid & 7;
      float sum = ld_cg_f32(&d_hc_kpart[c_u4 * 64 + m * 8 + col]);
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem.rd1.sRed[w * 64 + m * 8 + col];
      s_row[m][col] = __float2half_rn(sum);
      if (my_gate) {
        float sumg = ld_cg_f32(&d_hc_kpart[32 * 64 + m * 8 + col]);
#pragma unroll
        for (int w = 0; w < 8; ++w) sumg += smem.rd1.sRedG[w * 64 + m * 8 + col];
        s_row_g[m][col] = __float2half_rn(sumg);
      }
    }
    __syncthreads();
    if (tid < M_FIXED) {
      my_v = *reinterpret_cast<const uint4*>(&s_row[tid][0]);
      const uint4 vs = clear_pos_zero_u4(my_v);
      const uint32_t off0 = (uint32_t)c_u4 * (uint32_t)M_FIXED + (uint32_t)tid;
      uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + ep0_off);
      uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + ep0_off);
      uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + ep0_off);
      st_vol_u4(push1 + off0, vs);
      st_vol_u4(push2 + off0, vs);
      st_vol_u4(push3 + off0, vs);
      if (my_gate) {
        my_vg = *reinterpret_cast<const uint4*>(&s_row_g[tid][0]);
        const uint4 vsg = clear_pos_zero_u4(my_vg);
        const uint32_t offg = 32u * (uint32_t)M_FIXED + (uint32_t)tid;
        st_vol_u4(push1 + offg, vsg);
        st_vol_u4(push2 + offg, vsg);
        st_vol_u4(push3 + offg, vsg);
      }
    }
  }

  __syncthreads();

  // Overlapped preload of full 16 KB w_up_r into smem.st2.sWup during Stage-1 NVLink transit!
  const int row_base = bid * 32;
  const uint4* wup_base = reinterpret_cast<const uint4*>(w_up_r + (size_t)row_base * D);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int wr = idx >> 5;
    const int wc = idx & 31;
    *reinterpret_cast<uint4*>(smem.st2.sWup + wr * kUpPad + wc * 8) = __ldcs(wup_base + idx);
  }

  if (k_half == 0) {
    if (tid < M_FIXED) {
      const uint32_t off0 = (uint32_t)c_u4 * (uint32_t)M_FIXED + (uint32_t)tid;
      uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep0_off);
      uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep0_off);
      uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep0_off);
      uint4 v1, v2, v3;
      while (true) {
        v1 = ld_vol_u4(poll1 + off0);
        v2 = ld_vol_u4(poll2 + off0);
        v3 = ld_vol_u4(poll3 + off0);
        if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
      }
      st_vol_u4(poll1 + off0, z4);
      st_vol_u4(poll2 + off0, z4);
      st_vol_u4(poll3 + off0, z4);
      reinterpret_cast<uint4*>(d_hc_down_silu + (size_t)tid * D)[c_u4] =
          silu_div4_u4_nospill(my_v, v1, v2, v3);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(d_hc_s1_done, 2u);
  }

  if (tid == 0) {
    const uint32_t target = gen * 64u;
    while ((int32_t)(ld_vol_u32(d_hc_s1_done) - target) < 0) {}
  }
  __syncthreads();

  {
    const int dm = tid >> 5;
    const int dc = tid & 31;
    *reinterpret_cast<uint4*>(smem.st2.sDown + dm * kUpPad + dc * 8) =
        (dm < M_FIXED) ? ld_cg_u4(reinterpret_cast<const uint4*>(d_hc_down_silu) + tid) : z4;
  }
  __syncthreads();

  float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (warp < 4) {
    const int w_srow = qp * 8 + r;
    const int wk_k0 = warp * 64;
    const __half* ax = smem.st2.sDown + r * kUpPad + wk_k0;
    const __half* bx = smem.st2.sWup + w_srow * kUpPad + wk_k0;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 8) {
      const uint4 a01 = *reinterpret_cast<const uint4*>(ax + kk);
      const uint4 b01 = *reinterpret_cast<const uint4*>(bx + kk);
      SM70_NV2_MMA_8N8K4(u, a01.x, a01.y, b01.x, b01.y);
      SM70_NV2_MMA_8N8K4(u, a01.z, a01.w, b01.z, b01.w);
    }
  }
  __syncthreads();

  float* sUpRed = reinterpret_cast<float*>(smem.st2.sWup);
  if (warp < 4) {
    const int hi16 = (lane >> 4) & 1;
    const int lr0 = (lane & 1) + (hi16 ? 4 : 0);
    const int lr1 = lr0 + 2;
    const int c0 = qp * 8 + (((lane >> 1) & 1) << 1);
    sUpRed[(warp * 8 + lr0) * 32 + c0]     = u[0];
    sUpRed[(warp * 8 + lr0) * 32 + c0 + 1] = u[1];
    sUpRed[(warp * 8 + lr1) * 32 + c0]     = u[2];
    sUpRed[(warp * 8 + lr1) * 32 + c0 + 1] = u[3];
    sUpRed[(warp * 8 + lr0) * 32 + c0 + 4] = u[4];
    sUpRed[(warp * 8 + lr0) * 32 + c0 + 5] = u[5];
    sUpRed[(warp * 8 + lr1) * 32 + c0 + 4] = u[6];
    sUpRed[(warp * 8 + lr1) * 32 + c0 + 5] = u[7];
  }
  __syncthreads();

  if (tid < M_FIXED * 32) {
    const int m = tid >> 5;
    const int lc = tid & 31;
    const float acc = sUpRed[(0 * 8 + m) * 32 + lc] +
                      sUpRed[(1 * 8 + m) * 32 + lc] +
                      sUpRed[(2 * 8 + m) * 32 + lc] +
                      sUpRed[(3 * 8 + m) * 32 + lc];
    const float xv = __half2float(__ldg(x_norm_r + (size_t)m * H + row_base + lc));
    const float sig = 1.0f / (1.0f + __expf(-acc));
    smem.st2.sOut[m][lc] = __float2half_rn(sig * xv * 0.25f);
  }
  __syncthreads();

  if (tid < M_FIXED * 4) {
    const int m = tid >> 2;
    const int g = tid & 3;
    const uint32_t out_off = (uint32_t)m * kHU4 + (uint32_t)(bid * 4 + g);
    const uint4 my_o = *reinterpret_cast<const uint4*>(&smem.st2.sOut[m][g * 8]);
    const uint4 vs = clear_pos_zero_u4(my_o);
    const size_t ep1_off = (size_t)ep1 * kNumGPU * kPushRankBytes;
    const uint32_t p2p_off = (uint32_t)bid * (uint32_t)(M_FIXED * 4) + (uint32_t)tid;
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + ep1_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + ep1_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + ep1_off);
    uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep1_off);
    uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep1_off);
    uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep1_off);

    st_vol_u4(push1 + p2p_off, vs);
    st_vol_u4(push2 + p2p_off, vs);
    st_vol_u4(push3 + p2p_off, vs);

    // Overlapped gate poll on CTA 0 during Stage-2 NVLink transit (zero critical path!)
    if (k_half == 0 && my_gate && tid < M_FIXED) {
      const uint32_t offg = 32u * (uint32_t)M_FIXED + (uint32_t)tid;
      uint4* gpoll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep0_off);
      uint4* gpoll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep0_off);
      uint4* gpoll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep0_off);
      uint4 g1, g2, g3;
      while (true) {
        g1 = ld_vol_u4(gpoll1 + offg);
        g2 = ld_vol_u4(gpoll2 + offg);
        g3 = ld_vol_u4(gpoll3 + offg);
        if (!has_pos_zero_u4(g1) && !has_pos_zero_u4(g2) && !has_pos_zero_u4(g3)) break;
      }
      st_vol_u4(gpoll1 + offg, z4);
      st_vol_u4(gpoll2 + offg, z4);
      st_vol_u4(gpoll3 + offg, z4);
      out_gate_r[tid] = gate_extract_nospill(my_vg, g1, g2, g3, rank);
    }

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + p2p_off);
      v2 = ld_vol_u4(poll2 + p2p_off);
      v3 = ld_vol_u4(poll3 + p2p_off);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + p2p_off, z4);
    st_vol_u4(poll2 + p2p_off, z4);
    st_vol_u4(poll3 + p2p_off, z4);

    reinterpret_cast<uint4*>(out_mixed)[out_off] = add4_u4_nospill(my_o, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[bid] = ep2;
    d_hc_gen[bid] = gen + 1u;
  }
}

// ============================================================================
// Wave 4C / Round 2: Specialized Zero-Fence M-Split Single-Launch 64-CTA
// Fused Branch-HC down_gate + up_mul for M=9..64 (M_HALF in {8, 16, 32}):
//   - Stage 1: 64 CTAs = 32 N-tiles (8 cols) x 2 M-halves (<= M_HALF rows).
//     ALL 8 warps active (MW1 M-warps x KW1 K-warps). ZERO global K-split,
//     ZERO d_hc_kpart, ZERO __threadfence() before NVLink push!
//     ALL 64 CTAs push directly to 3 NV2 peers in parallel & preload 16 KB w_up_r!
//   - Stage 2: 64 CTAs x 32 cols. ALL 8 warps active (MW2 M-warps x KW2 K-warps).
//     Single-shot sDown for M<=32 (1 __syncthreads()), streaming 2x128-K for M<=64.
// ============================================================================
template <int M_HALF>
__global__ void __launch_bounds__(256, 1)
nv2_branch_hc_down_up_hmma_msplit_push_ar_kernel(
    const __half* __restrict__ x_norm_r,
    const __half* __restrict__ w_down_gate_r,
    const __half* __restrict__ w_up_r,
    __half* __restrict__ out_mixed,
    float* __restrict__ out_gate_r,
    __half* __restrict__ d_hc_down_silu,
    uint32_t* __restrict__ d_hc_s1_done,
    uint32_t* __restrict__ d_hc_gen,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M,
    bool do_gate) {
  constexpr int H = 2048;
  constexpr int D = 256;
  constexpr int kHU4 = 256;
  constexpr int M_MAX = M_HALF * 2;
  constexpr int MW1 = M_HALF / 8;     // 1, 2, 4
  constexpr int KW1 = 8 / MW1;        // 8, 4, 2
  constexpr int kKTile = (M_HALF == 8) ? 512 : 256;
  constexpr int kKPad = kKTile + 8;
  constexpr int kNumTiles = H / kKTile;        // 4, 8, 8
  constexpr int kKTileU4 = kKTile >> 3;        // 64, 32, 32
  constexpr int kKPerWarp = kKTile / KW1;      // 64, 64, 128
  constexpr int kKPerQP = kKPerWarp / 4;       // 16, 16, 32
  constexpr int MW2 = M_MAX / 8;               // 2, 4, 8
  constexpr int KW2 = 8 / MW2;                 // 4, 2, 1
  constexpr int kUpPad = 264;
  constexpr int kDnPad = (M_HALF == 32) ? 136 : 264;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int c_u4 = bid & 31;
  const int m_half = bid >> 5;
  const int m_start = m_half * M_HALF;
  const int m_rem = M - m_start;
  const int m_cnt = (m_rem > M_HALF) ? M_HALF : ((m_rem > 0) ? m_rem : 0);
  const bool my_gate = (c_u4 == 0 && do_gate && out_gate_r != nullptr);

  const uint32_t ep0 = d_epoch[bid];
  const uint32_t ep1 = (ep0 + 1u == (uint32_t)kPushEpochs) ? 0u : (ep0 + 1u);
  const uint32_t ep2 = (ep1 + 1u == (uint32_t)kPushEpochs) ? 0u : (ep1 + 1u);
  const uint32_t gen = d_hc_gen[bid];
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  union SmemDUMS {
    struct {
      __half sX[2][M_HALF * kKPad];
      __half sW[2][8 * kKPad];
      __half sWg[8 * kKPad];
    } st1;
    struct {
      float sRed[KW1][M_HALF][8];
      float sRedG[KW1][M_HALF][8];
    } rd1;
    struct {
      __half sWup[32 * kUpPad];
      __half sDown[M_MAX * kDnPad];
    } st2;
    struct {
      float sOutK[KW2][M_MAX][32];
    } ep;
  };
  __shared__ SmemDUMS smem;

  const int lr0 = tid >> 5;
  const int lc0_u4 = tid & 31;
  const uint4* w_base = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(c_u4 * 8 + lr0) * H) + lc0_u4;
  const uint4* wg_base = reinterpret_cast<const uint4*>(
      w_down_gate_r + (size_t)(256 + lr0) * H) + lc0_u4;

  if constexpr (M_HALF == 8) {
    const int mr = m_start + lr0;
    const uint4* xp = reinterpret_cast<const uint4*>(
        x_norm_r + (size_t)(lr0 < m_cnt ? mr : 0) * H) + lc0_u4;
    *reinterpret_cast<uint4*>(smem.st1.sX[0] + lr0 * kKPad + lc0_u4 * 8) =
        (lr0 < m_cnt) ? __ldg(xp) : z4;
    *reinterpret_cast<uint4*>(smem.st1.sX[0] + lr0 * kKPad + (lc0_u4 + 32) * 8) =
        (lr0 < m_cnt) ? __ldg(xp + 32) : z4;
    *reinterpret_cast<uint4*>(smem.st1.sW[0] + lr0 * kKPad + lc0_u4 * 8) = __ldcs(w_base);
    *reinterpret_cast<uint4*>(smem.st1.sW[0] + lr0 * kKPad + (lc0_u4 + 32) * 8) = __ldcs(w_base + 32);
    if (my_gate) {
      *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + lc0_u4 * 8) = __ldcs(wg_base);
      *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + (lc0_u4 + 32) * 8) = __ldcs(wg_base + 32);
    }
  } else {
    constexpr int kXRowsPerThr = M_HALF / 8;
#pragma unroll
    for (int it = 0; it < kXRowsPerThr; ++it) {
      const int rl = lr0 + it * 8;
      const int mr = m_start + rl;
      *reinterpret_cast<uint4*>(smem.st1.sX[0] + rl * kKPad + lc0_u4 * 8) =
          (rl < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(x_norm_r + (size_t)mr * H) + lc0_u4) : z4;
    }
    *reinterpret_cast<uint4*>(smem.st1.sW[0] + lr0 * kKPad + lc0_u4 * 8) = __ldcs(w_base);
    if (my_gate) {
      *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + lc0_u4 * 8) = __ldcs(wg_base);
    }
  }
  __syncthreads();

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int mw1 = warp % MW1;
  const int kw1 = warp / MW1;
  const int k_warp_qp = kw1 * kKPerWarp + qp * kKPerQP;
  const bool w1_active = (mw1 * 8 < m_cnt);

#pragma unroll
  for (int kt = 0; kt < kNumTiles; ++kt) {
    const int st = kt & 1;
    const int nst = st ^ 1;
    uint4 rX0, rX1, rX2, rX3, rW0, rW1, rWg0, rWg1;
    if (kt + 1 < kNumTiles) {
      const int ko = (kt + 1) * kKTileU4;
      if constexpr (M_HALF == 8) {
        const int mr = m_start + lr0;
        const uint4* xp = reinterpret_cast<const uint4*>(
            x_norm_r + (size_t)(lr0 < m_cnt ? mr : 0) * H) + ko + lc0_u4;
        rX0 = (lr0 < m_cnt) ? __ldg(xp) : z4;
        rX1 = (lr0 < m_cnt) ? __ldg(xp + 32) : z4;
        rW0 = __ldcs(w_base + ko);
        rW1 = __ldcs(w_base + ko + 32);
        if (my_gate) {
          rWg0 = __ldcs(wg_base + ko);
          rWg1 = __ldcs(wg_base + ko + 32);
        }
      } else {
        const int r0 = lr0, r1 = lr0 + 8;
        rX0 = (r0 < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(x_norm_r + (size_t)(m_start + r0) * H) + ko + lc0_u4) : z4;
        rX1 = (r1 < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(x_norm_r + (size_t)(m_start + r1) * H) + ko + lc0_u4) : z4;
        if constexpr (M_HALF == 32) {
          const int r2 = lr0 + 16, r3 = lr0 + 24;
          rX2 = (r2 < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(x_norm_r + (size_t)(m_start + r2) * H) + ko + lc0_u4) : z4;
          rX3 = (r3 < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(x_norm_r + (size_t)(m_start + r3) * H) + ko + lc0_u4) : z4;
        }
        rW0 = __ldcs(w_base + ko);
        if (my_gate) rWg0 = __ldcs(wg_base + ko);
      }
    }

    if (w1_active) {
      const __half* ax = smem.st1.sX[st] + (mw1 * 8 + r) * kKPad + k_warp_qp;
      const __half* bx = smem.st1.sW[st] + r * kKPad + k_warp_qp;
      const __half* bg = smem.st1.sWg + r * kKPad + k_warp_qp;
#pragma unroll
      for (int kk = 0; kk < kKPerQP; kk += 8) {
        const uint4 a01 = *reinterpret_cast<const uint4*>(ax + kk);
        const uint4 b01 = *reinterpret_cast<const uint4*>(bx + kk);
        SM70_NV2_MMA_8N8K4(c, a01.x, a01.y, b01.x, b01.y);
        SM70_NV2_MMA_8N8K4(c, a01.z, a01.w, b01.z, b01.w);
        if (my_gate) {
          const uint4 g01 = *reinterpret_cast<const uint4*>(bg + kk);
          SM70_NV2_MMA_8N8K4(cg, a01.x, a01.y, g01.x, g01.y);
          SM70_NV2_MMA_8N8K4(cg, a01.z, a01.w, g01.z, g01.w);
        }
      }
    }

    if (kt + 1 < kNumTiles) {
      if constexpr (M_HALF == 8) {
        *reinterpret_cast<uint4*>(smem.st1.sX[nst] + lr0 * kKPad + lc0_u4 * 8) = rX0;
        *reinterpret_cast<uint4*>(smem.st1.sX[nst] + lr0 * kKPad + (lc0_u4 + 32) * 8) = rX1;
        *reinterpret_cast<uint4*>(smem.st1.sW[nst] + lr0 * kKPad + lc0_u4 * 8) = rW0;
        *reinterpret_cast<uint4*>(smem.st1.sW[nst] + lr0 * kKPad + (lc0_u4 + 32) * 8) = rW1;
        __syncthreads();
        if (my_gate) {
          *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + lc0_u4 * 8) = rWg0;
          *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + (lc0_u4 + 32) * 8) = rWg1;
          __syncthreads();
        }
      } else {
        *reinterpret_cast<uint4*>(smem.st1.sX[nst] + (lr0)     * kKPad + lc0_u4 * 8) = rX0;
        *reinterpret_cast<uint4*>(smem.st1.sX[nst] + (lr0 + 8) * kKPad + lc0_u4 * 8) = rX1;
        if constexpr (M_HALF == 32) {
          *reinterpret_cast<uint4*>(smem.st1.sX[nst] + (lr0 + 16) * kKPad + lc0_u4 * 8) = rX2;
          *reinterpret_cast<uint4*>(smem.st1.sX[nst] + (lr0 + 24) * kKPad + lc0_u4 * 8) = rX3;
        }
        *reinterpret_cast<uint4*>(smem.st1.sW[nst] + lr0 * kKPad + lc0_u4 * 8) = rW0;
        __syncthreads();
        if (my_gate) {
          *reinterpret_cast<uint4*>(smem.st1.sWg + lr0 * kKPad + lc0_u4 * 8) = rWg0;
          __syncthreads();
        }
      }
    }
  }

  if (w1_active) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[i] += __shfl_xor_sync(0xffffffffu, c[i], 4);
      c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8);
    }
    if (my_gate) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 4);
        cg[i] += __shfl_xor_sync(0xffffffffu, cg[i], 8);
      }
    }
  }
  __syncthreads();

  const int hi16 = (lane >> 4) & 1;
  const int lr_a = (lane & 1) + (hi16 ? 4 : 0);
  const int lr_b = lr_a + 2;
  const int lc_a = ((lane >> 1) & 1) << 1;

  if (w1_active && qp == 0) {
    const int ml0 = mw1 * 8 + lr_a;
    const int ml1 = mw1 * 8 + lr_b;
    if (ml0 < m_cnt) {
      smem.rd1.sRed[kw1][ml0][lc_a]     = c[0]; smem.rd1.sRed[kw1][ml0][lc_a + 1] = c[1];
      smem.rd1.sRed[kw1][ml0][lc_a + 4] = c[4]; smem.rd1.sRed[kw1][ml0][lc_a + 5] = c[5];
    }
    if (ml1 < m_cnt) {
      smem.rd1.sRed[kw1][ml1][lc_a]     = c[2]; smem.rd1.sRed[kw1][ml1][lc_a + 1] = c[3];
      smem.rd1.sRed[kw1][ml1][lc_a + 4] = c[6]; smem.rd1.sRed[kw1][ml1][lc_a + 5] = c[7];
    }
    if (my_gate) {
      if (ml0 < m_cnt) {
        smem.rd1.sRedG[kw1][ml0][lc_a]     = cg[0]; smem.rd1.sRedG[kw1][ml0][lc_a + 1] = cg[1];
        smem.rd1.sRedG[kw1][ml0][lc_a + 4] = cg[4]; smem.rd1.sRedG[kw1][ml0][lc_a + 5] = cg[5];
      }
      if (ml1 < m_cnt) {
        smem.rd1.sRedG[kw1][ml1][lc_a]     = cg[2]; smem.rd1.sRedG[kw1][ml1][lc_a + 1] = cg[3];
        smem.rd1.sRedG[kw1][ml1][lc_a + 4] = cg[6]; smem.rd1.sRedG[kw1][ml1][lc_a + 5] = cg[7];
      }
    }
  }
  __syncthreads();

  const size_t ep0_off = (size_t)ep0 * kNumGPU * kPushRankBytes;
  uint4 my_v = z4;
  uint4 my_vg = z4;
  if (tid < m_cnt) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll
    for (int kw = 0; kw < KW1; ++kw) {
      a0 += smem.rd1.sRed[kw][tid][0]; a1 += smem.rd1.sRed[kw][tid][1];
      a2 += smem.rd1.sRed[kw][tid][2]; a3 += smem.rd1.sRed[kw][tid][3];
      a4 += smem.rd1.sRed[kw][tid][4]; a5 += smem.rd1.sRed[kw][tid][5];
      a6 += smem.rd1.sRed[kw][tid][6]; a7 += smem.rd1.sRed[kw][tid][7];
    }
    my_v = make_uint4(
        h2_to_u32(__floats2half2_rn(a0, a1)),
        h2_to_u32(__floats2half2_rn(a2, a3)),
        h2_to_u32(__floats2half2_rn(a4, a5)),
        h2_to_u32(__floats2half2_rn(a6, a7)));
    const uint4 vs = clear_pos_zero_u4(my_v);
    const uint32_t off0 = (uint32_t)c_u4 * (uint32_t)M + (uint32_t)(m_start + tid);
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + ep0_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + ep0_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + ep0_off);
    st_vol_u4(push1 + off0, vs);
    st_vol_u4(push2 + off0, vs);
    st_vol_u4(push3 + off0, vs);

    if (my_gate) {
      float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
#pragma unroll
      for (int kw = 0; kw < KW1; ++kw) {
        g0 += smem.rd1.sRedG[kw][tid][0]; g1 += smem.rd1.sRedG[kw][tid][1];
        g2 += smem.rd1.sRedG[kw][tid][2]; g3 += smem.rd1.sRedG[kw][tid][3];
        g4 += smem.rd1.sRedG[kw][tid][4]; g5 += smem.rd1.sRedG[kw][tid][5];
        g6 += smem.rd1.sRedG[kw][tid][6]; g7 += smem.rd1.sRedG[kw][tid][7];
      }
      my_vg = make_uint4(
          h2_to_u32(__floats2half2_rn(g0, g1)),
          h2_to_u32(__floats2half2_rn(g2, g3)),
          h2_to_u32(__floats2half2_rn(g4, g5)),
          h2_to_u32(__floats2half2_rn(g6, g7)));
      const uint4 vsg = clear_pos_zero_u4(my_vg);
      const uint32_t offg = 32u * (uint32_t)M + (uint32_t)(m_start + tid);
      st_vol_u4(push1 + offg, vsg);
      st_vol_u4(push2 + offg, vsg);
      st_vol_u4(push3 + offg, vsg);
    }
  }
  __syncthreads();

  const int row_base = bid * 32;
  const uint4* wup_base = reinterpret_cast<const uint4*>(w_up_r + (size_t)row_base * D);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int wr = idx >> 5;
    const int wc = idx & 31;
    *reinterpret_cast<uint4*>(smem.st2.sWup + wr * kUpPad + wc * 8) = __ldcs(wup_base + idx);
  }

  if (tid < m_cnt) {
    const uint32_t off0 = (uint32_t)c_u4 * (uint32_t)M + (uint32_t)(m_start + tid);
    uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep0_off);
    uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep0_off);
    uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep0_off);
    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + off0);
      v2 = ld_vol_u4(poll2 + off0);
      v3 = ld_vol_u4(poll3 + off0);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + off0, z4);
    st_vol_u4(poll2 + off0, z4);
    st_vol_u4(poll3 + off0, z4);
    reinterpret_cast<uint4*>(d_hc_down_silu + (size_t)(m_start + tid) * D)[c_u4] =
        silu_div4_u4_nospill(my_v, v1, v2, v3);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    atomicAdd(d_hc_s1_done, 1u);
    const uint32_t target = gen * 64u;
    while ((int32_t)(ld_vol_u32(d_hc_s1_done) - target) < 0) {}
  }
  __syncthreads();

  float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int mw2 = warp % MW2;
  const int kw2 = warp / MW2;
  const bool w2_active = (mw2 * 8 < M);
  const int w_srow = qp * 8 + r;
  const uint4* dn_u4 = reinterpret_cast<const uint4*>(d_hc_down_silu);

  if constexpr (M_HALF < 32) {
    constexpr int kRowsPerThr = M_MAX / 8;
#pragma unroll
    for (int it = 0; it < kRowsPerThr; ++it) {
      const int mr = lr0 + it * 8;
      *reinterpret_cast<uint4*>(smem.st2.sDown + mr * kDnPad + lc0_u4 * 8) =
          (mr < M) ? ld_cg_u4(dn_u4 + mr * 32 + lc0_u4) : z4;
    }
    __syncthreads();

    if (w2_active) {
      constexpr int kStepK = D / KW2;
      const int k0 = kw2 * kStepK;
      const __half* ax = smem.st2.sDown + (mw2 * 8 + r) * kDnPad + k0;
      const __half* bx = smem.st2.sWup + w_srow * kUpPad + k0;
#pragma unroll
      for (int kk = 0; kk < kStepK; kk += 8) {
        const uint4 a01 = *reinterpret_cast<const uint4*>(ax + kk);
        const uint4 b01 = *reinterpret_cast<const uint4*>(bx + kk);
        SM70_NV2_MMA_8N8K4(u, a01.x, a01.y, b01.x, b01.y);
        SM70_NV2_MMA_8N8K4(u, a01.z, a01.w, b01.z, b01.w);
      }
    }
    __syncthreads();
  } else {
    const int x_r0 = tid >> 4;
    const int x_c_u4 = tid & 15;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int mr = x_r0 + it * 16;
        *reinterpret_cast<uint4*>(smem.st2.sDown + mr * kDnPad + x_c_u4 * 8) =
            (mr < M) ? ld_cg_u4(dn_u4 + mr * 32 + kh * 16 + x_c_u4) : z4;
      }
      __syncthreads();
      if (w2_active) {
        const __half* ax = smem.st2.sDown + (mw2 * 8 + r) * kDnPad;
        const __half* bx = smem.st2.sWup + w_srow * kUpPad + kh * 128;
#pragma unroll
        for (int kk = 0; kk < 128; kk += 8) {
          const uint4 a01 = *reinterpret_cast<const uint4*>(ax + kk);
          const uint4 b01 = *reinterpret_cast<const uint4*>(bx + kk);
          SM70_NV2_MMA_8N8K4(u, a01.x, a01.y, b01.x, b01.y);
          SM70_NV2_MMA_8N8K4(u, a01.z, a01.w, b01.z, b01.w);
        }
      }
      __syncthreads();
    }
  }

  if (w2_active) {
    const int c0 = qp * 8 + lc_a;
    const int m0_w = mw2 * 8 + lr_a;
    const int m1_w = mw2 * 8 + lr_b;
    if (m0_w < M) {
      smem.ep.sOutK[kw2][m0_w][c0]     = u[0]; smem.ep.sOutK[kw2][m0_w][c0 + 1] = u[1];
      smem.ep.sOutK[kw2][m0_w][c0 + 4] = u[4]; smem.ep.sOutK[kw2][m0_w][c0 + 5] = u[5];
    }
    if (m1_w < M) {
      smem.ep.sOutK[kw2][m1_w][c0]     = u[2]; smem.ep.sOutK[kw2][m1_w][c0 + 1] = u[3];
      smem.ep.sOutK[kw2][m1_w][c0 + 4] = u[6]; smem.ep.sOutK[kw2][m1_w][c0 + 5] = u[7];
    }
  }
  __syncthreads();

  if (tid < M * 4) {
    const int m = tid >> 2;
    const int g = tid & 3;
    const uint32_t out_off = (uint32_t)m * kHU4 + (uint32_t)(bid * 4 + g);
    const uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(x_norm_r) + out_off);
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;
    const int col0 = g * 8;
#pragma unroll
    for (int kw = 0; kw < KW2; ++kw) {
      const float* up_p = &smem.ep.sOutK[kw][m][col0];
      o0 += up_p[0]; o1 += up_p[1]; o2 += up_p[2]; o3 += up_p[3];
      o4 += up_p[4]; o5 += up_p[5]; o6 += up_p[6]; o7 += up_p[7];
    }
    const uint4 my_o = make_uint4(
        sigmul_h2(o0, o1, x_u4.x),
        sigmul_h2(o2, o3, x_u4.y),
        sigmul_h2(o4, o5, x_u4.z),
        sigmul_h2(o6, o7, x_u4.w));

    const uint4 vs = clear_pos_zero_u4(my_o);
    const size_t ep1_off = (size_t)ep1 * kNumGPU * kPushRankBytes;
    const uint32_t p2p_off = (uint32_t)bid * (uint32_t)(M * 4) + (uint32_t)tid;
    uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + ep1_off);
    uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + ep1_off);
    uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + ep1_off);
    uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep1_off);
    uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep1_off);
    uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep1_off);

    st_vol_u4(push1 + p2p_off, vs);
    st_vol_u4(push2 + p2p_off, vs);
    st_vol_u4(push3 + p2p_off, vs);

    if (my_gate && tid < m_cnt) {
      const uint32_t offg = 32u * (uint32_t)M + (uint32_t)(m_start + tid);
      uint4* gpoll1 = reinterpret_cast<uint4*>(ptrs.poll1 + ep0_off);
      uint4* gpoll2 = reinterpret_cast<uint4*>(ptrs.poll2 + ep0_off);
      uint4* gpoll3 = reinterpret_cast<uint4*>(ptrs.poll3 + ep0_off);
      uint4 g1, g2, g3;
      while (true) {
        g1 = ld_vol_u4(gpoll1 + offg);
        g2 = ld_vol_u4(gpoll2 + offg);
        g3 = ld_vol_u4(gpoll3 + offg);
        if (!has_pos_zero_u4(g1) && !has_pos_zero_u4(g2) && !has_pos_zero_u4(g3)) break;
      }
      st_vol_u4(gpoll1 + offg, z4);
      st_vol_u4(gpoll2 + offg, z4);
      st_vol_u4(gpoll3 + offg, z4);
      out_gate_r[m_start + tid] = gate_extract_nospill(my_vg, g1, g2, g3, rank);
    }

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + p2p_off);
      v2 = ld_vol_u4(poll2 + p2p_off);
      v3 = ld_vol_u4(poll3 + p2p_off);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + p2p_off, z4);
    st_vol_u4(poll2 + p2p_off, z4);
    st_vol_u4(poll3 + p2p_off, z4);
    reinterpret_cast<uint4*>(out_mixed)[out_off] = add4_u4_nospill(my_o, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[bid] = ep2;
    d_hc_gen[bid] = gen + 1u;
  }
}
template <int H>
__global__ void __launch_bounds__(H / 8, 2)
nv2_branch_hc_sig_mul_push_ar_kernel(
    const __half* __restrict__ up_r,       // [M, H]
    const __half* __restrict__ x_norm_r,   // [M, H]
    __half* __restrict__ out_mixed,        // [M, H]
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M) {
  constexpr int kHU4 = H >> 3;
  const int tid = threadIdx.x;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  auto eval_pv = [&](uint32_t offset) -> uint4 {
    const uint4 u_raw = reinterpret_cast<const uint4*>(up_r)[offset];
    const uint4 x_raw = reinterpret_cast<const uint4*>(x_norm_r)[offset];
    const __half2* hu = reinterpret_cast<const __half2*>(&u_raw);
    const __half2* hx = reinterpret_cast<const __half2*>(&x_raw);
    uint4 pv;
    __half2* hp = reinterpret_cast<__half2*>(&pv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fu = __half22float2(hu[j]);
      float2 fx = __half22float2(hx[j]);
      float y0 = (1.0f / (1.0f + __expf(-fu.x))) * fx.x * 0.25f;
      float y1 = (1.0f / (1.0f + __expf(-fu.y))) * fx.y * 0.25f;
      hp[j] = __floats2half2_rn(y0, y1);
    }
    return pv;
  };

  if (M <= kPushCTAs) {
    if ((int)blockIdx.x < M) {
      const uint32_t offset = (uint32_t)blockIdx.x * (uint32_t)kHU4 + (uint32_t)tid;
      const uint4 pv_raw = eval_pv(offset);
      push3_only(push_p, rank, offset, clear_pos_zero_u4(pv_raw));
      uint4 v0, v1, v2, v3;
      poll3_clear3_canonical(poll_p, rank, offset, pv_raw, v0, v1, v2, v3);
      reinterpret_cast<uint4*>(out_mixed)[offset] = add_4_f16_u4_fp32(v0, v1, v2, v3);
    }
  } else {
    for (int m = blockIdx.x; m < M; m += kPushCTAs) {
      const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
      const uint4 pv = clear_pos_zero_u4(eval_pv(offset));
#pragma unroll
      for (int p = 0; p < kNumGPU; ++p) {
        st_vol_u4(push_p[p] + offset, pv);
      }
    }
    for (int m = blockIdx.x; m < M; m += kPushCTAs) {
      const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
      uint4 v0, v1, v2, v3;
      while (true) {
        v0 = ld_vol_u4(poll_p[0] + offset);
        v1 = ld_vol_u4(poll_p[1] + offset);
        v2 = ld_vol_u4(poll_p[2] + offset);
        v3 = ld_vol_u4(poll_p[3] + offset);
        if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
            !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
          break;
        }
      }
      st_vol_u4(poll_p[0] + offset, z4);
      st_vol_u4(poll_p[1] + offset, z4);
      st_vol_u4(poll_p[2] + offset, z4);
      st_vol_u4(poll_p[3] + offset, z4);
      reinterpret_cast<uint4*>(out_mixed)[offset] = add_4_f16_u4_fp32(v0, v1, v2, v3);
    }
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 11. FUSED Branch Gather [M, H]/rank -> hc_hidden_states [M, 4*H]
//     Constant kPushCTAs = 32, Block = H/8. Used ONCE at end of final layer.
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 8, 2)
nv2_branch_gather_kernel(
    const __half* __restrict__ res_r,     // [M, H]
    __half* __restrict__ out_full,        // [M, 4*H]
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M) {
  constexpr int kHU4 = H >> 3;
  const int tid = threadIdx.x;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 v = clear_pos_zero_u4(reinterpret_cast<const uint4*>(res_r)[offset]);
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) {
      st_vol_u4(push_p[p] + offset, v);
    }
  }

  uint4* dst = reinterpret_cast<uint4*>(out_full);
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
        break;
      }
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);
    const uint32_t row_base = (uint32_t)m * (4u * (uint32_t)kHU4) + (uint32_t)tid;
    dst[row_base + 0u] = v0;
    dst[row_base + (uint32_t)kHU4] = v1;
    dst[row_base + 2u * (uint32_t)kHU4] = v2;
    dst[row_base + 3u * (uint32_t)kHU4] = v3;
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 11b. FUSED Branch Mean [M, H]/rank -> out_mean [M, H] = 0.25 * sum_r(res_r)
//      Replaces branch_gather_f16([M, 4*H]) + .unflatten().mean(dim=-2) for
//      DFlash2 target hidden capture (4x less HBM write + 0 extra mean kernel).
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 8, 2)
nv2_branch_mean_kernel(
    const __half* __restrict__ res_r,     // [M, H]
    __half* __restrict__ out_mean,        // [M, H]
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M) {
  constexpr int kHU4 = H >> 3;
  const int tid = threadIdx.x;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 v = clear_pos_zero_u4(reinterpret_cast<const uint4*>(res_r)[offset]);
#pragma unroll
    for (int p = 0; p < kNumGPU; ++p) {
      st_vol_u4(push_p[p] + offset, v);
    }
  }

  uint4* dst = reinterpret_cast<uint4*>(out_mean);
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    uint4 v0, v1, v2, v3;
    while (true) {
      v0 = ld_vol_u4(poll_p[0] + offset);
      v1 = ld_vol_u4(poll_p[1] + offset);
      v2 = ld_vol_u4(poll_p[2] + offset);
      v3 = ld_vol_u4(poll_p[3] + offset);
      if (!has_pos_zero_u4(v0) && !has_pos_zero_u4(v1) &&
          !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) {
        break;
      }
    }
    st_vol_u4(poll_p[0] + offset, z4);
    st_vol_u4(poll_p[1] + offset, z4);
    st_vol_u4(poll_p[2] + offset, z4);
    st_vol_u4(poll_p[3] + offset, z4);
    dst[offset] = add_4_f16_u4_fp32_mean(v0, v1, v2, v3);
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 12. FUSED Prefill Weight AllGather for Branch-Sharded HC:
//     w_down_r [D, H] -> out_w_down [D, 4*H] (zero-transpose col gather!)
//     w_up_r   [H, D] -> out_w_up   [4*H, D] (row gather!)
// ============================================================================
template <int H, int D>
__global__ void __launch_bounds__(256, 2)
nv2_all_gather_hc_weights_kernel(
    const __half* __restrict__ w_down_r,
    const __half* __restrict__ w_up_r,
    __half* __restrict__ out_w_down,
    __half* __restrict__ out_w_up,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank) {
  constexpr uint32_t kHU4 = (uint32_t)(H >> 3);
  constexpr uint32_t kMatU4 = (uint32_t)D * kHU4;
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % (uint32_t)kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;

  const uint4* src_d = reinterpret_cast<const uint4*>(w_down_r);
  const uint4* src_u = reinterpret_cast<const uint4*>(w_up_r);
  uint4* local_buf = reinterpret_cast<uint4*>(ptrs.data[rank] + slot_off);
  for (uint32_t i = tid; i < kMatU4; i += stride) {
    st_vol_u4(local_buf + i, src_d[i]);
    st_vol_u4(local_buf + kMatU4 + i, src_u[i]);
  }

  grid_p2p_barrier(ptrs, rank, step);

  uint4* dst_d = reinterpret_cast<uint4*>(out_w_down);
  uint4* dst_u = reinterpret_cast<uint4*>(out_w_up);
  const uint4* peer_buf[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    peer_buf[p] = reinterpret_cast<const uint4*>(ptrs.data[p] + slot_off);
  }
  for (uint32_t i = tid; i < kMatU4; i += stride) {
    const uint32_t row = i / kHU4;
    const uint32_t col = i - row * kHU4;
    const uint32_t d_base = row * (4u * kHU4) + col;
#pragma unroll
    for (int d = 0; d < kNumGPU; ++d) {
      const int p = (rank + d) & 3;
      const uint4 vd = (p == rank) ? src_d[i] : ld_vol_u4(peer_buf[p] + i);
      const uint4 vu = (p == rank) ? src_u[i] : ld_vol_u4(peer_buf[p] + kMatU4 + i);
      dst_d[d_base + (uint32_t)p * kHU4] = vd;
      dst_u[(uint32_t)p * kMatU4 + i] = vu;
    }
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

// ============================================================================
// IPC Setup & Host Launchers
// ============================================================================

// ============================================================================
// 14. FUSED MoE Top-K Sum + Shared Expert Add + 3-Peer Pull ReduceScatter:
//     down_out   : [M, topk, H] FP16 (H divisible by 8)
//     shared_out : [M, H] FP16 (optional, may be nullptr)
//     out_local  : [M/4, H] FP16
// ============================================================================
__global__ void __launch_bounds__(512, 2)
nv2_moe_sum_add_reduce_scatter_f16_kernel(
    const __half* __restrict__ down_out,
    const __half* __restrict__ shared_out,
    const __half* __restrict__ shared_gate,
    __half* __restrict__ out_local,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t M,
    uint32_t topk,
    uint32_t H_u4) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % (uint32_t)kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kPullCTAs * 512u;
  const uint32_t total_u4 = M * H_u4;

  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_out);
  const uint4* shared_u4 = reinterpret_cast<const uint4*>(shared_out);
  const uint32_t shard_u4 = total_u4 >> 2;
  uint4* peer_dst[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    peer_dst[p] = reinterpret_cast<uint4*>(ptrs.data[p] + slot_off) + (size_t)rank * shard_u4;
  }

  // Fast path when topk == 1 (already reduced MoE output + optional shared_out):
  // Push all 3 remote peers simultaneously (saturates all 3x 50GB/s NVLink links!)
  // and keep self shard local (zero HBM roundtrip for self!).
  if (topk == 1u) {
    const int p1 = (rank + 1) & 3;
    const int p2 = (rank + 2) & 3;
    const int p3 = (rank + 3) & 3;
    const uint32_t b1 = (uint32_t)p1 * shard_u4;
    const uint32_t b2 = (uint32_t)p2 * shard_u4;
    const uint32_t b3 = (uint32_t)p3 * shard_u4;
    uint4* dst1 = peer_dst[p1];
    uint4* dst2 = peer_dst[p2];
    uint4* dst3 = peer_dst[p3];

    const bool h256_k1 = (H_u4 == 256u);
    auto add2_u4_g = [&](uint32_t idx) -> uint4 {
      uint4 a = __ldg(down_u4 + idx);
      uint4 b = __ldg(shared_u4 + idx);
      float sg = 1.0f;
      if (shared_gate != nullptr) {
        const uint32_t row = h256_k1 ? (idx >> 8) : (idx / H_u4);
        sg = __half2float(__ldg(shared_gate + row));
      }
      const __half2* ha = reinterpret_cast<const __half2*>(&a);
      const __half2* hb = reinterpret_cast<const __half2*>(&b);
      uint4 r;
      __half2* hr = reinterpret_cast<__half2*>(&r);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fa = __half22float2(ha[j]);
        float2 fb = __half22float2(hb[j]);
        hr[j] = __floats2half2_rn(fmaf(sg, fb.x, fa.x), fmaf(sg, fb.y, fa.y));
      }
      return r;
    };

    if (shared_u4 != nullptr) {
      for (uint32_t li = tid; li < shard_u4; li += stride) {
        dst1[li] = add2_u4_g(b1 + li);
        dst2[li] = add2_u4_g(b2 + li);
        dst3[li] = add2_u4_g(b3 + li);
      }
    } else {
      for (uint32_t li = tid; li < shard_u4; li += stride) {
        dst1[li] = __ldg(down_u4 + b1 + li);
        dst2[li] = __ldg(down_u4 + b2 + li);
        dst3[li] = __ldg(down_u4 + b3 + li);
      }
    }

    grid_p2p_barrier(ptrs, rank, step);

    const uint32_t b0 = (uint32_t)rank * shard_u4;
    const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
    const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
    const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
    uint4* dst = reinterpret_cast<uint4*>(out_local);
    if (shared_u4 != nullptr) {
      for (uint32_t li = tid; li < shard_u4; li += stride) {
        uint4 v0 = add2_u4_g(b0 + li);
        dst[li] = add_4_f16_u4(v0, s1[li], s2[li], s3[li]);
      }
    } else {
      for (uint32_t li = tid; li < shard_u4; li += stride) {
        dst[li] = add_4_f16_u4(__ldg(down_u4 + b0 + li), s1[li], s2[li], s3[li]);
      }
    }
    if (threadIdx.x == 0) {
      d_step[blockIdx.x] = step + 1u;
    }
    return;
  }

  // Simultaneous 3-peer push + local-self fast path (saturates all 3x NVLink links & skips self HBM bounce!)
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint32_t b0 = (uint32_t)rank * shard_u4;
  const uint32_t b1 = (uint32_t)p1 * shard_u4;
  const uint32_t b2 = (uint32_t)p2 * shard_u4;
  const uint32_t b3 = (uint32_t)p3 * shard_u4;
  uint4* dst1 = peer_dst[p1];
  uint4* dst2 = peer_dst[p2];
  uint4* dst3 = peer_dst[p3];
  const bool h256 = (H_u4 == 256u);

  auto sum_topk_u4 = [&](uint32_t i) -> uint4 {
    const uint32_t row = h256 ? (i >> 8) : (i / H_u4);
    const uint32_t col = h256 ? (i & 255u) : (i - row * H_u4);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const size_t row_base = (size_t)row * topk * H_u4 + col;
    if (topk == 8u) {
      // Issue all 8 expert loads + optional shared_out/shared_gate in parallel!
      const uint4 d0 = __ldg(down_u4 + row_base + (size_t)0 * H_u4);
      const uint4 d1 = __ldg(down_u4 + row_base + (size_t)1 * H_u4);
      const uint4 d2 = __ldg(down_u4 + row_base + (size_t)2 * H_u4);
      const uint4 d3 = __ldg(down_u4 + row_base + (size_t)3 * H_u4);
      const uint4 d4 = __ldg(down_u4 + row_base + (size_t)4 * H_u4);
      const uint4 d5 = __ldg(down_u4 + row_base + (size_t)5 * H_u4);
      const uint4 d6 = __ldg(down_u4 + row_base + (size_t)6 * H_u4);
      const uint4 d7 = __ldg(down_u4 + row_base + (size_t)7 * H_u4);
      if (shared_u4 != nullptr) {
        const uint4 sv = __ldg(shared_u4 + i);
        const float sg = (shared_gate != nullptr) ? __half2float(__ldg(shared_gate + row)) : 1.0f;
        const __half2* sh = reinterpret_cast<const __half2*>(&sv);
        float2 a0 = __half22float2(sh[0]); float2 a1 = __half22float2(sh[1]);
        float2 a2 = __half22float2(sh[2]); float2 a3 = __half22float2(sh[3]);
        s0 = sg * a0.x; s1 = sg * a0.y; s2 = sg * a1.x; s3 = sg * a1.y;
        s4 = sg * a2.x; s5 = sg * a2.y; s6 = sg * a3.x; s7 = sg * a3.y;
      }
      const uint4 dv[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const __half2* dh = reinterpret_cast<const __half2*>(&dv[k]);
        float2 a0 = __half22float2(dh[0]); float2 a1 = __half22float2(dh[1]);
        float2 a2 = __half22float2(dh[2]); float2 a3 = __half22float2(dh[3]);
        s0 += a0.x; s1 += a0.y; s2 += a1.x; s3 += a1.y;
        s4 += a2.x; s5 += a2.y; s6 += a3.x; s7 += a3.y;
      }
    } else {
      if (shared_u4 != nullptr) {
        const uint4 sv = __ldg(shared_u4 + i);
        const float sg = (shared_gate != nullptr) ? __half2float(__ldg(shared_gate + row)) : 1.0f;
        const __half2* sh = reinterpret_cast<const __half2*>(&sv);
        float2 a0 = __half22float2(sh[0]); float2 a1 = __half22float2(sh[1]);
        float2 a2 = __half22float2(sh[2]); float2 a3 = __half22float2(sh[3]);
        s0 = sg * a0.x; s1 = sg * a0.y; s2 = sg * a1.x; s3 = sg * a1.y;
        s4 = sg * a2.x; s5 = sg * a2.y; s6 = sg * a3.x; s7 = sg * a3.y;
      }
      for (uint32_t k = 0; k < topk; ++k) {
        uint4 dv = __ldg(down_u4 + row_base + (size_t)k * H_u4);
        const __half2* dh = reinterpret_cast<const __half2*>(&dv);
        float2 a0 = __half22float2(dh[0]);
        float2 a1 = __half22float2(dh[1]);
        float2 a2 = __half22float2(dh[2]);
        float2 a3 = __half22float2(dh[3]);
        s0 += a0.x; s1 += a0.y; s2 += a1.x; s3 += a1.y;
        s4 += a2.x; s5 += a2.y; s6 += a3.x; s7 += a3.y;
      }
    }
    uint4 packed;
    __half2* ph = reinterpret_cast<__half2*>(&packed);
    ph[0] = __floats2half2_rn(s0, s1);
    ph[1] = __floats2half2_rn(s2, s3);
    ph[2] = __floats2half2_rn(s4, s5);
    ph[3] = __floats2half2_rn(s6, s7);
    return packed;
  };

  for (uint32_t li = tid; li < shard_u4; li += stride) {
    dst1[li] = sum_topk_u4(b1 + li);
    dst2[li] = sum_topk_u4(b2 + li);
    dst3[li] = sum_topk_u4(b3 + li);
  }

  grid_p2p_barrier(ptrs, rank, step);

  const uint4* s1_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
  const uint4* s2_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
  const uint4* s3_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
  uint4* dst = reinterpret_cast<uint4*>(out_local);

  for (uint32_t li = tid; li < shard_u4; li += stride) {
    const uint4 r0 = sum_topk_u4(b0 + li);
    const uint4 r1 = s1_p[li], r2 = s2_p[li], r3 = s3_p[li];
    uint4 v0, v1, v2, v3;
    if (rank == 0)      { v0 = r0; v1 = r1; v2 = r2; v3 = r3; }
    else if (rank == 1) { v0 = r3; v1 = r0; v2 = r1; v3 = r2; }
    else if (rank == 2) { v0 = r2; v1 = r3; v2 = r0; v3 = r1; }
    else                { v0 = r1; v1 = r2; v2 = r3; v3 = r0; }
    dst[li] = add_4_f16_u4(v0, v1, v2, v3);
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

// ============================================================================
// 14b. FUSED MoE Unpermute + Weighted Top-K Sum + Shared Expert Add + 3-Peer NV2 RS:
//      sorted_out   : [M * topk, H] FP16 (TurboMind sorted MoE output)
//      topk_weights : [M, topk] FP32
//      inv_perm_idx : [M, topk] int32 (maps (row, k) -> sorted_out row)
//      shared_out   : [M, H] FP16 (optional, may be nullptr)
//      out_local    : [M/4, H] FP16
// ============================================================================
__global__ void __launch_bounds__(512, 1)
nv2_moe_unpermute_add_reduce_scatter_f16_kernel(
    const __half* __restrict__ sorted_out,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ inv_perm_idx,
    const __half* __restrict__ shared_out,
    const __half* __restrict__ shared_gate,
    __half* __restrict__ out_local,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t M,
    uint32_t topk,
    uint32_t H_u4,
    int32_t max_sorted_rows) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % (uint32_t)kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kPullCTAs * 512u;
  const uint32_t total_u4 = M * H_u4;

  const uint4* sorted_u4 = reinterpret_cast<const uint4*>(sorted_out);
  const uint4* shared_u4 = reinterpret_cast<const uint4*>(shared_out);
  const uint32_t shard_u4 = total_u4 >> 2;
  uint4* peer_dst[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    peer_dst[p] = reinterpret_cast<uint4*>(ptrs.data[p] + slot_off) + (size_t)rank * shard_u4;
  }

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint32_t b0 = (uint32_t)rank * shard_u4;
  const uint32_t b1 = (uint32_t)p1 * shard_u4;
  const uint32_t b2 = (uint32_t)p2 * shard_u4;
  const uint32_t b3 = (uint32_t)p3 * shard_u4;
  uint4* dst1 = peer_dst[p1];
  uint4* dst2 = peer_dst[p2];
  uint4* dst3 = peer_dst[p3];
  const bool h256 = (H_u4 == 256u);
  const bool has_w = (topk_weights != nullptr);

  auto unperm_u4 = [&](uint32_t i) -> uint4 {
    const uint32_t row = h256 ? (i >> 8) : (i / H_u4);
    const uint32_t col = h256 ? (i & 255u) : (i - row * H_u4);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const size_t tk_base = (size_t)row * topk;
    if (!has_w && topk == 8u) {
      // Load all 8 inv_perm slots in 2 vectorized int4 loads, then issue all 8
      // sorted_out 128-bit gathers + shared_out/shared_gate IN PARALLEL (8x HBM2 MLP)!
      const int4 ip0 = __ldg(reinterpret_cast<const int4*>(inv_perm_idx + tk_base));
      const int4 ip1 = __ldg(reinterpret_cast<const int4*>(inv_perm_idx + tk_base + 4));
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      auto load_s = [&](int32_t r) __attribute__((always_inline)) -> uint4 {
        return (r >= 0 && r < max_sorted_rows)
            ? __ldg(sorted_u4 + (size_t)r * H_u4 + col)
            : z4;
      };
      const uint4 d0 = load_s(ip0.x);
      const uint4 d1 = load_s(ip0.y);
      const uint4 d2 = load_s(ip0.z);
      const uint4 d3 = load_s(ip0.w);
      const uint4 d4 = load_s(ip1.x);
      const uint4 d5 = load_s(ip1.y);
      const uint4 d6 = load_s(ip1.z);
      const uint4 d7 = load_s(ip1.w);
      if (shared_u4 != nullptr) {
        const uint4 sv = __ldg(shared_u4 + i);
        const float sg = (shared_gate != nullptr) ? __half2float(__ldg(shared_gate + row)) : 1.0f;
        const __half2* sh = reinterpret_cast<const __half2*>(&sv);
        float2 a0 = __half22float2(sh[0]); float2 a1 = __half22float2(sh[1]);
        float2 a2 = __half22float2(sh[2]); float2 a3 = __half22float2(sh[3]);
        s0 = sg * a0.x; s1 = sg * a0.y; s2 = sg * a1.x; s3 = sg * a1.y;
        s4 = sg * a2.x; s5 = sg * a2.y; s6 = sg * a3.x; s7 = sg * a3.y;
      }
      const uint4 dv[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const __half2* dh = reinterpret_cast<const __half2*>(&dv[k]);
        float2 a0 = __half22float2(dh[0]); float2 a1 = __half22float2(dh[1]);
        float2 a2 = __half22float2(dh[2]); float2 a3 = __half22float2(dh[3]);
        s0 += a0.x; s1 += a0.y; s2 += a1.x; s3 += a1.y;
        s4 += a2.x; s5 += a2.y; s6 += a3.x; s7 += a3.y;
      }
    } else {
      if (shared_u4 != nullptr) {
        const uint4 sv = __ldg(shared_u4 + i);
        const float sg = (shared_gate != nullptr) ? __half2float(__ldg(shared_gate + row)) : 1.0f;
        const __half2* sh = reinterpret_cast<const __half2*>(&sv);
        float2 a0 = __half22float2(sh[0]); float2 a1 = __half22float2(sh[1]);
        float2 a2 = __half22float2(sh[2]); float2 a3 = __half22float2(sh[3]);
        s0 = sg * a0.x; s1 = sg * a0.y; s2 = sg * a1.x; s3 = sg * a1.y;
        s4 = sg * a2.x; s5 = sg * a2.y; s6 = sg * a3.x; s7 = sg * a3.y;
      }
      for (uint32_t k = 0; k < topk; ++k) {
        const int32_t src_row = __ldg(inv_perm_idx + tk_base + k);
        const float w = has_w ? __ldg(topk_weights + tk_base + k) : 1.0f;
        if (src_row >= 0 && src_row < max_sorted_rows && w != 0.0f) {
          uint4 dv = __ldg(sorted_u4 + (size_t)src_row * H_u4 + col);
          const __half2* dh = reinterpret_cast<const __half2*>(&dv);
          float2 a0 = __half22float2(dh[0]);
          float2 a1 = __half22float2(dh[1]);
          float2 a2 = __half22float2(dh[2]);
          float2 a3 = __half22float2(dh[3]);
          s0 = fmaf(w, a0.x, s0); s1 = fmaf(w, a0.y, s1);
          s2 = fmaf(w, a1.x, s2); s3 = fmaf(w, a1.y, s3);
          s4 = fmaf(w, a2.x, s4); s5 = fmaf(w, a2.y, s5);
          s6 = fmaf(w, a3.x, s6); s7 = fmaf(w, a3.y, s7);
        }
      }
    }
    uint4 packed;
    __half2* ph = reinterpret_cast<__half2*>(&packed);
    ph[0] = __floats2half2_rn(s0, s1);
    ph[1] = __floats2half2_rn(s2, s3);
    ph[2] = __floats2half2_rn(s4, s5);
    ph[3] = __floats2half2_rn(s6, s7);
    return packed;
  };

  for (uint32_t li = tid; li < shard_u4; li += stride) {
    dst1[li] = unperm_u4(b1 + li);
    dst2[li] = unperm_u4(b2 + li);
    dst3[li] = unperm_u4(b3 + li);
  }

  grid_p2p_barrier(ptrs, rank, step);

  const uint4* s1_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
  const uint4* s2_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
  const uint4* s3_p = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
  uint4* dst = reinterpret_cast<uint4*>(out_local);

  for (uint32_t li = tid; li < shard_u4; li += stride) {
    const uint4 r0 = unperm_u4(b0 + li);
    const uint4 r1 = s1_p[li], r2 = s2_p[li], r3 = s3_p[li];
    uint4 v0, v1, v2, v3;
    if (rank == 0)      { v0 = r0; v1 = r1; v2 = r2; v3 = r3; }
    else if (rank == 1) { v0 = r3; v1 = r0; v2 = r1; v3 = r2; }
    else if (rank == 2) { v0 = r2; v1 = r3; v2 = r0; v3 = r1; }
    else                { v0 = r1; v1 = r2; v2 = r3; v3 = r0; }
    dst[li] = add_4_f16_u4(v0, v1, v2, v3);
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

static void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}


// ============================================================================
// 13. ZERO-BARRIER Direct Static-Arena Weight Gather for SP-HC Prefill:
//     Reads static read-only peer_weight_arena[p] directly over 300 GB/s NV2
//     with NO scratch copy and NO inter-GPU barrier -> safe to overlap 100%
//     asynchronously on a background CUDA stream behind Attention & MoE!
// ============================================================================
struct ArenaPtrs {
  const uint8_t* data[kNumGPU];
};

template <int H, int D>
__global__ void __launch_bounds__(256, 2)
nv2_direct_gather_hc_weights_kernel(
    ArenaPtrs ptrs,
    int block_idx,
    __half* __restrict__ out_w_down,
    __half* __restrict__ out_w_up,
    int rank) {
  constexpr uint32_t kHU4 = (uint32_t)(H >> 3);
  constexpr uint32_t kMatU4 = (uint32_t)D * kHU4;
  constexpr size_t kBlockBytes = (size_t)2 * kMatU4 * 16ull;
  const size_t blk_off = (size_t)block_idx * kBlockBytes;

  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;

  uint4* dst_d = reinterpret_cast<uint4*>(out_w_down);
  uint4* dst_u = reinterpret_cast<uint4*>(out_w_up);

  const uint4* peer_d[kNumGPU];
  const uint4* peer_u[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    const uint4* base = reinterpret_cast<const uint4*>(ptrs.data[p] + blk_off);
    peer_d[p] = base;
    peer_u[p] = base + kMatU4;
  }

  for (uint32_t i = tid; i < kMatU4; i += stride) {
    const uint32_t row = i / kHU4;
    const uint32_t col = i - row * kHU4;
    const uint32_t d_base = row * (4u * kHU4) + col;
#pragma unroll
    for (int d = 0; d < kNumGPU; ++d) {
      const int p = (rank + d) & 3;
      const uint4 vd = __ldg(peer_d[p] + i);
      const uint4 vu = __ldg(peer_u[p] + i);
      dst_d[d_base + (uint32_t)p * kHU4] = vd;
      dst_u[(uint32_t)p * kMatU4 + i] = vu;
    }
  }
}

std::vector<std::vector<int64_t>> init_local_and_get_handles(int rank, int device_id) {
  c10::cuda::CUDAGuard guard(device_id);
  g_ctx.rank = rank;
  g_ctx.world_size = kNumGPU;

  const size_t pull_data_bytes = kTotalPullDataSlots * kPullSlotBytes;
  const size_t pull_flag_bytes = kNumGPU * sizeof(uint32_t);
  const size_t push_data_bytes = kPushEpochs * kNumGPU * kPushRankBytes;

  check_cuda(cudaMalloc(&g_ctx.local_pull_data, pull_data_bytes), "cudaMalloc pull_data");
  check_cuda(cudaMalloc(&g_ctx.local_pull_flags, pull_flag_bytes), "cudaMalloc pull_flags");
  check_cuda(cudaMalloc(&g_ctx.d_local_arrive, kPullSlots * sizeof(uint32_t)), "cudaMalloc local_arrive");
  check_cuda(cudaMalloc(&g_ctx.d_pull_step, kPullCTAs * sizeof(uint32_t)), "cudaMalloc d_pull_step");
  check_cuda(cudaMalloc(&g_ctx.local_push_data, push_data_bytes), "cudaMalloc push_data");
  check_cuda(cudaMalloc(&g_ctx.d_push_epoch, kPushCTAs * sizeof(uint32_t)), "cudaMalloc d_push_epoch");

  check_cuda(cudaMemset(g_ctx.local_pull_flags, 0, pull_flag_bytes), "memset pull_flags");
  check_cuda(cudaMemset(g_ctx.d_local_arrive, 0, kPullSlots * sizeof(uint32_t)), "memset local_arrive");
  check_cuda(cudaMemset(g_ctx.local_push_data, 0, push_data_bytes), "memset push_data");
  check_cuda(cudaMemset(g_ctx.d_push_epoch, 0, kPushCTAs * sizeof(uint32_t)), "memset d_push_epoch");
  check_cuda(cudaMalloc(&g_ctx.d_hc_kpart, 33 * 64 * 8 * sizeof(float)), "cudaMalloc d_hc_kpart");
  check_cuda(cudaMalloc(&g_ctx.d_hc_kflag, 33 * sizeof(uint32_t)), "cudaMalloc d_hc_kflag");
  check_cuda(cudaMalloc(&g_ctx.d_hc_down_silu, 64 * 256 * sizeof(__half)), "cudaMalloc d_hc_down_silu");
  check_cuda(cudaMalloc(&g_ctx.d_hc_s1_done, sizeof(uint32_t)), "cudaMalloc d_hc_s1_done");
  check_cuda(cudaMalloc(&g_ctx.d_hc_gen, kPushCTAs * sizeof(uint32_t)), "cudaMalloc d_hc_gen");
  check_cuda(cudaMemset(g_ctx.d_hc_kflag, 0, 33 * sizeof(uint32_t)), "memset d_hc_kflag");
  check_cuda(cudaMemset(g_ctx.d_hc_s1_done, 0, sizeof(uint32_t)), "memset d_hc_s1_done");
  std::vector<uint32_t> hc_ones(kPushCTAs, 1u);
  check_cuda(cudaMemcpy(g_ctx.d_hc_gen, hc_ones.data(), kPushCTAs * sizeof(uint32_t), cudaMemcpyHostToDevice), "init d_hc_gen");
  std::vector<uint32_t> ones(kPullCTAs, 1u);
  check_cuda(cudaMemcpy(g_ctx.d_pull_step, ones.data(), kPullCTAs * sizeof(uint32_t), cudaMemcpyHostToDevice), "init d_pull_step");

  cudaIpcMemHandle_t h_pull_data, h_pull_flags, h_push_data;
  check_cuda(cudaIpcGetMemHandle(&h_pull_data, g_ctx.local_pull_data), "ipc pull_data");
  check_cuda(cudaIpcGetMemHandle(&h_pull_flags, g_ctx.local_pull_flags), "ipc pull_flags");
  check_cuda(cudaIpcGetMemHandle(&h_push_data, g_ctx.local_push_data), "ipc push_data");

  auto to_vec = [](const cudaIpcMemHandle_t& h) {
    std::vector<int64_t> v(sizeof(cudaIpcMemHandle_t));
    const auto* p = reinterpret_cast<const uint8_t*>(&h);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int64_t>(p[i]);
    return v;
  };
  return {to_vec(h_pull_data), to_vec(h_pull_flags), to_vec(h_push_data)};
}

void open_peer_handles(
    int device_id,
    const std::vector<std::vector<std::vector<int64_t>>>& all_handles,
    const std::vector<int64_t>& peer_devices) {
  c10::cuda::CUDAGuard guard(device_id);
  for (int p = 0; p < kNumGPU; ++p) {
    if (p == g_ctx.rank) {
      g_ctx.peer_pull_data[p] = g_ctx.local_pull_data;
      g_ctx.peer_pull_flags[p] = g_ctx.local_pull_flags;
      g_ctx.peer_push_data[p] = g_ctx.local_push_data;
      continue;
    }
    // Do NOT call cudaDeviceEnablePeerAccess(peer_dev, 0): that creates a ~308 MiB
    // primary CUDA context on each peer GPU in this process (924 MiB wasted/GPU!).
    // cudaIpcMemLazyEnablePeerAccess below enables direct NV2 P2P with 0 MiB peer context!
    (void)peer_devices[p];

    auto from_vec = [](const std::vector<int64_t>& v) {
      cudaIpcMemHandle_t h;
      auto* p = reinterpret_cast<uint8_t*>(&h);
      for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i)
        p[i] = static_cast<uint8_t>(v[i]);
      return h;
    };
    cudaIpcMemHandle_t h0 = from_vec(all_handles[p][0]);
    cudaIpcMemHandle_t h1 = from_vec(all_handles[p][1]);
    cudaIpcMemHandle_t h2 = from_vec(all_handles[p][2]);
    check_cuda(cudaIpcOpenMemHandle(&g_ctx.peer_pull_data[p], h0, cudaIpcMemLazyEnablePeerAccess), "open pull_data");
    void* pf = nullptr;
    check_cuda(cudaIpcOpenMemHandle(&pf, h1, cudaIpcMemLazyEnablePeerAccess), "open pull_flags");
    g_ctx.peer_pull_flags[p] = reinterpret_cast<uint32_t*>(pf);
    check_cuda(cudaIpcOpenMemHandle(&g_ctx.peer_push_data[p], h2, cudaIpcMemLazyEnablePeerAccess), "open push_data");
  }
  g_ctx.initialized = true;
}

static PullPtrs make_pull_ptrs() {
  PullPtrs p;
  for (int i = 0; i < kNumGPU; ++i) {
    p.data[i] = reinterpret_cast<uint8_t*>(g_ctx.peer_pull_data[i]);
    p.flags[i] = g_ctx.peer_pull_flags[i];
  }
  p.local_arrive = g_ctx.d_local_arrive;
  return p;
}

static PushPtrs make_push_ptrs() {
  PushPtrs p;
  for (int i = 0; i < kNumGPU; ++i) {
    p.data[i] = reinterpret_cast<uint8_t*>(g_ctx.peer_push_data[i]);
  }
  return p;
}

static PeerPushPtrs make_peer_push_ptrs() {
  PeerPushPtrs p;
  const int r = g_ctx.rank;
  const int p1 = (r + 1) & 3;
  const int p2 = (r + 2) & 3;
  const int p3 = (r + 3) & 3;
  const size_t my_off = (size_t)r * kPushRankBytes;
  p.push1 = static_cast<uint8_t*>(g_ctx.peer_push_data[p1]) + my_off;
  p.push2 = static_cast<uint8_t*>(g_ctx.peer_push_data[p2]) + my_off;
  p.push3 = static_cast<uint8_t*>(g_ctx.peer_push_data[p3]) + my_off;
  uint8_t* loc = static_cast<uint8_t*>(g_ctx.local_push_data);
  p.poll1 = loc + (size_t)p1 * kPushRankBytes;
  p.poll2 = loc + (size_t)p2 * kPushRankBytes;
  p.poll3 = loc + (size_t)p3 * kPushRankBytes;
  return p;
}

void nv2_reduce_scatter_f16(torch::Tensor out, torch::Tensor inp) {
  c10::cuda::CUDAGuard guard(inp.device());
  const uint32_t total_u4 = static_cast<uint32_t>(inp.numel() >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_reduce_scatter_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(inp.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, total_u4);
}

void nv2_all_gather_f16(torch::Tensor out, torch::Tensor inp) {
  c10::cuda::CUDAGuard guard(inp.device());
  const uint32_t shard_u4 = static_cast<uint32_t>(inp.numel() >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_all_gather_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(inp.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, shard_u4);
}

void nv2_all_reduce_2shot_f16(torch::Tensor out, torch::Tensor inp) {
  c10::cuda::CUDAGuard guard(inp.device());
  const uint32_t total_u4 = static_cast<uint32_t>(inp.numel() >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_all_reduce_2shot_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(inp.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, total_u4);
}


// ============================================================================
// 6b. FUSED Lamport 1-Shot Push AR (+ optional partial2) + 3-Stream WideResidual
//     Write + 1 or 2 Reads + RMSNorm (NemoChonk / Mistral 5, H=3072, 384 thr)
// ============================================================================
__device__ __forceinline__ float ml5_fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 hadd2_u4(uint4 a, uint4 b) {
  return make_uint4(
      h2_to_u32(__hadd2(u32_to_h2(a.x), u32_to_h2(b.x))),
      h2_to_u32(__hadd2(u32_to_h2(a.y), u32_to_h2(b.y))),
      h2_to_u32(__hadd2(u32_to_h2(a.z), u32_to_h2(b.z))),
      h2_to_u32(__hadd2(u32_to_h2(a.w), u32_to_h2(b.w))));
}

__device__ __forceinline__ float2 ar4_h2_to_f2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  float2 fa = __half22float2(u32_to_h2(a));
  float2 fb = __half22float2(u32_to_h2(b));
  float2 fc = __half22float2(u32_to_h2(c));
  float2 fd = __half22float2(u32_to_h2(d));
  return make_float2(
      __half2float(__float2half_rn(fa.x + fb.x + fc.x + fd.x)),
      __half2float(__float2half_rn(fa.y + fb.y + fc.y + fd.y)));
}

__device__ __forceinline__ uint32_t norm_h2_plain(float c0, float c1, uint32_t gam, float inv_rms) {
  float2 fg = __half22float2(u32_to_h2(gam));
  return h2_to_u32(__floats2half2_rn(c0 * inv_rms * fg.x, c1 * inv_rms * fg.y));
}

template <int H, bool HAS_P2, bool DO_READ2>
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
    uint32_t* __restrict__ d_epoch,
    int M,
    float eps1,
    float eps2,
    float max_forget) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const int tid = threadIdx.x;
  if ((int)blockIdx.x >= M) {
    if (tid == 0) {
      d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
    }
    return;
  }

  __shared__ float s_w[3];
  __shared__ float s_ret[3];
  __shared__ float s_r1[3];
  __shared__ float s_r2[3];
  __shared__ float s_warp1[kWarps];
  __shared__ float s_warp2[kWarps];
  __shared__ float s_inv_rms1;
  __shared__ float s_inv_rms2;

  if (tid < 3) {
    s_w[tid] = 2.0f * ml5_fast_sigmoid(write_logit[tid]);
    s_ret[tid] = 1.0f - max_forget * ml5_fast_sigmoid(-retention_logit[tid]);
    s_r1[tid] = ml5_fast_sigmoid(read_logit1[tid]);
    if constexpr (DO_READ2) {
      s_r2[tid] = ml5_fast_sigmoid(read_logit2[tid]);
    }
  }
  __syncthreads();

  const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
  const float ret0 = s_ret[0], ret1 = s_ret[1], ret2 = s_ret[2];
  const float r1_0 = s_r1[0], r1_1 = s_r1[1], r1_2 = s_r1[2];
  const float r2_0 = DO_READ2 ? s_r2[0] : 0.0f;
  const float r2_1 = DO_READ2 ? s_r2[1] : 0.0f;
  const float r2_2 = DO_READ2 ? s_r2[2] : 0.0f;

  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);

  const uint4* p1_u4 = reinterpret_cast<const uint4*>(partial1);
  const uint4* p2_u4 = HAS_P2 ? reinterpret_cast<const uint4*>(partial2) : nullptr;
  uint4* st_u4 = reinterpret_cast<uint4*>(streams);
  uint4* o1_u4 = reinterpret_cast<uint4*>(out1);
  uint4* o2_u4 = DO_READ2 ? reinterpret_cast<uint4*>(out2) : nullptr;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4 first_my = z4;
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    uint4 raw = p1_u4[offset];
    if constexpr (HAS_P2) {
      raw = hadd2_u4(raw, p2_u4[offset]);
    }
    if (m == (int)blockIdx.x) first_my = raw;
    const uint4 my_in = clear_pos_zero_u4(raw);
    st_vol_u4(push1 + offset, my_in);
    st_vol_u4(push2 + offset, my_in);
    st_vol_u4(push3 + offset, my_in);
  }

  const uint4 gam1_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w1) + tid);
  const uint4 gam2_u4 = DO_READ2 ? __ldg(reinterpret_cast<const uint4*>(norm_w2) + tid) : z4;

  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    uint4 v0;
    if (m == (int)blockIdx.x) {
      v0 = first_my;
    } else {
      v0 = p1_u4[offset];
      if constexpr (HAS_P2) v0 = hadd2_u4(v0, p2_u4[offset]);
    }

    const size_t st_base = (size_t)m * (size_t)(3 * kHU4) + (size_t)tid;
    const uint4 x0_u4 = __ldg(st_u4 + st_base + 0 * kHU4);
    const uint4 x1_u4 = __ldg(st_u4 + st_base + 1 * kHU4);
    const uint4 x2_u4 = __ldg(st_u4 + st_base + 2 * kHU4);

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + offset);
      v2 = ld_vol_u4(poll2 + offset);
      v3 = ld_vol_u4(poll3 + offset);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + offset, z4);
    st_vol_u4(poll2 + offset, z4);
    st_vol_u4(poll3 + offset, z4);

    const uint32_t v0w[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t v1w[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t v2w[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t v3w[4] = {v3.x, v3.y, v3.z, v3.w};
    const uint32_t s0w[4] = {x0_u4.x, x0_u4.y, x0_u4.z, x0_u4.w};
    const uint32_t s1w[4] = {x1_u4.x, x1_u4.y, x1_u4.z, x1_u4.w};
    const uint32_t s2w[4] = {x2_u4.x, x2_u4.y, x2_u4.z, x2_u4.w};
    uint32_t ns0w[4], ns1w[4], ns2w[4];

    float m1_f[8];
    float m2_f[8];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 u = ar4_h2_to_f2(v0w[j], v1w[j], v2w[j], v3w[j]);
      const float2 sx0 = __half22float2(u32_to_h2(s0w[j]));
      const float2 sx1 = __half22float2(u32_to_h2(s1w[j]));
      const float2 sx2 = __half22float2(u32_to_h2(s2w[j]));

      const __half2 hnx0 = __floats2half2_rn(sx0.x * ret0 + u.x * w0, sx0.y * ret0 + u.y * w0);
      const __half2 hnx1 = __floats2half2_rn(sx1.x * ret1 + u.x * w1, sx1.y * ret1 + u.y * w1);
      const __half2 hnx2 = __floats2half2_rn(sx2.x * ret2 + u.x * w2, sx2.y * ret2 + u.y * w2);
      ns0w[j] = h2_to_u32(hnx0);
      ns1w[j] = h2_to_u32(hnx1);
      ns2w[j] = h2_to_u32(hnx2);

      const float2 fx0 = __half22float2(hnx0);
      const float2 fx1 = __half22float2(hnx1);
      const float2 fx2 = __half22float2(hnx2);

      const float a1 = fx0.x * r1_0 + fx1.x * r1_1 + fx2.x * r1_2;
      const float b1 = fx0.y * r1_0 + fx1.y * r1_1 + fx2.y * r1_2;
      m1_f[2 * j + 0] = a1;
      m1_f[2 * j + 1] = b1;
      sq1 += a1 * a1 + b1 * b1;

      if constexpr (DO_READ2) {
        const float a2 = fx0.x * r2_0 + fx1.x * r2_1 + fx2.x * r2_2;
        const float b2 = fx0.y * r2_0 + fx1.y * r2_1 + fx2.y * r2_2;
        m2_f[2 * j + 0] = a2;
        m2_f[2 * j + 1] = b2;
        sq2 += a2 * a2 + b2 * b2;
      }
    }

    st_u4[st_base + 0 * kHU4] = make_uint4(ns0w[0], ns0w[1], ns0w[2], ns0w[3]);
    st_u4[st_base + 1 * kHU4] = make_uint4(ns1w[0], ns1w[1], ns1w[2], ns1w[3]);
    st_u4[st_base + 2 * kHU4] = make_uint4(ns2w[0], ns2w[1], ns2w[2], ns2w[3]);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
      if constexpr (DO_READ2) sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
    }
    if (lane == 0) {
      s_warp1[warp] = sq1;
      if constexpr (DO_READ2) s_warp2[warp] = sq2;
    }
    __syncthreads();

    if (tid == 0) {
      float tot1 = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot1 += s_warp1[w];
      s_inv_rms1 = rsqrtf(tot1 * (1.0f / (float)H) + eps1);
      if constexpr (DO_READ2) {
        float tot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot2 += s_warp2[w];
        s_inv_rms2 = rsqrtf(tot2 * (1.0f / (float)H) + eps2);
      }
    }
    __syncthreads();

    const float ir1 = s_inv_rms1;
    o1_u4[offset] = make_uint4(
        norm_h2_plain(m1_f[0], m1_f[1], gam1_u4.x, ir1),
        norm_h2_plain(m1_f[2], m1_f[3], gam1_u4.y, ir1),
        norm_h2_plain(m1_f[4], m1_f[5], gam1_u4.z, ir1),
        norm_h2_plain(m1_f[6], m1_f[7], gam1_u4.w, ir1));
    if constexpr (DO_READ2) {
      const float ir2 = s_inv_rms2;
      o2_u4[offset] = make_uint4(
          norm_h2_plain(m2_f[0], m2_f[1], gam2_u4.x, ir2),
          norm_h2_plain(m2_f[2], m2_f[3], gam2_u4.y, ir2),
          norm_h2_plain(m2_f[4], m2_f[5], gam2_u4.z, ir2),
          norm_h2_plain(m2_f[6], m2_f[7], gam2_u4.w, ir2));
    }
    if (m + kPushCTAs < M) __syncthreads();
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

// ============================================================================
// 6c. FUSED Lamport 1-Shot Push AR + RMSNorm + TP Slice (NemoChonk MoE H=768 -> 192)
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 8, 4)
nv2_push_ar_rmsnorm_slice_kernel(
    const __half* __restrict__ partial,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out_slice,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int M,
    int slice_start_u4,
    int slice_len_u4,
    float eps) {
  constexpr int kHU4 = H >> 3;
  constexpr int kWarps = kHU4 >> 5;
  const uint32_t epoch = d_epoch[blockIdx.x];
  const int tid = threadIdx.x;
  if ((int)blockIdx.x >= M) {
    if (tid == 0) {
      d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
    }
    return;
  }

  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);

  const uint4* p_u4 = reinterpret_cast<const uint4*>(partial);
  uint4* o_u4 = reinterpret_cast<uint4*>(out_slice);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const bool in_slice = (tid >= slice_start_u4 && tid < slice_start_u4 + slice_len_u4);

  uint4 first_my = z4;
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 raw = p_u4[offset];
    if (m == (int)blockIdx.x) first_my = raw;
    const uint4 my_in = clear_pos_zero_u4(raw);
    st_vol_u4(push1 + offset, my_in);
    st_vol_u4(push2 + offset, my_in);
    st_vol_u4(push3 + offset, my_in);
  }

  const uint4 gam_u4 = in_slice ? __ldg(reinterpret_cast<const uint4*>(norm_w) + tid) : z4;
  __shared__ float s_warp[kWarps];
  __shared__ float s_inv_rms;

  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const uint32_t offset = (uint32_t)m * (uint32_t)kHU4 + (uint32_t)tid;
    const uint4 v0 = (m == (int)blockIdx.x) ? first_my : p_u4[offset];

    uint4 v1, v2, v3;
    while (true) {
      v1 = ld_vol_u4(poll1 + offset);
      v2 = ld_vol_u4(poll2 + offset);
      v3 = ld_vol_u4(poll3 + offset);
      if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
    }
    st_vol_u4(poll1 + offset, z4);
    st_vol_u4(poll2 + offset, z4);
    st_vol_u4(poll3 + offset, z4);

    const float2 u0 = ar4_h2_to_f2(v0.x, v1.x, v2.x, v3.x);
    const float2 u1 = ar4_h2_to_f2(v0.y, v1.y, v2.y, v3.y);
    const float2 u2 = ar4_h2_to_f2(v0.z, v1.z, v2.z, v3.z);
    const float2 u3 = ar4_h2_to_f2(v0.w, v1.w, v2.w, v3.w);
    float sq = u0.x * u0.x + u0.y * u0.y + u1.x * u1.x + u1.y * u1.y
             + u2.x * u2.x + u2.y * u2.y + u3.x * u3.x + u3.y * u3.y;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += s_warp[w];
      s_inv_rms = rsqrtf(tot * (1.0f / (float)H) + eps);
    }
    __syncthreads();

    if (in_slice) {
      const float ir = s_inv_rms;
      o_u4[(size_t)m * (size_t)slice_len_u4 + (size_t)(tid - slice_start_u4)] = make_uint4(
          norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
          norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
          norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
          norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
    }
    if (m + kPushCTAs < M) __syncthreads();
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}


// ============================================================================
// 6d. FUSED 2-Shot Full-Mesh NV2 SP4 Wide-Residual + RMSNorm (Prefill M<=13652, H=3072)
//   Shot 1: Direct 3-peer NV2 push Reduce-Scatter of partial1 (+ optional partial2)
//   Local : Reduce 4 peers + update SHARDED streams [M_shard, 3*H] + 1 or 2 reads + RMSNorm
//           out2 stays sharded [M_shard, H] (MoE shortcut -> 4x smaller router & down_proj!)
//   Shot 2: 3-peer NV2 pull AllGather of out1 -> full [M, H]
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
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = (size_t)slot1 * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = (size_t)slot2 * kPullSlotBytes;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const size_t shard_u4 = (size_t)M_shard * (size_t)kHU4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* p1_u4 = reinterpret_cast<const uint4*>(partial1);
  const uint4* p2_u4 = HAS_P2 ? reinterpret_cast<const uint4*>(partial2) : nullptr;

  // Shot 1: Direct 3-peer NV2 Push Reduce-Scatter (fuses partial1 + partial2 on the fly!)
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot1_off) + (size_t)rank * shard_u4;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot1_off) + (size_t)rank * shard_u4;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot1_off) + (size_t)rank * shard_u4;

  for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    const size_t dst_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
    uint4 v1 = (m1 < M) ? p1_u4[(size_t)m1 * (size_t)kHU4 + (size_t)tid] : z4;
    uint4 v2 = (m2 < M) ? p1_u4[(size_t)m2 * (size_t)kHU4 + (size_t)tid] : z4;
    uint4 v3 = (m3 < M) ? p1_u4[(size_t)m3 * (size_t)kHU4 + (size_t)tid] : z4;
    if constexpr (HAS_P2) {
      if (m1 < M) v1 = hadd2_u4(v1, p2_u4[(size_t)m1 * (size_t)kHU4 + (size_t)tid]);
      if (m2 < M) v2 = hadd2_u4(v2, p2_u4[(size_t)m2 * (size_t)kHU4 + (size_t)tid]);
      if (m3 < M) v3 = hadd2_u4(v3, p2_u4[(size_t)m3 * (size_t)kHU4 + (size_t)tid]);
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
  __shared__ float s_inv_rms1;
  __shared__ float s_inv_rms2;

  if (tid < 3) {
    s_w[tid] = 2.0f * ml5_fast_sigmoid(write_logit[tid]);
    s_ret[tid] = 1.0f - max_forget * ml5_fast_sigmoid(-retention_logit[tid]);
    s_r1[tid] = ml5_fast_sigmoid(read_logit1[tid]);
    if constexpr (DO_READ2) {
      s_r2[tid] = ml5_fast_sigmoid(read_logit2[tid]);
    }
  }

  grid_p2p_barrier(ptrs, rank, step1);

  const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
  const float ret0 = s_ret[0], ret1 = s_ret[1], ret2 = s_ret[2];
  const float r1_0 = s_r1[0], r1_1 = s_r1[1], r1_2 = s_r1[2];
  const float r2_0 = DO_READ2 ? s_r2[0] : 0.0f;
  const float r2_1 = DO_READ2 ? s_r2[1] : 0.0f;
  const float r2_2 = DO_READ2 ? s_r2[2] : 0.0f;

  const uint4 gam1_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w1) + tid);
  const uint4 gam2_u4 = DO_READ2 ? __ldg(reinterpret_cast<const uint4*>(norm_w2) + tid) : z4;

  const uint4* s1_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p1 * shard_u4;
  const uint4* s2_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p2 * shard_u4;
  const uint4* s3_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p3 * shard_u4;
  uint4* my_slot2 = reinterpret_cast<uint4*>(ptrs.data[rank] + slot2_off);
  uint4* st_u4 = reinterpret_cast<uint4*>(streams_shard);
  uint4* o1_u4 = reinterpret_cast<uint4*>(out1_full);
  uint4* o2_u4 = DO_READ2 ? reinterpret_cast<uint4*>(out2_shard) : nullptr;

  // Local 800 GB/s HBM2: Reduce 4 shards + WideResidual update + 1/2 reads + RMSNorm!
  for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
    const int m0 = rank * M_shard + r;
    const size_t r_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
    if (m0 >= M) {
      my_slot2[r_off] = z4;
      if constexpr (DO_READ2) o2_u4[r_off] = z4;
      continue;
    }

    const size_t m0_off = (size_t)m0 * (size_t)kHU4 + (size_t)tid;
    uint4 v0 = p1_u4[m0_off];
    if constexpr (HAS_P2) v0 = hadd2_u4(v0, p2_u4[m0_off]);
    const uint4 v1 = s1_base[r_off];
    const uint4 v2 = s2_base[r_off];
    const uint4 v3 = s3_base[r_off];

    const size_t st_base = (size_t)r * (size_t)(3 * kHU4) + (size_t)tid;
    const uint4 x0_u4 = __ldg(st_u4 + st_base + 0 * kHU4);
    const uint4 x1_u4 = __ldg(st_u4 + st_base + 1 * kHU4);
    const uint4 x2_u4 = __ldg(st_u4 + st_base + 2 * kHU4);

    const uint32_t v0w[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t v1w[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t v2w[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t v3w[4] = {v3.x, v3.y, v3.z, v3.w};
    const uint32_t s0w[4] = {x0_u4.x, x0_u4.y, x0_u4.z, x0_u4.w};
    const uint32_t s1w[4] = {x1_u4.x, x1_u4.y, x1_u4.z, x1_u4.w};
    const uint32_t s2w[4] = {x2_u4.x, x2_u4.y, x2_u4.z, x2_u4.w};
    uint32_t ns0w[4], ns1w[4], ns2w[4];

    float m1_f[8];
    float m2_f[8];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 u = ar4_h2_to_f2(v0w[j], v1w[j], v2w[j], v3w[j]);
      const float2 sx0 = __half22float2(u32_to_h2(s0w[j]));
      const float2 sx1 = __half22float2(u32_to_h2(s1w[j]));
      const float2 sx2 = __half22float2(u32_to_h2(s2w[j]));

      const __half2 hnx0 = __floats2half2_rn(sx0.x * ret0 + u.x * w0, sx0.y * ret0 + u.y * w0);
      const __half2 hnx1 = __floats2half2_rn(sx1.x * ret1 + u.x * w1, sx1.y * ret1 + u.y * w1);
      const __half2 hnx2 = __floats2half2_rn(sx2.x * ret2 + u.x * w2, sx2.y * ret2 + u.y * w2);
      ns0w[j] = h2_to_u32(hnx0);
      ns1w[j] = h2_to_u32(hnx1);
      ns2w[j] = h2_to_u32(hnx2);

      const float2 fx0 = __half22float2(hnx0);
      const float2 fx1 = __half22float2(hnx1);
      const float2 fx2 = __half22float2(hnx2);

      const float a1 = fx0.x * r1_0 + fx1.x * r1_1 + fx2.x * r1_2;
      const float b1 = fx0.y * r1_0 + fx1.y * r1_1 + fx2.y * r1_2;
      m1_f[2 * j + 0] = a1;
      m1_f[2 * j + 1] = b1;
      sq1 += a1 * a1 + b1 * b1;

      if constexpr (DO_READ2) {
        const float a2 = fx0.x * r2_0 + fx1.x * r2_1 + fx2.x * r2_2;
        const float b2 = fx0.y * r2_0 + fx1.y * r2_1 + fx2.y * r2_2;
        m2_f[2 * j + 0] = a2;
        m2_f[2 * j + 1] = b2;
        sq2 += a2 * a2 + b2 * b2;
      }
    }

    st_u4[st_base + 0 * kHU4] = make_uint4(ns0w[0], ns0w[1], ns0w[2], ns0w[3]);
    st_u4[st_base + 1 * kHU4] = make_uint4(ns1w[0], ns1w[1], ns1w[2], ns1w[3]);
    st_u4[st_base + 2 * kHU4] = make_uint4(ns2w[0], ns2w[1], ns2w[2], ns2w[3]);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
      if constexpr (DO_READ2) sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
    }
    if (lane == 0) {
      s_warp1[warp] = sq1;
      if constexpr (DO_READ2) s_warp2[warp] = sq2;
    }
    __syncthreads();

    if (tid == 0) {
      float tot1 = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot1 += s_warp1[w];
      s_inv_rms1 = rsqrtf(tot1 * (1.0f / (float)H) + eps1);
      if constexpr (DO_READ2) {
        float tot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot2 += s_warp2[w];
        s_inv_rms2 = rsqrtf(tot2 * (1.0f / (float)H) + eps2);
      }
    }
    __syncthreads();

    const float ir1 = s_inv_rms1;
    const uint4 y1_u4 = make_uint4(
        norm_h2_plain(m1_f[0], m1_f[1], gam1_u4.x, ir1),
        norm_h2_plain(m1_f[2], m1_f[3], gam1_u4.y, ir1),
        norm_h2_plain(m1_f[4], m1_f[5], gam1_u4.z, ir1),
        norm_h2_plain(m1_f[6], m1_f[7], gam1_u4.w, ir1));
    my_slot2[r_off] = y1_u4;
    o1_u4[m0_off] = y1_u4;

    if constexpr (DO_READ2) {
      const float ir2 = s_inv_rms2;
      o2_u4[r_off] = make_uint4(
          norm_h2_plain(m2_f[0], m2_f[1], gam2_u4.x, ir2),
          norm_h2_plain(m2_f[2], m2_f[3], gam2_u4.y, ir2),
          norm_h2_plain(m2_f[4], m2_f[5], gam2_u4.z, ir2),
          norm_h2_plain(m2_f[6], m2_f[7], gam2_u4.w, ir2));
    }
    if (r + kPullCTAs < M_shard) __syncthreads();
  }

  // Shot 2: 3-peer NV2 Pull AllGather of out1 -> full [M, H]!
  grid_p2p_barrier(ptrs, rank, step2);

  const uint4* ps1 = reinterpret_cast<const uint4*>(ptrs.data[p1] + slot2_off);
  const uint4* ps2 = reinterpret_cast<const uint4*>(ptrs.data[p2] + slot2_off);
  const uint4* ps3 = reinterpret_cast<const uint4*>(ptrs.data[p3] + slot2_off);
  for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
    const size_t r_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
    const uint4 g1 = ps1[r_off];
    const uint4 g2 = ps2[r_off];
    const uint4 g3 = ps3[r_off];
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    if (m1 < M) o1_u4[(size_t)m1 * (size_t)kHU4 + (size_t)tid] = g1;
    if (m2 < M) o1_u4[(size_t)m2 * (size_t)kHU4 + (size_t)tid] = g2;
    if (m3 < M) o1_u4[(size_t)m3 * (size_t)kHU4 + (size_t)tid] = g3;
  }

  if (tid == 0) {
    d_step[blockIdx.x] = step1 + 2u;
  }
}

// ============================================================================
// 6e. FUSED 2-Shot Full-Mesh NV2 AR + RMSNorm + Column-Slice (Prefill MoE H=768 -> 192)
//   Shot 1: Push [M, 768] (18.87 MB)
//   Local : Reduce + RMSNorm on M_shard rows -> write all 4 rank slices to slot2
//   Shot 2: Each rank pulls ONLY its own 192-col slice (4x less NV2 pull traffic!)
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
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = (size_t)slot1 * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = (size_t)slot2 * kPullSlotBytes;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const size_t shard_u4 = (size_t)M_shard * (size_t)kHU4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* p_u4 = reinterpret_cast<const uint4*>(partial);
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot1_off) + (size_t)rank * shard_u4;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot1_off) + (size_t)rank * shard_u4;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot1_off) + (size_t)rank * shard_u4;

  for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
    const size_t dst_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
    d1[dst_off] = (m1 < M) ? p_u4[(size_t)m1 * (size_t)kHU4 + (size_t)tid] : z4;
    d2[dst_off] = (m2 < M) ? p_u4[(size_t)m2 * (size_t)kHU4 + (size_t)tid] : z4;
    d3[dst_off] = (m3 < M) ? p_u4[(size_t)m3 * (size_t)kHU4 + (size_t)tid] : z4;
  }

  grid_p2p_barrier(ptrs, rank, step1);

  __shared__ float s_warp[kWarps];
  __shared__ float s_inv_rms;
  const uint4 gam_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
  const bool in_my_slice = (tid >= slice_start_u4) && (tid < slice_start_u4 + slice_len_u4);

  const uint4* s1_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p1 * shard_u4;
  const uint4* s2_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p2 * shard_u4;
  const uint4* s3_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + (size_t)p3 * shard_u4;
  uint4* my_slot2 = reinterpret_cast<uint4*>(ptrs.data[rank] + slot2_off);
  uint4* o_u4 = reinterpret_cast<uint4*>(out_slice);

  for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
    const int m0 = rank * M_shard + r;
    const size_t r_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
    if (m0 >= M) {
      my_slot2[r_off] = z4;
      continue;
    }
    const uint4 v0 = p_u4[(size_t)m0 * (size_t)kHU4 + (size_t)tid];
    const uint4 v1 = s1_base[r_off];
    const uint4 v2 = s2_base[r_off];
    const uint4 v3 = s3_base[r_off];
    const float2 u0 = ar4_h2_to_f2(v0.x, v1.x, v2.x, v3.x);
    const float2 u1 = ar4_h2_to_f2(v0.y, v1.y, v2.y, v3.y);
    const float2 u2 = ar4_h2_to_f2(v0.z, v1.z, v2.z, v3.z);
    const float2 u3 = ar4_h2_to_f2(v0.w, v1.w, v2.w, v3.w);
    float sq = u0.x * u0.x + u0.y * u0.y + u1.x * u1.x + u1.y * u1.y
             + u2.x * u2.x + u2.y * u2.y + u3.x * u3.x + u3.y * u3.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += s_warp[w];
      s_inv_rms = rsqrtf(tot * (1.0f / (float)H) + eps);
    }
    __syncthreads();
    const float ir = s_inv_rms;
    const uint4 y_u4 = make_uint4(
        norm_h2_plain(u0.x, u0.y, gam_u4.x, ir),
        norm_h2_plain(u1.x, u1.y, gam_u4.y, ir),
        norm_h2_plain(u2.x, u2.y, gam_u4.z, ir),
        norm_h2_plain(u3.x, u3.y, gam_u4.w, ir));
    my_slot2[r_off] = y_u4;
    if (in_my_slice) {
      o_u4[(size_t)m0 * (size_t)slice_len_u4 + (size_t)(tid - slice_start_u4)] = y_u4;
    }
    if (r + kPullCTAs < M_shard) __syncthreads();
  }

  grid_p2p_barrier(ptrs, rank, step2);

  // Shot 2: Pull ONLY my 192-col slice from the 3 peers (4x less NV2 pull traffic!)
  if (in_my_slice) {
    const int c_dst = tid - slice_start_u4;
    const uint4* ps1 = reinterpret_cast<const uint4*>(ptrs.data[p1] + slot2_off);
    const uint4* ps2 = reinterpret_cast<const uint4*>(ptrs.data[p2] + slot2_off);
    const uint4* ps3 = reinterpret_cast<const uint4*>(ptrs.data[p3] + slot2_off);
    for (int r = blockIdx.x; r < M_shard; r += kPullCTAs) {
      const size_t src_off = (size_t)r * (size_t)kHU4 + (size_t)tid;
      const uint4 g1 = ps1[src_off];
      const uint4 g2 = ps2[src_off];
      const uint4 g3 = ps3[src_off];
      const int m1 = p1 * M_shard + r;
      const int m2 = p2 * M_shard + r;
      const int m3 = p3 * M_shard + r;
      if (m1 < M) o_u4[(size_t)m1 * (size_t)slice_len_u4 + (size_t)c_dst] = g1;
      if (m2 < M) o_u4[(size_t)m2 * (size_t)slice_len_u4 + (size_t)c_dst] = g2;
      if (m3 < M) o_u4[(size_t)m3 * (size_t)slice_len_u4 + (size_t)c_dst] = g3;
    }
  }

  if (tid == 0) {
    d_step[blockIdx.x] = step1 + 2u;
  }
}

void nv2_push_ar_wide_write_read_rmsnorm_f16(
    torch::Tensor partial1,
    c10::optional<torch::Tensor> partial2_opt,
    torch::Tensor streams,
    torch::Tensor write_logit,
    torch::Tensor retention_logit,
    torch::Tensor read_logit1,
    torch::Tensor norm_w1,
    torch::Tensor out1,
    c10::optional<torch::Tensor> read_logit2_opt,
    c10::optional<torch::Tensor> norm_w2_opt,
    c10::optional<torch::Tensor> out2_opt,
    double eps1,
    double eps2,
    double max_forget) {
  c10::cuda::CUDAGuard guard(partial1.device());
  const int M = static_cast<int>(partial1.size(0));
  const int H = static_cast<int>(partial1.size(1));
  TORCH_CHECK(H == 3072, "nv2_push_ar_wide_write_read_rmsnorm_f16 expects H=3072, got ", H);
  TORCH_CHECK((size_t)M * (size_t)H * 2ull <= kPushRankBytes, "M exceeds NV2 push buffer");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool has_p2 = partial2_opt.has_value();
  const bool do_r2 = read_logit2_opt.has_value() && norm_w2_opt.has_value() && out2_opt.has_value();
  const __half* p1 = reinterpret_cast<const __half*>(partial1.data_ptr());
  const __half* p2 = has_p2 ? reinterpret_cast<const __half*>(partial2_opt->data_ptr()) : nullptr;
  __half* st = reinterpret_cast<__half*>(streams.data_ptr());
  const float* wl = write_logit.data_ptr<float>();
  const float* rl = retention_logit.data_ptr<float>();
  const float* r1 = read_logit1.data_ptr<float>();
  const __half* nw1 = reinterpret_cast<const __half*>(norm_w1.data_ptr());
  __half* o1 = reinterpret_cast<__half*>(out1.data_ptr());
  const float* r2 = do_r2 ? read_logit2_opt->data_ptr<float>() : nullptr;
  const __half* nw2 = do_r2 ? reinterpret_cast<const __half*>(norm_w2_opt->data_ptr()) : nullptr;
  __half* o2 = do_r2 ? reinterpret_cast<__half*>(out2_opt->data_ptr()) : nullptr;
  auto ptrs = make_peer_push_ptrs();
  const float fe1 = static_cast<float>(eps1);
  const float fe2 = static_cast<float>(eps2);
  const float fmf = static_cast<float>(max_forget);
  if (!has_p2 && !do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, false><<<kPushCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_push_epoch, M, fe1, fe2, fmf);
  } else if (!has_p2 && do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, false, true><<<kPushCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_push_epoch, M, fe1, fe2, fmf);
  } else if (has_p2 && !do_r2) {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true, false><<<kPushCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_push_epoch, M, fe1, fe2, fmf);
  } else {
    nv2_push_ar_wide_write_read_rmsnorm_kernel<3072, true, true><<<kPushCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_push_epoch, M, fe1, fe2, fmf);
  }
}


void nv2_2shot_wide_write_read_rmsnorm_f16(
    torch::Tensor partial1,
    c10::optional<torch::Tensor> partial2_opt,
    torch::Tensor streams_shard,
    torch::Tensor write_logit,
    torch::Tensor retention_logit,
    torch::Tensor read_logit1,
    torch::Tensor norm_w1,
    torch::Tensor out1_full,
    c10::optional<torch::Tensor> read_logit2_opt,
    c10::optional<torch::Tensor> norm_w2_opt,
    c10::optional<torch::Tensor> out2_shard_opt,
    double eps1,
    double eps2,
    double max_forget) {
  c10::cuda::CUDAGuard guard(partial1.device());
  const int M = static_cast<int>(partial1.size(0));
  const int H = static_cast<int>(partial1.size(1));
  const int M_shard = (M + 3) / 4;
  TORCH_CHECK(H == 3072, "nv2_2shot_wide_write_read_rmsnorm_f16 expects H=3072, got ", H);
  TORCH_CHECK(streams_shard.size(0) == M_shard && streams_shard.size(1) == 3 * H,
              "streams_shard shape mismatch");
  TORCH_CHECK((size_t)(M_shard * 4) * (size_t)H * 2ull <= kPullSlotBytes,
              "M exceeds NV2 pull slot bytes");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool has_p2 = partial2_opt.has_value();
  const bool do_r2 = read_logit2_opt.has_value() && norm_w2_opt.has_value() && out2_shard_opt.has_value();
  const __half* p1 = reinterpret_cast<const __half*>(partial1.data_ptr());
  const __half* p2 = has_p2 ? reinterpret_cast<const __half*>(partial2_opt->data_ptr()) : nullptr;
  __half* st = reinterpret_cast<__half*>(streams_shard.data_ptr());
  const float* wl = write_logit.data_ptr<float>();
  const float* rl = retention_logit.data_ptr<float>();
  const float* r1 = read_logit1.data_ptr<float>();
  const __half* nw1 = reinterpret_cast<const __half*>(norm_w1.data_ptr());
  __half* o1 = reinterpret_cast<__half*>(out1_full.data_ptr());
  const float* r2 = do_r2 ? read_logit2_opt->data_ptr<float>() : nullptr;
  const __half* nw2 = do_r2 ? reinterpret_cast<const __half*>(norm_w2_opt->data_ptr()) : nullptr;
  __half* o2 = do_r2 ? reinterpret_cast<__half*>(out2_shard_opt->data_ptr()) : nullptr;
  auto ptrs = make_pull_ptrs();
  const float fe1 = static_cast<float>(eps1);
  const float fe2 = static_cast<float>(eps2);
  const float fmf = static_cast<float>(max_forget);
  if (!has_p2 && !do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, false><<<kPullCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_pull_step, g_ctx.rank, M, M_shard, fe1, fe2, fmf);
  } else if (!has_p2 && do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, false, true><<<kPullCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_pull_step, g_ctx.rank, M, M_shard, fe1, fe2, fmf);
  } else if (has_p2 && !do_r2) {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true, false><<<kPullCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_pull_step, g_ctx.rank, M, M_shard, fe1, fe2, fmf);
  } else {
    nv2_2shot_wide_write_read_rmsnorm_kernel<3072, true, true><<<kPullCTAs, 384, 0, stream>>>(
        p1, p2, st, wl, rl, r1, nw1, o1, r2, nw2, o2, ptrs, g_ctx.d_pull_step, g_ctx.rank, M, M_shard, fe1, fe2, fmf);
  }
}

void nv2_2shot_rmsnorm_slice_f16(
    torch::Tensor partial,
    torch::Tensor norm_w,
    torch::Tensor out_slice,
    int64_t slice_start,
    int64_t slice_len,
    double eps) {
  c10::cuda::CUDAGuard guard(partial.device());
  const int M = static_cast<int>(partial.size(0));
  const int H = static_cast<int>(partial.size(1));
  const int M_shard = (M + 3) / 4;
  TORCH_CHECK(H == 768, "nv2_2shot_rmsnorm_slice_f16 expects H=768, got ", H);
  TORCH_CHECK((slice_start & 7) == 0 && (slice_len & 7) == 0);
  TORCH_CHECK((size_t)(M_shard * 4) * (size_t)H * 2ull <= kPullSlotBytes,
              "M exceeds NV2 pull slot bytes");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_2shot_rmsnorm_slice_kernel<768><<<kPullCTAs, 96, 0, stream>>>(
      reinterpret_cast<const __half*>(partial.data_ptr()),
      reinterpret_cast<const __half*>(norm_w.data_ptr()),
      reinterpret_cast<__half*>(out_slice.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M, M_shard,
      static_cast<int>(slice_start >> 3), static_cast<int>(slice_len >> 3),
      static_cast<float>(eps));
}

void nv2_push_ar_rmsnorm_slice_f16(
    torch::Tensor partial,
    torch::Tensor norm_w,
    torch::Tensor out_slice,
    int64_t slice_start,
    int64_t slice_len,
    double eps) {
  c10::cuda::CUDAGuard guard(partial.device());
  const int M = static_cast<int>(partial.size(0));
  const int H = static_cast<int>(partial.size(1));
  TORCH_CHECK(H == 768, "nv2_push_ar_rmsnorm_slice_f16 expects H=768, got ", H);
  TORCH_CHECK((slice_start % 8) == 0 && (slice_len % 8) == 0);
  TORCH_CHECK((size_t)M * (size_t)H * 2ull <= kPushRankBytes, "M exceeds NV2 push buffer");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_push_ar_rmsnorm_slice_kernel<768><<<kPushCTAs, 96, 0, stream>>>(
      reinterpret_cast<const __half*>(partial.data_ptr()),
      reinterpret_cast<const __half*>(norm_w.data_ptr()),
      reinterpret_cast<__half*>(out_slice.data_ptr()),
      make_peer_push_ptrs(), g_ctx.d_push_epoch, M,
      static_cast<int>(slice_start >> 3), static_cast<int>(slice_len >> 3),
      static_cast<float>(eps));
}

void nv2_push_ar_f16(torch::Tensor out, torch::Tensor inp) {
  c10::cuda::CUDAGuard guard(inp.device());
  const uint32_t total_u4 = static_cast<uint32_t>(inp.numel() >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_push_ar_f16_kernel<<<kPushCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(inp.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      make_peer_push_ptrs(), g_ctx.d_push_epoch, total_u4);
}

void nv2_push_ar_hc_down_gate_f16(
    torch::Tensor inp, torch::Tensor out_down_silu, c10::optional<torch::Tensor> out_gate_r_opt) {
  c10::cuda::CUDAGuard guard(inp.device());
  const int M = static_cast<int>(inp.size(0));
  const int D = static_cast<int>(out_down_silu.size(1));
  const uint32_t stride_u4 = static_cast<uint32_t>(inp.size(1) >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  float* gate_ptr = out_gate_r_opt.has_value() ? out_gate_r_opt->data_ptr<float>() : nullptr;
  if (D == 320) {
    nv2_push_ar_hc_down_gate_kernel<320><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out_down_silu.data_ptr()),
        gate_ptr,
        make_peer_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M, stride_u4);
  } else if (D == 256) {
    nv2_push_ar_hc_down_gate_kernel<256><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out_down_silu.data_ptr()),
        gate_ptr,
        make_peer_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M, stride_u4);
  } else {
    TORCH_CHECK(false, "nv2_push_ar_hc_down_gate_f16 unsupported hc_lowrank=", D);
  }
}

void nv2_push_ar_branch_combine_norm_f16(
    torch::Tensor block_out_partial,
    torch::Tensor res_r,
    torch::Tensor gate_r,
    c10::optional<torch::Tensor> gamma_r_opt,
    torch::Tensor out_res_r,
    c10::optional<torch::Tensor> out_normed_r_opt,
    double eps) {
  c10::cuda::CUDAGuard guard(block_out_partial.device());
  const int M = static_cast<int>(block_out_partial.size(0));
  const int H = static_cast<int>(block_out_partial.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* gamma_ptr = gamma_r_opt.has_value()
                                ? reinterpret_cast<const __half*>(gamma_r_opt->data_ptr())
                                : nullptr;
  __half* normed_ptr = out_normed_r_opt.has_value()
                           ? reinterpret_cast<__half*>(out_normed_r_opt->data_ptr())
                           : nullptr;
  if (H == 2560) {
    nv2_push_ar_branch_combine_norm_kernel<2560><<<kPushCTAs, 320, 0, stream>>>(
        reinterpret_cast<const __half*>(block_out_partial.data_ptr()),
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        gate_r.data_ptr<float>(),
        gamma_ptr,
        reinterpret_cast<__half*>(out_res_r.data_ptr()),
        normed_ptr,
        make_peer_push_ptrs(), g_ctx.d_push_epoch, M, static_cast<float>(eps));
  } else if (H == 2048) {
    nv2_push_ar_branch_combine_norm_kernel<2048><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(block_out_partial.data_ptr()),
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        gate_r.data_ptr<float>(),
        gamma_ptr,
        reinterpret_cast<__half*>(out_res_r.data_ptr()),
        normed_ptr,
        make_peer_push_ptrs(), g_ctx.d_push_epoch, M, static_cast<float>(eps));
  } else {
    TORCH_CHECK(false, "nv2_push_ar_branch_combine_norm_f16 unsupported H=", H);
  }
}

void nv2_branch_hc_enter_f16(
    torch::Tensor full_hidden,
    torch::Tensor gamma_r,
    torch::Tensor out_res_r,
    torch::Tensor out_normed_r,
    double eps) {
  c10::cuda::CUDAGuard guard(full_hidden.device());
  const int M = static_cast<int>(full_hidden.size(0));
  if (M <= 0) return;
  const int H = static_cast<int>(out_res_r.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2560) {
    nv2_branch_hc_enter_kernel<2560><<<M, 320, 0, stream>>>(
        reinterpret_cast<const __half*>(full_hidden.data_ptr()),
        reinterpret_cast<const __half*>(gamma_r.data_ptr()),
        reinterpret_cast<__half*>(out_res_r.data_ptr()),
        reinterpret_cast<__half*>(out_normed_r.data_ptr()),
        g_ctx.rank, static_cast<float>(eps));
  } else if (H == 2048) {
    nv2_branch_hc_enter_kernel<2048><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(full_hidden.data_ptr()),
        reinterpret_cast<const __half*>(gamma_r.data_ptr()),
        reinterpret_cast<__half*>(out_res_r.data_ptr()),
        reinterpret_cast<__half*>(out_normed_r.data_ptr()),
        g_ctx.rank, static_cast<float>(eps));
  } else {
    TORCH_CHECK(false, "nv2_branch_hc_enter_f16 unsupported H=", H);
  }
}

template <int H, int D>
static void dispatch_down_gate_gemv(
    int M, const __half* x, const __half* w, __half* out_down, float* gate_ptr,
    PushPtrs ptrs, int stride_u4, cudaStream_t stream) {
  switch (M) {
    case 1:
      nv2_branch_hc_down_gate_gemv_push_ar_kernel<1, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 2:
      nv2_branch_hc_down_gate_gemv_push_ar_kernel<2, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 3:
      nv2_branch_hc_down_gate_gemv_push_ar_kernel<3, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 4:
      nv2_branch_hc_down_gate_hmma_push_ar_kernel<4, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 5:
      nv2_branch_hc_down_gate_hmma_push_ar_kernel<5, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 6:
      nv2_branch_hc_down_gate_hmma_push_ar_kernel<6, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 7:
      nv2_branch_hc_down_gate_hmma_push_ar_kernel<7, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    case 8:
      nv2_branch_hc_down_gate_hmma_push_ar_kernel<8, H, D><<<kPushCTAs, 256, 0, stream>>>(
          x, w, out_down, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, stride_u4);
      break;
    default:
      TORCH_CHECK(false, "nv2_branch_hc_down_gate_gemv_push_ar_f16 only supports 1<=M<=8");
  }
}

void nv2_branch_hc_down_gate_gemv_push_ar_f16(
    torch::Tensor x_norm_r,
    torch::Tensor w_down_gate_r,
    torch::Tensor out_down_silu,
    c10::optional<torch::Tensor> out_gate_r_opt) {
  c10::cuda::CUDAGuard guard(x_norm_r.device());
  const int M = static_cast<int>(x_norm_r.size(0));
  const int H = static_cast<int>(x_norm_r.size(1));
  const int D = static_cast<int>(out_down_silu.size(1));
  const int stride_u4 = static_cast<int>(w_down_gate_r.size(0) >> 3);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  float* gate_ptr = out_gate_r_opt.has_value() ? out_gate_r_opt->data_ptr<float>() : nullptr;
  auto ptrs = make_push_ptrs();
  const __half* xp = reinterpret_cast<const __half*>(x_norm_r.data_ptr());
  const __half* wp = reinterpret_cast<const __half*>(w_down_gate_r.data_ptr());
  __half* op = reinterpret_cast<__half*>(out_down_silu.data_ptr());
  if (H == 2560 && D == 320) {
    dispatch_down_gate_gemv<2560, 320>(M, xp, wp, op, gate_ptr, ptrs, stride_u4, stream);
  } else if (H == 2048 && D == 256) {
    if (M > 8 && M <= 64) {
      nv2_branch_hc_down_gate_hmma_m64_push_ar_kernel<<<kPushCTAs, 256, 0, stream>>>(
          xp, wp, op, gate_ptr, ptrs, g_ctx.d_push_epoch, g_ctx.rank, M, stride_u4);
    } else {
      dispatch_down_gate_gemv<2048, 256>(M, xp, wp, op, gate_ptr, ptrs, stride_u4, stream);
    }
  } else {
    TORCH_CHECK(false, "nv2_branch_hc_down_gate_gemv_push_ar_f16 unsupported (H,D)=(", H, ",", D, ")");
  }
}

template <int H, int D>
static void dispatch_up_mul_gemv(
    int M, const __half* down_silu, const __half* w_up_r, const __half* x_norm_r,
    __half* out_mixed, PushPtrs ptrs, cudaStream_t stream) {
  switch (M) {
    case 1:
      nv2_branch_hc_up_mul_push_ar_gemv_kernel<1, H, D><<<kPushCTAs, 256, 0, stream>>>(
          down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      break;
    case 2:
      nv2_branch_hc_up_mul_push_ar_gemv_kernel<2, H, D><<<kPushCTAs, 256, 0, stream>>>(
          down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      break;
    case 3:
      nv2_branch_hc_up_mul_push_ar_gemv_kernel<3, H, D><<<kPushCTAs, 256, 0, stream>>>(
          down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      break;
    case 4:
      if constexpr (H == 2048 && D == 256) {
        nv2_branch_hc_up_mul_hmma_push_ar_kernel<4, 2048, 256><<<kPushCTAs, 128, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      } else {
        nv2_branch_hc_up_mul_push_ar_gemv_kernel<4, H, D><<<kPushCTAs, 256, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      }
      break;
    case 5:
      if constexpr (H == 2048 && D == 256) {
        nv2_branch_hc_up_mul_hmma_push_ar_kernel<5, 2048, 256><<<kPushCTAs, 128, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      } else {
        nv2_branch_hc_up_mul_push_ar_gemv_kernel<5, H, D><<<kPushCTAs, 256, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      }
      break;
    case 6:
      if constexpr (H == 2048 && D == 256) {
        nv2_branch_hc_up_mul_hmma_push_ar_kernel<6, 2048, 256><<<kPushCTAs, 128, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      } else {
        nv2_branch_hc_up_mul_push_ar_gemv_kernel<6, H, D><<<kPushCTAs, 256, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      }
      break;
    case 7:
      if constexpr (H == 2048 && D == 256) {
        nv2_branch_hc_up_mul_hmma_push_ar_kernel<7, 2048, 256><<<kPushCTAs, 128, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      } else {
        nv2_branch_hc_up_mul_push_ar_gemv_kernel<7, H, D><<<kPushCTAs, 256, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      }
      break;
    case 8:
      if constexpr (H == 2048 && D == 256) {
        nv2_branch_hc_up_mul_hmma_push_ar_kernel<8, 2048, 256><<<kPushCTAs, 128, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      } else {
        nv2_branch_hc_up_mul_push_ar_gemv_kernel<8, H, D><<<kPushCTAs, 256, 0, stream>>>(
            down_silu, w_up_r, x_norm_r, out_mixed, ptrs, g_ctx.d_push_epoch, g_ctx.rank);
      }
      break;
    default:
      TORCH_CHECK(false, "nv2_branch_hc_up_mul_push_ar_gemv_f16 unsupported M=", M);
  }
}

void nv2_branch_hc_up_mul_push_ar_gemv_f16(
    torch::Tensor down_silu,
    torch::Tensor w_up_r,
    torch::Tensor x_norm_r,
    torch::Tensor out_mixed) {
  c10::cuda::CUDAGuard guard(down_silu.device());
  const int M = static_cast<int>(down_silu.size(0));
  const int H = static_cast<int>(x_norm_r.size(1));
  const int D = static_cast<int>(down_silu.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto ptrs = make_push_ptrs();
  const __half* dp = reinterpret_cast<const __half*>(down_silu.data_ptr());
  const __half* wp = reinterpret_cast<const __half*>(w_up_r.data_ptr());
  const __half* xp = reinterpret_cast<const __half*>(x_norm_r.data_ptr());
  __half* op = reinterpret_cast<__half*>(out_mixed.data_ptr());
  if (H == 2560 && D == 320) {
    dispatch_up_mul_gemv<2560, 320>(M, dp, wp, xp, op, ptrs, stream);
  } else if (H == 2048 && D == 256) {
    if (M > 8 && M <= 64) {
      nv2_branch_hc_up_mul_hmma_m64_push_ar_kernel<<<kPushCTAs, 256, 0, stream>>>(
          dp, wp, xp, op, make_peer_push_ptrs(), g_ctx.d_push_epoch, M);
    } else {
      dispatch_up_mul_gemv<2048, 256>(M, dp, wp, xp, op, ptrs, stream);
    }
  } else {
    TORCH_CHECK(false, "nv2_branch_hc_up_mul_push_ar_gemv_f16 unsupported (H,D)=(", H, ",", D, ")");
  }
}

void nv2_branch_hc_down_up_hmma_push_ar_f16(
    torch::Tensor x_norm_r,
    torch::Tensor w_down_gate_r,
    torch::Tensor w_up_r,
    torch::Tensor out_mixed,
    c10::optional<torch::Tensor> out_gate_r_opt) {
  c10::cuda::CUDAGuard guard(x_norm_r.device());
  const int M = static_cast<int>(x_norm_r.size(0));
  const int H = static_cast<int>(x_norm_r.size(1));
  const int D = static_cast<int>(w_up_r.size(1));
  TORCH_CHECK(H == 2048 && D == 256 && M >= 4 && M <= 64,
              "nv2_branch_hc_down_up_hmma_push_ar_f16 requires H=2048, D=256, 4<=M<=64");
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto ptrs = make_peer_push_ptrs();
  const __half* xp = reinterpret_cast<const __half*>(x_norm_r.data_ptr());
  const __half* wd = reinterpret_cast<const __half*>(w_down_gate_r.data_ptr());
  const __half* wu = reinterpret_cast<const __half*>(w_up_r.data_ptr());
  __half* om = reinterpret_cast<__half*>(out_mixed.data_ptr());
  float* og = out_gate_r_opt.has_value() ? out_gate_r_opt->data_ptr<float>() : nullptr;
  const bool do_gate = (og != nullptr && w_down_gate_r.size(0) > 256);
  switch (M) {
    case 4:
      nv2_branch_hc_down_up_hmma_push_ar_kernel<4><<<kPushCTAs, 256, 0, stream>>>(
          xp, wd, wu, om, og, g_ctx.d_hc_kpart, g_ctx.d_hc_kflag, g_ctx.d_hc_down_silu,
          g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, do_gate);
      break;
    case 5:
      nv2_branch_hc_down_up_hmma_push_ar_kernel<5><<<kPushCTAs, 256, 0, stream>>>(
          xp, wd, wu, om, og, g_ctx.d_hc_kpart, g_ctx.d_hc_kflag, g_ctx.d_hc_down_silu,
          g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, do_gate);
      break;
    case 6:
      nv2_branch_hc_down_up_hmma_push_ar_kernel<6><<<kPushCTAs, 256, 0, stream>>>(
          xp, wd, wu, om, og, g_ctx.d_hc_kpart, g_ctx.d_hc_kflag, g_ctx.d_hc_down_silu,
          g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, do_gate);
      break;
    case 7:
      nv2_branch_hc_down_up_hmma_push_ar_kernel<7><<<kPushCTAs, 256, 0, stream>>>(
          xp, wd, wu, om, og, g_ctx.d_hc_kpart, g_ctx.d_hc_kflag, g_ctx.d_hc_down_silu,
          g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, do_gate);
      break;
    case 8:
      nv2_branch_hc_down_up_hmma_push_ar_kernel<8><<<kPushCTAs, 256, 0, stream>>>(
          xp, wd, wu, om, og, g_ctx.d_hc_kpart, g_ctx.d_hc_kflag, g_ctx.d_hc_down_silu,
          g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, do_gate);
      break;
    default:
      if (M <= 16) {
        nv2_branch_hc_down_up_hmma_msplit_push_ar_kernel<8><<<kPushCTAs, 256, 0, stream>>>(
            xp, wd, wu, om, og, g_ctx.d_hc_down_silu,
            g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, M, do_gate);
      } else if (M <= 32) {
        nv2_branch_hc_down_up_hmma_msplit_push_ar_kernel<16><<<kPushCTAs, 256, 0, stream>>>(
            xp, wd, wu, om, og, g_ctx.d_hc_down_silu,
            g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, M, do_gate);
      } else {
        nv2_branch_hc_down_up_hmma_msplit_push_ar_kernel<32><<<kPushCTAs, 256, 0, stream>>>(
            xp, wd, wu, om, og, g_ctx.d_hc_down_silu,
            g_ctx.d_hc_s1_done, g_ctx.d_hc_gen, ptrs, g_ctx.d_push_epoch, g_ctx.rank, M, do_gate);
      }
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nv2_branch_hc_sig_mul_push_ar_f16(
    torch::Tensor up_r,
    torch::Tensor x_norm_r,
    torch::Tensor out_mixed) {
  c10::cuda::CUDAGuard guard(up_r.device());
  const int M = static_cast<int>(up_r.size(0));
  const int H = static_cast<int>(up_r.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2560) {
    nv2_branch_hc_sig_mul_push_ar_kernel<2560><<<kPushCTAs, 320, 0, stream>>>(
        reinterpret_cast<const __half*>(up_r.data_ptr()),
        reinterpret_cast<const __half*>(x_norm_r.data_ptr()),
        reinterpret_cast<__half*>(out_mixed.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else if (H == 2048) {
    nv2_branch_hc_sig_mul_push_ar_kernel<2048><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(up_r.data_ptr()),
        reinterpret_cast<const __half*>(x_norm_r.data_ptr()),
        reinterpret_cast<__half*>(out_mixed.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else {
    TORCH_CHECK(false, "nv2_branch_hc_sig_mul_push_ar_f16 unsupported H=", H);
  }
}

void nv2_branch_gather_f16(torch::Tensor res_r, torch::Tensor out_full) {
  c10::cuda::CUDAGuard guard(res_r.device());
  const int M = static_cast<int>(res_r.size(0));
  const int H = static_cast<int>(res_r.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2560) {
    nv2_branch_gather_kernel<2560><<<kPushCTAs, 320, 0, stream>>>(
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        reinterpret_cast<__half*>(out_full.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else if (H == 2048) {
    nv2_branch_gather_kernel<2048><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        reinterpret_cast<__half*>(out_full.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else {
    TORCH_CHECK(false, "nv2_branch_gather_f16 unsupported H=", H);
  }
}

void nv2_branch_mean_f16(torch::Tensor res_r, torch::Tensor out_mean) {
  c10::cuda::CUDAGuard guard(res_r.device());
  const int M = static_cast<int>(res_r.size(0));
  const int H = static_cast<int>(res_r.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2560) {
    nv2_branch_mean_kernel<2560><<<kPushCTAs, 320, 0, stream>>>(
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        reinterpret_cast<__half*>(out_mean.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else if (H == 2048) {
    nv2_branch_mean_kernel<2048><<<kPushCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(res_r.data_ptr()),
        reinterpret_cast<__half*>(out_mean.data_ptr()),
        make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank, M);
  } else {
    TORCH_CHECK(false, "nv2_branch_mean_f16 unsupported H=", H);
  }
}

void nv2_all_gather_hc_weights_f16(
    torch::Tensor w_down_r,
    torch::Tensor w_up_r,
    torch::Tensor out_w_down,
    torch::Tensor out_w_up) {
  c10::cuda::CUDAGuard guard(w_down_r.device());
  const int D = static_cast<int>(w_down_r.size(0));
  const int H = static_cast<int>(w_down_r.size(1));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2560 && D == 320) {
    nv2_all_gather_hc_weights_kernel<2560, 320><<<kPullCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_down_r.data_ptr()),
        reinterpret_cast<const __half*>(w_up_r.data_ptr()),
        reinterpret_cast<__half*>(out_w_down.data_ptr()),
        reinterpret_cast<__half*>(out_w_up.data_ptr()),
        make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank);
  } else if (H == 2048 && D == 256) {
    nv2_all_gather_hc_weights_kernel<2048, 256><<<kPullCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_down_r.data_ptr()),
        reinterpret_cast<const __half*>(w_up_r.data_ptr()),
        reinterpret_cast<__half*>(out_w_down.data_ptr()),
        reinterpret_cast<__half*>(out_w_up.data_ptr()),
        make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank);
  } else {
    TORCH_CHECK(false, "nv2_all_gather_hc_weights_f16 unsupported (H,D)=(", H, ",", D, ")");
  }
}

std::pair<torch::Tensor, std::vector<int64_t>> alloc_and_export_weight_arena(
    int dev_id, int num_blocks, int hidden_size, int hc_lowrank) {
  c10::cuda::CUDAGuard guard(dev_id);
  TORCH_CHECK(
      (hidden_size == 2560 && hc_lowrank == 320) ||
          (hidden_size == 2048 && hc_lowrank == 256),
      "Unsupported weight arena (H,D)=(", hidden_size, ",", hc_lowrank, ")");
  const size_t block_elems = 2ull * (size_t)hc_lowrank * (size_t)hidden_size;
  const size_t block_bytes = block_elems * 2ull;
  TORCH_CHECK(num_blocks > 0, "num_blocks must be > 0");
  if (g_ctx.local_weight_arena != nullptr) {
    TORCH_CHECK(
        g_ctx.weight_arena_blocks == num_blocks &&
            g_ctx.weight_arena_h == hidden_size &&
            g_ctx.weight_arena_d == hc_lowrank,
        "weight arena already allocated with different size");
  } else {
    check_cuda(cudaMalloc(&g_ctx.local_weight_arena, (size_t)num_blocks * block_bytes), "malloc weight_arena");
    g_ctx.weight_arena_blocks = num_blocks;
    g_ctx.weight_arena_h = hidden_size;
    g_ctx.weight_arena_d = hc_lowrank;
  }
  cudaIpcMemHandle_t h;
  check_cuda(cudaIpcGetMemHandle(&h, g_ctx.local_weight_arena), "ipc get weight_arena");
  std::vector<int64_t> hv(sizeof(cudaIpcMemHandle_t));
  const auto* bytes = reinterpret_cast<const uint8_t*>(&h);
  for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) hv[i] = bytes[i];
  auto opts = torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA, dev_id);
  torch::Tensor view = torch::from_blob(
      g_ctx.local_weight_arena,
      {static_cast<int64_t>(num_blocks), 2, static_cast<int64_t>(hc_lowrank) * static_cast<int64_t>(hidden_size)},
      opts);
  return {view, hv};
}

void open_weight_arena_handles(
    int dev_id, const std::vector<std::vector<int64_t>>& all_handles) {
  c10::cuda::CUDAGuard guard(dev_id);
  TORCH_CHECK(all_handles.size() == kNumGPU, "Expected 4 weight arena IPC handles");
  for (int p = 0; p < kNumGPU; ++p) {
    if (p == g_ctx.rank) {
      g_ctx.peer_weight_arena[p] = g_ctx.local_weight_arena;
      continue;
    }
    cudaIpcMemHandle_t h;
    auto* bytes = reinterpret_cast<uint8_t*>(&h);
    for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) {
      bytes[i] = static_cast<uint8_t>(all_handles[p][i]);
    }
    check_cuda(
        cudaIpcOpenMemHandle(&g_ctx.peer_weight_arena[p], h, cudaIpcMemLazyEnablePeerAccess),
        "open weight_arena");
  }
}

void nv2_direct_gather_hc_weights_f16(
    int block_idx,
    torch::Tensor out_w_down,
    torch::Tensor out_w_up,
    int num_ctas) {
  c10::cuda::CUDAGuard guard(out_w_down.device());
  TORCH_CHECK(block_idx >= 0 && block_idx < g_ctx.weight_arena_blocks, "invalid weight arena block_idx");
  ArenaPtrs ptrs;
  for (int p = 0; p < kNumGPU; ++p) {
    ptrs.data[p] = reinterpret_cast<const uint8_t*>(g_ctx.peer_weight_arena[p]);
  }
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int ctas = (num_ctas > 0 && num_ctas <= 80) ? num_ctas : 80;
  if (g_ctx.weight_arena_h == 2560 && g_ctx.weight_arena_d == 320) {
    nv2_direct_gather_hc_weights_kernel<2560, 320><<<ctas, 256, 0, stream>>>(
        ptrs,
        block_idx,
        reinterpret_cast<__half*>(out_w_down.data_ptr()),
        reinterpret_cast<__half*>(out_w_up.data_ptr()),
        g_ctx.rank);
  } else if (g_ctx.weight_arena_h == 2048 && g_ctx.weight_arena_d == 256) {
    nv2_direct_gather_hc_weights_kernel<2048, 256><<<ctas, 256, 0, stream>>>(
        ptrs,
        block_idx,
        reinterpret_cast<__half*>(out_w_down.data_ptr()),
        reinterpret_cast<__half*>(out_w_up.data_ptr()),
        g_ctx.rank);
  } else {
    TORCH_CHECK(false, "nv2_direct_gather_hc_weights_f16 unsupported arena geometry");
  }
}


void nv2_moe_sum_add_reduce_scatter_f16(
    torch::Tensor down_out,
    c10::optional<torch::Tensor> shared_out_opt,
    c10::optional<torch::Tensor> shared_gate_opt,
    torch::Tensor out_local) {
  c10::cuda::CUDAGuard guard(down_out.device());
  const uint32_t M = static_cast<uint32_t>(down_out.size(0));
  const uint32_t topk = static_cast<uint32_t>(down_out.size(1));
  const uint32_t H = static_cast<uint32_t>(down_out.size(2));
  const uint32_t H_u4 = H >> 3;
  const __half* shared_ptr = shared_out_opt.has_value()
                                 ? reinterpret_cast<const __half*>(shared_out_opt->data_ptr())
                                 : nullptr;
  const __half* gate_ptr = shared_gate_opt.has_value()
                               ? reinterpret_cast<const __half*>(shared_gate_opt->data_ptr())
                               : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_moe_sum_add_reduce_scatter_f16_kernel<<<kPullCTAs, 512, 0, stream>>>(
      reinterpret_cast<const __half*>(down_out.data_ptr()),
      shared_ptr,
      gate_ptr,
      reinterpret_cast<__half*>(out_local.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M, topk, H_u4);
}

void nv2_moe_unpermute_add_reduce_scatter_f16(
    torch::Tensor sorted_out,
    c10::optional<torch::Tensor> topk_weights_opt,
    torch::Tensor inv_perm_idx,
    c10::optional<torch::Tensor> shared_out_opt,
    c10::optional<torch::Tensor> shared_gate_opt,
    torch::Tensor out_local) {
  c10::cuda::CUDAGuard guard(sorted_out.device());
  const uint32_t M = static_cast<uint32_t>(inv_perm_idx.size(0));
  const uint32_t topk = static_cast<uint32_t>(inv_perm_idx.size(1));
  const uint32_t H = static_cast<uint32_t>(sorted_out.size(1));
  const uint32_t H_u4 = H >> 3;
  const int32_t max_sorted_rows = static_cast<int32_t>(sorted_out.size(0));
  const float* w_ptr = topk_weights_opt.has_value() ? topk_weights_opt->data_ptr<float>() : nullptr;
  const __half* shared_ptr = shared_out_opt.has_value()
                                 ? reinterpret_cast<const __half*>(shared_out_opt->data_ptr())
                                 : nullptr;
  const __half* gate_ptr = shared_gate_opt.has_value()
                               ? reinterpret_cast<const __half*>(shared_gate_opt->data_ptr())
                               : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_moe_unpermute_add_reduce_scatter_f16_kernel<<<kPullCTAs, 512, 0, stream>>>(
      reinterpret_cast<const __half*>(sorted_out.data_ptr()),
      w_ptr,
      inv_perm_idx.data_ptr<int32_t>(),
      shared_ptr,
      gate_ptr,
      reinterpret_cast<__half*>(out_local.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M, topk, H_u4, max_sorted_rows);
}


// ============================================================================
// 11. FUSED 1-Kernel Local Row-Argmax + Lamport 1-Shot P2P Top-1 Exchange
//     Input:  local_logits [M, V_stride] FP16 (only cols [0, valid_cols) valid)
//     Output: out_ids [M] int64 exact global argmax (lowest global ID on ties)
//     Constant kPushCTAs=32, 256 threads/CTA, lockstep with all Lamport ops.
// ============================================================================
__global__ void __launch_bounds__(256, 2)
nv2_local_top1_f16_kernel(
    const __half* __restrict__ local_logits,
    int64_t* __restrict__ out_ids,
    PushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int rank,
    int M,
    int V_stride,
    int valid_cols,
    int shard_start,
    bool vec_aligned) {
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  uint4* push_p[kNumGPU];
  uint4* poll_p[kNumGPU];
#pragma unroll
  for (int p = 0; p < kNumGPU; ++p) {
    push_p[p] = reinterpret_cast<uint4*>(ptrs.data[p] + epoch_off + (size_t)rank * kPushRankBytes);
    poll_p[p] = reinterpret_cast<uint4*>(ptrs.data[rank] + epoch_off + (size_t)p * kPushRankBytes);
  }

  __shared__ float s_val[8];
  __shared__ int s_col[8];

  // Stage 1: scan all rows assigned to this CTA and push (best_val, global_id) to all 4 peers
  for (int m = blockIdx.x; m < M; m += kPushCTAs) {
    const __half* row = local_logits + (size_t)m * (size_t)V_stride;
    float best_val = -INFINITY;
    int best_col = 0;

    if (vec_aligned) {
      const int valid_u4 = valid_cols >> 3;
      const uint4* row_u4 = reinterpret_cast<const uint4*>(row);
      for (int i = tid; i < valid_u4; i += 256) {
        const uint4 raw = __ldg(row_u4 + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const int base = i << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          const int c0 = base + (j << 1);
          if (f.x > best_val || (f.x == best_val && c0 < best_col)) {
            best_val = f.x;
            best_col = c0;
          }
          const int c1 = c0 + 1;
          if (f.y > best_val || (f.y == best_val && c1 < best_col)) {
            best_val = f.y;
            best_col = c1;
          }
        }
      }
      const int tail_start = valid_u4 << 3;
      for (int c = tail_start + tid; c < valid_cols; c += 256) {
        const float f = __half2float(__ldg(row + c));
        if (f > best_val || (f == best_val && c < best_col)) {
          best_val = f;
          best_col = c;
        }
      }
    } else {
      for (int c = tid; c < valid_cols; c += 256) {
        const float f = __half2float(__ldg(row + c));
        if (f > best_val || (f == best_val && c < best_col)) {
          best_val = f;
          best_col = c;
        }
      }
    }

    // Warp reduction (prefer lower col on tie)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, best_val, off);
      const int oc = __shfl_xor_sync(0xffffffff, best_col, off);
      if (ov > best_val || (ov == best_val && oc < best_col)) {
        best_val = ov;
        best_col = oc;
      }
    }
    if (lane == 0) {
      s_val[warp] = best_val;
      s_col[warp] = best_col;
    }
    __syncthreads();

    if (tid == 0) {
      float bv = s_val[0];
      int bc = s_col[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_val[w] > bv || (s_val[w] == bv && s_col[w] < bc)) {
          bv = s_val[w];
          bc = s_col[w];
        }
      }
      uint32_t vbits = __float_as_uint(bv);
      if (vbits == 0u) vbits = 0x80000000u;  // -0.0f == +0.0f in IEEE-754, non-zero sentinel
      const uint32_t gid_p1 = static_cast<uint32_t>(shard_start + bc) + 1u;
      const uint4 pkt = make_uint4(vbits, gid_p1, 1u, 1u);
#pragma unroll
      for (int p = 0; p < kNumGPU; ++p) {
        st_vol_u4(push_p[p] + m, pkt);
      }
    }
    __syncthreads();
  }

  // Stage 2: poll 4 peer winners for each row assigned to this CTA, pick global argmax
  if (tid == 0) {
    for (int m = blockIdx.x; m < M; m += kPushCTAs) {
      uint4 v0, v1, v2, v3;
      do {
        v0 = ld_vol_u4(poll_p[0] + m);
        v1 = ld_vol_u4(poll_p[1] + m);
        v2 = ld_vol_u4(poll_p[2] + m);
        v3 = ld_vol_u4(poll_p[3] + m);
      } while (v0.x == 0u || v0.y == 0u || v0.z == 0u || v0.w == 0u ||
               v1.x == 0u || v1.y == 0u || v1.z == 0u || v1.w == 0u ||
               v2.x == 0u || v2.y == 0u || v2.z == 0u || v2.w == 0u ||
               v3.x == 0u || v3.y == 0u || v3.z == 0u || v3.w == 0u);
      st_vol_u4(poll_p[0] + m, z4);
      st_vol_u4(poll_p[1] + m, z4);
      st_vol_u4(poll_p[2] + m, z4);
      st_vol_u4(poll_p[3] + m, z4);

      const float f0 = __uint_as_float(v0.x);
      const float f1 = __uint_as_float(v1.x);
      const float f2 = __uint_as_float(v2.x);
      const float f3 = __uint_as_float(v3.x);
      float wv = f0;
      uint32_t wi = v0.y;
      if (f1 > wv) { wv = f1; wi = v1.y; }
      if (f2 > wv) { wv = f2; wi = v2.y; }
      if (f3 > wv) { wv = f3; wi = v3.y; }
      out_ids[m] = static_cast<int64_t>(wi - 1u);
    }
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

void nv2_local_top1_f16(
    torch::Tensor local_logits,
    int64_t valid_cols,
    int64_t shard_start,
    torch::Tensor out_ids) {
  c10::cuda::CUDAGuard guard(local_logits.device());
  const int M = static_cast<int>(local_logits.size(0));
  const int V_stride = static_cast<int>(local_logits.stride(0));
  TORCH_CHECK(M > 0 && static_cast<size_t>(M) * sizeof(uint4) <= kPushRankBytes,
              "nv2_local_top1_f16 M out of range");
  TORCH_CHECK(valid_cols > 0 && valid_cols <= local_logits.size(1),
              "nv2_local_top1_f16 valid_cols out of range");
  const uintptr_t ptr_val = reinterpret_cast<uintptr_t>(local_logits.data_ptr());
  const bool vec_aligned = ((ptr_val & 15u) == 0u) && ((V_stride & 7) == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_local_top1_f16_kernel<<<kPushCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(local_logits.data_ptr()),
      out_ids.data_ptr<int64_t>(),
      make_push_ptrs(), g_ctx.d_push_epoch, g_ctx.rank,
      M, V_stride, static_cast<int>(valid_cols), static_cast<int>(shard_start),
      vec_aligned);
}


// ============================================================================
// 14. NV2 Rank-0 Binary-Exact Broadcast (arbitrary uint32 words, Pull region)
//     100% CUDA-graph safe, supports zeros/arbitrary bit patterns (int64/fp32).
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_broadcast_rank0_u32_kernel(
    uint32_t* __restrict__ buf,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t n_u32) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;

  if (rank == 0) {
    uint32_t* my_slot = reinterpret_cast<uint32_t*>(ptrs.data[0] + slot_off);
    for (uint32_t i = tid; i < n_u32; i += stride) {
      my_slot[i] = buf[i];
    }
  }

  grid_p2p_barrier(ptrs, rank, step);

  if (rank != 0) {
    const uint32_t* src0 = reinterpret_cast<const uint32_t*>(ptrs.data[0] + slot_off);
    for (uint32_t i = tid; i < n_u32; i += stride) {
      buf[i] = src0[i];
    }
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

void nv2_broadcast_rank0_u32(torch::Tensor buf) {
  c10::cuda::CUDAGuard guard(buf.device());
  TORCH_CHECK(buf.is_cuda() && buf.is_contiguous(), "nv2_broadcast_rank0_u32 requires contiguous CUDA tensor");
  const size_t nbytes = static_cast<size_t>(buf.numel()) * buf.element_size();
  TORCH_CHECK((nbytes & 3u) == 0 && nbytes <= kPullSlotBytes,
              "nv2_broadcast_rank0_u32 nbytes must be multiple of 4 and <= kPullSlotBytes");
  if (nbytes == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_broadcast_rank0_u32_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<uint32_t*>(buf.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank,
      static_cast<uint32_t>(nbytes >> 2));
}

// ============================================================================
// 15. NV2 Dim-1 FP16->FP32 AllGather: inp [M, N_local] -> out [M, 4*N_local]
//     Replaces NCCL all_gather + .float() in materialize_full_logits (~35us vs 380us).
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_all_gather_dim1_f16_to_f32_kernel(
    const __half* __restrict__ inp,
    float* __restrict__ out,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    int M,
    uint32_t n_local_u4,
    uint32_t out_cols) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 256u;
  const uint32_t total_u4 = (uint32_t)M * n_local_u4;

  const uint4* src = reinterpret_cast<const uint4*>(inp);
  uint4* my_slot = reinterpret_cast<uint4*>(ptrs.data[rank] + slot_off);
  for (uint32_t i = tid; i < total_u4; i += stride) {
    my_slot[i] = src[i];
  }

  grid_p2p_barrier(ptrs, rank, step);

  const uint4* p0 = reinterpret_cast<const uint4*>(ptrs.data[0] + slot_off);
  const uint4* p1 = reinterpret_cast<const uint4*>(ptrs.data[1] + slot_off);
  const uint4* p2 = reinterpret_cast<const uint4*>(ptrs.data[2] + slot_off);
  const uint4* p3 = reinterpret_cast<const uint4*>(ptrs.data[3] + slot_off);
  const uint32_t n_local = n_local_u4 << 3;

  auto write_u4_f32 = [&](uint4 v, int m, uint32_t col_base) {
    if (col_base >= out_cols) return;
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float* dst = out + (size_t)m * out_cols + col_base;
    if (col_base + 8u <= out_cols) {
      float2 f0 = __half22float2(h2[0]);
      float2 f1 = __half22float2(h2[1]);
      float2 f2 = __half22float2(h2[2]);
      float2 f3 = __half22float2(h2[3]);
      *reinterpret_cast<float4*>(dst)     = make_float4(f0.x, f0.y, f1.x, f1.y);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
      float vals[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fj = __half22float2(h2[j]);
        vals[2 * j] = fj.x;
        vals[2 * j + 1] = fj.y;
      }
      for (uint32_t k = 0; k < 8u && col_base + k < out_cols; ++k) {
        dst[k] = vals[k];
      }
    }
  };

  for (uint32_t i = tid; i < total_u4; i += stride) {
    const int m = static_cast<int>(i / n_local_u4);
    const uint32_t c = (i - (uint32_t)m * n_local_u4) << 3;
    write_u4_f32(p0[i], m, 0u * n_local + c);
    write_u4_f32(p1[i], m, 1u * n_local + c);
    write_u4_f32(p2[i], m, 2u * n_local + c);
    write_u4_f32(p3[i], m, 3u * n_local + c);
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

void nv2_all_gather_dim1_f16_to_f32(torch::Tensor local_in, torch::Tensor full_out) {
  c10::cuda::CUDAGuard guard(local_in.device());
  TORCH_CHECK(local_in.is_cuda() && local_in.dtype() == torch::kFloat16 && local_in.is_contiguous() && local_in.dim() == 2);
  TORCH_CHECK(full_out.is_cuda() && full_out.dtype() == torch::kFloat32 && full_out.is_contiguous() && full_out.dim() == 2);
  const int M = static_cast<int>(local_in.size(0));
  const int N_local = static_cast<int>(local_in.size(1));
  const int out_cols = static_cast<int>(full_out.size(1));
  TORCH_CHECK((N_local & 7) == 0 && full_out.size(0) == M && out_cols <= 4 * N_local);
  const size_t local_bytes = (size_t)M * N_local * sizeof(__half);
  TORCH_CHECK(local_bytes <= kPullSlotBytes, "nv2_all_gather_dim1_f16_to_f32 exceeds pull slot");
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_all_gather_dim1_f16_to_f32_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(local_in.data_ptr()),
      full_out.data_ptr<float>(),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank,
      M, static_cast<uint32_t>(N_local >> 3), static_cast<uint32_t>(out_cols));
}


// ============================================================================
// 19. Vectorized FP16 HC sig_mul_mean (single-GPU + Fused NV2 Push AllGather)
//     Computes y[m, h] = 0.25 * sum_{c=0..3} sigmoid(up[m, c*H+h]) * x[m, c*H+h]
//     Replaces slow torch.compile Triton + separate nv2_all_gather in 8K prefill.
// ============================================================================
__device__ __forceinline__ uint4 hc_sig_mul_mean_u4(
    uint4 u0, uint4 x0, uint4 u1, uint4 x1,
    uint4 u2, uint4 x2, uint4 u3, uint4 x3) {
  auto lane = [](uint32_t au0, uint32_t ax0, uint32_t au1, uint32_t ax1,
                 uint32_t au2, uint32_t ax2, uint32_t au3, uint32_t ax3) -> uint32_t {
    float2 fu0 = __half22float2(*reinterpret_cast<const __half2*>(&au0));
    float2 fx0 = __half22float2(*reinterpret_cast<const __half2*>(&ax0));
    float2 fu1 = __half22float2(*reinterpret_cast<const __half2*>(&au1));
    float2 fx1 = __half22float2(*reinterpret_cast<const __half2*>(&ax1));
    float2 fu2 = __half22float2(*reinterpret_cast<const __half2*>(&au2));
    float2 fx2 = __half22float2(*reinterpret_cast<const __half2*>(&ax2));
    float2 fu3 = __half22float2(*reinterpret_cast<const __half2*>(&au3));
    float2 fx3 = __half22float2(*reinterpret_cast<const __half2*>(&ax3));
    float ox = (fx0.x / (1.0f + __expf(-fu0.x)) +
                fx1.x / (1.0f + __expf(-fu1.x)) +
                fx2.x / (1.0f + __expf(-fu2.x)) +
                fx3.x / (1.0f + __expf(-fu3.x))) * 0.25f;
    float oy = (fx0.y / (1.0f + __expf(-fu0.y)) +
                fx1.y / (1.0f + __expf(-fu1.y)) +
                fx2.y / (1.0f + __expf(-fu2.y)) +
                fx3.y / (1.0f + __expf(-fu3.y))) * 0.25f;
    __half2 h2 = __floats2half2_rn(ox, oy);
    return *reinterpret_cast<uint32_t*>(&h2);
  };
  uint4 out;
  out.x = lane(u0.x, x0.x, u1.x, x1.x, u2.x, x2.x, u3.x, x3.x);
  out.y = lane(u0.y, x0.y, u1.y, x1.y, u2.y, x2.y, u3.y, x3.y);
  out.z = lane(u0.z, x0.z, u1.z, x1.z, u2.z, x2.z, u3.z, x3.z);
  out.w = lane(u0.w, x0.w, u1.w, x1.w, u2.w, x2.w, u3.w, x3.w);
  return out;
}

__global__ void __launch_bounds__(256, 2)
hc_sig_mul_mean_f16_kernel(
    const __half* __restrict__ up,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    uint32_t total_u4,
    uint32_t h_u4) {
  const uint4* up_u4 = reinterpret_cast<const uint4*>(up);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  uint4* dst = reinterpret_cast<uint4*>(out);
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  const uint32_t stride = gridDim.x * 256u;
  const bool pow2_256 = (h_u4 == 256u);
  for (uint32_t i = tid; i < total_u4; i += stride) {
    const uint32_t m = pow2_256 ? (i >> 8) : (i / h_u4);
    const uint32_t hu = pow2_256 ? (i & 255u) : (i - m * h_u4);
    const size_t base = (size_t)m * (4u * h_u4) + hu;
    dst[i] = hc_sig_mul_mean_u4(
        up_u4[base], x_u4[base],
        up_u4[base + h_u4], x_u4[base + h_u4],
        up_u4[base + 2u * h_u4], x_u4[base + 2u * h_u4],
        up_u4[base + 3u * h_u4], x_u4[base + 3u * h_u4]);
  }
}

__global__ void __launch_bounds__(512, 1)
nv2_hc_sig_mul_mean_push_ag_f16_kernel(
    const __half* __restrict__ up,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t shard_u4,
    uint32_t h_u4) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t slot = step % kPullSlots;
  const size_t slot_off = (size_t)slot * kPullSlotBytes;

  const uint4* up_u4 = reinterpret_cast<const uint4*>(up);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  uint4* dst = reinterpret_cast<uint4*>(out);
  uint4* dst_self = dst + (size_t)rank * shard_u4;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  uint4* peer1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot_off) + (size_t)rank * shard_u4;
  uint4* peer2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot_off) + (size_t)rank * shard_u4;
  uint4* peer3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot_off) + (size_t)rank * shard_u4;

  const uint32_t tid = blockIdx.x * 512u + threadIdx.x;
  const uint32_t stride = kPullCTAs * 512u;
  const bool pow2_256 = (h_u4 == 256u);

  // Stage 1: Compute y in registers and simultaneously store local + 3-peer NV2 push!
  for (uint32_t i = tid; i < shard_u4; i += stride) {
    const uint32_t m = pow2_256 ? (i >> 8) : (i / h_u4);
    const uint32_t hu = pow2_256 ? (i & 255u) : (i - m * h_u4);
    const size_t base = (size_t)m * (4u * h_u4) + hu;
    const uint4 y = hc_sig_mul_mean_u4(
        up_u4[base], x_u4[base],
        up_u4[base + h_u4], x_u4[base + h_u4],
        up_u4[base + 2u * h_u4], x_u4[base + 2u * h_u4],
        up_u4[base + 3u * h_u4], x_u4[base + 3u * h_u4]);
    dst_self[i] = y;
    peer1[i] = y;
    peer2[i] = y;
    peer3[i] = y;
  }

  grid_p2p_barrier(ptrs, rank, step);

  // Stage 2: 100% local HBM copy (800 GB/s) of the 3 peer shards into out!
  const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
  const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
  const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
  uint4* d1 = dst + (size_t)p1 * shard_u4;
  uint4* d2 = dst + (size_t)p2 * shard_u4;
  uint4* d3 = dst + (size_t)p3 * shard_u4;
  for (uint32_t i = tid; i < shard_u4; i += stride) {
    const uint4 v1 = s1[i];
    const uint4 v2 = s2[i];
    const uint4 v3 = s3[i];
    d1[i] = v1;
    d2[i] = v2;
    d3[i] = v3;
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

void hc_sig_mul_mean_f16(torch::Tensor up, torch::Tensor x, torch::Tensor out) {
  c10::cuda::CUDAGuard guard(up.device());
  TORCH_CHECK(up.is_cuda() && x.is_cuda() && out.is_cuda());
  TORCH_CHECK(up.dtype() == torch::kFloat16 && x.dtype() == torch::kFloat16 && out.dtype() == torch::kFloat16);
  TORCH_CHECK(up.is_contiguous() && x.is_contiguous() && out.is_contiguous());
  const int M = static_cast<int>(out.size(0));
  const int H = static_cast<int>(out.size(1));
  TORCH_CHECK((H & 7) == 0 && up.size(0) == M && up.size(1) == 4 * H && x.sizes() == up.sizes());
  if (M == 0) return;
  const uint32_t h_u4 = static_cast<uint32_t>(H >> 3);
  const uint32_t total_u4 = static_cast<uint32_t>(M) * h_u4;
  const uint32_t blocks = std::min<uint32_t>(std::max<uint32_t>(1u, (total_u4 + 255u) / 256u), 320u);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  hc_sig_mul_mean_f16_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(up.data_ptr()),
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      total_u4, h_u4);
}

void nv2_hc_sig_mul_mean_push_ag_f16(torch::Tensor up, torch::Tensor x, torch::Tensor out) {
  c10::cuda::CUDAGuard guard(up.device());
  TORCH_CHECK(g_ctx.initialized, "NV2 not initialized");
  TORCH_CHECK(up.is_cuda() && x.is_cuda() && out.is_cuda());
  TORCH_CHECK(up.dtype() == torch::kFloat16 && x.dtype() == torch::kFloat16 && out.dtype() == torch::kFloat16);
  TORCH_CHECK(up.is_contiguous() && x.is_contiguous() && out.is_contiguous());
  const int M_shard = static_cast<int>(up.size(0));
  const int H = static_cast<int>(out.size(1));
  TORCH_CHECK((H & 7) == 0 && up.size(1) == 4 * H && x.sizes() == up.sizes());
  TORCH_CHECK(out.size(0) == M_shard * 4);
  const size_t total_bytes = (size_t)M_shard * 4 * H * sizeof(__half);
  TORCH_CHECK(total_bytes <= kPullSlotBytes, "nv2_hc_sig_mul_mean_push_ag_f16 exceeds pull slot");
  if (M_shard == 0) return;
  const uint32_t h_u4 = static_cast<uint32_t>(H >> 3);
  const uint32_t shard_u4 = static_cast<uint32_t>(M_shard) * h_u4;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_hc_sig_mul_mean_push_ag_f16_kernel<<<kPullCTAs, 512, 0, stream>>>(
      reinterpret_cast<const __half*>(up.data_ptr()),
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, shard_u4, h_u4);
}

// ============================================================================
// 20. Large-M Fused HC Apply Gate + Grouped GemmaRMSNorm (single-GPU, FP16)
//     Preserves exact FP16 rounding boundary before RMSNorm; works on NVLink+PCIe.
// ============================================================================
template <int H>
__global__ void __launch_bounds__(H / 16, 4)
hc_apply_gate_gemma_rmsnorm_f16_kernel(
    const __half* __restrict__ y,
    const __half* __restrict__ residual,
    const __half* __restrict__ gate_logits,  // [M, 4]
    const __half* __restrict__ gamma,        // [4*H]
    __half* __restrict__ out,                // [M, 4*H]
    __half* __restrict__ normed,             // [M, 4*H]
    float eps) {
  constexpr int kThreads = H / 16;  // 128 for H=2048, 160 for H=2560
  constexpr int kWarps = kThreads / 32;
  const int row = blockIdx.x >> 2;
  const int branch = blockIdx.x & 3;
  const int t = threadIdx.x;
  const int warp_id = t >> 5;
  const int lane_id = t & 31;

  const float g = __half2float(gate_logits[blockIdx.x]);
  const float a = 2.0f / (1.0f + __expf(-g * 0.25f));

  const uint4* yp = reinterpret_cast<const uint4*>(y + (size_t)row * H);
  const uint4* rp = reinterpret_cast<const uint4*>(residual + (size_t)row * (4 * H) + (size_t)branch * H);
  const uint4* gp = reinterpret_cast<const uint4*>(gamma + (size_t)branch * H);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)row * (4 * H) + (size_t)branch * H);
  uint4* np = reinterpret_cast<uint4*>(normed + (size_t)row * (4 * H) + (size_t)branch * H);

  uint4 x_comb[2];
  uint4 w_vec[2];
  float sum_sq = 0.0f;

  auto comb_u4 = [a](uint4 rv, uint4 yv, float& sq) -> uint4 {
    auto step = [a, &sq](uint32_t r32, uint32_t y32) -> uint32_t {
      float2 fr = __half22float2(*reinterpret_cast<const __half2*>(&r32));
      float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y32));
      __half2 ch = __floats2half2_rn(fr.x + a * fy.x, fr.y + a * fy.y);
      float2 fc = __half22float2(ch);
      sq += fc.x * fc.x + fc.y * fc.y;
      return *reinterpret_cast<uint32_t*>(&ch);
    };
    uint4 o;
    o.x = step(rv.x, yv.x);
    o.y = step(rv.y, yv.y);
    o.z = step(rv.z, yv.z);
    o.w = step(rv.w, yv.w);
    return o;
  };

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int idx = t + j * kThreads;
    const uint4 rv = rp[idx];
    const uint4 yv = yp[idx];
    w_vec[j] = gp[idx];
    x_comb[j] = comb_u4(rv, yv, sum_sq);
    op[idx] = x_comb[j];
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  __shared__ float smem[8];
  if (lane_id == 0) smem[warp_id] = sum_sq;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane_id < kWarps) ? smem[lane_id] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane_id == 0) {
      smem[0] = rsqrtf(v * (1.0f / float(H)) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = smem[0];

  auto norm_u4 = [inv_rms](uint4 xv, uint4 wv) -> uint4 {
    auto step = [inv_rms](uint32_t x32, uint32_t w32) -> uint32_t {
      float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x32));
      float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&w32));
      __half2 oh = __floats2half2_rn(fx.x * inv_rms * (1.0f + fw.x),
                                     fx.y * inv_rms * (1.0f + fw.y));
      return *reinterpret_cast<uint32_t*>(&oh);
    };
    uint4 o;
    o.x = step(xv.x, wv.x);
    o.y = step(xv.y, wv.y);
    o.z = step(xv.z, wv.z);
    o.w = step(xv.w, wv.w);
    return o;
  };

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int idx = t + j * kThreads;
    np[idx] = norm_u4(x_comb[j], w_vec[j]);
  }
}

template <int H>
__global__ void __launch_bounds__(256, 4)
hc_gate_dot4_f16_kernel(
    const __half* __restrict__ normed_residual,  // [M, 4*H]
    const __half* __restrict__ inject_weight,    // [4, 4*H]
    __half* __restrict__ gate_logits) {          // [M, 4]
  constexpr int kTotalU4 = (4 * H) >> 3;  // 1024 for H=2048, 1280 for H=2560
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const uint4* np = reinterpret_cast<const uint4*>(normed_residual + (size_t)row * (4 * H));
  const uint4* w0 = reinterpret_cast<const uint4*>(inject_weight + (size_t)0 * (4 * H));
  const uint4* w1 = reinterpret_cast<const uint4*>(inject_weight + (size_t)1 * (4 * H));
  const uint4* w2 = reinterpret_cast<const uint4*>(inject_weight + (size_t)2 * (4 * H));
  const uint4* w3 = reinterpret_cast<const uint4*>(inject_weight + (size_t)3 * (4 * H));

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  auto dot_u4 = [](uint4 x, uint4 w) -> float {
    float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&x.x));
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
    float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&x.y));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
    float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&x.z));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
    float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&x.w));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
    return x0.x * w0.x + x0.y * w0.y + x1.x * w1.x + x1.y * w1.y +
           x2.x * w2.x + x2.y * w2.y + x3.x * w3.x + x3.y * w3.y;
  };

#pragma unroll
  for (int i = tid; i < kTotalU4; i += 256) {
    const uint4 xv = np[i];
    a0 += dot_u4(xv, __ldg(w0 + i));
    a1 += dot_u4(xv, __ldg(w1 + i));
    a2 += dot_u4(xv, __ldg(w2 + i));
    a3 += dot_u4(xv, __ldg(w3 + i));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, off);
    a1 += __shfl_xor_sync(0xffffffffu, a1, off);
    a2 += __shfl_xor_sync(0xffffffffu, a2, off);
    a3 += __shfl_xor_sync(0xffffffffu, a3, off);
  }

  __shared__ float smem[4][8];
  if (lane_id == 0) {
    smem[0][warp_id] = a0;
    smem[1][warp_id] = a1;
    smem[2][warp_id] = a2;
    smem[3][warp_id] = a3;
  }
  __syncthreads();
  if (tid < 4) {
    float s = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3] +
              smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
    gate_logits[(size_t)row * 4 + tid] = __float2half_rn(s);
  }
}


// ============================================================================
// Wave 3A: Fused HC SigMulMean Push-AG + GateDot4 (eliminates 2.62 GB HBM read!)
//   For H=2048 (h_u4=256), each half-block (256 threads = 8 warps) processes 1
//   complete row across all 4 branches while x0..x3 are ALREADY in registers,
//   computing gate_logits[m, 0..3] overlapped 100% with the 3-peer NVLink push!
// ============================================================================
__global__ void __launch_bounds__(256, 1)
nv2_hc_sig_mul_mean_push_ag_gate_f16_kernel(
    const __half* __restrict__ up,
    const __half* __restrict__ x,
    const __half* __restrict__ inject_weight,  // [4, 4*H] (64 KB, L1-cached!)
    __half* __restrict__ out,
    __half* __restrict__ gate_out,             // [M_local, 4]
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank,
    uint32_t M_local,
    uint32_t h_u4,
    int zc_data_slot) {
  const uint32_t step = d_step[blockIdx.x];
  const uint32_t data_slot = (zc_data_slot >= 0) ? (uint32_t)zc_data_slot : (step % kPullSlots);
  const size_t slot_off = (size_t)data_slot * kPullSlotBytes;
  const uint32_t shard_u4 = M_local * h_u4;

  const uint4* up_u4 = reinterpret_cast<const uint4*>(up);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w0_u4 = reinterpret_cast<const uint4*>(inject_weight);
  const uint4* w1_u4 = w0_u4 + 4u * h_u4;
  const uint4* w2_u4 = w0_u4 + 8u * h_u4;
  const uint4* w3_u4 = w0_u4 + 12u * h_u4;
  uint4* dst = (out != nullptr) ? reinterpret_cast<uint4*>(out)
                                : reinterpret_cast<uint4*>(ptrs.data[rank] + slot_off);
  uint4* dst_self = dst + (size_t)rank * shard_u4;

  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  uint4* peer1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot_off) + (size_t)rank * shard_u4;
  uint4* peer2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot_off) + (size_t)rank * shard_u4;
  uint4* peer3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot_off) + (size_t)rank * shard_u4;

  // h_u4 == 256 (H == 2048): 256 threads = 1 full row/iter (zero cross-row sync, optimal NV2 TX pressure!)
  const uint32_t hu = threadIdx.x;        // 0..255
  const uint32_t w_id = hu >> 5;          // 0..7
  const uint32_t lane = hu & 31u;

  __shared__ float s_g[8][4];

  auto dot_u4 = [](uint4 xv, uint4 wv) -> float {
    float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
    float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
    float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
    float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
    return fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
           fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
           fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
           fmaf(x3.x, w3.x, x3.y * w3.y)))))));
  };

  for (uint32_t m = blockIdx.x; m < M_local; m += kPullCTAs) {
    const uint32_t i = m * 256u + hu;
    const size_t base = (size_t)m * 1024u + hu;
    const uint4 x0 = x_u4[base];
    const uint4 x1 = x_u4[base + 256u];
    const uint4 x2 = x_u4[base + 512u];
    const uint4 x3 = x_u4[base + 768u];
    const uint4 y = hc_sig_mul_mean_u4(
        up_u4[base], x0,
        up_u4[base + 256u], x1,
        up_u4[base + 512u], x2,
        up_u4[base + 768u], x3);
    dst_self[i] = y;
    peer1[i] = y;
    peer2[i] = y;
    peer3[i] = y;

    float g0 = dot_u4(x0, __ldg(w0_u4 + hu)) + dot_u4(x1, __ldg(w0_u4 + 256u + hu)) +
               dot_u4(x2, __ldg(w0_u4 + 512u + hu)) + dot_u4(x3, __ldg(w0_u4 + 768u + hu));
    float g1 = dot_u4(x0, __ldg(w1_u4 + hu)) + dot_u4(x1, __ldg(w1_u4 + 256u + hu)) +
               dot_u4(x2, __ldg(w1_u4 + 512u + hu)) + dot_u4(x3, __ldg(w1_u4 + 768u + hu));
    float g2 = dot_u4(x0, __ldg(w2_u4 + hu)) + dot_u4(x1, __ldg(w2_u4 + 256u + hu)) +
               dot_u4(x2, __ldg(w2_u4 + 512u + hu)) + dot_u4(x3, __ldg(w2_u4 + 768u + hu));
    float g3 = dot_u4(x0, __ldg(w3_u4 + hu)) + dot_u4(x1, __ldg(w3_u4 + 256u + hu)) +
               dot_u4(x2, __ldg(w3_u4 + 512u + hu)) + dot_u4(x3, __ldg(w3_u4 + 768u + hu));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      g0 += __shfl_xor_sync(0xffffffffu, g0, off);
      g1 += __shfl_xor_sync(0xffffffffu, g1, off);
      g2 += __shfl_xor_sync(0xffffffffu, g2, off);
      g3 += __shfl_xor_sync(0xffffffffu, g3, off);
    }
    if (lane == 0u) {
      s_g[w_id][0] = g0;
      s_g[w_id][1] = g1;
      s_g[w_id][2] = g2;
      s_g[w_id][3] = g3;
    }
    __syncthreads();
    if (w_id == 0u && lane < 4u) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_g[w][lane];
      gate_out[(size_t)m * 4u + lane] = __float2half_rn(sum);
    }
  }

  grid_p2p_barrier(ptrs, rank, step);

  if (out != nullptr) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = kPullCTAs * 256u;
    const uint4* s1 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p1 * shard_u4;
    const uint4* s2 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p2 * shard_u4;
    const uint4* s3 = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot_off) + (size_t)p3 * shard_u4;
    uint4* d1 = dst + (size_t)p1 * shard_u4;
    uint4* d2 = dst + (size_t)p2 * shard_u4;
    uint4* d3 = dst + (size_t)p3 * shard_u4;
    for (uint32_t i = tid; i < shard_u4; i += stride) {
      const uint4 v1 = s1[i];
      const uint4 v2 = s2[i];
      const uint4 v3 = s3[i];
      d1[i] = v1;
      d2[i] = v2;
      d3[i] = v3;
    }
  }

  if (threadIdx.x == 0) {
    d_step[blockIdx.x] = step + 1u;
  }
}

// ============================================================================
// Wave 3A: 4-Branch Single-Read-Y HC ApplyGate + GemmaRMSNorm (<<<M, H/16>>>)
//   Loads y[row, 0..H-1] ONCE into registers across all 4 branches (cuts 3x y
//   HBM reads = -1.96 GB/chunk = -2.2 ms/chunk!).
// ============================================================================
template <int H>
__global__ void hc_apply_gate_gemma_rmsnorm_4branch_f16_kernel(
    const __half* __restrict__ y,
    const __half* __restrict__ residual,
    const __half* __restrict__ gate_logits,  // [M, 4]
    const __half* __restrict__ gamma,        // [4*H]
    __half* __restrict__ out,                // [M, 4*H]
    __half* __restrict__ normed,             // [M, 4*H]
    float eps) {
  // 4-branch-parallel SMEM-broadcast-Y kernel (512T for H=2048, 640T for H=2560):
  // Loads y[row, :] ONCE into 4-5 KB SMEM, runs all 4 branches concurrently with
  // 2 barriers instead of 8 and 40 regs/0 spills (~761 GB/s prefill, -35% decode).
  constexpr int kHU4 = H / 8;          // 256 (H=2048) or 320 (H=2560)
  constexpr int kTPerB = H / 16;       // 128 (H=2048) or 160 (H=2560)
  constexpr int kWPerB = kTPerB / 32;  // 4 or 5
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int b = tid / kTPerB;
  const int t = tid - b * kTPerB;
  const int wb = t >> 5;
  const int lane = t & 31;

  __shared__ uint4 s_y[kHU4];
  __shared__ float s_sq[4][kWPerB];
  if (tid < kHU4) {
    s_y[tid] = __ldg(reinterpret_cast<const uint4*>(y + (size_t)row * H) + tid);
  }
  __syncthreads();

  const uint4 y0 = s_y[t];
  const uint4 y1 = s_y[t + kTPerB];
  const float g = __half2float(__ldg(gate_logits + (size_t)row * 4 + b));
  const float a = 2.0f / (1.0f + __expf(-g * 0.25f));

  const uint4* rp = reinterpret_cast<const uint4*>(residual + (size_t)row * (4 * H) + (size_t)b * H);
  const uint4* gp = reinterpret_cast<const uint4*>(gamma + (size_t)b * H);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)row * (4 * H) + (size_t)b * H);
  uint4* np = reinterpret_cast<uint4*>(normed + (size_t)row * (4 * H) + (size_t)b * H);

  float sq = 0.0f;
  auto comb_u4 = [a, &sq](uint4 rv, uint4 yv) -> uint4 {
    auto step = [a, &sq](uint32_t r32, uint32_t y32) -> uint32_t {
      float2 fr = __half22float2(*reinterpret_cast<const __half2*>(&r32));
      float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y32));
      __half2 ch = __floats2half2_rn(fmaf(a, fy.x, fr.x), fmaf(a, fy.y, fr.y));
      float2 fc = __half22float2(ch);
      sq = fmaf(fc.x, fc.x, fmaf(fc.y, fc.y, sq));
      return *reinterpret_cast<uint32_t*>(&ch);
    };
    uint4 o;
    o.x = step(rv.x, yv.x);
    o.y = step(rv.y, yv.y);
    o.z = step(rv.z, yv.z);
    o.w = step(rv.w, yv.w);
    return o;
  };
  const uint4 x0 = comb_u4(__ldg(rp + t), y0);
  const uint4 x1 = comb_u4(__ldg(rp + t + kTPerB), y1);
  op[t] = x0;
  op[t + kTPerB] = x1;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  if (lane == 0) s_sq[b][wb] = sq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kWPerB; ++w) total_sq += s_sq[b][w];
  const float inv_rms = rsqrtf(total_sq * (1.0f / float(H)) + eps);

  auto norm_u4 = [inv_rms](uint4 xv, uint4 wv) -> uint4 {
    auto step = [inv_rms](uint32_t x32, uint32_t w32) -> uint32_t {
      float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x32));
      float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&w32));
      __half2 oh = __floats2half2_rn(fx.x * inv_rms * (1.0f + fw.x),
                                     fx.y * inv_rms * (1.0f + fw.y));
      return *reinterpret_cast<uint32_t*>(&oh);
    };
    uint4 o;
    o.x = step(xv.x, wv.x);
    o.y = step(xv.y, wv.y);
    o.z = step(xv.z, wv.z);
    o.w = step(xv.w, wv.w);
    return o;
  };
  np[t] = norm_u4(x0, __ldg(gp + t));
  np[t + kTPerB] = norm_u4(x1, __ldg(gp + t + kTPerB));
}

void hc_combine_norm_large_m_f16(
    torch::Tensor y,
    torch::Tensor residual,
    torch::Tensor normed_residual,
    torch::Tensor inject_weight,
    torch::Tensor gamma,
    torch::Tensor gate_buf,
    torch::Tensor out,
    torch::Tensor normed,
    double eps) {
  c10::cuda::CUDAGuard guard(y.device());
  TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kFloat16 && y.is_contiguous() && y.dim() == 2);
  const int M = static_cast<int>(y.size(0));
  const int H = static_cast<int>(y.size(1));
  TORCH_CHECK(H == 2048 || H == 2560, "hc_combine_norm_large_m_f16 supports H=2048 or 2560");
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.is_contiguous());
  TORCH_CHECK(normed_residual.is_cuda() && normed_residual.dtype() == torch::kFloat16 && normed_residual.is_contiguous());
  TORCH_CHECK(inject_weight.is_cuda() && inject_weight.dtype() == torch::kFloat16 && inject_weight.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.dtype() == torch::kFloat16 && gamma.is_contiguous());
  TORCH_CHECK(gate_buf.is_cuda() && gate_buf.dtype() == torch::kFloat16 && gate_buf.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous());
  TORCH_CHECK(normed.is_cuda() && normed.dtype() == torch::kFloat16 && normed.is_contiguous());
  TORCH_CHECK(residual.size(0) == M && residual.size(1) == 4 * H && normed_residual.sizes() == residual.sizes());
  TORCH_CHECK(inject_weight.size(0) == 4 && inject_weight.size(1) == 4 * H);
  TORCH_CHECK(gate_buf.size(0) == M && gate_buf.size(1) == 4);
  TORCH_CHECK(gamma.numel() == 4 * H && out.sizes() == residual.sizes() && normed.sizes() == residual.sizes());
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2048) {
    hc_gate_dot4_f16_kernel<2048><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(normed_residual.data_ptr()),
        reinterpret_cast<const __half*>(inject_weight.data_ptr()),
        reinterpret_cast<__half*>(gate_buf.data_ptr()));
    hc_apply_gate_gemma_rmsnorm_4branch_f16_kernel<2048><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_buf.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  } else {
    hc_gate_dot4_f16_kernel<2560><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(normed_residual.data_ptr()),
        reinterpret_cast<const __half*>(inject_weight.data_ptr()),
        reinterpret_cast<__half*>(gate_buf.data_ptr()));
    hc_apply_gate_gemma_rmsnorm_4branch_f16_kernel<2560><<<M, 640, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_buf.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  }
}


// ============================================================================
// Lever #2: Fused SP-HC Prefill hc_up([M_local, 256] @ [8192, 256]^T) +
//           sig_mul_mean(4 branches) + NV2 Push-AG + inject gate_dot4!
//   Eliminates 5.30 GB/chunk of transient `_up` HBM R/W across 79 HC blocks!
//   64 CTAs x 512 threads (16 warps = 2 M-warps x 8 H-warps), 78.8 KB SMEM.
// ============================================================================
void nv2_hc_sig_mul_mean_push_ag_gate_f16(
    torch::Tensor up,
    torch::Tensor x,
    torch::Tensor inject_weight,
    torch::Tensor out,
    torch::Tensor gate_out) {
  TORCH_CHECK(g_ctx.initialized, "NV2 P2P not initialized");
  const uint32_t M_local = static_cast<uint32_t>(up.size(0));
  const uint32_t H = static_cast<uint32_t>(out.size(1));
  TORCH_CHECK(H == 2048u && up.size(1) == 4 * 2048 && x.sizes() == up.sizes());
  TORCH_CHECK(inject_weight.size(0) == 4 && inject_weight.size(1) == 4 * 2048);
  TORCH_CHECK(gate_out.size(0) == static_cast<int64_t>(M_local) && gate_out.size(1) == 4);
  if (M_local == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  nv2_hc_sig_mul_mean_push_ag_gate_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(up.data_ptr()),
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(inject_weight.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      reinterpret_cast<__half*>(gate_out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M_local, 256u, -1);
}

torch::Tensor nv2_hc_sig_mul_mean_push_ag_gate_zc_f16(
    torch::Tensor up,
    torch::Tensor x,
    torch::Tensor inject_weight,
    torch::Tensor gate_out) {
  TORCH_CHECK(g_ctx.initialized, "NV2 P2P not initialized");
  const uint32_t M_local = static_cast<uint32_t>(up.size(0));
  TORCH_CHECK(up.size(1) == 4 * 2048 && x.sizes() == up.sizes());
  TORCH_CHECK(inject_weight.size(0) == 4 && inject_weight.size(1) == 4 * 2048);
  TORCH_CHECK(gate_out.size(0) == static_cast<int64_t>(M_local) && gate_out.size(1) == 4);
  auto opts = up.options();
  if (M_local == 0) return torch::empty({0, 2048}, opts);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &status);
  const size_t total_bytes = static_cast<size_t>(M_local) * 4ull * 2048ull * 2ull;
  if (status == cudaStreamCaptureStatusNone && total_bytes <= kPullSlotBytes) {
    const int zc_slot = kPullSlots + static_cast<int>(g_ctx.zc_toggle++ & 1ull);
    const size_t slot_off = static_cast<size_t>(zc_slot) * kPullSlotBytes;
    nv2_hc_sig_mul_mean_push_ag_gate_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(up.data_ptr()),
        reinterpret_cast<const __half*>(x.data_ptr()),
        reinterpret_cast<const __half*>(inject_weight.data_ptr()),
        nullptr,
        reinterpret_cast<__half*>(gate_out.data_ptr()),
        make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M_local, 256u, zc_slot);
    void* view_ptr = static_cast<char*>(g_ctx.local_pull_data) + slot_off;
    return torch::from_blob(
        view_ptr, {static_cast<int64_t>(M_local) * 4, 2048}, opts);
  }
  auto out = torch::empty({static_cast<int64_t>(M_local) * 4, 2048}, opts);
  nv2_hc_sig_mul_mean_push_ag_gate_f16_kernel<<<kPullCTAs, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(up.data_ptr()),
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(inject_weight.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      reinterpret_cast<__half*>(gate_out.data_ptr()),
      make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M_local, 256u, -1);
  return out;
}

void hc_combine_norm_precomputed_gate_f16(
    torch::Tensor y,
    torch::Tensor residual,
    torch::Tensor gate_buf,
    torch::Tensor gamma,
    torch::Tensor out,
    torch::Tensor normed,
    double eps) {
  const int M = static_cast<int>(y.size(0));
  const int H = static_cast<int>(y.size(1));
  TORCH_CHECK(H == 2048 || H == 2560);
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2048) {
    hc_apply_gate_gemma_rmsnorm_4branch_f16_kernel<2048><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_buf.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  } else {
    hc_apply_gate_gemma_rmsnorm_4branch_f16_kernel<2560><<<M, 640, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_buf.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  }
}

void hc_apply_gate_gemma_rmsnorm_f16(
    torch::Tensor y,
    torch::Tensor residual,
    torch::Tensor gate_logits,
    torch::Tensor gamma,
    torch::Tensor out,
    torch::Tensor normed,
    double eps) {
  c10::cuda::CUDAGuard guard(y.device());
  TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kFloat16 && y.is_contiguous() && y.dim() == 2);
  const int M = static_cast<int>(y.size(0));
  const int H = static_cast<int>(y.size(1));
  TORCH_CHECK(H == 2048 || H == 2560, "hc_apply_gate_gemma_rmsnorm_f16 supports H=2048 or 2560");
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.is_contiguous());
  TORCH_CHECK(gate_logits.is_cuda() && gate_logits.dtype() == torch::kFloat16 && gate_logits.is_contiguous());
  TORCH_CHECK(gamma.is_cuda() && gamma.dtype() == torch::kFloat16 && gamma.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous());
  TORCH_CHECK(normed.is_cuda() && normed.dtype() == torch::kFloat16 && normed.is_contiguous());
  TORCH_CHECK(residual.size(0) == M && residual.size(1) == 4 * H);
  TORCH_CHECK(gate_logits.size(0) == M && gate_logits.size(1) == 4);
  TORCH_CHECK(gamma.numel() == 4 * H && out.sizes() == residual.sizes() && normed.sizes() == residual.sizes());
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (H == 2048) {
    hc_apply_gate_gemma_rmsnorm_f16_kernel<2048><<<M * 4, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_logits.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  } else {
    hc_apply_gate_gemma_rmsnorm_f16_kernel<2560><<<M * 4, 160, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr()),
        reinterpret_cast<const __half*>(residual.data_ptr()),
        reinterpret_cast<const __half*>(gate_logits.data_ptr()),
        reinterpret_cast<const __half*>(gamma.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<__half*>(normed.data_ptr()),
        static_cast<float>(eps));
  }
}


// ============================================================================
// 11. Muse-Glimmer Fused NV2 Sandwich-Norm Collectives (1-Shot Decode & 2-Shot SP4 Prefill)
//     post_norm(1+post_w, post_eps) -> residual += x -> next_norm(next_gemma?1+next_w:next_w, next_eps)
// ============================================================================
__device__ __forceinline__ float nv2_warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float nv2_block_sum_512(float v, float* s_warps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = nv2_warp_sum_f32(v);
  if (lane == 0) s_warps[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 16) ? s_warps[lane] : 0.0f;
    tot = nv2_warp_sum_f32(tot);
    if (lane == 0) s_warps[0] = tot;
  }
  __syncthreads();
  return s_warps[0];
}

__device__ __forceinline__ void sum4_u4_to_f32(
    uint4 a, uint4 b, uint4 c, uint4 d, float out[8]) {
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* bh = reinterpret_cast<const __half2*>(&b);
  const __half2* ch = reinterpret_cast<const __half2*>(&c);
  const __half2* dh = reinterpret_cast<const __half2*>(&d);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fa = __half22float2(ah[j]);
    const float2 fb = __half22float2(bh[j]);
    const float2 fc = __half22float2(ch[j]);
    const float2 fd = __half22float2(dh[j]);
    out[j * 2 + 0] = fa.x + fb.x + fc.x + fd.x;
    out[j * 2 + 1] = fa.y + fb.y + fc.y + fd.y;
  }
}

template <bool NEXT_GEMMA>
__global__ void __launch_bounds__(512, 2)
nv2_push_ar_sandwich_norm_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ residual,
    __half* __restrict__ hidden_out,
    const __half* __restrict__ post_w,
    const __half* __restrict__ next_w,
    PeerPushPtrs ptrs,
    uint32_t* __restrict__ d_epoch,
    int M, int H, float post_eps, float next_eps) {
  __shared__ float s_warps[16];
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = (size_t)epoch * kNumGPU * kPushRankBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int h_u4 = H >> 3;

  const uint4* src_base = reinterpret_cast<const uint4*>(inp);
  uint4* res_base = reinterpret_cast<uint4*>(residual);
  uint4* out_base = reinterpret_cast<uint4*>(hidden_out);
  const uint4* pw_u4 = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_w);
  uint4* push1 = reinterpret_cast<uint4*>(ptrs.push1 + epoch_off);
  uint4* push2 = reinterpret_cast<uint4*>(ptrs.push2 + epoch_off);
  uint4* push3 = reinterpret_cast<uint4*>(ptrs.push3 + epoch_off);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  for (int m = static_cast<int>(blockIdx.x); m < M; m += kPushCTAs) {
    const size_t row_off = static_cast<size_t>(m) * h_u4;
    float v[16];
    float ss1 = 0.0f;
    uint4 my_raw_buf[2];

    // Phase 1: Issue ALL NVLink pushes for both halves BEFORE polling (1 RTT instead of 2!)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 my_raw = src_base[o];
        my_raw_buf[it] = my_raw;
        const uint4 my_nz = clear_pos_zero_u4(my_raw);
        st_vol_u4(push1 + o, my_nz);
        st_vol_u4(push2 + o, my_nz);
        st_vol_u4(push3 + o, my_nz);
      }
    }

    // Phase 2: Poll peers (both halves arrive pipelined over NVLink), clear, and reduce
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        uint4 v1, v2, v3;
        while (true) {
          v1 = ld_vol_u4(poll1 + o);
          v2 = ld_vol_u4(poll2 + o);
          v3 = ld_vol_u4(poll3 + o);
          if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
        }
        st_vol_u4(poll1 + o, z4);
        st_vol_u4(poll2 + o, z4);
        st_vol_u4(poll3 + o, z4);
        float tmp[8];
        sum4_u4_to_f32(my_raw_buf[it], v1, v2, v3, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[it * 8 + j] = tmp[j];
          ss1 += tmp[j] * tmp[j];
        }
      }
    }
    const float inv1 = rsqrtf(nv2_block_sum_512(ss1, s_warps) / static_cast<float>(H) + post_eps);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 ru = res_base[o];
        const uint4 pwu = __ldg(pw_u4 + idx);
        const __half2* rp = reinterpret_cast<const __half2*>(&ru);
        const __half2* wp = reinterpret_cast<const __half2*>(&pwu);
        __half2 res_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 rf = __half22float2(rp[j]);
          const float2 wf = __half22float2(wp[j]);
          const float a = rf.x + v[it * 8 + j * 2 + 0] * inv1 * (1.0f + wf.x);
          const float b = rf.y + v[it * 8 + j * 2 + 1] * inv1 * (1.0f + wf.y);
          res_h2[j] = __floats2half2_rn(a, b);
          const float2 rq = __half22float2(res_h2[j]);
          v[it * 8 + j * 2 + 0] = rq.x;
          v[it * 8 + j * 2 + 1] = rq.y;
          ss2 += rq.x * rq.x + rq.y * rq.y;
        }
        res_base[o] = *reinterpret_cast<const uint4*>(res_h2);
      }
    }
    const float inv2 = rsqrtf(nv2_block_sum_512(ss2, s_warps) / static_cast<float>(H) + next_eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 nwu = __ldg(nw_u4 + idx);
        const __half2* wp = reinterpret_cast<const __half2*>(&nwu);
        __half2 out_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wp[j]);
          const float sx = NEXT_GEMMA ? (1.0f + wf.x) : wf.x;
          const float sy = NEXT_GEMMA ? (1.0f + wf.y) : wf.y;
          out_h2[j] = __floats2half2_rn(
              v[it * 8 + j * 2 + 0] * inv2 * sx,
              v[it * 8 + j * 2 + 1] * inv2 * sy);
        }
        out_base[o] = *reinterpret_cast<const uint4*>(out_h2);
      }
    }
    if (m + kPushCTAs < M) __syncthreads();
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

template <bool NEXT_GEMMA>
__global__ void __launch_bounds__(512, 2)
nv2_2shot_sp4_sandwich_norm_f16_kernel(
    const __half* __restrict__ inp,
    __half* __restrict__ residual,
    __half* __restrict__ hidden_out,
    const __half* __restrict__ post_w,
    const __half* __restrict__ next_w,
    PullPtrs ptrs,
    uint32_t* __restrict__ d_step,
    int rank, int M, int M_shard, int H,
    float post_eps, float next_eps) {
  __shared__ float s_warps[16];
  const uint32_t step1 = d_step[blockIdx.x];
  const uint32_t slot1 = step1 % kPullSlots;
  const size_t slot1_off = (size_t)slot1 * kPullSlotBytes;
  const uint32_t step2 = step1 + 1u;
  const uint32_t slot2 = step2 % kPullSlots;
  const size_t slot2_off = (size_t)slot2 * kPullSlotBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int h_u4 = H >> 3;
  const size_t shard_u4 = static_cast<size_t>(M_shard) * h_u4;
  const int p1 = (rank + 1) & 3;
  const int p2 = (rank + 2) & 3;
  const int p3 = (rank + 3) & 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const uint4* src_u4 = reinterpret_cast<const uint4*>(inp);
  uint4* d1 = reinterpret_cast<uint4*>(ptrs.data[p1] + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d2 = reinterpret_cast<uint4*>(ptrs.data[p2] + slot1_off) + static_cast<size_t>(rank) * shard_u4;
  uint4* d3 = reinterpret_cast<uint4*>(ptrs.data[p3] + slot1_off) + static_cast<size_t>(rank) * shard_u4;

  // Shot 1: Direct 3-peer NV2 Push Reduce-Scatter
  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t dst_off = static_cast<size_t>(r) * h_u4 + idx;
        d1[dst_off] = (m1 < M) ? src_u4[static_cast<size_t>(m1) * h_u4 + idx] : z4;
        d2[dst_off] = (m2 < M) ? src_u4[static_cast<size_t>(m2) * h_u4 + idx] : z4;
        d3[dst_off] = (m3 < M) ? src_u4[static_cast<size_t>(m3) * h_u4 + idx] : z4;
      }
    }
  }

  grid_p2p_barrier(ptrs, rank, step1);

  const uint4* s1_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + static_cast<size_t>(p1) * shard_u4;
  const uint4* s2_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + static_cast<size_t>(p2) * shard_u4;
  const uint4* s3_base = reinterpret_cast<const uint4*>(ptrs.data[rank] + slot1_off) + static_cast<size_t>(p3) * shard_u4;
  uint4* my_slot2 = reinterpret_cast<uint4*>(ptrs.data[rank] + slot2_off);
  uint4* res_u4 = reinterpret_cast<uint4*>(residual);
  uint4* out_u4 = reinterpret_cast<uint4*>(hidden_out);
  const uint4* pw_u4 = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_w);

  // Local 800 GB/s HBM2: Reduce 4 shards + Post-Norm + Residual Add + Next-Norm on M_shard rows!
  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m0 = rank * M_shard + r;
    const bool valid_row = (m0 < M);
    float v[16];
    float ss1 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (valid_row && idx < h_u4) {
        const size_t r_off = static_cast<size_t>(r) * h_u4 + idx;
        const size_t m_off = static_cast<size_t>(m0) * h_u4 + idx;
        float tmp[8];
        sum4_u4_to_f32(src_u4[m_off], s1_base[r_off], s2_base[r_off], s3_base[r_off], tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[it * 8 + j] = tmp[j];
          ss1 += tmp[j] * tmp[j];
        }
      }
    }
    const float inv1 = rsqrtf(nv2_block_sum_512(ss1, s_warps) / static_cast<float>(H) + post_eps);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (valid_row && idx < h_u4) {
        const size_t m_off = static_cast<size_t>(m0) * h_u4 + idx;
        const uint4 ru = res_u4[m_off];
        const uint4 pwu = __ldg(pw_u4 + idx);
        const __half2* rp = reinterpret_cast<const __half2*>(&ru);
        const __half2* wp = reinterpret_cast<const __half2*>(&pwu);
        __half2 res_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 rf = __half22float2(rp[j]);
          const float2 wf = __half22float2(wp[j]);
          const float a = rf.x + v[it * 8 + j * 2 + 0] * inv1 * (1.0f + wf.x);
          const float b = rf.y + v[it * 8 + j * 2 + 1] * inv1 * (1.0f + wf.y);
          res_h2[j] = __floats2half2_rn(a, b);
          const float2 rq = __half22float2(res_h2[j]);
          v[it * 8 + j * 2 + 0] = rq.x;
          v[it * 8 + j * 2 + 1] = rq.y;
          ss2 += rq.x * rq.x + rq.y * rq.y;
        }
        res_u4[m_off] = *reinterpret_cast<const uint4*>(res_h2);
      }
    }
    const float inv2 = rsqrtf(nv2_block_sum_512(ss2, s_warps) / static_cast<float>(H) + next_eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (valid_row && idx < h_u4) {
        const size_t r_off = static_cast<size_t>(r) * h_u4 + idx;
        const size_t m_off = static_cast<size_t>(m0) * h_u4 + idx;
        const uint4 nwu = __ldg(nw_u4 + idx);
        const __half2* wp = reinterpret_cast<const __half2*>(&nwu);
        __half2 out_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wp[j]);
          const float sx = NEXT_GEMMA ? (1.0f + wf.x) : wf.x;
          const float sy = NEXT_GEMMA ? (1.0f + wf.y) : wf.y;
          out_h2[j] = __floats2half2_rn(
              v[it * 8 + j * 2 + 0] * inv2 * sx,
              v[it * 8 + j * 2 + 1] * inv2 * sy);
        }
        const uint4 y_u4 = *reinterpret_cast<const uint4*>(out_h2);
        out_u4[m_off] = y_u4;
        my_slot2[r_off] = y_u4;
      }
    }
    if (r + kPullCTAs < M_shard) __syncthreads();
  }

  // Shot 2: 3-peer NV2 Pull AllGather of hidden_out -> full [M, H]!
  grid_p2p_barrier(ptrs, rank, step2);

  const uint4* ps1 = reinterpret_cast<const uint4*>(ptrs.data[p1] + slot2_off);
  const uint4* ps2 = reinterpret_cast<const uint4*>(ptrs.data[p2] + slot2_off);
  const uint4* ps3 = reinterpret_cast<const uint4*>(ptrs.data[p3] + slot2_off);
  for (int r = static_cast<int>(blockIdx.x); r < M_shard; r += kPullCTAs) {
    const int m1 = p1 * M_shard + r;
    const int m2 = p2 * M_shard + r;
    const int m3 = p3 * M_shard + r;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t r_off = static_cast<size_t>(r) * h_u4 + idx;
        const uint4 g1 = ps1[r_off];
        const uint4 g2 = ps2[r_off];
        const uint4 g3 = ps3[r_off];
        if (m1 < M) out_u4[static_cast<size_t>(m1) * h_u4 + idx] = g1;
        if (m2 < M) out_u4[static_cast<size_t>(m2) * h_u4 + idx] = g2;
        if (m3 < M) out_u4[static_cast<size_t>(m3) * h_u4 + idx] = g3;
      }
    }
  }

  if (tid == 0) {
    d_step[blockIdx.x] = step1 + 2u;
  }
}


// Receive-only companion for DirectPush GEMV/HMMA epilogue (o_proj & down_proj write
// directly into peer push1/2/3 + local push0_self during GEMM across all 80 SMs!).
template <bool NEXT_GEMMA>
__global__ void __launch_bounds__(512, 2)
nv2_recv_ar_sandwich_norm_f16_kernel(
    __half* __restrict__ residual,
    __half* __restrict__ hidden_out,
    const __half* __restrict__ post_w,
    const __half* __restrict__ next_w,
    PeerPushPtrs ptrs,
    const uint8_t* __restrict__ self_push_base,
    uint32_t* __restrict__ d_epoch,
    int M, int H,
    float post_eps, float next_eps) {
  __shared__ float s_warps[16];
  const uint32_t epoch = d_epoch[blockIdx.x];
  const size_t epoch_off = static_cast<size_t>(epoch) * kNumGPU * kPushRankBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int h_u4 = H >> 3;

  const uint4* self_base = reinterpret_cast<const uint4*>(self_push_base + epoch_off);
  uint4* res_base = reinterpret_cast<uint4*>(residual);
  uint4* out_base = reinterpret_cast<uint4*>(hidden_out);
  const uint4* pw_u4 = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_w);
  uint4* poll1 = reinterpret_cast<uint4*>(ptrs.poll1 + epoch_off);
  uint4* poll2 = reinterpret_cast<uint4*>(ptrs.poll2 + epoch_off);
  uint4* poll3 = reinterpret_cast<uint4*>(ptrs.poll3 + epoch_off);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  for (int m = static_cast<int>(blockIdx.x); m < M; m += kPushCTAs) {
    const size_t row_off = static_cast<size_t>(m) * h_u4;
    float v[16];
    float ss1 = 0.0f;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 my_raw = self_base[o];
        uint4 v1, v2, v3;
        while (true) {
          v1 = ld_vol_u4(poll1 + o);
          v2 = ld_vol_u4(poll2 + o);
          v3 = ld_vol_u4(poll3 + o);
          if (!has_pos_zero_u4(v1) && !has_pos_zero_u4(v2) && !has_pos_zero_u4(v3)) break;
        }
        st_vol_u4(poll1 + o, z4);
        st_vol_u4(poll2 + o, z4);
        st_vol_u4(poll3 + o, z4);
        float tmp[8];
        sum4_u4_to_f32(my_raw, v1, v2, v3, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[it * 8 + j] = tmp[j];
          ss1 += tmp[j] * tmp[j];
        }
      }
    }
    const float inv1 = rsqrtf(nv2_block_sum_512(ss1, s_warps) / static_cast<float>(H) + post_eps);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 ru = res_base[o];
        const uint4 pwu = __ldg(pw_u4 + idx);
        const __half2* rp = reinterpret_cast<const __half2*>(&ru);
        const __half2* wp = reinterpret_cast<const __half2*>(&pwu);
        __half2 res_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 rf = __half22float2(rp[j]);
          const float2 wf = __half22float2(wp[j]);
          const float a = rf.x + v[it * 8 + j * 2 + 0] * inv1 * (1.0f + wf.x);
          const float b = rf.y + v[it * 8 + j * 2 + 1] * inv1 * (1.0f + wf.y);
          res_h2[j] = __floats2half2_rn(a, b);
          const float2 rq = __half22float2(res_h2[j]);
          v[it * 8 + j * 2 + 0] = rq.x;
          v[it * 8 + j * 2 + 1] = rq.y;
          ss2 += rq.x * rq.x + rq.y * rq.y;
        }
        res_base[o] = *reinterpret_cast<const uint4*>(res_h2);
      }
    }
    const float inv2 = rsqrtf(nv2_block_sum_512(ss2, s_warps) / static_cast<float>(H) + next_eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 512 + tid;
      if (idx < h_u4) {
        const size_t o = row_off + idx;
        const uint4 nwu = __ldg(nw_u4 + idx);
        const __half2* wp = reinterpret_cast<const __half2*>(&nwu);
        __half2 out_h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __half22float2(wp[j]);
          const float sx = NEXT_GEMMA ? (1.0f + wf.x) : wf.x;
          const float sy = NEXT_GEMMA ? (1.0f + wf.y) : wf.y;
          out_h2[j] = __floats2half2_rn(
              v[it * 8 + j * 2 + 0] * inv2 * sx,
              v[it * 8 + j * 2 + 1] * inv2 * sy);
        }
        out_base[o] = *reinterpret_cast<const uint4*>(out_h2);
      }
    }
    if (m + kPushCTAs < M) __syncthreads();
  }

  if (tid == 0) {
    d_epoch[blockIdx.x] = (epoch + 1u == (uint32_t)kPushEpochs) ? 0u : (epoch + 1u);
  }
}

std::vector<int64_t> get_push_epilogue_ptrs() {
  TORCH_CHECK(g_ctx.initialized, "NV2 P2P not initialized");
  auto ptrs = make_peer_push_ptrs();
  const size_t my_off = static_cast<size_t>(g_ctx.rank) * kPushRankBytes;
  uint8_t* self_base = static_cast<uint8_t*>(g_ctx.local_push_data) + my_off;
  return {
      reinterpret_cast<int64_t>(self_base),
      reinterpret_cast<int64_t>(ptrs.push1),
      reinterpret_cast<int64_t>(ptrs.push2),
      reinterpret_cast<int64_t>(ptrs.push3),
      reinterpret_cast<int64_t>(g_ctx.d_push_epoch),
      static_cast<int64_t>(kNumGPU * kPushRankBytes),
  };
}

void nv2_recv_ar_sandwich_norm_f16(
    torch::Tensor residual,
    torch::Tensor hidden_out,
    torch::Tensor post_w,
    torch::Tensor next_w,
    double post_eps,
    double next_eps,
    bool next_gemma) {
  c10::cuda::CUDAGuard guard(residual.device());
  const int M = static_cast<int>(residual.size(0));
  const int H = static_cast<int>(residual.size(1));
  TORCH_CHECK(H <= 8192 && (H & 7) == 0, "nv2_recv_ar_sandwich_norm_f16: H must be <=8192 and %8==0");
  TORCH_CHECK((size_t)M * (size_t)H * 2ull <= kPushRankBytes, "M exceeds NV2 push buffer");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const size_t my_off = static_cast<size_t>(g_ctx.rank) * kPushRankBytes;
  const uint8_t* self_base = static_cast<const uint8_t*>(g_ctx.local_push_data) + my_off;
  if (next_gemma) {
    nv2_recv_ar_sandwich_norm_f16_kernel<true><<<kPushCTAs, 512, 0, stream>>>(
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_peer_push_ptrs(), self_base, g_ctx.d_push_epoch, M, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  } else {
    nv2_recv_ar_sandwich_norm_f16_kernel<false><<<kPushCTAs, 512, 0, stream>>>(
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_peer_push_ptrs(), self_base, g_ctx.d_push_epoch, M, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  }
}

void nv2_push_ar_sandwich_norm_f16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor hidden_out,
    torch::Tensor post_w,
    torch::Tensor next_w,
    double post_eps,
    double next_eps,
    bool next_gemma) {
  c10::cuda::CUDAGuard guard(inp.device());
  const int M = static_cast<int>(inp.size(0));
  const int H = static_cast<int>(inp.size(1));
  TORCH_CHECK(H <= 8192 && (H & 7) == 0, "nv2_push_ar_sandwich_norm_f16: H must be <=8192 and %8==0");
  TORCH_CHECK((size_t)M * (size_t)H * 2ull <= kPushRankBytes, "M exceeds NV2 push buffer");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (next_gemma) {
    nv2_push_ar_sandwich_norm_f16_kernel<true><<<kPushCTAs, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_peer_push_ptrs(), g_ctx.d_push_epoch, M, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  } else {
    nv2_push_ar_sandwich_norm_f16_kernel<false><<<kPushCTAs, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_peer_push_ptrs(), g_ctx.d_push_epoch, M, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  }
}

void nv2_2shot_sp4_sandwich_norm_f16(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor hidden_out,
    torch::Tensor post_w,
    torch::Tensor next_w,
    double post_eps,
    double next_eps,
    bool next_gemma) {
  c10::cuda::CUDAGuard guard(inp.device());
  const int M = static_cast<int>(inp.size(0));
  const int H = static_cast<int>(inp.size(1));
  const int M_shard = (M + 3) / 4;
  TORCH_CHECK(H <= 8192 && (H & 7) == 0, "nv2_2shot_sp4_sandwich_norm_f16: H must be <=8192 and %8==0");
  TORCH_CHECK((size_t)(M_shard * 4) * (size_t)H * 2ull <= kPullSlotBytes, "M exceeds NV2 pull slot");
  if (M <= 0) return;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (next_gemma) {
    nv2_2shot_sp4_sandwich_norm_f16_kernel<true><<<kPullCTAs, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M, M_shard, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  } else {
    nv2_2shot_sp4_sandwich_norm_f16_kernel<false><<<kPullCTAs, 512, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(residual.data_ptr()),
        reinterpret_cast<__half*>(hidden_out.data_ptr()),
        reinterpret_cast<const __half*>(post_w.data_ptr()),
        reinterpret_cast<const __half*>(next_w.data_ptr()),
        make_pull_ptrs(), g_ctx.d_pull_step, g_ctx.rank, M, M_shard, H,
        static_cast<float>(post_eps), static_cast<float>(next_eps));
  }
}

}  // namespace sglang::sm70_nv2_p2p

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_local_and_get_handles", &sglang::sm70_nv2_p2p::init_local_and_get_handles);
  m.def("open_peer_handles", &sglang::sm70_nv2_p2p::open_peer_handles);
  m.def("nv2_reduce_scatter_f16", &sglang::sm70_nv2_p2p::nv2_reduce_scatter_f16);
  m.def("nv2_all_gather_f16", &sglang::sm70_nv2_p2p::nv2_all_gather_f16);
  m.def("nv2_all_reduce_2shot_f16", &sglang::sm70_nv2_p2p::nv2_all_reduce_2shot_f16);
  m.def("nv2_push_ar_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_f16);
  m.def("nv2_push_ar_wide_write_read_rmsnorm_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_wide_write_read_rmsnorm_f16);
  m.def("nv2_2shot_wide_write_read_rmsnorm_f16", &sglang::sm70_nv2_p2p::nv2_2shot_wide_write_read_rmsnorm_f16);
  m.def("nv2_2shot_rmsnorm_slice_f16", &sglang::sm70_nv2_p2p::nv2_2shot_rmsnorm_slice_f16);
  m.def("nv2_push_ar_rmsnorm_slice_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_rmsnorm_slice_f16);
  m.def("nv2_push_ar_hc_down_gate_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_hc_down_gate_f16);
  m.def("nv2_push_ar_branch_combine_norm_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_branch_combine_norm_f16);
  m.def("nv2_branch_hc_enter_f16", &sglang::sm70_nv2_p2p::nv2_branch_hc_enter_f16);
  m.def("nv2_branch_hc_down_gate_gemv_push_ar_f16", &sglang::sm70_nv2_p2p::nv2_branch_hc_down_gate_gemv_push_ar_f16);
  m.def("nv2_branch_hc_up_mul_push_ar_gemv_f16", &sglang::sm70_nv2_p2p::nv2_branch_hc_up_mul_push_ar_gemv_f16);
  m.def("nv2_branch_hc_down_up_hmma_push_ar_f16", &sglang::sm70_nv2_p2p::nv2_branch_hc_down_up_hmma_push_ar_f16);
  m.def("nv2_branch_hc_sig_mul_push_ar_f16", &sglang::sm70_nv2_p2p::nv2_branch_hc_sig_mul_push_ar_f16);
  m.def("nv2_branch_gather_f16", &sglang::sm70_nv2_p2p::nv2_branch_gather_f16);
  m.def("nv2_branch_mean_f16", &sglang::sm70_nv2_p2p::nv2_branch_mean_f16);
  m.def("nv2_all_gather_hc_weights_f16", &sglang::sm70_nv2_p2p::nv2_all_gather_hc_weights_f16);
  m.def("alloc_and_export_weight_arena", &sglang::sm70_nv2_p2p::alloc_and_export_weight_arena,
        py::arg("dev_id"), py::arg("num_blocks"),
        py::arg("hidden_size") = 2560, py::arg("hc_lowrank") = 320);
  m.def("open_weight_arena_handles", &sglang::sm70_nv2_p2p::open_weight_arena_handles);
  m.def("nv2_direct_gather_hc_weights_f16", &sglang::sm70_nv2_p2p::nv2_direct_gather_hc_weights_f16);
  m.def("nv2_moe_sum_add_reduce_scatter_f16", &sglang::sm70_nv2_p2p::nv2_moe_sum_add_reduce_scatter_f16);
  m.def("nv2_moe_unpermute_add_reduce_scatter_f16", &sglang::sm70_nv2_p2p::nv2_moe_unpermute_add_reduce_scatter_f16);
  m.def("nv2_local_top1_f16", &sglang::sm70_nv2_p2p::nv2_local_top1_f16);
  m.def("nv2_broadcast_rank0_u32", &sglang::sm70_nv2_p2p::nv2_broadcast_rank0_u32);
  m.def("nv2_all_gather_dim1_f16_to_f32", &sglang::sm70_nv2_p2p::nv2_all_gather_dim1_f16_to_f32);
  m.def("hc_sig_mul_mean_f16", &sglang::sm70_nv2_p2p::hc_sig_mul_mean_f16);
  m.def("nv2_hc_sig_mul_mean_push_ag_f16", &sglang::sm70_nv2_p2p::nv2_hc_sig_mul_mean_push_ag_f16);
  m.def("hc_apply_gate_gemma_rmsnorm_f16", &sglang::sm70_nv2_p2p::hc_apply_gate_gemma_rmsnorm_f16);
  m.def("nv2_hc_sig_mul_mean_push_ag_gate_f16", &sglang::sm70_nv2_p2p::nv2_hc_sig_mul_mean_push_ag_gate_f16, "NV2 HC sig_mul_mean push-AG fused with gate_dot4");
  m.def("nv2_hc_sig_mul_mean_push_ag_gate_zc_f16", &sglang::sm70_nv2_p2p::nv2_hc_sig_mul_mean_push_ag_gate_zc_f16, "Zero-copy ring-view NV2 HC sig_mul_mean push-AG fused with gate_dot4");
  m.def("hc_combine_norm_precomputed_gate_f16", &sglang::sm70_nv2_p2p::hc_combine_norm_precomputed_gate_f16, "HC 4-branch single-read-y combine+norm with precomputed gate");
  m.def("hc_combine_norm_large_m_f16", &sglang::sm70_nv2_p2p::hc_combine_norm_large_m_f16);
  m.def("nv2_push_ar_sandwich_norm_f16", &sglang::sm70_nv2_p2p::nv2_push_ar_sandwich_norm_f16);
  m.def("nv2_2shot_sp4_sandwich_norm_f16", &sglang::sm70_nv2_p2p::nv2_2shot_sp4_sandwich_norm_f16);
  m.def("get_push_epilogue_ptrs", &sglang::sm70_nv2_p2p::get_push_epilogue_ptrs);
  m.def("nv2_recv_ar_sandwich_norm_f16", &sglang::sm70_nv2_p2p::nv2_recv_ar_sandwich_norm_f16);
}
