// SPDX-License-Identifier: Apache-2.0
// Fused GDN projections and split layout for two/four/eight verification rows.
// Optimized for Volta SM70: hoisted W FP16->FP32 conversion, __ldcs streaming
// W loads, __ldg X loads, and 2-warp (L=64) K-parallelism per row.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
namespace sglang::sm70_qwen_gdn {
template <int M, int NT, int L, int K = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
__global__ void __launch_bounds__(NT)
kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ tail,
    half* __restrict__ qkv,
    half* __restrict__ z,
    half* __restrict__ b,
    half* __restrict__ a) {
  constexpr int N_QKVZ = N_QKV + N_Z;
  constexpr int N = N_QKVZ + 2 * N_BA;
  constexpr int GROUPS_PER_CTA = NT / L;
  constexpr int WARPS_PER_GROUP = (L > 32) ? (L / 32) : 1;
  constexpr int STEP = L * 8;
  const int grp = threadIdx.x / L;
  const int lane = threadIdx.x % L;
  const int row = blockIdx.x * GROUPS_PER_CTA + grp;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  if (row < N) {
    const half* wr = row < N_QKVZ ? w + (size_t)row * K : tail + (size_t)(row - N_QKVZ) * K;
    for (int k = lane * 8; k < K; k += STEP) {
      const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + k));
      const half2* hw2 = reinterpret_cast<const half2*>(&wv);
      float2 fw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) fw[j] = __half22float2(hw2[j]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k));
        const half2* hx2 = reinterpret_cast<const half2*>(&xv);
        float s0 = acc[m];
        float s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fx = __half22float2(hx2[j]);
          s0 = fmaf(fx.x, fw[j].x, s0);
          s1 = fmaf(fx.y, fw[j].y, s1);
        }
        acc[m] = s0 + s1;
      }
    }
  }

  auto store_out = [&](int m, float sum) {
    const half value = __float2half_rn(sum);
    if (row < N_QKV)
      qkv[(size_t)m * N_QKV + row] = value;
    else if (row < N_QKVZ)
      z[(size_t)m * N_Z + (row - N_QKV)] = value;
    else if (row < N_QKVZ + N_BA)
      b[(size_t)m * N_BA + (row - N_QKVZ)] = value;
    else
      a[(size_t)m * N_BA + (row - (N_QKVZ + N_BA))] = value;
  };

  if constexpr (L <= 32) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float sum = acc[m];
#pragma unroll
      for (int d = L / 2; d > 0; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d, L);
      if (row < N && lane == 0) store_out(m, sum);
    }
  } else {
    __shared__ float sRed[GROUPS_PER_CTA][WARPS_PER_GROUP][M];
    const int w_in_grp = lane >> 5;
    const int w_lane = lane & 31;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float sum = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
      if (w_lane == 0) sRed[grp][w_in_grp][m] = sum;
    }
    __syncthreads();
    if (row < N && lane < M) {
      float sum = 0.f;
#pragma unroll
      for (int wi = 0; wi < WARPS_PER_GROUP; ++wi) sum += sRed[grp][wi][lane];
      store_out(lane, sum);
    }
  }
}

template <int M, int NT, int K = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12, int L = 64>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView z,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView a) {
  static_assert(M == 2 || M == 4 || M == 8);
  static_assert(NT % L == 0);
  constexpr int N_QKVZ = N_QKV + N_Z;
  constexpr int N = N_QKVZ + 2 * N_BA;
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({M, N_QKV}).with_dtype<half>().with_device(dev).verify(qkv);
  TensorMatcher({N_QKVZ, K}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({2 * N_BA, K}).with_dtype<half>().with_device(dev).verify(t);
  TensorMatcher({M, N_Z}).with_dtype<half>().with_device(dev).verify(z);
  TensorMatcher({M, N_BA}).with_dtype<half>().with_device(dev).verify(b).verify(a);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
      "Projection operands must be 16-byte aligned");
  constexpr int ROWS_PER_CTA = NT / L;
  LaunchKernel((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA, NT, dev.unwrap())(
      kernel<M, NT, L, K, N_QKV, N_Z, N_BA>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<const half*>(t.data_ptr()),
      static_cast<half*>(qkv.data_ptr()),
      static_cast<half*>(z.data_ptr()),
      static_cast<half*>(b.data_ptr()),
      static_cast<half*>(a.data_ptr()));
}
}  // namespace sglang::sm70_qwen_gdn
