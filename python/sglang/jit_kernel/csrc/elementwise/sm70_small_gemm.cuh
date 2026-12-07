// SPDX-License-Identifier: Apache-2.0
// Reuse each vectorized weight load across two or four verification rows.
// Optimized for Volta SM70: hoisted W FP16->FP32 conversion, __ldcs streaming
// W loads (keeps X in L1), multi-warp K-parallelism (L=64/128/256) to saturate
// all 80 SMs on small-N projections, and optional R=2 row reuse + W prefetch.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
namespace sglang::sm70_small_gemm {

template <int M, int NT, int L, int R = 1, int PREFETCH = 0>
__global__ void __launch_bounds__(NT)
kernel(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ o, int N, int K) {
  constexpr int GROUPS_PER_CTA = NT / L;
  constexpr int WARPS_PER_GROUP = (L > 32) ? (L / 32) : 1;
  constexpr int STEP = L * 8;
  const int grp = threadIdx.x / L;
  const int lane = threadIdx.x % L;
  const int base_row = (blockIdx.x * GROUPS_PER_CTA + grp) * R;

  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

  auto mac_step = [&](int k, const uint4 (&wv)[R]) {
    float2 fw[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const half2* h2 = reinterpret_cast<const half2*>(&wv[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) fw[r][j] = __half22float2(h2[j]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k));
      const half2* hx2 = reinterpret_cast<const half2*>(&xv);
      float2 fx[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) fx[j] = __half22float2(hx2[j]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s0 = acc[r][m];
        float s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          s0 = fmaf(fx[j].x, fw[r][j].x, s0);
          s1 = fmaf(fx[j].y, fw[r][j].y, s1);
        }
        acc[r][m] = s0 + s1;
      }
    }
  };

  if (base_row + R <= N) {
    if constexpr (PREFETCH == 1) {
      const int k0 = lane * 8;
      if (k0 < K) {
        uint4 w_cur[R], w_nxt[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
          w_cur[r] = __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(base_row + r) * K + k0));
        for (int k = k0; k < K; k += STEP) {
          const int kn = k + STEP;
          if (kn < K) {
#pragma unroll
            for (int r = 0; r < R; ++r)
              w_nxt[r] = __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(base_row + r) * K + kn));
          }
          mac_step(k, w_cur);
#pragma unroll
          for (int r = 0; r < R; ++r) w_cur[r] = w_nxt[r];
        }
      }
    } else {
      for (int k = lane * 8; k < K; k += STEP) {
        uint4 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
          wv[r] = __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(base_row + r) * K + k));
        mac_step(k, wv);
      }
    }
  } else if (base_row < N) {
    for (int k = lane * 8; k < K; k += STEP) {
      uint4 wv[R];
#pragma unroll
      for (int r = 0; r < R; ++r)
        wv[r] = (base_row + r < N)
                    ? __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(base_row + r) * K + k))
                    : make_uint4(0u, 0u, 0u, 0u);
      mac_step(k, wv);
    }
  }

  if constexpr (L <= 32) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int row = base_row + r;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float sum = acc[r][m];
#pragma unroll
        for (int d = L / 2; d > 0; d >>= 1)
          sum += __shfl_down_sync(0xffffffffu, sum, d, L);
        if (row < N && lane == 0) o[(size_t)m * N + row] = __float2half_rn(sum);
      }
    }
  } else {
    __shared__ float sRed[GROUPS_PER_CTA][WARPS_PER_GROUP][R][M];
    const int w_in_grp = lane >> 5;
    const int w_lane = lane & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float sum = acc[r][m];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1)
          sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (w_lane == 0) sRed[grp][w_in_grp][r][m] = sum;
      }
    }
    __syncthreads();
    if (lane < R * M) {
      const int r = lane / M;
      const int m = lane % M;
      const int row = base_row + r;
      if (row < N) {
        float sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < WARPS_PER_GROUP; ++wi) sum += sRed[grp][wi][r][m];
        o[(size_t)m * N + row] = __float2half_rn(sum);
      }
    }
  }
}

template <int M, int NT, int L, int R = 1, int PREFETCH = 0>
void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView o) {
  static_assert(M == 2 || M == 4);
  static_assert(NT % L == 0);
  static_assert(L == 8 || L == 16 || L == 32 || L == 64 || L == 128 || L == 256);
  static_assert(R == 1 || R == 2);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto N = SymbolicSize{}, K = SymbolicSize{};
  TensorMatcher({M, K}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({N, K}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({M, N}).with_dtype<half>().with_device(dev).verify(o);
  RuntimeCheck(K.unwrap() % 8 == 0, "K must be divisible by eight");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "Input and weight must be 16-byte aligned");
  constexpr int ROWS_PER_CTA = (NT / L) * R;
  LaunchKernel((N.unwrap() + ROWS_PER_CTA - 1) / ROWS_PER_CTA, NT, dev.unwrap())(
      kernel<M, NT, L, R, PREFETCH>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(o.data_ptr()),
      int(N.unwrap()),
      int(K.unwrap()));
}
}  // namespace sglang::sm70_small_gemm
