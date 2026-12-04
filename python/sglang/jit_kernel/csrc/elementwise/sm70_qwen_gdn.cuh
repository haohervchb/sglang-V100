// SPDX-License-Identifier: Apache-2.0
// Fused GDN projections and split layout for two/four/eight verification rows.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
namespace sglang::sm70_qwen_gdn {
template <int M, int NT, int L, int V, int K = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
__global__ void kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ tail,
    half* __restrict__ qkv,
    half* __restrict__ z,
    half* __restrict__ b,
    half* __restrict__ a) {
  constexpr int N_QKVZ = N_QKV + N_Z;
  constexpr int N = N_QKVZ + 2 * N_BA;
  int row = blockIdx.x * (NT / L) + threadIdx.x / L, lane = threadIdx.x % L;
  float acc[M][V] = {};
  if (row < N) {
    const half* wr = row < N_QKVZ ? w + row * K : tail + (row - N_QKVZ) * K;
    for (int k = lane * V; k < K; k += L * V) {
      int4 v = *reinterpret_cast<const int4*>(wr + k);
      const half* hw = reinterpret_cast<const half*>(&v);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        int4 xv = *reinterpret_cast<const int4*>(x + m * K + k);
        const half* hx = reinterpret_cast<const half*>(&xv);
#pragma unroll
        for (int i = 0; i < V; ++i)
          acc[m][i] = fmaf(__half2float(hx[i]), __half2float(hw[i]), acc[m][i]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < V; ++i)
      sum += acc[m][i];
#pragma unroll
    for (int d = L / 2; d > 0; d /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, d, L);
    if (row < N && lane == 0) {
      half value = __float2half_rn(sum);
      if (row < N_QKV)
        qkv[m * N_QKV + row] = value;
      else if (row < N_QKVZ)
        z[m * N_Z + row - N_QKV] = value;
      else if (row < N_QKVZ + N_BA)
        b[m * N_BA + row - N_QKVZ] = value;
      else
        a[m * N_BA + row - (N_QKVZ + N_BA)] = value;
    }
  }
}
template <int M, int NT, int K = 2560, int N_QKV = 2560, int N_Z = 1536, int N_BA = 12>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView z,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView a) {
  static_assert(M == 2 || M == 4 || M == 8);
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
  LaunchKernel((N + NT / 32 - 1) / (NT / 32), NT, dev.unwrap())(
      kernel<M, NT, 32, 8, K, N_QKV, N_Z, N_BA>,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<const half*>(t.data_ptr()),
      static_cast<half*>(qkv.data_ptr()),
      static_cast<half*>(z.data_ptr()),
      static_cast<half*>(b.data_ptr()),
      static_cast<half*>(a.data_ptr()));
}
}  // namespace sglang::sm70_qwen_gdn
