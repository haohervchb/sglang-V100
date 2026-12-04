// SPDX-License-Identifier: Apache-2.0
// Qwen3.8 Flash Next's FP16 hyperconnection projections on Volta.
#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/utils.cuh>

namespace sglang::sm70_hc {

// A CTA owns one low-rank output. Keep independent FP32 accumulators until
// the final reduction, and fetch eight contiguous halves per memory access.
template <int H, int D>
__global__ __launch_bounds__(256) void down_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output) {
  constexpr int kRow = 4 * H;
  constexpr int kIters = kRow / (256 * 8);
  const int row = blockIdx.x;
  float accum[8] = {};
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int offset = (threadIdx.x + j * 256) * 8;
    const int4 xv = *reinterpret_cast<const int4*>(x + offset);
    const int4 wv =
        *reinterpret_cast<const int4*>(weight + row * kRow + offset);
    const half* hx = reinterpret_cast<const half*>(&xv);
    const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      accum[i] += __half2float(hx[i]) * __half2float(hw[i]);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += accum[i];
#pragma unroll
  for (int delta = 16; delta > 0; delta /= 2) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  }
  __shared__ float partials[8];
  if ((threadIdx.x & 31) == 0) partials[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += partials[i];
    // Preserve F.linear's FP16 output boundary before division and SiLU.
    sum = __half2float(__float2half_rn(sum)) * 0.25f;
    output[row] = __float2half_rn(sum / (1.0f + __expf(-sum)));
  }
}

template <int H, int D>
__global__ __launch_bounds__(256) void up_kernel(
    const half* __restrict__ activated, const half* __restrict__ x,
    const half* __restrict__ weight, half* __restrict__ output) {
  constexpr int kIters = D / 64;
  const int lane = threadIdx.x & 31;
  const int sublane = lane & 7;
  const int branch = lane >> 3;
  const int hidden = blockIdx.x * 8 + threadIdx.x / 32;
  const int row = branch * H + hidden;
  float accum[8] = {};
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int k = (sublane + j * 8) * 8;
    const int4 av = *reinterpret_cast<const int4*>(activated + k);
    const int4 wv = *reinterpret_cast<const int4*>(weight + row * D + k);
    const half* ha = reinterpret_cast<const half*>(&av);
    const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      accum[i] += __half2float(ha[i]) * __half2float(hw[i]);
    }
  }
  float value = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) value += accum[i];
#pragma unroll
  for (int delta = 4; delta > 0; delta /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, delta, 8);
  }
  value = __half2float(__float2half_rn(value));
  value = __half2float(x[row]) / (1.0f + __expf(-value));
  const float branch1 = __shfl_sync(0xffffffffu, value, 8);
  const float branch2 = __shfl_sync(0xffffffffu, value, 16);
  const float branch3 = __shfl_sync(0xffffffffu, value, 24);
  if (lane == 0) {
    output[hidden] =
        __float2half_rn((((value + branch1) + branch2) + branch3) * 0.25f);
  }
}

inline void down(tvm::ffi::TensorView x, tvm::ffi::TensorView weight,
                 tvm::ffi::TensorView output) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Row = SymbolicSize{}, D = SymbolicSize{};
  TensorMatcher({1, Row}).with_dtype<half>().with_device(device).verify(x);
  TensorMatcher({D, Row})
      .with_dtype<half>()
      .with_device(device)
      .verify(weight);
  TensorMatcher({1, D}).with_dtype<half>().with_device(device).verify(output);
  const int row = int(Row.unwrap());
  const int d = int(D.unwrap());
  RuntimeCheck((row == 10240 && d == 320) || (row == 8192 && d == 256),
               "sm70_hc::down supports (10240,320) or (8192,256)");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
               "HC input must be 16-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
               "HC weight must be 16-byte aligned");
  if (row == 10240) {
    LaunchKernel(320, 256, device.unwrap())(
        down_kernel<2560, 320>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(output.data_ptr()));
  } else {
    LaunchKernel(256, 256, device.unwrap())(
        down_kernel<2048, 256>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(output.data_ptr()));
  }
}

inline void up(tvm::ffi::TensorView activated, tvm::ffi::TensorView x,
               tvm::ffi::TensorView weight, tvm::ffi::TensorView output) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto H = SymbolicSize{}, D = SymbolicSize{};
  TensorMatcher({1, D}).with_dtype<half>().with_device(device).verify(activated);
  TensorMatcher({1, H}).with_dtype<half>().with_device(device).verify(output);
  const int h = int(H.unwrap());
  const int d = int(D.unwrap());
  TensorMatcher({1, 4 * h}).with_dtype<half>().with_device(device).verify(x);
  TensorMatcher({4 * h, d})
      .with_dtype<half>()
      .with_device(device)
      .verify(weight);
  RuntimeCheck((h == 2560 && d == 320) || (h == 2048 && d == 256),
               "sm70_hc::up supports (2560,320) or (2048,256)");
  RuntimeCheck(reinterpret_cast<uintptr_t>(activated.data_ptr()) % 16 == 0,
               "HC activation must be 16-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
               "HC weight must be 16-byte aligned");
  if (h == 2560) {
    LaunchKernel(320, 256, device.unwrap())(
        up_kernel<2560, 320>, static_cast<const half*>(activated.data_ptr()),
        static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(output.data_ptr()));
  } else {
    LaunchKernel(256, 256, device.unwrap())(
        up_kernel<2048, 256>, static_cast<const half*>(activated.data_ptr()),
        static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(output.data_ptr()));
  }
}

}  // namespace sglang::sm70_hc
