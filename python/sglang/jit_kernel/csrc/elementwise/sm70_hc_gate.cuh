// SPDX-License-Identifier: Apache-2.0
// Compute HC injection gates alongside the mix projection, then reuse them
// when the attention/MLP output is ready.
#include "hc_combine.cuh"
#include "sm70_hc_batch.cuh"

namespace sglang::sm70_hc_gate {
template <int M>
void down(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView o,
    tvm::ffi::TensorView partials) {
  static_assert(M == 2 || M == 4);
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto Row = SymbolicSize{}, D = SymbolicSize{};
  TensorMatcher({M, Row}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({D, Row}).with_dtype<half>().with_device(dev).verify(w);
  TensorMatcher({4, Row}).with_dtype<half>().with_device(dev).verify(inject);
  TensorMatcher({M, D}).with_dtype<half>().with_device(dev).verify(o);
  TensorMatcher({M, 8, 4}).with_dtype<float>().with_device(dev).verify(partials);
  const int row = int(Row.unwrap());
  const int d = int(D.unwrap());
  RuntimeCheck((row == 10240 && d == 320) || (row == 8192 && d == 256),
               "sm70_hc_gate::down supports (10240,320) or (8192,256)");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(inject.data_ptr()) % 16 == 0,
      "Projection operands must be 16-byte aligned");
  if (row == 10240) {
    LaunchKernel(324, 256, dev.unwrap())(
        sm70_hc_batch::down<M, 256, true, 2560, 320>,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(w.data_ptr()),
        static_cast<half*>(o.data_ptr()),
        static_cast<const half*>(inject.data_ptr()),
        static_cast<float*>(partials.data_ptr()));
  } else {
    LaunchKernel(260, 256, dev.unwrap())(
        sm70_hc_batch::down<M, 256, true, 2048, 256>,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(w.data_ptr()),
        static_cast<half*>(o.data_ptr()),
        static_cast<const half*>(inject.data_ptr()),
        static_cast<float*>(partials.data_ptr()));
  }
}

__global__ __launch_bounds__(128) void apply_h2048_kernel(const HcCombineSplitParams params) {
  using namespace device;
  using Float2 = packed_t<half>;
  using Storage = AlignedVector<Float2, 4>;
  const uint32_t m = blockIdx.x;
  const uint32_t split = blockIdx.y;  // 0..7, 2 splits per branch (128 vecs each)
  const uint32_t branch = split >> 1;
  const uint32_t vec_idx = split * 128u + threadIdx.x;
  const uint32_t col_in_branch = vec_idx & 255u;

  const auto y_ptr = pointer::offset<half>(params.block_output, static_cast<int64_t>(m) * 2048);
  const auto r_ptr = pointer::offset<half>(params.residual, static_cast<int64_t>(m) * 8192);
  const auto out_ptr = pointer::offset<half>(params.output, static_cast<int64_t>(m) * 8192);

  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < 8; ++s) {
    total += params.partials[(static_cast<int64_t>(m) * 8 + s) * 4 + branch];
  }
  const float a = 2.0f / (1.0f + math::exp(-total / 4.0f));
  Storage r_vec, y_vec, out_vec;
  r_vec.load(r_ptr, vec_idx);
  y_vec.load(y_ptr, col_in_branch);
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
    const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
    out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
  }
  out_vec.store(out_ptr, vec_idx);
}

void apply(
    tvm::ffi::TensorView y, tvm::ffi::TensorView residual, tvm::ffi::TensorView partials, tvm::ffi::TensorView output) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{}, H = SymbolicSize{};
  TensorMatcher({rows, H}).with_dtype<half>().with_device(dev).verify(y);
  const int h = int(H.unwrap());
  RuntimeCheck(h == 2560 || h == 2048, "sm70_hc_gate::apply supports H=2560 or H=2048");
  TensorMatcher({rows, 4 * h}).with_dtype<half>().with_device(dev).verify(residual).verify(output);
  TensorMatcher({rows, 8, 4}).with_dtype<float>().with_device(dev).verify(partials);
  RuntimeCheck(rows.unwrap() >= 1 && rows.unwrap() <= 4, "Expected 1 to 4 rows");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
      "Combine operands must be 16-byte aligned");
  const HcCombineSplitParams params{
      y.data_ptr(), residual.data_ptr(), nullptr, nullptr, output.data_ptr(), static_cast<float*>(partials.data_ptr())};
  if (h == 2560) {
    LaunchKernel(dim3(rows.unwrap(), 8), 160, dev.unwrap())(hc_combine_apply_kernel<4, 2560, false, half>, params);
  } else {
    LaunchKernel(dim3(rows.unwrap(), 8), 128, dev.unwrap())(apply_h2048_kernel, params);
  }
}
}  // namespace sglang::sm70_hc_gate
