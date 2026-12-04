// SPDX-License-Identifier: Apache-2.0
// Small-batch Qwen3.8 FP16 projection/activation fusions on Volta.
#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/utils.cuh>
namespace sglang::sm70_qwen_fusions {
template <int THREADS, int H = 2560>
__global__ void kernel(const half* __restrict__ x,
                       const half* __restrict__ weight,
                       const half* __restrict__ value, half* __restrict__ out) {
  x += blockIdx.x * H;
  value += blockIdx.x * H;
  out += blockIdx.x * H;
  float a[8] = {};
  for (int k = threadIdx.x * 8; k < H; k += THREADS * 8) {
    int4 xv = *reinterpret_cast<const int4*>(x + k),
         wv = *reinterpret_cast<const int4*>(weight + k);
    const half* hx = reinterpret_cast<const half*>(&xv);
    const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      a[i] = fmaf(__half2float(hx[i]), __half2float(hw[i]), a[i]);
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += a[i];
#pragma unroll
  for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
  __shared__ float parts[THREADS / 32];
  __shared__ float gate;
  if (threadIdx.x % 32 == 0) parts[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    sum = 0;
#pragma unroll
    for (int i = 0; i < THREADS / 32; ++i) sum += parts[i];
    sum = __half2float(__float2half_rn(sum));
    gate = __half2float(__float2half_rn(1.f / (1.f + __expf(-sum))));
  }
  __syncthreads();
  for (int n = threadIdx.x; n < H; n += THREADS)
    out[n] = __float2half_rn(__half2float(value[n]) * gate);
}
template <int THREADS>
void run(tvm::ffi::TensorView x, tvm::ffi::TensorView weight,
         tvm::ffi::TensorView value, tvm::ffi::TensorView out) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  auto H = SymbolicSize{};
  TensorMatcher({rows, H})
      .with_dtype<half>()
      .with_device(dev)
      .verify(x)
      .verify(value)
      .verify(out);
  TensorMatcher({1, H}).with_dtype<half>().with_device(dev).verify(weight);
  const int h = int(H.unwrap());
  RuntimeCheck(h == 2560 || h == 2048, "Shared gate supports H=2560 or H=2048");
  RuntimeCheck(rows.unwrap() >= 1 && rows.unwrap() <= 256,
               "Shared gate supports 1..256 rows");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
               "Operands must be 16-byte aligned");
  if (h == 2560) {
    LaunchKernel(rows.unwrap(), THREADS, dev.unwrap())(
        kernel<THREADS, 2560>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<const half*>(value.data_ptr()),
        static_cast<half*>(out.data_ptr()));
  } else {
    LaunchKernel(rows.unwrap(), THREADS, dev.unwrap())(
        kernel<THREADS, 2048>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<const half*>(value.data_ptr()),
        static_cast<half*>(out.data_ptr()));
  }
}
}  // namespace sglang::sm70_qwen_fusions
namespace sglang::sm70_qwen_fusions {
template <int H, int I>
__global__ void gate_up_kernel(const half* __restrict__ x,
                               const half* __restrict__ w,
                               half* __restrict__ out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n = blockIdx.x * 4 + warp / 2;
  const int row = n + (warp % 2) * I;
  float a[8] = {};
#pragma unroll
  for (int j = 0; j < H / 256; ++j) {
    const int k = lane * 8 + j * 256;
    const int4 xv = *reinterpret_cast<const int4*>(x + k),
               wv = *reinterpret_cast<const int4*>(w + row * H + k);
    const half* hx = reinterpret_cast<const half*>(&xv);
    const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      a[i] = fmaf(__half2float(hx[i]), __half2float(hw[i]), a[i]);
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += a[i];
#pragma unroll
  for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
  __shared__ float vals[8];
  if (lane == 0) vals[warp] = __half2float(__float2half_rn(sum));
  __syncthreads();
  if (lane == 0 && warp % 2 == 0) {
    float g = vals[warp], u = vals[warp + 1];
    out[n] = __float2half_rn(g / (1.f + __expf(-g)) * u);
  }
}
void gate_up(tvm::ffi::TensorView x, tvm::ffi::TensorView weight,
             tvm::ffi::TensorView out) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto H = SymbolicSize{};
  auto I = SymbolicSize{};
  TensorMatcher({1, H}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({1, I}).with_dtype<half>().with_device(dev).verify(out);
  const int h = int(H.unwrap());
  const int inter = int(I.unwrap());
  TensorMatcher({2 * inter, h}).with_dtype<half>().with_device(dev).verify(weight);
  RuntimeCheck((h == 2560 && inter == 160) || (h == 2048 && inter == 128),
               "gate_up supports (2560,160) or (2048,128)");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
               "Operands must be 16-byte aligned");
  if (h == 2560) {
    LaunchKernel(40, 256, dev.unwrap())(
        gate_up_kernel<2560, 160>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(out.data_ptr()));
  } else {
    LaunchKernel(32, 256, dev.unwrap())(
        gate_up_kernel<2048, 128>, static_cast<const half*>(x.data_ptr()),
        static_cast<const half*>(weight.data_ptr()),
        static_cast<half*>(out.data_ptr()));
  }
}

__global__ void kv_fp4_round_trip_pair_kernel(
    const half* __restrict__ k,
    const half* __restrict__ v,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int64_t k_stride,
    int64_t v_stride,
    int64_t total_groups,
    int groups_per_row,
    int D) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
  if (g >= total_groups) return;
  const int lane16 = threadIdx.x & 15;
  const int64_t row = g / groups_per_row;
  const int col = static_cast<int>(g - row * groups_per_row) * 16 + lane16;
  const bool is_v = (blockIdx.y != 0);
  const half* src = is_v ? v : k;
  half* dst = is_v ? v_out : k_out;
  const int64_t src_stride = is_v ? v_stride : k_stride;

  const float val = __half2float(src[row * src_stride + col]);
  float amax = fabsf(val);
  const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

  // Round positive scale to IEEE E4M3FN representable value in [2^-9, 448].
  const float sx = fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f);
  const float exp_v = fmaxf(floorf(log2f(sx)), -6.0f);
  const float s_step = exp2f(exp_v - 3.0f);
  const float scale = rintf(sx / s_step) * s_step;

  // Block-16 NVFP4 (E2M1) fake-quant round-trip.
  const float s = fminf(fmaxf(val / scale, -6.0f), 6.0f);
  const float mag = fabsf(s);
  const float step = (mag < 2.0f) ? 0.5f : ((mag < 4.0f) ? 1.0f : 2.0f);
  const float qmag = rintf(mag / step) * step;
  const float q = (s > 0.0f) ? qmag : ((s < 0.0f) ? -qmag : 0.0f);
  dst[row * D + col] = __float2half_rn(q * scale);
}

inline void kv_fp4_pair(tvm::ffi::TensorView k,
                        tvm::ffi::TensorView v,
                        tvm::ffi::TensorView k_out,
                        tvm::ffi::TensorView v_out,
                        int64_t k_stride,
                        int64_t v_stride) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  auto cols = SymbolicSize{};
  auto ks = SymbolicSize{};
  auto vs = SymbolicSize{};
  TensorMatcher({rows, cols})
      .with_dtype<half>()
      .with_device(dev)
      .verify(k_out)
      .verify(v_out);
  TensorMatcher({rows, cols})
      .with_strides({ks, 1})
      .with_dtype<half>()
      .with_device(dev)
      .verify(k);
  TensorMatcher({rows, cols})
      .with_strides({vs, 1})
      .with_dtype<half>()
      .with_device(dev)
      .verify(v);
  const int64_t M = rows.unwrap();
  const int64_t D = cols.unwrap();
  RuntimeCheck(D > 0 && (D % 16) == 0, "kv_fp4_pair expects D % 16 == 0");
  if (M == 0) return;
  const int groups_per_row = static_cast<int>(D / 16);
  const int64_t total_groups = M * groups_per_row;
  const unsigned int grid_x = static_cast<unsigned int>((total_groups + 15) / 16);
  LaunchKernel(dim3(grid_x, 2), 256, dev.unwrap())(
      kv_fp4_round_trip_pair_kernel,
      static_cast<const half*>(k.data_ptr()),
      static_cast<const half*>(v.data_ptr()),
      static_cast<half*>(k_out.data_ptr()),
      static_cast<half*>(v_out.data_ptr()),
      k_stride,
      v_stride,
      total_groups,
      groups_per_row,
      static_cast<int>(D));
}
}  // namespace sglang::sm70_qwen_fusions
