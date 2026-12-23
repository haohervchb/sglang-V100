#include "kernels.cuh"
#include "common.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void cpu_ref(const std::vector<float>& qkv, int L, std::vector<float>& out, float scale) {
  out.assign(L * 1024, 0.0f);
  for (int q = 0; q < L; ++q) {
    for (int h = 0; h < 4; ++h) {
      std::vector<float> s(q + 1);
      float mx = -1e30f;
      for (int k = 0; k <= q; ++k) {
        float acc = 0.0f;
        for (int d = 0; d < 256; ++d) {
          acc += qkv[q * 1536 + h * 256 + d] * qkv[k * 1536 + 1024 + d];
        }
        s[k] = acc * scale;
        if (s[k] > mx) mx = s[k];
      }
      float sum = 0.0f;
      for (int k = 0; k <= q; ++k) { s[k] = std::exp(s[k] - mx); sum += s[k]; }
      for (int d = 0; d < 256; ++d) {
        float acc = 0.0f;
        for (int k = 0; k <= q; ++k) acc += (s[k] / sum) * qkv[k * 1536 + 1280 + d];
        out[q * 1024 + h * 256 + d] = acc;
      }
    }
  }
}

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.3f);
  const float scale = 1.0f / std::sqrt(256.0f);

  for (int L : {1, 7, 32, 33, 65, 257}) {
    std::vector<float> h_qkv_f(L * 1536);
    std::vector<__half> h_qkv(L * 1536);
    for (int i = 0; i < L * 1536; ++i) {
      float v = dist(rng);
      h_qkv[i] = __float2half(v);
      h_qkv_f[i] = __half2float(h_qkv[i]);
    }
    std::vector<float> ref;
    cpu_ref(h_qkv_f, L, ref, scale);

    __half *d_qkv, *d_out;
    int32_t *d_cu;
    int32_t h_cu[2] = {0, L};
    CUDA_CHECK(cudaMalloc(&d_qkv, L * 1536 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, L * 1024 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), L * 1536 * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));

    nc::flash_dense_d256_prefill_f16(d_qkv, d_cu, d_out, 1, L, 1536, scale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_out(L * 1024);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, L * 1024 * sizeof(__half), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < L * 1024; ++i) {
      float err = std::fabs(__half2float(h_out[i]) - ref[i]);
      if (err > max_err) max_err = err;
    }
    printf("L=%4d  max_abs_err=%.6f  %s\n", L, max_err, max_err < 2e-3f ? "PASS" : "FAIL");
    cudaFree(d_qkv); cudaFree(d_out); cudaFree(d_cu);
  }

  // Benchmark L = 12288!
  const int L = 12288;
  __half *d_qkv, *d_out;
  int32_t *d_cu;
  int32_t h_cu[2] = {0, L};
  CUDA_CHECK(cudaMalloc(&d_qkv, (size_t)L * 1536 * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)L * 1024 * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_cu, 2 * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(d_qkv, 0, (size_t)L * 1536 * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));

  for (int i = 0; i < 3; ++i)
    nc::flash_dense_d256_prefill_f16(d_qkv, d_cu, d_out, 1, L, 1536, scale, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < 10; ++i)
    nc::flash_dense_d256_prefill_f16(d_qkv, d_cu, d_out, 1, L, 1536, scale, 0);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, e0, e1);
  ms /= 10.0f;
  double tflops = (4.0 * 0.5 * L * L * 256.0 * 4.0) / (ms * 1e9);
  printf("BENCH L=%d: %.3f ms/layer (%.1f TFLOPS on SM70 V100!)\n", L, ms, tflops);
  cudaFree(d_qkv); cudaFree(d_out); cudaFree(d_cu);
  return 0;
}
