#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {

inline void cuda_check(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d",
                  int(err), cudaGetErrorString(err), file, line);
    throw std::runtime_error(buf);
  }
}

inline void cublas_check(cublasStatus_t st, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "cuBLAS error %d at %s:%d", int(st), file, line);
    throw std::runtime_error(buf);
  }
}

#define CUDA_CHECK(x) ::nc::cuda_check((x), __FILE__, __LINE__)
#define CUBLAS_CHECK(x) ::nc::cublas_check((x), __FILE__, __LINE__)

inline double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// Fast spin-barrier for 4 pinned GPU worker threads (zero kernel/futex latency!)
class SpinBarrier {
 public:
  explicit SpinBarrier(int count) : count_(count) {}
  void wait() {
    int gen = gen_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) == count_ - 1) {
      arrived_.store(0, std::memory_order_relaxed);
      gen_.fetch_add(1, std::memory_order_release);
    } else {
      while (gen_.load(std::memory_order_acquire) == gen) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
    }
  }
 private:
  const int count_;
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<int> gen_{0};
};

// Simple bump-pointer static GPU scratch arena (zero runtime cudaMalloc!)
class GpuArena {
 public:
  void init(size_t bytes) {
    cap_ = (bytes + 255ull) & ~255ull;
    CUDA_CHECK(cudaMalloc(&base_, cap_));
    offset_ = 0;
  }
  void free_all() {
    if (base_) {
      cudaFree(base_);
      base_ = nullptr;
    }
    cap_ = 0;
    offset_ = 0;
  }
  void reset() { offset_ = 0; }
  size_t mark() const { return offset_; }
  void restore(size_t m) { offset_ = m; }
  size_t used() const { return offset_; }
  size_t capacity() const { return cap_; }

  template <typename T>
  T* alloc(size_t count, size_t align = 256) {
    size_t off = (offset_ + align - 1) & ~(align - 1);
    size_t need = count * sizeof(T);
    if (off + need > cap_) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "GpuArena OOM: need %zu B at off %zu B (cap %zu B)",
                    need, off, cap_);
      throw std::runtime_error(buf);
    }
    offset_ = off + need;
    return reinterpret_cast<T*>(static_cast<char*>(base_) + off);
  }

 private:
  void* base_ = nullptr;
  size_t cap_ = 0;
  size_t offset_ = 0;
};

// Pure-CPU IEEE754 float32 -> float16 (round-to-nearest-even) so host .cpp files need zero __device__ headers
inline uint16_t f32_to_fp16_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    int shift = 14 - new_exp;
    uint32_t half_lsb = 1u << (shift - 1);
    uint32_t res = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    if (rem > half_lsb || (rem == half_lsb && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  if (res >= 0x7C00u) res = 0x7BFFu;
  return static_cast<uint16_t>(sign | res);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t bf16_to_fp16_bits(uint16_t b) {
  return f32_to_fp16_bits(bf16_to_f32(b));
}

}  // namespace nc
