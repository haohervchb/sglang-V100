// Zero-page-fault multi-threaded pread() + double-buffered pinned H2D CUDA streaming loader
// for pre-packed per-rank `.v100w` binary weight packs (inspired by Gaudi2 ep4w_loader.cpp).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sglang::sm70_v100w {

namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

void pread_exact(int fd, uint8_t* dst, size_t nbytes, off_t file_off) {
  size_t done = 0;
  while (done < nbytes) {
    // Cap each syscall at 1 GiB to stay safely below Linux's 2 GiB - 4096 RW_MAX_COUNT.
    const size_t req = std::min<size_t>(nbytes - done, 1ull << 30);
    ssize_t r = ::pread(fd, dst + done, req, file_off + static_cast<off_t>(done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("v100w pread failed: ") + std::strerror(errno));
    }
    if (r == 0) {
      throw std::runtime_error("v100w pread hit unexpected EOF");
    }
    done += static_cast<size_t>(r);
  }
}

void pwrite_exact(int fd, const uint8_t* src, size_t nbytes, off_t file_off) {
  size_t done = 0;
  while (done < nbytes) {
    const size_t req = std::min<size_t>(nbytes - done, 64ull << 20);
    ssize_t w = ::pwrite(fd, src + done, req, file_off + static_cast<off_t>(done));
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("v100w pwrite failed: ") + std::strerror(errno));
    }
    done += static_cast<size_t>(w);
  }
}

void parallel_pread(int fd, uint8_t* dst, size_t nbytes, off_t file_off, int num_threads) {
  if (nbytes == 0) return;
  int nt = std::max(1, std::min(num_threads, 8));
  if (nt == 1 || nbytes < (4ull << 20)) {
    pread_exact(fd, dst, nbytes, file_off);
    return;
  }
  const size_t slice = (nbytes + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
  std::vector<std::thread> threads;
  threads.reserve(nt);
  std::atomic<bool> failed{false};
  std::string err_msg;
  for (int t = 0; t < nt; ++t) {
    const size_t off = static_cast<size_t>(t) * slice;
    if (off >= nbytes) break;
    const size_t len = std::min(slice, nbytes - off);
    threads.emplace_back([&, off, len]() {
      try {
        pread_exact(fd, dst + off, len, file_off + static_cast<off_t>(off));
      } catch (const std::exception& e) {
        if (!failed.exchange(true)) err_msg = e.what();
      }
    });
  }
  for (auto& th : threads) th.join();
  if (failed.load()) {
    throw std::runtime_error(err_msg);
  }
}

}  // namespace

void stream_load_to_gpu(
    const std::string& path,
    int64_t file_offset,
    torch::Tensor gpu_dst,
    int64_t nbytes,
    int num_threads) {
  TORCH_CHECK(gpu_dst.is_cuda() && gpu_dst.is_contiguous(), "gpu_dst must be contiguous CUDA tensor");
  TORCH_CHECK(nbytes >= 0 && static_cast<int64_t>(gpu_dst.nbytes()) >= nbytes, "gpu_dst too small");
  if (nbytes == 0) return;

  c10::cuda::CUDAGuard guard(gpu_dst.device());
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("v100w open(O_RDONLY) failed for " + path + ": " + std::strerror(errno));
  }
// Keep normal MGLRU page-cache promotion (avoid WILLNEED readahead storms across 4 ranks).

  constexpr size_t kChunkBytes = 64ull << 20;  // 64 MiB double-buffered pinned staging
  uint8_t* stage[2] = {nullptr, nullptr};
  cudaStream_t stream = nullptr;
  cudaEvent_t ev[2] = {nullptr, nullptr};
  bool ev_recorded[2] = {false, false};

  try {
    check_cuda(cudaHostAlloc(&stage[0], kChunkBytes, cudaHostAllocDefault), "cudaHostAlloc stage0");
    check_cuda(cudaHostAlloc(&stage[1], kChunkBytes, cudaHostAllocDefault), "cudaHostAlloc stage1");
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    check_cuda(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "cudaEventCreate 0");
    check_cuda(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "cudaEventCreate 1");

    auto* dst_base = reinterpret_cast<uint8_t*>(gpu_dst.data_ptr());
    size_t pos = 0;
    int buf = 0;
    while (pos < static_cast<size_t>(nbytes)) {
      const size_t chunk = std::min(kChunkBytes, static_cast<size_t>(nbytes) - pos);
      if (ev_recorded[buf]) {
        check_cuda(cudaEventSynchronize(ev[buf]), "cudaEventSynchronize stage");
        ev_recorded[buf] = false;
      }
      parallel_pread(fd, stage[buf], chunk, static_cast<off_t>(file_offset + pos), num_threads);
      check_cuda(
          cudaMemcpyAsync(dst_base + pos, stage[buf], chunk, cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync H2D");
      check_cuda(cudaEventRecord(ev[buf], stream), "cudaEventRecord");
      ev_recorded[buf] = true;
      pos += chunk;
      buf ^= 1;
    }
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  } catch (...) {
    if (ev[0]) cudaEventDestroy(ev[0]);
    if (ev[1]) cudaEventDestroy(ev[1]);
    if (stream) cudaStreamDestroy(stream);
    if (stage[0]) cudaFreeHost(stage[0]);
    if (stage[1]) cudaFreeHost(stage[1]);
    ::close(fd);
    throw;
  }

  cudaEventDestroy(ev[0]);
  cudaEventDestroy(ev[1]);
  cudaStreamDestroy(stream);
  cudaFreeHost(stage[0]);
  cudaFreeHost(stage[1]);
  ::close(fd);
}

void stream_load_to_cpu(
    const std::string& path,
    int64_t file_offset,
    torch::Tensor cpu_dst,
    int64_t nbytes,
    int num_threads) {
  TORCH_CHECK(cpu_dst.device().is_cpu() && cpu_dst.is_contiguous(), "cpu_dst must be contiguous CPU tensor");
  TORCH_CHECK(nbytes >= 0 && static_cast<int64_t>(cpu_dst.nbytes()) >= nbytes, "cpu_dst too small");
  if (nbytes == 0) return;

  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("v100w open(O_RDONLY) failed for " + path + ": " + std::strerror(errno));
  }
// Keep normal MGLRU page-cache promotion (avoid WILLNEED readahead storms across 4 ranks).
  try {
    parallel_pread(
        fd,
        reinterpret_cast<uint8_t*>(cpu_dst.data_ptr()),
        static_cast<size_t>(nbytes),
        static_cast<off_t>(file_offset),
        num_threads);
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
}

void stream_write_tensors(
    const std::string& path,
    int64_t base_offset,
    const std::vector<torch::Tensor>& tensors,
    const std::vector<int64_t>& rel_offsets) {
  TORCH_CHECK(tensors.size() == rel_offsets.size(), "tensors/offsets size mismatch");
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT, 0644);
  if (fd < 0) {
    throw std::runtime_error("v100w open(O_WRONLY) failed for " + path + ": " + std::strerror(errno));
  }
  constexpr size_t kChunkBytes = 64ull << 20;
  uint8_t* stage = nullptr;
  try {
    check_cuda(cudaHostAlloc(&stage, kChunkBytes, cudaHostAllocDefault), "cudaHostAlloc write stage");

    // Coalesce consecutive small CUDA tensors into 64 MiB sequential pwrite() calls
    // instead of issuing thousands of tiny pwrite() syscalls.
    bool buf_active = false;
    int64_t buf_start_rel = 0;
    size_t buf_len = 0;

    auto flush_stage = [&]() {
      if (buf_active && buf_len > 0) {
        pwrite_exact(fd, stage, buf_len, static_cast<off_t>(base_offset + buf_start_rel));
      }
      buf_active = false;
      buf_start_rel = 0;
      buf_len = 0;
    };

    for (size_t i = 0; i < tensors.size(); ++i) {
      torch::Tensor t = tensors[i].contiguous();
      const size_t nbytes = t.nbytes();
      if (nbytes == 0) continue;
      const int64_t rel = rel_offsets[i];
      if (t.is_cuda()) {
        c10::cuda::CUDAGuard guard(t.device());
        const auto* src = reinterpret_cast<const uint8_t*>(t.data_ptr());
        if (nbytes <= kChunkBytes) {
          if (buf_active) {
            const int64_t gap = rel - (buf_start_rel + static_cast<int64_t>(buf_len));
            const int64_t new_end = (rel - buf_start_rel) + static_cast<int64_t>(nbytes);
            if (gap >= 0 && new_end <= static_cast<int64_t>(kChunkBytes)) {
              if (gap > 0) {
                std::memset(stage + buf_len, 0, static_cast<size_t>(gap));
              }
              check_cuda(
                  cudaMemcpy(stage + (rel - buf_start_rel), src, nbytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy D2H coalesce");
              buf_len = static_cast<size_t>(new_end);
              continue;
            }
            flush_stage();
          }
          buf_active = true;
          buf_start_rel = rel;
          check_cuda(cudaMemcpy(stage, src, nbytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H start");
          buf_len = nbytes;
        } else {
          flush_stage();
          size_t pos = 0;
          while (pos < nbytes) {
            const size_t chunk = std::min(kChunkBytes, nbytes - pos);
            check_cuda(cudaMemcpy(stage, src + pos, chunk, cudaMemcpyDeviceToHost), "cudaMemcpy D2H large");
            pwrite_exact(fd, stage, chunk, static_cast<off_t>(base_offset + rel + static_cast<int64_t>(pos)));
            pos += chunk;
          }
        }
      } else {
        flush_stage();
        pwrite_exact(
            fd,
            reinterpret_cast<const uint8_t*>(t.data_ptr()),
            nbytes,
            static_cast<off_t>(base_offset + rel));
      }
    }
    flush_stage();
  } catch (...) {
    if (stage) cudaFreeHost(stage);
    ::close(fd);
    throw;
  }
  cudaFreeHost(stage);
  ::close(fd);
}

}  // namespace sglang::sm70_v100w

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "stream_load_to_gpu",
      &sglang::sm70_v100w::stream_load_to_gpu,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "stream_load_to_cpu",
      &sglang::sm70_v100w::stream_load_to_cpu,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "stream_write_tensors",
      &sglang::sm70_v100w::stream_write_tensors,
      py::call_guard<py::gil_scoped_release>());
}
