#include "weights.hpp"
#include "common.hpp"
#include "json.hpp"
#include "kernels.cuh"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nc {

void* GpuWeights::gpu_alloc(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, bytes));
  allocs.push_back(p);
  total_bytes += bytes;
  return p;
}

void GpuWeights::destroy() {
  CUDA_CHECK(cudaSetDevice(rank));
  for (void* p : allocs) {
    if (p) cudaFree(p);
  }
  allocs.clear();
  total_bytes = 0;
}

namespace {

struct MappedFile {
  int fd = -1;
  uint8_t* base = nullptr;
  size_t size = 0;
  ~MappedFile() {
    if (base && base != MAP_FAILED) munmap(base, size);
    if (fd >= 0) close(fd);
  }
};

struct TensorView {
  const uint8_t* ptr = nullptr;
  size_t nbytes = 0;
  std::string dtype;
  std::vector<int64_t> shape;
};

class SafetensorsIndex {
 public:
  void open_dir(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) throw std::runtime_error("Cannot open model dir: " + dir);
    std::vector<std::string> files;
    while (struct dirent* e = readdir(d)) {
      std::string name(e->d_name);
      if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
        files.push_back(dir + "/" + name);
      }
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("No .safetensors files in " + dir);

    for (const auto& path : files) {
      auto mf = std::make_unique<MappedFile>();
      mf->fd = open(path.c_str(), O_RDONLY);
      if (mf->fd < 0) throw std::runtime_error("Cannot open " + path);
      struct stat st{};
      if (fstat(mf->fd, &st) != 0) throw std::runtime_error("fstat failed " + path);
      mf->size = static_cast<size_t>(st.st_size);
      mf->base = static_cast<uint8_t*>(mmap(nullptr, mf->size, PROT_READ, MAP_PRIVATE, mf->fd, 0));
      if (mf->base == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
      madvise(mf->base, mf->size, MADV_SEQUENTIAL);

      uint64_t hdr_len = 0;
      std::memcpy(&hdr_len, mf->base, sizeof(uint64_t));
      std::string hdr_str(reinterpret_cast<const char*>(mf->base + 8), hdr_len);
      const uint8_t* data_base = mf->base + 8 + hdr_len;

      Json hdr = Json::parse(hdr_str);
      for (const auto& kv : hdr.oval) {
        if (kv.first == "__metadata__") continue;
        // Skip unused qscale tensors only (load all language + Pixtral vision tensors!)
        if (kv.first.find(".qscale_weight") != std::string::npos ||
            kv.first.find(".qscale_act") != std::string::npos) {
          continue;
        }
        TensorView tv;
        tv.dtype = kv.second.find("dtype")->as_string();
        for (const auto& s : kv.second.find("shape")->aval) tv.shape.push_back(s.as_int());
        const auto& offs = kv.second.find("data_offsets")->aval;
        size_t o0 = static_cast<size_t>(offs[0].as_int());
        size_t o1 = static_cast<size_t>(offs[1].as_int());
        tv.ptr = data_base + o0;
        tv.nbytes = o1 - o0;
        tensors_[kv.first] = std::move(tv);
      }
      files_.push_back(std::move(mf));
    }
    fprintf(stderr, "[Loader] Indexed %zu language tensors from %zu safetensors files\n",
            tensors_.size(), files_.size());
  }

  const TensorView& get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      throw std::runtime_error("Missing tensor in safetensors: " + name);
    }
    return it->second;
  }

  bool has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
  }

 private:
  std::vector<std::unique_ptr<MappedFile>> files_;
  std::unordered_map<std::string, TensorView> tensors_;
};

// Convert BF16/F16/F32 slice to FP16 bits on CPU
void convert_to_fp16(const TensorView& tv, size_t elem_off, size_t count, uint16_t* dst) {
  if (tv.dtype == "BF16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr) + elem_off;
    for (size_t i = 0; i < count; ++i) dst[i] = bf16_to_fp16_bits(src[i]);
  } else if (tv.dtype == "F16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr) + elem_off;
    std::memcpy(dst, src, count * sizeof(uint16_t));
  } else if (tv.dtype == "F32") {
    const float* src = reinterpret_cast<const float*>(tv.ptr) + elem_off;
    for (size_t i = 0; i < count; ++i) dst[i] = f32_to_fp16_bits(src[i]);
  } else {
    throw std::runtime_error("Unsupported dtype for fp16 convert: " + tv.dtype);
  }
}

void convert_to_f32(const TensorView& tv, size_t elem_off, size_t count, float* dst) {
  if (tv.dtype == "F32") {
    const float* src = reinterpret_cast<const float*>(tv.ptr) + elem_off;
    std::memcpy(dst, src, count * sizeof(float));
  } else if (tv.dtype == "BF16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr) + elem_off;
    for (size_t i = 0; i < count; ++i) dst[i] = bf16_to_f32(src[i]);
  } else {
    throw std::runtime_error("Unsupported dtype for f32 convert: " + tv.dtype);
  }
}

// Convert a column-sharded [rows, full_cols] -> [rows, shard_cols] (starting at col_off) to FP16
void convert_col_shard_fp16(const TensorView& tv, int rows, int full_cols, int col_off, int shard_cols, uint16_t* dst) {
  if (tv.dtype == "BF16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr);
    for (int r = 0; r < rows; ++r) {
      const uint16_t* srow = src + static_cast<size_t>(r) * full_cols + col_off;
      uint16_t* drow = dst + static_cast<size_t>(r) * shard_cols;
      for (int c = 0; c < shard_cols; ++c) drow[c] = bf16_to_fp16_bits(srow[c]);
    }
  } else if (tv.dtype == "F16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr);
    for (int r = 0; r < rows; ++r) {
      std::memcpy(dst + static_cast<size_t>(r) * shard_cols,
                  src + static_cast<size_t>(r) * full_cols + col_off,
                  shard_cols * sizeof(uint16_t));
    }
  } else {
    throw std::runtime_error("Unsupported col-shard dtype: " + tv.dtype);
  }
}

struct RankLoader {
  const SafetensorsIndex& idx;
  GpuWeights& gw;
  int rank;
  cudaStream_t stream = nullptr;

  // Reusable staging buffers (freed after load!)
  std::vector<uint16_t> h_fp16;
  std::vector<uint8_t>  h_raw_w;
  std::vector<uint8_t>  h_raw_s;
  __half*  d_fp16_stage = nullptr;
  size_t   d_fp16_cap = 0;
  uint8_t* d_raw_w = nullptr;
  uint8_t* d_raw_s = nullptr;

  void init_staging() {
    CUDA_CHECK(cudaSetDevice(rank));
    CUDA_CHECK(cudaStreamCreate(&stream));
    // Largest dense FP16 matrix per GPU is lm_head [65536, 3072] (201M halves = 384 MiB)
    // For W8A16 quantization we only need max(65536*3072) during lm_head, or 16M halves for layers.
    d_fp16_cap = static_cast<size_t>(4608) * 3072; // 14.1M halves (27 MiB)
    CUDA_CHECK(cudaMalloc(&d_fp16_stage, d_fp16_cap * sizeof(__half)));
    // Largest MXFP4 raw expert slab: 512 * 1024 * 384 = 192 MiB weights, 12 MiB scales
    CUDA_CHECK(cudaMalloc(&d_raw_w, 512ull * 1024 * 384));
    CUDA_CHECK(cudaMalloc(&d_raw_s, 512ull * 1024 * 24));
    h_raw_w.resize(512ull * 1024 * 384);
    h_raw_s.resize(512ull * 1024 * 24);
  }

  void free_staging() {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_fp16_stage));
    CUDA_CHECK(cudaFree(d_raw_w));
    CUDA_CHECK(cudaFree(d_raw_s));
    CUDA_CHECK(cudaStreamDestroy(stream));
    h_fp16.clear(); h_fp16.shrink_to_fit();
    h_raw_w.clear(); h_raw_w.shrink_to_fit();
    h_raw_s.clear(); h_raw_s.shrink_to_fit();
  }

  float* load_f32_full(const std::string& name, int expected) {
    const auto& tv = idx.get(name);
    std::vector<float> buf(expected);
    convert_to_f32(tv, 0, expected, buf.data());
    float* d = static_cast<float*>(gw.gpu_alloc(expected * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d, buf.data(), expected * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return d;
  }

  float* load_f32_shard0(const std::string& name, int local_n) {
    const auto& tv = idx.get(name);
    std::vector<float> buf(local_n);
    convert_to_f32(tv, static_cast<size_t>(rank) * local_n, local_n, buf.data());
    float* d = static_cast<float*>(gw.gpu_alloc(local_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d, buf.data(), local_n * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return d;
  }

  __half* load_f16_full(const std::string& name, size_t elems) {
    const auto& tv = idx.get(name);
    h_fp16.resize(elems);
    convert_to_fp16(tv, 0, elems, h_fp16.data());
    __half* d = static_cast<__half*>(gw.gpu_alloc(elems * sizeof(__half)));
    CUDA_CHECK(cudaMemcpyAsync(d, h_fp16.data(), elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return d;
  }

  __half* load_f16_shard0(const std::string& name, size_t local_elems) {
    const auto& tv = idx.get(name);
    h_fp16.resize(local_elems);
    // Parallel BF16->FP16 for large vocab tables (65536 * 3072 = 201M elems!)
    if (local_elems >= 4 * 1024 * 1024 && tv.dtype == "BF16") {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr) + static_cast<size_t>(rank) * local_elems;
      uint16_t* dst = h_fp16.data();
      const int nthr = 8;
      std::vector<std::thread> th;
      for (int t = 0; t < nthr; ++t) {
        size_t s0 = (local_elems * t) / nthr;
        size_t s1 = (local_elems * (t + 1)) / nthr;
        th.emplace_back([src, dst, s0, s1]() {
          for (size_t i = s0; i < s1; ++i) dst[i] = bf16_to_fp16_bits(src[i]);
        });
      }
      for (auto& t : th) t.join();
    } else {
      convert_to_fp16(tv, static_cast<size_t>(rank) * local_elems, local_elems, h_fp16.data());
    }
    __half* d = static_cast<__half*>(gw.gpu_alloc(local_elems * sizeof(__half)));
    CUDA_CHECK(cudaMemcpyAsync(d, h_fp16.data(), local_elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return d;
  }

  W8Linear upload_and_pack_w8(const uint16_t* host_fp16, int N, int K) {
    W8Linear w;
    w.N = N; w.K = K; w.packed = ((N % 32) == 0 && (K % 16) == 0);
    w.q = static_cast<uint8_t*>(gw.gpu_alloc(static_cast<size_t>(N) * K));
    w.s = static_cast<__half*>(gw.gpu_alloc(static_cast<size_t>(N) * sizeof(__half)));
    const size_t elems = static_cast<size_t>(N) * K;
    __half* src_d = d_fp16_stage;
    bool temp_alloc = false;
    if (elems > d_fp16_cap) {
      CUDA_CHECK(cudaMalloc(&src_d, elems * sizeof(__half)));
      temp_alloc = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(src_d, host_fp16, elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
    w8a16_quantize_and_pack(src_d, w.q, w.s, N, K, w.packed, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (temp_alloc) CUDA_CHECK(cudaFree(src_d));
    return w;
  }

  W8Linear load_w8_full(const std::string& name, int N, int K) {
    const auto& tv = idx.get(name);
    h_fp16.resize(static_cast<size_t>(N) * K);
    convert_to_fp16(tv, 0, static_cast<size_t>(N) * K, h_fp16.data());
    return upload_and_pack_w8(h_fp16.data(), N, K);
  }

  W8Linear load_w8_shard0(const std::string& name, int local_N, int K) {
    const auto& tv = idx.get(name);
    const size_t elems = static_cast<size_t>(local_N) * K;
    h_fp16.resize(elems);
    convert_to_fp16(tv, static_cast<size_t>(rank) * elems, elems, h_fp16.data());
    return upload_and_pack_w8(h_fp16.data(), local_N, K);
  }

  W8Linear load_w8_shard1(const std::string& name, int N, int full_K) {
    const int local_K = full_K / ModelConfig::kTP;
    const auto& tv = idx.get(name);
    h_fp16.resize(static_cast<size_t>(N) * local_K);
    convert_col_shard_fp16(tv, N, full_K, rank * local_K, local_K, h_fp16.data());
    return upload_and_pack_w8(h_fp16.data(), N, local_K);
  }

  WideConnWeights load_wide_conn(const std::string& prefix, const std::string& kind) {
    WideConnWeights wc;
    wc.read_logit  = load_f32_full(prefix + "." + kind + "_connection.reader.read_logit", 3);
    wc.write_logit = load_f32_full(prefix + "." + kind + "_connection.writer.write_logit", 3);
    wc.ret_logit   = load_f32_full(prefix + "." + kind + "_connection.writer.discount.retention_logit", 3);
    wc.norm_w      = load_f16_full(prefix + "." + kind + "_norm.weight", ModelConfig::kHidden);
    return wc;
  }

  void load_gdp(const std::string& pfx, GdpWeights& g) {
    const int H = ModelConfig::kHidden;
    // Stack wq[768], wk[2304], wv[1152], wo_gate[384] -> [4608, 3072]
    h_fp16.resize(static_cast<size_t>(ModelConfig::kGdpLocalQKVGate) * H);
    size_t off = 0;
    auto app_shard0 = [&](const std::string& suffix, int local_rows) {
      const size_t elems = static_cast<size_t>(local_rows) * H;
      convert_to_fp16(idx.get(pfx + ".attention." + suffix), static_cast<size_t>(rank) * elems, elems, h_fp16.data() + off);
      off += elems;
    };
    app_shard0("wq.weight", ModelConfig::kGdpLocalQ);
    app_shard0("wk.weight", ModelConfig::kGdpLocalK);
    app_shard0("wv.weight", ModelConfig::kGdpLocalV);
    app_shard0("wo_gate.weight", ModelConfig::kGdpLocalOut);
    g.wqkv_gate = upload_and_pack_w8(h_fp16.data(), ModelConfig::kGdpLocalQKVGate, H);

    // w_decay_beta [24, 3072] = w_decay[6] + w_beta[18]
    h_fp16.resize(static_cast<size_t>(ModelConfig::kGdpLocalDecayBeta) * H);
    const size_t dec_e = static_cast<size_t>(ModelConfig::kGdpLocalHeads) * H;
    const size_t bet_e = static_cast<size_t>(ModelConfig::kGdpLocalHeads * ModelConfig::kGdpHH) * H;
    convert_to_fp16(idx.get(pfx + ".attention.w_decay.weight"), static_cast<size_t>(rank) * dec_e, dec_e, h_fp16.data());
    convert_to_fp16(idx.get(pfx + ".attention.w_beta.weight"),  static_cast<size_t>(rank) * bet_e, bet_e, h_fp16.data() + dec_e);
    g.w_decay_beta = static_cast<__half*>(gw.gpu_alloc((dec_e + bet_e) * sizeof(__half)));
    CUDA_CHECK(cudaMemcpyAsync(g.w_decay_beta, h_fp16.data(), (dec_e + bet_e) * sizeof(__half), cudaMemcpyHostToDevice, stream));

    // conv1d_w [4224, 4] = q_conv[768] + k_conv[2304] + v_conv[1152]
    h_fp16.resize(static_cast<size_t>(ModelConfig::kGdpLocalQKV) * 4);
    size_t coff = 0;
    auto app_conv = [&](const std::string& suffix, int local_d) {
      const size_t elems = static_cast<size_t>(local_d) * 4;
      convert_to_fp16(idx.get(pfx + ".attention." + suffix), static_cast<size_t>(rank) * elems, elems, h_fp16.data() + coff);
      coff += elems;
    };
    app_conv("q_conv1d.weight", ModelConfig::kGdpLocalQ);
    app_conv("k_conv1d.weight", ModelConfig::kGdpLocalK);
    app_conv("v_conv1d.weight", ModelConfig::kGdpLocalV);
    g.conv1d_w = static_cast<__half*>(gw.gpu_alloc(coff * sizeof(__half)));
    CUDA_CHECK(cudaMemcpyAsync(g.conv1d_w, h_fp16.data(), coff * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    g.A_log    = load_f32_shard0(pfx + ".attention.decay.A_log", ModelConfig::kGdpLocalHeads);
    g.dt_bias  = load_f32_shard0(pfx + ".attention.decay.dt_bias", ModelConfig::kGdpLocalHeads);
    g.o_norm_w = load_f16_shard0(pfx + ".attention.o_norm.weight", ModelConfig::kGdpLocalOut);
    g.o_proj   = load_w8_shard1(pfx + ".attention.wo.weight", H, ModelConfig::kGdpLocalOut * ModelConfig::kTP);
  }

  void load_dsa(const std::string& pfx, DsaWeights& d) {
    const int H = ModelConfig::kHidden;
    // qkv_proj [1536, 3072] = wq_shard[1024] + wk_full[256] + wv_full[256]
    h_fp16.resize(static_cast<size_t>(ModelConfig::kDsaLocalQKV) * H);
    const size_t q_e = static_cast<size_t>(ModelConfig::kDsaLocalQ) * H;
    const size_t kv_e = static_cast<size_t>(ModelConfig::kDsaHeadDim) * H;
    convert_to_fp16(idx.get(pfx + ".attention.wq.weight"), static_cast<size_t>(rank) * q_e, q_e, h_fp16.data());
    convert_to_fp16(idx.get(pfx + ".attention.wk.weight"), 0, kv_e, h_fp16.data() + q_e);
    convert_to_fp16(idx.get(pfx + ".attention.wv.weight"), 0, kv_e, h_fp16.data() + q_e + kv_e);
    d.qkv_proj = upload_and_pack_w8(h_fp16.data(), ModelConfig::kDsaLocalQKV, H);

    d.o_proj = load_w8_shard1(pfx + ".attention.wo.weight", H, ModelConfig::kDsaHeads * ModelConfig::kDsaHeadDim);

    // Indexer (replicated FP16)
    const std::string ipfx = pfx + ".attention.indexer.";
    d.idx_q_norm_w = load_f16_full(ipfx + "q_input_norm.weight", H);
    d.idx_q_norm_b = load_f16_full(ipfx + "q_input_norm.bias", H);
    d.idx_wq_b     = load_f16_full(ipfx + "wq_b.weight", static_cast<size_t>(ModelConfig::kIdxQDim) * H);

    // Stack wk [128, 3072] + weights_proj [4, 3072] -> [132, 3072]
    const size_t k_e = 128ull * H;
    const size_t w_e = 4ull * H;
    h_fp16.resize(k_e + w_e);
    convert_to_fp16(idx.get(ipfx + "wk.weight"), 0, k_e, h_fp16.data());
    convert_to_fp16(idx.get(ipfx + "weights_proj.weight"), 0, w_e, h_fp16.data() + k_e);
    d.idx_wk_w = static_cast<__half*>(gw.gpu_alloc((k_e + w_e) * sizeof(__half)));
    CUDA_CHECK(cudaMemcpyAsync(d.idx_wk_w, h_fp16.data(), (k_e + w_e) * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    d.idx_k_norm_w = load_f16_full(ipfx + "k_norm.weight", 128);
    d.idx_k_norm_b = load_f16_full(ipfx + "k_norm.bias", 128);
  }

  void load_moe(const std::string& pfx, MoeWeights& m, bool has_wide_shortcut) {
    const int H = ModelConfig::kHidden;
    const int E = ModelConfig::kNumExperts;
    const int L = ModelConfig::kLatent;
    const int I = ModelConfig::kLocalExpertInter; // 1024

    m.gate          = load_f16_shard0(pfx + ".gate.weight", static_cast<size_t>(ModelConfig::kLocalExperts) * H);
    m.router_biases = load_f32_shard0(pfx + ".router_biases", ModelConfig::kLocalExperts);
    m.down_proj     = load_w8_shard0(pfx + ".routed_expert_down_proj.weight", ModelConfig::kLocalLatent, H);
    m.routed_norm   = load_f16_full(pfx + ".routed_expert_norm.weight", L);
    m.up_proj       = load_w8_shard1(pfx + ".routed_expert_up_proj.weight", H, L);
    m.shared_w1     = load_w8_shard0(pfx + ".shared_experts.w1.weight", ModelConfig::kLocalSharedInter, H);
    m.shared_w2     = load_w8_shard1(pfx + ".shared_experts.w2.weight", H, ModelConfig::kSharedInter);
    m.shortcut_norm = load_f16_full(pfx + ".shortcut_moe_pre_norm.weight", H);
    if (has_wide_shortcut) {
      m.shortcut_read_logit = load_f32_full(pfx + ".shortcut_moe_reader.read_logit", 3);
    }

    // Gather & shard 512 MXFP4 w1 experts: raw [4096, 384] -> shard dim 0 -> [1024, 384] -> QPN HMMA884!
    const size_t w1_w_stride = static_cast<size_t>(I) * 384;
    const size_t w1_s_stride = static_cast<size_t>(I) * 24;
    for (int e = 0; e < E; ++e) {
      const std::string ep = pfx + ".experts." + std::to_string(e);
      const auto& tw = idx.get(ep + ".w1.weight");
      const auto& ts = idx.get(ep + ".w1.weight_scale");
      std::memcpy(h_raw_w.data() + e * w1_w_stride, tw.ptr + rank * w1_w_stride, w1_w_stride);
      std::memcpy(h_raw_s.data() + e * w1_s_stride, ts.ptr + rank * w1_s_stride, w1_s_stride);
    }
    const size_t q1_bytes = static_cast<size_t>(E) * I * (L / 2);
    const size_t s1_bytes = static_cast<size_t>(E) * I * (L / 32);
    m.experts.w1_q = static_cast<uint8_t*>(gw.gpu_alloc(q1_bytes));
    m.experts.w1_s = static_cast<uint8_t*>(gw.gpu_alloc(s1_bytes));
    m.experts.w1_g = static_cast<float*>(gw.gpu_alloc(static_cast<size_t>(E) * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_raw_w, h_raw_w.data(), E * w1_w_stride, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_raw_s, h_raw_s.data(), E * w1_s_stride, cudaMemcpyHostToDevice, stream));
    mxfp4_qpn_prepack(d_raw_w, d_raw_s, m.experts.w1_q, m.experts.w1_s, m.experts.w1_g, E, I, L, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Gather & shard 512 MXFP4 w2 experts: raw [768, 2048] -> shard dim 1 -> [768, 512] -> QPN HMMA884!
    const size_t w2_w_stride = static_cast<size_t>(L) * 512;
    const size_t w2_s_stride = static_cast<size_t>(L) * 32;
    for (int e = 0; e < E; ++e) {
      const std::string ep = pfx + ".experts." + std::to_string(e);
      const auto& tw = idx.get(ep + ".w2.weight");
      const auto& ts = idx.get(ep + ".w2.weight_scale");
      uint8_t* dw = h_raw_w.data() + e * w2_w_stride;
      uint8_t* ds = h_raw_s.data() + e * w2_s_stride;
      for (int r = 0; r < L; ++r) {
        std::memcpy(dw + r * 512, tw.ptr + r * 2048 + rank * 512, 512);
        std::memcpy(ds + r * 32,  ts.ptr + r * 128  + rank * 32,  32);
      }
    }
    const size_t q2_bytes = static_cast<size_t>(E) * L * (I / 2);
    const size_t s2_bytes = static_cast<size_t>(E) * L * (I / 32);
    m.experts.w2_q = static_cast<uint8_t*>(gw.gpu_alloc(q2_bytes));
    m.experts.w2_s = static_cast<uint8_t*>(gw.gpu_alloc(s2_bytes));
    m.experts.w2_g = static_cast<float*>(gw.gpu_alloc(static_cast<size_t>(E) * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_raw_w, h_raw_w.data(), E * w2_w_stride, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_raw_s, h_raw_s.data(), E * w2_s_stride, cudaMemcpyHostToDevice, stream));
    mxfp4_qpn_prepack(d_raw_w, d_raw_s, m.experts.w2_q, m.experts.w2_s, m.experts.w2_g, E, L, I, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  void run() {
    init_staging();
    const double t0 = now_ms();
    gw.rank = rank;
    const auto specs = build_block_specs();

    // 1. Embeddings, Final Readout & Norm, LM Head (+ W8A16 draft lm_head!)
    const size_t v_elems = static_cast<size_t>(ModelConfig::kLocalVocab) * ModelConfig::kHidden;
    gw.tok_embeddings   = load_f16_shard0("tok_embeddings.weight", v_elems);
    gw.lm_head          = load_f16_shard0("output.weight", v_elems);
    gw.final_read_logit = load_f32_full("wide_residual_readout.read_logit", 3);
    gw.final_norm_w     = load_f16_full("norm.weight", ModelConfig::kHidden);

    // Quantize & pack QPN4 INT4 group-64 LM Head (96 MiB codes + 6 MiB scales = 102 MiB/GPU!)
    gw.lm_head_qpn4.N = ModelConfig::kLocalVocab;
    gw.lm_head_qpn4.K = ModelConfig::kHidden;
    gw.lm_head_qpn4.q = static_cast<uint8_t*>(gw.gpu_alloc(v_elems / 2));
    gw.lm_head_qpn4.s = static_cast<__half*>(gw.gpu_alloc(
        static_cast<size_t>(ModelConfig::kHidden / 64) * ModelConfig::kLocalVocab * sizeof(__half)));
    qpn4_quant_pack_fp16(gw.lm_head, gw.lm_head_qpn4.q, gw.lm_head_qpn4.s,
                         ModelConfig::kLocalVocab, ModelConfig::kHidden, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 2. All 40 Fused Target Blocks
    for (int b = 0; b < ModelConfig::kNumBlocks; ++b) {
      auto& blk = gw.blocks[b];
      blk.spec = specs[b];
      const std::string apfx = "layers." + std::to_string(blk.spec.attn_sublayer);
      blk.attn_conn = load_wide_conn(apfx, "attention");

      if (blk.spec.mixer == MixerKind::GDP) {
        load_gdp(apfx, gw.gdp[blk.spec.gdp_idx]);
      } else {
        load_dsa(apfx, gw.dsa[blk.spec.dsa_idx]);
      }

      if (blk.spec.ffn == FfnKind::DENSE) {
        const std::string fpfx = "layers." + std::to_string(blk.spec.ffn_sublayer);
        blk.ffn_conn = load_wide_conn(fpfx, "ffn");
        auto& dn = gw.dense[blk.spec.dense_idx];
        dn.w1 = load_w8_shard0(fpfx + ".ffn.ffn.w1.weight", ModelConfig::kLocalDenseInter, ModelConfig::kHidden);
        dn.w2 = load_w8_shard1(fpfx + ".ffn.ffn.w2.weight", ModelConfig::kHidden, ModelConfig::kDenseInter);
      } else if (blk.spec.ffn == FfnKind::MOE) {
        // Shortcut MoE shares the exact same safetensors layer prefix as its preceding mixer!
        blk.ffn_conn = load_wide_conn(apfx, "ffn");
        load_moe(apfx, gw.moe[blk.spec.moe_idx], true);
      }
    }

    // 3. Built-in MTP-3 Drafter (1 layer: DSA + Shortcut LatentMoE)
    gw.mtp.norm_e       = load_f16_full("mtp_norm_e.weight", ModelConfig::kHidden);
    gw.mtp.norm_h       = load_f16_full("mtp_norm_h.weight", ModelConfig::kHidden);
    gw.mtp.norm         = load_f16_full("mtp_norm.weight", ModelConfig::kHidden);
    gw.mtp.attn_norm    = load_f16_full("mtp_layers.0.attention_norm.weight", ModelConfig::kHidden);
    gw.mtp.ffn_norm     = load_f16_full("mtp_layers.0.ffn_norm.weight", ModelConfig::kHidden);
    gw.mtp.eagle_linear = load_w8_shard1("mtp_linear.weight", ModelConfig::kHidden, ModelConfig::kHidden * 2);
    load_dsa("mtp_layers.0", gw.mtp.dsa);
    load_moe("mtp_layers.0", gw.mtp.moe, false);

    // 4. Built-in Pixtral Vision Encoder + PatchMerger + VisionLanguageAdapter (TP4 FP16, ~0.77 GiB/GPU!)
    if (idx.has("vision_encoder.patch_conv.weight")) {
      auto& v = gw.vision;
      constexpr int VD = VisionWeights::kHidden;
      constexpr int VI = VisionWeights::kLocalInter;
      constexpr int VQ = VisionWeights::kLocalQ;
      v.patch_conv = load_f16_full("vision_encoder.patch_conv.weight", static_cast<size_t>(VD) * 3 * 14 * 14);
      v.ln_pre     = load_f16_full("vision_encoder.ln_pre.weight", VD);
      for (int l = 0; l < VisionWeights::kLayers; ++l) {
        auto& vl = v.layers[l];
        const std::string vp = "vision_encoder.transformer.layers." + std::to_string(l);
        vl.attn_norm = load_f16_full(vp + ".attention_norm.weight", VD);
        // Stack TP4 row-sharded wq[512], wk[512], wv[512] -> [1536, 2048]
        const size_t q_elems = static_cast<size_t>(VQ) * VD;
        h_fp16.resize(3 * q_elems);
        convert_to_fp16(idx.get(vp + ".attention.wq.weight"), static_cast<size_t>(rank) * q_elems, q_elems, h_fp16.data() + 0 * q_elems);
        convert_to_fp16(idx.get(vp + ".attention.wk.weight"), static_cast<size_t>(rank) * q_elems, q_elems, h_fp16.data() + 1 * q_elems);
        convert_to_fp16(idx.get(vp + ".attention.wv.weight"), static_cast<size_t>(rank) * q_elems, q_elems, h_fp16.data() + 2 * q_elems);
        vl.wqkv = static_cast<__half*>(gw.gpu_alloc(3 * q_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemcpyAsync(vl.wqkv, h_fp16.data(), 3 * q_elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
        // TP4 col-sharded wo [2048, 512]
        h_fp16.resize(static_cast<size_t>(VD) * VQ);
        convert_col_shard_fp16(idx.get(vp + ".attention.wo.weight"), VD, VD, rank * VQ, VQ, h_fp16.data());
        vl.wo = static_cast<__half*>(gw.gpu_alloc(static_cast<size_t>(VD) * VQ * sizeof(__half)));
        CUDA_CHECK(cudaMemcpyAsync(vl.wo, h_fp16.data(), static_cast<size_t>(VD) * VQ * sizeof(__half), cudaMemcpyHostToDevice, stream));

        vl.ffn_norm = load_f16_full(vp + ".ffn_norm.weight", VD);
        // Stack TP4 row-sharded w1[1536], w3[1536] -> [3072, 2048]
        const size_t i_elems = static_cast<size_t>(VI) * VD;
        h_fp16.resize(2 * i_elems);
        convert_to_fp16(idx.get(vp + ".feed_forward.w1.weight"), static_cast<size_t>(rank) * i_elems, i_elems, h_fp16.data() + 0 * i_elems);
        convert_to_fp16(idx.get(vp + ".feed_forward.w3.weight"), static_cast<size_t>(rank) * i_elems, i_elems, h_fp16.data() + 1 * i_elems);
        vl.w13 = static_cast<__half*>(gw.gpu_alloc(2 * i_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemcpyAsync(vl.w13, h_fp16.data(), 2 * i_elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
        // TP4 col-sharded w2 [2048, 1536]
        h_fp16.resize(static_cast<size_t>(VD) * VI);
        convert_col_shard_fp16(idx.get(vp + ".feed_forward.w2.weight"), VD, VisionWeights::kInter, rank * VI, VI, h_fp16.data());
        vl.w2 = static_cast<__half*>(gw.gpu_alloc(static_cast<size_t>(VD) * VI * sizeof(__half)));
        CUDA_CHECK(cudaMemcpyAsync(vl.w2, h_fp16.data(), static_cast<size_t>(VD) * VI * sizeof(__half), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      v.pre_mm_norm    = load_f16_full("pre_mm_projector_norm.weight", VD);
      v.patch_merger_w = load_f16_full("patch_merger.merging_layer.weight", static_cast<size_t>(VD) * (VD * 4));
      v.adapter_w_in   = load_f16_full("vision_language_adapter.w_in.weight", static_cast<size_t>(ModelConfig::kHidden) * VD);
      v.adapter_w_out  = load_f16_full("vision_language_adapter.w_out.weight", static_cast<size_t>(ModelConfig::kHidden) * ModelConfig::kHidden);
      v.loaded = true;
    }

    free_staging();
    const double ms = now_ms() - t0;
    fprintf(stderr, "[Loader] GPU %d loaded %.2f GiB in %.2f s\n",
            rank, gw.total_bytes / (1024.0 * 1024.0 * 1024.0), ms / 1000.0);
  }
};

}  // namespace

void load_weights_all_gpus(const std::string& model_dir, std::array<GpuWeights, 4>& weights) {
  const double t0 = now_ms();
  SafetensorsIndex idx;
  idx.open_dir(model_dir);

  std::array<std::exception_ptr, 4> errs{};
  std::vector<std::thread> threads;
  for (int r = 0; r < 4; ++r) {
    threads.emplace_back([&, r]() {
      try {
        RankLoader loader{idx, weights[r], r, nullptr, {}, {}, {}};
        loader.run();
      } catch (...) {
        errs[r] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int r = 0; r < 4; ++r) {
    if (errs[r]) std::rethrow_exception(errs[r]);
  }
  fprintf(stderr, "[Loader] All 4 GPUs ready in %.2f s total!\n", (now_ms() - t0) / 1000.0);
}

}  // namespace nc
