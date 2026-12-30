#include "image_preprocess.hpp"
#include "config.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace nc {
namespace {

bool base64_decode_img(const std::string& in, std::vector<uint8_t>& out) {
  static int8_t kDec[256];
  static bool init = false;
  if (!init) {
    for (int i = 0; i < 256; ++i) kDec[i] = -1;
    const std::string alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < alpha.size(); ++i) kDec[static_cast<uint8_t>(alpha[i])] = static_cast<int8_t>(i);
    kDec[static_cast<uint8_t>('-')] = 62;
    kDec[static_cast<uint8_t>('_')] = 63;
    init = true;
  }
  out.clear();
  out.reserve((in.size() / 4) * 3 + 3);
  int val = 0, bits = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    const int8_t v = kDec[c];
    if (v < 0) return false;
    val = (val << 6) | v;
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return !out.empty();
}

struct CubicTaps {
  int idx[4];
  float w[4];
};

void build_cubic_taps(int in_sz, int out_sz, std::vector<CubicTaps>& out) {
  constexpr double kA = -0.5;
  out.resize(out_sz);
  const double scale = static_cast<double>(in_sz) / static_cast<double>(out_sz);
  const int offs[4] = {-1, 0, 1, 2};
  for (int d = 0; d < out_sz; ++d) {
    const double pos = (d + 0.5) * scale - 0.5;
    const double fl = std::floor(pos);
    const int base = static_cast<int>(fl);
    const double f = pos - fl;
    double w[4], sum = 0.0;
    for (int k = 0; k < 4; ++k) {
      const double x = std::fabs(f - offs[k]);
      double v = 0.0;
      if (x < 1.0) v = (kA + 2.0) * x * x * x - (kA + 3.0) * x * x + 1.0;
      else if (x < 2.0) v = kA * x * x * x - 5.0 * kA * x * x + 8.0 * kA * x - 4.0 * kA;
      w[k] = v;
      sum += v;
    }
    for (int k = 0; k < 4; ++k) {
      out[d].w[k] = static_cast<float>(w[k] / sum);
      out[d].idx[k] = std::min(std::max(base + offs[k], 0), in_sz - 1);
    }
  }
}

}  // namespace

bool preprocess_image_url(const std::string& url, PreprocessedImage& out, std::string& err) {
  std::vector<uint8_t> bytes;
  if (url.rfind("data:", 0) == 0) {
    const size_t comma = url.find(',');
    if (comma == std::string::npos) {
      err = "malformed data: image URL (missing comma)";
      return false;
    }
    const std::string header = url.substr(0, comma);
    if (header.find("base64") == std::string::npos) {
      err = "only base64-encoded data: image URLs are supported";
      return false;
    }
    if (!base64_decode_img(url.substr(comma + 1), bytes)) {
      err = "invalid base64 payload in data: image URL";
      return false;
    }
  } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
    err = "external http(s) image URLs are disabled; send a data:image base64 URL or local file path";
    return false;
  } else {
    std::string path = url;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
      err = "cannot open local image file: " + path;
      return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || sz > (64LL << 20)) {
      err = "image file size out of allowed range (0..64 MiB)";
      return false;
    }
    f.seekg(0, std::ios::beg);
    bytes.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) {
      err = "failed to read local image file: " + path;
      return false;
    }
  }

  int w = 0, h = 0, comp = 0;
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    err = "image payload too large";
    return false;
  }
  uint8_t* rgba = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4);
  if (!rgba) {
    err = "unsupported or corrupt image format (expected PNG/JPEG/BMP/GIF)";
    return false;
  }
  if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || static_cast<int64_t>(w) * h > 64LL * 1024 * 1024) {
    stbi_image_free(rgba);
    err = "decoded image dimensions out of range";
    return false;
  }

  // Composite RGBA over white background (matches mistral_common._convert_to_rgb), store 0..255 float HWC.
  std::vector<float> src(static_cast<size_t>(w) * h * 3);
  for (int i = 0; i < w * h; ++i) {
    const uint32_t a = rgba[i * 4 + 3];
    for (int c = 0; c < 3; ++c) {
      const uint32_t sc = rgba[i * 4 + c];
      src[i * 3 + c] = static_cast<float>((sc * a + 255u * (255u - a) + 127u) / 255u);
    }
  }
  stbi_image_free(rgba);

  // Pixel budget per mistral_common ImageConfig: patch=14, spatial_merge=2, max_image_size=1540.
  const double ratio = std::max({1.0, static_cast<double>(w) / 1540.0, static_cast<double>(h) / 1540.0});
  const int rw = static_cast<int>(std::nearbyint(w / ratio));
  const int rh = static_cast<int>(std::nearbyint(h / ratio));
  const int w_tok = std::min(std::max((rw - 1) / 28 + 1, 1), 55);
  const int h_tok = std::min(std::max((rh - 1) / 28 + 1, 1), 55);
  const int dw = w_tok * 28, dh = h_tok * 28;

  std::vector<CubicTaps> xt, yt;
  build_cubic_taps(w, dw, xt);
  build_cubic_taps(h, dh, yt);

  // Separable bicubic resize on HWC float32.
  std::vector<float> tmp(static_cast<size_t>(h) * dw * 3, 0.0f);
  for (int y = 0; y < h; ++y) {
    const float* row_in = src.data() + static_cast<size_t>(y) * w * 3;
    float* row_out = tmp.data() + static_cast<size_t>(y) * dw * 3;
    for (int x = 0; x < dw; ++x) {
      const CubicTaps& t = xt[x];
      for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc += row_in[t.idx[k] * 3 + c] * t.w[k];
        row_out[x * 3 + c] = acc;
      }
    }
  }

  // Normalize with CLIP mean/std into FP16 CHW (matches mistral_common.transform_image).
  constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  out.grid_h = h_tok;
  out.grid_w = w_tok;
  out.rgb_chw_f16.resize(static_cast<size_t>(3) * dh * dw);
  for (int c = 0; c < 3; ++c) {
    uint16_t* plane = out.rgb_chw_f16.data() + static_cast<size_t>(c) * dh * dw;
    for (int y = 0; y < dh; ++y) {
      uint16_t* dst = plane + static_cast<size_t>(y) * dw;
      const CubicTaps& t = yt[y];
      for (int x = 0; x < dw; ++x) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) {
          acc += tmp[(static_cast<size_t>(t.idx[k]) * dw + x) * 3 + c] * t.w[k];
        }
        const float v = acc / 255.0f;
        dst[x] = __half_as_ushort(__float2half_rn((v - kMean[c]) / kStd[c]));
      }
    }
  }
  return true;
}

}  // namespace nc
