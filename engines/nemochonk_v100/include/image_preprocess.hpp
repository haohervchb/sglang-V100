#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nc {

struct PreprocessedImage {
  int grid_h = 0;                  // Merged LLM token rows (H_px / 28)
  int grid_w = 0;                  // Merged LLM token cols (W_px / 28)
  std::vector<uint16_t> rgb_chw_f16;  // [3, grid_h*28, grid_w*28] CLIP-normalized FP16 bits
};

// Accepts data:image/...;base64,..., file://..., or local filesystem paths.
// External http(s) URLs are rejected by design (no SSRF fetch from server).
bool preprocess_image_url(const std::string& url, PreprocessedImage& out, std::string& err);

}  // namespace nc
