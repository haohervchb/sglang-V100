#include "tekken.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {

void* nc_tok_create(const char* tekken_json_path) {
  if (!tekken_json_path) return nullptr;
  try {
    auto* tok = new nc::TekkenTokenizer();
    tok->load(tekken_json_path);
    return static_cast<void*>(tok);
  } catch (...) {
    return nullptr;
  }
}

void nc_tok_destroy(void* handle) {
  delete static_cast<nc::TekkenTokenizer*>(handle);
}

int32_t nc_tok_vocab_size(void* handle) {
  if (!handle) return 0;
  return static_cast<nc::TekkenTokenizer*>(handle)->vocab_size();
}

int32_t nc_tok_num_special(void* handle) {
  if (!handle) return 0;
  return static_cast<nc::TekkenTokenizer*>(handle)->num_special();
}

int32_t nc_tok_encode(void* handle, const char* text, size_t len, int32_t allow_special,
                      int32_t** out_ids, size_t* out_len) {
  if (!handle || !out_ids || !out_len) return -1;
  *out_ids = nullptr;
  *out_len = 0;
  try {
    auto* tok = static_cast<nc::TekkenTokenizer*>(handle);
    std::string_view sv(text ? text : "", len);
    std::vector<int32_t> ids = tok->encode(sv, allow_special != 0);
    *out_len = ids.size();
    if (!ids.empty()) {
      auto* buf = static_cast<int32_t*>(std::malloc(ids.size() * sizeof(int32_t)));
      if (!buf) return -2;
      std::memcpy(buf, ids.data(), ids.size() * sizeof(int32_t));
      *out_ids = buf;
    }
    return 0;
  } catch (...) {
    return -3;
  }
}

int32_t nc_tok_decode(void* handle, const int32_t* ids, size_t n, int32_t include_special,
                      char** out_bytes, size_t* out_len) {
  if (!handle || !out_bytes || !out_len) return -1;
  *out_bytes = nullptr;
  *out_len = 0;
  try {
    auto* tok = static_cast<nc::TekkenTokenizer*>(handle);
    std::vector<int32_t> vec(ids, ids + n);
    std::string s = tok->decode(vec, include_special != 0);
    *out_len = s.size();
    auto* buf = static_cast<char*>(std::malloc(s.size() + 1));
    if (!buf) return -2;
    if (!s.empty()) std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    *out_bytes = buf;
    return 0;
  } catch (...) {
    return -3;
  }
}

int32_t nc_tok_decode_token(void* handle, int32_t id, int32_t include_special,
                            char** out_bytes, size_t* out_len) {
  if (!handle || !out_bytes || !out_len) return -1;
  *out_bytes = nullptr;
  *out_len = 0;
  try {
    auto* tok = static_cast<nc::TekkenTokenizer*>(handle);
    std::string s = tok->decode_token(id, include_special != 0);
    *out_len = s.size();
    auto* buf = static_cast<char*>(std::malloc(s.size() + 1));
    if (!buf) return -2;
    if (!s.empty()) std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    *out_bytes = buf;
    return 0;
  } catch (...) {
    return -3;
  }
}

void nc_tok_free(void* ptr) {
  std::free(ptr);
}

}  // extern "C"
