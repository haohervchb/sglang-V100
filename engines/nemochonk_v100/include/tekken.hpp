#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "json.hpp"

namespace nc {

struct ChatMessage {
  std::string role;          // "system" | "user" | "assistant" | "tool"
  std::string content;
  std::string reasoning;     // optional assistant reasoning
  std::string tool_call_id;  // for role == "tool"
  std::string name;          // optional tool name
  struct ToolCallItem {
    std::string id;
    std::string name;
    std::string arguments;
  };
  std::vector<ToolCallItem> tool_calls;

  struct ContentPart {
    std::string text;                // Non-image text chunk (may be empty)
    bool is_image = false;
    int grid_h = 0, grid_w = 0;
    std::vector<uint16_t> rgb_chw_f16;  // CLIP-normalized FP16 CHW pixels
  };
  // Populated only for user turns containing images; when non-empty, content order follows parts.
  std::vector<ContentPart> parts;
};

struct EncodedChatImage {
  int32_t at = 0, n = 0;
  int32_t grid_h = 0, grid_w = 0;
  std::vector<uint16_t> rgb_chw_f16;
};

// Pure C++20 Tekken v15 BPE Tokenizer (libpcre2-8 JIT via dlopen, ZERO Python!)
class TekkenTokenizer {
 public:
  TekkenTokenizer() = default;
  ~TekkenTokenizer();
  TekkenTokenizer(const TekkenTokenizer&) = delete;
  TekkenTokenizer& operator=(const TekkenTokenizer&) = delete;

  void load(const std::string& tekken_json_path);

  // Encode raw text (without BOS/EOS), thread-safe!
  std::vector<int32_t> encode(std::string_view text, bool allow_special = false) const;

  // Decode token IDs to UTF-8 string (skipping control special tokens unless include_special=true)
  std::string decode(const std::vector<int32_t>& ids, bool include_special = false) const;
  std::string decode_token(int32_t id, bool include_special = false) const;

  // Exact Mistral v15 chat completion formatting matching mistral_common!
  std::vector<int32_t> encode_chat(
      const std::vector<ChatMessage>& messages,
      const Json* tools_json = nullptr,
      const std::string& reasoning_effort = "high",
      std::vector<EncodedChatImage>* out_images = nullptr) const;

  int32_t vocab_size() const { return num_vocab_tokens_; }
  int32_t num_special() const { return num_special_tokens_; }
  bool is_control_token(int32_t id) const {
    return id >= 0 && id < static_cast<int32_t>(special_is_control_.size()) && special_is_control_[id];
  }

 private:
  void encode_piece_bpe(std::string_view piece, std::vector<int32_t>& out) const;

  int32_t num_vocab_tokens_ = 262144;
  int32_t num_special_tokens_ = 1000;

  // id -> raw bytes (for id >= num_special_tokens_, id_to_bytes_[id - num_special])
  std::vector<std::string> id_to_bytes_;
  std::vector<std::string> special_strs_;
  std::vector<bool> special_is_control_;

  // Transparent string_view lookup hash table: token bytes -> BPE rank (0..261143)
  struct SvHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
      // FNV-1a 64-bit
      size_t h = 14695981039346656037ull;
      for (unsigned char c : sv) {
        h ^= c;
        h *= 1099511628211ull;
      }
      return h;
    }
  };
  struct SvEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
  };
  std::unordered_map<std::string, int32_t, SvHash, SvEq> bytes_to_rank_;
  std::unordered_map<std::string, int32_t, SvHash, SvEq> special_to_id_;

  // Dynamically loaded libpcre2-8 handles (opaque pointers)
  void* pcre2_lib_ = nullptr;
  void* pcre2_code_ = nullptr;
  using fn_match_data_create_t = void* (*)(const void*, void*);
  using fn_match_data_free_t = void (*)(void*);
  using fn_match_t = int (*)(const void*, const uint8_t*, size_t, size_t, uint32_t, void*, void*);
  using fn_get_ovector_t = size_t* (*)(void*);
  using fn_code_free_t = void (*)(void*);
  fn_match_data_create_t pcre2_md_create_ = nullptr;
  fn_match_data_free_t pcre2_md_free_ = nullptr;
  fn_match_t pcre2_match_ = nullptr;
  fn_get_ovector_t pcre2_get_ovector_ = nullptr;
  fn_code_free_t pcre2_code_free_ = nullptr;
};

}  // namespace nc
