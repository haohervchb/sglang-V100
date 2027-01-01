#include "tekken.hpp"
#include "config.hpp"

#include <dlfcn.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace nc {

namespace {

// PCRE2 ABI-frozen constants (from pcre2.h)
constexpr uint32_t kPcre2Utf        = 0x00080000u;
constexpr uint32_t kPcre2Ucp        = 0x00020000u;
constexpr uint32_t kPcre2NoUtfCheck = 0x40000000u;
constexpr uint32_t kPcre2JitComplete = 0x00000001u;

std::string base64_decode(std::string_view in) {
  static constexpr int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::string out;
  out.reserve((in.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    int d = T[c];
    if (d < 0) continue;
    val = (val << 6) | d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

}  // namespace

TekkenTokenizer::~TekkenTokenizer() {
  if (pcre2_code_ && pcre2_code_free_) {
    pcre2_code_free_(pcre2_code_);
    pcre2_code_ = nullptr;
  }
  if (pcre2_lib_) {
    dlclose(pcre2_lib_);
    pcre2_lib_ = nullptr;
  }
}

void TekkenTokenizer::load(const std::string& tekken_json_path) {
  std::ifstream ifs(tekken_json_path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open tekken.json: " + tekken_json_path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

  Json root = Json::parse(raw);
  const Json* cfg = root.find("config");
  if (!cfg) throw std::runtime_error("tekken.json missing config");
  num_vocab_tokens_ = static_cast<int32_t>(cfg->find("default_vocab_size")->as_int(262144));
  num_special_tokens_ = static_cast<int32_t>(cfg->find("default_num_special_tokens")->as_int(1000));
  std::string pattern = cfg->find("pattern")->as_string();

  // Load special tokens
  special_strs_.assign(num_special_tokens_, "");
  special_is_control_.assign(num_special_tokens_, true);
  if (const Json* sp = root.find("special_tokens"); sp && sp->is_array()) {
    for (const auto& item : sp->aval) {
      int32_t r = static_cast<int32_t>(item.find("rank")->as_int(-1));
      if (r >= 0 && r < num_special_tokens_) {
        std::string s = item.find("token_str")->as_string();
        bool ctrl = item.find("is_control") ? item.find("is_control")->as_bool(true) : true;
        special_strs_[r] = s;
        special_is_control_[r] = ctrl;
        special_to_id_[s] = r;
      }
    }
  }

  // Load BPE vocab (rank -> bytes; token ID = rank + num_special_tokens_)
  const int32_t num_bpe = num_vocab_tokens_ - num_special_tokens_;
  id_to_bytes_.assign(num_bpe, "");
  bytes_to_rank_.reserve(static_cast<size_t>(num_bpe) * 2);
  if (const Json* vc = root.find("vocab"); vc && vc->is_array()) {
    for (const auto& item : vc->aval) {
      int32_t r = static_cast<int32_t>(item.find("rank")->as_int(-1));
      if (r < 0 || r >= num_bpe) continue;
      std::string bytes = base64_decode(item.find("token_bytes")->as_string());
      id_to_bytes_[r] = bytes;
      bytes_to_rank_.emplace(std::move(bytes), r);
    }
  }

  // Dynamically load libpcre2-8 for exact Unicode regex pre-tokenization (JIT accelerated)
  pcre2_lib_ = dlopen("libpcre2-8.so.0", RTLD_NOW | RTLD_LOCAL);
  if (!pcre2_lib_) pcre2_lib_ = dlopen("libpcre2-8.so", RTLD_NOW | RTLD_LOCAL);
  if (!pcre2_lib_) throw std::runtime_error("Failed to dlopen libpcre2-8.so.0");

  using fn_compile_t = void* (*)(const uint8_t*, size_t, uint32_t, int*, size_t*, void*);
  using fn_jit_compile_t = int (*)(void*, uint32_t);
  auto pcre2_compile = reinterpret_cast<fn_compile_t>(dlsym(pcre2_lib_, "pcre2_compile_8"));
  auto pcre2_jit_compile = reinterpret_cast<fn_jit_compile_t>(dlsym(pcre2_lib_, "pcre2_jit_compile_8"));
  pcre2_md_create_ = reinterpret_cast<fn_match_data_create_t>(dlsym(pcre2_lib_, "pcre2_match_data_create_from_pattern_8"));
  pcre2_md_free_ = reinterpret_cast<fn_match_data_free_t>(dlsym(pcre2_lib_, "pcre2_match_data_free_8"));
  pcre2_match_ = reinterpret_cast<fn_match_t>(dlsym(pcre2_lib_, "pcre2_match_8"));
  pcre2_get_ovector_ = reinterpret_cast<fn_get_ovector_t>(dlsym(pcre2_lib_, "pcre2_get_ovector_pointer_8"));
  pcre2_code_free_ = reinterpret_cast<fn_code_free_t>(dlsym(pcre2_lib_, "pcre2_code_free_8"));
  if (!pcre2_compile || !pcre2_md_create_ || !pcre2_match_ || !pcre2_get_ovector_) {
    throw std::runtime_error("Missing required libpcre2-8 symbols");
  }

  int errcode = 0;
  size_t erroff = 0;
  pcre2_code_ = pcre2_compile(
      reinterpret_cast<const uint8_t*>(pattern.data()), pattern.size(),
      kPcre2Utf | kPcre2Ucp, &errcode, &erroff, nullptr);
  if (!pcre2_code_) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "pcre2_compile_8 failed err=%d off=%zu", errcode, erroff);
    throw std::runtime_error(buf);
  }
  if (pcre2_jit_compile) {
    pcre2_jit_compile(pcre2_code_, kPcre2JitComplete);
  }
}

void TekkenTokenizer::encode_piece_bpe(std::string_view piece, std::vector<int32_t>& out) const {
  const size_t n = piece.size();
  if (n == 0) return;

  // Anti-DoS bounded sub-piece chunking for pathological >64 KiB whitespace-free blobs.
  // 65536 is an exact multiple of Tekken v15's max token length (1024) and respects UTF-8 boundaries.
  constexpr size_t kMaxBpePiece = 65536;
  if (n > kMaxBpePiece) {
    size_t pos = 0;
    while (pos < n) {
      size_t end = std::min(pos + kMaxBpePiece, n);
      // Do not split mid-UTF-8 codepoint if we can back up up to 3 continuation bytes
      if (end < n) {
        size_t back = 0;
        while (back < 3 && end > pos && (static_cast<unsigned char>(piece[end]) & 0xC0u) == 0x80u) {
          --end;
          ++back;
        }
        if (end == pos) end = std::min(pos + kMaxBpePiece, n);
      }
      encode_piece_bpe(piece.substr(pos, end - pos), out);
      pos = end;
    }
    return;
  }

  // Fast path: whole piece is in vocab (handles >80% of tokens in 1 hash lookup!)
  if (auto it = bytes_to_rank_.find(piece); it != bytes_to_rank_.end()) {
    out.push_back(it->second + num_special_tokens_);
    return;
  }
  if (n == 1) {
    out.push_back(static_cast<unsigned char>(piece[0]) + num_special_tokens_);
    return;
  }

  // Tiktoken exact lowest-rank merge on byte spans
  constexpr int32_t kInf = std::numeric_limits<int32_t>::max();
  auto lookup_rank = [&](uint32_t s, uint32_t e) -> int32_t {
    auto it = bytes_to_rank_.find(piece.substr(s, e - s));
    return (it != bytes_to_rank_.end()) ? it->second : kInf;
  };

  // Stack fast path for normal pieces (<= 128 bytes): zero heap allocation
  if (n <= 128) {
    struct Part {
      uint32_t start;
      int32_t rank;
    };
    Part parts[130];
    size_t len = n;  // number of active segments; parts[len].start == n (sentinel)
    for (size_t i = 0; i < n; ++i) {
      parts[i].start = static_cast<uint32_t>(i);
      parts[i].rank = (i + 1 < n) ? lookup_rank(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 2)) : kInf;
    }
    parts[n].start = static_cast<uint32_t>(n);
    parts[n].rank = kInf;

    while (len > 1) {
      int32_t min_rank = kInf;
      size_t min_idx = 0;
      for (size_t i = 0; i + 1 < len; ++i) {
        if (parts[i].rank < min_rank) {
          min_rank = parts[i].rank;
          min_idx = i;
        }
      }
      if (min_rank == kInf) break;

      for (size_t i = min_idx + 1; i < len; ++i) {
        parts[i] = parts[i + 1];
      }
      --len;

      parts[min_idx].rank = (min_idx + 1 < len)
          ? lookup_rank(parts[min_idx].start, parts[min_idx + 2].start)
          : kInf;
      if (min_idx > 0) {
        parts[min_idx - 1].rank = lookup_rank(parts[min_idx - 1].start, parts[min_idx + 1].start);
      }
    }

    for (size_t i = 0; i < len; ++i) {
      uint32_t s = parts[i].start;
      uint32_t e = parts[i + 1].start;
      auto it = bytes_to_rank_.find(piece.substr(s, e - s));
      if (it != bytes_to_rank_.end()) {
        out.push_back(it->second + num_special_tokens_);
      } else {
        for (uint32_t b = s; b < e; ++b) {
          out.push_back(static_cast<unsigned char>(piece[b]) + num_special_tokens_);
        }
      }
    }
    return;
  }

  // Exact O(N log N) doubly-linked-list + min-heap BPE for large pieces (129..65536 bytes).
  // Bit-identical to Tiktoken leftmost-lowest-rank merge, eliminating O(N^2) CPU DoS!
  struct Node {
    int32_t prev;
    int32_t next;
    int32_t rank;
    uint8_t alive;
  };
  struct HeapItem {
    int32_t rank;
    int32_t idx;
    bool operator>(const HeapItem& o) const {
      return (rank != o.rank) ? (rank > o.rank) : (idx > o.idx);
    }
  };

  std::vector<Node> nodes(n + 1);
  std::vector<HeapItem> heap_buf;
  heap_buf.reserve(n * 2);
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq(
      std::greater<HeapItem>{}, std::move(heap_buf));

  const int32_t ni = static_cast<int32_t>(n);
  for (int32_t i = 0; i < ni; ++i) {
    const int32_t r = (i + 1 < ni) ? lookup_rank(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 2)) : kInf;
    nodes[i] = {i - 1, i + 1, r, 1};
    if (r != kInf) pq.push({r, i});
  }
  nodes[n] = {ni - 1, -1, kInf, 1};

  while (!pq.empty()) {
    const HeapItem top = pq.top();
    pq.pop();
    const int32_t idx = top.idx;
    if (!nodes[idx].alive || nodes[idx].rank != top.rank) continue;
    const int32_t nxt = nodes[idx].next;
    if (nxt < 0 || nxt >= ni || !nodes[nxt].alive) continue;
    const int32_t nn = nodes[nxt].next;

    nodes[nxt].alive = 0;
    nodes[idx].next = nn;
    nodes[nn].prev = idx;

    if (nn < ni) {
      const int32_t nnn = nodes[nn].next;
      const int32_t nr = lookup_rank(static_cast<uint32_t>(idx), static_cast<uint32_t>(nnn));
      nodes[idx].rank = nr;
      if (nr != kInf) pq.push({nr, idx});
    } else {
      nodes[idx].rank = kInf;
    }

    const int32_t prv = nodes[idx].prev;
    if (prv >= 0) {
      const int32_t pr = lookup_rank(static_cast<uint32_t>(prv), static_cast<uint32_t>(nn));
      nodes[prv].rank = pr;
      if (pr != kInf) pq.push({pr, prv});
    }
  }

  for (int32_t cur = 0; cur < ni; cur = nodes[cur].next) {
    const uint32_t s = static_cast<uint32_t>(cur);
    const uint32_t e = static_cast<uint32_t>(nodes[cur].next);
    auto it = bytes_to_rank_.find(piece.substr(s, e - s));
    if (it != bytes_to_rank_.end()) {
      out.push_back(it->second + num_special_tokens_);
    } else {
      for (uint32_t b = s; b < e; ++b) {
        out.push_back(static_cast<unsigned char>(piece[b]) + num_special_tokens_);
      }
    }
  }
}

std::vector<int32_t> TekkenTokenizer::encode(std::string_view text, bool /*allow_special*/) const {
  std::vector<int32_t> out;
  if (text.empty()) return out;
  out.reserve(std::min<size_t>(text.size() / 3 + 16, 2000000));

  void* md = pcre2_md_create_(pcre2_code_, nullptr);
  const auto* subject = reinterpret_cast<const uint8_t*>(text.data());
  const size_t slen = text.size();

  // Bounded sliding-window PCRE2 pre-tokenization (16 KiB window, exact multiple of max token 1024).
  // - 100% bit-exact for all normal pieces (including lookaheads via 256B lookahead margin).
  // - Eliminates PCRE2_ERROR_MATCHLIMIT ReDoS on pathological multi-MB unbroken runs (e.g. 'X' * 36M)!
  constexpr size_t kPcreWindow = 16384;
  constexpr size_t kLookaheadMargin = 256;
  size_t win_start = 0;
  size_t win_end = 0;
  size_t offset = 0;
  uint32_t flags = 0;
  auto set_window = [&](size_t start) {
    win_start = start;
    win_end = std::min(win_start + kPcreWindow, slen);
    if (win_end < slen) {
      size_t back = 0;
      while (back < 3 && win_end > win_start && (subject[win_end] & 0xC0u) == 0x80u) {
        --win_end;
        ++back;
      }
      if (win_end == win_start) win_end = std::min(win_start + kPcreWindow, slen);
    }
    flags = 0;  // Validate UTF-8 once per window, then use PCRE2_NO_UTF_CHECK inside window
  };
  set_window(0);

  while (offset < slen) {
    if (offset >= win_end) set_window(offset);
    const size_t wlen = win_end - win_start;
    int rc = pcre2_match_(pcre2_code_, subject + win_start, wlen, offset - win_start, flags, md, nullptr);
    flags = kPcre2NoUtfCheck;
    if (rc < 0) {
      encode_piece_bpe(text.substr(offset, 1), out);
      ++offset;
      continue;
    }
    const size_t* ov = pcre2_get_ovector_(md);
    const size_t s = win_start + ov[0];
    const size_t e = win_start + ov[1];
    // Slide window cleanly before match or lookahead approaches win_end (strict progress since s > win_start!)
    if (win_end < slen && e + kLookaheadMargin >= win_end && s > win_start) {
      if (s > offset) {
        encode_piece_bpe(text.substr(offset, s - offset), out);
      }
      offset = s;
      set_window(s);
      continue;
    }
    if (s > offset) {
      encode_piece_bpe(text.substr(offset, s - offset), out);
    }
    if (e > s) {
      encode_piece_bpe(text.substr(s, e - s), out);
      offset = e;
      if (win_end < slen && offset >= win_end) set_window(offset);
    } else {
      ++offset;
    }
  }
  pcre2_md_free_(md);
  return out;
}

std::string TekkenTokenizer::decode_token(int32_t id, bool include_special) const {
  if (id < 0 || id >= num_vocab_tokens_) return "";
  if (id < num_special_tokens_) {
    if (!include_special && special_is_control_[id]) return "";
    return special_strs_[id];
  }
  return id_to_bytes_[id - num_special_tokens_];
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids, bool include_special) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (int32_t id : ids) {
    out += decode_token(id, include_special);
  }
  return out;
}

std::vector<int32_t> TekkenTokenizer::encode_chat(
    const std::vector<ChatMessage>& messages,
    const Json* tools_json,
    const std::string& reasoning_effort,
    std::vector<EncodedChatImage>* out_images) const {
  std::vector<int32_t> ids;
  ids.reserve(512);
  auto append_enc = [&](std::string_view sv) {
    auto v = encode(sv);
    ids.insert(ids.end(), v.begin(), v.end());
  };

  ids.push_back(ModelConfig::kTokBos);

  // Leading system prompt(s)
  size_t idx = 0;
  std::string sys_text;
  while (idx < messages.size() && messages[idx].role == "system") {
    if (!sys_text.empty()) sys_text += "\n\n";
    sys_text += messages[idx].content;
    ++idx;
  }
  if (!sys_text.empty()) {
    ids.push_back(ModelConfig::kTokSys);
    append_enc(sys_text);
    ids.push_back(ModelConfig::kTokSysEnd);
  }

  // Optional tools ([AVAILABLE_TOOLS] JSON [/AVAILABLE_TOOLS])
  if (tools_json && tools_json->is_array() && !tools_json->aval.empty()) {
    ids.push_back(ModelConfig::kTokAvailTools);
    append_enc(tools_json->dump(/*space_sep=*/true));
    ids.push_back(ModelConfig::kTokAvailToolsEnd);
  }

  // Model settings block (matches mistral_common Tekken v15 default!)
  if (!reasoning_effort.empty() && reasoning_effort != "none") {
    ids.push_back(ModelConfig::kTokModelSettings);
    Json ms = Json::make_object();
    ms.set("reasoning_effort", Json::make_string(reasoning_effort));
    append_enc(ms.dump(/*space_sep=*/true));
    ids.push_back(ModelConfig::kTokModelSettingsEnd);
  }

  // Conversation turns
  for (; idx < messages.size(); ++idx) {
    const auto& m = messages[idx];
    if (m.role == "user") {
      ids.push_back(ModelConfig::kTokInst);
      if (m.parts.empty()) {
        append_enc(m.content);
      } else {
        for (const auto& p : m.parts) {
          if (p.is_image) {
            const int w = p.grid_w, h = p.grid_h;
            std::vector<int32_t> span;
            span.reserve(static_cast<size_t>(h) * (w + 1));
            for (int r = 0; r < h; ++r) {
              for (int c = 0; c < w; ++c) span.push_back(ModelConfig::kTokImg);
              span.push_back(ModelConfig::kTokImgBreak);
            }
            span.back() = ModelConfig::kTokImgEnd;
            if (out_images) {
              EncodedChatImage ei;
              ei.at = static_cast<int32_t>(ids.size());
              ei.n = static_cast<int32_t>(span.size());
              ei.grid_h = p.grid_h;
              ei.grid_w = p.grid_w;
              ei.rgb_chw_f16 = p.rgb_chw_f16;
              out_images->push_back(std::move(ei));
            }
            ids.insert(ids.end(), span.begin(), span.end());
          } else {
            append_enc(p.text);
          }
        }
      }
      ids.push_back(ModelConfig::kTokInstEnd);
    } else if (m.role == "assistant") {
      if (!m.reasoning.empty()) {
        ids.push_back(ModelConfig::kTokThink);
        append_enc(m.reasoning);
        ids.push_back(ModelConfig::kTokThinkEnd);
      }
      if (!m.content.empty()) {
        append_enc(m.content);
      }
      for (const auto& tc : m.tool_calls) {
        ids.push_back(ModelConfig::kTokToolCalls);
        append_enc(tc.name);
        ids.push_back(ModelConfig::kTokArgs);
        append_enc(tc.arguments);
      }
      ids.push_back(ModelConfig::kTokEos);
    } else if (m.role == "tool") {
      ids.push_back(ModelConfig::kTokToolResults);
      append_enc(m.content);
      ids.push_back(ModelConfig::kTokToolResultsEnd);
    }
  }
  // Native non-thinking prefill: append [THINK][/THINK] after trailing [/INST]
  if (reasoning_effort == "none" && !ids.empty() && ids.back() == ModelConfig::kTokInstEnd) {
    ids.push_back(ModelConfig::kTokThink);
    ids.push_back(ModelConfig::kTokThinkEnd);
  }
  return ids;
}

}  // namespace nc
