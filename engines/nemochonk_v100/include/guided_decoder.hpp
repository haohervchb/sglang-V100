// SPDX-License-Identifier: Apache-2.0
// Adapted from Radohead/GaudiRun (https://github.com/Radohead/GaudiRun, Apache-2.0).
// See NOTICE in the repository root for attribution details.
// Post-9 L3-B: Zero/Ultra-Low Slowdown Guided JSON / JSON Schema / DSML Tool-Call FSM Engine.
// Clean-room C++20 byte-level NFA-over-PDA + precompiled 16 KiB L1-cached vocab bitset engine:
//   - VocabIndex built ONCE in main() before fork() (~15 MiB CoW-shared across all workers, +0 B HBM).
//   - Greedy fast-path verifies HPU argmax in < 1 us with ZERO logit D2H / ZERO TP4 AllGather on valid steps.
//   - On grammar violation, computes/fetches a 16 KiB bitset mask via first_byte_buckets[256] + LRU cache.
//   - Unconstrained requests pay 0.00% overhead.
//   - Supports response_format (json_object, json_schema with nested object/array/string/number/integer/
//     boolean/null/enum/const/anyOf/oneOf/$defs/$ref/required/additionalProperties/minItems/maxItems/
//     minLength/maxLength + RFC 3629 multi-token UTF-8 + RFC 8259 escapes) and DeepSeek-V4.1-Flash DSML
//     tools / tool_choice (auto/required/function/none, parallel_tool_calls, enable_thinking).
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nc {

class TekkenTokenizer;

struct GuidedMaskStats {
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t total_mask_ns = 0;
};

// Immutable vocabulary index built ONCE before fork() and CoW-shared read-only across all worker ranks.
class GuidedVocabIndex {
public:
    GuidedVocabIndex() = default;
    // Build directly from a HuggingFace ByteLevel BPE tokenizer.json file.
    void build_from_tokenizer_json(const std::string& tokenizer_json_path, size_t min_vocab_size = 0);
    // Build directly from loaded TekkenTokenizer (Tekken v15, 262,144 vocab)
    void build_from_tekken(const TekkenTokenizer& tok);
    // Test helper: construct directly from explicit token byte strings & special IDs.
    void build_from_vocab(const std::vector<std::string>& token_bytes,
                          const std::vector<uint8_t>& is_special,
                          int32_t eos_id, int32_t eot_id, int32_t think_end_id,
                          int32_t think_start_id = -1,
                          int32_t tool_calls_id = -1,
                          int32_t args_id = -1);

    bool ready() const noexcept { return vocab_size_ > 0; }
    size_t vocab_size() const noexcept { return vocab_size_; }
    size_t bitset_words() const noexcept { return bitset_words_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t eot_id() const noexcept { return eot_id_; }
    int32_t think_start_id() const noexcept { return think_start_id_; }
    int32_t think_end_id() const noexcept { return think_end_id_; }
    int32_t tool_calls_id() const noexcept { return tool_calls_id_; }
    int32_t args_id() const noexcept { return args_id_; }

    const std::string& token_bytes(int32_t id) const noexcept { return token_bytes_[size_t(id)]; }
    bool is_special(int32_t id) const noexcept {
        return id >= 0 && size_t(id) < is_special_.size() && is_special_[size_t(id)] != 0;
    }
    bool is_stop_token(int32_t id) const noexcept {
        return (eos_id_ >= 0 && id == eos_id_) || (eot_id_ >= 0 && id == eot_id_);
    }

    const std::vector<int32_t>& bucket_for_first_byte(uint8_t b) const noexcept {
        return first_byte_buckets_[b];
    }
    const std::vector<uint64_t>& eos_mask() const noexcept { return eos_mask_; }
    const std::vector<uint64_t>& pure_ascii_str_mask() const noexcept { return pure_ascii_str_mask_; }
    uint16_t clean_str_cp_len(int32_t id) const noexcept { return clean_str_cp_len_[size_t(id)]; }
    const std::vector<int32_t>& str_complex_tokens() const noexcept { return str_complex_tokens_; }
    const std::vector<uint64_t>& dsml_raw_str_safe_mask() const noexcept { return dsml_raw_str_safe_mask_; }
    const std::vector<int32_t>& dsml_raw_str_complex_tokens() const noexcept { return dsml_raw_str_complex_tokens_; }
    size_t memory_bytes() const noexcept;

private:
    size_t vocab_size_ = 0;
    size_t bitset_words_ = 0;
    int32_t eos_id_ = -1;
    int32_t eot_id_ = -1;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    int32_t tool_calls_id_ = -1;
    int32_t args_id_ = -1;

    std::vector<std::string> token_bytes_;
    std::vector<uint8_t> is_special_;
    std::array<std::vector<int32_t>, 256> first_byte_buckets_{};
    std::vector<uint64_t> eos_mask_;
    // Non-empty non-special tokens that are valid standalone UTF-8 with no '"', '\\', or byte < 0x20
    std::vector<uint64_t> pure_ascii_str_mask_;
    // Unicode code-point length for each token (exact for all tokens in pure_ascii_str_mask_)
    std::vector<uint16_t> clean_str_cp_len_;
    // Non-empty non-special tokens NOT in pure_ascii_str_mask_ (contain '"', '\\', control, or split/invalid UTF-8)
    std::vector<int32_t> str_complex_tokens_;
    // Non-empty non-special tokens containing no '<' and valid standalone UTF-8 (fast path for DSML string="true")
    std::vector<uint64_t> dsml_raw_str_safe_mask_;
    std::vector<int32_t> dsml_raw_str_complex_tokens_;
};

// Canonical wire-serializable request specification for guided decoding.
struct GuidedRequestSpec {
    enum class Mode : uint8_t {
        None = 0,
        JsonObject = 1,
        JsonSchema = 2,
        DsmlTools = 3,
        SingleToolOnly = 4,                 // Lightweight parallel_tool_calls=false guard (at most 1 DSML invoke)
    };

    Mode mode = Mode::None;
    bool enable_thinking = false;
    bool allow_tool_call = false;           // JsonObject/JsonSchema beside active tools: allow [TOOL_CALLS] branch
    bool require_tool_call = false;         // SingleToolOnly with tool_choice=required/named after [/THINK]
    bool forbid_tool_call = false;          // SingleToolOnly with tool_choice=none (nt=1): forbid [TOOL_CALLS]
    bool starts_in_tool_calls = false;      // True when prompt already ends with [TOOL_CALLS]
    bool parallel_tool_calls = true;
    std::string tool_choice_mode = "auto";  // "auto", "required", "function", "none"
    std::string forced_tool_name;
    nlohmann::ordered_json schema_json;     // for JsonSchema
    nlohmann::ordered_json tools_json;      // normalized OpenAI functions array for DsmlTools

    bool active() const noexcept { return mode != Mode::None; }

    // Parse OpenAI chat/completions request fields into a validated GuidedRequestSpec.
    // Returns false and populates `err_msg` (for HTTP 400) if response_format/schema is invalid.
    static bool from_openai_request(const nlohmann::ordered_json* response_format,
                                    const nlohmann::ordered_json* tools,
                                    const std::string& tool_choice_mode,
                                    const std::string& forced_tool_name,
                                    bool parallel_tool_calls,
                                    bool enable_thinking,
                                    GuidedRequestSpec& out,
                                    std::string& err_msg);

    // Compact JSON serialization for cross-process ServerRpcBoard transport.
    std::string serialize() const;
    static bool deserialize(std::string_view wire, GuidedRequestSpec& out, std::string& err_msg);
};

// Thread-safe per-grammar LRU cache of 16 KiB vocab bitmasks keyed by 128-bit canonical PDA state hash.
class GuidedMaskCache {
public:
    explicit GuidedMaskCache(size_t max_entries = 512) : max_entries_(max_entries) {}

    struct Key {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        bool operator==(const Key& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t x = k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull);
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            return size_t(x);
        }
    };

    using MaskPtr = std::shared_ptr<const std::vector<uint64_t>>;

    MaskPtr find(Key k) const;
    void insert(Key k, MaskPtr mask);
    void clear();
    size_t size() const;

private:
    size_t max_entries_ = 512;
    mutable std::mutex mu_;
    mutable std::list<std::pair<Key, MaskPtr>> lru_;
    mutable std::unordered_map<Key, std::list<std::pair<Key, MaskPtr>>::iterator, KeyHash> map_;
};

// Compiled immutable schema + DSML grammar (cached across requests with identical canonical spec).
struct CompiledGuidedGrammar {
    struct Impl;
    std::shared_ptr<const Impl> impl;
    std::shared_ptr<GuidedMaskCache> mask_cache;
    uint64_t grammar_hash = 0;

    bool valid() const noexcept { return impl != nullptr; }

    static bool compile(const GuidedRequestSpec& spec,
                        const GuidedVocabIndex& vocab,
                        CompiledGuidedGrammar& out,
                        std::string& err_msg);
};

// Per-DP-leader LRU cache of compiled grammars (eliminates repeated JSON schema compilation).
class GuidedGrammarCache {
public:
    explicit GuidedGrammarCache(size_t max_entries = 64) : max_entries_(max_entries) {}

    bool get_or_compile(std::string_view wire_spec,
                        const GuidedVocabIndex& vocab,
                        CompiledGuidedGrammar& out,
                        std::string& err_msg);
    void clear();

private:
    size_t max_entries_ = 64;
    std::mutex mu_;
    std::list<std::pair<std::string, CompiledGuidedGrammar>> lru_;
    std::unordered_map<std::string, std::list<std::pair<std::string, CompiledGuidedGrammar>>::iterator> map_;
};

// Per-request lightweight stateful Guided Decoder cursor (copyable in ~200 ns for speculative tree lookahead!).
class GuidedDecoder {
public:
    GuidedDecoder();
    GuidedDecoder(const GuidedVocabIndex* vocab, CompiledGuidedGrammar grammar);
    GuidedDecoder(const GuidedDecoder& o);
    GuidedDecoder& operator=(const GuidedDecoder& o);
    GuidedDecoder(GuidedDecoder&& o) noexcept;
    GuidedDecoder& operator=(GuidedDecoder&& o) noexcept;
    ~GuidedDecoder();

    bool active() const noexcept { return vocab_ != nullptr && grammar_.valid(); }

    // True when currently in free-text mode (e.g. tool_choice="auto" before `<｜DSML｜ calls>`
    // or `<think>` when EOS isn't blocked) -> 0% logit overhead!
    bool is_unconstrained() const noexcept;

    // True when EOS / EOT is currently permitted by the grammar.
    bool can_accept_eos() const noexcept;

    // Fast O(|token_bytes|) legality check for a single candidate token (~0.1-0.5 us, no bitmask build!).
    bool is_token_allowed(int32_t tok) const;

    // Advance PDA state by one emitted token. Returns false if token was illegal (state unchanged).
    bool advance(int32_t tok);

    // Fetch (or compute and LRU-cache) the exact 16 KiB allowed-token bitset for the current PDA state.
    GuidedMaskCache::MaskPtr get_allowed_mask(GuidedMaskStats* stats = nullptr) const;

    // Warm the mask cache for the current state (safe to run in HPU execution shadow).
    void prefetch_mask(GuidedMaskStats* stats = nullptr) const;

    // Apply current allowed-token mask to dense logits[0..V-1] (sets disallowed logits to -inf).
    // Returns number of allowed tokens; guarantees >= 1 allowed token (EOS fail-safe if ever empty).
    size_t apply_mask_to_logits(float* logits, size_t vocab_size, GuidedMaskStats* stats = nullptr) const;

    // Pick argmax token strictly among allowed tokens in dense logits[0..V-1] (without mutating logits).
    int32_t argmax_allowed_logits(const float* logits, size_t vocab_size, GuidedMaskStats* stats = nullptr) const;

    // Optional deterministic forced literal prefix (non-empty when next >= 2 bytes are uniquely forced,
    // e.g. `{"name": "` or `<｜DSML｜ calls>\n<｜DSML｜ invoke name="foo">\n`).
    std::string forced_literal_prefix(size_t max_bytes = 64) const;

    // 128-bit canonical state hash for debugging & cache telemetry.
    GuidedMaskCache::Key state_hash() const;

private:
    struct StateSet;
    const GuidedVocabIndex* vocab_ = nullptr;
    CompiledGuidedGrammar grammar_{};
    std::unique_ptr<StateSet> state_;
};

}  // namespace nc
