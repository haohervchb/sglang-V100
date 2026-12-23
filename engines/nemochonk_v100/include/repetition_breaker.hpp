#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "config.hpp"

namespace nc {

// ============================================================================
// O(1) Steady-State [THINK]-Aware Repetition Circuit Breaker
// Ported from nano-gpt-node's production RepetitionCircuitBreaker:
//   1. Exact-period verbatim loop: 8-gram repeating at period p <= 256 for >= 128 consecutive tokens.
//   2. Jittered [THINK] spiral: 10-gram repeating >= 12x inside a 2048-token sliding window while in [THINK].
//   3. Runaway non-thinking loop: 24-gram repeating >= 16x OR 12-gram repeating >= 45x (safe for 40-row
//      Markdown tables, 35-item JSON arrays, and 35-variant Rust enums - Torture P10 & P15!).
// ============================================================================
class RepetitionCircuitBreaker {
 public:
  explicit RepetitionCircuitBreaker(bool starts_in_think = false)
      : in_think_(starts_in_think) {
    history_.reserve(2048);
  }

  void reset(bool starts_in_think = false) {
    in_think_ = starts_in_think;
    history_.clear();
    exact_match_run_ = 0;
    exact_period_ = 0;
    last_8gram_pos_.clear();
    think_10gram_counts_.clear();
    norm_12gram_counts_.clear();
    norm_24gram_counts_.clear();
    think_window_.clear();
    tripped_ = false;
  }

  bool tripped() const noexcept { return tripped_; }

  // Feed one emitted token ID. Returns true iff the repetition circuit breaker trips!
  bool feed(int32_t tok) {
    if (tripped_) return true;
    if (tok == ModelConfig::kTokThink) {
      in_think_ = true;
      think_10gram_counts_.clear();
      think_window_.clear();
      exact_match_run_ = 0;
      exact_period_ = 0;
      return false;
    }
    if (tok == ModelConfig::kTokThinkEnd) {
      in_think_ = false;
      think_10gram_counts_.clear();
      think_window_.clear();
      exact_match_run_ = 0;
      exact_period_ = 0;
      return false;
    }

    const int pos = static_cast<int>(history_.size());
    history_.push_back(tok);

    // 1. Exact-period verbatim loop detector (period <= 256, >= 128 consecutive matching tokens)
    if (exact_period_ > 0 && pos >= exact_period_ && history_[pos - exact_period_] == tok) {
      ++exact_match_run_;
      if (exact_match_run_ >= 128) {
        tripped_ = true;
        return true;
      }
    } else {
      exact_match_run_ = 0;
      exact_period_ = 0;
    }

    if (pos >= 7) {
      const uint64_t h8 = hash_ngram(pos - 7, 8);
      auto it = last_8gram_pos_.find(h8);
      if (it != last_8gram_pos_.end()) {
        const int period = pos - it->second;
        if (period >= 1 && period <= 256 && exact_period_ == 0) {
          exact_period_ = period;
          exact_match_run_ = 8;
        }
      }
      if (last_8gram_pos_.size() > 8192) last_8gram_pos_.clear();
      last_8gram_pos_[h8] = pos;
    }

    // 2. [THINK] jittered spiral detector: 10-gram >= 12x within 2048-token sliding window
    if (in_think_) {
      if (pos >= 9) {
        const uint64_t h10 = hash_ngram(pos - 9, 10);
        think_window_.push_back(h10);
        const int cnt = ++think_10gram_counts_[h10];
        if (think_window_.size() > 2048) {
          const uint64_t old_h = think_window_[think_window_.size() - 2049];
          auto oit = think_10gram_counts_.find(old_h);
          if (oit != think_10gram_counts_.end() && --(oit->second) <= 0) {
            think_10gram_counts_.erase(oit);
          }
          if (think_window_.size() > 4096) {
            think_window_.erase(think_window_.begin(), think_window_.begin() + 2048);
          }
        }
        if (cnt >= 12) {
          tripped_ = true;
          return true;
        }
      }
      return false;
    }

    // 3. Non-thinking runaway loop detector (lenient enough for 40-row tables / 35-item JSON / Rust enums!)
    if (pos >= 11) {
      const uint64_t h12 = hash_ngram(pos - 11, 12);
      if (norm_12gram_counts_.size() > 16384) norm_12gram_counts_.clear();
      if (++norm_12gram_counts_[h12] >= 45) {
        tripped_ = true;
        return true;
      }
    }
    if (pos >= 23) {
      const uint64_t h24 = hash_ngram(pos - 23, 24);
      if (norm_24gram_counts_.size() > 16384) norm_24gram_counts_.clear();
      if (++norm_24gram_counts_[h24] >= 16) {
        tripped_ = true;
        return true;
      }
    }
    return false;
  }

 private:
  uint64_t hash_ngram(int start, int n) const noexcept {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < n; ++i) {
      uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(history_[start + i]));
      h ^= x;
      h *= 1099511628211ull;
    }
    return h;
  }

  bool in_think_ = false;
  bool tripped_ = false;
  int exact_match_run_ = 0;
  int exact_period_ = 0;
  std::vector<int32_t> history_;
  std::unordered_map<uint64_t, int> last_8gram_pos_;
  std::unordered_map<uint64_t, int> think_10gram_counts_;
  std::vector<uint64_t> think_window_;
  std::unordered_map<uint64_t, int> norm_12gram_counts_;
  std::unordered_map<uint64_t, int> norm_24gram_counts_;
};

}  // namespace nc
