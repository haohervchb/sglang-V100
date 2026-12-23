#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"
#include "tekken.hpp"

namespace nc {

struct ParsedDelta {
  std::string content;
  std::string reasoning;
  struct ToolCallDelta {
    int index = 0;
    std::string id;         // non-empty on initial header emission
    std::string name;       // non-empty on initial header emission
    std::string arguments;  // streamed JSON arguments delta
  };
  std::vector<ToolCallDelta> tool_calls;
};

// Streaming Mistral v15 parser: handles UTF-8 multi-byte buffering, [THINK]/[/THINK],
// and [TOOL_CALLS] name [ARGS] {...} cleanly token-by-token!
class MistralStreamParser {
 public:
  explicit MistralStreamParser(const TekkenTokenizer& tok) : tok_(tok) {}

  ParsedDelta feed(int32_t token_id);
  ParsedDelta finish();

  bool has_tool_calls() const { return tc_count_ > 0; }

 private:
  void flush_utf8(std::string& dst, bool force_all);
  std::string make_call_id(int idx) const;

  const TekkenTokenizer& tok_;
  enum State { NORMAL, IN_THINK, IN_TC_NAME, IN_TC_ARGS } state_ = NORMAL;
  std::string utf8_buf_;
  std::string tc_name_buf_;
  int tc_count_ = 0;
  bool tc_header_sent_ = false;
};

}  // namespace nc
