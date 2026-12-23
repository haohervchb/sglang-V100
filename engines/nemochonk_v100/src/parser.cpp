#include "parser.hpp"

#include <cstdio>

namespace nc {

namespace {
// Returns number of complete valid UTF-8 bytes at the prefix of s
size_t complete_utf8_prefix(const std::string& s) {
  size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t need = 1;
    if ((c & 0x80) == 0) need = 1;
    else if ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    else { ++i; continue; }  // invalid lead byte: advance 1
    if (i + need > n) break; // incomplete tail: wait for next token
    i += need;
  }
  return i;
}
}  // namespace

std::string MistralStreamParser::make_call_id(int idx) const {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "call_nc%06d", idx);
  return std::string(buf);
}

void MistralStreamParser::flush_utf8(std::string& dst, bool force_all) {
  if (utf8_buf_.empty()) return;
  size_t take = force_all ? utf8_buf_.size() : complete_utf8_prefix(utf8_buf_);
  if (take > 0) {
    dst.append(utf8_buf_, 0, take);
    utf8_buf_.erase(0, take);
  }
}

ParsedDelta MistralStreamParser::feed(int32_t id) {
  ParsedDelta out;
  if (id == ModelConfig::kTokEos) {
    return finish();
  }
  if (id == ModelConfig::kTokThink) {
    flush_utf8(out.content, true);
    state_ = IN_THINK;
    return out;
  }
  if (id == ModelConfig::kTokThinkEnd) {
    flush_utf8(out.reasoning, true);
    state_ = NORMAL;
    return out;
  }
  if (id == ModelConfig::kTokToolCalls) {
    if (state_ == IN_THINK) flush_utf8(out.reasoning, true);
    else if (state_ == NORMAL) flush_utf8(out.content, true);
    else if (state_ == IN_TC_ARGS && !utf8_buf_.empty()) {
      ParsedDelta::ToolCallDelta d;
      d.index = tc_count_ - 1;
      flush_utf8(d.arguments, true);
      out.tool_calls.push_back(std::move(d));
    }
    state_ = IN_TC_NAME;
    tc_name_buf_.clear();
    tc_header_sent_ = false;
    ++tc_count_;
    return out;
  }
  if (id == ModelConfig::kTokArgs) {
    if (state_ == IN_TC_NAME) {
      ParsedDelta::ToolCallDelta d;
      d.index = tc_count_ - 1;
      d.id = make_call_id(tc_count_);
      d.name = tc_name_buf_;
      out.tool_calls.push_back(std::move(d));
      tc_header_sent_ = true;
      state_ = IN_TC_ARGS;
      utf8_buf_.clear();
    }
    return out;
  }
  if (id == ModelConfig::kTokCallId) {
    return out;
  }

  std::string piece = tok_.decode_token(id, /*include_special=*/false);
  if (piece.empty()) return out;

  if (state_ == IN_TC_NAME) {
    tc_name_buf_ += piece;
    return out;
  }

  utf8_buf_ += piece;
  if (state_ == IN_THINK) {
    flush_utf8(out.reasoning, false);
  } else if (state_ == IN_TC_ARGS) {
    ParsedDelta::ToolCallDelta d;
    d.index = tc_count_ - 1;
    flush_utf8(d.arguments, false);
    if (!d.arguments.empty()) out.tool_calls.push_back(std::move(d));
  } else {
    flush_utf8(out.content, false);
  }
  return out;
}

ParsedDelta MistralStreamParser::finish() {
  ParsedDelta out;
  if (state_ == IN_THINK) {
    flush_utf8(out.reasoning, true);
  } else if (state_ == IN_TC_ARGS) {
    ParsedDelta::ToolCallDelta d;
    d.index = tc_count_ - 1;
    flush_utf8(d.arguments, true);
    if (!d.arguments.empty()) out.tool_calls.push_back(std::move(d));
  } else if (state_ == IN_TC_NAME && !tc_header_sent_ && !tc_name_buf_.empty()) {
    ParsedDelta::ToolCallDelta d;
    d.index = tc_count_ - 1;
    d.id = make_call_id(tc_count_);
    d.name = tc_name_buf_;
    out.tool_calls.push_back(std::move(d));
    tc_header_sent_ = true;
  } else {
    flush_utf8(out.content, true);
  }
  return out;
}

}  // namespace nc
