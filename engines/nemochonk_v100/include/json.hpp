#pragma once

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nc {

// Minimal, fast, zero-dependency RFC 8259 JSON DOM + serializer (UTF-8 + surrogate pairs)
struct Json {
  enum Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };
  Type type = Null;
  bool bval = false;
  int64_t ival = 0;
  double dval = 0.0;
  std::string sval;
  std::vector<Json> aval;
  // Preserve insertion order for deterministic JSON serialization (matches mistral_common tool JSON!)
  std::vector<std::pair<std::string, Json>> oval;

  Json() = default;
  static Json make_null() { return Json{}; }
  static Json make_bool(bool b) { Json j; j.type = Bool; j.bval = b; return j; }
  static Json make_int(int64_t i) { Json j; j.type = Int; j.ival = i; return j; }
  static Json make_double(double d) { Json j; j.type = Double; j.dval = d; return j; }
  static Json make_string(std::string s) { Json j; j.type = String; j.sval = std::move(s); return j; }
  static Json make_array() { Json j; j.type = Array; return j; }
  static Json make_object() { Json j; j.type = Object; return j; }

  bool is_null() const { return type == Null; }
  bool is_bool() const { return type == Bool; }
  bool is_number() const { return type == Int || type == Double; }
  bool is_string() const { return type == String; }
  bool is_array() const { return type == Array; }
  bool is_object() const { return type == Object; }

  double as_double(double def = 0.0) const {
    if (type == Double) return dval;
    if (type == Int) return static_cast<double>(ival);
    return def;
  }
  int64_t as_int(int64_t def = 0) const {
    if (type == Int) return ival;
    if (type == Double) return static_cast<int64_t>(dval);
    return def;
  }
  bool as_bool(bool def = false) const { return type == Bool ? bval : def; }
  const std::string& as_string() const { return sval; }

  const Json* find(std::string_view key) const {
    if (type != Object) return nullptr;
    for (const auto& kv : oval) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  Json* find_mut(std::string_view key) {
    if (type != Object) return nullptr;
    for (auto& kv : oval) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  void set(std::string key, Json val) {
    type = Object;
    if (auto* p = find_mut(key)) {
      *p = std::move(val);
    } else {
      oval.emplace_back(std::move(key), std::move(val));
    }
  }
  void push(Json val) {
    type = Array;
    aval.push_back(std::move(val));
  }

  static void append_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
      switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
          if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
    }
    out.push_back('"');
  }

  void dump_to(std::string& out, bool space_sep = false) const {
    switch (type) {
      case Null: out += "null"; break;
      case Bool: out += (bval ? "true" : "false"); break;
      case Int: {
        char buf[32];
        auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), ival);
        out.append(buf, p);
        break;
      }
      case Double: {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", dval);
        out += buf;
        break;
      }
      case String: append_escaped(out, sval); break;
      case Array: {
        out.push_back('[');
        for (size_t i = 0; i < aval.size(); ++i) {
          if (i) out += (space_sep ? ", " : ",");
          aval[i].dump_to(out, space_sep);
        }
        out.push_back(']');
        break;
      }
      case Object: {
        out.push_back('{');
        for (size_t i = 0; i < oval.size(); ++i) {
          if (i) out += (space_sep ? ", " : ",");
          append_escaped(out, oval[i].first);
          out += (space_sep ? ": " : ":");
          oval[i].second.dump_to(out, space_sep);
        }
        out.push_back('}');
        break;
      }
    }
  }

  std::string dump(bool space_sep = false) const {
    std::string out;
    out.reserve(128);
    dump_to(out, space_sep);
    return out;
  }

  static Json parse(std::string_view src) {
    struct Parser {
      const char* p;
      const char* end;
      void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
      }
      static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
          out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
          out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
          out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
          out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
          out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
          out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
          out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
          out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
      }
      uint32_t parse_hex4() {
        if (end - p < 4) throw std::runtime_error("JSON truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
          char c = *p++;
          v <<= 4;
          if (c >= '0' && c <= '9') v |= (c - '0');
          else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
          else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
          else throw std::runtime_error("JSON bad hex");
        }
        return v;
      }
      std::string parse_str() {
        if (p >= end || *p != '"') throw std::runtime_error("JSON expected '\"'");
        ++p;
        std::string out;
        while (p < end) {
          char c = *p++;
          if (c == '"') return out;
          if (c == '\\') {
            if (p >= end) throw std::runtime_error("JSON truncated escape");
            char e = *p++;
            switch (e) {
              case '"':  out.push_back('"'); break;
              case '\\': out.push_back('\\'); break;
              case '/':  out.push_back('/'); break;
              case 'b':  out.push_back('\b'); break;
              case 'f':  out.push_back('\f'); break;
              case 'n':  out.push_back('\n'); break;
              case 'r':  out.push_back('\r'); break;
              case 't':  out.push_back('\t'); break;
              case 'u': {
                uint32_t cp = parse_hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                  p += 2;
                  uint32_t lo = parse_hex4();
                  if (lo >= 0xDC00 && lo <= 0xDFFF) {
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                  }
                }
                append_utf8(out, cp);
                break;
              }
              default: throw std::runtime_error("JSON bad escape");
            }
          } else {
            out.push_back(c);
          }
        }
        throw std::runtime_error("JSON unterminated string");
      }
      Json parse_val() {
        skip_ws();
        if (p >= end) throw std::runtime_error("JSON unexpected EOF");
        char c = *p;
        if (c == '"') return Json::make_string(parse_str());
        if (c == '{') {
          ++p;
          Json obj = Json::make_object();
          skip_ws();
          if (p < end && *p == '}') { ++p; return obj; }
          while (true) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (p >= end || *p != ':') throw std::runtime_error("JSON expected ':'");
            ++p;
            Json v = parse_val();
            obj.oval.emplace_back(std::move(k), std::move(v));
            skip_ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; return obj; }
            throw std::runtime_error("JSON expected ',' or '}'");
          }
        }
        if (c == '[') {
          ++p;
          Json arr = Json::make_array();
          skip_ws();
          if (p < end && *p == ']') { ++p; return arr; }
          while (true) {
            arr.aval.push_back(parse_val());
            skip_ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; return arr; }
            throw std::runtime_error("JSON expected ',' or ']'");
          }
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return Json::make_bool(true); }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return Json::make_bool(false); }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return Json::make_null(); }
        // Number
        const char* s = p;
        if (*p == '-') ++p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        bool is_flt = false;
        if (p < end && *p == '.') { is_flt = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
          is_flt = true; ++p;
          if (p < end && (*p == '+' || *p == '-')) ++p;
          while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p == s) throw std::runtime_error("JSON bad token");
        if (!is_flt) {
          int64_t iv = 0;
          auto [ptr, ec] = std::from_chars(s, p, iv);
          if (ec == std::errc() && ptr == p) return Json::make_int(iv);
        }
        std::string tmp(s, p);
        return Json::make_double(std::strtod(tmp.c_str(), nullptr));
      }
    };
    Parser pr{src.data(), src.data() + src.size()};
    return pr.parse_val();
  }
};

}  // namespace nc
