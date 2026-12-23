#include "tekken.hpp"
#include "parser.hpp"
#include "json.hpp"
#include "common.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace nc;

int main(int argc, char** argv) {
  std::string tekken_path = argv[1];
  std::string golden_path = argv[2];

  double t0 = now_ms();
  TekkenTokenizer tok;
  tok.load(tekken_path);
  double t1 = now_ms();
  std::printf("Loaded tekken.json (%d vocab) in %.1f ms\n", tok.vocab_size(), t1 - t0);

  std::ifstream ifs(golden_path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  Json g = Json::parse(raw);

  // 1. Raw BPE parity tests
  const Json* ttests = g.find("tok_tests");
  int passed = 0;
  for (const auto& tc : ttests->aval) {
    std::string text = tc.find("text")->as_string();
    std::vector<int32_t> expected;
    for (const auto& x : tc.find("ids")->aval) expected.push_back((int32_t)x.as_int());
    auto got = tok.encode(text);
    if (got != expected) {
      std::fprintf(stderr, "FAIL tok_test: %s\n  got(%zu) vs exp(%zu)\n", text.c_str(), got.size(), expected.size());
      for (size_t i = 0; i < std::min(got.size(), expected.size()); ++i) {
        if (got[i] != expected[i]) {
          std::fprintf(stderr, "  first diff @%zu: got=%d (%s) exp=%d (%s)\n",
                       i, got[i], tok.decode_token(got[i], true).c_str(),
                       expected[i], tok.decode_token(expected[i], true).c_str());
          break;
        }
      }
      return 1;
    }
    std::string dec = tok.decode(got);
    if (dec != text) {
      std::fprintf(stderr, "FAIL decode roundtrip: got='%s' exp='%s'\n", dec.c_str(), text.c_str());
      return 1;
    }
    ++passed;
  }
  std::printf("PASS all %d/%zu raw BPE + UTF-8 roundtrip tests (100%% bit-exact!)\n", passed, ttests->aval.size());

  // 2. Chat template parity tests
  const Json* ctests = g.find("chat_tests");
  auto check_chat = [&](const char* name, const std::vector<ChatMessage>& msgs, const Json* tools) {
    std::vector<int32_t> expected;
    for (const auto& tc : ctests->aval) {
      if (tc.find("name")->as_string() == name) {
        for (const auto& x : tc.find("ids")->aval) expected.push_back((int32_t)x.as_int());
      }
    }
    auto got = tok.encode_chat(msgs, tools, "high");
    if (got != expected) {
      std::fprintf(stderr, "FAIL chat_test '%s': got(%zu) vs exp(%zu)\n", name, got.size(), expected.size());
      for (size_t i = 0; i < std::min(got.size(), expected.size()); ++i) {
        if (got[i] != expected[i]) {
          std::fprintf(stderr, "  first diff @%zu: got=%d (%s) exp=%d (%s)\n",
                       i, got[i], tok.decode_token(got[i], true).c_str(),
                       expected[i], tok.decode_token(expected[i], true).c_str());
          break;
        }
      }
      return false;
    }
    std::printf("PASS chat_test '%s' (%zu tokens, 100%% exact!)\n", name, got.size());
    return true;
  };

  if (!check_chat("simple", {{"user", "What is 17 * 23? Answer briefly."}}, nullptr)) return 1;
  if (!check_chat("sys+user", {{"system", "Be concise."}, {"user", "Capital of France?"}}, nullptr)) return 1;
  if (!check_chat("multi", {{"user", "Hi"}, {"assistant", "Hello!"}, {"user", "Name 3 primes."}}, nullptr)) return 1;
  Json tools = Json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
  if (!check_chat("tool", {{"user", "Call get_weather for Tokyo."}}, &tools)) return 1;

  // 3. Streaming parser test ([THINK]...[/THINK] + [TOOL_CALLS]...[ARGS]...)
  {
    std::vector<int32_t> seq = {ModelConfig::kTokThink};
    auto r = tok.encode("Need weather.");
    seq.insert(seq.end(), r.begin(), r.end());
    seq.push_back(ModelConfig::kTokThinkEnd);
    seq.push_back(ModelConfig::kTokToolCalls);
    auto fn = tok.encode("get_weather");
    seq.insert(seq.end(), fn.begin(), fn.end());
    seq.push_back(ModelConfig::kTokArgs);
    auto ar = tok.encode("{\"city\": \"Tokyo\"}");
    seq.insert(seq.end(), ar.begin(), ar.end());
    seq.push_back(ModelConfig::kTokEos);

    MistralStreamParser sp(tok);
    std::string r_all, fn_all, ar_all;
    for (int32_t id : seq) {
      auto d = sp.feed(id);
      r_all += d.reasoning;
      for (const auto& tc : d.tool_calls) {
        if (!tc.name.empty()) fn_all += tc.name;
        ar_all += tc.arguments;
      }
    }
    assert(r_all == "Need weather." && fn_all == "get_weather" && ar_all == "{\"city\": \"Tokyo\"}");
    std::printf("PASS streaming reasoning + tool-call parser!\n");
  }

  // 4. Speed benchmark: 131K tokens!
  std::string big;
  std::string para = "In distributed tensor-parallel inference across NVLink-connected Volta GPUs, memory bandwidth saturation matters deeply. ";
  while (big.size() < 600000) big += para;
  double bs = now_ms();
  auto big_ids = tok.encode(big);
  double be = now_ms();
  std::printf("SPEED: tokenized %zu tokens (%zu bytes) in %.2f ms (%.1f M tok/s!)\n",
              big_ids.size(), big.size(), be - bs, (big_ids.size() / 1e6) / ((be - bs) / 1000.0));
  return 0;
}
