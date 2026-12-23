#include "config.hpp"
#include "guided_decoder.hpp"
#include "prefix_cache.hpp"
#include "repetition_breaker.hpp"
#include "tekken.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nc;

static void check(bool cond, const char* msg) {
  if (!cond) {
    fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static bool walk_tokens(GuidedDecoder& gd, const std::vector<int32_t>& seq, bool expect_eos_at_end) {
  for (int32_t t : seq) {
    if (!gd.is_token_allowed(t)) return false;
    gd.advance(t);
  }
  bool eos_ok = gd.is_token_allowed(ModelConfig::kTokEos);
  return expect_eos_at_end ? eos_ok : !eos_ok;
}

static void test_prefix_cache_and_swap() {
  printf("[Test] VolatilePrefixCache isolation, image-binding, ZDR zeroing & KvSwapPool...\n");

  // 1. BLAKE2b-128 determinism and avalanche
  const char* msg1 = "hello world";
  const char* msg2 = "hello worle";
  Hash128 h1 = Blake2b128::hash_bytes(msg1, std::strlen(msg1));
  Hash128 h1b = Blake2b128::hash_bytes(msg1, std::strlen(msg1));
  Hash128 h2 = Blake2b128::hash_bytes(msg2, std::strlen(msg2));
  check(h1 == h1b, "BLAKE2b-128 deterministic");
  check(!(h1 == h2), "BLAKE2b-128 avalanche");

  // 2. Prefix cache tenant isolation + image binding collision resistance
  VolatilePrefixCache cache;
  cache.configure(1ull << 30);  // 1 GiB test budget

  std::vector<int32_t> prompt(256, 1001);
  for (int i = 0; i < 256; ++i) prompt[i] = 1000 + (i % 97);

  auto make_entry = [&](const std::string& scope, int plen, const std::vector<ImagePrefixBinding>& imgs) {
    auto e = std::make_shared<PrefixCacheEntry>();
    e->prefix_len = plen;
    e->has_mtp_kv = true;
    e->key = VolatilePrefixCache::compute_key(scope, prompt.data(), plen, imgs);
    for (int r = 0; r < 4; ++r) {
      e->rank_kv[r].assign(1024, static_cast<uint8_t>(0xA5));
      e->rank_gdp[r].assign(256, static_cast<uint8_t>(0x5A));
    }
    e->last_target_h.assign(ModelConfig::kHidden, 0x3C00);
    e->total_bytes = 4 * (1024 + 256) + ModelConfig::kHidden * 2;
    return e;
  };

  cache.insert(make_entry("tenant-A", 128, {}));
  cache.insert(make_entry("tenant-A", 200, {}));

  // Same tenant hits longest prefix (200)
  auto hit_a = cache.lookup_longest("tenant-A", prompt.data(), 255, {});
  check(hit_a && hit_a->prefix_len == 200, "tenant-A must hit longest prefix 200");

  // Different tenant MUST NEVER hit tenant-A's prefix!
  auto hit_b = cache.lookup_longest("tenant-B", prompt.data(), 255, {});
  check(!hit_b, "tenant-B MUST NOT hit tenant-A prefix (ZDR tenant isolation)");

  // Empty scope vs non-empty scope isolation
  auto hit_empty = cache.lookup_longest("", prompt.data(), 255, {});
  check(!hit_empty, "empty scope MUST NOT hit tenant-A prefix");

  // Multimodal image hash binding: same token IDs (including [IMG]=10), different image pixels -> MISS!
  std::vector<ImagePrefixBinding> img1 = {{20, 40, Blake2b128::hash_bytes("cat_pixels", 10)}};
  std::vector<ImagePrefixBinding> img2 = {{20, 40, Blake2b128::hash_bytes("dog_pixels", 10)}};
  cache.insert(make_entry("tenant-A", 160, img1));
  auto hit_img1 = cache.lookup_longest("tenant-A", prompt.data(), 255, img1);
  // Note: 200 without images doesn't match img1, 160 with img1 MUST match!
  check(hit_img1 && hit_img1->prefix_len == 160, "same image hash hits 160");
  auto hit_img2 = cache.lookup_longest("tenant-A", prompt.data(), 255, img2);
  check(!hit_img2, "different image hash MUST NOT collide with img1");

  // 3. KvSwapPool budget + ZDR zeroing
  KvSwapPool pool;
  pool.set_budget(100ull << 20);  // 100 MiB
  auto blob = pool.alloc_blob(1024, true);
  check(blob != nullptr, "KvSwapPool alloc 1024 tokens");
  check(pool.used_bytes() == blob->total_bytes, "KvSwapPool tracks used_bytes");
  check(pool.total_swaps_out() == 1, "KvSwapPool counts swap_out");
  pool.free_blob(blob);
  check(blob == nullptr && pool.used_bytes() == 0 && pool.total_swaps_in() == 1, "KvSwapPool frees cleanly");

  // 4. VolatileVisionCache tenant isolation
  VolatileVisionCache vcache(4);
  Hash128 imh = Blake2b128::hash_bytes("img_bytes", 9);
  auto kA = VolatileVisionCache::make_key("tenant-A", imh, 10, 10);
  auto kB = VolatileVisionCache::make_key("tenant-B", imh, 10, 10);
  check(!(kA == kB), "Vision cache keys isolated across tenants");
  auto ve = std::make_shared<VisionEmbedEntry>();
  ve->key = kA;
  ve->n_img_tokens = 100;
  ve->embeds.assign(100 * ModelConfig::kHidden, 0x3C00);
  ve->total_bytes = ve->embeds.size() * 2;
  vcache.put(ve);
  check(vcache.get(kA) != nullptr, "Vision cache hit for tenant-A");
  check(vcache.get(kB) == nullptr, "Vision cache miss for tenant-B");

  printf("  PASS: VolatilePrefixCache, KvSwapPool & VolatileVisionCache!\n");
}

static void test_repetition_breaker() {
  printf("[Test] RepetitionCircuitBreaker (loop catch + zero false positive)...\n");

  // 1. Period-1 infinite loop (outside think)
  RepetitionCircuitBreaker rb;
  bool tripped = false;
  for (int i = 0; i < 60; ++i) {
    if (rb.feed(1234)) { tripped = true; break; }
  }
  check(tripped, "Period-1 loop outside [THINK] must trip");

  // 2. Period-3 loop inside [THINK]
  rb.reset();
  rb.feed(ModelConfig::kTokThink);
  tripped = false;
  for (int i = 0; i < 120; ++i) {
    if (rb.feed(2000 + (i % 3))) { tripped = true; break; }
  }
  check(tripped, "Period-3 loop inside [THINK] must trip");

  // 3. Normal varied JSON / markdown table (no false positive!)
  rb.reset();
  tripped = false;
  for (int i = 0; i < 500; ++i) {
    // Alternating table row syntax with incrementing row ids -> never periodic!
    int32_t tok = (i % 5 == 0) ? (3000 + i / 5) : (4000 + (i % 5));
    if (rb.feed(tok)) { tripped = true; break; }
  }
  check(!tripped, "Varied markdown table / JSON rows must NOT trip breaker");

  // 4. Short 12-token repetition of JSON braces must NOT false-positive
  rb.reset();
  tripped = false;
  for (int i = 0; i < 12; ++i) {
    if (rb.feed(5000)) { tripped = true; break; }
  }
  check(!tripped, "12 repeated tokens must NOT trip breaker");

  printf("  PASS: RepetitionCircuitBreaker!\n");
}

static void test_guided_decoder(const std::string& tekken_path) {
  printf("[Test] GuidedDecoder with real Tekken v15 (%s)...\n", tekken_path.c_str());
  TekkenTokenizer tok;
  tok.load(tekken_path);

  GuidedVocabIndex vidx;
  vidx.build_from_tekken(tok);
  check(vidx.ready(), "GuidedVocabIndex built from Tekken v15");

  GuidedGrammarCache cache(32);

  auto compile = [&](const std::string& spec) {
    CompiledGuidedGrammar cg;
    std::string err;
    bool ok = cache.get_or_compile(spec, vidx, cg, err);
    if (!ok) {
      fprintf(stderr, "Compile failed for %s: %s\n", spec.c_str(), err.c_str());
      std::exit(1);
    }
    return GuidedDecoder(&vidx, std::move(cg));
  };

  // Case 1: json_object (m=1, th=0) -> forbids [THINK]=34, accepts valid JSON object, rejects prose!
  {
    auto gd = compile(R"({"m":1,"th":0})");
    check(!gd.is_token_allowed(ModelConfig::kTokThink), "th=0 must forbid [THINK]");
    auto prose = tok.encode("Sure, here is the JSON:");
    check(!gd.is_token_allowed(prose[0]), "json_object must reject leading prose");
    auto good = tok.encode(R"({"answer":42,"ok":true})");
    check(walk_tokens(gd, good, true), "json_object accepts valid JSON and allows EOS");
  }

  // Case 2: json_schema with $defs/$ref/enum/strict (m=2, th=1) -> allows [THINK]...[/THINK] then strict JSON!
  {
    const std::string spec = R"({
      "m":2,"th":1,
      "s":{
        "type":"object",
        "$defs":{"Status":{"type":"string","enum":["pass","fail"]}},
        "properties":{"status":{"$ref":"#/$defs/Status"},"score":{"type":"integer"}},
        "required":["status","score"],
        "additionalProperties":false
      }
    })";
    auto gd = compile(spec);
    check(gd.is_token_allowed(ModelConfig::kTokThink), "th=1 must allow [THINK]");
    std::vector<int32_t> seq;
    seq.push_back(ModelConfig::kTokThink);
    auto th = tok.encode("Let me check the rubric.");
    seq.insert(seq.end(), th.begin(), th.end());
    seq.push_back(ModelConfig::kTokThinkEnd);
    auto js = tok.encode(R"({"status":"pass","score":99})");
    seq.insert(seq.end(), js.begin(), js.end());
    check(walk_tokens(gd, seq, true), "json_schema with thinking accepts valid schema + EOS");

    // Bad enum value must be rejected!
    auto gd2 = compile(spec);
    auto bad = tok.encode(R"({"status":"maybe","score":99})");
    check(!walk_tokens(gd2, bad, true), "json_schema rejects invalid enum value");
  }

  // Case 3: json_schema + active tools (atc=1, pt=0) -> allows EITHER strict JSON OR <=1 [TOOL_CALLS]!
  {
    const std::string spec = R"({
      "m":2,"th":1,"atc":1,"pt":0,
      "s":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}
    })";
    auto gd_tc = compile(spec);
    std::vector<int32_t> seq = {ModelConfig::kTokThink};
    auto th = tok.encode("Need tool");
    seq.insert(seq.end(), th.begin(), th.end());
    seq.push_back(ModelConfig::kTokThinkEnd);
    seq.push_back(ModelConfig::kTokToolCalls);
    auto tc = tok.encode("get_weather");
    seq.insert(seq.end(), tc.begin(), tc.end());
    seq.push_back(ModelConfig::kTokArgs);
    auto args = tok.encode(R"({"city":"Tokyo"})");
    seq.insert(seq.end(), args.begin(), args.end());
    check(walk_tokens(gd_tc, seq, true), "atc=1,pt=0 allows single [TOOL_CALLS] after [/THINK]");
    // Second [TOOL_CALLS] MUST be forbidden when pt=0!
    check(!gd_tc.is_token_allowed(ModelConfig::kTokToolCalls), "pt=0 MUST forbid 2nd [TOOL_CALLS]!");
  }

  // Case 4: Thinking + tool_choice: required (m=4, th=1, req=1, pt=0) -> MUST emit [TOOL_CALLS] after [/THINK]!
  {
    auto gd = compile(R"({"m":4,"th":1,"req":1,"pt":0})");
    std::vector<int32_t> seq = {ModelConfig::kTokThink};
    auto th = tok.encode("Thinking before calling tool.");
    seq.insert(seq.end(), th.begin(), th.end());
    seq.push_back(ModelConfig::kTokThinkEnd);
    for (int32_t t : seq) {
      check(gd.is_token_allowed(t), "req=1,th=1 allows thinking tokens");
      gd.advance(t);
    }
    // Plain text right after [/THINK] MUST be blocked — ONLY [TOOL_CALLS] allowed!
    auto plain = tok.encode("Hello");
    check(!gd.is_token_allowed(plain[0]), "req=1 must forbid prose after [/THINK]");
    check(gd.is_token_allowed(ModelConfig::kTokToolCalls), "req=1 must allow [TOOL_CALLS] after [/THINK]");
    gd.advance(ModelConfig::kTokToolCalls);
    auto name = tok.encode("search");
    for (int32_t t : name) { check(gd.is_token_allowed(t), "any tool name"); gd.advance(t); }
    check(gd.is_token_allowed(ModelConfig::kTokArgs), "must allow [ARGS]");
    gd.advance(ModelConfig::kTokArgs);
    auto a = tok.encode(R"({"q":"hi"})");
    check(walk_tokens(gd, a, true), "req=1 completes valid tool call + EOS");
    check(!gd.is_token_allowed(ModelConfig::kTokToolCalls), "req=1,pt=0 forbids 2nd tool call");
  }

  // Case 5: Thinking + named tool (m=4, th=1, req=1, fn="get_weather") -> forces exact tool name!
  {
    auto gd = compile(R"({"m":4,"th":1,"req":1,"pt":0,"fn":"get_weather"})");
    gd.advance(ModelConfig::kTokThink);
    gd.advance(ModelConfig::kTokThinkEnd);
    check(gd.is_token_allowed(ModelConfig::kTokToolCalls), "fn forces [TOOL_CALLS]");
    gd.advance(ModelConfig::kTokToolCalls);
    auto wrong = tok.encode("delete_db");
    check(!gd.is_token_allowed(wrong[0]), "fn rejects wrong tool name");
    auto right = tok.encode("get_weather");
    for (int32_t t : right) { check(gd.is_token_allowed(t), "fn accepts exact tool name"); gd.advance(t); }
    check(gd.is_token_allowed(ModelConfig::kTokArgs), "fn transitions to [ARGS]");
    gd.advance(ModelConfig::kTokArgs);
    auto a = tok.encode(R"({"city":"Paris"})");
    check(walk_tokens(gd, a, true), "fn accepts args + EOS");
  }

  // Case 6: tool_choice: none (m=4, th=0, nt=1) -> forbids [THINK] AND forbids [TOOL_CALLS]!
  {
    auto gd = compile(R"({"m":4,"th":0,"nt":1})");
    check(!gd.is_token_allowed(ModelConfig::kTokThink), "nt=1,th=0 forbids [THINK]");
    check(!gd.is_token_allowed(ModelConfig::kTokToolCalls), "nt=1 forbids [TOOL_CALLS]");
    auto txt = tok.encode("No tools needed.");
    check(walk_tokens(gd, txt, true), "nt=1 allows normal text + EOS");
  }

  // Case 7: Unsupported regex pattern -> rejected cleanly with error message!
  {
    CompiledGuidedGrammar cg;
    std::string err;
    bool ok = cache.get_or_compile(
        R"({"m":2,"th":0,"s":{"type":"object","properties":{"p":{"type":"string","pattern":"^[a-z]+$"}}}})",
        vidx, cg, err);
    check(!ok && !err.empty(), "regex pattern in json_schema must be rejected cleanly");
  }

  printf("  PASS: All 7 GuidedDecoder Tekken v15 commercial grammar tests!\n");
}

int main(int argc, char** argv) {
  test_prefix_cache_and_swap();
  test_repetition_breaker();
  std::string tekken_path;
  if (argc > 1) {
    tekken_path = argv[1];
  } else if (const char* env_t = std::getenv("TEKKEN_JSON"); env_t && *env_t) {
    tekken_path = env_t;
  }
  FILE* f = tekken_path.empty() ? nullptr : std::fopen(tekken_path.c_str(), "rb");
  if (f) {
    std::fclose(f);
    test_guided_decoder(tekken_path);
  } else {
    printf("[Skip] tekken.json not provided (pass path as argv[1] or TEKKEN_JSON to run full vocab tests)\n");
  }
  printf("ALL OFFLINE C++ COMMERCIAL GUARD TESTS PASSED!\n");
  return 0;
}
