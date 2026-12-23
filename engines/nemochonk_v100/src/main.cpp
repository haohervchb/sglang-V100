#include "engine.hpp"
#include "http_server.hpp"
#include "tekken.hpp"
#include "unix_socket_server.hpp"

#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

static nc::HttpServer* g_http_server = nullptr;
static nc::UnixSocketServer* g_unix_server = nullptr;
static nc::Engine* g_engine = nullptr;

static void on_signal(int) {
  if (g_engine) g_engine->begin_drain();
  if (g_http_server) g_http_server->stop();
  if (g_unix_server) g_unix_server->stop();
}

int main(int argc, char** argv) {
  // Strict ZDR process hardening: forbid core dumps, ptrace, and world-readable files!
  ::umask(0077);
  ::prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
  rlimit zero_core{0, 0};
  ::setrlimit(RLIMIT_CORE, &zero_core);

  nc::EngineConfig cfg;
  cfg.mtp_max_batch = 16;
  if (const char* env_model = std::getenv("NEMOCHONK_MODEL"); env_model && *env_model) {
    cfg.model_dir = env_model;
  } else {
    const char* hf_home = std::getenv("HF_HOME");
    const char* home = std::getenv("HOME");
    std::filesystem::path snap_root = (hf_home && *hf_home)
        ? (std::filesystem::path(hf_home) / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots")
        : (std::filesystem::path(home ? home : ".") / ".cache" / "huggingface" / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots");
    std::error_code ec;
    if (std::filesystem::is_directory(snap_root, ec)) {
      for (const auto& entry : std::filesystem::directory_iterator(snap_root, ec)) {
        if (entry.is_directory(ec) && std::filesystem::exists(entry.path() / "tekken.json", ec)) {
          cfg.model_dir = entry.path().string();
          break;
        }
      }
    }
  }
  std::string host = "127.0.0.1";
  int port = 8082;
  std::string unix_socket;
  std::string served_name = "mistralai/NemoChonk-Nano-95B-A7B-Preview";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_s = [&]() -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (a == "--model") cfg.model_dir = next_s();
    else if (a == "--host") host = next_s();
    else if (a == "--port") port = std::stoi(next_s());
    else if (a == "--unix-socket") unix_socket = next_s();
    else if (a == "--served-model-name") served_name = next_s();
    else if (a == "--max-kv-tokens") cfg.max_kv_tokens = std::stoi(next_s());
    else if (a == "--max-reqs") cfg.max_reqs = std::stoi(next_s());
    else if (a == "--max-total-reqs") cfg.max_total_reqs = std::stoi(next_s());
    else if (a == "--prefill-chunk") cfg.prefill_chunk = std::stoi(next_s());
    else if (a == "--mtp-max-batch") cfg.mtp_max_batch = std::stoi(next_s());
    else if (a == "--prefix-cache-gib") cfg.prefix_cache_gib = std::stoull(next_s());
    else if (a == "--kv-offload-gib") cfg.kv_offload_gib = std::stoull(next_s());
    else if (a == "--vision-cache-images") cfg.vision_cache_images = std::stoull(next_s());
    else if (a == "--disable-mtp") cfg.enable_mtp = false;
    else if (a == "--disable-graphs") cfg.enable_graphs = false;
    else if (a == "--disable-rep-breaker") cfg.enable_rep_breaker = false;
    else if (a == "--help" || a == "-h") {
      printf("Standalone Zero-Python Commercial 4x V100 NemoChonk-Nano-95B-A7B Engine\n"
             "  --model <dir>               HuggingFace snapshot dir\n"
             "  --unix-socket <path>        Commercial gateway NDJSON Unix socket (mode 0660)\n"
             "  --host <ip>                 Direct HTTP bind IP (default 127.0.0.1)\n"
             "  --port <port>               Direct HTTP port (0 = disable HTTP; default 8082)\n"
             "  --max-kv-tokens <N>         Hot HBM2 KV capacity (default 2097152 = 2M)\n"
             "  --max-reqs <N>              Max HBM2 resident reqs (default 128)\n"
             "  --max-total-reqs <N>        Max total concurrent reqs w/ RAM swap (default 256)\n"
             "  --prefix-cache-gib <N>      Volatile RAM Hybrid Prefix Cache GiB (default 90)\n"
             "  --kv-offload-gib <N>        Volatile RAM Active KV Swap GiB (default 100)\n"
             "  --vision-cache-images <N>   Volatile RAM Vision LRU entries (default 64)\n"
             "  --prefill-chunk <N>         Chunked prefill size (default 12288)\n"
             "  --mtp-max-batch <N>         Max batch size for MTP-3 spec decode (default 16)\n"
             "  --disable-mtp               Disable MTP-3 speculative decoding\n"
             "  --disable-graphs            Disable CUDA Graph capture\n"
             "  --disable-rep-breaker       Disable repetition circuit breaker\n");
      return 0;
    }
  }

  fprintf(stderr, "=========================================================================\n");
  fprintf(stderr, "  NemoChonk-V100 Commercial C++20/CUDA Engine (ZERO Python | ZDR)\n");
  fprintf(stderr, "  4x V100-SXM2-32GB | 1M/Req RAM-KV | Pixtral ViT | Guided | MTP-3\n");
  fprintf(stderr, "=========================================================================\n");

  if (cfg.model_dir.empty()) {
    fprintf(stderr, "Error: model directory not found. Pass --model <path-to-hf-snapshot> or set NEMOCHONK_MODEL.\n");
    return 1;
  }
  nc::TekkenTokenizer tok;
  const double t0 = nc::now_ms();
  tok.load(cfg.model_dir + "/tekken.json");
  fprintf(stderr, "[Tokenizer] Loaded Tekken v15 (%d vocab) in %.0f ms\n",
          tok.vocab_size(), nc::now_ms() - t0);

  nc::Engine engine;
  g_engine = &engine;
  engine.init(cfg, &tok);

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGPIPE, SIG_IGN);

  if (!unix_socket.empty() && port > 0) {
    nc::HttpServer http_srv(engine, tok, served_name);
    nc::UnixSocketServer unix_srv(engine);
    g_http_server = &http_srv;
    g_unix_server = &unix_srv;
    std::thread http_thr([&]() { http_srv.serve(host, port); });
    unix_srv.serve(unix_socket);
    http_srv.stop();
    if (http_thr.joinable()) http_thr.join();
  } else if (!unix_socket.empty()) {
    nc::UnixSocketServer unix_srv(engine);
    g_unix_server = &unix_srv;
    unix_srv.serve(unix_socket);
  } else {
    nc::HttpServer http_srv(engine, tok, served_name);
    g_http_server = &http_srv;
    http_srv.serve(host, port);
  }

  fprintf(stderr, "[Main] Shutting down cleanly...\n");
  engine.shutdown();
  return 0;
}
