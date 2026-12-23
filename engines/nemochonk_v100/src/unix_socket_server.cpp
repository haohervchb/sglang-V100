#include "unix_socket_server.hpp"

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "prefix_cache.hpp"

namespace nc {

namespace {

using njson = nlohmann::json;

constexpr size_t kMaxWireLine = 64ull << 20;  // 64 MiB (matches protocol.py MAX_LINE)
constexpr int kMaxPromptTokens = 1048576;     // Full 1M (1,048,576) commercial context window
constexpr int kMaxOutputTokens = 262144;      // Full 262.1k (262,144) max output tokens
constexpr size_t kMaxWireImages = 64;

bool write_all_fd(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

// Fast RFC 4648 base64 decoder (returns false on invalid input)
bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
  static constexpr int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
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
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };
  if (in.empty() || (in.size() & 3u) != 0) return false;
  size_t pad = 0;
  if (in[in.size() - 1] == '=') ++pad;
  if (in[in.size() - 2] == '=') ++pad;
  out.clear();
  out.reserve((in.size() / 4) * 3 - pad);

  for (size_t i = 0; i < in.size(); i += 4) {
    int8_t v0 = kDec[static_cast<uint8_t>(in[i])];
    int8_t v1 = kDec[static_cast<uint8_t>(in[i + 1])];
    int8_t v2 = kDec[static_cast<uint8_t>(in[i + 2])];
    int8_t v3 = kDec[static_cast<uint8_t>(in[i + 3])];
    if (v0 < 0 || v1 < 0) return false;
    if (v2 == -1 || v3 == -1) return false;
    if (v2 == -2 && (v3 != -2 || i + 4 != in.size())) return false;
    if (v3 == -2 && i + 4 != in.size()) return false;
    uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                      (static_cast<uint32_t>(v1) << 12) |
                      (static_cast<uint32_t>(v2 >= 0 ? v2 : 0) << 6) |
                      static_cast<uint32_t>(v3 >= 0 ? v3 : 0);
    out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFF));
    if (v2 >= 0) out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFF));
    if (v3 >= 0) out.push_back(static_cast<uint8_t>(triple & 0xFF));
  }
  return true;
}

bool parse_hex128(const std::string& hex, Hash128& out) {
  if (hex.size() != 32) return false;
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  uint64_t hi = 0, lo = 0;
  for (int i = 0; i < 16; ++i) {
    int v = nib(hex[i]);
    if (v < 0) return false;
    hi = (hi << 4) | static_cast<uint64_t>(v);
  }
  for (int i = 16; i < 32; ++i) {
    int v = nib(hex[i]);
    if (v < 0) return false;
    lo = (lo << 4) | static_cast<uint64_t>(v);
  }
  out.hi = hi;
  out.lo = lo;
  return true;
}

}  // namespace

UnixSocketServer::UnixSocketServer(Engine& engine) : engine_(engine) {}

UnixSocketServer::~UnixSocketServer() {
  stop();
}

void UnixSocketServer::stop() {
  stop_.store(true);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (!socket_path_.empty()) {
    ::unlink(socket_path_.c_str());
  }
}

void UnixSocketServer::serve(const std::string& socket_path) {
  socket_path_ = socket_path;
  if (socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::runtime_error("Unix socket path too long");
  }
  ::unlink(socket_path_.c_str());

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    throw std::runtime_error("AF_UNIX socket() failed");
  }

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("AF_UNIX bind() failed on " + socket_path_);
  }
  ::chmod(socket_path_.c_str(), 0660);

  if (::listen(listen_fd_, 16) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("AF_UNIX listen() failed");
  }
  fprintf(stderr, "[UnixSocket] Listening on %s (mode 0660, NDJSON protocol v1)\n",
          socket_path_.c_str());

  while (!stop_.load()) {
    pollfd pfd{listen_fd_, POLLIN, 0};
    int pr = ::poll(&pfd, 1, 250);
    if (pr <= 0) continue;
    int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd < 0) {
      if (stop_.load()) break;
      continue;
    }
    fprintf(stderr, "[UnixSocket] Gateway connected\n");
    handle_connection(cfd);
    ::close(cfd);
    fprintf(stderr, "[UnixSocket] Gateway disconnected\n");
  }
}

void UnixSocketServer::handle_connection(int fd) {
  struct ConnState {
    int fd = -1;
    std::mutex write_mu;
    std::atomic<bool> dead{false};
    std::mutex calls_mu;
    std::unordered_map<std::string, std::shared_ptr<GenRequest>> calls;

    bool send_json(const njson& j) {
      if (dead.load(std::memory_order_relaxed)) return false;
      std::string line = j.dump();
      line.push_back('\n');
      std::lock_guard<std::mutex> lk(write_mu);
      if (dead.load(std::memory_order_relaxed)) return false;
      if (!write_all_fd(fd, line.data(), line.size())) {
        dead.store(true, std::memory_order_relaxed);
        return false;
      }
      return true;
    }
  };

  auto conn = std::make_shared<ConnState>();
  conn->fd = fd;

  auto send_state = [&]() {
    auto st = engine_.stats();
    njson j = {
        {"type", "state"},
        {"state", st.draining ? "draining" : "ready"},
        {"detail", st.vision_loaded ? "Pixtral+1M-RAM" : "1M-RAM"},
        {"running", st.active_reqs + st.swapped_reqs},
        {"queued", st.waiting_reqs},
        {"free_blocks", std::max(0, st.free_kv_tokens / 16)},
        {"compiles", 0},
    };
    conn->send_json(j);
  };

  // Send immediate ready state upon connection
  send_state();

  // Periodic heartbeat thread (every 2s -> keeps gateway engine_silent_s=20s always fresh!)
  std::thread hb_thread([&]() {
    while (!stop_.load(std::memory_order_relaxed) && !conn->dead.load(std::memory_order_relaxed)) {
      for (int i = 0; i < 20; ++i) {
        if (stop_.load(std::memory_order_relaxed) || conn->dead.load(std::memory_order_relaxed)) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      send_state();
    }
  });

  std::string buf;
  buf.reserve(65536);
  std::vector<char> tmp(65536);

  auto process_line = [&](const std::string& line) {
    if (line.empty()) return;
    njson msg;
    try {
      msg = njson::parse(line);
    } catch (...) {
      // Never log raw line (ZDR: may contain token ids or image bytes!)
      return;
    }
    if (!msg.is_object() || !msg.contains("type") || !msg["type"].is_string()) return;
    const std::string mtype = msg["type"].get<std::string>();

    if (mtype == "status") {
      send_state();
      return;
    }

    if (mtype == "drain") {
      engine_.begin_drain();
      send_state();
      return;
    }

    if (mtype == "cancel") {
      if (!msg.contains("id") || !msg["id"].is_string()) return;
      const std::string id = msg["id"].get<std::string>();
      std::shared_ptr<GenRequest> target;
      {
        std::lock_guard<std::mutex> lk(conn->calls_mu);
        auto it = conn->calls.find(id);
        if (it != conn->calls.end()) target = it->second;
      }
      if (target) target->cancelled.store(true, std::memory_order_relaxed);
      return;
    }

    if (mtype != "submit") return;

    const std::string id = (msg.contains("id") && msg["id"].is_string()) ? msg["id"].get<std::string>() : "";
    auto send_reject = [&](const char* reason, double retry_after = -1.0) {
      njson r = {{"type", "rejected"}, {"id", id}, {"reason", reason}};
      if (retry_after >= 0.0) r["retry_after_s"] = retry_after;
      conn->send_json(r);
    };

    if (id.empty()) {
      send_reject("invalid");
      return;
    }
    if (engine_.is_draining()) {
      send_reject("draining", 30.0);
      return;
    }

    // Check duplicate active id
    {
      std::lock_guard<std::mutex> lk(conn->calls_mu);
      if (conn->calls.count(id)) {
        send_reject("invalid");
        return;
      }
    }

    auto greq = std::make_shared<GenRequest>();
    greq->external_id = id;

    // Parse tokens or tokens_u32
    if (msg.contains("tokens_u32") && msg["tokens_u32"].is_string() && !msg["tokens_u32"].get<std::string>().empty()) {
      std::vector<uint8_t> raw;
      if (!base64_decode(msg["tokens_u32"].get<std::string>(), raw) || raw.empty() || (raw.size() % 4) != 0) {
        send_reject("invalid");
        return;
      }
      const size_t n = raw.size() / 4;
      greq->prompt_ids.resize(n);
      std::memcpy(greq->prompt_ids.data(), raw.data(), raw.size());
      secure_zero(raw.data(), raw.size());
    } else if (msg.contains("tokens") && msg["tokens"].is_array() && !msg["tokens"].empty()) {
      const auto& arr = msg["tokens"];
      greq->prompt_ids.reserve(arr.size());
      for (const auto& t : arr) {
        if (!t.is_number_integer()) { send_reject("invalid"); return; }
        int64_t v = t.get<int64_t>();
        if (v < 0 || v >= ModelConfig::kVocabSize) { send_reject("invalid"); return; }
        greq->prompt_ids.push_back(static_cast<int32_t>(v));
      }
    } else {
      send_reject("invalid");
      return;
    }

    if (greq->prompt_ids.size() < 2) {
      send_reject("invalid");
      return;
    }
    if (static_cast<int>(greq->prompt_ids.size()) > kMaxPromptTokens) {
      send_reject("too_long");
      return;
    }
    for (int32_t tid : greq->prompt_ids) {
      if (tid < 0 || tid >= ModelConfig::kVocabSize) {
        send_reject("invalid");
        return;
      }
    }

    if (!msg.contains("max_tokens") || !msg["max_tokens"].is_number_integer()) {
      send_reject("invalid");
      return;
    }
    greq->max_tokens = msg["max_tokens"].get<int>();
    if (greq->max_tokens < 1) {
      send_reject("invalid");
      return;
    }
    if (greq->max_tokens > kMaxOutputTokens) {
      greq->max_tokens = kMaxOutputTokens;
    }
    if (static_cast<int>(greq->prompt_ids.size()) + 1 > kMaxPromptTokens) {
      send_reject("too_long");
      return;
    }

    if (msg.contains("stop_ids") && msg["stop_ids"].is_array()) {
      for (const auto& s : msg["stop_ids"]) {
        if (!s.is_number_integer()) { send_reject("invalid"); return; }
        int64_t v = s.get<int64_t>();
        if (v < 0 || v >= ModelConfig::kVocabSize) { send_reject("invalid"); return; }
        greq->stop_ids.push_back(static_cast<int32_t>(v));
      }
    }
    if (msg.contains("temperature") && msg["temperature"].is_number())
      greq->temperature = msg["temperature"].get<float>();
    if (msg.contains("top_p") && msg["top_p"].is_number())
      greq->top_p = msg["top_p"].get<float>();
    if (msg.contains("top_k") && msg["top_k"].is_number_integer())
      greq->top_k = msg["top_k"].get<int>();
    if (msg.contains("seed") && msg["seed"].is_number_unsigned())
      greq->seed = msg["seed"].get<uint64_t>();
    if (msg.contains("priority") && msg["priority"].is_number_integer())
      greq->priority = msg["priority"].get<int>();
    if (msg.contains("cache_scope") && msg["cache_scope"].is_string())
      greq->cache_scope = msg["cache_scope"].get<std::string>();

    // Validate & parse optional guided_spec upfront!
    if (msg.contains("guided_spec") && msg["guided_spec"].is_string()) {
      greq->guided_spec = msg["guided_spec"].get<std::string>();
      std::string gerr;
      if (!engine_.validate_guided_spec(greq->guided_spec, gerr)) {
        send_reject("invalid");
        return;
      }
    }

    // Parse optional multimodal images: [{at, n, grid:[h,w], data:<b64 fp16 CHW>, hash:<hex32>}]
    if (msg.contains("images") && msg["images"].is_array() && !msg["images"].empty()) {
      const auto& imgs = msg["images"];
      if (!engine_.vision_ready() || imgs.size() > kMaxWireImages) {
        send_reject("invalid");
        return;
      }
      int32_t prev_end = 0;
      greq->images.reserve(imgs.size());
      for (const auto& im : imgs) {
        if (!im.is_object() ||
            !im.contains("at") || !im["at"].is_number_integer() ||
            !im.contains("n") || !im["n"].is_number_integer() ||
            !im.contains("grid") || !im["grid"].is_array() || im["grid"].size() != 2 ||
            !im["grid"][0].is_number_integer() || !im["grid"][1].is_number_integer()) {
          send_reject("invalid");
          return;
        }
        VisionImageInput vi;
        vi.at = im["at"].get<int32_t>();
        vi.n = im["n"].get<int32_t>();
        vi.grid_h = im["grid"][0].get<int32_t>();
        vi.grid_w = im["grid"][1].get<int32_t>();
        if (vi.grid_h < 1 || vi.grid_w < 1 || vi.grid_h > 55 || vi.grid_w > 55) {
          send_reject("invalid");
          return;
        }
        // Pixtral grid span: h * (w + 1) ([IMG]*w + [IMG_BREAK] per row, last [IMG_END])
        if (vi.n != vi.grid_h * (vi.grid_w + 1) || vi.at < prev_end ||
            vi.at + vi.n > static_cast<int32_t>(greq->prompt_ids.size())) {
          send_reject("invalid");
          return;
        }
        prev_end = vi.at + vi.n;

        const size_t expected_f16 = static_cast<size_t>(3) * (vi.grid_h * 28) * (vi.grid_w * 28);
        const std::string* b64_ptr = nullptr;
        std::string b64_str;
        if (im.contains("data") && im["data"].is_string()) {
          b64_str = im["data"].get<std::string>();
          b64_ptr = &b64_str;
        }
        if (!b64_ptr || b64_ptr->empty()) {
          send_reject("invalid");
          return;
        }
        std::vector<uint8_t> raw_px;
        if (!base64_decode(*b64_ptr, raw_px) || raw_px.size() != expected_f16 * 2) {
          if (!raw_px.empty()) secure_zero(raw_px.data(), raw_px.size());
          send_reject("invalid");
          return;
        }
        if (im.contains("hash") && im["hash"].is_string()) {
          if (!parse_hex128(im["hash"].get<std::string>(), vi.img_hash)) {
            vi.img_hash = Blake2b128::hash_bytes(raw_px.data(), raw_px.size());
          }
        } else {
          vi.img_hash = Blake2b128::hash_bytes(raw_px.data(), raw_px.size());
        }
        vi.rgb_chw_f16.resize(expected_f16);
        std::memcpy(vi.rgb_chw_f16.data(), raw_px.data(), raw_px.size());
        secure_zero(raw_px.data(), raw_px.size());
        greq->images.push_back(std::move(vi));
      }
    }

    const int prompt_tokens = static_cast<int>(greq->prompt_ids.size());
    struct CallTracker {
      int delivered = 0;
      bool sent_first = false;
      bool sent_finished = false;
    };
    auto trk = std::make_shared<CallTracker>();
    std::weak_ptr<GenRequest> greq_weak = greq;

    greq->on_accepted = [conn, id](int pt) {
      conn->send_json({{"type", "accepted"}, {"id", id}, {"prompt_tokens", pt}});
    };

    greq->on_tokens = [conn, id, prompt_tokens, trk, greq_weak](
                          const std::vector<int32_t>& ids, bool finished, const std::string& reason) {
      if (trk->sent_finished) return;
      int cached_hit = 0;
      if (auto sp = greq_weak.lock()) {
        cached_hit = sp->cached_tokens_hit.load(std::memory_order_relaxed);
      }
      if (!ids.empty()) {
        const bool is_first = !trk->sent_first;
        trk->sent_first = true;
        trk->delivered += static_cast<int>(ids.size());
        njson tmsg = {{"type", "tokens"}, {"id", id}, {"ids", ids}, {"first", is_first}};
        if (is_first && cached_hit > 0) tmsg["cached_tokens"] = cached_hit;
        conn->send_json(tmsg);
      }
      if (finished) {
        trk->sent_finished = true;
        {
          std::lock_guard<std::mutex> lk(conn->calls_mu);
          conn->calls.erase(id);
        }
        std::string wire_reason = reason.empty() ? "eos" : reason;
        if (wire_reason != "eos" && wire_reason != "stop" && wire_reason != "length" &&
            wire_reason != "cancelled" && wire_reason != "engine_failure") {
          wire_reason = "stop";
        }
        njson fmsg = {
            {"type", "finished"},
            {"id", id},
            {"reason", wire_reason},
            {"prompt_tokens", prompt_tokens},
            {"output_tokens", trk->delivered},
        };
        if (cached_hit > 0) fmsg["cached_tokens"] = cached_hit;
        conn->send_json(fmsg);
      }
    };

    {
      std::lock_guard<std::mutex> lk(conn->calls_mu);
      conn->calls[id] = greq;
    }
    engine_.submit(std::move(greq));
  };

  while (!stop_.load(std::memory_order_relaxed) && !conn->dead.load(std::memory_order_relaxed)) {
    pollfd pfd{fd, POLLIN, 0};
    int pr = ::poll(&pfd, 1, 200);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0) continue;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;

    ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      break;
    }
    buf.append(tmp.data(), static_cast<size_t>(n));
    if (buf.size() > kMaxWireLine) {
      // Protocol violation: close connection cleanly
      break;
    }

    size_t start = 0;
    for (;;) {
      size_t nl = buf.find('\n', start);
      if (nl == std::string::npos) break;
      std::string line(buf.data() + start, nl - start);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      process_line(line);
      // ZDR: wipe processed line buffer immediately!
      if (!line.empty()) secure_zero(line.data(), line.size());
      start = nl + 1;
    }
    if (start > 0) {
      secure_zero(buf.data(), start);
      buf.erase(0, start);
    }
  }

  conn->dead.store(true, std::memory_order_relaxed);
  // Cancel any in-flight calls orphaned by gateway disconnect
  {
    std::lock_guard<std::mutex> lk(conn->calls_mu);
    for (auto& kv : conn->calls) {
      kv.second->cancelled.store(true, std::memory_order_relaxed);
    }
    conn->calls.clear();
  }
  if (!buf.empty()) secure_zero(buf.data(), buf.size());
  if (hb_thread.joinable()) hb_thread.join();
}

}  // namespace nc
