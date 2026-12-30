#include "http_server.hpp"
#include "common.hpp"
#include "image_preprocess.hpp"
#include "json.hpp"
#include "parser.hpp"
#include "prefix_cache.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <queue>
#include <sstream>
#include <thread>
#include <vector>

namespace nc {

namespace {

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string& s) {
  return send_all(fd, s.data(), s.size());
}

void send_json(int fd, int status, const char* status_text, const std::string& body) {
  std::string hdr =
      "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
      "Content-Type: application/json; charset=utf-8\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: " + std::to_string(body.size()) + "\r\n"
      "Connection: close\r\n\r\n";
  send_str(fd, hdr);
  send_str(fd, body);
}

void send_error(int fd, int status, const std::string& msg) {
  Json err = Json::make_object();
  Json inner = Json::make_object();
  inner.set("message", Json::make_string(msg));
  inner.set("type", Json::make_string("invalid_request_error"));
  err.set("error", std::move(inner));
  send_json(fd, status, status == 400 ? "Bad Request" : "Internal Server Error", err.dump());
}

bool send_sse_headers(int fd) {
  static const std::string hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Transfer-Encoding: chunked\r\n"
      "Connection: close\r\n\r\n";
  return send_str(fd, hdr);
}

bool send_sse_chunk(int fd, const std::string& payload) {
  std::string event = "data: " + payload + "\n\n";
  char hex[32];
  int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", event.size());
  std::string chunk;
  chunk.reserve(hlen + event.size() + 2);
  chunk.append(hex, hlen);
  chunk.append(event);
  chunk.append("\r\n");
  return send_str(fd, chunk);
}

bool send_sse_done(int fd) {
  if (!send_sse_chunk(fd, "[DONE]")) return false;
  return send_all(fd, "0\r\n\r\n", 5);
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
  std::string buf;
  buf.reserve(4096);
  char tmp[8192];
  size_t hdr_end = std::string::npos;

  while (hdr_end == std::string::npos) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<size_t>(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > 65536 && hdr_end == std::string::npos) return false;
  }

  std::string header_block = buf.substr(0, hdr_end);
  std::string rest = buf.substr(hdr_end + 4);

  size_t line_end = header_block.find("\r\n");
  std::string req_line = header_block.substr(0, line_end);
  {
    std::istringstream iss(req_line);
    iss >> method >> path;
    // Strip query string
    auto qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);
  }

  size_t content_length = 0;
  bool chunked = false;
  size_t pos = (line_end == std::string::npos) ? header_block.size() : line_end + 2;
  while (pos < header_block.size()) {
    size_t next = header_block.find("\r\n", pos);
    std::string line = header_block.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
    pos = (next == std::string::npos) ? header_block.size() : next + 2;
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string k = to_lower_ascii(line.substr(0, colon));
    std::string v = line.substr(colon + 1);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
    if (k == "content-length") content_length = std::stoull(v);
    if (k == "transfer-encoding" && to_lower_ascii(v).find("chunked") != std::string::npos) chunked = true;
  }

  if (chunked) {
    std::string raw = std::move(rest);
    std::string decoded;
    for (;;) {
      size_t crlf = raw.find("\r\n");
      while (crlf == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        raw.append(tmp, static_cast<size_t>(n));
        crlf = raw.find("\r\n");
      }
      size_t csz = std::stoull(raw.substr(0, crlf), nullptr, 16);
      raw.erase(0, crlf + 2);
      if (csz == 0) break;
      while (raw.size() < csz + 2) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        raw.append(tmp, static_cast<size_t>(n));
      }
      decoded.append(raw, 0, csz);
      raw.erase(0, csz + 2);
    }
    body = std::move(decoded);
  } else if (content_length > 0) {
    if (content_length > 64ull * 1024 * 1024) return false;
    body = std::move(rest);
    body.reserve(content_length);
    while (body.size() < content_length) {
      ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_length - body.size()), 0);
      if (n <= 0) return false;
      body.append(tmp, static_cast<size_t>(n));
    }
    if (body.size() > content_length) body.resize(content_length);
  } else {
    body.clear();
  }
  return true;
}

std::string extract_content_str(const Json* c) {
  if (!c) return "";
  if (c->is_string()) return c->as_string();
  if (c->is_array()) {
    std::string out;
    for (const auto& item : c->aval) {
      if (item.is_object()) {
        if (const Json* t = item.find("text"); t && t->is_string()) out += t->as_string();
      } else if (item.is_string()) {
        out += item.as_string();
      }
    }
    return out;
  }
  return "";
}

struct TokenEvent {
  std::vector<int32_t> ids;
  bool finished = false;
  std::string finish_reason;
};

struct StreamQueue {
  std::mutex mu;
  std::condition_variable cv;
  std::queue<TokenEvent> q;
  void push(TokenEvent ev) {
    {
      std::lock_guard<std::mutex> lk(mu);
      q.push(std::move(ev));
    }
    cv.notify_one();
  }
  TokenEvent pop() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return !q.empty(); });
    TokenEvent ev = std::move(q.front());
    q.pop();
    return ev;
  }
};

}  // namespace

void HttpServer::stop() {
  stop_.store(true);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::serve(const std::string& host, int port) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
  int opt = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host == "0.0.0.0" || host.empty()) {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else {
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    throw std::runtime_error("bind() failed on port " + std::to_string(port));
  }
  if (::listen(listen_fd_, 512) < 0) {
    ::close(listen_fd_);
    throw std::runtime_error("listen() failed");
  }
  fprintf(stderr, "[HTTP] Listening on http://%s:%d (OpenAI API + SSE + Reasoning + Tools)\n",
          host.c_str(), port);

  while (!stop_.load()) {
    sockaddr_in cli{};
    socklen_t clen = sizeof(cli);
    int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
    if (cfd < 0) {
      if (stop_.load()) break;
      continue;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread(&HttpServer::handle_client, this, cfd).detach();
  }
}

void HttpServer::handle_client(int fd) {
  try {
    std::string method, path, body;
    if (!read_http_request(fd, method, path, body)) {
      ::close(fd);
      return;
    }
    if (method == "OPTIONS") {
      static const std::string opt_resp =
          "HTTP/1.1 204 No Content\r\n"
          "Access-Control-Allow-Origin: *\r\n"
          "Access-Control-Allow-Headers: *\r\n"
          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          "Connection: close\r\n\r\n";
      send_str(fd, opt_resp);
    } else if (method == "GET" && (path == "/health" || path == "/health_generate")) {
      handle_health(fd);
    } else if (method == "GET" && path == "/v1/models") {
      handle_models(fd);
    } else if (method == "POST" && path == "/tokenize") {
      handle_tokenize(fd, body);
    } else if (method == "POST" && path == "/v1/chat/completions") {
      handle_chat_completions(fd, body);
    } else if (method == "POST" && path == "/v1/completions") {
      handle_completions(fd, body);
    } else {
      send_error(fd, 400, "Unknown endpoint: " + method + " " + path);
    }
  } catch (const std::exception& e) {
    send_error(fd, 500, e.what());
  }
  ::close(fd);
}

void HttpServer::handle_health(int fd) {
  auto st = engine_.stats();
  Json j = Json::make_object();
  j.set("status", Json::make_string(st.draining ? "draining" : "ok"));
  j.set("model", Json::make_string(model_name_));
  j.set("active_reqs", Json::make_int(st.active_reqs));
  j.set("swapped_reqs", Json::make_int(st.swapped_reqs));
  j.set("waiting_reqs", Json::make_int(st.waiting_reqs));
  j.set("free_kv_tokens", Json::make_int(st.free_kv_tokens));
  j.set("capacity_kv_tokens", Json::make_int(st.capacity_kv_tokens));
  j.set("total_prefill_tokens", Json::make_int(static_cast<int64_t>(st.total_prefill_tokens)));
  j.set("total_decode_tokens", Json::make_int(static_cast<int64_t>(st.total_decode_tokens)));
  double acc_len = st.total_mtp_steps ? (static_cast<double>(st.total_mtp_accepted) / st.total_mtp_steps) : 0.0;
  j.set("mtp_avg_accept_len", Json::make_double(acc_len));
  j.set("prefix_cache_bytes", Json::make_int(static_cast<int64_t>(st.prefix_cache_bytes)));
  j.set("prefix_cache_entries", Json::make_int(static_cast<int64_t>(st.prefix_cache_entries)));
  j.set("prefix_cache_hits", Json::make_int(static_cast<int64_t>(st.prefix_cache_hits)));
  j.set("prefix_cache_lookups", Json::make_int(static_cast<int64_t>(st.prefix_cache_lookups)));
  j.set("prefix_cached_tokens_total", Json::make_int(static_cast<int64_t>(st.prefix_cached_tokens_total)));
  j.set("kv_swap_bytes", Json::make_int(static_cast<int64_t>(st.kv_swap_bytes)));
  j.set("kv_swaps_out", Json::make_int(static_cast<int64_t>(st.kv_swaps_out)));
  j.set("kv_swaps_in", Json::make_int(static_cast<int64_t>(st.kv_swaps_in)));
  j.set("vision_loaded", Json::make_bool(st.vision_loaded));
  j.set("vision_cache_hits", Json::make_int(static_cast<int64_t>(st.vision_cache_hits)));
  j.set("vision_cache_misses", Json::make_int(static_cast<int64_t>(st.vision_cache_misses)));
  j.set("nan_guard_trips", Json::make_int(static_cast<int64_t>(st.nan_guard_trips)));
  j.set("rep_breaker_trips", Json::make_int(static_cast<int64_t>(st.rep_breaker_trips)));
  send_json(fd, 200, "OK", j.dump());
}

void HttpServer::handle_models(int fd) {
  Json m = Json::make_object();
  m.set("id", Json::make_string(model_name_));
  m.set("object", Json::make_string("model"));
  m.set("owned_by", Json::make_string("mistralai"));
  m.set("context_length", Json::make_int(1048576));
  m.set("max_model_len", Json::make_int(1048576));
  m.set("max_output_tokens", Json::make_int(262144));
  m.set("max_completion_tokens", Json::make_int(262144));

  Json data = Json::make_array();
  data.aval.push_back(std::move(m));

  Json resp = Json::make_object();
  resp.set("object", Json::make_string("list"));
  resp.set("data", std::move(data));
  send_json(fd, 200, "OK", resp.dump());
}

void HttpServer::handle_tokenize(int fd, const std::string& body) {
  Json req = Json::parse(body);
  std::string text;
  if (const Json* p = req.find("prompt"); p && p->is_string()) text = p->as_string();
  else if (const Json* t = req.find("text"); t && t->is_string()) text = t->as_string();
  auto ids = tok_.encode(text);
  Json arr = Json::make_array();
  for (int32_t id : ids) arr.aval.push_back(Json::make_int(id));
  Json resp = Json::make_object();
  resp.set("tokens", std::move(arr));
  resp.set("count", Json::make_int(static_cast<int64_t>(ids.size())));
  send_json(fd, 200, "OK", resp.dump());
}

void HttpServer::handle_chat_completions(int fd, const std::string& body) {
  Json req_j = Json::parse(body);
  const Json* msgs_j = req_j.find("messages");
  if (!msgs_j || !msgs_j->is_array()) {
    send_error(fd, 400, "Missing messages array");
    return;
  }

  std::vector<ChatMessage> msgs;
  size_t total_images = 0;
  for (const auto& mj : msgs_j->aval) {
    ChatMessage cm;
    if (const Json* r = mj.find("role")) cm.role = r->as_string();
    const Json* content_j = mj.find("content");
    cm.content = extract_content_str(content_j);
    if (content_j && content_j->is_array()) {
      bool has_img = false;
      for (const auto& item : content_j->aval) {
        if (item.is_object()) {
          const Json* t = item.find("type");
          const std::string tstr = t ? t->as_string() : "";
          if (tstr == "image_url" || tstr == "image") has_img = true;
        }
      }
      if (has_img) {
        if (cm.role != "user") {
          send_error(fd, 400, "Image inputs are only supported in user messages");
          return;
        }
        for (const auto& item : content_j->aval) {
          std::string url;
          bool is_img_item = false;
          if (item.is_object()) {
            const Json* t = item.find("type");
            const std::string tstr = t ? t->as_string() : "";
            if (tstr == "image_url") {
              if (const Json* iu = item.find("image_url")) {
                if (iu->is_string()) url = iu->as_string();
                else if (iu->is_object()) {
                  if (const Json* u = iu->find("url")) url = u->as_string();
                }
              }
              is_img_item = !url.empty();
            } else if (tstr == "image") {
              if (const Json* src = item.find("source"); src && src->is_object()) {
                if (const Json* dt = src->find("data"); dt && dt->is_string()) {
                  url = "data:image/png;base64," + dt->as_string();
                  is_img_item = true;
                } else if (const Json* u = src->find("url"); u && u->is_string()) {
                  url = u->as_string();
                  is_img_item = true;
                }
              }
            } else {
              const Json* tx = item.find("text");
              if (tx && tx->is_string()) cm.parts.push_back(ChatMessage::ContentPart{tx->as_string()});
              continue;
            }
          } else if (item.is_string()) {
            cm.parts.push_back(ChatMessage::ContentPart{item.as_string()});
            continue;
          }
          if (!is_img_item) {
            const Json* tx = item.find("text");
            if (item.is_object() && tx && tx->is_string()) cm.parts.push_back(ChatMessage::ContentPart{tx->as_string()});
            continue;
          }
          PreprocessedImage pi;
          std::string perr;
          if (!preprocess_image_url(url, pi, perr)) {
            send_error(fd, 400, std::string("Image input error: ") + perr);
            return;
          }
          if (++total_images > 16) {
            send_error(fd, 400, "Too many images in one request (max 16)");
            return;
          }
          ChatMessage::ContentPart part;
          part.is_image = true;
          part.grid_h = pi.grid_h;
          part.grid_w = pi.grid_w;
          part.rgb_chw_f16 = std::move(pi.rgb_chw_f16);
          cm.parts.push_back(std::move(part));
        }
      }
    }
    if (const Json* rc = mj.find("reasoning_content"); rc && rc->is_string()) cm.reasoning = rc->as_string();
    if (const Json* tid = mj.find("tool_call_id"); tid && tid->is_string()) cm.tool_call_id = tid->as_string();
    if (const Json* nm = mj.find("name"); nm && nm->is_string()) cm.name = nm->as_string();
    if (const Json* tcs = mj.find("tool_calls"); tcs && tcs->is_array()) {
      for (const auto& tcj : tcs->aval) {
        ChatMessage::ToolCallItem item;
        if (const Json* id = tcj.find("id"); id && id->is_string()) item.id = id->as_string();
        if (const Json* fn = tcj.find("function"); fn && fn->is_object()) {
          if (const Json* n = fn->find("name"); n && n->is_string()) item.name = n->as_string();
          if (const Json* a = fn->find("arguments")) {
            item.arguments = a->is_string() ? a->as_string() : a->dump();
          }
        }
        cm.tool_calls.push_back(std::move(item));
      }
    }
    msgs.push_back(std::move(cm));
  }

  const Json* tools_j = req_j.find("tools");
  std::string reasoning_effort = "high";
  if (const Json* re = req_j.find("reasoning_effort"); re && re->is_string()) {
    reasoning_effort = re->as_string();
  }
  if (const Json* ctk = req_j.find("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const Json* et = ctk->find("enable_thinking"); et && !et->as_bool(true)) {
      reasoning_effort = "none";
    }
  }
  if (const Json* th = req_j.find("thinking"); th && th->is_object()) {
    if (const Json* tt = th->find("type"); tt && tt->is_string() && tt->as_string() == "disabled") {
      reasoning_effort = "none";
    }
  }
  if (const Json* rs = req_j.find("reasoning"); rs && rs->is_object()) {
    if (const Json* ef = rs->find("effort"); ef && ef->is_string()) {
      reasoning_effort = ef->as_string();
    }
  }

  auto greq = std::make_shared<GenRequest>();
  std::vector<EncodedChatImage> chat_images;
  greq->prompt_ids = tok_.encode_chat(msgs, (tools_j && tools_j->is_array() && !tools_j->aval.empty()) ? tools_j : nullptr, reasoning_effort, &chat_images);
  greq->images.reserve(chat_images.size());
  for (auto& ci : chat_images) {
    VisionImageInput vi;
    vi.at = ci.at;
    vi.n = ci.n;
    vi.grid_h = ci.grid_h;
    vi.grid_w = ci.grid_w;
    vi.rgb_chw_f16 = std::move(ci.rgb_chw_f16);
    vi.img_hash = Blake2b128::hash_bytes(vi.rgb_chw_f16.data(), vi.rgb_chw_f16.size() * sizeof(uint16_t));
    greq->images.push_back(std::move(vi));
  }
  const int prompt_tokens = static_cast<int>(greq->prompt_ids.size());

  greq->max_tokens = 32768;
  if (const Json* mt = req_j.find("max_tokens")) greq->max_tokens = static_cast<int>(mt->as_int(32768));
  if (const Json* mct = req_j.find("max_completion_tokens")) greq->max_tokens = static_cast<int>(mct->as_int(greq->max_tokens));
  if (greq->max_tokens <= 0) greq->max_tokens = 1;

  if (const Json* t = req_j.find("temperature")) greq->temperature = static_cast<float>(t->as_double(0.0));
  if (const Json* tp = req_j.find("top_p")) greq->top_p = static_cast<float>(tp->as_double(1.0));
  if (const Json* tk = req_j.find("top_k")) greq->top_k = static_cast<int>(tk->as_int(0));
  if (const Json* ie = req_j.find("ignore_eos")) greq->ignore_eos = ie->as_bool(false);
  if (const Json* sd = req_j.find("seed")) greq->seed = static_cast<uint64_t>(sd->as_int(0));

  bool stream = false;
  if (const Json* st = req_j.find("stream")) stream = st->as_bool(false);
  bool include_usage = false;
  if (const Json* so = req_j.find("stream_options"); so && so->is_object()) {
    if (const Json* iu = so->find("include_usage")) include_usage = iu->as_bool(false);
  }

  auto sq = std::make_shared<StreamQueue>();
  greq->on_tokens = [sq](const std::vector<int32_t>& ids, bool fin, const std::string& reason) {
    sq->push(TokenEvent{ids, fin, reason});
  };

  uint64_t uid = engine_.submit(greq);
  const std::string cid = "chatcmpl-" + std::to_string(uid);
  const int64_t created = static_cast<int64_t>(std::time(nullptr));

  MistralStreamParser parser(tok_);
  int completion_tokens = 0;

  if (stream) {
    if (!send_sse_headers(fd)) {
      greq->cancelled.store(true);
      return;
    }
    bool first_chunk = true;
    std::string final_reason = "stop";

    for (;;) {
      TokenEvent ev = sq->pop();
      for (int32_t id : ev.ids) {
        ++completion_tokens;
        ParsedDelta d = parser.feed(id);
        if (d.content.empty() && d.reasoning.empty() && d.tool_calls.empty() && !first_chunk) continue;

        Json delta = Json::make_object();
        if (first_chunk) { delta.set("role", Json::make_string("assistant")); first_chunk = false; }
        if (!d.reasoning.empty()) delta.set("reasoning_content", Json::make_string(d.reasoning));
        if (!d.content.empty())   delta.set("content", Json::make_string(d.content));
        if (!d.tool_calls.empty()) {
          Json tc_arr = Json::make_array();
          for (const auto& tc : d.tool_calls) {
            Json tco = Json::make_object();
            tco.set("index", Json::make_int(tc.index));
            if (!tc.id.empty()) {
              tco.set("id", Json::make_string(tc.id));
              tco.set("type", Json::make_string("function"));
            }
            Json fn = Json::make_object();
            if (!tc.name.empty()) fn.set("name", Json::make_string(tc.name));
            if (!tc.arguments.empty() || !tc.name.empty()) fn.set("arguments", Json::make_string(tc.arguments));
            tco.set("function", std::move(fn));
            tc_arr.aval.push_back(std::move(tco));
          }
          delta.set("tool_calls", std::move(tc_arr));
        }

        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", Json::make_null());
        Json choices = Json::make_array();
        choices.aval.push_back(std::move(ch));

        Json chunk = Json::make_object();
        chunk.set("id", Json::make_string(cid));
        chunk.set("object", Json::make_string("chat.completion.chunk"));
        chunk.set("created", Json::make_int(created));
        chunk.set("model", Json::make_string(model_name_));
        chunk.set("choices", std::move(choices));

        if (!send_sse_chunk(fd, chunk.dump())) {
          greq->cancelled.store(true);
          return;
        }
      }
      if (ev.finished) {
        final_reason = ev.finish_reason;
        break;
      }
    }

    // Flush any remaining buffered UTF-8 / tool-call tail
    ParsedDelta tail = parser.finish();
    if (!tail.content.empty() || !tail.reasoning.empty()) {
      Json delta = Json::make_object();
      if (!tail.reasoning.empty()) delta.set("reasoning_content", Json::make_string(tail.reasoning));
      if (!tail.content.empty())   delta.set("content", Json::make_string(tail.content));
      Json ch = Json::make_object();
      ch.set("index", Json::make_int(0));
      ch.set("delta", std::move(delta));
      ch.set("finish_reason", Json::make_null());
      Json choices = Json::make_array();
      choices.aval.push_back(std::move(ch));
      Json chunk = Json::make_object();
      chunk.set("id", Json::make_string(cid));
      chunk.set("object", Json::make_string("chat.completion.chunk"));
      chunk.set("created", Json::make_int(created));
      chunk.set("model", Json::make_string(model_name_));
      chunk.set("choices", std::move(choices));
      send_sse_chunk(fd, chunk.dump());
    }

    if (final_reason == "eos") final_reason = "stop";
    if (parser.has_tool_calls() && final_reason == "stop") final_reason = "tool_calls";
    Json ch_end = Json::make_object();
    ch_end.set("index", Json::make_int(0));
    ch_end.set("delta", Json::make_object());
    ch_end.set("finish_reason", Json::make_string(final_reason));
    Json choices_end = Json::make_array();
    choices_end.aval.push_back(std::move(ch_end));
    Json end_chunk = Json::make_object();
    end_chunk.set("id", Json::make_string(cid));
    end_chunk.set("object", Json::make_string("chat.completion.chunk"));
    end_chunk.set("created", Json::make_int(created));
    end_chunk.set("model", Json::make_string(model_name_));
    end_chunk.set("choices", std::move(choices_end));
    if (include_usage) {
      Json usage = Json::make_object();
      usage.set("prompt_tokens", Json::make_int(prompt_tokens));
      usage.set("completion_tokens", Json::make_int(completion_tokens));
      usage.set("total_tokens", Json::make_int(prompt_tokens + completion_tokens));
      end_chunk.set("usage", std::move(usage));
    }
    send_sse_chunk(fd, end_chunk.dump());
    send_sse_done(fd);
    return;
  }

  // Non-streaming aggregation
  std::string content_all, reasoning_all, final_reason = "stop";
  struct TcAgg { std::string id, name, args; };
  std::vector<TcAgg> tc_aggs;

  auto apply_delta = [&](const ParsedDelta& d) {
    content_all += d.content;
    reasoning_all += d.reasoning;
    for (const auto& tc : d.tool_calls) {
      if (tc.index >= static_cast<int>(tc_aggs.size())) tc_aggs.resize(tc.index + 1);
      if (!tc.id.empty()) tc_aggs[tc.index].id = tc.id;
      if (!tc.name.empty()) tc_aggs[tc.index].name = tc.name;
      tc_aggs[tc.index].args += tc.arguments;
    }
  };

  for (;;) {
    TokenEvent ev = sq->pop();
    for (int32_t id : ev.ids) {
      ++completion_tokens;
      apply_delta(parser.feed(id));
    }
    if (ev.finished) {
      final_reason = ev.finish_reason;
      break;
    }
  }
  apply_delta(parser.finish());
  if (final_reason == "eos") final_reason = "stop";
  if (parser.has_tool_calls() && final_reason == "stop") final_reason = "tool_calls";

  Json msg = Json::make_object();
  msg.set("role", Json::make_string("assistant"));
  msg.set("content", content_all.empty() && !tc_aggs.empty() ? Json::make_null() : Json::make_string(content_all));
  if (!reasoning_all.empty()) msg.set("reasoning_content", Json::make_string(reasoning_all));
  if (!tc_aggs.empty()) {
    Json arr = Json::make_array();
    for (const auto& t : tc_aggs) {
      Json o = Json::make_object();
      o.set("id", Json::make_string(t.id));
      o.set("type", Json::make_string("function"));
      Json fn = Json::make_object();
      fn.set("name", Json::make_string(t.name));
      fn.set("arguments", Json::make_string(t.args));
      o.set("function", std::move(fn));
      arr.aval.push_back(std::move(o));
    }
    msg.set("tool_calls", std::move(arr));
  }

  Json choice = Json::make_object();
  choice.set("index", Json::make_int(0));
  choice.set("message", std::move(msg));
  choice.set("finish_reason", Json::make_string(final_reason));
  Json choices = Json::make_array();
  choices.aval.push_back(std::move(choice));

  Json usage = Json::make_object();
  usage.set("prompt_tokens", Json::make_int(prompt_tokens));
  usage.set("completion_tokens", Json::make_int(completion_tokens));
  usage.set("total_tokens", Json::make_int(prompt_tokens + completion_tokens));

  Json resp = Json::make_object();
  resp.set("id", Json::make_string(cid));
  resp.set("object", Json::make_string("chat.completion"));
  resp.set("created", Json::make_int(created));
  resp.set("model", Json::make_string(model_name_));
  resp.set("choices", std::move(choices));
  resp.set("usage", std::move(usage));
  send_json(fd, 200, "OK", resp.dump());
}

void HttpServer::handle_completions(int fd, const std::string& body) {
  Json req_j = Json::parse(body);
  auto greq = std::make_shared<GenRequest>();

  const Json* pr = req_j.find("prompt");
  if (!pr) { send_error(fd, 400, "Missing prompt"); return; }
  if (pr->is_string()) {
    greq->prompt_ids = {ModelConfig::kTokBos};
    auto enc = tok_.encode(pr->as_string());
    greq->prompt_ids.insert(greq->prompt_ids.end(), enc.begin(), enc.end());
  } else if (pr->is_array()) {
    for (const auto& x : pr->aval) greq->prompt_ids.push_back(static_cast<int32_t>(x.as_int()));
  } else {
    send_error(fd, 400, "Invalid prompt type");
    return;
  }
  const int prompt_tokens = static_cast<int>(greq->prompt_ids.size());

  greq->max_tokens = 32768;
  if (const Json* mt = req_j.find("max_tokens")) greq->max_tokens = static_cast<int>(mt->as_int(32768));
  if (const Json* t = req_j.find("temperature")) greq->temperature = static_cast<float>(t->as_double(0.0));
  if (const Json* tp = req_j.find("top_p")) greq->top_p = static_cast<float>(tp->as_double(1.0));
  if (const Json* tk = req_j.find("top_k")) greq->top_k = static_cast<int>(tk->as_int(0));
  if (const Json* ie = req_j.find("ignore_eos")) greq->ignore_eos = ie->as_bool(false);
  if (const Json* sd = req_j.find("seed")) greq->seed = static_cast<uint64_t>(sd->as_int(0));
  bool stream = req_j.find("stream") ? req_j.find("stream")->as_bool(false) : false;

  auto sq = std::make_shared<StreamQueue>();
  greq->on_tokens = [sq](const std::vector<int32_t>& ids, bool fin, const std::string& reason) {
    sq->push(TokenEvent{ids, fin, reason});
  };

  uint64_t uid = engine_.submit(greq);
  const std::string cid = "cmpl-" + std::to_string(uid);
  const int64_t created = static_cast<int64_t>(std::time(nullptr));
  int completion_tokens = 0;

  if (stream) {
    if (!send_sse_headers(fd)) { greq->cancelled.store(true); return; }
    std::string final_reason = "stop";
    for (;;) {
      TokenEvent ev = sq->pop();
      for (int32_t id : ev.ids) {
        ++completion_tokens;
        std::string piece = tok_.decode_token(id, false);
        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        ch.set("text", Json::make_string(piece));
        ch.set("finish_reason", Json::make_null());
        Json choices = Json::make_array();
        choices.aval.push_back(std::move(ch));
        Json chunk = Json::make_object();
        chunk.set("id", Json::make_string(cid));
        chunk.set("object", Json::make_string("text_completion"));
        chunk.set("created", Json::make_int(created));
        chunk.set("model", Json::make_string(model_name_));
        chunk.set("choices", std::move(choices));
        if (!send_sse_chunk(fd, chunk.dump())) { greq->cancelled.store(true); return; }
      }
      if (ev.finished) { final_reason = (ev.finish_reason == "eos") ? "stop" : ev.finish_reason; break; }
    }
    Json ch = Json::make_object();
    ch.set("index", Json::make_int(0));
    ch.set("text", Json::make_string(""));
    ch.set("finish_reason", Json::make_string(final_reason));
    Json choices = Json::make_array();
    choices.aval.push_back(std::move(ch));
    Json chunk = Json::make_object();
    chunk.set("id", Json::make_string(cid));
    chunk.set("object", Json::make_string("text_completion"));
    chunk.set("created", Json::make_int(created));
    chunk.set("model", Json::make_string(model_name_));
    chunk.set("choices", std::move(choices));
    send_sse_chunk(fd, chunk.dump());
    send_sse_done(fd);
    return;
  }

  std::vector<int32_t> all_ids;
  std::string final_reason = "stop";
  for (;;) {
    TokenEvent ev = sq->pop();
    all_ids.insert(all_ids.end(), ev.ids.begin(), ev.ids.end());
    if (ev.finished) { final_reason = ev.finish_reason; break; }
  }
  completion_tokens = static_cast<int>(all_ids.size());
  std::string text = tok_.decode(all_ids, false);

  Json choice = Json::make_object();
  choice.set("index", Json::make_int(0));
  choice.set("text", Json::make_string(text));
  choice.set("finish_reason", Json::make_string(final_reason));
  Json choices = Json::make_array();
  choices.aval.push_back(std::move(choice));

  Json usage = Json::make_object();
  usage.set("prompt_tokens", Json::make_int(prompt_tokens));
  usage.set("completion_tokens", Json::make_int(completion_tokens));
  usage.set("total_tokens", Json::make_int(prompt_tokens + completion_tokens));

  Json resp = Json::make_object();
  resp.set("id", Json::make_string(cid));
  resp.set("object", Json::make_string("text_completion"));
  resp.set("created", Json::make_int(created));
  resp.set("model", Json::make_string(model_name_));
  resp.set("choices", std::move(choices));
  resp.set("usage", std::move(usage));
  send_json(fd, 200, "OK", resp.dump());
}

}  // namespace nc
