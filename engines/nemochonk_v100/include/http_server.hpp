#pragma once

#include <atomic>
#include <string>

#include "engine.hpp"
#include "tekken.hpp"

namespace nc {

class HttpServer {
 public:
  HttpServer(Engine& engine, const TekkenTokenizer& tok, std::string model_name)
      : engine_(engine), tok_(tok), model_name_(std::move(model_name)) {}

  // Blocking serve loop (call stop() from signal handler to exit cleanly)
  void serve(const std::string& host, int port);
  void stop();

 private:
  void handle_client(int fd);
  void handle_health(int fd);
  void handle_models(int fd);
  void handle_tokenize(int fd, const std::string& body);
  void handle_chat_completions(int fd, const std::string& body);
  void handle_completions(int fd, const std::string& body);

  Engine& engine_;
  const TekkenTokenizer& tok_;
  std::string model_name_;
  std::atomic<bool> stop_{false};
  int listen_fd_ = -1;
};

}  // namespace nc
