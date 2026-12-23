#pragma once

#include <atomic>
#include <string>

#include "engine.hpp"

namespace nc {

// Pure C++20 Unix-domain NDJSON server matching server/core/protocol.py 1:1.
// Zero prompt/token logging (strict ZDR). Survives gateway restarts cleanly.
class UnixSocketServer {
 public:
  explicit UnixSocketServer(Engine& engine);
  ~UnixSocketServer();

  void serve(const std::string& socket_path);
  void stop();

 private:
  void handle_connection(int fd);

  Engine& engine_;
  std::atomic<bool> stop_{false};
  int listen_fd_ = -1;
  std::string socket_path_;
};

}  // namespace nc
