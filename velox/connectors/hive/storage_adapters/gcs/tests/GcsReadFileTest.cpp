/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/connectors/hive/storage_adapters/gcs/GcsReadFile.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <google/cloud/credentials.h>
#include <google/cloud/storage/client.h>

#include "velox/common/base/Exceptions.h"

#include "gtest/gtest.h"

namespace facebook::velox::filesystems {
namespace {

namespace gc = ::google::cloud;
namespace gcs = ::google::cloud::storage;

// Writes all of 'data' to socket 'fd'. Returns false if the peer has closed
// the connection.
bool writeAll(int fd, const char* data, size_t size) {
#ifdef MSG_NOSIGNAL
  constexpr int kFlags{MSG_NOSIGNAL};
#else
  // macOS has no MSG_NOSIGNAL; the socket sets SO_NOSIGPIPE instead.
  constexpr int kFlags{0};
#endif
  while (size > 0) {
    const auto numWritten = ::send(fd, data, size, kFlags);
    if (numWritten <= 0) {
      return false;
    }
    data += numWritten;
    size -= numWritten;
  }
  return true;
}

// Serves ranged GETs of one in-memory object over HTTP/1.1 keep-alive on
// localhost, and counts the TCP connections it accepts. Stands in for GCS so
// a test can observe whether the client reuses connections.
class RangeServer {
 public:
  explicit RangeServer(std::string data) : data_(std::move(data)) {
    listenFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    VELOX_CHECK_GE(listenFd_, 0);
    auto address = loopbackAddress(0);
    VELOX_CHECK_EQ(
        ::bind(
            listenFd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)),
        0);
    VELOX_CHECK_EQ(::listen(listenFd_, 16), 0);
    socklen_t addressLength{sizeof(address)};
    VELOX_CHECK_EQ(
        ::getsockname(
            listenFd_, reinterpret_cast<sockaddr*>(&address), &addressLength),
        0);
    port_ = ntohs(address.sin_port);
    acceptThread_ = std::thread([this] { acceptLoop(); });
  }

  ~RangeServer() {
    stopping_ = true;
    // Closing a listening socket does not wake a blocked accept() on every
    // platform, so connect to it instead.
    const int wakeFd = ::socket(AF_INET, SOCK_STREAM, 0);
    auto address = loopbackAddress(port_);
    ::connect(wakeFd, reinterpret_cast<sockaddr*>(&address), sizeof(address));
    acceptThread_.join();
    ::close(wakeFd);
    ::close(listenFd_);
    for (auto fd : connectionFds_) {
      ::shutdown(fd, SHUT_RDWR);
    }
    for (auto& thread : connectionThreads_) {
      thread.join();
    }
    for (auto fd : connectionFds_) {
      ::close(fd);
    }
  }

  std::string endpoint() const {
    return fmt::format("http://127.0.0.1:{}", port_);
  }

  int numConnections() const {
    return numConnections_;
  }

 private:
  static sockaddr_in loopbackAddress(int port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    return address;
  }

  void acceptLoop() {
    for (;;) {
      const int fd = ::accept(listenFd_, nullptr, nullptr);
      if (fd < 0) {
        return;
      }
      if (stopping_) {
        ::close(fd);
        return;
      }
#ifdef SO_NOSIGPIPE
      const int enable{1};
      ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enable, sizeof(enable));
#endif
      ++numConnections_;
      connectionFds_.push_back(fd);
      connectionThreads_.emplace_back([this, fd] { serve(fd); });
    }
  }

  // Answers requests on one connection until the client closes it.
  void serve(int fd) {
    static const std::regex kRange(
        "\r\nrange: *bytes=([0-9]+)-([0-9]+)", std::regex::icase);
    std::string pending;
    char buffer[4'096];
    for (;;) {
      const auto headerEnd = pending.find("\r\n\r\n");
      if (headerEnd == std::string::npos) {
        const auto numRead = ::read(fd, buffer, sizeof(buffer));
        if (numRead <= 0) {
          return;
        }
        pending.append(buffer, numRead);
        continue;
      }
      const auto request = pending.substr(0, headerEnd);
      pending.erase(0, headerEnd + 4);

      size_t begin{0};
      size_t end{data_.size() - 1};
      std::smatch match;
      if (std::regex_search(request, match, kRange)) {
        begin = std::stoull(match[1]);
        end = std::min<size_t>(std::stoull(match[2]), data_.size() - 1);
      }
      const auto header = fmt::format(
          "HTTP/1.1 206 Partial Content\r\n"
          "Content-Type: application/octet-stream\r\n"
          "Content-Range: bytes {}-{}/{}\r\n"
          "Content-Length: {}\r\n"
          "\r\n",
          begin,
          end,
          data_.size(),
          end - begin + 1);
      if (!writeAll(fd, header.data(), header.size()) ||
          !writeAll(fd, data_.data() + begin, end - begin + 1)) {
        return;
      }
    }
  }

  // Object content, returned for any bucket and key.
  const std::string data_;
  int listenFd_{-1};
  int port_{0};
  // Tells the accept thread to exit on its next wake-up.
  std::atomic_bool stopping_{false};
  // Client connections accepted so far.
  std::atomic_int numConnections_{0};
  std::thread acceptThread_;
  // Written only by 'acceptThread_', read after it has joined.
  std::vector<int> connectionFds_;
  std::vector<std::thread> connectionThreads_;
};

std::string makeData(size_t size) {
  std::string data(size, '\0');
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<char>(i * 7);
  }
  return data;
}

TEST(GcsReadFileTest, reuseConnection) {
  constexpr size_t kObjectSize{1 << 20};
  const auto data = makeData(kObjectSize);
  RangeServer server(data);
  auto client = std::make_shared<gcs::Client>(
      gc::Options{}
          .set<gcs::RestEndpointOption>(server.endpoint())
          .set<gc::UnifiedCredentialsOption>(gc::MakeInsecureCredentials()));
  GcsReadFile file("bucket/object", client);
  FileOptions options;
  options.fileSize = kObjectSize;
  file.initialize(options);

  // With google-cloud-cpp 2.22, a read of just over 144 KiB returns before
  // the client sees the end of the response. Each read then needs a new
  // connection unless GcsReadFile reads the stream to the end.
  for (const size_t length : {4'096, 150'000, 155'648, 524'288}) {
    for (int i = 0; i < 5; ++i) {
      ASSERT_EQ(file.pread(0, length), data.substr(0, length));
    }
  }
  EXPECT_EQ(server.numConnections(), 1);
}

} // namespace
} // namespace facebook::velox::filesystems
