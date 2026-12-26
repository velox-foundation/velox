/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <cuda_runtime.h> // @manual
#include <gtest/gtest.h>

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>

#include <fmt/format.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/Ports.h"
#include "velox/experimental/wave/exchange/Communicator.h"
#include "velox/experimental/wave/exchange/ExchangeProtocol.h"
#include "velox/experimental/wave/exchange/ExchangeSource.h"

namespace facebook::velox::wave::exchange {
namespace {

// The tests share the process's communicator. The first test starts it.
class CommunicatorTest : public testing::Test {
 protected:
  void SetUp() override {
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping GPU test";
    }
  }

  // A free port that ExchangeSource reaches from the port of a task URL.
  static uint16_t freeUcxPort() {
    uint16_t port;
    do {
      port = exec::test::Ports::findFreePort();
    } while (port <= kUcxPortOffset);
    return port;
  }

  static const std::shared_ptr<Communicator>& communicator() {
    static const auto communicator = Communicator::initAndGet(freeUcxPort());
    return communicator;
  }

  // Reads the pages of 'client' until the end.
  static void drain(ExchangeClient& client) {
    for (;;) {
      bool atEnd = false;
      ContinueFuture future = ContinueFuture::makeEmpty();
      const auto page = client.queue()->next(atEnd, &future);
      if (atEnd) {
        return;
      }
      if (!page.has_value()) {
        ASSERT_TRUE(std::move(future).wait(std::chrono::seconds(30)));
      }
    }
  }
};

// A communicator that cannot listen does not stay the process's communicator.
// A later start on another port succeeds.
TEST_F(CommunicatorTest, failedStartIsNotKept) {
  const auto port = freeUcxPort();
  const int socketFd = socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(socketFd, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = INADDR_ANY;
  address.sin_port = htons(port);
  ASSERT_EQ(
      bind(socketFd, reinterpret_cast<sockaddr*>(&address), sizeof(address)),
      0);
  ASSERT_EQ(listen(socketFd, 1), 0);

  VELOX_ASSERT_THROW(
      Communicator::initAndGet(port), "UCX error in ucp_listener_create");
  close(socketFd);

  EXPECT_NE(communicator()->port(), port);
}

// A producer that sends metadata the consumer cannot read fails the consumer.
// The communicator thread goes on.
TEST_F(CommunicatorTest, corruptMetadataFailsConsumer) {
  const auto& communicator = this->communicator();
  communicator->setHandshakeHandler(
      [](const std::shared_ptr<Endpoint>& endpoint,
         const void* data,
         size_t /*size*/) {
        HandshakeMsg message;
        std::memcpy(&message, data, sizeof(message));
        const auto keyHash =
            PartitionKey{message.taskId, message.destination}.hash();
        static const HandshakeResponse kAccepted{.accepted = true};
        static const uint8_t kCorrupt[3] = {1, 2, 3};
        endpoint->tagSend(
            &kAccepted,
            sizeof(kAccepted),
            handshakeResponseTag(keyHash),
            [](ucs_status_t, size_t) {});
        endpoint->tagSend(
            kCorrupt,
            sizeof(kCorrupt),
            metadataTag(keyHash, 0),
            [](ucs_status_t, size_t) {});
      });
  ExchangeClient client("consumer", 0, 1 << 20);
  client.addRemoteTaskId(
      fmt::format(
          "http://127.0.0.1:{}/v1/task/corrupt/results/0",
          communicator->port() - kUcxPortOffset));
  client.noMoreRemoteTasks();

  VELOX_ASSERT_THROW(drain(client), "Wave exchange metadata is corrupt");
}

} // namespace
} // namespace facebook::velox::wave::exchange
