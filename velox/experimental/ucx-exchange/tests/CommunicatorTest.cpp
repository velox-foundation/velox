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

#include "velox/experimental/ucx-exchange/Communicator.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <ucxx/api.h>

#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <thread>

#include "velox/experimental/ucx-exchange/tests/UcxExchangeTestBase.h"

namespace facebook::velox::ucx_exchange {
namespace {

constexpr auto kTimeout = std::chrono::seconds(10);

class CommunicatorTest : public UcxExchangeTestBase {};

// Progresses 'worker' until 'request' completes or kTimeout passes. Returns
// true if the request completed.
bool progressUntilComplete(
    const std::shared_ptr<ucxx::Worker>& worker,
    const std::shared_ptr<ucxx::Request>& request) {
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!request->isCompleted() &&
         std::chrono::steady_clock::now() < deadline) {
    worker->progress();
    std::this_thread::yield();
  }
  return request->isCompleted();
}

// Hands 'request' to deferRequestCleanup() on the Communicator thread, which
// alone may call it, and waits until that is done. The posted action moves the
// request on, so that it keeps no reference once it has run.
bool deferOnCommunicator(
    const std::shared_ptr<Communicator>& communicator,
    std::shared_ptr<ucxx::Request> request) {
  auto done = std::make_shared<std::promise<void>>();
  auto future = done->get_future();
  communicator->postToLoop(
      [communicator, request = std::move(request), done]() mutable {
        communicator->deferRequestCleanup(std::move(request));
        done->set_value();
      });
  return future.wait_for(kTimeout) == std::future_status::ready;
}

// Fulfils 'promise' when destroyed.
struct DestructionSignal {
  explicit DestructionSignal(std::shared_ptr<std::promise<void>> promise)
      : promise(std::move(promise)) {}

  ~DestructionSignal() {
    promise->set_value();
  }

  std::shared_ptr<std::promise<void>> promise;
};

// Waits for a cleanup pass of the Communicator's deferred requests that runs
// after this call. A completed request handed over after the tested request
// marks the pass: the Communicator frees it, and with it its callback data, in
// the first pass that sees it. Needs no sleep and no assumption about how many
// items the Communicator has queued.
bool awaitDeferredCleanup(
    const std::shared_ptr<Communicator>& communicator,
    const std::shared_ptr<ucxx::Worker>& worker) {
  auto destroyed = std::make_shared<std::promise<void>>();
  auto future = destroyed->get_future();
  auto marker =
      worker->flushBuilder()
          .callbackData(std::make_shared<DestructionSignal>(destroyed))
          .build();
  if (!progressUntilComplete(worker, marker)) {
    marker->cancel();
    return false;
  }
  if (!deferOnCommunicator(communicator, std::move(marker))) {
    return false;
  }
  return future.wait_for(kTimeout) == std::future_status::ready;
}

// A request handed to deferRequestCleanup() stays alive, with the buffer its
// callback data owns, until UCX completes it: freeing the buffer earlier would
// let UCX write into freed memory. Once the request completes, here by a
// cancellation, the next cleanup pass frees both.
TEST_F(CommunicatorTest, deferredRequestLivesUntilItCompletes) {
  auto communicator = Communicator::getInstance();
  // A separate worker lets this test control completion independently of the
  // Communicator's cleanup loop. No peer exists to satisfy the receive.
  auto context = ucxx::contextBuilder(UCP_FEATURE_TAG)
                     .configMap({{"TLS", "self"}})
                     .build();
  auto worker = context->workerBuilder().build();
  auto buffer = std::make_shared<std::array<char, 8>>();
  std::weak_ptr<std::array<char, 8>> weakBuffer = buffer;
  auto status = std::make_shared<std::promise<ucs_status_t>>();
  auto completed = status->get_future();
  auto request =
      worker
          ->tagRecvBuilder(
              buffer->data(), buffer->size(), ucxx::Tag{1}, ucxx::TagMaskFull)
          .callbackData(buffer)
          .callbackFunction(
              [status](ucs_status_t result, std::shared_ptr<void>) {
                status->set_value(result);
              })
          .build();
  SCOPE_EXIT {
    if (request && !request->isCompleted()) {
      request->cancel();
      EXPECT_TRUE(progressUntilComplete(worker, request));
    }
  };
  ASSERT_EQ(request->getStatus(), UCS_INPROGRESS);
  // UCXX also tracks incomplete requests, so a weak_ptr that survives would not
  // show that the Communicator kept its own reference. The use count does.
  const auto originalOwners = request.use_count();
  ASSERT_TRUE(deferOnCommunicator(communicator, request));
  ASSERT_TRUE(awaitDeferredCleanup(communicator, worker));
  EXPECT_EQ(request->getStatus(), UCS_INPROGRESS);
  EXPECT_EQ(request.use_count(), originalOwners + 1);
  buffer.reset();
  EXPECT_FALSE(weakBuffer.expired());

  request->cancel();
  ASSERT_TRUE(progressUntilComplete(worker, request));
  ASSERT_EQ(completed.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(completed.get(), UCS_ERR_CANCELED);
  std::weak_ptr<ucxx::Request> weakRequest = request;
  request.reset();
  ASSERT_TRUE(awaitDeferredCleanup(communicator, worker));
  EXPECT_TRUE(weakRequest.expired());
  EXPECT_TRUE(weakBuffer.expired());
}

} // namespace
} // namespace facebook::velox::ucx_exchange
