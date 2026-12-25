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

#include "velox/exec/OperatorCallListener.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Operator.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/TaskMonitor.h"

namespace facebook::velox::exec::test {
namespace {

using Mode = Task::ExecutionMode;
constexpr int32_t kDrivers = 4;
constexpr std::chrono::seconds kTimeout{30};
constexpr const char* kInjectedError = "Injected probe failure";
using Counts = std::array<int, kNumOperatorMethods>;

// The probe counts its own calls independently of the listener. Each driver
// writes its own row, which the test reads after all drivers close.
struct ProbeControl {
  std::array<Counts, kDrivers> counts{};
  std::optional<OperatorMethod> throwMethod;
  bool throwVeloxError{false};
  std::atomic<bool> injected{false};
  bool blockDrivers{false};
  bool requireOverlap{false};

  // Hold the first driver inside addInput until a second driver enters.
  void meet() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++arrivals_;
    arrived_.notify_all();
    VELOX_CHECK(
        arrived_.wait_for(lock, kTimeout, [&] { return arrivals_ >= 2; }));
  }

  ContinueFuture block() {
    std::lock_guard<std::mutex> l(mutex_);
    blockedPromises_.emplace_back("ProbeControl::block");
    return blockedPromises_.back().getSemiFuture();
  }

  size_t numBlocked() {
    std::lock_guard<std::mutex> l(mutex_);
    return blockedPromises_.size();
  }

  void unblock() {
    std::vector<ContinuePromise> promises;
    {
      std::lock_guard<std::mutex> l(mutex_);
      promises.swap(blockedPromises_);
    }
    for (auto& promise : promises) {
      promise.setValue();
    }
  }

 private:
  std::mutex mutex_;
  std::vector<ContinuePromise> blockedPromises_;
  std::condition_variable arrived_;
  int arrivals_{0};
};

class ProbeNode : public core::PlanNode {
 public:
  ProbeNode(
      const core::PlanNodeId& id,
      std::shared_ptr<ProbeControl> control,
      core::PlanNodePtr source)
      : PlanNode(id),
        control_{std::move(control)},
        sources_{std::move(source)} {}

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  std::string_view name() const override {
    return "Probe";
  }

  const std::shared_ptr<ProbeControl>& control() const {
    return control_;
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  const std::shared_ptr<ProbeControl> control_;
  const std::vector<core::PlanNodePtr> sources_;
};

class ProbeOperator : public Operator {
 public:
  ProbeOperator(
      DriverCtx* ctx,
      int32_t id,
      const std::shared_ptr<const ProbeNode>& node)
      : Operator(ctx, node->outputType(), id, node->id(), "Probe"),
        control_{node->control()},
        driverId_{ctx->driverId} {}

  void initialize() override {
    enter(OperatorMethod::kInitialize);
    Operator::initialize();
  }

  BlockingReason isBlocked(ContinueFuture* future) override {
    enter(OperatorMethod::kIsBlocked);
    if (control_->blockDrivers && !blocked_) {
      blocked_ = true;
      *future = control_->block();
      return BlockingReason::kWaitForConsumer;
    }
    return BlockingReason::kNotBlocked;
  }

  bool needsInput() const override {
    enter(OperatorMethod::kNeedsInput);
    return !noMoreInput_ && input_ == nullptr;
  }

  void addInput(RowVectorPtr input) override {
    enter(OperatorMethod::kAddInput);
    if (control_->requireOverlap && !met_) {
      met_ = true;
      control_->meet();
    }
    input_ = std::move(input);
  }

  RowVectorPtr getOutput() override {
    enter(OperatorMethod::kGetOutput);
    return std::move(input_);
  }

  void noMoreInput() override {
    enter(OperatorMethod::kNoMoreInput);
    Operator::noMoreInput();
  }

  bool isFinished() override {
    enter(OperatorMethod::kIsFinished);
    return noMoreInput_ && input_ == nullptr;
  }

  void close() override {
    enter(OperatorMethod::kClose);
    Operator::close();
  }

 private:
  void enter(OperatorMethod method) const {
    ++control_->counts.at(driverId_)[static_cast<size_t>(method)];
    if (control_->throwMethod == method && !control_->injected.exchange(true)) {
      if (control_->throwVeloxError) {
        VELOX_USER_FAIL(kInjectedError);
      }
      throw std::runtime_error(kInjectedError);
    }
  }

  const std::shared_ptr<ProbeControl> control_;
  const int32_t driverId_;
  bool blocked_{false};
  bool met_{false};
};

class ProbeTranslator : public Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<Operator> toOperator(
      DriverCtx* ctx,
      int32_t id,
      const core::PlanNodePtr& node) override {
    if (auto probe = std::dynamic_pointer_cast<const ProbeNode>(node)) {
      return std::make_unique<ProbeOperator>(ctx, id, probe);
    }
    return nullptr;
  }
};

// Copy the callback-scoped strings. Use the entry index as an opaque token
// so concurrent drivers may exit in a different order from entry.
class RecordingListener final : public OperatorCallListener {
 public:
  struct Call {
    explicit Call(const OperatorCallInfo& info)
        : taskId(info.taskId),
          splitGroupId(info.splitGroupId),
          pipelineId(info.pipelineId),
          driverId(info.driverId),
          operatorId(info.operatorId),
          planNodeId(info.planNodeId),
          operatorType(info.operatorType),
          method(info.method),
          thread(std::this_thread::get_id()) {}

    bool operator==(const Call&) const = default;

    std::string taskId;
    uint32_t splitGroupId;
    int32_t pipelineId;
    int32_t driverId;
    int32_t operatorId;
    std::string planNodeId;
    std::string operatorType;
    OperatorMethod method;
    std::thread::id thread;
  };

  uint64_t onEnter(const OperatorCallInfo& info) noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    calls.emplace_back(info);
    return calls.size();
  }

  void onExit(const OperatorCallInfo& info, uint64_t token, bool threw) noexcept
      override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (token == 0 || token > calls.size() || calls[token - 1] != Call(info) ||
        !exits_.insert(token).second) {
      mismatch_ = true;
    }
    if (threw) {
      failures.emplace_back(info);
    }
  }

  // Inspect only after all drivers have closed.
  void check(const ProbeControl& probe, const std::string& taskId) const {
    EXPECT_FALSE(mismatch_);
    EXPECT_EQ(calls.size(), exits_.size());
    std::array<Counts, kDrivers> observed{};
    for (const auto& call : calls) {
      EXPECT_EQ(call.taskId, taskId);
      EXPECT_EQ(call.splitGroupId, kUngroupedGroupId);
      EXPECT_EQ(call.pipelineId, 0);
      ASSERT_GE(call.driverId, 0);
      ASSERT_LT(call.driverId, kDrivers);
      if (call.operatorId == 1) {
        EXPECT_EQ(call.planNodeId, "1");
        EXPECT_EQ(call.operatorType, "Probe");
        ++observed[call.driverId].at(static_cast<size_t>(call.method));
      }
    }
    EXPECT_EQ(observed, probe.counts);
  }

  std::vector<Call> calls;
  std::vector<Call> failures;

 private:
  std::mutex mutex_;
  std::set<uint64_t> exits_;
  bool mismatch_{false};
};

class OperatorCallListenerTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    Operator::registerOperator(std::make_unique<ProbeTranslator>());
  }

  void TearDown() override {
    probe_->unblock();
    TaskMonitor::waitForAllTasksDeleted();
    executor_.reset();
    OperatorTestBase::TearDown();
  }

  std::shared_ptr<Task> makeTask(Mode mode) {
    probe_ = std::make_shared<ProbeControl>();
    rows_ = 0;
    auto batch = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
    auto plan =
        PlanBuilder()
            .values({batch}, mode == Mode::kParallel, 4)
            .addNode([&](std::string id, core::PlanNodePtr input) {
              return std::make_shared<ProbeNode>(id, probe_, std::move(input));
            })
            .planNode();
    if (mode == Mode::kSerial) {
      return Task::create(
          taskId_,
          core::PlanFragment{plan},
          0,
          core::QueryCtx::create(),
          mode,
          Consumer{});
    }
    if (!executor_) {
      executor_ = std::make_unique<folly::CPUThreadPoolExecutor>(kDrivers);
    }
    return Task::create(
        taskId_,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(executor_.get()),
        mode,
        [this](RowVectorPtr result, bool /* drained */, ContinueFuture*) {
          if (result) {
            rows_ += result->size();
          }
          return BlockingReason::kNotBlocked;
        });
  }

  void runTask(const std::shared_ptr<Task>& task) {
    if (task->executionMode() == Mode::kParallel) {
      task->start(kDrivers);
    } else {
      while (auto result = task->next()) {
        rows_ += result->size();
      }
    }
  }

  const std::string taskId_{"listener-test"};
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  std::shared_ptr<ProbeControl> probe_;
  std::atomic<int> rows_{0};
};

TEST_F(OperatorCallListenerTest, balancedCalls) {
  for (auto mode : {Mode::kSerial, Mode::kParallel}) {
    SCOPED_TRACE(Task::toName(mode));
    auto listener = std::make_shared<RecordingListener>();
    auto task = makeTask(mode);
    probe_->requireOverlap = mode == Mode::kParallel;
    task->setOperatorCallListener(listener);
    runTask(task);
    ASSERT_TRUE(task->allDriversClosedFuture().wait(kTimeout));
    ASSERT_EQ(task->error(), nullptr);
    const int drivers = mode == Mode::kSerial ? 1 : kDrivers;
    EXPECT_EQ(rows_.load(), 12 * drivers);
    listener->check(*probe_, taskId_);
    EXPECT_TRUE(listener->failures.empty());
    for (int i = 0; i < drivers; ++i) {
      for (auto n : probe_->counts[i]) {
        EXPECT_GT(n, 0);
      }
    }
    std::set<std::pair<int32_t, int32_t>> closed;
    for (const auto& call : listener->calls) {
      if (call.method == OperatorMethod::kClose) {
        EXPECT_TRUE(closed.emplace(call.driverId, call.operatorId).second);
      }
      if (mode == Mode::kSerial) {
        EXPECT_EQ(call.thread, std::this_thread::get_id());
      }
    }
    EXPECT_EQ(closed.size(), mode == Mode::kSerial ? 2 : 3 * kDrivers);
    task.reset();
    TaskMonitor::waitForAllTasksDeleted();
    EXPECT_EQ(listener.use_count(), 1);
  }
}

TEST_F(OperatorCallListenerTest, registration) {
  for (auto mode : {Mode::kSerial, Mode::kParallel}) {
    auto task = makeTask(mode);
    auto listener = std::make_shared<RecordingListener>();
    task->setOperatorCallListener(listener);
    task->setOperatorCallListener(nullptr);
    EXPECT_EQ(listener.use_count(), 1);
    runTask(task);
    VELOX_ASSERT_THROW(
        task->setOperatorCallListener(listener),
        "Operator call listener must be set before the task starts running");
    EXPECT_EQ(task->operatorCallListener(), nullptr);
    ASSERT_TRUE(task->allDriversClosedFuture().wait(kTimeout));
    ASSERT_EQ(task->error(), nullptr);
    EXPECT_TRUE(listener->calls.empty());
  }
}

TEST_F(OperatorCallListenerTest, cancelBlockedDrivers) {
  auto task = makeTask(Mode::kParallel);
  probe_->blockDrivers = true;
  auto listener = std::make_shared<RecordingListener>();
  task->setOperatorCallListener(listener);
  task->start(kDrivers);
  // Wait until cancellation will close every driver on this thread.
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  for (;;) {
    int32_t running = 0;
    task->testingVisitDrivers(
        [&](Driver* driver) { running += driver->isOnThread(); });
    if (probe_->numBlocked() == kDrivers && running == 0) {
      break;
    }
    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  task->requestCancel().wait();
  ASSERT_TRUE(task->allDriversClosedFuture().wait(kTimeout));
  listener->check(*probe_, taskId_);
  std::set<std::pair<int32_t, int32_t>> closed;
  for (const auto& call : listener->calls) {
    if (call.method == OperatorMethod::kClose) {
      EXPECT_EQ(call.thread, std::this_thread::get_id());
      EXPECT_TRUE(closed.emplace(call.driverId, call.operatorId).second);
    }
  }
  EXPECT_EQ(closed.size(), 3 * kDrivers);
}

TEST_F(OperatorCallListenerTest, terminateBeforeFirstNext) {
  for (bool cancel : {true, false}) {
    for (bool attachFirst : {true, false}) {
      auto task = makeTask(Mode::kSerial);
      auto listener = std::make_shared<RecordingListener>();
      if (attachFirst) {
        task->setOperatorCallListener(listener);
      }
      if (cancel) {
        task->requestCancel().wait();
      } else {
        task->setError(std::make_exception_ptr(std::runtime_error("Aborted")));
      }
      if (!attachFirst) {
        task->setOperatorCallListener(listener);
        EXPECT_EQ(task->operatorCallListener(), nullptr);
      }
      ASSERT_TRUE(task->allDriversClosedFuture().wait(kTimeout));
      ASSERT_EQ(listener->calls.size(), attachFirst ? 2 : 0);
      if (attachFirst) {
        listener->check(*probe_, taskId_);
        for (const auto& call : listener->calls) {
          EXPECT_EQ(call.method, OperatorMethod::kClose);
        }
      }
    }
  }
}

TEST_F(OperatorCallListenerTest, exceptions) {
  for (auto mode : {Mode::kSerial, Mode::kParallel}) {
    for (auto method :
         {OperatorMethod::kInitialize,
          OperatorMethod::kAddInput,
          OperatorMethod::kGetOutput}) {
      for (bool veloxError : {true, false}) {
        SCOPED_TRACE(
            fmt::format(
                "{} {} veloxError={}",
                Task::toName(mode),
                operatorMethodName(method),
                veloxError));
        auto task = makeTask(mode);
        probe_->throwMethod = method;
        probe_->throwVeloxError = veloxError;
        auto listener = std::make_shared<RecordingListener>();
        task->setOperatorCallListener(listener);
        try {
          runTask(task);
        } catch (const std::exception&) {
          // Serial execution also propagates the failure from next().
        }
        ASSERT_TRUE(task->allDriversClosedFuture().wait(kTimeout));
        ASSERT_NE(task->error(), nullptr);
        const std::string expected =
            veloxError || method == OperatorMethod::kInitialize
            ? kInjectedError
            : fmt::format(
                  "Operator::{} failed for [operator: Probe, plan node ID: 1]: {}",
                  operatorMethodName(method),
                  kInjectedError);
        try {
          std::rethrow_exception(task->error());
        } catch (const VeloxException& e) {
          EXPECT_EQ(e.message(), expected);
        } catch (const std::exception& e) {
          EXPECT_EQ(e.what(), expected);
        }
        listener->check(*probe_, taskId_);
        ASSERT_EQ(listener->failures.size(), 1);
        EXPECT_EQ(listener->failures[0].operatorId, 1);
        EXPECT_EQ(listener->failures[0].method, method);
      }
    }
  }
}

} // namespace
} // namespace facebook::velox::exec::test
