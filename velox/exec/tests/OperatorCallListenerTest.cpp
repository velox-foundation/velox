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

#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/BatchSourceNode.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/TaskMonitor.h"

namespace facebook::velox::exec::test {
namespace {

constexpr int32_t kNumParallelDrivers{4};
constexpr int32_t kNumBatches{40};
constexpr int32_t kBatchSize{100};
constexpr std::chrono::seconds kTimeout{30};
constexpr const char* kInjectedError{"Injected probe failure"};

// Operator ids of the test plan. The sink exists only in parallel mode.
constexpr int32_t kSourceId{0};
constexpr int32_t kProbeId{1};
constexpr int32_t kSinkId{2};

using MethodCounts = std::array<uint64_t, kNumOperatorMethods>;

// What one ProbeOperator saw, by its own count.
struct ProbeReport {
  int32_t driverId;
  // Calls per OperatorMethod, counted on entry, so including a call that
  // throws.
  MethodCounts numCalls;
  uint64_t numNullOutputs;
  uint64_t numNonNullOutputs;
  uint64_t numRows;
  // Sum of the first column of the input.
  int64_t sum;
};

// A driver caught inside ProbeOperator::addInput by the rendezvous.
struct RendezvousParty {
  int32_t driverId;
  std::thread::id threadId;
  // First value of the batch the driver was adding.
  int64_t firstValue;
};

// Configures the ProbeOperators of a plan and collects what they saw.
class ProbeControl {
 public:
  // If set, the call of 'throwMethod' with this index, counted over all
  // drivers, throws. A VeloxUserError if 'throwVeloxError', a
  // std::runtime_error otherwise.
  std::optional<OperatorMethod> throwMethod;
  uint64_t throwAtCall{0};
  bool throwVeloxError{true};

  // If true, each driver waits in its first addInput() until two drivers are
  // inside addInput() at once, or until kTimeout.
  bool rendezvous{false};

  // If true, every driver blocks in the first isBlocked() of its probe.
  bool blockDrivers{false};

  void maybeThrow(OperatorMethod method) {
    if (method == throwMethod && numThrowMethodCalls_++ == throwAtCall) {
      if (throwVeloxError) {
        VELOX_USER_FAIL(kInjectedError);
      }
      throw std::runtime_error(kInjectedError);
    }
  }

  void meet(int32_t driverId, int64_t firstValue) {
    std::unique_lock<std::mutex> l(mutex_);
    inside_.push_back({driverId, std::this_thread::get_id(), firstValue});
    if (inside_.size() >= 2 && met_.empty()) {
      met_ = inside_;
      rendezvousCv_.notify_all();
    }
    rendezvousCv_.wait_for(l, kTimeout, [&]() { return !met_.empty(); });
    std::erase_if(
        inside_, [&](const auto& party) { return party.driverId == driverId; });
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

  void report(const ProbeReport& report) {
    std::lock_guard<std::mutex> l(mutex_);
    reports_.push_back(report);
  }

  // Returns the reports by driver id.
  std::map<int32_t, ProbeReport> reports() {
    std::lock_guard<std::mutex> l(mutex_);
    std::map<int32_t, ProbeReport> reports;
    for (const auto& report : reports_) {
      EXPECT_TRUE(reports.emplace(report.driverId, report).second)
          << "Driver reported twice: " << report.driverId;
    }
    return reports;
  }

  // Returns the drivers that were inside addInput() at the same time, empty if
  // that did not happen.
  std::vector<RendezvousParty> met() {
    std::lock_guard<std::mutex> l(mutex_);
    return met_;
  }

 private:
  std::atomic_uint64_t numThrowMethodCalls_{0};
  std::mutex mutex_;
  std::condition_variable rendezvousCv_;
  std::vector<RendezvousParty> inside_;
  std::vector<RendezvousParty> met_;
  std::vector<ContinuePromise> blockedPromises_;
  std::vector<ProbeReport> reports_;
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

// Passes its input through, counts the calls it receives independently of the
// listener and injects the behavior ProbeControl asks for.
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
    const auto* values = input->childAt(0)->asFlatVector<int64_t>();
    if (control_->rendezvous && numRows_ == 0) {
      control_->meet(driverId_, values->valueAt(0));
    }
    numRows_ += input->size();
    for (auto row = 0; row < input->size(); ++row) {
      sum_ += values->valueAt(row);
    }
    input_ = std::move(input);
  }

  RowVectorPtr getOutput() override {
    enter(OperatorMethod::kGetOutput);
    if (input_ == nullptr) {
      ++numNullOutputs_;
      return nullptr;
    }
    ++numNonNullOutputs_;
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
    control_->report(
        {driverId_,
         numCalls_,
         numNullOutputs_,
         numNonNullOutputs_,
         numRows_,
         sum_});
    Operator::close();
  }

 private:
  void enter(OperatorMethod method) const {
    ++numCalls_[static_cast<size_t>(method)];
    control_->maybeThrow(method);
  }

  const std::shared_ptr<ProbeControl> control_;
  const int32_t driverId_;
  mutable MethodCounts numCalls_{};
  uint64_t numNullOutputs_{0};
  uint64_t numNonNullOutputs_{0};
  uint64_t numRows_{0};
  int64_t sum_{0};
  bool blocked_{false};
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

// Identifies the calls of one operator method by one driver.
struct CallKey {
  std::string taskId;
  int32_t pipelineId;
  int32_t driverId;
  int32_t operatorId;
  OperatorMethod method;

  auto operator<=>(const CallKey&) const = default;
};

std::ostream& operator<<(std::ostream& out, const CallKey& key) {
  return out << "task " << key.taskId << " pipeline " << key.pipelineId
             << " driver " << key.driverId << " operator " << key.operatorId
             << " " << operatorMethodName(key.method);
}

using CallCounts = CountingOperatorCallListener::Counts;

// Records every callback, owning copies of the strings, and optionally
// forwards it to another listener.
class RecordingListener : public OperatorCallListener {
 public:
  struct Event {
    bool isEnter;
    uint64_t token;
    // Set on exit only.
    bool threw;
    std::thread::id threadId;
    std::string taskId;
    uint32_t splitGroupId;
    int32_t pipelineId;
    int32_t driverId;
    int32_t operatorId;
    std::string planNodeId;
    std::string operatorType;
    OperatorMethod method;

    CallKey key() const {
      return {taskId, pipelineId, driverId, operatorId, method};
    }

    bool sameCall(const Event& other) const {
      return token == other.token && threadId == other.threadId &&
          taskId == other.taskId && splitGroupId == other.splitGroupId &&
          pipelineId == other.pipelineId && driverId == other.driverId &&
          operatorId == other.operatorId && planNodeId == other.planNodeId &&
          operatorType == other.operatorType && method == other.method;
    }
  };

  RecordingListener() = default;

  explicit RecordingListener(std::shared_ptr<OperatorCallListener> forwardTo)
      : forwardTo_{std::move(forwardTo)} {}

  uint64_t onEnter(const OperatorCallInfo& info) noexcept override {
    std::lock_guard<std::mutex> l(mutex_);
    const auto token = ++lastToken_;
    events_.push_back(makeEvent(info, true, token, false));
    if (forwardTo_ != nullptr) {
      forwardedTokens_[token] = forwardTo_->onEnter(info);
    }
    return token;
  }

  void onExit(const OperatorCallInfo& info, uint64_t token, bool threw) noexcept
      override {
    std::lock_guard<std::mutex> l(mutex_);
    events_.push_back(makeEvent(info, false, token, threw));
    if (forwardTo_ != nullptr) {
      forwardTo_->onExit(info, forwardedTokens_.at(token), threw);
      forwardedTokens_.erase(token);
    }
  }

  std::vector<Event> events() const {
    std::lock_guard<std::mutex> l(mutex_);
    return events_;
  }

  size_t numEvents() const {
    std::lock_guard<std::mutex> l(mutex_);
    return events_.size();
  }

  // Checks that every enter has exactly one exit that follows it and carries
  // the same identity, token and thread, and that the calls of a driver do not
  // overlap. Only the order of the events of one driver is relied on. Returns
  // the number of completed calls per key.
  std::map<CallKey, CallCounts> verifyBalanced() const {
    const auto events = this->events();
    std::map<uint64_t, Event> open;
    std::set<uint64_t> closed;
    // Token of the call a driver is in. A driver id is unique only within a
    // pipeline of a split group of a task.
    std::map<std::tuple<std::string, uint32_t, int32_t, int32_t>, uint64_t>
        openByDriver;
    std::map<CallKey, CallCounts> counts;
    for (const auto& event : events) {
      const auto key = event.key();
      const auto driver = std::make_tuple(
          event.taskId, event.splitGroupId, event.pipelineId, event.driverId);
      SCOPED_TRACE(testing::Message() << key << " token " << event.token);
      if (event.isEnter) {
        EXPECT_FALSE(open.contains(event.token)) << "Token entered twice";
        EXPECT_FALSE(closed.contains(event.token)) << "Token reused";
        EXPECT_FALSE(openByDriver.contains(driver))
            << "Driver entered a call while in another";
        open.emplace(event.token, event);
        openByDriver[driver] = event.token;
        ++counts[key].numEnters;
        continue;
      }

      auto it = open.find(event.token);
      if (it == open.end()) {
        ADD_FAILURE() << "Exit without a matching enter";
        continue;
      }
      EXPECT_TRUE(event.sameCall(it->second)) << "Exit differs from its enter";
      auto driverIt = openByDriver.find(driver);
      if (driverIt == openByDriver.end() || driverIt->second != event.token) {
        ADD_FAILURE() << "Exit is not for the call the driver is in";
      } else {
        openByDriver.erase(driverIt);
      }
      open.erase(it);
      closed.insert(event.token);
      ++counts[key].numExits;
      if (event.threw) {
        ++counts[key].numThrowingExits;
      }
    }
    for (const auto& [token, event] : open) {
      ADD_FAILURE() << "Enter without an exit: " << event.key() << " token "
                    << token;
    }
    for (const auto& [key, keyCounts] : counts) {
      EXPECT_EQ(keyCounts.numEnters, keyCounts.numExits) << key;
    }
    return counts;
  }

 private:
  static Event makeEvent(
      const OperatorCallInfo& info,
      bool isEnter,
      uint64_t token,
      bool threw) {
    return Event{
        isEnter,
        token,
        threw,
        std::this_thread::get_id(),
        std::string(info.taskId),
        info.splitGroupId,
        info.pipelineId,
        info.driverId,
        info.operatorId,
        std::string(info.planNodeId),
        std::string(info.operatorType),
        info.method,
    };
  }

  const std::shared_ptr<OperatorCallListener> forwardTo_;
  mutable std::mutex mutex_;
  uint64_t lastToken_{0};
  std::vector<Event> events_;
  std::unordered_map<uint64_t, uint64_t> forwardedTokens_;
};

// Sums 'counts' over tasks and drivers.
std::map<std::tuple<int32_t, int32_t, OperatorMethod>, CallCounts>
sumByOperatorMethod(const std::map<CallKey, CallCounts>& counts) {
  std::map<std::tuple<int32_t, int32_t, OperatorMethod>, CallCounts> sums;
  for (const auto& [key, keyCounts] : counts) {
    auto& sum = sums[{key.pipelineId, key.operatorId, key.method}];
    sum.numEnters += keyCounts.numEnters;
    sum.numExits += keyCounts.numExits;
    sum.numThrowingExits += keyCounts.numThrowingExits;
  }
  return sums;
}

uint64_t numThrowingExits(const std::map<CallKey, CallCounts>& counts) {
  uint64_t numThrowingExits{0};
  for (const auto& [key, keyCounts] : counts) {
    numThrowingExits += keyCounts.numThrowingExits;
  }
  return numThrowingExits;
}

// Outcome of one task.
struct TaskRun {
  std::string taskId;
  // VeloxException::message() or what() of the task's error, empty if none.
  std::string error;
  uint64_t numRows{0};
  int64_t sum{0};
  uint32_t numDrivers{0};
  TaskStats stats;
};

class OperatorCallListenerTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    Operator::registerOperator(std::make_unique<BatchSourceTranslator>());
    Operator::registerOperator(std::make_unique<ProbeTranslator>());
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    executor_ =
        std::make_unique<folly::CPUThreadPoolExecutor>(kNumParallelDrivers);
    control_ = std::make_shared<ProbeControl>();
  }

  void TearDown() override {
    control_->unblock();
    TaskMonitor::waitForAllTasksDeleted();
    executor_.reset();
    OperatorTestBase::TearDown();
  }

  static int32_t numDrivers(Task::ExecutionMode mode) {
    return mode == Task::ExecutionMode::kSerial ? 1 : kNumParallelDrivers;
  }

  // Makes a BatchSource -> Probe plan over kNumBatches batches of consecutive
  // integers, dealt round-robin to one partition per driver. The plan reports
  // to 'control_'.
  core::PlanNodePtr makePlan(Task::ExecutionMode mode) {
    std::vector<std::vector<RowVectorPtr>> partitions(numDrivers(mode));
    for (auto i = 0; i < kNumBatches; ++i) {
      partitions[i % partitions.size()].push_back(
          makeRowVector({makeFlatVector<int64_t>(kBatchSize, [i](auto row) {
            return static_cast<int64_t>(i) * kBatchSize + row;
          })}));
    }
    return PlanBuilder()
        .addNode([&](std::string id, core::PlanNodePtr /* input */) {
          return std::make_shared<BatchSourceNode>(
              id, ROW("c0", BIGINT()), std::move(partitions));
        })
        .addNode([&](std::string id, core::PlanNodePtr input) {
          return std::make_shared<ProbeNode>(id, control_, std::move(input));
        })
        .planNode();
  }

  // Sum of the values of the batches dealt to 'partition' by makePlan().
  static int64_t partitionSum(Task::ExecutionMode mode, int32_t partition) {
    int64_t sum{0};
    for (int64_t i = partition; i < kNumBatches; i += numDrivers(mode)) {
      sum += i * kBatchSize * kBatchSize + kBatchSize * (kBatchSize - 1) / 2;
    }
    return sum;
  }

  static int64_t totalSum() {
    const int64_t numRows{kNumBatches * kBatchSize};
    return numRows * (numRows - 1) / 2;
  }

  std::shared_ptr<Task> makeTask(
      Task::ExecutionMode mode,
      const core::PlanNodePtr& plan,
      TaskRun& run) {
    static std::atomic_int32_t nextTaskId{0};
    run.taskId = fmt::format("operator-call-listener-{}", nextTaskId++);
    if (mode == Task::ExecutionMode::kSerial) {
      return Task::create(
          run.taskId,
          core::PlanFragment{plan},
          0,
          core::QueryCtx::create(),
          Task::ExecutionMode::kSerial,
          Consumer{});
    }
    return Task::create(
        run.taskId,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(executor_.get()),
        Task::ExecutionMode::kParallel,
        [&run, this](RowVectorPtr result, bool /* drained */, ContinueFuture*) {
          if (result != nullptr) {
            std::lock_guard<std::mutex> l(resultMutex_);
            addResult(result, run);
          }
          return BlockingReason::kNotBlocked;
        });
  }

  // Waits for every driver of 'task' to close, after which a listener gets no
  // more callbacks. Returns false on timeout, so that a driver that never
  // closes fails the test instead of hanging it.
  static bool waitForDriversToClose(Task& task) {
    return task.allDriversClosedFuture().wait(kTimeout);
  }

  static void addResult(const RowVectorPtr& result, TaskRun& run) {
    const auto* values = result->childAt(0)->asFlatVector<int64_t>();
    run.numRows += result->size();
    for (auto row = 0; row < result->size(); ++row) {
      run.sum += values->valueAt(row);
    }
  }

  // Starts 'task' and waits until all its drivers have closed.
  void finishTask(const std::shared_ptr<Task>& task, TaskRun& run) {
    try {
      if (task->executionMode() == Task::ExecutionMode::kSerial) {
        while (auto result = task->next()) {
          addResult(result, run);
        }
      } else {
        task->start(kNumParallelDrivers);
      }
    } catch (const std::exception&) {
      // Recorded from the task below.
    }
    ASSERT_TRUE(waitForDriversToClose(*task));
    if (task->error() != nullptr) {
      try {
        std::rethrow_exception(task->error());
      } catch (const VeloxException& e) {
        run.error = e.message();
      } catch (const std::exception& e) {
        run.error = e.what();
      }
    }
    run.numDrivers = task->numTotalDrivers();
    run.stats = task->taskStats();
  }

  // Runs 'plan' to completion in a new task, which is destroyed before
  // returning. 'prepare' runs on the task before it starts.
  TaskRun runTask(
      Task::ExecutionMode mode,
      const core::PlanNodePtr& plan,
      const std::function<void(Task&)>& prepare) {
    TaskRun run;
    {
      auto task = makeTask(mode, plan, run);
      EXPECT_EQ(task->executionMode(), mode);
      if (prepare != nullptr) {
        prepare(*task);
      }
      finishTask(task, run);
      EXPECT_EQ(run.numDrivers, numDrivers(mode));
    }
    TaskMonitor::waitForAllTasksDeleted();
    return run;
  }

  TaskRun runObserved(
      Task::ExecutionMode mode,
      const core::PlanNodePtr& plan,
      const std::shared_ptr<OperatorCallListener>& listener) {
    return runTask(mode, plan, [&](Task& task) {
      task.setOperatorCallListener(listener);
      EXPECT_EQ(task.operatorCallListener(), listener.get());
    });
  }

  static void verifyResult(const TaskRun& run) {
    EXPECT_EQ(run.error, "");
    EXPECT_EQ(run.numRows, kNumBatches * kBatchSize);
    EXPECT_EQ(run.sum, totalSum());
  }

  // Checks 'counts', derived from the listener, against the probes' own
  // counts, in both directions: every call a probe made was observed and
  // nothing else was observed for the probe.
  void verifyAgainstProbes(
      const TaskRun& run,
      const std::map<CallKey, CallCounts>& counts) {
    const auto reports = control_->reports();
    EXPECT_EQ(reports.size(), run.numDrivers);
    std::map<CallKey, uint64_t> expected;
    for (const auto& [driverId, report] : reports) {
      // getOutput() is counted whether or not it returns a batch. A call that
      // throws returns neither.
      if (control_->throwMethod != OperatorMethod::kGetOutput) {
        EXPECT_EQ(
            report.numNullOutputs + report.numNonNullOutputs,
            report.numCalls[static_cast<size_t>(OperatorMethod::kGetOutput)]);
      }
      for (auto method = 0; method < kNumOperatorMethods; ++method) {
        if (report.numCalls[method] > 0) {
          expected[{
              run.taskId,
              0,
              driverId,
              kProbeId,
              static_cast<OperatorMethod>(method)}] = report.numCalls[method];
        }
      }
    }

    std::map<CallKey, uint64_t> observed;
    for (const auto& [key, keyCounts] : counts) {
      if (key.taskId == run.taskId && key.operatorId == kProbeId) {
        observed[key] = keyCounts.numExits;
      }
    }
    EXPECT_EQ(observed, expected);
  }

  // Checks the observed calls against the call counts OperatorStats keeps for
  // the timed methods. isFinished() and noMoreInput() share 'finishTiming'.
  static void verifyAgainstOperatorStats(
      const TaskRun& run,
      const std::map<CallKey, CallCounts>& counts) {
    const auto sums = sumByOperatorMethod(counts);
    const auto numCalls = [&](int32_t operatorId, OperatorMethod method) {
      const auto it = sums.find({0, operatorId, method});
      return it == sums.end() ? 0 : it->second.numExits;
    };
    const auto& operatorStats = run.stats.pipelineStats.at(0).operatorStats;
    for (auto id = 0; id < operatorStats.size(); ++id) {
      SCOPED_TRACE(operatorStats[id].operatorType);
      EXPECT_EQ(
          numCalls(id, OperatorMethod::kGetOutput),
          operatorStats[id].getOutputTiming.count);
      EXPECT_EQ(
          numCalls(id, OperatorMethod::kAddInput),
          operatorStats[id].addInputTiming.count);
      EXPECT_EQ(
          numCalls(id, OperatorMethod::kIsBlocked),
          operatorStats[id].isBlockedTiming.count);
      EXPECT_EQ(
          numCalls(id, OperatorMethod::kIsFinished) +
              numCalls(id, OperatorMethod::kNoMoreInput),
          operatorStats[id].finishTiming.count);
    }
  }

  // Checks that 'counter', which received the same callbacks as the recorder
  // 'counts' come from, agrees with it per (pipeline, operator, method).
  static void verifyCounter(
      const CountingOperatorCallListener& counter,
      const std::map<CallKey, CallCounts>& counts) {
    const auto sums = sumByOperatorMethod(counts);
    CallCounts total;
    for (const auto& [key, expected] : sums) {
      const auto [pipelineId, operatorId, method] = key;
      EXPECT_EQ(counter.counts(pipelineId, operatorId, method), expected)
          << "pipeline " << pipelineId << " operator " << operatorId << " "
          << operatorMethodName(method);
      total.numEnters += expected.numEnters;
      total.numExits += expected.numExits;
      total.numThrowingExits += expected.numThrowingExits;
    }
    // Nothing is counted for a key the recorder did not see.
    EXPECT_EQ(counter.totals(), total);
    EXPECT_GT(total.numEnters, 0);
  }

  std::mutex resultMutex_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  std::shared_ptr<ProbeControl> control_;
};

TEST_F(OperatorCallListenerTest, methodNames) {
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kInitialize), "initialize");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kIsBlocked), "isBlocked");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kNeedsInput), "needsInput");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kGetOutput), "getOutput");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kAddInput), "addInput");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kNoMoreInput), "noMoreInput");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kIsFinished), "isFinished");
  EXPECT_STREQ(operatorMethodName(OperatorMethod::kClose), "close");
  EXPECT_EQ(
      static_cast<int32_t>(OperatorMethod::kClose), kNumOperatorMethods - 1);

  // The Driver's own names for the methods are the same strings.
  EXPECT_STREQ(kOpMethodIsBlocked, "isBlocked");
  EXPECT_STREQ(kOpMethodNeedsInput, "needsInput");
  EXPECT_STREQ(kOpMethodGetOutput, "getOutput");
  EXPECT_STREQ(kOpMethodAddInput, "addInput");
  EXPECT_STREQ(kOpMethodNoMoreInput, "noMoreInput");
  EXPECT_STREQ(kOpMethodIsFinished, "isFinished");
  EXPECT_STREQ(kOpMethodClose, "close");
}

// A task without a listener, or with a null one, makes no callbacks and
// behaves like an observed one.
TEST_F(OperatorCallListenerTest, disabled) {
  for (const auto mode :
       {Task::ExecutionMode::kSerial, Task::ExecutionMode::kParallel}) {
    SCOPED_TRACE(Task::toName(mode));
    const auto plan = makePlan(mode);
    auto recorder = std::make_shared<RecordingListener>();

    std::map<int32_t, MethodCounts> observedCalls;
    {
      const auto run = runObserved(mode, plan, recorder);
      verifyResult(run);
      for (const auto& [driverId, report] : control_->reports()) {
        observedCalls[driverId] = report.numCalls;
      }
    }
    const auto numEvents = recorder->numEvents();
    EXPECT_GT(numEvents, 0);

    const std::vector<std::function<void(Task&)>> unlistened{
        nullptr,
        [](Task& task) { task.setOperatorCallListener(nullptr); },
        // A listener that is replaced before the task starts is not called.
        [&](Task& task) {
          task.setOperatorCallListener(recorder);
          task.setOperatorCallListener(nullptr);
        },
    };
    for (const auto& prepare : unlistened) {
      control_ = std::make_shared<ProbeControl>();
      const auto unlistenedPlan = makePlan(mode);
      const auto run = runTask(mode, unlistenedPlan, [&](Task& task) {
        if (prepare != nullptr) {
          prepare(task);
        }
        EXPECT_EQ(task.operatorCallListener(), nullptr);
      });
      verifyResult(run);
      EXPECT_EQ(recorder->numEvents(), numEvents);
      EXPECT_EQ(recorder.use_count(), 1);

      // The probes of each driver receive the same calls with and without a
      // listener.
      std::map<int32_t, MethodCounts> unlistenedCalls;
      for (const auto& [driverId, report] : control_->reports()) {
        unlistenedCalls[driverId] = report.numCalls;
      }
      EXPECT_EQ(unlistenedCalls, observedCalls);
    }
    control_ = std::make_shared<ProbeControl>();
  }
}

TEST_F(OperatorCallListenerTest, lateAttach) {
  auto recorder = std::make_shared<RecordingListener>();
  {
    SCOPED_TRACE("serial");
    const auto plan = makePlan(Task::ExecutionMode::kSerial);
    TaskRun run;
    auto task = makeTask(Task::ExecutionMode::kSerial, plan, run);
    // Serial tasks create their drivers up front. Attaching still works until
    // the first next().
    task->setOperatorCallListener(nullptr);
    const auto result = task->next();
    ASSERT_NE(result, nullptr);
    addResult(result, run);
    VELOX_ASSERT_THROW(
        task->setOperatorCallListener(recorder),
        "Operator call listener must be set before the task starts running");
    EXPECT_EQ(task->operatorCallListener(), nullptr);
    finishTask(task, run);
    verifyResult(run);
  }
  {
    SCOPED_TRACE("parallel");
    control_ = std::make_shared<ProbeControl>();
    const auto plan = makePlan(Task::ExecutionMode::kParallel);
    TaskRun run;
    auto task = makeTask(Task::ExecutionMode::kParallel, plan, run);
    task->start(kNumParallelDrivers);
    VELOX_ASSERT_THROW(
        task->setOperatorCallListener(recorder),
        "Operator call listener must be set before the task starts running");
    EXPECT_EQ(task->operatorCallListener(), nullptr);
    ASSERT_TRUE(waitForDriversToClose(*task));
    verifyResult(run);
  }
  TaskMonitor::waitForAllTasksDeleted();
  EXPECT_EQ(recorder->numEvents(), 0);
  EXPECT_EQ(recorder.use_count(), 1);
}

TEST_F(OperatorCallListenerTest, serial) {
  const auto mode = Task::ExecutionMode::kSerial;
  const auto plan = makePlan(mode);
  auto counter = std::make_shared<CountingOperatorCallListener>();
  auto recorder = std::make_shared<RecordingListener>(counter);

  const auto run = runObserved(mode, plan, recorder);
  verifyResult(run);
  ASSERT_EQ(run.numDrivers, 1);
  // The task is gone and has released the listener.
  EXPECT_EQ(recorder.use_count(), 1);

  const auto counts = recorder->verifyBalanced();
  EXPECT_EQ(numThrowingExits(counts), 0);
  verifyAgainstProbes(run, counts);
  verifyAgainstOperatorStats(run, counts);
  verifyCounter(*counter, counts);

  // Serial execution runs the single driver on the caller's thread.
  std::set<OperatorMethod> probeMethods;
  for (const auto& event : recorder->events()) {
    EXPECT_EQ(event.threadId, std::this_thread::get_id());
    EXPECT_EQ(event.taskId, run.taskId);
    EXPECT_EQ(event.pipelineId, 0);
    EXPECT_EQ(event.driverId, 0);
    EXPECT_EQ(event.splitGroupId, kUngroupedGroupId);
    if (event.operatorId == kSourceId) {
      EXPECT_EQ(event.operatorType, "BatchSource");
      EXPECT_EQ(event.planNodeId, "0");
    } else {
      ASSERT_EQ(event.operatorId, kProbeId);
      EXPECT_EQ(event.operatorType, "Probe");
      EXPECT_EQ(event.planNodeId, "1");
      probeMethods.insert(event.method);
    }
  }
  // The probe is the last operator of the pipeline and nothing precedes the
  // source, so between them they receive every method.
  EXPECT_THAT(
      probeMethods,
      testing::ElementsAre(
          OperatorMethod::kInitialize,
          OperatorMethod::kIsBlocked,
          OperatorMethod::kNeedsInput,
          OperatorMethod::kGetOutput,
          OperatorMethod::kAddInput,
          OperatorMethod::kNoMoreInput,
          OperatorMethod::kIsFinished,
          OperatorMethod::kClose));

  const auto report = control_->reports().at(0);
  EXPECT_EQ(report.numNonNullOutputs, kNumBatches);
  EXPECT_GT(report.numNullOutputs, 0);
  EXPECT_EQ(
      counts.at({run.taskId, 0, 0, kSourceId, OperatorMethod::kClose}).numExits,
      1);
}

TEST_F(OperatorCallListenerTest, parallel) {
  const auto mode = Task::ExecutionMode::kParallel;
  control_->rendezvous = true;
  const auto plan = makePlan(mode);
  auto counter = std::make_shared<CountingOperatorCallListener>();
  auto recorder = std::make_shared<RecordingListener>(counter);

  const auto run = runObserved(mode, plan, recorder);
  verifyResult(run);
  ASSERT_EQ(run.numDrivers, kNumParallelDrivers);
  EXPECT_EQ(recorder.use_count(), 1);

  // Two drivers were inside the probe at the same time, on different threads,
  // with different batches.
  const auto met = control_->met();
  ASSERT_GE(met.size(), 2) << "Drivers did not overlap";
  EXPECT_NE(met[0].driverId, met[1].driverId);
  EXPECT_NE(met[0].threadId, met[1].threadId);
  EXPECT_NE(met[0].firstValue, met[1].firstValue);

  // Each driver read its own partition.
  const auto reports = control_->reports();
  ASSERT_EQ(reports.size(), kNumParallelDrivers);
  std::multiset<int64_t> sums;
  std::multiset<int64_t> expectedSums;
  for (const auto& [driverId, report] : reports) {
    EXPECT_EQ(report.numRows, kNumBatches / kNumParallelDrivers * kBatchSize);
    EXPECT_EQ(report.numNonNullOutputs, kNumBatches / kNumParallelDrivers);
    EXPECT_GT(report.numNullOutputs, 0);
    sums.insert(report.sum);
    expectedSums.insert(partitionSum(mode, expectedSums.size()));
  }
  EXPECT_EQ(sums, expectedSums);

  const auto counts = recorder->verifyBalanced();
  EXPECT_EQ(numThrowingExits(counts), 0);
  verifyAgainstProbes(run, counts);
  verifyAgainstOperatorStats(run, counts);
  verifyCounter(*counter, counts);

  // Every driver reports its own id for each of its three operators, and the
  // enter and exit of a call come from the thread the driver was on.
  std::map<int32_t, std::set<int32_t>> operatorsByDriver;
  for (const auto& event : recorder->events()) {
    EXPECT_EQ(event.taskId, run.taskId);
    EXPECT_EQ(event.pipelineId, 0);
    operatorsByDriver[event.driverId].insert(event.operatorId);
    if (event.operatorId == kSinkId) {
      EXPECT_EQ(event.operatorType, "CallbackSink");
    }
  }
  ASSERT_EQ(operatorsByDriver.size(), kNumParallelDrivers);
  for (const auto& [driverId, operatorIds] : operatorsByDriver) {
    EXPECT_TRUE(reports.contains(driverId));
    EXPECT_THAT(
        operatorIds, testing::ElementsAre(kSourceId, kProbeId, kSinkId));
    for (const auto operatorId : operatorIds) {
      EXPECT_EQ(
          counts
              .at({run.taskId, 0, driverId, operatorId, OperatorMethod::kClose})
              .numExits,
          1);
    }
  }
}

// Drivers that are blocked off thread when the task is cancelled are closed by
// the cancelling thread.
TEST_F(OperatorCallListenerTest, closeByTask) {
  const auto mode = Task::ExecutionMode::kParallel;
  control_->blockDrivers = true;
  const auto plan = makePlan(mode);
  auto counter = std::make_shared<CountingOperatorCallListener>();
  auto recorder = std::make_shared<RecordingListener>(counter);

  TaskRun run;
  {
    auto task = makeTask(mode, plan, run);
    task->setOperatorCallListener(recorder);
    task->start(kNumParallelDrivers);

    // Wait for every driver to block and go off thread.
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    for (;;) {
      int32_t numOnThread{0};
      task->testingVisitDrivers(
          [&](Driver* driver) { numOnThread += driver->isOnThread() ? 1 : 0; });
      if (control_->numBlocked() == kNumParallelDrivers && numOnThread == 0) {
        break;
      }
      ASSERT_LT(std::chrono::steady_clock::now(), deadline)
          << "Drivers did not block";
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    task->requestCancel().wait();
    ASSERT_TRUE(waitForDriversToClose(*task));
    run.numDrivers = task->numTotalDrivers();
    control_->unblock();
  }
  TaskMonitor::waitForAllTasksDeleted();
  EXPECT_EQ(recorder.use_count(), 1);

  const auto counts = recorder->verifyBalanced();
  EXPECT_EQ(numThrowingExits(counts), 0);
  verifyAgainstProbes(run, counts);
  verifyCounter(*counter, counts);

  std::set<std::pair<int32_t, int32_t>> closedOperators;
  for (const auto& event : recorder->events()) {
    if (event.method == OperatorMethod::kClose) {
      EXPECT_EQ(event.threadId, std::this_thread::get_id());
      closedOperators.emplace(event.driverId, event.operatorId);
    } else {
      EXPECT_NE(event.threadId, std::this_thread::get_id());
    }
  }
  EXPECT_EQ(closedOperators.size(), kNumParallelDrivers * 3);
}

// A serial task creates its drivers up front, so one that is cancelled or
// failed before its first next() closes them from the terminating thread,
// without initializing their operators.
TEST_F(OperatorCallListenerTest, serialTerminatedBeforeFirstNext) {
  const auto mode = Task::ExecutionMode::kSerial;
  const std::vector<std::pair<std::string, std::function<void(Task&)>>>
      triggers{
          {"requestCancel", [](Task& task) { task.requestCancel().wait(); }},
          // The path Task::MemoryReclaimer::abort() takes.
          {"setError",
           [](Task& task) {
             task.setError(
                 std::make_exception_ptr(std::runtime_error("Aborted")));
           }},
      };
  for (const auto& [name, terminate] : triggers) {
    for (const bool attachFirst : {true, false}) {
      SCOPED_TRACE(fmt::format("{} attachFirst {}", name, attachFirst));
      control_ = std::make_shared<ProbeControl>();
      const auto plan = makePlan(mode);
      auto recorder = std::make_shared<RecordingListener>();

      TaskRun run;
      size_t numEventsAtClose{0};
      {
        auto task = makeTask(mode, plan, run);
        ASSERT_EQ(task->executionMode(), mode);
        if (attachFirst) {
          task->setOperatorCallListener(recorder);
        }
        terminate(*task);
        if (!attachFirst) {
          // Too late: the drivers are being closed or already are. The
          // listener is not registered.
          task->setOperatorCallListener(recorder);
          EXPECT_EQ(task->operatorCallListener(), nullptr);
          EXPECT_EQ(recorder.use_count(), 1);
        }
        ASSERT_TRUE(waitForDriversToClose(*task));
        numEventsAtClose = recorder->numEvents();
        run.numDrivers = task->numTotalDrivers();
      }
      TaskMonitor::waitForAllTasksDeleted();
      EXPECT_EQ(recorder.use_count(), 1);
      // Nothing arrives once the drivers have closed.
      EXPECT_EQ(recorder->numEvents(), numEventsAtClose);

      const auto counts = recorder->verifyBalanced();
      std::map<CallKey, CallCounts> expected;
      if (attachFirst) {
        // close() only, not thrown, for both operators of the one driver.
        expected[{run.taskId, 0, 0, kSourceId, OperatorMethod::kClose}] = {
            1, 1, 0};
        expected[{run.taskId, 0, 0, kProbeId, OperatorMethod::kClose}] = {
            1, 1, 0};
        verifyAgainstProbes(run, counts);
        for (const auto& event : recorder->events()) {
          EXPECT_EQ(event.threadId, std::this_thread::get_id());
        }
      }
      EXPECT_EQ(counts, expected);
    }
  }
}

class OperatorCallListenerThrowTest
    : public OperatorCallListenerTest,
      public testing::WithParamInterface<
          std::tuple<Task::ExecutionMode, OperatorMethod, bool>> {
 protected:
  Task::ExecutionMode mode() const {
    return std::get<0>(GetParam());
  }

  OperatorMethod method() const {
    return std::get<1>(GetParam());
  }

  bool throwVeloxError() const {
    return std::get<2>(GetParam());
  }

  core::PlanNodePtr makeThrowingPlan() {
    control_ = std::make_shared<ProbeControl>();
    control_->throwMethod = method();
    // Each driver initializes its probe once, so only the first call can be
    // relied on to happen.
    control_->throwAtCall = method() == OperatorMethod::kInitialize ? 0 : 3;
    control_->throwVeloxError = throwVeloxError();
    return makePlan(mode());
  }
};

// One operator call throws. The listener sees that call, and only that call,
// exit as thrown, every driver still balances, and the task fails with the
// error it fails with when unlistened.
TEST_P(OperatorCallListenerThrowTest, balancedAndUnchanged) {
  // The Driver wraps a std::exception thrown by any method but initialize().
  // It does not wrap a VeloxException.
  const std::string expectedError =
      throwVeloxError() || method() == OperatorMethod::kInitialize
      ? kInjectedError
      : fmt::format(
            "Operator::{} failed for [operator: Probe, plan node ID: 1]: {}",
            operatorMethodName(method()),
            kInjectedError);

  // Unobserved control.
  {
    const auto plan = makeThrowingPlan();
    const auto run = runTask(mode(), plan, nullptr);
    EXPECT_EQ(run.error, expectedError);
  }

  auto counter = std::make_shared<CountingOperatorCallListener>();
  auto recorder = std::make_shared<RecordingListener>(counter);
  {
    const auto plan = makeThrowingPlan();
    const auto run = runObserved(mode(), plan, recorder);
    EXPECT_EQ(run.error, expectedError);
    EXPECT_EQ(recorder.use_count(), 1);

    // All drivers have closed, including the ones cancelled by the failure.
    const auto counts = recorder->verifyBalanced();
    verifyAgainstProbes(run, counts);
    verifyCounter(*counter, counts);

    std::vector<RecordingListener::Event> thrown;
    std::set<int32_t> closedProbes;
    for (const auto& event : recorder->events()) {
      if (!event.isEnter && event.threw) {
        thrown.push_back(event);
      }
      if (!event.isEnter && event.method == OperatorMethod::kClose &&
          event.operatorId == kProbeId) {
        // close() runs while the failure unwinds the driver and does not
        // itself throw.
        EXPECT_FALSE(event.threw);
        closedProbes.insert(event.driverId);
      }
    }
    ASSERT_EQ(thrown.size(), 1);
    EXPECT_EQ(thrown[0].operatorId, kProbeId);
    EXPECT_EQ(thrown[0].operatorType, "Probe");
    EXPECT_EQ(thrown[0].method, method());
    EXPECT_EQ(thrown[0].taskId, run.taskId);
    EXPECT_EQ(closedProbes.size(), numDrivers(mode()));
    EXPECT_EQ(counter->counts(0, kProbeId, method()).numThrowingExits, 1);

    if (method() == OperatorMethod::kInitialize &&
        mode() == Task::ExecutionMode::kParallel) {
      // The sink follows the probe, so it is closed without having been
      // initialized. The source was initialized before the probe threw.
      const auto driverId = thrown[0].driverId;
      EXPECT_TRUE(counts.contains(
          {run.taskId, 0, driverId, kSourceId, OperatorMethod::kInitialize}));
      EXPECT_FALSE(counts.contains(
          {run.taskId, 0, driverId, kSinkId, OperatorMethod::kInitialize}));
      EXPECT_TRUE(counts.contains(
          {run.taskId, 0, driverId, kSinkId, OperatorMethod::kClose}));
    }
  }

  // A clean task run afterwards is not affected: unlistened, it does not call
  // the earlier listener; observed, it balances with no thrown exit.
  const auto numEvents = recorder->numEvents();
  {
    control_ = std::make_shared<ProbeControl>();
    const auto plan = makePlan(mode());
    verifyResult(runTask(mode(), plan, nullptr));
    EXPECT_EQ(recorder->numEvents(), numEvents);
  }
  {
    control_ = std::make_shared<ProbeControl>();
    const auto plan = makePlan(mode());
    auto cleanRecorder = std::make_shared<RecordingListener>();
    const auto run = runObserved(mode(), plan, cleanRecorder);
    verifyResult(run);
    const auto counts = cleanRecorder->verifyBalanced();
    EXPECT_EQ(numThrowingExits(counts), 0);
    verifyAgainstProbes(run, counts);
    EXPECT_EQ(recorder->numEvents(), numEvents);
    EXPECT_EQ(cleanRecorder.use_count(), 1);
  }
}

INSTANTIATE_TEST_SUITE_P(
    OperatorCallListenerTest,
    OperatorCallListenerThrowTest,
    testing::Combine(
        testing::Values(
            Task::ExecutionMode::kSerial,
            Task::ExecutionMode::kParallel),
        testing::Values(
            OperatorMethod::kInitialize,
            OperatorMethod::kAddInput,
            OperatorMethod::kGetOutput),
        testing::Bool()),
    [](const auto& info) {
      return fmt::format(
          "{}_{}_{}",
          std::get<0>(info.param) == Task::ExecutionMode::kSerial ? "serial"
                                                                  : "parallel",
          operatorMethodName(std::get<1>(info.param)),
          std::get<2>(info.param) ? "veloxError" : "stdError");
    });

// Calls outside of the tracked range are counted in the totals only.
TEST_F(OperatorCallListenerTest, countingListenerRange) {
  CountingOperatorCallListener counter(
      {.numShards = 2, .maxPipelines = 2, .maxOperators = 3});
  const auto call = [&](int32_t pipelineId,
                        int32_t driverId,
                        int32_t operatorId,
                        bool threw) {
    const OperatorCallInfo info{
        .taskId = "task",
        .splitGroupId = 0,
        .pipelineId = pipelineId,
        .driverId = driverId,
        .operatorId = operatorId,
        .planNodeId = "node",
        .operatorType = "Operator",
        .method = OperatorMethod::kGetOutput,
    };
    counter.onExit(info, counter.onEnter(info), threw);
  };

  // Drivers 0, 2 and 5 cover both shards.
  call(1, 0, 2, false);
  call(1, 2, 2, true);
  call(1, 5, 2, false);
  call(2, 0, 0, false);
  call(0, 1, 3, true);

  using Counts = CountingOperatorCallListener::Counts;
  EXPECT_EQ(
      counter.counts(1, 2, OperatorMethod::kGetOutput), (Counts{3, 3, 1}));
  EXPECT_EQ(counter.counts(1, 2, OperatorMethod::kAddInput), Counts{});
  EXPECT_EQ(counter.counts(2, 0, OperatorMethod::kGetOutput), Counts{});
  EXPECT_EQ(counter.counts(0, 3, OperatorMethod::kGetOutput), Counts{});
  EXPECT_EQ(counter.totals(), (Counts{5, 5, 2}));
}

} // namespace
} // namespace facebook::velox::exec::test
