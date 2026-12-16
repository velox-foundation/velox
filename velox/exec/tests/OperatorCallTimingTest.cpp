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

// Opt-in timing of the Driver's operator call path. The source builds unchanged
// with and without the operator call listener, so the same workload can be
// timed on a build that predates the listener ('none' mode only) and on a build
// that has it ('none', 'off' and 'counting' modes).

#include <chrono>
#include <iostream>
#include <mutex>

#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/BatchSourceNode.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#if __has_include("velox/exec/OperatorCallListener.h")
#include "velox/exec/OperatorCallListener.h"
#define VELOX_TEST_HAS_OPERATOR_CALL_LISTENER
#endif

DEFINE_bool(
    operator_call_timing,
    false,
    "Runs the OperatorCallTimingTest cases, which are skipped otherwise.");
DEFINE_string(
    operator_call_timing_mode,
    "none",
    "Listener attached to each timed task: 'none' never touches the listener "
    "API, 'off' sets a null listener, 'counting' sets a counting listener. "
    "Only 'none' is available on a build without the listener.");
DEFINE_int32(
    operator_call_timing_samples,
    10,
    "Number of timed samples per case.");
DEFINE_int32(
    operator_call_timing_queries_per_sample,
    20,
    "Number of complete queries timed in one sample.");
DEFINE_int32(
    operator_call_timing_warmup_queries,
    3,
    "Number of untimed queries run before the first sample.");
DEFINE_bool(
    operator_call_timing_calibrate,
    false,
    "Ignores --operator_call_timing_queries_per_sample and instead picks, per "
    "case, the smallest number of queries that takes at least "
    "--operator_call_timing_calibrate_min_ms. The printed "
    "'queries_per_sample' can then be passed to the runs to compare.");
DEFINE_int32(
    operator_call_timing_calibrate_min_ms,
    250,
    "Minimum duration of one sample targeted by the calibration.");

namespace facebook::velox::exec::test {
namespace {

constexpr int64_t kNumRows{1'048'576};
constexpr int64_t kExpectedFilteredRows{524'288};
constexpr int64_t kExpectedSum{274'877'906'944};
constexpr int32_t kNumParallelDrivers{4};

struct TimingParam {
  Task::ExecutionMode executionMode;
  int32_t batchSize;
};

class OperatorCallTimingTest : public OperatorTestBase,
                               public testing::WithParamInterface<TimingParam> {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    Operator::registerOperator(std::make_unique<BatchSourceTranslator>());
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    if (!FLAGS_operator_call_timing) {
      GTEST_SKIP() << "Pass --operator_call_timing to run.";
    }
    executor_ =
        std::make_unique<folly::CPUThreadPoolExecutor>(kNumParallelDrivers);
#ifdef VELOX_TEST_HAS_OPERATOR_CALL_LISTENER
    if (FLAGS_operator_call_timing_mode == "counting") {
      countingListener_ = std::make_shared<CountingOperatorCallListener>();
    } else {
      ASSERT_TRUE(
          FLAGS_operator_call_timing_mode == "none" ||
          FLAGS_operator_call_timing_mode == "off")
          << "Unknown mode: " << FLAGS_operator_call_timing_mode;
    }
#else
    ASSERT_EQ(FLAGS_operator_call_timing_mode, "none")
        << "This build has no operator call listener.";
#endif
  }

  void TearDown() override {
    // Frees the input batches before the pool they come from.
    source_.reset();
    executor_.reset();
    OperatorTestBase::TearDown();
  }

  bool isSerial() const {
    return GetParam().executionMode == Task::ExecutionMode::kSerial;
  }

  int32_t numDrivers() const {
    return isSerial() ? 1 : kNumParallelDrivers;
  }

  // Builds the plan over 'kNumRows' consecutive integers starting at 0, cut
  // into batches of the parameter's size and dealt round-robin to the drivers.
  core::PlanNodePtr makePlan() {
    const auto batchSize = GetParam().batchSize;
    std::vector<std::vector<RowVectorPtr>> partitions(numDrivers());
    int32_t numBatches{0};
    for (int64_t start = 0; start < kNumRows; start += batchSize) {
      partitions[numBatches++ % partitions.size()].push_back(
          makeRowVector({makeFlatVector<int64_t>(
              batchSize, [start](auto row) { return start + row; })}));
    }
    return PlanBuilder()
        .addNode([&](std::string id, core::PlanNodePtr /* input */) {
          source_ = std::make_shared<BatchSourceNode>(
              id, ROW("c0", BIGINT()), std::move(partitions));
          return source_;
        })
        .filter("c0 % 2 = 0")
        .project({"c0 + 1 AS c1"})
        .partialAggregation({}, {"sum(c1)"})
        .planNode();
  }

  // Attaches the listener selected by --operator_call_timing_mode. Runs before
  // the timed region.
  void attachListener(Task& task) {
#ifdef VELOX_TEST_HAS_OPERATOR_CALL_LISTENER
    if (FLAGS_operator_call_timing_mode == "off") {
      task.setOperatorCallListener(nullptr);
    } else if (FLAGS_operator_call_timing_mode == "counting") {
      task.setOperatorCallListener(countingListener_);
    }
#endif
  }

  // Runs one query and returns the nanoseconds from the start of task execution
  // until the result is drained and every driver has closed. Checks the result
  // and records the input each driver read in 'lastInputs_' outside of the
  // timed region.
  uint64_t runQuery(const core::PlanNodePtr& plan) {
    source_->inputLog().take();

    static std::atomic_int32_t nextTaskId{0};
    const auto taskId = fmt::format("operator-call-timing-{}", nextTaskId++);

    // Declared before 'results' so that the results, which are allocated from
    // the task's pools, are freed before the task.
    std::shared_ptr<Task> task;
    std::mutex resultsMutex;
    std::vector<RowVectorPtr> results;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;

    if (isSerial()) {
      task = Task::create(
          taskId,
          core::PlanFragment{plan},
          0,
          core::QueryCtx::create(),
          Task::ExecutionMode::kSerial,
          Consumer{});
      attachListener(*task);

      start = std::chrono::steady_clock::now();
      while (auto result = task->next()) {
        results.push_back(std::move(result));
      }
      end = std::chrono::steady_clock::now();
    } else {
      task = Task::create(
          taskId,
          core::PlanFragment{plan},
          0,
          core::QueryCtx::create(executor_.get()),
          Task::ExecutionMode::kParallel,
          [&](RowVectorPtr result, bool /* drained */, ContinueFuture*) {
            if (result != nullptr) {
              std::lock_guard<std::mutex> l(resultsMutex);
              results.push_back(std::move(result));
            }
            return BlockingReason::kNotBlocked;
          });
      attachListener(*task);

      start = std::chrono::steady_clock::now();
      task->start(kNumParallelDrivers);
      task->allDriversClosedFuture().wait();
      end = std::chrono::steady_clock::now();
    }

    EXPECT_EQ(task->executionMode(), GetParam().executionMode);
    EXPECT_TRUE(task->isFinished()) << task->errorMessage();
    EXPECT_EQ(task->numTotalDrivers(), numDrivers());

    int64_t sum{0};
    for (const auto& result : results) {
      const auto* sums = result->childAt(0)->asFlatVector<int64_t>();
      for (auto row = 0; row < result->size(); ++row) {
        sum += sums->valueAt(row);
      }
    }
    EXPECT_EQ(sum, kExpectedSum);

    lastInputs_ = source_->inputLog().take();
    EXPECT_EQ(lastInputs_.size(), numDrivers());
    uint64_t numInputRows{0};
    for (const auto& input : lastInputs_) {
      EXPECT_GT(input.numBatches, 0) << "Driver " << input.driverId;
      numInputRows += input.numRows;
    }
    EXPECT_EQ(numInputRows, kNumRows);

    // The filter and the projection run as one FilterProject operator, which
    // follows the source.
    const auto taskStats = task->taskStats();
    EXPECT_EQ(
        taskStats.pipelineStats.at(0).operatorStats.at(1).outputPositions,
        kExpectedFilteredRows);

    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
        .count();
  }

  // Runs 'numQueries' queries and returns the sum of their times.
  uint64_t runSample(const core::PlanNodePtr& plan, int32_t numQueries) {
    uint64_t nanos{0};
    for (auto i = 0; i < numQueries; ++i) {
      nanos += runQuery(plan);
    }
    return nanos;
  }

  // Returns the smallest number of queries found to take at least
  // --operator_call_timing_calibrate_min_ms.
  int32_t calibrateQueriesPerSample(const core::PlanNodePtr& plan) {
    const uint64_t minNanos =
        FLAGS_operator_call_timing_calibrate_min_ms * 1'000'000ULL;
    int32_t numQueries{1};
    for (;;) {
      const auto nanos = runSample(plan, numQueries);
      if (nanos >= minNanos || HasFailure()) {
        return numQueries;
      }
      // Scale to the target and add a query so that a sample that falls just
      // short does not repeat with the same count.
      numQueries = std::max<int64_t>(
          numQueries + 1, numQueries * minNanos / std::max<uint64_t>(nanos, 1));
    }
  }

  std::shared_ptr<const BatchSourceNode> source_;
  std::vector<DriverInput> lastInputs_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
#ifdef VELOX_TEST_HAS_OPERATOR_CALL_LISTENER
  std::shared_ptr<CountingOperatorCallListener> countingListener_;
#endif
};

TEST_P(OperatorCallTimingTest, filterProjectAggregate) {
  const auto plan = makePlan();

  for (auto i = 0; i < FLAGS_operator_call_timing_warmup_queries; ++i) {
    runQuery(plan);
  }

  const auto queriesPerSample = FLAGS_operator_call_timing_calibrate
      ? calibrateQueriesPerSample(plan)
      : FLAGS_operator_call_timing_queries_per_sample;

  std::vector<uint64_t> sampleNanos;
  for (auto sample = 0; sample < FLAGS_operator_call_timing_samples; ++sample) {
    sampleNanos.push_back(runSample(plan, queriesPerSample));
  }

  int64_t numObservedCalls{-1};
#ifdef VELOX_TEST_HAS_OPERATOR_CALL_LISTENER
  if (countingListener_ != nullptr) {
    const auto totals = countingListener_->totals();
    EXPECT_EQ(totals.numEnters, totals.numExits);
    EXPECT_EQ(totals.numThrowingExits, 0);
    numObservedCalls = totals.numEnters;
  }
#endif

  std::cout << "OPERATOR_CALL_TIMING mode=" << FLAGS_operator_call_timing_mode
            << " execution=" << (isSerial() ? "serial" : "parallel")
            << " batch_size=" << GetParam().batchSize
            << " drivers=" << numDrivers()
            << " executor_threads=" << (isSerial() ? 0 : kNumParallelDrivers)
            << " input_rows=" << kNumRows
            << " filtered_rows=" << kExpectedFilteredRows
            << " sum=" << kExpectedSum
            << " result=" << (HasFailure() ? "FAILED" : "OK")
            << " warmup_queries=" << FLAGS_operator_call_timing_warmup_queries
            << " calibrated=" << FLAGS_operator_call_timing_calibrate
            << " queries_per_sample=" << queriesPerSample
            << " observed_calls=" << numObservedCalls
            << " driver:batches:rows=";
  for (auto i = 0; i < lastInputs_.size(); ++i) {
    const auto& input = lastInputs_[i];
    std::cout << (i == 0 ? "" : ",") << input.driverId << ":"
              << input.numBatches << ":" << input.numRows;
  }
  std::cout << " sample_nanos=";
  for (auto i = 0; i < sampleNanos.size(); ++i) {
    std::cout << (i == 0 ? "" : ",") << sampleNanos[i];
  }
  std::cout << std::endl;
}

INSTANTIATE_TEST_SUITE_P(
    OperatorCallTimingTest,
    OperatorCallTimingTest,
    testing::Values(
        TimingParam{Task::ExecutionMode::kSerial, 64},
        TimingParam{Task::ExecutionMode::kSerial, 1'024},
        TimingParam{Task::ExecutionMode::kParallel, 64},
        TimingParam{Task::ExecutionMode::kParallel, 1'024}),
    [](const testing::TestParamInfo<TimingParam>& info) {
      return fmt::format(
          "{}_batch{}",
          info.param.executionMode == Task::ExecutionMode::kSerial ? "serial"
                                                                   : "parallel",
          info.param.batchSize);
    });

} // namespace
} // namespace facebook::velox::exec::test
