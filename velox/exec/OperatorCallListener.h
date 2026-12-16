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

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace facebook::velox::exec {

/// Operator methods the Driver calls and reports to an OperatorCallListener,
/// in the order of an operator's life. The values are stable, so they can
/// index arrays and be persisted.
enum class OperatorMethod : uint8_t {
  kInitialize = 0,
  kIsBlocked = 1,
  kNeedsInput = 2,
  kGetOutput = 3,
  kAddInput = 4,
  kNoMoreInput = 5,
  kIsFinished = 6,
  kClose = 7,
};

/// Number of OperatorMethod values.
inline constexpr int32_t kNumOperatorMethods{8};

/// Returns the name of 'method' as it appears in OpCallStatus and in the
/// errors the Driver raises for a failed operator call.
constexpr const char* operatorMethodName(OperatorMethod method) {
  switch (method) {
    case OperatorMethod::kInitialize:
      return "initialize";
    case OperatorMethod::kIsBlocked:
      return "isBlocked";
    case OperatorMethod::kNeedsInput:
      return "needsInput";
    case OperatorMethod::kGetOutput:
      return "getOutput";
    case OperatorMethod::kAddInput:
      return "addInput";
    case OperatorMethod::kNoMoreInput:
      return "noMoreInput";
    case OperatorMethod::kIsFinished:
      return "isFinished";
    case OperatorMethod::kClose:
      return "close";
  }
  return "";
}

/// Identifies one operator call. Within a task, a driver is identified by
/// (splitGroupId, pipelineId, driverId) and an operator instance by the driver
/// and 'operatorId'. The string views point into the Task and the Operator and
/// are valid only for the duration of the callback, so a listener that keeps
/// them must copy them.
struct OperatorCallInfo {
  /// Id of the task the operator runs in.
  std::string_view taskId;
  /// Split group of the driver, kUngroupedGroupId for ungrouped execution.
  uint32_t splitGroupId;
  /// Pipeline of the driver within the task.
  int32_t pipelineId;
  /// DriverCtx::driverId. Starts from zero in every pipeline, so it identifies
  /// a driver only together with 'pipelineId' and 'splitGroupId'.
  int32_t driverId;
  /// Operator::operatorId(), the id OperatorStats are reported under. Unique
  /// within the pipeline.
  int32_t operatorId;
  /// Id of the plan node the operator was created from.
  std::string_view planNodeId;
  /// Operator::operatorType(), for example "FilterProject".
  std::string_view operatorType;
  /// The method being called.
  OperatorMethod method;
};

/// Listens to the operator calls the drivers of a Task make: initialize,
/// isBlocked, needsInput, getOutput, addInput, noMoreInput, isFinished and
/// close. Attach with Task::setOperatorCallListener(). A task without a
/// listener pays two predictable branches per operator call.
///
/// Not reported: calls made by anything other than the Driver's run loop and
/// its close, namely memory reclaim, spill and abort driven by the memory
/// arbitrator, Operator::traceInput(), operator construction and destruction,
/// operators that another operator calls directly, and the sub-tasks a
/// fixed-point loop creates, which are separate tasks without the listener.
/// Also not reported is an initialize() that a DriverAdapter runs when the
/// driver is created, in either execution mode: the Task creates drivers
/// under its mutex, and a listener is never called under that mutex.
///
/// Balance: every onEnter() is followed by exactly one onExit() for the same
/// call, on the same thread, including when the operator throws.
///
/// Threading: the callbacks run synchronously on the thread that makes the
/// operator call. Different drivers call concurrently, so implementations must
/// be thread-safe. The calls of one driver never overlap, but they can come
/// from different threads over time, and close() comes from the thread that
/// terminates the task if the driver is off thread at that point. On one
/// thread the calls nest strictly: an operator that runs another task inline
/// produces enter and exit pairs inside its own.
///
/// An operator's close() can be reported without an initialize(). The task
/// closes a driver that never ran without initializing its operators. If an
/// operator's initialize() throws, the operators after it in the driver are
/// closed without having been initialized. And an initialize() run by a
/// DriverAdapter is not reported.
///
/// Lifetime: the Task shares ownership of the listener until the Task is
/// destroyed. The last callback for a task is made before
/// Task::allDriversClosedFuture() is realized, which can be well after the
/// task completes, since drivers that are on thread or paused at that point
/// close later. Wait for that future, or for the task's deletion, before
/// reading what a listener collected. A listener must not hold a
/// std::shared_ptr<Task>, which would form a cycle. The engine never runs a
/// listener callback or a listener's destructor while holding the Task's
/// mutex.
///
/// Restrictions: the callbacks run on the hot path of every driver of the task
/// and must be cheap, must not block and must not call into the Task, the
/// Driver or the Operator. A listener must take the identity of the call from
/// OperatorCallInfo only: when a task closes a driver from another thread, the
/// thread's driver context is not that of the closed driver, and close() runs
/// without a runtime stat writer, so addThreadLocalRuntimeStat() must not be
/// used. The callbacks are noexcept so that a listener cannot change how an
/// operator's exception propagates: an exception escaping a callback
/// terminates the process.
///
/// Accounting: for isBlocked, getOutput, addInput, noMoreInput and isFinished
/// the callbacks run inside the timer the Driver keeps OperatorStats with, so
/// the time a listener spends is charged to the operator it is called for.
/// The addInput that resumes a driver blocked on tracing is the exception and
/// is not timed. OperatorStats has no time for needsInput, initialize and
/// close, with or without a listener. All of these except initialize and close
/// also run inside OpCallStatus, so listener time counts towards the duration
/// of the call reported for stuck-call detection.
class OperatorCallListener {
 public:
  virtual ~OperatorCallListener() = default;

  /// Called right before the operator method. The Driver treats the returned
  /// token as opaque, reserves no value and passes it unchanged to the
  /// matching onExit() on the same thread. It lets an implementation carry
  /// per-call state, such as a counter reading taken at entry, without a
  /// thread-local or a lookup. An implementation that needs more than 64 bits
  /// returns an index into frames it owns.
  virtual uint64_t onEnter(const OperatorCallInfo& info) noexcept = 0;

  /// Called right after the operator method, with the same 'info' as the
  /// matching onEnter() and the 'token' it returned. 'threw' is true if the
  /// method exited with an exception. A close() made while another operator's
  /// exception unwinds the driver reports false unless close() itself throws.
  virtual void
  onExit(const OperatorCallInfo& info, uint64_t token, bool threw) noexcept = 0;
};

/// Counts enters, exits and throwing exits per (pipeline, operator, method).
/// Takes no lock, reads no clock and allocates only in the constructor, so it
/// measures the cost of listening itself and is a template for listeners that
/// sample hardware counters.
///
/// The counters are sharded by driver id so that the drivers of a pipeline
/// running in parallel update different cache lines. A shard is not exclusive
/// to a driver: driver ids repeat across pipelines, split groups and tasks,
/// and wrap around the number of shards. Sharing a shard is correct, since the
/// counters are atomic, but can contend. Read the counts after
/// Task::allDriversClosedFuture() of the listened tasks; a read concurrent
/// with callbacks sees a partial sum.
class CountingOperatorCallListener final : public OperatorCallListener {
 public:
  /// Sizes of the counter arrays, which are fixed at construction.
  struct Options {
    /// Number of counter shards. Drivers whose ids are equal modulo this share
    /// a shard.
    int32_t numShards{16};
    /// Calls with a pipeline id at or above this are counted only in totals().
    int32_t maxPipelines{16};
    /// Calls with an operator id at or above this are counted only in totals().
    int32_t maxOperators{16};
  };

  /// Number of callbacks received.
  struct Counts {
    /// onEnter() calls.
    uint64_t numEnters{0};
    /// onExit() calls.
    uint64_t numExits{0};
    /// Exits with 'threw' set. Included in 'numExits'.
    uint64_t numThrowingExits{0};

    bool operator==(const Counts& other) const = default;
  };

  /// Uses the default Options.
  CountingOperatorCallListener();

  explicit CountingOperatorCallListener(const Options& options);

  uint64_t onEnter(const OperatorCallInfo& info) noexcept override;

  void onExit(const OperatorCallInfo& info, uint64_t token, bool threw) noexcept
      override;

  /// Returns the counts for one operator method summed over all drivers and
  /// tasks, or zeros if the ids are outside of the tracked range.
  Counts counts(int32_t pipelineId, int32_t operatorId, OperatorMethod method)
      const;

  /// Returns the counts summed over all calls, including the calls outside of
  /// the tracked range.
  Counts totals() const;

 private:
  // Counters of one (pipeline, operator, method) in one shard.
  struct Cell {
    std::atomic_uint64_t numEnters{0};
    std::atomic_uint64_t numExits{0};
    std::atomic_uint64_t numThrowingExits{0};
  };

  // Returns the index within a shard of the cell for the call, or
  // 'numCellsPerShard_ - 1', the shared overflow cell, if the ids are outside
  // of the tracked range.
  size_t cellIndex(
      int32_t pipelineId,
      int32_t operatorId,
      OperatorMethod method) const;

  const Options options_;
  // One cell per tracked (pipeline, operator, method) plus the overflow cell.
  const size_t numCellsPerShard_;
  // One separately allocated array per shard, to keep shards on different
  // cache lines.
  std::vector<std::unique_ptr<Cell[]>> shards_;
};

} // namespace facebook::velox::exec
