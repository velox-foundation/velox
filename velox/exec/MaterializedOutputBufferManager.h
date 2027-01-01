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

#include <mutex>
#include <unordered_map>

#include "velox/exec/MaterializedOutputBuffer.h"
#include "velox/exec/OutputBufferManager.h"
#include "velox/exec/OutputTransportRegistry.h"

namespace facebook::velox::exec {

/// Controls operator-local serialization batching before RowGroups are
/// emitted to individual destinations.
struct MaterializedOutputBatchConfig {
  int64_t minOutputBatchBytes{1L << 20};
  int64_t maxOutputBatchBytes{16L << 20};
  int64_t estimatedRowBytes{1'024};
};

/// Owns materialized output buffers for all tasks using one exchange transport.
/// A broadcast or an arbitrary output writes one partition, 0. Every consumer
/// of a broadcast reads all of it; the application divides an arbitrary
/// output's partition among its consumers. See numPartitions().
///
/// The manager keeps the committed output of a task that has ended until
/// removeOutputs() or until the manager is destroyed. An application installs
/// one manager per query, on its QueryCtx (see OutputTransportRegistry), and
/// removes the outputs of a task once it no longer reads them, such as when it
/// frees a fixed point iteration's files.
class MaterializedOutputBufferManager final
    : public velox::exec::OutputBufferManager,
      public std::enable_shared_from_this<MaterializedOutputBufferManager> {
 public:
  MaterializedOutputBufferManager(
      ExchangeSink::Factory sinkFactory,
      int64_t maxBufferedBytes,
      MaterializedOutputBatchConfig outputBatchConfig = {});

  /// Returns the configured serialization batch size for a destination count.
  int64_t outputBatchSizeBytes(int32_t numDestinations) const;

  /// Returns the number of partitions 'output' writes: 1 for a broadcast or an
  /// arbitrary output, else the output's partition count.
  static int32_t numPartitions(const core::PartitionedOutputNode& output) {
    return output.isPartitioned() ? output.numPartitions() : 1;
  }

  /// Returns the partition of 'output' that consumer task 'consumer' reads: 0
  /// for a broadcast or an arbitrary output, else 'consumer'.
  static int32_t consumerPartition(
      const core::PartitionedOutputNode& output,
      int32_t consumer) {
    return output.isPartitioned() ? consumer : 0;
  }

  /// Returns the task buffer used by its materialized output operators.
  std::shared_ptr<MaterializedOutputBuffer> buffer(
      const std::string& taskId) const;

  /// Returns the committed output of 'taskId' once its output has committed.
  /// Returns std::nullopt before that, for a task that ended without
  /// committing, and for a task this manager does not know. A partition with
  /// no rows has no entry, so a committed task with no rows returns an empty
  /// map.
  std::optional<
      folly::F14FastMap<int32_t, MaterializedOutputBuffer::PartitionOutput>>
  committedOutput(const std::string& taskId) const;

  /// Forgets the committed output of 'taskId', whose output the application
  /// no longer reads. committedOutput() returns std::nullopt for it after
  /// that. May be called before the manager removes the task, which can
  /// happen after the task completes: the manager then forgets the output as
  /// it removes the task.
  void removeOutputs(const std::string& taskId);

  /// Creates the Velox transport entry paired with this manager.
  std::shared_ptr<velox::exec::OutputTransportEntry> transportEntry();

  void initializeTask(
      std::shared_ptr<velox::exec::Task> task,
      velox::core::PartitionedOutputNode::Kind kind,
      int numDestinations,
      int numDrivers,
      const std::string& transportOptions) override;

  bool updateOutputBuffers(
      const std::string& taskId,
      int numDestinations,
      bool noMoreBuffers) override;

  bool updateNumDrivers(const std::string& taskId, uint32_t newNumDrivers)
      override;

  void removeTask(const std::string& taskId) override;

  std::optional<velox::exec::OutputBufferStats> stats(
      const std::string& taskId) override;

  std::optional<double> getUtilization(const std::string& taskId) override;

  /// Reported only in task statistics; not used by scaled TableWriter
  /// scheduling.
  std::optional<bool> isOverutilized(const std::string& taskId) override;

  std::string toString(const std::string& taskId) override;

 private:
  struct TaskBuffer {
    std::shared_ptr<MaterializedOutputBuffer> buffer;
    std::shared_ptr<velox::memory::MemoryPool> sinkPool;
    int64_t maxBufferedBytes;
    // The kind of the task's output.
    core::PartitionedOutputNode::Kind kind;
    // Whether removeOutputs() was called before the task was removed, so that
    // removeTask() does not keep its locations.
    bool outputsRemoved{false};
  };

  mutable std::mutex mutex_;
  const ExchangeSink::Factory sinkFactory_;
  const int64_t maxBufferedBytes_;
  const MaterializedOutputBatchConfig outputBatchConfig_;
  std::unordered_map<std::string, TaskBuffer> buffers_;
  // The committed output of each removed task whose outputs have not been
  // removed; std::nullopt for a task removed without committing.
  std::unordered_map<
      std::string,
      std::optional<folly::F14FastMap<
          int32_t,
          MaterializedOutputBuffer::PartitionOutput>>>
      completedOutputs_;
};

} // namespace facebook::velox::exec
