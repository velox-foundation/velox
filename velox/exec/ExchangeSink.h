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

#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include <folly/container/F14Map.h>
#include <folly/io/IOBuf.h>
#include <string_view>

#include "velox/common/memory/MemoryPool.h"
#include "velox/core/PlanNode.h"

namespace facebook::velox::exec {

/// Writes partitioned data to a durable exchange backend.
class ExchangeSink {
 public:
  /// The data the sink committed to one partition. A sink writes the output
  /// of one producer task and commits it once.
  struct CommittedPartition {
    /// Backend-specific location of the task's data in the partition, such as
    /// a shuffle service id or a file.
    std::string location;

    /// Size the sink stored after compression; std::nullopt when the sink
    /// does not report it.
    std::optional<int64_t> compressedBytes;
  };

  /// Creates the sink of task 'taskId' for 'output', which names the shuffle.
  /// The sink writes 'numPartitions' partitions. 'transportOptions' configure
  /// it; see core::PlanFragment::outputTransportOptions.
  using Factory = std::function<std::shared_ptr<ExchangeSink>(
      const core::PartitionedOutputNode& output,
      int32_t numPartitions,
      const std::string& taskId,
      const std::string& transportOptions,
      velox::memory::MemoryPool* pool)>;

  virtual ~ExchangeSink() = default;

  /// Appends serialized data to a partition. Calls for different partitions
  /// may run concurrently; calls for one partition are serialized.
  virtual void append(int32_t partition, std::string_view data) = 0;

  /// Appends a serialized IOBuf chain to a partition. The default
  /// implementation coalesces the chain and delegates to the string-view
  /// overload.
  virtual void append(int32_t partition, std::unique_ptr<folly::IOBuf> data);

  /// Appends an ordered batch of independently serialized buffers. The
  /// default implementation chains the buffers and delegates to append().
  virtual void appendBatch(
      int32_t partition,
      std::deque<std::unique_ptr<folly::IOBuf>> data);

  /// Commits output and returns the data committed to each partition, by
  /// partition. A partition with no data has no entry.
  virtual folly::F14FastMap<int32_t, CommittedPartition> finish() = 0;

  /// Aborts output and releases uncommitted backend resources.
  virtual void abort() = 0;

  /// Returns backend-specific runtime counters.
  virtual folly::F14FastMap<std::string, int64_t> stats() const = 0;
};

} // namespace facebook::velox::exec
