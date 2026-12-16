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

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::exec {
namespace {

void add(
    CountingOperatorCallListener::Counts& counts,
    uint64_t numEnters,
    uint64_t numExits,
    uint64_t numThrowingExits) {
  counts.numEnters += numEnters;
  counts.numExits += numExits;
  counts.numThrowingExits += numThrowingExits;
}

} // namespace

CountingOperatorCallListener::CountingOperatorCallListener()
    : CountingOperatorCallListener(Options{}) {}

CountingOperatorCallListener::CountingOperatorCallListener(
    const Options& options)
    : options_{options},
      numCellsPerShard_{
          static_cast<size_t>(options.maxPipelines) * options.maxOperators *
              kNumOperatorMethods +
          1} {
  VELOX_CHECK_GT(options_.numShards, 0);
  VELOX_CHECK_GT(options_.maxPipelines, 0);
  VELOX_CHECK_GT(options_.maxOperators, 0);
  shards_.reserve(options_.numShards);
  for (auto i = 0; i < options_.numShards; ++i) {
    shards_.push_back(std::make_unique<Cell[]>(numCellsPerShard_));
  }
}

size_t CountingOperatorCallListener::cellIndex(
    int32_t pipelineId,
    int32_t operatorId,
    OperatorMethod method) const {
  if (pipelineId < 0 || pipelineId >= options_.maxPipelines || operatorId < 0 ||
      operatorId >= options_.maxOperators) {
    return numCellsPerShard_ - 1;
  }
  return (static_cast<size_t>(pipelineId) * options_.maxOperators +
          operatorId) *
      kNumOperatorMethods +
      static_cast<size_t>(method);
}

uint64_t CountingOperatorCallListener::onEnter(
    const OperatorCallInfo& info) noexcept {
  auto& cell = shards_[info.driverId % shards_.size()][cellIndex(
      info.pipelineId, info.operatorId, info.method)];
  cell.numEnters.fetch_add(1, std::memory_order_relaxed);
  // The cell is the per-call state: onExit() updates it without locating it
  // again.
  return reinterpret_cast<uint64_t>(&cell);
}

void CountingOperatorCallListener::onExit(
    const OperatorCallInfo& /* info */,
    uint64_t token,
    bool threw) noexcept {
  auto* cell = reinterpret_cast<Cell*>(token);
  cell->numExits.fetch_add(1, std::memory_order_relaxed);
  if (threw) {
    cell->numThrowingExits.fetch_add(1, std::memory_order_relaxed);
  }
}

CountingOperatorCallListener::Counts CountingOperatorCallListener::counts(
    int32_t pipelineId,
    int32_t operatorId,
    OperatorMethod method) const {
  Counts counts;
  const auto index = cellIndex(pipelineId, operatorId, method);
  if (index == numCellsPerShard_ - 1) {
    return counts;
  }
  for (const auto& shard : shards_) {
    const auto& cell = shard[index];
    add(counts,
        cell.numEnters.load(std::memory_order_relaxed),
        cell.numExits.load(std::memory_order_relaxed),
        cell.numThrowingExits.load(std::memory_order_relaxed));
  }
  return counts;
}

CountingOperatorCallListener::Counts CountingOperatorCallListener::totals()
    const {
  Counts counts;
  for (const auto& shard : shards_) {
    for (size_t i = 0; i < numCellsPerShard_; ++i) {
      const auto& cell = shard[i];
      add(counts,
          cell.numEnters.load(std::memory_order_relaxed),
          cell.numExits.load(std::memory_order_relaxed),
          cell.numThrowingExits.load(std::memory_order_relaxed));
    }
  }
  return counts;
}

} // namespace facebook::velox::exec
