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
#include "velox/exec/NestedLoopJoinBuild.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/Task.h"

#include <iterator>

namespace facebook::velox::exec {
namespace {
const SpillPartitionId kNestedLoopJoinSpillPartitionId{0};
} // namespace

NestedLoopJoinBuild::NestedLoopJoinBuild(
    int32_t operatorId,
    DriverCtx* driverCtx,
    std::shared_ptr<const core::NestedLoopJoinNode> joinNode)
    : Operator(
          driverCtx,
          nullptr,
          operatorId,
          joinNode->id(),
          OperatorType::kNestedLoopJoinBuild,
          joinNode->canSpill(driverCtx->queryConfig())
              ? driverCtx->makeSpillConfig(
                    operatorId,
                    OperatorType::kNestedLoopJoinBuild)
              : std::nullopt),
      buildType_(joinNode->sources()[1]->outputType()) {}

void NestedLoopJoinBuild::addInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  {
    Operator::ReclaimableSectionGuard guard(this);
    input->loadedVector();
    if (canSpill() && spiller_ == nullptr) {
      // Charge retained input to the build pool so arbitration can reclaim it.
      input = BaseVector::copy<RowVector>(*input, pool());
    }
  }
  // Copying input may have triggered reclamation and started spilling.
  if (spiller_ != nullptr) {
    spiller_->spill(kNestedLoopJoinSpillPartitionId, input);
    return;
  }
  dataVectors_.emplace_back(std::move(input));
}

BlockingReason NestedLoopJoinBuild::isBlocked(ContinueFuture* future) {
  if (!future_.valid()) {
    return BlockingReason::kNotBlocked;
  }
  *future = std::move(future_);
  return BlockingReason::kWaitForJoinBuild;
}

std::vector<RowVectorPtr> NestedLoopJoinBuild::mergeDataVectors() {
  const auto maxBatchRows =
      operatorCtx_->task()->queryCtx()->queryConfig().maxOutputBatchRows();
  std::vector<RowVectorPtr> merged;
  for (size_t i = 0; i < dataVectors_.size();) {
    int64_t batchSize = dataVectors_[i]->size();
    auto j = i + 1;
    while (j < dataVectors_.size() &&
           batchSize + dataVectors_[j]->size() <= maxBatchRows) {
      batchSize += dataVectors_[j++]->size();
    }
    if (j == i + 1) {
      merged.push_back(std::move(dataVectors_[i++]));
      continue;
    }
    // Coalescing reduces the number of batches visited per probe row. Skip
    // this optimization if the next batch would exceed the memory budget.
    if (canSpill()) {
      uint64_t bytes{0};
      for (auto k = i; k < j; ++k) {
        bytes += dataVectors_[k]->retainedSize();
      }
      if (pool()->availableReservation() < bytes &&
          !pool()->maybeReserve(bytes)) {
        merged.insert(
            merged.end(),
            std::make_move_iterator(dataVectors_.begin() + i),
            std::make_move_iterator(dataVectors_.end()));
        break;
      }
    }
    auto batch = BaseVector::create<RowVector>(
        dataVectors_[i]->type(), batchSize, pool());
    vector_size_t offset{0};
    while (i < j) {
      auto source = std::move(dataVectors_[i++]);
      batch->copy(source.get(), offset, 0, source->size());
      offset += source->size();
    }
    merged.push_back(std::move(batch));
  }
  dataVectors_.clear();
  pool()->release();
  return merged;
}

void NestedLoopJoinBuild::spillBufferedVectors() {
  if (dataVectors_.empty()) {
    return;
  }
  if (spiller_ == nullptr) {
    spiller_ = std::make_unique<NoRowContainerSpiller>(
        buildType_,
        std::nullopt,
        HashBitRange{},
        spillConfig(),
        spillStats_.get());
  }
  for (const auto& vector : dataVectors_) {
    spiller_->spill(kNestedLoopJoinSpillPartitionId, vector);
  }
  dataVectors_.clear();
  pool()->release();
}

void NestedLoopJoinBuild::reclaim(
    uint64_t /*targetBytes*/,
    memory::MemoryReclaimer::Stats& /*stats*/) {
  VELOX_CHECK(canSpill());
  VELOX_CHECK(!nonReclaimableSection_);
  spillBufferedVectors();
}

void NestedLoopJoinBuild::noMoreInput() {
  Operator::noMoreInput();
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<Operator>> peerOperators;
  if (!operatorCtx_->allPeersArrived(&future_, promises, peerOperators)) {
    return;
  }

  SpillPartitionSet spillPartitions;
  {
    SCOPE_EXIT {
      // Realize the promises so that the other Drivers (which were not
      // the last to finish) can continue from the barrier and finish.
      peerOperators.clear();
      for (auto& promise : promises) {
        promise.setValue();
      }
    };

    for (const auto& peer : peerOperators) {
      auto* build = peer->as<NestedLoopJoinBuild>();
      VELOX_CHECK_NOT_NULL(build);
      std::unique_ptr<NoRowContainerSpiller> spiller;
      {
        std::lock_guard<std::mutex> lock(build->mutex_);
        dataVectors_.insert(
            dataVectors_.begin(),
            std::make_move_iterator(build->dataVectors_.begin()),
            std::make_move_iterator(build->dataVectors_.end()));
        build->dataVectors_.clear();
        spiller = std::move(build->spiller_);
      }
      if (spiller != nullptr) {
        spiller->finishSpill(spillPartitions);
      }
    }
  }

  auto data = std::make_shared<NestedLoopJoinBuildData>();
  if (spiller_ != nullptr || !spillPartitions.empty()) {
    // All probes must see one representation of the complete build side.
    spillBufferedVectors();
    if (spiller_ != nullptr) {
      spiller_->finishSpill(spillPartitions);
      spiller_.reset();
    }
    data->spillFiles =
        spillPartitions.at(kNestedLoopJoinSpillPartitionId)->files();
  } else {
    data->vectors = mergeDataVectors();
  }
  operatorCtx_->task()
      ->getNestedLoopJoinBridge(
          operatorCtx_->driverCtx()->splitGroupId, planNodeId())
      ->setData(std::move(data));
}

void NestedLoopJoinBuild::close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    dataVectors_.clear();
    spiller_.reset();
  }
  Operator::close();
}

bool NestedLoopJoinBuild::isFinished() {
  return !future_.valid() && noMoreInput_;
}
} // namespace facebook::velox::exec
