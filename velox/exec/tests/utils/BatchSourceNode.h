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

#include <algorithm>
#include <mutex>

#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

namespace facebook::velox::exec::test {

/// What one driver read from a BatchSourceNode.
struct DriverInput {
  uint32_t driverId;
  uint64_t numBatches;
  uint64_t numRows;
};

/// Collects the input each driver read from a BatchSourceNode. Drivers report
/// once, when they close, so that the per-batch path takes no lock.
class DriverInputLog {
 public:
  void add(const DriverInput& input) {
    std::lock_guard<std::mutex> l(mutex_);
    inputs_.push_back(input);
  }

  /// Returns the reports sorted by driver id and clears the log.
  std::vector<DriverInput> take() {
    std::vector<DriverInput> inputs;
    {
      std::lock_guard<std::mutex> l(mutex_);
      inputs.swap(inputs_);
    }
    std::sort(inputs.begin(), inputs.end(), [](const auto& a, const auto& b) {
      return a.driverId < b.driverId;
    });
    return inputs;
  }

 private:
  std::mutex mutex_;
  std::vector<DriverInput> inputs_;
};

/// Leaf node producing fixed in-memory batches. Runs one driver per entry of
/// 'partitions', each reading its own entry, so every batch is processed
/// exactly once and by a known driver. Register BatchSourceTranslator to use
/// it.
class BatchSourceNode : public core::PlanNode {
 public:
  BatchSourceNode(
      const core::PlanNodeId& id,
      RowTypePtr outputType,
      std::vector<std::vector<RowVectorPtr>> partitions)
      : PlanNode(id),
        outputType_{std::move(outputType)},
        partitions_{std::move(partitions)} {}

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    static const std::vector<core::PlanNodePtr> kEmpty;
    return kEmpty;
  }

  std::string_view name() const override {
    return "BatchSource";
  }

  const std::vector<std::vector<RowVectorPtr>>& partitions() const {
    return partitions_;
  }

  /// Log of what the drivers of every task run over this node read.
  DriverInputLog& inputLog() const {
    return inputLog_;
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  const RowTypePtr outputType_;
  const std::vector<std::vector<RowVectorPtr>> partitions_;
  mutable DriverInputLog inputLog_;
};

/// Returns the batches of the driver's partition one at a time.
class BatchSourceOperator : public SourceOperator {
 public:
  BatchSourceOperator(
      DriverCtx* ctx,
      int32_t id,
      std::shared_ptr<const BatchSourceNode> node)
      : SourceOperator(ctx, node->outputType(), id, node->id(), "BatchSource"),
        node_{std::move(node)},
        batches_{node_->partitions().at(ctx->partitionId)} {}

  RowVectorPtr getOutput() override {
    if (nextBatch_ == batches_.size()) {
      return nullptr;
    }
    numRows_ += batches_[nextBatch_]->size();
    return batches_[nextBatch_++];
  }

  BlockingReason isBlocked(ContinueFuture* /* future */) override {
    return BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return nextBatch_ == batches_.size();
  }

  void close() override {
    if (!reported_) {
      reported_ = true;
      node_->inputLog().add(
          {static_cast<uint32_t>(operatorCtx_->driverCtx()->driverId),
           nextBatch_,
           numRows_});
    }
    SourceOperator::close();
  }

 private:
  // Keeps 'batches_' alive.
  const std::shared_ptr<const BatchSourceNode> node_;
  const std::vector<RowVectorPtr>& batches_;
  size_t nextBatch_{0};
  uint64_t numRows_{0};
  bool reported_{false};
};

/// Creates BatchSourceOperators for BatchSourceNodes.
class BatchSourceTranslator : public Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<Operator> toOperator(
      DriverCtx* ctx,
      int32_t id,
      const core::PlanNodePtr& node) override {
    if (auto source = std::dynamic_pointer_cast<const BatchSourceNode>(node)) {
      return std::make_unique<BatchSourceOperator>(ctx, id, std::move(source));
    }
    return nullptr;
  }

  /// One driver per partition, so that no partition is skipped or read twice.
  std::optional<uint32_t> maxDrivers(const core::PlanNodePtr& node) override {
    if (auto source = std::dynamic_pointer_cast<const BatchSourceNode>(node)) {
      return source->partitions().size();
    }
    return std::nullopt;
  }
};

} // namespace facebook::velox::exec::test
