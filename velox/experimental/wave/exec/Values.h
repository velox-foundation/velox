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
#include "velox/core/PlanNode.h"
#include "velox/experimental/wave/exec/WaveOperator.h"
#include "velox/experimental/wave/exec/WaveTransport.h"

namespace facebook::velox::wave {

class Values : public WaveSourceOperator {
 public:
  Values(CompileState& state, const core::ValuesNode& values);

  std::vector<AdvanceResult> canAdvance(WaveStream& stream) override;

  bool isStreaming() const override {
    return true;
  }

  void schedule(WaveStream& stream, int32_t maxRows = 0) override;

  bool isFinished() const override {
    return roundsLeft_ == (current_ == values_.size());
  }

  std::string toString() const override;

 private:
  std::vector<RowVectorPtr> values_;
  int32_t current_ = 0;
  size_t roundsLeft_ = 1;
};

class WaveCarryBridge;

/// Source of a Wave pipeline that resumes after Velox operators. Takes the
/// batches of the preceding Velox operator from WaveDriver::addInput().
/// Device-resident columns, e.g. Wave results that passed through the Velox
/// operators, are taken without a copy, the others are copied to the device.
/// With a carry, replaces the placeholder columns of the carried columns with
/// the carried columns of the WaveDriver before the Velox operators, for the
/// rows given by the row number column.
class HostInput : public WaveSourceOperator {
 public:
  HostInput(
      CompileState& state,
      const RowTypePtr& inputType,
      const std::string& planNodeId);

  std::vector<AdvanceResult> canAdvance(WaveStream& stream) override;

  bool isStreaming() const override {
    return true;
  }

  void schedule(WaveStream& stream, int32_t maxRows = 0) override;

  bool isFinished() const override {
    return noMoreInput_ && input_ == nullptr;
  }

  std::string toString() const override;

  /// True if a batch can be added.
  bool needsInput() const {
    return !noMoreInput_ && input_ == nullptr;
  }

  void addInput(RowVectorPtr input);

  /// Frees the columns of the last batch of 'stream', whose results have been
  /// consumed, so that they are not live while the Velox operators make the
  /// next batch.
  void releaseInput(WaveStream& stream);

  void noMoreInput() {
    noMoreInput_ = true;
  }

  /// Makes the columns 'carriedChannels' of the input come from 'bridge' for
  /// the rows given by the input column 'rowNumberChannel'. They are the first
  /// columns of 'bridge'. The others are only read by device arguments.
  void setCarry(
      std::shared_ptr<WaveCarryBridge> bridge,
      std::vector<column_index_t> carriedChannels,
      column_index_t rowNumberChannel);

  /// The bridge set by setCarry(), nullptr if none.
  const WaveCarryBridge* carry() const {
    return carry_.get();
  }

 private:
  // Makes the carried columns of 'input' that are used downstream on the
  // device from the batches of 'carry_', for the rows in the row number
  // column.
  void carryToDevice(const RowVector& input);

  RowVectorPtr input_;
  bool noMoreInput_{false};
  std::shared_ptr<WaveCarryBridge> carry_;
  std::vector<column_index_t> carriedChannels_;
  column_index_t rowNumberChannel_{0};

  // The carried columns of 'input_' on the device, by column. nullptr for the
  // other columns.
  std::vector<WaveVectorPtr> carriedVectors_;

  // For the gathers of carried columns.
  std::unique_ptr<Stream> stream_;
};

/// Source of a Wave pipeline that takes its batches from a WaveBatchSource,
/// e.g. the pages of an exchange, already in device memory. Blocks the
/// stream while the source has no batch.
class ProvidedSource : public WaveSourceOperator {
 public:
  ProvidedSource(
      CompileState& state,
      const RowTypePtr& outputType,
      const std::string& planNodeId,
      std::unique_ptr<WaveBatchSource> source);

  exec::BlockingReason isBlocked(WaveStream& stream, ContinueFuture* future)
      override;

  std::vector<AdvanceResult> canAdvance(WaveStream& stream) override;

  bool isStreaming() const override {
    return true;
  }

  void schedule(WaveStream& stream, int32_t maxRows = 0) override;

  bool isFinished() const override {
    return atEnd_ && batch_ == nullptr;
  }

  std::string toString() const override;

 private:
  // Rows of the batches taken from the source.
  static constexpr int32_t kMaxBatchRows = 10'000;

  const std::unique_ptr<WaveBatchSource> source_;
  // The next batch, taken from the source by isBlocked().
  std::unique_ptr<WaveVector> batch_;
  bool atEnd_{false};
  // For the source's device work.
  std::unique_ptr<Stream> stream_;
};

} // namespace facebook::velox::wave
