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

#include "velox/experimental/wave/exec/Values.h"
#include "velox/experimental/wave/exec/Vectors.h"
#include "velox/experimental/wave/exec/WaveCarry.h"

#include <folly/container/F14Map.h>

#include "velox/experimental/wave/common/Gather.h"
#include "velox/experimental/wave/exec/WaveDriver.h"
#include "velox/type/Subfield.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::wave {

Values::Values(CompileState& state, const core::ValuesNode& values)
    : WaveSourceOperator(state, values.outputType(), values.id()),
      values_(values.values()),
      roundsLeft_(values.repeatTimes()) {
  // A launch needs at least one row.
  std::erase_if(values_, [](const auto& rv) { return rv->size() == 0; });
  if (values_.empty()) {
    roundsLeft_ = 1;
  }
  for (auto& rv : values_) {
    auto v = std::static_pointer_cast<BaseVector>(rv);
    BaseVector::flattenVector(v);
  }
}

std::vector<AdvanceResult> Values::canAdvance(WaveStream& stream) {
  std::vector<AdvanceResult> results;
  if (current_ < values_.size()) {
    auto& result = results.emplace_back();
    result.numRows = values_[current_]->size();
  } else if (roundsLeft_ > 1) {
    auto& result = results.emplace_back();
    result.numRows = values_[0]->size();
  }
  return results;
}

void Values::schedule(WaveStream& stream, int32_t maxRows) {
  RowVectorPtr data;
  if (current_ == values_.size()) {
    VELOX_CHECK_GE(roundsLeft_, 1);
    current_ = 1;
    data = values_[0];
    --roundsLeft_;

  } else {
    data = values_[current_++];
  }
  VELOX_CHECK_LE(data->size(), maxRows);

  std::vector<const BaseVector*> sources;
  for (auto i = 0; i < outputIds_.size(); ++i) {
    sources.push_back(data->childAt(i).get());
  }
  int32_t counter = 0;
  outputIds_.forEach([&](auto id) {
    stream.setNullable(*stream.operandAt(id), sources[counter]->mayHaveNulls());
    ++counter;
  });
  folly::Range<Executable**> empty(nullptr, nullptr);
  auto numBlocks = bits::roundUp(data->size(), kBlockSize) / kBlockSize;
  stream.setNumRows(data->size());
  stream.prepareProgramLaunch(
      id_, 0, data->size(), empty, numBlocks, nullptr, nullptr);
  vectorsToDevice(
      folly::Range(sources.data(), sources.size()), outputIds_, stream);
}

std::string Values::toString() const {
  return "Values";
}

HostInput::HostInput(
    CompileState& state,
    const RowTypePtr& inputType,
    const std::string& planNodeId)
    : WaveSourceOperator(state, inputType, planNodeId) {}

std::vector<AdvanceResult> HostInput::canAdvance(WaveStream& /*stream*/) {
  std::vector<AdvanceResult> results;
  if (input_ != nullptr) {
    results.emplace_back().numRows = input_->size();
  }
  return results;
}

void HostInput::setCarry(
    std::shared_ptr<WaveCarryBridge> bridge,
    std::vector<column_index_t> carriedChannels,
    column_index_t rowNumberChannel) {
  VELOX_CHECK_LE(carriedChannels.size(), bridge->numCarried());
  carry_ = std::move(bridge);
  carriedChannels_ = std::move(carriedChannels);
  rowNumberChannel_ = rowNumberChannel;
}

void HostInput::addInput(RowVectorPtr input) {
  VELOX_CHECK(needsInput());
  if (input->size() == 0) {
    return;
  }
  if (carry_ != nullptr) {
    carryToDevice(*input);
  }
  input_ = std::move(input);
}

namespace {

// The batch sequence number and the row in kWaveRowNumber.
int64_t rowNumberBatch(int64_t rowNumber) {
  return rowNumber >> 32;
}

int32_t rowNumberRow(int64_t rowNumber) {
  return static_cast<int32_t>(rowNumber & 0xffffffff);
}

} // namespace

namespace {

// The struct field 'path', e.g. merged.c1, of a column of 'input'.
VectorPtr structField(const RowVector& input, const std::string& path) {
  common::Subfield subfield(path);
  VectorPtr vector;
  for (const auto& element : subfield.path()) {
    VELOX_CHECK_EQ(
        static_cast<int32_t>(element->kind()),
        static_cast<int32_t>(common::SubfieldKind::kNestedField),
        "Only struct fields of the input are supported: {}",
        path);
    const auto& name = element->as<common::Subfield::NestedField>()->name();
    if (vector == nullptr) {
      vector = input.childAt(name);
      continue;
    }
    BaseVector::flattenVector(vector);
    VELOX_CHECK_EQ(vector->encoding(), VectorEncoding::Simple::ROW);
    auto* row = vector->asUnchecked<RowVector>();
    vector = row->childAt(row->type()->asRow().getChildIdx(name));
  }
  return vector;
}

} // namespace

void HostInput::carryToDevice(const RowVector& input) {
  const auto numRows = input.size();
  // The carried columns that a downstream operator reads.
  std::vector<bool> used(outputType_->size(), false);
  outputIds_.forEach([&](auto id) {
    if (auto column =
            outputType_->getChildIdxIfExists(driver_->operands()[id]->label)) {
      used[*column] = true;
    }
  });
  SelectivityVector rows(numRows);
  DecodedVector rowNumbers(*input.childAt(rowNumberChannel_), rows);
  if (!stream_) {
    stream_ = std::make_unique<Stream>();
  }
  carriedVectors_.clear();
  carriedVectors_.resize(outputType_->size());
  bool allIdentity = true;
  for (auto column = 0; column < carriedChannels_.size(); ++column) {
    const auto channel = carriedChannels_[column];
    if (!used[channel]) {
      continue;
    }
    // One gather part per batch the rows come from.
    std::vector<WaveVector::GatherPart> parts;
    folly::F14FastMap<int64_t, int32_t> partOfBatch;
    auto partFor = [&](int64_t sequence) -> WaveVector::GatherPart& {
      auto [it, inserted] = partOfBatch.emplace(sequence, parts.size());
      if (inserted) {
        parts.push_back(
            {carry_->batch(sequence).columns[column].vector,
             std::vector<int32_t>(numRows, kGatherSkip)});
      }
      return parts[it->second];
    };
    std::vector<vector_size_t> nullRows;
    for (vector_size_t row = 0; row < numRows; ++row) {
      if (rowNumbers.isNullAt(row)) {
        nullRows.push_back(row);
        continue;
      }
      const auto rowNumber = rowNumbers.valueAt<int64_t>(row);
      const auto sequence = rowNumberBatch(rowNumber);
      const auto sourceRow = rowNumberRow(rowNumber);
      const auto& taken = carry_->batch(sequence).columns[column];
      VELOX_CHECK_LT(sourceRow, taken.numRows);
      partFor(sequence).indices[row] =
          taken.rows.empty() ? sourceRow : taken.rows[sourceRow];
    }
    if (parts.empty()) {
      // All rows null: any held batch gives the type.
      partFor(carry_->lastSequence());
    }
    VELOX_CHECK(!parts.empty());
    for (auto row : nullRows) {
      parts[0].indices[row] = kGatherZero;
    }
    bool identity = parts.size() == 1 && nullRows.empty() &&
        parts[0].source->size() == numRows;
    for (vector_size_t row = 0; identity && row < numRows; ++row) {
      identity = parts[0].indices[row] == row;
    }
    carriedVectors_[channel] = identity
        ? WaveVector::shallowCopy(parts[0].source)
        : WaveVector::gather(parts, numRows, driver_->arena(), *stream_);
    allIdentity = allIdentity && identity;
  }
  ++carry_->numBatches;
  carry_->numIdentityBatches += allIdentity;
}

void HostInput::schedule(WaveStream& stream, int32_t maxRows) {
  auto data = std::move(input_);
  VELOX_CHECK_NOT_NULL(data);
  VELOX_CHECK_LE(data->size(), maxRows);
  // The output operands are the input columns used downstream, in operand id
  // order. They are named after their columns.
  std::vector<VectorPtr> sources;
  std::vector<WaveVectorPtr> onDevice;
  outputIds_.forEach([&](auto id) {
    const auto& name = driver_->operands()[id]->label;
    const auto column = outputType_->getChildIdxIfExists(name);
    if (!column.has_value()) {
      // A struct field of a column, e.g. a field of a lookup result.
      sources.push_back(structField(*data, name));
      onDevice.push_back(nullptr);
      return;
    }
    sources.push_back(data->childAt(*column));
    if (carry_ != nullptr && *column == rowNumberChannel_) {
      // Only 'this' reads the row numbers. The operand gets device memory
      // that no kernel reads, so they are not copied.
      auto unread = std::make_unique<WaveVector>(BIGINT(), driver_->arena());
      unread->resize(data->size(), false);
      onDevice.push_back(std::move(unread));
      return;
    }
    onDevice.push_back(
        carriedVectors_.empty() ? nullptr
                                : std::move(carriedVectors_[*column]));
  });
  carriedVectors_.clear();
  folly::Range<Executable**> empty(nullptr, nullptr);
  auto numBlocks = bits::roundUp(data->size(), kBlockSize) / kBlockSize;
  stream.setNumRows(data->size());
  stream.prepareProgramLaunch(
      id_, 0, data->size(), empty, numBlocks, nullptr, nullptr);
  inputVectorsToDevice(sources, std::move(onDevice), outputIds_, stream);
}

void HostInput::releaseInput(WaveStream& stream) {
  stream.releaseTransfer(outputIds_);
}

std::string HostInput::toString() const {
  return "HostInput";
}

ProvidedSource::ProvidedSource(
    CompileState& state,
    const RowTypePtr& outputType,
    const std::string& planNodeId,
    std::unique_ptr<WaveBatchSource> source)
    : WaveSourceOperator(state, outputType, planNodeId),
      source_(std::move(source)) {}

exec::BlockingReason ProvidedSource::isBlocked(
    WaveStream& stream,
    ContinueFuture* future) {
  if (batch_ != nullptr || atEnd_) {
    return exec::BlockingReason::kNotBlocked;
  }
  if (!stream_) {
    stream_ = std::make_unique<Stream>();
  }
  batch_ =
      source_->next(kMaxBatchRows, stream.arena(), *stream_, atEnd_, future);
  if (batch_ != nullptr || atEnd_) {
    return exec::BlockingReason::kNotBlocked;
  }
  return exec::BlockingReason::kWaitForProducer;
}

std::vector<AdvanceResult> ProvidedSource::canAdvance(WaveStream& /*stream*/) {
  std::vector<AdvanceResult> results;
  if (batch_ != nullptr) {
    results.emplace_back().numRows = batch_->size();
  }
  return results;
}

void ProvidedSource::schedule(WaveStream& stream, int32_t maxRows) {
  auto batch = std::move(batch_);
  VELOX_CHECK_NOT_NULL(batch);
  const auto numRows = batch->size();
  VELOX_CHECK_LE(numRows, maxRows);
  // The output operands are the columns used downstream, in operand id order,
  // named after their columns.
  auto columns = batch->takeChildren();
  std::vector<WaveVectorPtr> onDevice;
  outputIds_.forEach([&](auto id) {
    const auto& name = driver_->operands()[id]->label;
    const auto column = outputType_->getChildIdxIfExists(name);
    VELOX_CHECK(
        column.has_value(),
        "A Wave batch source gives only top-level columns: {}",
        name);
    VELOX_CHECK_NOT_NULL(
        columns[*column], "A column of a Wave batch used twice: {}", name);
    onDevice.push_back(std::move(columns[*column]));
  });
  int32_t counter = 0;
  outputIds_.forEach([&](auto id) {
    stream.setNullable(
        *stream.operandAt(static_cast<int32_t>(id)),
        onDevice[counter]->nulls() != nullptr);
    ++counter;
  });
  folly::Range<Executable**> empty(nullptr, nullptr);
  const auto numBlocks = bits::roundUp(numRows, kBlockSize) / kBlockSize;
  stream.setNumRows(numRows);
  stream.prepareProgramLaunch(
      id_, 0, numRows, empty, numBlocks, nullptr, nullptr);
  Executable::startTransfer(outputIds_, std::move(onDevice), {}, stream);
}

std::string ProvidedSource::toString() const {
  return "ProvidedSource";
}

} // namespace facebook::velox::wave
