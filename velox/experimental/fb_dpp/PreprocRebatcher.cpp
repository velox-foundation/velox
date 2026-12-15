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

#include "velox/experimental/fb_dpp/PreprocRebatcher.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstring>

#include "velox/common/base/Exceptions.h"
#include "velox/experimental/fb_dpp/TensorKernels.h"

namespace facebook::velox::fb_dpp {

using Kind = OutputRebatch::Kind;

/// The outputs of one graph run, with the host copies of the prefix sums of
/// their lengths.
struct KeptBatch {
  std::vector<at::Tensor> outputs;
  int64_t numRows{0};
  // Rows before this one went to earlier batches.
  int64_t firstRow{0};
  // Per output that is used as lengths, [numKeys, rows + 1] exclusive prefix
  // sums over each key's lengths, on the host. Undefined for other outputs.
  std::vector<at::Tensor> prefixes;
  // Recorded after the copies of 'prefixes' to the host.
  cudaEvent_t ready{nullptr};

  ~KeptBatch() {
    if (ready != nullptr) {
      cudaEventDestroy(ready);
    }
  }

  // The prefix sums of 'key' of lengths output 'output'.
  const int64_t* prefix(int32_t output, int32_t key) const {
    const auto& sums = prefixes[output];
    return sums.const_data_ptr<int64_t>() + key * sums.size(1);
  }

  // The number of rows of 'output' used as lengths.
  int64_t lengthsRows(int32_t output) const {
    return prefixes[output].size(1) - 1;
  }
};

namespace {

// The rows [firstRow, endRow) of set 0 of a kept batch.
struct Piece {
  const KeptBatch* batch;
  int64_t firstRow;
  int64_t endRow;
};

int64_t product(at::IntArrayRef sizes, size_t begin, size_t end) {
  int64_t result{1};
  for (auto i = begin; i < end; ++i) {
    result *= sizes[i];
  }
  return result;
}

// Builds the copies of one consolidation.
class CopyPlan {
 public:
  CopyPlan(
      const RebatchConfig& config,
      std::vector<Piece> pieces,
      c10::Device device)
      : config_{config}, pieces_{std::move(pieces)}, device_{device} {}

  at::Tensor planOutput(int32_t output) {
    const auto& spec = config_.outputs[output];
    switch (spec.kind) {
      case Kind::kConstant:
        return pieces_[0].batch->outputs[output];
      case Kind::kRows:
        return planRows(output, spec);
      case Kind::kJaggedValues:
        return planJaggedValues(output, spec);
      case Kind::kSegments:
        return planSegments(output, spec);
    }
    VELOX_UNREACHABLE();
  }

  void run(cudaStream_t stream) {
    if (copies_.empty()) {
      return;
    }
    const auto numBytes =
        static_cast<int64_t>(copies_.size() * sizeof(CopyPiece));
    auto host = at::empty(
        {numBytes}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    std::memcpy(host.data_ptr(), copies_.data(), numBytes);
    auto device = at::empty(
        {numBytes}, at::TensorOptions().dtype(at::kByte).device(device_));
    device.copy_(host, /*non_blocking=*/true);
    batchedCopy(
        static_cast<const CopyPiece*>(device.const_data_ptr()),
        static_cast<int32_t>(copies_.size()),
        stream);
  }

 private:
  // The rows of 'rowSet' that rows [first, end) of set 0 of 'batch' cover.
  std::pair<int64_t, int64_t> rowRange(
      const KeptBatch& batch,
      int32_t rowSet,
      int64_t first,
      int64_t end) const {
    if (rowSet == 0) {
      return {first, end};
    }
    VELOX_CHECK_GE(
        config_.secondaryCountsOutput, 0, "Row set 1 needs a counts output");
    const auto* counts = batch.prefix(config_.secondaryCountsOutput, 0);
    return {counts[first], counts[end]};
  }

  int64_t rowsInSet(const KeptBatch& batch, int32_t rowSet) const {
    return rowRange(batch, rowSet, 0, batch.numRows).second;
  }

  int32_t lengthsRowSet(int32_t lengthsOutput) const {
    const auto& spec = config_.outputs[lengthsOutput];
    return spec.kind == Kind::kSegments ? spec.segments[0].rowSet : spec.rowSet;
  }

  void addCopy(const char* source, char* destination, int64_t numBytes) {
    if (numBytes > 0) {
      copies_.push_back(
          {.source = source, .destination = destination, .numBytes = numBytes});
    }
  }

  at::Tensor allocate(const at::Tensor& like, std::vector<int64_t> sizes) {
    return at::empty(sizes, like.options());
  }

  at::Tensor planRows(int32_t output, const OutputRebatch& spec) {
    const auto& first = pieces_[0].batch->outputs[output];
    const auto rowDim = spec.rowDim;
    VELOX_CHECK_LT(rowDim, first.dim());
    const auto numOuter = product(first.sizes(), 0, rowDim);
    const auto rowBytes = product(first.sizes(), rowDim + 1, first.dim()) *
        static_cast<int64_t>(first.element_size());
    int64_t totalRows{0};
    for (const auto& piece : pieces_) {
      const auto [begin, end] =
          rowRange(*piece.batch, spec.rowSet, piece.firstRow, piece.endRow);
      totalRows += end - begin;
    }
    auto sizes = first.sizes().vec();
    sizes[rowDim] = totalRows;
    auto result = allocate(first, sizes);
    auto* destination = static_cast<char*>(result.data_ptr());
    int64_t destinationRow{0};
    for (const auto& piece : pieces_) {
      const auto& source = piece.batch->outputs[output];
      const auto sourceRows = rowsInSet(*piece.batch, spec.rowSet);
      VELOX_CHECK_EQ(source.size(rowDim), sourceRows, "Output {}", output);
      const auto [begin, end] =
          rowRange(*piece.batch, spec.rowSet, piece.firstRow, piece.endRow);
      const auto* sourceBytes =
          static_cast<const char*>(source.const_data_ptr());
      for (int64_t outer = 0; outer < numOuter; ++outer) {
        addCopy(
            sourceBytes + (outer * sourceRows + begin) * rowBytes,
            destination + (outer * totalRows + destinationRow) * rowBytes,
            (end - begin) * rowBytes);
      }
      destinationRow += end - begin;
    }
    return result;
  }

  at::Tensor planJaggedValues(int32_t output, const OutputRebatch& spec) {
    const auto lengths = spec.lengthsOutput;
    const auto numKeys = config_.outputs[lengths].numKeys;
    const auto rowSet = lengthsRowSet(lengths);
    const auto& first = pieces_[0].batch->outputs[output];
    const auto valueBytes = product(first.sizes(), 1, first.dim()) *
        static_cast<int64_t>(first.element_size());
    int64_t totalValues{0};
    for (const auto& piece : pieces_) {
      const auto [begin, end] =
          rowRange(*piece.batch, rowSet, piece.firstRow, piece.endRow);
      for (int32_t key = 0; key < numKeys; ++key) {
        const auto* sums = piece.batch->prefix(lengths, key);
        totalValues += sums[end] - sums[begin];
      }
    }
    auto sizes = first.sizes().vec();
    sizes[0] = totalValues;
    auto result = allocate(first, sizes);
    auto* destination = static_cast<char*>(result.data_ptr());
    for (int32_t key = 0; key < numKeys; ++key) {
      for (const auto& piece : pieces_) {
        const auto& batch = *piece.batch;
        const auto rows = batch.lengthsRows(lengths);
        int64_t keyStart{0};
        for (int32_t other = 0; other < key; ++other) {
          keyStart += batch.prefix(lengths, other)[rows];
        }
        const auto [begin, end] =
            rowRange(batch, rowSet, piece.firstRow, piece.endRow);
        const auto* sums = batch.prefix(lengths, key);
        const auto numBytes = (sums[end] - sums[begin]) * valueBytes;
        addCopy(
            static_cast<const char*>(batch.outputs[output].const_data_ptr()) +
                (keyStart + sums[begin]) * valueBytes,
            destination,
            numBytes);
        destination += numBytes;
      }
    }
    return result;
  }

  // The [begin, end) elements of 'segment' in rows [first, end) of 'batch'.
  std::pair<int64_t, int64_t> segmentRange(
      const OutputRebatch::Segment& segment,
      const KeptBatch& batch,
      int64_t firstRow,
      int64_t endRow) const {
    if (segment.lengthsOutput < 0) {
      const auto [begin, end] =
          rowRange(batch, segment.rowSet, firstRow, endRow);
      return {begin * segment.width, end * segment.width};
    }
    const auto [begin, end] =
        rowRange(batch, lengthsRowSet(segment.lengthsOutput), firstRow, endRow);
    const auto* sums = batch.prefix(segment.lengthsOutput, segment.key);
    return {sums[begin] * segment.width, sums[end] * segment.width};
  }

  at::Tensor planSegments(int32_t output, const OutputRebatch& spec) {
    const auto& first = pieces_[0].batch->outputs[output];
    const auto elementBytes = product(first.sizes(), 1, first.dim()) *
        static_cast<int64_t>(first.element_size());
    int64_t totalElements{0};
    for (const auto& piece : pieces_) {
      for (const auto& segment : spec.segments) {
        const auto [begin, end] =
            segmentRange(segment, *piece.batch, piece.firstRow, piece.endRow);
        totalElements += end - begin;
      }
    }
    auto sizes = first.sizes().vec();
    sizes[0] = totalElements;
    auto result = allocate(first, sizes);
    auto* destination = static_cast<char*>(result.data_ptr());
    for (size_t index = 0; index < spec.segments.size(); ++index) {
      const auto& segment = spec.segments[index];
      for (const auto& piece : pieces_) {
        const auto& batch = *piece.batch;
        int64_t segmentStart{0};
        for (size_t other = 0; other < index; ++other) {
          segmentStart +=
              segmentRange(spec.segments[other], batch, 0, batch.numRows)
                  .second;
        }
        const auto [begin, end] =
            segmentRange(segment, batch, piece.firstRow, piece.endRow);
        const auto numBytes = (end - begin) * elementBytes;
        addCopy(
            static_cast<const char*>(batch.outputs[output].const_data_ptr()) +
                (segmentStart + begin) * elementBytes,
            destination,
            numBytes);
        destination += numBytes;
      }
    }
    return result;
  }

  const RebatchConfig& config_;
  const std::vector<Piece> pieces_;
  const c10::Device device_;
  std::vector<CopyPiece> copies_;
};

} // namespace

PreprocRebatcher::PreprocRebatcher(RebatchConfig config, c10::Device device)
    : config_{std::move(config)},
      device_{device},
      lengthsKeys_(config_.outputs.size(), 0) {
  VELOX_CHECK_GT(config_.targetRows, 0);
  auto useAsLengths = [&](int32_t output) {
    VELOX_CHECK_GE(output, 0);
    VELOX_CHECK_LT(output, config_.outputs.size());
    lengthsKeys_[output] = config_.outputs[output].numKeys;
  };
  for (const auto& spec : config_.outputs) {
    if (spec.kind == Kind::kJaggedValues) {
      useAsLengths(spec.lengthsOutput);
    }
    for (const auto& segment : spec.segments) {
      if (segment.lengthsOutput >= 0) {
        useAsLengths(segment.lengthsOutput);
      }
    }
  }
  if (config_.secondaryCountsOutput >= 0) {
    useAsLengths(config_.secondaryCountsOutput);
    VELOX_CHECK_EQ(
        config_.outputs[config_.secondaryCountsOutput].numKeys,
        1,
        "The counts of row set 1 must have one key");
  }
}

PreprocRebatcher::~PreprocRebatcher() = default;

void PreprocRebatcher::add(std::vector<at::Tensor> outputs, int64_t numRows) {
  VELOX_CHECK_EQ(outputs.size(), config_.outputs.size());
  const c10::cuda::CUDAGuard guard(device_);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  auto batch = std::make_shared<KeptBatch>();
  batch->numRows = numRows;
  batch->prefixes.resize(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto& output = outputs[i];
    VELOX_CHECK(output.is_cuda(), "Output {} must be on the device", i);
    output = output.contiguous();
    const auto numKeys = lengthsKeys_[i];
    if (numKeys == 0) {
      continue;
    }
    const auto lengths = output.reshape({numKeys, -1}).to(at::kLong);
    const auto rows = lengths.size(1);
    auto sums = at::zeros({numKeys, rows + 1}, lengths.options());
    sums.narrow(1, 1, rows).copy_(at::cumsum(lengths, 1));
    auto host = at::empty(
        sums.sizes(), at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    host.copy_(sums, /*non_blocking=*/true);
    batch->prefixes[i] = std::move(host);
  }
  VELOX_CHECK(
      cudaEventCreateWithFlags(&batch->ready, cudaEventDisableTiming) ==
      cudaSuccess);
  VELOX_CHECK(cudaEventRecord(batch->ready, stream.stream()) == cudaSuccess);
  batch->outputs = std::move(outputs);
  bufferedRows_ += numRows;
  batches_.push_back(std::move(batch));
}

std::optional<std::vector<at::Tensor>> PreprocRebatcher::next() {
  if (bufferedRows_ < config_.targetRows) {
    return std::nullopt;
  }
  return consolidate(config_.targetRows);
}

std::optional<std::vector<at::Tensor>> PreprocRebatcher::flush() {
  if (bufferedRows_ == 0) {
    return std::nullopt;
  }
  return consolidate(bufferedRows_);
}

std::vector<at::Tensor> PreprocRebatcher::consolidate(int64_t numRows) {
  const c10::cuda::CUDAGuard guard(device_);
  std::vector<Piece> pieces;
  int64_t remaining{numRows};
  for (const auto& batch : batches_) {
    if (remaining == 0) {
      break;
    }
    const auto take = std::min(remaining, batch->numRows - batch->firstRow);
    pieces.push_back(
        {.batch = batch.get(),
         .firstRow = batch->firstRow,
         .endRow = batch->firstRow + take});
    remaining -= take;
  }
  VELOX_CHECK_EQ(remaining, 0);

  std::vector<at::Tensor> result;
  const auto& front = *pieces[0].batch;
  if (pieces.size() == 1 && front.firstRow == 0 &&
      pieces[0].endRow == front.numRows) {
    result = front.outputs;
  } else {
    for (const auto& piece : pieces) {
      VELOX_CHECK(cudaEventSynchronize(piece.batch->ready) == cudaSuccess);
    }
    CopyPlan plan(config_, pieces, device_);
    result.reserve(config_.outputs.size());
    for (size_t i = 0; i < config_.outputs.size(); ++i) {
      result.push_back(plan.planOutput(static_cast<int32_t>(i)));
    }
    plan.run(c10::cuda::getCurrentCUDAStream(device_.index()).stream());
  }

  for (const auto& piece : pieces) {
    auto& batch = *batches_.front();
    VELOX_CHECK(piece.batch == &batch);
    batch.firstRow = piece.endRow;
    if (batch.firstRow == batch.numRows) {
      batches_.pop_front();
    }
  }
  bufferedRows_ -= numRows;
  return result;
}

} // namespace facebook::velox::fb_dpp
