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

#include <ATen/ATen.h>

#include <deque>
#include <memory>
#include <optional>
#include <vector>

namespace facebook::velox::fb_dpp {

/// The outputs of one graph run that a PreprocRebatcher keeps.
struct KeptBatch;

/// How one output of a preprocessing graph is concatenated across batches.
///
/// Rows come in two row sets. Row set 0 holds the rows the batches are cut by
/// (requests). Row set 1 holds the rows of a second kind that each row of set
/// 0 owns (candidates), counted per row by
/// RebatchConfig::secondaryCountsOutput.
struct OutputRebatch {
  enum class Kind {
    /// One dimension, 'rowDim', has one entry per row of 'rowSet'. Batches
    /// are concatenated along it.
    kRows,
    /// Dimension 0 holds the values of the jagged rows whose lengths are in
    /// output 'lengthsOutput', key by key. Each key's values are concatenated
    /// separately, so the result stays key-major.
    kJaggedValues,
    /// A flat concatenation of 'segments' along dimension 0. Each segment is
    /// concatenated separately.
    kSegments,
    /// Has no rows. The first batch's tensor is taken.
    kConstant,
  };

  /// A part of a kSegments output.
  struct Segment {
    /// For a rows segment, its row set and the number of elements per row.
    int32_t rowSet{0};
    int64_t width{1};
    /// For a jagged segment, the output holding its lengths and the key in it.
    /// -1 for a rows segment.
    int32_t lengthsOutput{-1};
    int32_t key{0};
  };

  Kind kind{Kind::kRows};
  int32_t rowSet{0};
  int32_t rowDim{0};
  int32_t lengthsOutput{-1};
  std::vector<Segment> segments;

  /// When another output takes its lengths from this one: the number of keys.
  /// The lengths are read as [numKeys, rows], key-major.
  int32_t numKeys{1};
};

/// Configures a PreprocRebatcher.
struct RebatchConfig {
  /// One entry per output of the preprocessing graph.
  std::vector<OutputRebatch> outputs;

  /// The number of rows of set 0 in a produced batch.
  int64_t targetRows{0};

  /// The output that has the number of set 1 rows for each set 0 row, -1 if
  /// no output has set 1 rows.
  int32_t secondaryCountsOutput{-1};
};

/// Concatenates the outputs of a preprocessing graph that ran on batches of
/// natural size into batches of exactly 'targetRows' rows. The outputs of each
/// run are kept as they are. Once they hold enough rows, every output is
/// allocated at its actual size and the kept outputs are copied into it in one
/// kernel, with the destination of each piece found by prefix sums over the
/// lengths. Rows past the end of a batch are kept for the next.
///
/// Outputs are device tensors on 'device'; produced batches are contiguous
/// device tensors allocated by the PyTorch caching allocator. All work is on
/// the current CUDA stream.
class PreprocRebatcher {
 public:
  PreprocRebatcher(RebatchConfig config, c10::Device device);

  ~PreprocRebatcher();

  /// Keeps the outputs of one graph run over 'numRows' rows of set 0.
  void add(std::vector<at::Tensor> outputs, int64_t numRows);

  /// Returns a batch of 'targetRows' rows if enough rows are kept.
  std::optional<std::vector<at::Tensor>> next();

  /// Returns the rest of the kept rows as a final, shorter batch.
  std::optional<std::vector<at::Tensor>> flush();

  int64_t bufferedRows() const {
    return bufferedRows_;
  }

 private:
  std::vector<at::Tensor> consolidate(int64_t numRows);

  const RebatchConfig config_;
  const c10::Device device_;
  // For each output, the number of keys if other outputs take lengths or set
  // 1 counts from it, otherwise 0.
  std::vector<int32_t> lengthsKeys_;
  std::deque<std::shared_ptr<KeptBatch>> batches_;
  int64_t bufferedRows_{0};
};

} // namespace facebook::velox::fb_dpp
