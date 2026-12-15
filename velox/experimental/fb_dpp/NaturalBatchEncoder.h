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

#include <memory>
#include <string>
#include <vector>

#include "a11/TensorBase.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/experimental/wave/vector/WaveVector.h"
#include "velox/type/Type.h"

namespace facebook::velox::fb_dpp {

/// Encodes a batch of rows, at the size it arrives in, into a11 tensors. The
/// input is the Wave vectors of the columns, e.g. the result of a Wave table
/// scan. The layout of each column is the one a11::TensorEncoder produces for
/// the same encoding metadata, so the result is tensor for tensor equal to the
/// CPU encoder's.
///
/// A column in device or unified memory is encoded on the CUDA device by
/// kernels that read the Wave vectors in place: the null flags, the offsets
/// and sizes of arrays and maps, and the values. Lengths, offsets and values
/// are computed one level of nesting at a time for all columns, with one
/// device-to-host copy of the per-level totals per level. The output is
/// allocated by the PyTorch caching allocator on the current CUDA stream of
/// the device. A column in host memory is encoded by a11's CPU encoder into
/// CPU tensors.
///
/// The arrays and maps of the input have offsets and sizes, as a scan makes
/// them. The rows of a column are rows 0 to size() - 1 of its Wave vector.
///
/// Supported column encodings:
///  - dense scalar, SINGLE or COMBINED, over BIGINT, INTEGER, REAL or DOUBLE;
///  - jagged, SINGLE, over ARRAY of those;
///  - jagged WEIGHTED, SINGLE, SKIP, over MAP(BIGINT, REAL);
///  - jagged of jagged (EVENT), SINGLE, over ARRAY(ARRAY) of those;
///  - jagged, COMBINED, SKIP, LENGTHS, INT64 index type, over ROW of
///    ARRAY(BIGINT), giving a KeyedJaggedTensor keyed by child name.
/// unsupportedReason() tells which metadata the encoder accepts, so a caller
/// can keep the CPU encoder for the rest. 'pool' gives the Velox views of
/// columns in host memory for the CPU encoder.
class NaturalBatchEncoder {
 public:
  NaturalBatchEncoder(
      std::shared_ptr<const a11::encoder::TensorEncodingMetadata> metadata,
      const RowTypePtr& inputType,
      c10::Device device,
      memory::MemoryPool& pool);

  ~NaturalBatchEncoder();

  /// Returns an empty string if every column of 'metadata' can be encoded,
  /// otherwise why one of them cannot.
  static std::string unsupportedReason(
      const a11::encoder::TensorEncodingMetadata& metadata,
      const RowType& inputType);

  /// Encodes 'input', one Wave vector per column of the input type, all of
  /// the same size. Returns one tensor per metadata column, in input schema
  /// order.
  std::vector<a11::TensorPtr> encode(
      const std::vector<wave::WaveVector*>& input);

  /// The names of the encoded columns, in the order of encode()'s result.
  std::vector<std::string> columnNames() const;

 private:
  struct Column;

  const std::shared_ptr<const a11::encoder::TensorEncodingMetadata> metadata_;
  const c10::Device device_;
  memory::MemoryPool& pool_;
  const column_index_t numInputColumns_;
  std::vector<std::unique_ptr<Column>> columns_;
};

} // namespace facebook::velox::fb_dpp
