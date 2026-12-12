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

#include "velox/experimental/cudf/tests/utils/FilterCases.h"

#include "velox/vector/ComplexVector.h"

namespace facebook::velox::cudf_velox::test {

/// The filter cases the GPU scan runs, which tests check the scan against.
class GpuScanFilterCases {
 public:
  /// Returns the column types whose filter cases the tests walk: each type the
  /// GPU scan filters, and types it leaves to the CPU.
  static std::vector<TypePtr> types();

  /// Returns whether the GPU scan runs a filter of 'filterCase'. Lists the
  /// cases whose results match the CPU.
  static bool allowed(const FilterCase& filterCase);

  /// Returns a column 'c0' of 'type' with the values filters most often
  /// disagree on: nulls, the extremes of the type, NaN, infinities and -0.0,
  /// and strings with multi-byte characters.
  static RowVectorPtr edgeValues(const TypePtr& type, memory::MemoryPool* pool);

  /// A filter on column 'c0' of a table, and the rows it passes on the CPU.
  struct CaseFilter {
    std::shared_ptr<velox::common::Filter> filter{};
    std::vector<vector_size_t> passingRows{};
  };

  /// Makes a filter of 'filterCase' on column 'c0' of 'data', from the values
  /// of 'data' between the percentiles 'startPct' and 'startPct + selectPct'.
  static CaseFilter makeFilter(
      const FilterCase& filterCase,
      const RowVectorPtr& data,
      float startPct,
      float selectPct);
};

} // namespace facebook::velox::cudf_velox::test
