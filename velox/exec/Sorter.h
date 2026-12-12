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

#include <span>

#include "velox/common/base/IdentityProjection.h"
#include "velox/common/base/PrefixSortConfig.h"
#include "velox/exec/RowContainer.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::exec {

/// Sorts vectors in memory: copies the input rows into a RowContainer, sorts
/// pointers to them, and copies the sorted rows out. It neither reserves
/// memory nor spills; SortBuffer adds both on top of it.
///
/// Internal to the sorting code in velox/exec: the interface may change as
/// the sorting code is reorganized.
class Sorter {
 public:
  /// Sorts rows of 'inputType' by the columns at 'sortColumnIndices', in the
  /// order of 'sortCompareFlags'. Allocates the rows from 'pool'.
  Sorter(
      const RowTypePtr& inputType,
      const std::vector<column_index_t>& sortColumnIndices,
      const std::vector<CompareFlags>& sortCompareFlags,
      common::PrefixSortConfig prefixSortConfig,
      memory::MemoryPool* pool);

  /// The runtime stat with the number of rows that sort() found already in
  /// sort order, and so output without sorting.
  static constexpr std::string_view kNumPresortedRows{"numPresortedRows"};

  /// Copies the rows of 'input' into the row container. Not allowed after
  /// sort().
  void addInput(const VectorPtr& input);

  /// Sorts the rows added so far. Skips the sort if they are already in sort
  /// order, so that rows that tie on the sort columns stay in input order.
  /// Allowed once, until clear().
  void sort();

  /// Returns true after sort(), until clear(), if there were rows to sort.
  bool hasSortedRows() const {
    return !sortedRows_.empty();
  }

  /// Returns the sorted rows that getOutput() has not returned yet.
  std::span<char* const> remainingSortedRows() const {
    return std::span(sortedRows_).subspan(numOutputRows_);
  }

  /// Copies the next 'output.size()' sorted rows into 'output', which has
  /// the input type.
  void getOutput(RowVector& output);

  /// Frees the rows and the sort order. Allows addInput() and sort() again.
  void clear();

  /// The rows, with the sort columns first, then the other columns in input
  /// order.
  RowContainer* rowContainer() const {
    return data_.get();
  }

  /// The type of the rows in rowContainer().
  const RowTypePtr& rowContainerType() const {
    return rowContainerType_;
  }

  /// Maps the columns of rowContainer() to the columns of the input.
  const std::vector<IdentityProjection>& columnMap() const {
    return columnMap_;
  }

  const std::vector<CompareFlags>& sortCompareFlags() const {
    return sortCompareFlags_;
  }

  /// Returns the most bytes that sort() may allocate for the rows added so
  /// far.
  uint64_t sortRequiredBytes() const;

 private:
  const std::vector<CompareFlags> sortCompareFlags_;
  const common::PrefixSortConfig prefixSortConfig_;
  memory::MemoryPool* const pool_;

  // Maps the columns of 'data_' to the columns of the input.
  std::vector<IdentityProjection> columnMap_;

  // The type of the rows in 'data_'.
  RowTypePtr rowContainerType_;

  // The input rows, with the sort columns first.
  std::unique_ptr<RowContainer> data_;

  // Pointers to the rows of 'data_' in sort order, set by sort().
  std::vector<char*, memory::StlAllocator<char*>> sortedRows_;

  // The number of rows of 'sortedRows_' that getOutput() has returned.
  size_t numOutputRows_{0};

  // Set by sort(), even when there are no rows to sort, until clear().
  bool sorted_{false};
};

} // namespace facebook::velox::exec
