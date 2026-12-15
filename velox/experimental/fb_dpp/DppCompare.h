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

#include <map>
#include <string>
#include <vector>

#include "velox/vector/ComplexVector.h"

namespace facebook::velox::fb_dpp {

/// Result of comparing the rows of two dataframe outputs.
struct RowComparison {
  int64_t expectedRows{0};
  int64_t actualRows{0};
  // Expected rows with an actual row of the same key.
  int64_t matched{0};
  // Expected rows without an actual row.
  int64_t missing{0};
  // Actual rows without an expected row.
  int64_t extra{0};
  // Matched rows that differ, by column.
  std::map<std::string, int64_t> columnMismatches;
  // Descriptions of the first differences.
  std::vector<std::string> examples;

  int64_t numMismatchedValues() const;

  /// True if every expected row is matched with equal values. With
  /// 'allowExtra', the actual rows may be a superset, e.g. when the expected
  /// rows were sampled by rand() and the actual ones were not.
  bool equal(bool allowExtra) const;

  std::string toString() const;
};

struct CompareOptions {
  // Columns that identify a row. Empty to match rows by all their values.
  std::vector<std::string> keyColumns;
  // Number of differences to describe.
  int32_t maxExamples{10};
  // If true, the descriptions of differences hold the values.
  bool printValues{false};
};

/// Matches the rows of 'actual' to the rows of 'expected' by the key columns
/// and compares the columns of matched rows by name. 'expected' and 'actual'
/// have the same column names and types.
RowComparison compareRows(
    const std::vector<RowVectorPtr>& expected,
    const std::vector<RowVectorPtr>& actual,
    const CompareOptions& options);

} // namespace facebook::velox::fb_dpp
