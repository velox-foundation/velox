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

#include "velox/experimental/fb_dpp/DppCompare.h"

#include <fmt/format.h>
#include <folly/container/F14Map.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::fb_dpp {
namespace {

struct RowRef {
  int32_t batch;
  vector_size_t row;
};

// The positions of 'columns' in 'type'. All columns if 'columns' is empty.
std::vector<column_index_t> keyChannels(
    const RowType& type,
    const std::vector<std::string>& columns) {
  std::vector<column_index_t> channels;
  if (columns.empty()) {
    for (column_index_t i = 0; i < type.size(); ++i) {
      channels.push_back(i);
    }
    return channels;
  }
  for (const auto& column : columns) {
    channels.push_back(type.getChildIdx(column));
  }
  return channels;
}

uint64_t keyHash(
    const RowVector& batch,
    vector_size_t row,
    const std::vector<column_index_t>& channels) {
  uint64_t hash = 0;
  for (auto channel : channels) {
    hash = bits::hashMix(hash, batch.childAt(channel)->hashValueAt(row));
  }
  return hash;
}

bool keysEqual(
    const RowVector& left,
    vector_size_t leftRow,
    const std::vector<column_index_t>& leftChannels,
    const RowVector& right,
    vector_size_t rightRow,
    const std::vector<column_index_t>& rightChannels) {
  for (auto i = 0; i < leftChannels.size(); ++i) {
    if (!left.childAt(leftChannels[i])
             ->equalValueAt(
                 right.childAt(rightChannels[i]).get(),
                 leftRow,
                 rightRow,
                 CompareFlags::NullHandlingMode::kNullAsValue)
             .value_or(false)) {
      return false;
    }
  }
  return true;
}

} // namespace

int64_t RowComparison::numMismatchedValues() const {
  int64_t total = 0;
  for (const auto& [column, count] : columnMismatches) {
    total += count;
  }
  return total;
}

bool RowComparison::equal(bool allowExtra) const {
  return missing == 0 && (allowExtra || extra == 0) &&
      numMismatchedValues() == 0;
}

std::string RowComparison::toString() const {
  std::string result = fmt::format(
      "expected rows {}, actual rows {}, matched {}, missing {}, extra {}, "
      "differing values {}",
      expectedRows,
      actualRows,
      matched,
      missing,
      extra,
      numMismatchedValues());
  for (const auto& [column, count] : columnMismatches) {
    result += fmt::format("\n  column {}: {} rows differ", column, count);
  }
  for (const auto& example : examples) {
    result += "\n  " + example;
  }
  return result;
}

RowComparison compareRows(
    const std::vector<RowVectorPtr>& expected,
    const std::vector<RowVectorPtr>& actual,
    const CompareOptions& options) {
  RowComparison result;
  if (expected.empty() || actual.empty()) {
    for (const auto& batch : expected) {
      result.expectedRows += batch->size();
    }
    for (const auto& batch : actual) {
      result.actualRows += batch->size();
    }
    result.missing = result.expectedRows;
    result.extra = result.actualRows;
    return result;
  }
  const auto& expectedType = asRowType(expected[0]->type());
  const auto& actualType = asRowType(actual[0]->type());
  const auto expectedKeys = keyChannels(*expectedType, options.keyColumns);
  const auto actualKeys = options.keyColumns.empty()
      ? expectedKeys
      : keyChannels(*actualType, options.keyColumns);
  // For each expected column, the actual column of the same name.
  std::vector<column_index_t> actualColumns;
  for (const auto& name : expectedType->names()) {
    auto index = actualType->getChildIdxIfExists(name);
    VELOX_USER_CHECK(
        index.has_value(), "No column {} in the actual rows", name);
    actualColumns.push_back(*index);
  }

  folly::F14FastMap<uint64_t, std::vector<RowRef>> expectedByKey;
  for (auto batch = 0; batch < expected.size(); ++batch) {
    for (vector_size_t row = 0; row < expected[batch]->size(); ++row) {
      expectedByKey[keyHash(*expected[batch], row, expectedKeys)].push_back(
          {batch, row});
      ++result.expectedRows;
    }
  }
  auto addExample = [&](std::string text) {
    if (result.examples.size() < options.maxExamples) {
      result.examples.push_back(std::move(text));
    }
  };
  for (const auto& actualBatch : actual) {
    for (vector_size_t row = 0; row < actualBatch->size(); ++row) {
      ++result.actualRows;
      auto it = expectedByKey.find(keyHash(*actualBatch, row, actualKeys));
      if (it == expectedByKey.end()) {
        ++result.extra;
        continue;
      }
      auto& candidates = it->second;
      auto match = std::find_if(
          candidates.begin(), candidates.end(), [&](const RowRef& ref) {
            return keysEqual(
                *expected[ref.batch],
                ref.row,
                expectedKeys,
                *actualBatch,
                row,
                actualKeys);
          });
      if (match == candidates.end()) {
        ++result.extra;
        continue;
      }
      const auto& expectedBatch = *expected[match->batch];
      const auto expectedRow = match->row;
      candidates.erase(match);
      ++result.matched;
      for (column_index_t i = 0; i < actualColumns.size(); ++i) {
        const auto& expectedColumn = expectedBatch.childAt(i);
        const auto& actualColumn = actualBatch->childAt(actualColumns[i]);
        if (expectedColumn
                ->equalValueAt(
                    actualColumn.get(),
                    expectedRow,
                    row,
                    CompareFlags::NullHandlingMode::kNullAsValue)
                .value_or(false)) {
          continue;
        }
        const auto& name = expectedType->nameOf(i);
        ++result.columnMismatches[name];
        addExample(
            options.printValues ? fmt::format(
                                      "{}: expected {} actual {}",
                                      name,
                                      expectedColumn->toString(expectedRow),
                                      actualColumn->toString(row))
                                : fmt::format(
                                      "{}: differs in actual row {}",
                                      name,
                                      result.actualRows - 1));
      }
    }
  }
  result.missing = result.expectedRows - result.matched;
  return result;
}

} // namespace facebook::velox::fb_dpp
