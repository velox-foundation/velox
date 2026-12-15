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

#include "velox/experimental/wave/dwio/parquet/ParquetSchema.h"

#include <folly/container/F14Set.h>

#include "velox/dwio/nimble/common/Types.h"

namespace facebook::velox::wave {

using nimble::CompressionType;
using nimble::ScalarKind;
using parquet::ParquetTypeWithId;

namespace {

nimble::ScalarKind scalarKind(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
      return ScalarKind::Bool;
    case TypeKind::TIMESTAMP:
    case TypeKind::HUGEINT:
      // The stream is laid out by ParquetPageStream, which knows the type.
      return ScalarKind::Int64;
    case TypeKind::TINYINT:
      return ScalarKind::Int8;
    case TypeKind::SMALLINT:
      return ScalarKind::Int16;
    case TypeKind::INTEGER:
      return ScalarKind::Int32;
    case TypeKind::BIGINT:
      return ScalarKind::Int64;
    case TypeKind::REAL:
      return ScalarKind::Float;
    case TypeKind::DOUBLE:
      return ScalarKind::Double;
    case TypeKind::VARCHAR:
      return ScalarKind::String;
    case TypeKind::VARBINARY:
      return ScalarKind::Binary;
    default:
      // Fails when the values are read, see ParquetSplitReader::plan().
      return ScalarKind::Undefined;
  }
}

} // namespace

ParquetSchema::ParquetSchema(
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType) {
  addColumn(
      *std::dynamic_pointer_cast<const ParquetTypeWithId>(fileType),
      -1,
      nimbleType_);
}

int32_t ParquetSchema::addColumn(
    const ParquetTypeWithId& type,
    int32_t parent,
    std::shared_ptr<const nimble::Type>& nimbleType) {
  const auto index = static_cast<int32_t>(columns_.size());
  columns_.emplace_back();
  ParquetColumn column;
  column.type = &type;
  column.parent = parent;
  const auto kind = type.type()->kind();
  const bool isRepeated = kind == TypeKind::ARRAY || kind == TypeKind::MAP;
  const int32_t maxDefine = static_cast<int32_t>(type.maxDefine_);
  const int32_t maxRepeat = static_cast<int32_t>(type.maxRepeat_);
  if (parent >= 0) {
    // The levels of an array or map are those of its repeated group, one
    // above those of the array or map itself.
    column.nonNullDefine = isRepeated ? maxDefine - 1 : maxDefine;
    column.rowDefine = column.nonNullDefine - (type.isOptional_ ? 1 : 0);
    column.rowRepeat = isRepeated ? maxRepeat - 1 : maxRepeat;
    const auto& parentColumn = columns_[parent];
    const bool parentRepeated = parentColumn.type->type()->isArray() ||
        parentColumn.type->type()->isMap();
    const int32_t expectedDefine = parentRepeated ? parentColumn.elementDefine
                                                  : parentColumn.nonNullDefine;
    const int32_t expectedRepeat =
        parentRepeated ? parentColumn.elementRepeat : parentColumn.rowRepeat;
    if (column.rowDefine != expectedDefine ||
        column.rowRepeat != expectedRepeat) {
      VELOX_NYI(
          "Parquet schema not supported in the Wave Parquet reader: {}",
          type.name_);
    }
  }
  if (isRepeated) {
    column.elementDefine = maxDefine;
    column.elementRepeat = maxRepeat;
  }
  // The children read the levels of 'column'. 'columns_' may grow while they
  // are added.
  columns_[index] = std::move(column);
  std::vector<std::shared_ptr<const nimble::Type>> children(type.size());
  for (auto i = 0; i < type.size(); ++i) {
    const auto child = addColumn(type.parquetChildAt(i), index, children[i]);
    columns_[index].children.push_back(child);
  }
  const auto streamId = static_cast<uint32_t>(index);
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ROW:
      nimbleType = std::make_shared<nimble::RowType>(
          nimble::StreamDescriptor(streamId, ScalarKind::Bool),
          type.type()->asRow().names(),
          std::move(children));
      break;
    case TypeKind::ARRAY:
      VELOX_CHECK_EQ(children.size(), 1);
      nimbleType = std::make_shared<nimble::ArrayType>(
          nimble::StreamDescriptor(streamId, ScalarKind::UInt32),
          std::move(children[0]));
      break;
    case TypeKind::MAP:
      VELOX_CHECK_EQ(children.size(), 2);
      nimbleType = std::make_shared<nimble::MapType>(
          nimble::StreamDescriptor(streamId, ScalarKind::UInt32),
          std::move(children[0]),
          std::move(children[1]));
      break;
    default:
      nimbleType = std::make_shared<nimble::ScalarType>(
          nimble::StreamDescriptor(streamId, scalarKind(kind)));
      break;
  }
  return index;
}

template <typename Predicate>
int32_t ParquetSchema::firstLeaf(int32_t column, Predicate predicate) const {
  const auto& parquetColumn = columns_[column];
  if (parquetColumn.isLeaf()) {
    return predicate(column) ? column : -1;
  }
  for (auto child : parquetColumn.children) {
    if (auto leaf = firstLeaf(child, predicate); leaf >= 0) {
      return leaf;
    }
  }
  return -1;
}

ParquetStreamPlan ParquetSchema::plan(
    const std::vector<uint32_t>& streamIds) const {
  ParquetStreamPlan plan;
  plan.streamIds = streamIds;
  folly::F14FastSet<int32_t> selected(streamIds.begin(), streamIds.end());
  // Leaf column -> whether its values are read.
  folly::F14FastMap<int32_t, bool> leaves;
  for (auto id : streamIds) {
    VELOX_CHECK_LT(id, columns_.size());
    const auto column = static_cast<int32_t>(id);
    if (columns_[column].isLeaf()) {
      leaves[column] = true;
      continue;
    }
    auto source = firstLeaf(
        column, [&](int32_t leaf) { return selected.contains(leaf); });
    if (source < 0) {
      source = firstLeaf(column, [](int32_t /*leaf*/) { return true; });
    }
    VELOX_CHECK_GE(source, 0);
    plan.levelSources[id] = source;
    leaves.emplace(source, false);
  }
  for (const auto& [column, values] : leaves) {
    plan.leaves.push_back({column, values});
  }
  std::sort(
      plan.leaves.begin(),
      plan.leaves.end(),
      [](const auto& lhs, const auto& rhs) { return lhs.column < rhs.column; });
  return plan;
}

} // namespace facebook::velox::wave
