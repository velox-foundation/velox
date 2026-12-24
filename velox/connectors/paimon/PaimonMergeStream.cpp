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
#include "velox/connectors/paimon/PaimonMergeStream.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "velox/common/base/BitUtil.h"
#include "velox/dwio/common/BufferUtil.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::connector::paimon {
namespace {

// Returns true if a row of 'vector' is null.
bool hasNulls(const BaseVector& vector) {
  DecodedVector decoded(vector);
  const auto* nulls = decoded.nulls();
  return nulls != nullptr &&
      !bits::isAllSet(nulls, 0, vector.size(), bits::kNotNull);
}

// Checks that the key, _SEQUENCE_NUMBER and _VALUE_KIND columns of a merge
// read have no nulls. Columns missing from the file read as nulls, and null
// keys would merge unrelated rows into one key. Velox does not yet support
// Paimon tables with nullable primary keys (primary-key.nullable = true).
void checkMergeColumnsNotNull(
    const RowVector& batch,
    const PaimonMergeLayout& layout,
    std::string_view path) {
  for (column_index_t i = 0; i < layout.numKeys; ++i) {
    VELOX_USER_CHECK(
        !hasNulls(*batch.childAt(i)),
        "Paimon primary-key file must have a non-null {} column: {}",
        layout.type->nameOf(i),
        path);
  }
  VELOX_USER_CHECK(
      !hasNulls(*batch.childAt(layout.sequenceNumberChannel())),
      "Paimon primary-key file must have a non-null _SEQUENCE_NUMBER "
      "column: {}",
      path);
  VELOX_USER_CHECK(
      !hasNulls(*batch.childAt(layout.valueKindChannel())),
      "Paimon primary-key file must have a non-null _VALUE_KIND column: {}",
      path);
}

// Compares values of type T as SimpleVector::compare() does in ascending
// order.
template <typename T>
int32_t compareValues(
    const void* left,
    vector_size_t leftRow,
    const void* right,
    vector_size_t rightRow) {
  const auto& leftValue = static_cast<const T*>(left)[leftRow];
  const auto& rightValue = static_cast<const T*>(right)[rightRow];
  return leftValue < rightValue ? -1 : (leftValue == rightValue ? 0 : 1);
}

// Returns compareValues<T> of the type of each column of 'layout' that orders
// rows, or nullptr for a type that compares otherwise: with a custom
// comparison, floating-point types, whose NaNs sort last, and booleans, whose
// flat values are bits.
template <typename CompareValues>
std::vector<CompareValues> makeCompareValues(const PaimonMergeLayout& layout) {
  std::vector<CompareValues> result;
  for (column_index_t i = 0; i < layout.compareFlags.size(); ++i) {
    const auto& type = *layout.type->childAt(i);
    if (type.providesCustomComparison()) {
      result.push_back(nullptr);
      continue;
    }
    switch (type.kind()) {
      case TypeKind::TINYINT:
        result.push_back(&compareValues<int8_t>);
        break;
      case TypeKind::SMALLINT:
        result.push_back(&compareValues<int16_t>);
        break;
      case TypeKind::INTEGER:
        result.push_back(&compareValues<int32_t>);
        break;
      case TypeKind::BIGINT:
        result.push_back(&compareValues<int64_t>);
        break;
      case TypeKind::HUGEINT:
        result.push_back(&compareValues<int128_t>);
        break;
      case TypeKind::TIMESTAMP:
        result.push_back(&compareValues<Timestamp>);
        break;
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        result.push_back(&compareValues<StringView>);
        break;
      case TypeKind::BOOLEAN:
      case TypeKind::REAL:
      case TypeKind::DOUBLE:
      case TypeKind::ARRAY:
      case TypeKind::MAP:
      case TypeKind::ROW:
      case TypeKind::UNKNOWN:
      case TypeKind::FUNCTION:
      case TypeKind::OPAQUE:
      case TypeKind::INVALID:
        result.push_back(nullptr);
        break;
      default:
        VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(type.kind()));
    }
  }
  return result;
}

// Returns a name for the file row number column that no column of 'rowType',
// the columns of the table, has. A partition column of the same name would
// replace the row numbers with its value.
std::string rowNumberColumnName(const RowType& rowType) {
  std::string name{"_row_number"};
  while (rowType.containsChild(name)) {
    name.insert(0, "_");
  }
  return name;
}

} // namespace

// static
PaimonMergeLayout PaimonMergeLayout::create(
    const PaimonTableHandle& tableHandle,
    const RowTypePtr& valueColumns) {
  const auto& rowType = tableHandle.rowType();
  const auto& keys = tableHandle.nonPartitionPrimaryKeys();
  const auto& partitionKeys = tableHandle.partitionKeys();
  const auto& options = tableHandle.mergeOptions();
  const auto contains = [](const std::vector<std::string>& names,
                           const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };

  PaimonMergeLayout layout;
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  for (const auto& key : keys) {
    names.push_back(key);
    types.push_back(rowType->findChild(key));
    layout.compareFlags.push_back({.nullsFirst = true, .ascending = true});
  }
  layout.numKeys = static_cast<column_index_t>(keys.size());
  // Keys compare equal within a key, and partition columns within a split.
  for (const auto& field : options.sequenceFields) {
    if (contains(keys, field) || contains(partitionKeys, field)) {
      continue;
    }
    names.push_back(field);
    types.push_back(rowType->findChild(field));
    // Paimon Java puts nulls first in either order.
    layout.compareFlags.push_back(
        {.nullsFirst = true, .ascending = options.sequenceFieldsAscending});
  }
  names.emplace_back(kSequenceNumberColumn);
  types.push_back(BIGINT());
  layout.compareFlags.push_back({.nullsFirst = true, .ascending = true});
  names.emplace_back(kValueKindColumn);
  types.push_back(TINYINT());
  for (column_index_t i = 0; i < valueColumns->size(); ++i) {
    const auto& name = valueColumns->nameOf(i);
    VELOX_CHECK(
        !contains(names, name), "Duplicate Paimon merge column: {}", name);
    names.push_back(name);
    types.push_back(valueColumns->childAt(i));
  }
  layout.rowNumberColumn = rowNumberColumnName(*rowType);
  layout.type = ROW(names, types);
  names.push_back(layout.rowNumberColumn);
  types.push_back(BIGINT());
  layout.typeWithRowNumbers = ROW(std::move(names), std::move(types));
  return layout;
}

PaimonMergeStream::PaimonMergeStream(
    size_t fileIndex,
    const PaimonDataFile& dataFile,
    std::unique_ptr<connector::FileSplitReader> reader,
    bool maySkipRows,
    bool readsRowNumbers,
    dwio::common::RuntimeStats* runtimeStats,
    std::unique_ptr<PaimonDeletionVectorReader> deletionVectorReader,
    std::shared_ptr<const PaimonMergeLayout> layout,
    uint64_t batchSize,
    memory::MemoryPool* pool)
    : fileIndex_(fileIndex),
      dataFile_(dataFile),
      reader_(std::move(reader)),
      maySkipRows_(maySkipRows),
      readsRowNumbers_(readsRowNumbers),
      runtimeStats_(runtimeStats),
      layout_(std::move(layout)),
      readType_(readsRowNumbers_ ? layout_->typeWithRowNumbers : layout_->type),
      batchSize_(batchSize),
      pool_(pool),
      compareValues_(makeCompareValues<CompareValues>(*layout_)),
      deletionVectorReader_(std::move(deletionVectorReader)),
      deletedRows_(
          deletionVectorReader_ != nullptr
              ? AlignedBuffer::allocate<uint64_t>(bits::nwords(batchSize), pool)
              : nullptr) {
  // A deletion vector deletes rows by their file positions, which a read that
  // skips rows returns only with row numbers.
  if (maySkipRows_ && !readsRowNumbers_) {
    VELOX_CHECK_NULL(deletionVectorReader_);
  }
  // An empty split, such as a missing file the session ignores or a file the
  // key filters skip, has no row reader and adds no rows.
  atEnd_ = reader_->emptySplit();
  if (!atEnd_) {
    skipDeletedRows();
  }
}

namespace {

// Orders the signs of two zeros of a REAL or DOUBLE column as Paimon Java after
// 1.4.1 does: it compares keys and sequence fields with Float.compare and
// Double.compare, which order -0.0 before 0.0, while Velox, like Paimon Java
// 1.4.1, compares them as equal. Returns a negative value if row 'row' of
// 'vector' is -0.0 and row 'otherRow' of 'otherVector' is 0.0, a positive
// value for the reverse, and 0 for other values, nulls and other types.
int32_t compareZeroSigns(
    const BaseVector& vector,
    vector_size_t row,
    const BaseVector& otherVector,
    vector_size_t otherRow) {
  const auto kind = vector.typeKind();
  if (kind != TypeKind::REAL && kind != TypeKind::DOUBLE) {
    return 0;
  }
  if (vector.isNullAt(row) || otherVector.isNullAt(otherRow)) {
    return 0;
  }
  // Widening a REAL to a double keeps the sign of a zero.
  const auto valueAt =
      [kind](const BaseVector& column, vector_size_t index) -> double {
    if (kind == TypeKind::REAL) {
      return column.asUnchecked<SimpleVector<float>>()->valueAt(index);
    }
    return column.asUnchecked<SimpleVector<double>>()->valueAt(index);
  };
  const auto value = valueAt(vector, row);
  const auto otherValue = valueAt(otherVector, otherRow);
  if (value != 0 || otherValue != 0) {
    return 0;
  }
  return static_cast<int32_t>(std::signbit(otherValue)) -
      static_cast<int32_t>(std::signbit(value));
}

} // namespace

int32_t PaimonMergeStream::compare(const MergeStream& other) const {
  const auto& otherStream = static_cast<const PaimonMergeStream&>(other);
  const auto& compareFlags = layout_->compareFlags;
  VELOX_DCHECK_EQ(orderColumns_.size(), compareFlags.size());
  VELOX_DCHECK_EQ(otherStream.orderColumns_.size(), compareFlags.size());
  for (column_index_t i = 0; i < compareFlags.size(); ++i) {
    const auto& flags = compareFlags[i];
    // NOLINTNEXTLINE(facebook-hte-MemberUncheckedArrayBounds)
    const auto& column = orderColumns_[i];
    // NOLINTNEXTLINE(facebook-hte-ParameterUncheckedArrayBounds)
    const auto& otherColumn = otherStream.orderColumns_[i];
    int32_t result;
    if (column.bigints != nullptr && otherColumn.bigints != nullptr) {
      const auto value = column.bigints[row_];
      const auto otherValue = otherColumn.bigints[otherStream.row_];
      result = value < otherValue ? -1 : (value == otherValue ? 0 : 1);
      if (!flags.ascending) {
        result = -result;
      }
    } else if (column.values != nullptr && otherColumn.values != nullptr) {
      // openBatch() sets 'values' only for a column with a CompareValues.
      VELOX_DCHECK_NOT_NULL(compareValues_[i]);
      result = compareValues_[i](
          column.values, row_, otherColumn.values, otherStream.row_);
      if (!flags.ascending) {
        result = -result;
      }
    } else {
      result = column.vector
                   ->compare(otherColumn.vector, row_, otherStream.row_, flags)
                   .value();
      if (result == 0) {
        const auto zeroSignResult = compareZeroSigns(
            *column.vector, row_, *otherColumn.vector, otherStream.row_);
        result = flags.ascending ? zeroSignResult : -zeroSignResult;
      }
    }
    if (result != 0) {
      return result;
    }
  }
  // Rows of a key tie on sequence number when two writers of a bucket restore
  // the same snapshot, since each numbers its rows from the largest sequence
  // number in the bucket. Like Paimon Java after 1.4.1, a DELETE or
  // UPDATE_BEFORE row then comes before an INSERT or UPDATE_AFTER row, so
  // deduplicate returns the latter. The file order breaks the remaining ties,
  // which keeps the result deterministic. Each file has one stream, and the
  // merge never compares a stream with itself.
  const auto retract = isRetract();
  if (retract != otherStream.isRetract()) {
    return retract ? -1 : 1;
  }
  VELOX_DCHECK_NE(fileIndex_, otherStream.fileIndex_);
  return fileIndex_ < otherStream.fileIndex_ ? -1 : 1;
}

bool PaimonMergeStream::hasSameKey(const RowVector& batch, vector_size_t row)
    const {
  for (column_index_t i = 0; i < layout_->numKeys; ++i) {
    const auto& column = orderColumns_[i];
    const auto* other = batch.childAt(i).get();
    // Key columns have no nulls. Reads the values of 'other' directly only if
    // it is flat. Other encodings, and REAL and DOUBLE, use the vector
    // fallback.
    if (column.bigints != nullptr && other->isFlatEncoding()) {
      if (column.bigints[row_] !=
          other->asUnchecked<FlatVector<int64_t>>()->rawValues()[row]) {
        return false;
      }
      continue;
    }
    if (column.values != nullptr && other->isFlatEncoding()) {
      // openBatch() sets 'values' only for a column with a CompareValues.
      VELOX_DCHECK_NOT_NULL(compareValues_[i]);
      if (compareValues_[i](column.values, row_, other->valuesAsVoid(), row) !=
          0) {
        return false;
      }
      continue;
    }
    if (!column.vector->equalValueAt(other, row_, row) ||
        compareZeroSigns(*column.vector, row_, *other, row) != 0) {
      return false;
    }
  }
  return true;
}

bool PaimonMergeStream::isRetract() const {
  return paimon::isRetract(rowKind());
}

void PaimonMergeStream::skipDeletedRows() {
  for (;;) {
    if (row_ == numBatchRows_ && !loadBatch()) {
      atEnd_ = true;
      if (runtimeStats_ != nullptr) {
        reader_->updateRuntimeStats(*runtimeStats_);
      }
      return;
    }
    if (!hasDeletedRows_ ||
        !bits::isBitSet(deletedRows_->as<uint64_t>(), row_)) {
      return;
    }
    ++row_;
    ++numSkippedRows_;
  }
}

bool PaimonMergeStream::loadBatch() {
  batchStartRow_ += numBatchRows_;
  row_ = 0;
  // Reuses the previous read unless the current key still refers to its
  // batch. batch_ shares the columns of readBatch_, so it is released first.
  VectorPtr output;
  if (batch_ != nullptr && batch_.use_count() == 1) {
    output = readsRowNumbers_ ? std::move(readBatch_) : std::move(batch_);
  }
  batch_ = nullptr;
  readBatch_ = nullptr;
  rowNumbers_ = nullptr;
  if (output == nullptr) {
    output = BaseVector::create(readType_, 0, pool_);
  }
  // A read that skips rows can return none while rows remain.
  uint64_t numScannedRows{0};
  do {
    numScannedRows = reader_->next(batchSize_, output);
    if (numScannedRows > 0) {
      numSkippedRows_ += numScannedRows - output->size();
    }
  } while (maySkipRows_ && numScannedRows > 0 && output->size() == 0);
  // The row count in the metadata of the file sizes its row selection, so the
  // file must have as many rows. Checking each batch below fails before a row
  // past the count can be selected. A read that skips rows cannot tell a file
  // with fewer rows. A reader at the end of the file may leave 'output' null,
  // so the end is checked before 'output' is read.
  if (numScannedRows == 0) {
    if (!maySkipRows_) {
      VELOX_USER_CHECK_EQ(
          batchStartRow_,
          dataFile_.rowCount,
          "Paimon data file row count must match its metadata: {}",
          dataFile_.path);
    }
    numBatchRows_ = 0;
    return false;
  }
  numBatchRows_ = static_cast<vector_size_t>(output->size());
  auto& children = output->asChecked<RowVector>()->children();
  for (auto& child : children) {
    child = BaseVector::loadedVectorShared(child);
  }
  if (readsRowNumbers_) {
    rowNumbers_ = children.back()->asChecked<SimpleVector<int64_t>>();
    VELOX_USER_CHECK_LE(
        static_cast<uint64_t>(rowNumbers_->valueAt(numBatchRows_ - 1)) + 1,
        dataFile_.rowCount,
        "Paimon data file row count must match its metadata: {}",
        dataFile_.path);
    batch_ = std::make_shared<RowVector>(
        pool_,
        layout_->type,
        /*nulls=*/nullptr,
        numBatchRows_,
        std::vector<VectorPtr>(children.begin(), children.end() - 1));
    readBatch_ = std::move(output);
  } else {
    if (!maySkipRows_) {
      VELOX_USER_CHECK_LE(
          batchStartRow_ + numBatchRows_,
          dataFile_.rowCount,
          "Paimon data file row count must match its metadata: {}",
          dataFile_.path);
      VELOX_CHECK_EQ(numScannedRows, numBatchRows_);
    }
    batch_ = std::static_pointer_cast<RowVector>(output);
  }
  checkMergeColumnsNotNull(*batch_, *layout_, dataFile_.path);
  // Loaded TINYINT vectors of any encoding are SimpleVector<int8_t>.
  const auto& rowKinds = *batch_->childAt(layout_->valueKindChannel());
  rowKinds_ = rowKinds.asChecked<SimpleVector<int8_t>>();
  rawRowKinds_ = rowKinds.isFlatEncoding()
      ? rowKinds.asUnchecked<FlatVector<int8_t>>()->rawValues()
      : nullptr;
  orderColumns_.clear();
  for (column_index_t i = 0; i < layout_->compareFlags.size(); ++i) {
    const auto* vector = batch_->childAt(i).get();
    // checkMergeColumnsNotNull() leaves nulls only in sequence fields.
    const bool mayHaveNulls = i >= layout_->numKeys &&
        i != layout_->sequenceNumberChannel() && vector->mayHaveNulls();
    const bool readValues = compareValues_[i] != nullptr &&
        vector->isFlatEncoding() && !mayHaveNulls;
    const auto* values = readValues ? vector->valuesAsVoid() : nullptr;
    orderColumns_.push_back(
        {vector,
         values,
         values != nullptr && vector->typeKind() == TypeKind::BIGINT
             ? static_cast<const int64_t*>(values)
             : nullptr});
  }
  readDeletedRows();
  return true;
}

void PaimonMergeStream::readDeletedRows() {
  hasDeletedRows_ =
      deletionVectorReader_ != nullptr && !deletionVectorReader_->noMoreData();
  if (!hasDeletedRows_) {
    return;
  }
  auto* deleted = deletedRows_->asMutable<uint64_t>();
  std::memset(deleted, 0, bits::nwords(numBatchRows_) * sizeof(uint64_t));
  if (rowNumbers_ == nullptr) {
    deletionVectorReader_->readDeletePositions(
        batchStartRow_, numBatchRows_, deletedRows_);
    return;
  }
  // The deletion vector reads increasing ranges of file rows, so read every
  // file row that batch_ spans, skipped rows included. Each row of batch_ then
  // takes the bit at its offset from the first row.
  const auto firstRow = rowNumbers_->valueAt(0);
  const auto numSpanRows = static_cast<uint64_t>(
      rowNumbers_->valueAt(numBatchRows_ - 1) - firstRow + 1);
  const auto numSpanWords = bits::nwords(numSpanRows);
  dwio::common::ensureCapacity<uint64_t>(spanDeletedRows_, numSpanWords, pool_);
  auto* spanDeleted = spanDeletedRows_->asMutable<uint64_t>();
  std::memset(spanDeleted, 0, numSpanWords * sizeof(uint64_t));
  deletionVectorReader_->readDeletePositions(
      static_cast<uint64_t>(firstRow), numSpanRows, spanDeletedRows_);
  for (vector_size_t row = 0; row < numBatchRows_; ++row) {
    if (bits::isBitSet(spanDeleted, rowNumbers_->valueAt(row) - firstRow)) {
      bits::setBit(deleted, row);
    }
  }
}

} // namespace facebook::velox::connector::paimon
