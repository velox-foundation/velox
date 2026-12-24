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

#include "velox/common/base/TreeOfLosers.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/paimon/PaimonDeletionVectorReader.h"
#include "velox/connectors/paimon/PaimonRowKind.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox::connector::paimon {

/// Layout of the rows the merge reads from primary-key files: the merge
/// columns of the table, which are the primary keys that are not partition
/// columns, the sequence fields, _SEQUENCE_NUMBER and _VALUE_KIND, and then
/// value columns. The merge columns before _VALUE_KIND order the rows of a
/// split by their values, since Paimon Java orders the rows of a key by
/// sequence fields and then by sequence number. _VALUE_KIND orders rows that
/// tie on all of them.
struct PaimonMergeLayout {
  /// Builds the layout of the merge columns of 'tableHandle' followed by
  /// 'valueColumns', which must not repeat a merge column.
  static PaimonMergeLayout create(
      const PaimonTableHandle& tableHandle,
      const RowTypePtr& valueColumns);

  /// Index of the _SEQUENCE_NUMBER column, the last column that orders rows.
  column_index_t sequenceNumberChannel() const {
    return static_cast<column_index_t>(compareFlags.size() - 1);
  }

  /// Index of the _VALUE_KIND column, which follows the columns that order
  /// rows.
  column_index_t valueKindChannel() const {
    return static_cast<column_index_t>(compareFlags.size());
  }

  /// Names and types of the columns, in the order above.
  RowTypePtr type;

  /// Name of the file row number column, which no column of the table or of
  /// 'type' has.
  std::string rowNumberColumn;

  /// 'type' followed by the BIGINT 'rowNumberColumn', which reads that may skip
  /// rows return: the zero-based position of each row in its file, counting
  /// the rows the reads skip.
  RowTypePtr typeWithRowNumbers;

  /// Number of leading key columns, which group the rows of a key.
  column_index_t numKeys{0};

  /// Compare flags of the leading columns that order rows.
  std::vector<CompareFlags> compareFlags;
};

/// Rows of one data file of a primary-key split in merge order, since Paimon
/// sorts a file by key and the rows of a key by sequence. Skips the rows
/// deleted by the deletion vector of the file.
class PaimonMergeStream final : public MergeStream {
 public:
  /// 'dataFile' must outlive the stream. 'reader' reads the columns of
  /// layout->typeWithRowNumbers from the file if 'readsRowNumbers', else
  /// those of layout->type. Unless 'maySkipRows', it reads every row. If
  /// 'maySkipRows', such as by filters on primary keys, fileRow() needs
  /// 'readsRowNumbers', and so does a deletion vector.
  /// 'runtimeStats' receives the row reader stats of 'reader' at the end of
  /// the file and must outlive the stream, or is null to drop them.
  /// 'deletionVectorReader' is null if the file has no deletion vector. Fails
  /// on a row past the number of rows the metadata of the file counts, and,
  /// unless 'maySkipRows', on a file with fewer rows.
  PaimonMergeStream(
      size_t fileIndex,
      const PaimonDataFile& dataFile,
      std::unique_ptr<connector::FileSplitReader> reader,
      bool maySkipRows,
      bool readsRowNumbers,
      dwio::common::RuntimeStats* runtimeStats,
      std::unique_ptr<PaimonDeletionVectorReader> deletionVectorReader,
      std::shared_ptr<const PaimonMergeLayout> layout,
      uint64_t batchSize,
      memory::MemoryPool* pool);

  bool hasData() const override {
    return !atEnd_;
  }

  /// Orders rows by the merge columns, with -0.0 before 0.0. Rows that tie
  /// put a DELETE or UPDATE_BEFORE row first, and then follow the file index.
  int32_t compare(const MergeStream& other) const override;

  /// Moves to the next row that is not deleted.
  void pop() {
    ++row_;
    skipDeletedRows();
  }

  /// Index of the file among the data files of the split.
  size_t fileIndex() const {
    return fileIndex_;
  }

  /// LSM level of the file.
  int32_t level() const {
    return dataFile_.level;
  }

  /// Zero-based position of the current row in the file, counting the rows
  /// the reader skips. Needs 'readsRowNumbers' if 'maySkipRows'.
  uint64_t fileRow() const {
    if (rowNumbers_ != nullptr) {
      return rowNumbers_->valueAt(row_);
    }
    VELOX_DCHECK(!maySkipRows_);
    return batchStartRow_ + row_;
  }

  /// Batch of the current row. A read never reuses a batch that is still
  /// held, so rows of earlier batches stay readable while their batches are
  /// held.
  const RowVectorPtr& batch() const {
    return batch_;
  }

  /// Index of the current row in batch().
  vector_size_t row() const {
    return row_;
  }

  /// Returns true if the current row has the same primary key as row 'row' of
  /// 'batch', a batch of a stream of the same split. Compares the leading
  /// PaimonMergeLayout::numKeys columns. -0.0 and 0.0 are different keys.
  bool hasSameKey(const RowVector& batch, vector_size_t row) const;

  /// Kind of the current row.
  PaimonRowKind rowKind() const {
    return paimonRowKindFromValue(
        rawRowKinds_ != nullptr ? rawRowKinds_[row_]
                                : rowKinds_->valueAt(row_));
  }

  /// Returns true if the current row is a DELETE or UPDATE_BEFORE.
  bool isRetract() const;

  /// Number of rows the reads of the file scanned that the stream skips: those
  /// the filters of the reads drop and those the deletion vector deletes. With
  /// the rows the stream returns, they make up the rows the reads scanned.
  uint64_t numSkippedRows() const {
    return numSkippedRows_;
  }

 private:
  // Compares the values at rows 'leftRow' of 'left' and 'rightRow' of
  // 'right', the values of flat vectors of one type, in ascending order.
  using CompareValues = int32_t (*)(
      const void* left,
      vector_size_t leftRow,
      const void* right,
      vector_size_t rightRow);

  // A column of batch_ that orders rows. 'values' holds the values of a flat
  // column without nulls whose type has a CompareValues, which compare()
  // reads without the virtual calls of BaseVector::compare(), and is null
  // otherwise. 'bigints' holds them too if they are BIGINT values, which
  // compare() compares inline, as keys and sequence numbers mostly are.
  struct OrderColumn {
    const BaseVector* vector{nullptr};
    const void* values{nullptr};
    const int64_t* bigints{nullptr};
  };

  // Moves from row_ past deleted rows, reading batches as needed. Sets atEnd_
  // past the last row.
  void skipDeletedRows();

  // Reads the next batch. Returns false at the end of the file.
  bool loadBatch();

  // Sets deletedRows_ for the rows of batch_ the deletion vector deletes.
  void readDeletedRows();

  // Position of the file in the split, which orders rows that tie.
  const size_t fileIndex_;
  // File the stream reads, named in error messages.
  const PaimonDataFile& dataFile_;
  // Reads the columns of 'readType_' from the file.
  const std::unique_ptr<connector::FileSplitReader> reader_;
  // True if 'reader_' may skip rows, so a read may return fewer rows than it
  // scans, or none.
  const bool maySkipRows_;
  // True if 'reader_' returns the file row number of each row it returns.
  const bool readsRowNumbers_;
  // Receives the row reader stats of 'reader_' at the end of the file, or
  // null to drop them.
  dwio::common::RuntimeStats* const runtimeStats_;
  // Layout of the rows of batch_, shared by the streams of a split.
  const std::shared_ptr<const PaimonMergeLayout> layout_;
  // Columns 'reader_' returns: those of 'layout_', followed by the row number
  // column if readsRowNumbers_.
  const RowTypePtr readType_;
  // Maximum number of rows a read returns.
  const uint64_t batchSize_;
  // Pool of the batches the reads return.
  memory::MemoryPool* const pool_;
  // CompareValues of each column that orders rows, or null for a type that
  // compares otherwise, such as with a custom comparison.
  const std::vector<CompareValues> compareValues_;
  // Reads the deletion vector of the file, or null if the file has none.
  const std::unique_ptr<PaimonDeletionVectorReader> deletionVectorReader_;
  // Bitmap of the rows of batch_ the deletion vector deletes, valid if
  // hasDeletedRows_.
  const BufferPtr deletedRows_;

  // Bitmap of the deleted rows among the file rows from the first to the last
  // row of batch_, skipped rows included, for reads that return row numbers.
  // Allocated on the first such batch with deletes and reused for later
  // batches.
  BufferPtr spanDeletedRows_;

  // True if the deletion vector may delete rows of batch_.
  bool hasDeletedRows_{false};

  // Rows of the last read, or null past the end of the file. Holds the
  // columns of 'layout_' only.
  RowVectorPtr batch_;
  // Output of the last read, which holds the row number column after the
  // columns of batch_. Null unless readsRowNumbers_.
  VectorPtr readBatch_;
  // File position of each row of batch_. Null unless readsRowNumbers_.
  const SimpleVector<int64_t>* rowNumbers_{nullptr};
  // File position of the first row of batch_, unless maySkipRows_.
  uint64_t batchStartRow_{0};
  // Number of rows in batch_.
  vector_size_t numBatchRows_{0};
  // Index of the current row in batch_.
  vector_size_t row_{0};
  // Columns of batch_ that order rows, and its row kinds, also as an array if
  // the column of row kinds is flat.
  std::vector<OrderColumn> orderColumns_;
  const SimpleVector<int8_t>* rowKinds_{nullptr};
  const int8_t* rawRowKinds_{nullptr};
  // True once the file has no row left that is not deleted.
  bool atEnd_{false};
  // Rows the reads scanned that the stream skipped, as numSkippedRows()
  // describes.
  uint64_t numSkippedRows_{0};
};

} // namespace facebook::velox::connector::paimon
