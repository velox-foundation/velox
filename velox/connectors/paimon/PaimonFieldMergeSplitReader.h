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

#include "velox/connectors/paimon/PaimonMergeFunction.h"
#include "velox/connectors/paimon/PaimonSplitReader.h"

namespace facebook::velox::connector::paimon {

/// Merge-on-read reader for primary-key splits of the partial-update and
/// aggregation merge engines that are not rawConvertible. Merges the rows of
/// each key into one row by column with PaimonMergeFunction. Also merges the
/// keys of the deduplicate and first-row merge engines, whose merges pick a
/// row of each key as PaimonMergeSplitReader does, for the reads that need the
/// merged rows in key order, such as compactions.
///
/// Reads the merge columns, every column the scan reads and the columns the
/// merge function needs to merge them from all files at once, in merge order
/// as PaimonMergeSplitReader does, and buffers the rows of a key. As in Paimon
/// Java, a key with one row returns the row unmerged. A key with more rows
/// passes to the merge function the rows the lookup rule keeps when compaction
/// looks up keys, as Paimon Java's LookupMergeFunction does, and its merged row
/// takes the sequence number of the last of them that the merge function does
/// not skip, or 0 if it skips them all. A key whose single or merged row is a
/// DELETE or UPDATE_BEFORE is dropped, as Paimon Java's DropDeleteReader does,
/// unless the scan reads rowkind or _SEQUENCE_NUMBER, as Paimon Java's
/// audit_log table keeps such rows. Rows deleted by a deletion vector take no
/// part. The rows of each snapshot of an incremental split merge on their own,
/// with the DELETE and UPDATE_BEFORE rows that the merges return dropped, and
/// the merged row of beforeFiles returns as a DELETE row, as Paimon Java's
/// IncrementalChangelogReadProvider returns it. The reads apply the filters
/// that read only primary keys that are not partition columns, as
/// PaimonMergeSplitReader's merge reads do. The merged rows then take every
/// filter, sampling and partition values of the scan.
class PaimonFieldMergeSplitReader : public PaimonSplitReader {
 public:
  /// @param timestampPrecision Precision of the TIMESTAMP values that the
  /// merge reads and returns, or nullopt for the precision of the session
  /// property 'reader.timestamp_unit'.
  PaimonFieldMergeSplitReader(
      std::shared_ptr<const PaimonConnectorSplit> paimonSplit,
      const std::shared_ptr<const PaimonTableHandle>& tableHandle,
      const std::unordered_map<std::string, connector::FileColumnHandlePtr>*
          partitionKeys,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<const connector::FileConfig>& fileConfig,
      const RowTypePtr& readerOutputType,
      const std::shared_ptr<io::IoStatistics>& dataIoStats,
      const std::shared_ptr<io::IoStatistics>& metadataIoStats,
      const std::shared_ptr<IoStats>& ioStats,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const std::shared_ptr<common::ScanSpec>& scanSpec,
      std::optional<TimestampPrecision> timestampPrecision);

  /// Merges keys into up to 'size' rows and returns the rows that pass the
  /// filters in 'output'. Returns the number of file rows the reads scanned:
  /// those merged and those the reads dropped by filters or deletion vectors.
  /// Returns 0 only at the end of the split.
  uint64_t next(uint64_t size, VectorPtr& output) override;

 private:
  // A row of the current key. Holding its batch keeps the row readable after
  // its stream moves on.
  struct KeyRow {
    RowVectorPtr batch;
    vector_size_t row;
    int32_t level;
    PaimonRowKind kind;
    // Index of the data file of the row among files().
    size_t fileIndex;
    // Whether the row comes from one of the beforeFiles of the split.
    bool beforeFile;
  };

  // Sets the partition values of the scan and opens the file streams, which
  // read 'batchSize' rows at a time. Returns false if the split returns no
  // row: a partition value fails its filter, or no file has rows to read.
  bool open(uint64_t batchSize);

  // Returns merged_, ready for 'numRows' merged rows. Reuses the vector of the
  // previous call unless something still refers to its columns.
  RowVector* ensureMergeVector(vector_size_t numRows);

  // Writes the rows of the current key, if any, from row numOutputRows_ of
  // 'output' on, and clears the rows of the key. 'output' must have room for a
  // row. A key of an incremental split may return a row of beforeFiles and one
  // of dataFiles, so if the first fills 'output', only the rows of dataFiles
  // stay, for the next call.
  void finishKey(RowVector& output);

  // Merges the rows [first, last) of the current key and writes the merged
  // row to row numOutputRows_ of 'output', unless it is a DELETE or
  // UPDATE_BEFORE row and 'keepDeletes' is false. 'deleteRow' makes the
  // written row a DELETE row.
  void mergeKeyRows(
      std::vector<KeyRow>::const_iterator first,
      std::vector<KeyRow>::const_iterator last,
      bool keepDeletes,
      bool deleteRow,
      RowVector& output);

  // Returns the row of [first, last) that the deduplicate or first-row merge
  // engine keeps, as Paimon Java's DeduplicateMergeFunction and
  // FirstRowMergeFunction do, or nullptr if it keeps none.
  const KeyRow* pickRow(
      std::vector<KeyRow>::const_iterator first,
      std::vector<KeyRow>::const_iterator last) const;

  // Returns the only row above level 0 of [first, last), rows of a key, that a
  // merge of a table with lookup compaction takes: the first row of the lowest
  // such level. Returns nullptr if no row is above level 0.
  //
  // Level 0 is the newest level. It holds the files that writes flush, whose
  // rows have not merged with the older rows of their keys yet, so a merge
  // takes all of them. The files of the levels above come from compactions,
  // which look up the older row of each key in the levels above their output
  // and merge it in. The row of the lowest level above 0 thus already includes
  // those of the higher levels, and a merge skips them, as Paimon Java's
  // LookupMergeFunction does.
  static const KeyRow* pickHighLevelRow(
      std::vector<KeyRow>::const_iterator first,
      std::vector<KeyRow>::const_iterator last);

  // Copies row 'row' of 'batch' to row numOutputRows_ of 'output', as a DELETE
  // row if 'deleteRow' is true. Copies of consecutive rows of a batch run
  // together in flushCopies().
  void copyRow(
      const RowVectorPtr& batch,
      vector_size_t row,
      bool deleteRow,
      RowVector& output);

  // Runs the pending copies of copyRow().
  void flushCopies(RowVector& output);

  const std::shared_ptr<const PaimonConnectorSplit> paimonSplit_;
  // Columns the scan reads that the merge reads after the merge columns: all
  // but the partition columns, which take their values from the split, and the
  // merge columns. The merge function builds each of them from several rows of
  // a key, so the merge reads them with the keys.
  const RowTypePtr valueColumns_;
  // Layout of the rows of the file streams and of the merged rows: the merge
  // columns and then 'valueColumns_'.
  const PaimonMergeLayout layout_;
  // Merges every column of 'layout_' but _SEQUENCE_NUMBER and _VALUE_KIND.
  // Null for the deduplicate and first-row merge engines.
  const std::unique_ptr<PaimonMergeFunction> mergeFunction_;
  // Whether the scan reads rowkind, which the merged rows take from
  // _VALUE_KIND.
  const bool readsRowKinds_;

  // Null until the first next().
  std::unique_ptr<TreeOfLosers<PaimonMergeStream>> merge_;
  // Streams of 'merge_', which owns them.
  std::vector<const PaimonMergeStream*> streams_;
  // Number of file rows that the streams had consumed at the end of the last
  // next(), without those that 'keyRows_' kept for the next one.
  uint64_t numConsumedRows_{0};
  bool atEnd_{false};

  std::vector<KeyRow> keyRows_;
  // Merged rows of next(), kept for reuse by the next call.
  VectorPtr merged_;
  vector_size_t numOutputRows_{0};
  // Batch and ranges of the pending copies of copyRow().
  RowVectorPtr copySource_;
  std::vector<BaseVector::CopyRange> copyRanges_;
  // Output rows of the pending copies that are DELETE rows.
  std::vector<vector_size_t> copiedDeleteRows_;
};

} // namespace facebook::velox::connector::paimon
