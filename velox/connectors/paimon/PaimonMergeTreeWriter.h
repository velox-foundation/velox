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

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "velox/common/base/PrefixSortConfig.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/connectors/paimon/PaimonMergeFunction.h"
#include "velox/connectors/paimon/PaimonRecordWriter.h"
#include "velox/connectors/paimon/compact/InlineCompactor.h"
#include "velox/exec/MemoryReclaimer.h"
#include "velox/exec/SpillStats.h"
#include "velox/exec/sort/ExternalSorter.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::connector::paimon {

/// Writes the rows of a bucket of a primary-key table to level-0 data files,
/// as Paimon Java's MergeTreeWriter does. Buffers the rows with their row
/// kinds and sequence numbers. At finish(), sorts them by key, merges the rows
/// of each key into one with the merge engine of the table, and writes the
/// merged rows to new data files, sorted by key. A data file rolls over at
/// the 'target-file-size' table option.
///
/// When the buffered rows reach the size of the 'write-buffer-size' table
/// option, the writer spills them to disk if it has a spill config and the
/// 'write-buffer-spillable' option is true, as Paimon Java's writers spill
/// with an IOManager. Otherwise, or once the spill files of the buffered rows
/// take the 'write-buffer-spill.max-disk-size' option, it writes them to data
/// files as at finish(). Paimon Java checks that size only when another writer
/// takes memory from the buffer. Memory reclaim spills the buffered rows if
/// the writer may spill, whatever the size of their spill files. Velox's spill
/// config replaces the Paimon options that tune spilling, such as
/// 'spill-compression'.
///
/// The rows of a key merge only if they meet in the buffer, so a key may have
/// a row in each of several data files. A key with one row in the buffer
/// keeps the row as it is, DELETE and UPDATE_BEFORE rows included, as in
/// Paimon Java. The rows of a key merge in the order of their sequence fields
/// and then of their sequence numbers, as reads and compactions merge the rows
/// of a key of several files. The 'sequence.field.sort-order' option orders the
/// sequence fields, as in newer versions of Paimon Java: the writers of version
/// 1.4.1 ignore it. Unlike Paimon Java, whose comparator finds a NaN key equal
/// to every other key, NaN keys equal only each other. The keys -0.0 and 0.0
/// are equal in the buffer, as in Paimon Java 1.4.1, so their rows merge into
/// one. Reads and compactions tell the two keys apart, as newer versions of
/// Paimon Java do, so their rows stay apart if they are in different files.
///
/// With the 'changelog-producer' table option 'input', each write of the
/// buffered rows writes them to new changelog files before it merges them,
/// sorted, with their row kinds and sequence numbers, as Paimon Java's
/// MergeTreeWriter does. Changelog files roll over as data files do.
///
/// A writer with compaction compacts the files of its bucket after each write
/// of the buffered rows and at finish(), as Paimon Java's MergeTreeWriter does,
/// but in the calling thread, with a compact::InlineCompactor.
/// dataFiles() keeps the level-0 files, which commit before the compactions.
/// compactIncrement() keeps the files that the compactions remove and add, as
/// Paimon Java's MergeTreeWriter reports them: a removed file at the level the
/// write found it, and an added file at its last level.
///
/// The 'rowkind.field' table option names the column of the row kinds of the
/// rows. Without the option, the row kind column of the write gives them as
/// PaimonRowKind values, as the rows of Paimon Java's writers carry their
/// kinds, and without either all rows are inserts. The 'ignore-delete' option
/// drops DELETE and UPDATE_BEFORE rows, and 'ignore-update-before' drops
/// UPDATE_BEFORE rows, which then take no sequence number.
///
/// The writer of the postpone bucket writes the rows to data files as they
/// come, without buffering, sorting or merging them, as Paimon Java's
/// PostponeBucketWriter does. A data file rolls over at 'target-file-size'
/// after each write. The rows take the sequence number -1: the compaction that
/// moves them to fixed buckets reads the files of a writer by their creation
/// times, and gives the rows sequence numbers in that order. The write fails on
/// a DELETE or UPDATE_BEFORE row that the merge engine of the table cannot
/// merge, such as first-row without 'ignore-delete', because otherwise the
/// compaction would fail on the row once it is committed.
class PaimonMergeTreeWriter : public PaimonRecordWriter {
 public:
  /// The bytes of the 'write-buffer-size' table option, which the writers of
  /// the buckets of a write share for their buffered rows, as the writers of
  /// Paimon Java's MemoryPoolFactory share them. Once the buffered rows take
  /// them all, the writer with the most buffered rows, but for the writer that
  /// buffers, frees its memory, as Paimon Java's MergeTreeWriter.flushMemory()
  /// does. The writer that buffers frees its own memory if no other writer has
  /// buffered rows.
  class BufferPool {
   public:
    explicit BufferPool(int64_t capacity) : capacity_(capacity) {}

    /// Adds 'writer', which shares the bytes until remove() removes it.
    void add(PaimonMergeTreeWriter* writer);

    /// Stops sharing the bytes with 'writer', which add() added.
    void remove(PaimonMergeTreeWriter* writer);

    /// Frees the memory of writers until the buffered rows of the writers take
    /// less than the bytes, after 'writer' buffered rows.
    void reserve(PaimonMergeTreeWriter* writer);

   private:
    // Value of the 'write-buffer-size' table option.
    const int64_t capacity_;
    // In the order in which they were added, which breaks ties of the bytes
    // of their buffered rows as Paimon Java's owners do.
    std::vector<PaimonMergeTreeWriter*> writers_;
  };

  /// Returns the columns of the data files of the primary-key table of
  /// 'handle', as Paimon Java's KeyValue files have them: _KEY_<column> for
  /// each key column unless the 'data-file.thin-mode' table option is true,
  /// _SEQUENCE_NUMBER, _VALUE_KIND, and the columns of the table.
  static RowTypePtr keyValueType(const PaimonInsertTableHandle& handle);

  /// Returns the field IDs of the columns of keyValueType(), as Paimon Java's
  /// SpecialFields gives them.
  static std::vector<PaimonFieldId> keyValueFieldIds(
      const PaimonInsertTableHandle& handle);

  /// @param handle The primary-key table to write to.
  /// @param firstSequenceNumber Sequence number of the first row, after those
  /// of the existing files of the bucket. Unused for the postpone bucket.
  /// @param sortPool Memory pool of the buffered rows, whose used bytes
  /// trigger spills or writes at 'write-buffer-size'. The writer sets its
  /// memory reclaimer if the parent pool has one.
  /// @param pool Memory pool of the merged rows.
  /// @param nonReclaimableSection Tells whether memory may be reclaimed from
  /// the buffer.
  /// @param prefixSortConfig How the buffer sorts the rows.
  /// @param spillConfig How the buffer spills, or null if the query may not
  /// spill.
  /// @param createDataFileWriterFn Returns the writer of the next data file,
  /// which takes rows of the columns of keyValueType(). Closing the writer
  /// completes the file and calls the callback that the function takes with the
  /// metadata of the file, as a level-0 file of new rows. The writer sets the
  /// level and the source of the files of compactions.
  /// @param getDataFileBytesFn Returns the number of bytes written to the
  /// current data file.
  /// @param createChangelogFileWriterFn Returns the writer of the next
  /// changelog file, which takes rows of the columns of keyValueType(). Closing
  /// the writer completes the file. Called only if the table has input
  /// changelog files.
  /// @param getChangelogFileBytesFn Returns the number of bytes written to the
  /// current changelog file.
  /// @param spillStats Statistics of the spills of the buffer. Must not be
  /// null if 'spillConfig' is not.
  /// @param bufferPool The bytes for the buffered rows that the writer shares
  /// with the writers of the other buckets of the write. Unused for the
  /// postpone bucket.
  /// @param compactionOptions What the writer compacts the bucket with, or
  /// nullopt if it does not, as the writer of the postpone bucket and the
  /// writers of a table with the 'write-only' option do not.
  PaimonMergeTreeWriter(
      std::shared_ptr<const PaimonInsertTableHandle> handle,
      int64_t firstSequenceNumber,
      memory::MemoryPool* sortPool,
      memory::MemoryPool* pool,
      tsan_atomic<bool>* nonReclaimableSection,
      const common::PrefixSortConfig& prefixSortConfig,
      const common::SpillConfig* spillConfig,
      CreateFileWriterFn createDataFileWriterFn,
      GetFileBytesFn getDataFileBytesFn,
      std::function<std::unique_ptr<dwio::common::Writer>()>
          createChangelogFileWriterFn,
      GetFileBytesFn getChangelogFileBytesFn,
      exec::SpillStats* spillStats,
      std::shared_ptr<BufferPool> bufferPool,
      std::optional<compact::InlineCompactor::Options> compactionOptions);

  ~PaimonMergeTreeWriter() override;

  /// Buffers 'data', which has the columns of the table, and then the row kind
  /// column if the write has one. Fails as Paimon Java does for a null in a
  /// primary key column, and for a value of the 'rowkind.field' column that
  /// is null or not a row kind. Fails as well for a value of the row kind
  /// column that is null or not a PaimonRowKind value.
  void write(const VectorPtr& data) override;

  /// Writes the buffered rows, including those spilled, to new data files, as
  /// write() does when they reach 'write-buffer-size'. Unlike a SortingWriter,
  /// whose file must be sorted as a whole, so that its flush() leaves the sort
  /// buffer alone, the writer may write its buffer at any time, as Paimon
  /// Java's MergeTreeWriter does: each write of the buffer goes to new level-0
  /// data files, and readers merge the rows of a key across the files, and
  /// compacts the bucket if the writer has compaction.
  void flush() override;

  /// Writes the buffered rows to new data files, closes the current data file,
  /// and compacts the bucket if the writer has compaction, first fully if the
  /// table asks for full compactions on commit. Returns true.
  bool finish() override;

  /// Returns nullptr: each data or changelog file has its own writer.
  std::unique_ptr<dwio::common::FileMetadata> close() override;

  void abort() override;

  /// Returns the runtime statistics of the writers of the data and changelog
  /// files.
  folly::F14FastMap<std::string, RuntimeMetric> runtimeStats() const override;

  /// Returns the bytes of the buffered rows in memory.
  uint64_t bufferedBytes() const;

  /// Frees the memory of the buffered rows, as Paimon Java's
  /// MergeTreeWriter.flushMemory() does: spills them if the query may spill
  /// and their spill files take less than 'write-buffer-spill.max-disk-size',
  /// or else writes them to new data files and compacts the bucket if the
  /// writer has compaction.
  void freeBufferMemory();

 private:
  // A buffered row of the current key.
  struct KeyRow {
    // A batch of the sorted rows of the buffer.
    RowVectorPtr batch;
    vector_size_t row{0};
  };

  // Reclaims memory from the sort pool by spilling the buffered rows.
  class MemoryReclaimer : public exec::MemoryReclaimer {
   public:
    // Returns the reclaimer of the sort pool of 'writer'.
    static std::unique_ptr<memory::MemoryReclaimer> create(
        PaimonMergeTreeWriter* writer);

    // Sets 'reclaimableBytes' to the used bytes of the sort pool and returns
    // true if the writer may spill, or else sets 0 and returns false.
    bool reclaimableBytes(
        const memory::MemoryPool& pool,
        uint64_t& reclaimableBytes) const override;

    // Spills all buffered rows, and returns the bytes that this frees. Returns
    // 0 if the writer may not spill or buffers no rows, and within calls to
    // the writer that must keep their memory.
    uint64_t reclaim(
        memory::MemoryPool* pool,
        uint64_t targetBytes,
        uint64_t maxWaitMs,
        memory::MemoryReclaimer::Stats& stats) override;

   private:
    explicit MemoryReclaimer(PaimonMergeTreeWriter* writer)
        : exec::MemoryReclaimer(0), writer_(writer) {}

    // Writer whose sort pool has this reclaimer.
    PaimonMergeTreeWriter* const writer_;
  };

  // Returns the buffer, which it creates after a write of the buffered rows.
  exec::ExternalSorter& ensureSortBuffer();

  // Returns the bytes of the spill files of 'sortBuffer_'. 'spillStats_' also
  // counts those of the earlier buffers, 'lastSpilledBytes_'.
  uint64_t spilledBytes() const;

  // Spills the buffered rows to disk.
  void spillBuffer();

  // Sorts and merges the buffered rows, and writes them to new data files,
  // and before they merge to new changelog files if the table has input
  // changelog files.
  void writeBuffer();

  // Returns whether the key of 'keyRow' equals that of row 'row' of 'batch'.
  bool sameKey(const KeyRow& keyRow, const RowVector& batch, vector_size_t row)
      const;

  // Merges the rows of the current key into a row of 'output_'.
  void finishKey();

  // Copies 'keyRow' to the next row of 'output_'.
  void copyRow(const KeyRow& keyRow);

  // Returns 'rows', of the columns of 'bufferType_', with the columns of
  // 'keyValueType_'.
  RowVectorPtr toDataFileRows(const RowVector& rows) const;

  // Fails if 'rows', of the columns of 'bufferType_', have a DELETE or
  // UPDATE_BEFORE row that the merge engine of the table cannot merge. For
  // example, a first-row table keeps the first row of each key and cannot
  // delete it. Writes to other buckets fail on such a row when they merge it
  // with the other rows of its key. Writes to the postpone bucket merge no
  // rows: without this check, they would commit the row, and the compaction
  // that merges it later would fail. Checks only the first such row of the
  // writer, as Paimon Java's PostponeBucketWriter does, because mostly the
  // options of the table and not the row decide whether it can merge.
  void checkRetractsMergeable(const RowVector& rows);

  // Writes 'output_' to the current data file with writeDataFile(), as data
  // files of new rows.
  void writeOutput();

  // Adds 'file', a level-0 data file of new rows, to dataFiles() and to the
  // files that compactions pick from.
  void addNewFile(PaimonCommitMessage::DataFile file);

  // Compacts the bucket once if the writer has compaction and universal
  // compaction picks files, as Paimon Java's MergeTreeCompactManager compacts
  // after each write of the buffered rows.
  void compact();

  // Writes 'batch', sorted buffered rows, to the current changelog file,
  // which it creates if there is none and closes once the file reaches
  // 'target-file-size'.
  void writeChangelog(const RowVector& batch);

  // Closes the current changelog file, if any.
  void closeChangelogFile();

  // Write settings of the primary-key table of 'handle_'.
  const PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions&
      primaryKeyOptions_;
  // Whether the writer writes the postpone bucket.
  const bool postpone_;
  // Columns of the data files, as keyValueType() gives them.
  const RowTypePtr keyValueType_;
  // Columns of the buffered rows: the columns of the table, _SEQUENCE_NUMBER
  // and _VALUE_KIND.
  const RowTypePtr bufferType_;
  // Channels of _SEQUENCE_NUMBER and _VALUE_KIND in 'bufferType_'.
  const column_index_t sequenceNumberChannel_;
  const column_index_t valueKindChannel_;
  // Channels of the columns of the table that are primary key columns, in
  // the order of the primary key, partition columns included.
  const std::vector<column_index_t> primaryKeyChannels_;
  // Channels of 'primaryKeyOptions_.keys'.
  const std::vector<column_index_t> keyChannels_;
  // Channel of the table column that the 'rowkind.field' table option names,
  // which holds row kinds as short strings such as "+I", if the table has the
  // option. The user defines the column, and data files store it.
  const std::optional<column_index_t> tableRowKindChannel_;
  // Channel of the column that the engine adds to the input after the columns
  // of the table, which holds row kinds as PaimonRowKind values, if
  // PaimonInsertTableHandle::rowKindColumn() is set. The writer only reads the
  // column, and data files do not store it. Unused if 'tableRowKindChannel_' is
  // set.
  const std::optional<column_index_t> engineRowKindChannel_;
  // Channels that the buffer sorts by: 'keyChannels_', the sequence fields
  // that are neither key nor partition columns, and _SEQUENCE_NUMBER.
  const std::vector<column_index_t> sortChannels_;
  memory::MemoryPool* const sortPool_;
  memory::MemoryPool* const pool_;
  tsan_atomic<bool>* const nonReclaimableSection_;
  const common::PrefixSortConfig prefixSortConfig_;
  // How the buffer spills. Null unless the query may spill and the
  // 'write-buffer-spillable' option is true.
  const common::SpillConfig* const spillConfig_;
  // Called only if the table has input changelog files.
  const std::function<std::unique_ptr<dwio::common::Writer>()>
      createChangelogFileWriterFn_;
  const GetFileBytesFn getChangelogFileBytesFn_;
  // Statistics of the spills of the buffer. Not null if 'spillConfig_' is not.
  exec::SpillStats* const spillStats_;
  // Null for the postpone bucket, whose writer buffers no rows.
  const std::shared_ptr<BufferPool> bufferPool_;
  // Merges the rows of a key of a partial-update or aggregation table. Null
  // for the other merge engines.
  const std::unique_ptr<PaimonMergeFunction> mergeFunction_;
  // Compacts the files of the bucket. Null without compaction.
  const std::unique_ptr<compact::InlineCompactor> compactor_;

  // Sequence number of the next row that write() buffers.
  int64_t nextSequenceNumber_;
  // Whether checkRetractsMergeable() has checked a DELETE or UPDATE_BEFORE row.
  bool retractChecked_{false};
  // Null until the next write of rows after a write of the buffered rows.
  std::unique_ptr<exec::ExternalSorter> sortBuffer_;
  // Last value of the spilled bytes of 'spillStats_' before 'sortBuffer_' was
  // created: the bytes that all earlier buffers of the writer spilled.
  uint64_t lastSpilledBytes_{0};
  // Sorted rows of the key that the rows so far end with.
  std::vector<KeyRow> keyRows_;
  // Merged rows, of the columns of 'bufferType_'.
  RowVectorPtr output_;
  // Number of the merged rows in 'output_' that are not written yet.
  vector_size_t numOutputRows_{0};
  // Writer of the current changelog file, or null.
  std::unique_ptr<dwio::common::Writer> changelogFileWriter_;
  // Scratch state of write(), which decodes the primary key columns to check
  // for nulls and the columns of row kinds to read them.
  DecodedVector decoded_;
  // Scratch state of write(): the rows of the input that the table keeps with
  // 'ignore-delete' or 'ignore-update-before'. The sort buffer copies the rows
  // that it takes, so the next write() reuses the buffer, unless the writer of
  // a data file of the postpone bucket still holds the rows.
  BufferPtr keptRows_;
};

} // namespace facebook::velox::connector::paimon
