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
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "velox/connectors/hive/FileDataSink.h"
#include "velox/connectors/paimon/PaimonAppendOnlyWriter.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConfig.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/connectors/paimon/PaimonMergeTreeWriter.h"
#include "velox/connectors/paimon/PaimonPartitionComputer.h"
#include "velox/connectors/paimon/PaimonRecordWriter.h"
#include "velox/type/Timestamp.h"

namespace facebook::velox::connector::paimon {

/// Writes rows to the data files of a Paimon table as Paimon Java's writers
/// do, and returns a commit message for each bucket of a partition that it
/// wrote files to. The engine commits the messages in a snapshot of the table.
///
/// A data file goes straight to the directory of its bucket with the name that
/// Paimon Java gives it, for example
/// '<table>/dt=2024-01-01/bucket-0/data-<uuid>-0.parquet'. Readers see the
/// file only once the engine commits its message, so the write needs no task
/// commit. A file rolls over to the next at the 'target-file-size' table
/// option. Each file holds all columns of the table, partition columns
/// included, with their Paimon field IDs.
///
/// A PaimonRecordWriter writes the data files of each bucket. The rows of an
/// append-only table go to them as they come, through a PaimonAppendOnlyWriter.
/// Those of a primary-key table go to level-0 data files through a
/// PaimonMergeTreeWriter, which merges the rows of each key. These files also
/// have the key columns, sequence numbers and row kinds of the rows, and their
/// metadata the range and statistics of the keys. With
/// the 'changelog-producer' table option 'input', the writer also writes the
/// rows to changelog files before they merge, which the commit message lists
/// apart from the data files. The writer of the postpone bucket of a table
/// with the 'bucket' option -2 keeps the rows as they come instead, and puts
/// its files in the directory 'bucket-postpone'.
///
/// The writer of each bucket of a primary-key table compacts the bucket, as
/// Paimon Java's writers do: the files of the bucket that the
/// PaimonWriteRestore returns and the level-0 files that the writer writes.
/// The commit message lists the files that the compactions removed and added
/// apart from the new level-0 files. A compaction reads its files with the
/// table schemas of the PaimonInsertTableHandle, as PaimonDataSource reads
/// them.
///
/// The writer of each fixed bucket of an append-only table compacts the bucket
/// once, when the sink closes: the files that the PaimonWriteRestore returns
/// and those that the writer wrote.
///
/// Writes do not compact with the 'write-only' table option, or with the
/// session property 'write_compaction' false, and fail for the options of
/// compactions that they do not support: 'record-level.expire-time' and
/// 'sequence.snapshot-ordering' of primary-key tables, and
/// 'deletion-vectors.enabled' and 'clustering.incremental' of append-only
/// tables.
///
/// The metadata of a file holds the statistics of the values of its columns
/// that the 'metadata.stats-mode' table options ask for, as Paimon Java's
/// writers collect them: of a Parquet file as Paimon Java takes them from the
/// footer of the file, and of a Nimble file as it collects them from the rows
/// of a file of a format without statistics in the footer, such as Avro.
///
/// The file indexes that the 'file-index.*' table options ask for go in the
/// metadata of the file too, unless they take more bytes than the
/// 'file-index.in-manifest-threshold' table option. Then they go in a file
/// next to the data file, named after it with '.index' appended, which the
/// metadata lists as an extra file, as Paimon Java's DataFileIndexWriter does.
///
/// close() returns each commit message as the version of Paimon Java's
/// CommitMessageSerializer, a big-endian int, followed by the message that it
/// serialized.
class PaimonDataSink : public hive::FileDataSink {
 public:
  /// @param inputType The columns of the rows to write, which must be the
  /// columns of the table, PaimonInsertTableHandle::rowType(), and then the
  /// row kind column of the write if it has one.
  /// @param insertTableHandle The table to write to.
  /// @param connectorQueryCtx Query context with session properties and memory
  /// pools.
  /// @param commitStrategy Must be CommitStrategy::kNoCommit.
  /// @param paimonConfig Paimon connector configuration.
  /// @param connectorId ID of the Paimon connector, whose splits compactions
  /// read.
  /// @param fileHandleFactory Opens the existing data files that compactions
  /// read back before they rewrite them. A sink that only writes files, such as
  /// HiveDataSink, needs none.
  /// @param ioExecutor Executor of the reads of compactions, or null.
  PaimonDataSink(
      RowTypePtr inputType,
      std::shared_ptr<const PaimonInsertTableHandle> insertTableHandle,
      const ConnectorQueryCtx* connectorQueryCtx,
      CommitStrategy commitStrategy,
      std::shared_ptr<const PaimonConfig> paimonConfig,
      const std::string& connectorId,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* ioExecutor);

  /// Counts the changelog files and their bytes with the data files.
  Stats stats() const override;

  /// Writes the rows of 'input'. Of a write to an append-only table, these are
  /// the INSERT and UPDATE_AFTER rows, without the row kind column of the
  /// write, as Paimon Java's TableWriteImpl writes them. Writes drop the
  /// DELETE and UPDATE_BEFORE rows that the 'ignore-delete' and
  /// 'ignore-update-before' table options drop, and fail on the others.
  void appendData(RowVectorPtr input) override;

  /// Closes the writers and returns the commit messages of the write. Deletes
  /// the files of the write if it fails.
  std::vector<std::string> close() override;

  /// Aborts the writers and deletes the files of the write, as Paimon Java's
  /// writers do. Files that fail to delete stay as orphans.
  void abort() override;

 protected:
  // Returns a commit message for each writer that wrote files.
  std::vector<std::string> commitMessage() const override;

  void computePartitionAndBucketIds(const RowVectorPtr& input) override;

  // Restores the bucket of a new writer from the PaimonWriteRestore before the
  // writer writes its first file, as Paimon Java's writers do.
  uint32_t ensureWriter(const hive::WriterId& id) override;

  std::unique_ptr<dwio::common::Writer> createWriterForIndex(
      size_t writerIndex) override;

  // Lets the arbitrator reclaim memory from the writers of a primary-key
  // table, whose write buffers spill if the query may spill. The writers of an
  // append-only table set their reclaimers themselves.
  void setMemoryReclaimers(
      hive::WriterInfo* writerInfo,
      io::IoStatistics* ioStats) override;

  std::shared_ptr<dwio::common::WriterOptions> createWriterOptions()
      const override;

  std::shared_ptr<dwio::common::WriterOptions> createWriterOptions(
      size_t writerIndex) const override;

  // Returns the path of the partition relative to the table, for example
  // 'dt=2024-01-01/hr=10/'.
  std::string getPartitionName(uint32_t partitionId) const override;

  // Returns the directory of the bucket. A writer names its data files from
  // its UUID.
  hive::WriterParameters getWriterParameters(
      const std::optional<std::string>& partition,
      std::optional<uint32_t> bucketId) const override;

  // Returns false: each bucket has a PaimonAppendOnlyWriter or, in a
  // primary-key table, a PaimonMergeTreeWriter. Both roll their data files over
  // themselves.
  bool canRotate() const override;

 private:
  // What the metadata of a data file holds about the rows of the file.
  struct FileMeta {
    // What the metadata of a data file of a primary-key table holds about the
    // keys, sequence numbers and row kinds of its rows.
    struct PrimaryKey {
      // Copies what this holds to the fields of 'dataFile'.
      void copyTo(PaimonCommitMessage::DataFile& dataFile) const;

      // Keys of the first and last rows, which are sorted by key, as
      // serialized BinaryRows.
      std::string minKey{};
      std::string maxKey{};
      // Statistics of the values of the key columns.
      PaimonCommitMessage::Stats keyStats{};
      int64_t minSequenceNumber{0};
      int64_t maxSequenceNumber{0};
      // Number of DELETE and UPDATE_BEFORE rows.
      int64_t numDeletes{0};
    };

    int64_t numRows{0};
    // Statistics of the values of the columns.
    PaimonCommitMessage::Stats valueStats{};
    // Columns that 'valueStats' are of with the 'metadata.stats-dense-store'
    // option, unless they are all the columns of the table.
    std::optional<std::vector<std::string>> valueStatsColumns{};
    // File indexes of the rows in Paimon Java's FileIndexFormat, unless the
    // table has none or 'extraFiles' has a file of them.
    std::optional<std::string> embeddedIndex{};
    // Names of the files that belong to the data file: the file of its file
    // indexes, if they are too large to embed.
    std::vector<std::string> extraFiles{};
    // Unset for an append-only table.
    std::optional<PrimaryKey> primaryKey{};
  };

  // Collects what the metadata of a data file of a primary-key table holds
  // about the keys, sequence numbers and row kinds of its rows.
  class KeyStatsCollector;

  // Wraps the writer of the format of a data file: writes the rows with it, and
  // collects what the metadata of the file holds about them.
  class FileMetaWriter;

  // What a writer of a bucket of a partition puts in the names and the
  // metadata of its data files.
  struct BucketWriter {
    // Values of the partition columns as a BinaryRow, of no fields for an
    // unpartitioned table.
    std::string partition;

    int32_t bucket{0};

    // UUID in the names of the data files, one per writer as Paimon Java's
    // DataFilePathFactory has.
    std::string uuid;

    // Sequence number of the first row the writer writes, after those of the
    // existing files of the bucket.
    int64_t firstSequenceNumber{0};

    // Files that the bucket had before the write, from the PaimonWriteRestore.
    // The PaimonRecordWriter of the bucket takes them for its compactions.
    // Empty if the write does not compact or overwrites the bucket.
    std::vector<PaimonCommitMessage::DataFile> existingFiles;

    // Bytes written to the changelog files, apart from those of the data
    // files, from which FileDataSink takes the sizes of the data files. Null
    // until the first changelog file.
    std::unique_ptr<io::IoStatistics> changelogIoStats;

    // Bytes of the changelog files that the writer closed, which
    // 'changelogIoStats' counts together with those of the current one.
    uint64_t closedChangelogFileBytes{0};

    // Metadata of the changelog files that the writer closed, in order.
    std::vector<PaimonCommitMessage::DataFile> changelogFiles;
  };

  // Returns the sink that writes the new file 'path', which abort() deletes.
  // Adds its writes to 'ioStats', unless null, and to 'fileSystemStats_'.
  std::unique_ptr<dwio::common::FileSink> createFileSink(
      std::string path,
      memory::MemoryPool* pool,
      io::IoStatistics* ioStats);

  // Deletes the files 'filePaths_'. Logs failures.
  void deleteFiles();

  // Fails as Paimon Java does if the existing files of the bucket of writer
  // 'id' were written with 'restoredBuckets' buckets, which are not the
  // buckets of the table.
  void checkRestoredBuckets(const hive::WriterId& id, int32_t restoredBuckets)
      const;

  // Writes 'bytes', the file indexes of the data file 'fileName' of writer
  // 'writerIndex', to a file next to the data file, named after it with
  // '.index' appended. Returns the name of the file.
  std::string writeIndexFile(
      size_t writerIndex,
      std::string_view fileName,
      std::string_view bytes);

  // Writes the file indexes in 'fileMeta', of the data or changelog file
  // 'fileName' of writer 'writerIndex', to an index file next to it if they
  // take more bytes than the 'file-index.in-manifest-threshold' table option.
  // 'fileMeta' then names the index file instead of embedding the indexes.
  void writeExternalFileIndexes(
      size_t writerIndex,
      std::string_view fileName,
      FileMeta& fileMeta);

  // Returns the metadata of the data or changelog file 'fileName' of
  // 'fileSize' bytes, of whose rows its writer collected 'fileMeta', as a
  // level-0 file of new rows created now. The sequence numbers of a file of an
  // append-only table stay unset.
  PaimonCommitMessage::DataFile makeDataFile(
      const std::string& fileName,
      uint64_t fileSize,
      const FileMeta& fileMeta) const;

  // Returns the writer of the next data file of writer 'writerIndex'. Closing
  // the file calls 'onClose' with its metadata, as makeDataFile() returns it.
  std::unique_ptr<dwio::common::Writer> createDataFileWriter(
      size_t writerIndex,
      PaimonRecordWriter::DataFileCallback onClose);

  // Returns the writer of the next changelog file of writer 'writerIndex'.
  std::unique_ptr<dwio::common::Writer> createChangelogFileWriter(
      size_t writerIndex);

  // Returns the bytes written to the current changelog file of writer
  // 'writerIndex'.
  uint64_t changelogFileBytes(size_t writerIndex) const;

  const std::shared_ptr<const PaimonInsertTableHandle> insertTableHandle_;
  const std::shared_ptr<const PaimonConfig> paimonConfig_;
  // Open and read the existing data files that compactions rewrite. Writes do
  // not use them. The connector owns both.
  FileHandleFactory* const fileHandleFactory_;
  folly::Executor* const ioExecutor_;

  // Handle of the table that compactions read, or null if the writes do not
  // compact.
  const std::shared_ptr<const PaimonTableHandle> compactionTableHandle_;

  // Computes the paths and BinaryRows of partitions. Null for an unpartitioned
  // table.
  const std::unique_ptr<PaimonPartitionComputer> partitionComputer_;

  // Start of the names of the data files: the 'data-file.prefix' option, and
  // for the postpone bucket a commit user and an ID of the sink after it.
  const std::string dataFilePrefix_;

  // Columns of the data files: the columns of the table, or for a primary-key
  // table those of PaimonMergeTreeWriter::keyValueType().
  const RowTypePtr fileType_;

  // Paimon field IDs of the columns of 'fileType_', as a tree that mirrors
  // the file schema. The Parquet writer takes them in this form and stores
  // them in the schema of the file.
  const std::vector<dwio::common::FieldId> fieldIdTree_;

  // The same field IDs as 'fieldIdTree_', one for each node of the file schema
  // in pre-order. The Nimble writer takes them in this form and stores them as
  // node attributes.
  const std::vector<int32_t> preorderFieldIds_;

  // Unit of the TIMESTAMP columns of Parquet files, which store them as INT64,
  // or nullopt to store them as INT96.
  const std::optional<TimestampPrecision> parquetTimestampUnit_;

  // The 'write-buffer-size' bytes that the writers of the buckets of a
  // primary-key table share. Null for an append-only table.
  const std::shared_ptr<PaimonMergeTreeWriter::BufferPool> writeBufferPool_;

  // Writers in the order of 'writers_'. ensureWriter() adds a writer here
  // before the base class creates its file writer.
  std::vector<BucketWriter> bucketWriters_;

  // Paths of all files that the sink created: data, changelog and index files,
  // including those that compactions deleted since. Empty once close() returns
  // the commit messages, which list the files.
  std::vector<std::string> filePaths_;
};

} // namespace facebook::velox::connector::paimon
