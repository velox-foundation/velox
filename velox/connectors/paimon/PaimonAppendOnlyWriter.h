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

#include "velox/common/base/Portability.h"
#include "velox/connectors/paimon/PaimonRecordWriter.h"
#include "velox/connectors/paimon/compact/InlineCompactor.h"
#include "velox/exec/MemoryReclaimer.h"

namespace facebook::velox::connector::paimon {

/// Writes the rows of a bucket of an append-only table to data files as they
/// come, as Paimon Java's AppendOnlyWriter does. A data file may roll over
/// after each write().
///
/// The rows take the sequence numbers after those of the existing files of the
/// bucket, in the order of the writes. With the 'data-evolution.enabled' table
/// option, the sequence numbers of each data file start from 0.
///
/// A writer with compaction compacts the files of its bucket once, when it
/// closes, as Paimon Java does before a commit, but in the calling thread, with
/// a compact::InlineCompactor. dataFiles() keeps the files of the new rows,
/// which commit before the compaction, even if it rewrites them.
///
/// Memory reclaim closes the current data file, which frees the buffers of its
/// writer and the statistics and file indexes of the file. The next rows go to
/// a new file.
class PaimonAppendOnlyWriter : public PaimonRecordWriter {
 public:
  /// @param handle The append-only table to write to.
  /// @param firstSequenceNumber Sequence number of the first row, after those
  /// of the existing files of the bucket. Unused with data evolution.
  /// @param reclaimablePool Memory pool of the writers of the data files, whose
  /// memory reclaimer the PaimonAppendOnlyWriter sets. Null if it gives no
  /// memory back.
  /// @param nonReclaimableSection Tells whether memory may be reclaimed from
  /// 'reclaimablePool'. Must not be null if the pool is not.
  /// @param createDataFileWriterFn Returns the writer of the next data file,
  /// which takes rows of the columns of the table. Closing the writer completes
  /// the file and calls the callback that the function takes with the metadata
  /// of the file, as a level-0 file of new rows. The PaimonAppendOnlyWriter
  /// sets the sequence numbers of the file.
  /// @param getDataFileBytesFn Returns the number of bytes written to the
  /// current data file.
  /// @param compactionOptions What the writer compacts the bucket with, or
  /// nullopt if it does not, as the writers of a table with the 'write-only'
  /// option do not.
  PaimonAppendOnlyWriter(
      std::shared_ptr<const PaimonInsertTableHandle> handle,
      int64_t firstSequenceNumber,
      memory::MemoryPool* reclaimablePool,
      tsan_atomic<bool>* nonReclaimableSection,
      CreateFileWriterFn createDataFileWriterFn,
      GetFileBytesFn getDataFileBytesFn,
      std::optional<compact::InlineCompactor::Options> compactionOptions);

  /// Writes 'data', which has the columns of the table, to the current data
  /// file.
  void write(const VectorPtr& data) override;

  /// Flushes the current data file, which stays open.
  void flush() override;

  /// Does nothing and returns true: close() finishes the write, since
  /// FileDataSink calls finish() only on writers that sort their rows.
  bool finish() override;

  /// Closes the current data file, and compacts the bucket if the writer has
  /// compaction. Returns nullptr: each data file has its own writer.
  std::unique_ptr<dwio::common::FileMetadata> close() override;

 private:
  // Reclaims memory from the writer of the current data file by closing the
  // file.
  class MemoryReclaimer : public exec::MemoryReclaimer {
   public:
    // Returns the reclaimer of 'reclaimablePool_' of 'writer'.
    static std::unique_ptr<memory::MemoryReclaimer> create(
        PaimonAppendOnlyWriter* writer);

    // Sets 'reclaimableBytes' to the used bytes of 'pool' and returns true if
    // canReclaim(), or else sets 0 and returns false.
    bool reclaimableBytes(
        const memory::MemoryPool& pool,
        uint64_t& reclaimableBytes) const override;

    // Closes the current data file, and returns the bytes that this frees.
    // Returns 0 unless canReclaim(), and within calls to the writer.
    uint64_t reclaim(
        memory::MemoryPool* pool,
        uint64_t targetBytes,
        uint64_t maxWaitMs,
        memory::MemoryReclaimer::Stats& stats) override;

   private:
    explicit MemoryReclaimer(PaimonAppendOnlyWriter* writer)
        : exec::MemoryReclaimer(0), writer_(writer) {}

    // Returns true if the writer takes rows and has a data file open.
    bool canReclaim() const;

    // Writer whose 'reclaimablePool_' has this reclaimer.
    PaimonAppendOnlyWriter* const writer_;
  };

  // Adds 'file', a data file of new rows, to dataFiles() with the sequence
  // numbers of its rows, and to the files that the compaction picks from.
  void addNewFile(PaimonCommitMessage::DataFile file);

  // Pool of the writers of the data files, or null if the writer gives no
  // memory back.
  memory::MemoryPool* const reclaimablePool_;
  tsan_atomic<bool>* const nonReclaimableSection_;
  // Compacts the files of the bucket. Null without compaction.
  const std::unique_ptr<compact::InlineCompactor> compactor_;

  // Sequence number of the first row of the next data file.
  int64_t nextSequenceNumber_;
};

} // namespace facebook::velox::connector::paimon
