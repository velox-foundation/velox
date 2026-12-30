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
#include <vector>

#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/connectors/paimon/PaimonKeyComparator.h"
#include "velox/connectors/paimon/compact/CompactManager.h"
#include "velox/connectors/paimon/compact/CompactRewriter.h"
#include "velox/connectors/paimon/compact/MergeTreeReader.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::connector::paimon::compact {

/// Compacts the files of a bucket of a primary-key table as part of a write to
/// the bucket, in the calling thread. Paimon Java's MergeTreeWriter does so on
/// an executor, with its MergeTreeCompactManager.
///
/// Keeps the files of the bucket in the levels of an LSM tree: the files before
/// the write, and the level-0 files that addNewFile() adds. Each compaction
/// picks files with universal compaction, as the table options ask, and merges
/// their rows into files of a higher level, or moves a file to the higher level
/// without rewriting it. finish() returns the files that the
/// compactions removed and added, for the commit of the write.
class InlineCompactor {
 public:
  /// Takes the metadata of a data file once its writer closes it.
  using DataFileCallback = std::function<void(PaimonCommitMessage::DataFile)>;

  /// Returns the reader of the rows of 'sections', each the sorted runs of
  /// files of the bucket whose key ranges overlap, which drops DELETE and
  /// UPDATE_BEFORE rows if 'dropDelete'. 'keyComparator' compares the min and
  /// max keys of the files.
  using CreateReaderFn = std::function<std::unique_ptr<MergeTreeReader>(
      const PaimonKeyComparator& keyComparator,
      const std::vector<std::vector<SortedRun>>& sections,
      bool dropDelete)>;

  /// Deletes a data file that a compaction of the write added and a later one
  /// removed.
  using DeleteFileFn =
      std::function<void(const PaimonCommitMessage::DataFile&)>;

  /// Writes rows to the current data file, which it opens if there is none.
  /// Closing a file that it opens calls the callback with the metadata of the
  /// file, as a level-0 file of new rows.
  using WriteRowsFn =
      std::function<void(const RowVector&, const DataFileCallback&)>;

  /// Closes the current data file, if any.
  using CloseFileFn = std::function<void()>;

  /// How the writes of a bucket compact it.
  struct Options {
    /// Data files of the bucket before the write.
    std::vector<PaimonCommitMessage::DataFile> existingFiles;

    CreateReaderFn createReaderFn;

    DeleteFileFn deleteFileFn;
  };

  /// @param handle The primary-key table that the write writes to.
  /// @param options How to compact the bucket.
  /// @param writeRowsFn Writes the merged rows of a compaction.
  /// @param closeFileFn Closes the last data file of a compaction.
  InlineCompactor(
      const PaimonInsertTableHandle& handle,
      Options options,
      WriteRowsFn writeRowsFn,
      CloseFileFn closeFileFn);

  /// Adds 'file', a level-0 data file of new rows, to the bucket.
  void addNewFile(const PaimonCommitMessage::DataFile& file);

  /// Compacts the bucket once if universal compaction picks files, as Paimon
  /// Java's MergeTreeCompactManager does after each write of the buffered rows.
  /// No data file may be open.
  void compact();

  /// Compacts the bucket at the end of the write, as compact() does, and
  /// returns the files that all compactions removed from the bucket and added
  /// to it, for the commit message of the write. As in Paimon Java's
  /// MergeTreeWriter, a removed file is at the level the write found it, and
  /// may be a file of addNewFile(), and an added file is at its last level. No
  /// data file may be open. Must be called once, after all other calls.
  PaimonCommitMessage::CompactIncrement finish();

 private:
  // Writes the files that 'compactManager_' asks for.
  class Rewriter : public CompactRewriter {
   public:
    explicit Rewriter(InlineCompactor* compactor) : compactor_(compactor) {}

    CompactionResult rewrite(
        int32_t outputLevel,
        bool dropDelete,
        const std::vector<std::vector<SortedRun>>& sections) override {
      return compactor_->rewrite(outputLevel, dropDelete, sections);
    }

   private:
    InlineCompactor* const compactor_;
  };

  // Merges the rows of 'sections' into new data files of level 'outputLevel',
  // as Paimon Java's MergeTreeCompactRewriter does.
  CompactionResult rewrite(
      int32_t outputLevel,
      bool dropDelete,
      const std::vector<std::vector<SortedRun>>& sections);

  // Adds the files that a compaction removed and added to 'compactIncrement_',
  // and deletes the files that it removed and an earlier compaction of the
  // write added, as Paimon Java's MergeTreeWriter.updateCompactResult() does.
  void updateCompactResult(const CompactionResult& result);

  // Compares the min and max keys of the data files.
  const PaimonKeyComparator keyComparator_;
  // The 'write.batch-size' table option: the number of merged rows to write to
  // a data file at a time. A data file rolls over after such a batch.
  const vector_size_t batchSize_;
  const CreateReaderFn createReaderFn_;
  const DeleteFileFn deleteFileFn_;
  const WriteRowsFn writeRowsFn_;
  const CloseFileFn closeFileFn_;
  // Keeps the files of the bucket in levels and compacts them.
  const std::unique_ptr<CompactManager> compactManager_;

  // Files that the compactions so far removed and added.
  PaimonCommitMessage::CompactIncrement compactIncrement_;
};

} // namespace facebook::velox::connector::paimon::compact
