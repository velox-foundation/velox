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
#include <string>
#include <vector>

#include "velox/common/caching/FileHandle.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/common/FileConfig.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/connectors/paimon/PaimonKeyComparator.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/connectors/paimon/compact/AppendCompactManager.h"
#include "velox/connectors/paimon/compact/CompactManager.h"
#include "velox/connectors/paimon/compact/CompactRewriter.h"
#include "velox/connectors/paimon/compact/MergeTreeReader.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::connector::paimon::compact {

/// Compacts the files of a bucket as part of a write to the bucket, in the
/// calling thread. Paimon Java's writers do so on an executor, with a
/// CompactManager.
///
/// Keeps the files of the bucket: the files before the write, and the files
/// that addNewFile() adds. Each compaction picks files as the table options
/// ask. finish() returns the files that the compactions removed and added, for
/// the commit of the write.
///
/// The files of a primary-key table are in the levels of an LSM tree. A
/// compaction picks files with universal compaction, and merges their rows into
/// files of a higher level, or moves a file to the higher level without
/// rewriting it.
///
/// A compaction of an append-only table rewrites files in a row, in the order
/// of their sequence numbers, into new files. Their rows take the sequence
/// numbers from the smallest of the first rewritten file on.
///
/// With the 'full-compaction.delta-commits' table option, finish() first
/// compacts all files of the bucket, those of a primary-key table into files of
/// the highest level, as the Flink sink of Paimon Java does at the end of a
/// batch write.
class InlineCompactor {
 public:
  /// Takes the metadata of a data file once its writer closes it.
  using DataFileCallback = std::function<void(PaimonCommitMessage::DataFile)>;

  /// Writes rows to the current data file, which it opens if there is none.
  /// Closing a file that it opens calls the callback with the metadata of the
  /// file, as a level-0 file of new rows.
  using WriteRowsFn =
      std::function<void(const RowVectorPtr&, const DataFileCallback&)>;

  /// Closes the current data file, if any.
  using CloseFileFn = std::function<void()>;

  /// What to compact the files of a bucket with. Must have every option but
  /// 'executor'.
  struct Options {
    /// Table that the compactions read the files of, as a scan does.
    std::shared_ptr<const PaimonTableHandle> tableHandle;

    /// Data files of the bucket before the write, which may be none.
    std::vector<PaimonCommitMessage::DataFile> existingFiles;

    /// Directory of the data files of the bucket.
    std::string bucketDirectory;

    /// What the compactions read the files with. The executor may be null.
    const ConnectorQueryCtx* connectorQueryCtx{nullptr};
    std::shared_ptr<const connector::FileConfig> fileConfig;
    FileHandleFactory* fileHandleFactory{nullptr};
    folly::Executor* executor{nullptr};
  };

  /// @param handle The table that the write writes to.
  /// @param options What to compact the bucket with.
  /// @param writeRowsFn Writes rows that a compaction read: of the columns of
  /// MergeTreeReader::outputType() for a primary-key table, and of the table
  /// for an append-only table.
  /// @param closeFileFn Closes the last data file of a compaction.
  InlineCompactor(
      const PaimonInsertTableHandle& handle,
      Options options,
      WriteRowsFn writeRowsFn,
      CloseFileFn closeFileFn);

  /// Adds 'file', a level-0 data file of new rows, to the bucket.
  void addNewFile(const PaimonCommitMessage::DataFile& file);

  /// Compacts the bucket once if it has files to compact, as Paimon Java's
  /// MergeTreeWriter does after each write of its buffered rows. No data file
  /// may be open.
  void compact();

  /// Compacts the bucket at the end of the write: first all its files if the
  /// table asks for full compactions on commit, and then as compact() does.
  /// Returns the files that all compactions removed from the bucket and added
  /// to it, for the commit message of the write. As in Paimon Java's writers, a
  /// removed file is at the level the write found it, and may be a file of
  /// addNewFile(), and an added file is at its last level. No data file may be
  /// open. Must be called once, after all other calls.
  PaimonCommitMessage::CompactIncrement finish();

 private:
  // Writes the files that the MergeCompactManager of a primary-key table asks
  // for.
  class MergeRewriter : public CompactRewriter {
   public:
    explicit MergeRewriter(InlineCompactor* compactor)
        : compactor_(compactor) {}

    CompactionResult rewrite(
        int32_t outputLevel,
        bool dropDelete,
        const std::vector<std::vector<SortedRun>>& sections) override {
      return compactor_->mergeRewrite(outputLevel, dropDelete, sections);
    }

   private:
    InlineCompactor* const compactor_;
  };

  // Writes the files that the AppendCompactManager of an append-only table asks
  // for.
  class AppendRewriter : public AppendCompactManager::Rewriter {
   public:
    explicit AppendRewriter(InlineCompactor* compactor)
        : compactor_(compactor) {}

    std::vector<DataFilePtr> rewrite(
        const std::vector<DataFilePtr>& files) override {
      return compactor_->appendRewrite(files);
    }

   private:
    InlineCompactor* const compactor_;
  };

  // Compacts the bucket once: all its files if 'fullCompaction', or else the
  // files that the table options ask for, if any.
  void compact(bool fullCompaction);

  // Merges the rows of 'sections', files of a primary-key table, into new data
  // files of level 'outputLevel', as Paimon Java's MergeTreeCompactRewriter
  // does.
  CompactionResult mergeRewrite(
      int32_t outputLevel,
      bool dropDelete,
      const std::vector<std::vector<SortedRun>>& sections);

  // Returns the reader of the rows of 'sections', which drops DELETE and
  // UPDATE_BEFORE rows if 'dropDelete'.
  std::unique_ptr<MergeTreeReader> createMergeReader(
      const std::vector<std::vector<SortedRun>>& sections,
      bool dropDelete) const;

  // Rewrites the rows of 'files', files of an append-only table, in order into
  // new data files, as Paimon Java's
  // BucketedAppendFileStoreWrite.compactRewrite() does. Returns the new files.
  std::vector<DataFilePtr> appendRewrite(const std::vector<DataFilePtr>& files);

  // Adds the files that a compaction removed and added to 'compactIncrement_',
  // and deletes the files that it removed and an earlier compaction of the
  // write added, as Paimon Java's MergeTreeWriter.updateCompactResult() does.
  void updateCompactResult(const CompactionResult& result);

  // Compares the min and max keys of the data files. Unset for an append-only
  // table.
  const std::optional<PaimonKeyComparator> keyComparator_;
  // The 'write.batch-size' table option: the number of rows to write to a data
  // file at a time. A data file rolls over after such a batch.
  const vector_size_t batchSize_;
  const WriteRowsFn writeRowsFn_;
  const CloseFileFn closeFileFn_;
  // Keeps the files of the bucket and compacts them.
  const std::unique_ptr<CompactManager> compactManager_;
  // Whether finish() first compacts all files of the bucket.
  const bool fullCompaction_;
  // 'compactManager_' took the existing files.
  const Options options_;

  // Files that the compactions so far removed and added.
  PaimonCommitMessage::CompactIncrement compactIncrement_;
};

} // namespace facebook::velox::connector::paimon::compact
