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

#include <memory>
#include <optional>
#include <vector>

#include "velox/connectors/paimon/compact/CompactManager.h"
#include "velox/connectors/paimon/compact/CompactionResult.h"
#include "velox/connectors/paimon/compact/Levels.h"

namespace facebook::velox::connector::paimon::compact {

/// Keeps the data files of a bucket of an append-only table with fixed buckets
/// and compacts them, picking the files as Paimon Java's
/// BucketedAppendCompactManager does. A compaction rewrites files in a row, in
/// the order of their sequence numbers, into new files whose rows take the
/// sequence numbers from the smallest of the first file on, so that the rows of
/// the bucket keep their order.
///
/// A compaction that is not full rewrites the first Options::minFileNum files
/// in a row whose sizes, without the last one, add up to less than twice
/// Options::targetFileSize. A full one rewrites the files from the first small
/// one on if most of them are small. For a table with deletion vectors, it
/// always rewrites the files from the first that is small or has a deletion
/// vector on. With too few files for a full compaction, compacts as if it was
/// not full, as Paimon Java's writers do.
///
/// Each compaction picks from all current files of the bucket. Paimon Java's
/// manager instead forgets the files that a compaction skips, and its new files
/// except for a small last one. Only the next writer considers them again.
class AppendCompactManager final : public CompactManager {
 public:
  /// Writes the new files of the compactions, as Paimon Java's
  /// BucketedAppendCompactManager.CompactRewriter does.
  class Rewriter {
   public:
    virtual ~Rewriter() = default;

    /// Rewrites the rows of 'files', in order, into new files, and returns
    /// them.
    virtual std::vector<DataFilePtr> rewrite(
        const std::vector<DataFilePtr>& files) = 0;
  };

  /// 'existingFiles' are the files of the bucket before the write, and
  /// 'rewriter' writes the new files of the compactions.
  AppendCompactManager(
      const std::vector<DataFilePtr>& existingFiles,
      std::unique_ptr<Rewriter> rewriter,
      const Options& options);

  void addNewFile(const DataFilePtr& file) override;

  std::optional<CompactionResult> compact(bool fullCompaction) override;

 private:
  // Returns whether there are enough files for a full compaction, as Paimon
  // Java's BucketedAppendCompactManager.triggerFullCompaction() checks.
  bool canFullyCompact() const;

  // Returns the files that a compaction that is not full rewrites, as Paimon
  // Java's BucketedAppendCompactManager.pickCompactBefore() picks them, or no
  // files if there are too few.
  std::vector<DataFilePtr> pickFiles() const;

  // Returns the files that a full compaction rewrites, as Paimon Java's
  // FullCompactTask picks them, or no files if it is not worth it.
  std::vector<DataFilePtr> pickFullCompaction() const;

  bool isSmall(const DataFilePtr& file) const {
    return file->fileSize < options_.compactionFileSize;
  }

  bool hasDeletionVector(const DataFilePtr& file) const {
    return options_.hasDeletionVectorFn != nullptr &&
        options_.hasDeletionVectorFn(file);
  }

  const Options options_;
  // Writes the new files of the compactions.
  const std::unique_ptr<Rewriter> rewriter_;
  // Files of the bucket, with the results of the compactions so far, in the
  // order of their sequence numbers.
  std::vector<DataFilePtr> files_;
};

} // namespace facebook::velox::connector::paimon::compact
