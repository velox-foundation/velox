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
#include <optional>

#include "velox/connectors/paimon/compact/CompactionResult.h"
#include "velox/connectors/paimon/compact/Levels.h"

namespace facebook::velox::connector::paimon::compact {

/// Keeps the current data files of a bucket and compacts them, as Paimon Java's
/// CompactManager does, but in the calling thread rather than on an executor.
/// MergeCompactManager compacts the buckets of primary-key tables, and
/// AppendCompactManager those of append-only tables.
class CompactManager {
 public:
  /// Settings of the compactions, from the table options. Each manager ignores
  /// the settings that apply only to the other kind of table.
  struct Options {
    // --- Both kinds of tables ---

    /// Size in bytes below which a file is small. A compaction of a primary-key
    /// table merges a small file of a section of one sorted run with the files
    /// next to it rather than moves it to the output level. A full compaction
    /// of an append-only table rewrites files if most of them are small. With
    /// zero, no file is small.
    int64_t compactionFileSize{0};

    /// Makes full compactions rewrite all files of the bucket. Compactions of a
    /// primary-key table that are not full then also rewrite every file that
    /// they pick rather than move files to the output level.
    bool forceRewriteAllFiles{false};

    // --- Primary-key tables only ---

    /// Keeps DELETE and UPDATE_BEFORE rows in every level. By default, a
    /// compaction drops them once its output is the oldest data of the bucket,
    /// as no older row is left for them to delete. That does not hold for a
    /// chain table ('chain-table.enabled'), whose reads merge the bucket with
    /// the same bucket of earlier partitions: dropping a delete would bring
    /// back the row that it deletes in an earlier partition.
    bool forceKeepDelete{false};

    // --- Append-only tables only ---

    /// Number of files that a compaction that is not full rewrites, the
    /// 'compaction.min.file-num' table option.
    int32_t minFileNum{5};

    /// Target size in bytes of the data files, the 'target-file-size' table
    /// option. A compaction that is not full passes over the first of the files
    /// that it considers once their sizes add up to twice this size. With zero,
    /// it passes over every file unless 'minFileNum' is 1.
    int64_t targetFileSize{0};

    /// Number of files that a full compaction of a table without deletion
    /// vectors needs. No table option sets it: Paimon Java always takes 3, its
    /// BucketedAppendCompactManager.FULL_COMPACT_MIN_FILE.
    int32_t fullCompactionMinFileNum{3};

    /// Tells whether a file has a deletion vector, for a table with deletion
    /// vectors, and null for other tables. If set, full compactions also
    /// rewrite files for their deletion vectors, however few or large.
    std::function<bool(const DataFilePtr&)> hasDeletionVectorFn{};
  };

  virtual ~CompactManager() = default;

  /// Adds 'file', a data file that is new in the bucket.
  virtual void addNewFile(const DataFilePtr& file) = 0;

  /// Compacts the bucket once: fully if 'fullCompaction', or else the files
  /// that the table options ask to compact. Returns the files that the
  /// compaction removed and added, or nullopt if there was nothing to compact.
  /// May be called several times: each compaction picks from the files that the
  /// ones before it left in the bucket.
  virtual std::optional<CompactionResult> compact(bool fullCompaction) = 0;
};

} // namespace facebook::velox::connector::paimon::compact
