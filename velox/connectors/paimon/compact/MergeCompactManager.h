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

#include "velox/connectors/paimon/PaimonKeyComparator.h"
#include "velox/connectors/paimon/compact/CompactManager.h"
#include "velox/connectors/paimon/compact/CompactRewriter.h"
#include "velox/connectors/paimon/compact/CompactStrategy.h"
#include "velox/connectors/paimon/compact/CompactionResult.h"
#include "velox/connectors/paimon/compact/Levels.h"

namespace facebook::velox::connector::paimon::compact {

/// Keeps the levels of a bucket of a primary-key table and compacts them, as
/// Paimon Java's MergeTreeCompactManager does.
class MergeCompactManager final : public CompactManager {
 public:
  /// 'strategy' picks the files of 'levels' to compact, 'comparator' orders
  /// their keys, and 'rewriter' writes the files of the compactions.
  MergeCompactManager(
      Levels levels,
      std::unique_ptr<CompactStrategy> strategy,
      PaimonKeyComparator comparator,
      std::unique_ptr<CompactRewriter> rewriter,
      const Options& options);

  /// Adds 'file' to level 'file->level', which may be any level. A file that a
  /// write flushes is in level 0. A file of another commit may be in a higher
  /// level: an overwrite of an empty partition commits as an append, and may
  /// have compacted its files before it commits, so a writer that follows the
  /// appends of a table, as Paimon Java's dedicated compaction does, adds them
  /// in the levels that they are in.
  void addNewFile(const DataFilePtr& file) override;

  std::optional<CompactionResult> compact(bool fullCompaction) override;

  const Levels& levels() const {
    return levels_;
  }

 private:
  const Options options_;
  // Picks the files of the compactions that are not full.
  const std::unique_ptr<CompactStrategy> strategy_;
  // Orders the keys of the files, to split them into sections that overlap.
  const PaimonKeyComparator comparator_;
  // Writes the files of the compactions.
  const std::unique_ptr<CompactRewriter> rewriter_;
  // Files of the bucket, with the results of the compactions so far.
  Levels levels_;
};

} // namespace facebook::velox::connector::paimon::compact
