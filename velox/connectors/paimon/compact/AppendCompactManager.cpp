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
#include "velox/connectors/paimon/compact/AppendCompactManager.h"

#include <algorithm>
#include <deque>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon::compact {

AppendCompactManager::AppendCompactManager(
    const std::vector<DataFilePtr>& existingFiles,
    std::unique_ptr<Rewriter> rewriter,
    const Options& options)
    : options_(options), rewriter_(std::move(rewriter)) {
  VELOX_CHECK_NOT_NULL(rewriter_);
  for (const auto& file : existingFiles) {
    addNewFile(file);
  }
}

void AppendCompactManager::addNewFile(const DataFilePtr& file) {
  VELOX_CHECK_NOT_NULL(file);
  // Keeps the files in the order that their rows were written in, since a
  // compaction picks files in a row, oldest first. A file goes after those with
  // the same smallest sequence number.
  const auto position = std::upper_bound(
      files_.begin(),
      files_.end(),
      file->minSequenceNumber,
      [](int64_t sequenceNumber, const DataFilePtr& other) {
        return sequenceNumber < other->minSequenceNumber;
      });
  files_.insert(position, file);
}

std::optional<CompactionResult> AppendCompactManager::compact(
    bool fullCompaction) {
  auto filesToRewrite =
      fullCompaction && canFullyCompact() ? pickFullCompaction() : pickFiles();
  if (filesToRewrite.empty()) {
    return std::nullopt;
  }
  auto newFiles = rewriter_->rewrite(filesToRewrite);
  // The new files take the place of the rewritten ones, which are in a row, so
  // that the next compaction finds the current files of the bucket in order.
  const auto first =
      std::find(files_.begin(), files_.end(), filesToRewrite.front());
  const auto position =
      files_.erase(first, first + static_cast<int64_t>(filesToRewrite.size()));
  files_.insert(position, newFiles.begin(), newFiles.end());
  return CompactionResult{
      .filesToRemove = std::move(filesToRewrite),
      .filesToAdd = std::move(newFiles)};
}

bool AppendCompactManager::canFullyCompact() const {
  return options_.forceRewriteAllFiles ||
      options_.hasDeletionVectorFn != nullptr ||
      static_cast<int64_t>(files_.size()) >= options_.fullCompactionMinFileNum;
}

std::vector<DataFilePtr> AppendCompactManager::pickFiles() const {
  // Files in a row to compact, a window that moves from the oldest file on.
  std::deque<DataFilePtr> candidates;
  int64_t totalSize{0};
  for (const auto& file : files_) {
    candidates.emplace_back(file);
    totalSize += file->fileSize;
    if (static_cast<int64_t>(candidates.size()) >= options_.minFileNum) {
      return std::vector<DataFilePtr>(candidates.begin(), candidates.end());
    }
    // Too few files, but already twice the target size, so they are large and
    // merging them would save little. Skips the oldest one and goes on with the
    // others.
    if (totalSize >= options_.targetFileSize * 2) {
      totalSize -= candidates.front()->fileSize;
      candidates.pop_front();
    }
  }
  return {};
}

std::vector<DataFilePtr> AppendCompactManager::pickFullCompaction() const {
  if (options_.forceRewriteAllFiles) {
    return files_;
  }
  // Skips the large files at the start, which stay in the table as they are, up
  // to the first file that is small or has a deletion vector. The files after
  // that one are all candidates, large ones too, since a compaction must
  // rewrite files in a row to keep the order of their rows.
  const auto firstCandidate =
      std::find_if(files_.begin(), files_.end(), [&](const DataFilePtr& file) {
        return isSmall(file) || hasDeletionVector(file);
      });
  std::vector<DataFilePtr> candidates(firstCandidate, files_.end());
  // A table with deletion vectors always rewrites the candidates, as in Paimon
  // Java, to drop the rows that the vectors delete.
  if (options_.hasDeletionVectorFn != nullptr) {
    return candidates;
  }
  // Without deletion vectors, a rewrite only merges small files into larger
  // ones. That is worth it if there are enough files and more than half of them
  // are small. Otherwise most of the work would be to copy large files.
  const auto numFiles = static_cast<int64_t>(candidates.size());
  const auto numSmallFiles = std::count_if(
      candidates.begin(), candidates.end(), [&](const DataFilePtr& file) {
        return isSmall(file);
      });
  const bool hasEnoughFiles = numFiles >= options_.fullCompactionMinFileNum;
  const bool mostAreSmall = numSmallFiles * 2 > numFiles;
  if (hasEnoughFiles && mostAreSmall) {
    return candidates;
  }
  return {};
}

} // namespace facebook::velox::connector::paimon::compact
