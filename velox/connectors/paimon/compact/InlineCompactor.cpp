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
#include "velox/connectors/paimon/compact/InlineCompactor.h"

#include <algorithm>

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/compact/CompactStrategy.h"
#include "velox/connectors/paimon/compact/MergeCompactManager.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

// Returns the manager of the compactions of a bucket of the primary-key table
// of 'handle', whose files before the write are 'existingFiles' and whose keys
// 'keyComparator' compares, which rewrites files with 'rewriter', as Paimon
// Java's MergeTreeCompactManagerFactory creates it.
std::unique_ptr<CompactManager> makeCompactManager(
    const PaimonInsertTableHandle& handle,
    const PaimonKeyComparator& keyComparator,
    std::vector<PaimonCommitMessage::DataFile> existingFiles,
    std::unique_ptr<CompactRewriter> rewriter) {
  const auto& options = handle.writeOptions().primaryKeyOptions->compaction;
  VELOX_USER_CHECK_GT(
      options.numSortedRunCompactionTrigger,
      0,
      "Paimon table option 'num-sorted-run.compaction-trigger' must be "
      "positive");
  std::vector<DataFilePtr> files;
  files.reserve(existingFiles.size());
  for (auto& file : existingFiles) {
    files.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  }
  Levels levels(files, options.numLevels, keyComparator);
  // A file of a section of one sorted run below 70% of the target file size
  // merges with the files next to it, as Paimon Java's
  // CoreOptions.compactionFileSize() sizes it.
  const auto compactionFileSize = handle.writeOptions().targetFileSize / 10 * 7;
  return std::make_unique<MergeCompactManager>(
      std::move(levels),
      CompactStrategy::create(handle.writeOptions().primaryKeyOptions.value()),
      keyComparator,
      std::move(rewriter),
      CompactManager::Options{
          .compactionFileSize = compactionFileSize,
          .forceRewriteAllFiles = options.forceRewriteAllFiles,
          .forceKeepDelete = options.keepDeletes,
      });
}

} // namespace

InlineCompactor::InlineCompactor(
    const PaimonInsertTableHandle& handle,
    Options options,
    WriteRowsFn writeRowsFn,
    CloseFileFn closeFileFn)
    : keyComparator_(handle.keyComparator()),
      batchSize_(handle.writeOptions().writeBatchSize),
      createReaderFn_(std::move(options.createReaderFn)),
      deleteFileFn_(std::move(options.deleteFileFn)),
      writeRowsFn_(std::move(writeRowsFn)),
      closeFileFn_(std::move(closeFileFn)),
      compactManager_(makeCompactManager(
          handle,
          keyComparator_,
          std::move(options.existingFiles),
          std::make_unique<Rewriter>(this))) {
  VELOX_CHECK_NOT_NULL(createReaderFn_);
  VELOX_CHECK_NOT_NULL(deleteFileFn_);
  VELOX_CHECK_NOT_NULL(writeRowsFn_);
  VELOX_CHECK_NOT_NULL(closeFileFn_);
}

void InlineCompactor::addNewFile(const PaimonCommitMessage::DataFile& file) {
  compactManager_->addNewFile(
      std::make_shared<const PaimonCommitMessage::DataFile>(file));
}

void InlineCompactor::compact() {
  if (const auto result = compactManager_->compact(/*fullCompaction=*/false)) {
    updateCompactResult(*result);
  }
}

PaimonCommitMessage::CompactIncrement InlineCompactor::finish() {
  // Paimon Java compacts before each commit, after the last write of the
  // buffered rows, even if it writes no rows.
  compact();
  return std::move(compactIncrement_);
}

CompactionResult InlineCompactor::rewrite(
    int32_t outputLevel,
    bool dropDelete,
    const std::vector<std::vector<SortedRun>>& sections) {
  CompactionResult result;
  for (const auto& section : sections) {
    for (const auto& run : section) {
      result.filesToRemove.insert(
          result.filesToRemove.end(), run.files().begin(), run.files().end());
    }
  }
  const DataFileCallback onClose = [&](PaimonCommitMessage::DataFile file) {
    file.level = outputLevel;
    file.fileSource = PaimonDataFile::Source::kCompact;
    result.filesToAdd.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  };
  // The rows keep their sequence numbers.
  const auto reader = createReaderFn_(keyComparator_, sections, dropDelete);
  while (const auto rows = reader->next(batchSize_)) {
    writeRowsFn_(*rows, onClose);
  }
  closeFileFn_();
  return result;
}

void InlineCompactor::updateCompactResult(const CompactionResult& result) {
  auto& removed = compactIncrement_.filesToRemove;
  auto& added = compactIncrement_.filesToAdd;
  for (const auto& file : result.filesToRemove) {
    const auto it = std::find(added.begin(), added.end(), *file);
    if (it == added.end()) {
      removed.emplace_back(*file);
      continue;
    }
    added.erase(it);
    // An earlier compaction of the write added the file, which no commit
    // needs, unless a compaction moved it to another level without rewriting
    // it, so that commits need it under the same name at its first or last
    // level.
    const auto& name = file->fileName;
    const bool committed = std::any_of(
                               removed.begin(),
                               removed.end(),
                               [&](const auto& other) {
                                 return other.fileName == name;
                               }) ||
        std::any_of(result.filesToAdd.begin(),
                    result.filesToAdd.end(),
                    [&](const auto& other) { return other->fileName == name; });
    if (!committed) {
      // Deletes the files one at a time, as Paimon Java does: file systems have
      // no batch delete, and a compaction removes few files.
      deleteFileFn_(*file);
    }
  }
  for (const auto& file : result.filesToAdd) {
    added.emplace_back(*file);
  }
}

} // namespace facebook::velox::connector::paimon::compact
