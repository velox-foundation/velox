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
#include "velox/common/file/FileSystems.h"
#include "velox/connectors/paimon/PaimonDataFile.h"
#include "velox/connectors/paimon/compact/AppendFileReader.h"
#include "velox/connectors/paimon/compact/CompactStrategy.h"
#include "velox/connectors/paimon/compact/MergeCompactManager.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

// Returns 'files' as the managers of compactions keep them.
std::vector<DataFilePtr> toDataFilePtrs(
    std::vector<PaimonCommitMessage::DataFile> files) {
  std::vector<DataFilePtr> filePtrs;
  filePtrs.reserve(files.size());
  for (auto& file : files) {
    filePtrs.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  }
  return filePtrs;
}

// Returns the size in bytes below which a file of the table of 'handle' is
// small: 70% of the target file size, as Paimon Java's
// CoreOptions.compactionFileSize() returns it.
int64_t compactionFileSize(const PaimonInsertTableHandle& handle) {
  return handle.writeOptions().targetFileSize / 10 * 7;
}

// Returns the manager of the compactions of a bucket of the primary-key table
// of 'handle', whose files before the write are 'existingFiles' and whose keys
// 'keyComparator' compares, which rewrites files with 'rewriter', as Paimon
// Java's MergeTreeCompactManagerFactory creates it.
std::unique_ptr<CompactManager> makeMergeCompactManager(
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
  Levels levels(
      toDataFilePtrs(std::move(existingFiles)),
      options.numLevels,
      keyComparator);
  return std::make_unique<MergeCompactManager>(
      std::move(levels),
      CompactStrategy::create(handle.writeOptions().primaryKeyOptions.value()),
      keyComparator,
      std::move(rewriter),
      CompactManager::Options{
          .compactionFileSize = compactionFileSize(handle),
          .forceRewriteAllFiles = options.forceRewriteAllFiles,
          .forceKeepDelete = options.keepDeletes,
      });
}

// Returns the manager of the compactions of a bucket of the append-only table
// of 'handle', whose files before the write are 'existingFiles', which rewrites
// files with 'rewriter'.
std::unique_ptr<CompactManager> makeAppendCompactManager(
    const PaimonInsertTableHandle& handle,
    std::vector<PaimonCommitMessage::DataFile> existingFiles,
    std::unique_ptr<AppendCompactManager::Rewriter> rewriter) {
  const auto& writeOptions = handle.writeOptions();
  const auto& options = writeOptions.appendCompaction.value();
  return std::make_unique<AppendCompactManager>(
      toDataFilePtrs(std::move(existingFiles)),
      std::move(rewriter),
      CompactManager::Options{
          .compactionFileSize = compactionFileSize(handle),
          .forceRewriteAllFiles = options.forceRewriteAllFiles,
          .minFileNum = options.minFileNum,
          .targetFileSize = writeOptions.targetFileSize,
      });
}

// Returns whether the table of 'handle' asks for a full compaction before each
// commit.
bool fullCompactionOnCommit(const PaimonInsertTableHandle& handle) {
  const auto& options = handle.writeOptions();
  return options.primaryKeyOptions.has_value()
      ? options.primaryKeyOptions->compaction.fullCompactionOnCommit
      : options.appendCompaction.value().fullCompactionOnCommit;
}

} // namespace

InlineCompactor::InlineCompactor(
    const PaimonInsertTableHandle& handle,
    Options options,
    WriteRowsFn writeRowsFn,
    CloseFileFn closeFileFn)
    : keyComparator_(
          handle.writeOptions().primaryKeyOptions.has_value()
              ? std::make_optional(handle.keyComparator())
              : std::nullopt),
      batchSize_(handle.writeOptions().writeBatchSize),
      writeRowsFn_(std::move(writeRowsFn)),
      closeFileFn_(std::move(closeFileFn)),
      compactManager_(
          keyComparator_.has_value()
              ? makeMergeCompactManager(
                    handle,
                    *keyComparator_,
                    std::move(options.existingFiles),
                    std::make_unique<MergeRewriter>(this))
              : makeAppendCompactManager(
                    handle,
                    std::move(options.existingFiles),
                    std::make_unique<AppendRewriter>(this))),
      fullCompaction_(fullCompactionOnCommit(handle)),
      options_(std::move(options)) {
  VELOX_CHECK_NOT_NULL(options_.tableHandle);
  VELOX_CHECK(!options_.bucketDirectory.empty());
  VELOX_CHECK_NOT_NULL(options_.connectorQueryCtx);
  VELOX_CHECK_NOT_NULL(options_.fileConfig);
  VELOX_CHECK_NOT_NULL(options_.fileHandleFactory);
  VELOX_CHECK_NOT_NULL(writeRowsFn_);
  VELOX_CHECK_NOT_NULL(closeFileFn_);
}

void InlineCompactor::addNewFile(const PaimonCommitMessage::DataFile& file) {
  compactManager_->addNewFile(
      std::make_shared<const PaimonCommitMessage::DataFile>(file));
}

void InlineCompactor::compact() {
  compact(/*fullCompaction=*/false);
}

PaimonCommitMessage::CompactIncrement InlineCompactor::finish() {
  if (fullCompaction_) {
    compact(/*fullCompaction=*/true);
  }
  // Paimon Java compacts before each commit, even if the write has no rows.
  compact(/*fullCompaction=*/false);
  return std::move(compactIncrement_);
}

void InlineCompactor::compact(bool fullCompaction) {
  if (const auto result = compactManager_->compact(fullCompaction)) {
    updateCompactResult(*result);
  }
}

CompactionResult InlineCompactor::mergeRewrite(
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
  const auto reader = createMergeReader(sections, dropDelete);
  while (const auto rows = reader->next(batchSize_)) {
    writeRowsFn_(rows, onClose);
  }
  closeFileFn_();
  return result;
}

std::unique_ptr<MergeTreeReader> InlineCompactor::createMergeReader(
    const std::vector<std::vector<SortedRun>>& sections,
    bool dropDelete) const {
  std::vector<std::vector<PaimonDataFile>> files;
  files.reserve(sections.size());
  for (const auto& section : sections) {
    auto& sectionFiles = files.emplace_back();
    for (const auto& run : section) {
      for (const auto& file : run.files()) {
        sectionFiles.emplace_back(toPaimonDataFile(
            *file, dataFilePath(options_.bucketDirectory, *file)));
      }
    }
  }
  return std::make_unique<MergeTreeReader>(
      *options_.tableHandle,
      *keyComparator_,
      std::move(files),
      dropDelete,
      options_.connectorQueryCtx,
      options_.fileConfig,
      options_.fileHandleFactory,
      options_.executor);
}

std::vector<DataFilePtr> InlineCompactor::appendRewrite(
    const std::vector<DataFilePtr>& files) {
  VELOX_CHECK(!files.empty());
  std::vector<DataFilePtr> newFiles;
  auto nextSequenceNumber = files.front()->minSequenceNumber;
  const DataFileCallback onClose = [&](PaimonCommitMessage::DataFile file) {
    file.fileSource = PaimonDataFile::Source::kCompact;
    file.minSequenceNumber = nextSequenceNumber;
    file.maxSequenceNumber = nextSequenceNumber + file.rowCount - 1;
    nextSequenceNumber += file.rowCount;
    newFiles.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  };
  std::vector<PaimonDataFile> dataFiles;
  dataFiles.reserve(files.size());
  for (const auto& file : files) {
    dataFiles.emplace_back(
        toPaimonDataFile(*file, dataFilePath(options_.bucketDirectory, *file)));
  }
  AppendFileReader reader(
      *options_.tableHandle,
      dataFiles,
      options_.connectorQueryCtx,
      options_.fileConfig,
      options_.fileHandleFactory,
      options_.executor);
  while (const auto rows = reader.next(batchSize_)) {
    writeRowsFn_(rows, onClose);
  }
  closeFileFn_();
  return newFiles;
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
      const auto path = dataFilePath(options_.bucketDirectory, *file);
      deleteDataFile(
          path,
          *file,
          *filesystems::getFileSystem(path, options_.fileConfig->config()));
    }
  }
  for (const auto& file : result.filesToAdd) {
    added.emplace_back(*file);
  }
}

} // namespace facebook::velox::connector::paimon::compact
