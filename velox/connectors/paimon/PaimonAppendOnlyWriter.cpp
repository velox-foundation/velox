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
#include "velox/connectors/paimon/PaimonAppendOnlyWriter.h"

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonDataFile.h"
#include "velox/connectors/paimon/compact/AppendCompactManager.h"
#include "velox/connectors/paimon/compact/AppendFileReader.h"

namespace facebook::velox::connector::paimon {
namespace {

// Returns the manager of the compactions of a bucket of the append-only table
// of 'handle', whose files before the write are 'existingFiles', which rewrites
// files with 'rewriteFn'.
std::unique_ptr<compact::CompactManager> makeCompactManager(
    const PaimonInsertTableHandle& handle,
    std::vector<PaimonCommitMessage::DataFile> existingFiles,
    compact::AppendCompactManager::RewriteFn rewriteFn) {
  std::vector<compact::DataFilePtr> files;
  files.reserve(existingFiles.size());
  for (auto& file : existingFiles) {
    files.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  }
  const auto& writeOptions = handle.writeOptions();
  return std::make_unique<compact::AppendCompactManager>(
      files,
      std::move(rewriteFn),
      compact::CompactManager::Options{
          // Paimon Java's CoreOptions.compactionFileSize().
          .compactionFileSize = writeOptions.targetFileSize / 10 * 7,
          .minFileNum = writeOptions.appendCompaction.value().minFileNum,
          .targetFileSize = writeOptions.targetFileSize,
      });
}

} // namespace

PaimonAppendOnlyWriter::PaimonAppendOnlyWriter(
    std::shared_ptr<const PaimonInsertTableHandle> handle,
    int64_t firstSequenceNumber,
    CreateFileWriterFn createDataFileWriterFn,
    GetFileBytesFn getDataFileBytesFn,
    std::optional<CompactionOptions> compactionOptions)
    : PaimonRecordWriter(
          std::move(handle),
          std::move(createDataFileWriterFn),
          std::move(getDataFileBytesFn)),
      compactManager_(
          compactionOptions.has_value()
              ? makeCompactManager(
                    *handle_,
                    std::move(compactionOptions->existingFiles),
                    [this](const std::vector<compact::DataFilePtr>& files) {
                      return rewrite(files);
                    })
              : nullptr),
      compactionOptions_(std::move(compactionOptions)),
      nextSequenceNumber_(firstSequenceNumber) {
  setState(State::kRunning);
}

void PaimonAppendOnlyWriter::write(const VectorPtr& data) {
  checkRunning();
  // Paimon Java opens a data file for its first row.
  if (data->size() == 0) {
    return;
  }
  writeDataFile(data, [this](PaimonCommitMessage::DataFile file) {
    addNewFile(std::move(file));
  });
}

void PaimonAppendOnlyWriter::flush() {
  checkRunning();
  if (dataFileWriter_ != nullptr) {
    dataFileWriter_->flush();
  }
}

bool PaimonAppendOnlyWriter::finish() {
  return true;
}

std::unique_ptr<dwio::common::FileMetadata> PaimonAppendOnlyWriter::close() {
  // If the compaction fails, the writer stays in this state, in which abort()
  // can still abort the data file that the compaction writes.
  setState(State::kFinishing);
  // The compaction picks files by their sizes and reads them, so the last data
  // file must be complete.
  closeDataFile();
  compact();
  setState(State::kClosed);
  return nullptr;
}

void PaimonAppendOnlyWriter::addNewFile(PaimonCommitMessage::DataFile file) {
  file.minSequenceNumber =
      handle_->writeOptions().dataEvolution ? 0 : nextSequenceNumber_;
  file.maxSequenceNumber = file.minSequenceNumber + file.rowCount - 1;
  nextSequenceNumber_ += file.rowCount;
  if (compactManager_ != nullptr) {
    compactManager_->addNewFile(
        std::make_shared<const PaimonCommitMessage::DataFile>(file));
  }
  dataFiles_.emplace_back(std::move(file));
}

void PaimonAppendOnlyWriter::compact() {
  if (compactManager_ == nullptr) {
    return;
  }
  const auto result = compactManager_->compact(/*fullCompaction=*/false);
  if (!result.has_value()) {
    return;
  }
  for (const auto& file : result->filesToRemove) {
    compactIncrement_.filesToRemove.emplace_back(*file);
  }
  for (const auto& file : result->filesToAdd) {
    compactIncrement_.filesToAdd.emplace_back(*file);
  }
}

std::vector<compact::DataFilePtr> PaimonAppendOnlyWriter::rewrite(
    const std::vector<compact::DataFilePtr>& files) {
  VELOX_CHECK(!files.empty());
  std::vector<compact::DataFilePtr> newFiles;
  auto nextSequenceNumber = files.front()->minSequenceNumber;
  const DataFileCallback onClose = [&](PaimonCommitMessage::DataFile file) {
    file.fileSource = PaimonDataFile::Source::kCompact;
    file.minSequenceNumber = nextSequenceNumber;
    file.maxSequenceNumber = nextSequenceNumber + file.rowCount - 1;
    nextSequenceNumber += file.rowCount;
    newFiles.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  };
  const auto& options = compactionOptions_.value();
  std::vector<PaimonDataFile> dataFiles;
  dataFiles.reserve(files.size());
  for (const auto& file : files) {
    dataFiles.emplace_back(
        toPaimonDataFile(*file, dataFilePath(options.bucketDirectory, *file)));
  }
  compact::AppendFileReader reader(
      *options.tableHandle,
      dataFiles,
      options.connectorQueryCtx,
      options.fileConfig,
      options.fileHandleFactory,
      options.executor);
  while (const auto rows = reader.next(batchSize_)) {
    writeDataFile(rows, onClose);
  }
  closeDataFile();
  return newFiles;
}

} // namespace facebook::velox::connector::paimon
