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

namespace facebook::velox::connector::paimon {

PaimonAppendOnlyWriter::PaimonAppendOnlyWriter(
    std::shared_ptr<const PaimonInsertTableHandle> handle,
    int64_t firstSequenceNumber,
    CreateFileWriterFn createDataFileWriterFn,
    GetFileBytesFn getDataFileBytesFn,
    std::optional<compact::InlineCompactor::Options> compactionOptions)
    : PaimonRecordWriter(
          std::move(handle),
          std::move(createDataFileWriterFn),
          std::move(getDataFileBytesFn)),
      compactor_(
          compactionOptions.has_value()
              ? std::make_unique<compact::InlineCompactor>(
                    *handle_,
                    std::move(*compactionOptions),
                    [this](
                        const RowVectorPtr& rows,
                        const DataFileCallback& onClose) {
                      writeDataFile(rows, onClose);
                    },
                    [this]() { closeDataFile(); })
              : nullptr),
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
  if (compactor_ != nullptr) {
    compactIncrement_ = compactor_->finish();
  }
  setState(State::kClosed);
  return nullptr;
}

void PaimonAppendOnlyWriter::addNewFile(PaimonCommitMessage::DataFile file) {
  file.minSequenceNumber =
      handle_->writeOptions().dataEvolution ? 0 : nextSequenceNumber_;
  file.maxSequenceNumber = file.minSequenceNumber + file.rowCount - 1;
  nextSequenceNumber_ += file.rowCount;
  if (compactor_ != nullptr) {
    compactor_->addNewFile(file);
  }
  dataFiles_.emplace_back(std::move(file));
}

} // namespace facebook::velox::connector::paimon
