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
#include <string>
#include <vector>

#include <folly/container/F14Map.h>

#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/dwio/common/Writer.h"

namespace facebook::velox::connector::paimon {

/// Writes the rows of a bucket of a table to data files, and compacts the files
/// of the bucket if the table asks for it, as Paimon Java's RecordWriter does.
/// PaimonAppendOnlyWriter writes the buckets of append-only tables, and
/// PaimonMergeTreeWriter those of primary-key tables.
///
/// Writes one data file at a time. A file rolls over to the next at the
/// 'target-file-size' table option. After close(), dataFiles() and
/// compactIncrement() hold the files that the commit message of the bucket
/// lists.
class PaimonRecordWriter : public dwio::common::Writer {
 public:
  /// Takes the metadata of a data file once its writer closes it.
  using DataFileCallback = std::function<void(PaimonCommitMessage::DataFile)>;

  /// Returns the writer of a new file, which calls the callback once it closes
  /// the file.
  using CreateFileWriterFn =
      std::function<std::unique_ptr<dwio::common::Writer>(DataFileCallback)>;

  /// Returns the number of bytes written to the current file.
  using GetFileBytesFn = std::function<uint64_t()>;

  void abort() override;

  /// Returns the runtime statistics of the writers of the data files.
  folly::F14FastMap<std::string, RuntimeMetric> runtimeStats() const override;

  /// Returns the metadata of the data files of new rows that the writer closed,
  /// in order. Lists a file even if a compaction rewrote it later: the append
  /// snapshot of the write adds the file, and the compact snapshot after it
  /// removes the file.
  const std::vector<PaimonCommitMessage::DataFile>& dataFiles() const {
    return dataFiles_;
  }

  /// Returns the files that the compactions of the writer removed from the
  /// bucket and added to it. A removed file may be a file of dataFiles(). Empty
  /// without compaction, and until the last compaction of the writer.
  const PaimonCommitMessage::CompactIncrement& compactIncrement() const {
    return compactIncrement_;
  }

 protected:
  // 'createDataFileWriterFn' returns the writer of the next data file. Closing
  // the writer completes the file and calls the callback that the function
  // takes with the metadata of the file, as a level-0 file of new rows.
  // 'getDataFileBytesFn' returns the number of bytes written to the current
  // data file.
  PaimonRecordWriter(
      std::shared_ptr<const PaimonInsertTableHandle> handle,
      CreateFileWriterFn createDataFileWriterFn,
      GetFileBytesFn getDataFileBytesFn);

  // Writes 'rows', which have the columns of the data files, to the current
  // data file, which it opens if there is none, and closes the file once it
  // reaches 'target-file-size'. Closing a file that it opens calls 'onClose'
  // with the metadata of the file.
  void writeDataFile(const VectorPtr& rows, const DataFileCallback& onClose);

  // Closes the current data file, if any.
  void closeDataFile();

  // Aborts the file of 'fileWriter', if any, and resets 'fileWriter'. Only logs
  // an error of the abort, such as that of a writer that failed to close its
  // file, so that the caller can abort the rest of the write.
  static void abortFile(std::unique_ptr<dwio::common::Writer>& fileWriter);

  // Adds 'stats' to 'mergedStats'.
  static void mergeRuntimeStats(
      const folly::F14FastMap<std::string, RuntimeMetric>& stats,
      folly::F14FastMap<std::string, RuntimeMetric>& mergedStats);

  const std::shared_ptr<const PaimonInsertTableHandle> handle_;
  // The 'write.batch-size' table option: the number of merged or compacted rows
  // that go to a data file at a time. A data file rolls over after such a
  // batch.
  const vector_size_t batchSize_;
  // The 'target-file-size' table option: the bytes at which a file rolls over.
  const uint64_t targetFileSize_;

  // Writer of the current data file, or null between files.
  std::unique_ptr<dwio::common::Writer> dataFileWriter_;
  // Value of dataFiles().
  std::vector<PaimonCommitMessage::DataFile> dataFiles_;
  // Value of compactIncrement().
  PaimonCommitMessage::CompactIncrement compactIncrement_;
  // Runtime statistics of the writers of the closed files, which runtimeStats()
  // merges with those of the open ones.
  folly::F14FastMap<std::string, RuntimeMetric> closedFileStats_;

 private:
  const CreateFileWriterFn createDataFileWriterFn_;
  const GetFileBytesFn getDataFileBytesFn_;
};

} // namespace facebook::velox::connector::paimon
