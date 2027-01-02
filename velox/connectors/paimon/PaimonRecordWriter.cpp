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
#include "velox/connectors/paimon/PaimonRecordWriter.h"

#include <algorithm>

#include <glog/logging.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {

// static
void PaimonRecordWriter::mergeRuntimeStats(
    const folly::F14FastMap<std::string, RuntimeMetric>& stats,
    folly::F14FastMap<std::string, RuntimeMetric>& mergedStats) {
  for (const auto& [name, metric] : stats) {
    auto [it, inserted] = mergedStats.emplace(name, metric);
    if (!inserted) {
      VELOX_CHECK_EQ(it->second.unit, metric.unit);
      it->second.merge(metric);
    }
  }
}

PaimonRecordWriter::PaimonRecordWriter(
    std::shared_ptr<const PaimonInsertTableHandle> handle,
    CreateFileWriterFn createDataFileWriterFn,
    GetFileBytesFn getDataFileBytesFn)
    : handle_(std::move(handle)),
      batchSize_(handle_->writeOptions().writeBatchSize),
      // Rolls over after each write if 'target-file-size' is 0, as Paimon Java
      // does after each check.
      targetFileSize_(
          static_cast<uint64_t>(
              std::max<int64_t>(handle_->writeOptions().targetFileSize, 1))),
      createDataFileWriterFn_(std::move(createDataFileWriterFn)),
      getDataFileBytesFn_(std::move(getDataFileBytesFn)) {
  VELOX_CHECK_NOT_NULL(createDataFileWriterFn_);
  VELOX_CHECK_NOT_NULL(getDataFileBytesFn_);
}

void PaimonRecordWriter::writeDataFile(
    const VectorPtr& rows,
    const DataFileCallback& onClose) {
  if (dataFileWriter_ == nullptr) {
    dataFileWriter_ = createDataFileWriterFn_(onClose);
  }
  dataFileWriter_->write(rows);
  if (getDataFileBytesFn_() >= targetFileSize_) {
    closeDataFile();
  }
}

void PaimonRecordWriter::closeDataFile() {
  if (dataFileWriter_ == nullptr) {
    return;
  }
  dataFileWriter_->close();
  mergeRuntimeStats(dataFileWriter_->runtimeStats(), closedFileStats_);
  dataFileWriter_.reset();
}

// static
void PaimonRecordWriter::abortFile(
    std::unique_ptr<dwio::common::Writer>& fileWriter) {
  if (fileWriter == nullptr) {
    return;
  }
  const auto writer = std::move(fileWriter);
  try {
    writer->abort();
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to abort Paimon file: " << e.what();
  }
}

void PaimonRecordWriter::abort() {
  setState(State::kAborted);
  abortFile(dataFileWriter_);
}

folly::F14FastMap<std::string, RuntimeMetric> PaimonRecordWriter::runtimeStats()
    const {
  auto stats = closedFileStats_;
  if (dataFileWriter_ != nullptr) {
    mergeRuntimeStats(dataFileWriter_->runtimeStats(), stats);
  }
  return stats;
}

} // namespace facebook::velox::connector::paimon
