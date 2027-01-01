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
#include <string>
#include <unordered_map>
#include <vector>

#include "velox/connectors/common/FileConfig.h"
#include "velox/connectors/paimon/PaimonConnectorSplit.h"
#include "velox/connectors/paimon/PaimonSplitReader.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/dwio/common/Statistics.h"

namespace facebook::velox::connector::paimon::compact {

/// Reads the rows of the data files of a bucket of an append-only table that a
/// compaction rewrites, in the order of the files, as Paimon Java's
/// RawFileSplitRead reads them for its compactions. Leaves out the rows that
/// the deletion files of the files delete. Returns timestamps with all their
/// digits, whatever precision the session reads them with.
class AppendFileReader {
 public:
  /// 'tableHandle' is the handle of an append-only table, whose filters the
  /// reads ignore.
  AppendFileReader(
      const PaimonTableHandle& tableHandle,
      const std::vector<PaimonDataFile>& files,
      const ConnectorQueryCtx* connectorQueryCtx,
      std::shared_ptr<const connector::FileConfig> fileConfig,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* executor);

  /// Returns up to 'size' rows of the columns of the table, with no lazy
  /// columns, or nullptr after the last row.
  RowVectorPtr next(uint64_t size);

 private:
  // Columns of the table, which next() returns.
  const RowTypePtr outputType_;
  memory::MemoryPool* const pool_;
  // Handles of the partition columns of the reads, which have none: the files
  // store the values of partition columns.
  const std::unordered_map<std::string, connector::FileColumnHandlePtr>
      partitionKeys_;
  dwio::common::RuntimeStats runtimeStats_;
  std::unique_ptr<PaimonSplitReader> reader_;
};

} // namespace facebook::velox::connector::paimon::compact
