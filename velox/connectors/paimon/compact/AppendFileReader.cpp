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
#include "velox/connectors/paimon/compact/AppendFileReader.h"

#include "velox/common/Casts.h"
#include "velox/connectors/common/FileDataSource.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

// Returns the handle of the append-only table of 'tableHandle' with no
// filters.
std::shared_ptr<const PaimonTableHandle> makeReadTableHandle(
    const PaimonTableHandle& tableHandle) {
  VELOX_CHECK_EQ(tableHandle.tableType(), PaimonTableType::kAppendOnly);
  return std::make_shared<PaimonTableHandle>(
      tableHandle.connectorId(),
      tableHandle.name(),
      tableHandle.schemaId(),
      tableHandle.rowType(),
      tableHandle.fieldIds(),
      tableHandle.tableType(),
      tableHandle.partitionKeys(),
      tableHandle.options(),
      common::SubfieldFilters{},
      /*remainingFilter=*/nullptr,
      std::vector<connector::FileColumnHandlePtr>{},
      /*sampleRate=*/1.0,
      tableHandle.dbName(),
      tableHandle.primaryKeys(),
      tableHandle.schemas());
}

} // namespace

AppendFileReader::AppendFileReader(
    const PaimonTableHandle& tableHandle,
    const std::vector<PaimonDataFile>& files,
    const ConnectorQueryCtx* connectorQueryCtx,
    std::shared_ptr<const connector::FileConfig> fileConfig,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor)
    : outputType_(tableHandle.rowType()),
      pool_(connectorQueryCtx->memoryPool()) {
  // A rawConvertible split, whose files the reader reads in order.
  auto split = std::make_shared<PaimonConnectorSplit>(
      tableHandle.connectorId(),
      /*snapshotId=*/0,
      PaimonTableType::kAppendOnly,
      files,
      /*partitionKeys=*/
      std::unordered_map<std::string, std::optional<std::string>>{},
      /*tableBucketNumber=*/std::nullopt,
      /*rawConvertible=*/true);
  reader_ = std::make_unique<PaimonSplitReader>(
      std::move(split),
      makeReadTableHandle(tableHandle),
      &partitionKeys_,
      connectorQueryCtx,
      fileConfig,
      outputType_,
      std::make_shared<io::IoStatistics>(),
      std::make_shared<io::IoStatistics>(),
      std::make_shared<IoStats>(),
      fileHandleFactory,
      executor,
      connector::FileDataSource::makeScanSpec(
          outputType_,
          /*outputSubfields=*/{},
          /*subfieldFilters=*/{},
          outputType_,
          /*partitionKeys=*/{},
          /*infoColumns=*/{},
          /*specialColumns=*/{},
          /*disableStatsBasedFilterReorder=*/false,
          pool_),
      // The rewritten files must keep every digit of their timestamps.
      TimestampPrecision::kNanoseconds);
  reader_->initialize(/*randomSkip=*/nullptr, /*remainingFilterColumns=*/{});
  reader_->prepareSplit(/*metadataFilter=*/nullptr, runtimeStats_);
}

RowVectorPtr AppendFileReader::next(uint64_t size) {
  // A new vector for each batch, which the caller may keep.
  VectorPtr output = BaseVector::create(outputType_, 0, pool_);
  // A batch may have no rows if deletion vectors delete them all.
  while (reader_->next(size, output) > 0) {
    if (output->size() > 0) {
      // File writers pick how they write a column from its encoding, which a
      // lazy vector hides.
      output->loadedVector();
      return checkedPointerCast<RowVector>(output);
    }
  }
  return nullptr;
}

} // namespace facebook::velox::connector::paimon::compact
