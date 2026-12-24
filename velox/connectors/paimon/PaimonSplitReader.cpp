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
#include "velox/connectors/paimon/PaimonSplitReader.h"

#include <fmt/ranges.h>
#include <folly/container/F14Set.h>
#include <algorithm>
#include <cstring>
#include <limits>

#include "velox/common/base/BitUtil.h"
#include "velox/connectors/common/FileConfig.h"
#include "velox/connectors/common/FileDataSource.h"
#include "velox/connectors/paimon/PaimonSchemaEvolution.h"
#include "velox/core/Expressions.h"
#include "velox/dwio/common/BufferUtil.h"
#include "velox/dwio/common/MetadataFilter.h"
#include "velox/dwio/common/Mutation.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/expression/ExprConstants.h"
#include "velox/expression/ExprToSubfieldFilter.h"
#include "velox/expression/ExprUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

// Table handle of the merge reads, which read the merge columns of a file.
// Columns missing from the file read as nulls. The reads take their filters
// from their ScanSpecs and metadata filters, which openMergeStreams() builds
// from PrimaryKeyFilters.
class MergeTableHandle final : public connector::FileTableHandle {
 public:
  MergeTableHandle(
      const connector::FileTableHandle& tableHandle,
      RowTypePtr mergeType)
      : connector::FileTableHandle(
            tableHandle.connectorId(),
            tableHandle.name(),
            tableHandle.dbName(),
            /*subfieldFilters=*/{},
            /*remainingFilter=*/nullptr,
            std::move(mergeType),
            tableHandle.tableParameters(),
            /*sampleRate=*/1.0,
            /*requiredSubfieldsComplete=*/false) {}

  std::vector<connector::FileColumnHandlePtr> filterColumnHandles()
      const override {
    return {};
  }
};

// Sets the options that bind the columns of a Paimon data file to the columns
// of 'fileSchema' by their field IDs 'fieldIds', one per column. Paimon Java
// stamps a field ID on every node of a data file, so a file without them
// fails.
void setFieldIdOptions(
    const RowType& fileSchema,
    const std::vector<PaimonFieldId>& fieldIds,
    dwio::common::ReaderOptions& options) {
  options.setFieldIds(PaimonSpecialFields::fieldIdTree(fileSchema, fieldIds));
  options.setFieldIdAttributeKey(
      std::string(PaimonSpecialFields::kFieldIdAttribute));
  options.setRequireFieldIds(true);
  // Field IDs bind the columns, so names need no lowercasing. Turn off what
  // the file config may ask for: the Parquet reader would lowercase the table
  // names that field IDs give the columns, and a column whose name has
  // capitals, such as _SEQUENCE_NUMBER, would read as null.
  options.setFileColumnNamesReadAsLowerCase(false);
}

// Returns whether a row of type 'tableType' that a file stores as 'fileType'
// reads as null when a scan reads all of its fields: whether the file lacks
// them all, or has only fields that are rows that read as null.
bool rowReadsAsNull(const RowType& fileType, const RowType& tableType) {
  for (column_index_t i = 0; i < tableType.size(); ++i) {
    const auto fileIndex = fileType.getChildIdxIfExists(tableType.nameOf(i));
    if (!fileIndex.has_value()) {
      continue;
    }
    const auto& fileChild = fileType.childAt(*fileIndex);
    const auto& tableChild = tableType.childAt(i);
    if (!fileChild->isRow() || !tableChild->isRow() ||
        !rowReadsAsNull(fileChild->asRow(), tableChild->asRow())) {
      return false;
    }
  }
  return true;
}

// Sets the fields of a row that Paimon Java reads as null to read as null, and
// adds their specs to 'nullSpecs'. Paimon Java leaves out of the read of a file
// the fields of a row that the file lacks, and reads a row with no field left
// as null. A scan that reads no field of a row reads whether it is null, for
// which Paimon Java reads all of its fields. 'spec' reads a row of type
// 'tableType' from a file that stores it as 'fileType'. Returns whether the
// row itself reads as null.
bool setNullRowFields(
    common::ScanSpec& spec,
    const RowType& fileType,
    const RowType& tableType,
    memory::MemoryPool* pool,
    std::vector<common::ScanSpec*>& nullSpecs) {
  if (spec.children().empty()) {
    return false;
  }
  bool readsAnyField{false};
  bool readsField{false};
  for (const auto& child : spec.children()) {
    if (child->isConstant() ||
        child->columnType() != common::ScanSpec::ColumnType::kRegular) {
      continue;
    }
    readsAnyField = true;
    const auto& name = child->fieldName();
    const auto fileIndex = fileType.getChildIdxIfExists(name);
    if (!fileIndex.has_value()) {
      continue;
    }
    const auto& fileChild = fileType.childAt(*fileIndex);
    const auto tableChild = tableType.findChild(name);
    if (fileChild->isRow() && tableChild->isRow() &&
        setNullRowFields(
            *child, fileChild->asRow(), tableChild->asRow(), pool, nullSpecs)) {
      child->setConstantValue(
          BaseVector::createNullConstant(tableChild, 1, pool));
      nullSpecs.push_back(child.get());
      continue;
    }
    readsField = true;
  }
  if (!readsAnyField) {
    return rowReadsAsNull(fileType, tableType);
  }
  return !readsField;
}

// Returns the field IDs of the columns of 'layout' of a merge read of
// 'tableHandle': a key, sequence field or value column takes those of its table
// column, and _SEQUENCE_NUMBER and _VALUE_KIND take their own. Primary-key
// files also copy the keys into _KEY_ columns, which have other field IDs and
// which files written in thin mode lack, so merges read the keys from the table
// columns.
std::vector<PaimonFieldId> mergeColumnFieldIds(
    const PaimonTableHandle& tableHandle,
    const PaimonMergeLayout& layout) {
  const auto& rowType = *tableHandle.rowType();
  const auto& type = *layout.type;
  std::vector<PaimonFieldId> fieldIds;
  fieldIds.reserve(type.size());
  for (column_index_t i = 0; i < type.size(); ++i) {
    if (i == layout.sequenceNumberChannel()) {
      fieldIds.push_back(
          {.id = PaimonSpecialFields::kSequenceNumberFieldId, .children = {}});
    } else if (i == layout.valueKindChannel()) {
      fieldIds.push_back(
          {.id = PaimonSpecialFields::kValueKindFieldId, .children = {}});
    } else {
      fieldIds.push_back(
          tableHandle.fieldIds()[rowType.getChildIdx(type.nameOf(i))]);
    }
  }
  return fieldIds;
}

// Fails if 'reader' counts other rows than the metadata of 'dataFile' does.
// The merge sizes the row selection of a file by the count in its metadata,
// and a read that skips rows cannot count the rows of the file itself.
void checkNumRows(
    const dwio::common::Reader& reader,
    const PaimonDataFile& dataFile) {
  if (const auto numRows = reader.numberOfRows()) {
    VELOX_USER_CHECK_EQ(
        *numRows,
        dataFile.rowCount,
        "Paimon data file row count must match its metadata: {}",
        dataFile.path);
  }
}

// Reads the merge columns of 'dataFile' for the merge, with the filters on
// primary keys its ScanSpec and metadata filter hold. Fails on a file whose
// row count differs from its metadata, and on a file the filters skip that
// lacks a primary key column. Such a column reads as nulls, which a filter on
// it rejects, so the read skips the file before the merge can check the
// column, and the scan would return older rows of the keys in the file.
class MergeFileSplitReader final : public PaimonFileReader {
 public:
  MergeFileSplitReader(
      const PaimonDataFile& dataFile,
      const std::shared_ptr<const connector::FileConnectorSplit>& fileSplit,
      const connector::FileTableHandlePtr& tableHandle,
      std::vector<PaimonFieldId> fieldIds,
      const std::unordered_map<std::string, connector::FileColumnHandlePtr>*
          partitionKeys,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<const connector::FileConfig>& fileConfig,
      const RowTypePtr& readerOutputType,
      const std::shared_ptr<io::IoStatistics>& dataIoStats,
      const std::shared_ptr<io::IoStatistics>& metadataIoStats,
      const std::shared_ptr<IoStats>& ioStats,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* ioExecutor,
      const std::shared_ptr<common::ScanSpec>& scanSpec,
      std::shared_ptr<const PaimonMergeLayout> layout)
      : PaimonFileReader(
            fileSplit,
            tableHandle,
            std::move(fieldIds),
            partitionKeys,
            connectorQueryCtx,
            fileConfig,
            readerOutputType,
            dataIoStats,
            metadataIoStats,
            ioStats,
            fileHandleFactory,
            ioExecutor,
            scanSpec),
        dataFile_(dataFile),
        layout_(std::move(layout)) {}

  void prepareSplit(
      std::shared_ptr<common::MetadataFilter> metadataFilter,
      dwio::common::RuntimeStats& runtimeStats,
      const folly::F14FastMap<std::string, std::string>& fileReadOps) override {
    PaimonFileReader::prepareSplit(
        std::move(metadataFilter), runtimeStats, fileReadOps);
    // A missing file that the session ignores has no reader and no rows.
    if (baseReader_ == nullptr) {
      return;
    }
    checkNumRows(*baseReader_, dataFile_);
    // A file that is not skipped returns its missing key columns as nulls,
    // which the merge rejects. A file with no rows has no keys to merge.
    if (!emptySplit() || dataFile_.rowCount == 0) {
      return;
    }
    const auto& fileType = baseReader_->rowType();
    for (column_index_t i = 0; i < layout_->numKeys; ++i) {
      const auto& key = layout_->type->nameOf(i);
      VELOX_USER_CHECK(
          fileType->containsChild(key),
          "Paimon primary-key file must have a non-null {} column: {}",
          key,
          fileSplit_->filePath);
    }
  }

 private:
  // File the reader reads, which the stream of the file also refers to.
  const PaimonDataFile& dataFile_;
  // Layout of the merge columns, whose leading primary keys the file must
  // have.
  const std::shared_ptr<const PaimonMergeLayout> layout_;
};

// Filters of a scan that read only primary keys that are not partition
// columns. Such a filter keeps every row of a key or none, so it is safe below
// the merge, as in Paimon Java when files overlap. A filter on another column
// is not, since dropping the latest row of a key would expose an older one.
struct PrimaryKeyFilters {
  // Filters the reads apply to file statistics, row group or stripe
  // statistics, and rows.
  common::SubfieldFilters subfieldFilters;
  // Conjuncts of the remaining filter that do not convert to
  // 'subfieldFilters', which the reads apply through a MetadataFilter to row
  // group or stripe statistics only. Null if none.
  core::TypedExprPtr metadataFilterExpr;
};

// Adds the names of the input columns 'expr' reads to 'columns'. Lambda
// parameters count as columns, which can only keep a conjunct from the merge
// reads.
void collectInputColumns(
    const core::ITypedExpr& expr,
    folly::F14FastSet<std::string>& columns) {
  if (expr.isFieldAccessKind()) {
    const auto* field = expr.asUnchecked<core::FieldAccessTypedExpr>();
    if (field->isInputColumn()) {
      columns.insert(field->name());
      return;
    }
  }
  if (expr.isLambdaKind()) {
    collectInputColumns(
        *expr.asUnchecked<core::LambdaTypedExpr>()->body(), columns);
  }
  for (const auto& input : expr.inputs()) {
    collectInputColumns(*input, columns);
  }
}

// Returns the filters of 'tableHandle' that read only its primary keys that
// are not partition columns. A conjunct that reads no column, such as
// rand() < 0.1, is left out.
PrimaryKeyFilters extractPrimaryKeyFilters(
    const PaimonTableHandle& tableHandle,
    core::ExpressionEvaluator* evaluator) {
  const auto& keys = tableHandle.nonPartitionPrimaryKeys();
  const auto isKey = [&keys](const std::string& name) {
    return std::find(keys.begin(), keys.end(), name) != keys.end();
  };

  PrimaryKeyFilters keyFilters;
  for (const auto& [subfield, filter] : tableHandle.subfieldFilters()) {
    if (isKey(subfield.baseName())) {
      keyFilters.subfieldFilters.emplace(subfield.clone(), filter);
    }
  }
  if (tableHandle.remainingFilter() == nullptr) {
    return keyFilters;
  }
  std::vector<core::TypedExprPtr> conjuncts;
  expression::utils::flattenInput(
      tableHandle.remainingFilter(), expression::kAnd, conjuncts);
  std::vector<core::TypedExprPtr> keyConjuncts;
  for (const auto& conjunct : conjuncts) {
    folly::F14FastSet<std::string> columns;
    collectInputColumns(*conjunct, columns);
    if (!columns.empty() &&
        std::all_of(columns.begin(), columns.end(), isKey)) {
      keyConjuncts.push_back(conjunct);
    }
  }
  if (keyConjuncts.empty()) {
    return keyFilters;
  }
  const auto keyFilter = keyConjuncts.size() == 1
      ? keyConjuncts.front()
      : std::make_shared<core::CallTypedExpr>(
            BOOLEAN(), std::move(keyConjuncts), expression::kAnd);
  // Every conjunct reads a column, so none sets the sample rate.
  double sampleRate{1.0};
  keyFilters.metadataFilterExpr =
      exec::ExprToSubfieldFilterParser::extractFilters(
          keyFilter, evaluator, keyFilters.subfieldFilters, sampleRate);
  // Drop an expression that no statistics can test, such as id % 2 = 0. It
  // prunes no stripe or row group, yet would make the merge reads treat their
  // files as filtered and read file row numbers for nothing. It applies after
  // the merge with the rest of the remaining filter. Each read builds its own
  // MetadataFilter on its own ScanSpec, so this one only tests the conjuncts.
  if (keyFilters.metadataFilterExpr != nullptr) {
    common::ScanSpec scratchSpec{""};
    const common::MetadataFilter metadataFilter(
        scratchSpec, *keyFilters.metadataFilterExpr, evaluator);
    if (metadataFilter.empty()) {
      keyFilters.metadataFilterExpr = nullptr;
    }
  }
  return keyFilters;
}

// Returns true if the reader of 'format' skips stripes or row groups by a
// MetadataFilter. Nimble readers ignore it.
bool supportsMetadataFilter(dwio::common::FileFormat format) {
  switch (format) {
    case dwio::common::FileFormat::DWRF:
    case dwio::common::FileFormat::ORC:
    case dwio::common::FileFormat::PARQUET:
      return true;
    default:
      return false;
  }
}

// Returns true if the reader of a primary-key file in 'format' returns the file
// row number of each row it returns. For Nimble files, only the selective
// reader does, which 'selectiveNimbleReader' enables.
bool readsFileRowNumbers(
    dwio::common::FileFormat format,
    bool selectiveNimbleReader) {
  switch (format) {
    case dwio::common::FileFormat::DWRF:
    case dwio::common::FileFormat::ORC:
    case dwio::common::FileFormat::PARQUET:
      return true;
    case dwio::common::FileFormat::NIMBLE:
      return selectiveNimbleReader;
    default:
      return false;
  }
}

// Returns true if the merge read of a primary-key file in 'format' applies
// some of 'keyFilters', and so may skip rows. A file whose reader cannot
// return file row numbers is read in full, since the merge selects rows and
// applies deletion vectors by them.
bool appliesKeyFilters(
    const PrimaryKeyFilters& keyFilters,
    dwio::common::FileFormat format,
    bool selectiveNimbleReader) {
  if (!readsFileRowNumbers(format, selectiveNimbleReader)) {
    return false;
  }
  return !keyFilters.subfieldFilters.empty() ||
      (keyFilters.metadataFilterExpr != nullptr &&
       supportsMetadataFilter(format));
}

// Logs the primary-key filters the merge reads of 'numFiles' files apply, and
// how many of the files the filters skip by their statistics. Names the
// filtered columns but not the values the filters compare with.
void logMergeReads(
    const PrimaryKeyFilters& keyFilters,
    PaimonMergeEngine mergeEngine,
    size_t numFiles,
    size_t numSkippedFiles) {
  if (!VLOG_IS_ON(1)) {
    return;
  }
  std::vector<std::string> filteredColumns;
  for (const auto& entry : keyFilters.subfieldFilters) {
    filteredColumns.push_back(entry.first.toString());
  }
  folly::F14FastSet<std::string> metadataFilterColumns;
  if (keyFilters.metadataFilterExpr != nullptr) {
    collectInputColumns(*keyFilters.metadataFilterExpr, metadataFilterColumns);
  }
  VLOG(1) << fmt::format(
      "Paimon {} merge of {} files filters rows by primary keys [{}] and "
      "DWRF, ORC and Parquet strides and row groups by primary keys [{}], "
      "skipping {} files",
      mergeEngine,
      numFiles,
      fmt::join(filteredColumns, ", "),
      fmt::join(metadataFilterColumns, ", "),
      numSkippedFiles);
}

} // namespace

PaimonFileReader::PaimonFileReader(
    const std::shared_ptr<const connector::FileConnectorSplit>& fileSplit,
    const connector::FileTableHandlePtr& tableHandle,
    std::vector<PaimonFieldId> fieldIds,
    const std::unordered_map<std::string, connector::FileColumnHandlePtr>*
        partitionKeys,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<const connector::FileConfig>& fileConfig,
    const RowTypePtr& readerOutputType,
    const std::shared_ptr<io::IoStatistics>& dataIoStats,
    const std::shared_ptr<io::IoStatistics>& metadataIoStats,
    const std::shared_ptr<IoStats>& ioStats,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const std::shared_ptr<common::ScanSpec>& scanSpec)
    : connector::FileSplitReader(
          fileSplit,
          tableHandle,
          partitionKeys,
          connectorQueryCtx,
          fileConfig,
          readerOutputType,
          dataIoStats,
          metadataIoStats,
          ioStats,
          fileHandleFactory,
          executor,
          scanSpec),
      fieldIds_(std::move(fieldIds)) {}

PaimonFileReader::~PaimonFileReader() {
  baseRowReader_.reset();
  clearNullRowFields();
}

void PaimonFileReader::prepareSplit(
    std::shared_ptr<common::MetadataFilter> metadataFilter,
    dwio::common::RuntimeStats& runtimeStats,
    const folly::F14FastMap<std::string, std::string>& fileReadOps) {
  clearNullRowFields();
  createReader(fileReadOps);
  if (emptySplit_) {
    return;
  }
  auto rowType = getAdaptedRowType();
  // Stats tests skip constant columns, so the rows that read as null must be
  // set before them.
  setNullRowFields(
      *scanSpec_,
      *baseReader_->rowType(),
      *tableHandle_->dataColumns(),
      connectorQueryCtx_->memoryPool(),
      nullRowFieldSpecs_);
  scanSpec_->resetCachedValues(false);
  if (checkIfSplitIsEmpty(runtimeStats)) {
    return;
  }
  createRowReader(std::move(metadataFilter), std::move(rowType), std::nullopt);
}

void PaimonFileReader::configureBaseReaderOptions() {
  connector::FileSplitReader::configureBaseReaderOptions();
  setFieldIdOptions(*tableHandle_->dataColumns(), fieldIds_, baseReaderOpts_);
}

void PaimonFileReader::clearNullRowFields() {
  if (nullRowFieldSpecs_.empty()) {
    return;
  }
  for (auto* spec : nullRowFieldSpecs_) {
    spec->setConstantValue(nullptr);
  }
  nullRowFieldSpecs_.clear();
  scanSpec_->resetCachedValues(false);
}

PaimonSplitReader::PaimonSplitReader(
    std::shared_ptr<const PaimonConnectorSplit> paimonSplit,
    const std::shared_ptr<const PaimonTableHandle>& tableHandle,
    const std::unordered_map<std::string, connector::FileColumnHandlePtr>*
        partitionKeys,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<const connector::FileConfig>& fileConfig,
    const RowTypePtr& readerOutputType,
    const std::shared_ptr<io::IoStatistics>& dataIoStats,
    const std::shared_ptr<io::IoStatistics>& metadataIoStats,
    const std::shared_ptr<IoStats>& ioStats,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const std::shared_ptr<common::ScanSpec>& scanSpec)
    : PaimonFileReader(
          /*fileSplit=*/nullptr,
          tableHandle,
          tableHandle->fieldIds(),
          partitionKeys,
          connectorQueryCtx,
          fileConfig,
          readerOutputType,
          dataIoStats,
          metadataIoStats,
          ioStats,
          fileHandleFactory,
          executor,
          scanSpec),
      paimonTableHandle_(tableHandle),
      paimonSplit_(std::move(paimonSplit)) {
  VELOX_CHECK_NOT_NULL(paimonSplit_);

  // Build FileConnectorSplits for all files so we can switch between them
  // during multi-file iteration.
  const auto& dataFiles = paimonSplit_->dataFiles();
  fileSplits_.reserve(dataFiles.size());
  for (const auto& dataFile : dataFiles) {
    fileSplits_.emplace_back(makeFileConnectorSplit(*paimonSplit_, dataFile));
  }
  // The base reader starts with the first file. Its constructor only stores
  // the split, so the split is set here instead.
  fileSplit_ = fileSplits_.front();
}

void PaimonSplitReader::prepareSplit(
    std::shared_ptr<common::MetadataFilter> metadataFilter,
    dwio::common::RuntimeStats& runtimeStats,
    const folly::F14FastMap<std::string, std::string>& /*fileReadOps*/) {
  // Save for re-use when advancing to subsequent files.
  metadataFilter_ = std::move(metadataFilter);
  runtimeStats_ = &runtimeStats;
}

uint64_t PaimonSplitReader::next(uint64_t size, VectorPtr& output) {
  while (ensureFileSplitReader()) {
    // TODO: Decode internal columns and row kinds for primary-key/changelog
    // files.
    const auto rowsToRead = baseRowReader_->nextReadSize(size);
    if (rowsToRead == dwio::common::RowReader::kAtEnd) {
      finishFileSplitReader();
      continue;
    }

    dwio::common::Mutation mutation;
    mutation.randomSkip = baseReaderOpts_.randomSkip().get();
    mutation.deletedRows = deletedRows(rowsToRead);
    const auto rowsRead = baseRowReader_->next(rowsToRead, output, &mutation);
    if (rowsRead > 0) {
      return rowsRead;
    }
    // Current file exhausted, try the next one.
    finishFileSplitReader();
  }
  return 0;
}

const uint64_t* PaimonSplitReader::deletedRows(uint64_t numRows) {
  const auto* selection = rowSelection();
  if (selection == nullptr &&
      (deletionVectorReader_ == nullptr ||
       deletionVectorReader_->noMoreData())) {
    return nullptr;
  }

  // The bitmap is reused across batches and files, so set every word this
  // batch reads.
  const auto numBytes = bits::nwords(numRows) * sizeof(uint64_t);
  dwio::common::ensureCapacity<int8_t>(
      deleteBitmap_, numBytes, connectorQueryCtx_->memoryPool());
  auto* deleted = deleteBitmap_->asMutable<uint64_t>();
  const auto rowNumber = baseRowReader_->nextRowNumber();
  if (selection != nullptr) {
    // The selection covers the whole file and marks the rows to return, while
    // 'deleted' covers the batch and marks the rows to skip. The selection
    // already leaves out the rows the deletion vector deletes, so the file has
    // no deletion vector reader. The merge checked the row count of the file
    // against its metadata when its reader counts rows. Otherwise a file with
    // more rows fails here before the copy reads past the selection.
    VELOX_CHECK_NULL(deletionVectorReader_);
    VELOX_USER_CHECK_LE(
        rowNumber + numRows,
        paimonSplit_->dataFiles()[currentFileIndex_].rowCount,
        "Paimon data file row count must match its metadata: {}",
        fileSplit_->filePath);
    bits::copyBits(selection, rowNumber, deleted, 0, numRows);
    bits::negate(deleted, static_cast<int32_t>(numRows));
    return deleted;
  }
  std::memset(deleted, 0, numBytes);
  deletionVectorReader_->readDeletePositions(rowNumber, numRows, deleteBitmap_);
  return deleted;
}

bool PaimonSplitReader::ensureFileSplitReader() {
  if (baseReader_ != nullptr) {
    VELOX_CHECK_NOT_NULL(baseRowReader_);
    return true;
  }
  VELOX_CHECK_NULL(baseRowReader_);

  while (currentFileIndex_ < fileSplits_.size()) {
    if (skipsCurrentFile()) {
      ++runtimeStats_->skippedSplits;
      runtimeStats_->skippedSplitBytes +=
          paimonSplit_->dataFiles()[currentFileIndex_].size;
      ++currentFileIndex_;
      continue;
    }
    // Point to the current file.
    fileSplit_ = fileSplits_[currentFileIndex_];
    // The data source configured the reader options for the first file, and
    // some of them depend on the file format, which can change between files.
    // The shared configuration takes a new format only when none is set.
    if (fileSplit_->fileFormat != baseReaderOpts_.fileFormat()) {
      baseReaderOpts_.setFileFormat(dwio::common::FileFormat::UNKNOWN);
      configureBaseReaderOptions();
    }

    // A nested null constant from the previous file can hide a type change.
    clearNullRowFields();
    PaimonSchemaEvolution(
        *paimonTableHandle_, paimonSplit_->dataFiles()[currentFileIndex_])
        .checkColumns(*scanSpec_);
    PaimonFileReader::prepareSplit(metadataFilter_, *runtimeStats_);
    if (!emptySplit_) {
      maybeCreateDeletionVectorReader();
      return true;
    }
    // Empty preparation may leave a file reader but no row reader. Reset
    // the per-file state before advancing so the next file is prepared.
    baseReader_.reset();
    emptySplit_ = false;
    ++currentFileIndex_;
  }
  return false; // All files exhausted.
}

void PaimonSplitReader::maybeCreateDeletionVectorReader() {
  // finishFileSplitReader() drops the reader of the previous file.
  VELOX_CHECK_NULL(deletionVectorReader_);
  const auto& deletionFile =
      paimonSplit_->dataFiles()[currentFileIndex_].deletionFile;
  if (!deletionFile.has_value() || rowSelection() != nullptr) {
    return;
  }
  deletionVectorReader_ = std::make_unique<PaimonDeletionVectorReader>(
      *deletionFile,
      connectorQueryCtx_->memoryPool(),
      fileConfig_->config(),
      connectorQueryCtx_->fsTokenProvider());
}

std::vector<std::unique_ptr<PaimonMergeStream>>
PaimonSplitReader::openMergeStreams(
    const PaimonTableHandle& tableHandle,
    const RowTypePtr& valueColumns,
    uint64_t batchSize,
    bool reportRuntimeStats,
    bool selectsRows) {
  VELOX_CHECK_GT(batchSize, 0);
  const auto& dataFiles = paimonSplit_->dataFiles();
  // Field IDs let files of different formats share one merge layout.
  const auto layout = std::make_shared<const PaimonMergeLayout>(
      PaimonMergeLayout::create(tableHandle, valueColumns));
  const auto mergeTableHandle =
      std::make_shared<MergeTableHandle>(tableHandle, layout->type);
  const auto fieldIds = mergeColumnFieldIds(tableHandle, *layout);
  auto* evaluator = connectorQueryCtx_->expressionEvaluator();
  const auto keyFilters = extractPrimaryKeyFilters(tableHandle, evaluator);
  // Collects the stats of the reads when the split does not report them.
  dwio::common::RuntimeStats ignoredRuntimeStats;
  dwio::common::RuntimeStats* runtimeStats{nullptr};
  if (reportRuntimeStats) {
    VELOX_CHECK_NOT_NULL(runtimeStats_);
    runtimeStats = runtimeStats_;
  }
  const common::SubfieldFilters noFilters;

  std::vector<std::unique_ptr<PaimonMergeStream>> streams;
  streams.reserve(dataFiles.size());
  size_t numSkippedFiles{0};
  for (size_t fileIndex = 0; fileIndex < dataFiles.size(); ++fileIndex) {
    const auto& dataFile = dataFiles[fileIndex];
    // A read that applies key filters skips rows. It then also reads the file
    // row number of each row if the merge selects rows or applies a deletion
    // vector by those numbers. A read that skips no row counts them instead.
    const bool maySkipRows = appliesKeyFilters(
        keyFilters,
        dataFile.fileFormat,
        baseReaderOpts_.selectiveNimbleReaderEnabled());
    const bool readsRowNumbers =
        maySkipRows && (selectsRows || dataFile.deletionFile.has_value());
    const auto& readType =
        readsRowNumbers ? layout->typeWithRowNumbers : layout->type;
    connector::SpecialColumnNames specialColumns;
    if (readsRowNumbers) {
      specialColumns.rowIndex = layout->rowNumberColumn;
    }
    // Each reader adapts its ScanSpec to its file, so the files read at once
    // cannot share one. 'outputSubfields' stays empty, since the merge
    // compares whole keys and sequence fields.
    const auto scanSpec = connector::FileDataSource::makeScanSpec(
        readType,
        /*outputSubfields=*/{},
        maySkipRows ? keyFilters.subfieldFilters : noFilters,
        layout->type,
        /*partitionKeys=*/{},
        /*infoColumns=*/{},
        specialColumns,
        fileConfig_->readStatsBasedFilterReorderDisabled(
            connectorQueryCtx_->sessionProperties()),
        pool_);
    PaimonSchemaEvolution(tableHandle, dataFile).checkColumns(*scanSpec);
    // A metadata filter adds its filters to the ScanSpec it is built on, so
    // each read needs its own.
    const auto metadataFilter = maySkipRows &&
            keyFilters.metadataFilterExpr != nullptr &&
            supportsMetadataFilter(dataFile.fileFormat)
        ? std::make_shared<common::MetadataFilter>(
              *scanSpec, *keyFilters.metadataFilterExpr, evaluator)
        : nullptr;
    std::unique_ptr<connector::FileSplitReader> reader =
        std::make_unique<MergeFileSplitReader>(
            dataFile,
            makeFileConnectorSplit(*paimonSplit_, dataFile),
            mergeTableHandle,
            fieldIds,
            partitionKeys_,
            connectorQueryCtx_,
            fileConfig_,
            readType,
            dataIoStats_,
            metadataIoStats_,
            ioStats_,
            fileHandleFactory_,
            ioExecutor_,
            scanSpec,
            layout);
    reader->initialize(
        /*randomSkip=*/nullptr, /*remainingFilterColumns=*/{});
    reader->prepareSplit(
        metadataFilter,
        runtimeStats != nullptr ? *runtimeStats : ignoredRuntimeStats);
    VLOG(2) << fmt::format(
        "Paimon merge read of {} file {}: maySkipRows {}, readsRowNumbers {}, "
        "skipped {}",
        dataFile.fileFormat,
        dataFile.path,
        maySkipRows,
        readsRowNumbers,
        reader->emptySplit());
    if (reader->emptySplit()) {
      ++numSkippedFiles;
    }
    // A skipped file has no rows to delete.
    auto deletionVectorReader =
        dataFile.deletionFile.has_value() && !reader->emptySplit()
        ? std::make_unique<PaimonDeletionVectorReader>(
              *dataFile.deletionFile,
              pool_,
              fileConfig_->config(),
              connectorQueryCtx_->fsTokenProvider())
        : nullptr;
    streams.emplace_back(
        std::make_unique<PaimonMergeStream>(
            fileIndex,
            dataFile,
            std::move(reader),
            maySkipRows,
            readsRowNumbers,
            runtimeStats,
            std::move(deletionVectorReader),
            layout,
            batchSize,
            pool_));
  }
  logMergeReads(
      keyFilters,
      tableHandle.mergeOptions().mergeEngine,
      dataFiles.size(),
      numSkippedFiles);
  return streams;
}

void PaimonSplitReader::finishFileSplitReader() {
  VELOX_CHECK_LT(currentFileIndex_, fileSplits_.size());
  VELOX_CHECK_NOT_NULL(baseReader_);
  VELOX_CHECK_NOT_NULL(baseRowReader_);
  VELOX_CHECK_NOT_NULL(runtimeStats_);
  // The data source collects row reader stats only when the split ends, by
  // which time the reader of every file is gone.
  baseRowReader_->updateRuntimeStats(*runtimeStats_);
  ++currentFileIndex_;
  baseReader_ = nullptr;
  baseRowReader_ = nullptr;
  deletionVectorReader_ = nullptr;
  emptySplit_ = false;
}

// static
std::shared_ptr<connector::FileConnectorSplit>
PaimonSplitReader::makeFileConnectorSplit(
    const PaimonConnectorSplit& paimonSplit,
    const PaimonDataFile& dataFile) {
  // Paimon binds the columns of a data file to the table columns by field ID,
  // so that reads survive renamed, moved and dropped columns. The formats keep
  // the IDs in different places, which the readers read in different modes:
  // Parquet has a field_id in its schema, which only the Parquet reader reads,
  // in kParquetFieldId mode. DWRF, ORC and Nimble have none, so their writers
  // stamp the IDs as paimon.id attributes, which the DWRF and Nimble readers
  // read in kFieldId mode. Both modes take the same field ID tree.
  dwio::common::ColumnMappingMode columnMappingMode;
  switch (dataFile.fileFormat) {
    case dwio::common::FileFormat::PARQUET:
      columnMappingMode = dwio::common::ColumnMappingMode::kParquetFieldId;
      break;
    case dwio::common::FileFormat::DWRF:
    case dwio::common::FileFormat::ORC:
    case dwio::common::FileFormat::NIMBLE:
      columnMappingMode = dwio::common::ColumnMappingMode::kFieldId;
      break;
    default:
      VELOX_USER_FAIL(
          "Paimon reader does not support the data file format: {}, file {}",
          dataFile.fileFormat,
          dataFile.path);
  }
  // The split reads the file to its end, whatever its size in the metadata, so
  // a size below that of the file cannot drop stripes or row groups.
  return std::make_shared<connector::FileConnectorSplit>(
      paimonSplit.connectorId,
      dataFile.path,
      dataFile.fileFormat,
      /*_start=*/0,
      /*_length=*/std::numeric_limits<uint64_t>::max(),
      /*splitWeight=*/0,
      /*cacheable=*/true,
      /*_properties=*/std::nullopt,
      paimonSplit.partitionKeys(),
      columnMappingMode);
}

} // namespace facebook::velox::connector::paimon
