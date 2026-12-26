/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/dwio/nimble/reader/NimbleReaderFactory.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/reader/FeatureSelection.h"
#include "velox/dwio/nimble/reader/FieldIdResolver.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"

namespace facebook::velox::nimble {

namespace {

// Returns the type of struct field 'name' of 'requestedType', or nullptr if
// 'requestedType' is null or has no such struct field.
const RowType* requestedStruct(
    const RowType* requestedType,
    const std::string& name) {
  if (requestedType == nullptr) {
    return nullptr;
  }
  const auto idx = requestedType->getChildIdxIfExists(name);
  if (!idx.has_value() || !requestedType->childAt(*idx)->isRow()) {
    return nullptr;
  }
  return &requestedType->childAt(*idx)->asRow();
}

// Rebuilds a struct vector with the fields of 'requestedType', matched by name.
VectorPtr projectStructToType(
    const VectorPtr& input,
    const RowType& requestedType,
    memory::MemoryPool* pool) {
  const auto loaded = BaseVector::loadedVectorShared(input);
  const auto* inputRow = loaded->as<RowVector>();
  if (inputRow == nullptr) {
    return loaded;
  }
  const auto& inputType = loaded->type()->asRow();
  std::vector<TypePtr> types;
  std::vector<VectorPtr> children;
  types.reserve(requestedType.size());
  children.reserve(requestedType.size());
  for (const auto& name : requestedType.names()) {
    const auto idx = inputType.getChildIdx(name);
    auto child = inputRow->childAt(idx);
    const auto* childType = requestedStruct(&requestedType, name);
    if (child != nullptr && childType != nullptr) {
      child = projectStructToType(child, *childType, pool);
    }
    types.push_back(child != nullptr ? child->type() : inputType.childAt(idx));
    children.push_back(std::move(child));
  }
  return std::make_shared<RowVector>(
      pool,
      ROW(std::vector<std::string>(requestedType.names()), std::move(types)),
      loaded->nulls(),
      loaded->size(),
      std::move(children));
}

// Rebuilds a struct vector to match the field order and selection described by
// 'spec' (its projected children, in channel order, matched by field name).
// Reorders and drops fields relative to the on-disk file struct, fills
// constants for fields the connector marked constant, and recurses into nested
// structs. Needed for field-id and name column mapping, where a struct's fields
// may be reordered or dropped relative to the file; the shared
// RowReader::projectColumns only reshapes top-level columns. A 'spec' without
// children selects all fields, in the order of 'requestedType' if it is set.
VectorPtr projectStructToSpec(
    const VectorPtr& input,
    const common::ScanSpec& spec,
    const RowType* requestedType,
    memory::MemoryPool* pool) {
  if (spec.children().empty()) {
    return requestedType == nullptr
        ? input
        : projectStructToType(input, *requestedType, pool);
  }
  auto loaded = BaseVector::loadedVectorShared(input);
  auto* inputRow = loaded->as<RowVector>();
  if (inputRow == nullptr) {
    return loaded;
  }
  const auto& inputType = loaded->type()->asRow();

  column_index_t numColumns = 0;
  for (const auto& childSpec : spec.children()) {
    if (childSpec->projectOut()) {
      numColumns =
          std::max<column_index_t>(numColumns, childSpec->channel() + 1);
    }
  }

  std::vector<std::string> names(numColumns);
  std::vector<TypePtr> types(numColumns);
  std::vector<VectorPtr> children(numColumns);
  for (const auto& childSpec : spec.children()) {
    if (!childSpec->projectOut()) {
      continue;
    }
    const auto i = childSpec->channel();
    VectorPtr child;
    if (childSpec->isConstant()) {
      child = BaseVector::wrapInConstant(
          loaded->size(), 0, childSpec->constantValue());
      types[i] = child->type();
    } else {
      const auto idx = inputType.getChildIdxIfExists(childSpec->fieldName());
      VELOX_CHECK(
          idx.has_value(),
          "Struct field must be in the file or constant: {}",
          childSpec->fieldName());
      child = inputRow->childAt(*idx);
      if (child != nullptr && !childSpec->isFlatMapAsStruct()) {
        child = projectStructToSpec(
            child,
            *childSpec,
            requestedStruct(requestedType, childSpec->fieldName()),
            pool);
      }
      // A field that the column selector leaves out has no vector.
      types[i] = child != nullptr ? child->type() : inputType.childAt(*idx);
    }
    names[i] = childSpec->fieldName();
    children[i] = std::move(child);
  }
  return std::make_shared<RowVector>(
      pool,
      ROW(std::move(names), std::move(types)),
      loaded->nulls(),
      loaded->size(),
      std::move(children));
}

// Reshapes only the struct-typed top-level columns of 'row' to their requested
// nested shape (see projectStructToSpec), leaving every top-level column in
// place. Top-level reordering/selection is handled afterwards by
// RowReader::projectColumns; this pass exists solely to fix nested struct field
// order/selection under field-id and name column mapping. Returns 'row'
// unchanged when no nested struct needed reshaping.
VectorPtr reshapeNestedStructs(
    const VectorPtr& row,
    const common::ScanSpec& spec,
    const RowType* requestedType,
    memory::MemoryPool* pool) {
  auto* inputRow = row->as<RowVector>();
  if (inputRow == nullptr) {
    return row;
  }
  const auto& rowType = row->type()->asRow();
  auto children = inputRow->children();
  auto types = rowType.children();
  bool changed = false;
  for (const auto& childSpec : spec.children()) {
    if (!childSpec->projectOut() || childSpec->isConstant() ||
        childSpec->isFlatMapAsStruct()) {
      continue;
    }
    const auto idx = rowType.getChildIdxIfExists(childSpec->fieldName());
    if (!idx.has_value() || children[*idx] == nullptr) {
      continue;
    }
    auto loadedChild = BaseVector::loadedVectorShared(children[*idx]);
    if (loadedChild->type()->kind() != TypeKind::ROW) {
      continue;
    }
    auto reshaped = projectStructToSpec(
        loadedChild,
        *childSpec,
        requestedStruct(requestedType, childSpec->fieldName()),
        pool);
    if (reshaped.get() != children[*idx].get()) {
      children[*idx] = std::move(reshaped);
      types[*idx] = children[*idx]->type();
      changed = true;
    }
  }
  if (!changed) {
    return row;
  }
  const auto& nameRefs = rowType.names();
  std::vector<std::string> names(nameRefs.begin(), nameRefs.end());
  return std::make_shared<RowVector>(
      pool,
      ROW(std::move(names), std::move(types)),
      row->nulls(),
      row->size(),
      std::move(children));
}

// Returns true if a struct field below the root has a filter but is not
// projected.
bool hasUnprojectedFieldFilter(const common::ScanSpec& spec, bool isRoot) {
  for (const auto& childSpec : spec.children()) {
    if (childSpec->isConstant()) {
      continue;
    }
    if (childSpec->projectOut()
            ? hasUnprojectedFieldFilter(*childSpec, /*isRoot=*/false)
            : !isRoot && childSpec->hasFilterIgnoringDisabled()) {
      return true;
    }
  }
  return false;
}

// Applies the filters on struct fields that projectStructToSpec() drops from
// 'input', and clears the bits of the rows that fail them in 'passed'. Leaves
// the filters on the columns of the root to RowReader::projectColumns.
void applyUnprojectedFieldFilters(
    const VectorPtr& input,
    const common::ScanSpec& spec,
    bool isRoot,
    uint64_t* passed) {
  const auto loaded = BaseVector::loadedVectorShared(input);
  const auto* inputRow = loaded->as<RowVector>();
  if (inputRow == nullptr) {
    return;
  }
  const auto& inputType = loaded->type()->asRow();
  for (const auto& childSpec : spec.children()) {
    if (childSpec->isConstant()) {
      continue;
    }
    const auto idx = inputType.getChildIdxIfExists(childSpec->fieldName());
    if (!idx.has_value()) {
      // Field ID mapping leaves out fields that the file lacks. They are null.
      if (!isRoot && !childSpec->projectOut() && !childSpec->testNull()) {
        bits::fillBits(passed, 0, loaded->size(), false);
      }
      continue;
    }
    const auto& child = inputRow->childAt(*idx);
    if (child == nullptr) {
      continue;
    }
    if (childSpec->projectOut()) {
      applyUnprojectedFieldFilters(child, *childSpec, /*isRoot=*/false, passed);
    } else if (!isRoot) {
      childSpec->applyFilter(*child, loaded->size(), passed);
    }
  }
}

class NimbleRowReader : public dwio::common::RowReader {
 public:
  NimbleRowReader(
      std::unique_ptr<facebook::nimble::BatchReader> reader,
      const std::shared_ptr<common::ScanSpec>& scanSpec,
      bool projectNestedStructs,
      RowTypePtr requestedType)
      : reader_(std::move(reader)),
        scanSpec_(scanSpec),
        projectNestedStructs_(projectNestedStructs),
        requestedType_(std::move(requestedType)) {
    reader_->loadStripeIfAny();
  }

  int64_t nextRowNumber() override {
    // File-relative row number of the next row to be read, or kAtEnd. The
    // underlying BatchReader reads the whole file (one split per NIMBLE file),
    // so the readable range ends at tabletRowCount(). getRowNumber() returns
    // the end row number once exhausted, so compare against the total.
    const auto current = reader_->getRowNumber();
    if (current >= reader_->tabletReader().tabletRowCount()) {
      return dwio::common::RowReader::kAtEnd;
    }
    return static_cast<int64_t>(current);
  }

  int64_t nextReadSize(uint64_t size) override {
    VELOX_DCHECK_GT(size, 0);
    const auto rowNumber = nextRowNumber();
    if (rowNumber == dwio::common::RowReader::kAtEnd) {
      return dwio::common::RowReader::kAtEnd;
    }
    // BatchReader::next() never crosses a stripe boundary in a single call, so
    // cap the requested size at the rows left in the current stripe to keep the
    // prediction consistent with what next() will actually read.
    const auto& tablet = reader_->tabletReader();
    const auto stripe = tablet.rowToStripe(rowNumber);
    const auto stripeEndRow =
        tablet.stripeStartRow(stripe) + tablet.stripeRowCount(stripe);
    const auto rowsRemainingInStripe =
        static_cast<int64_t>(stripeEndRow) - rowNumber;
    return std::min<int64_t>(size, rowsRemainingInStripe);
  }

  uint64_t next(
      uint64_t size,
      VectorPtr& result,
      const dwio::common::Mutation* mutation) override {
    TypePtr resultType;
    VectorPtr rawResult;
    if (result) {
      resultType = result->type();
      rawResult = std::move(rawVectorForBatchReader(*result));
      result.reset();
    }
    if (!reader_->next(size, rawResult)) {
      if (rawResult) {
        result = BaseVector::create(resultType, 0, &reader_->memoryPool());
        rawVectorForBatchReader(*result) = std::move(rawResult);
      }
      return 0;
    }
    auto scanned = rawResult->size();
    if (projectNestedStructs_) {
      dwio::common::Mutation filteredMutation;
      std::vector<uint64_t> deletedRows;
      if (hasUnprojectedFieldFilter(*scanSpec_, /*isRoot=*/true)) {
        // projectColumns() filters after the reshape, which drops these fields.
        deletedRows.resize(bits::nwords(scanned), ~0ULL);
        applyUnprojectedFieldFilters(
            rawResult, *scanSpec_, /*isRoot=*/true, deletedRows.data());
        bits::negate(deletedRows.data(), scanned);
        if (mutation != nullptr) {
          filteredMutation = *mutation;
          if (mutation->deletedRows != nullptr) {
            bits::orBits(deletedRows.data(), mutation->deletedRows, 0, scanned);
          }
        }
        filteredMutation.deletedRows = deletedRows.data();
        mutation = &filteredMutation;
      }
      result = projectColumns(
          reshapeNestedStructs(
              rawResult,
              *scanSpec_,
              requestedType_.get(),
              &reader_->memoryPool()),
          *scanSpec_,
          mutation);
    } else {
      result = projectColumns(rawResult, *scanSpec_, mutation);
    }
    rawVectorForBatchReader(*result) = std::move(rawResult);
    return scanned;
  }

  void updateRuntimeStats(
      dwio::common::RuntimeStats& /*stats*/) const override {
    // No-op for non-selective reader.
  }

  void resetFilterCaches() override {
    // No-op for non-selective reader.
  }

  std::optional<size_t> estimatedRowSize() const override {
    return std::optional(reader_->estimatedRowSize());
  }

 private:
  std::unique_ptr<facebook::nimble::BatchReader> reader_;
  std::shared_ptr<common::ScanSpec> scanSpec_;
  // When true, reshape nested struct columns to the requested field order /
  // selection (field-id and name column mapping). Off for position column
  // mapping, where the file is read in the requested order.
  bool projectNestedStructs_;
  // The schema the caller requested, in name column mapping mode. Orders the
  // fields of structs that 'scanSpec_' selects as a whole.
  RowTypePtr requestedType_;

  static VectorPtr& rawVectorForBatchReader(BaseVector& vector) {
    auto* rowVector = vector.as<RowVector>();
    VELOX_CHECK_NOT_NULL(rowVector);
    return rowVector->rawVectorForBatchReader();
  }
};

// Checks that the structs in 'requestedType', which is inside an array or map,
// list their fields in file order. NimbleRowReader reorders only structs nested
// in structs. Requested fields past the file's last field read as nulls.
void checkCollectionFieldOrder(
    const Type& requestedType,
    const Type& fileType,
    std::string_view dataFileName) {
  if (requestedType.kind() != fileType.kind()) {
    // The field readers check that the kinds match.
    return;
  }
  const auto numChildren = std::min(requestedType.size(), fileType.size());
  for (size_t i = 0; i < numChildren; ++i) {
    if (requestedType.isRow()) {
      const auto& requestedName = requestedType.asRow().nameOf(i);
      const auto& fileName = fileType.asRow().nameOf(i);
      if (requestedName != fileName) {
        NIMBLE_NOT_IMPLEMENTED(
            "Struct fields inside an array or map must be in file order for "
            "the batch Nimble reader: requested {}, file {} in {}",
            requestedName,
            fileName,
            dataFileName);
      }
    }
    checkCollectionFieldOrder(
        *requestedType.childAt(i), *fileType.childAt(i), dataFileName);
  }
}

// Returns the fields of 'fileRow' in file order, because the field readers bind
// the fields of a ROW to the file by position. Fields that 'scanSpec' reads, or
// all fields if it is null, take the type of the field of the same name in
// 'requestedRow'. Below the root, requested fields that the file lacks follow
// and read as nulls. The caller fills those of the root.
RowTypePtr resolveRowByName(
    const RowType& requestedRow,
    const RowType& fileRow,
    const common::ScanSpec* scanSpec,
    bool isRoot,
    std::string_view dataFileName) {
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  names.reserve(fileRow.size() + requestedRow.size());
  types.reserve(fileRow.size() + requestedRow.size());
  for (size_t i = 0; i < fileRow.size(); ++i) {
    const auto& name = fileRow.nameOf(i);
    const auto& fileType = fileRow.childAt(i);
    names.push_back(name);

    const auto requestedIdx = requestedRow.getChildIdxIfExists(name);
    const auto* childSpec =
        scanSpec == nullptr ? nullptr : scanSpec->childByName(name);
    // A constant in the root may be left over from a file that lacked the
    // column.
    const bool isRead = scanSpec == nullptr ||
        (childSpec != nullptr && (isRoot || !childSpec->isConstant()));
    if (!requestedIdx.has_value() || !isRead) {
      types.push_back(fileType);
      continue;
    }
    const auto& requestedType = requestedRow.childAt(*requestedIdx);
    if (requestedType->isRow() && fileType->isRow()) {
      const bool readsAllFields =
          childSpec == nullptr || childSpec->children().empty();
      types.push_back(resolveRowByName(
          requestedType->asRow(),
          fileType->asRow(),
          readsAllFields ? nullptr : childSpec,
          /*isRoot=*/false,
          dataFileName));
    } else {
      checkCollectionFieldOrder(*requestedType, *fileType, dataFileName);
      types.push_back(requestedType);
    }
  }
  if (!isRoot) {
    for (size_t i = 0; i < requestedRow.size(); ++i) {
      if (!fileRow.containsChild(requestedRow.nameOf(i))) {
        names.push_back(requestedRow.nameOf(i));
        types.push_back(requestedRow.childAt(i));
      }
    }
  }
  return ROW(std::move(names), std::move(types));
}

// Appends to 'targetNodes' the node IDs in 'target' of the nodes in 'source'
// that 'selector' reads, matching struct fields by name.
void mapSelectedNodes(
    const dwio::common::ColumnSelector& selector,
    const dwio::common::TypeWithId& source,
    const dwio::common::TypeWithId& target,
    std::vector<uint64_t>& targetNodes) {
  targetNodes.push_back(target.id());
  if (source.type()->kind() != target.type()->kind()) {
    return;
  }
  for (uint32_t i = 0; i < source.size(); ++i) {
    const auto& sourceChild = *source.childAt(i);
    if (!selector.shouldReadNode(sourceChild.id())) {
      continue;
    }
    std::optional<uint32_t> targetIdx{i};
    if (source.type()->isRow()) {
      targetIdx = target.type()->asRow().getChildIdxIfExists(
          source.type()->asRow().nameOf(i));
    }
    if (targetIdx.has_value()) {
      mapSelectedNodes(
          selector, sourceChild, *target.childAt(*targetIdx), targetNodes);
    }
  }
}

// Returns a selector over 'rowType' that reads the nodes 'selector' reads.
std::shared_ptr<dwio::common::ColumnSelector> rebindSelector(
    const dwio::common::ColumnSelector& selector,
    const RowTypePtr& rowType) {
  std::vector<uint64_t> nodes;
  mapSelectedNodes(
      selector,
      *selector.getSchemaWithId(),
      *dwio::common::TypeWithId::create(rowType),
      nodes);
  return std::make_shared<dwio::common::ColumnSelector>(
      rowType, nodes, /*filterByNodes=*/true);
}

class NimbleReader : public dwio::common::Reader {
 public:
  NimbleReader(
      const dwio::common::ReaderOptions& options,
      const std::shared_ptr<ReadFile>& readFile,
      const FileIoContext& fileIoContext)
      : options_(options), readFile_(readFile), tabletReader_([&]() {
          auto tabletOptions =
              facebook::nimble::TabletReader::configureOptions(options);
          tabletOptions.fileIoContext = fileIoContext;
          return facebook::nimble::TabletReader::create(
              readFile_, &options.memoryPool(), tabletOptions);
        }()) {
    // Field-id column resolution: when the caller requests
    // `kFieldId` mode, walk the file's NIMBLE Type tree in
    // lockstep with the requested file schema + per-column field-id
    // tree, then rewrite `options_.fileSchema()` to use the file's
    // column names at every nested-Row level. The downstream
    // name-based selector path then resolves each requested column to
    // its file column even after column renames at top-level, struct
    // fields, array element fields, and map key/value fields. See
    // `FieldIdResolver.h` for the recursion contract.
    //
    // This walk only fires when the table's per-column field-id tree
    // was set on ReaderOptions and a field-id attribute key is provided;
    // otherwise it is a no-op and the existing position/name-based
    // behavior is preserved. With `requireFieldIds()`, the reader fails
    // instead of falling back.
    if (options_.columnMappingMode() ==
        dwio::common::ColumnMappingMode::kFieldId) {
      facebook::nimble::BatchReader tmpReader(
          tabletReader_, options.memoryPool());
      if (!options_.fileSchema()) {
        options_.setFileSchema(tmpReader.type());
      }
      const auto& nimbleSchemaType = tmpReader.schema();
      const auto& fieldIdAttributeKey = options_.fieldIdAttributeKey();
      const bool requireFieldIds = options_.requireFieldIds();
      if (requireFieldIds) {
        NIMBLE_USER_CHECK(
            !options_.fieldIds().empty(),
            "Field-ID column mapping must have field IDs: {}",
            readFile_->getName());
        NIMBLE_USER_CHECK(
            !fieldIdAttributeKey.empty(),
            "Field-ID column mapping must have a field-ID attribute key: {}",
            readFile_->getName());
      }
      if (nimbleSchemaType != nullptr && !options_.fieldIds().empty() &&
          !fieldIdAttributeKey.empty()) {
        auto resolution = resolveSchema(
            options_.fileSchema(),
            options_.fieldIds(),
            *nimbleSchemaType,
            fieldIdAttributeKey,
            requireFieldIds,
            readFile_->getName());
        if (resolution.has_value()) {
          tableNamedSchema_ = resolution->tableNamedSchema;
          options_.setFileSchema(resolution->fileNamedSchema);
        }
      }
    } else if (
        options_.columnMappingMode() ==
            dwio::common::ColumnMappingMode::kName &&
        options_.fileSchema()) {
      facebook::nimble::BatchReader tmpReader(
          tabletReader_, options.memoryPool());
      requestedSchema_ = options_.fileSchema();
      tableNamedSchema_ = resolveRowByName(
          *requestedSchema_,
          *tmpReader.type(),
          options_.scanSpec().get(),
          /*isRoot=*/true,
          readFile_->getName());
      options_.setFileSchema(tmpReader.type());
    } else if (!options_.fileSchema()) {
      facebook::nimble::BatchReader tmpReader(
          tabletReader_, options.memoryPool());
      options_.setFileSchema(tmpReader.type());
    }
  }

  std::optional<uint64_t> numberOfRows() const override {
    return tabletReader_->tabletRowCount();
  }

  std::unique_ptr<dwio::common::ColumnStatistics> columnStatistics(
      uint32_t /*index*/) const override {
    // TODO: Implement using ReaderBase::fileColumnStatistics(), same as
    // SelectiveNimbleReader::columnStatistics().
    return nullptr;
  }

  const RowTypePtr& rowType() const override {
    // When field-id or name resolution ran, the exposed (table-named) schema
    // carries the requested column names (file columns renamed by matched field
    // id) and types, while options_.fileSchema() holds the on-disk
    // (file-named) schema. The caller does by-name matching / null-fill against
    // rowType(), so it must see the table-named schema.
    return tableNamedSchema_ != nullptr ? tableNamedSchema_
                                        : options_.fileSchema();
  }

  const std::shared_ptr<const dwio::common::TypeWithId>& typeWithId()
      const override {
    if (!typeWithId_) {
      typeWithId_ = dwio::common::TypeWithId::create(rowType());
    }
    return typeWithId_;
  }

  std::unique_ptr<dwio::common::RowReader> createRowReader(
      const dwio::common::RowReaderOptions& options) const override {
    // Only the selective reader honors a split row range. Reading the whole
    // split instead would return the same rows from every split.
    VELOX_USER_CHECK(
        !options.splitRowRange().has_value(),
        "Split row ranges require the selective Nimble reader");
    facebook::nimble::BatchReadParams params;
    params.fileRangeStartOffset = options.offset();
    params.fileRangeEndOffset = options.limit();
    params.decodingExecutor = options.decodingExecutor();
    params.unitLoaderFactory = options.unitLoaderFactory();
    params.stripeCountCallback = options.stripeCountCallback();
    params.encodingFactory =
        [](velox::memory::MemoryPool& pool,
           std::string_view data,
           std::function<void*(uint32_t)> stringBufferFactory)
        -> std::unique_ptr<facebook::nimble::Encoding> {
      const facebook::nimble::EncodingFactory factory;
      return factory.create(pool, data, std::move(stringBufferFactory));
    };

    const auto& scanSpec = options_.scanSpec();
    auto selector = options.selector();
    if (!selector) {
      selector =
          dwio::common::ColumnSelector::fromScanSpec(*scanSpec, rowType());
    }
    NIMBLE_USER_CHECK(
        selector->hasSchema(),
        "Column selector must have a schema: {}",
        readFile_->getName());
    facebook::nimble::populateFeatureSelector(
        *selector, options.mapColumnIdAsStruct(), params);
    auto requestedType = requestedSchema_;
    if (options.selector() != nullptr &&
        options_.columnMappingMode() ==
            dwio::common::ColumnMappingMode::kName) {
      // The schema of the caller's selector may not be in file order. The
      // feature selection above needs the caller's node IDs.
      requestedType = selector->getSchema();
      selector = rebindSelector(
          *selector,
          resolveRowByName(
              *requestedType,
              *options_.fileSchema(),
              scanSpec.get(),
              /*isRoot=*/true,
              readFile_->getName()));
    }
    const bool projectNestedStructs =
        tableNamedSchema_ != nullptr || requestedType != nullptr;
    auto reader = std::make_unique<facebook::nimble::BatchReader>(
        tabletReader_,
        options_.memoryPool(),
        std::move(selector),
        std::move(params));
    return std::make_unique<NimbleRowReader>(
        std::move(reader),
        scanSpec,
        projectNestedStructs,
        std::move(requestedType));
  }

 private:
  dwio::common::ReaderOptions options_;
  std::shared_ptr<ReadFile> readFile_;
  std::shared_ptr<facebook::nimble::TabletReader> tabletReader_;
  mutable std::shared_ptr<const dwio::common::TypeWithId> typeWithId_;
  // Set when field-id or name resolution put the requested (table) schema in
  // file order; gates nested-struct projection in createRowReader().
  RowTypePtr tableNamedSchema_;
  // The file schema the caller set, in name column mapping mode.
  RowTypePtr requestedSchema_;
};

} // namespace

namespace detail {

std::unique_ptr<dwio::common::Reader> createBatchReader(
    const dwio::common::ReaderOptions& options,
    const std::shared_ptr<ReadFile>& readFile,
    const FileIoContext& fileIoContext) {
  return std::make_unique<NimbleReader>(options, readFile, fileIoContext);
}

} // namespace detail

} // namespace facebook::velox::nimble
