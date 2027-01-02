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
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/reader/FeatureSelection.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"

namespace facebook::velox::nimble {

namespace {

// Returns a struct vector with 'children', null in the rows in which 'input'
// is. A null child takes its type from 'types'.
VectorPtr makeStruct(
    const BaseVector& input,
    std::vector<std::string> names,
    std::vector<TypePtr> types,
    std::vector<VectorPtr> children,
    memory::MemoryPool* pool) {
  for (size_t i = 0; i < children.size(); ++i) {
    if (children[i] != nullptr) {
      types[i] = children[i]->type();
    }
  }
  return std::make_shared<RowVector>(
      pool,
      ROW(std::move(names), std::move(types)),
      input.nulls(),
      input.size(),
      std::move(children));
}

// Returns the spec of child 'childIdx' of values of 'type', or nullptr if
// 'spec' is null or does not list it. A spec with isFlatMapAsStruct() lists the
// keys of the map instead of its values, so this returns nullptr for them.
const common::ScanSpec* findChildSpec(
    const common::ScanSpec* spec,
    const Type& type,
    uint32_t childIdx) {
  if (spec == nullptr) {
    return nullptr;
  }
  if (type.isArray()) {
    return spec->childByName(common::ScanSpec::kArrayElementsFieldName);
  }
  if (type.isMap()) {
    return spec->childByName(
        childIdx == 0 ? common::ScanSpec::kMapKeysFieldName
                      : common::ScanSpec::kMapValuesFieldName);
  }
  return spec->childByName(type.asRow().nameOf(childIdx));
}

// Returns whether the scan returns the values that the file has for the column
// or struct field of 'spec'. It does not if 'spec' is null, as for a field that
// the scan does not use, if the scan only filters on the field, or if 'spec'
// sets it to a constant.
bool isProjectedFromFile(const common::ScanSpec* spec) {
  return spec != nullptr && spec->projectOut() && !spec->isConstant();
}

class NimbleRowReader : public dwio::common::RowReader {
 public:
  NimbleRowReader(
      std::unique_ptr<facebook::nimble::BatchReader> reader,
      const std::shared_ptr<common::ScanSpec>& scanSpec,
      dwio::common::ColumnMappingMode columnMappingMode)
      : reader_(std::move(reader)),
        scanSpec_(scanSpec),
        columnMappingMode_(columnMappingMode),
        columnsWithFieldProjection_(findColumnsWithFieldProjection()) {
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
      // The reader of another file may have left a vector with other columns,
      // whose type the batch reader would keep. Reuse that vector only if its
      // type is equal.
      auto& prevRawResult = rawVectorForBatchReader(*result);
      if (prevRawResult != nullptr &&
          (prevRawResult->type() == rawResultType_ ||
           *prevRawResult->type() == *reader_->type())) {
        rawResult = std::move(prevRawResult);
      }
      result.reset();
    }
    if (!reader_->next(size, rawResult)) {
      if (rawResult) {
        result = BaseVector::create(resultType, 0, &reader_->memoryPool());
        rawVectorForBatchReader(*result) = std::move(rawResult);
      }
      return 0;
    }
    rawResultType_ = rawResult->type();
    const auto numScannedRows = rawResult->size();
    result = filterAndProject(rawResult, mutation);
    rawVectorForBatchReader(*result) = std::move(rawResult);
    return numScannedRows;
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
  static VectorPtr& rawVectorForBatchReader(BaseVector& vector) {
    auto* rowVector = vector.as<RowVector>();
    VELOX_CHECK_NOT_NULL(rowVector);
    return rowVector->rawVectorForBatchReader();
  }

  // Returns the indices, in the rows that 'reader_' returns, of the columns
  // that need projectFields(), because the scan returns other fields of their
  // structs than 'reader_' does. For example, 'reader_' returns the column s as
  // ROW<x, y>, and the scan returns it as ROW<x> or ROW<y, x>, or sets s.y to a
  // constant. The structs can be at any depth, also inside arrays and maps.
  std::vector<column_index_t> findColumnsWithFieldProjection() const {
    std::vector<column_index_t> columns;
    const auto& readType = *reader_->type();
    for (column_index_t i = 0; i < readType.size(); ++i) {
      const auto* spec = scanSpec_->childByName(readType.nameOf(i));
      if (isProjectedFromFile(spec) && !readsAsIs(*readType.childAt(i), spec)) {
        columns.push_back(i);
      }
    }
    return columns;
  }

  // Returns whether the scan uses values of 'readType' as they were read:
  // 'spec' projects all fields of each struct in the same order, and sets none
  // of them to a constant.
  bool readsAsIs(const Type& readType, const common::ScanSpec* spec) const {
    if (readType.isMap() && spec != nullptr && spec->isFlatMapAsStruct() &&
        !spec->children().empty()) {
      // 'spec' has a child per key, which describes the value of that key.
      const auto& keySpecs = spec->children();
      return std::all_of(
          keySpecs.begin(), keySpecs.end(), [&](const auto& keySpec) {
            return readsAsIs(*readType.childAt(1), keySpec.get());
          });
    }
    if (readType.isRow()) {
      if (spec == nullptr || spec->children().empty()) {
        // The scan spec lists no fields of this struct, or, inside an array or
        // map, has no node for it. So the scan needs the whole struct as the
        // table has it. By position, 'readType' is the type of the table. By
        // name or field ID, it has the fields in the order of the file, and
        // also those that the table lacks.
        return columnMappingMode_ == dwio::common::ColumnMappingMode::kPosition;
      }
      if (spec->children().size() != readType.size()) {
        return false;
      }
    }
    for (uint32_t i = 0; i < readType.size(); ++i) {
      const auto* childSpec = findChildSpec(spec, readType, i);
      // The channel is the position of the field in the structs that the scan
      // returns, which can have the fields in another order than 'readType'.
      if (readType.isRow() &&
          (!isProjectedFromFile(childSpec) || childSpec->channel() != i)) {
        return false;
      }
      if (!readsAsIs(*readType.childAt(i), childSpec)) {
        return false;
      }
    }
    return true;
  }

  // Returns 'input', which was read with 'readType', with the fields that
  // 'spec' projects in each struct at any depth, in the order of the scan.
  // 'spec' is null if the scan spec has no node for 'input'.
  VectorPtr projectFields(
      const VectorPtr& input,
      const Type& readType,
      const common::ScanSpec* spec) const {
    // 'input' is null if the column selector of the caller leaves out the
    // column or field. readsAsIs() is false for each column in
    // columnsWithFieldProjection_, but true for the fields below it that need
    // no projection, such as a BIGINT. They end the recursion.
    if (input == nullptr || readsAsIs(readType, spec)) {
      return input;
    }
    // The scan specs of connectors list the fields of every struct. Another
    // caller may list none for a struct. By position, readsAsIs() is true for
    // it. By name or field ID, 'input' has the fields in the order of the file,
    // and nothing tells the order that the scan needs.
    const bool namesFields = spec != nullptr && !spec->children().empty();
    NIMBLE_USER_CHECK(
        namesFields,
        "Scan spec must name the fields of a struct: {}",
        readType.toString());
    auto* pool = &reader_->memoryPool();
    if (input->isConstantEncoding()) {
      // The field readers return a constant only if all values are null.
      const auto nullValue = BaseVector::create(input->type(), 1, pool);
      nullValue->setNull(0, true);
      return BaseVector::wrapInConstant(
          input->size(), 0, projectFields(nullValue, readType, spec));
    }
    if (input->encoding() == VectorEncoding::Simple::DICTIONARY) {
      return BaseVector::wrapInDictionary(
          input->nulls(),
          input->wrapInfo(),
          input->size(),
          projectFields(input->valueVector(), readType, spec));
    }
    const auto projectChild = [&](const VectorPtr& child, uint32_t childIdx) {
      return projectFields(
          child,
          *readType.childAt(childIdx),
          findChildSpec(spec, readType, childIdx));
    };
    if (input->type()->isArray()) {
      const auto* array = input->asChecked<ArrayVector>();
      auto elements = projectChild(array->elements(), 0);
      const auto type = ARRAY(elements->type());
      return std::make_shared<ArrayVector>(
          pool,
          type,
          array->nulls(),
          array->size(),
          array->offsets(),
          array->sizes(),
          std::move(elements));
    }
    if (input->type()->isMap()) {
      const auto* map = input->asChecked<MapVector>();
      auto keys = projectChild(map->mapKeys(), 0);
      auto values = projectChild(map->mapValues(), 1);
      const auto type = MAP(keys->type(), values->type());
      return std::make_shared<MapVector>(
          pool,
          type,
          map->nulls(),
          map->size(),
          map->offsets(),
          map->sizes(),
          std::move(keys),
          std::move(values));
    }
    const auto* row = input->asChecked<RowVector>();
    const auto& rowType = input->type()->asRow();
    if (readType.isMap()) {
      // A flat map read as a struct, which has a field per selected key. The
      // scan spec describes the column as a struct, with a spec per key, or as
      // a map, with one spec for all values.
      auto values = row->children();
      for (column_index_t i = 0; i < values.size(); ++i) {
        const auto* valueSpec = spec->isFlatMapAsStruct()
            ? spec->childByName(rowType.nameOf(i))
            : findChildSpec(spec, readType, 1);
        values[i] = projectFields(values[i], *readType.childAt(1), valueSpec);
      }
      return makeStruct(
          *input, rowType.names(), rowType.children(), std::move(values), pool);
    }
    column_index_t numFields{0};
    for (const auto& fieldSpec : spec->children()) {
      if (fieldSpec->projectOut()) {
        numFields = std::max(numFields, fieldSpec->channel() + 1);
      }
    }
    std::vector<std::string> names(numFields);
    std::vector<TypePtr> types(numFields);
    std::vector<VectorPtr> children(numFields);
    for (const auto& fieldSpec : spec->children()) {
      if (!fieldSpec->projectOut()) {
        continue;
      }
      const auto channel = fieldSpec->channel();
      names[channel] = fieldSpec->fieldName();
      if (fieldSpec->isConstant()) {
        children[channel] = BaseVector::wrapInConstant(
            input->size(), 0, fieldSpec->constantValue());
        continue;
      }
      const auto fieldIdx = rowType.getChildIdxIfExists(names[channel]);
      NIMBLE_USER_CHECK(
          fieldIdx.has_value(),
          "Struct field must be in the file or constant: {}",
          names[channel]);
      types[channel] = rowType.childAt(*fieldIdx);
      children[channel] = projectChild(row->childAt(*fieldIdx), *fieldIdx);
    }
    return makeStruct(
        *input, std::move(names), std::move(types), std::move(children), pool);
  }

  // Returns the rows of 'input', which 'reader_' returned, that pass the
  // filters, with the columns and struct fields that the scan projects.
  VectorPtr filterAndProject(
      const VectorPtr& input,
      const dwio::common::Mutation* mutation) const {
    // Finds the rows that pass all filters, also those on nested fields, and
    // projects nothing. Comes before projectFields(), which drops the struct
    // fields that the scan only filters on, such as 's.y' in a scan of 's.x'
    // where 's.y = 1'.
    const auto passed = filterRows(input, *scanSpec_, mutation);
    if (columnsWithFieldProjection_.empty()) {
      return projectRows(input, *scanSpec_, passed).output;
    }
    // projectRows() picks whole columns and rows, and does not look into
    // structs. So projectFields() gives them the fields of the scan first.
    const auto& type = input->type()->asRow();
    auto children = input->asChecked<RowVector>()->children();
    for (const auto i : columnsWithFieldProjection_) {
      children[i] = projectFields(
          children[i],
          *reader_->type()->childAt(i),
          scanSpec_->childByName(type.nameOf(i)));
    }
    return projectRows(
               makeStruct(
                   *input,
                   type.names(),
                   type.children(),
                   std::move(children),
                   &reader_->memoryPool()),
               *scanSpec_,
               passed)
        .output;
  }

  const std::unique_ptr<facebook::nimble::BatchReader> reader_;
  const std::shared_ptr<common::ScanSpec> scanSpec_;
  // How columns and struct fields map to those of the file.
  const dwio::common::ColumnMappingMode columnMappingMode_;
  // Columns that filterAndProject() passes to projectFields() in each batch,
  // from findColumnsWithFieldProjection(). All other columns need no change.
  // Found once, because connectors set the constants and the projection of the
  // scan spec before they create the row reader.
  const std::vector<column_index_t> columnsWithFieldProjection_;
  // The type instance of the last vector that 'reader_' returned. Identifies
  // the vectors of 'reader_' even if their type is not equal to
  // reader_->type(), as for a flat map read as a struct.
  TypePtr rawResultType_;
};

// Returns the type to read a file, or a column or field of it, of 'fileType'
// with, for a scan that requests 'requestedType'. The fields of each struct are
// in file order, because the field readers bind them by position. Fields that
// the file lacks follow, which the field readers return nulls for.
TypePtr makeReadType(const TypePtr& fileType, const TypePtr& requestedType) {
  if (fileType->kind() != requestedType->kind()) {
    // The field readers widen the values or fail.
    return requestedType;
  }
  const auto makeChildType = [&](uint32_t childIdx) {
    return makeReadType(
        fileType->childAt(childIdx), requestedType->childAt(childIdx));
  };
  if (fileType->isArray()) {
    return ARRAY(makeChildType(0));
  }
  if (fileType->isMap()) {
    return MAP(makeChildType(0), makeChildType(1));
  }
  if (!fileType->isRow()) {
    return requestedType;
  }
  const auto& fileRow = fileType->asRow();
  const auto& requestedRow = requestedType->asRow();
  auto names = fileRow.names();
  auto types = fileRow.children();
  for (column_index_t i = 0; i < requestedRow.size(); ++i) {
    const auto& name = requestedRow.nameOf(i);
    const auto& type = requestedRow.childAt(i);
    if (const auto fileIdx = fileRow.getChildIdxIfExists(name)) {
      types[*fileIdx] = makeReadType(types[*fileIdx], type);
    } else {
      names.push_back(name);
      types.push_back(type);
    }
  }
  return ROW(std::move(names), std::move(types));
}

// Appends to 'readNodes' the node IDs in 'readType' of the columns and fields
// that both 'selector', which has the schema 'selectorType', and 'spec' read.
// Matches struct fields by name. 'spec' reads all fields of a struct if it is
// null or lists none, else those that it lists and does not set to a constant.
void collectReadNodes(
    const dwio::common::ColumnSelector& selector,
    const dwio::common::TypeWithId& selectorType,
    const dwio::common::TypeWithId& readType,
    const common::ScanSpec* spec,
    std::vector<uint64_t>& readNodes) {
  readNodes.push_back(readType.id());
  const auto& type = *readType.type();
  const bool listsFields =
      type.isRow() && spec != nullptr && !spec->children().empty();
  for (uint32_t i = 0; i < readType.size(); ++i) {
    const auto* childSpec = findChildSpec(spec, type, i);
    if (listsFields && (childSpec == nullptr || childSpec->isConstant())) {
      continue;
    }
    const auto selectorIdx = type.isRow()
        ? selectorType.type()->asRow().getChildIdxIfExists(
              type.asRow().nameOf(i))
        : std::optional<uint32_t>(i);
    if (!selectorIdx.has_value()) {
      continue;
    }
    const auto& selectorChild = *selectorType.childAt(*selectorIdx);
    if (selector.shouldReadNode(selectorChild.id())) {
      collectReadNodes(
          selector, selectorChild, *readType.childAt(i), childSpec, readNodes);
    }
  }
}

class NimbleReader : public dwio::common::Reader {
 public:
  NimbleReader(
      const dwio::common::ReaderOptions& options,
      const std::shared_ptr<ReadFile>& readFile,
      const FileIoContext& fileIoContext)
      : options_(options),
        readFile_(readFile),
        tabletReader_([&]() {
          auto tabletOptions =
              facebook::nimble::TabletReader::configureOptions(options);
          tabletOptions.fileIoContext = fileIoContext;
          return facebook::nimble::TabletReader::create(
              readFile_, &options.memoryPool(), tabletOptions);
        }()),
        rowType_(
            isPositionMapping() && options_.tableSchema() != nullptr
                ? options_.tableSchema()
                : loadFileSchema()) {}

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
    return rowType_;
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
    const auto readSchema = makeReadSchema(options);
    const auto& flatMapsAsStruct = options.mapColumnIdAsStruct();
    auto selector = options.selector();
    if (selector != nullptr) {
      facebook::nimble::populateFeatureSelector(
          *selector, flatMapsAsStruct, params);
    } else {
      if (!flatMapsAsStruct.empty()) {
        // These are node IDs of rowType(), which has no fields that the file
        // lacks.
        facebook::nimble::populateFeatureSelector(
            dwio::common::ColumnSelector(rowType_), flatMapsAsStruct, params);
      }
      selector =
          dwio::common::ColumnSelector::fromScanSpec(*scanSpec, readSchema);
      facebook::nimble::populateFeatureSelector(
          *selector, /*asStructMap=*/{}, params);
    }
    std::vector<uint64_t> readNodes;
    collectReadNodes(
        *selector,
        *selector->getSchemaWithId(),
        *dwio::common::TypeWithId::create(readSchema),
        scanSpec.get(),
        readNodes);
    auto reader = std::make_unique<facebook::nimble::BatchReader>(
        tabletReader_,
        options_.memoryPool(),
        std::make_shared<dwio::common::ColumnSelector>(
            readSchema, readNodes, /*filterByNodes=*/true),
        std::move(params));
    return std::make_unique<NimbleRowReader>(
        std::move(reader), scanSpec, options_.columnMappingMode());
  }

 private:
  bool isPositionMapping() const {
    return options_.columnMappingMode() ==
        dwio::common::ColumnMappingMode::kPosition;
  }

  // Returns the schema of the file with the names of options_.tableSchema().
  RowTypePtr loadFileSchema() const {
    // Keeps the preloaded schema for the row reader, which loads it again.
    const auto nimbleSchema =
        tabletReader_->loadSchema(&options_.memoryPool(), /*keepCache=*/true);
    return facebook::nimble::renameColumns(
        *nimbleSchema,
        asRowType(facebook::nimble::convertToVeloxType(*nimbleSchema)),
        options_);
  }

  // Returns the names and types of the columns and struct fields that a scan
  // with 'options' requests. Takes them from the first of these that the caller
  // set, or returns nullptr if none is, which reads the file as it is:
  // - The schema of the column selector in 'options'.
  // - The schema of the table in options_.tableSchema().
  // - options.requestedType(), the columns to read and the types to read them
  //   as. A caller without a table schema may list only the columns of the
  //   scan, in the order of the scan. That does not tell which columns to read
  //   by position, so mapping by position does not use it.
  RowTypePtr getRequestedType(
      const dwio::common::RowReaderOptions& options) const {
    if (options.selector() != nullptr) {
      return options.selector()->getSchema();
    }
    if (options_.tableSchema() != nullptr) {
      return options_.tableSchema();
    }
    return isPositionMapping() ? nullptr : options.requestedType();
  }

  // Returns the type to read the columns of the file with for a scan with
  // 'options'.
  RowTypePtr makeReadSchema(
      const dwio::common::RowReaderOptions& options) const {
    const auto requestedType = getRequestedType(options);
    if (requestedType == nullptr) {
      return rowType_;
    }
    // By position, the requested columns and fields are in file order.
    return isPositionMapping()
        ? requestedType
        : asRowType(makeReadType(rowType_, requestedType));
  }

  const dwio::common::ReaderOptions options_;
  const std::shared_ptr<ReadFile> readFile_;
  const std::shared_ptr<facebook::nimble::TabletReader> tabletReader_;
  // The type of the file, with the names that its columns have in
  // options_.tableSchema(). If the columns map by position, the latter itself.
  const RowTypePtr rowType_;
  mutable std::shared_ptr<const dwio::common::TypeWithId> typeWithId_;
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
