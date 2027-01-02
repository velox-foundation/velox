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

#include <optional>

#include "velox/common/process/TraceContext.h"
#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/StructColumnReader.h"

DEFINE_int32(
    wave_reader_rows_per_tb,
    1024,
    "Number of items per thread block in Wave reader");

DECLARE_int32(wave_max_reader_batch_rows);

DEFINE_int32(
    wave_max_nested_elements,
    64 << 20,
    "Maximum number of elements of the arrays and maps of one level of nesting "
    "in a batch of a Wave reader");

DEFINE_int32(
    wave_result_nulls_fill,
    -1,
    "Byte the reader fills the nulls of nullable results with before "
    "decoding, or -1 for no fill. The decode writes the null flag of every "
    "result row. Testing with 0 (null) finds decode paths that do not");

DEFINE_int32(
    wave_max_nesting_depth,
    64,
    "Maximum depth of arrays and maps in the Wave reader");

namespace facebook::velox::wave {

namespace {

constexpr int32_t kAuxAlignment = 16;

// Returns the index of the delayed load that reads 'id', kNoLoad if the scan
// reads it.
int32_t loadOfOperand(const DelayedLoads* loads, OperandId id) {
  if (loads != nullptr) {
    for (auto i = 0; i < loads->columns.size(); ++i) {
      if (loads->columns[i].contains(id)) {
        return i;
      }
    }
  }
  return Executable::kNoLoad;
}

// True if load 'loadIdx' reads a field of the map read as a struct 'map'. The
// scan reads a map without a requested field.
bool readsMapStruct(
    const ColumnReader& map,
    const DelayedLoads* loads,
    int32_t loadIdx) {
  bool hasField = false;
  for (const auto& field : *map.mapStructFields()) {
    if (field.reader->hasOperand()) {
      hasField = true;
      if (loadOfOperand(loads, field.reader->operandId()) == loadIdx) {
        return true;
      }
    }
  }
  return !hasField && loadIdx == Executable::kNoLoad;
}

// Adds the readers below 'reader' that load 'loadIdx' reads to 'selected' and
// their operands to 'operands'. The readers below one with an operand are in
// its load. The structs and maps above the columns have no operand. The first
// read of the stripe prepares their nulls for all loads. A map read as a struct
// is read by each load that has some of its fields. 'parentLoad' is the load of
// an enclosing reader with an operand.
void selectReaders(
    const ColumnReader& reader,
    const DelayedLoads* loads,
    int32_t loadIdx,
    std::optional<int32_t> parentLoad,
    folly::F14FastSet<const ColumnReader*>& selected,
    OperandSet& operands) {
  for (const auto* child : reader.children()) {
    auto load = parentLoad;
    if (child->hasOperand()) {
      if (!load.has_value()) {
        load = loadOfOperand(loads, child->operandId());
      }
      if (*load == loadIdx) {
        operands.add(child->operandId());
      }
    } else if (
        child->mapStructFields() != nullptr &&
        readsMapStruct(*child, loads, loadIdx)) {
      load = loadIdx;
    } else if (child->mapStructFields() != nullptr) {
      continue;
    }
    if (load.value_or(Executable::kNoLoad) == loadIdx) {
      selected.insert(child);
    }
    selectReaders(*child, loads, loadIdx, load, selected, operands);
  }
}

// True if 'reader' reads a whole struct column into a ROW vector of its
// operand, whose field vectors the readers below it fill.
bool isWholeStruct(const ColumnReader& reader) {
  return reader.hasOperand() && !reader.isRepeated() &&
      !reader.children().empty() && reader.requestedType()->isRow();
}

// Appends the readers below 'reader' to 'all' and the ones that read top
// level rows to 'leaves', in depth first order. These are the readers without
// children and the arrays and maps that are not below an array or map. The
// leaves that fill a field of a whole struct column are added to
// 'structFields'. 'field' is the field of a whole struct that 'reader' is in.
void collectReaders(
    const ColumnReader* reader,
    std::vector<ColumnReader*>& all,
    std::vector<ColumnReader*>& leaves,
    folly::F14FastMap<const ColumnReader*, StructField>& structFields,
    bool isNested = false,
    const StructField* field = nullptr) {
  for (auto* child : reader->children()) {
    all.push_back(child);
    // The field of a whole struct that 'child' is in. A struct reader that is
    // not of a ROW type, e.g. a key of a flat map, adds no level of fields.
    std::optional<StructField> childField;
    if (!isNested && (field != nullptr || isWholeStruct(*reader))) {
      if (field != nullptr) {
        childField = *field;
      } else {
        childField = StructField{.structReader = reader};
      }
      if (reader->requestedType()->isRow()) {
        childField->fieldPath.push_back(
            static_cast<int32_t>(reader->requestedType()->asRow().getChildIdx(
                child->scanSpec().fieldName())));
      }
      if (child->hasOperand()) {
        VELOX_NYI(
            "Reading a whole struct column and its fields is not supported in the Wave reader: {}",
            child->scanSpec().fieldName());
      }
    }
    auto addLeaf = [&]() {
      leaves.push_back(child);
      if (childField.has_value()) {
        structFields[child] = *childField;
      }
    };
    if (child->isRepeated()) {
      if (child->scanSpec().filter()) {
        VELOX_NYI(
            "Filters on arrays and maps are not supported in the Wave reader: {}",
            child->scanSpec().fieldName());
      }
      // A map that is read as a struct has no operand. Its vector is the
      // source of the fields.
      if (!isNested &&
          (child->hasOperand() || childField.has_value() ||
           child->mapStructFields() != nullptr)) {
        addLeaf();
      }
      collectReaders(child, all, leaves, structFields, true);
    } else if (child->children().empty()) {
      // A reader without a result or filter, e.g. a map without requested
      // keys, has nothing to read.
      if (!isNested &&
          (child->hasOperand() || child->scanSpec().filter() ||
           childField.has_value())) {
        addLeaf();
      }
    } else {
      // A struct with a filter is a leaf that tests the nulls of the struct.
      // A whole struct column and the structs in it are leaves that write
      // their nulls. The struct reader of a flat map key is not: its nulls,
      // whether the key is in the row, are a level of the value below it.
      if (child->scanSpec().filter()) {
        if (isNested) {
          VELOX_NYI(
              "Filters below arrays and maps are not supported in the Wave reader: {}",
              child->scanSpec().fieldName());
        }
        if (isWholeStruct(*child)) {
          VELOX_NYI(
              "Filters on whole struct columns are not supported in the Wave reader: {}",
              child->scanSpec().fieldName());
        }
        if (childField.has_value()) {
          VELOX_NYI(
              "Filters on fields of whole struct columns are not supported in the Wave reader: {}",
              child->scanSpec().fieldName());
        }
        leaves.push_back(child);
      } else if (
          !isNested &&
          (isWholeStruct(*child) ||
           (childField.has_value() && child->requestedType()->isRow()))) {
        addLeaf();
      }
      collectReaders(
          child,
          all,
          leaves,
          structFields,
          isNested,
          childField.has_value() ? &*childField : nullptr);
    }
  }
}
} // namespace

ReadStream::ReadStream(
    std::shared_ptr<StripeBinding> binding,
    WaveStream& _waveStream,
    io::IoStatistics* ioStatistics,
    FileInfo& fileInfo,
    std::shared_ptr<const DelayedLoads> loads)
    : Executable(),
      ioStats_(ioStatistics),
      reader_(binding->root()),
      binding_(std::move(binding)),
      loads_(std::move(loads)),
      fileInfo_(fileInfo) {
  VELOX_CHECK_EQ(
      0,
      FLAGS_wave_reader_rows_per_tb & 1023,
      "wave_reader_rows_per_tb must be a multiple of 1K");
  waveStream = &_waveStream;
  initReaders();
  newStaging();
}

ReadStream::ReadStream(const ReadStream& scan, int32_t loadIdx)
    : Executable(),
      ioStats_(scan.ioStats_),
      reader_(scan.reader_),
      binding_(scan.binding_),
      loads_(scan.loads_),
      fileInfo_(scan.fileInfo_) {
  this->loadIdx = loadIdx;
  waveStream = scan.waveStream;
  initReaders();
  newStaging();
}

void ReadStream::initReaders() {
  collectReaders(reader_, allReaders_, leaves_, structFields_);
  folly::F14FastSet<const ColumnReader*> selected;
  selectReaders(
      *reader_, loads_.get(), loadIdx, std::nullopt, selected, outputOperands);
  auto isOther = [&](const ColumnReader* reader) {
    return !selected.contains(reader);
  };
  std::erase_if(allReaders_, isOther);
  std::erase_if(leaves_, isOther);
  if (loads_ != nullptr && !isLoad()) {
    outputOperands.add(loads_->rowNumbers);
  }
  output.resize(outputOperands.size());
}

void ReadStream::scheduleLoad(int32_t loadIdx, OperandId indices) {
  VELOX_CHECK_NOT_NULL(loads_);
  VELOX_CHECK(!isLoad());
  std::unique_ptr<ReadStream> load(
      reinterpret_cast<ReadStream*>(
          waveStream->recycleExecutable(nullptr, 0, loadIdx).release()));
  if (load != nullptr && load->reader_ != reader_) {
    // The previous load on the WaveStream is for another tree.
    load.reset();
  }
  if (load == nullptr) {
    load = makeLoad(loadIdx);
  } else if (load->binding_ != binding_) {
    load->attachBinding(binding_, ioStats_, fileInfo_);
  }
  const auto rowNumbers = loads_->rowNumbers;
  load->inputOperands = OperandSet();
  load->inputOperands.add(rowNumbers);
  load->inputOperands.add(indices);
  load->scanRows_ = operandVector(rowNumbers)->values<int32_t>();
  load->scanRowIndices_ =
      operands[firstOutputOperandIdx + outputOperands.ordinal(rowNumbers)]
          .indices;
  const auto numRows = static_cast<int32_t>(rows_.size());
  const RowSet rows(iota(numRows, load->batchRows_), numRows);
  launch(std::move(load), row_, rows);
}

void ReadStream::attachBinding(
    std::shared_ptr<StripeBinding> binding,
    io::IoStatistics* ioStatistics,
    FileInfo& fileInfo) {
  VELOX_CHECK(binding->root() == reader_);
  binding_ = std::move(binding);
  ioStats_ = ioStatistics;
  fileInfo_ = fileInfo;
  commands_.clear();
  nestedBuffers_.clear();
  filteredKeys_.clear();
  gridStatus_ = nullptr;
  stripeInited_ = false;
  newStaging();
}

void ReadStream::releaseInputs() {
  if (!isLoad() && binding_.use_count() > 1) {
    return;
  }
  commands_.clear();
  nestedBuffers_.clear();
  filteredKeys_.clear();
  gridStatus_ = nullptr;
  currentStaging_ = nullptr;
  if (isLoad()) {
    // The scan keeps the binding and gives it to the next load.
    binding_ = nullptr;
    return;
  }
  // Keeps the binding: it owns the reader tree.
  binding_->clear();
}

namespace {
// Returns the filter on the keys of 'reader' if it reads a map and the
// filter removes entries, else nullptr.
const common::Filter* FOLLY_NULLABLE mapKeyFilter(const ColumnReader& reader) {
  if (reader.requestedType()->kind() != TypeKind::MAP ||
      reader.children().size() != 2) {
    return nullptr;
  }
  const auto* filter = reader.children()[0]->scanSpec().filter();
  if (filter == nullptr || filter->kind() == common::FilterKind::kIsNotNull) {
    return nullptr;
  }
  return filter;
}
} // namespace

char* ReadStream::allocateAux(int32_t bytes) {
  auto* result = auxFill_;
  auxFill_ += bits::roundUp(bytes, kAuxAlignment);
  VELOX_CHECK_LE(auxFill_, auxEnd_, "auxBytes() is less than allocateAux()");
  return result;
}

int32_t* ReadStream::allocateTotals(int32_t count) {
  // Rounds to 16 bytes.
  count = bits::roundUp(std::max<int32_t>(count, 1), 4);
  if (totalsBuffers_.empty() ||
      totalsFill_ + count >
          totalsBuffers_.back()->capacity() / sizeof(int32_t)) {
    totalsBuffers_.push_back(
        getSmallTransferArena().allocate<int32_t>(
            std::max<int32_t>(4096, 2 * count)));
    totalsFill_ = 0;
  }
  auto* result = totalsBuffers_.back()->as<int32_t>() + totalsFill_;
  totalsFill_ += count;
  return result;
}

void ReadStream::resetTotals() {
  if (totalsBuffers_.size() > 1) {
    size_t capacity = 0;
    for (auto& buffer : totalsBuffers_) {
      capacity += buffer->capacity();
    }
    totalsBuffers_.clear();
    totalsBuffers_.push_back(
        getSmallTransferArena().allocate<int32_t>(capacity / sizeof(int32_t)));
  }
  totalsFill_ = 0;
  for (auto& op : ops_) {
    op.totals = nullptr;
  }
}

void ReadStream::newStaging() {
  // The id is the index in splitStaging(), which the ReadStreams of all
  // batches of the stripe share.
  auto& staging = binding_->splitStaging();
  const auto id = static_cast<int32_t>(staging.size());
  staging.push_back(std::make_unique<SplitStaging>(fileInfo_, id));
  currentStaging_ = staging.back().get();
}

void ReadStream::setBlockStatusAndTemp(DecodePrograms& programs) {
  if (programs.programs.empty()) {
    return;
  }
  auto maxRowsPerThread = FLAGS_wave_reader_rows_per_tb / kBlockSize;
  auto tempSize = programs.programs[0][0]->tempSize();
  auto size = programs.programs.size() * tempSize;
  auto id = deviceStaging_.reserve(size);
  for (auto blockIdx = 0; blockIdx < programs.programs.size(); ++blockIdx) {
    auto& program = programs.programs[blockIdx];
    for (auto& op : program) {
      op->temp = reinterpret_cast<int32_t*>(blockIdx * tempSize);
      deviceStaging_.registerPointer(id, &op->temp, false);
      op->blockStatus = status_ + maxRowsPerThread * op->nthBlock;
    }
  }
}

void ReadStream::setGridStatus(DecodePrograms& programs, Stream& stream) {
  const auto maxRowsPerThread = FLAGS_wave_reader_rows_per_tb / kBlockSize;
  int32_t numStatuses = 0;
  for (auto& program : programs.programs) {
    for (auto& op : program) {
      numStatuses =
          std::max<int32_t>(numStatuses, (op->nthBlock + 1) * maxRowsPerThread);
    }
  }
  gridStatus_ = waveStream->deviceArena().allocate<BlockStatus>(numStatuses);
  stream.memset(gridStatus_->as<char>(), 0, numStatuses * sizeof(BlockStatus));
  auto* status = gridStatus_->as<BlockStatus>();
  for (auto& program : programs.programs) {
    for (auto& op : program) {
      op->blockStatus = status + maxRowsPerThread * op->nthBlock;
    }
  }
  binding_->keepGriddizeBuffers({gridStatus_});
}

namespace {
void maybeRecordTransferTime(Stream& stream, WaveStream& waveStream) {
  if (stream.getAndClearIsTransfer() && FLAGS_wave_transfer_timing) {
    WaveTimer t(waveStream.mutableStats().transferWaitTime);
    stream.wait();
  }
}

void recordDecodeLaunch(WaveStream& waveStream, const DecodeLaunchInfo& info) {
  WaveStats& stats = waveStream.stats();
  stats.numThreadBlocks += info.numBlocks;
  stats.numReaderKernels += info.numBlocks > 0;
  stats.numNewReaderKernels += info.isNewKernel;
  stats.readerLaunchMicros += info.launchMicros;
}
} // namespace

DecodePrograms& ReadStream::prepareStage(int32_t stage) {
  VELOX_CHECK_GE(stage, 1);
  if (laterStages_.size() < stage) {
    laterStages_.resize(stage);
  }
  return laterStages_[stage - 1];
}

void ReadStream::launchPrepareStages(Stream& stream) {
  std::vector<DecodePrograms*> stages;
  if (!programs_.programs.empty()) {
    stages.push_back(&programs_);
  }
  for (auto& stage : laterStages_) {
    if (!stage.programs.empty()) {
      stages.push_back(&stage);
    }
  }
  WaveStats& stats = waveStream->stats();
  recordBytesToDevice();
  for (auto* stage : stages) {
    ++stats.numKernels;
    const auto numPrograms = static_cast<int64_t>(stage->programs.size());
    stats.numPrograms += numPrograms;
    stats.numThreads += numPrograms *
        std::min<int64_t>(static_cast<int64_t>(rows_.size()), kBlockSize);
    setBlockStatusAndTemp(*stage);
    setGridStatus(*stage, stream);
  }
  deviceStaging_.makeDeviceBuffer(waveStream->deviceArena());
  binding_->keepGriddizeBuffers(deviceStaging_.releaseBuffers());
  currentStaging_->transfer(*waveStream, stream, true);
  maybeRecordTransferTime(stream, *waveStream);
  for (auto* stage : stages) {
    LaunchParams params(waveStream->deviceArena());
    {
      PrintTime l("grid");
      recordDecodeLaunch(*waveStream, launchDecode(*stage, params, &stream));
    }
    if (params.device) {
      commands_.push_back(std::move(params));
    }
  }
  binding_->recordGriddize(stream);
}

void ReadStream::recordBytesToDevice() {
  const auto bytes = currentStaging_->bytesToDevice();
  if (countBytesToDevice()) {
    ioStats_->incRawBytesRead(bytes);
  }
  waveStream->stats().bytesToDevice += bytes;
}

bool ReadStream::makeGrid(Stream* stream) {
  programs_.clear();
  laterStages_.clear();
  auto total = formatData(*reader_)->totalRows();
  auto blockSize = FLAGS_wave_reader_rows_per_tb;
  auto numBlocks = bits::roundUp(total, blockSize) / blockSize;
  int32_t nthFilter = 0;
  int32_t nthNonFilter = 0;
  int32_t nthLeaf = 0;
  int64_t auxBytes = 0;
  for (auto* child : allReaders_) {
    auxBytes += bits::roundUp(formatData(*child)->auxBytes(), kAuxAlignment);
  }
  auxFill_ = nullptr;
  auxEnd_ = nullptr;
  if (auxBytes > 0) {
    auto buffer = waveStream->deviceArena().allocate<char>(auxBytes);
    auxFill_ = buffer->as<char>();
    auxEnd_ = auxFill_ + auxBytes;
    binding_->keepGriddizeBuffers({std::move(buffer)});
  }
  for (auto* child : allReaders_) {
    // A struct or a column below an array has no op. Its griddize prepares
    // the data that does not depend on the rows that are read.
    ColumnOp localOp;
    localOp.reader = child;
    auto* op = &localOp;
    if (nthLeaf < leaves_.size() && leaves_[nthLeaf] == child) {
      ++nthLeaf;
      op = child->scanSpec().filter() ? &filters_[nthFilter++]
                                      : &ops_[nthNonFilter++];
    }
    formatData(*child)->griddize(
        *op,
        blockSize,
        numBlocks,
        deviceStaging_,
        resultStaging_,
        *currentStaging_,
        programs_,
        *this);
  }
  const bool anyStage = !programs_.programs.empty() ||
      std::any_of(
          laterStages_.begin(), laterStages_.end(), [](const auto& stage) {
            return !stage.programs.empty();
          });
  if (anyStage) {
    // The ops of a delayed load read what the first read of the stripe
    // prepared for the structs above the columns, maybe on another stream.
    binding_->waitGriddize(*stream);
    launchPrepareStages(*stream);
    newStaging();
    return true;
  }
  return false;
}

void ReadStream::makeCompact(bool isSerial) {
  auto rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  auto maxRowsPerThread = FLAGS_wave_reader_rows_per_tb / kBlockSize;
  for (int32_t i = 0; i < static_cast<int32_t>(filters_.size()) - 1; ++i) {
    if (filters_[i].waveVector) {
      int32_t numTBs =
          bits::roundUp(numBlocks_, maxRowsPerThread) / maxRowsPerThread;
      for (auto blockIdx = 0; blockIdx < numTBs; ++blockIdx) {
        auto step = std::make_unique<GpuDecode>();
        step->step = DecodeStep::kCompact64;
        step->nthBlock = blockIdx;
        step->numRowsPerThread = blockIdx == numTBs - 1
            ? numBlocks_ - (numTBs - 1) * maxRowsPerThread
            : maxRowsPerThread;
        step->gridNumRowsPerThread = maxRowsPerThread;
        if (filters_.back().deviceResult) {
          step->data.compact.finalRows =
              filters_.back().deviceResult + blockIdx * rowsPerBlock;
          step->data.compact.sourceNumRows =
              filters_[i].extraRowCount + blockIdx * maxRowsPerThread;
        } else {
          step->data.compact.finalRows = reinterpret_cast<int32_t*>(
              blockIdx * rowsPerBlock * sizeof(int32_t));
          deviceStaging_.registerPointer(
              filters_.back().deviceResultId,
              &step->data.compact.finalRows,
              false);
          step->data.compact.sourceNumRows = reinterpret_cast<int32_t*>(
              blockIdx * maxRowsPerThread * sizeof(int32_t));
          deviceStaging_.registerPointer(
              filters_[i].extraRowCountId,
              &step->data.compact.sourceNumRows,
              false);
        }
        if (filters_[i].deviceResult) {
          step->data.compact.sourceRows =
              filters_[i].deviceResult + blockIdx * rowsPerBlock;
        } else {
          step->data.compact.sourceRows = reinterpret_cast<int32_t*>(
              blockIdx * rowsPerBlock * sizeof(int32_t));
          deviceStaging_.registerPointer(
              filters_[i].deviceResultId,
              &step->data.compact.sourceRows,
              false);
        }
        auto& vector = filters_[i].waveVector;
        step->dataType = static_cast<WaveTypeKind>(vector->type()->kind());
        step->data.compact.source = vector->values<char>() +
            waveTypeKindSize(step->dataType) * blockIdx * rowsPerBlock;
        if (vector->nulls()) {
          step->data.compact.sourceNull =
              vector->nulls() + blockIdx * rowsPerBlock;
        }
        if (isSerial) {
          programs_.programs[blockIdx].push_back(std::move(step));
        } else {
          programs_.programs.emplace_back();
          programs_.programs.back().push_back(std::move(step));
        }
      }
    }
  }
}

void ReadStream::makeOps() {
  for (auto* child : leaves_) {
    if (child->scanSpec().filter()) {
      hasFilters_ = true;
      filters_.emplace_back();
      // The values of a struct are read by its children.
      const bool filterOnly =
          !child->scanSpec().keepValues() || !child->children().empty();
      child->makeOp(
          this,
          filterOnly ? ColumnAction::kFilter : ColumnAction::kValues,
          filters_.back());
      setStructField(*child, filters_.back());
    }
  }
  for (auto* child : leaves_) {
    if (child->scanSpec().filter()) {
      continue;
    }
    ops_.emplace_back();
    auto& op = ops_.back();
    child->makeOp(this, ColumnAction::kValues, op);
    setStructField(*child, op);
  }
}

void ReadStream::rebindOps() {
  auto rebind = [&](ColumnOp& op) {
    if (op.reader->hasOperand()) {
      op.waveVector =
          operandVector(op.reader->operandId(), op.reader->requestedType());
    }
    setStructField(*op.reader, op);
  };
  for (auto& op : filters_) {
    rebind(op);
  }
  for (auto& op : ops_) {
    rebind(op);
  }
}

void ReadStream::setStructField(const ColumnReader& reader, ColumnOp& op) {
  auto it = structFields_.find(&reader);
  if (it == structFields_.end()) {
    return;
  }
  const auto& field = it->second;
  auto* vector = operandVector(
      field.structReader->operandId(), field.structReader->requestedType());
  for (const auto index : field.fieldPath) {
    vector = &vector->childAt(index);
  }
  // The field has nulls if its reader has, like the vector of an operand.
  vector->resize(
      vector->size(),
      formatData(reader)->hasNulls() && !reader.hasNonNullFilter());
  op.waveVector = vector;
}

bool ReadStream::decodenonFiltersInFiltersKernel() {
  return ops_.size() == 1;
}

void ReadStream::prepareRead() {
  // The filters before a delayed load are done.
  filtersDone_ = isLoad();
  filtersCompacted_ = false;
  for (auto& op : filters_) {
    formatData(*op.reader)->newBatch(row_);
    op.isFinal = false;
    op.rows = rows_;
  }
  for (auto& op : ops_) {
    formatData(*op.reader)->newBatch(row_);
    op.isFinal = false;
    op.rows = rows_;
  }
}

void ReadStream::sizeMapVectors() {
  for (auto& op : ops_) {
    if (op.reader->mapStructFields() != nullptr) {
      op.waveVector->resize(
          static_cast<int32_t>(rows_.size()),
          formatData(*op.reader)->hasNulls());
    }
  }
}

WaveVector* ReadStream::mapVector(const ColumnReader& reader) {
  auto& vector = mapVectors_[&reader];
  if (!vector) {
    vector = std::make_unique<WaveVector>(
        reader.requestedType(), waveStream->arena());
  }
  return vector.get();
}

bool ReadStream::makePrograms(bool& needSync) {
  bool allDone = true;
  needSync = false;
  programs_.clear();
  ColumnOp* previousFilter = nullptr;

  auto filterOpsFinal = [&]() {
    return std::all_of(filters_.begin(), filters_.end(), [](auto& filter) {
      return filter.isFinal;
    });
  };

  if (!filtersDone_ && !filters_.empty()) {
    // Filters are done consecutively, each TB does all the filters for its
    // range.
    for (auto& filter : filters_) {
      auto* filterData = formatData(*filter.reader);
      VELOX_CHECK_NOT_NULL(filterData);
      filterData->startOp(
          filter,
          previousFilter,
          deviceStaging_,
          resultStaging_,
          *currentStaging_,
          programs_,
          *this);
      previousFilter = &filter;
    }
    filtersDone_ = filterOpsFinal();

    // the decode is already done here if the filters are dispatched and there
    // is only one filter kernel (hence makeCompact is not needed) and there are
    // no non-filter columns to decode.
    return filtersDone_ && filters_.size() == 1 && ops_.empty() &&
        loads_ == nullptr;
    // TODO(bowenwu): revisit this optimization of
    // decodenonFiltersInFiltersKernel().
  }
  if (!filtersCompacted_) {
    // makeCompact is not idempotent can only be called once per batch.
    makeCompact(!filtersDone_);
    filtersCompacted_ = true;
  }
  if (isLoad()) {
    previousFilter = &loadRows_;
  } else {
    previousFilter = filters_.empty() ? nullptr : &filters_.back();
  }
  for (auto i = 0; i < ops_.size(); ++i) {
    auto& op = ops_[i];
    if (op.isFinal) {
      continue;
    }
    if (op.prerequisite == ColumnOp::kNoPrerequisite ||
        ops_[op.prerequisite].isFinal) {
      formatData(*op.reader)
          ->startOp(
              op,
              previousFilter,
              deviceStaging_,
              resultStaging_,
              *currentStaging_,
              programs_,
              *this);
      if (!op.isFinal) {
        allDone = false;
      }
      if (op.needsResult) {
        needSync = true;
      }
    } else {
      allDone = false;
    }
  }
  filtersDone_ = true;
  if (loads_ != nullptr && !isLoad() && allDone) {
    addGatherRows(
        filters_.empty() ? nullptr : filters_.back().deviceResult,
        nullptr,
        operandVector(loads_->rowNumbers)->values<int32_t>(),
        false);
  }
  if (!isLoad() && (filters_.empty() || gridStatusBytes_ > 0) && allDone) {
    auto setCount = std::make_unique<GpuDecode>();
    setCount->step = DecodeStep::kRowCountNoFilter;
    setCount->data.rowCountNoFilter.numRows = rows_.size();
    setCount->data.rowCountNoFilter.status =
        control_->deviceData->as<BlockStatus>();
    setCount->data.rowCountNoFilter.gridStatusSize = gridStatusBytes_;
    setCount->data.rowCountNoFilter.gridOnly = !filters_.empty();

    programs_.programs.emplace_back();
    programs_.programs.back().push_back(std::move(setCount));
  }
  ++nthWave_;
  resultStaging_.setReturnBuffer(waveStream->arena(), programs_.result);
  return allDone;
}

void ReadStream::addGatherRows(
    const int32_t* source,
    int32_t* const* indices,
    int32_t* rows,
    bool useBlockStatus) {
  if (!isLoad() && !filters_.empty()) {
    VELOX_CHECK_NOT_NULL(source);
  }
  const int32_t rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  const auto numRows = static_cast<int32_t>(rows_.size());
  const auto numBlocks = bits::divRoundUp(numRows, rowsPerBlock);
  for (auto block = 0; block < numBlocks; ++block) {
    const int32_t position = block * rowsPerBlock;
    auto step = std::make_unique<GpuDecode>();
    step->step = DecodeStep::kGatherRows;
    step->nthBlock = block;
    auto& gather = step->data.gatherRows;
    gather.source = source;
    gather.indices =
        indices == nullptr ? nullptr : indices + position / kBlockSize;
    gather.rows = rows + position;
    gather.firstRow = row_;
    gather.position = position;
    gather.numRows = std::min(rowsPerBlock, numRows - position);
    gather.useBlockStatus = useBlockStatus;
    programs_.programs.emplace_back();
    programs_.programs.back().push_back(std::move(step));
  }
}

void ReadStream::syncStaging(Stream& stream) {
  auto& set = currentStaging_->dependsOn();
  if (set.empty()) {
    return;
  }
  set.forEach([&](int32_t id) {
    auto dep = binding_->splitStaging()[id].get();
    auto event = dep->event();
    VELOX_CHECK(event);
    event->wait(stream);
  });
}

void ReadStream::initializeResultNulls(Stream& stream) {
  if (FLAGS_wave_result_nulls_fill < 0) {
    return;
  }
  const auto fill = FLAGS_wave_result_nulls_fill;
  for (auto i = 0; i < filters_.size(); ++i) {
    if (formatData(*filters_[i].reader)->hasNulls()) {
      auto waveVector = filters_[i].waveVector;
      if (waveVector && waveVector->nulls()) {
        stream.memset(waveVector->nulls(), fill, waveVector->size());
      }
    }
  }
  for (auto i = 0; i < ops_.size(); ++i) {
    if (formatData(*ops_[i].reader)->hasNulls()) {
      auto waveVector = ops_[i].waveVector;
      VELOX_CHECK(waveVector != nullptr && waveVector->nulls() != nullptr);
      stream.memset(waveVector->nulls(), fill, waveVector->size());
    }
  }
}

void ReadStream::launch(
    std::unique_ptr<ReadStream> readStream,
    int32_t row,
    RowSet rows) {
  using UniqueExe = std::unique_ptr<Executable>;
  readStream->row_ = row;
  readStream->rows_ = rows;

  // The function of control here is to have a status and row count for each
  // kBlockSize top level rows of output and to have Operand structs for the
  // produced column.
  if (readStream->isLoad()) {
    readStream->makeLoadControl();
  } else {
    readStream->makeControl();
  }
  if (readStream->opsMade_) {
    readStream->rebindOps();
  }
  auto* waveStream = readStream->waveStream;
  waveStream->installExecutables(
      folly::Range<UniqueExe*>(reinterpret_cast<UniqueExe*>(&readStream), 1),
      [&](Stream* stream, folly::Range<Executable**> exes) {
        reinterpret_cast<ReadStream*>(exes[0])->launchBatch(stream);
      });
}

void ReadStream::launchBatch(Stream* stream) {
  WaveStats& stats = waveStream->stats();
  control_->copyToDevice(stream);
  // The totals of the previous launch were read after a sync in its
  // readNested().
  resetTotals();
  bool needSync = false;
  if (!opsMade_) {
    makeOps();
    opsMade_ = true;
  }
  sizeMapVectors();
  if (!stripeInited_) {
    // A ReadStream for a later batch of the same stripe makes no prepare ops.
    // Those of the first batch may still run on another stream.
    makeGrid(stream);
    initializeResultNulls(*stream);
    stripeInited_ = true;
  }
  // The decodes read the aux data made by the prepare ops.
  binding_->waitGriddize(*stream);
  prepareRead();
  if (isLoad()) {
    programs_.clear();
    addGatherRows(scanRows_, scanRowIndices_, loadRows_.deviceResult, true);
    launchNested(stream);
  }
  for (;;) {
    bool done = makePrograms(needSync);
    recordBytesToDevice();
    ++stats.numKernels;
    const auto numPrograms = static_cast<int64_t>(programs_.programs.size());
    stats.numPrograms += numPrograms;
    stats.numThreads +=
        numPrograms * std::min(static_cast<int32_t>(rows_.size()), kBlockSize);
    currentStaging_->transfer(*waveStream, *stream, true);
    setBlockStatusAndTemp(programs_);
    deviceStaging_.makeDeviceBuffer(waveStream->deviceArena());
    LaunchParams params(waveStream->deviceArena());
    syncStaging(*stream);
    {
      maybeRecordTransferTime(*stream, *waveStream);
      PrintTime l(done ? "decode-f" : "decode");
      recordDecodeLaunch(*waveStream, launchDecode(programs_, params, stream));
    }
    if (params.device) {
      commands_.push_back(std::move(params));
    }
    if (done) {
      break;
    }
    newStaging();
    if (needSync) {
      waveStream->setState(WaveStream::State::kWait);
      stream->wait();
      waveStream->setState(WaveStream::State::kHost);
    } else {
      waveStream->setState(WaveStream::State::kParallel);
    }
  }
  readNested(stream);
  padNulls(stream);
  waveStream->setState(WaveStream::State::kParallel);
  waveStream->markLaunch(*stream, *this);
}

void ReadStream::LevelBuffer::reserve(int64_t bytes) {
  constexpr int64_t kMaxSharedBytes = 8 << 20;
  VELOX_CHECK_LE(bytes, remaining);
  if (bytes > 0 && (buffer == nullptr || offset + bytes > buffer->capacity())) {
    buffer = arena.allocateBytes(
        std::max(bytes, std::min(remaining, kMaxSharedBytes)));
    offset = 0;
  }
  remaining -= bytes;
}

int64_t ReadStream::nestedVectorBytes(
    const ColumnReader& reader,
    int32_t numRows) {
  // resize() rounds the rows to blocks, which also aligns the next vector.
  int64_t bytes = WaveVector::backingSize(
      reader.requestedType(),
      bits::roundUp(numRows, kBlockSize),
      formatData(reader)->hasNulls());
  if (!reader.isRepeated()) {
    for (auto* child : reader.children()) {
      bytes += nestedVectorBytes(*child, numRows);
    }
  }
  return bytes;
}

std::unique_ptr<WaveVector> ReadStream::makeNestedVector(
    const ColumnReader& reader,
    int32_t numRows,
    LevelBuffer& backing) {
  const bool hasNulls = formatData(reader)->hasNulls();
  backing.reserve(
      WaveVector::backingSize(
          reader.requestedType(),
          bits::roundUp(numRows, kBlockSize),
          hasNulls));
  auto vector =
      std::make_unique<WaveVector>(reader.requestedType(), waveStream->arena());
  vector->resize(numRows, hasNulls, &backing.buffer, &backing.offset);
  if (!reader.isRepeated() && !reader.children().empty()) {
    std::vector<std::unique_ptr<WaveVector>> children;
    for (auto* child : reader.children()) {
      children.push_back(makeNestedVector(*child, numRows, backing));
    }
    vector->setChildren(std::move(children));
  }
  return vector;
}

int32_t* ReadStream::allocateElementRows(
    int32_t numRows,
    LevelBuffer& backing) {
  if (numRows == 0) {
    return nullptr;
  }
  const auto bytes = numRows * static_cast<int64_t>(sizeof(int32_t));
  backing.reserve(bytes);
  if (backing.offset == 0) {
    nestedBuffers_.push_back(backing.buffer);
  }
  auto* rows =
      reinterpret_cast<int32_t*>(backing.buffer->as<char>() + backing.offset);
  backing.offset += bytes;
  return rows;
}

void ReadStream::addNestedOps(NestedOp op, std::vector<NestedOp>& arrays) {
  auto* reader = op.reader;
  if (reader->isRepeated()) {
    const int32_t numBlocks =
        bits::divRoundUp(op.numRows, FLAGS_wave_reader_rows_per_tb);
    op.totals = allocateTotals(numBlocks);
  }
  formatData(*reader)->startNestedOp(
      op, deviceStaging_, *currentStaging_, programs_, *this);
  if (reader->isRepeated()) {
    arrays.push_back(std::move(op));
    return;
  }
  for (auto i = 0; i < reader->children().size(); ++i) {
    NestedOp child = op;
    child.reader = reader->children()[i];
    child.vector = &op.vector->childAt(i);
    addNestedOps(std::move(child), arrays);
  }
}

void ReadStream::fillNullElements(const NestedOp& op, bool isLengths) {
  if (op.numRows == 0) {
    // A vector of no rows has no nulls.
    return;
  }
  const auto numRows = static_cast<size_t>(op.numRows);
  VELOX_CHECK_NOT_NULL(op.vector->nulls());
  pendingFills_.push_back({op.vector->nulls(), kNull, numRows});
  if (!isLengths) {
    return;
  }
  pendingFills_.push_back({op.vector->offsets(), 0, numRows * sizeof(int32_t)});
  pendingFills_.push_back({op.vector->sizes(), 0, numRows * sizeof(int32_t)});
  // The totals are in host memory that the device writes.
  const int32_t numBlocks =
      bits::divRoundUp(op.numRows, FLAGS_wave_reader_rows_per_tb);
  std::fill(op.totals, op.totals + numBlocks, 0);
}

void ReadStream::flushFills(Stream& stream) {
  for (const auto& fill : pendingFills_) {
    stream.memset(fill.address, fill.value, fill.bytes);
  }
  pendingFills_.clear();
}

void ReadStream::launchNested(Stream* stream) {
  WaveStats& stats = waveStream->stats();
  recordBytesToDevice();
  ++stats.numKernels;
  stats.numPrograms += static_cast<int64_t>(programs_.programs.size());
  currentStaging_->transfer(*waveStream, *stream, true);
  setBlockStatusAndTemp(programs_);
  deviceStaging_.makeDeviceBuffer(waveStream->deviceArena());
  syncStaging(*stream);
  LaunchParams params(waveStream->deviceArena());
  {
    PrintTime l("decode-nested");
    recordDecodeLaunch(*waveStream, launchDecode(programs_, params, stream));
  }
  if (params.device) {
    commands_.push_back(std::move(params));
  }
  newStaging();
}

int32_t ReadStream::countElements(const NestedOp& array) {
  const int32_t numBlocks =
      bits::divRoundUp(array.numRows, FLAGS_wave_reader_rows_per_tb);
  int64_t numElements = 0;
  for (auto block = 0; block < numBlocks; ++block) {
    // Element counts come from device. Bad counts must not make huge
    // allocations.
    VELOX_CHECK_GE(array.totals[block], 0, "Negative array element count");
    numElements += array.totals[block];
    VELOX_CHECK_LE(
        numElements,
        FLAGS_wave_max_nested_elements,
        "Too many array elements in a batch");
  }
  return static_cast<int32_t>(numElements);
}

void ReadStream::readNested(Stream* stream) {
  std::vector<NestedOp> arrays;
  for (auto& op : ops_) {
    if (op.reader->isRepeated()) {
      NestedOp array;
      array.reader = op.reader;
      array.numRows =
          static_cast<int32_t>(bits::roundUp(rows_.size(), kBlockSize));
      array.vector = op.waveVector;
      array.totals = op.totals;
      arrays.push_back(std::move(array));
    }
  }
  if (arrays.empty()) {
    return;
  }
  const int32_t rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  newStaging();
  // Each level of nesting syncs to get the number of elements of the arrays
  // and maps of the level. Then a kernel turns the sizes into offsets and
  // element rows and a kernel reads the elements, including the sizes of the
  // next level.
  int32_t depth = 0;
  while (!arrays.empty()) {
    VELOX_CHECK_LT(
        depth++, FLAGS_wave_max_nesting_depth, "Arrays nested too deep");
    waveStream->setState(WaveStream::State::kWait);
    stream->wait();
    waveStream->setState(WaveStream::State::kHost);
    programs_.clear();
    // The arrays of the level share buffers for the element rows and for the
    // vectors. The keys of maps with a key filter are temporary and have their
    // own buffers.
    int64_t numLevelRows = 0;
    int64_t vectorBytes = 0;
    int64_t allKeysBytes = 0;
    for (const auto& array : arrays) {
      const auto numElements = countElements(array);
      numLevelRows += numElements;
      if (mapKeyFilter(*array.reader) != nullptr) {
        allKeysBytes +=
            nestedVectorBytes(*array.reader->children()[0], numElements);
        continue;
      }
      for (auto* child : array.reader->children()) {
        vectorBytes += nestedVectorBytes(*child, numElements);
      }
    }
    LevelBuffer levelRows{
        waveStream->deviceArena(),
        numLevelRows * static_cast<int64_t>(sizeof(int32_t))};
    LevelBuffer vectors{waveStream->arena(), vectorBytes};
    LevelBuffer allKeys{waveStream->arena(), allKeysBytes};
    std::vector<NestedOp> elements;
    std::vector<FilteredMap> filteredMaps;
    for (auto& array : arrays) {
      const int32_t numBlocks = bits::divRoundUp(array.numRows, rowsPerBlock);
      const auto* totals = array.totals;
      auto* rows = allocateElementRows(countElements(array), levelRows);
      int32_t numElements = 0;
      for (auto block = 0; block < numBlocks; ++block) {
        auto step = std::make_unique<GpuDecode>();
        step->step = DecodeStep::kExpandLengths;
        step->nthBlock = block;
        auto& expand = step->data.expandLengths;
        expand.offsets = array.vector->offsets() + block * rowsPerBlock;
        expand.sizes = array.vector->sizes() + block * rowsPerBlock;
        expand.base = numElements;
        expand.rows = rows;
        expand.numRows =
            std::min(rowsPerBlock, array.numRows - block * rowsPerBlock);
        numElements += totals[block];
        programs_.programs.emplace_back();
        programs_.programs.back().push_back(std::move(step));
      }
      VLOG(1) << "Nested level " << depth << ": " << numBlocks << " TBs, "
              << numElements << " elements";
      if (mapKeyFilter(*array.reader) != nullptr) {
        // Reads the keys of all entries. The values are read for the passing
        // entries after filterMapKeys().
        FilteredMap filtered;
        filtered.reader = array.reader;
        filtered.map = array.vector;
        filtered.numRows = array.numRows;
        filtered.rows = rows;
        filtered.allKeys = makeNestedVector(
            *array.reader->children()[0], numElements, allKeys);
        NestedOp keys;
        keys.reader = array.reader->children()[0];
        keys.numRows = numElements;
        keys.elementRows = rows;
        keys.vector = filtered.allKeys.get();
        elements.push_back(std::move(keys));
        filteredMaps.push_back(std::move(filtered));
        continue;
      }
      std::vector<std::unique_ptr<WaveVector>> children;
      for (auto* child : array.reader->children()) {
        children.push_back(makeNestedVector(*child, numElements, vectors));
      }
      array.vector->setChildren(std::move(children));
      for (auto i = 0; i < array.reader->children().size(); ++i) {
        NestedOp element;
        element.reader = array.reader->children()[i];
        element.numRows = numElements;
        element.elementRows = rows;
        element.vector = &array.vector->childAt(i);
        elements.push_back(std::move(element));
      }
    }
    if (!programs_.programs.empty()) {
      launchNested(stream);
    }
    programs_.clear();
    arrays.clear();
    for (auto& element : elements) {
      addNestedOps(std::move(element), arrays);
    }
    flushFills(*stream);
    if (!programs_.programs.empty()) {
      launchNested(stream);
    }
    if (!filteredMaps.empty()) {
      programs_.clear();
      filterMapKeys(filteredMaps, arrays, stream);
    }
  }
  programs_.clear();
  fillMapStructs(stream);
  refreshNestedOperands(*stream);
  // A level without elements stages its buffers without a launch. Later
  // batches of the stripe use the device copies of these buffers.
  if (currentStaging_->bytesToDevice() > 0) {
    currentStaging_->transfer(*waveStream, *stream, true);
    newStaging();
  }
}

void ReadStream::padNulls(Stream* stream) {
  const int32_t numRows = static_cast<int32_t>(rows_.size());
  const int32_t rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  if (numRows == 0) {
    return;
  }
  programs_.clear();
  auto add = [&](const ColumnOp& op) {
    if (!op.reader->padNulls()) {
      return;
    }
    auto* vector =
        operandVector(op.reader->operandId(), op.reader->requestedType());
    if (!vector->mayHaveNulls()) {
      return;
    }
    const auto kind = vector->type()->kind();
    const bool isRepeated = kind == TypeKind::ARRAY || kind == TypeKind::MAP;
    const int32_t width =
        isRepeated ? 0 : static_cast<int32_t>(vector->type()->cppSizeInBytes());
    for (int32_t begin = 0; begin < numRows; begin += rowsPerBlock) {
      auto step = std::make_unique<GpuDecode>();
      step->step = DecodeStep::kPadNulls;
      step->nthBlock = begin / rowsPerBlock;
      auto& pad = step->data.padNulls;
      pad.numRows = std::min(rowsPerBlock, numRows - begin);
      pad.nulls = vector->nulls() + begin;
      pad.valueWidth = width;
      if (isRepeated) {
        pad.offsets = vector->offsets() + begin;
        pad.sizes = vector->sizes() + begin;
      } else {
        pad.values =
            vector->values<char>() + static_cast<int64_t>(begin) * width;
      }
      programs_.programs.emplace_back();
      programs_.programs.back().push_back(std::move(step));
    }
  };
  for (const auto& op : filters_) {
    if (op.reader->hasOperand()) {
      add(op);
    }
  }
  for (const auto& op : ops_) {
    if (op.reader->hasOperand()) {
      add(op);
    }
  }
  if (!programs_.programs.empty()) {
    newStaging();
    launchNested(stream);
  }
  programs_.clear();
}

void ReadStream::filterMapKeys(
    std::vector<FilteredMap>& maps,
    std::vector<NestedOp>& arrays,
    Stream* stream) {
  const int32_t rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  // Counts the passing entries of each row and TB.
  int64_t numMapRows = 0;
  for (const auto& filtered : maps) {
    numMapRows += filtered.numRows;
  }
  LevelBuffer keptSizes{
      waveStream->deviceArena(),
      numMapRows * static_cast<int64_t>(sizeof(int32_t))};
  for (auto& filtered : maps) {
    const int32_t numBlocks = bits::divRoundUp(filtered.numRows, rowsPerBlock);
    filtered.totals = allocateTotals(numBlocks);
    filtered.keptSizes = allocateElementRows(filtered.numRows, keptSizes);
    GpuDecode filter;
    setMapKeyFilter(*filtered.reader, filter, *stream);
    filtered.filterKind = filter.filterKind;
    filtered.filter = filter.filter;
    for (auto block = 0; block < numBlocks; ++block) {
      const int32_t begin = block * rowsPerBlock;
      auto step = std::make_unique<GpuDecode>();
      step->step = DecodeStep::kFilterMapKeys;
      step->nthBlock = block;
      step->filterKind = filtered.filterKind;
      step->filter = filtered.filter;
      auto& keys = step->data.filterMapKeys;
      keys.offsets = filtered.map->offsets() + begin;
      keys.sizes = filtered.map->sizes() + begin;
      keys.keys = filtered.allKeys->values<char>();
      keys.rows = filtered.rows;
      keys.keptSizes = filtered.keptSizes + begin;
      keys.total = filtered.totals + block;
      keys.keyWidth =
          static_cast<int32_t>(filtered.allKeys->type()->cppSizeInBytes());
      keys.numRows = std::min(rowsPerBlock, filtered.numRows - begin);
      programs_.programs.emplace_back();
      programs_.programs.back().push_back(std::move(step));
    }
  }
  if (!programs_.programs.empty()) {
    launchNested(stream);
    waveStream->setState(WaveStream::State::kWait);
    stream->wait();
    waveStream->setState(WaveStream::State::kHost);
  }
  programs_.clear();
  // Writes the passing keys and the element rows of their values. The maps
  // share the buffers for these.
  std::vector<int32_t> numKeptInMap;
  int64_t numKeptRows = 0;
  int64_t vectorBytes = 0;
  for (const auto& filtered : maps) {
    const int32_t numBlocks = bits::divRoundUp(filtered.numRows, rowsPerBlock);
    int32_t numKept = 0;
    for (auto block = 0; block < numBlocks; ++block) {
      VELOX_CHECK_GE(filtered.totals[block], 0);
      numKept += filtered.totals[block];
    }
    VELOX_CHECK_LE(numKept, filtered.allKeys->size());
    numKeptInMap.push_back(numKept);
    numKeptRows += numKept;
    for (auto* child : filtered.reader->children()) {
      vectorBytes += nestedVectorBytes(*child, numKept);
    }
  }
  LevelBuffer keptRows{
      waveStream->deviceArena(),
      numKeptRows * static_cast<int64_t>(sizeof(int32_t))};
  LevelBuffer vectorSpace{waveStream->arena(), vectorBytes};
  std::vector<NestedOp> values;
  for (size_t i = 0; i < maps.size(); ++i) {
    auto& filtered = maps[i];
    const int32_t numKept = numKeptInMap[i];
    const auto& children = filtered.reader->children();
    std::vector<std::unique_ptr<WaveVector>> vectors;
    for (auto* child : children) {
      vectors.push_back(makeNestedVector(*child, numKept, vectorSpace));
    }
    auto* newRows = allocateElementRows(numKept, keptRows);
    const int32_t numBlocks = bits::divRoundUp(filtered.numRows, rowsPerBlock);
    int32_t base = 0;
    for (auto block = 0; block < numBlocks; ++block) {
      const int32_t begin = block * rowsPerBlock;
      auto step = std::make_unique<GpuDecode>();
      step->step = DecodeStep::kCompactMapKeys;
      step->nthBlock = block;
      step->filterKind = filtered.filterKind;
      step->filter = filtered.filter;
      auto& keys = step->data.filterMapKeys;
      keys.offsets = filtered.map->offsets() + begin;
      keys.sizes = filtered.map->sizes() + begin;
      keys.keys = filtered.allKeys->values<char>();
      keys.rows = filtered.rows;
      keys.keptSizes = filtered.keptSizes + begin;
      keys.keyWidth =
          static_cast<int32_t>(filtered.allKeys->type()->cppSizeInBytes());
      keys.newKeys = vectors[0]->values<char>();
      keys.newRows = newRows;
      keys.base = base;
      keys.numRows = std::min(rowsPerBlock, filtered.numRows - begin);
      base += filtered.totals[block];
      programs_.programs.emplace_back();
      programs_.programs.back().push_back(std::move(step));
    }
    VLOG(1) << "Map key filter keeps " << numKept << " of "
            << filtered.allKeys->size() << " entries";
    filtered.map->setChildren(std::move(vectors));
    NestedOp value;
    value.reader = children[1];
    value.numRows = numKept;
    value.elementRows = newRows;
    value.vector = &filtered.map->childAt(1);
    values.push_back(std::move(value));
    filteredKeys_.push_back(std::move(filtered.allKeys));
  }
  if (!programs_.programs.empty()) {
    launchNested(stream);
  }
  programs_.clear();
  for (auto& value : values) {
    addNestedOps(std::move(value), arrays);
  }
  flushFills(*stream);
  if (!programs_.programs.empty()) {
    launchNested(stream);
  }
}

void ReadStream::setMapKeyFilter(
    const ColumnReader& map,
    GpuDecode& step,
    Stream& stream) {
  const auto* filter = mapKeyFilter(map);
  VELOX_CHECK_NOT_NULL(filter);
  const auto& keyType = map.children()[0]->requestedType();
  VELOX_CHECK(
      keyType->kind() == TypeKind::TINYINT ||
          keyType->kind() == TypeKind::SMALLINT ||
          keyType->kind() == TypeKind::INTEGER ||
          keyType->kind() == TypeKind::BIGINT,
      "Filters on map keys are not supported in the Wave reader: {}",
      keyType->toString());
  step.nullsAllowed = false;
  switch (filter->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case common::FilterKind::kBigintRange:
    case common::FilterKind::kNegatedBigintRange: {
      const bool negated =
          filter->kind() == common::FilterKind::kNegatedBigintRange;
      step.filterKind = negated ? WaveFilterKind::kNegatedBigintRange
                                : WaveFilterKind::kBigintRange;
      step.filter._.int64Range[0] = negated
          ? static_cast<const common::NegatedBigintRange*>(filter)->lower()
          : static_cast<const common::BigintRange*>(filter)->lower();
      step.filter._.int64Range[1] = negated
          ? static_cast<const common::NegatedBigintRange*>(filter)->upper()
          : static_cast<const common::BigintRange*>(filter)->upper();
      break;
    }
    default: {
      const auto layout = bigintSetLayout(*filter);
      VELOX_CHECK(
          layout.has_value(),
          "Filter on map keys not supported in the Wave reader: {}",
          filter->toString());
      const auto words = bigintSetWords(*filter, *layout);
      auto host = getSmallTransferArena().allocate<int64_t>(
          std::max<size_t>(words.size(), 1));
      std::memcpy(
          host->as<int64_t>(), words.data(), words.size() * sizeof(int64_t));
      auto device = waveStream->deviceArena().allocate<int64_t>(
          std::max<size_t>(words.size(), 1));
      stream.hostToDeviceAsync(
          device->as<int64_t>(),
          host->as<int64_t>(),
          words.size() * sizeof(int64_t));
      step.filterKind = layout->kind;
      if (layout->kind == WaveFilterKind::kBigintBitmap ||
          layout->kind == WaveFilterKind::kNegatedBigintBitmap) {
        step.filter._.bitmap.min = layout->min;
        step.filter._.bitmap.range = layout->range;
        step.filter._.bitmap.bits =
            reinterpret_cast<const uint64_t*>(device->as<int64_t>());
      } else {
        step.filter._.hashSet.size = static_cast<int32_t>(words.size());
        step.filter._.hashSet.table = device->as<int64_t>();
      }
      nestedBuffers_.push_back(std::move(host));
      nestedBuffers_.push_back(std::move(device));
      break;
    }
  }
}

void ReadStream::fillMapStructs(Stream* stream) {
  const int32_t numRows = static_cast<int32_t>(rows_.size());
  const int32_t rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  programs_.clear();
  for (auto& op : ops_) {
    const auto* fields = op.reader->mapStructFields();
    if (fields == nullptr || numRows == 0) {
      continue;
    }
    auto* map = op.waveVector;
    auto& keys = map->childAt(0);
    auto& values = map->childAt(1);
    const bool hasElements = keys.size() > 0;
    const auto valueKind = values.type()->kind();
    const bool isRepeated =
        valueKind == TypeKind::ARRAY || valueKind == TypeKind::MAP;
    const int32_t valueWidth =
        isRepeated ? 0 : static_cast<int32_t>(values.type()->cppSizeInBytes());
    for (const auto& field : *fields) {
      if (!field.reader->hasOperand() ||
          !outputOperands.contains(field.reader->operandId())) {
        continue;
      }
      auto* result = operandVector(
          field.reader->operandId(), field.reader->requestedType());
      if (!result->mayHaveNulls()) {
        result->resize(result->size(), true);
      }
      mapStructOutputs_.insert(
          outputOperands.ordinal(field.reader->operandId()));
      if (isRepeated) {
        std::vector<std::unique_ptr<WaveVector>> children;
        children.reserve(values.numChildren());
        for (auto i = 0; i < values.numChildren(); ++i) {
          children.push_back(values.childAt(i).alias());
        }
        result->setChildren(std::move(children));
      }
      for (int32_t begin = 0; begin < numRows; begin += rowsPerBlock) {
        auto step = std::make_unique<GpuDecode>();
        step->step = DecodeStep::kMapToStruct;
        step->nthBlock = begin / rowsPerBlock;
        auto& mapToStruct = step->data.mapToStruct;
        mapToStruct.numRows = std::min(rowsPerBlock, numRows - begin);
        mapToStruct.mapOffsets = map->offsets() + begin;
        mapToStruct.mapSizes = map->sizes() + begin;
        mapToStruct.mapNulls =
            map->mayHaveNulls() ? map->nulls() + begin : nullptr;
        mapToStruct.keys = hasElements ? keys.values<char>() : nullptr;
        mapToStruct.keyWidth =
            static_cast<int32_t>(keys.type()->cppSizeInBytes());
        mapToStruct.key = field.key;
        mapToStruct.valueWidth = valueWidth;
        mapToStruct.valueNulls =
            hasElements && values.mayHaveNulls() ? values.nulls() : nullptr;
        mapToStruct.resultNulls = result->nulls() + begin;
        if (isRepeated) {
          mapToStruct.valueOffsets = hasElements ? values.offsets() : nullptr;
          mapToStruct.valueSizes = hasElements ? values.sizes() : nullptr;
          mapToStruct.resultOffsets = result->offsets() + begin;
          mapToStruct.resultSizes = result->sizes() + begin;
        } else {
          mapToStruct.values = hasElements ? values.values<char>() : nullptr;
          mapToStruct.result = result->values<char>() + begin * valueWidth;
        }
        programs_.programs.emplace_back();
        programs_.programs.back().push_back(std::move(step));
      }
    }
  }
  if (!programs_.programs.empty()) {
    launchNested(stream);
  }
  programs_.clear();
}

void ReadStream::refreshNestedOperands(Stream& stream) {
  if (deviceOperands == nullptr) {
    return;
  }
  for (auto i = 0; i < output.size(); ++i) {
    auto* vector = output[i].get();
    if (vector == nullptr) {
      continue;
    }
    const auto kind = vector->type()->kind();
    if (kind != TypeKind::ARRAY && kind != TypeKind::MAP &&
        kind != TypeKind::ROW && !mapStructOutputs_.contains(i)) {
      continue;
    }
    auto& host = operands[firstOutputOperandIdx + i];
    // The wrap of a later filter is the executable's, not the vector's.
    auto* indices = host.indices;
    // The Operands of the children are in the control block after the
    // Operands, sized for the type.
    Operand* childBegin =
        i < outputChildren.size() ? outputChildren[i] : nullptr;
    Operand* childEnd = childBegin;
    if (childBegin != nullptr) {
      vector->toOperand(&host, &childEnd, operandDeviceOffset);
      if (i + 1 < outputChildren.size()) {
        VELOX_CHECK_LE(
            childEnd - childBegin,
            outputChildren[i + 1] - childBegin,
            "Child Operands of an output must not overrun the next output's: {}, {}",
            i,
            vector->type()->toString());
      }
    } else {
      vector->toOperand(&host);
    }
    host.indices = indices;
    if (deviceOperands != operands) {
      stream.hostToDeviceAsync(
          &deviceOperands[firstOutputOperandIdx + i], &host, sizeof(Operand));
      if (childEnd > childBegin) {
        stream.hostToDeviceAsync(
            reinterpret_cast<char*>(childBegin) + operandDeviceOffset,
            childBegin,
            (childEnd - childBegin) * sizeof(Operand));
      }
    }
  }
}

void ReadStream::makeControl() {
  auto numRows = rows_.size();
  numBlocks_ = bits::roundUp(numRows, kBlockSize) / kBlockSize;
  waveStream->setNumRows(numRows);
  WaveStream::ExeLaunchInfo info;
  waveStream->exeLaunchInfo(*this, numBlocks_, info);
  auto instructionStatus = waveStream->instructionStatus();
  int32_t instructionBytes =
      instructionStatusSize(instructionStatus, numBlocks_);
  statusBytes_ = bits::roundUp(sizeof(BlockStatus) * numBlocks_, 8);
  auto deviceBytes = statusBytes_ + instructionBytes + info.totalBytes;
  auto control = std::make_unique<LaunchControl>(0, numRows);
  control->allocate(deviceBytes, waveStream->deviceArenaShared());
  control->params.status = control->deviceData->as<BlockStatus>();
  // The WaveStream may have read another stripe where the nulls differ.
  for (auto* reader : leaves_) {
    if (reader->hasOperand()) {
      waveStream->operandNullable()[reader->operandId()] =
          formatData(*reader)->hasNulls() && !reader->hasNonNullFilter();
    }
  }
  for (auto* reader : allReaders_) {
    if (isWholeStruct(*reader)) {
      waveStream->operandNullable()[reader->operandId()] =
          formatData(*reader)->hasNulls();
    }
  }
  waveStream->fillOperands(
      *this,
      control->hostData->as<char>() + statusBytes_ + instructionBytes,
      control->deviceOffset(),
      info);
  control_ = control.get();
  status_ = control->params.status;
  waveStream->setLaunchControl(0, 0, std::move(control));
}

void ReadStream::makeLoadControl() {
  const auto numRows = static_cast<int32_t>(rows_.size());
  numBlocks_ = bits::divRoundUp(numRows, kBlockSize);
  for (auto* reader : leaves_) {
    if (reader->hasOperand()) {
      waveStream->operandNullable()[reader->operandId()] =
          formatData(*reader)->hasNulls() && !reader->hasNonNullFilter();
    }
  }
  for (auto* reader : allReaders_) {
    if (isWholeStruct(*reader)) {
      waveStream->operandNullable()[reader->operandId()] =
          formatData(*reader)->hasNulls();
    }
  }
  WaveStream::ExeLaunchInfo info;
  waveStream->exeLaunchInfo(*this, numBlocks_, info);
  loadControl_ = std::make_unique<LaunchControl>(0, numRows);
  loadControl_->allocate(info.totalBytes, waveStream->deviceArenaShared());
  operandBlock = loadControl_->block;
  waveStream->fillOperands(
      *this,
      loadControl_->hostData->as<char>(),
      loadControl_->deviceOffset(),
      info);
  control_ = loadControl_.get();
  const auto& scanControls = waveStream->launchControls(0);
  VELOX_CHECK(!scanControls.empty());
  status_ = scanControls[0]->params.status;
  loadRowsBuffer_ = waveStream->deviceArena().allocate<int32_t>(
      bits::roundUp(numRows, kBlockSize));
  loadRows_.deviceResult = loadRowsBuffer_->as<int32_t>();
}

} // namespace facebook::velox::wave
