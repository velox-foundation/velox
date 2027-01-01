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
#include "velox/connectors/paimon/PaimonMergeTreeWriter.h"

#include <algorithm>
#include <numeric>
#include <string_view>

#include <fmt/format.h>

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonChangelogProducer.h"
#include "velox/connectors/paimon/PaimonRowKind.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::connector::paimon {
namespace {

// Sequence number of the rows of the postpone bucket, Paimon Java's
// KeyValue.UNKNOWN_SEQUENCE. The compaction that moves the rows to fixed
// buckets gives them sequence numbers, in the order of their write.
constexpr int64_t kUnknownSequenceNumber{-1};

// Returns the row kind of row 'row' of 'batch', whose column 'channel' holds
// the row kinds.
PaimonRowKind
rowKind(const RowVector& batch, column_index_t channel, vector_size_t row) {
  return static_cast<PaimonRowKind>(
      batch.childAt(channel)->asChecked<FlatVector<int8_t>>()->valueAt(row));
}

// Returns the first DELETE or UPDATE_BEFORE row of 'kinds', which holds
// PaimonRowKind values, or nullopt if it has none.
std::optional<vector_size_t> firstRetract(const DecodedVector& kinds) {
  for (vector_size_t row = 0; row < kinds.size(); ++row) {
    if (isRetract(static_cast<PaimonRowKind>(kinds.valueAt<int8_t>(row)))) {
      return row;
    }
  }
  return std::nullopt;
}

// Returns the channels of the columns 'names' of 'rowType', in order.
std::vector<column_index_t> columnChannels(
    const RowType& rowType,
    const std::vector<std::string>& names) {
  std::vector<column_index_t> channels;
  channels.reserve(names.size());
  for (const auto& name : names) {
    channels.emplace_back(rowType.getChildIdx(name));
  }
  return channels;
}

// Returns the columns of the buffered rows of a table of the columns
// 'rowType': those columns, _SEQUENCE_NUMBER and _VALUE_KIND.
RowTypePtr makeBufferRowType(const RowType& rowType) {
  auto names = rowType.names();
  auto types = rowType.children();
  names.emplace_back(PaimonSpecialFields::kSequenceNumberColumn);
  types.emplace_back(BIGINT());
  names.emplace_back(PaimonSpecialFields::kValueKindColumn);
  types.emplace_back(TINYINT());
  return ROW(std::move(names), std::move(types));
}

// Returns the channels that the buffered rows of the table of 'handle' sort
// by, as Paimon Java's SortBufferWriteBuffer sorts them: the key columns, the
// sequence fields and _SEQUENCE_NUMBER. Leaves out the sequence fields that are
// key or partition columns, whose values are the same in all rows of a key.
std::vector<column_index_t> makeSortChannels(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  const auto& primaryKeyOptions =
      handle.writeOptions().primaryKeyOptions.value();
  const auto& keys = primaryKeyOptions.keys;
  const auto& partitionKeys = handle.partitionKeys();
  const auto contains = [](const std::vector<std::string>& names,
                           const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  auto channels = columnChannels(rowType, keys);
  for (const auto& field : primaryKeyOptions.mergeOptions.sequenceFields) {
    if (!contains(keys, field) && !contains(partitionKeys, field)) {
      channels.emplace_back(rowType.getChildIdx(field));
    }
  }
  channels.emplace_back(rowType.size());
  return channels;
}

// Returns the function that merges the rows of a key of a partial-update or
// aggregation table with 'options', whose buffered rows have the columns
// 'bufferType' and the first 'numColumns' of them are the columns of the
// table. Returns nullptr for deduplicate and first-row tables, which merge no
// columns: they keep one row of a key as it is, the last or the first, which
// finishKey() copies.
std::unique_ptr<PaimonMergeFunction> makeMergeFunction(
    const PaimonTableHandle::MergeOptions& options,
    const RowTypePtr& bufferType,
    column_index_t numColumns) {
  if (options.mergeEngine != PaimonMergeEngine::kPartialUpdate &&
      options.mergeEngine != PaimonMergeEngine::kAggregation) {
    return nullptr;
  }
  std::vector<column_index_t> channels(numColumns);
  std::iota(channels.begin(), channels.end(), 0);
  return PaimonMergeFunction::create(bufferType, channels, options);
}

} // namespace

// static
RowTypePtr PaimonMergeTreeWriter::keyValueType(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  const auto& primaryKeyOptions =
      handle.writeOptions().primaryKeyOptions.value();
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  // In thin mode, the data files leave out the _KEY_<column> copies of the key
  // columns, and readers take the keys from the columns of the table.
  if (!primaryKeyOptions.thinMode) {
    for (const auto& key : primaryKeyOptions.keys) {
      names.emplace_back(
          fmt::format("{}{}", PaimonSpecialFields::kKeyColumnPrefix, key));
      types.emplace_back(rowType.findChild(key));
    }
  }
  names.emplace_back(PaimonSpecialFields::kSequenceNumberColumn);
  types.emplace_back(BIGINT());
  names.emplace_back(PaimonSpecialFields::kValueKindColumn);
  types.emplace_back(TINYINT());
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    names.emplace_back(rowType.nameOf(i));
    types.emplace_back(rowType.childAt(i));
  }
  return ROW(std::move(names), std::move(types));
}

// static
std::vector<PaimonFieldId> PaimonMergeTreeWriter::keyValueFieldIds(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  const auto& primaryKeyOptions =
      handle.writeOptions().primaryKeyOptions.value();
  std::vector<PaimonFieldId> fieldIds;
  if (!primaryKeyOptions.thinMode) {
    for (const auto& key : primaryKeyOptions.keys) {
      fieldIds.push_back(
          {.id = PaimonSpecialFields::keyFieldId(
               handle.fieldIds()[rowType.getChildIdx(key)].id),
           .children = {}});
    }
  }
  fieldIds.push_back(
      {.id = PaimonSpecialFields::kSequenceNumberFieldId, .children = {}});
  fieldIds.push_back(
      {.id = PaimonSpecialFields::kValueKindFieldId, .children = {}});
  fieldIds.insert(
      fieldIds.end(), handle.fieldIds().begin(), handle.fieldIds().end());
  return fieldIds;
}

PaimonMergeTreeWriter::PaimonMergeTreeWriter(
    std::shared_ptr<const PaimonInsertTableHandle> handle,
    int64_t firstSequenceNumber,
    memory::MemoryPool* sortPool,
    memory::MemoryPool* pool,
    tsan_atomic<bool>* nonReclaimableSection,
    const common::PrefixSortConfig& prefixSortConfig,
    const common::SpillConfig* spillConfig,
    CreateFileWriterFn createDataFileWriterFn,
    GetFileBytesFn getDataFileBytesFn,
    std::function<std::unique_ptr<dwio::common::Writer>()>
        createChangelogFileWriterFn,
    GetFileBytesFn getChangelogFileBytesFn,
    exec::SpillStats* spillStats,
    std::shared_ptr<BufferPool> bufferPool,
    std::optional<compact::InlineCompactor::Options> compactionOptions)
    : PaimonRecordWriter(
          std::move(handle),
          std::move(createDataFileWriterFn),
          std::move(getDataFileBytesFn)),
      primaryKeyOptions_(handle_->writeOptions().primaryKeyOptions.value()),
      postpone_(
          handle_->writeOptions().numBuckets ==
          PaimonInsertTableHandle::WriteOptions::kPostponeBucket),
      keyValueType_(keyValueType(*handle_)),
      bufferType_(makeBufferRowType(*handle_->rowType())),
      sequenceNumberChannel_(handle_->rowType()->size()),
      valueKindChannel_(handle_->rowType()->size() + 1),
      primaryKeyChannels_(
          columnChannels(*handle_->rowType(), handle_->primaryKeys())),
      keyChannels_(
          columnChannels(*handle_->rowType(), primaryKeyOptions_.keys)),
      tableRowKindChannel_(
          handle_->writeOptions().rowKindField.has_value()
              ? std::optional<column_index_t>(handle_->rowType()->getChildIdx(
                    *handle_->writeOptions().rowKindField))
              : std::nullopt),
      engineRowKindChannel_(
          handle_->rowKindColumn().has_value()
              ? std::optional<column_index_t>(handle_->rowType()->size())
              : std::nullopt),
      sortChannels_(makeSortChannels(*handle_)),
      sortPool_(sortPool),
      pool_(pool),
      nonReclaimableSection_(nonReclaimableSection),
      prefixSortConfig_(prefixSortConfig),
      spillConfig_(
          primaryKeyOptions_.writeBufferSpillable ? spillConfig : nullptr),
      createChangelogFileWriterFn_(std::move(createChangelogFileWriterFn)),
      getChangelogFileBytesFn_(std::move(getChangelogFileBytesFn)),
      spillStats_(spillStats),
      bufferPool_(postpone_ ? nullptr : std::move(bufferPool)),
      mergeFunction_(makeMergeFunction(
          primaryKeyOptions_.mergeOptions,
          bufferType_,
          handle_->rowType()->size())),
      compactor_(
          compactionOptions.has_value()
              ? std::make_unique<compact::InlineCompactor>(
                    *handle_,
                    std::move(*compactionOptions),
                    [this](
                        const RowVectorPtr& rows,
                        const DataFileCallback& onClose) {
                      writeDataFile(toDataFileRows(*rows), onClose);
                    },
                    [this]() { closeDataFile(); })
              : nullptr),
      nextSequenceNumber_(firstSequenceNumber) {
  VELOX_CHECK_NOT_NULL(sortPool_);
  VELOX_CHECK_NOT_NULL(pool_);
  VELOX_CHECK_NOT_NULL(nonReclaimableSection_);
  if (spillConfig_ != nullptr) {
    VELOX_CHECK_NOT_NULL(spillStats_);
  }
  if (primaryKeyOptions_.changelogProducer == PaimonChangelogProducer::kInput) {
    VELOX_CHECK_NOT_NULL(createChangelogFileWriterFn_);
    VELOX_CHECK_NOT_NULL(getChangelogFileBytesFn_);
  }
  if (postpone_) {
    VELOX_CHECK_EQ(
        primaryKeyOptions_.changelogProducer,
        PaimonChangelogProducer::kNone,
        "Paimon writer of the postpone bucket must not write changelog files");
    VELOX_CHECK_NULL(
        compactor_, "Paimon writer of the postpone bucket must not compact it");
  }
  if (sortPool_->parent() != nullptr &&
      sortPool_->parent()->reclaimer() != nullptr) {
    sortPool_->setReclaimer(MemoryReclaimer::create(this));
  }
  if (!postpone_) {
    VELOX_CHECK_NOT_NULL(bufferPool_);
    bufferPool_->add(this);
  }
  setState(State::kRunning);
}

PaimonMergeTreeWriter::~PaimonMergeTreeWriter() {
  // A write that failed to merge the rows of a key left batches of the buffer
  // in 'keyRows_'.
  keyRows_.clear();
  output_.reset();
  if (bufferPool_ != nullptr) {
    bufferPool_->remove(this);
  }
  sortBuffer_.reset();
  sortPool_->release();
}

void PaimonMergeTreeWriter::BufferPool::add(PaimonMergeTreeWriter* writer) {
  writers_.push_back(writer);
}

void PaimonMergeTreeWriter::BufferPool::remove(PaimonMergeTreeWriter* writer) {
  std::erase(writers_, writer);
}

void PaimonMergeTreeWriter::BufferPool::reserve(PaimonMergeTreeWriter* writer) {
  const auto usedBytes = [&]() {
    uint64_t bytes{0};
    for (const auto* other : writers_) {
      bytes += other->bufferedBytes();
    }
    return bytes;
  };
  if (usedBytes() < static_cast<uint64_t>(capacity_)) {
    return;
  }
  // Paimon Java preempts the writer with the most buffered rows each time the
  // pool runs out of memory, but never the writer that asks for memory.
  std::vector<PaimonMergeTreeWriter*> others;
  for (auto* other : writers_) {
    if (other != writer) {
      others.push_back(other);
    }
  }
  std::stable_sort(
      others.begin(), others.end(), [](const auto* lhs, const auto* rhs) {
        return lhs->bufferedBytes() > rhs->bufferedBytes();
      });
  for (auto* other : others) {
    if (usedBytes() < static_cast<uint64_t>(capacity_) ||
        other->bufferedBytes() == 0) {
      break;
    }
    other->freeBufferMemory();
  }
  if (usedBytes() >= static_cast<uint64_t>(capacity_)) {
    writer->freeBufferMemory();
  }
}

uint64_t PaimonMergeTreeWriter::bufferedBytes() const {
  return sortPool_->usedBytes();
}

void PaimonMergeTreeWriter::freeBufferMemory() {
  if (sortBuffer_ == nullptr) {
    return;
  }
  // Writes of the rows of another writer happen within a write of the writer
  // that buffers, whose memory the arbitrator may not reclaim meanwhile, and
  // nor this writer's.
  memory::NonReclaimableSectionGuard guard(nonReclaimableSection_);
  // Spills without waiting for memory reclaim, as Paimon Java's writers do. The
  // spilled rows still merge with later rows of their keys, while rows in data
  // files merge only in compactions and reads.
  if (spillConfig_ != nullptr &&
      spilledBytes() <
          static_cast<uint64_t>(primaryKeyOptions_.writeBufferMaxDiskSize)) {
    spillBuffer();
    return;
  }
  writeBuffer();
  compact();
}

void PaimonMergeTreeWriter::write(const VectorPtr& data) {
  checkRunning();
  const auto& input = *data->asChecked<RowVector>();
  const auto numRows = input.size();
  if (numRows == 0) {
    return;
  }
  const auto& rowType = *handle_->rowType();
  for (const auto channel : primaryKeyChannels_) {
    decoded_.decode(*input.childAt(channel));
    if (!decoded_.mayHaveNulls()) {
      continue;
    }
    for (vector_size_t row = 0; row < numRows; ++row) {
      VELOX_USER_CHECK(
          !decoded_.isNullAt(row),
          "Paimon primary key column must not be null: {}",
          rowType.nameOf(channel));
    }
  }

  auto kinds =
      BaseVector::create<FlatVector<int8_t>>(TINYINT(), numRows, pool_);
  // The kind of a row comes from the first of these that the write has: the
  // table column of the 'rowkind.field' option, which holds a short string such
  // as "+I", or the row kind column that the engine adds to the input, which
  // holds a PaimonRowKind value. Otherwise, the row is an insert. Same as
  // Paimon Java's RowKindGenerator.getRowKind(), whose rows carry their kinds.
  if (tableRowKindChannel_.has_value()) {
    decoded_.decode(*input.childAt(*tableRowKindChannel_));
    for (vector_size_t row = 0; row < numRows; ++row) {
      VELOX_USER_CHECK(
          !decoded_.isNullAt(row),
          "Paimon row kind column must not be null: {}",
          rowType.nameOf(*tableRowKindChannel_));
      const auto value = decoded_.valueAt<StringView>(row);
      kinds->set(
          row,
          static_cast<int8_t>(paimonRowKindFromShortString(
              std::string_view(value.data(), value.size()))));
    }
  } else if (engineRowKindChannel_.has_value()) {
    decoded_.decode(*input.childAt(*engineRowKindChannel_));
    const auto& name = handle_->rowKindColumn().value();
    for (vector_size_t row = 0; row < numRows; ++row) {
      VELOX_USER_CHECK(
          !decoded_.isNullAt(row),
          "Paimon row kind column must not be null: {}",
          name);
      const auto value = decoded_.valueAt<int8_t>(row);
      VELOX_USER_CHECK_GE(
          value, 0, "Paimon row kind must be from 0 to 3: {}", name);
      VELOX_USER_CHECK_LE(
          value, 3, "Paimon row kind must be from 0 to 3: {}", name);
      kinds->set(row, value);
    }
  } else {
    for (vector_size_t row = 0; row < numRows; ++row) {
      kinds->set(row, static_cast<int8_t>(PaimonRowKind::kInsert));
    }
  }

  // Paimon Java drops the rows that the table ignores before they take
  // sequence numbers.
  const bool ignoreDelete = handle_->writeOptions().ignoreDelete;
  const bool ignoreUpdateBefore =
      ignoreDelete || handle_->writeOptions().ignoreUpdateBefore;
  vector_size_t numKeptRows{numRows};
  if (ignoreUpdateBefore) {
    const auto numBytes = numRows * sizeof(vector_size_t);
    if (keptRows_ == nullptr || !keptRows_->isMutable() ||
        keptRows_->capacity() < numBytes) {
      keptRows_ = allocateIndices(numRows, pool_);
    }
    keptRows_->setSize(numBytes);
    auto* rawKeptRows = keptRows_->asMutable<vector_size_t>();
    numKeptRows = 0;
    for (vector_size_t row = 0; row < numRows; ++row) {
      const auto kind = static_cast<PaimonRowKind>(kinds->valueAt(row));
      if ((kind == PaimonRowKind::kDelete && ignoreDelete) ||
          kind == PaimonRowKind::kUpdateBefore) {
        continue;
      }
      rawKeptRows[numKeptRows++] = row;
    }
    if (numKeptRows == 0) {
      return;
    }
  }
  // Returns 'column' with the rows that the table keeps.
  const auto keep = [&](const VectorPtr& column) -> VectorPtr {
    if (numKeptRows == numRows) {
      return column;
    }
    return BaseVector::wrapInDictionary(
        nullptr, keptRows_, numKeptRows, column);
  };

  auto sequenceNumbers =
      BaseVector::create<FlatVector<int64_t>>(BIGINT(), numKeptRows, pool_);
  for (vector_size_t row = 0; row < numKeptRows; ++row) {
    sequenceNumbers->set(
        row, postpone_ ? kUnknownSequenceNumber : nextSequenceNumber_ + row);
  }
  nextSequenceNumber_ += numKeptRows;
  std::vector<VectorPtr> columns;
  columns.reserve(bufferType_->size());
  for (column_index_t channel = 0; channel < rowType.size(); ++channel) {
    columns.emplace_back(keep(input.childAt(channel)));
  }
  columns.emplace_back(std::move(sequenceNumbers));
  columns.emplace_back(keep(kinds));
  auto rows = std::make_shared<RowVector>(
      pool_, bufferType_, nullptr, numKeptRows, std::move(columns));
  if (postpone_) {
    checkRetractsMergeable(*rows);
    writeDataFile(
        toDataFileRows(*rows), [this](PaimonCommitMessage::DataFile file) {
          addNewFile(std::move(file));
        });
    return;
  }
  ensureSortBuffer().addInput(std::move(rows));
  bufferPool_->reserve(this);
}

exec::ExternalSorter& PaimonMergeTreeWriter::ensureSortBuffer() {
  if (sortBuffer_ == nullptr) {
    // Nulls come first in either order, as in Paimon Java.
    std::vector<CompareFlags> compareFlags(
        sortChannels_.size(),
        CompareFlags{.nullsFirst = true, .ascending = true});
    // The sequence fields are between the key columns and _SEQUENCE_NUMBER.
    for (auto i = keyChannels_.size(); i + 1 < sortChannels_.size(); ++i) {
      compareFlags[i].ascending =
          primaryKeyOptions_.mergeOptions.sequenceFieldsAscending;
    }
    sortBuffer_ = std::make_unique<exec::ExternalSorter>(
        bufferType_,
        sortChannels_,
        compareFlags,
        sortPool_,
        nonReclaimableSection_,
        prefixSortConfig_,
        spillConfig_,
        spillStats_);
    if (spillConfig_ != nullptr) {
      lastSpilledBytes_ = spillStats_->spilledBytes;
    }
  }
  return *sortBuffer_;
}

uint64_t PaimonMergeTreeWriter::spilledBytes() const {
  return spillStats_->spilledBytes - lastSpilledBytes_;
}

void PaimonMergeTreeWriter::spillBuffer() {
  sortBuffer_->spill();
  sortPool_->release();
}

void PaimonMergeTreeWriter::flush() {
  checkRunning();
  writeBuffer();
  compact();
}

bool PaimonMergeTreeWriter::finish() {
  // The sink calls finish() on every writer again after it yields between them.
  if (isFinishing()) {
    return true;
  }
  setState(State::kFinishing);
  writeBuffer();
  closeDataFile();
  if (compactor_ != nullptr) {
    compactIncrement_ = compactor_->finish();
  }
  return true;
}

void PaimonMergeTreeWriter::writeBuffer() {
  if (sortBuffer_ == nullptr) {
    return;
  }
  sortBuffer_->noMoreInput();
  for (auto batch = sortBuffer_->getOutput(batchSize_); batch != nullptr;
       batch = sortBuffer_->getOutput(batchSize_)) {
    if (primaryKeyOptions_.changelogProducer ==
        PaimonChangelogProducer::kInput) {
      writeChangelog(*batch);
    }
    for (vector_size_t row = 0; row < batch->size(); ++row) {
      if (!keyRows_.empty() && !sameKey(keyRows_.back(), *batch, row)) {
        finishKey();
      }
      keyRows_.push_back({.batch = batch, .row = row});
    }
  }
  finishKey();
  writeOutput();
  // Each write of the buffered rows goes to data and changelog files of its
  // own.
  closeChangelogFile();
  closeDataFile();
  sortBuffer_.reset();
  sortPool_->release();
}

bool PaimonMergeTreeWriter::sameKey(
    const KeyRow& keyRow,
    const RowVector& batch,
    vector_size_t row) const {
  for (const auto channel : keyChannels_) {
    if (!batch.childAt(channel)->equalValueAt(
            keyRow.batch->childAt(channel).get(), row, keyRow.row)) {
      return false;
    }
  }
  return true;
}

void PaimonMergeTreeWriter::finishKey() {
  if (keyRows_.empty()) {
    return;
  }
  if (output_ == nullptr) {
    output_ = BaseVector::create<RowVector>(bufferType_, batchSize_, pool_);
  }
  if (keyRows_.size() == 1) {
    // Paimon Java's ReducerMergeFunctionWrapper keeps the row of a key with
    // one row as it is.
    copyRow(keyRows_.front());
  } else if (mergeFunction_ != nullptr) {
    mergeFunction_->reset();
    for (const auto& keyRow : keyRows_) {
      mergeFunction_->add(
          *keyRow.batch,
          keyRow.row,
          rowKind(*keyRow.batch, valueKindChannel_, keyRow.row));
    }
    mergeFunction_->write(numOutputRows_, *output_);
    // The merged row takes the sequence number of the last row it merges.
    const auto& lastRow = keyRows_.back();
    output_->childAt(sequenceNumberChannel_)
        ->copy(
            lastRow.batch->childAt(sequenceNumberChannel_).get(),
            numOutputRows_,
            lastRow.row,
            1);
    output_->childAt(valueKindChannel_)
        ->asChecked<FlatVector<int8_t>>()
        ->set(
            numOutputRows_, static_cast<int8_t>(mergeFunction_->resultKind()));
    ++numOutputRows_;
  } else if (
      primaryKeyOptions_.mergeOptions.mergeEngine ==
      PaimonMergeEngine::kFirstRow) {
    for (const auto& keyRow : keyRows_) {
      VELOX_USER_CHECK(
          !isRetract(rowKind(*keyRow.batch, valueKindChannel_, keyRow.row)),
          "Paimon first-row table cannot merge a DELETE or UPDATE_BEFORE row "
          "unless 'ignore-delete' is true");
    }
    copyRow(keyRows_.front());
  } else {
    copyRow(keyRows_.back());
  }
  keyRows_.clear();
  if (numOutputRows_ == batchSize_) {
    writeOutput();
  }
}

void PaimonMergeTreeWriter::copyRow(const KeyRow& keyRow) {
  output_->copy(keyRow.batch.get(), numOutputRows_, keyRow.row, 1);
  ++numOutputRows_;
}

RowVectorPtr PaimonMergeTreeWriter::toDataFileRows(
    const RowVector& rows) const {
  // A data file has the key columns twice unless thin mode drops the first:
  // as _KEY_ columns and as columns of the table.
  std::vector<VectorPtr> columns;
  columns.reserve(keyValueType_->size());
  if (!primaryKeyOptions_.thinMode) {
    for (const auto channel : keyChannels_) {
      columns.emplace_back(rows.childAt(channel));
    }
  }
  columns.emplace_back(rows.childAt(sequenceNumberChannel_));
  columns.emplace_back(rows.childAt(valueKindChannel_));
  for (column_index_t i = 0; i < sequenceNumberChannel_; ++i) {
    columns.emplace_back(rows.childAt(i));
  }
  return std::make_shared<RowVector>(
      pool_, keyValueType_, nullptr, rows.size(), std::move(columns));
}

void PaimonMergeTreeWriter::checkRetractsMergeable(const RowVector& rows) {
  if (retractChecked_) {
    return;
  }
  decoded_.decode(*rows.childAt(valueKindChannel_));
  const auto row = firstRetract(decoded_);
  if (!row.has_value()) {
    return;
  }
  VELOX_USER_CHECK_NE(
      primaryKeyOptions_.mergeOptions.mergeEngine,
      PaimonMergeEngine::kFirstRow,
      "Paimon first-row table cannot merge a DELETE or UPDATE_BEFORE row "
      "unless 'ignore-delete' is true");
  if (mergeFunction_ != nullptr) {
    // Only the merge function knows whether a partial-update or aggregation
    // table can merge the row. For example, the aggregate function 'sum' can
    // retract a value, but 'max' cannot. So merges the row alone, which fails
    // if the table cannot merge it, and drops the result.
    mergeFunction_->reset();
    mergeFunction_->add(
        rows, *row, static_cast<PaimonRowKind>(decoded_.valueAt<int8_t>(*row)));
    mergeFunction_->reset();
  }
  retractChecked_ = true;
}

void PaimonMergeTreeWriter::writeOutput() {
  if (numOutputRows_ == 0) {
    return;
  }
  for (const auto& column : output_->children()) {
    column->resize(numOutputRows_);
  }
  output_->resize(numOutputRows_);
  const auto rows = std::move(output_);
  numOutputRows_ = 0;
  writeDataFile(
      toDataFileRows(*rows), [this](PaimonCommitMessage::DataFile file) {
        addNewFile(std::move(file));
      });
}

void PaimonMergeTreeWriter::addNewFile(PaimonCommitMessage::DataFile file) {
  if (compactor_ != nullptr) {
    compactor_->addNewFile(file);
  }
  // Lists the file even if a compaction rewrites it later. The file stays on
  // disk then: the append snapshot of the write adds it, and the compact
  // snapshot after it removes it. Compactions only delete files that an earlier
  // compaction of the write added, which are never in 'dataFiles_'.
  dataFiles_.emplace_back(std::move(file));
}

void PaimonMergeTreeWriter::compact() {
  if (compactor_ == nullptr) {
    return;
  }
  // Compactions write their files with 'dataFileWriter_', between writes of the
  // buffered rows, which close theirs.
  VELOX_CHECK_NULL(dataFileWriter_);
  compactor_->compact();
}

void PaimonMergeTreeWriter::writeChangelog(const RowVector& batch) {
  if (changelogFileWriter_ == nullptr) {
    changelogFileWriter_ = createChangelogFileWriterFn_();
  }
  changelogFileWriter_->write(toDataFileRows(batch));
  if (getChangelogFileBytesFn_() >= targetFileSize_) {
    closeChangelogFile();
  }
}

void PaimonMergeTreeWriter::closeChangelogFile() {
  if (changelogFileWriter_ == nullptr) {
    return;
  }
  changelogFileWriter_->close();
  mergeRuntimeStats(changelogFileWriter_->runtimeStats(), closedFileStats_);
  changelogFileWriter_.reset();
}

std::unique_ptr<dwio::common::FileMetadata> PaimonMergeTreeWriter::close() {
  VELOX_CHECK(isFinishing());
  setState(State::kClosed);
  VELOX_CHECK_NULL(sortBuffer_);
  VELOX_CHECK_NULL(dataFileWriter_);
  VELOX_CHECK_NULL(changelogFileWriter_);
  return nullptr;
}

void PaimonMergeTreeWriter::abort() {
  PaimonRecordWriter::abort();
  keyRows_.clear();
  output_.reset();
  sortBuffer_.reset();
  sortPool_->release();
  if (changelogFileWriter_ != nullptr) {
    changelogFileWriter_->abort();
    changelogFileWriter_.reset();
  }
}

folly::F14FastMap<std::string, RuntimeMetric>
PaimonMergeTreeWriter::runtimeStats() const {
  auto stats = PaimonRecordWriter::runtimeStats();
  if (changelogFileWriter_ != nullptr) {
    mergeRuntimeStats(changelogFileWriter_->runtimeStats(), stats);
  }
  return stats;
}

// static
std::unique_ptr<memory::MemoryReclaimer>
PaimonMergeTreeWriter::MemoryReclaimer::create(PaimonMergeTreeWriter* writer) {
  return std::unique_ptr<memory::MemoryReclaimer>(new MemoryReclaimer(writer));
}

bool PaimonMergeTreeWriter::MemoryReclaimer::reclaimableBytes(
    const memory::MemoryPool& pool,
    uint64_t& reclaimableBytes) const {
  VELOX_CHECK_EQ(pool.name(), writer_->sortPool_->name());
  reclaimableBytes = 0;
  if (writer_->spillConfig_ == nullptr) {
    return false;
  }
  reclaimableBytes = pool.usedBytes();
  return true;
}

uint64_t PaimonMergeTreeWriter::MemoryReclaimer::reclaim(
    memory::MemoryPool* pool,
    uint64_t /*targetBytes*/,
    uint64_t /*maxWaitMs*/,
    memory::MemoryReclaimer::Stats& stats) {
  VELOX_CHECK_EQ(pool->name(), writer_->sortPool_->name());
  if (writer_->spillConfig_ == nullptr || writer_->sortBuffer_ == nullptr) {
    return 0;
  }
  // The sink marks calls to the writer as non-reclaimable, except where the
  // buffer reserves memory.
  if (*writer_->nonReclaimableSection_) {
    ++stats.numNonReclaimableAttempts;
    return 0;
  }
  return memory::MemoryReclaimer::run(
      [&]() {
        int64_t reclaimedBytes{0};
        {
          memory::ScopedReclaimedBytesRecorder recorder(pool, &reclaimedBytes);
          writer_->spillBuffer();
        }
        return reclaimedBytes;
      },
      stats);
}

} // namespace facebook::velox::connector::paimon
