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

#include "velox/dwio/nimble/writer/KeyPackFieldWriter.h"

#include <span>

#include "velox/common/base/Nulls.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/encodings/KeyPackCodecRegistry.h"
#include "velox/dwio/nimble/writer/FieldWriterInternal.h"
#include "velox/dwio/nimble/writer/VectorAdapters.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::nimble::detail {

KeyPackGroupEncoder::KeyPackGroupEncoder(FieldWriterContext& context)
    : context_{context},
      codecProvider_{
          keypack::requireKeyPackCodecProvider("write KeyPack columns")},
      choice_{codecProvider_.newGroupChoice()} {}

// Writes an ARRAY(ARRAY(BIGINT)) node, or an ARRAY(BIGINT) id-list node, as an
// KeyPack. Row nulls go to the node's nulls stream. The stripe's present rows
// are buffered and coded with the build's KeyPackCodecProvider when the
// writer materializes the codec stream at stripe flush. Id lists are coded as
// key packs whose events each hold one id.
class KeyPackFieldWriter : public FieldWriter, public PreEncodedStreamSource {
 public:
  KeyPackFieldWriter(
      FieldWriterContext& context,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& type)
      : FieldWriter{context, context.schemaBuilder().createKeyPackTypeBuilder()},
        type_{checkedKeyPackType(type->type())},
        idList_{type_->childAt(0)->kind() == velox::TypeKind::BIGINT},
        nodeId_{type->id()},
        nullsStream_{context_.createNullsStreamData(
            typeBuilder_->asKeyPack().nullsDescriptor(),
            type->id())},
        codecStream_{context_.createPreEncodedStreamData(
            typeBuilder_->asKeyPack().codecDescriptor(),
            type->id(),
            *this)},
        rowStatistics_{context.getStatsCollector(type->id())},
        eventStatistics_{
            idList_ ? nullptr
                    : context.getStatsCollector(type->childAt(0)->id())},
        valueStatistics_{context.getStatsCollector(
            idList_ ? type->childAt(0)->id()
                    : type->childAt(0)->childAt(0)->id())},
        rows_{newRows()},
        codecProvider_{
            keypack::requireKeyPackCodecProvider("write KeyPack columns")},
        codecChoice_{codecProvider_.newCodecChoice()} {
    typeBuilder_->asKeyPack().setIdList(idList_);
  }

  void write(const velox::VectorPtr& vector, const OrderedRanges& ranges)
      override {
    const auto size = ranges.size();
    auto decodingContext = context_.decodingContext();
    auto& decoded = decodingContext.decode(vector, ranges);
    nullsStream_.ensureAdditionalNullsCapacity(decoded.mayHaveNulls(), size);
    const auto firstNewRow = rows_->size();
    std::vector<velox::BaseVector::CopyRange> copyRanges;
    velox::vector_size_t target = firstNewRow;
    const auto nonNullCount = iterateNonNullIndices<true>(
        ranges,
        nullsStream_.mutableNonNulls(),
        DecodedAdapter<>{decoded},
        [&](auto offset) {
          if (!copyRanges.empty() &&
              copyRanges.back().sourceIndex + copyRanges.back().count ==
                  offset) {
            ++copyRanges.back().count;
          } else {
            copyRanges.push_back({offset, target, 1});
          }
          ++target;
        });
    if (nonNullCount > 0) {
      rows_->resize(target);
      rows_->copyRanges(vector.get(), copyRanges);
    }
    numRows_ += size;
    collectStatistics(firstNewRow, size - nonNullCount, size);
  }

  void reset() override {
    nullsStream_.reset();
    codecStream_.reset();
  }

  // Joins cross-feature group 'group' as flat-map key 'key'.
  uint32_t nodeId() const {
    return nodeId_;
  }

  void joinGroup(KeyPackGroupEncoder& group, std::string key) {
    NIMBLE_USER_CHECK(
        !idList_, "KeyPack key groups do not support id lists: {}", key);
    group.addMember(std::move(key), *this);
    group_ = &group;
  }

  // Returns the stripe's present rows.
  const velox::ArrayVector& rows() const {
    return *rows_;
  }

  // Returns whether the stripe has any row, null or not.
  bool hasRows() const {
    return numRows_ > 0;
  }

  std::string encode() override {
    if (numRows_ == 0) {
      return {};
    }
    auto container = encodeRows();
    context_.recordKeyPackWritten();
    return container;
  }

  uint32_t rowCount() const override {
    return rows_->size();
  }

  uint64_t memoryUsed() const override {
    if (idList_) {
      return rows_->size() * 2 * sizeof(velox::vector_size_t) +
          rows_->elements()->size() * sizeof(int64_t);
    }
    const auto& events = *rows_->elements()->asUnchecked<velox::ArrayVector>();
    return (rows_->size() + events.size()) * 2 * sizeof(velox::vector_size_t) +
        events.elements()->size() * sizeof(int64_t);
  }

  void discard() override {
    rows_ = newRows();
    numRows_ = 0;
  }

 private:
  static const velox::TypePtr& checkedKeyPackType(const velox::TypePtr& type) {
    const bool isArray = type->kind() == velox::TypeKind::ARRAY;
    const bool isIdList =
        isArray && type->childAt(0)->kind() == velox::TypeKind::BIGINT;
    const bool isKeyPack = isArray &&
        type->childAt(0)->kind() == velox::TypeKind::ARRAY &&
        type->childAt(0)->childAt(0)->kind() == velox::TypeKind::BIGINT;
    NIMBLE_USER_CHECK(
        isKeyPack || isIdList,
        "KeyPack columns must have type ARRAY(ARRAY(BIGINT)) or ARRAY(BIGINT): {}",
        type->toString());
    return type;
  }

  // Codes the stripe's present rows: through the cross-feature group when the
  // key has one, otherwise on their own with the codec chosen on earlier
  // stripes.
  std::string encodeRows() {
    if (group_ != nullptr) {
      return group_->encode(*this);
    }
    const auto& options = context_.keyPackEncodeOptions(nodeId_);
    auto& pool = *context_.bufferMemoryPool();
    return idList_
        ? codecProvider_.encodeIds(*rows_, options, pool, *codecChoice_)
        : codecProvider_.encode(*rows_, options, pool, *codecChoice_);
  }

  // Counts the rows and ids of an ARRAY(BIGINT) id-list column, from the rows
  // appended at 'firstNewRow'.
  void collectIdListStatistics(velox::vector_size_t firstNewRow);

  std::shared_ptr<velox::ArrayVector> newRows() const {
    return std::static_pointer_cast<velox::ArrayVector>(
        velox::BaseVector::create(type_, 0, context_.bufferMemoryPool().get()));
  }

  // Counts rows, events and values like the writers of an
  // ARRAY(ARRAY(BIGINT)) column, from the rows appended at 'firstNewRow'.
  void collectStatistics(
      velox::vector_size_t firstNewRow,
      uint64_t nullCount,
      uint64_t valueCount);

  const velox::TypePtr type_;
  // Whether the rows are ARRAY(BIGINT) id lists.
  const bool idList_;
  // Selects the codec options: white-box in white-box columns.
  const uint32_t nodeId_;
  NullsStreamData& nullsStream_;
  PreEncodedStreamData& codecStream_;
  StatisticsCollector* const rowStatistics_;
  StatisticsCollector* const eventStatistics_;
  StatisticsCollector* const valueStatistics_;
  // The stripe's present rows. A flat vector, so each write appends its
  // events and values at the end.
  std::shared_ptr<velox::ArrayVector> rows_;
  // Codes the stripe's rows.
  const keypack::KeyPackCodecProvider& codecProvider_;
  // The stripe's rows, null or not.
  uint64_t numRows_{0};
  // The cross-feature group of this flat-map key, if any.
  KeyPackGroupEncoder* group_{nullptr};
  // The codec chosen on earlier stripes, reused by later ones. Kept across
  // stripes; only the encoding thread of this stream uses it. Opaque to the
  // writer: the codec provider creates and updates it.
  const std::shared_ptr<keypack::KeyPackCodecChoice> codecChoice_;
};

void KeyPackFieldWriter::collectStatistics(
    velox::vector_size_t firstNewRow,
    uint64_t nullCount,
    uint64_t valueCount) {
  if (rowStatistics_ == nullptr) {
    return;
  }
  rowStatistics_->addCounts(valueCount, nullCount);
  rowStatistics_->addLogicalSize(nullCount);
  if (idList_) {
    collectIdListStatistics(firstNewRow);
    return;
  }
  const auto& events = *rows_->elements()->asUnchecked<velox::ArrayVector>();
  const auto& values =
      *events.elements()->asUnchecked<velox::FlatVector<int64_t>>();
  velox::vector_size_t firstEvent = events.size();
  if (firstNewRow < rows_->size()) {
    firstEvent = rows_->offsetAt(firstNewRow);
  }
  velox::vector_size_t firstValue = values.size();
  if (firstEvent < events.size()) {
    firstValue = events.offsetAt(firstEvent);
  }
  const uint64_t eventNulls = events.rawNulls() == nullptr
      ? 0
      : velox::bits::countNulls(events.rawNulls(), firstEvent, events.size());
  eventStatistics_->addCounts(events.size() - firstEvent, eventNulls);
  eventStatistics_->addLogicalSize(eventNulls);
  const uint64_t valueNulls = values.rawNulls() == nullptr
      ? 0
      : velox::bits::countNulls(values.rawNulls(), firstValue, values.size());
  valueStatistics_->addCounts(values.size() - firstValue, valueNulls);
  valueStatistics_->addLogicalSize(valueNulls);
  std::vector<int64_t> nonNullValues;
  nonNullValues.reserve(values.size() - firstValue - valueNulls);
  for (auto i = firstValue; i < values.size(); ++i) {
    if (!values.isNullAt(i)) {
      nonNullValues.push_back(values.valueAt(i));
    }
  }
  if (nonNullValues.empty()) {
    return;
  }
  const auto addValues = [&](StatisticsCollector* collector) {
    collectScalarTypeStats<velox::TypeKind::BIGINT>(
        collector, std::span<int64_t>(nonNullValues));
  };
  if (valueStatistics_->shared()) {
    valueStatistics_->as<SharedStatisticsCollector>()->updateBaseCollector(
        addValues);
  } else {
    addValues(valueStatistics_);
  }
}

void KeyPackFieldWriter::collectIdListStatistics(
    velox::vector_size_t firstNewRow) {
  const auto& ids =
      *rows_->elements()->asUnchecked<velox::FlatVector<int64_t>>();
  velox::vector_size_t firstId = ids.size();
  if (firstNewRow < rows_->size()) {
    firstId = rows_->offsetAt(firstNewRow);
  }
  const uint64_t idNulls = ids.rawNulls() == nullptr
      ? 0
      : velox::bits::countNulls(ids.rawNulls(), firstId, ids.size());
  valueStatistics_->addCounts(ids.size() - firstId, idNulls);
  valueStatistics_->addLogicalSize(idNulls);
  std::vector<int64_t> nonNullIds;
  nonNullIds.reserve(ids.size() - firstId - idNulls);
  for (auto i = firstId; i < ids.size(); ++i) {
    if (!ids.isNullAt(i)) {
      nonNullIds.push_back(ids.valueAt(i));
    }
  }
  if (nonNullIds.empty()) {
    return;
  }
  const auto addIds = [&](StatisticsCollector* collector) {
    collectScalarTypeStats<velox::TypeKind::BIGINT>(
        collector, std::span<int64_t>(nonNullIds));
  };
  if (valueStatistics_->shared()) {
    valueStatistics_->as<SharedStatisticsCollector>()->updateBaseCollector(
        addIds);
  } else {
    addIds(valueStatistics_);
  }
}

void KeyPackGroupEncoder::addMember(
    std::string key,
    KeyPackFieldWriter& writer) {
  std::scoped_lock lock{mutex_};
  members_.push_back({std::move(key), &writer});
}

std::string KeyPackGroupEncoder::encode(const KeyPackFieldWriter& writer) {
  std::scoped_lock lock{mutex_};
  if (!encoded_) {
    std::vector<const velox::ArrayVector*> rows;
    std::vector<std::string> keys;
    std::vector<const KeyPackFieldWriter*> writers;
    for (const auto& member : members_) {
      if (member.writer->hasRows()) {
        rows.push_back(&member.writer->rows());
        keys.push_back(member.key);
        writers.push_back(member.writer);
      }
    }
    auto containers = codecProvider_.encodeGroup(
        rows,
        keys,
        context_.keyPackEncodeOptions(writer.nodeId()),
        *context_.bufferMemoryPool(),
        *choice_);
    NIMBLE_CHECK_EQ(containers.size(), writers.size());
    for (size_t i = 0; i < writers.size(); ++i) {
      containers_.emplace(writers[i], std::move(containers[i]));
    }
    encoded_ = true;
  }
  auto it = containers_.find(&writer);
  NIMBLE_CHECK(
      it != containers_.end(), "KeyPack group member has no container.");
  return std::move(it->second);
}

void KeyPackGroupEncoder::reset() {
  std::scoped_lock lock{mutex_};
  containers_.clear();
  encoded_ = false;
}

void joinKeyPackGroup(
    FieldWriter& valueField,
    std::string_view key,
    const folly::F14FastMap<std::string, KeyPackGroupEncoder*>& groupOfKey) {
  auto it = groupOfKey.find(std::string(key));
  if (it == groupOfKey.end()) {
    return;
  }
  auto* keyPack = dynamic_cast<KeyPackFieldWriter*>(&valueField);
  NIMBLE_CHECK_NOT_NULL(keyPack, "KeyPack group key must be an KeyPack.");
  keyPack->joinGroup(*it->second, std::string(key));
}

std::unique_ptr<FieldWriter> createKeyPackFieldWriter(
    FieldWriterContext& context,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& type) {
  return std::make_unique<KeyPackFieldWriter>(context, type);
}

} // namespace facebook::nimble::detail
