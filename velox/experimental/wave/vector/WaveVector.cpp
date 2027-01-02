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

#include "velox/experimental/wave/vector/WaveVector.h"

#include <algorithm>
#include <atomic>

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/Gather.h"
#include "velox/experimental/wave/common/StringView.h"
#include "velox/experimental/wave/vector/Compact.h"
#include "velox/experimental/wave/vector/ToVelox.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/VectorTypeUtils.h"

namespace facebook::velox::wave {

static_assert(sizeof(StringView) == sizeof(velox::StringView));

template <TypeKind Kind>
static int32_t kindSize() {
  return sizeof(typename KindToFlatVector<Kind>::WrapperType);
}

int32_t waveTypeKindSize(WaveTypeKind waveKind) {
  TypeKind kind = static_cast<TypeKind>(waveKind);
  if (is_string_kind(kind)) {
    return sizeof(StringView);
  }
  if (kind == TypeKind::UNKNOWN) {
    return sizeof(UnknownValue);
  }

  return VELOX_DYNAMIC_TYPE_DISPATCH(kindSize, kind);
}

WaveVector::WaveVector(
    const TypePtr& type,
    GpuArena& arena,
    std::vector<std::unique_ptr<WaveVector>> children,
    bool notNull)
    : type_(type),
      kind_(type_->kind()),
      arena_(&arena),
      children_(std::move(children)) {
  encoding_ = encodingOf(kind_);
  VELOX_CHECK(
      encoding_ != VectorEncoding::Simple::FLAT,
      "Vector with children must be a ROW, ARRAY or MAP: {}",
      kind_);
  if (!children_.empty()) {
    size_ = children_[0]->size();
  }
}

// static
VectorEncoding::Simple WaveVector::encodingOf(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ROW:
      return VectorEncoding::Simple::ROW;
    case TypeKind::ARRAY:
      return VectorEncoding::Simple::ARRAY;
    case TypeKind::MAP:
      return VectorEncoding::Simple::MAP;
    default:
      return VectorEncoding::Simple::FLAT;
  }
}

void WaveVector::resize(
    vector_size_t size,
    bool nullable,
    WaveBufferPtr* backing,
    int64_t* backingOffset) {
  VELOX_CHECK_GE(size, 0);
  auto capacity = values_ ? values_->capacity() : 0;
  size_ = size;

  // Round to next block. A cardinality expanding plan can produce up to full
  // block for a partial block.
  size = bits::roundUp(size, kBlockSize);
  int32_t bytesNeeded = backingSize(type_, size, nullable);
  // A buffer that something else still references, e.g. a Velox vector of an
  // earlier batch, gets no new contents: that would change the other holder.
  if (bytesNeeded > capacity ||
      (values_ != nullptr && values_->referenceCount() > 1)) {
    if (backing) {
      values_ = WaveBufferView<WaveBufferPtr>::create(
          (*backing)->as<uint8_t>() + *backingOffset, bytesNeeded, *backing);
      *backingOffset += bytesNeeded;
    } else {
      values_ = arena_->allocateBytes(bytesNeeded);
    }
  }
  if (nullable && bytesNeeded > 0) {
    nulls_ = values_->as<uint8_t>() + bytesNeeded - size;
  } else {
    nulls_ = nullptr;
  }
}

void WaveVector::prepareForReuse() {
  VELOX_CHECK(!external_, "A vector over the memory of others is not reused");
  auto isShared = [](const WaveBufferPtr& buffer) {
    return buffer != nullptr && buffer->referenceCount() > 1;
  };
  children_.clear();
  stringBuffers_.clear();
  childOperands_.reset();
  nullsBuffer_.reset();
  indices_.reset();
  operandBlocks_.clear();
  keepAlive_.clear();
  // resize() replaces 'values_' if it is shared.
  if (isShared(overrides_)) {
    overrides_.reset();
  }
  bool varlenShared = isShared(varlenRowBuffer_);
  for (const auto& level : varlenLevels_) {
    varlenShared =
        varlenShared ||
        std::any_of(
            level.installments.begin(), level.installments.end(), isShared);
  }
  if (varlenShared) {
    countVarlenUnits();
    varlenLevels_.clear();
  }
}

namespace {
template <typename T>
void copyValue(
    const BaseVector& source,
    vector_size_t row,
    WaveVector& result) {
  result.values<T>()[0] = source.as<SimpleVector<T>>()->valueAt(row);
}
} // namespace

// static
std::unique_ptr<WaveVector> WaveVector::createFromValue(
    const BaseVector& source,
    vector_size_t row,
    GpuArena& arena) {
  auto result = std::make_unique<WaveVector>(source.type(), arena);
  const bool isNull = source.isNullAt(row);
  result->resize(1, isNull);
  if (isNull) {
    result->nulls()[0] = kNull;
    if (source.typeKind() == TypeKind::ROW) {
      result->ensureFields(false);
    }
    return result;
  }
  switch (source.typeKind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
      copyValue<bool>(source, row, *result);
      break;
    case TypeKind::TINYINT:
      copyValue<int8_t>(source, row, *result);
      break;
    case TypeKind::SMALLINT:
      copyValue<int16_t>(source, row, *result);
      break;
    case TypeKind::INTEGER:
      copyValue<int32_t>(source, row, *result);
      break;
    case TypeKind::BIGINT:
      copyValue<int64_t>(source, row, *result);
      break;
    case TypeKind::HUGEINT:
      copyValue<int128_t>(source, row, *result);
      break;
    case TypeKind::REAL:
      copyValue<float>(source, row, *result);
      break;
    case TypeKind::DOUBLE:
      copyValue<double>(source, row, *result);
      break;
    case TypeKind::TIMESTAMP:
      copyValue<Timestamp>(source, row, *result);
      break;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      const auto string =
          source.as<SimpleVector<velox::StringView>>()->valueAt(row);
      const auto size = static_cast<int32_t>(string.size());
      auto bytes = arena.allocateBytes(std::max<int32_t>(size, 1));
      std::memcpy(bytes->as<char>(), string.data(), size);
      result->values<StringView>()[0].init(bytes->as<char>(), size);
      result->addStringBuffer(std::move(bytes));
      break;
    }
    default:
      VELOX_USER_FAIL(
          "Constant of a complex type not supported in a Wave vector: {}",
          source.type()->toString());
  }
  return result;
}

// static
bool WaveVector::canPadNulls(const Type& type) {
  return type.isArray() || type.isMap() ||
      (type.isPrimitiveType() && type.isFixedWidth());
}

std::unique_ptr<WaveVector> WaveVector::alias() const {
  auto result = std::make_unique<WaveVector>(type_, *arena_, notNull_);
  result->size_ = size_;
  result->values_ = values_;
  result->nulls_ = nulls_;
  result->nullsBuffer_ = nullsBuffer_;
  result->stringBuffers_ = stringBuffers_;
  for (const auto& child : children_) {
    result->children_.push_back(child->alias());
  }
  return result;
}

void WaveVector::toOperand(Operand* operand) const {
  toOperand(operand, nullptr, 0);
}

// static
int32_t WaveVector::numChildOperands(const Type& type) {
  if (!type.isRow() && !type.isArray() && !type.isMap()) {
    return 0;
  }
  int32_t count = 0;
  for (auto i = 0; i < type.size(); ++i) {
    count += 1 + numChildOperands(*type.childAt(i));
  }
  return count;
}

void WaveVector::toOperand(
    Operand* operand,
    Operand** children,
    int64_t deviceOffset) const {
  operand->size = size_;
  operand->nulls = nulls_;
  if (encoding_ == VectorEncoding::Simple::CONSTANT) {
    operand->indexMask = 0;
    operand->base = values_->as<uint64_t>();
    operand->indices = nullptr;
    return;
  }
  operand->indexMask = ~0;
  operand->indices = nullptr;
  operand->sizes = nullptr;
  operand->childOverride = overrides_ ? overrides_->as<Operand*>() : nullptr;
  operand->children = nullptr;
  operand->varlen = varlenDevice();
  if (encoding_ == VectorEncoding::Simple::FLAT) {
    // A child vector with no rows, e.g. the elements of an all null or empty
    // column, has no values.
    operand->base = values_ ? values_->as<int64_t>() : nullptr;
    return;
  }
  operand->base = values_ ? values_->as<int64_t>() : nullptr;
  if ((kind_ == TypeKind::ARRAY || kind_ == TypeKind::MAP) && values_) {
    operand->sizes = values_->as<int32_t>() + bits::roundUp(size_, kBlockSize);
  }
  if (children_.empty()) {
    return;
  }
  Operand* childOps;
  if (children != nullptr) {
    // The Operands of the children are next to each other, followed by those
    // of their children.
    childOps = *children;
    *children += children_.size();
    operand->children = reinterpret_cast<Operand*>(
        reinterpret_cast<char*>(childOps) + deviceOffset);
  } else {
    auto bytes = sizeof(Operand) * children_.size();
    if (!childOperands_ || childOperands_->capacity() < bytes) {
      childOperands_ = arena_->allocateBytes(bytes);
    }
    childOps = childOperands_->as<Operand>();
    operand->children = childOps;
  }
  for (auto i = 0; i < children_.size(); ++i) {
    children_[i]->toOperand(&childOps[i], children, deviceOffset);
  }
}

namespace {

bool hasStrings(const Type& type) {
  if (type.isVarchar() || type.isVarbinary()) {
    return true;
  }
  for (auto i = 0; i < type.size(); ++i) {
    if (hasStrings(*type.childAt(i))) {
      return true;
    }
  }
  return false;
}

// The value of element 'numRows' - 1 of 'offsets' plus that of 'sizes'. Waits
// for 'stream'.
template <typename T>
int64_t
scanTotal(const T* offsets, const T* sizes, int32_t numRows, Stream& stream) {
  T last[2];
  stream.deviceToHostAsync(&last[0], offsets + numRows - 1, sizeof(T));
  stream.deviceToHostAsync(&last[1], sizes + numRows - 1, sizeof(T));
  stream.wait();
  return static_cast<int64_t>(last[0]) + last[1];
}

// Moves the bytes of the strings in 'rows' of 'type' to new buffers, which are
// added to 'result', level by level.
void copyRowStrings(
    const Type& type,
    const DeviceRow* rows,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& result,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream) {
  if (numRows == 0 || !hasStrings(type)) {
    return;
  }
  if (type.isRow()) {
    const auto numFields = static_cast<int32_t>(type.size());
    auto fields =
        arena.allocate<DeviceRow>(static_cast<int64_t>(numFields) * numRows);
    compactFields(fields->as<DeviceRow>(), numFields, rows, numRows, stream);
    for (auto i = 0; i < numFields; ++i) {
      copyRowStrings(
          *type.childAt(i),
          fields->as<DeviceRow>() + static_cast<int64_t>(i) * numRows,
          numRows,
          arena,
          result,
          temporary,
          stream);
    }
    temporary.push_back(std::move(fields));
    return;
  }
  if (type.isArray() || type.isMap()) {
    auto sizes = arena.allocate<int32_t>(numRows);
    auto offsets = arena.allocate<int32_t>(numRows);
    compactSizes(sizes->as<int32_t>(), rows, numRows, stream);
    compactOffsets(
        offsets->as<int32_t>(),
        sizes->as<int32_t>(),
        numRows,
        arena,
        temporary,
        stream);
    const auto numElements = static_cast<int32_t>(scanTotal(
        offsets->as<int32_t>(), sizes->as<int32_t>(), numRows, stream));
    if (numElements == 0) {
      return;
    }
    const auto numChildren = static_cast<int32_t>(type.size());
    auto elements = arena.allocate<DeviceRow>(
        static_cast<int64_t>(numElements) * numChildren);
    compactElements(
        elements->as<DeviceRow>(),
        numChildren,
        numElements,
        rows,
        offsets->as<int32_t>(),
        sizes->as<int32_t>(),
        numRows,
        stream);
    for (auto i = 0; i < numChildren; ++i) {
      copyRowStrings(
          *type.childAt(i),
          elements->as<DeviceRow>() + static_cast<int64_t>(i) * numElements,
          numElements,
          arena,
          result,
          temporary,
          stream);
    }
    temporary.push_back(std::move(sizes));
    temporary.push_back(std::move(offsets));
    temporary.push_back(std::move(elements));
    return;
  }
  auto sizes = arena.allocate<int64_t>(numRows);
  auto offsets = arena.allocate<int64_t>(numRows);
  stringCopySizes(sizes->as<int64_t>(), rows, numRows, stream);
  compactOffsets(
      offsets->as<int64_t>(),
      sizes->as<int64_t>(),
      numRows,
      arena,
      temporary,
      stream);
  const auto numBytes =
      scanTotal(offsets->as<int64_t>(), sizes->as<int64_t>(), numRows, stream);
  if (numBytes == 0) {
    return;
  }
  auto views = arena.allocate<StringView>(numRows);
  compactValues(views->as<char>(), rows, numRows, sizeof(StringView), stream);
  result.push_back(arena.allocateBytes(numBytes));
  copyStringBytes(
      result.back()->as<char>(),
      offsets->as<int64_t>(),
      sizes->as<int64_t>(),
      views->as<char>(),
      rows,
      numRows,
      stream);
  temporary.push_back(std::move(sizes));
  temporary.push_back(std::move(offsets));
  temporary.push_back(std::move(views));
}

} // namespace

std::vector<WaveBufferPtr>
WaveVector::copyStrings(const int32_t* rows, int32_t numRows, Stream& stream) {
  std::vector<WaveBufferPtr> result;
  if (size_ == 0 || !hasStrings(*type_)) {
    return result;
  }
  std::vector<WaveBufferPtr> temporary;
  auto operand = arena_->allocate<Operand>(1);
  toOperand(operand->as<Operand>());
  auto deviceRows = arena_->allocate<DeviceRow>(numRows + 1);
  selectTopRows(
      deviceRows->as<DeviceRow>(),
      operand->as<Operand>(),
      encoding_ == VectorEncoding::Simple::CONSTANT,
      rows,
      numRows,
      stream);
  copyRowStrings(
      *type_,
      deviceRows->as<DeviceRow>(),
      numRows + 1,
      *arena_,
      result,
      temporary,
      stream);
  stream.wait();
  return result;
}

void WaveVector::ensureFields(bool withOverrides) {
  VELOX_CHECK_EQ(kind_, TypeKind::ROW);
  const auto& rowType = type_->asRow();
  if (children_.empty()) {
    for (const auto& field : rowType.children()) {
      children_.push_back(std::make_unique<WaveVector>(field, *arena_));
    }
  }
  for (auto& child : children_) {
    child->resize(size_, true);
    if (child->kind_ == TypeKind::ARRAY || child->kind_ == TypeKind::MAP) {
      if (withOverrides) {
        child->ensureOverrides();
      }
    } else if (child->kind_ == TypeKind::ROW) {
      child->ensureFields(withOverrides);
    }
  }
}

void WaveVector::ensureOverrides() {
  VELOX_CHECK(kind_ == TypeKind::ARRAY || kind_ == TypeKind::MAP);
  auto bytes = sizeof(Operand*) * bits::roundUp(size_, kBlockSize);
  if (!overrides_ || overrides_->capacity() < bytes) {
    overrides_ = arena_->allocateBytes(bytes);
  }
}

namespace {
std::atomic<int64_t> varlenUnitsAllocated{0};
std::atomic<int64_t> varlenInstallments{0};

// True if a function result of 'type' allocates: the bytes of a string or
// the elements of an array or map.
bool allocatesElements(const Type& type) {
  return type.isVarchar() || type.isVarbinary() || type.isArray() ||
      type.isMap();
}
} // namespace

int64_t WaveVector::numVarlenUnitsAllocated() {
  return varlenUnitsAllocated;
}

// static
int64_t WaveVector::numVarlenInstallments() {
  return varlenInstallments;
}

VarlenAllocator* FOLLY_NULLABLE WaveVector::varlen(int32_t level) const {
  if (level >= varlenLevels_.size()) {
    return nullptr;
  }
  return varlenLevels_[level].host;
}

VarlenAllocator* FOLLY_NULLABLE WaveVector::varlenDevice() const {
  return varlenLevels_.empty() ? nullptr : varlenLevels_[0].device;
}

// static
int32_t WaveVector::numVarlenHeaders(
    int32_t numLevels,
    const std::vector<BodySite>& body) {
  int32_t total = numLevels;
  for (const auto& site : body) {
    total += site.levels;
  }
  return total;
}

void WaveVector::countVarlenUnits() {
  for (auto& level : varlenLevels_) {
    auto* allocator = level.host;
    if (allocator == nullptr) {
      continue;
    }
    // 'fill' includes the attempts that did not fit, 'unitsNeeded' is their
    // sum. 'unitsWasted' fit but are unused because another level of the row
    // did not fit.
    const auto used = static_cast<int64_t>(
        allocator->fill - allocator->unitsNeeded - allocator->unitsWasted);
    varlenUnitsAllocated += used - level.unitsCounted;
    level.unitsCounted = used;
  }
}

void WaveVector::clearVarlenOutcome() {
  for (auto& level : varlenLevels_) {
    auto* allocator = level.host;
    allocator->unitsNeeded = 0;
    allocator->giveUpElements = 0;
    allocator->numNoSpace = 0;
    allocator->numGiveUp = 0;
  }
}

bool WaveVector::setupVarlenLevels(
    int32_t numLevels,
    const std::vector<BodySite>& body) {
  const auto numRows = bits::roundUp(size_, kBlockSize);
  const int32_t totalLevels = numVarlenHeaders(numLevels, body);
  if (varlenLevels_.size() == totalLevels && varlenRows_ >= numRows &&
      varlenBody_ == body) {
    return true;
  }
  varlenLevels_.clear();
  varlenRows_ = numRows;
  varlenBody_ = body;
  varlenRowBuffer_.reset();
  if (totalLevels > 0) {
    // Row states, give up rows and their work, for level 0.
    varlenRowBuffer_ = arena_->allocateBytes(
        bits::roundUp(numRows, 8) + 2 * sizeof(int32_t) * numRows);
  }
  // Adds 'count' levels for 'top' and its elements. The first is linked from
  // the 'body' of level 'linkLevel', the others from the 'next' of the level
  // before.
  auto addLevels = [&](const Type* top,
                       int32_t count,
                       bool isBody,
                       int64_t unitsPerRow,
                       int32_t linkLevel) {
    const Type* type = top;
    for (auto i = 0; i < count; ++i) {
      VELOX_CHECK(
          i == 0 || allocatesElements(*type),
          "Allocating level {} of {} has no elements",
          i,
          top->toString());
      const bool isFirst = varlenLevels_.empty();
      const auto index = static_cast<int32_t>(varlenLevels_.size());
      VarlenLevel level;
      level.type = type;
      level.isBody = isBody;
      level.unitsPerRow = unitsPerRow;
      if (!isFirst) {
        if (i == 0) {
          varlenLevels_[linkLevel].bodyLevel = index;
        } else {
          varlenLevels_.back().nextLevel = index;
        }
      }
      varlenLevels_.push_back(std::move(level));
      if (type->isArray() || type->isMap()) {
        type = type->childAt(0).get();
      }
    }
  };
  addLevels(type_.get(), numLevels, false, 0, -1);
  int32_t link = 0;
  for (auto& site : body) {
    const auto first = static_cast<int32_t>(varlenLevels_.size());
    addLevels(site.type, site.levels, true, site.unitsPerRow, link);
    link = first;
  }
  return false;
}

namespace {
// True if 'operands' is in an installment slot of 'header'.
bool isInSlots(const VarlenLevelHeader& header, const Operand* operands) {
  const auto* begin = &header.installments[0][0];
  return operands >= begin &&
      operands < begin +
          VarlenLevelHeader::kInstallmentSlots *
              VarlenLevelHeader::kInstallmentOperands;
}
} // namespace

void WaveVector::bindVarlenHeaders(const VarlenHeaders* headers, bool keep) {
  const auto numLevels = varlenLevels_.size();
  if (numLevels == 0) {
    varlenHeaderBlock_.reset();
    return;
  }
  VarlenLevelHeader* host;
  int64_t deviceOffset = 0;
  WaveBufferPtr block;
  if (headers != nullptr) {
    host = headers->host;
    deviceOffset = headers->deviceOffset;
    block = headers->block;
  } else {
    const auto bytes = sizeof(VarlenLevelHeader) * numLevels;
    if (!ownHeaders_ || ownHeaders_->capacity() < bytes ||
        varlenHeaderBlock_ != ownHeaders_) {
      ownHeaders_ = arena_->allocateBytes(bytes);
    }
    host = ownHeaders_->as<VarlenLevelHeader>();
    block = ownHeaders_;
  }
  for (auto i = 0; i < numLevels; ++i) {
    auto& level = varlenLevels_[i];
    auto* target = host + i;
    if (!keep || level.host == nullptr) {
      memset(target, 0, sizeof(VarlenLevelHeader));
      level.installmentHost = nullptr;
    } else if (target != level.header) {
      // The installment and the counters of the previous launch. Operands
      // of a kept installment that are in a slot of the previous header go
      // to the first slot of this one. Rows of the previous launch keep
      // pointing at the previous header, which stays live for them.
      target->allocator = *level.host;
      if (level.header != nullptr && level.installmentHost != nullptr &&
          isInSlots(*level.header, level.installmentHost)) {
        memcpy(
            target->installments[0],
            level.installmentHost,
            sizeof(target->installments[0]));
        level.installmentHost = target->installments[0];
        target->allocator.installment = reinterpret_cast<Operand*>(
            reinterpret_cast<char*>(level.installmentHost) + deviceOffset);
      }
    }
    level.header = target;
    level.slotsUsed = level.installmentHost != nullptr &&
            isInSlots(*target, level.installmentHost)
        ? 1
        : 0;
    level.host = &target->allocator;
    level.device = reinterpret_cast<VarlenAllocator*>(
        reinterpret_cast<char*>(level.host) + deviceOffset);
  }
  varlenDeviceOffset_ = deviceOffset;
  for (auto& level : varlenLevels_) {
    level.host->next =
        level.nextLevel >= 0 ? varlenLevels_[level.nextLevel].device : nullptr;
    level.host->body =
        level.bodyLevel >= 0 ? varlenLevels_[level.bodyLevel].device : nullptr;
  }
  auto* first = varlenLevels_[0].host;
  first->rowState = varlenRowBuffer_->as<uint8_t>();
  first->giveUpRows = reinterpret_cast<int32_t*>(
      first->rowState + bits::roundUp(varlenRows_, 8));
  first->giveUpWork = first->giveUpRows + varlenRows_;
  varlenHeaderBlock_ = std::move(block);
}

void WaveVector::prepareVarlen(
    int64_t unitsPerRow,
    bool isRetry,
    int32_t numLevels,
    const std::vector<BodySite>& body,
    const VarlenHeaders* headers) {
  if (isRetry && !varlenLevels_.empty()) {
    // A retry runs with the headers of the launch it retries.
    return;
  }
  // The allocators may be replaced below and their fill is reset.
  countVarlenUnits();
  const bool keep = setupVarlenLevels(numLevels, body);
  bindVarlenHeaders(headers, keep);
  clearVarlenOutcome();
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    auto& level = varlenLevels_[i];
    auto* allocator = level.host;
    level.unitsCounted = 0;
    if (allocator->fill > 0 && size_ > 0) {
      level.lastUnitsPerRow = static_cast<double>(allocator->fill) / size_;
    }
    allocator->fill = 0;
    allocator->unitsWasted = 0;
    allocator->giveUpError = 0;
    allocator->deferredError = 0;
    if (!allocatesElements(*level.type)) {
      continue;
    }
    int64_t units = std::max<int64_t>(
        (level.isBody ? level.unitsPerRow : unitsPerRow) * size_,
        static_cast<int64_t>(level.lastUnitsPerRow * 1.25 * size_));
    units = std::max<int64_t>(units, 64);
    // Keep the current installment if large enough. Results of earlier
    // batches are consumed before the vector is reused.
    if (!level.installments.empty() && allocator->capacity >= units) {
      level.installments.erase(
          level.installments.begin(),
          level.installments.begin() + level.currentInstallment);
      level.currentInstallment = 0;
      continue;
    }
    level.installments.clear();
    level.slotsUsed = 0;
    addInstallment(i, units);
  }
}

bool WaveVector::varlenNeedsRetry() const {
  if (varlenLevels_.empty()) {
    return false;
  }
  if (varlen()->numGiveUp > 0) {
    return true;
  }
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    if (varlen(i)->numNoSpace > 0) {
      return true;
    }
  }
  return false;
}

bool WaveVector::growVarlen() {
  bool grown = false;
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    const auto& level = varlenLevels_[i];
    auto* allocator = varlen(i);
    if (allocator->numNoSpace == 0) {
      continue;
    }
    // Rows that did not fit get a new installment. Rows already written keep
    // pointing to the earlier ones. A row that did not fit in a body level
    // starts again, and 'unitsNeeded' has only the units of its failed
    // allocation, so the installment doubles: a row needs O(log(units))
    // retries.
    const auto units = std::max<int64_t>(
        level.isBody ? 2 * allocator->capacity : allocator->capacity,
        static_cast<int64_t>(
            allocator->unitsNeeded + allocator->unitsNeeded / 4));
    addInstallment(i, units + 64);
    grown = true;
  }
  return grown;
}

void WaveVector::addInstallment(int32_t levelIdx, int64_t units) {
  countVarlenUnits();
  auto& level = varlenLevels_[levelIdx];
  auto* allocator = level.host;
  allocator->fill = 0;
  allocator->unitsWasted = 0;
  level.unitsCounted = 0;
  allocator->capacity = units;
  level.currentInstallment = static_cast<int32_t>(level.installments.size());
  ++varlenInstallments;
  const auto& type = *level.type;
  if (type.isVarchar() || type.isVarbinary()) {
    auto buffer = arena_->allocateBytes(units);
    allocator->bytes = buffer->as<char>();
    allocator->installment = nullptr;
    level.installments.push_back(std::move(buffer));
    return;
  }
  VELOX_CHECK(type.isArray() || type.isMap());
  const auto numChildren = static_cast<int32_t>(type.size());
  VELOX_CHECK_LE(numChildren, VarlenLevelHeader::kInstallmentOperands);
  // The element Operands go to a slot of the level's header, which travels
  // with the launch's control block, else to an installment buffer.
  Operand* childOps;
  Operand* deviceOps;
  if (level.header != nullptr &&
      level.slotsUsed < VarlenLevelHeader::kInstallmentSlots) {
    childOps = level.header->installments[level.slotsUsed++];
    deviceOps = reinterpret_cast<Operand*>(
        reinterpret_cast<char*>(childOps) + varlenDeviceOffset_);
  } else {
    auto operands = arena_->allocateBytes(sizeof(Operand) * numChildren);
    childOps = operands->as<Operand>();
    deviceOps = childOps;
    level.installments.push_back(std::move(operands));
  }
  for (auto i = 0; i < numChildren; ++i) {
    allocateElements(*type.childAt(i), units, childOps[i], level.installments);
  }
  level.installmentHost = childOps;
  allocator->installment = deviceOps;
  allocator->bytes = nullptr;
}

void WaveVector::allocateElements(
    const Type& type,
    int64_t units,
    Operand& op,
    std::vector<WaveBufferPtr>& buffers) {
  memset(&op, 0, sizeof(Operand));
  op.indexMask = ~0;
  op.size = static_cast<int32_t>(units);
  if (type.isRow()) {
    auto buffer = arena_->allocateBytes(sizeof(Operand) * type.size() + units);
    auto* fields = buffer->as<Operand>();
    op.nulls = reinterpret_cast<uint8_t*>(fields + type.size());
    op.children = fields;
    buffers.push_back(std::move(buffer));
    for (auto i = 0; i < type.size(); ++i) {
      allocateElements(*type.childAt(i), units, fields[i], buffers);
    }
    return;
  }
  if (type.isArray() || type.isMap()) {
    // Offsets, sizes and the elements of each row in childOverride. Elements
    // are referenced, so there is no child operand.
    const auto offsetBytes = bits::roundUp(sizeof(int32_t) * units, 8);
    auto buffer = arena_->allocateBytes(
        2 * offsetBytes + sizeof(Operand*) * units + units);
    auto* data = buffer->as<char>();
    op.base = data;
    op.sizes = reinterpret_cast<int32_t*>(data + offsetBytes);
    op.childOverride = reinterpret_cast<Operand**>(data + 2 * offsetBytes);
    op.nulls = reinterpret_cast<uint8_t*>(op.childOverride + units);
    buffers.push_back(std::move(buffer));
    return;
  }
  const auto width = waveTypeKindSize(static_cast<WaveTypeKind>(type.kind()));
  const auto valueBytes = bits::roundUp(width * units, 8);
  auto buffer = arena_->allocateBytes(valueBytes + units);
  op.base = buffer->as<char>();
  op.nulls = buffer->as<uint8_t>() + valueBytes;
  buffers.push_back(std::move(buffer));
}

int32_t statusNumRows(const BlockStatus* status, int32_t numBlocks) {
  int32_t numRows = 0;
  for (auto i = 0; i < numBlocks; ++i) {
    numRows += status[i].numRows;
  }
  return numRows;
}

// static
int32_t WaveVector::alignment(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
      return sizeof(void*);
    default:
      return type->cppSizeInBytes();
  }
}

//    static
int64_t
WaveVector::backingSize(const TypePtr& type, int32_t size, bool nullable) {
  int64_t bytes;
  if (type->kind() == TypeKind::VARCHAR ||
      type->kind() == TypeKind::VARBINARY) {
    bytes = sizeof(StringView) * size;
  } else if (type->kind() == TypeKind::ARRAY || type->kind() == TypeKind::MAP) {
    // Offsets and sizes.
    bytes = 2 * static_cast<int64_t>(sizeof(int32_t)) * size;
  } else if (type->kind() == TypeKind::ROW) {
    bytes = 0;
  } else {
    bytes = type->cppSizeInBytes() * size;
  }
  return bits::roundUp(bytes, sizeof(void*)) + (nullable ? size : 0);
}

namespace {

std::atomic<int64_t> fromVeloxCopies{0};
std::atomic<int64_t> gathers{0};

// Returns true if 'bytes' bytes at 'address' are device memory. An allocator
// can map a range that CUDA reports as several adjoining pieces, e.g. PyTorch's
// expandable segments.
bool isDeviceMemory(const void* address, int64_t bytes) {
  const char* const needed = static_cast<const char*>(address) + bytes;
  const char* end = deviceAllocationEnd(address);
  while (end != nullptr && end < needed) {
    end = deviceAllocationEnd(end);
  }
  return end != nullptr;
}

// Returns a WaveBuffer over 'bytes' bytes at 'address' in 'buffer' that keeps
// 'buffer' alive.
WaveBufferPtr wrapVeloxBuffer(const BufferPtr& buffer, const void* address) {
  return WaveBufferView<BufferPtr>::create(
      static_cast<uint8_t*>(const_cast<void*>(address)),
      buffer->size() - (static_cast<const char*>(address) - buffer->as<char>()),
      buffer);
}

// Returns a WaveBuffer over the offsets and the sizes after them of 'array',
// 'bytes' bytes in total. Keeps the buffers of both alive, which may be
// different buffers next to each other.
WaveBufferPtr wrapOffsetsAndSizes(const ArrayVector& array, int64_t bytes) {
  using Buffers = std::pair<BufferPtr, BufferPtr>;
  return WaveBufferView<Buffers>::create(
      reinterpret_cast<uint8_t*>(
          const_cast<vector_size_t*>(array.rawOffsets())),
      bytes,
      Buffers{array.offsets(), array.sizes()});
}

// Writes the null flags of the first 'size' rows of 'vector' to 'flags'.
void nullFlags(const BaseVector& vector, int32_t size, uint8_t* flags) {
  for (auto row = 0; row < size; ++row) {
    flags[row] = vector.isNullAt(row) ? kNull : kNotNull;
  }
}

} // namespace

void WaveVector::setNullFlags(const BaseVector& vector, Stream& stream) {
  if (!vector.mayHaveNulls()) {
    return;
  }
  std::vector<uint8_t> flags(size_);
  nullFlags(vector, size_, flags.data());
  nullsBuffer_ = arena_->allocateBytes(std::max(size_, 1));
  nulls_ = nullsBuffer_->as<uint8_t>();
  stream.hostToDeviceAsync(nulls_, flags.data(), size_);
  stream.wait();
}

// static
bool WaveVector::isZeroCopy(const BaseVector& vector) {
  const auto size = vector.size();
  if (size == 0) {
    return false;
  }
  if (vector.typeKind() == TypeKind::ARRAY ||
      vector.typeKind() == TypeKind::MAP) {
    if (vector.encoding() != VectorEncoding::Simple::ARRAY &&
        vector.encoding() != VectorEncoding::Simple::MAP) {
      return false;
    }
    const auto& base = *vector.asUnchecked<ArrayVectorBase>();
    const auto stride = bits::roundUp(size, kBlockSize);
    if (base.rawSizes() != base.rawOffsets() + stride ||
        !isDeviceMemory(
            base.rawOffsets(),
            static_cast<int64_t>(2 * stride * sizeof(int32_t)))) {
      return false;
    }
    if (vector.typeKind() == TypeKind::ARRAY) {
      return isZeroCopy(*vector.asUnchecked<ArrayVector>()->elements());
    }
    const auto& map = *vector.asUnchecked<MapVector>();
    return isZeroCopy(*map.mapKeys()) && isZeroCopy(*map.mapValues());
  }
  if (vector.typeKind() == TypeKind::ROW) {
    if (vector.encoding() != VectorEncoding::Simple::ROW) {
      return false;
    }
    for (const auto& child : vector.asUnchecked<RowVector>()->children()) {
      if (child->size() < size || !isZeroCopy(*child)) {
        return false;
      }
    }
    return true;
  }
  if (vector.encoding() != VectorEncoding::Simple::FLAT ||
      vector.typeKind() == TypeKind::BOOLEAN ||
      !vector.type()->isFixedWidth()) {
    return false;
  }
  return isDeviceMemory(
      vector.valuesAsVoid(),
      size * static_cast<int64_t>(vector.type()->cppSizeInBytes()));
}

// static
bool WaveVector::canGather(const BaseVector& base) {
  if (base.typeKind() == TypeKind::VARCHAR ||
      base.typeKind() == TypeKind::VARBINARY) {
    return base.size() > 0 && base.encoding() == VectorEncoding::Simple::FLAT &&
        isDeviceMemory(
               base.valuesAsVoid(),
               base.size() * static_cast<int64_t>(sizeof(velox::StringView)));
  }
  return isZeroCopy(base);
}

// static
std::unique_ptr<WaveVector> WaveVector::gatherFromVelox(
    const VectorPtr& base,
    folly::Range<const int32_t*> indices,
    GpuArena& arena,
    Stream& stream) {
  VELOX_CHECK(canGather(*base));
  if (base->typeKind() == TypeKind::ROW || base->typeKind() == TypeKind::MAP) {
    // The fields, or keys and values, in place, gathered on the device.
    std::shared_ptr<WaveVector> source = fromVelox(*base, arena, stream);
    std::vector<int32_t> rows(indices.begin(), indices.end());
    for (auto& row : rows) {
      row = row < 0 ? kGatherZero : row;
    }
    const auto numRows = static_cast<int32_t>(rows.size());
    return gather(
        {{std::move(source), std::move(rows)}}, numRows, arena, stream);
  }
  ++gathers;
  const auto numRows = static_cast<int32_t>(indices.size());
  std::vector<uint8_t> flags(numRows);
  bool hasNulls = false;
  for (auto row = 0; row < numRows; ++row) {
    const bool isNull = indices[row] < 0 || base->isNullAt(indices[row]);
    flags[row] = isNull ? kNull : kNotNull;
    hasNulls |= isNull;
  }
  auto result = std::make_unique<WaveVector>(base->type(), arena);
  result->resize(numRows, hasNulls);
  auto deviceIndices = arena.allocate<int32_t>(std::max(numRows, 1));
  stream.hostToDeviceAsync(
      deviceIndices->as<int32_t>(), indices.data(), numRows * sizeof(int32_t));
  if (hasNulls) {
    stream.hostToDeviceAsync(result->nulls_, flags.data(), numRows);
  }
  if (base->typeKind() == TypeKind::ARRAY) {
    const auto& array = *base->asUnchecked<ArrayVector>();
    gatherRows(
        result->offsets(),
        array.rawOffsets(),
        deviceIndices->as<int32_t>(),
        numRows,
        sizeof(int32_t),
        stream);
    gatherRows(
        result->sizes(),
        array.rawSizes(),
        deviceIndices->as<int32_t>(),
        numRows,
        sizeof(int32_t),
        stream);
    std::vector<std::unique_ptr<WaveVector>> children;
    children.push_back(fromVelox(*array.elements(), arena, stream));
    result->setChildren(std::move(children));
  } else {
    const int32_t width = base->type()->isFixedWidth()
        ? static_cast<int32_t>(base->type()->cppSizeInBytes())
        : static_cast<int32_t>(sizeof(velox::StringView));
    gatherRows(
        result->values_->as<char>(),
        base->valuesAsVoid(),
        deviceIndices->as<int32_t>(),
        numRows,
        width,
        stream);
  }
  // String bytes and array elements stay in 'base'.
  result->addStringBuffer(WaveBufferView<VectorPtr>::create(nullptr, 0, base));
  stream.wait();
  return result;
}

// static
std::unique_ptr<WaveVector> WaveVector::shallowCopyOf(const WaveVector& other) {
  auto result = std::make_unique<WaveVector>(other.type_, *other.arena_);
  result->encoding_ = other.encoding_;
  result->size_ = other.size_;
  result->values_ = other.values_;
  result->nulls_ = other.nulls_;
  result->nullsBuffer_ = other.nullsBuffer_;
  result->indices_ = other.indices_;
  result->overrides_ = other.overrides_;
  result->operandBlocks_ = other.operandBlocks_;
  result->stringBuffers_ = other.stringBuffers_;
  result->notNull_ = other.notNull_;
  result->external_ = true;
  for (const auto& child : other.children_) {
    result->children_.push_back(shallowCopyOf(*child));
  }
  return result;
}

// static
std::unique_ptr<WaveVector> WaveVector::shallowCopy(
    const std::shared_ptr<WaveVector>& source) {
  auto result = shallowCopyOf(*source);
  result->keepAlive_.push_back(source);
  return result;
}

void WaveVector::gatherFrom(
    const std::vector<const WaveVector*>& sources,
    const std::vector<const int32_t*>& indices,
    const std::vector<bool>& hasZeroRows,
    int32_t numRows,
    Stream& stream) {
  bool nullable = false;
  for (auto i = 0; i < sources.size(); ++i) {
    nullable |= sources[i]->nulls_ != nullptr || hasZeroRows[i];
  }
  resize(numRows, nullable);
  if (nulls_ != nullptr) {
    for (auto i = 0; i < sources.size(); ++i) {
      if (sources[i]->nulls_ != nullptr) {
        gatherRows(nulls_, sources[i]->nulls_, indices[i], numRows, 1, stream);
      } else {
        fillGatheredFlags(nulls_, kNotNull, indices[i], numRows, stream);
      }
    }
  }
  switch (kind_) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ARRAY:
    case TypeKind::MAP: {
      bool perRowChildren = sources.size() > 1;
      operandBlocks_.clear();
      for (const auto* source : sources) {
        perRowChildren |= source->overrides_ != nullptr;
      }
      for (auto i = 0; i < sources.size(); ++i) {
        const auto* source = sources[i];
        const auto* sourceOffsets = source->values_->as<int32_t>();
        const auto* sourceSizes =
            sourceOffsets + bits::roundUp(source->size_, kBlockSize);
        gatherRows(offsets(), sourceOffsets, indices[i], numRows, 4, stream);
        gatherRows(sizes(), sourceSizes, indices[i], numRows, 4, stream);
        if (perRowChildren) {
          ensureOverrides();
          operandBlocks_.insert(
              operandBlocks_.end(),
              source->operandBlocks_.begin(),
              source->operandBlocks_.end());
          Operand sourceOperand{};
          source->toOperand(&sourceOperand);
          gatherPointers(
              overrides_->as<void*>(),
              source->overrides_ ? source->overrides_->as<void*>() : nullptr,
              sourceOperand.children,
              indices[i],
              numRows,
              stream);
        }
      }
      // Rows without overrides read these.
      children_.clear();
      for (const auto& child : sources[0]->children_) {
        children_.push_back(shallowCopyOf(*child));
      }
      return;
    }
    case TypeKind::ROW: {
      const auto& rowType = type_->asRow();
      children_.resize(rowType.size());
      for (auto field = 0; field < rowType.size(); ++field) {
        std::vector<const WaveVector*> fieldSources;
        fieldSources.reserve(sources.size());
        for (const auto* source : sources) {
          fieldSources.push_back(source->children_[field].get());
        }
        if (children_[field] == nullptr) {
          children_[field] =
              std::make_unique<WaveVector>(rowType.childAt(field), *arena_);
        }
        children_[field]->gatherFrom(
            fieldSources, indices, hasZeroRows, numRows, stream);
      }
      return;
    }
    default: {
      const auto width = static_cast<int32_t>(
          type_->isFixedWidth() ? type_->cppSizeInBytes()
                                : sizeof(velox::StringView));
      for (auto i = 0; i < sources.size(); ++i) {
        stringBuffers_.insert(
            stringBuffers_.end(),
            sources[i]->stringBuffers_.begin(),
            sources[i]->stringBuffers_.end());
        gatherRows(
            values_->as<char>(),
            sources[i]->values_->as<char>(),
            indices[i],
            numRows,
            width,
            stream);
      }
      return;
    }
  }
}

// static
std::unique_ptr<WaveVector> WaveVector::gather(
    const std::vector<GatherPart>& parts,
    int32_t numRows,
    GpuArena& arena,
    Stream& stream) {
  VELOX_CHECK(!parts.empty());
  ++gathers;
  auto result = std::make_unique<WaveVector>(parts[0].source->type(), arena);
  std::vector<WaveBufferPtr> deviceIndices;
  std::vector<const int32_t*> indices;
  std::vector<const WaveVector*> sources;
  std::vector<bool> hasZeroRows;
  for (const auto& part : parts) {
    VELOX_CHECK_EQ(part.indices.size(), numRows);
    VELOX_CHECK(
        part.source->encoding_ != VectorEncoding::Simple::CONSTANT,
        "gather() does not take constant vectors");
    auto& buffer = deviceIndices.emplace_back(
        arena.allocate<int32_t>(std::max(numRows, 1)));
    stream.hostToDeviceAsync(
        buffer->as<int32_t>(), part.indices.data(), numRows * sizeof(int32_t));
    indices.push_back(buffer->as<int32_t>());
    sources.push_back(part.source.get());
    hasZeroRows.push_back(
        std::find(part.indices.begin(), part.indices.end(), kGatherZero) !=
        part.indices.end());
    result->keepAlive_.push_back(part.source);
  }
  result->gatherFrom(sources, indices, hasZeroRows, numRows, stream);
  stream.wait();
  return result;
}

// static
int64_t WaveVector::numGathers() {
  return gathers;
}

// static
int64_t WaveVector::numFromVeloxCopies() {
  return fromVeloxCopies;
}

// static
std::unique_ptr<WaveVector> WaveVector::fromVelox(
    const BaseVector& vector,
    GpuArena& arena,
    Stream& stream) {
  const auto size = vector.size();
  const bool mayHaveNulls = vector.mayHaveNulls();
  if (vector.typeKind() == TypeKind::ROW ||
      vector.typeKind() == TypeKind::MAP) {
    VELOX_USER_CHECK(
        isZeroCopy(vector),
        "fromVelox() takes structs and maps only in device memory: {}",
        vector.type()->toString());
    std::vector<std::unique_ptr<WaveVector>> children;
    std::unique_ptr<WaveVector> result;
    if (vector.typeKind() == TypeKind::ROW) {
      for (const auto& child : vector.asUnchecked<RowVector>()->children()) {
        children.push_back(fromVelox(*child, arena, stream));
      }
      result = std::make_unique<WaveVector>(
          vector.type(), arena, std::move(children));
    } else {
      const auto& map = *vector.asUnchecked<MapVector>();
      children.push_back(fromVelox(*map.mapKeys(), arena, stream));
      children.push_back(fromVelox(*map.mapValues(), arena, stream));
      result = std::make_unique<WaveVector>(
          vector.type(), arena, std::move(children));
      result->values_ = wrapVeloxBuffer(map.offsets(), map.rawOffsets());
    }
    result->size_ = size;
    result->external_ = true;
    result->setNullFlags(vector, stream);
    return result;
  }
  auto result = std::make_unique<WaveVector>(vector.type(), arena);
  if (vector.typeKind() == TypeKind::ARRAY) {
    VELOX_USER_CHECK_EQ(
        vector.encoding(),
        VectorEncoding::Simple::ARRAY,
        "fromVelox() takes flat arrays, not {}",
        vector.encoding());
    const auto& array = *vector.asUnchecked<ArrayVector>();
    const auto* offsets = array.rawOffsets();
    const auto* sizes = array.rawSizes();
    const auto stride = bits::roundUp(size, kBlockSize);
    const auto bytes = static_cast<int64_t>(2 * stride * sizeof(int32_t));
    if (sizes == offsets + stride && isDeviceMemory(offsets, bytes)) {
      result->size_ = size;
      result->values_ = wrapOffsetsAndSizes(array, bytes);
      result->external_ = true;
      result->setNullFlags(vector, stream);
    } else {
      ++fromVeloxCopies;
      result->resize(size, mayHaveNulls);
      std::vector<int32_t> host(2 * stride);
      std::copy(offsets, offsets + size, host.begin());
      std::copy(sizes, sizes + size, host.begin() + stride);
      std::vector<uint8_t> nulls(mayHaveNulls ? size : 0);
      if (mayHaveNulls) {
        nullFlags(vector, size, nulls.data());
        stream.hostToDeviceAsync(result->nulls_, nulls.data(), size);
      }
      stream.hostToDeviceAsync(result->values_->as<char>(), host.data(), bytes);
      stream.wait();
    }
    std::vector<std::unique_ptr<WaveVector>> children;
    children.push_back(fromVelox(*array.elements(), arena, stream));
    result->setChildren(std::move(children));
    return result;
  }
  VELOX_USER_CHECK_EQ(
      vector.encoding(),
      VectorEncoding::Simple::FLAT,
      "fromVelox() takes flat vectors, not {}",
      vector.encoding());
  VELOX_USER_CHECK_NE(
      vector.typeKind(),
      TypeKind::BOOLEAN,
      "fromVelox() does not support bit-packed BOOLEAN values");
  VELOX_USER_CHECK(
      vector.type()->isFixedWidth(),
      "fromVelox() takes fixed width types, not {}",
      vector.type()->toString());
  const auto width = static_cast<int64_t>(vector.type()->cppSizeInBytes());
  const auto* values = vector.valuesAsVoid();
  const auto bytes = size * width;
  if (size == 0 || isDeviceMemory(values, bytes)) {
    result->size_ = size;
    result->external_ = true;
    if (size > 0) {
      result->values_ = wrapVeloxBuffer(vector.values(), values);
    }
    result->setNullFlags(vector, stream);
    return result;
  }
  ++fromVeloxCopies;
  result->resize(size, mayHaveNulls);
  std::vector<uint8_t> nulls(mayHaveNulls ? size : 0);
  if (mayHaveNulls) {
    nullFlags(vector, size, nulls.data());
    stream.hostToDeviceAsync(result->nulls_, nulls.data(), size);
  }
  stream.hostToDeviceAsync(result->values_->as<char>(), values, bytes);
  stream.wait();
  return result;
}

VectorPtr WaveVector::toVelox(
    memory::MemoryPool* pool,
    int32_t numBlocks,
    const BlockStatus* status,
    const Operand* operand) const {
  Stream stream;
  TransferSource source{.vector = this};
  if (!status || !operand) {
    return VeloxTransfer::transfer({source}, 0, nullptr, *pool, stream)[0];
  }
  WaveBufferPtr rows;
  WaveBufferPtr blocks;
  std::vector<int32_t> hostRows;
  std::vector<int32_t*> hostBlocks;
  if (operand->indices) {
    // The kernels read the wrap from device memory.
    const auto numIndices = static_cast<int64_t>(numBlocks) * kBlockSize;
    rows = arena_->allocate<int32_t>(numIndices);
    blocks = arena_->allocate<int32_t*>(numBlocks);
    hostRows.resize(numIndices);
    hostBlocks.resize(numBlocks);
    for (auto block = 0; block < numBlocks; ++block) {
      const auto* indices = operand->indices[block];
      if (!indices) {
        continue;
      }
      std::copy(
          indices,
          indices + status[block].numRows,
          hostRows.begin() + block * kBlockSize);
      hostBlocks[block] = rows->as<int32_t>() + block * kBlockSize;
    }
    stream.hostToDeviceAsync(
        rows->as<int32_t>(),
        hostRows.data(),
        hostRows.size() * sizeof(int32_t));
    stream.hostToDeviceAsync(
        blocks->as<int32_t*>(),
        hostBlocks.data(),
        hostBlocks.size() * sizeof(int32_t*));
    source.indices = blocks->as<int32_t*>();
  }
  return VeloxTransfer::transfer({source}, numBlocks, status, *pool, stream)[0];
}

} // namespace facebook::velox::wave
