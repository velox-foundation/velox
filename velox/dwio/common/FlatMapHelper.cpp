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

#include "velox/dwio/common/FlatMapHelper.h"

#include <folly/container/F14Set.h>
#include <algorithm>

#include "velox/dwio/common/exception/Exceptions.h"
#include "velox/vector/DictionaryVector.h"

namespace facebook::velox::dwio::common::flatmap {
namespace {

// Describes capacity requirements without slicing vectors or their buffers.
struct VectorRange {
  const BaseVector* vector;
  vector_size_t offset;
  vector_size_t size;
};

std::vector<VectorRange> wholeVectorRanges(
    const std::vector<const BaseVector*>& vectors) {
  std::vector<VectorRange> ranges;
  ranges.reserve(vectors.size());
  for (auto* vector : vectors) {
    VELOX_CHECK_NOT_NULL(vector);
    ranges.push_back({vector, 0, vector->size()});
  }
  return ranges;
}

void initializeVectorFromRanges(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges);

} // namespace

namespace detail {

void reset(
    VectorPtr& vector,
    VectorEncoding::Simple desiredEncoding,
    vector_size_t size,
    bool hasNulls) {
  if (!vector) {
    return;
  }

  if (vector->encoding() != desiredEncoding) {
    vector.reset();
    return;
  }

  if (vector.use_count() > 1) {
    vector.reset();
    return;
  }

  if (hasNulls != vector->mayHaveNulls()) {
    if (hasNulls) {
      vector->mutableNulls(size);
    } else {
      vector->resetNulls();
    }
  }
  vector->resize(size);
  // Reside BaseVector::length_ as it will be updated in the subsequent copy()
  // calls.
  vector->BaseVector::resize(0);
}

void initializeStringVector(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  vector_size_t size = 0;
  bool hasNulls = false;
  std::vector<BufferPtr> buffers;
  folly::F14FastSet<const BaseVector*> sources;
  for (const auto& range : ranges) {
    auto* sourceVector = range.vector;
    size += range.size;
    hasNulls = hasNulls || sourceVector->mayHaveNulls();
    auto flatVector = dynamic_cast<const FlatVector<StringView>*>(
        sourceVector->wrappedVector());
    if (flatVector) {
      if (sources.insert(flatVector).second) {
        for (const auto& buffer : flatVector->stringBuffers()) {
          buffers.push_back(buffer);
        }
      }
    } else {
      DWIO_ENSURE(
          sourceVector->isConstantEncoding() && sourceVector->mayHaveNulls(),
          "Unsupported encoding");
    }
  }
  initializeFlatVector<StringView>(vector, pool, type, size, hasNulls);
  auto* flatVector = vector->asFlatVector<StringView>();
  for (const auto& buffer : buffers) {
    flatVector->addStringBuffer(buffer);
  }
}

} // namespace detail

namespace {

// initialize flat vector that can fit all the vectors appended
template <TypeKind K>
void initializeScalarVector(
    VectorPtr& vector,
    memory::MemoryPool& pool,
    const TypePtr& type,
    const std::vector<VectorRange>& ranges) {
  using NativeType = typename velox::TypeTraits<K>::NativeType;
  vector_size_t size = 0;
  bool hasNulls = false;
  for (const auto& range : ranges) {
    auto* sourceVector = range.vector;
    if (!dynamic_cast<const FlatVector<NativeType>*>(sourceVector)) {
      DWIO_ENSURE(
          sourceVector->isConstantEncoding() && sourceVector->mayHaveNulls(),
          "Unsupported encoding");
    }
    size += range.size;
    hasNulls = hasNulls || sourceVector->mayHaveNulls();
  }
  initializeFlatVector<NativeType>(vector, pool, type, size, hasNulls);
}

template <TypeKind K>
void initializeVectorImpl(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  initializeScalarVector<K>(vector, pool, type, ranges);
}

template <>
void initializeVectorImpl<TypeKind::VARCHAR>(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  detail::initializeStringVector(vector, type, pool, ranges);
}

template <>
void initializeVectorImpl<TypeKind::VARBINARY>(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  detail::initializeStringVector(vector, type, pool, ranges);
}

void addVectorRange(
    std::vector<VectorRange>& ranges,
    const BaseVector* vector,
    vector_size_t offset,
    vector_size_t size) {
  if (vector && size > 0) {
    ranges.push_back({vector, offset, size});
  }
}

// Collects child ranges for capacity and buffer ownership, using the whole
// child when all parent rows are included.
template <typename T>
void addChildRanges(
    std::vector<VectorRange>& ranges,
    const BaseVector* child,
    const T& parent,
    vector_size_t offset,
    vector_size_t size) {
  if (!child) {
    return;
  }
  if (offset == 0 && size == parent.size()) {
    addVectorRange(ranges, child, 0, child->size());
    return;
  }
  for (auto i = offset; i < offset + size; ++i) {
    if (!parent.isNullAt(i)) {
      addVectorRange(ranges, child, parent.offsetAt(i), parent.sizeAt(i));
    }
  }
}

template <>
void initializeVectorImpl<TypeKind::ARRAY>(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  vector_size_t size = 0;
  bool hasNulls = false;
  std::vector<VectorRange> elements;
  for (const auto& range : ranges) {
    auto* sourceVector = range.vector;
    size += range.size;
    hasNulls = hasNulls || sourceVector->mayHaveNulls();
    if (auto array = dynamic_cast<const ArrayVector*>(sourceVector)) {
      addChildRanges(
          elements, array->elements().get(), *array, range.offset, range.size);
    } else if (
        auto dict = dynamic_cast<const DictionaryVector<velox::ComplexType>*>(
            sourceVector)) {
      auto wrappedArray = dict->wrappedVector()->as<ArrayVector>();
      for (auto i = range.offset; i < range.offset + range.size; ++i) {
        if (dict->isNullAt(i)) {
          continue;
        }
        auto index = dict->wrappedIndex(i);
        addVectorRange(
            elements,
            wrappedArray->elements().get(),
            wrappedArray->offsetAt(index),
            wrappedArray->sizeAt(index));
      }
    } else {
      DWIO_ENSURE(
          sourceVector->isConstantEncoding() && sourceVector->mayHaveNulls(),
          "Unsupported encoding");
    }
  }

  detail::reset(vector, VectorEncoding::Simple::ARRAY, size, hasNulls);
  VectorPtr origElementsVector;
  if (vector) {
    auto& arrayVector = dynamic_cast<ArrayVector&>(*vector);
    origElementsVector = arrayVector.elements();
    detail::resetIfNotWritable(
        vector,
        arrayVector.nulls(),
        arrayVector.offsets(),
        arrayVector.sizes());
  }

  if (!vector) {
    auto arrayType =
        origElementsVector ? ARRAY(origElementsVector->type()) : type;
    vector = std::make_shared<ArrayVector>(
        &pool,
        arrayType,
        hasNulls ? AlignedBuffer::allocate<bool>(size, &pool) : nullptr,
        0 /* length */,
        AlignedBuffer::allocate<vector_size_t>(size, &pool),
        AlignedBuffer::allocate<vector_size_t>(size, &pool),
        origElementsVector,
        0 /* nullCount */);
  }
  origElementsVector.reset();

  initializeVectorFromRanges(
      vector->as<ArrayVector>()->elements(),
      type->asArray().elementType(),
      pool,
      elements);
}

void initializeMapVectorImpl(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges,
    std::optional<vector_size_t> sizeOverride) {
  vector_size_t size = 0;
  bool hasNulls = false;
  std::vector<VectorRange> keys;
  std::vector<VectorRange> values;
  for (const auto& range : ranges) {
    auto* sourceVector = range.vector;
    size += range.size;
    hasNulls = hasNulls || sourceVector->mayHaveNulls();
    if (auto map = dynamic_cast<const MapVector*>(sourceVector)) {
      addChildRanges(
          keys, map->mapKeys().get(), *map, range.offset, range.size);
      addChildRanges(
          values, map->mapValues().get(), *map, range.offset, range.size);
    } else {
      DWIO_ENSURE(
          sourceVector->isConstantEncoding() && sourceVector->mayHaveNulls(),
          "Unsupported encoding");
    }
  }

  if (sizeOverride.has_value()) {
    size = sizeOverride.value();
  }

  detail::reset(vector, VectorEncoding::Simple::MAP, size, hasNulls);
  VectorPtr origKeysVector;
  VectorPtr origValuesVector;
  if (vector) {
    auto& mapVector = dynamic_cast<MapVector&>(*vector);
    origKeysVector = mapVector.mapKeys();
    origValuesVector = mapVector.mapValues();
    detail::resetIfNotWritable(
        vector, mapVector.nulls(), mapVector.offsets(), mapVector.sizes());
  }

  if (!vector) {
    // When read-string-as-row flag is on, string readers produce ROW(BIGINT,
    // BIGINT) type instead of VARCHAR or VARBINARY. In these cases, type_->type
    // is not the right type of the final vector.
    auto resultMapType =
        (origKeysVector == nullptr || origValuesVector == nullptr)
        ? type
        : MAP(origKeysVector->type(), origValuesVector->type());

    vector = std::make_shared<MapVector>(
        &pool,
        resultMapType,
        hasNulls ? AlignedBuffer::allocate<bool>(size, &pool) : nullptr,
        0 /* length */,
        AlignedBuffer::allocate<vector_size_t>(size, &pool),
        AlignedBuffer::allocate<vector_size_t>(size, &pool),
        origKeysVector,
        origValuesVector,
        0 /* nullCount */);
  }
  origKeysVector.reset();
  origValuesVector.reset();

  auto& mapType = type->asMap();
  auto& mapVector = dynamic_cast<MapVector&>(*vector);
  initializeVectorFromRanges(
      mapVector.mapKeys(), mapType.keyType(), pool, keys);
  initializeVectorFromRanges(
      mapVector.mapValues(), mapType.valueType(), pool, values);
}

template <>
void initializeVectorImpl<TypeKind::MAP>(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  initializeMapVectorImpl(vector, type, pool, ranges, std::nullopt);
}

template <>
void initializeVectorImpl<TypeKind::ROW>(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  vector_size_t size = 0;
  bool hasNulls = false;
  auto& rowType = type->asRow();
  std::vector<std::vector<VectorRange>> fields{rowType.size()};
  for (const auto& range : ranges) {
    auto* sourceVector = range.vector;
    size += range.size;
    hasNulls = hasNulls || sourceVector->mayHaveNulls();
    auto& row = dynamic_cast<const RowVector&>(*sourceVector);
    for (size_t col = 0; col < rowType.size(); ++col) {
      fields.at(col).push_back(
          {row.childAt(col).get(), range.offset, range.size});
    }
  }

  detail::reset(vector, VectorEncoding::Simple::ROW, size, hasNulls);
  std::vector<VectorPtr> origChildren;
  if (vector) {
    auto& rowVector = dynamic_cast<RowVector&>(*vector);
    origChildren = rowVector.children();
    detail::resetIfNotWritable(vector, vector->nulls());
  } else {
    origChildren.resize(rowType.size());
  }

  if (!vector) {
    // When read-string-as-row flag is on, string readers produce ROW(BIGINT,
    // BIGINT) type instead of VARCHAR or VARBINARY. In these cases, type_->type
    // is not the right type of the final struct.
    std::vector<TypePtr> types;
    types.reserve(origChildren.size());
    for (auto i = 0; i < origChildren.size(); i++) {
      const auto& child = origChildren[i];
      if (child) {
        types.emplace_back(child->type());
      } else {
        types.emplace_back(type->childAt(i));
      }
    }

    vector = std::make_shared<RowVector>(
        &pool,
        ROW(std::move(types)),
        hasNulls ? AlignedBuffer::allocate<bool>(size, &pool, true) : nullptr,
        0 /* length */,
        origChildren,
        0 /* nullCount */);
  }
  origChildren.clear();

  auto& rowVector = dynamic_cast<RowVector&>(*vector);
  for (size_t col = 0; col < rowType.size(); ++col) {
    initializeVectorFromRanges(
        rowVector.childAt(col), rowType.childAt(col), pool, fields.at(col));
  }
}

void initializeVectorFromRanges(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<VectorRange>& ranges) {
  // Preserve read-string-as-row types when there are no source ranges.
  const auto resultType = ranges.empty() && vector ? vector->type() : type;
  VELOX_DYNAMIC_TYPE_DISPATCH(
      initializeVectorImpl,
      resultType->kind(),
      vector,
      resultType,
      pool,
      ranges);
}

} // namespace

void initializeMapVector(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<const BaseVector*>& vectors,
    std::optional<vector_size_t> sizeOverride) {
  initializeMapVectorImpl(
      vector, type, pool, wholeVectorRanges(vectors), sizeOverride);
}

void initializeVector(
    VectorPtr& vector,
    const TypePtr& type,
    memory::MemoryPool& pool,
    const std::vector<const BaseVector*>& vectors) {
  initializeVectorFromRanges(vector, type, pool, wholeVectorRanges(vectors));
}

// copy nulls from source to target, return number of nulls copied
vector_size_t copyNulls(
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  vector_size_t nulls = 0;
  // it's assumed that initVector is called before calling this method to
  // properly allocate/clear nulls buffer. So we only need to check against
  // target vector here.  We only call BaseVector::resize here to make sure
  // BaseVector::size() is only updated.
  target.BaseVector::resize(targetIndex + count, false);
  if (target.mayHaveNulls()) {
    auto tgtNulls = const_cast<uint64_t*>(target.rawNulls());
    if (source.isConstantEncoding()) {
      for (vector_size_t i = 0; i < count; ++i) {
        bits::setNull(tgtNulls, targetIndex + i);
      }
      nulls += count;
    } else if (auto srcNulls = source.rawNulls()) {
      for (vector_size_t i = 0; i < count; ++i) {
        if (bits::isBitNull(srcNulls, sourceIndex + i)) {
          ++nulls;
          bits::setNull(tgtNulls, targetIndex + i);
        } else {
          bits::clearNull(tgtNulls, targetIndex + i);
        }
      }
    } else {
      for (vector_size_t i = 0; i < count; ++i) {
        bits::clearNull(tgtNulls, targetIndex + i);
      }
    }
  }
  return nulls;
}

template <TypeKind K>
void copyImpl(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  // copy values if not all are nulls
  if (copyNulls(target, targetIndex, source, sourceIndex, count) != count) {
    using NativeType = typename velox::TypeTraits<K>::NativeType;
    auto& tgt = static_cast<FlatVector<NativeType>&>(target);
    auto& src = static_cast<const FlatVector<NativeType>&>(source);
    std::copy(
        src.rawValues() + sourceIndex,
        src.rawValues() + sourceIndex + count,
        const_cast<NativeType*>(tgt.rawValues()) + targetIndex);
  }
}

template <>
void copyImpl<TypeKind::BOOLEAN>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  // copy values if not all are nulls
  if (copyNulls(target, targetIndex, source, sourceIndex, count) != count) {
    auto& tgt = static_cast<FlatVector<bool>&>(target);
    auto& src = static_cast<const FlatVector<bool>&>(source);
    bits::copyBits(
        src.rawValues<uint64_t>(),
        sourceIndex,
        const_cast<uint64_t*>(tgt.rawValues<uint64_t>()),
        targetIndex,
        count);
  }
}

void copyStrings(
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  // copy values if not all are nulls
  if (copyNulls(target, targetIndex, source, sourceIndex, count) != count) {
    auto& tgt = static_cast<FlatVector<StringView>&>(target);
    auto& src = static_cast<const FlatVector<StringView>&>(source);
    std::copy(
        src.rawValues() + sourceIndex,
        src.rawValues() + sourceIndex + count,
        const_cast<StringView*>(tgt.rawValues()) + targetIndex);
  }
}

template <>
void copyImpl<TypeKind::VARCHAR>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  copyStrings(target, targetIndex, source, sourceIndex, count);
}

template <>
void copyImpl<TypeKind::VARBINARY>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  copyStrings(target, targetIndex, source, sourceIndex, count);
}

template <typename T>
vector_size_t nextChildOffset(T& target, vector_size_t index) {
  if (UNLIKELY(index <= 0)) {
    return 0;
  }

  --index;
  return target.rawOffsets()[index] + target.rawSizes()[index];
}

namespace {

// Keep offsets defined across null entries for the next append.
void initializeEmptyOffsets(
    ArrayVectorBase& target,
    vector_size_t targetIndex,
    vector_size_t count) {
  const auto childOffset = nextChildOffset(target, targetIndex);
  std::fill_n(
      const_cast<vector_size_t*>(target.rawOffsets()) + targetIndex,
      count,
      childOffset);
  std::fill_n(
      const_cast<vector_size_t*>(target.rawSizes()) + targetIndex, count, 0);
}

// Mark hidden fields null so their uninitialized values are never read.
void initializeNullRowChildren(
    RowVector& target,
    vector_size_t targetIndex,
    vector_size_t count) {
  const auto end = targetIndex + count;
  for (const auto& child : target.children()) {
    child->BaseVector::resize(end, false);
    bits::fillBits(child->mutableRawNulls(), targetIndex, end, bits::kNull);
    child->resetDataDependentFlags(nullptr);
    switch (child->typeKind()) {
      case TypeKind::ARRAY:
      case TypeKind::MAP:
        initializeEmptyOffsets(
            static_cast<ArrayVectorBase&>(*child), targetIndex, count);
        break;
      case TypeKind::ROW:
        initializeNullRowChildren(
            static_cast<RowVector&>(*child), targetIndex, count);
        break;
      default:
        break;
    }
  }
}

} // namespace

// copy offsets/lengths from source vector to target
template <typename T>
vector_size_t copyOffsets(
    T& target,
    vector_size_t targetIndex,
    const T& source,
    vector_size_t sourceIndex,
    vector_size_t count,
    vector_size_t& childOffset) {
  // Its expected that initVector is called before calling this method so the
  // offsets and sizes buffers are properly allocated. We only call
  // BaseVector::resize here to make sure BaseVector::size() is only updated.
  target.BaseVector::resize(targetIndex + count);
  auto tgtOffsets = const_cast<vector_size_t*>(target.rawOffsets());
  auto tgtSizes = const_cast<vector_size_t*>(target.rawSizes());
  auto srcSizes = source.rawSizes();
  childOffset = nextChildOffset(target, targetIndex);
  auto nextChildOffset = childOffset;
  // If there is null, process one at a time with null checks.
  if (copyNulls(target, targetIndex, source, sourceIndex, count) > 0) {
    auto tgtNulls = target.rawNulls();
    vector_size_t size;
    for (vector_size_t i = 0; i < count; ++i) {
      auto index = targetIndex + i;
      // We cannot track the last non-null index efficiently across copy
      // invocations. In order to make it easier for computing child offset, we
      // always fill offset/length even if value is null.
      tgtOffsets[index] = nextChildOffset;
      size = bits::isBitNull(tgtNulls, index) ? 0 : srcSizes[sourceIndex + i];
      tgtSizes[index] = size;
      nextChildOffset += size;
    }
  } else {
    std::copy(
        srcSizes + sourceIndex,
        srcSizes + sourceIndex + count,
        tgtSizes + targetIndex);
    for (vector_size_t i = 0; i < count; ++i) {
      auto index = targetIndex + i;
      tgtOffsets[index] = nextChildOffset;
      nextChildOffset += tgtSizes[index];
    }
  }
  return nextChildOffset;
}

// Copy offset from source constant vectors. For now this could only be null
// padded source vector, which are all nulls.
template <typename T>
void copyOffsetsFromConstInput(
    T& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  VELOX_DEBUG_ONLY const auto nullCount =
      copyNulls(target, targetIndex, source, sourceIndex, count);
  VELOX_DCHECK_EQ(nullCount, count, "Expecting constant null vector input");
  if (count > 0) {
    initializeEmptyOffsets(target, targetIndex, count);
  }
}

template <>
void copyImpl<TypeKind::ARRAY>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  auto& tgt = static_cast<ArrayVector&>(target);
  // Explicitly deal with constant null vectors.
  if (source.isConstantEncoding()) {
    copyOffsetsFromConstInput(tgt, targetIndex, source, sourceIndex, count);
    return;
  }

  if (source.encoding() == VectorEncoding::Simple::DICTIONARY) {
    auto dictSrc =
        static_cast<const DictionaryVector<velox::ComplexType>*>(&source);

    tgt.BaseVector::resize(targetIndex + count, false);
    auto tgtNulls = const_cast<uint64_t*>(tgt.rawNulls());
    auto tgtOffsets = const_cast<vector_size_t*>(tgt.rawOffsets());
    auto tgtSizes = const_cast<vector_size_t*>(tgt.rawSizes());
    auto childOffset = nextChildOffset(tgt, targetIndex);
    auto alphabet = dictSrc->wrappedVector()->as<ArrayVector>();
    for (auto idx = 0; idx < count; ++idx) {
      auto isNull = dictSrc->isNullAt(sourceIndex + idx);
      if (tgtNulls) {
        bits::setNull(tgtNulls, targetIndex + idx, isNull);
      }
      if (isNull) {
        tgtOffsets[targetIndex + idx] = childOffset;
        tgtSizes[targetIndex + idx] = 0;
      } else {
        auto wrappedIndex = dictSrc->wrappedIndex(sourceIndex + idx);
        tgtOffsets[targetIndex + idx] = childOffset;
        auto size = alphabet->sizeAt(wrappedIndex);
        tgtSizes[targetIndex + idx] = size;
        if (size > 0) {
          copy(
              type->asArray().elementType(),
              *tgt.elements(),
              childOffset,
              *alphabet->elements(),
              alphabet->offsetAt(wrappedIndex),
              size);
        }
        childOffset += size;
      }
    }
    return;
  }

  auto& src = static_cast<const ArrayVector&>(source);
  vector_size_t childOffset = 0;
  auto nextChildOffset =
      copyOffsets(tgt, targetIndex, src, sourceIndex, count, childOffset);
  auto size = nextChildOffset - childOffset;
  if (size > 0) {
    auto& arrayType = static_cast<const ArrayType&>(*type);
    // NOTE: We assume child values are placed continuously in the source
    // vector, which is the case if it's produced by the column reader
    copy(
        arrayType.elementType(),
        *tgt.elements(),
        childOffset,
        *src.elements(),
        src.rawOffsets()[sourceIndex],
        size);
  }
}

template <>
void copyImpl<TypeKind::MAP>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  auto& tgt = static_cast<MapVector&>(target);
  // Explicitly deal with constant null vectors.
  if (source.isConstantEncoding()) {
    copyOffsetsFromConstInput(tgt, targetIndex, source, sourceIndex, count);
    return;
  }
  auto& src = static_cast<const MapVector&>(source);
  vector_size_t childOffset = 0;
  auto nextChildOffset =
      copyOffsets(tgt, targetIndex, src, sourceIndex, count, childOffset);
  auto size = nextChildOffset - childOffset;
  if (size > 0) {
    auto& mapType = type->asMap();
    auto srcChildOffset = src.rawOffsets()[sourceIndex];
    // we assume child values are placed continuously in the source vector,
    // which is the case if it's produced by the column reader
    copy(
        mapType.keyType(),
        *tgt.mapKeys(),
        childOffset,
        *src.mapKeys(),
        srcChildOffset,
        size);
    copy(
        mapType.valueType(),
        *tgt.mapValues(),
        childOffset,
        *src.mapValues(),
        srcChildOffset,
        size);
  }
}

template <>
void copyImpl<TypeKind::ROW>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  auto& targetRow = static_cast<RowVector&>(target);
  if (copyNulls(target, targetIndex, source, sourceIndex, count) == count) {
    if (count > 0) {
      initializeNullRowChildren(targetRow, targetIndex, count);
    }
    return;
  }

  const auto& sourceRow = static_cast<const RowVector&>(source);
  const auto& rowType = type->asRow();
  for (size_t i = 0; i < sourceRow.childrenSize(); ++i) {
    copy(
        rowType.childAt(i),
        *targetRow.childAt(i),
        targetIndex,
        *sourceRow.childAt(i),
        sourceIndex,
        count);
  }
}

void copy(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex,
    vector_size_t count) {
  VELOX_DYNAMIC_TYPE_DISPATCH(
      copyImpl,
      type->kind(),
      type,
      target,
      targetIndex,
      source,
      sourceIndex,
      count);
}

// copy null from source to target, return true if the value copied is null
bool copyNull(
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  // it's assumed that initVector is called before calling this method to
  // properly allocate/clear nulls buffer. So we only need to check against
  // target vector here. We only call BaseVector::resize here to make sure
  // BaseVector::size() is only updated.
  target.BaseVector::resize(targetIndex + 1, false);
  if (target.mayHaveNulls()) {
    bool srcIsNull =
        (source.isConstantEncoding() ||
         (source.mayHaveNulls() &&
          bits::isBitNull(source.rawNulls(), sourceIndex)));
    bits::setNull(
        const_cast<uint64_t*>(target.rawNulls()), targetIndex, srcIsNull);
    return srcIsNull;
  }
  return false;
}

template <TypeKind K>
void copyOneImpl(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  // copy value if not null
  if (!copyNull(target, targetIndex, source, sourceIndex)) {
    using NativeType = typename velox::TypeTraits<K>::NativeType;
    auto& tgt = static_cast<FlatVector<NativeType>&>(target);
    auto& src = static_cast<const FlatVector<NativeType>&>(source);
    const_cast<NativeType*>(tgt.rawValues())[targetIndex] =
        src.rawValues()[sourceIndex];
  }
}

template <>
void copyOneImpl<TypeKind::BOOLEAN>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  // copy value if not null
  if (!copyNull(target, targetIndex, source, sourceIndex)) {
    auto& tgt = static_cast<FlatVector<bool>&>(target);
    auto& src = static_cast<const FlatVector<bool>&>(source);
    bits::setBit(
        const_cast<uint64_t*>(tgt.rawValues<uint64_t>()),
        targetIndex,
        bits::isBitSet(src.rawValues<uint64_t>(), sourceIndex));
  }
}

void copyString(
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  // copy value if not null
  if (!copyNull(target, targetIndex, source, sourceIndex)) {
    auto& tgt = static_cast<FlatVector<StringView>&>(target);
    auto& src = static_cast<const FlatVector<StringView>&>(source);
    const_cast<StringView*>(tgt.rawValues())[targetIndex] =
        src.rawValues()[sourceIndex];
  }
}

template <>
void copyOneImpl<TypeKind::VARCHAR>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  copyString(target, targetIndex, source, sourceIndex);
}

template <>
void copyOneImpl<TypeKind::VARBINARY>(
    const TypePtr& /* type */,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  copyString(target, targetIndex, source, sourceIndex);
}

// copy offset from source to target
template <typename T>
vector_size_t copyOffset(
    T& target,
    vector_size_t targetIndex,
    const T& source,
    vector_size_t sourceIndex,
    vector_size_t& childOffset) {
  // Its expected that initVector is called before calling this method so the
  // offsets and sizes buffers are properly allocated. We only call
  // BaseVector::resize here to make sure BaseVector::size() is only updated.
  target.BaseVector::resize(targetIndex + 1);
  auto tgtSizes = const_cast<vector_size_t*>(target.rawSizes());
  childOffset = nextChildOffset(target, targetIndex);
  const_cast<vector_size_t*>(target.rawOffsets())[targetIndex] = childOffset;
  // We cannot track the last non-null index efficiently across copy
  // invocations. In order to make it easier for computing child offset, we
  // always fill offset/length even if value is null.
  auto size = copyNull(target, targetIndex, source, sourceIndex)
      ? 0
      : source.rawSizes()[sourceIndex];
  tgtSizes[targetIndex] = size;
  return size;
}

// Copy offset from source constant vectors. For now this could only be null
// padded source vector, which are all nulls.
template <typename T>
void copyOffsetFromConstInput(
    T& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  copyNull(target, targetIndex, source, sourceIndex);
  initializeEmptyOffsets(target, targetIndex, 1);
}

template <>
void copyOneImpl<TypeKind::ARRAY>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  copyImpl<TypeKind::ARRAY>(type, target, targetIndex, source, sourceIndex, 1);
}

template <>
void copyOneImpl<TypeKind::MAP>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  auto& tgt = static_cast<MapVector&>(target);
  if (source.isConstantEncoding()) {
    // We already checked in initializeVector that constant source
    // vectors are constant null vectors.
    copyOffsetFromConstInput(tgt, targetIndex, source, sourceIndex);
    return;
  }
  auto& src = static_cast<const MapVector&>(source);
  vector_size_t childOffset = 0;
  auto size = copyOffset(tgt, targetIndex, src, sourceIndex, childOffset);
  if (size > 0) {
    auto& mapType = static_cast<const MapType&>(*type);
    auto srcChildOffset = src.rawOffsets()[sourceIndex];
    // we assume child values are placed continuously in the source vector,
    // which is the case if it's produced by the column reader
    copy(
        mapType.keyType(),
        *tgt.mapKeys(),
        childOffset,
        *src.mapKeys(),
        srcChildOffset,
        size);
    copy(
        mapType.valueType(),
        *tgt.mapValues(),
        childOffset,
        *src.mapValues(),
        srcChildOffset,
        size);
  }
}

template <>
void copyOneImpl<TypeKind::ROW>(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  auto& targetRow = static_cast<RowVector&>(target);
  if (copyNull(target, targetIndex, source, sourceIndex)) {
    initializeNullRowChildren(targetRow, targetIndex, 1);
    return;
  }

  const auto& sourceRow = static_cast<const RowVector&>(source);
  const auto& rowType = type->asRow();
  for (size_t i = 0; i < sourceRow.childrenSize(); ++i) {
    copyOne(
        rowType.childAt(i),
        *targetRow.childAt(i),
        targetIndex,
        *sourceRow.childAt(i),
        sourceIndex);
  }
}

void copyOne(
    const TypePtr& type,
    BaseVector& target,
    vector_size_t targetIndex,
    const BaseVector& source,
    vector_size_t sourceIndex) {
  VELOX_DYNAMIC_TYPE_DISPATCH(
      copyOneImpl,
      type->kind(),
      type,
      target,
      targetIndex,
      source,
      sourceIndex);
}

} // namespace facebook::velox::dwio::common::flatmap
