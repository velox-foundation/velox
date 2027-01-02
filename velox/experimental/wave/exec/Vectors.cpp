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

#include "velox/experimental/wave/exec/Vectors.h"

#include <atomic>
#include <numeric>
#include <optional>
#include "velox/experimental/wave/common/StringView.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::wave {

WaveVectorPtr allocateWaveVector(const BaseVector* source, GpuArena& arena) {
  auto result = WaveVector::create(source->type(), arena);
  result->resize(source->size(), source->mayHaveNulls());
  return result;
}

void ensureWaveVector(
    WaveVectorPtr& waveVector,
    const BaseVector* vector,
    GpuArena& arena) {
  if (!waveVector) {
    waveVector = allocateWaveVector(vector, arena);
  } else {
    waveVector->resize(vector->size(), vector->mayHaveNulls());
  }
}

void ensureWaveVector(
    WaveVectorPtr& waveVector,
    const TypePtr& type,
    vector_size_t size,
    bool nullable,
    GpuArena& arena) {
  if (!waveVector) {
    waveVector = WaveVector::create(type, arena);
  }
  waveVector->resize(size, nullable);
}

void ensureVectors(
    folly::Range<vector_size_t*> sizes,
    const std::vector<TypePtr>& types,
    folly::Range<bool*> nullable,
    std::vector<WaveVectorPtr> vectors,
    folly::Range<Operand*> operands,
    GpuArena& arena) {
  if (vectors.size() < operands.size()) {
    vectors.resize(operands.size());
  }
  for (auto i = 0; i < operands.size(); ++i) {
    vector_size_t size = sizes.size() > i ? sizes[i] : sizes.back();
    bool isNullable = nullable.empty() ? true
        : nullable.size() > i          ? nullable[i]
                                       : nullable.back();
    ensureWaveVector(vectors[i], types[i], size, isNullable, arena);
    vectors[i]->toOperand(&operands[i]);
  }
}

namespace {
// Fills 'target' with a copy of 'source'. The device memory is unified, so
// the host writes it directly, except for flat values, which are added to
// 'transfers'. The vectors the transfers read are kept in 'keepAlive' until
// the transfers are done.
void fillWaveVector(
    const BaseVector* source,
    WaveVector& target,
    std::vector<Transfer>& transfers,
    std::vector<VectorPtr>& keepAlive,
    GpuArena& arena,
    int64_t& totalBytes) {
  // The cases below read the buffers of flat, ROW, ARRAY and MAP vectors. A
  // dictionary or constant, e.g. a Velox operator's output, is copied flat.
  const auto encoding = source->encoding();
  if (encoding != VectorEncoding::Simple::FLAT &&
      encoding != VectorEncoding::Simple::ROW &&
      encoding != VectorEncoding::Simple::ARRAY &&
      encoding != VectorEncoding::Simple::MAP) {
    auto flat =
        BaseVector::create(source->type(), source->size(), source->pool());
    flat->copy(source, 0, 0, source->size());
    source = keepAlive.emplace_back(std::move(flat)).get();
  }
  const auto size = source->size();
  target.resize(size, source->mayHaveNulls());
  auto& type = source->type();
  // An empty vector, e.g. the elements of arrays that are all empty, has no
  // buffers, only children.
  if (size == 0 && !type->isRow() && !type->isArray() && !type->isMap()) {
    return;
  }
  if (auto* rawNulls = size > 0 ? source->rawNulls() : nullptr) {
    auto* nulls = target.nulls();
    for (auto i = 0; i < size; ++i) {
      nulls[i] = bits::isBitNull(rawNulls, i) ? kNull : kNotNull;
    }
    totalBytes += size;
  }
  switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN: {
      auto* flat = source->asUnchecked<FlatVector<bool>>();
      auto* values = target.values<bool>();
      for (auto i = 0; i < size; ++i) {
        values[i] = flat->valueAtFast(i);
      }
      totalBytes += size;
      return;
    }
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      auto* strings =
          source->asUnchecked<FlatVector<velox::StringView>>()->rawValues();
      int64_t numBytes = 0;
      for (auto i = 0; i < size; ++i) {
        if (!strings[i].isInline() && !source->isNullAt(i)) {
          numBytes += static_cast<int64_t>(strings[i].size());
        }
      }
      char* chars = nullptr;
      if (numBytes > 0) {
        auto buffer = arena.allocateBytes(numBytes);
        chars = buffer->as<char>();
        target.addStringBuffer(std::move(buffer));
      }
      auto* values = target.values<StringView>();
      for (auto i = 0; i < size; ++i) {
        if (source->isNullAt(i)) {
          memset(&values[i], 0, sizeof(StringView));
          continue;
        }
        memcpy(&values[i], &strings[i], sizeof(StringView));
        if (!strings[i].isInline()) {
          VELOX_CHECK_NOT_NULL(chars);
          memcpy(chars, strings[i].data(), strings[i].size());
          values[i].setData(chars);
          chars += strings[i].size();
        }
      }
      totalBytes += numBytes + static_cast<int64_t>(size * sizeof(StringView));
      return;
    }
    case TypeKind::ARRAY:
    case TypeKind::MAP: {
      auto* base = source->asUnchecked<ArrayVectorBase>();
      auto* rawOffsets = base->rawOffsets();
      auto* rawSizes = base->rawSizes();
      for (auto i = 0; i < size; ++i) {
        // 'size' > 0 here, so the offsets and sizes exist.
        const bool isNull = source->isNullAt(i);
        target.offsets()[i] = isNull ? 0 : rawOffsets[i];
        target.sizes()[i] = isNull ? 0 : rawSizes[i];
      }
      totalBytes += static_cast<int64_t>(2 * sizeof(int32_t) * size);
      std::vector<VectorPtr> sources;
      if (type->kind() == TypeKind::ARRAY) {
        sources.push_back(source->asUnchecked<ArrayVector>()->elements());
      } else {
        sources.push_back(source->asUnchecked<MapVector>()->mapKeys());
        sources.push_back(source->asUnchecked<MapVector>()->mapValues());
      }
      std::vector<std::unique_ptr<WaveVector>> children;
      for (auto& child : sources) {
        auto& flat = keepAlive.emplace_back(child);
        BaseVector::flattenVector(flat);
        children.push_back(WaveVector::create(flat->type(), arena));
        fillWaveVector(
            flat.get(),
            *children.back(),
            transfers,
            keepAlive,
            arena,
            totalBytes);
      }
      target.setChildren(std::move(children));
      return;
    }
    case TypeKind::ROW: {
      auto* row = source->asUnchecked<RowVector>();
      std::vector<std::unique_ptr<WaveVector>> children;
      for (auto& child : row->children()) {
        auto& flat = keepAlive.emplace_back(child);
        BaseVector::flattenVector(flat);
        children.push_back(WaveVector::create(flat->type(), arena));
        fillWaveVector(
            flat.get(),
            *children.back(),
            transfers,
            keepAlive,
            arena,
            totalBytes);
      }
      target.setChildren(std::move(children));
      return;
    }
    default: {
      auto bytes = size * type->cppSizeInBytes();
      if (source->values() == nullptr) {
        // A flat vector of only nulls may have no values.
        memset(target.values<char>(), 0, bytes);
        return;
      }
      transfers.emplace_back(
          source->values()->as<char>(), target.values<char>(), bytes);
      totalBytes += static_cast<int64_t>(bytes);
      return;
    }
  }
}
} // namespace

void transferVector(
    const BaseVector* source,
    int32_t index,
    std::vector<Transfer>& transfers,
    std::vector<VectorPtr>& keepAlive,
    std::vector<WaveVectorPtr>& waveVectors,
    std::vector<Operand>& operands,
    GpuArena& arena,
    int64_t& totalBytes) {
  if (waveVectors.size() <= index) {
    waveVectors.resize(index + 1);
  }
  if (!waveVectors[index]) {
    waveVectors[index] = WaveVector::create(source->type(), arena);
  }
  fillWaveVector(
      source, *waveVectors[index], transfers, keepAlive, arena, totalBytes);
  if (operands.size() <= index) {
    operands.resize(index + 1);
  }
  waveVectors[index]->toOperand(&operands[index]);
}

void vectorsToDevice(
    folly::Range<const BaseVector**> source,
    const OperandSet& ids,
    WaveStream& stream) {
  std::vector<Transfer> transfers;
  int64_t bytes = 0;
  std::vector<Operand> operandVector;
  std::vector<WaveVectorPtr> waveVectors;
  auto& arena = stream.arena();
  std::vector<VectorPtr> keepAlive;
  for (auto i = 0; i < source.size(); ++i) {
    transferVector(
        source[i],
        i,
        transfers,
        keepAlive,
        waveVectors,
        operandVector,
        arena,
        bytes);
  }
  Executable::startTransfer(
      ids, std::move(waveVectors), std::move(transfers), stream);
}

namespace {

std::vector<int32_t> iota(int32_t size) {
  std::vector<int32_t> rows(size);
  std::iota(rows.begin(), rows.end(), 0);
  return rows;
}

// A base and the rows of it for WaveVector::gatherFromVelox().
struct GatherSource {
  VectorPtr base;
  std::vector<int32_t> indices;
};

// The innermost base of 'vector', a dictionary over dictionaries, and its row
// for each row of 'vector', -1 for null rows, if gatherFromVelox() takes the
// base.
std::optional<GatherSource> gatherSource(const VectorPtr& vector) {
  if (vector->encoding() != VectorEncoding::Simple::DICTIONARY) {
    return std::nullopt;
  }
  auto base = vector;
  while (base->encoding() == VectorEncoding::Simple::DICTIONARY) {
    base = base->valueVector();
  }
  if (!WaveVector::canGather(*base)) {
    return std::nullopt;
  }
  SelectivityVector rows(vector->size());
  DecodedVector decoded(*vector, rows);
  VELOX_CHECK_EQ(
      static_cast<const void*>(decoded.base()),
      static_cast<const void*>(base.get()));
  GatherSource source{base, std::vector<int32_t>(vector->size())};
  bool identity = vector->size() == base->size();
  for (auto row = 0; row < vector->size(); ++row) {
    source.indices[row] = decoded.isNullAt(row) ? -1 : decoded.index(row);
    identity = identity && source.indices[row] == row;
  }
  if (identity) {
    // The base as it is, without a gather.
    source.indices.clear();
  }
  return source;
}

} // namespace

namespace {
std::atomic<int64_t> hostInputColumns{0};
} // namespace

int64_t numHostInputColumns() {
  return hostInputColumns;
}

void inputVectorsToDevice(
    const std::vector<VectorPtr>& source,
    std::vector<WaveVectorPtr> onDevice,
    const OperandSet& ids,
    WaveStream& stream) {
  // fromVelox() copies only null flags here, on a stream of its own.
  static thread_local auto nullsStream = std::make_unique<Stream>();
  std::vector<Transfer> transfers;
  int64_t bytes = 0;
  std::vector<Operand> operands;
  std::vector<WaveVectorPtr> waveVectors = std::move(onDevice);
  waveVectors.resize(source.size());
  std::vector<VectorPtr> flattened;
  flattened.reserve(source.size());
  auto& arena = stream.arena();
  for (auto i = 0; i < source.size(); ++i) {
    if (waveVectors[i] != nullptr) {
      continue;
    }
    if (WaveVector::isZeroCopy(*source[i])) {
      waveVectors[i] = WaveVector::fromVelox(*source[i], arena, *nullsStream);
      continue;
    }
    if (source[i]->encoding() == VectorEncoding::Simple::FLAT &&
        WaveVector::canGather(*source[i])) {
      // A copy on the device. Strings: the views are copied, the bytes stay.
      std::vector<int32_t> rows(source[i]->size());
      std::iota(rows.begin(), rows.end(), 0);
      waveVectors[i] =
          WaveVector::gatherFromVelox(source[i], rows, arena, *nullsStream);
      continue;
    }
    if (auto gather = gatherSource(source[i])) {
      waveVectors[i] =
          gather->indices.empty() && WaveVector::isZeroCopy(*gather->base)
          ? WaveVector::fromVelox(*gather->base, arena, *nullsStream)
          : WaveVector::gatherFromVelox(
                gather->base,
                gather->indices.empty() ? iota(gather->base->size())
                                        : gather->indices,
                arena,
                *nullsStream);
      continue;
    }
    ++hostInputColumns;
    // The transfers copy from 'flat' in startTransfer().
    auto& flat = flattened.emplace_back(source[i]);
    BaseVector::flattenVector(flat);
    transferVector(
        flat.get(),
        i,
        transfers,
        flattened,
        waveVectors,
        operands,
        arena,
        bytes);
  }
  // The operands are nullable if their vectors have null flags. A Velox
  // vector may have null flags and no nulls, e.g. a dictionary, whose device
  // copy then has none. A nullable operand would get null flags that nothing
  // writes when the stream sizes its vectors.
  int32_t column = 0;
  ids.forEach([&](int32_t id) {
    stream.setNullable(
        *stream.operandAt(id), waveVectors[column]->nulls() != nullptr);
    ++column;
  });
  Executable::startTransfer(
      ids, std::move(waveVectors), std::move(transfers), stream);
}

// Patches the position 'ofet' in 'code' to be a new uninitialized device
// array of int32_t of at least 'size' elements.
void allocateIndirection(
    GpuArena& arena,
    vector_size_t size,
    const WaveBufferPtr& code,
    int32_t offset);

} // namespace facebook::velox::wave
