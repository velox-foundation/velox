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

#include "velox/experimental/fb_dpp/tests/VeloxToWave.h"

#include <cuda_runtime.h> // @manual

#include "velox/vector/DecodedVector.h"

namespace facebook::velox::fb_dpp {
namespace {

template <typename T>
void copyToBuffer(T* destination, const std::vector<T>& source) {
  if (source.empty()) {
    return;
  }
  const auto error = cudaMemcpy(
      destination, source.data(), source.size() * sizeof(T), cudaMemcpyDefault);
  VELOX_CHECK_EQ(
      static_cast<int32_t>(error),
      static_cast<int32_t>(cudaSuccess),
      "cudaMemcpy failed: {}",
      cudaGetErrorString(error));
}

void copyNulls(const DecodedVector& decoded, wave::WaveVector& result) {
  if (!result.mayHaveNulls() || result.size() == 0) {
    return;
  }
  std::vector<uint8_t> flags(result.size());
  for (vector_size_t row = 0; row < result.size(); ++row) {
    flags[row] = decoded.isNullAt(row) ? wave::kNull : wave::kNotNull;
  }
  copyToBuffer(result.nulls(), flags);
}

template <TypeKind Kind>
void copyValues(const DecodedVector& decoded, wave::WaveVector& result) {
  using T = typename TypeTraits<Kind>::NativeType;
  if (result.size() == 0) {
    return;
  }
  std::vector<T> values(result.size());
  for (vector_size_t row = 0; row < result.size(); ++row) {
    values[row] = decoded.isNullAt(row) ? T{} : decoded.valueAt<T>(row);
  }
  copyToBuffer(result.values<T>(), values);
}

void copyArrays(
    const DecodedVector& decoded,
    wave::WaveVector& result,
    wave::GpuArena& arena) {
  const auto* base = decoded.base()->asUnchecked<ArrayVectorBase>();
  const auto size = result.size();
  std::vector<int32_t> offsets(size);
  std::vector<int32_t> sizes(size);
  for (vector_size_t row = 0; row < size; ++row) {
    if (!decoded.isNullAt(row)) {
      offsets[row] = base->offsetAt(decoded.index(row));
      sizes[row] = base->sizeAt(decoded.index(row));
    }
  }
  if (size > 0) {
    copyToBuffer(result.offsets(), offsets);
    copyToBuffer(result.sizes(), sizes);
  }
  std::vector<wave::WaveVectorPtr> children;
  if (const auto* arrays = dynamic_cast<const ArrayVector*>(base)) {
    children.push_back(veloxToWave(arrays->elements(), arena));
  } else {
    const auto* maps = base->asUnchecked<MapVector>();
    children.push_back(veloxToWave(maps->mapKeys(), arena));
    children.push_back(veloxToWave(maps->mapValues(), arena));
  }
  result.setChildren(std::move(children));
}

void copyFields(
    const DecodedVector& decoded,
    wave::WaveVector& result,
    wave::GpuArena& arena,
    memory::MemoryPool& pool) {
  const auto* base = decoded.base()->asUnchecked<RowVector>();
  const auto size = result.size();
  auto indices = allocateIndices(size, &pool);
  auto* rawIndices = indices->asMutable<vector_size_t>();
  for (vector_size_t row = 0; row < size; ++row) {
    rawIndices[row] = decoded.index(row);
  }
  std::vector<wave::WaveVectorPtr> children;
  for (const auto& field : base->children()) {
    children.push_back(veloxToWave(
        BaseVector::wrapInDictionary(nullptr, indices, size, field), arena));
  }
  result.setChildren(std::move(children));
}

} // namespace

wave::WaveVectorPtr veloxToWave(
    const VectorPtr& vector,
    wave::GpuArena& arena) {
  const DecodedVector decoded(*vector);
  auto result = std::make_unique<wave::WaveVector>(vector->type(), arena);
  result->resize(vector->size(), decoded.mayHaveNulls());
  copyNulls(decoded, *result);
  switch (vector->typeKind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ARRAY:
    case TypeKind::MAP:
      copyArrays(decoded, *result, arena);
      break;
    case TypeKind::ROW:
      copyFields(decoded, *result, arena, *vector->pool());
      break;
    case TypeKind::BIGINT:
      copyValues<TypeKind::BIGINT>(decoded, *result);
      break;
    case TypeKind::INTEGER:
      copyValues<TypeKind::INTEGER>(decoded, *result);
      break;
    case TypeKind::REAL:
      copyValues<TypeKind::REAL>(decoded, *result);
      break;
    case TypeKind::DOUBLE:
      copyValues<TypeKind::DOUBLE>(decoded, *result);
      break;
    default:
      VELOX_NYI("Unsupported type: {}", vector->type()->toString());
  }
  return result;
}

std::vector<wave::WaveVectorPtr> veloxToWave(
    const RowVectorPtr& input,
    wave::GpuArena& arena) {
  std::vector<wave::WaveVectorPtr> result;
  for (const auto& child : input->children()) {
    result.push_back(veloxToWave(child, arena));
  }
  return result;
}

std::vector<wave::WaveVector*> rawPointers(
    const std::vector<wave::WaveVectorPtr>& vectors) {
  std::vector<wave::WaveVector*> result;
  result.reserve(vectors.size());
  for (const auto& vector : vectors) {
    result.push_back(vector.get());
  }
  return result;
}

} // namespace facebook::velox::fb_dpp
