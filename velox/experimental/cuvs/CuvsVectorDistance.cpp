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

#include "velox/experimental/cuvs/CuvsVectorDistance.h"

#include "velox/common/base/BitUtil.h"
#include "velox/functions/Registerer.h"
#include "velox/functions/prestosql/DistanceFunctions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace facebook::velox::functions::prestosql {
namespace {

using detail::VectorDistanceMetric;

template <typename T>
struct ArrayInput {
  const ArrayVector* arrays;
  const FlatVector<T>* elements;
  std::optional<vector_size_t> constantRow;

  vector_size_t index(vector_size_t row) const {
    return constantRow.value_or(row);
  }

  bool hasRowNullMask() const {
    return !constantRow && arrays->mayHaveNulls();
  }

  std::optional<vector_size_t> firstWidth(const SelectivityVector& rows) const {
    const auto first = index(rows.begin());
    if (!hasRowNullMask() || !arrays->isNullAt(first)) {
      return arrays->sizeAt(first);
    }

    std::optional<vector_size_t> width;
    rows.testSelected([&](vector_size_t row) {
      if (arrays->isNullAt(row)) {
        return true;
      }
      width = arrays->sizeAt(row);
      return false;
    });
    return width;
  }
};

template <typename T>
std::optional<ArrayInput<T>> arrayInput(
    const VectorPtr& arg,
    vector_size_t row) {
  std::optional<vector_size_t> constantRow;
  const auto* arrays = arg->as<ArrayVector>();
  if (arg->isConstantEncoding()) {
    if (arg->isNullAt(row)) {
      return std::nullopt;
    }
    arrays = arg->wrappedVector()->as<ArrayVector>();
    constantRow = arg->wrappedIndex(row);
  }
  if (!arrays) {
    return std::nullopt;
  }
  const auto* elements = arrays->elements()->as<FlatVector<T>>();
  if (!elements) {
    return std::nullopt;
  }
  return ArrayInput<T>{arrays, elements, constantRow};
}

detail::HostValidityMask
validityMask(const uint64_t* mask, int64_t begin, int64_t size) {
  if (!mask || size == 0) {
    return {};
  }
  // Velox and cuVS both use least-significant-bit-first validity masks.
  const auto bitOffset = begin % 8;
  const auto* start = reinterpret_cast<const std::byte*>(mask) + begin / 8;
  return {{start, static_cast<size_t>((bitOffset + size + 7) / 8)}, bitOffset};
}

struct DenseRange {
  vector_size_t firstRow;
  int64_t rows;
  int64_t offset;
};

template <typename T>
std::optional<DenseRange> denseRange(
    const ArrayInput<T>& input,
    const SelectivityVector& rows,
    vector_size_t selectedCount,
    int64_t width) {
  if (!input.constantRow && selectedCount != rows.end() - rows.begin()) {
    return std::nullopt;
  }
  const auto first = input.index(rows.begin());
  const auto end = input.constantRow ? first + 1 : rows.end();
  const bool hasRowNullMask = input.hasRowNullMask();
  if (hasRowNullMask && input.arrays->isNullAt(first)) {
    return std::nullopt;
  }
  const int64_t offset = input.arrays->offsetAt(first);
  if (offset < 0 || offset + (end - first) * width > input.elements->size()) {
    return std::nullopt;
  }
  for (auto row = first + 1; row < end; ++row) {
    if ((hasRowNullMask && input.arrays->isNullAt(row)) ||
        input.arrays->sizeAt(row) != width ||
        input.arrays->offsetAt(row) != offset + (row - first) * width) {
      return std::nullopt;
    }
  }
  return DenseRange{first, end - first, offset};
}

struct MatrixStorage {
  std::vector<float> values;
  std::vector<uint64_t> rowValidity;
  std::vector<uint64_t> elementValidity;
};

template <typename T>
void copyElements(
    const FlatVector<T>& elements,
    vector_size_t offset,
    std::span<float> destination) {
  if (destination.empty()) {
    return;
  }
  const auto* source = elements.rawValues() + offset;
  if constexpr (std::is_same_v<T, float>) {
    std::memcpy(destination.data(), source, destination.size_bytes());
  } else {
    // The CPU FAISS overload for DOUBLE also casts each input to float.
    if (const auto* mask = elements.rawNulls()) {
      const auto end = offset + static_cast<vector_size_t>(destination.size());
      bits::forEachSetBit(mask, offset, end, [&](vector_size_t index) {
        const auto i = index - offset;
        destination[i] = static_cast<float>(source[i]);
      });
    } else {
      std::copy_n(source, destination.size(), destination.data());
    }
  }
}

template <typename T>
detail::FloatMatrix denseMatrix(
    const ArrayInput<T>& input,
    const DenseRange& range,
    int64_t width,
    MatrixStorage& storage) {
  detail::FloatMatrix matrix{
      {},
      range.rows,
      validityMask(input.arrays->rawNulls(), range.firstRow, range.rows),
      validityMask(
          input.elements->rawNulls(), range.offset, range.rows * width)};
  const auto size = range.rows * width;
  if (size == 0) {
    return matrix;
  }
  if constexpr (std::is_same_v<T, float>) {
    matrix.values = {
        input.elements->rawValues() + range.offset, static_cast<size_t>(size)};
  } else {
    if (!matrix.elementValidity.bytes.empty()) {
      storage.values.resize(size);
      copyElements(*input.elements, range.offset, storage.values);
    } else {
      const auto* start = input.elements->rawValues() + range.offset;
      storage.values.assign(start, start + size);
    }
    matrix.values = storage.values;
  }
  return matrix;
}

// NULL arrays can leave holes in the selection or occupy no element storage.
// Pack the selected rows in order to give cuVS a fixed-width matrix.
template <typename T>
std::optional<detail::FloatMatrix> packMatrix(
    const ArrayInput<T>& input,
    const SelectivityVector& rows,
    vector_size_t selectedCount,
    int64_t width,
    MatrixStorage& storage) {
  const auto rowCount = input.constantRow ? 1 : selectedCount;
  const auto elementCount = rowCount * width;
  if (elementCount > std::numeric_limits<vector_size_t>::max()) {
    return std::nullopt;
  }

  // Validate before allocating space for a fixed-width copy of the batch.
  const auto fits = [&](vector_size_t row) {
    if (input.arrays->isNullAt(row)) {
      return true;
    }
    const int64_t offset = input.arrays->offsetAt(row);
    return input.arrays->sizeAt(row) == width && offset >= 0 &&
        offset + width <= input.elements->size();
  };
  const auto fixedWidth =
      input.constantRow ? fits(*input.constantRow) : rows.testSelected(fits);
  if (!fixedWidth) {
    return std::nullopt;
  }

  storage.values.resize(elementCount);
  if (input.hasRowNullMask()) {
    storage.rowValidity.resize(bits::nwords(rowCount));
  }
  const auto* sourceMask = input.elements->rawNulls();
  if (sourceMask && elementCount > 0) {
    storage.elementValidity.resize(bits::nwords(elementCount));
  }

  vector_size_t position = 0;
  const auto appendRow = [&](vector_size_t row) {
    const auto index = position++;
    if (input.arrays->isNullAt(row)) {
      return;
    }
    const auto offset = input.arrays->offsetAt(row);
    if (!storage.rowValidity.empty()) {
      bits::setBit(storage.rowValidity.data(), index);
    }
    copyElements(
        *input.elements,
        offset,
        std::span(storage.values).subspan(index * width, width));
    if (!storage.elementValidity.empty()) {
      bits::copyBits(
          sourceMask,
          offset,
          storage.elementValidity.data(),
          index * width,
          width);
    }
  };
  if (input.constantRow) {
    appendRow(*input.constantRow);
  } else {
    rows.applyToSelected(appendRow);
  }
  return detail::FloatMatrix{
      storage.values,
      rowCount,
      validityMask(
          storage.rowValidity.empty() ? nullptr : storage.rowValidity.data(),
          0,
          rowCount),
      validityMask(
          storage.elementValidity.empty() ? nullptr
                                          : storage.elementValidity.data(),
          0,
          elementCount)};
}

template <typename T>
class CuvsVectorDistance final : public exec::VectorFunction {
 public:
  CuvsVectorDistance(
      VectorDistanceMetric metric,
      std::unique_ptr<exec::VectorFunction> cpu)
      : metric_(metric), cpu_(std::move(cpu)) {}

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    if (!applyGpu(rows, args, outputType, context, result)) {
      cpu_->apply(rows, args, outputType, context, result);
    }
  }

 private:
  bool applyGpu(
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const {
    const auto begin = rows.begin();
    const auto size = rows.end() - begin;
    if (size <= 0) {
      return false;
    }
    const auto left = arrayInput<T>(args[0], begin);
    const auto right = arrayInput<T>(args[1], begin);
    if (!left || !right) {
      return false;
    }

    const auto rightWidth = right->firstWidth(rows);
    const int64_t width =
        left->firstWidth(rows).value_or(rightWidth.value_or(0));
    if (width < 0 || (rightWidth && width != *rightWidth)) {
      return false;
    }
    const auto selectedCount = rows.countSelected();
    const auto leftRange = denseRange(*left, rows, selectedCount, width);
    const auto rightRange = denseRange(*right, rows, selectedCount, width);
    const bool packed = !leftRange || !rightRange;
    if (packed && !left->hasRowNullMask() && !right->hasRowNullMask()) {
      return false;
    }

    std::vector<float> scores;
    std::vector<uint32_t> validity;
    try {
      MatrixStorage leftStorage, rightStorage;
      const auto x = leftRange
          ? denseMatrix(*left, *leftRange, width, leftStorage)
          : packMatrix(*left, rows, selectedCount, width, leftStorage);
      if (!x) {
        return false;
      }
      const auto y = rightRange
          ? denseMatrix(*right, *rightRange, width, rightStorage)
          : packMatrix(*right, rows, selectedCount, width, rightStorage);
      if (!y) {
        return false;
      }

      scores.resize(std::max(x->rows, y->rows));
      if (x->hasValidity() || y->hasValidity()) {
        validity.resize((scores.size() + 31) / 32);
      }
      if (!detail::tryCuvsVectorDistance(
              metric_, *x, *y, width, scores, validity)) {
        return false;
      }
    } catch (const std::bad_alloc&) {
      return false;
    }

    context.ensureWritable(rows, outputType, result);
    auto* values = result->as<FlatVector<T>>()->mutableRawValues();
    const bool cosine = metric_ == VectorDistanceMetric::kCosine;
    result->clearNulls(rows);
    if (packed || !validity.empty()) {
      size_t index = 0;
      rows.applyToSelected([&](vector_size_t row) {
        const auto score = scores.size() == 1 ? 0 : index++;
        if (!validity.empty() &&
            ((validity[score / 32] >> (score % 32)) & 1) == 0) {
          result->setNull(row, true);
        } else {
          values[row] = cosine ? 1.0f - scores[score] : scores[score];
        }
      });
    } else if (scores.size() == 1) {
      // Two constant operands produce one score for the whole selection.
      std::fill_n(values + begin, size, cosine ? 1.0f - scores[0] : scores[0]);
    } else if (cosine) {
      std::transform(
          scores.begin(), scores.end(), values + begin, [](float distance) {
            return 1.0f - distance;
          });
    } else {
      std::copy(scores.begin(), scores.end(), values + begin);
    }
    return true;
  }

  const VectorDistanceMetric metric_;
  const std::unique_ptr<exec::VectorFunction> cpu_;
};

template <typename Holder, typename T, VectorDistanceMetric metric>
class CuvsDistanceFactory final
    : public exec::SimpleFunctionAdapterFactoryImpl<Holder> {
 public:
  std::unique_ptr<exec::VectorFunction> createVectorFunction(
      const std::vector<TypePtr>& inputTypes,
      const std::vector<VectorPtr>& constantInputs,
      const core::QueryConfig& config,
      memory::MemoryPool* memoryPool) const override {
    auto cpu =
        exec::SimpleFunctionAdapterFactoryImpl<Holder>::createVectorFunction(
            inputTypes, constantInputs, config, memoryPool);
    if (!detail::hasCudaDevice()) {
      return cpu;
    }
    return std::make_unique<CuvsVectorDistance<T>>(metric, std::move(cpu));
  }
};

template <
    template <class> typename Function,
    typename T,
    VectorDistanceMetric metric>
void registerDistance(const std::string& name, std::string_view defaultOwner) {
  using Holder = SimpleFunctionHolder<Function, T, Array<T>, Array<T>>;
  exec::mutableSimpleFunctions()
      .registerFunction<CuvsDistanceFactory<Holder, T, metric>>(
          {name}, {}, true, defaultOwner);
}

} // namespace

void registerCuvsVectorDistanceFunctions(
    const std::string& prefix,
    std::string_view defaultOwner) {
  const auto cosine = prefix + "cosine_similarity";
  registerDistance<
      CosineSimilarityFunctionFloatArray,
      float,
      VectorDistanceMetric::kCosine>(cosine, defaultOwner);
  registerDistance<
      CosineSimilarityFunctionArray,
      double,
      VectorDistanceMetric::kCosine>(cosine, defaultOwner);
  const auto dot = prefix + "dot_product";
  registerDistance<
      DotProductFloatArray,
      float,
      VectorDistanceMetric::kDotProduct>(dot, defaultOwner);
  registerDistance<DotProductArray, double, VectorDistanceMetric::kDotProduct>(
      dot, defaultOwner);
  const auto l2 = prefix + "l2_squared";
  registerDistance<
      L2SquaredFunctionFloatArray,
      float,
      VectorDistanceMetric::kL2Squared>(l2, defaultOwner);
  registerDistance<
      L2SquaredFunctionDoubleArray,
      double,
      VectorDistanceMetric::kL2Squared>(l2, defaultOwner);
}

} // namespace facebook::velox::functions::prestosql
