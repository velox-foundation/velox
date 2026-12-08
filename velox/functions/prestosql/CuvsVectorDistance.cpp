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

#include "velox/functions/prestosql/CuvsVectorDistance.h"

#include "velox/functions/Registerer.h"
#include "velox/functions/prestosql/DistanceFunctions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

#include <algorithm>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace facebook::velox::functions::prestosql {
namespace {

using detail::VectorDistanceMetric;

template <typename T>
struct DenseArrays {
  std::span<const T> values;
  int64_t rows;
  int64_t width;
};

template <typename T>
std::optional<DenseArrays<T>>
denseArrays(const VectorPtr& arg, vector_size_t begin, vector_size_t end) {
  const bool constant = arg->isConstantEncoding();
  const auto* arrays = arg->as<ArrayVector>();
  if (constant) {
    if (arg->isNullAt(begin)) {
      return std::nullopt;
    }
    arrays = arg->wrappedVector()->as<ArrayVector>();
    begin = arg->wrappedIndex(begin);
    end = begin + 1;
  }
  if (!arrays) {
    return std::nullopt;
  }

  const auto* values = arrays->elements()->as<FlatVector<T>>();
  const int64_t width = arrays->sizeAt(begin);
  const int64_t offset = arrays->offsetAt(begin);
  const int64_t elements = (end - begin) * width;
  if (!values || values->mayHaveNulls() || width < 0 || offset < 0 ||
      offset + elements > values->size()) {
    return std::nullopt;
  }
  for (auto row = begin + 1; row < end; ++row) {
    if (arrays->sizeAt(row) != width ||
        arrays->offsetAt(row) != offset + (row - begin) * width) {
      return std::nullopt;
    }
  }
  const auto data = elements == 0
      ? std::span<const T>{}
      : std::span<const T>(values->rawValues() + offset, elements);
  return DenseArrays<T>{data, end - begin, width};
}

template <typename T>
detail::FloatMatrix asFloatMatrix(
    const DenseArrays<T>& arrays,
    std::vector<float>& storage) {
  if constexpr (std::is_same_v<T, float>) {
    return {arrays.values, arrays.rows};
  } else {
    // The CPU FAISS overload for DOUBLE also casts each input to float.
    storage.assign(arrays.values.begin(), arrays.values.end());
    return {storage, arrays.rows};
  }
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
    const auto end = rows.end();
    const auto size = end - begin;
    if (size <= 0 || rows.countSelected() != size) {
      return false;
    }

    const auto left = denseArrays<T>(args[0], begin, end);
    const auto right = denseArrays<T>(args[1], begin, end);
    if (!left || !right || left->width != right->width) {
      return false;
    }

    std::vector<float> scores;
    try {
      std::vector<float> leftStorage;
      std::vector<float> rightStorage;
      const auto x = asFloatMatrix(*left, leftStorage);
      const auto y = asFloatMatrix(*right, rightStorage);
      scores.resize(std::max(x.rows, y.rows));
      if (!detail::tryCuvsVectorDistance(metric_, x, y, left->width, scores)) {
        return false;
      }
    } catch (const std::bad_alloc&) {
      return false;
    }

    context.ensureWritable(rows, outputType, result);
    auto* values = result->as<FlatVector<T>>()->mutableRawValues() + begin;
    const bool cosine = metric_ == VectorDistanceMetric::kCosine;
    if (scores.size() == 1) {
      // Two constant operands produce one score for the whole selection.
      std::fill_n(values, size, cosine ? 1.0f - scores[0] : scores[0]);
    } else if (cosine) {
      std::transform(scores.begin(), scores.end(), values, [](float distance) {
        return 1.0f - distance;
      });
    } else {
      std::copy(scores.begin(), scores.end(), values);
    }
    result->clearNulls(rows);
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
