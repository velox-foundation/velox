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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/prestosql/VectorDistanceFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/type/Type.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/SimpleVector.h"

#include <optional>
#include <type_traits>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

// Returns the elements of a constant array argument, or nullopt when the
// argument is not constant, is null, or holds a null element.
template <typename T>
std::optional<std::vector<float>> constantArray(
    const core::TypedExprPtr& expr) {
  constexpr auto kind =
      std::is_same_v<T, double> ? TypeKind::DOUBLE : TypeKind::REAL;
  if (!expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  std::vector<float> values;
  if (constant->hasValueVector()) {
    const auto& vector = constant->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    const auto* arrays = vector->wrappedVector()->as<ArrayVector>();
    if (arrays == nullptr) {
      return std::nullopt;
    }
    const auto row = vector->wrappedIndex(0);
    const auto offset = arrays->offsetAt(row);
    const auto size = arrays->sizeAt(row);
    const auto* elements = arrays->elements()->as<SimpleVector<T>>();
    if (elements == nullptr) {
      return std::nullopt;
    }
    values.reserve(size);
    for (vector_size_t i = 0; i < size; ++i) {
      if (elements->isNullAt(offset + i)) {
        return std::nullopt;
      }
      values.push_back(static_cast<float>(elements->valueAt(offset + i)));
    }
    return values;
  }
  const auto& value = constant->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  for (const auto& element : value.array()) {
    if (element.isNull()) {
      return std::nullopt;
    }
    values.push_back(static_cast<float>(element.value<kind>()));
  }
  return values;
}

std::optional<std::vector<float>> constantArray(
    const core::TypedExprPtr& input,
    bool asDouble) {
  return asDouble ? constantArray<double>(input) : constantArray<float>(input);
}

const char* sizeMismatchMessage(VectorDistanceKind kind) {
  return kind == VectorDistanceKind::kDotProduct
      ? "Both array arguments must have identical sizes"
      : "Both arrays need to have identical size";
}

} // namespace

bool VectorDistanceFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if (inputs.size() != 2 ||
      (inputs[0]->isConstantKind() && inputs[1]->isConstantKind())) {
    return false;
  }
  const bool asDouble = expr->type()->kind() == TypeKind::DOUBLE;
  for (const auto& input : inputs) {
    if (input->isConstantKind() && !constantArray(input, asDouble)) {
      return false;
    }
  }
  return true;
}

VectorDistanceFunction::VectorDistanceFunction(
    VectorDistanceKind kind,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/)
    : kind_{kind},
      sizeMismatchMessage_{sizeMismatchMessage(kind)},
      doublePrecision_{expr->type()->kind() == TypeKind::DOUBLE} {
  const auto& inputs = expr->inputs();
  VELOX_CHECK_EQ(inputs.size(), 2);
  for (int i = 0; i < inputs.size(); ++i) {
    if (inputs[i]->isConstantKind()) {
      VELOX_CHECK_EQ(literalIndex_, -1);
      auto literal = constantArray(inputs[i], doublePrecision_);
      VELOX_CHECK(literal.has_value());
      literalIndex_ = i;
      literal_ = std::move(*literal);
    }
  }
}

ColumnOrView VectorDistanceFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto evaluate = [&]<typename T>() -> ColumnOrView {
    size_t nextColumn = 0;
    const auto operand = [&](int index) {
      if (index == literalIndex_) {
        return VectorDistanceOperand<T>{.constant = literal_};
      }
      return VectorDistanceOperand<T>{
          .column = asView(inputColumns.at(nextColumn++))};
    };
    const auto left = operand(0);
    const auto right = operand(1);
    auto result = vectorDistance(kind_, left, right, stream, mr);
    VELOX_USER_CHECK(!result.sizeMismatch, sizeMismatchMessage_);
    return std::move(result.column);
  };
  return doublePrecision_ ? evaluate.operator()<double>()
                          : evaluate.operator()<float>();
}

void registerVectorDistanceFunctions(const std::string& prefix) {
  const std::vector<exec::FunctionSignaturePtr> signatures{
      exec::FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("array(real)")
          .argumentType("array(real)")
          .build(),
      exec::FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("array(double)")
          .argumentType("array(double)")
          .build(),
  };
  const std::pair<const char*, VectorDistanceKind> functions[]{
      {"cosine_similarity", VectorDistanceKind::kCosineSimilarity},
      {"l2_squared", VectorDistanceKind::kL2Squared},
      {"dot_product", VectorDistanceKind::kDotProduct},
  };
  for (const auto& [name, kind] : functions) {
    registerCudfFunction(
        prefix + name,
        CudfFunctionSpec{
            .factory =
                [kind](
                    const std::string&,
                    const core::TypedExprPtr& expr,
                    memory::MemoryPool* pool,
                    const core::QueryConfig&) {
                  return std::make_shared<VectorDistanceFunction>(
                      kind, expr, pool);
                },
            .signatures = signatures,
            .canEvaluate =
                [](const core::TypedExprPtr& expr, const core::QueryConfig&) {
                  return VectorDistanceFunction::canEvaluate(expr);
                },
            .isVectorDistance = true});
  }
}

} // namespace facebook::velox::cudf_velox::prestosql
