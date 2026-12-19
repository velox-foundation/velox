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
#include "velox/functions/sparksql/Size.h"

#include <cstring>

#include "velox/expression/VectorFunction.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatMapVector.h"

namespace facebook::velox::functions::sparksql {
namespace {

void countFlatMapSizes(
    const FlatMapVector& flatMap,
    const SelectivityVector& rows,
    const DecodedVector& decoded,
    int32_t* rawSizes) {
  rows.applyToSelected([&](vector_size_t row) { rawSizes[row] = 0; });
  for (column_index_t channel = 0; channel < flatMap.numDistinctKeys();
       ++channel) {
    const auto* inMap = flatMap.rawInMapsAt(channel);
    rows.applyToSelected([&](vector_size_t row) {
      rawSizes[row] += !inMap || bits::isBitSet(inMap, decoded.index(row));
    });
  }
}

// Computes ARRAY and MAP sizes with the legacy-null policy fixed at creation.
class SizeFunction final : public exec::VectorFunction {
 public:
  explicit SizeFunction(bool legacySizeOfNull)
      : legacySizeOfNull_(legacySizeOfNull) {}

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    VELOX_CHECK_EQ(args.size(), 2);
    const auto& input = args[0];

    context.ensureWritable(rows, outputType, result);
    auto* rawResult =
        result->asUnchecked<FlatVector<int32_t>>()->mutableRawValues();
    result->clearNulls(rows);

    if (input->encoding() == VectorEncoding::Simple::ARRAY ||
        input->encoding() == VectorEncoding::Simple::MAP) {
      const auto* rawSizes = input->asUnchecked<ArrayVectorBase>()->rawSizes();
      const auto* rawNulls = input->rawNulls();
      if (rawNulls != nullptr && !legacySizeOfNull_) {
        // Copy the bytes without interpreting sizes that may be unset for
        // null rows.
        rows.applyToSelected([&](vector_size_t row) {
          std::memcpy(rawResult + row, rawSizes + row, sizeof(*rawResult));
        });
        result->addNulls(rawNulls, rows);
        return;
      }
      applySizes(
          rows,
          rawNulls,
          [rawSizes](vector_size_t row) { return rawSizes[row]; },
          rawResult,
          *result);
      return;
    }

    exec::LocalDecodedVector decoded(context, *input, rows);
    const auto* base = decoded->base();
    const auto* collection = base->as<ArrayVectorBase>();
    const auto* rawSizes = collection ? collection->rawSizes() : nullptr;
    const auto* flatMap = base->as<FlatMapVector>();
    // Typed null constants need not have a collection base.
    if (collection == nullptr &&
        !(decoded->isConstantMapping() && decoded->isNullAt(0))) {
      VELOX_CHECK_NOT_NULL(
          flatMap,
          "Unsupported base vector encoding for Spark size: {}",
          base->encoding());
    }
    const auto* rawNulls = decoded->nulls(&rows);
    if (flatMap != nullptr) {
      exec::LocalSelectivityVector nonNullRowsHolder(context);
      const SelectivityVector* nonNullRows = &rows;
      if (rawNulls != nullptr) {
        nonNullRowsHolder.get(rows);
        nonNullRowsHolder->deselectNulls(rawNulls, rows.begin(), rows.end());
        nonNullRows = nonNullRowsHolder.get();
      }
      countFlatMapSizes(*flatMap, *nonNullRows, *decoded, rawResult);
      if (rawNulls == nullptr) {
        return;
      }
    }
    applySizes(
        rows,
        rawNulls,
        [&](vector_size_t row) {
          return rawSizes ? rawSizes[decoded->index(row)] : rawResult[row];
        },
        rawResult,
        *result);
  }

 private:
  // Preserves unselected rows while applying the configured null policy.
  template <typename TSizeAt>
  void applySizes(
      const SelectivityVector& rows,
      const uint64_t* rawNulls,
      const TSizeAt& sizeAt,
      int32_t* rawResult,
      BaseVector& result) const {
    if (rawNulls == nullptr) {
      rows.applyToSelected(
          [&](vector_size_t row) { rawResult[row] = sizeAt(row); });
      return;
    }

    if (legacySizeOfNull_) {
      rows.applyToSelected([&](vector_size_t row) {
        rawResult[row] = bits::isBitNull(rawNulls, row) ? -1 : sizeAt(row);
      });
      return;
    }

    // Wrapped null rows may not have a valid index into their base vector.
    rows.applyToSelected([&](vector_size_t row) {
      if (!bits::isBitNull(rawNulls, row)) {
        rawResult[row] = sizeAt(row);
      }
    });
    result.addNulls(rawNulls, rows);
  }

  // If true, returns -1 for null input. Otherwise, returns null.
  const bool legacySizeOfNull_;
};

std::vector<std::shared_ptr<exec::FunctionSignature>> sizeSignatures() {
  return {
      exec::FunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("integer")
          .argumentType("array(T)")
          .constantArgumentType("boolean")
          .build(),
      exec::FunctionSignatureBuilder()
          .typeVariable("K")
          .typeVariable("V")
          .returnType("integer")
          .argumentType("map(K,V)")
          .constantArgumentType("boolean")
          .build()};
}

// Captures the constant legacy-null policy when creating the function.
std::shared_ptr<exec::VectorFunction> makeSize(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& /*config*/) {
  try {
    VELOX_CHECK_EQ(inputArgs.size(), 2);
    const auto& legacySizeOfNull = inputArgs[1].constantValue;
    VELOX_CHECK_NOT_NULL(legacySizeOfNull);
    VELOX_USER_CHECK(
        !legacySizeOfNull->isNullAt(0),
        "legacySizeOfNull must be a non-null constant boolean: {}",
        name);
    return std::make_shared<SizeFunction>(
        legacySizeOfNull->asUnchecked<ConstantVector<bool>>()->valueAt(0));
  } catch (...) {
    return std::make_shared<exec::AlwaysFailingVectorFunction>(
        std::current_exception());
  }
}
} // namespace

void registerSize(const std::string& prefix) {
  exec::registerStatefulVectorFunction(
      prefix + "size",
      sizeSignatures(),
      makeSize,
      exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build());
}

} // namespace facebook::velox::functions::sparksql
