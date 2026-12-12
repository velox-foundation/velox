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
#include "velox/functions/sparksql/MapSort.h"

#include <algorithm>
#include <numeric>

#include "velox/common/base/CheckedArithmetic.h"
#include "velox/expression/DecodedArgs.h"
#include "velox/expression/VectorFunction.h"
#include "velox/vector/FlatMapVector.h"

namespace facebook::velox::functions::sparksql {
namespace {

// Implements Spark's map_sort(map(K,V)) -> map(K,V). Sorts the entries of each
// map by key in ascending order. NULLs inside a key sort first, NaN is larger
// than every other value, and -0.0 equals 0.0. The sort is stable, so entries
// whose keys compare equal keep their order. Not callable in Spark SQL: Spark's
// optimizer inserts it before grouping or repartitioning by a map.
class MapSortFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    VELOX_CHECK_EQ(args.size(), 1, "map_sort requires one argument");

    exec::DecodedArgs decodedArgs(rows, args, context);
    const auto* decodedMap = decodedArgs.at(0);
    // A FlatMapVector has no entry offsets to sort. toMapVector() keeps its
    // row numbers, so the decoded indices still apply to the converted map.
    MapVectorPtr convertedMap;
    if (decodedMap->base()->encoding() == VectorEncoding::Simple::FLAT_MAP) {
      convertedMap =
          decodedMap->base()->asUnchecked<FlatMapVector>()->toMapVector();
    }
    const auto* baseMap =
        convertedMap ? convertedMap.get() : decodedMap->base()->as<MapVector>();
    VELOX_CHECK_NOT_NULL(
        baseMap,
        "map_sort not supported for encoding: {}",
        decodedMap->base()->encoding());
    const auto* rawOffsets = baseMap->rawOffsets();
    const auto* rawSizes = baseMap->rawSizes();
    const auto& keys = baseMap->mapKeys();

    // Rows can share entries, so the total can exceed vector_size_t. Fail
    // instead of allocating too few indices.
    vector_size_t numElements{0};
    rows.applyToSelected([&](vector_size_t row) {
      numElements = checkedPlus<vector_size_t>(
          numElements, rawSizes[decodedMap->index(row)]);
    });

    auto* pool = context.pool();
    BufferPtr indices = allocateIndices(numElements, pool);
    BufferPtr offsets = allocateOffsets(rows.end(), pool);
    BufferPtr sizes = allocateSizes(rows.end(), pool);
    auto* rawIndices = indices->asMutable<vector_size_t>();
    auto* rawNewOffsets = offsets->asMutable<vector_size_t>();
    auto* rawNewSizes = sizes->asMutable<vector_size_t>();

    static constexpr CompareFlags kFlags{
        .nullsFirst = true,
        .ascending = true,
        .equalsOnly = false,
        .nullHandlingMode = CompareFlags::NullHandlingMode::kNullAsValue,
    };

    vector_size_t offset{0};
    rows.applyToSelected([&](vector_size_t row) {
      const auto index = decodedMap->index(row);
      const auto size = rawSizes[index];
      auto* begin = rawIndices + offset;
      std::iota(begin, begin + size, rawOffsets[index]);
      std::stable_sort(
          begin, begin + size, [&](vector_size_t left, vector_size_t right) {
            return keys->compare(keys.get(), left, right, kFlags).value() < 0;
          });
      rawNewOffsets[row] = offset;
      rawNewSizes[row] = size;
      offset += size;
    });

    auto mapVector = std::make_shared<MapVector>(
        pool,
        outputType,
        nullptr,
        rows.end(),
        offsets,
        sizes,
        BaseVector::wrapInDictionary(nullptr, indices, numElements, keys),
        BaseVector::wrapInDictionary(
            nullptr, indices, numElements, baseMap->mapValues()),
        /*nullCount=*/std::nullopt,
        // kFlags are the default CompareFlags, the order MapVector expects of
        // sorted keys. Comparing the maps, or storing them as grouping keys of
        // a hash aggregation, then skips sorting each map again.
        /*sortedKeys=*/true);
    context.moveOrCopyResult(mapVector, rows, result);
  }

  static std::vector<std::shared_ptr<exec::FunctionSignature>> signatures() {
    // map(K,V) -> map(K,V)
    // K is orderable, which rejects a key type that is or contains a map, as
    // Spark does.
    return {
        exec::FunctionSignatureBuilder()
            .orderableTypeVariable("K")
            .typeVariable("V")
            .returnType("map(K,V)")
            .argumentType("map(K,V)")
            .build(),
    };
  }
};
} // namespace

void registerMapSortFunction(const std::string& name) {
  exec::registerVectorFunction(
      name, MapSortFunction::signatures(), std::make_unique<MapSortFunction>());
}

} // namespace facebook::velox::functions::sparksql
