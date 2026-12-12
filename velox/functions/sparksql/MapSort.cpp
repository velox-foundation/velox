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

#include "velox/expression/VectorFunction.h"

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
    // The evaluator passes a function of one argument a flat or a constant
    // input. A constant has one map, which is sorted once.
    const auto& input = args[0];
    if (input->isConstantEncoding()) {
      const auto index = input->wrappedIndex(rows.begin());
      exec::LocalSingleRow singleRow(context, index);
      auto sorted = sortMaps(
          BaseVector::wrappedVectorShared(input),
          *singleRow,
          outputType,
          context);
      context.moveOrCopyResult(
          BaseVector::wrapInConstant(rows.end(), index, sorted), rows, result);
      return;
    }
    context.moveOrCopyResult(
        sortMaps(input, rows, outputType, context), rows, result);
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

 private:
  // Returns a map with the maps of 'input' in 'rows' sorted, and no entries in
  // the other rows.
  static MapVectorPtr sortMaps(
      const VectorPtr& input,
      const SelectivityVector& rows,
      const TypePtr& outputType,
      exec::EvalCtx& context) {
    auto* pool = context.pool();
    MapVectorPtr map;
    if (input->encoding() == VectorEncoding::Simple::FLAT_MAP) {
      // A FlatMapVector has no entry offsets to sort. Copy only the rows to
      // sort into a MapVector.
      map = BaseVector::create<MapVector>(outputType, rows.end(), pool);
      map->copy(input.get(), rows, nullptr);
    } else {
      const auto* inputMap = input->as<MapVector>();
      VELOX_CHECK_NOT_NULL(
          inputMap,
          "map_sort not supported for encoding: {}",
          input->encoding());
      // A map over the input's entries, with the offsets and sizes of the rows
      // to sort.
      BufferPtr offsets = allocateOffsets(rows.end(), pool);
      BufferPtr sizes = allocateSizes(rows.end(), pool);
      auto* rawOffsets = offsets->asMutable<vector_size_t>();
      auto* rawSizes = sizes->asMutable<vector_size_t>();
      rows.applyToSelected([&](vector_size_t row) {
        rawOffsets[row] = inputMap->offsetAt(row);
        rawSizes[row] = inputMap->sizeAt(row);
      });
      map = std::make_shared<MapVector>(
          pool,
          outputType,
          nullptr,
          rows.end(),
          std::move(offsets),
          std::move(sizes),
          inputMap->mapKeys(),
          inputMap->mapValues());
    }
    // The other rows are empty, so canonicalize() sorts only the rows to sort.
    MapVector::canonicalize(map, /*useStableSort=*/true);
    return map;
  }
};
} // namespace

void registerMapSortFunction(const std::string& name) {
  exec::registerVectorFunction(
      name, MapSortFunction::signatures(), std::make_unique<MapSortFunction>());
}

} // namespace facebook::velox::functions::sparksql
