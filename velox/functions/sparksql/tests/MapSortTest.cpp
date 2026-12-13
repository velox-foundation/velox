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
#include <algorithm>
#include <numeric>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

class MapSortTest : public SparkFunctionBaseTest {
 protected:
  // Spark's hash() of each map in 'maps', which depends on the order of the
  // entries. hash() reads a MapVector, so a flat map is copied into one first.
  std::vector<int32_t> hashes(const VectorPtr& maps) {
    auto hash = evaluate("hash(c0)", makeRowVector({toMapVector(maps)}));
    const auto* values = hash->as<SimpleVector<int32_t>>();
    std::vector<int32_t> result(hash->size());
    for (vector_size_t row = 0; row < hash->size(); ++row) {
      result[row] = values->valueAt(row);
    }
    return result;
  }

  // Returns 'maps' with the entries of each map in reverse order.
  VectorPtr reverseEntries(const VectorPtr& maps) {
    const auto map = toMapVector(maps);
    const auto numElements = map->mapKeys()->size();
    BufferPtr indices = allocateIndices(numElements, pool());
    auto* rawIndices = indices->asMutable<vector_size_t>();
    std::iota(rawIndices, rawIndices + numElements, 0);
    for (vector_size_t row = 0; row < map->size(); ++row) {
      if (!map->isNullAt(row)) {
        std::reverse(
            rawIndices + map->offsetAt(row),
            rawIndices + map->offsetAt(row) + map->sizeAt(row));
      }
    }
    return std::make_shared<MapVector>(
        pool(),
        map->type(),
        map->nulls(),
        map->size(),
        map->offsets(),
        map->sizes(),
        BaseVector::wrapInDictionary(
            nullptr, indices, numElements, map->mapKeys()),
        BaseVector::wrapInDictionary(
            nullptr, indices, numElements, map->mapValues()));
  }

  // Checks that 'expression' gives the rows of 'maps' and of 'maps' with
  // their entries reversed the same hash() in the rows where 'isSorted' is
  // true, or every row if it is null. Before, the rows of a map with two or
  // more entries hash differently. Returns the result for 'maps'.
  VectorPtr assertSameHashes(
      const VectorPtr& maps,
      const std::string& expression,
      const VectorPtr& condition = nullptr,
      const std::function<bool(vector_size_t)>& isSorted = nullptr) {
    const auto reversed = reverseEntries(maps);
    const auto before = hashes(maps);
    const auto beforeReversed = hashes(reversed);
    auto evaluateOn = [&](const VectorPtr& input) {
      return evaluate(
          expression,
          condition ? makeRowVector({input, condition})
                    : makeRowVector({input}));
    };
    const auto result = evaluateOn(maps);
    // Comparing maps ignores the order of their entries.
    assertEqualVectors(maps, result);
    const auto after = hashes(result);
    const auto afterReversed = hashes(evaluateOn(reversed));
    const auto map = toMapVector(maps);
    for (vector_size_t row = 0; row < maps->size(); ++row) {
      const bool hasTwoEntries = !map->isNullAt(row) && map->sizeAt(row) > 1;
      if (hasTwoEntries) {
        EXPECT_NE(before[row], beforeReversed[row])
            << "row " << row << ": " << maps->toString(row);
      }
      if (!isSorted || isSorted(row)) {
        EXPECT_EQ(after[row], afterReversed[row])
            << "row " << row << ": " << maps->toString(row);
      } else if (hasTwoEntries) {
        EXPECT_NE(after[row], afterReversed[row])
            << "row " << row << ": " << maps->toString(row);
      }
    }
    return result;
  }

  std::shared_ptr<MapVector> toMapVector(const VectorPtr& maps) {
    auto map =
        BaseVector::create<MapVector>(maps->type(), maps->size(), pool());
    map->copy(maps.get(), 0, 0, maps->size());
    return map;
  }

  static bool hasSortedKeys(const VectorPtr& vector) {
    const auto* base = vector->wrappedVector();
    if (base->encoding() == VectorEncoding::Simple::FLAT_MAP) {
      return base->as<FlatMapVector>()->hasSortedKeys();
    }
    return base->as<MapVector>()->hasSortedKeys();
  }

  VectorFuzzer::Options fuzzerOptions() const {
    VectorFuzzer::Options options;
    options.vectorSize = 100;
    options.nullRatio = 0.1;
    options.containerVariableLength = true;
    return options;
  }

  // Map types whose keys compare in different ways.
  const std::vector<TypePtr> kMapTypes{
      MAP(INTEGER(), VARCHAR()),
      MAP(VARCHAR(), ARRAY(BIGINT())),
  };
};

TEST_F(MapSortTest, map) {
  VectorFuzzer fuzzer(fuzzerOptions(), pool());
  for (const auto& type : kMapTypes) {
    for (auto i = 0; i < 10; ++i) {
      auto input = fuzzer.fuzzFlat(type);
      ASSERT_EQ(input->encoding(), VectorEncoding::Simple::MAP);
      auto sorted = assertSameHashes(input, "map_sort(c0)");
      ASSERT_TRUE(hasSortedKeys(sorted));
    }
  }
}

TEST_F(MapSortTest, flatMap) {
  VectorFuzzer fuzzer(fuzzerOptions(), pool());
  for (const auto& type : kMapTypes) {
    for (auto i = 0; i < 10; ++i) {
      auto input = fuzzer.fuzzFlatMap(
          type->asMap().keyType(), type->asMap().valueType(), 100);
      auto sorted = evaluate("map_sort(c0)", makeRowVector({input}));
      // The result is a flat map with its distinct keys sorted, so it hashes
      // as the same maps with their entries in another order, sorted.
      ASSERT_EQ(sorted->encoding(), VectorEncoding::Simple::FLAT_MAP);
      ASSERT_TRUE(hasSortedKeys(sorted));
      assertEqualVectors(input, sorted);
      EXPECT_EQ(
          hashes(sorted),
          hashes(evaluate(
              "map_sort(c0)", makeRowVector({reverseEntries(input)}))));
    }
  }
}

TEST_F(MapSortTest, partialRows) {
  VectorFuzzer fuzzer(fuzzerOptions(), pool());
  for (const auto& type : kMapTypes) {
    for (auto i = 0; i < 10; ++i) {
      auto condition = fuzzer.fuzzFlatNotNull(BOOLEAN());
      auto* rawCondition = condition->asFlatVector<bool>();
      const auto isSorted = [&](vector_size_t row) {
        return rawCondition->valueAt(row);
      };
      auto map = fuzzer.fuzzFlat(type);
      assertSameHashes(map, "if(c1, map_sort(c0), c0)", condition, isSorted);

      // The rows of a flat map share one order of their keys, so the selected
      // rows are checked against the same maps with their entries reversed.
      auto flatMap = fuzzer.fuzzFlatMap(
          type->asMap().keyType(), type->asMap().valueType(), 100);
      const auto sorted = hashes(evaluate(
          "if(c1, map_sort(c0), c0)", makeRowVector({flatMap, condition})));
      const auto reversed = hashes(
          evaluate("map_sort(c0)", makeRowVector({reverseEntries(flatMap)})));
      for (vector_size_t row = 0; row < flatMap->size(); ++row) {
        if (isSorted(row)) {
          EXPECT_EQ(sorted[row], reversed[row])
              << "row " << row << ": " << flatMap->toString(row);
        }
      }
    }
  }
}

TEST_F(MapSortTest, sortedInput) {
  // A map or flat map whose keys are sorted is returned as it is.
  auto map = makeMapVectorFromJson<int32_t, int32_t>({"{2: 20, 1: 10}"});
  MapVector::canonicalize(map);
  ASSERT_EQ(evaluate("map_sort(c0)", makeRowVector({map})), map);

  auto flatMap = std::make_shared<FlatMapVector>(
      pool(),
      MAP(INTEGER(), INTEGER()),
      nullptr,
      2,
      makeFlatVector<int32_t>({1, 2}),
      std::vector<VectorPtr>{
          makeFlatVector<int32_t>({10, 11}), makeFlatVector<int32_t>({20, 21})},
      std::vector<BufferPtr>{},
      std::nullopt,
      /*sortedKeys=*/true);
  ASSERT_EQ(evaluate("map_sort(c0)", makeRowVector({flatMap})), flatMap);
}

TEST_F(MapSortTest, constantInput) {
  // Constant folding passes map_sort a constant map.
  auto data = makeRowVector({makeFlatVector<int32_t>({1, 2, 3})});
  auto sorted = evaluate("map_sort(map(2, 20, 1, 10))", data);
  ASSERT_TRUE(sorted->isConstantEncoding());
  ASSERT_TRUE(hasSortedKeys(sorted));
  assertEqualVectors(evaluate("map(2, 20, 1, 10)", data), sorted);
  EXPECT_NE(
      hashes(evaluate("map(2, 20, 1, 10)", data)),
      hashes(evaluate("map(1, 10, 2, 20)", data)));
  EXPECT_EQ(
      hashes(sorted), hashes(evaluate("map_sort(map(1, 10, 2, 20))", data)));
}

TEST_F(MapSortTest, mapKeysAreNotOrderable) {
  VELOX_ASSERT_THROW(
      evaluate(
          "map_sort(c0)",
          makeRowVector({makeMapVector(
              {0},
              makeMapVectorFromJson<int32_t, int32_t>({"{1: 1}"}),
              makeFlatVector<int32_t>({1}))})),
      "Scalar function signature is not supported");
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
