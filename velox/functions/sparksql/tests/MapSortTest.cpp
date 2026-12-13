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
#include <gmock/gmock.h>

#include <bit>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

class MapSortTest : public SparkFunctionBaseTest {
 protected:
  // Checks that 'sorted' has the entries of 'input', and keys in ascending
  // order in the rows where 'isSorted' is true, or every row if it is null.
  void assertSorted(
      const VectorPtr& input,
      const VectorPtr& sorted,
      const std::function<bool(vector_size_t)>& isSorted = nullptr) {
    // Comparing maps ignores the order of their entries.
    assertEqualVectors(input, sorted);
    // map_keys() reads a MapVector. Copying a flat map into one keeps the
    // order of its distinct keys.
    auto map = BaseVector::create(sorted->type(), sorted->size(), pool());
    map->copy(sorted.get(), 0, 0, sorted->size());
    auto keys = evaluate("map_keys(c0)", makeRowVector({map}));
    DecodedVector decodedKeys(*keys);
    const auto* arrays = decodedKeys.base()->as<ArrayVector>();
    const auto& elements = arrays->elements();
    for (vector_size_t row = 0; row < keys->size(); ++row) {
      if (decodedKeys.isNullAt(row) || (isSorted && !isSorted(row))) {
        continue;
      }
      const auto index = decodedKeys.index(row);
      const auto offset = arrays->offsetAt(index);
      for (auto i = offset + 1; i < offset + arrays->sizeAt(index); ++i) {
        ASSERT_LE(elements->compare(elements.get(), i - 1, i), 0)
            << "row " << row << ": " << sorted->toString(row);
      }
    }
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
      auto sorted = evaluate("map_sort(c0)", makeRowVector({input}));
      assertSorted(input, sorted);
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
      assertSorted(input, sorted);
      // The result is a flat map with its distinct keys sorted.
      ASSERT_EQ(sorted->encoding(), VectorEncoding::Simple::FLAT_MAP);
      ASSERT_TRUE(hasSortedKeys(sorted));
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
      for (const auto& input :
           {fuzzer.fuzzFlat(type),
            VectorPtr(fuzzer.fuzzFlatMap(
                type->asMap().keyType(), type->asMap().valueType(), 100))}) {
        auto result = evaluate(
            "if(c1, map_sort(c0), c0)", makeRowVector({input, condition}));
        assertSorted(input, result, isSorted);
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

TEST_F(MapSortTest, negativeZeroKeepsEntryOrder) {
  // A map with both -0.0 and 0.0 as keys exists when Spark doesn't normalize
  // map keys. The two keys compare equal, so they keep their order.
  auto input = makeMapVector(
      {0, 2},
      makeFlatVector<double>({0.0, -0.0, -0.0, 0.0}),
      makeFlatVector<int32_t>({1, 2, 2, 1}));
  auto data = makeRowVector({input});
  const auto kZero = std::bit_cast<uint64_t>(0.0);
  const auto kNegativeZero = std::bit_cast<uint64_t>(-0.0);
  EXPECT_THAT(
      elementBitPatterns(evaluate("map_keys(map_sort(c0))", data)),
      ::testing::ElementsAre(kZero, kNegativeZero, kNegativeZero, kZero));
  assertEqualVectors(
      makeArrayVector<int32_t>({{1, 2}, {2, 1}}),
      evaluate("map_values(map_sort(c0))", data));
}

TEST_F(MapSortTest, constantInput) {
  // Constant folding passes map_sort a constant map.
  auto data = makeRowVector({makeFlatVector<int32_t>({1, 2, 3})});
  auto result = evaluate("map_sort(map(2, 20, 1, 10))", data);
  ASSERT_TRUE(result->isConstantEncoding());
  ASSERT_TRUE(result->wrappedVector()->as<MapVector>()->hasSortedKeys());
  auto sorted = makeRowVector({result});
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[1, 2]", "[1, 2]", "[1, 2]"}),
      evaluate("map_keys(c0)", sorted));
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[10, 20]", "[10, 20]", "[10, 20]"}),
      evaluate("map_values(c0)", sorted));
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
