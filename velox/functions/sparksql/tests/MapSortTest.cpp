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

#include <algorithm>
#include <bit>
#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/expression/VectorFunction.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

class MapSortTest : public SparkFunctionBaseTest {
 protected:
  // Checks the keys and values of map_sort(input) in entry order, which
  // comparing whole maps ignores. evaluate() peels a dictionary or constant
  // input, so the input is also passed to map_sort directly, as is.
  void testMapSort(
      const VectorPtr& input,
      const VectorPtr& expectedKeys,
      const VectorPtr& expectedValues) {
    auto data = makeRowVector({input});
    assertEqualVectors(expectedKeys, evaluate("map_keys(map_sort(c0))", data));
    assertEqualVectors(
        expectedValues, evaluate("map_values(map_sort(c0))", data));

    // A direct call skips the removal of null rows.
    for (vector_size_t row = 0; row < input->size(); ++row) {
      if (input->isNullAt(row)) {
        return;
      }
    }
    auto result = applyMapSort(input);
    ASSERT_TRUE(result->as<MapVector>()->hasSortedKeys());
    auto sorted = makeRowVector({result});
    assertEqualVectors(expectedKeys, evaluate("map_keys(c0)", sorted));
    assertEqualVectors(expectedValues, evaluate("map_values(c0)", sorted));
  }

  // Calls map_sort on 'input' directly, so a dictionary, constant or flat map
  // input reaches it as is.
  VectorPtr applyMapSort(const VectorPtr& input) {
    core::QueryConfig config({});
    auto function =
        exec::getVectorFunction("map_sort", {input->type()}, {nullptr}, config);
    exec::ExprSet exprSet({}, &execCtx_);
    auto inputRows = makeRowVector({});
    exec::EvalCtx evalCtx(&execCtx_, &exprSet, inputRows.get());
    SelectivityVector rows(input->size());
    std::vector<VectorPtr> args{input};
    VectorPtr result;
    function->apply(rows, args, input->type(), evalCtx, result);
    return result;
  }

  // A single-row map with the given keys and values.
  VectorPtr singleRowMap(const VectorPtr& keys, const VectorPtr& values) {
    return makeMapVector({0}, keys, values);
  }
};

TEST_F(MapSortTest, integerKeys) {
  // Built from flat keys and values, which keep the entry order.
  auto input = makeMapVector(
      {0, 3, 3, 4},
      makeFlatVector<int32_t>({3, 1, 2, -1, 20, -5, 0}),
      makeNullableFlatVector<std::string>(
          {"c", "a", "b", "x", "t", "m", std::nullopt}));
  testMapSort(
      input,
      makeArrayVectorFromJson<int32_t>(
          {"[1, 2, 3]", "[]", "[-1]", "[-5, 0, 20]"}),
      makeArrayVectorFromJson<std::string>(
          {R"(["a", "b", "c"])", "[]", R"(["x"])", R"(["m", null, "t"])"}));
}

TEST_F(MapSortTest, nullMap) {
  auto input = makeNullableMapVector<int64_t, int64_t>({
      {{{2, 20}, {1, 10}}},
      std::nullopt,
      {{{5, 50}}},
  });
  auto result = evaluate("map_sort(c0)", makeRowVector({input}));
  ASSERT_TRUE(result->isNullAt(1));
  testMapSort(
      input,
      makeNullableArrayVector<int64_t>({{{1, 2}}, std::nullopt, {{5}}}),
      makeNullableArrayVector<int64_t>({{{10, 20}}, std::nullopt, {{50}}}));
}

TEST_F(MapSortTest, stringKeys) {
  // Bytewise order: the empty string, then upper case before lower case.
  testMapSort(
      singleRowMap(
          makeFlatVector<std::string>({"b", "a", "B", ""}),
          makeFlatVector<int32_t>({1, 2, 3, 4})),
      makeArrayVectorFromJson<std::string>({R"(["", "B", "a", "b"])"}),
      makeArrayVectorFromJson<int32_t>({"[4, 3, 2, 1]"}));
}

TEST_F(MapSortTest, varbinaryKeys) {
  testMapSort(
      singleRowMap(
          makeFlatVector<std::string>({"\xFF", "\x01", ""}, VARBINARY()),
          makeFlatVector<int32_t>({1, 2, 3})),
      makeArrayVector<std::string>({{"", "\x01", "\xFF"}}, VARBINARY()),
      makeArrayVector<int32_t>({{3, 2, 1}}));
}

TEST_F(MapSortTest, booleanKeys) {
  testMapSort(
      singleRowMap(
          makeFlatVector<bool>({true, false}), makeFlatVector<int32_t>({1, 2})),
      makeArrayVector<bool>({{false, true}}),
      makeArrayVector<int32_t>({{2, 1}}));
}

TEST_F(MapSortTest, floatingPointKeys) {
  static constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
  static constexpr auto kInf = std::numeric_limits<double>::infinity();
  // NaN is larger than every other value.
  testMapSort(
      singleRowMap(
          makeFlatVector<double>({kNaN, 1.0, -1.0, -kInf}),
          makeFlatVector<int32_t>({1, 2, 3, 4})),
      makeArrayVector<double>({{-kInf, -1.0, 1.0, kNaN}}),
      makeArrayVector<int32_t>({{4, 3, 2, 1}}));

  static constexpr auto kNaNf = std::numeric_limits<float>::quiet_NaN();
  testMapSort(
      singleRowMap(
          makeFlatVector<float>({kNaNf, 2.5f, 0.0f}),
          makeFlatVector<int32_t>({1, 2, 3})),
      makeArrayVector<float>({{0.0f, 2.5f, kNaNf}}),
      makeArrayVector<int32_t>({{3, 2, 1}}));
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

TEST_F(MapSortTest, structKeys) {
  // A NULL field sorts first.
  auto keys = makeRowVector(
      {makeNullableFlatVector<int32_t>({1, std::nullopt, 1}),
       makeNullableFlatVector<std::string>({"z", "q", std::nullopt})});
  testMapSort(
      singleRowMap(keys, makeFlatVector<std::string>({"x", "y", "w"})),
      makeArrayVector(
          {0},
          makeRowVector(
              {makeNullableFlatVector<int32_t>({std::nullopt, 1, 1}),
               makeNullableFlatVector<std::string>({"q", std::nullopt, "z"})})),
      makeArrayVectorFromJson<std::string>({R"(["y", "w", "x"])"}));
}

TEST_F(MapSortTest, arrayKeys) {
  // Arrays compare element by element, a NULL element first, and a prefix
  // sorts before a longer array.
  auto keys = makeArrayVectorFromJson<int32_t>(
      {"[1, 2]", "[1]", "[0, 5]", "[1, null]"});
  testMapSort(
      singleRowMap(keys, makeFlatVector<std::string>({"a", "b", "c", "d"})),
      makeArrayVector(
          {0},
          makeArrayVectorFromJson<int32_t>(
              {"[0, 5]", "[1]", "[1, null]", "[1, 2]"})),
      makeArrayVectorFromJson<std::string>({R"(["c", "b", "d", "a"])"}));
}

TEST_F(MapSortTest, encodedInput) {
  auto map = makeMapVector(
      {0, 2},
      makeFlatVector<int32_t>({2, 1, 9, 7, 8}),
      makeFlatVector<int32_t>({20, 10, 90, 70, 80}));
  // Dictionary over the map: rows 1, 0, 1.
  auto dictionary = wrapInDictionary(makeIndices({1, 0, 1}), 3, map);
  testMapSort(
      dictionary,
      makeArrayVectorFromJson<int32_t>({"[7, 8, 9]", "[1, 2]", "[7, 8, 9]"}),
      makeArrayVectorFromJson<int32_t>(
          {"[70, 80, 90]", "[10, 20]", "[70, 80, 90]"}));

  auto constant = BaseVector::wrapInConstant(2, 1, map);
  testMapSort(
      constant,
      makeArrayVectorFromJson<int32_t>({"[7, 8, 9]", "[7, 8, 9]"}),
      makeArrayVectorFromJson<int32_t>({"[70, 80, 90]", "[70, 80, 90]"}));
}

TEST_F(MapSortTest, encodedKeysAndValues) {
  // Keys and values are dictionaries over their base vectors, and the values
  // have NULLs from the base and from the dictionary.
  auto keys = wrapInDictionary(
      makeIndices({4, 3, 2, 1, 0}),
      5,
      makeFlatVector<int32_t>({5, 1, 4, 2, 3}));
  auto valueNulls = makeNulls(5, [](auto row) { return row == 3; });
  auto values = BaseVector::wrapInDictionary(
      valueNulls,
      makeIndices({0, 1, 2, 3, 4}),
      5,
      makeNullableFlatVector<std::string>({"e", std::nullopt, "d", "b", "c"}));
  // Rows: {3: "e", 2: null, 4: "d"} and {1: null, 5: "c"}.
  auto input = makeMapVector({0, 3}, keys, values);
  testMapSort(
      input,
      makeArrayVectorFromJson<int32_t>({"[2, 3, 4]", "[1, 5]"}),
      makeArrayVectorFromJson<std::string>(
          {R"([null, "e", "d"])", R"([null, "c"])"}));

  // Constant values, NULL and not NULL.
  for (const auto& constantValue :
       {BaseVector::createNullConstant(VARCHAR(), 5, pool()),
        makeConstant<std::string>("v", 5)}) {
    auto expectedValue = constantValue->isNullAt(0) ? "null" : R"("v")";
    testMapSort(
        makeMapVector({0, 3}, keys, constantValue),
        makeArrayVectorFromJson<int32_t>({"[2, 3, 4]", "[1, 5]"}),
        makeArrayVectorFromJson<std::string>(
            {fmt::format("[{0}, {0}, {0}]", expectedValue),
             fmt::format("[{0}, {0}]", expectedValue)}));
  }
}

TEST_F(MapSortTest, flatMapInput) {
  auto flatMap = makeFlatMapVectorFromJson<int32_t, int64_t>(
      {"{3: 30, 1: 10, 2: null}", "null", "{}", "{2: 20}"});
  testMapSort(
      flatMap,
      makeArrayVectorFromJson<int32_t>({"[1, 2, 3]", "null", "[]", "[2]"}),
      makeArrayVectorFromJson<int64_t>(
          {"[10, null, 30]", "null", "[]", "[20]"}));

  // A dictionary over the flat map: rows 3, 0, 0.
  testMapSort(
      wrapInDictionary(makeIndices({3, 0, 0}), 3, flatMap),
      makeArrayVectorFromJson<int32_t>({"[2]", "[1, 2, 3]", "[1, 2, 3]"}),
      makeArrayVectorFromJson<int64_t>(
          {"[20]", "[10, null, 30]", "[10, null, 30]"}));
}

TEST_F(MapSortTest, flatMapFromMapFunction) {
  // map() builds a FlatMapVector for constant keys with this config.
  setGenerateConstantMapsAsFlatMaps(false);
  auto data = makeRowVector({
      makeFlatVector<int64_t>({20, 21}),
      makeFlatVector<int64_t>({10, 11}),
  });
  ASSERT_EQ(
      evaluate("map(2, c0, 1, c1)", data)->encoding(),
      VectorEncoding::Simple::FLAT_MAP);
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[1, 2]", "[1, 2]"}),
      evaluate("map_keys(map_sort(map(2, c0, 1, c1)))", data));
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[10, 20]", "[11, 21]"}),
      evaluate("map_values(map_sort(map(2, c0, 1, c1)))", data));
}

TEST_F(MapSortTest, totalSizeOverflow) {
  // 4,295,000 rows that all share the same 1,000 entries. The total is
  // 2^32 + 32,704, which would wrap to a small positive size.
  constexpr vector_size_t kNumRows = 4'295'000;
  constexpr vector_size_t kMapSize = 1'000;
  auto offsets = allocateOffsets(kNumRows, pool());
  auto sizes = allocateSizes(kNumRows, pool());
  auto* rawSizes = sizes->asMutable<vector_size_t>();
  std::fill(rawSizes, rawSizes + kNumRows, kMapSize);
  auto map = std::make_shared<MapVector>(
      pool(),
      MAP(INTEGER(), INTEGER()),
      nullptr,
      kNumRows,
      offsets,
      sizes,
      makeFlatVector<int32_t>(kMapSize, [](auto row) { return row; }),
      makeFlatVector<int32_t>(kMapSize, [](auto row) { return row; }));
  VELOX_ASSERT_THROW(
      evaluate("map_sort(c0)", makeRowVector({map})),
      "integer overflow: 2147483000 + 1000");
}

TEST_F(MapSortTest, flatMapTotalSizeOverflow) {
  // A FlatMapVector with 1,025 keys in each of 2^22 rows. The constant values
  // keep it small, but its 2^32 + 2^22 entries would wrap to a small positive
  // size when it is converted to a MapVector.
  constexpr vector_size_t kNumRows = 1 << 22;
  constexpr vector_size_t kNumKeys = 1'025;
  std::vector<VectorPtr> values;
  for (auto i = 0; i < kNumKeys; ++i) {
    values.push_back(makeConstant<int32_t>(i, kNumRows));
  }
  auto map = std::make_shared<FlatMapVector>(
      pool(),
      MAP(INTEGER(), INTEGER()),
      nullptr,
      kNumRows,
      makeFlatVector<int32_t>(kNumKeys, [](auto row) { return row; }),
      std::move(values),
      std::vector<BufferPtr>{});
  VELOX_ASSERT_THROW(
      evaluate("map_sort(c0)", makeRowVector({map})),
      "integer overflow: 2147482625 + 1025");
}

TEST_F(MapSortTest, partialRows) {
  // Only the rows that the condition selects are sorted.
  auto data = makeRowVector({
      makeFlatVector<bool>({true, false, true}),
      makeMapVector(
          {0, 2, 4},
          makeFlatVector<int32_t>({2, 1, 4, 3, 6, 5}),
          makeFlatVector<int32_t>({20, 10, 40, 30, 60, 50})),
  });
  assertEqualVectors(
      makeArrayVectorFromJson<int32_t>({"[1, 2]", "[4, 3]", "[5, 6]"}),
      evaluate("map_keys(if(c0, map_sort(c1), c1))", data));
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
