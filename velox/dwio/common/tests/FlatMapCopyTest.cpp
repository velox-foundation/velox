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

#include "velox/dwio/common/FlatMapHelper.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>
#include <algorithm>

namespace facebook::velox::dwio::common::flatmap {
namespace {

class FlatMapCopyTest : public testing::Test,
                        public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance({});
  }
};

TEST_F(FlatMapCopyTest, appendDictionaryArrays) {
  auto alphabet =
      makeArrayVectorFromJson<int64_t>({"[10, null, 11]", "[]", "[30, 31]"});
  auto source = BaseVector::wrapInDictionary(
      makeNulls({false, false, false, true, true}),
      makeIndices({2, 0, 1, 2, 0}),
      5,
      alphabet);
  auto prefix = makeArrayVectorFromJson<int64_t>({"null", "[99]"});
  auto suffix = makeArrayVectorFromJson<int64_t>({"[42]"});
  const auto& type = source->type();
  VectorPtr result;
  initializeVector(
      result, type, *pool(), {prefix.get(), source.get(), suffix.get()});

  copy(type, *result, 0, *prefix, 0, 2);
  copy(type, *result, 2, *source, 0, 5);
  ASSERT_EQ(result->size(), 7);
  copyOne(type, *result, 7, *suffix, 0);

  velox::test::assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({
          "null",
          "[99]",
          "[30, 31]",
          "[10, null, 11]",
          "[]",
          "null",
          "null",
          "[42]",
      }),
      result);
}

TEST_F(FlatMapCopyTest, dictionaryArraySliceAcrossNullWords) {
  auto alphabet = makeArrayVectorFromJson<int64_t>({"[10]", "[20]"});
  auto source = BaseVector::wrapInDictionary(
      makeNulls(72, [](auto row) { return row == 65 || row == 67; }),
      makeIndices(72, [](auto row) { return row % 2; }),
      72,
      alphabet);
  const auto& type = source->type();
  VectorPtr result;
  initializeVector(result, type, *pool(), {source.get()});
  // Initialize unused null words so an incorrect index cannot pass by chance.
  std::fill_n(
      result->mutableNulls(source->size())->asMutable<uint64_t>(),
      bits::nwords(source->size()),
      bits::kNotNull64);

  copy(type, *result, 0, *source, 64, 4);

  velox::test::assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[10]", "null", "[10]", "null"}),
      result);
}

TEST_F(FlatMapCopyTest, dictionaryArraysWithoutNulls) {
  auto alphabet = makeArrayVectorFromJson<int64_t>({"[10]", "[]", "[30]"});
  alphabet->resetNulls();
  auto source = BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 0, 1, 2}), 4, alphabet);
  const auto& type = source->type();
  VectorPtr result;
  initializeVector(result, type, *pool(), {source.get()});
  ASSERT_EQ(result->rawNulls(), nullptr);

  copy(type, *result, 0, *source, 0, 4);

  velox::test::assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({"[30]", "[10]", "[]", "[30]"}), result);
}

TEST_F(FlatMapCopyTest, nestedDictionaryArrays) {
  auto alphabet = makeArrayVectorFromJson<int64_t>({"[10]", "[20, 21]", "[]"});
  auto innerDictionary = BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 0, 1}), 3, alphabet);
  auto source = BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0, 1, 2}), 4, innerDictionary);
  const auto& type = source->type();
  for (bool copyOneValue : {false, true}) {
    SCOPED_TRACE(copyOneValue);
    VectorPtr result;
    initializeVector(result, type, *pool(), {source.get()});
    if (copyOneValue) {
      for (vector_size_t row = 0; row < source->size(); ++row) {
        copyOne(type, *result, row, *source, row);
      }
    } else {
      copy(type, *result, 0, *source, 0, source->size());
    }

    velox::test::assertEqualVectors(
        makeArrayVectorFromJson<int64_t>({"[10]", "[]", "[10]", "[20, 21]"}),
        result);
    result->validate();
  }
}

TEST_F(FlatMapCopyTest, dictionaryArrayNulls) {
  for (bool hasDictionaryNulls : {false, true}) {
    for (bool copyOneRow : {false, true}) {
      SCOPED_TRACE(
          testing::Message() << "hasDictionaryNulls=" << hasDictionaryNulls
                             << ", copyOneRow=" << copyOneRow);
      auto alphabet = makeArrayVectorFromJson<int64_t>(
          {"[10, null]", "null", "[]", "[30]"});
      auto source = BaseVector::wrapInDictionary(
          hasDictionaryNulls ? makeNulls({false, false, true, false, false})
                             : nullptr,
          makeIndices({3, 1, hasDictionaryNulls ? -1 : 0, 2, 1}),
          5,
          alphabet);
      auto prefix = makeArrayVectorFromJson<int64_t>({"[99]"});
      auto suffix = makeArrayVectorFromJson<int64_t>({"[42]"});
      const auto& type = source->type();
      VectorPtr result;
      initializeVector(
          result, type, *pool(), {prefix.get(), source.get(), suffix.get()});

      copyOne(type, *result, 0, *prefix, 0);
      if (copyOneRow) {
        for (vector_size_t i = 0; i < source->size(); ++i) {
          copyOne(type, *result, i + 1, *source, i);
        }
      } else {
        copy(type, *result, 1, *source, 0, source->size());
      }
      ASSERT_EQ(result->size(), 6);
      copyOne(type, *result, 6, *suffix, 0);

      velox::test::assertEqualVectors(
          makeArrayVectorFromJson<int64_t>({
              "[99]",
              "[30]",
              "null",
              hasDictionaryNulls ? "null" : "[10, null]",
              "[]",
              "null",
              "[42]",
          }),
          result);
    }
  }
}

TEST_F(FlatMapCopyTest, nullConstantArrays) {
  auto prefix = makeArrayVectorFromJson<int64_t>({"[10, null]"});
  const auto& type = prefix->type();
  auto source = BaseVector::createNullConstant(type, 4, pool());
  auto suffix = makeArrayVectorFromJson<int64_t>({"[]", "[42]"});
  VectorPtr result;
  initializeVector(
      result, type, *pool(), {prefix.get(), source.get(), suffix.get()});

  copyOne(type, *result, 0, *source, 0);
  copyOne(type, *result, 1, *prefix, 0);
  copyOne(type, *result, 2, *source, 1);
  copy(type, *result, 3, *source, 2, 2);
  copy(type, *result, 5, *suffix, 0, 2);

  velox::test::assertEqualVectors(
      makeArrayVectorFromJson<int64_t>({
          "null",
          "[10, null]",
          "null",
          "null",
          "null",
          "[]",
          "[42]",
      }),
      result);
  result->validate();
}

TEST_F(FlatMapCopyTest, nullRowsWithNestedCollections) {
  auto source = makeRowVector(
      {
          makeArrayVectorFromJson<int64_t>(
              {"[10, 11]", "[20]", "[30]", "[40]"}),
          makeRowVector({
              makeMapVectorFromJson<int64_t, int64_t>(
                  {R"({"1": 10})",
                   R"({"2": 20})",
                   R"({"3": 30})",
                   R"({"4": 40})"}),
              makeFlatVector<StringView>({"first", "hidden", "hidden", "last"}),
          }),
      },
      [](vector_size_t row) { return row == 1 || row == 2; });
  const auto& type = source->type();

  for (bool bulkCopy : {false, true}) {
    SCOPED_TRACE(bulkCopy);
    VectorPtr result;
    initializeVector(result, type, *pool(), {source.get()});
    const auto copyRows = [&](vector_size_t start, vector_size_t count) {
      if (bulkCopy) {
        copy(type, *result, start, *source, start, count);
      } else {
        for (auto row = start; row < start + count; ++row) {
          copyOne(type, *result, row, *source, row);
        }
      }
    };

    auto* resultRow = result->as<RowVector>();
    auto* array = resultRow->childAt(0)->as<ArrayVector>();
    auto* nestedRow = resultRow->childAt(1)->as<RowVector>();
    auto* map = nestedRow->childAt(0)->as<MapVector>();
    copyRows(0, 1);
    // Use nonzero sentinels to verify null rows initialize empty child ranges.
    for (auto* collection :
         {static_cast<ArrayVectorBase*>(array),
          static_cast<ArrayVectorBase*>(map)}) {
      std::fill_n(
          const_cast<vector_size_t*>(collection->rawOffsets()) + 1, 2, 10);
      std::fill_n(
          const_cast<vector_size_t*>(collection->rawSizes()) + 1, 2, 10);
    }

    copyRows(1, 2);
    for (vector_size_t row = 1; row <= 2; ++row) {
      ASSERT_EQ(array->rawOffsets()[row], 2);
      ASSERT_EQ(array->rawSizes()[row], 0);
      ASSERT_EQ(map->rawOffsets()[row], 1);
      ASSERT_EQ(map->rawSizes()[row], 0);
      EXPECT_TRUE(nestedRow->childAt(1)->isNullAt(row));
    }

    copyRows(3, 1);
    velox::test::assertEqualVectors(source, result);
    result->validate();
  }
}

TEST_F(FlatMapCopyTest, dictionaryArrayElementCapacity) {
  static constexpr vector_size_t kArraySize = 64;
  auto alphabet = makeArrayVector<int64_t>(
      1, [](auto) { return kArraySize; }, [](auto index) { return index; });
  auto source = BaseVector::wrapInDictionary(
      nullptr, makeIndices({0, 0, 0}), 3, alphabet);
  const auto& type = source->type();
  VectorPtr result;
  initializeVector(result, type, *pool(), {source.get()});

  ASSERT_GE(
      result->as<ArrayVector>()->elements()->values()->capacity(),
      source->size() * kArraySize * sizeof(int64_t));
  copy(type, *result, 0, *source, 0, source->size());

  velox::test::assertEqualVectors(
      makeArrayVector<int64_t>(
          3,
          [](auto) { return kArraySize; },
          [](auto index) { return index % kArraySize; }),
      result);
}

TEST_F(FlatMapCopyTest, dictionaryArrayComplexElements) {
  auto alphabet = makeArrayVector(
      {0, 1, 2},
      makeRowVector({
          makeArrayVectorFromJson<int64_t>(
              {"[10, null]", "[]", "[30, 31, 32]"}),
          makeMapVectorFromJson<int64_t, int64_t>(
              {R"({"1": 10})", "{}", R"({"2": 20, "3": null})"}),
      }));
  auto source = BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 0, 2, 1}), 4, alphabet);
  const auto& type = source->type();
  VectorPtr result;
  initializeVector(result, type, *pool(), {source.get()});

  auto rows = result->as<ArrayVector>()->elements()->as<RowVector>();
  ASSERT_GE(
      rows->childAt(0)->as<ArrayVector>()->elements()->values()->capacity(),
      8 * sizeof(int64_t));
  auto maps = rows->childAt(1)->as<MapVector>();
  ASSERT_GE(maps->mapKeys()->values()->capacity(), 5 * sizeof(int64_t));
  ASSERT_GE(maps->mapValues()->values()->capacity(), 5 * sizeof(int64_t));
  copy(type, *result, 0, *source, 0, source->size());

  velox::test::assertEqualVectors(
      makeArrayVector(
          {0, 1, 2, 3},
          makeRowVector({
              makeArrayVectorFromJson<int64_t>(
                  {"[30, 31, 32]", "[10, null]", "[30, 31, 32]", "[]"}),
              makeMapVectorFromJson<int64_t, int64_t>({
                  R"({"2": 20, "3": null})",
                  R"({"1": 10})",
                  R"({"2": 20, "3": null})",
                  "{}",
              }),
          })),
      result);
  result->validate();
}

TEST_F(FlatMapCopyTest, dictionaryArraysWithoutElements) {
  for (const auto& value : {"null", "[]"}) {
    SCOPED_TRACE(value);
    auto alphabet = makeArrayVectorFromJson<int64_t>({value});
    auto source =
        BaseVector::wrapInDictionary(nullptr, makeIndices({0, 0}), 2, alphabet);
    const auto& type = source->type();
    VectorPtr result;
    initializeVector(result, type, *pool(), {source.get()});

    copy(type, *result, 0, *source, 0, source->size());

    velox::test::assertEqualVectors(
        makeArrayVectorFromJson<int64_t>({value, value}), result);
    result->validate();
  }
}

TEST_F(FlatMapCopyTest, dictionaryArrayEmptyMapElements) {
  const std::string key(40, 'k');
  const std::string value(50, 'v');
  auto alphabet = makeArrayVector(
      {0, 1},
      makeMapVector(
          {0, 1},
          makeFlatVector<StringView>({StringView(key)}),
          makeFlatVector<StringView>({StringView(value)})));
  auto source =
      BaseVector::wrapInDictionary(nullptr, makeIndices({1, 1}), 2, alphabet);
  const auto& type = source->type();
  for (bool reuse : {false, true}) {
    SCOPED_TRACE(reuse);
    VectorPtr result;
    if (reuse) {
      initializeVector(result, type, *pool(), {alphabet.get()});
      copy(type, *result, 0, *alphabet, 0, alphabet->size());
      auto maps = result->as<ArrayVector>()->elements()->as<MapVector>();
      ASSERT_GT(
          maps->mapKeys()->asFlatVector<StringView>()->stringBufferSize(), 0);
      ASSERT_GT(
          maps->mapValues()->asFlatVector<StringView>()->stringBufferSize(), 0);
    }

    initializeVector(result, type, *pool(), {source.get()});
    auto maps = result->as<ArrayVector>()->elements()->as<MapVector>();
    for (auto* child : {maps->mapKeys().get(), maps->mapValues().get()}) {
      EXPECT_EQ(child->size(), 0);
      EXPECT_TRUE(child->asFlatVector<StringView>()->stringBuffers().empty());
    }

    copy(type, *result, 0, *source, 0, source->size());

    velox::test::assertEqualVectors(
        makeArrayVector(
            {0, 1},
            makeMapVector(
                {0, 0},
                BaseVector::create(VARCHAR(), 0, pool()),
                BaseVector::create(VARCHAR(), 0, pool()))),
        result);
    result->validate();
  }
}

TEST_F(FlatMapCopyTest, emptyDictionaryArrayReusePreservesElementType) {
  VectorPtr result = makeArrayVector(
      {0},
      makeRowVector({
          makeFlatVector<int64_t>({10}),
          makeFlatVector<int64_t>({20}),
      }));
  const auto physicalType = result->type();
  auto alphabet = makeAllNullArrayVector(1, VARCHAR());
  auto source =
      BaseVector::wrapInDictionary(nullptr, makeIndices({0, 0}), 2, alphabet);
  const auto& type = source->type();

  initializeVector(result, type, *pool(), {source.get()});

  ASSERT_TRUE(result->type()->equivalent(*physicalType));
  auto rows = result->as<ArrayVector>()->elements()->as<RowVector>();
  ASSERT_NE(rows, nullptr);
  EXPECT_EQ(rows->size(), 0);
  for (const auto& child : rows->children()) {
    EXPECT_EQ(child->size(), 0);
  }
  copy(type, *result, 0, *source, 0, source->size());
  velox::test::assertEqualVectors(
      BaseVector::createNullConstant(physicalType, 2, pool()), result);
  result->validate();
}

TEST_F(FlatMapCopyTest, dictionaryArrayStringLifetime) {
  const std::string first(40, 'a');
  const std::string second(50, 'b');
  for (const auto& elementType : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    SCOPED_TRACE(elementType->toString());
    VectorPtr result;
    size_t numStringBuffers;
    uint64_t stringBufferSize;
    {
      auto elements = makeFlatVector<StringView>(
          {StringView(first), StringView(second)}, elementType);
      numStringBuffers = elements->stringBuffers().size();
      stringBufferSize = elements->stringBufferSize();
      ASSERT_GT(numStringBuffers, 0);
      auto alphabet = makeArrayVector({0, 1}, elements);
      auto source = BaseVector::wrapInDictionary(
          nullptr, makeIndices({1, 0, 1, 0}), 4, alphabet);
      const auto& type = source->type();
      initializeVector(result, type, *pool(), {source.get()});
      copy(type, *result, 0, *source, 0, source->size());
    }

    auto elements =
        result->as<ArrayVector>()->elements()->asFlatVector<StringView>();
    ASSERT_EQ(elements->stringBuffers().size(), numStringBuffers);
    EXPECT_EQ(elements->stringBufferSize(), stringBufferSize);
    velox::test::assertEqualVectors(
        makeArrayVector(
            {0, 1, 2, 3},
            makeFlatVector<StringView>(
                {StringView(second),
                 StringView(first),
                 StringView(second),
                 StringView(first)},
                elementType)),
        result);
  }
}

TEST_F(FlatMapCopyTest, dictionaryArrayStringReuse) {
  const std::string value(40, 'a');
  for (const auto& elementType : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    for (bool nullArrays : {false, true}) {
      SCOPED_TRACE(
          testing::Message()
          << elementType->toString() << ", nullArrays=" << nullArrays);
      VectorPtr result;
      {
        auto source = makeArrayVector(
            {0}, makeFlatVector<StringView>({StringView(value)}, elementType));
        initializeVector(result, source->type(), *pool(), {source.get()});
        copy(source->type(), *result, 0, *source, 0, source->size());
      }
      ASSERT_GT(
          result->as<ArrayVector>()
              ->elements()
              ->asFlatVector<StringView>()
              ->stringBufferSize(),
          0);
      auto alphabet = nullArrays
          ? makeAllNullArrayVector(1, elementType)
          : makeArrayVector({0}, BaseVector::create(elementType, 0, pool()));
      auto source = BaseVector::wrapInDictionary(
          nullptr, makeIndices({0, 0}), 2, alphabet);
      const auto& type = source->type();

      initializeVector(result, type, *pool(), {source.get()});

      auto elements =
          result->as<ArrayVector>()->elements()->asFlatVector<StringView>();
      EXPECT_EQ(elements->size(), 0);
      EXPECT_TRUE(elements->stringBuffers().empty());
      copy(type, *result, 0, *source, 0, source->size());
      auto expected = nullArrays
          ? makeAllNullArrayVector(2, elementType)
          : makeArrayVector({0, 0}, BaseVector::create(elementType, 0, pool()));
      velox::test::assertEqualVectors(expected, result);
      result->validate();
    }
  }
}

} // namespace
} // namespace facebook::velox::dwio::common::flatmap
