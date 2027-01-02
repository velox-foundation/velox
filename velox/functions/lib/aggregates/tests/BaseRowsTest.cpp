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

#include "velox/functions/lib/aggregates/BaseRows.h"

#include <gtest/gtest.h>

#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::functions::aggregate {
namespace {

std::vector<vector_size_t> selectedRows(const SelectivityVector& rows) {
  std::vector<vector_size_t> selected;
  rows.applyToSelected([&](vector_size_t row) { selected.push_back(row); });
  return selected;
}

class BaseRowsTest : public testing::Test, public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(BaseRowsTest, constant) {
  const auto base = makeRowVector(
      {makeFlatVector<int64_t>(1'000, [](auto row) { return row; })});
  const auto constant = BaseVector::wrapInConstant(10, 3, base);
  const SelectivityVector rows(10);
  DecodedVector decoded(*constant, rows);
  SelectivityVector baseRowsHolder;
  const auto* baseRows = getBaseRows(decoded, rows, baseRowsHolder);

  // The base rows end at the constant row, not at the end of the base.
  EXPECT_EQ(baseRows->size(), 4);
  EXPECT_EQ(selectedRows(*baseRows), std::vector<vector_size_t>{3});

  const auto nullConstant =
      BaseVector::createNullConstant(base->type(), 10, pool());
  decoded.decode(*nullConstant, rows);
  EXPECT_FALSE(getBaseRows(decoded, rows, baseRowsHolder)->hasSelections());
}

TEST_F(BaseRowsTest, nullConstantWithInvalidIndex) {
  // A null dictionary row can hold any index. A constant over that row is
  // null, and its index is past the end of the base.
  const auto base = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  const auto dictionary = BaseVector::wrapInDictionary(
      makeNulls({true, false}), makeIndices({1'000'000, 0}), 2, base);
  const auto lazy = std::make_shared<LazyVector>(
      pool(),
      dictionary->type(),
      dictionary->size(),
      std::make_unique<velox::test::SimpleVectorLoader>(
          [dictionary](RowSet /*rows*/) { return dictionary; }));
  const auto constant =
      std::make_shared<ConstantVector<ComplexType>>(pool(), 10, 0, lazy);
  const SelectivityVector rows(10);
  DecodedVector decoded(*constant, rows);
  ASSERT_TRUE(decoded.isConstantMapping());
  ASSERT_TRUE(decoded.isNullAt(0));
  ASSERT_GE(decoded.index(0), decoded.base()->size());

  SelectivityVector baseRowsHolder;
  const auto* baseRows = getBaseRows(decoded, rows, baseRowsHolder);
  EXPECT_FALSE(baseRows->hasSelections());
  EXPECT_LE(baseRows->size(), decoded.base()->size());
}

TEST_F(BaseRowsTest, dictionary) {
  // Base rows 1 and 3 are null.
  const auto base = makeRowVector(
      {makeFlatVector<int64_t>(6, [](auto row) { return row; })},
      [](auto row) { return row == 1 || row == 3; });
  const auto indices = makeIndices({5, 1, 0, 3, 2, 4});
  // Outer row 5 is not selected.
  SelectivityVector rows(6);
  rows.setValid(5, false);
  rows.updateBounds();
  SelectivityVector baseRowsHolder;

  // Outer rows 1 and 3 map to the null base rows.
  const auto dictionary =
      BaseVector::wrapInDictionary(nullptr, indices, 6, base);
  DecodedVector decoded(*dictionary, rows);
  EXPECT_EQ(
      selectedRows(*getBaseRows(decoded, rows, baseRowsHolder)),
      (std::vector<vector_size_t>{0, 2, 5}));

  // The dictionary also adds a null at outer row 2.
  const auto dictionaryWithNulls = BaseVector::wrapInDictionary(
      makeNulls({false, false, true, false, false, false}), indices, 6, base);
  decoded.decode(*dictionaryWithNulls, rows);
  EXPECT_EQ(
      selectedRows(*getBaseRows(decoded, rows, baseRowsHolder)),
      (std::vector<vector_size_t>{2, 5}));
}

} // namespace
} // namespace facebook::velox::functions::aggregate
