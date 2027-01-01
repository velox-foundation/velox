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

#pragma once

#include <fmt/format.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::functions::test {

/// Tests a function that builds a map per row from an array of keys and an
/// array of values, such as Presto's map or Spark's map_from_arrays, on a batch
/// whose maps have more entries than a vector can hold. 'TestBase' is the test
/// base of the function's library, e.g. FunctionBaseTest.
template <typename TestBase>
class MapEntryOverflowTestBase : public TestBase {
 protected:
  static constexpr vector_size_t kNumRows = 10'000;
  static constexpr vector_size_t kNumEntries = 220'000;

  /// One array of 'kNumEntries' elements. 'kNumRows' rows that all read it
  /// make 2.2B map entries.
  ArrayVectorPtr makeLargeArray() {
    return this->template makeArrayVector<int64_t>(
        1, [](auto /*row*/) { return kNumEntries; }, [](auto i) { return i; });
  }

  /// Wraps 'vector' in a dictionary of 'size' rows that all read its first row.
  /// Each call makes new indices, so the evaluator passes vectors wrapped by
  /// separate calls to the function as they are.
  VectorPtr repeatFirstRow(const VectorPtr& vector, vector_size_t size) {
    return this->wrapInDictionary(
        this->makeIndices(size, [](auto /*row*/) { return 0; }), size, vector);
  }

  /// Checks that 'function'(keys, values) fails when every row reads the same
  /// 'kNumEntries' keys and values, and returns nulls under TRY, also for the
  /// rows of a conditional branch only.
  void testTooManyEntries(const std::string& function) {
    auto array = makeLargeArray();
    const auto call = fmt::format("{}(c0, c1)", function);
    auto data = this->makeRowVector(
        {repeatFirstRow(array, kNumRows), repeatFirstRow(array, kNumRows)});
    VELOX_ASSERT_USER_THROW(
        this->evaluate(call, data),
        "map entry count overflow: 2147420000 + 220000");

    auto result = this->evaluate(fmt::format("try({})", call), data);
    ::facebook::velox::test::assertEqualVectors(
        BaseVector::createNullConstant(result->type(), kNumRows, this->pool()),
        result);

    // The overflow writes nulls over the rows of the else branch only, so the
    // two rows of the then branch keep their maps.
    constexpr vector_size_t kNumThenRows = 2;
    constexpr vector_size_t kSize = kNumThenRows + kNumRows;
    auto conditionalData = this->makeRowVector({
        this->template makeFlatVector<bool>(
            kSize, [](auto row) { return row < kNumThenRows; }),
        this->template makeArrayVector<int64_t>(
            kSize, [](auto /*row*/) { return 1; }, [](auto i) { return i; }),
        repeatFirstRow(array, kSize),
        repeatFirstRow(array, kSize),
    });
    std::vector<
        std::optional<std::vector<std::pair<int64_t, std::optional<int64_t>>>>>
        expected(kSize, std::nullopt);
    expected[0] = {{0, 0}};
    expected[1] = {{1, 1}};
    ::facebook::velox::test::assertEqualVectors(
        this->template makeNullableMapVector<int64_t, int64_t>(expected),
        this->evaluate(
            fmt::format("if(c0, {0}(c1, c1), try({0}(c2, c3)))", function),
            conditionalData));
  }
};

} // namespace facebook::velox::functions::test
