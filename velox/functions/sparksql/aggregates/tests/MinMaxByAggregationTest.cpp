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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/RowContainer.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"

using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

class MinMaxByAggregateTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
    registerAggregateFunctions("spark_");
  }
};

TEST_F(MinMaxByAggregateTest, maxBy) {
  auto vectors = {makeRowVector({
      makeFlatVector<int32_t>({1, 2, 3}),
      makeFlatVector<int32_t>({11, 12, 12}),
  })};

  auto expected = {makeRowVector({
      makeFlatVector<int32_t>(std::vector<int32_t>({3})),
  })};

  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"spark_max_by(c0, c1)"})
      .assertResults(expected);
}

TEST_F(MinMaxByAggregateTest, minBy) {
  auto vectors = {makeRowVector({
      makeFlatVector<int32_t>({1, 2, 3}),
      makeFlatVector<int32_t>({12, 11, 11}),
  })};

  auto expected = {makeRowVector({
      makeFlatVector<int32_t>(std::vector<int32_t>({3})),
  })};

  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"spark_min_by(c0, c1)"})
      .assertResults(expected);
}

TEST_F(MinMaxByAggregateTest, mergesWrappedIntermediatePayload) {
  const auto reverseIndices = makeIndices({1, 0});
  const auto wrapTwice = [&](const VectorPtr& vector) {
    return wrapInDictionary(
        makeIndices({0, 1}), wrapInDictionary(reverseIndices, vector));
  };

  // Outer row 1 maps to intermediate row 0 in both wrapped inputs.
  SelectivityVector rows(2, false);
  rows.setValid(1, true);
  rows.updateBounds();
  const core::QueryConfig queryConfig({});
  const std::vector<vector_size_t> groupIndices{0};
  // Intermediate row 0 holds (27, 5) and row 1 holds (14, other). Row 0 beats
  // the seeded (99, seed); reading row 1's value instead returns 14, and
  // reading row 1's comparison instead keeps 99.
  for (const auto& [name, seed, other] :
       {std::tuple{"spark_max_by", 3, 1}, std::tuple{"spark_min_by", 7, 9}}) {
    SCOPED_TRACE(name);
    const auto intermediate = makeRowVector(
        {wrapTwice(makeFlatVector<int64_t>({14, 27})),
         wrapTwice(makeFlatVector<int32_t>({other, 5}))});
    const auto seeded = makeRowVector(
        {makeFlatVector<int64_t>(std::vector<int64_t>{99}),
         makeFlatVector<int32_t>(std::vector<int32_t>{seed})});
    const auto dictionary = wrapInDictionary(reverseIndices, intermediate);
    const auto constant = BaseVector::wrapInConstant(2, 0, intermediate);
    for (const auto& input : {dictionary, constant}) {
      SCOPED_TRACE(input->isConstantEncoding() ? "constant" : "dictionary");
      for (const bool singleGroup : {false, true}) {
        SCOPED_TRACE(singleGroup ? "single group" : "grouped");
        auto aggregate = exec::Aggregate::create(
            name,
            core::AggregationNode::Step::kFinal,
            {intermediate->type()},
            BIGINT(),
            queryConfig,
            /*constantInputs=*/{});
        exec::RowContainer groupRows(
            /*keyTypes=*/{},
            {exec::Accumulator{aggregate.get(), intermediate->type()}},
            /*dependentTypes=*/{},
            pool(),
            exec::RowContainer::Options{});
        aggregate->setAllocator(&groupRows.stringAllocator());
        aggregate->setOffsets(groupRows.columnAt(0), groupRows.rowSizeOffset());
        auto* group = groupRows.newRow();
        aggregate->initializeNewGroups(&group, groupIndices);
        const auto merge = [&](const SelectivityVector& mergeRows,
                               const VectorPtr& mergeInput) {
          if (singleGroup) {
            aggregate->addSingleGroupIntermediateResults(
                group, mergeRows, {mergeInput}, /*mayPushdown=*/false);
          } else {
            char* groups[] = {group, group};
            aggregate->addIntermediateResults(
                groups, mergeRows, {mergeInput}, /*mayPushdown=*/false);
          }
        };
        merge(SelectivityVector(1), seeded);
        merge(rows, input);
        auto result = BaseVector::create(BIGINT(), 1, pool());
        aggregate->extractValues(&group, 1, &result);
        ASSERT_FALSE(result->isNullAt(0));
        EXPECT_EQ(result->asFlatVector<int64_t>()->valueAt(0), 27);
      }
    }
  }
}

TEST_F(MinMaxByAggregateTest, arrayCompare) {
  auto data = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
          {4, 5},
          {6, 7, 8},
      }),
      makeNullableArrayVector<int64_t>({
          {4, 5},
          {std::nullopt, 2},
          {6, 7, 8},
      }),
  });

  auto expected = makeRowVector({
      makeArrayVector<int64_t>({
          {4, 5},
      }),
      makeArrayVector<int64_t>({
          {6, 7, 8},
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"spark_min_by(c0, c1)", "spark_max_by(c0, c1)"})
      .assertResults(expected);

  data = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
          {4, 5},
          {6, 7, 8},
      }),
      makeNullableArrayVector<int64_t>({
          {1, 2, 3},
          {3, std::nullopt, 4},
          {6, 7, 8},
      }),
  });

  expected = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
      }),
      makeArrayVector<int64_t>({
          {6, 7, 8},
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"spark_min_by(c0, c1)", "spark_max_by(c0, c1)"})
      .assertResults(expected);
}

TEST_F(MinMaxByAggregateTest, mapCompare) {
  auto data = makeRowVector({
      makeArrayVector<int64_t>({}),
      makeNullableMapVector<int64_t, int64_t>({}),
  });

  VELOX_ASSERT_USER_THROW(
      exec::test::PlanBuilder().values({data}).singleAggregation(
          {}, {"spark_min_by(c0, c1)"}),
      "Aggregate function signature is not supported");

  VELOX_ASSERT_USER_THROW(
      exec::test::PlanBuilder().values({data}).singleAggregation(
          {}, {"spark_max_by(c0, c1)"}),
      "Aggregate function signature is not supported");
}

TEST_F(MinMaxByAggregateTest, rowCompare) {
  auto data = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
          {4, 5},
          {6, 7, 8},
      }),
      makeRowVector({makeNullableFlatVector<int32_t>({
          1,
          std::nullopt,
          3,
      })}),
  });

  auto expected = makeRowVector({
      makeArrayVector<int64_t>({
          {4, 5},
      }),
      makeArrayVector<int64_t>({
          {6, 7, 8},
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"spark_min_by(c0, c1)", "spark_max_by(c0, c1)"})
      .assertResults(expected);

  data = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
          {4, 5},
          {6, 7, 8},
      }),
      makeRowVector({makeNullableFlatVector<int32_t>({
          1,
          2,
          3,
      })}),
  });

  expected = makeRowVector({
      makeArrayVector<int64_t>({
          {1, 2, 3},
      }),
      makeArrayVector<int64_t>({
          {6, 7, 8},
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"spark_min_by(c0, c1)", "spark_max_by(c0, c1)"})
      .assertResults(expected);
}

} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
