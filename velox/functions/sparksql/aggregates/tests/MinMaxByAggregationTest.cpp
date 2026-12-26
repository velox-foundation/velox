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

#include <limits>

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

  // Spark orders NaN above all other values, including infinity, and treats
  // all NaNs as equal. It also treats -0.0 and 0.0 as equal. The later row
  // wins a tie.
  template <typename T>
  void testNaN() {
    const auto nan = std::numeric_limits<T>::quiet_NaN();
    const auto inf = std::numeric_limits<T>::infinity();
    auto data = makeRowVector({
        makeFlatVector<int32_t>({0, 1, 2}),
        makeFlatVector<T>({1, nan, inf}),
        makeFlatVector<T>({nan, 3, 2}),
        makeFlatVector<T>({nan, nan, nan}),
        makeFlatVector<T>({0.0, -0.0, 0.0}),
        makeFlatVector<T>({-1, 0.0, -0.0}),
        makeFlatVector<T>({nan, inf, nan}),
        makeFlatVector<int32_t>({0, 0, 0}),
    });
    const std::vector<std::string> aggregates{
        "spark_max_by(c0, c1)",
        "spark_min_by(c0, c1)",
        "spark_max_by(c0, c2)",
        "spark_min_by(c0, c2)",
        "spark_max_by(c0, c3)",
        "spark_min_by(c0, c3)",
        "spark_max_by(c0, c4)",
        "spark_min_by(c0, c4)",
        "spark_max_by(c0, c5)",
        "spark_min_by(c0, c5)",
        "spark_max_by(c0, c6)",
        "spark_min_by(c0, c6)",
    };

    AggregationTester(*this)
        .inputs(data)
        .aggregates(aggregates)
        .assertResults(makeResult({1, 0, 0, 2, 2, 2, 2, 2, 2, 0, 2, 1}));

    // With one row in each batch, the plan that abandons partial aggregation
    // gives the final step one intermediate result for each row to merge.
    // AggregationTester keeps the batch order for order-sensitive functions
    // such as these, so the later row wins a tie here too.
    AggregationTester(*this)
        .inputs(split(data, 3))
        .groupBy({"c7"})
        .aggregates(aggregates)
        .assertResults(makeResult({0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, 2, 1}));

    // A final aggregation merges these intermediate results in order, so the
    // later result wins a tie.
    auto intermediate = makeRowVector({
        makeRowVector({
            makeFlatVector<int32_t>({0, 1, 2}),
            makeFlatVector<T>({-1, 0.0, -0.0}),
        }),
        makeRowVector({
            makeFlatVector<int32_t>({0, 1, 2}),
            makeFlatVector<T>({nan, inf, nan}),
        }),
    });
    const std::vector<TypePtr> rawInputTypes{INTEGER(), CppToType<T>::create()};
    auto plan =
        exec::test::PlanBuilder()
            .values({intermediate})
            .finalAggregation(
                {},
                {"spark_max_by(c0)",
                 "spark_min_by(c0)",
                 "spark_max_by(c1)",
                 "spark_min_by(c1)"},
                {rawInputTypes, rawInputTypes, rawInputTypes, rawInputTypes})
            .planNode();
    exec::test::AssertQueryBuilder(plan).assertResults(
        makeResult({2, 0, 2, 1}));
  }

  // Returns a row with one INTEGER column for each of 'values'.
  RowVectorPtr makeResult(const std::vector<int32_t>& values) {
    std::vector<VectorPtr> columns;
    columns.reserve(values.size());
    for (auto value : values) {
      columns.push_back(makeFlatVector<int32_t>(std::vector<int32_t>{value}));
    }
    return makeRowVector(columns);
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

TEST_F(MinMaxByAggregateTest, nan) {
  testNaN<double>();
  testNaN<float>();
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
