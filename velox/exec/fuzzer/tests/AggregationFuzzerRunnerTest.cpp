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

#include "velox/exec/fuzzer/AggregationFuzzerRunner.h"

#include <gmock/gmock.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/fuzzer/ReferenceQueryRunner.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"

namespace facebook::velox::exec::test {

namespace {

// Stops eligible campaigns before fuzzing invokes RUN_ALL_TESTS() recursively.
class SelectionQueryRunner : public ReferenceQueryRunner {
 public:
  SelectionQueryRunner() : ReferenceQueryRunner(nullptr) {}

  RunnerType runnerType() const override {
    VELOX_UNREACHABLE();
  }

  const std::unordered_map<std::string, DataSpec>&
  aggregationFunctionDataSpecs() const override {
    VELOX_FAIL("Eligible aggregation campaign reached the reference runner.");
  }

  std::optional<std::string> toSql(const core::PlanNodePtr& /*plan*/) override {
    VELOX_UNREACHABLE();
  }
};

} // namespace

class AggregationFuzzerRunnerTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    aggregate::prestosql::registerAllAggregateFunctions();
  }
};

TEST_F(AggregationFuzzerRunnerTest, excludedSelection) {
  AggregationFuzzerOptions options;
  options.skipFunctions = {"sum", "avg"};
  for (const auto& only : {"sum", " SUM , sum ", "sum,avg"}) {
    SCOPED_TRACE(only);
    options.onlyFunctions = only;
    EXPECT_EQ(
        AggregationFuzzerRunner::run(0, nullptr, options),
        AggregationFuzzerRunner::kSkippedExitCode);
  }
}

TEST_F(AggregationFuzzerRunnerTest, unknownSelection) {
  AggregationFuzzerOptions options;
  options.skipFunctions = {"sum"};
  for (const auto& only :
       {"missing_aggregate", "sum,missing_aggregate", "sum,", " "}) {
    SCOPED_TRACE(only);
    options.onlyFunctions = only;
    EXPECT_EQ(AggregationFuzzerRunner::run(0, nullptr, options), 1);
  }
}

TEST_F(AggregationFuzzerRunnerTest, emptyDefaultSelection) {
  AggregationFuzzerOptions options;
  for (const auto& [name, signatures] : getAggregateFunctionSignatures()) {
    options.skipFunctions.insert(name);
  }
  EXPECT_EQ(AggregationFuzzerRunner::run(0, nullptr, options), 1);
}

TEST_F(AggregationFuzzerRunnerTest, mixedSelection) {
  AggregationFuzzerOptions options;
  options.onlyFunctions = " SUM , aVg ";
  options.skipFunctions = {"SuM"};
  const auto signatures = velox::fuzzer::filterSignatures(
      getAggregateFunctionSignatures(),
      options.onlyFunctions,
      options.skipFunctions);
  ASSERT_THAT(signatures, testing::UnorderedElementsAre(testing::Key("avg")));
  VELOX_ASSERT_THROW(
      AggregationFuzzerRunner::run(
          0, std::make_unique<SelectionQueryRunner>(), options),
      "Eligible aggregation campaign reached the reference runner.");
}

} // namespace facebook::velox::exec::test
