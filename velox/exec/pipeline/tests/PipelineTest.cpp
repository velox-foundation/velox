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
#include "velox/exec/pipeline/Pipeline.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/ParDoSimpleFunction.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/Macros.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/TypeResolver.h"

namespace facebook::velox::exec::pipeline {
namespace {

using exec::test::AssertQueryBuilder;

// Emits (i * step) for i in [0, count).
template <typename TExec>
struct StepUpFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool call(
      ParDoOutput<Row<int64_t>>& out,
      const int64_t& count,
      const int64_t& step) {
    for (; next_ < count; ++next_) {
      if (out.full()) {
        return false;
      }
      out.add().template get_writer_at<0>() = next_ * step;
    }
    next_ = 0;
    return true;
  }

 private:
  int64_t next_{0};
};

class PipelineTest : public exec::test::OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    functions::prestosql::registerAllScalarFunctions();
    functions::prestosql::registerAllScalarFunctions("presto.default.");
    parse::registerTypeResolver();
    registerSimpleParDo<StepUpFunction, Row<int64_t>, int64_t, int64_t>(
        "step_up");
  }

  RowVectorPtr makeInput() {
    return makeRowVector(
        {"id", "count", "eligible"},
        {makeFlatVector<int64_t>({1, 2, 3}),
         makeFlatVector<int64_t>({3, 2, 1}),
         makeFlatVector<bool>({true, false, true})});
  }
};

TEST_F(PipelineTest, filterParDoMap) {
  Pipeline pipeline{pool()};
  const auto features =
      pipeline.read({makeInput()})
          .filter("eligible")
          .parDo("step_up", {"count", "10"}, {"id"}, {"value"})
          .map({"id", "value + id AS score"});

  EXPECT_EQ(features.schema()->toString(), "ROW<id:BIGINT,score:BIGINT>");
  const auto expected = makeRowVector(
      {"id", "score"},
      {makeFlatVector<int64_t>({1, 1, 1, 3}),
       makeFlatVector<int64_t>({1, 11, 21, 3})});
  AssertQueryBuilder(features.plan())
      .config(core::QueryConfig::kMaxOutputBatchRows, "2")
      .assertResults(expected);
}

TEST_F(PipelineTest, matchesPlanBuilder) {
  Pipeline pipeline{pool()};
  const auto pipelinePlan =
      pipeline.read({makeInput()})
          .filter("eligible")
          .parDo("step_up", {"count", "10"}, {"id"}, {"value"})
          .plan();
  const auto builderPlan =
      exec::test::PlanBuilder()
          .values({makeInput()})
          .filter("eligible")
          .parDo("step_up", {"count", "10"}, {"id"}, {"value"})
          .planNode();
  EXPECT_EQ(
      pipelinePlan->outputType()->toString(),
      builderPlan->outputType()->toString());
  AssertQueryBuilder(pipelinePlan)
      .assertResults(AssertQueryBuilder(builderPlan).copyResults(pool()));
}

TEST_F(PipelineTest, datasetsShareSource) {
  Pipeline pipeline{pool()};
  const auto input = pipeline.read({makeInput()});
  const auto eligible = input.filter("eligible");
  const auto ineligible = input.filter("NOT eligible");

  // Both plans start from the same source node, and no two nodes share an ID.
  EXPECT_EQ(eligible.plan()->sources()[0], ineligible.plan()->sources()[0]);
  EXPECT_THAT(
      (std::vector<std::string>{
          input.plan()->id(), eligible.plan()->id(), ineligible.plan()->id()}),
      testing::ElementsAre("p0", "p1", "p2"));

  AssertQueryBuilder(eligible.plan())
      .assertResults(makeRowVector(
          {"id", "count", "eligible"},
          {makeFlatVector<int64_t>({1, 3}),
           makeFlatVector<int64_t>({3, 1}),
           makeFlatVector<bool>({true, true})}));
  AssertQueryBuilder(ineligible.plan())
      .assertResults(makeRowVector(
          {"id", "count", "eligible"},
          {makeFlatVector<int64_t>({2}),
           makeFlatVector<int64_t>({2}),
           makeFlatVector<bool>({false})}));
}

TEST_F(PipelineTest, fromSourcePlan) {
  const auto source = exec::test::PlanBuilder()
                          .values({makeInput()})
                          .project({"id", "count * 2 AS count"})
                          .planNode();
  Pipeline pipeline{pool()};
  const auto doubled = pipeline.from(source).map({"id", "count"});
  AssertQueryBuilder(doubled.plan())
      .assertResults(makeRowVector(
          {"id", "count"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<int64_t>({6, 4, 2})}));
}

TEST_F(PipelineTest, fromSkipsUsedIds) {
  // The highest "p" ID sits below a PlanBuilder node, so from() must look
  // through the whole source plan.
  Pipeline first{pool()};
  const auto pipelinePlan = first.read({makeInput()}).filter("eligible").plan();
  ASSERT_EQ(pipelinePlan->id(), "p1");
  const auto source = std::make_shared<core::ProjectNode>(
      "top",
      std::vector<std::string>{"id"},
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "id")},
      pipelinePlan);

  Pipeline pipeline{pool()};
  const auto mapped = pipeline.from(source).map({"id"});
  EXPECT_EQ(mapped.plan()->id(), "p2");

  // PlanBuilder IDs such as "0" and "1" do not move the counter.
  Pipeline other{pool()};
  const auto planBuilderSource =
      exec::test::PlanBuilder().values({makeInput()}).filter("eligible");
  EXPECT_EQ(
      other.from(planBuilderSource.planNode()).map({"id"}).plan()->id(), "p0");
}

TEST_F(PipelineTest, functionPrefixAndConstantInputs) {
  parse::ParseOptions options;
  options.functionPrefix = "presto.default.";
  Pipeline pipeline{pool(), options};
  const auto values = pipeline.read({makeInput()})
                          .map({"id", "count", "id + 1 AS next"})
                          .parDo(
                              "step_up",
                              {"count", "CAST(10 AS BIGINT) - 5"},
                              {"id"},
                              {"value"});

  const auto* project =
      dynamic_cast<const core::ProjectNode*>(values.plan()->sources()[0].get());
  ASSERT_NE(project, nullptr);
  EXPECT_THAT(
      project->projections()[2]->toString(),
      testing::HasSubstr("presto.default.plus"));
  const auto* parDo = dynamic_cast<const core::ParDoNode*>(values.plan().get());
  ASSERT_NE(parDo, nullptr);
  EXPECT_TRUE(parDo->inputs()[1]->isConstantKind());

  AssertQueryBuilder(values.plan())
      .assertResults(makeRowVector(
          {"id", "value"},
          {makeFlatVector<int64_t>({1, 1, 1, 2, 2, 3}),
           makeFlatVector<int64_t>({0, 5, 10, 0, 5, 0})}));
}

TEST_F(PipelineTest, explain) {
  Pipeline pipeline{pool()};
  const auto plan = pipeline.read({makeInput()})
                        .parDo("step_up", {"count", "10"}, {"id"}, {"value"});
  EXPECT_EQ(
      plan.explain(),
      "-- ParDo[p1][step_up(ROW[\"count\"], 10)] -> id:BIGINT, value:BIGINT\n"
      "  -- Values[p0][3 rows in 1 vectors] -> "
      "id:BIGINT, count:BIGINT, eligible:BOOLEAN\n");
}

TEST_F(PipelineTest, errors) {
  Pipeline pipeline{pool()};
  VELOX_ASSERT_THROW(
      pipeline.read({}), "Pipeline::read must have at least one batch");
  VELOX_ASSERT_USER_THROW(
      pipeline.from(nullptr), "Pipeline::from source must not be null");
  VELOX_ASSERT_THROW(
      pipeline.read({makeInput(), nullptr}),
      "Pipeline::read batches must not be null");
  VELOX_ASSERT_THROW(
      pipeline.read(
          {makeInput(), makeRowVector({makeFlatVector<int64_t>({1})})}),
      "Pipeline::read batches must have the same type");

  const auto input = pipeline.read({makeInput()});
  VELOX_ASSERT_THROW(
      input.filter("count + 1"), "Filter must be a boolean expression");
  VELOX_ASSERT_THROW(input.map({"count + 1"}), "Map expression needs a name");
  VELOX_ASSERT_THROW(
      input.map({"id", "count AS id"}), "Map output names must be unique: id");
  VELOX_ASSERT_THROW(
      input.parDo("no_such_function", {"count"}, {}, {"value"}),
      "ParDo function is not registered: no_such_function");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"missing", "10"}, {}, {"value"}),
      "Field not found: missing");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"count", "10"}, {"missing"}, {"value"}),
      "Field not found: missing");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"count + 1", "10"}, {}, {"value"}),
      "ParDo inputs must be source columns or constants");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"count"}, {}, {"value"}),
      "ParDo function does not accept these inputs: step_up");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"eligible", "10"}, {}, {"value"}),
      "ParDo function does not accept these inputs: step_up");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"count", "10"}, {}, {"value", "extra"}),
      "Wrong number of ParDo output names: step_up");
  VELOX_ASSERT_THROW(
      input.parDo("step_up", {"count", "10"}, {"id"}, {"id"}),
      "ParDo output names must be unique: id");
}

} // namespace
} // namespace facebook::velox::exec::pipeline
