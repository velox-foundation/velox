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
#include "velox/exec/ParDoSimpleFunction.h"

#include <algorithm>

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Cursor.h"
#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/ParDoTestUtil.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/expression/SimpleFunctionRegistry.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"

namespace facebook::velox::exec::test {
namespace {

using LabelRow = Row<int64_t, Varchar>;

// Emits (i, label) for i in [0, count), resuming where the last call stopped.
template <typename TExec>
struct CountUpFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool call(
      ParDoOutput<LabelRow>& out,
      const int64_t& count,
      const arg_type<Varchar>& label) {
    for (; next_ < count; ++next_) {
      if (out.full()) {
        return false;
      }
      auto& row = out.add();
      row.template get_writer_at<0>() = next_;
      row.template get_writer_at<1>().copy_from(label);
    }
    next_ = 0;
    return true;
  }

 private:
  int64_t next_{0};
};

// Emits (i * step) for i in [0, count), where 'step' must be a constant that
// initialize() reads.
template <typename TExec>
struct StepUpFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      const int64_t* /*count*/,
      const int64_t* step) {
    VELOX_USER_CHECK_NOT_NULL(step, "step must be a constant");
    step_ = *step;
  }

  bool call(
      ParDoOutput<Row<int64_t>>& out,
      const int64_t& count,
      const int64_t& /*step*/) {
    for (; next_ < count; ++next_) {
      if (out.full()) {
        return false;
      }
      out.add().template get_writer_at<0>() = next_ * step_;
    }
    next_ = 0;
    return true;
  }

 private:
  int64_t step_{0};
  int64_t next_{0};
};

// Like CountUpFunction, but writes labels that point into the input.
template <typename TExec>
struct CountUpNoCopyFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  static constexpr int32_t reuse_strings_from_arg = 1;

  bool call(
      ParDoOutput<LabelRow>& out,
      const int64_t& count,
      const arg_type<Varchar>& label) {
    for (; next_ < count; ++next_) {
      if (out.full()) {
        return false;
      }
      auto& row = out.add();
      row.template get_writer_at<0>() = next_;
      row.template get_writer_at<1>().setNoCopy(label);
    }
    next_ = 0;
    return true;
  }

 private:
  int64_t next_{0};
};

// Emits one row per input row; declared non-deterministic.
template <typename TExec>
struct NonDeterministicFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  static constexpr bool is_deterministic = false;

  bool call(ParDoOutput<Row<int64_t>>& out, const int64_t& value) {
    out.add().template get_writer_at<0>() = value;
    return true;
  }
};

// Emits (i * scale) for i in [0, count) and fails at i == 2. 'scale' must be
// a constant that initialize() reads.
template <typename TExec>
struct FailAtTwoFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      const int64_t* /*count*/,
      const int64_t* scale) {
    VELOX_USER_CHECK_NOT_NULL(scale, "scale must be a constant");
    scale_ = *scale;
  }

  bool call(
      ParDoOutput<Row<int64_t>>& out,
      const int64_t& count,
      const int64_t& /*scale*/) {
    for (; next_ < count; ++next_) {
      VELOX_USER_CHECK_NE(next_, 2, "Failed at 2");
      out.add().template get_writer_at<0>() = next_ * scale_;
    }
    next_ = 0;
    return true;
  }

 private:
  int64_t scale_{0};
  int64_t next_{0};
};

// Breaks the contract: returns false although the output has room.
template <typename TExec>
struct NeverDoneFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool call(ParDoOutput<Row<int64_t>>& /*out*/, const int64_t& /*value*/) {
    return false;
  }
};

class ParDoSimpleFunctionTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    registerFunction<
        SimpleParDoArrayFunction<CountUpFunction, LabelRow, int64_t, Varchar>::
            Function,
        Array<LabelRow>,
        int64_t,
        Varchar>({"count_up"});
    registerSimpleParDo<CountUpFunction, LabelRow, int64_t, Varchar>(
        "count_up");
    registerFunction<
        SimpleParDoArrayFunction<
            StepUpFunction,
            Row<int64_t>,
            int64_t,
            int64_t>::Function,
        Array<Row<int64_t>>,
        int64_t,
        int64_t>({"step_up"});
    registerSimpleParDo<StepUpFunction, Row<int64_t>, int64_t, int64_t>(
        "step_up");
    registerFunction<
        SimpleParDoArrayFunction<
            CountUpNoCopyFunction,
            LabelRow,
            int64_t,
            Varchar>::Function,
        Array<LabelRow>,
        int64_t,
        Varchar>({"count_up_no_copy"});
    registerSimpleParDo<CountUpNoCopyFunction, LabelRow, int64_t, Varchar>(
        "count_up_no_copy");
    registerFunction<
        SimpleParDoArrayFunction<
            NonDeterministicFunction,
            Row<int64_t>,
            int64_t>::Function,
        Array<Row<int64_t>>,
        int64_t>({"non_deterministic"});
    registerFunction<
        SimpleParDoArrayFunction<
            FailAtTwoFunction,
            Row<int64_t>,
            int64_t,
            int64_t>::Function,
        Array<Row<int64_t>>,
        int64_t,
        int64_t>({"fail_at_two"});
    registerFunction<
        SimpleParDoArrayFunction<NeverDoneFunction, Row<int64_t>, int64_t>::
            Function,
        Array<Row<int64_t>>,
        int64_t>({"never_done"});
    registerSimpleParDo<NeverDoneFunction, Row<int64_t>, int64_t>("never_done");
  }

  RowVectorPtr makeInput() {
    return makeRowVector(
        {"id", "count", "label"},
        {makeFlatVector<int64_t>({1, 2, 3, 4}),
         makeFlatVector<int64_t>({4, 0, 3, 1}),
         makeFlatVector<std::string>(
             {"a", "b", "a long label that is not inlined", "d"})});
  }
};

TEST_F(ParDoSimpleFunctionTest, unnestAndParDoMatch) {
  const auto input = makeInput();
  const auto expected = makeRowVector(
      {"id", "rows"},
      {makeFlatVector<int64_t>({1, 1, 1, 1, 3, 3, 3, 4}),
       makeRowVector(
           {makeFlatVector<int64_t>({0, 1, 2, 3, 0, 1, 2, 0}),
            makeFlatVector<std::string>({
                "a",
                "a",
                "a",
                "a",
                "a long label that is not inlined",
                "a long label that is not inlined",
                "a long label that is not inlined",
                "d",
            })})});

  const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
      PlanBuilder()
          .values({input})
          .project({"id", "count_up(count, label) AS rows"})
          .unnest(
              {"id"}, {"rows"}, std::vector<std::optional<std::string>>{"rows"})
          .planNode());
  AssertQueryBuilder(unnest).assertResults(expected);

  const auto parDo = rewriteUnnestToParDo(unnest);
  ASSERT_NE(std::dynamic_pointer_cast<const core::ParDoNode>(parDo), nullptr);
  // The first batch has 1 row, so each size stops inside the first input
  // row's 4 outputs.
  for (const auto* batchRows : {"1", "3", "1024"}) {
    SCOPED_TRACE(batchRows);
    AssertQueryBuilder(parDo)
        .config(core::QueryConfig::kMaxOutputBatchRows, batchRows)
        .assertResults(expected);
  }
}

TEST_F(ParDoSimpleFunctionTest, matchesUnnestAcrossInputBatches) {
  const auto nullable = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({5, 6, 7}),
       makeNullableFlatVector<int64_t>({2, std::nullopt, 5}),
       makeNullableFlatVector<std::string>({std::nullopt, "f", "g"})});
  const std::vector<RowVectorPtr> input{makeInput(), nullable};
  assertParDoMatchesUnnest(
      input, "count_up(count, label)", {"id"}, {1, 3, 1024}, pool());
  assertParDoMatchesUnnest(
      input, "step_up(count, 5)", {"id", "label"}, {1, 2}, pool());
  assertParDoMatchesUnnest(
      input, "count_up_no_copy(count, label)", {"id"}, {1, 3}, pool());
}

TEST_F(ParDoSimpleFunctionTest, planBuilder) {
  const auto input = makeInput();
  const auto expected = makeRowVector(
      {"id", "index", "label"},
      {makeFlatVector<int64_t>({1, 1, 1, 1, 3, 3, 3, 4}),
       makeFlatVector<int64_t>({0, 1, 2, 3, 0, 1, 2, 0}),
       makeFlatVector<std::string>({
           "a",
           "a",
           "a",
           "a",
           "a long label that is not inlined",
           "a long label that is not inlined",
           "a long label that is not inlined",
           "d",
       })});

  const auto plan =
      PlanBuilder()
          .values({input})
          .parDo("count_up", {"count", "label"}, {"id"}, {"index", "label"})
          .planNode();
  AssertQueryBuilder(plan)
      .config(core::QueryConfig::kMaxOutputBatchRows, "2")
      .assertResults(expected);

  VELOX_ASSERT_THROW(
      PlanBuilder().values({input}).parDo(
          "count_up", {"label", "count"}, {}, {"index", "label"}),
      "ParDo function does not accept these inputs: count_up");
}

TEST_F(ParDoSimpleFunctionTest, batchesStayWithinMaxRows) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({7, 2}),
       makeFlatVector<std::string>({"a", "b"})});
  CursorParameters params;
  params.planNode =
      PlanBuilder()
          .values({input})
          .parDo("count_up", {"count", "label"}, {"id"}, {"index", "label"})
          .planNode();
  params.queryConfigs[core::QueryConfig::kMaxOutputBatchRows] = "3";
  params.serialExecution = true;

  // Input row 1's 7 rows span several batches, and no batch exceeds 3 rows.
  auto cursor = TaskCursor::create(params);
  vector_size_t numRows{0};
  int32_t numBatchesOfRow1{0};
  while (cursor->moveNext()) {
    const auto& batch = cursor->current();
    EXPECT_LE(batch->size(), 3);
    numRows += batch->size();
    const auto* ids = batch->childAt(0)->as<SimpleVector<int64_t>>();
    numBatchesOfRow1 += ids->valueAt(0) == 1 ? 1 : 0;
  }
  EXPECT_EQ(numRows, 9);
  EXPECT_GE(numBatchesOfRow1, 3);
}

TEST_F(ParDoSimpleFunctionTest, nullInputEmitsNothing) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeNullableFlatVector<int64_t>({2, std::nullopt, 1}),
       makeNullableFlatVector<std::string>({"a", "b", std::nullopt})});
  const auto expected = makeRowVector(
      {"id", "index", "label"},
      {makeFlatVector<int64_t>({1, 1}),
       makeFlatVector<int64_t>({0, 1}),
       makeFlatVector<std::string>({"a", "a"})});

  const auto plan =
      PlanBuilder()
          .values({input})
          .parDo("count_up", {"count", "label"}, {"id"}, {"index", "label"})
          .planNode();
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoSimpleFunctionTest, noOutputRows) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({0, 0}),
       makeFlatVector<std::string>({"a", "b"})});
  const auto plan =
      PlanBuilder()
          .values({input})
          .parDo("count_up", {"count", "label"}, {"id"}, {"index", "label"})
          .planNode();
  AssertQueryBuilder(plan).assertEmptyResults();
}

TEST_F(ParDoSimpleFunctionTest, initializeReadsConstantInput) {
  const auto input = makeInput();
  const auto expected = makeRowVector(
      {"id", "rows"},
      {makeFlatVector<int64_t>({1, 1, 1, 1, 3, 3, 3, 4}),
       makeRowVector({makeFlatVector<int64_t>({0, 5, 10, 15, 0, 5, 10, 0})})});

  const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
      PlanBuilder()
          .values({input})
          .project({"id", "step_up(count, 5) AS rows"})
          .unnest(
              {"id"}, {"rows"}, std::vector<std::optional<std::string>>{"rows"})
          .planNode());
  AssertQueryBuilder(unnest).assertResults(expected);

  const auto parDo = rewriteUnnestToParDo(unnest);
  ASSERT_NE(std::dynamic_pointer_cast<const core::ParDoNode>(parDo), nullptr);
  AssertQueryBuilder(parDo)
      .config(core::QueryConfig::kMaxOutputBatchRows, "3")
      .assertResults(expected);

  // A column 'step' is not a constant, so initialize() rejects it.
  const auto nonConstant =
      PlanBuilder()
          .values({input})
          .parDo("step_up", {"count", "id"}, {"id"}, {"value"})
          .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(nonConstant).copyResults(pool()),
      "step must be a constant");
}

TEST_F(ParDoSimpleFunctionTest, reusedInputStringsStayAlive) {
  const std::string label(64, 'x');
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<int64_t>({2}),
       makeFlatVector<std::string>({label})});
  CursorParameters params;
  params.planNode =
      PlanBuilder()
          .values({input})
          .parDo(
              "count_up_no_copy", {"count", "label"}, {"id"}, {"index", "copy"})
          .planNode();
  params.serialExecution = true;
  params.copyResult = false;

  // The emitted labels point into the input, so the output must hold the
  // input's string buffers.
  auto cursor = TaskCursor::create(params);
  ASSERT_TRUE(cursor->moveNext());
  const auto* labels = input->childAt(2)->asFlatVector<StringView>();
  const auto* copies =
      cursor->current()->childAt(2)->asFlatVector<StringView>();
  ASSERT_NE(copies, nullptr);
  EXPECT_EQ(copies->valueAt(0), StringView(label));
  EXPECT_EQ(copies->valueAt(0).data(), labels->valueAt(0).data());
  const auto& buffers = copies->stringBuffers();
  EXPECT_NE(
      std::find(buffers.begin(), buffers.end(), labels->stringBuffers()[0]),
      buffers.end());
}

TEST_F(ParDoSimpleFunctionTest, scalarFunctionKeepsDeterminism) {
  const auto countUp = exec::simpleFunctions().resolveFunction(
      "count_up", {BIGINT(), VARCHAR()});
  ASSERT_TRUE(countUp.has_value());
  EXPECT_TRUE(countUp->metadata().deterministic);

  const auto nonDeterministic =
      exec::simpleFunctions().resolveFunction("non_deterministic", {BIGINT()});
  ASSERT_TRUE(nonDeterministic.has_value());
  EXPECT_FALSE(nonDeterministic->metadata().deterministic);
}

TEST_F(ParDoSimpleFunctionTest, failedRowDoesNotLeakResumePosition) {
  const auto input =
      makeRowVector({"count"}, {makeFlatVector<int64_t>({3, 2})});
  // Row 0 fails at i == 2 and TRY turns it into null. Row 1 runs on the same
  // function instance and must start at 0 with the scale from initialize().
  auto arrays = makeArrayOfRowVector(
      ROW({BIGINT()}),
      {{}, {Variant::row({int64_t{0}}), Variant::row({int64_t{10}})}});
  arrays->setNull(0, true);
  const auto expected = makeRowVector({arrays});

  const auto plan = PlanBuilder()
                        .values({input})
                        .project({"try(fail_at_two(count, 10))"})
                        .planNode();
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoSimpleFunctionTest, rowNotDoneWithRoomLeftFails) {
  const auto input = makeRowVector({"value"}, {makeFlatVector<int64_t>({1})});
  const auto parDo = PlanBuilder()
                         .values({input})
                         .parDo("never_done", {"value"}, {}, {"out"})
                         .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(parDo).copyResults(pool()),
      "Simple ParDo function must finish a row when the output has room");

  const auto scalar =
      PlanBuilder().values({input}).project({"never_done(value)"}).planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(scalar).copyResults(pool()),
      "Simple ParDo function must finish a row when the output has room");
}

} // namespace
} // namespace facebook::velox::exec::test
