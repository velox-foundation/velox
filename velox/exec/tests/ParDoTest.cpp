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
#include "velox/exec/ParDo.h"

#include <random>

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Cursor.h"
#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"

namespace facebook::velox::exec::test {
namespace {

using LabelRow = Row<int64_t, Varchar, Map<int32_t, double>>;

// Emits 'count' rows (i, label, {k: i / 2 for k < i % 3}).
template <typename TExec>
struct RepeatLabelFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  template <typename TCount>
  void call(
      out_type<Array<LabelRow>>& out,
      const TCount& count,
      const arg_type<Varchar>& label) {
    for (int64_t i = 0; i < count; ++i) {
      auto& row = out.add_item();
      row.template get_writer_at<0>() = i;
      row.template get_writer_at<1>().copy_from(label);
      auto& scores = row.template get_writer_at<2>();
      for (int32_t key = 0; key < i % 3; ++key) {
        auto [keyWriter, valueWriter] = scores.add_item();
        keyWriter = key;
        valueWriter = i * 0.5;
      }
    }
  }
};

// Emits 'count' rows (value + i) per input row, where 'count' must be a
// constant that initialize() reads. Returns null for a negative 'value'.
template <typename TExec>
struct RepeatConstantFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      const int64_t* count,
      const int64_t* /*value*/) {
    VELOX_USER_CHECK_NOT_NULL(count, "count must be a constant");
    count_ = *count;
  }

  bool call(
      out_type<Array<Row<int64_t>>>& out,
      const int64_t& /*count*/,
      const int64_t& value) {
    if (value < 0) {
      return false;
    }
    for (int64_t i = 0; i < count_; ++i) {
      out.add_item().template get_writer_at<0>() = value + i;
    }
    return true;
  }

 private:
  int64_t count_{0};
};

// Emits 'count' rows: (i, "v") for even i and a null row for odd i.
template <typename TExec>
struct NullOddRowsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void call(out_type<Array<Row<int64_t, Varchar>>>& out, const int64_t& count) {
    for (int64_t i = 0; i < count; ++i) {
      if (i % 2 == 1) {
        out.add_null();
        continue;
      }
      auto& row = out.add_item();
      row.template get_writer_at<0>() = i;
      row.template get_writer_at<1>() = "v";
    }
  }
};

// Emits one row with 'value', or -1 when 'value' is null.
template <typename TExec>
struct OrMinusOneFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void callNullable(out_type<Array<Row<int64_t>>>& out, const int64_t* value) {
    out.add_item().template get_writer_at<0>() = value == nullptr ? -1 : *value;
  }
};

// Emits 'count' rows (i, label) whose label points into the input.
template <typename TExec>
struct RepeatLabelNoCopyFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  static constexpr int32_t reuse_strings_from_arg = 1;

  void call(
      out_type<Array<Row<int64_t, Varchar>>>& out,
      const int64_t& count,
      const arg_type<Varchar>& label) {
    for (int64_t i = 0; i < count; ++i) {
      auto& row = out.add_item();
      row.template get_writer_at<0>() = i;
      row.template get_writer_at<1>().setNoCopy(label);
    }
  }
};

// Returns rows (0), (1), ..., (count - 1).
template <typename TExec>
struct RangeRowsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void call(out_type<Array<Row<int64_t>>>& out, const int64_t& count) {
    for (int64_t i = 0; i < count; ++i) {
      out.add_item().template get_writer_at<0>() = i;
    }
  }
};

// Returns rows (0)..(count - 1). Fails with a user error for a negative count
// and with an internal error for a count over 100.
template <typename TExec>
struct CheckedRangeFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  Status call(out_type<Array<Row<int64_t>>>& out, const int64_t& count) {
    if (count < 0) {
      return Status::UserError(
          fmt::format("count must not be negative: {}", count));
    }
    if (count > 100) {
      return Status::UnknownError(fmt::format("count is too large: {}", count));
    }
    for (int64_t i = 0; i < count; ++i) {
      out.add_item().template get_writer_at<0>() = i;
    }
    return Status::OK();
  }
};

// Emits 0..count-1 through a typed emitter, pausing mid-row when a batch
// fills.
class RangeFn {
 public:
  using Emitter = ParDoEmitter<int64_t>;

  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (inputs.size() != 1 || !inputs[0]->type()->isBigint()) {
      return std::nullopt;
    }
    return std::vector<TypePtr>{BIGINT()};
  }

  RangeFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/)
      : channel_{inputType->getChildIdx(
            inputs[0]->asUnchecked<core::FieldAccessTypedExpr>()->name())} {}

  void addInput(const RowVectorPtr& input) {
    counts_ = input->childAt(channel_)->asFlatVector<int64_t>();
    next_ = 0;
  }

  bool process(vector_size_t row, Emitter& emitter) {
    const auto count = counts_->valueAt(row);
    while (next_ < count) {
      if (!emitter.emit(next_++)) {
        if (next_ < count) {
          return false;
        }
      }
    }
    next_ = 0;
    return true;
  }

 private:
  const column_index_t channel_;
  const FlatVector<int64_t>* counts_{nullptr};
  // Next value to emit for the current row.
  int64_t next_{0};
};

// Emits each row's 'label' 'count' times without copying its bytes.
class RepeatStringFn {
 public:
  using Emitter = ParDoEmitter<StringView>;

  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (inputs.size() != 2) {
      return std::nullopt;
    }
    return std::vector<TypePtr>{VARCHAR()};
  }

  RepeatStringFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/)
      : countChannel_{inputType->getChildIdx(
            inputs[0]->asUnchecked<core::FieldAccessTypedExpr>()->name())},
        labelChannel_{inputType->getChildIdx(
            inputs[1]->asUnchecked<core::FieldAccessTypedExpr>()->name())} {}

  void addInput(const RowVectorPtr& input) {
    counts_ = input->childAt(countChannel_)->asFlatVector<int64_t>();
    labels_ = input->childAt(labelChannel_)->asFlatVector<StringView>();
  }

  bool process(vector_size_t row, Emitter& emitter) {
    emitter.retainStringBuffers(labels_);
    for (int64_t i = 0; i < counts_->valueAt(row); ++i) {
      emitter.emit(labels_->valueAt(row));
    }
    return true;
  }

 private:
  const column_index_t countChannel_;
  const column_index_t labelChannel_;
  const FlatVector<int64_t>* counts_{nullptr};
  const FlatVector<StringView>* labels_{nullptr};
};

// Emits (i, i is even) for i in 0..count-1.
class EvenFn {
 public:
  using Emitter = ParDoEmitter<int64_t, bool>;

  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (inputs.size() != 1 || !inputs[0]->type()->isBigint()) {
      return std::nullopt;
    }
    return std::vector<TypePtr>{BIGINT(), BOOLEAN()};
  }

  EvenFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/)
      : channel_{inputType->getChildIdx(
            inputs[0]->asUnchecked<core::FieldAccessTypedExpr>()->name())} {}

  void addInput(const RowVectorPtr& input) {
    counts_ = input->childAt(channel_)->asFlatVector<int64_t>();
  }

  bool process(vector_size_t row, Emitter& emitter) {
    for (int64_t i = 0; i < counts_->valueAt(row); ++i) {
      emitter.emit(i, i % 2 == 0);
    }
    return true;
  }

 private:
  const column_index_t channel_;
  const FlatVector<int64_t>* counts_{nullptr};
};

// Emits each element of an ARRAY(VARCHAR) column without copying its bytes.
class ExplodeStringsFn {
 public:
  using Emitter = ParDoEmitter<StringView>;

  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (inputs.size() != 1) {
      return std::nullopt;
    }
    return std::vector<TypePtr>{VARCHAR()};
  }

  ExplodeStringsFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/)
      : channel_{inputType->getChildIdx(
            inputs[0]->asUnchecked<core::FieldAccessTypedExpr>()->name())} {}

  void addInput(const RowVectorPtr& input) {
    arrays_ = input->childAt(channel_)->as<ArrayVector>();
    elements_ = arrays_->elements()->asFlatVector<StringView>();
  }

  bool process(vector_size_t row, Emitter& emitter) {
    emitter.retainStringBuffers(arrays_);
    const auto offset = arrays_->offsetAt(row);
    for (vector_size_t i = 0; i < arrays_->sizeAt(row); ++i) {
      emitter.emit(elements_->valueAt(offset + i));
    }
    return true;
  }

 private:
  const column_index_t channel_;
  const ArrayVector* arrays_{nullptr};
  const FlatVector<StringView>* elements_{nullptr};
};

class ParDoTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    registerFunction<RepeatLabelFunction, Array<LabelRow>, int64_t, Varchar>(
        {"repeat_label"});
    registerFunction<RepeatLabelFunction, Array<LabelRow>, int32_t, Varchar>(
        {"repeat_label"});
    registerArrayFunctionParDo<RepeatLabelFunction, LabelRow, int64_t, Varchar>(
        "repeat_label");
    registerArrayFunctionParDo<
        RepeatConstantFunction,
        Row<int64_t>,
        int64_t,
        int64_t>("repeat_constant");
    registerArrayFunctionParDo<
        NullOddRowsFunction,
        Row<int64_t, Varchar>,
        int64_t>("null_odd_rows");
    registerArrayFunctionParDo<OrMinusOneFunction, Row<int64_t>, int64_t>(
        "or_minus_one");
    registerFunction<
        RepeatConstantFunction,
        Array<Row<int64_t>>,
        int64_t,
        int64_t>({"repeat_constant"});
    registerArrayFunctionParDo<
        RepeatLabelNoCopyFunction,
        Row<int64_t, Varchar>,
        int64_t,
        Varchar>("repeat_label_no_copy");
    registerParDoFunction<RangeFn>("range");
    registerParDoFunction<ExplodeStringsFn>("explode_strings");
    registerParDoFunction<EvenFn>("even");
    registerArrayFunctionParDo<CheckedRangeFunction, Row<int64_t>, int64_t>(
        "checked_range");
    // A scalar function with the same name as a typed-emitter ParDo function.
    registerFunction<RangeRowsFunction, Array<Row<int64_t>>, int64_t>(
        {"range"});
    registerParDoFunction<RepeatStringFn>("repeat_string");
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    Type::registerSerDe();
    core::ITypedExpr::registerSerDe();
    core::PlanNode::registerSerDe();
  }

  // project(id, repeat_label(count, label)) + unnest, as SQL
  // "CROSS JOIN UNNEST(repeat_label(count, label)) AS t(row)" plans it.
  static std::shared_ptr<const core::UnnestNode> unnestPlan(
      const std::vector<RowVectorPtr>& input) {
    return std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values(input)
            .project({"id", "repeat_label(count, label) AS rows"})
            .unnest(
                {"id"},
                {"rows"},
                std::vector<std::optional<std::string>>{"row"})
            .planNode());
  }

  static core::PlanNodePtr parDoNode(
      const std::vector<RowVectorPtr>& input,
      const std::string& functionName,
      std::vector<core::TypedExprPtr> inputs,
      const RowTypePtr& functionOutputType) {
    return PlanBuilder()
        .values(input)
        .addNode([&](std::string id, core::PlanNodePtr source) {
          return std::make_shared<core::ParDoNode>(
              id,
              functionName,
              std::move(inputs),
              std::vector<core::FieldAccessTypedExprPtr>{
                  std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "id")},
              functionOutputType,
              std::move(source));
        })
        .planNode();
  }

  static core::TypedExprPtr column(const TypePtr& type, std::string name) {
    return std::make_shared<core::FieldAccessTypedExpr>(type, std::move(name));
  }

  static RowTypePtr labelOutputType() {
    return ROW({
        {"index", BIGINT()},
        {"label", VARCHAR()},
        {"scores", MAP(INTEGER(), DOUBLE())},
    });
  }

  RowVectorPtr
  makeLabelInput(vector_size_t numRows, int64_t maxCount, uint32_t seed) {
    std::mt19937 rng{seed};
    std::vector<int64_t> counts;
    std::vector<std::optional<std::string>> labels;
    for (auto row = 0; row < numRows; ++row) {
      counts.push_back(
          std::uniform_int_distribution<int64_t>{0, maxCount}(rng));
      labels.push_back(
          std::uniform_int_distribution<int>{0, 9}(rng) == 0
              ? std::nullopt
              : std::optional<std::string>(
                    fmt::format("label_number_{}", row)));
    }
    return makeRowVector(
        {"id", "count", "label"},
        {makeFlatVector<int64_t>(
             numRows, [seed](auto row) { return seed * 1'000'000 + row; }),
         makeFlatVector<int64_t>(counts),
         makeNullableFlatVector<std::string>(labels)});
  }
};

TEST_F(ParDoTest, arrayFunction) {
  const std::string kLongLabel{"a_label_longer_than_inline"};
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<int64_t>({2, 0, 1, 3}),
       makeNullableFlatVector<std::string>(
           {"aa", "bb", std::nullopt, kLongLabel})});
  // Row 2 has count 0 and row 3 a null label, so neither emits.
  const auto expected = makeRowVector(
      {"id", "index", "label", "scores"},
      {makeFlatVector<int64_t>({1, 1, 4, 4, 4}),
       makeFlatVector<int64_t>({0, 1, 0, 1, 2}),
       makeFlatVector<std::string>(
           {"aa", "aa", kLongLabel, kLongLabel, kLongLabel}),
       makeMapVector<int32_t, double>(
           {{}, {{0, 0.5}}, {}, {{0, 0.5}}, {{0, 1.0}, {1, 1.0}}})});

  const auto plan = parDoNode(
      {input},
      "repeat_label",
      {column(BIGINT(), "count"), column(VARCHAR(), "label")},
      labelOutputType());
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoTest, constantInput) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({5, 5}),
       makeFlatVector<std::string>({"aa", "bb"})});
  const auto expected = makeRowVector(
      {"id", "index", "label", "scores"},
      {makeFlatVector<int64_t>({1, 1, 2, 2}),
       makeFlatVector<int64_t>({0, 1, 0, 1}),
       makeFlatVector<std::string>({"aa", "aa", "bb", "bb"}),
       makeMapVector<int32_t, double>({{}, {{0, 0.5}}, {}, {{0, 0.5}}})});

  const auto plan = parDoNode(
      {input},
      "repeat_label",
      {std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{2})),
       column(VARCHAR(), "label")},
      labelOutputType());
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoTest, rowLargerThanBatchTarget) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<int64_t>({7}),
       makeFlatVector<std::string>({"x"})});
  const auto plan = parDoNode(
      {input},
      "repeat_label",
      {column(BIGINT(), "count"), column(VARCHAR(), "label")},
      labelOutputType());
  const auto expected = makeRowVector(
      {"id", "index", "label", "scores"},
      {makeFlatVector<int64_t>(7, [](auto /*row*/) { return 1; }),
       makeFlatVector<int64_t>(7, [](auto row) { return row; }),
       makeFlatVector<std::string>(7, [](auto /*row*/) { return "x"; }),
       makeMapVector<int32_t, double>(
           {{},
            {{0, 0.5}},
            {{0, 1.0}, {1, 1.0}},
            {},
            {{0, 2.0}},
            {{0, 2.5}, {1, 2.5}},
            {}})});

  AssertQueryBuilder(plan)
      .config(core::QueryConfig::kMaxOutputBatchRows, "2")
      .assertResults(expected);
}

TEST_F(ParDoTest, wideReplicatedColumnKeepsBatchesFull) {
  const vector_size_t numRows{1'000};
  const std::string payload(4'096, 'p');
  const auto input = makeRowVector(
      {"payload", "count", "label"},
      {makeFlatVector<std::string>(
           numRows, [&](auto /*row*/) { return payload; }),
       makeFlatVector<int64_t>(numRows, [](auto /*row*/) { return 1; }),
       makeFlatVector<std::string>(numRows, [](auto /*row*/) { return "x"; })});
  core::PlanNodeId parDoId;
  const auto plan =
      PlanBuilder()
          .values({input})
          .addNode([&](std::string id, core::PlanNodePtr source) {
            parDoId = id;
            return std::make_shared<core::ParDoNode>(
                id,
                "repeat_label",
                std::vector<core::TypedExprPtr>{
                    column(BIGINT(), "count"), column(VARCHAR(), "label")},
                std::vector<core::FieldAccessTypedExprPtr>{
                    std::make_shared<core::FieldAccessTypedExpr>(
                        VARCHAR(), "payload")},
                labelOutputType(),
                std::move(source));
          })
          .planNode();

  // The replicated column is a dictionary over the input, so its bytes must
  // not shrink the batches. Counting them takes 10 batches instead of 3.
  std::shared_ptr<Task> task;
  const auto result = AssertQueryBuilder(plan).copyResults(pool(), task);
  EXPECT_EQ(result->size(), numRows);
  EXPECT_LE(toPlanStats(task->taskStats()).at(parDoId).outputVectors, 3);
}

TEST_F(ParDoTest, sharedStringBuffersKeepBatchesFull) {
  const vector_size_t numRows{1'000};
  const std::string label(4'096, 'x');
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
       makeFlatVector<int64_t>(numRows, [](auto /*row*/) { return 1; }),
       makeFlatVector<std::string>(
           numRows, [&](auto /*row*/) { return label; })});
  core::PlanNodeId parDoId;
  const auto plan =
      PlanBuilder()
          .values({input})
          .parDo("repeat_string", {"count", "label"}, {"id"}, {"copy"})
          .capturePlanNodeId(parDoId)
          .planNode();

  // The emitted strings point into the input's buffers, so those bytes must
  // not shrink the batches. Counting them takes 10 batches instead of 3.
  std::shared_ptr<Task> task;
  const auto result = AssertQueryBuilder(plan).copyResults(pool(), task);
  EXPECT_EQ(result->size(), numRows);
  EXPECT_LE(toPlanStats(task->taskStats()).at(parDoId).outputVectors, 3);
}

TEST_F(ParDoTest, widerRowsShrinkLaterBatches) {
  auto makeInput = [&](vector_size_t numRows, const std::string& label) {
    return makeRowVector(
        {"id", "count", "label"},
        {makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
         makeFlatVector<int64_t>(numRows, [](auto /*row*/) { return 1; }),
         makeFlatVector<std::string>(
             numRows, [&](auto /*row*/) { return label; })});
  };
  // Many narrow rows first, so the estimate settles low, then rows 100KB wide.
  // Each wide input ends its batch early, so the estimate has to follow those
  // batches too.
  const std::string wide(100'000, 'w');
  core::PlanNodeId parDoId;
  const auto plan = PlanBuilder()
                        .values(
                            {makeInput(5'000, "x"),
                             makeInput(100, wide),
                             makeInput(100, wide),
                             makeInput(100, wide),
                             makeInput(100, wide)})
                        .parDo(
                            "repeat_label",
                            {"count", "label"},
                            {"id"},
                            {"index", "label", "scores"})
                        .capturePlanNodeId(parDoId)
                        .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config(core::QueryConfig::kPreferredOutputBatchBytes, "1000000")
      .copyResults(pool(), task);
  // About 10 rows of 100KB fit 1MB, so the last three wide inputs take about
  // 10 batches each instead of one 10MB batch each.
  EXPECT_GT(toPlanStats(task->taskStats()).at(parDoId).outputVectors, 20);
}

TEST_F(ParDoTest, functionOutputTypeMustMatchFunction) {
  const auto input = makeRowVector(
      {"id", "count"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({2})});
  const auto plan = parDoNode(
      {input}, "range", {column(BIGINT(), "count")}, ROW("value", VARCHAR()));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "ParDoNode output types must match what the function emits: range");
}

TEST_F(ParDoTest, rowColumnOutputNeedsArrayFunction) {
  const auto input = makeRowVector(
      {"id", "count"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({2})});
  const auto plan = parDoNode(
      {input},
      "range",
      {column(BIGINT(), "count")},
      ROW("value", ROW("x", BIGINT())));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "ParDoNode output types must match what the function emits: range");
}

TEST_F(ParDoTest, nestedFieldInputIsRejected) {
  const auto source =
      PlanBuilder()
          .values({makeRowVector(
              {"id", "s"},
              {makeFlatVector<int64_t>({1}),
               makeRowVector({"x"}, {makeFlatVector<int64_t>({2})})})})
          .planNode();
  const auto nested = std::make_shared<core::FieldAccessTypedExpr>(
      BIGINT(), column(ROW("x", BIGINT()), "s"), "x");
  VELOX_ASSERT_THROW(
      std::make_shared<core::ParDoNode>(
          "pardo",
          "range",
          std::vector<core::TypedExprPtr>{nested},
          std::vector<core::FieldAccessTypedExprPtr>{},
          ROW("value", BIGINT()),
          source),
      R"(ParDo inputs must be source columns or constants: "s"["x"])");
  VELOX_ASSERT_THROW(
      std::make_shared<core::ParDoNode>(
          "pardo",
          "range",
          std::vector<core::TypedExprPtr>{column(BIGINT(), "id")},
          std::vector<core::FieldAccessTypedExprPtr>{nested},
          ROW("value", BIGINT()),
          source),
      R"(ParDo replicated columns must be source columns: "s"["x"])");
}

TEST_F(ParDoTest, reusedInputStringsStayAlive) {
  const std::string label(64, 'x');
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<int64_t>({2}),
       makeFlatVector<std::string>({label})});
  CursorParameters params;
  params.planNode = PlanBuilder()
                        .values({input})
                        .parDo(
                            "repeat_label_no_copy",
                            {"count", "label"},
                            {"id"},
                            {"index", "copy"})
                        .planNode();
  params.serialExecution = true;
  params.copyResult = false;

  // The emitted labels point into the input, so the output must hold the
  // input's string buffers.
  auto cursor = TaskCursor::create(params);
  ASSERT_TRUE(cursor->moveNext());
  const auto* copies =
      cursor->current()->childAt(2)->asFlatVector<StringView>();
  ASSERT_NE(copies, nullptr);
  EXPECT_EQ(copies->valueAt(0), StringView(label));
  EXPECT_FALSE(copies->stringBuffers().empty());
}

TEST_F(ParDoTest, functionErrorStatus) {
  auto plan = [&](int64_t count) {
    return PlanBuilder()
        .values({makeRowVector(
            {"id", "count"},
            {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({count})})})
        .parDo("checked_range", {"count"}, {"id"}, {"value"})
        .planNode();
  };
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan(-1)).copyResults(pool()),
      "count must not be negative: -1");
  VELOX_ASSERT_RUNTIME_THROW(
      AssertQueryBuilder(plan(200)).copyResults(pool()),
      "count is too large: 200");
}

TEST_F(ParDoTest, outputNamesMustBeUnique) {
  const auto source =
      PlanBuilder()
          .values({makeRowVector(
              {"id", "count"},
              {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({2})})})
          .planNode();
  VELOX_ASSERT_THROW(
      std::make_shared<core::ParDoNode>(
          "pardo",
          "range",
          std::vector<core::TypedExprPtr>{column(BIGINT(), "count")},
          std::vector<core::FieldAccessTypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "id")},
          ROW("id", BIGINT()),
          source),
      "ParDo output names must be unique: id");
}

TEST_F(ParDoTest, booleanOutput) {
  const auto input = makeRowVector(
      {"id", "count"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({3, 2})});
  const auto plan = PlanBuilder()
                        .values({input})
                        .parDo("even", {"count"}, {"id"}, {"value", "even"})
                        .planNode();
  AssertQueryBuilder(plan).assertResults(makeRowVector(
      {"id", "value", "even"},
      {makeFlatVector<int64_t>({1, 1, 1, 2, 2}),
       makeFlatVector<int64_t>({0, 1, 2, 0, 1}),
       makeFlatVector<bool>({true, false, true, true, false})}));
}

TEST_F(ParDoTest, stringsFromArrayInputStayAlive) {
  const std::string word(64, 'w');
  const auto input = makeRowVector(
      {"id", "words"},
      {makeFlatVector<int64_t>({1}),
       makeArrayVector<std::string>({{word, word}})});
  CursorParameters params;
  params.planNode = PlanBuilder()
                        .values({input})
                        .parDo("explode_strings", {"words"}, {"id"}, {"word"})
                        .planNode();
  params.serialExecution = true;
  params.copyResult = false;

  // The emitted words point into the array's elements, so the output must
  // hold their string buffers.
  auto cursor = TaskCursor::create(params);
  ASSERT_TRUE(cursor->moveNext());
  const auto* words = cursor->current()->childAt(1)->asFlatVector<StringView>();
  ASSERT_NE(words, nullptr);
  EXPECT_EQ(words->valueAt(0), StringView(word));
  EXPECT_FALSE(words->stringBuffers().empty());
}

TEST_F(ParDoTest, initializeReadsConstantInput) {
  const auto input = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<int64_t>({10, -1, 20})});
  // Row 2 returns a null array, so it emits nothing.
  const auto expected = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 1, 3, 3}),
       makeFlatVector<int64_t>({10, 11, 20, 21})});

  const auto plan = parDoNode(
      {input},
      "repeat_constant",
      {std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{2})),
       column(BIGINT(), "value")},
      ROW("value", BIGINT()));
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoTest, nullElementRowHasNullFields) {
  const auto input = makeRowVector(
      {"id", "count"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({3})});
  const auto expected = makeRowVector(
      {"id", "index", "label"},
      {makeFlatVector<int64_t>({1, 1, 1}),
       makeNullableFlatVector<int64_t>({0, std::nullopt, 2}),
       makeNullableFlatVector<std::string>({"v", std::nullopt, "v"})});

  const auto plan = parDoNode(
      {input},
      "null_odd_rows",
      {column(BIGINT(), "count")},
      ROW({{"index", BIGINT()}, {"label", VARCHAR()}}));
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoTest, nullableFunctionSeesNullInputs) {
  const auto input = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 2}),
       makeNullableFlatVector<int64_t>({7, std::nullopt})});
  const auto expected = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({7, -1})});

  const auto plan = parDoNode(
      {input},
      "or_minus_one",
      {column(BIGINT(), "value")},
      ROW("value", BIGINT()));
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(ParDoTest, planBuilder) {
  const auto input = makeRowVector(
      {"id", "count", "label"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({2, 1}),
       makeFlatVector<std::string>({"aa", "bb"})});
  const auto expected = makeRowVector(
      {"id", "index", "label", "scores"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<int64_t>({0, 1, 0}),
       makeFlatVector<std::string>({"aa", "aa", "bb"}),
       makeMapVector<int32_t, double>({{}, {{0, 0.5}}, {}})});

  const auto plan = PlanBuilder()
                        .values({input})
                        .parDo(
                            "repeat_label",
                            {"count", "label"},
                            {"id"},
                            {"index", "label", "scores"})
                        .planNode();
  AssertQueryBuilder(plan).assertResults(expected);

  // A constant expression is evaluated when the plan is built.
  const auto folded = PlanBuilder()
                          .values({input})
                          .parDo(
                              "repeat_label",
                              {"CAST(2 AS BIGINT)", "label"},
                              {"id"},
                              {"index", "label", "scores"})
                          .planNode();
  const auto* parDo = dynamic_cast<const core::ParDoNode*>(folded.get());
  ASSERT_NE(parDo, nullptr);
  EXPECT_TRUE(parDo->inputs()[0]->isConstantKind());
  AssertQueryBuilder(folded).assertResults(makeRowVector(
      {"id", "index", "label", "scores"},
      {makeFlatVector<int64_t>({1, 1, 2, 2}),
       makeFlatVector<int64_t>({0, 1, 0, 1}),
       makeFlatVector<std::string>({"aa", "aa", "bb", "bb"}),
       makeMapVector<int32_t, double>({{}, {{0, 0.5}}, {}, {{0, 0.5}}})}));

  VELOX_ASSERT_THROW(
      PlanBuilder().values({input}).parDo(
          "repeat_label", {"count + 1", "label"}, {}, {"x", "y", "z"}),
      "ParDo inputs must be source columns or constants");
  VELOX_ASSERT_THROW(
      PlanBuilder().values({input}).parDo("repeat_label", {"label"}, {}, {"x"}),
      "ParDo function does not accept these inputs: repeat_label(VARCHAR)");
}

TEST_F(ParDoTest, typedEmitterPausesMidRow) {
  const auto input = makeRowVector(
      {"id", "count"},
      {makeFlatVector<int64_t>({1, 2, 3}), makeFlatVector<int64_t>({4, 0, 3})});
  const auto expected = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 1, 1, 1, 3, 3, 3}),
       makeFlatVector<int64_t>({0, 1, 2, 3, 0, 1, 2})});

  const auto plan = parDoNode(
      {input}, "range", {column(BIGINT(), "count")}, ROW("value", BIGINT()));
  for (const auto* batchRows : {"1", "3", "1024"}) {
    SCOPED_TRACE(batchRows);
    AssertQueryBuilder(plan)
        .config(core::QueryConfig::kMaxOutputBatchRows, batchRows)
        .assertResults(expected);
  }
}

TEST_F(ParDoTest, rewriteUnnestToParDo) {
  const auto input = makeLabelInput(50, 10, 1);
  const auto unnest = unnestPlan({input});

  const auto rewritten = rewriteUnnestToParDo(unnest);
  ASSERT_NE(rewritten, unnest);
  // Keeps the id, so per-node stats still match the original plan.
  EXPECT_EQ(rewritten->id(), unnest->id());
  ASSERT_TRUE(rewritten->outputType()->equivalent(*unnest->outputType()));
  EXPECT_EQ(rewritten->outputType()->names(), unnest->outputType()->names());
  EXPECT_NE(
      std::dynamic_pointer_cast<const core::ParDoNode>(rewritten), nullptr);

  const auto expected = AssertQueryBuilder(unnest).copyResults(pool());
  AssertQueryBuilder(rewritten).assertResults(expected);
}

TEST_F(ParDoTest, rewriteKeepsRenamedReplicatedColumns) {
  const auto input = makeLabelInput(30, 6, 2);
  const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
      PlanBuilder()
          .values({input})
          .project({"id AS request", "repeat_label(count, label) AS rows"})
          .unnest(
              {"request"},
              {"rows"},
              std::vector<std::optional<std::string>>{"row"})
          .planNode());

  const auto rewritten = rewriteUnnestToParDo(unnest);
  ASSERT_NE(rewritten, unnest);
  EXPECT_EQ(rewritten->outputType()->names(), unnest->outputType()->names());
  EXPECT_NE(
      std::dynamic_pointer_cast<const core::ParDoNode>(rewritten->sources()[0]),
      nullptr);
  AssertQueryBuilder(rewritten).assertResults(
      AssertQueryBuilder(unnest).copyResults(pool()));
}

TEST_F(ParDoTest, rewritePerFieldNames) {
  const auto input = makeLabelInput(50, 10, 3);
  const auto project =
      PlanBuilder()
          .values({input})
          .project({"id AS request", "repeat_label(count, label) AS rows"})
          .planNode();
  const auto rows = std::make_shared<core::FieldAccessTypedExpr>(
      project->outputType()->findChild("rows"), "rows");
  const std::vector<core::FieldAccessTypedExprPtr> replicated{
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "request")};

  // As Presto plans "CROSS JOIN UNNEST(...) AS t(index, label_0, scores)".
  const auto parDo = rewriteUnnestToParDo(
      "unnest",
      rows,
      {"index", "label_0", "scores"},
      /*splitRowFields=*/true,
      replicated,
      project);
  ASSERT_NE(parDo, nullptr);
  EXPECT_EQ(
      parDo->outputType()->names(),
      (std::vector<std::string>{"request", "index", "label_0", "scores"}));

  // Same rows as UNNEST, with the element ROW split into its fields.
  const auto unnested =
      AssertQueryBuilder(unnestPlan({input})).copyResults(pool());
  const auto* row = unnested->childAt(1)->as<RowVector>();
  AssertQueryBuilder(parDo).assertResults(makeRowVector(
      {"request", "index", "label_0", "scores"},
      {unnested->childAt(0),
       row->childAt(0),
       row->childAt(1),
       row->childAt(2)}));

  EXPECT_EQ(
      rewriteUnnestToParDo(
          "unnest",
          rows,
          {"a", "b"},
          /*splitRowFields=*/true,
          replicated,
          project),
      nullptr);
}

TEST_F(ParDoTest, rewriteSingleFieldRow) {
  const auto input = makeRowVector({"id"}, {makeFlatVector<int64_t>({10, 20})});
  const auto rowsType = ARRAY(ROW("c0", BIGINT()));
  const auto project = std::make_shared<core::ProjectNode>(
      "project",
      std::vector<std::string>{"id", "rows"},
      std::vector<core::TypedExprPtr>{
          column(BIGINT(), "id"),
          std::make_shared<core::CallTypedExpr>(
              rowsType,
              std::vector<core::TypedExprPtr>{
                  std::make_shared<core::ConstantTypedExpr>(
                      BIGINT(), variant(int64_t{2})),
                  column(BIGINT(), "id")},
              "repeat_constant")},
      PlanBuilder().values({input}).planNode());
  const auto rows =
      std::make_shared<core::FieldAccessTypedExpr>(rowsType, "rows");
  const std::vector<core::FieldAccessTypedExprPtr> replicated{
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "id")};

  // Presto's form: the one name is the ROW's only field.
  const auto fields = rewriteUnnestToParDo(
      "unnest", rows, {"value"}, /*splitRowFields=*/true, replicated, project);
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(*fields->outputType(), *ROW({"id", "value"}, BIGINT()));
  AssertQueryBuilder(fields).assertResults(makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({10, 10, 20, 20}),
       makeFlatVector<int64_t>({10, 11, 20, 21})}));

  // UnnestNode's form: the one name is the ROW.
  const auto row = rewriteUnnestToParDo(
      "unnest", rows, {"value"}, /*splitRowFields=*/false, replicated, project);
  ASSERT_NE(row, nullptr);
  EXPECT_EQ(
      *row->outputType(),
      *ROW({{"id", BIGINT()}, {"value", rowsType->childAt(0)}}));
}

TEST_F(ParDoTest, rewriteLeavesOtherUnnestsAlone) {
  const auto input = makeLabelInput(10, 3, 1);
  {
    SCOPED_TRACE("with ordinality");
    const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values({input})
            .project({"id", "repeat_label(count, label) AS rows"})
            .unnest({"id"}, {"rows"}, "ordinal")
            .planNode());
    EXPECT_EQ(rewriteUnnestToParDo(unnest), unnest);
  }
  {
    SCOPED_TRACE("function without ParDo");
    const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values({input})
            .project({"id", "array_constructor(count) AS rows"})
            .unnest({"id"}, {"rows"})
            .planNode());
    EXPECT_EQ(rewriteUnnestToParDo(unnest), unnest);
  }
  {
    SCOPED_TRACE("ParDo function cannot emit the ROW as one column");
    const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values({input})
            .project({"id", "range(count) AS rows"})
            .unnest(
                {"id"},
                {"rows"},
                std::vector<std::optional<std::string>>{"row"})
            .planNode());
    EXPECT_EQ(rewriteUnnestToParDo(unnest), unnest);
  }
  {
    SCOPED_TRACE("one column replicated twice");
    const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values({input})
            .project(
                {"id AS a", "id AS b", "repeat_label(count, label) AS rows"})
            .unnest(
                {"a", "b"},
                {"rows"},
                std::vector<std::optional<std::string>>{"row"})
            .planNode());
    EXPECT_EQ(rewriteUnnestToParDo(unnest), unnest);
  }
  {
    SCOPED_TRACE("overload without ParDo");
    const auto intInput = makeRowVector(
        {"id", "count", "label"},
        {makeFlatVector<int64_t>({1}),
         makeFlatVector<int32_t>({2}),
         makeFlatVector<std::string>({"x"})});
    const auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
        PlanBuilder()
            .values({intInput})
            .project({"id", "repeat_label(count, label) AS rows"})
            .unnest(
                {"id"},
                {"rows"},
                std::vector<std::optional<std::string>>{"row"})
            .planNode());
    EXPECT_EQ(rewriteUnnestToParDo(unnest), unnest);
  }
}

// Randomized synthetic parity: ParDo through the rewrite matches
// function + UNNEST across fan-outs, null inputs and output batch sizes.
TEST_F(ParDoTest, randomizedParityWithUnnest) {
  for (const uint32_t seed : {1, 2, 3, 4}) {
    std::vector<RowVectorPtr> input;
    for (auto batch = 0; batch < 3; ++batch) {
      input.push_back(makeLabelInput(100, seed * 10, seed * 10 + batch));
    }
    const auto unnest = unnestPlan(input);
    const auto expected = AssertQueryBuilder(unnest).copyResults(pool());
    const auto rewritten = rewriteUnnestToParDo(unnest);
    for (const auto* batchRows : {"1", "7", "1024"}) {
      SCOPED_TRACE(fmt::format("seed {} batch rows {}", seed, batchRows));
      AssertQueryBuilder(rewritten)
          .config(core::QueryConfig::kMaxOutputBatchRows, batchRows)
          .assertResults(expected);
    }
  }
}

TEST_F(ParDoTest, serde) {
  const auto input = makeLabelInput(5, 2, 1);
  const auto plan = parDoNode(
      {input},
      "repeat_label",
      {std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{2})),
       column(VARCHAR(), "label")},
      labelOutputType());

  const auto copy =
      ISerializable::deserialize<core::PlanNode>(plan->serialize(), pool());
  EXPECT_EQ(copy->toString(true, true), plan->toString(true, true));
  AssertQueryBuilder(copy).assertResults(
      AssertQueryBuilder(plan).copyResults(pool()));
}

TEST_F(ParDoTest, unregisteredFunction) {
  const auto input = makeLabelInput(5, 2, 1);
  const auto plan = parDoNode(
      {input},
      "no_such_function",
      {column(BIGINT(), "count")},
      ROW("x", BIGINT()));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "ParDo function is not registered: no_such_function");
}

} // namespace
} // namespace facebook::velox::exec::test
