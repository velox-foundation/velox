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
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/core/PlanConsistencyChecker.h"
#include "velox/parse/PlanNodeIdGenerator.h"

namespace facebook::velox::core {

namespace {
class PlanConsistencyCheckerTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    idGenerator_.reset();
  }

  std::string nextId() {
    return idGenerator_.next();
  }

  PlanNodeIdGenerator idGenerator_;
};

TypedExprPtr Lit(Variant value) {
  auto type = value.inferType();
  return std::make_shared<ConstantTypedExpr>(std::move(type), std::move(value));
}

FieldAccessTypedExprPtr Col(TypePtr type, std::string name) {
  return std::make_shared<FieldAccessTypedExpr>(
      std::move(type), std::move(name));
}

TEST_F(PlanConsistencyCheckerTest, filter) {
  auto valuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto projectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"a", "b", "c"},
      std::vector<TypedExprPtr>{Lit(true), Lit(1), Lit(0.1)},
      valuesNode);

  auto filterNode =
      std::make_shared<FilterNode>(nextId(), Col(BOOLEAN(), "a"), projectNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(filterNode));

  // Wrong type.
  filterNode =
      std::make_shared<FilterNode>(nextId(), Col(BOOLEAN(), "b"), projectNode);

  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(filterNode),
      "Wrong type of input column: b, BOOLEAN vs. INTEGER");

  // Wrong name.
  filterNode =
      std::make_shared<FilterNode>(nextId(), Col(BOOLEAN(), "x"), projectNode);

  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(filterNode), "Field not found: x");

  // Non-existent column referenced in a lambda expression.
  filterNode = std::make_shared<FilterNode>(
      nextId(),
      std::make_shared<CallTypedExpr>(
          BOOLEAN(),
          "any_match",
          Lit(Variant::array({1, 2, 3})),
          std::make_shared<LambdaTypedExpr>(
              ROW("x", INTEGER()),
              std::make_shared<CallTypedExpr>(
                  BOOLEAN(),
                  "lt",
                  Col(INTEGER(), "x"),
                  Col(INTEGER(), "blah")))),
      projectNode);

  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(filterNode), "Field not found: blah");
}

TEST_F(PlanConsistencyCheckerTest, project) {
  auto valuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  {
    auto projectNode = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"a", "b", "c"},
        std::vector<TypedExprPtr>{Lit(true), Lit(1), Lit(0.1)},
        valuesNode);
    ASSERT_NO_THROW(PlanConsistencyChecker::check(projectNode));
  }

  {
    SCOPED_TRACE("Duplicate aliases are allowed only at the top-level root.");
    auto projectNode = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"a", "a", "c"},
        std::vector<TypedExprPtr>{Lit(true), Lit(1), Lit(0.1)},
        valuesNode);
    ASSERT_NO_THROW(PlanConsistencyChecker::check(projectNode));

    auto outputProject = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"output"},
        std::vector<TypedExprPtr>{Lit(true)},
        projectNode);

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(outputProject),
        "Duplicate output column: a");
  }

  {
    SCOPED_TRACE("Empty aliases are allowed only at the top-level root.");
    auto projectNode = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"", "b", "c"},
        std::vector<TypedExprPtr>{Lit(true), Lit(1), Lit(0.1)},
        valuesNode);
    ASSERT_NO_THROW(PlanConsistencyChecker::check(projectNode));

    auto outputProject = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"output"},
        std::vector<TypedExprPtr>{Lit(true)},
        projectNode);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(outputProject),
        "Output column name cannot be empty");
  }

  // Wrong column name.
  {
    auto projectNode = std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"a", "a", "c"},
        std::vector<TypedExprPtr>{Lit(true), Col(REAL(), "x"), Lit(0.1)},
        valuesNode);

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(projectNode), "Field not found: x");
  }
}

TEST_F(PlanConsistencyCheckerTest, parallelProject) {
  auto valuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});
  auto input = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"identity"},
      std::vector<TypedExprPtr>{Lit(1)},
      valuesNode);
  const auto makeParallelProject = [&](std::vector<std::string> names,
                                       std::vector<std::string> identities) {
    return std::make_shared<ParallelProjectNode>(
        nextId(),
        std::move(names),
        std::vector<std::vector<TypedExprPtr>>{{Lit(true)}, {Lit(1)}},
        std::move(identities),
        input);
  };

  ASSERT_NO_THROW(
      PlanConsistencyChecker::check(makeParallelProject({"a", "b"}, {})));
  ASSERT_NO_THROW(
      PlanConsistencyChecker::check(
          makeParallelProject({"a", "b"}, {"identity"})));
  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(
          makeParallelProject({"identity", "b"}, {"identity"})),
      "Duplicate output column: identity");
  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(makeParallelProject({"", "b"}, {})),
      "Output column name cannot be empty");
  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(makeParallelProject({"a", "a"}, {})),
      "Duplicate output column: a");
}

TEST_F(PlanConsistencyCheckerTest, outputNames) {
  auto input = std::make_shared<ExchangeNode>(
      nextId(), ROW("x", BIGINT()), ShuffleOptions{.serdeKind = "Presto"});
  const auto makeWindow = [&](const std::string& outputName) {
    return std::make_shared<WindowNode>(
        nextId(),
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<SortOrder>{},
        std::vector<std::string>{outputName},
        std::vector<WindowNode::Function>{
            {.functionCall =
                 std::make_shared<CallTypedExpr>(BIGINT(), "row_number"),
             .frame =
                 {WindowNode::WindowType::kRows,
                  WindowNode::BoundType::kUnboundedPreceding,
                  nullptr,
                  WindowNode::BoundType::kCurrentRow,
                  nullptr},
             .ignoreNulls = false}},
        /*inputsSorted=*/false,
        input);
  };
  const auto makeProject = [&](const PlanNodePtr& source) {
    return std::make_shared<ProjectNode>(
        nextId(),
        std::vector<std::string>{"output"},
        std::vector<TypedExprPtr>{Lit(true)},
        source);
  };

  {
    SCOPED_TRACE("Unique output names are valid at the root and in a source.");
    auto window = makeWindow("added");
    ASSERT_NO_THROW(PlanConsistencyChecker::check(window));
    ASSERT_NO_THROW(PlanConsistencyChecker::check(makeProject(window)));
  }

  {
    SCOPED_TRACE(
        "Duplicate output names are rejected at the root and in a source.");
    auto window = makeWindow("x");
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(window), "Duplicate output column: x");
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(makeProject(window)),
        "Duplicate output column: x");
  }

  {
    SCOPED_TRACE(
        "Empty output names are rejected at the root and in a source.");
    auto window = makeWindow("");
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(window),
        "Output column name cannot be empty");
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(makeProject(window)),
        "Output column name cannot be empty");
  }
}

TEST_F(PlanConsistencyCheckerTest, aggregation) {
  auto valuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto projectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"a", "b", "c"},
      std::vector<TypedExprPtr>{Lit(true), Lit(1), Lit(0.1)},
      valuesNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(projectNode));

  {
    auto aggregationNode = std::make_shared<AggregationNode>(
        nextId(),
        AggregationNode::Step::kPartial,
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<std::string>{"sum", "cnt"},
        std::vector<AggregationNode::Aggregate>{
            {
                .call = std::make_shared<CallTypedExpr>(
                    BIGINT(), "sum", Col(INTEGER(), "x")),
                .rawInputTypes = {BIGINT()},
            },
            {
                .call = std::make_shared<CallTypedExpr>(BIGINT(), "count"),
                .rawInputTypes = {},
            },
        },
        /*ignoreNullKeys=*/false,
        /*noGroupsSpanBatches=*/false,
        projectNode);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(aggregationNode), "Field not found: x");
  }

  {
    auto aggregationNode = std::make_shared<AggregationNode>(
        nextId(),
        AggregationNode::Step::kPartial,
        std::vector<FieldAccessTypedExprPtr>{Col(INTEGER(), "y")},
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<std::string>{"sum", "cnt"},
        std::vector<AggregationNode::Aggregate>{
            {
                .call = std::make_shared<CallTypedExpr>(
                    BIGINT(), "sum", Col(INTEGER(), "b")),
                .rawInputTypes = {BIGINT()},
            },
            {
                .call = std::make_shared<CallTypedExpr>(BIGINT(), "count"),
                .rawInputTypes = {},
            },
        },
        /*ignoreNullKeys=*/false,
        /*noGroupsSpanBatches=*/false,
        projectNode);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(aggregationNode), "Field not found: y");
  }

  {
    auto aggregationNode = std::make_shared<AggregationNode>(
        nextId(),
        AggregationNode::Step::kPartial,
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<std::string>{"sum", "cnt"},
        std::vector<AggregationNode::Aggregate>{
            {
                .call = std::make_shared<CallTypedExpr>(
                    BIGINT(), "sum", Col(INTEGER(), "b")),
                .rawInputTypes = {BIGINT()},
                .mask = Col(BOOLEAN(), "z"),
            },
            {
                .call = std::make_shared<CallTypedExpr>(BIGINT(), "count"),
                .rawInputTypes = {},
            },
        },
        /*ignoreNullKeys=*/false,
        /*noGroupsSpanBatches=*/false,
        projectNode);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(aggregationNode), "Field not found: z");
  }

  {
    auto aggregationNode = std::make_shared<AggregationNode>(
        nextId(),
        AggregationNode::Step::kPartial,
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<FieldAccessTypedExprPtr>{},
        std::vector<std::string>{"sum", "sum"},
        std::vector<AggregationNode::Aggregate>{
            {
                .call = std::make_shared<CallTypedExpr>(
                    BIGINT(), "sum", Col(INTEGER(), "b")),
                .rawInputTypes = {BIGINT()},
            },
            {
                .call = std::make_shared<CallTypedExpr>(BIGINT(), "count"),
                .rawInputTypes = {},
            },
        },
        /*ignoreNullKeys=*/false,
        /*noGroupsSpanBatches=*/false,
        projectNode);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(aggregationNode),
        "Duplicate output column: sum");
  }
}

TEST_F(PlanConsistencyCheckerTest, sharedSubexpressionDag) {
  auto valuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto sourceNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"x"},
      std::vector<TypedExprPtr>{Lit(int64_t{1})},
      valuesNode);

  // Each level squares the one below by referencing it twice, so the expression
  // is a DAG whose expansion as a tree has 2^depth nodes. The checker must
  // visit each node once; otherwise validating this is exponential.
  constexpr int kDepth = 40;
  TypedExprPtr expr = Col(BIGINT(), "x");
  for (int i = 0; i < kDepth; ++i) {
    expr = std::make_shared<CallTypedExpr>(
        BIGINT(), std::vector<TypedExprPtr>{expr, expr}, "multiply");
  }

  auto projectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"y"},
      std::vector<TypedExprPtr>{expr},
      sourceNode);

  ASSERT_NO_THROW(PlanConsistencyChecker::check(projectNode));
}

TEST_F(PlanConsistencyCheckerTest, hashJoin) {
  auto leftValuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto leftProjectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"a", "b"},
      std::vector<TypedExprPtr>{Lit(1), Lit(2)},
      leftValuesNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(leftValuesNode));

  auto rightValuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto rightProjectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"c", "d"},
      std::vector<TypedExprPtr>{Lit(1), Lit(2)},
      leftValuesNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(rightProjectNode));

  // Invalid reference in the filter.
  {
    auto joinNode = std::make_shared<HashJoinNode>(
        nextId(),
        JoinType::kLeft,
        /*nullAware=*/false,
        std::vector<FieldAccessTypedExprPtr>{Col(INTEGER(), "a")},
        std::vector<FieldAccessTypedExprPtr>{Col(INTEGER(), "c")},
        std::make_shared<CallTypedExpr>(
            BOOLEAN(), "lt", Col(INTEGER(), "b"), Col(INTEGER(), "blah")),
        leftProjectNode,
        rightProjectNode,
        ROW({}));
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(joinNode),
        "Field not found: blah. Available fields are: a, b, c, d.");
  }

  // Duplicate join condition.
  {
    auto joinNode = std::make_shared<HashJoinNode>(
        nextId(),
        JoinType::kLeft,
        /*nullAware=*/false,
        std::vector<FieldAccessTypedExprPtr>{
            Col(INTEGER(), "a"), Col(INTEGER(), "a")},
        std::vector<FieldAccessTypedExprPtr>{
            Col(INTEGER(), "c"), Col(INTEGER(), "c")},
        /*filter=*/nullptr,
        leftProjectNode,
        rightProjectNode,
        ROW({}));
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(joinNode),
        "Duplicate join condition: \"a\" = \"c\"");
  }
}

// The checker checks the plans a fixed point runs.
TEST_F(PlanConsistencyCheckerTest, fixedPoint) {
  {
    const auto schema = ROW("x", BIGINT());
    auto body = std::make_shared<FilterNode>(
        nextId(),
        Col(BOOLEAN(), "missing"),
        std::make_shared<StateSourceNode>(
            nextId(), "n", schema->names(), /*delta=*/false, schema));
    auto fixedPoint = std::make_shared<FixedPointNode>(
        nextId(),
        std::vector<StateDeclarationPtr>{
            std::make_shared<VectorStateDeclaration>(
                "n", schema, /*initialPlan=*/nullptr, /*append=*/false)},
        std::vector<PlanNodePtr>{body},
        ConvergenceConfig{
            .maxIterations = 1, .errorWhenMaxIterationReached = false},
        "n");

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(fixedPoint), "Field not found: missing");
  }

  const auto schema = ROW({"x", "y"}, BIGINT());
  const auto makeStateSource = [&]() {
    return std::make_shared<StateSourceNode>(
        nextId(), "n", schema->names(), /*delta=*/false, schema);
  };
  const auto makeProject = [&](std::vector<std::string> names,
                               const PlanNodePtr& source) {
    return std::make_shared<ProjectNode>(
        nextId(),
        std::move(names),
        std::vector<TypedExprPtr>{Lit(int64_t{1}), Lit(int64_t{2})},
        source);
  };
  const auto makeFixedPoint = [&](const PlanNodePtr& initialPlan,
                                  const PlanNodePtr& body) {
    return std::make_shared<FixedPointNode>(
        nextId(),
        std::vector<StateDeclarationPtr>{
            std::make_shared<VectorStateDeclaration>(
                "n", schema, initialPlan, /*append=*/false)},
        std::vector<PlanNodePtr>{body},
        ConvergenceConfig{
            .maxIterations = 1, .errorWhenMaxIterationReached = false},
        "n");
  };
  auto values =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  {
    SCOPED_TRACE(
        "Nested roots may use unique names different from the state schema.");
    auto initialPlan = makeProject({"initial_x", "initial_y"}, values);
    auto body = makeProject({"body_x", "body_y"}, makeStateSource());
    ASSERT_NO_THROW(
        PlanConsistencyChecker::check(makeFixedPoint(initialPlan, body)));
  }

  {
    SCOPED_TRACE("An initial Exchange root cannot have duplicate names.");
    auto initialPlan = std::make_shared<ExchangeNode>(
        nextId(),
        ROW({"x", "x"}, BIGINT()),
        ShuffleOptions{.serdeKind = "Presto"});
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(
            makeFixedPoint(initialPlan, makeStateSource())),
        "Duplicate output column: x");
  }

  {
    SCOPED_TRACE("An initial Exchange root cannot have empty names.");
    auto initialPlan = std::make_shared<ExchangeNode>(
        nextId(),
        ROW({"", "y"}, BIGINT()),
        ShuffleOptions{.serdeKind = "Presto"});
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(
            makeFixedPoint(initialPlan, makeStateSource())),
        "Output column name cannot be empty");
  }

  {
    SCOPED_TRACE("An initial Project root cannot have duplicate names.");
    auto initialPlan = makeProject({"x", "x"}, values);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(
            makeFixedPoint(initialPlan, makeStateSource())),
        "Duplicate output column: x");
  }

  {
    SCOPED_TRACE("An initial Project root cannot have empty names.");
    auto initialPlan = makeProject({"", "y"}, values);
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(
            makeFixedPoint(initialPlan, makeStateSource())),
        "Output column name cannot be empty");
  }

  {
    SCOPED_TRACE("A body Project root cannot have duplicate names.");
    auto body = makeProject({"x", "x"}, makeStateSource());
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(makeFixedPoint(nullptr, body)),
        "Duplicate output column: x");
  }

  {
    SCOPED_TRACE("A body Project root cannot have empty names.");
    auto body = makeProject({"", "y"}, makeStateSource());
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(makeFixedPoint(nullptr, body)),
        "Output column name cannot be empty");
  }
}

// Plan node ids are unique across the whole plan, the plans a fixed point runs
// included.
TEST_F(PlanConsistencyCheckerTest, planNodeIds) {
  auto values = std::make_shared<ValuesNode>("0", std::vector<RowVectorPtr>{});
  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(
          std::make_shared<LimitNode>("0", 0, 1, /*isPartial=*/false, values)),
      "Duplicate plan node id: 0");

  const auto schema = ROW("x", BIGINT());
  auto makeFixedPoint = [&](const PlanNodeId& bodyId) {
    return std::make_shared<FixedPointNode>(
        "1",
        std::vector<StateDeclarationPtr>{
            std::make_shared<VectorStateDeclaration>(
                "n", schema, /*initialPlan=*/nullptr, /*append=*/false)},
        std::vector<PlanNodePtr>{std::make_shared<StateSourceNode>(
            bodyId, "n", schema->names(), /*delta=*/false, schema)},
        ConvergenceConfig{
            .maxIterations = 1, .errorWhenMaxIterationReached = false},
        "n");
  };
  ASSERT_NO_THROW(PlanConsistencyChecker::check(makeFixedPoint("2")));
  VELOX_ASSERT_THROW(
      PlanConsistencyChecker::check(makeFixedPoint("1")),
      "Duplicate plan node id: 1");
}

TEST_F(PlanConsistencyCheckerTest, nestedLoopJoin) {
  auto leftValuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto leftProjectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"a", "b"},
      std::vector<TypedExprPtr>{Lit(1), Lit(2)},
      leftValuesNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(leftValuesNode));

  auto rightValuesNode =
      std::make_shared<ValuesNode>(nextId(), std::vector<RowVectorPtr>{});

  auto rightProjectNode = std::make_shared<ProjectNode>(
      nextId(),
      std::vector<std::string>{"c", "d"},
      std::vector<TypedExprPtr>{Lit(1), Lit(2)},
      leftValuesNode);
  ASSERT_NO_THROW(PlanConsistencyChecker::check(rightProjectNode));

  // Invalid reference in the filter.
  {
    auto joinNode = std::make_shared<NestedLoopJoinNode>(
        nextId(),
        JoinType::kLeft,
        std::make_shared<CallTypedExpr>(
            BOOLEAN(), "lt", Col(INTEGER(), "b"), Col(INTEGER(), "blah")),
        leftProjectNode,
        rightProjectNode,
        ROW({}));
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(joinNode),
        "Field not found: blah. Available fields are: a, b, c, d.");
  }

  // Duplicate output name.
  {
    auto joinNode = std::make_shared<NestedLoopJoinNode>(
        nextId(),
        leftProjectNode,
        rightProjectNode,
        ROW({"a", "c", "a"}, INTEGER()));
    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(joinNode), "Duplicate output column: a");
  }
}

namespace {
class TestTableHandle : public connector::ConnectorTableHandle {
 public:
  explicit TestTableHandle(std::string connectorId, std::string name)
      : connector::ConnectorTableHandle(std::move(connectorId)),
        name_{std::move(name)} {}

  const std::string& name() const override {
    return name_;
  }

 private:
  const std::string name_;
};

class TestColumnHandle : public connector::ColumnHandle {
 public:
  explicit TestColumnHandle(std::string name) : name_{std::move(name)} {}

  const std::string& name() const override {
    return name_;
  }

 private:
  const std::string name_;
};
} // namespace

TEST_F(PlanConsistencyCheckerTest, tableScan) {
  // Empty output column name.
  {
    auto scanNode = std::make_shared<TableScanNode>(
        nextId(),
        ROW({"", "b"}, INTEGER()),
        std::make_shared<TestTableHandle>("test", "t"),
        connector::ColumnHandleMap{});

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(scanNode),
        "Output column name cannot be empty");
  }

  // Duplicate output column name.
  {
    auto scanNode = std::make_shared<TableScanNode>(
        nextId(),
        ROW({"a", "b", "a"}, INTEGER()),
        std::make_shared<TestTableHandle>("test", "t"),
        connector::ColumnHandleMap{});

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(scanNode), "Duplicate output column: a");
  }

  // Missing assignments.
  {
    auto scanNode = std::make_shared<TableScanNode>(
        nextId(),
        ROW({"a", "b", "c"}, INTEGER()),
        std::make_shared<TestTableHandle>("test", "t"),
        connector::ColumnHandleMap{});

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(scanNode),
        "Column assignments must match output type");
  }

  {
    connector::ColumnHandleMap assignments{
        {"a", std::make_shared<TestColumnHandle>("x")},
        {"b", std::make_shared<TestColumnHandle>("y")},
        {"blah", std::make_shared<TestColumnHandle>("z")},
    };

    auto scanNode = std::make_shared<TableScanNode>(
        nextId(),
        ROW({"a", "b", "c"}, INTEGER()),
        std::make_shared<TestTableHandle>("test", "t"),
        assignments);

    VELOX_ASSERT_THROW(
        PlanConsistencyChecker::check(scanNode),
        "Column assignment is missing for c");
  }

  // No issues.
  {
    connector::ColumnHandleMap assignments{
        {"a", std::make_shared<TestColumnHandle>("x")},
        {"b", std::make_shared<TestColumnHandle>("y")},
        {"c", std::make_shared<TestColumnHandle>("z")},
    };

    auto scanNode = std::make_shared<TableScanNode>(
        nextId(),
        ROW({"a", "b", "c"}, INTEGER()),
        std::make_shared<TestTableHandle>("test", "t"),
        assignments);

    ASSERT_NO_THROW(PlanConsistencyChecker::check(scanNode));
  }
}

} // namespace
} // namespace facebook::velox::core
