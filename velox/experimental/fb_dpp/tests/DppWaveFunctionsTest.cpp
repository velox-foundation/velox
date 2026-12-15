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

#include <cuda_runtime.h> // @manual
#include <folly/ScopeGuard.h>

#include "koski/cpp_dataframe/CoreDataframe.h"
#include "koski/functions_contrib/df4ai/ArrayBinaryOp.h"
#include "koski/functions_contrib/df4ai/ArrayOperation.h"
#include "koski/functions_contrib/df4ai/ArrayScalarCast.h"
#include "koski/functions_contrib/df4ai/ConcatArray.h"
#include "koski/functions_contrib/df4ai/velox_udf_impl/ArrayRepeat.h"
#include "pytorch/torcharrow/torcharrow/fb/koski_binding/functions.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/fb_dpp/DppPlan.h"
#include "velox/experimental/fb_dpp/DppWaveFunctions.h"
#include "velox/experimental/wave/exec/ToWave.h"

namespace facebook::velox::fb_dpp {
namespace {

using exec::test::AssertQueryBuilder;
using exec::test::PlanBuilder;

// The DPP functions on Wave give the results of their host implementations
// from koski and torcharrow.
class DppWaveFunctionsTest : public exec::test::OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    koski::core::initKoskiCore();
    // Register only the CPU references under test so setup needs no DPP flags.
    koski::df4ai::registerArrayLength();
    koski::df4ai::registerArrayRepeat();
    koski::df4ai::registerConcatArray();
    koski::df4ai::registerArrayScalarCast();
    koski::df4ai::registerArrayMultiply();
    torcharrow::koski::registerTorchArrowFunctions();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
    registerDppWaveFunctions();
  }

  RowVectorPtr runOnCpu(const core::PlanNodePtr& plan) {
    auto saved = std::move(exec::DriverFactory::adapters);
    exec::DriverFactory::adapters.clear();
    SCOPE_EXIT {
      exec::DriverFactory::adapters = std::move(saved);
    };
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  // Projects 'projections' of 'data' with Wave and on the host and checks
  // that the results match and that the projections ran on Wave.
  void assertSameAsCpu(
      const RowVectorPtr& data,
      const std::vector<std::string>& projections) {
    auto plan = PlanBuilder().values({data}).project(projections).planNode();
    auto expected = runOnCpu(plan);
    std::shared_ptr<exec::Task> task;
    auto actual = AssertQueryBuilder(plan).copyResults(pool(), task);
    exec::test::assertEqualResults({expected}, {actual});
    bool ranOnWave = false;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        ranOnWave |= op.operatorType == "Wave";
      }
    }
    EXPECT_TRUE(ranOnWave) << "Not on Wave: " << folly::join(", ", projections);
  }

  // Arrays of 0 to 9 floats, every 13th row null.
  VectorPtr makeFloatArrays(int32_t size) {
    return makeArrayVector<float>(
        size,
        [](auto row) { return row % 10; },
        [](auto index) { return index * 0.37f - 5; },
        nullEvery(13));
  }

  VectorPtr makeBigintArrays(int32_t size) {
    return makeArrayVector<int64_t>(
        size,
        [](auto row) { return row % 7; },
        [](auto index) { return index * 1'000'003 - 40'000; },
        nullEvery(11));
  }

  static constexpr int32_t kSize = 1'000;
};

TEST_F(DppWaveFunctionsTest, arrayMultiply) {
  auto data = makeRowVector(
      {makeFloatArrays(kSize),
       makeBigintArrays(kSize),
       makeArrayVector<double>(
           kSize,
           [](auto row) { return row % 5; },
           [](auto index) { return index * 1.5; })});
  assertSameAsCpu(
      data,
      {"array_multiply(c0, 2.5714285373687744::REAL)",
       "array_multiply(c1, 3::BIGINT)",
       "array_multiply(c1, -2::INTEGER)",
       "array_multiply(c2, 0.5::DOUBLE)",
       "array_multiply(c2, 7::BIGINT)"});
}

TEST_F(DppWaveFunctionsTest, arrayShapes) {
  auto data = makeRowVector(
      {makeFloatArrays(kSize),
       makeBigintArrays(kSize),
       makeFlatVector<int32_t>(kSize, [](auto row) { return row % 6; })});
  assertSameAsCpu(
      data,
      {"array_cast_to_float(c1)",
       "array_length(c0)",
       "cardinality_int(c1)",
       "concat_array(c1, c1)",
       "array_repeat(true, cardinality_int(c1))",
       "array_repeat(c2, c2)",
       "array_cast_to_float(array_repeat(true, c2))"});
}

TEST_F(DppWaveFunctionsTest, arithmetic) {
  // Epoch seconds as in the hour of day features, and negative values for the
  // floor rounding.
  auto data = makeRowVector(
      {makeFlatVector<int64_t>(
           kSize,
           [](auto row) {
             return 1'763'800'000 + row * 4'099 - (row % 3) * 2e9;
           },
           nullEvery(17)),
       makeFlatVector<float>(
           kSize, [](auto row) { return row * 1'777.25f - 3e5; }),
       makeFlatVector<bool>(kSize, [](auto row) { return row % 3 == 0; })});
  assertSameAsCpu(
      data,
      {"torcharrow_floordiv(c0, 3600::BIGINT)",
       "torcharrow_floormod(torcharrow_floordiv(c0, 3600::BIGINT), 24::BIGINT)",
       "torcharrow_floordiv(c1, 7.5::REAL)",
       "torcharrow_floormod(c1, 7.5::REAL)",
       "torcharrow_not(c2)",
       "torcharrow_not(c0)",
       "cast_to_bigint(c1)",
       "cast_to_double(c1)",
       "cast_to_double(c0)",
       "make_array(c0 * 60)"});
}

core::TypedExprPtr field(const TypePtr& type, const std::string& name) {
  return std::make_shared<core::FieldAccessTypedExpr>(type, name);
}

core::TypedExprPtr field(
    const core::TypedExprPtr& input,
    const std::string& name) {
  const auto& rowType = asRowType(input->type());
  return std::make_shared<core::FieldAccessTypedExpr>(
      rowType->findChild(name), input, name);
}

core::TypedExprPtr names(const std::vector<std::string>& values) {
  std::vector<Variant> elements;
  for (const auto& value : values) {
    elements.emplace_back(value);
  }
  return std::make_shared<core::ConstantTypedExpr>(
      ARRAY(VARCHAR()), Variant::array(elements));
}

core::TypedExprPtr call(
    const TypePtr& type,
    const std::string& name,
    std::vector<core::TypedExprPtr> inputs) {
  return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
}

// The plan with the ROW values taken apart gives the same results on the
// host, and the values of ROW type remain only in its last node.
TEST_F(DppWaveFunctionsTest, flattenRows) {
  // Features as structs of one type, as from flat maps.
  const auto floatsType =
      ROW({"_pf1", "_pf2", "_pf3"}, {REAL(), REAL(), REAL()});
  const auto listsType = ROW({"_pf7", "_pf8"}, {ARRAY(REAL()), ARRAY(REAL())});
  auto data = makeRowVector(
      {makeRowVector(
           {"_pf1", "_pf2", "_pf3"},
           {makeFlatVector<float>(kSize, [](auto row) { return row; }),
            makeFlatVector<float>(kSize, [](auto row) { return row * 2; }),
            makeFlatVector<float>(
                kSize, [](auto row) { return row * 0.5f; }, nullEvery(7))}),
       makeFlatVector<int64_t>(kSize, [](auto row) { return row * 3; }),
       makeRowVector(
           {"_pf7", "_pf8"},
           {makeFloatArrays(kSize), makeFloatArrays(kSize)})});
  const auto c0 = field(floatsType, "c0");
  const auto c1 = field(BIGINT(), "c1");
  const auto c2 = field(listsType, "c2");
  const auto renamedType = ROW({"x", "y"}, {REAL(), REAL()});
  const auto renamed = call(
      renamedType,
      "make_row_from_struct",
      {c0, names({"_pf3", "_pf1"}), names({"x", "y"})});
  const auto r = field(renamedType, "r");
  const auto pairType = ROW({"a", "b"}, {REAL(), BIGINT()});
  auto plan = PlanBuilder()
                  .values({data})
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"r", "c1", "c2"},
                        std::vector<core::TypedExprPtr>{renamed, c1, c2},
                        source);
                  })
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::FilterNode>(
                        id,
                        call(
                            BOOLEAN(),
                            "gt",
                            {field(r, "y"),
                             std::make_shared<core::ConstantTypedExpr>(
                                 REAL(), Variant(100.0f))}),
                        source);
                  })
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"s", "m", "c2"},
                        std::vector<core::TypedExprPtr>{
                            std::make_shared<core::CastTypedExpr>(
                                pairType,
                                call(
                                    ROW({"c1", "c2"}, {REAL(), BIGINT()}),
                                    "row_constructor",
                                    {field(r, "x"), c1}),
                                false),
                            call(
                                ARRAY(REAL()),
                                "array_multiply",
                                {field(c2, "_pf7"),
                                 std::make_shared<core::ConstantTypedExpr>(
                                     REAL(), Variant(2.0f))}),
                            field(listsType, "c2")},
                        source);
                  })
                  .planNode();
  auto flat = flattenRows(plan);
  ASSERT_EQ(flat->outputType()->toString(), plan->outputType()->toString());
  exec::test::assertEqualResults({runOnCpu(plan)}, {runOnCpu(flat)});

  auto chain = planChain(flat);
  for (auto i = 1; i + 1 < chain.size(); ++i) {
    std::function<void(const core::TypedExprPtr&)> checkNoRows =
        [&](const core::TypedExprPtr& expr) {
          auto* access =
              dynamic_cast<const core::FieldAccessTypedExpr*>(expr.get());
          const bool scanColumn = access && access->isInputColumn();
          EXPECT_TRUE(scanColumn || !expr->type()->isRow())
              << chain[i]->id() << ": " << expr->toString();
          for (const auto& input : expr->inputs()) {
            checkNoRows(input);
          }
        };
    if (auto* project =
            dynamic_cast<const core::ProjectNode*>(chain[i].get())) {
      for (const auto& projection : project->projections()) {
        checkNoRows(projection);
      }
    }
  }
}

} // namespace
} // namespace facebook::velox::fb_dpp
