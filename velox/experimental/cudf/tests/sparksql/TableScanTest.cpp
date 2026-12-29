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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/SparkFunctions.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/sparksql/registration/Register.h"

namespace facebook::velox::cudf_velox {
namespace {

using exec::test::CudfHiveConnectorTestBase;
using exec::test::TempFilePath;
using facebook::velox::exec::PlanNodeStats;
using facebook::velox::exec::test::AssertQueryBuilder;
using facebook::velox::exec::test::PlanBuilder;

class SparkTableScanTest : public CudfHiveConnectorTestBase {
 protected:
  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    functions::sparksql::registerFunctions();
    parquet::registerParquetReaderFactory();
  }

  static void TearDownTestCase() {
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    registerSparkFunctions("");
  }

  void TearDown() override {
    CudfHiveConnectorTestBase::TearDown();
    unregisterFunctions();
  }
};

TEST_F(SparkTableScanTest, remainingFilterConstantFloatingCastEligibility) {
  // Match the precision cuDF writes for DECIMAL64 so the CPU reader can
  // read the same Parquet file without narrowing the column.
  const auto decimalType = DECIMAL(18, 4);
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({10'000, 12'344, 12'345, 20'000}, decimalType),
       makeFlatVector<bool>({false, false, false, true})});
  const auto rowType = data->rowType();

  const auto testFilter = [&](const core::TypedExprPtr& input,
                              int64_t expectedDecimal,
                              bool expectCudfScan) {
    const auto cast = std::make_shared<core::CallTypedExpr>(
        decimalType,
        std::vector<core::TypedExprPtr>{input},
        "spark_legacy_cast");
    const auto comparison = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(decimalType, "c0"),
            cast},
        "equalto");
    // The OR across columns keeps the cast in the remaining filter, where
    // scan optimization would otherwise fold it before GPU eligibility.
    const auto filter = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            comparison,
            std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "c1")},
        "or");
    SCOPED_TRACE(filter->toString());
    const auto plan =
        PlanBuilder(pool())
            .startTableScan()
            .outputType(rowType)
            .tableHandle(makeTableHandle("parquet_table", rowType, {}, filter))
            .endTableScan()
            .planNode();
    // Only the cuDF data source reports storage reads. Use a fresh file so
    // a cache hit cannot hide the read.
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);
    const auto expected = makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>({expectedDecimal, 20'000}, decimalType),
         makeFlatVector<bool>({false, true})});
    const auto task = AssertQueryBuilder(plan)
                          .config(CudfConfig::kCudfEnabled, true)
                          .splits(makeCudfHiveConnectorSplits({filePath}))
                          .assertResults(expected);
    const auto stats = PlanNodeStats::extract(task->taskStats(), plan->id());
    EXPECT_EQ(stats.operatorStats.contains("CudfToVelox"), expectCudfScan);
    EXPECT_EQ(
        stats.hasCustomStat(
            connector::hive::CudfHiveDataSource::kDwioStorageReadBytes),
        expectCudfScan);
  };

  // CPU folding rounds this to 1.2345; Spark rounds it to 1.2344. Keep the
  // scan on CPU until the floating cast can be folded with Spark semantics.
  const auto literal = std::make_shared<core::ConstantTypedExpr>(
      DOUBLE(), variant(1.2344499999999998));
  testFilter(literal, 12'345, false);
  testFilter(
      std::make_shared<core::CallTypedExpr>(
          DOUBLE(),
          std::vector<core::TypedExprPtr>{
              literal,
              std::make_shared<core::ConstantTypedExpr>(
                  DOUBLE(), variant(0.0))},
          "add"),
      12'345,
      false);

  // A safe integral literal cast still folds away and keeps the scan on GPU.
  testFilter(
      std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{1})),
      10'000,
      true);
  // A floating-point literal cast to BIGINT folds to the same value on CPU
  // and GPU. The enclosing integral-to-decimal cast is safe as well.
  testFilter(
      std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          std::vector<core::TypedExprPtr>{literal},
          "spark_legacy_cast"),
      10'000,
      true);
}

} // namespace
} // namespace facebook::velox::cudf_velox
