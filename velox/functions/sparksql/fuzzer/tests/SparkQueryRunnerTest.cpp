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

#include <cstdlib>
#include <limits>

#include <folly/ScopeGuard.h>
#include <folly/init/Init.h>
#include <folly/json.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/exec/fuzzer/AggregationFuzzer.h"
#include "velox/exec/fuzzer/ReferenceQueryRunner.h"
#include "velox/exec/fuzzer/TransformResultVerifier.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/aggregates/Register.h"
#include "velox/functions/sparksql/fuzzer/SparkQueryRunner.h"
#include "velox/functions/sparksql/registration/Register.h"
#include "velox/parse/TypeResolver.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/type/Timestamp.h"
#include "velox/vector/VectorSaver.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

using namespace facebook;
using namespace facebook::velox;
using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

// Supplies a Spark-style vector result without a Spark server.
class ReplayReferenceQueryRunner final
    : public exec::test::ReferenceQueryRunner {
 public:
  ReplayReferenceQueryRunner(memory::MemoryPool* pool, RowVectorPtr result)
      : ReferenceQueryRunner(pool), result_{std::move(result)} {}

  RunnerType runnerType() const override {
    return RunnerType::kSparkQueryRunner;
  }

  const std::unordered_map<std::string, exec::test::DataSpec>&
  aggregationFunctionDataSpecs() const override {
    static const std::unordered_map<std::string, exec::test::DataSpec> kSpecs;
    return kSpecs;
  }

  std::optional<std::string> toSql(const core::PlanNodePtr&) override {
    VELOX_UNSUPPORTED();
  }

  bool supportsVeloxVectorResults() const override {
    return true;
  }

  std::pair<
      std::optional<std::vector<RowVectorPtr>>,
      exec::test::ReferenceQueryErrorCode>
  executeAndReturnVector(const core::PlanNodePtr&) override {
    return {std::vector<RowVectorPtr>{result_}, exec::test::kSuccess};
  }

 private:
  const RowVectorPtr result_;
};

class SparkQueryRunnerTest : public ::testing::Test,
                             public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    parquet::registerParquetWriterFactory();
    // Saved-plan replay can spill using the named Presto serde.
    serializer::presto::PrestoVectorSerde::tryRegisterNamedVectorSerde();
  }

  void SetUp() override {
    velox::functions::sparksql::registerFunctions("");
    velox::aggregate::prestosql::registerAllAggregateFunctions();
    velox::functions::aggregate::sparksql::registerAggregateFunctions("");
    velox::parse::registerTypeResolver();
  }

  // Verifies 'queryRunner' runs queries with the Spark session config 'key'
  // set to 'value'.
  void assertSessionConfig(
      fuzzer::SparkQueryRunner& queryRunner,
      const std::string& key,
      const std::string& value) {
    // 'SET <key>' returns the key and its value.
    exec::test::assertEqualResults(
        {makeRowVector({
            makeFlatVector<std::string>({key}),
            makeFlatVector<std::string>({value}),
        })},
        queryRunner.execute(fmt::format("SET {}", key)));
  }
};

TEST_F(SparkQueryRunnerTest, replayCollectList) {
  velox::functions::prestosql::registerInternalFunctions();
  auto input = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto buildPlan = [&](const std::string& order) {
    return exec::test::PlanBuilder(pool())
        .values({input})
        .project({"add(c0, 1) as v"})
        .orderBy({order}, false)
        .singleAggregation({}, {"collect_list(v) AS items"})
        .planNode();
  };
  const auto path = common::testutil::TempFilePath::create();
  auto plans = folly::dynamic::array(
      folly::dynamic::object("plan", buildPlan("v ASC")->serialize()),
      folly::dynamic::object("plan", buildPlan("v DESC")->serialize()));
  saveStringToFile(folly::toJson(plans), path->getPath().c_str());

  auto aggregatePool = rootPool_->addAggregateChild("replay");
  exec::test::AggregationFuzzerOptions options;
  options.customVerificationFunctions.emplace(
      "collect_list",
      exec::test::TransformResultVerifier::create(
          "\"$internal$canonicalize\"({})"));
  auto replay = [&](const std::vector<int64_t>& referenceItems) {
    SCOPE_EXIT {
      connector::ConnectorRegistry::global().erase(
          exec::test::kHiveConnectorId);
    };
    exec::test::aggregateFuzzer(
        {{"collect_list",
          exec::getAggregateFunctionSignatures().at("collect_list")}},
        0,
        options,
        {},
        path->getPath(),
        std::make_unique<ReplayReferenceQueryRunner>(
            aggregatePool.get(),
            makeRowVector(
                {"items"}, {makeArrayVector<int64_t>({referenceItems})})));
  };
  replay({4, 2, 3});
  EXPECT_NONFATAL_FAILURE(
      VELOX_ASSERT_THROW(
          replay({4, 2, 5}),
          "Logically equivalent plans produced different results"),
      "1 extra rows, 1 missing rows");
}

TEST_F(SparkQueryRunnerTest, replayDistinctAggregation) {
  auto input = makeRowVector(
      {"g", "v"},
      {
          makeFlatVector<int64_t>({1, 1}),
          makeFlatVector<int64_t>({1, 2}),
      });
  auto plan = exec::test::PlanBuilder(pool())
                  .values({input}, true)
                  .singleAggregation({"g"}, {"count(distinct v) as c"})
                  .planNode();
  const auto path = common::testutil::TempFilePath::create();
  saveStringToFile(
      folly::toJson(
          folly::dynamic::array(
              folly::dynamic::object("plan", plan->serialize()))),
      path->getPath().c_str());

  auto aggregatePool = rootPool_->addAggregateChild("replayDistinct");
  exec::test::AggregationFuzzerOptions options;
  options.customVerificationFunctions.emplace(
      "count", exec::test::TransformResultVerifier::create("{}"));
  SCOPE_EXIT {
    connector::ConnectorRegistry::global().erase(exec::test::kHiveConnectorId);
  };
  exec::test::aggregateFuzzer(
      {{"count", exec::getAggregateFunctionSignatures().at("count")}},
      0,
      options,
      {},
      path->getPath(),
      std::make_unique<ReplayReferenceQueryRunner>(
          aggregatePool.get(),
          makeRowVector(
              {"g", "c"},
              {
                  makeFlatVector<int64_t>({1}),
                  makeFlatVector<int64_t>({2}),
              })));
}

// This test requires a Spark coordinator running at localhost, so disable it
// by default.
TEST_F(SparkQueryRunnerTest, DISABLED_basic) {
  auto aggregatePool = rootPool_->addAggregateChild("basic");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "localhost:15002",
      "test",
      "basic",
      std::unordered_map<std::string, std::string>{});

  auto input = makeRowVector({
      makeConstant<int64_t>(1, 25),
  });
  auto plan = exec::test::PlanBuilder()
                  .values({input})
                  .singleAggregation({}, {"count(c0)"})
                  .planNode();
  auto sparkResults = queryRunner->executeAndReturnVector(plan);
  auto expected = makeRowVector({
      makeConstant<int64_t>(25, 1),
  });
  ASSERT_EQ(sparkResults.second, exec::test::ReferenceQueryErrorCode::kSuccess);
  exec::test::assertEqualResults(sparkResults.first.value(), {expected});

  input = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2,
                               3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4}),
      makeFlatVector<int64_t>({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}),
  });
  plan = exec::test::PlanBuilder()
             .values({input})
             .singleAggregation({"c0"}, {"count(c1)"})
             .planNode();
  sparkResults = queryRunner->executeAndReturnVector(plan);
  expected = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2, 3, 4}),
      makeFlatVector<int64_t>({5, 5, 5, 5, 5}),
  });
  ASSERT_EQ(sparkResults.second, exec::test::ReferenceQueryErrorCode::kSuccess);
  exec::test::assertEqualResults(sparkResults.first.value(), {expected});
}

// This test requires a Spark coordinator running at localhost, so disable it
// by default.
TEST_F(SparkQueryRunnerTest, DISABLED_decimal) {
  auto aggregatePool = rootPool_->addAggregateChild("decimal");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "localhost:15002",
      "test",
      "decimal",
      std::unordered_map<std::string, std::string>{});
  auto input = makeRowVector({
      makeConstant<int128_t>(123456789, 25, DECIMAL(34, 2)),
  });
  auto plan =
      exec::test::PlanBuilder().values({input}).project({"abs(c0)"}).planNode();
  auto sparkResults = queryRunner->executeAndReturnVector(plan);
  ASSERT_EQ(sparkResults.second, exec::test::ReferenceQueryErrorCode::kSuccess);
  exec::test::assertEqualResults(sparkResults.first.value(), {input});
}

// This test requires a Spark coordinator running at localhost, so disable it
// by default.
TEST_F(SparkQueryRunnerTest, DISABLED_fuzzer) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
      makeNullableFlatVector<int64_t>({std::nullopt, 1, 2, std::nullopt, 4, 5}),
  });

  auto plan = exec::test::PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"sum(c0)", "collect_list(c1)"})
                  .project({"a0", "array_sort(a1)"})
                  .planNode();

  auto aggregatePool = rootPool_->addAggregateChild("fuzzer");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "localhost:15002",
      "test",
      "fuzzer",
      std::unordered_map<std::string, std::string>{});
  auto sql = queryRunner->toSql(plan);
  ASSERT_TRUE(sql.has_value());

  auto sparkResults = queryRunner->executeAndReturnVector(plan);
  auto veloxResults = exec::test::AssertQueryBuilder(plan).copyResults(pool());
  exec::test::assertEqualResults(sparkResults.first.value(), {veloxResults});
}

// This test requires a Spark coordinator running at localhost, so disable it
// by default.
TEST_F(SparkQueryRunnerTest, DISABLED_sessionConfigs) {
  // Velox defaults: ANSI mode disabled and UTC session timezone.
  auto aggregatePool = rootPool_->addAggregateChild("sessionConfigs");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "localhost:15002",
      "test",
      "sessionConfigs",
      std::unordered_map<std::string, std::string>{});
  assertSessionConfig(*queryRunner, "spark.sql.ansi.enabled", "false");
  assertSessionConfig(*queryRunner, "spark.sql.session.timeZone", "UTC");

  // Runners with different configs share one Spark server.
  auto ansiPool = rootPool_->addAggregateChild("sessionConfigsAnsi");
  auto ansiQueryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      ansiPool.get(),
      "localhost:15002",
      "test",
      "sessionConfigsAnsi",
      std::unordered_map<std::string, std::string>{
          {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"},
          {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
      });
  assertSessionConfig(*ansiQueryRunner, "spark.sql.ansi.enabled", "true");
  assertSessionConfig(
      *ansiQueryRunner, "spark.sql.session.timeZone", "America/Los_Angeles");

  // The configs are set before each query, so a config changed by one query
  // does not affect the next one.
  queryRunner->execute("SET spark.sql.ansi.enabled=true");
  assertSessionConfig(*queryRunner, "spark.sql.ansi.enabled", "false");
}

TEST_F(SparkQueryRunnerTest, toSql) {
  auto aggregatePool = rootPool_->addAggregateChild("toSql");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "unused",
      "unused",
      "unused",
      std::unordered_map<std::string, std::string>{});

  auto dataType = ROW({"c0", "c1", "c2"}, {DOUBLE(), DOUBLE(), BOOLEAN()});
  auto plan = exec::test::PlanBuilder()
                  .tableScan("tmp", dataType)
                  .singleAggregation({"c1"}, {"avg(c0)"})
                  .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT c1, avg(c0) as a0 FROM (tmp) GROUP BY c1");

  plan = exec::test::PlanBuilder()
             .tableScan("tmp", dataType)
             .singleAggregation({"c1"}, {"sum(c0)"})
             .project({"a0 / c1"})
             .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT (a0 / c1) as p0 FROM (SELECT c1, sum(c0) as a0 FROM (tmp) GROUP BY c1)");

  plan = exec::test::PlanBuilder()
             .tableScan("tmp", dataType)
             .singleAggregation({}, {"avg(c0)", "avg(c1)"}, {"c2"})
             .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT avg(c0) filter (where c2) as a0, avg(c1) as a1 FROM (tmp)");

  auto data =
      makeRowVector({makeFlatVector<int64_t>({}), makeFlatVector<int64_t>({})});
  plan = exec::test::PlanBuilder()
             .values({data})
             .singleAggregation({}, {"sum(distinct c0)"})
             .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan), "SELECT sum(distinct c0) as a0 FROM (t_0)");
}

TEST_F(SparkQueryRunnerTest, toSqlConstantArguments) {
  auto aggregatePool = rootPool_->addAggregateChild("toSqlConstantArguments");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "unused",
      "unused",
      "unused",
      std::unordered_map<std::string, std::string>{});

  const std::vector<std::pair<VectorPtr, std::string>> cases{
      {makeFlatVector<bool>({true}), "true"},
      {makeFlatVector<bool>({false}), "false"},
      {makeFlatVector<int8_t>({-128}), "cast('-128' as TINYINT)"},
      {makeFlatVector<int16_t>({-32'768}), "cast('-32768' as SMALLINT)"},
      {makeFlatVector<int32_t>({42}), "42"},
      {makeFlatVector<int32_t>({std::numeric_limits<int32_t>::min()}),
       "cast('-2147483648' as INT)"},
      {makeFlatVector<int32_t>({0}, DATE()), "DATE '1970-01-01'"},
      {makeFlatVector<int64_t>({9'007'199'254'740'993LL}), "9007199254740993L"},
      {makeFlatVector<int64_t>({std::numeric_limits<int64_t>::min()}),
       "cast('-9223372036854775808' as BIGINT)"},
      {makeFlatVector<float>({0.125f}), "0.125F"},
      {makeFlatVector<double>({0.10000000000000002}), "0.10000000000000002D"},
      {makeFlatVector<double>({-0.0}), "-0D"},
      {makeFlatVector<float>({std::numeric_limits<float>::infinity()}),
       "cast('Infinity' as FLOAT)"},
      {makeFlatVector<double>({-std::numeric_limits<double>::infinity()}),
       "cast('-Infinity' as DOUBLE)"},
      {makeFlatVector<double>({std::numeric_limits<double>::quiet_NaN()}),
       "cast('NaN' as DOUBLE)"},
      {makeNullableFlatVector<double>({std::nullopt}), "cast(null as DOUBLE)"},
      {makeNullableFlatVector<StringView>({std::nullopt}),
       "cast(null as STRING)"},
      {makeFlatVector<StringView>({StringView("a'b\\c\0", 6)}),
       "cast(X'6127625c6300' as STRING)"},
      {makeFlatVector<StringView>({StringView("\0\x80\xff", 3)}, VARBINARY()),
       "X'0080ff'"},
      {makeNullableFlatVector<StringView>({std::nullopt}, VARBINARY()),
       "cast(null as BINARY)"},
      {makeFlatVector<Timestamp>({Timestamp(0, 0)}), "timestamp_micros(0)"},
      {makeFlatVector<Timestamp>({Timestamp(-1, 999'999'000)}),
       "timestamp_micros(-1)"},
      {makeFlatVector<Timestamp>({Timestamp(1, 234'567'000)}),
       "timestamp_micros(1234567)"},
      {makeNullableFlatVector<Timestamp>({std::nullopt}),
       "cast(null as TIMESTAMP)"},
      {makeFlatVector<Timestamp>({Timestamp::minMicros()}),
       "timestamp_micros(cast('-9223372036854775808' as BIGINT))"},
      {makeFlatVector<Timestamp>({Timestamp::maxMicros()}),
       "timestamp_micros(9223372036854775807)"},
      {makeFlatVector<int64_t>({123}, DECIMAL(10, 2)),
       "cast(1.23BD as DECIMAL(10, 2))"},
      {makeFlatVector<int128_t>({123}, DECIMAL(25, 2)),
       "cast(1.23BD as DECIMAL(25, 2))"},
      {makeArrayVector<int64_t>({{1, 2}}),
       "cast(array(1L, 2L) as ARRAY<BIGINT>)"},
      {makeArrayVector<int64_t>({{}}), "cast(array() as ARRAY<BIGINT>)"},
      {makeArrayVectorFromJson<int64_t>({"[1, null]"}),
       "cast(array(1L, cast(null as BIGINT)) as ARRAY<BIGINT>)"},
      {makeMapVector<int64_t, int64_t>({{{1, 2}}}),
       "cast(map(1L, 2L) as MAP<BIGINT, BIGINT>)"},
      {makeMapVector<int64_t, int64_t>({{}}),
       "cast(map() as MAP<BIGINT, BIGINT>)"},
      {makeRowVector({makeFlatVector<int64_t>({3})}),
       "cast(struct(3L) as STRUCT<`c0`: BIGINT>)"},
      {makeRowVector(
           {"a`b"}, {makeNullableFlatVector<StringView>({std::nullopt})}),
       "cast(struct(cast(null as STRING)) as STRUCT<`a``b`: STRING>)"},
      {makeRowVector({makeArrayVector<int64_t>({{1, 2}})}),
       "cast(struct(cast(array(1L, 2L) as ARRAY<BIGINT>)) as STRUCT<`c0`: ARRAY<BIGINT>>)"},
      {BaseVector::createNullConstant(ARRAY(BIGINT()), 1, pool()),
       "cast(null as ARRAY<BIGINT>)"},
  };
  for (const auto& [value, literalSql] : cases) {
    SCOPED_TRACE(literalSql);
    auto constants = makeRowVector({value});
    auto plan =
        exec::test::PlanBuilder(pool())
            .setComplexConstants(constants)
            .tableScan(
                "tmp",
                ROW({{"c0", value->type()}, {"g", BIGINT()}, {"m", BOOLEAN()}}))
            .singleAggregation(
                {"g"}, {"first(distinct __complex_constant(c0))"}, {"m"})
            .planNode();
    EXPECT_EQ(
        queryRunner->toSql(plan),
        fmt::format(
            "SELECT g, first(distinct {}) filter (where m) as a0 FROM (tmp) GROUP BY g",
            literalSql));
  }

  auto plan = exec::test::PlanBuilder()
                  .tableScan("tmp", ROW("c0", BIGINT()))
                  .singleAggregation({}, {"first(true)", "first('abc')"})
                  .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT first(true) as a0, first(cast(X'616263' as STRING)) as a1 FROM (tmp)");

  const auto* aggregation =
      dynamic_cast<const core::AggregationNode*>(plan.get());
  ASSERT_NE(aggregation, nullptr);
  const auto toSqlWithConstant =
      [&](const core::ConstantTypedExprPtr& constant) {
        auto aggregate = aggregation->aggregates()[0];
        aggregate.call = std::make_shared<core::CallTypedExpr>(
            constant->type(), "first", constant);
        aggregate.rawInputTypes = {constant->type()};
        auto literalPlan = core::AggregationNode::Builder(*aggregation)
                               .aggregates({aggregate})
                               .aggregateNames({"a0"})
                               .build();
        return queryRunner->toSql(literalPlan);
      };
  EXPECT_EQ(
      toSqlWithConstant(
          std::make_shared<core::ConstantTypedExpr>(
              VARBINARY(), variant::binary(std::string("\0\x80\xff", 3)))),
      "SELECT first(X'0080ff') as a0 FROM (tmp)");
  EXPECT_EQ(
      toSqlWithConstant(
          std::make_shared<core::ConstantTypedExpr>(
              TIMESTAMP(), Timestamp(-1, 999'999'000))),
      "SELECT first(timestamp_micros(-1)) as a0 FROM (tmp)");

  auto constants = makeRowVector({makeFlatVector<double>({0.125})});
  plan = exec::test::PlanBuilder(pool())
             .setComplexConstants(constants)
             .tableScan("tmp", ROW("c0", BIGINT()))
             .singleAggregation(
                 {}, {"approx_percentile(c0, __complex_constant(c0))"})
             .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT approx_percentile(c0, 0.125D) as a0 FROM (tmp)");

  constants = makeRowVector({
      makeFlatVector<int64_t>({128}),
      makeFlatVector<int64_t>({1'024}),
  });
  plan =
      exec::test::PlanBuilder(pool())
          .setComplexConstants(constants)
          .tableScan("tmp", ROW("c0", BIGINT()))
          .singleAggregation(
              {},
              {"bloom_filter_agg(c0, __complex_constant(c0), __complex_constant(c1))"})
          .planNode();
  EXPECT_EQ(
      queryRunner->toSql(plan),
      "SELECT bloom_filter_agg(c0, 128L, 1024L) as a0 FROM (tmp)");
}

TEST_F(SparkQueryRunnerTest, unsupportedConstantArguments) {
  auto aggregatePool = rootPool_->addAggregateChild("unsupportedConstants");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "unused",
      "unused",
      "unused",
      std::unordered_map<std::string, std::string>{});
  const std::vector<VectorPtr> values{
      makeFlatVector<int128_t>({123}),
      makeArrayVector<int128_t>({{123}}),
      BaseVector::createNullConstant(ARRAY(HUGEINT()), 1, pool()),
      makeFlatVector<int32_t>({123}, INTERVAL_YEAR_MONTH()),
      makeFlatVector<int64_t>({123}, INTERVAL_DAY_TIME()),
      makeFlatVector<int64_t>({123}, TIME()),
      makeFlatVector<int64_t>({123}, TIMESTAMP_WITH_TIME_ZONE()),
  };
  for (const auto& value : values) {
    SCOPED_TRACE(value->toString());
    auto constants = makeRowVector({value});
    auto plan = exec::test::PlanBuilder(pool())
                    .setComplexConstants(constants)
                    .tableScan("tmp", ROW("c0", BIGINT()))
                    .singleAggregation(
                        {}, {"count(c0)", "first(__complex_constant(c0))"})
                    .project({"a1"})
                    .planNode();
    ASSERT_FALSE(queryRunner->toSql(plan).has_value());
    auto result = queryRunner->executeAndReturnVector(plan);
    EXPECT_FALSE(result.first.has_value());
    EXPECT_EQ(
        result.second,
        exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  }

  auto constants = makeRowVector({makeFlatVector<int64_t>({1})});
  auto nestedConstantPlan =
      exec::test::PlanBuilder(pool())
          .setComplexConstants(constants)
          .tableScan("tmp", ROW("c0", BIGINT()))
          .singleAggregation({}, {"first(abs(__complex_constant(c0)))"})
          .planNode();
  EXPECT_FALSE(queryRunner->toSql(nestedConstantPlan).has_value());
}

TEST_F(SparkQueryRunnerTest, literalArguments) {
  const auto* coordinatorUri = std::getenv("SPARK_CONNECT_URI");
  if (coordinatorUri == nullptr || *coordinatorUri == '\0') {
    GTEST_SKIP() << "Set SPARK_CONNECT_URI to run the Spark literal round trip";
  }
  auto aggregatePool = rootPool_->addAggregateChild("literalArguments");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      coordinatorUri,
      "test",
      "literalArguments",
      std::unordered_map<std::string, std::string>{
          {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"},
      });
  auto constants = makeRowVector({
      makeFlatVector<bool>({true}),
      makeFlatVector<bool>({false}),
      makeFlatVector<int8_t>({-128}),
      makeFlatVector<int16_t>({-32'768}),
      makeFlatVector<int32_t>({42}),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::min()}),
      makeFlatVector<int32_t>({0}, DATE()),
      makeFlatVector<double>({0.125}),
      makeFlatVector<double>({0.99}),
      makeFlatVector<float>({0.125F}),
      makeFlatVector<float>({1e-5F}),
      makeFlatVector<float>({-0.0F}),
      makeFlatVector<float>({std::numeric_limits<float>::infinity()}),
      makeFlatVector<int64_t>({9'007'199'254'740'993LL}),
      makeFlatVector<int64_t>({std::numeric_limits<int64_t>::min()}),
      makeFlatVector<double>({0.10000000000000002}),
      makeFlatVector<double>({1e-5}),
      makeFlatVector<double>({-0.0}),
      makeFlatVector<double>({-std::numeric_limits<double>::infinity()}),
      makeFlatVector<double>({std::numeric_limits<double>::quiet_NaN()}),
      makeNullableFlatVector<double>({std::nullopt}),
      makeFlatVector<int64_t>({123}, DECIMAL(10, 2)),
      makeFlatVector<int128_t>({123}, DECIMAL(25, 2)),
      makeFlatVector<StringView>({StringView("a'b\\c\0", 6)}),
      makeFlatVector<StringView>({StringView("\0\x80\xff", 3)}, VARBINARY()),
      makeFlatVector<Timestamp>({Timestamp(0, 0)}),
      makeFlatVector<Timestamp>({Timestamp(-1, 999'999'000)}),
      makeFlatVector<Timestamp>({Timestamp(1, 234'567'000)}),
      makeFlatVector<Timestamp>({Timestamp::minMicros()}),
      makeNullableFlatVector<Timestamp>({std::nullopt}),
      makeArrayVectorFromJson<int64_t>({"[1, null, 2]"}),
      makeArrayVector<int64_t>({{}}),
      BaseVector::createNullConstant(ARRAY(BIGINT()), 1, pool()),
      makeMapVectorFromJson<int64_t, int64_t>({"{1: 2, 3: null}"}),
      makeMapVector<int64_t, int64_t>({{}}),
      BaseVector::createNullConstant(MAP(BIGINT(), BIGINT()), 1, pool()),
      makeRowVector({
          makeArrayVectorFromJson<int64_t>({"[1, null]"}),
          makeNullableFlatVector<StringView>({std::nullopt}),
      }),
      makeRowVector(
          {"a`b"}, {makeNullableFlatVector<StringView>({std::nullopt})}),
      makeRowVector({makeNullableFlatVector<int64_t>({std::nullopt})}),
      BaseVector::createNullConstant(ROW("c0", BIGINT()), 1, pool()),
  });
  std::vector<std::string> aggregates;
  for (auto i = 0; i < constants->childrenSize(); ++i) {
    aggregates.push_back(fmt::format("first(__complex_constant(c{}))", i));
  }
  auto plan = exec::test::PlanBuilder(pool())
                  .setComplexConstants(constants)
                  .values({makeRowVector({makeFlatVector<int64_t>({1, 2, 3})})})
                  .singleAggregation({}, aggregates)
                  .planNode();
  auto sparkResults = queryRunner->executeAndReturnVector(plan);
  ASSERT_EQ(sparkResults.second, exec::test::ReferenceQueryErrorCode::kSuccess);
  ASSERT_TRUE(sparkResults.first.has_value());
  exec::test::assertEqualResults(sparkResults.first.value(), {constants});
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
