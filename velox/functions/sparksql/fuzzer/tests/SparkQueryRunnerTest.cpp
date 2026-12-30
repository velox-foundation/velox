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

#include <chrono>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <folly/init/Init.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "grpc++/security/server_credentials.h" // @manual
#include "grpc++/server.h" // @manual
#include "grpc++/server_builder.h" // @manual
#include "grpc++/server_context.h" // @manual
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/aggregates/Register.h"
#include "velox/functions/sparksql/fuzzer/SparkQueryRunner.h"
#include "velox/functions/sparksql/fuzzer/tests/SparkErrorStatus.h"
#include "velox/functions/sparksql/registration/Register.h"
#include "velox/parse/TypeResolver.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

using namespace facebook;
using namespace facebook::velox;
using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

using exec::test::ReferenceQueryErrorCode;

// Spark Connect server that records the requests it receives and replies to
// queries with the responses set for them.
class FakeSparkConnectServer
    : public spark::connect::SparkConnectService::Service {
 public:
  FakeSparkConnectServer() {
    grpc::ServerBuilder builder;
    builder.AddListeningPort(
        "127.0.0.1:0", grpc::InsecureServerCredentials(), &port_);
    builder.RegisterService(this);
    server_ = builder.BuildAndStart();
    VELOX_CHECK_NOT_NULL(server_);
  }

  ~FakeSparkConnectServer() override {
    server_->Shutdown();
  }

  std::string address() const {
    return fmt::format("127.0.0.1:{}", port_);
  }

  // Replies to queries that start with 'sqlPrefix' with 'arrowBatches', Arrow
  // IPC streams that are sent one per response message, and ends them with
  // 'status'. Other queries succeed without results.
  void setResponse(
      std::string_view sqlPrefix,
      std::vector<std::string> arrowBatches,
      grpc::Status status) {
    std::lock_guard<std::mutex> lock(mutex_);
    responses_.emplace_back(
        sqlPrefix,
        QueryResponse{std::move(arrowBatches), std::move(status), false});
  }

  // Makes queries that start with 'sqlPrefix' wait until the client cancels
  // them, e.g. because they time out.
  void setWaitForCancellation(std::string_view sqlPrefix) {
    std::lock_guard<std::mutex> lock(mutex_);
    responses_.emplace_back(
        sqlPrefix, QueryResponse{{}, grpc::Status::OK, true});
  }

  // Replies to Config requests with 'status'.
  void setConfigStatus(grpc::Status status) {
    std::lock_guard<std::mutex> lock(mutex_);
    configStatus_ = std::move(status);
  }

  // Replies to Interrupt requests with 'status'.
  void setInterruptStatus(grpc::Status status) {
    std::lock_guard<std::mutex> lock(mutex_);
    interruptStatus_ = std::move(status);
  }

  // Returns the requests received so far, e.g. 'ExecutePlan: SELECT 1'.
  std::vector<std::string> requests() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_;
  }

  grpc::Status Config(
      grpc::ServerContext* /*context*/,
      const spark::connect::ConfigRequest* /*request*/,
      spark::connect::ConfigResponse* /*response*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.emplace_back("Config");
    return configStatus_;
  }

  grpc::Status ExecutePlan(
      grpc::ServerContext* context,
      const spark::connect::ExecutePlanRequest* request,
      grpc::ServerWriter<spark::connect::ExecutePlanResponse>* writer)
      override {
    const auto& sql = request->plan().root().sql().query();
    QueryResponse queryResponse;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      requests_.push_back(fmt::format("ExecutePlan: {}", sql));
      for (const auto& [sqlPrefix, response] : responses_) {
        if (sql.starts_with(sqlPrefix)) {
          queryResponse = response;
          break;
        }
      }
    }
    for (const auto& arrowBatch : queryResponse.arrowBatches) {
      spark::connect::ExecutePlanResponse response;
      response.set_session_id(request->session_id());
      response.mutable_arrow_batch()->set_data(arrowBatch);
      writer->Write(response);
    }
    while (queryResponse.waitForCancellation && !context->IsCancelled()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return queryResponse.status;
  }

  grpc::Status Interrupt(
      grpc::ServerContext* /*context*/,
      const spark::connect::InterruptRequest* request,
      spark::connect::InterruptResponse* /*response*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.push_back(
        fmt::format(
            "Interrupt: {}",
            spark::connect::InterruptRequest::InterruptType_Name(
                request->interrupt_type())));
    return interruptStatus_;
  }

  grpc::Status ReleaseSession(
      grpc::ServerContext* /*context*/,
      const spark::connect::ReleaseSessionRequest* /*request*/,
      spark::connect::ReleaseSessionResponse* /*response*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.emplace_back("ReleaseSession");
    return grpc::Status::OK;
  }

 private:
  // Reply to a query.
  struct QueryResponse {
    // Arrow IPC streams with the results, one per response message.
    std::vector<std::string> arrowBatches;
    // Status that ends the query after the results are sent.
    grpc::Status status;
    // Whether to wait until the client cancels the query before ending it.
    bool waitForCancellation{false};
  };

  // Guards the members below, which the gRPC server threads access.
  mutable std::mutex mutex_;
  // Pairs of a query prefix and the reply to the queries with that prefix.
  std::vector<std::pair<std::string, QueryResponse>> responses_;
  grpc::Status configStatus_;
  grpc::Status interruptStatus_;
  std::vector<std::string> requests_;
  // Port that the server listens on, which the server picks when it starts.
  int port_{0};
  std::unique_ptr<grpc::Server> server_;
};

// Returns a batch with a BIGINT column of 'values'.
std::shared_ptr<arrow::RecordBatch> makeBigintBatch(
    const std::vector<int64_t>& values) {
  arrow::Int64Builder builder;
  VELOX_CHECK(builder.AppendValues(values).ok());
  return arrow::RecordBatch::Make(
      arrow::schema({arrow::field("c0", arrow::int64())}),
      values.size(),
      {builder.Finish().ValueOrDie()});
}

// Returns an Arrow IPC stream with 'batches', which is the format of the
// results in Spark Connect responses.
std::string toArrowIpc(
    const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches) {
  auto sink = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer =
      arrow::ipc::MakeStreamWriter(sink, batches[0]->schema()).ValueOrDie();
  for (const auto& batch : batches) {
    VELOX_CHECK(writer->WriteRecordBatch(*batch).ok());
  }
  VELOX_CHECK(writer->Close().ok());
  return sink->Finish().ValueOrDie()->ToString();
}

class SparkQueryRunnerTest : public ::testing::Test,
                             public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    common::testutil::TestValue::enable();
    parquet::registerParquetWriterFactory();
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

  // Returns a query runner that sends queries to 'server' and times them out
  // after 'queryTimeout'.
  std::unique_ptr<fuzzer::SparkQueryRunner> makeQueryRunner(
      const FakeSparkConnectServer& server,
      std::chrono::milliseconds queryTimeout) {
    runnerPools_.push_back(rootPool_->addAggregateChild(
        fmt::format("runner{}", runnerPools_.size())));
    return std::make_unique<fuzzer::SparkQueryRunner>(
        runnerPools_.back().get(),
        server.address(),
        "test",
        "test",
        std::unordered_map<std::string, std::string>{},
        queryTimeout);
  }

  // Returns a plan that selects column 'c0' of 'input'.
  core::PlanNodePtr makeSelectPlan(const RowVectorPtr& input) {
    return exec::test::PlanBuilder().values({input}).project({"c0"}).planNode();
  }

  // Memory pools of the query runners made by makeQueryRunner.
  std::vector<std::shared_ptr<memory::MemoryPool>> runnerPools_;
};

// This test requires a Spark coordinator running at localhost, so disable it
// by default.
TEST_F(SparkQueryRunnerTest, DISABLED_basic) {
  auto aggregatePool = rootPool_->addAggregateChild("basic");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "localhost:15002",
      "test",
      "basic",
      std::unordered_map<std::string, std::string>{},
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);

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
      std::unordered_map<std::string, std::string>{},
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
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
      std::unordered_map<std::string, std::string>{},
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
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
      std::unordered_map<std::string, std::string>{},
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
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
      },
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  assertSessionConfig(*ansiQueryRunner, "spark.sql.ansi.enabled", "true");
  assertSessionConfig(
      *ansiQueryRunner, "spark.sql.session.timeZone", "America/Los_Angeles");

  // The configs are set before each query, so a config changed by one query
  // does not affect the next one.
  queryRunner->execute("SET spark.sql.ansi.enabled=true");
  assertSessionConfig(*queryRunner, "spark.sql.ansi.enabled", "false");
}

// Timestamps in the input are written to Parquet as microseconds adjusted to
// UTC, which Spark reads as TIMESTAMP, not TIMESTAMP_NTZ.
DEBUG_ONLY_TEST_F(SparkQueryRunnerTest, timestampInput) {
  std::vector<std::string> writtenTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::parquet::Writer::write",
      std::function<void(const ::arrow::Schema*)>(
          [&](const ::arrow::Schema* arrowSchema) {
            writtenTypes.push_back(arrowSchema->field(0)->type()->ToString());
          }));

  FakeSparkConnectServer server;
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto result = queryRunner->executeAndReturnVector(makeSelectPlan(
      makeRowVector({makeFlatVector<Timestamp>({Timestamp(0, 0)})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kSuccess);
  EXPECT_THAT(writtenTypes, testing::ElementsAre("timestamp[us, tz=UTC]"));
}

// Input that cannot be written to Parquet is reported as unsupported before
// any request is sent to Spark.
TEST_F(SparkQueryRunnerTest, unwritableInput) {
  FakeSparkConnectServer server;
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  struct TestCase {
    std::string description;
    VectorPtr input;
  };
  const std::vector<TestCase> testCases{
      {"Timestamp out of the microsecond range",
       makeFlatVector<Timestamp>({Timestamp::max()})},
      {"Struct without fields",
       std::make_shared<RowVector>(
           pool(), ROW({}), nullptr, 1, std::vector<VectorPtr>{})},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.description);
    auto result = queryRunner->executeAndReturnVector(
        makeSelectPlan(makeRowVector({testCase.input})));
    EXPECT_EQ(
        result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
    EXPECT_FALSE(result.first.has_value());
  }
  EXPECT_THAT(server.requests(), testing::IsEmpty());
}

// Spark Connect errors from creating the view of the input are reported as
// query errors, except the ones that every query would hit.
TEST_F(SparkQueryRunnerTest, viewErrors) {
  const auto plan = makeSelectPlan(makeRowVector({
      makeFlatVector<int64_t>({1, 2}),
  }));
  static constexpr std::string_view kCreateView{
      "CREATE OR REPLACE TEMPORARY VIEW t_0 "};

  // Spark cannot read the type of a column.
  {
    FakeSparkConnectServer server;
    server.setResponse(
        kCreateView,
        {},
        makeSparkError(
            "[PARQUET_TYPE_ILLEGAL] Illegal Parquet type: INT64 "
            "(TIMESTAMP(NANOS,false)). SQLSTATE: 42846",
            "42846",
            "org.apache.spark.sql.AnalysisException",
            "",
            "PARQUET_TYPE_ILLEGAL"));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    auto result = queryRunner->executeAndReturnVector(plan);
    EXPECT_EQ(
        result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
    EXPECT_FALSE(result.first.has_value());
    EXPECT_THAT(
        server.requests(),
        testing::ElementsAre(
            "Config",
            testing::StartsWith(fmt::format("ExecutePlan: {}", kCreateView))));
  }

  // Creating the view times out.
  {
    FakeSparkConnectServer server;
    server.setWaitForCancellation(kCreateView);
    auto queryRunner = makeQueryRunner(server, std::chrono::seconds(1));
    auto result = queryRunner->executeAndReturnVector(plan);
    EXPECT_EQ(
        result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
    EXPECT_FALSE(result.first.has_value());
    EXPECT_THAT(
        server.requests(),
        testing::ElementsAre(
            "Config",
            testing::StartsWith(fmt::format("ExecutePlan: {}", kCreateView)),
            "Interrupt: INTERRUPT_TYPE_ALL",
            "ExecutePlan: SELECT count(*) FROM range(1)"));
  }

  // The server cannot see the input files, e.g. because it runs on another
  // host.
  {
    FakeSparkConnectServer server;
    server.setResponse(
        kCreateView,
        {},
        grpc::Status(
            grpc::StatusCode::INTERNAL,
            "[PATH_NOT_FOUND] Path does not exist: "
            "file:/tmp/spark_query_runner/t_0. SQLSTATE: 42K03"));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    VELOX_ASSERT_RUNTIME_THROW(
        queryRunner->executeAndReturnVector(plan),
        "Spark Connect server cannot read the input files: [PATH_NOT_FOUND] "
        "Path does not exist: file:/tmp/spark_query_runner/t_0. SQLSTATE: "
        "42K03. Query: CREATE OR REPLACE TEMPORARY VIEW t_0 AS SELECT * FROM "
        "parquet.`file://");
  }
}

// Results can be split into multiple responses, each of which can have
// multiple batches.
TEST_F(SparkQueryRunnerTest, multipleBatches) {
  FakeSparkConnectServer server;
  server.setResponse(
      "SELECT",
      {
          toArrowIpc({makeBigintBatch({1, 2}), makeBigintBatch({3})}),
          toArrowIpc({makeBigintBatch({4, 5})}),
      },
      grpc::Status::OK);
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto results = queryRunner->execute("SELECT c0 FROM t");
  exec::test::assertEqualResults(
      {makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4, 5})})}, results);
}

// Results of types that cannot be converted to Velox are reported as
// unsupported.
TEST_F(SparkQueryRunnerTest, unsupportedResultType) {
  FakeSparkConnectServer server;
  // Day-time intervals are sent as Arrow durations.
  const auto durations =
      arrow::MakeArrayOfNull(arrow::duration(arrow::TimeUnit::MICRO), 1)
          .ValueOrDie();
  server.setResponse(
      "SELECT",
      {toArrowIpc({arrow::RecordBatch::Make(
          arrow::schema({arrow::field("p0", durations->type())}),
          durations->length(),
          {durations})})},
      grpc::Status::OK);
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto result = queryRunner->executeAndReturnVector(
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  EXPECT_FALSE(result.first.has_value());
}

// Other errors from importing the results are thrown, so that fuzzers do not
// skip bugs in the runner as unsupported queries.
DEBUG_ONLY_TEST_F(SparkQueryRunnerTest, resultImportError) {
  SCOPED_TESTVALUE_SET(
      "facebook::velox::functions::sparksql::fuzzer::SparkQueryRunner::readArrowData",
      std::function<void(const arrow::RecordBatch*)>(
          [](const arrow::RecordBatch* /*unused*/) {
            VELOX_USER_FAIL("Injected import error");
          }));

  FakeSparkConnectServer server;
  server.setResponse(
      "SELECT", {toArrowIpc({makeBigintBatch({1})})}, grpc::Status::OK);
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  VELOX_ASSERT_USER_THROW(
      queryRunner->executeAndReturnVector(
          makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})}))),
      "Injected import error");
}

// Results sent before a query fails are discarded.
TEST_F(SparkQueryRunnerTest, failedQueryAfterResults) {
  FakeSparkConnectServer server;
  server.setResponse(
      "SELECT",
      {toArrowIpc({makeBigintBatch({1, 2})})},
      grpc::Status(
          grpc::StatusCode::INTERNAL,
          "[DIVIDE_BY_ZERO] Division by zero. SQLSTATE: 22012"));
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto result = queryRunner->executeAndReturnVector(
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1, 2})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryFail);
  EXPECT_FALSE(result.first.has_value());
}

// Spark Connect sends errors in trailing metadata, which can be larger than the
// 8 KiB gRPC default limit. A large parse error is thrown like a small one
// instead of being reported as unsupported.
TEST_F(SparkQueryRunnerTest, largeError) {
  FakeSparkConnectServer server;
  // Newer gRPC versions reject metadata of 8 to 16 KiB only at random.
  const auto message = fmt::format(
      "\n[PARSE_SYNTAX_ERROR] Syntax error at or near 'SELEC'. "
      "SQLSTATE: 42601 (line 1, pos 0)\n\n== SQL ==\nSELEC {}\n^^^\n",
      std::string(32 << 10, 'x'));
  server.setResponse(
      "SELECT", {}, grpc::Status(grpc::StatusCode::INTERNAL, message));
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  VELOX_ASSERT_RUNTIME_THROW(
      queryRunner->executeAndReturnVector(
          makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})}))),
      fmt::format(
          "Spark failed to parse the query: {}. Query: SELECT c0 as c0 FROM "
          "(t_0)",
          message));
}

// A stopped SparkContext, which makes every query fail, is recognized by the
// exception class in the status details, which the runner must pass on to the
// classifier.
TEST_F(SparkQueryRunnerTest, stoppedContext) {
  const auto plan =
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})}));
  const std::string message{"SparkContext has been shutdown"};

  {
    FakeSparkConnectServer server;
    server.setResponse(
        "SELECT",
        {},
        makeSparkError(message, "", "java.lang.IllegalStateException", "", ""));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    VELOX_ASSERT_RUNTIME_THROW(
        queryRunner->executeAndReturnVector(plan),
        "Spark Connect server is not usable: SparkContext has been shutdown. "
        "Query: SELECT c0 as c0 FROM (t_0)");
  }

  // The message alone is a query error.
  {
    FakeSparkConnectServer server;
    server.setResponse(
        "SELECT", {}, grpc::Status(grpc::StatusCode::INTERNAL, message));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    auto result = queryRunner->executeAndReturnVector(plan);
    EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryFail);
    EXPECT_FALSE(result.first.has_value());
  }
}

// A query that times out is interrupted and reported as unsupported.
TEST_F(SparkQueryRunnerTest, queryTimeout) {
  FakeSparkConnectServer server;
  server.setWaitForCancellation("SELECT c0");
  auto queryRunner = makeQueryRunner(server, std::chrono::seconds(1));
  auto result = queryRunner->executeAndReturnVector(
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  EXPECT_FALSE(result.first.has_value());
  EXPECT_THAT(
      server.requests(),
      testing::ElementsAre(
          "Config",
          testing::StartsWith(
              "ExecutePlan: CREATE OR REPLACE TEMPORARY VIEW t_0 "),
          "Config",
          "ExecutePlan: SELECT c0 as c0 FROM (t_0)",
          "Interrupt: INTERRUPT_TYPE_ALL",
          "ExecutePlan: SELECT count(*) FROM range(1)"));

  VELOX_ASSERT_USER_THROW(
      queryRunner->execute("SELECT c0 FROM t"),
      "Spark query failed: Query timed out. Timeout: 1000 ms. Query: SELECT c0 "
      "FROM t");
}

// The runner throws if Spark cannot run queries after it interrupts a query
// that timed out, e.g. because the tasks of the query do not stop and keep the
// executors busy, so that fuzzers do not skip every following query.
TEST_F(SparkQueryRunnerTest, noRecoveryAfterTimeout) {
  FakeSparkConnectServer server;
  // Spark acknowledges the Interrupt, but every query waits until it times
  // out.
  server.setWaitForCancellation("");
  auto queryRunner = makeQueryRunner(server, std::chrono::seconds(1));
  VELOX_ASSERT_RUNTIME_THROW(
      queryRunner->execute("SELECT c0 FROM t"),
      "Spark Connect server cannot run queries after interrupting a query that "
      "timed out: Deadline Exceeded. gRPC status code: 4. Query: SELECT c0 "
      "FROM t");
  EXPECT_THAT(
      server.requests(),
      testing::ElementsAre(
          "Config",
          "ExecutePlan: SELECT c0 FROM t",
          "Interrupt: INTERRUPT_TYPE_ALL",
          "ExecutePlan: SELECT count(*) FROM range(1)"));
}

// The runner throws if it cannot interrupt a query that timed out, because the
// query may keep running in Spark and make the following queries time out too.
TEST_F(SparkQueryRunnerTest, failedInterrupt) {
  FakeSparkConnectServer server;
  server.setWaitForCancellation("SELECT");
  server.setInterruptStatus(
      grpc::Status(grpc::StatusCode::UNAVAILABLE, "Socket closed"));
  auto queryRunner = makeQueryRunner(server, std::chrono::seconds(1));
  VELOX_ASSERT_RUNTIME_THROW(
      queryRunner->executeAndReturnVector(
          makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})}))),
      "Failed to interrupt Spark query that timed out: Socket closed. gRPC "
      "status code: 14. Query: SELECT ");
}

// Spark Connect reports Spark errors as INTERNAL or UNKNOWN. The other gRPC
// errors, except timeouts and RESOURCE_EXHAUSTED, are thrown, e.g. if the
// server cannot be reached, so that fuzzers do not skip the queries.
TEST_F(SparkQueryRunnerTest, serverErrors) {
  const auto plan =
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})}));
  for (const auto code : {
           grpc::StatusCode::CANCELLED,
           grpc::StatusCode::INVALID_ARGUMENT,
           grpc::StatusCode::NOT_FOUND,
           grpc::StatusCode::ALREADY_EXISTS,
           grpc::StatusCode::PERMISSION_DENIED,
           grpc::StatusCode::FAILED_PRECONDITION,
           grpc::StatusCode::ABORTED,
           grpc::StatusCode::OUT_OF_RANGE,
           grpc::StatusCode::UNIMPLEMENTED,
           grpc::StatusCode::UNAVAILABLE,
           grpc::StatusCode::DATA_LOSS,
           grpc::StatusCode::UNAUTHENTICATED,
       }) {
    SCOPED_TRACE(fmt::format("gRPC status code: {}", static_cast<int>(code)));
    FakeSparkConnectServer server;
    server.setResponse("SELECT", {}, grpc::Status(code, "Server error"));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    VELOX_ASSERT_RUNTIME_THROW(
        queryRunner->executeAndReturnVector(plan),
        fmt::format(
            "Failed to run query in Spark Connect server: Server error. gRPC "
            "status code: {}. Query: SELECT ",
            static_cast<int>(code)));
  }

  {
    FakeSparkConnectServer server;
    server.setConfigStatus(
        grpc::Status(grpc::StatusCode::PERMISSION_DENIED, "Permission denied"));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    VELOX_ASSERT_RUNTIME_THROW(
        queryRunner->execute("SELECT 1"),
        "Failed to set Spark session configs: Permission denied. gRPC status "
        "code: 7");
  }
}

// gRPC RESOURCE_EXHAUSTED errors, e.g. for a result batch larger than the
// receive limit, are reported as unsupported.
TEST_F(SparkQueryRunnerTest, resourceExhausted) {
  FakeSparkConnectServer server;
  server.setResponse(
      "SELECT",
      {},
      grpc::Status(
          grpc::StatusCode::RESOURCE_EXHAUSTED,
          "Received message larger than max (134217829 vs. 134217728)"));
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto result = queryRunner->executeAndReturnVector(
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  EXPECT_FALSE(result.first.has_value());
}

// Spark Connect reports fatal JVM errors in the Spark driver, e.g.
// OutOfMemoryError, as UNKNOWN without details, which are reported as
// unsupported.
TEST_F(SparkQueryRunnerTest, fatalError) {
  FakeSparkConnectServer server;
  server.setResponse(
      "SELECT", {}, grpc::Status(grpc::StatusCode::UNKNOWN, "Java heap space"));
  auto queryRunner =
      makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
  auto result = queryRunner->executeAndReturnVector(
      makeSelectPlan(makeRowVector({makeFlatVector<int64_t>({1})})));
  EXPECT_EQ(result.second, ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  EXPECT_FALSE(result.first.has_value());
}

// The runner releases its Spark session when it is destroyed.
TEST_F(SparkQueryRunnerTest, releaseSession) {
  {
    FakeSparkConnectServer server;
    // The session starts with the first query.
    makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout)
        .reset();
    EXPECT_THAT(server.requests(), testing::IsEmpty());

    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    queryRunner->execute("SELECT 1");
    queryRunner.reset();
    EXPECT_THAT(
        server.requests(),
        testing::ElementsAre(
            "Config", "ExecutePlan: SELECT 1", "ReleaseSession"));
  }

  // Spark creates the session before it applies the configs, so the session is
  // released even if the configs cannot be set.
  {
    FakeSparkConnectServer server;
    server.setConfigStatus(
        grpc::Status(
            grpc::StatusCode::INTERNAL,
            "[INVALID_CONF_VALUE.TIME_ZONE] ... SQLSTATE: 22022"));
    auto queryRunner =
        makeQueryRunner(server, fuzzer::SparkQueryRunner::kDefaultQueryTimeout);
    VELOX_ASSERT_RUNTIME_THROW(
        queryRunner->execute("SELECT 1"),
        "Failed to set Spark session configs: [INVALID_CONF_VALUE.TIME_ZONE]");
    queryRunner.reset();
    EXPECT_THAT(
        server.requests(), testing::ElementsAre("Config", "ReleaseSession"));
  }
}

TEST_F(SparkQueryRunnerTest, toSql) {
  auto aggregatePool = rootPool_->addAggregateChild("toSql");
  auto queryRunner = std::make_unique<fuzzer::SparkQueryRunner>(
      aggregatePool.get(),
      "unused",
      "unused",
      "unused",
      std::unordered_map<std::string, std::string>{},
      fuzzer::SparkQueryRunner::kDefaultQueryTimeout);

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

  // Plans with nodes or expressions that cannot be converted to Spark SQL.
  plan = exec::test::PlanBuilder()
             .tableScan("tmp", dataType)
             .filter("c2")
             .planNode();
  EXPECT_EQ(queryRunner->toSql(plan), std::nullopt);
  plan = exec::test::PlanBuilder()
             .tableScan("tmp", dataType)
             .project({"1"})
             .planNode();
  EXPECT_EQ(queryRunner->toSql(plan), std::nullopt);

  // Other errors are thrown.
  plan = exec::test::PlanBuilder()
             .tableScan("tmp", dataType)
             .singleAggregation({}, {"array_agg(c0 ORDER BY c1)"})
             .planNode();
  VELOX_ASSERT_RUNTIME_THROW(
      queryRunner->toSql(plan),
      "Sort key is not supported in Spark's aggregation");
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
