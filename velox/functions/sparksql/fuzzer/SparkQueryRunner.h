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
#pragma once

#include <chrono>
#include <string_view>
#include <unordered_map>

#include "grpc++/channel.h" // @manual
#include "grpc++/client_context.h" // @manual
#include "grpc++/create_channel.h" // @manual
#include "grpc++/security/credentials.h" // @manual
#include "grpc++/support/status.h" // @manual
#include "velox/common/base/Status.h"
#include "velox/common/fuzzer/Utils.h"
#include "velox/common/memory/Memory.h"
#include "velox/exec/fuzzer/ReferenceQueryRunner.h"
#include "velox/functions/sparksql/fuzzer/spark/connect/base.grpc.pb.h" // @manual
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::functions::sparksql::fuzzer {

using facebook::velox::fuzzer::DataSpec;

/// Query runner that uses Spark as a reference database. It converts Velox
/// query plan to Spark SQL and executes it in Spark through Spark Connect. The
/// input is written to Parquet files, which Spark reads through temporary
/// views, and the results are returned as Velox compatible format. Unsupported
/// and failed queries are logged with the 'Spark query' prefix.
class SparkQueryRunner : public velox::exec::test::ReferenceQueryRunner {
 public:
  /// Query timeout for callers that do not need a specific one, e.g. the
  /// default of --req_timeout_ms in the Spark aggregation fuzzer.
  static constexpr std::chrono::seconds kDefaultQueryTimeout{300};

  /// @param coordinatorUri Spark connect server endpoint, e.g. localhost:15002.
  /// @param queryConfigs Velox query configs. ANSI mode ('spark.ansi_enabled')
  /// and the session timezone ('session_timezone') are set from them in the
  /// Spark session before each query, so that Spark runs queries with the same
  /// settings as Velox instead of the Spark server defaults.
  /// @param queryTimeout Maximum time a query is allowed to run. A query that
  /// exceeds it is interrupted and reported as kReferenceQueryUnsupported.
  SparkQueryRunner(
      memory::MemoryPool* pool,
      const std::string& coordinatorUri,
      const std::string& userId,
      const std::string& userName,
      const std::unordered_map<std::string, std::string>& queryConfigs,
      std::chrono::milliseconds queryTimeout);

  ~SparkQueryRunner() override;

  RunnerType runnerType() const override {
    return RunnerType::kSparkQueryRunner;
  }

  const std::vector<TypePtr>& supportedScalarTypes() const override;

  const std::unordered_map<std::string, DataSpec>&
  aggregationFunctionDataSpecs() const override;

  /// Returns true if 'expr' can be converted to Spark SQL. The fuzzers call it
  /// for constant expressions.
  bool isConstantExprSupported(const core::TypedExprPtr& expr) override;

  /// Converts Velox query plan to Spark SQL. Supports Project, Aggregation and
  /// Window nodes over a Values node, which is converted into reading from a
  /// temporary view of the input data. Velox Spark functions are mapped to the
  /// Spark functions or operators they implement.
  /// @return std::nullopt for unsupported cases, which are logged with the
  /// plan.
  std::optional<std::string> toSql(
      const velox::core::PlanNodePtr& plan) override;

  // Converts 'plan' into an SQL query and executes it. Result is returned as a
  // MaterializedRowMultiset with the ReferenceQueryErrorCode::kSuccess if
  // successful, or an std::nullopt with a ReferenceQueryErrorCode if the query
  // fails.
  std::pair<
      std::optional<std::multiset<std::vector<variant>>>,
      exec::test::ReferenceQueryErrorCode>
  execute(const core::PlanNodePtr& plan) override;

  /// Similar to 'execute' but returns results in RowVector format.
  /// Caller should ensure 'supportsVeloxVectorResults' returns true.
  ///
  /// Reports kReferenceQueryUnsupported if the runner cannot exchange the query
  /// or its data with Spark: the plan cannot be converted to Spark SQL, the
  /// input cannot be written to Parquet, e.g. timestamps out of the microsecond
  /// range, or the results have a type that cannot be imported from Arrow, e.g.
  /// day-time intervals. Spark errors from creating the input views and from
  /// running the query, which Spark Connect reports with the gRPC status
  /// INTERNAL, or UNKNOWN for fatal JVM errors, are reported as
  /// classifySparkError describes. A query that exceeds the timeout is
  /// interrupted and reported as kReferenceQueryUnsupported, and so is a gRPC
  /// RESOURCE_EXHAUSTED error, e.g. for a result batch larger than the 128 MiB
  /// message size limit.
  ///
  /// Throws if the Spark session configs cannot be set, for the other gRPC
  /// errors, e.g. if the Spark Connect server cannot be reached or rejects the
  /// requests, if a query that exceeds the timeout cannot be interrupted or
  /// Spark cannot run a query after the interrupt, e.g. because the tasks of
  /// the interrupted query do not stop, and for the errors that
  /// classifySparkError throws for.
  std::pair<
      std::optional<std::vector<RowVectorPtr>>,
      exec::test::ReferenceQueryErrorCode>
  executeAndReturnVector(const core::PlanNodePtr& plan) override;

  /// Executes Spark SQL query and returns the results. Tables referenced by
  /// the query must already exist. Throws if the query fails.
  std::vector<velox::RowVectorPtr> execute(const std::string& sql) override;

  bool supportsVeloxVectorResults() const override {
    return true;
  }

 private:
  using ReferenceQueryRunner::toSql;

  // Results of a Spark query, or its error.
  struct QueryResult {
    // Empty if the query failed.
    std::vector<velox::RowVectorPtr> data;
    // Empty if the query succeeded.
    std::optional<exec::test::ReferenceQueryErrorCode> errorCode;
    // Describes why the query failed. Empty if the query succeeded.
    std::string errorMessage;
  };

  // Executes 'sql' and returns the results or the classified error. Results
  // with a type that cannot be imported from Arrow are reported as
  // kReferenceQueryUnsupported. Throws if the Spark Connect server cannot be
  // reached, if a query that timed out cannot be interrupted or Spark cannot
  // run a query after the interrupt, for other errors from importing the
  // results, and for the errors that classifySparkError throws for.
  QueryResult executeQuery(const std::string& sql);

  // Runs 'sql' through the ExecutePlan RPC with 'queryTimeout_' and appends
  // the Arrow IPC streams of the results to 'arrowBatches'. Returns the status
  // of the RPC.
  grpc::Status callExecutePlan(
      std::string_view sql,
      std::vector<std::string>& arrowBatches);

  // Interrupts all running operations of the session. Returns the status of
  // the Interrupt request.
  grpc::Status interruptSession();

  // Returns the user of the requests, from 'userId_' and 'userName_'.
  spark::connect::UserContext userContext() const;

  // Generates a random UUID string for Spark. It must be of the format
  // '00112233-4455-6677-8899-aabbccddeeff'.
  static std::string generateUUID();

  velox::memory::MemoryPool* pool() {
    return pool_.get();
  }

  // Reads the arrow IPC-format string data with arrow IPC reader and convert
  // them into Velox RowVectors. Takes ownership of 'data' and frees it once
  // the results are copied into 'copyPool_', so that the results of a query do
  // not keep all of its serialized batches alive. Returns an error if the data
  // has a type that cannot be imported from Arrow, e.g. a day-time interval.
  // Throws for other errors, e.g. bugs in the runner, which fuzzers must not
  // skip as unsupported.
  Expected<std::vector<velox::RowVectorPtr>> readArrowData(std::string data);

  // Sets 'sessionConfigs_' in the Spark session through the Config RPC.
  void setSessionConfigs();

  const std::string userId_;
  const std::string userName_;
  const std::string sessionId_;
  const std::chrono::milliseconds queryTimeout_;
  // Spark session configs derived from the Velox query configs, e.g.
  // {"spark.sql.ansi.enabled", "false"}.
  const std::vector<std::pair<std::string, std::string>> sessionConfigs_;
  // Whether a Config RPC has been sent. Spark creates the session before it
  // applies the configs, so the session may exist even if the RPC fails or
  // times out. The session is released when the runner is destroyed, which
  // does nothing if Spark has not created it.
  bool sessionMayExist_{false};
  // Used to make gRPC calls to the SparkConnectService.
  std::unique_ptr<spark::connect::SparkConnectService::Stub> stub_;
  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::shared_ptr<velox::memory::MemoryPool> copyPool_;
};
} // namespace facebook::velox::functions::sparksql::fuzzer
