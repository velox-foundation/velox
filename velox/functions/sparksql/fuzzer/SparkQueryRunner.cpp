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
#include <folly/ScopeGuard.h>
#include <memory>
#include <string>
#include <string_view>

#include "velox/functions/sparksql/fuzzer/SparkQueryRunner.h"

#include "arrow/buffer.h"
#include "arrow/c/bridge.h"
#include "arrow/io/api.h"
#include "arrow/ipc/api.h"
#include "arrow/result.h"
#include "arrow/status.h"
#include "grpc++/support/channel_arguments.h" // @manual
#include "grpc/grpc.h" // @manual
#include "grpc/support/time.h" // @manual
#include "velox/common/base/Fs.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/core/QueryConfig.h"
#include "velox/dwio/common/WriterFactory.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/dwio/parquet/writer/arrow/Exception.h"
#include "velox/exec/fuzzer/FuzzerUtil.h"
#include "velox/exec/fuzzer/PrestoSql.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/fuzzer/SparkErrorClassifier.h"
#include "velox/functions/sparksql/fuzzer/SparkQueryRunnerToSqlPlanNodeVisitor.h"
#include "velox/functions/sparksql/fuzzer/SparkSql.h"
#include "velox/functions/sparksql/fuzzer/spark/connect/base.pb.h"
#include "velox/functions/sparksql/fuzzer/spark/connect/relations.pb.h"
#include "velox/vector/arrow/Bridge.h"
#include "velox/vector/tests/utils/VectorAssertions.h"

using namespace spark::connect;

namespace facebook::velox::functions::sparksql::fuzzer {
using namespace facebook::velox::common::testutil;

namespace {

// Returns 'vector' with the fields of nested structs named by
// toSparkFieldNames and year-month intervals converted to integers, so that
// Spark can read it from Parquet. The names of the fields of 'vector' are kept
// if 'topLevel' is true. 'vector' must be flattened.
VectorPtr toSparkVector(const VectorPtr& vector, bool topLevel) {
  auto* pool = vector->pool();
  switch (vector->encoding()) {
    case VectorEncoding::Simple::ROW: {
      auto* row = vector->asUnchecked<RowVector>();
      std::vector<VectorPtr> children;
      std::vector<TypePtr> childTypes;
      children.reserve(row->childrenSize());
      childTypes.reserve(row->childrenSize());
      for (const auto& child : row->children()) {
        children.push_back(toSparkVector(child, /*topLevel=*/false));
        childTypes.push_back(children.back()->type());
      }
      const auto& rowType = row->type()->asRow();
      return std::make_shared<RowVector>(
          pool,
          ROW(topLevel ? rowType.names() : toSparkFieldNames(rowType),
              std::move(childTypes)),
          row->nulls(),
          row->size(),
          std::move(children));
    }
    case VectorEncoding::Simple::ARRAY: {
      auto* array = vector->asUnchecked<ArrayVector>();
      auto elements = toSparkVector(array->elements(), /*topLevel=*/false);
      return std::make_shared<ArrayVector>(
          pool,
          ARRAY(elements->type()),
          array->nulls(),
          array->size(),
          array->offsets(),
          array->sizes(),
          std::move(elements));
    }
    case VectorEncoding::Simple::MAP: {
      auto* map = vector->asUnchecked<MapVector>();
      auto keys = toSparkVector(map->mapKeys(), /*topLevel=*/false);
      auto values = toSparkVector(map->mapValues(), /*topLevel=*/false);
      return std::make_shared<MapVector>(
          pool,
          MAP(keys->type(), values->type()),
          map->nulls(),
          map->size(),
          map->offsets(),
          map->sizes(),
          std::move(keys),
          std::move(values));
    }
    case VectorEncoding::Simple::FLAT: {
      // Parquet cannot store year-month intervals. Write the number of months
      // as integers, which the generated SQL converts back to intervals.
      if (vector->type()->isIntervalYearMonth()) {
        auto* flat = vector->asUnchecked<FlatVector<int32_t>>();
        return std::make_shared<FlatVector<int32_t>>(
            pool,
            INTEGER(),
            flat->nulls(),
            flat->size(),
            flat->values(),
            std::vector<BufferPtr>{});
      }
      return vector;
    }
    default:
      return vector;
  }
}

void writeToFile(
    const std::string& path,
    const std::vector<RowVectorPtr>& data,
    memory::MemoryPool* pool) {
  VELOX_CHECK_GT(data.size(), 0);

  std::vector<VectorPtr> sparkData;
  sparkData.reserve(data.size());
  for (const auto& vector : data) {
    // When vector is dictionary-encoded, complex types are not supported in
    // exportFlattenedVector. Flatten the vector before writing to Parquet.
    // https://github.com/facebookincubator/velox/issues/10397
    VectorPtr flattened = vector;
    BaseVector::flattenVector(flattened);
    sparkData.push_back(toSparkVector(flattened, /*topLevel=*/true));
  }

  auto options = std::make_shared<dwio::common::WriterOptions>();
  options->schema = asRowType(sparkData[0]->type());
  options->memoryPool = pool;
  // Spark does not recognize int64-timestamp written as nano precision in
  // Parquet.
  auto parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
  parquetOptions->parquetWriteTimestampUnit = TimestampPrecision::kMicroseconds;
  // Velox timestamps are relative to the UTC epoch, so mark them as adjusted to
  // UTC. Spark reads timestamps that are not adjusted to UTC as TIMESTAMP_NTZ.
  parquetOptions->parquetWriteTimestampTimeZone = "UTC";
  options->formatSpecificOptions = parquetOptions;

  auto writeFile = std::make_unique<LocalWriteFile>(path, true, false);
  auto sink =
      std::make_unique<dwio::common::WriteFileSink>(std::move(writeFile), path);
  auto writer =
      dwio::common::getWriterFactory(dwio::common::FileFormat::PARQUET)
          ->createWriter(std::move(sink), options);

  for (const auto& vector : sparkData) {
    writer->write(vector);
  }
  writer->close();
}

// Writes 'data' to a Parquet file at 'path'. Returns std::nullopt on success,
// or why the Parquet writer cannot represent the data, e.g. timestamps out of
// the microsecond range or structs without fields. Throws for other errors.
std::optional<std::string> tryWriteToFile(
    const std::string& path,
    const std::vector<RowVectorPtr>& data,
    memory::MemoryPool* pool) {
  try {
    writeToFile(path, data, pool);
  } catch (const VeloxUserError& e) {
    return e.message();
  } catch (const parquet::arrow::ParquetStatusException& e) {
    if (!e.status().IsNotImplemented()) {
      throw;
    }
    return e.what();
  }
  return std::nullopt;
}

// Logs why a Spark query is unsupported or failed, as 'errorCode' tells.
void logQueryError(
    exec::test::ReferenceQueryErrorCode errorCode,
    std::string_view message,
    std::string_view sql) {
  LOG(WARNING) << fmt::format(
      "Spark query {}: {}\nQuery: {}",
      errorCode ==
              exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported
          ? "unsupported"
          : "failed",
      message,
      sql);
}

// Logs that 'plan' cannot be converted to Spark SQL, and the 'reason' if not
// empty.
void logUnsupportedPlan(const core::PlanNode& plan, std::string_view reason) {
  LOG(INFO) << fmt::format(
      "Spark query unsupported: Failed to convert the plan to Spark SQL{}{}\n"
      "Plan: {}",
      reason.empty() ? "" : ": ",
      reason,
      plan.toString(/*detailed=*/true, /*recursive=*/true));
}

// Returns the Spark session configs that set ANSI mode and the session
// timezone to the ones in the Velox 'queryConfigs'.
std::vector<std::pair<std::string, std::string>> toSparkSessionConfigs(
    const std::unordered_map<std::string, std::string>& queryConfigs) {
  const core::QueryConfig queryConfig{queryConfigs};
  // Velox uses UTC if the session timezone is not set.
  std::string sessionTimezone = queryConfig.sessionTimezone();
  if (sessionTimezone.empty()) {
    sessionTimezone = "UTC";
  }
  return {
      {"spark.sql.ansi.enabled",
       SparkQueryConfig{queryConfig}.ansiEnabled() ? "true" : "false"},
      {"spark.sql.session.timeZone", sessionTimezone},
  };
}

// Spark Connect may send result batches larger than the 4 MiB gRPC default
// receive limit. Use 128 MiB, the limit of Spark Connect clients. It sends
// error messages and details in trailing metadata, which may exceed the 8 KiB
// gRPC default limit.
std::shared_ptr<grpc::Channel> createChannel(
    const std::string& coordinatorUri) {
  grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(128 << 20);
  args.SetInt(GRPC_ARG_MAX_METADATA_SIZE, 1 << 20);
  return grpc::CreateCustomChannel(
      coordinatorUri, grpc::InsecureChannelCredentials(), args);
}

// Returns the gRPC deadline 'timeout' from now. gRPC does not accept
// std::chrono::steady_clock time points, so the deadline is on the gRPC
// monotonic clock, which system clock changes do not affect.
gpr_timespec deadlineAfter(std::chrono::milliseconds timeout) {
  return gpr_time_add(
      gpr_now(GPR_CLOCK_MONOTONIC),
      gpr_time_from_millis(timeout.count(), GPR_TIMESPAN));
}

} // namespace

SparkQueryRunner::SparkQueryRunner(
    memory::MemoryPool* pool,
    const std::string& coordinatorUri,
    const std::string& userId,
    const std::string& userName,
    const std::unordered_map<std::string, std::string>& queryConfigs,
    std::chrono::milliseconds queryTimeout)
    : ReferenceQueryRunner(pool),
      userId_(userId),
      userName_(userName),
      sessionId_(generateUUID()),
      queryTimeout_(queryTimeout),
      sessionConfigs_(toSparkSessionConfigs(queryConfigs)),
      stub_(SparkConnectService::NewStub(createChannel(coordinatorUri))) {
  pool_ = aggregatePool()->addLeafChild("leaf");
  copyPool_ = aggregatePool()->addLeafChild("copy");
}

SparkQueryRunner::~SparkQueryRunner() {
  if (!sessionStarted_) {
    return;
  }
  // Release the server-side session to free its resources.
  ReleaseSessionRequest request;
  request.set_session_id(sessionId_);
  *request.mutable_user_context() = userContext();
  ReleaseSessionResponse response;
  grpc::ClientContext context;
  context.set_deadline(deadlineAfter(std::chrono::seconds(10)));
  const auto status = stub_->ReleaseSession(&context, request, &response);
  if (!status.ok()) {
    LOG(WARNING) << "Failed to release Spark session: "
                 << status.error_message() << ". Session: " << sessionId_;
  }
}

const std::vector<TypePtr>& SparkQueryRunner::supportedScalarTypes() const {
  static const std::vector<TypePtr> kScalarTypes{
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      TIMESTAMP(),
      DATE(),
  };
  return kScalarTypes;
}

const std::unordered_map<std::string, DataSpec>&
SparkQueryRunner::aggregationFunctionDataSpecs() const {
  // With infinite inputs, covar_samp returns NaN or infinity depending on the
  // order of input rows, so its results are not comparable across plans.
  static const std::unordered_map<std::string, DataSpec>
      kAggregationFunctionDataSpecs{
          {"covar_samp", DataSpec{true, false}},
      };

  return kAggregationFunctionDataSpecs;
}

bool SparkQueryRunner::isConstantExprSupported(const core::TypedExprPtr& expr) {
  try {
    toSparkSql(expr);
  } catch (const VeloxException& e) {
    if (e.errorCode() != error_code::kUnsupported) {
      throw;
    }
    return false;
  }
  return true;
}

std::optional<std::string> SparkQueryRunner::toSql(
    const velox::core::PlanNodePtr& plan) {
  exec::test::PrestoSqlPlanNodeVisitorContext context;
  SparkQueryRunnerToSqlPlanNodeVisitor visitor;
  try {
    plan->accept(visitor, context);
  } catch (const VeloxException& e) {
    if (e.errorCode() != error_code::kUnsupported &&
        e.errorCode() != error_code::kNotImplemented) {
      throw;
    }
    logUnsupportedPlan(*plan, e.message());
    return std::nullopt;
  }
  if (!context.sql.has_value()) {
    logUnsupportedPlan(*plan, "");
  }

  return context.sql;
}

std::pair<
    std::optional<std::multiset<std::vector<variant>>>,
    exec::test::ReferenceQueryErrorCode>
SparkQueryRunner::execute(const core::PlanNodePtr& plan) {
  std::pair<
      std::optional<std::vector<RowVectorPtr>>,
      exec::test::ReferenceQueryErrorCode>
      result = executeAndReturnVector(plan);
  if (result.first) {
    return std::make_pair(
        velox::test::VectorAssertions::toMultiset(*result.first),
        result.second);
  }
  return std::make_pair(std::nullopt, result.second);
}

std::pair<
    std::optional<std::vector<RowVectorPtr>>,
    exec::test::ReferenceQueryErrorCode>
SparkQueryRunner::executeAndReturnVector(const core::PlanNodePtr& plan) {
  const std::optional<std::string> sql{toSql(plan)};
  if (!sql.has_value()) {
    return std::make_pair(
        std::nullopt,
        exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported);
  }

  std::unordered_map<std::string, std::vector<RowVectorPtr>> inputMap =
      getAllTables(plan);
  for (const auto& [tableName, input] : inputMap) {
    auto inputType = asRowType(input[0]->type());
    if (inputType->size() == 0) {
      inputMap[tableName] = {exec::test::makeNullRows(
          input, fmt::format("{}x", tableName), pool())};
    }
  }

  // Temporary files must outlive the query.
  auto writerPool = aggregatePool()->addAggregateChild("writer");
  std::vector<std::shared_ptr<TempFilePath>> tempFiles;
  tempFiles.reserve(inputMap.size());
  for (const auto& [tableName, input] : inputMap) {
    auto tempFile = TempFilePath::create();
    tempFiles.emplace_back(tempFile);
    const auto& filePath = tempFile->getPath();
    if (const auto writeError =
            tryWriteToFile(filePath, input, writerPool.get())) {
      logQueryError(
          exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported,
          fmt::format("Failed to write input to Parquet: {}", *writeError),
          *sql);
      return std::make_pair(
          std::nullopt,
          exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported);
    }
    // Create temporary view for this table in Spark by reading the generated
    // Parquet file.
    const auto viewSql = fmt::format(
        "CREATE OR REPLACE TEMPORARY VIEW {} AS SELECT * FROM parquet.`file://{}`",
        tableName,
        filePath);
    const auto viewResult = executeQuery(viewSql);
    if (viewResult.errorCode.has_value()) {
      logQueryError(
          *viewResult.errorCode,
          fmt::format(
              "Failed to create Spark view: {}", viewResult.errorMessage),
          viewSql);
      return std::make_pair(std::nullopt, *viewResult.errorCode);
    }
  }

  auto result = executeQuery(*sql);
  VLOG(1) << "Spark query: " << *sql;
  if (!result.errorCode.has_value()) {
    return std::make_pair(
        std::move(result.data), exec::test::ReferenceQueryErrorCode::kSuccess);
  }

  logQueryError(*result.errorCode, result.errorMessage, *sql);
  return std::make_pair(std::nullopt, *result.errorCode);
}

std::vector<RowVectorPtr> SparkQueryRunner::execute(const std::string& sql) {
  auto result = executeQuery(sql);
  VELOX_USER_CHECK(
      !result.errorCode.has_value(),
      "Spark query failed: {}. Query: {}",
      result.errorMessage,
      sql);
  return std::move(result.data);
}

UserContext SparkQueryRunner::userContext() const {
  UserContext context;
  context.set_user_id(userId_);
  context.set_user_name(userName_);
  return context;
}

grpc::Status SparkQueryRunner::interruptSession() {
  InterruptRequest request;
  request.set_session_id(sessionId_);
  *request.mutable_user_context() = userContext();
  request.set_interrupt_type(InterruptRequest::INTERRUPT_TYPE_ALL);

  InterruptResponse response;
  grpc::ClientContext context;
  context.set_deadline(deadlineAfter(std::chrono::seconds(30)));
  return stub_->Interrupt(&context, request, &response);
}

grpc::Status SparkQueryRunner::callExecutePlan(
    std::string_view sql,
    std::vector<std::string>& arrowBatches) {
  ExecutePlanRequest request;
  request.set_session_id(sessionId_);
  *request.mutable_user_context() = userContext();
  request.mutable_plan()->mutable_root()->mutable_sql()->set_query(
      std::string(sql));

  grpc::ClientContext clientContext;
  clientContext.set_deadline(deadlineAfter(queryTimeout_));
  auto reader = stub_->ExecutePlan(&clientContext, request);
  ExecutePlanResponse response;
  while (reader->Read(&response)) {
    VELOX_CHECK_EQ(
        response.session_id(),
        sessionId_,
        "The session id of the response does not match that of the request.");
    if (response.has_arrow_batch()) {
      arrowBatches.push_back(
          std::move(*response.mutable_arrow_batch()->mutable_data()));
    }
  }
  return reader->Finish();
}

SparkQueryRunner::QueryResult SparkQueryRunner::executeQuery(
    const std::string& sql) {
  setSessionConfigs();

  // Arrow IPC streams of the results, which are converted only if the query
  // succeeds.
  std::vector<std::string> arrowBatches;
  const auto status = callExecutePlan(sql, arrowBatches);

  QueryResult result;
  if (status.ok()) {
    for (auto& arrowBatch : arrowBatches) {
      auto batchResults = readArrowData(std::move(arrowBatch));
      if (batchResults.hasError()) {
        result.data.clear();
        result.errorCode =
            exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported;
        result.errorMessage = fmt::format(
            "Failed to convert Spark results from Arrow: {}",
            batchResults.error().message());
        return result;
      }
      result.data.insert(
          result.data.end(),
          std::make_move_iterator(batchResults->begin()),
          std::make_move_iterator(batchResults->end()));
    }
    return result;
  }

  result.errorMessage = status.error_message();
  switch (status.error_code()) {
    case grpc::StatusCode::DEADLINE_EXCEEDED: {
      // A query that keeps running in Spark can make the following queries
      // time out too, which fuzzers skip as unsupported.
      const auto interruptStatus = interruptSession();
      VELOX_CHECK(
          interruptStatus.ok(),
          "Failed to interrupt Spark query that timed out: {}. "
          "gRPC status code: {}. Query: {}",
          interruptStatus.error_message(),
          static_cast<int>(interruptStatus.error_code()),
          sql);
      // The interrupt only asks the tasks of the query to stop, and tasks that
      // ignore it, e.g. while they match a regular expression, keep their
      // executor slots. Check that Spark can still run a query on an executor.
      static constexpr std::string_view kProbeQuery{
          "SELECT count(*) FROM range(1)"};
      std::vector<std::string> probeBatches;
      const auto probeStatus = callExecutePlan(kProbeQuery, probeBatches);
      VELOX_CHECK(
          probeStatus.ok(),
          "Spark Connect server cannot run queries after interrupting a query "
          "that timed out: {}. gRPC status code: {}. Query: {}",
          probeStatus.error_message(),
          static_cast<int>(probeStatus.error_code()),
          sql);
      result.errorCode =
          exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported;
      result.errorMessage =
          fmt::format("Query timed out. Timeout: {} ms", queryTimeout_.count());
      break;
    }
    case grpc::StatusCode::UNAVAILABLE:
    case grpc::StatusCode::UNAUTHENTICATED:
    case grpc::StatusCode::PERMISSION_DENIED:
    case grpc::StatusCode::UNIMPLEMENTED:
    case grpc::StatusCode::CANCELLED:
      VELOX_FAIL(
          "Failed to run query in Spark Connect server: {}. "
          "gRPC status code: {}. Query: {}",
          status.error_message(),
          static_cast<int>(status.error_code()),
          sql);
    case grpc::StatusCode::RESOURCE_EXHAUSTED:
      result.errorCode =
          exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported;
      break;
    default:
      result.errorCode = classifySparkError(status);
  }
  return result;
}

void SparkQueryRunner::setSessionConfigs() {
  ConfigRequest request;
  request.set_session_id(sessionId_);
  *request.mutable_user_context() = userContext();
  auto* setOperation = request.mutable_operation()->mutable_set();
  for (const auto& [key, value] : sessionConfigs_) {
    auto* pair = setOperation->add_pairs();
    pair->set_key(key);
    pair->set_value(value);
  }

  grpc::ClientContext clientContext;
  clientContext.set_deadline(deadlineAfter(queryTimeout_));
  ConfigResponse response;
  const grpc::Status status = stub_->Config(&clientContext, request, &response);
  VELOX_CHECK(
      status.ok(),
      "Failed to set Spark session configs: {}. gRPC status code: {}",
      status.error_message(),
      static_cast<int>(status.error_code()));
  sessionStarted_ = true;
}

std::string SparkQueryRunner::generateUUID() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<> dis(0, 15);
  std::stringstream ss;
  ss << std::hex;
  for (int i = 0; i < 32; i++) {
    ss << "0123456789abcdef"[dis(gen)];
    if (i == 7 || i == 11 || i == 15 || i == 19)
      ss << "-";
  }
  return ss.str();
}

namespace {

// Returns an error if 'schema' has a type that cannot be imported from Arrow,
// e.g. a day-time interval.
Status checkImportable(const arrow::Schema& schema) {
  ArrowSchema arrowSchema;
  const auto status = arrow::ExportSchema(schema, &arrowSchema);
  VELOX_CHECK(status.ok(), "Failed to export schema: {}.", status.ToString());
  SCOPE_EXIT {
    arrowSchema.release(&arrowSchema);
  };
  try {
    importFromArrow(arrowSchema);
  } catch (const VeloxUserError& e) {
    return Status::UserError("{}", e.message());
  }
  return Status::OK();
}

} // namespace

Expected<std::vector<RowVectorPtr>> SparkQueryRunner::readArrowData(
    std::string data) {
  auto bufferReader = std::make_shared<arrow::io::BufferReader>(
      arrow::Buffer::FromString(std::move(data)));
  arrow::Result<std::shared_ptr<arrow::ipc::RecordBatchReader>> result =
      arrow::ipc::RecordBatchStreamReader::Open(bufferReader);
  VELOX_CHECK(
      result.ok(),
      "Failed to open RecordBatchReader: {}.",
      result.status().ToString());

  std::shared_ptr<arrow::ipc::RecordBatchReader> reader = result.ValueUnsafe();
  std::shared_ptr<arrow::Schema> schema = reader->schema();
  VELOX_RETURN_UNEXPECTED_NOT_OK(checkImportable(*schema));

  arrow::Result<std::shared_ptr<arrow::RecordBatch>> batchResult;
  std::vector<RowVectorPtr> results;
  while ((batchResult = reader->Next()).ok() && batchResult.ValueUnsafe()) {
    std::shared_ptr<arrow::RecordBatch> batch = batchResult.ValueUnsafe();
    TestValue::adjust(
        "facebook::velox::functions::sparksql::fuzzer::SparkQueryRunner::readArrowData",
        batch.get());
    // Export the schema for each batch because importFromArrowAsOwner takes
    // ownership of it.
    ArrowSchema arrowSchema;
    auto status = arrow::ExportSchema(*schema, &arrowSchema);
    VELOX_CHECK(status.ok(), "Failed to export schema: {}.", status.ToString());
    ArrowArray arrowArray;
    status = ExportRecordBatch(*batch, &arrowArray);
    VELOX_CHECK(status.ok(), "Failed to export array: {}.", status.ToString());
    auto rv = std::dynamic_pointer_cast<RowVector>(
        importFromArrowAsOwner(arrowSchema, arrowArray, pool()));
    auto copy =
        BaseVector::create<RowVector>(rv->type(), rv->size(), copyPool_.get());
    copy->copy(rv.get(), 0, 0, rv->size());
    results.push_back(copy);
  }
  VELOX_CHECK(
      batchResult.ok(),
      "Failed to read batch: {}.",
      batchResult.status().ToString());
  return results;
}
} // namespace facebook::velox::functions::sparksql::fuzzer
