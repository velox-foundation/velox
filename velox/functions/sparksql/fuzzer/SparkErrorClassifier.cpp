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

#include "velox/functions/sparksql/fuzzer/SparkErrorClassifier.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <google/protobuf/unknown_field_set.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::functions::sparksql::fuzzer {
namespace {

// Returns the length-delimited fields with field number 'number' in a
// serialized protobuf message.
std::vector<std::string> getLengthDelimitedFields(
    const std::string& message,
    int number) {
  google::protobuf::UnknownFieldSet fields;
  if (!fields.ParseFromString(message)) {
    return {};
  }
  std::vector<std::string> values;
  for (auto i = 0; i < fields.field_count(); ++i) {
    const auto& field = fields.field(i);
    if (field.number() == number &&
        field.type() == google::protobuf::UnknownField::TYPE_LENGTH_DELIMITED) {
      values.push_back(field.length_delimited());
    }
  }
  return values;
}

// Details of an error reported by Spark Connect.
struct SparkError {
  // JSON list with the names of the Java exception class and its superclasses.
  std::string exceptionClasses;
  // Name of the Java exception class.
  std::string exceptionClass;
  // Error condition, e.g. DIVIDE_BY_ZERO or _LEGACY_ERROR_TEMP_1037. Empty for
  // Java exceptions that are not Spark errors.
  std::string condition;
  // SQLSTATE, e.g. 22012, whose first two characters are the class of the
  // error. Empty for legacy errors and Java exceptions that are not Spark
  // errors.
  std::string sqlState;
};

// Returns the condition at the start of 'message', which looks like
// '[<condition>] <description>', or an empty string if there is none.
std::string extractCondition(std::string_view message) {
  const auto begin = message.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos || message[begin] != '[') {
    return "";
  }
  const auto end = message.find(']', begin);
  if (end == std::string_view::npos || end == begin + 1) {
    return "";
  }
  const auto condition = message.substr(begin + 1, end - begin - 1);
  for (const unsigned char character : condition) {
    if (!std::isupper(character) && !std::isdigit(character) &&
        character != '_' && character != '.') {
      return "";
    }
  }
  return std::string(condition);
}

// Returns the details of a failed Spark query. Spark Connect reports them in
// the google.rpc.ErrorInfo in the status details. The details are decoded from
// the wire format since the google.rpc protos are not compiled:
// google.rpc.Status has the details as google.protobuf.Any in field 3, Any has
// the type URL in field 1 and the value in field 2, ErrorInfo has the
// exception class name in field 1 and metadata entries in field 3, and each
// entry has a key in field 1 and a value in field 2. The condition and SQLSTATE
// fall back to the status message, which looks like '[<condition>] ...
// SQLSTATE: <state>' but might be truncated.
SparkError extractSparkError(const grpc::Status& status) {
  SparkError error;
  for (const auto& detail :
       getLengthDelimitedFields(status.error_details(), 3)) {
    const auto typeUrls = getLengthDelimitedFields(detail, 1);
    if (typeUrls.size() != 1 ||
        typeUrls[0] != "type.googleapis.com/google.rpc.ErrorInfo") {
      continue;
    }
    for (const auto& errorInfo : getLengthDelimitedFields(detail, 2)) {
      const auto reasons = getLengthDelimitedFields(errorInfo, 1);
      if (reasons.size() == 1) {
        error.exceptionClass = reasons[0];
      }
      for (const auto& entry : getLengthDelimitedFields(errorInfo, 3)) {
        const auto keys = getLengthDelimitedFields(entry, 1);
        const auto values = getLengthDelimitedFields(entry, 2);
        if (keys.size() != 1 || values.size() != 1) {
          continue;
        }
        if (keys[0] == "classes") {
          error.exceptionClasses = values[0];
        } else if (keys[0] == "errorClass") {
          error.condition = values[0];
        } else if (keys[0] == "sqlState") {
          error.sqlState = values[0];
        }
      }
    }
  }

  const auto& message = status.error_message();
  if (error.condition.empty()) {
    error.condition = extractCondition(message);
  }
  if (error.sqlState.empty()) {
    static constexpr std::string_view kSqlStatePrefix{"SQLSTATE: "};
    static constexpr size_t kSqlStateLength{5};
    const auto pos = message.find(kSqlStatePrefix);
    if (pos != std::string::npos &&
        pos + kSqlStatePrefix.size() + kSqlStateLength <= message.size()) {
      error.sqlState =
          message.substr(pos + kSqlStatePrefix.size(), kSqlStateLength);
    }
  }
  return error;
}

// Returns true if Spark failed because its SparkContext is stopped. Matches
// the exception classes and the messages of SparkContext and DAGScheduler,
// whose exceptions have no condition, so that the text of a data error, e.g.
// raise_error('stopped SparkContext'), cannot match.
bool isStoppedContextError(const SparkError& error, std::string_view message) {
  if (error.exceptionClass == "java.lang.IllegalStateException") {
    return message.starts_with(
               "Cannot call methods on a stopped SparkContext.") ||
        message == "SparkContext has been shutdown";
  }
  if (error.exceptionClass != "org.apache.spark.SparkException") {
    return false;
  }
  // DAGScheduler fails the running jobs with 'Job <id> cancelled because
  // SparkContext was shut down'.
  static constexpr std::string_view kJobPrefix{"Job "};
  static constexpr std::string_view kJobSuffix{
      " cancelled because SparkContext was shut down"};
  if (message.size() <= kJobPrefix.size() + kJobSuffix.size() ||
      !message.starts_with(kJobPrefix) || !message.ends_with(kJobSuffix)) {
    return false;
  }
  const auto jobId = message.substr(
      kJobPrefix.size(),
      message.size() - kJobPrefix.size() - kJobSuffix.size());
  return std::all_of(jobId.begin(), jobId.end(), [](unsigned char character) {
    return std::isdigit(character);
  });
}

// Returns the error of the task that made Spark abort the query, e.g.
// 'java.lang.OutOfMemoryError: Java heap space ...' for 'Job aborted due to
// stage failure: Task 0 in stage 1.0 failed 1 times, most recent failure: Lost
// task 0.0 in stage 1.0 (TID 1) (10.0.0.1 executor 0):
// java.lang.OutOfMemoryError: Java heap space ...'. Returns std::nullopt if
// Spark did not abort the query because of a failed task. DAGScheduler reports
// the failed tasks with SparkException and this message, except for the errors
// with a condition that are meant for users, e.g. DIVIDE_BY_ZERO, which it
// reports as is.
std::optional<std::string_view> extractTaskError(
    const SparkError& error,
    std::string_view message) {
  if (error.exceptionClass != "org.apache.spark.SparkException" ||
      !message.starts_with("Job aborted due to stage failure: ")) {
    return std::nullopt;
  }
  static constexpr std::string_view kLostTask{
      "most recent failure: Lost task "};
  const auto lostTask = message.find(kLostTask);
  if (lostTask == std::string_view::npos) {
    return std::nullopt;
  }
  // The task error follows the host and the executor of the task.
  static constexpr std::string_view kExecutorEnd{"): "};
  const auto executorEnd =
      message.find(kExecutorEnd, lostTask + kLostTask.size());
  if (executorEnd == std::string_view::npos) {
    return std::nullopt;
  }
  return message.substr(executorEnd + kExecutorEnd.size());
}

} // namespace

exec::test::ReferenceQueryErrorCode classifySparkError(
    const grpc::Status& status) {
  const auto& errorMessage = status.error_message();
  const auto error = extractSparkError(status);
  if (error.condition == "PARSE_SYNTAX_ERROR" ||
      error.exceptionClass ==
          "org.apache.spark.sql.catalyst.parser.ParseException") {
    // The SQL generated from the plan is invalid. ParseException extends
    // AnalysisException, so this check must come before the one for analysis
    // errors.
    VELOX_FAIL("Spark failed to parse the query: {}", errorMessage);
  }
  // Spark reads the input from the files that the runner writes, which it
  // cannot find if it runs on another host, so every query would fail.
  if (error.condition == "PATH_NOT_FOUND") {
    VELOX_FAIL(
        "Spark Connect server cannot read the input files: {}", errorMessage);
  }
  // A stopped SparkContext makes all following queries fail.
  if (isStoppedContextError(error, errorMessage)) {
    VELOX_FAIL("Spark Connect server is not usable: {}", errorMessage);
  }

  static constexpr auto kUnsupported =
      exec::test::ReferenceQueryErrorCode::kReferenceQueryUnsupported;
  // Fatal JVM errors in the Spark driver, e.g. OutOfMemoryError, are reported
  // without details.
  if (status.error_code() == grpc::StatusCode::UNKNOWN &&
      status.error_details().empty()) {
    return kUnsupported;
  }
  // Fatal JVM errors in Spark executors, which make the executors exit.
  if (const auto taskError = extractTaskError(error, errorMessage)) {
    for (const auto* fatalError :
         {"java.lang.OutOfMemoryError",
          "java.lang.StackOverflowError",
          "ExecutorLostFailure"}) {
      if (taskError->starts_with(fatalError)) {
        return kUnsupported;
      }
    }
  }
  // Spark raises these errors for datetime patterns and strings, and for
  // escape characters in LIKE patterns, while evaluating expressions, although
  // their SQLSTATEs 42K0B and 42601 are in class 42. The LIKE errors are even
  // analysis errors.
  static const std::unordered_set<std::string> kRuntimeConditions{
      "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION",
      "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN",
      "INCONSISTENT_BEHAVIOR_CROSS_VERSION.PARSE_DATETIME_BY_NEW_PARSER",
      "INVALID_FORMAT.ESC_AT_THE_END",
      "INVALID_FORMAT.ESC_IN_THE_MIDDLE",
  };
  if (kRuntimeConditions.contains(error.condition)) {
    return exec::test::ReferenceQueryErrorCode::kReferenceQueryFail;
  }
  // Analysis errors mean that Spark cannot run the query, e.g. because of an
  // unknown function or unexpected argument types, not that the query fails on
  // the data. Legacy analysis errors have no SQLSTATE.
  if (error.exceptionClasses.find(
          "\"org.apache.spark.sql.AnalysisException\"") != std::string::npos) {
    return kUnsupported;
  }
  // Syntax errors and access rule violations (42), unsupported features (0A),
  // resource limits (53, 54) and internal errors (XX).
  static const std::unordered_set<std::string> kUnsupportedClasses{
      "42", "0A", "53", "54", "XX"};
  if (kUnsupportedClasses.contains(error.sqlState.substr(0, 2))) {
    return kUnsupported;
  }
  return exec::test::ReferenceQueryErrorCode::kReferenceQueryFail;
}

} // namespace facebook::velox::functions::sparksql::fuzzer
