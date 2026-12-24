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

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/fuzzer/tests/SparkErrorStatus.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

using exec::test::ReferenceQueryErrorCode;
using namespace std::string_literals;

// The class hierarchy that Spark Connect reports for AnalysisException.
constexpr const char* kAnalysisExceptionClasses =
    R"(["org.apache.spark.sql.AnalysisException","java.lang.Exception",)"
    R"("java.lang.Throwable","java.lang.Object"])";

// The class hierarchy that Spark Connect reports for ParseException, which
// extends AnalysisException.
constexpr const char* kParseExceptionClasses =
    R"(["org.apache.spark.sql.catalyst.parser.ParseException",)"
    R"("org.apache.spark.sql.AnalysisException","java.lang.Exception",)"
    R"("java.lang.Throwable","java.lang.Object"])";

TEST(SparkErrorClassifierTest, errorCode) {
  static constexpr auto kUnsupported =
      ReferenceQueryErrorCode::kReferenceQueryUnsupported;
  static constexpr auto kFail = ReferenceQueryErrorCode::kReferenceQueryFail;

  struct TestCase {
    std::string description;
    grpc::Status status;
    ReferenceQueryErrorCode expected;
  };
  const std::vector<TestCase> testCases{
      {"SQLSTATE class 42",
       makeSparkError(
           "[UNRESOLVED_ROUTINE] ... SQLSTATE: 42883",
           "42883",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"Message truncated before the SQLSTATE",
       makeSparkError(
           "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] ...",
           "42K09",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"SQLSTATE class 0A",
       makeSparkError(
           "[UNSUPPORTED_FEATURE] ...",
           "0A000",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"SQLSTATE class 53",
       makeSparkError(
           "[UNABLE_TO_ACQUIRE_MEMORY] Unable to acquire 1024 bytes of memory, "
           "got 0. SQLSTATE: 53200",
           "53200",
           "org.apache.spark.memory.SparkOutOfMemoryError",
           "",
           ""),
       kUnsupported},
      {"SQLSTATE class 54",
       makeSparkError(
           "[COLLECTION_SIZE_LIMIT_EXCEEDED] ...",
           "54000",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"SQLSTATE class XX",
       makeSparkError(
           "[INTERNAL_ERROR] ...",
           "XX000",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"Division by zero",
       makeSparkError(
           "[DIVIDE_BY_ZERO] ...",
           "22012",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      {"Error raised by raise_error",
       makeSparkError(
           "[USER_RAISED_EXCEPTION] ...",
           "P0001",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      // Spark raises errors for datetime patterns while evaluating
      // expressions, although their SQLSTATE is in class 42.
      {"Datetime pattern error",
       makeSparkError(
           "[INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN] "
           "...",
           "42K0B",
           "org.apache.spark.SparkUpgradeException",
           "",
           "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN"),
       kFail},
      // Spark leaves the condition out of the details if the message
      // parameters are too large.
      {"Datetime pattern error whose details lack the condition",
       makeSparkError(
           "[INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION]"
           " ... SQLSTATE: 42K0B",
           "42K0B",
           "org.apache.spark.SparkUpgradeException",
           "",
           ""),
       kFail},
      {"Datetime pattern error whose message lacks the condition",
       makeSparkError(
           "...",
           "42K0B",
           "org.apache.spark.SparkUpgradeException",
           "",
           "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN"),
       kFail},
      // Messages show input values, which can contain SQLSTATE text.
      {"SQLSTATE in a parameter value without details",
       grpc::Status(
           grpc::StatusCode::INTERNAL,
           "[INVALID_PARAMETER_VALUE.PATTERN] The value of parameter(s) "
           "`regexp` in `regexp_extract` is invalid: '*SQLSTATE: 42000'. "
           "SQLSTATE: 22023"),
       kFail},
      {"Division by zero without details",
       grpc::Status(
           grpc::StatusCode::INTERNAL, "[DIVIDE_BY_ZERO] ... SQLSTATE: 22012"),
       kFail},
      {"Java exception without details",
       grpc::Status(
           grpc::StatusCode::INTERNAL, "java.lang.ArithmeticException"),
       kFail},
      {"Details take precedence over the message",
       makeSparkError(
           "[UNRESOLVED_ROUTINE] ... SQLSTATE: 42883",
           "22012",
           "org.apache.spark.SparkArithmeticException",
           "",
           "DIVIDE_BY_ZERO"),
       kFail},
      {"Malformed details",
       grpc::Status(
           grpc::StatusCode::INTERNAL,
           "[UNRESOLVED_ROUTINE] ... SQLSTATE: 42883",
           "\xff\xff\xff"s),
       kFail},
      {"Details other than ErrorInfo",
       makeStatus(
           grpc::StatusCode::INTERNAL,
           "[DIVIDE_BY_ZERO] ... SQLSTATE: 22012",
           "type.googleapis.com/google.rpc.DebugInfo",
           makeErrorInfo("42883", "org.apache.spark.SparkException", "", "")),
       kFail},
      {"Legacy analysis error, which has no SQLSTATE",
       makeSparkError(
           "Window function row_number() requires window to be ordered, ...",
           "",
           "org.apache.spark.sql.catalyst.ExtendedAnalysisException",
           R"(["org.apache.spark.sql.catalyst.ExtendedAnalysisException",)"
           R"("org.apache.spark.sql.AnalysisException","java.lang.Exception",)"
           R"("java.lang.Throwable","java.lang.Object"])",
           "_LEGACY_ERROR_TEMP_1037"),
       kUnsupported},
      {"Error other than PARSE_SYNTAX_ERROR with SQLSTATE 42601",
       makeSparkError(
           "[INVALID_FORMAT.UNEXPECTED_TOKEN] The format is invalid: 'X9'. ...",
           "42601",
           "org.apache.spark.sql.AnalysisException",
           "",
           "INVALID_FORMAT.UNEXPECTED_TOKEN"),
       kUnsupported},
      // Spark raises analysis errors for escape characters in LIKE patterns
      // while evaluating expressions.
      {"Escape character in the middle of a LIKE pattern",
       makeSparkError(
           "[INVALID_FORMAT.ESC_IN_THE_MIDDLE] The format is invalid: 'a\\b'. "
           "... SQLSTATE: 42601",
           "42601",
           "org.apache.spark.sql.AnalysisException",
           kAnalysisExceptionClasses,
           "INVALID_FORMAT.ESC_IN_THE_MIDDLE"),
       kFail},
      {"Escape character at the end of a LIKE pattern",
       makeSparkError(
           "[INVALID_FORMAT.ESC_AT_THE_END] The format is invalid: 'a\\'. ... "
           "SQLSTATE: 42601",
           "42601",
           "org.apache.spark.sql.AnalysisException",
           kAnalysisExceptionClasses,
           "INVALID_FORMAT.ESC_AT_THE_END"),
       kFail},
      {"Spark executor ran out of memory",
       makeSparkError(
           "Job aborted due to stage failure: Task 3 in stage 0.0 failed 1 "
           "times, most recent failure: Lost task 3.0 in stage 0.0 (TID 3) "
           "(10.0.0.1 executor 0): java.lang.OutOfMemoryError: Java heap space",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"Spark executor ran out of stack",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 1.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 1.0 (TID 4) "
           "(10.0.0.1 executor 0): java.lang.StackOverflowError",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"Spark executor exited",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 2.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 2.0 (TID 5) "
           "(10.0.0.1 executor 1): ExecutorLostFailure (executor 1 exited "
           "caused by one of the running tasks) Reason: Command exited with "
           "code 52",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      // DAGScheduler reports SparkOutOfMemoryError and internal errors of tasks
      // without their SQLSTATEs.
      {"Spark task could not acquire memory",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 5.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 5.0 (TID 8) "
           "(10.0.0.1 executor 0): "
           "org.apache.spark.memory.SparkOutOfMemoryError: "
           "[UNABLE_TO_ACQUIRE_MEMORY] Unable to acquire 65536 bytes of "
           "memory, got 0. SQLSTATE: 53200",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      {"Internal error in a Spark task",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 6.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 6.0 (TID 9) "
           "(10.0.0.1 executor 0): org.apache.spark.SparkException: "
           "[INTERNAL_ERROR] Cannot evaluate expression: ... SQLSTATE: XX000",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kUnsupported},
      // Data errors whose messages contain user text, e.g. from raise_error or
      // from a regular expression pattern, that looks like the errors above.
      {"raise_error('java.lang.OutOfMemoryError')",
       makeSparkError(
           "[USER_RAISED_EXCEPTION] java.lang.OutOfMemoryError SQLSTATE: P0001",
           "P0001",
           "org.apache.spark.SparkRuntimeException",
           "",
           "USER_RAISED_EXCEPTION"),
       kFail},
      {"raise_error('stopped SparkContext')",
       makeSparkError(
           "[USER_RAISED_EXCEPTION] stopped SparkContext SQLSTATE: P0001",
           "P0001",
           "org.apache.spark.SparkRuntimeException",
           "",
           "USER_RAISED_EXCEPTION"),
       kFail},
      {"Task error with java.lang.OutOfMemoryError in its message",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 3.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 3.0 (TID 6) "
           "(10.0.0.1 executor 0): java.util.regex.PatternSyntaxException: "
           "Dangling meta character '*' near index 0\n"
           "*java.lang.OutOfMemoryError\n^",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      {"Task error with stopped SparkContext in its message",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 4.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 4.0 (TID 7) "
           "(10.0.0.1 executor 0): java.util.regex.PatternSyntaxException: "
           "Dangling meta character '*' near index 0\n*stopped SparkContext\n^",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      {"Task error with SQLSTATE in its message",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 7.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 7.0 (TID 10) "
           "(10.0.0.1 executor 0): java.util.regex.PatternSyntaxException: "
           "Dangling meta character '*' near index 0\n*SQLSTATE: 42000\n^",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      {"Task error with a condition at the start of a Java exception message",
       makeSparkError(
           "Job aborted due to stage failure: Task 0 in stage 8.0 failed 1 "
           "times, most recent failure: Lost task 0.0 in stage 8.0 (TID 11) "
           "(10.0.0.1 executor 0): java.lang.IllegalArgumentException: "
           "[INTERNAL_ERROR] ...",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       kFail},
      {"Spark driver ran out of memory",
       grpc::Status(grpc::StatusCode::UNKNOWN, "Java heap space"),
       kUnsupported},
      {"Unknown error with details",
       makeStatus(
           grpc::StatusCode::UNKNOWN,
           "[DIVIDE_BY_ZERO] ... SQLSTATE: 22012",
           "type.googleapis.com/google.rpc.ErrorInfo",
           makeErrorInfo(
               "22012", "org.apache.spark.SparkArithmeticException", "", "")),
       kFail},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.description);
    EXPECT_EQ(
        fuzzer::classifySparkError(testCase.status, "SELECT 1"),
        testCase.expected);
  }
}

TEST(SparkErrorClassifierTest, throws) {
  struct TestCase {
    std::string description;
    grpc::Status status;
    std::string expectedMessage;
  };
  const std::vector<TestCase> testCases{
      {"Parse error",
       makeSparkError(
           "\n[PARSE_SYNTAX_ERROR] Syntax error at or near 'SELEC'.",
           "42601",
           "org.apache.spark.sql.catalyst.parser.ParseException",
           kParseExceptionClasses,
           ""),
       "Spark failed to parse the query: \n[PARSE_SYNTAX_ERROR]"},
      {"Parse error without details",
       grpc::Status(
           grpc::StatusCode::INTERNAL,
           "\n[PARSE_SYNTAX_ERROR] Syntax error at or near 'SELEC'."),
       "Spark failed to parse the query: \n[PARSE_SYNTAX_ERROR]"},
      {"Parse error with another condition",
       makeSparkError(
           "\n[UNCLOSED_BRACKETED_COMMENT] Found an unclosed bracketed "
           "comment. Please, append */ at the end of the comment. "
           "SQLSTATE: 42601",
           "42601",
           "org.apache.spark.sql.catalyst.parser.ParseException",
           kParseExceptionClasses,
           "UNCLOSED_BRACKETED_COMMENT"),
       "Spark failed to parse the query: \n[UNCLOSED_BRACKETED_COMMENT]"},
      {"Input files not found",
       makeSparkError(
           "[PATH_NOT_FOUND] Path does not exist: "
           "file:/tmp/spark_query_runner/t_0. SQLSTATE: 42K03",
           "42K03",
           "org.apache.spark.sql.AnalysisException",
           kAnalysisExceptionClasses,
           "PATH_NOT_FOUND"),
       "Spark Connect server cannot read the input files: [PATH_NOT_FOUND]"},
      {"Stopped SparkContext",
       makeSparkError(
           "Cannot call methods on a stopped SparkContext.",
           "",
           "java.lang.IllegalStateException",
           "",
           ""),
       "Spark Connect server is not usable: Cannot call methods on a "
       "stopped SparkContext."},
      {"SparkContext shut down before a job",
       makeSparkError(
           "SparkContext has been shutdown",
           "",
           "java.lang.IllegalStateException",
           "",
           ""),
       "Spark Connect server is not usable: SparkContext has been shutdown"},
      {"SparkContext shut down during a job",
       makeSparkError(
           "Job 3 cancelled because SparkContext was shut down",
           "",
           "org.apache.spark.SparkException",
           "",
           ""),
       "Spark Connect server is not usable: Job 3 cancelled because "
       "SparkContext was shut down"},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.description);
    VELOX_ASSERT_RUNTIME_THROW(
        fuzzer::classifySparkError(testCase.status, "SELECT 1"),
        testCase.expectedMessage);
  }
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
