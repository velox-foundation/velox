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

#include <string_view>

#include "grpc++/support/status.h" // @manual
#include "velox/exec/fuzzer/ReferenceQueryRunner.h"

namespace facebook::velox::functions::sparksql::fuzzer {

/// Returns how to report a Spark query that failed with 'status', based on the
/// Java exception class, its superclasses, the error condition and the SQLSTATE
/// that Spark Connect reports in the status details. The condition is taken
/// from the start of the status message if the details lack it.
///
/// Returns kReferenceQueryUnsupported for the errors that mean Spark cannot run
/// the query, not that the query fails on the data: analysis errors
/// (AnalysisException, including legacy errors without a SQLSTATE, and
/// SQLSTATE class 42), unsupported features (class 0A), resource limits
/// (classes 53 and 54), internal errors (class XX) and fatal JVM errors, e.g.
/// OutOfMemoryError. Returns kReferenceQueryFail for the other errors, e.g.
/// DIVIDE_BY_ZERO, and for the errors that Spark raises for datetime patterns
/// and LIKE escapes while evaluating expressions, although their SQLSTATEs are
/// in class 42.
///
/// Throws if Spark failed to parse the query, which means the SQL generated
/// from the Velox plan is invalid, and for the errors that make every query
/// fail: Spark cannot find the input files (PATH_NOT_FOUND), e.g. because it
/// runs on another host, and the SparkContext is stopped or shut down. The
/// exception has 'sql', the query that failed, since Spark truncates its error
/// messages, including the query that parse errors show, to 2048 characters.
///
/// Fatal JVM errors, SparkOutOfMemoryError and internal errors of Spark tasks,
/// and a stopped SparkContext, are recognized by the exception classes, the
/// conditions and the messages that Spark reports for them, not by text
/// anywhere in the message, so that a data error whose message contains user
/// text, e.g. from raise_error, is not mistaken for one. For the same reason,
/// the SQLSTATE is not taken from the message, which can contain SQLSTATE text
/// from input values, e.g. an invalid regular expression.
exec::test::ReferenceQueryErrorCode classifySparkError(
    const grpc::Status& status,
    std::string_view sql);

} // namespace facebook::velox::functions::sparksql::fuzzer
