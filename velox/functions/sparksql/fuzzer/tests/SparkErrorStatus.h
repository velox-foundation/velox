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

#include <string>

#include "grpc++/support/status.h" // @manual

namespace facebook::velox::functions::sparksql::test {

/// Returns a gRPC status with 'code' and 'message'. Its details are a
/// google.rpc.Status with a google.protobuf.Any of 'typeUrl' and 'value'.
grpc::Status makeStatus(
    grpc::StatusCode code,
    const std::string& message,
    const std::string& typeUrl,
    const std::string& value);

/// Returns a serialized google.rpc.ErrorInfo that has the Java exception class
/// as reason, and the exception class hierarchy, condition and SQLSTATE in its
/// metadata. Empty metadata values are not added.
std::string makeErrorInfo(
    const std::string& sqlState,
    const std::string& exceptionClass,
    const std::string& exceptionClasses,
    const std::string& condition);

/// Returns a gRPC status like the ones of Spark Connect errors, whose details
/// have a google.rpc.ErrorInfo.
grpc::Status makeSparkError(
    const std::string& message,
    const std::string& sqlState,
    const std::string& exceptionClass,
    const std::string& exceptionClasses,
    const std::string& condition);

} // namespace facebook::velox::functions::sparksql::test
