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

#include "velox/functions/sparksql/fuzzer/tests/SparkErrorStatus.h"

#include <utility>
#include <vector>

#include <google/protobuf/unknown_field_set.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

std::string serialize(const google::protobuf::UnknownFieldSet& fields) {
  std::string serialized;
  VELOX_CHECK(fields.SerializeToString(&serialized));
  return serialized;
}

} // namespace

grpc::Status makeStatus(
    grpc::StatusCode code,
    const std::string& message,
    const std::string& typeUrl,
    const std::string& value) {
  google::protobuf::UnknownFieldSet any;
  any.AddLengthDelimited(1, typeUrl);
  any.AddLengthDelimited(2, value);
  google::protobuf::UnknownFieldSet rpcStatus;
  rpcStatus.AddVarint(1, code);
  rpcStatus.AddLengthDelimited(2, message);
  rpcStatus.AddLengthDelimited(3, serialize(any));
  return grpc::Status(code, message, serialize(rpcStatus));
}

std::string makeErrorInfo(
    const std::string& sqlState,
    const std::string& exceptionClass,
    const std::string& exceptionClasses,
    const std::string& condition) {
  google::protobuf::UnknownFieldSet errorInfo;
  errorInfo.AddLengthDelimited(1, exceptionClass);
  errorInfo.AddLengthDelimited(2, "org.apache.spark");
  for (const auto& [key, value] :
       std::vector<std::pair<std::string, std::string>>{
           {"classes", exceptionClasses},
           {"errorClass", condition},
           {"sqlState", sqlState}}) {
    if (value.empty()) {
      continue;
    }
    google::protobuf::UnknownFieldSet metadataEntry;
    metadataEntry.AddLengthDelimited(1, key);
    metadataEntry.AddLengthDelimited(2, value);
    errorInfo.AddLengthDelimited(3, serialize(metadataEntry));
  }
  return serialize(errorInfo);
}

grpc::Status makeSparkError(
    const std::string& message,
    const std::string& sqlState,
    const std::string& exceptionClass,
    const std::string& exceptionClasses,
    const std::string& condition) {
  return makeStatus(
      grpc::StatusCode::INTERNAL,
      message,
      "type.googleapis.com/google.rpc.ErrorInfo",
      makeErrorInfo(sqlState, exceptionClass, exceptionClasses, condition));
}

} // namespace facebook::velox::functions::sparksql::test
