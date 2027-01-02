/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include "velox/common/base/Exceptions.h"

#include <initializer_list>
#include <string_view>

namespace facebook::velox::cudf_velox {

struct ErrorMessage {
  Status status;
  std::string_view message;
};

inline void throwMappedError(
    Status status,
    std::initializer_list<ErrorMessage> messages) {
  for (const auto& error : messages) {
    if (status == error.status) {
      VELOX_USER_FAIL("{}", error.message);
    }
  }
}

// Call from a catch handler; preserve unrecognized or unmapped cuDF exceptions.
[[noreturn]] inline void translateCudfException(
    const cudf::evaluation_error& error,
    std::initializer_list<ErrorMessage> messages) {
  for (const auto& message : messages) {
    if (error.error_code() == jit::toCudfError(message.status)) {
      VELOX_USER_FAIL("{}", message.message);
    }
  }
  throw;
}

} // namespace facebook::velox::cudf_velox
