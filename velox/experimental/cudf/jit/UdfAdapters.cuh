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

#include "velox/experimental/cudf/Status.h"

#include "velox/common/base/Macros.h"

#include <cudf/errc.hpp>
#include <cudf/utilities/evaluation_error.hpp>

#include <boost/preprocessor/seq/fold_left.hpp>
#include <boost/preprocessor/variadic/to_seq.hpp>

#include <initializer_list>
#include <optional>

namespace facebook::velox::cudf_velox::jit {
VELOX_GPU_COMPATIBLE constexpr cudf::errc toCudfError(Status status) {
  return status == Status::kSuccess
      ? cudf::errc::SUCCESS
      : static_cast<cudf::errc>(
            static_cast<int>(cudf::errc::USER_RESERVED_BEGIN) +
            static_cast<int>(status) - 1);
}
static_assert(
    toCudfError(Status::kInvalidState) < cudf::errc::USER_RESERVED_END);

// Leave native cuDF errors and other consumers' reserved codes to their owners.
constexpr std::optional<Status> fromCudfError(cudf::errc error) {
  if (error == cudf::errc::SUCCESS) {
    return Status::kSuccess;
  }
  if (error >= toCudfError(Status::kDivisionByZero) &&
      error <= toCudfError(Status::kInvalidState)) {
    return static_cast<Status>(
        static_cast<int>(error) -
        static_cast<int>(cudf::errc::USER_RESERVED_BEGIN) + 1);
  }
  return std::nullopt;
}
// Call from a catch handler; errors outside the supplied set are rethrown.
inline Status fromCudfException(
    const cudf::evaluation_error& error,
    std::initializer_list<Status> handled) {
  const auto status = fromCudfError(error.error_code());
  for (auto expected : handled) {
    if (status == expected) {
      return expected;
    }
  }
  throw;
}
} // namespace facebook::velox::cudf_velox::jit

// Match jit::symbol's family_type... spelling using canonical type tokens.
#define VELOX_CUDF_APPEND_TYPE_IMPL(prefix, T) prefix##_##T

#define VELOX_CUDF_APPEND_TYPE(s, prefix, T) \
  VELOX_CUDF_APPEND_TYPE_IMPL(prefix, T)

#define VELOX_CUDF_MANGLE(prefix, ...) \
  BOOST_PP_SEQ_FOLD_LEFT(              \
      VELOX_CUDF_APPEND_TYPE, prefix, BOOST_PP_VARIADIC_TO_SEQ(__VA_ARGS__))

// Adapt ordinary CUDA functions to cuDF's ABI.
#define VELOX_CUDF_EXPORT_VOID(symbol, parameters, ...) \
  extern "C" __device__ cudf::errc symbol parameters {  \
    __VA_ARGS__;                                        \
    return cudf::errc::SUCCESS;                         \
  }

#define VELOX_CUDF_EXPORT_VALUE(symbol, parameters, output, ...) \
  VELOX_CUDF_EXPORT_VOID(symbol, parameters, output = (__VA_ARGS__))

#define VELOX_CUDF_EXPORT_STATUS(symbol, parameters, ...)                \
  extern "C" __device__ cudf::errc symbol parameters {                   \
    return ::facebook::velox::cudf_velox::jit::toCudfError(__VA_ARGS__); \
  }
