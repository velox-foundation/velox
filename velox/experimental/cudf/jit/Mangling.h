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

#include <cudf/wrappers/timestamps.hpp>

#include <cstdint>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox::jit {

// Canonical export tokens, independent of compiler mangling and typedefs.
template <typename T>
constexpr std::string_view typeName() = delete;

#define VELOX_CUDF_TYPE_NAME(T, token)       \
  template <>                                \
  constexpr std::string_view typeName<T>() { \
    return #token;                           \
  }

VELOX_CUDF_TYPE_NAME(bool, bool)

VELOX_CUDF_TYPE_NAME(int8_t, int8_t)
VELOX_CUDF_TYPE_NAME(int16_t, int16_t)
VELOX_CUDF_TYPE_NAME(int32_t, int32_t)
VELOX_CUDF_TYPE_NAME(int64_t, int64_t)
VELOX_CUDF_TYPE_NAME(__int128_t, __int128_t)
VELOX_CUDF_TYPE_NAME(uint8_t, uint8_t)
VELOX_CUDF_TYPE_NAME(uint16_t, uint16_t)
VELOX_CUDF_TYPE_NAME(uint32_t, uint32_t)
VELOX_CUDF_TYPE_NAME(uint64_t, uint64_t)

VELOX_CUDF_TYPE_NAME(float, float32_t)
VELOX_CUDF_TYPE_NAME(double, float64_t)

VELOX_CUDF_TYPE_NAME(cudf::timestamp_D, timestamp_D)
VELOX_CUDF_TYPE_NAME(cudf::timestamp_s, timestamp_s)
VELOX_CUDF_TYPE_NAME(cudf::timestamp_ms, timestamp_ms)
VELOX_CUDF_TYPE_NAME(cudf::timestamp_us, timestamp_us)
VELOX_CUDF_TYPE_NAME(cudf::timestamp_ns, timestamp_ns)

#undef VELOX_CUDF_TYPE_NAME

// Cache by both prefix and types to keep function families distinct.
template <size_t N>
struct SymbolPrefix {
  char value[N];
  constexpr SymbolPrefix(const char (&text)[N]) {
    for (size_t i = 0; i < N; ++i) {
      value[i] = text[i];
    }
  }
};

template <SymbolPrefix Prefix, typename... Types>
const char* symbol() {
  static const std::string name = [] {
    std::string result{Prefix.value};
    ((result.append("_").append(typeName<Types>())), ...);
    return result;
  }();
  return name.c_str();
}

template <typename Operation>
const char* symbol(const Operation&) {
  return Operation::cudfSymbol();
}

} // namespace facebook::velox::cudf_velox::jit

// Static metadata leaves the operation's device context layout unchanged.
#define VELOX_CUDF_SYMBOL(Operation, ...)           \
  static const char* cudfSymbol() {                 \
    return ::facebook::velox::cudf_velox::jit::     \
        symbol<"velox_" #Operation, __VA_ARGS__>(); \
  }
