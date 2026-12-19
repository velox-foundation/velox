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

#include "velox/functions/sparksql/Arithmetic.h"

#include <fast_float/fast_float.h>
#include <fmt/format.h>
#include <array>
#include <system_error>

#include "velox/functions/sparksql/JavaFloatingDecimal.h"

namespace facebook::velox::functions::sparksql::detail {

namespace {

template <typename T>
T decimalCoefficientToFloatingPoint(uint64_t coefficient, int32_t scale) {
  if (coefficient == 0 || scale == 0) {
    return static_cast<T>(coefficient);
  }

  // Exact operands let one multiply or divide round directly to T.
  constexpr int32_t kMaxExactScale = std::is_same_v<T, float> ? 10 : 22;
  constexpr uint64_t kMaxExactCoefficient = uint64_t{1}
      << std::numeric_limits<T>::digits;
  if (scale >= -kMaxExactScale && scale <= kMaxExactScale &&
      coefficient <= kMaxExactCoefficient) {
    const T factor =
        static_cast<T>(DecimalArithmetic::kPowersOfTen[std::abs(scale)]);
    const auto exactCoefficient = static_cast<T>(coefficient);
    return scale < 0 ? exactCoefficient * factor : exactCoefficient / factor;
  }

  std::array<char, 32> buffer;
  const auto* end = fmt::format_to(
      buffer.data(), "{}e{}", coefficient, -static_cast<int64_t>(scale));
  T rounded = std::numeric_limits<T>::quiet_NaN();
  const auto [parsedEnd, error] =
      fast_float::from_chars(buffer.data(), end, rounded);
  VELOX_CHECK_EQ(parsedEnd - buffer.data(), end - buffer.data());
  VELOX_CHECK(
      error == std::errc{} ||
          (error == std::errc::result_out_of_range &&
           (std::isinf(rounded) || rounded == 0)),
      "Failed to parse rounded floating-point value: {}",
      static_cast<int>(error));
  return rounded;
}

} // namespace

float roundRealCoefficient(double coefficient, int32_t scale) {
  // The near-half guard bounds the magnitude of this coefficient to 2^50.
  return std::copysign(
      decimalCoefficientToFloatingPoint<float>(
          static_cast<uint64_t>(std::abs(coefficient)), scale),
      static_cast<float>(coefficient));
}

template <typename T>
T roundJavaDecimal(T value, int32_t scale) {
  const double magnitude = std::abs(static_cast<double>(value));
  if (magnitude == 0) {
    return 0;
  }

  const auto decimal = toJavaDecimalDigits(magnitude);
  const int64_t retained =
      static_cast<int64_t>(decimal.decimalExponent) + scale;
  if (retained >= decimal.size) {
    return value;
  }
  if (retained < 0) {
    return 0;
  }

  // Java's conversion produces at most 19 digits, so the retained prefix and
  // a possible carry fit in uint64_t.
  uint64_t coefficient{0};
  for (int i = 0; i < retained; ++i) {
    coefficient = coefficient * 10 + (decimal.digits[i] - '0');
  }
  if (decimal.digits[retained] >= '5') {
    ++coefficient;
  }

  return std::copysign(
      decimalCoefficientToFloatingPoint<T>(coefficient, scale), value);
}

template float roundJavaDecimal(float, int32_t);
template double roundJavaDecimal(double, int32_t);

} // namespace facebook::velox::functions::sparksql::detail
