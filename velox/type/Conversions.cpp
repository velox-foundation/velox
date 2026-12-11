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

#include "velox/type/Conversions.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <string_view>

DEFINE_bool(
    experimental_enable_legacy_cast,
    false,
    "Experimental feature flag for backward compatibility with previous output"
    " format of type conversions used for casting. This is a temporary solution"
    " that aims to facilitate a seamless transition for users who rely on the"
    " legacy behavior and hence can change in the future.");

namespace facebook::velox::util {

namespace {

// Holds a float or double formatted by fmt, or its significant digits, without
// heap allocation.
using FormatBuffer = fmt::basic_memory_buffer<char, 32>;

// Parses 'formatted', a finite non-zero floating-point value formatted by fmt,
// e.g. '-1032205760', '0.0001234' or '1.2e-05'. Stores its significant digits
// without leading and trailing zeros in 'digits' and returns the decimal
// exponent of the first one.
int32_t parseDecimal(std::string_view formatted, FormatBuffer& digits) {
  auto mantissa = formatted;
  int32_t exponent{0};
  if (const auto exponentPosition = mantissa.find('e');
      exponentPosition != std::string_view::npos) {
    auto exponentText = mantissa.substr(exponentPosition + 1);
    if (exponentText.front() == '+') {
      exponentText.remove_prefix(1);
    }
    std::from_chars(
        exponentText.data(),
        exponentText.data() + exponentText.size(),
        exponent);
    mantissa = mantissa.substr(0, exponentPosition);
  }
  if (mantissa.front() == '-') {
    mantissa.remove_prefix(1);
  }

  // Decimal exponent of the first character of 'mantissa'.
  exponent +=
      static_cast<int32_t>(std::min(mantissa.find('.'), mantissa.size())) - 1;
  digits.clear();
  for (const auto character : mantissa) {
    if (character == '.') {
      continue;
    }
    if (digits.size() == 0 && character == '0') {
      --exponent;
      continue;
    }
    digits.push_back(character);
  }
  VELOX_DCHECK_GT(digits.size(), 0, "Value must be non-zero: {}", formatted);
  while (digits[digits.size() - 1] == '0') {
    digits.resize(digits.size() - 1);
  }
  return exponent;
}

template <typename T>
std::string toScientificNotationImpl(T value) {
  // The default format of fmt uses the shortest decimal that rounds to
  // 'value', e.g. '1032205760' or '5e-324'.
  FormatBuffer formatted;
  fmt::format_to(std::back_inserter(formatted), FMT_COMPILE("{}"), value);
  FormatBuffer digits;
  auto exponent = parseDecimal({formatted.data(), formatted.size()}, digits);
  if (digits.size() == 1 && std::fpclassify(value) == FP_SUBNORMAL) {
    // The closest decimal with two digits differs from the shortest one only
    // for subnormal values. Then it is closer to 'value', so it rounds to
    // 'value' as well.
    formatted.clear();
    fmt::format_to(std::back_inserter(formatted), FMT_COMPILE("{:.1e}"), value);
    exponent = parseDecimal({formatted.data(), formatted.size()}, digits);
  }

  FormatBuffer result;
  if (value < 0) {
    result.push_back('-');
  }
  result.push_back(digits[0]);
  result.push_back('.');
  if (digits.size() == 1) {
    result.push_back('0');
  } else {
    result.append(digits.data() + 1, digits.data() + digits.size());
  }
  result.push_back('E');
  fmt::format_to(std::back_inserter(result), FMT_COMPILE("{}"), exponent);
  return std::string(result.data(), result.size());
}

} // namespace

std::string toScientificNotation(float value) {
  return toScientificNotationImpl(value);
}

std::string toScientificNotation(double value) {
  return toScientificNotationImpl(value);
}

} // namespace facebook::velox::util
