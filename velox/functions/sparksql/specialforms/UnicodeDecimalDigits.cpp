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

#include "velox/functions/sparksql/specialforms/UnicodeDecimalDigits.h"

#include <algorithm>
#include <iterator>

#include <folly/Unicode.h>

#include "velox/functions/lib/string/StringCore.h"

namespace facebook::velox::functions::sparksql {
namespace {

// Returns the decimal value of a Unicode Nd code point in the Basic
// Multilingual Plane, or -1 otherwise.
int unicodeDecimalDigit(char32_t codePoint) {
  constexpr char32_t kDecimalDigitStarts[] = {
      0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6,
      0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x0DE6, 0x0E50, 0x0ED0,
      0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80,
      0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900,
      0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
  };
  const auto* upper = std::upper_bound(
      std::begin(kDecimalDigitStarts),
      std::end(kDecimalDigitStarts),
      codePoint);
  if (upper == std::begin(kDecimalDigitStarts)) {
    return -1;
  }
  const auto zero = *std::prev(upper);
  return codePoint < zero + 10 ? static_cast<int>(codePoint - zero) : -1;
}

} // namespace

bool normalizeUnicodeDecimalDigits(
    std::string_view input,
    std::string& output) {
  if (stringCore::isAscii(input.data(), input.size())) {
    return false;
  }

  output.clear();
  output.reserve(input.size());
  bool converted{false};
  const auto* position = reinterpret_cast<const unsigned char*>(input.data());
  const auto* const end = position + input.size();
  while (position < end) {
    const auto* characterStart = position;
    const auto codePoint = folly::utf8ToCodePoint(position, end, true);
    const auto digit = unicodeDecimalDigit(codePoint);
    if (digit >= 0) {
      output.push_back(static_cast<char>('0' + digit));
      converted = true;
    } else {
      output.append(
          reinterpret_cast<const char*>(characterStart),
          position - characterStart);
    }
  }
  return converted;
}

} // namespace facebook::velox::functions::sparksql
