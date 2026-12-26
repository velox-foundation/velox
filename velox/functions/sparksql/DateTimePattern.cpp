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

#include "velox/functions/sparksql/DateTimePattern.h"

#include <array>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::functions::sparksql {
namespace {

constexpr std::string_view kWeekBasedLetters{"YWwuec"};
constexpr std::string_view kUnsupportedLetters{"ABnNp"};
constexpr std::string_view kUnsupportedLettersForParsing{"EFqQ"};
constexpr std::array<std::string_view, 7> kTooManyLetters{
    "GGGGG",
    "MMMMM",
    "LLLLL",
    "EEEEE",
    "QQQQQ",
    "qqqqq",
    "yyyyyyy",
};

bool contains(std::string_view letters, char letter) {
  return letters.find(letter) != std::string_view::npos;
}

// Checks one section of the pattern that is outside single quotes. The
// categories are checked in the same order as in Spark.
void validateUnquoted(std::string_view text, bool isParsing) {
  for (const auto letter : text) {
    if (contains(kWeekBasedLetters, letter)) {
      VELOX_USER_FAIL(
          "Week-based datetime pattern letter is not supported: {}", letter);
    }
  }
  for (const auto letter : text) {
    if (contains(kUnsupportedLetters, letter)) {
      VELOX_USER_FAIL("Datetime pattern letter is not supported: {}", letter);
    }
    if (isParsing && contains(kUnsupportedLettersForParsing, letter)) {
      VELOX_USER_FAIL(
          "Datetime pattern letter is not supported for parsing: {}", letter);
    }
  }
  for (const auto letters : kTooManyLetters) {
    if (text.find(letters) != std::string_view::npos) {
      VELOX_USER_FAIL("Too many letters in datetime pattern: {}", letters);
    }
  }
}

} // namespace

void validateDateTimePattern(std::string_view pattern, bool isParsing) {
  // Each single quote toggles between unquoted and quoted text, so an escaped
  // quote ('') is an empty quoted section.
  bool quoted{false};
  size_t sectionStart{0};
  for (size_t i = 0; i <= pattern.size(); ++i) {
    if (i == pattern.size() || pattern[i] == '\'') {
      if (!quoted) {
        validateUnquoted(
            pattern.substr(sectionStart, i - sectionStart), isParsing);
      }
      quoted = !quoted;
      sectionStart = i + 1;
    }
  }
}

} // namespace facebook::velox::functions::sparksql
