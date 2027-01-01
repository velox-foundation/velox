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

#include <algorithm>
#include <array>
#include <optional>
#include <string>

#include "velox/common/base/Exceptions.h"
#include "velox/functions/sparksql/SparkErrors.h"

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

// Letters that java.time.format.DateTimeFormatter recognizes.
constexpr std::string_view kRecognizedLetters{
    "GuyDMLdQqYwWEecFahKkHmsSAnNVvzOXxZpBg"};
constexpr std::string_view kReservedCharacters{"#{}"};
// Letters that java.text.SimpleDateFormat recognizes.
constexpr std::string_view kLegacyRecognizedLetters{"GyYMLwWDdFEuaHkKhmsSzZX"};

bool contains(std::string_view letters, char letter) {
  return letters.find(letter) != std::string_view::npos;
}

bool isAsciiLetter(char character) {
  return (character >= 'a' && character <= 'z') ||
      (character >= 'A' && character <= 'Z');
}

// Calls 'func' with each section of 'pattern' that is outside single quotes.
// Each single quote toggles between unquoted and quoted text, so an escaped
// quote ('') is an empty quoted section. Text after an unclosed quote is
// quoted.
template <typename TFunc>
void forEachUnquotedSection(std::string_view pattern, TFunc&& func) {
  bool quoted{false};
  size_t sectionStart{0};
  for (size_t i = 0; i <= pattern.size(); ++i) {
    if (i == pattern.size() || pattern[i] == '\'') {
      if (!quoted) {
        func(pattern.substr(sectionStart, i - sectionStart));
      }
      quoted = !quoted;
      sectionStart = i + 1;
    }
  }
}

// Applies Spark's own letter checks to one unquoted section. The categories are
// checked in the same order as in Spark.
void validateLetters(std::string_view text, bool isParsing) {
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

// Returns the most consecutive 'letter's that
// java.time.format.DateTimeFormatterBuilder accepts, for the letters whose
// count it limits and Velox supports. Other letters are either unlimited or
// rejected elsewhere.
std::optional<size_t> maxLetterCount(char letter) {
  switch (letter) {
    case 'd':
    case 'h':
    case 'H':
    case 'k':
    case 'K':
    case 'm':
    case 's':
      return 2;
    case 'D':
      return 3;
    case 'a':
      return 1;
    case 'z':
      return 4;
    case 'x':
    case 'Z':
      return 5;
    case 'S':
      return 9;
    default:
      return std::nullopt;
  }
}

// Returns the message of the first error that
// java.time.format.DateTimeFormatterBuilder, which Spark uses to build the
// formatter, raises for one unquoted section. Checks from left to right as
// java.time does. Throws if the section contains '[' or 'x', which Velox does
// not support.
std::optional<std::string> findFormatterError(std::string_view text) {
  size_t i{0};
  while (i < text.size()) {
    const auto character = text[i];
    if (isAsciiLetter(character)) {
      if (!contains(kRecognizedLetters, character)) {
        return fmt::format(
            "Unrecognized datetime pattern letter: {}", character);
      }
      const auto letters =
          text.substr(i, text.find_first_not_of(character, i) - i);
      const auto maxCount = maxLetterCount(character);
      if (maxCount.has_value() && letters.size() > maxCount.value()) {
        return fmt::format("Too many letters in datetime pattern: {}", letters);
      }
      // java.time formats 'x' as the zone offset, and Velox as the week-based
      // year.
      if (character == 'x') {
        VELOX_USER_FAIL("Datetime pattern letter is not supported: x");
      }
      i += letters.size();
      continue;
    }
    if (contains(kReservedCharacters, character)) {
      return fmt::format(
          "Datetime pattern contains reserved character: {}", character);
    }
    if (character == '[') {
      VELOX_USER_FAIL(
          "Optional sections in datetime patterns are not supported");
    }
    // An unquoted '[' fails above, so no optional section is ever open here.
    if (character == ']') {
      return "Datetime pattern contains ']' without previous '['";
    }
    ++i;
  }
  return std::nullopt;
}

// Returns true if java.text.SimpleDateFormat, the legacy formatter of Spark
// 2.4, accepts 'pattern': its quotes are closed and it uses only the letters
// that SimpleDateFormat recognizes outside quotes.
bool isLegacyPattern(std::string_view pattern) {
  if (std::count(pattern.begin(), pattern.end(), '\'') % 2 != 0) {
    return false;
  }
  bool legacy{true};
  forEachUnquotedSection(pattern, [&](std::string_view text) {
    for (const auto character : text) {
      if (isAsciiLetter(character) &&
          !contains(kLegacyRecognizedLetters, character)) {
        legacy = false;
      }
    }
  });
  return legacy;
}

} // namespace

void validateDateTimePattern(std::string_view pattern, bool isParsing) {
  forEachUnquotedSection(pattern, [&](std::string_view text) {
    validateLetters(text, isParsing);
  });

  // Spark applies its letter checks before it builds the java.time formatter.
  std::optional<std::string> error;
  forEachUnquotedSection(pattern, [&](std::string_view text) {
    if (!error.has_value()) {
      error = findFormatterError(text);
    }
  });
  if (!error.has_value()) {
    return;
  }
  // When java.time rejects the pattern, Spark retries it with the legacy
  // formatter and picks the error code by whether that formatter accepts the
  // whole pattern.
  if (isLegacyPattern(pattern)) {
    SPARK_USER_FAIL(
        kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
        "{}",
        error.value());
  }
  SPARK_USER_FAIL(kInvalidDatetimePatternWithSuggestion, "{}", error.value());
}

} // namespace facebook::velox::functions::sparksql
