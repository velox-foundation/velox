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
#include <optional>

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

bool contains(std::string_view letters, char letter) {
  return letters.find(letter) != std::string_view::npos;
}

bool isAsciiLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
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
    case 'Z':
      return 5;
    case 'S':
      return 9;
    default:
      return std::nullopt;
  }
}

// Applies the checks of java.time.format.DateTimeFormatterBuilder, which Spark
// uses to build the formatter, to one unquoted section, from left to right as
// java.time does. Also rejects '[', since Velox does not support optional
// sections.
void validateFormatterSyntax(std::string_view text) {
  size_t i{0};
  while (i < text.size()) {
    const auto c = text[i];
    if (isAsciiLetter(c)) {
      if (!contains(kRecognizedLetters, c)) {
        SPARK_USER_FAIL(
            kInvalidDatetimePatternWithSuggestion,
            "Unrecognized datetime pattern letter: {}",
            c);
      }
      const auto letters = text.substr(i, text.find_first_not_of(c, i) - i);
      const auto maxCount = maxLetterCount(c);
      if (maxCount.has_value() && letters.size() > maxCount.value()) {
        SPARK_USER_FAIL(
            kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
            "Too many letters in datetime pattern: {}",
            letters);
      }
      i += letters.size();
      continue;
    }
    if (contains(kReservedCharacters, c)) {
      SPARK_USER_FAIL(
          kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
          "Datetime pattern contains reserved character: {}",
          c);
    }
    if (c == '[') {
      VELOX_USER_FAIL(
          "Optional sections in datetime patterns are not supported");
    }
    // An unquoted '[' fails above, so no optional section is ever open here.
    if (c == ']') {
      SPARK_USER_FAIL(
          kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
          "Datetime pattern contains ']' without previous '['");
    }
    ++i;
  }
}

} // namespace

void validateDateTimePattern(std::string_view pattern, bool isParsing) {
  forEachUnquotedSection(pattern, [&](std::string_view text) {
    validateLetters(text, isParsing);
  });
  // Spark applies its letter checks before it builds the java.time formatter,
  // which then rejects the pattern if the syntax is invalid.
  forEachUnquotedSection(pattern, validateFormatterSyntax);
}

} // namespace facebook::velox::functions::sparksql
