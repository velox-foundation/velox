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

#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"

namespace facebook::velox::functions::sparksql {
namespace {

TEST(DateTimePatternTest, weekBasedLetters) {
  for (const auto& [pattern, letter] :
       std::vector<std::pair<std::string_view, char>>{
           {"YYYY", 'Y'},
           {"yyyy-MM W", 'W'},
           {"yyyy ww", 'w'},
           {"u", 'u'},
           {"e", 'e'},
           {"c", 'c'},
       }) {
    SCOPED_TRACE(pattern);
    const auto message = fmt::format(
        "Week-based datetime pattern letter is not supported: {}", letter);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/true), message);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/false), message);
  }
}

TEST(DateTimePatternTest, unsupportedLetters) {
  for (const auto letter : {'A', 'B', 'n', 'N', 'p'}) {
    const auto pattern = fmt::format("yyyy {}", letter);
    SCOPED_TRACE(pattern);
    const auto message =
        fmt::format("Datetime pattern letter is not supported: {}", letter);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/true), message);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/false), message);
  }

  // Week-based letters are checked first.
  VELOX_ASSERT_USER_THROW(
      validateDateTimePattern("A Y", /*isParsing=*/false),
      "Week-based datetime pattern letter is not supported: Y");
}

TEST(DateTimePatternTest, parsingOnlyLetters) {
  for (const auto letter : {'E', 'F', 'q', 'Q'}) {
    const auto pattern = fmt::format("yyyy {}", letter);
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/true),
        fmt::format(
            "Datetime pattern letter is not supported for parsing: {}",
            letter));
    validateDateTimePattern(pattern, /*isParsing=*/false);
  }
}

TEST(DateTimePatternTest, tooManyLetters) {
  for (const auto* pattern :
       {"GGGGG", "MMMMM", "LLLLL", "EEEEE", "QQQQQ", "qqqqq", "yyyyyyy"}) {
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(
            fmt::format("{}-dd", pattern), /*isParsing=*/false),
        fmt::format("Too many letters in datetime pattern: {}", pattern));
  }

  validateDateTimePattern("GGGG MMMM LLLL EEEE QQQQ qqqq", /*isParsing=*/false);
  validateDateTimePattern("yyyyyy-MM-dd", /*isParsing=*/true);
}

TEST(DateTimePatternTest, letterCounts) {
  for (const auto& [letter, maxCount] : std::vector<std::pair<char, size_t>>{
           {'d', 2},
           {'h', 2},
           {'H', 2},
           {'k', 2},
           {'K', 2},
           {'m', 2},
           {'s', 2},
           {'D', 3},
           {'a', 1},
           {'z', 4},
           {'Z', 5},
           {'S', 9},
       }) {
    const std::string allowed(maxCount, letter);
    const std::string tooMany(maxCount + 1, letter);
    SCOPED_TRACE(tooMany);
    for (const auto isParsing : {true, false}) {
      validateDateTimePattern(allowed, isParsing);
      VELOX_ASSERT_USER_THROW_CODE(
          validateDateTimePattern(tooMany, isParsing),
          spark_error_code::
              kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
          fmt::format("Too many letters in datetime pattern: {}", tooMany));
    }
  }

  VELOX_ASSERT_USER_THROW_CODE(
      validateDateTimePattern("yyyy-MM-ddd", /*isParsing=*/true),
      spark_error_code::
          kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
      "Too many letters in datetime pattern: ddd");

  // A quote splits a run of letters.
  validateDateTimePattern("dd''d", /*isParsing=*/false);
  validateDateTimePattern("dd'd'd", /*isParsing=*/false);

  // java.time checks the pattern from left to right.
  VELOX_ASSERT_USER_THROW(
      validateDateTimePattern("ddd#", /*isParsing=*/false),
      "Too many letters in datetime pattern: ddd");
  VELOX_ASSERT_USER_THROW(
      validateDateTimePattern("#ddd", /*isParsing=*/false),
      "Datetime pattern contains reserved character: #");
}

TEST(DateTimePatternTest, errorCode) {
  // The code depends on whether java.text.SimpleDateFormat accepts the whole
  // pattern.
  for (const auto* pattern : {"ddd C", "ddd O", "ddd'"}) {
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/false),
        spark_error_code::kInvalidDatetimePatternWithSuggestion,
        "Too many letters in datetime pattern: ddd");
  }
  VELOX_ASSERT_USER_THROW_CODE(
      validateDateTimePattern("ddd 'C'", /*isParsing=*/false),
      spark_error_code::
          kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
      "Too many letters in datetime pattern: ddd");
  VELOX_ASSERT_USER_THROW_CODE(
      validateDateTimePattern("yyyy] O", /*isParsing=*/false),
      spark_error_code::kInvalidDatetimePatternWithSuggestion,
      "Datetime pattern contains ']' without previous '['");
}

TEST(DateTimePatternTest, zoneOffsetLetter) {
  for (const auto* pattern : {"x", "yyyy-MM-dd xxxxx"}) {
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/false),
        "Datetime pattern letter is not supported: x");
  }
  VELOX_ASSERT_USER_THROW_CODE(
      validateDateTimePattern("xxxxxx", /*isParsing=*/false),
      spark_error_code::kInvalidDatetimePatternWithSuggestion,
      "Too many letters in datetime pattern: xxxxxx");
  validateDateTimePattern("yyyy 'x'", /*isParsing=*/false);
}

TEST(DateTimePatternTest, quotedText) {
  for (const auto isParsing : {true, false}) {
    SCOPED_TRACE(isParsing);
    validateDateTimePattern("'Y'yyyy", isParsing);
    validateDateTimePattern("yyyy'Week'", isParsing);
    validateDateTimePattern("yyyy-MM-dd 'at' HH:mm", isParsing);
    // A quote splits a run of letters.
    validateDateTimePattern("GG''GGG", isParsing);
    // Text after an unclosed quote is quoted.
    validateDateTimePattern("yyyy'Week", isParsing);
    // An escaped quote leaves the following letter unquoted.
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern("yyyy''w", isParsing),
        "Week-based datetime pattern letter is not supported: w");
  }
}

TEST(DateTimePatternTest, reservedCharacters) {
  for (const auto character : {'#', '{', '}'}) {
    const auto pattern = fmt::format("yyyy{}", character);
    SCOPED_TRACE(pattern);
    const auto message = fmt::format(
        "Datetime pattern contains reserved character: {}", character);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/true),
        spark_error_code::
            kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
        message);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/false),
        spark_error_code::
            kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
        message);
    validateDateTimePattern(
        fmt::format("yyyy'{}'", character), /*isParsing=*/true);
  }

  // Spark's letter checks run first.
  VELOX_ASSERT_USER_THROW(
      validateDateTimePattern("#e", /*isParsing=*/false),
      "Week-based datetime pattern letter is not supported: e");
}

TEST(DateTimePatternTest, optionalSections) {
  for (const auto* pattern : {"[yyyy]", "yyyy[-MM]", "[yyyy", "yyyy''["}) {
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW(
        validateDateTimePattern(pattern, /*isParsing=*/true),
        "Optional sections in datetime patterns are not supported");
  }

  for (const auto* pattern : {"yyyy]", "'['yyyy]", "yyyy][MM"}) {
    SCOPED_TRACE(pattern);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/false),
        spark_error_code::
            kInconsistentBehaviorCrossVersionDatetimePatternRecognition,
        "Datetime pattern contains ']' without previous '['");
  }

  validateDateTimePattern("yyyy'['MM']'", /*isParsing=*/true);
}

TEST(DateTimePatternTest, unrecognizedLetters) {
  for (const auto letter :
       {'b',
        'C',
        'f',
        'i',
        'I',
        'j',
        'J',
        'l',
        'o',
        'P',
        'r',
        'R',
        't',
        'T',
        'U'}) {
    const auto pattern = fmt::format("yyyy {}", letter);
    SCOPED_TRACE(pattern);
    const auto message =
        fmt::format("Unrecognized datetime pattern letter: {}", letter);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/true),
        spark_error_code::kInvalidDatetimePatternWithSuggestion,
        message);
    VELOX_ASSERT_USER_THROW_CODE(
        validateDateTimePattern(pattern, /*isParsing=*/false),
        spark_error_code::kInvalidDatetimePatternWithSuggestion,
        message);
    validateDateTimePattern(
        fmt::format("yyyy '{}'", letter), /*isParsing=*/false);
  }

  validateDateTimePattern(
      "G y D M L d Q q E F a h K k H m s S VV v z O X Z g",
      /*isParsing=*/false);

  // Spark's letter checks run first.
  VELOX_ASSERT_USER_THROW(
      validateDateTimePattern("C A", /*isParsing=*/false),
      "Datetime pattern letter is not supported: A");
}

} // namespace
} // namespace facebook::velox::functions::sparksql
