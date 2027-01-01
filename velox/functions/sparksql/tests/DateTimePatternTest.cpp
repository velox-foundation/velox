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
#include <string_view>
#include <utility>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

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

} // namespace
} // namespace facebook::velox::functions::sparksql
