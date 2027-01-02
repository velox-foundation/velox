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
#include <functional>
#include <limits>
#include <optional>
#include <utility>

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/VeloxException.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/lib/Re2Functions.h"
#include "velox/functions/sparksql/RegexFunctions.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql {

using namespace facebook::velox::test;
namespace {

class RegexFunctionsTest : public test::SparkFunctionBaseTest {
 public:
  void SetUp() override {
    SparkFunctionBaseTest::SetUp();
    // For parsing literal integers as INTEGER, not BIGINT,
    // required by regexp_replace because its position argument
    // is INTEGER.
    options_.parseIntegerAsBigint = false;
  }

  std::optional<bool> rlike(
      std::optional<std::string> str,
      std::string pattern) {
    return evaluateOnce<bool>(fmt::format("rlike(c0, '{}')", pattern), str);
  }

  std::optional<std::string> regexp_extract(
      std::optional<std::string> str,
      std::string pattern) {
    return evaluateOnce<std::string>(
        fmt::format("regexp_extract(c0, '{}')", pattern), str);
  }

  std::optional<int32_t> regexpInstr(
      std::optional<std::string> str,
      std::string pattern) {
    return evaluateOnce<int32_t>(
        fmt::format("regexp_instr(c0, '{}')", pattern), std::move(str));
  }

  std::string testRegexpReplace(
      const std::optional<std::string>& input,
      const std::string& pattern,
      const std::string& replace,
      std::optional<int32_t> position = std::nullopt) {
    auto result = [&] {
      if (!position) {
        return evaluateOnce<std::string>(
            fmt::format("regexp_replace(c0, '{}', '{}')", pattern, replace),
            input);
      } else {
        return evaluateOnce<std::string>(
            fmt::format(
                "regexp_replace(c0, '{}', '{}', {})",
                pattern,
                replace,
                position.value()),
            input);
      }
    }();
    return result.has_value() ? result.value() : "";
  }

  std::shared_ptr<facebook::velox::SimpleVector<facebook::velox::StringView>>
  testingRegexpReplaceRows(
      const std::vector<std::string>& input,
      const std::vector<std::string>& pattern,
      const std::vector<std::string>& replace,
      const std::optional<std::vector<int32_t>>& position = std::nullopt,
      int repeatCount = 1) {
    EXPECT_GT(repeatCount, 0);

    // Repeat the inputs to allow for testing very large dataframes.
    std::vector<std::string> repeatedInput = repeatVector(input, repeatCount);
    std::vector<std::string> repeatedPattern =
        repeatVector(pattern, repeatCount);
    std::vector<std::string> repeatedReplace =
        repeatVector(replace, repeatCount);
    std::vector<int32_t> repeatedPosition = position.has_value()
        ? repeatVector(*position, repeatCount)
        : std::vector<int32_t>();

    auto inputStringVector = makeFlatVector<std::string>(repeatedInput);
    auto patternStringVector = makeFlatVector<std::string>(repeatedPattern);
    auto replaceStringVector = makeFlatVector<std::string>(repeatedReplace);
    auto positionIntVector = makeFlatVector<int32_t>(repeatedPosition);

    std::shared_ptr<SimpleVector<StringView>> result;
    if (position) {
      result = evaluate<SimpleVector<StringView>>(
          "regexp_replace(c0, c1, c2, c3)",
          makeRowVector(
              {inputStringVector,
               patternStringVector,
               replaceStringVector,
               positionIntVector}));
    } else {
      result = evaluate<SimpleVector<StringView>>(
          "regexp_replace(c0, c1, c2)",
          makeRowVector(
              {inputStringVector, patternStringVector, replaceStringVector}));
    }
    return result;
  }

  std::shared_ptr<facebook::velox::SimpleVector<facebook::velox::StringView>>
  testingRegexpReplaceConstantPattern(
      const std::vector<std::string>& input,
      const std::string& pattern,
      const std::vector<std::string>& replace,
      const std::optional<std::vector<int32_t>>& position = std::nullopt) {
    auto inputStringVector = makeFlatVector<std::string>(input);
    auto replaceStringVector = makeFlatVector<std::string>(replace);

    std::shared_ptr<SimpleVector<StringView>> result;
    if (position) {
      auto positionIntVector = makeFlatVector<int32_t>(*position);

      result = evaluate<SimpleVector<StringView>>(
          fmt::format("regexp_replace(c0, '{}', c1, c2)", pattern),
          makeRowVector(
              {inputStringVector, replaceStringVector, positionIntVector}));
    } else {
      result = evaluate<SimpleVector<StringView>>(
          fmt::format("regexp_replace(c0, '{}', c1)", pattern),
          makeRowVector({inputStringVector, replaceStringVector}));
    }
    return result;
  }

  template <typename T>
  std::vector<T> repeatVector(const std::vector<T>& vec, int repeatCount) {
    std::vector<T> result(vec.size() * repeatCount);
    for (int i = 0; i < repeatCount; ++i) {
      std::copy(vec.begin(), vec.end(), result.begin() + i * vec.size());
    }
    return result;
  }

  std::shared_ptr<facebook::velox::FlatVector<facebook::velox::StringView>>
  convertOutput(const std::vector<std::string>& output, size_t repeatCount) {
    std::vector<std::optional<facebook::velox::StringView>> repeatedOutput(
        output.size() * repeatCount);

    using StringView = facebook::velox::StringView;

    for (size_t i = 0; i < repeatCount; ++i) {
      for (size_t j = 0; j < output.size(); ++j) {
        repeatedOutput[i * output.size() + j] = !output[j].empty()
            ? std::optional<StringView>(output[j])
            : std::nullopt;
      }
    }

    return makeNullableFlatVector(repeatedOutput);
  }
};

// A list of known incompatibilities with java.util.regex. Most result in an
// error being thrown; some unsupported character class features result in
// different results.
TEST_F(RegexFunctionsTest, javaRegexIncompatibilities) {
  // Unsupported character classes.
  EXPECT_THROW(rlike(" ", "\\h"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\H"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\V"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\uffff"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\e"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\c1"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\G"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\Z"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "\\R"), VeloxUserError);
  // Backreferences not supported.
  EXPECT_THROW(rlike("00", R"((\d)\1)"), VeloxUserError);
  // Possessive quantifiers not supported.
  EXPECT_THROW(rlike(" ", " ?+"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " *+"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " ++"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " {1}+"), VeloxUserError);
  // Possessive quantifiers not supported.
  EXPECT_THROW(rlike(" ", " ?+"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " *+"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " ++"), VeloxUserError);
  EXPECT_THROW(rlike(" ", " {1}+"), VeloxUserError);
  // Lookahead.
  EXPECT_THROW(rlike(" ", "(?= )"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "(?! )"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "(?<= )"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "(?<! )"), VeloxUserError);
  EXPECT_THROW(rlike(" ", "(?<! )"), VeloxUserError);
}

TEST_F(RegexFunctionsTest, allowSimpleConstantRegex) {
  // rlike returns std::optional<bool>; EXPECT_TRUE would check for non-null,
  // not check the result.
  EXPECT_EQ(rlike("a", "a*"), true);
  EXPECT_EQ(rlike("b", "a*"), true);
  EXPECT_EQ(rlike("b", "a+"), false);
  EXPECT_EQ(
      evaluateOnce<bool>("regexp(c0, 'a*')", std::optional<std::string>("a")),
      true);
  EXPECT_EQ(
      evaluateOnce<bool>(
          "regexp_like(c0, 'a*')", std::optional<std::string>("a")),
      true);
  EXPECT_EQ(rlike("a", "^[ab]*$"), true);
  EXPECT_EQ(rlike(std::nullopt, "a*"), std::nullopt);
}

TEST_F(RegexFunctionsTest, blockUnsupportedEdgeCases) {
  // Non-constant pattern.
  EXPECT_THROW(
      evaluateOnce<bool>("rlike('a', c0)", std::optional<std::string>("a*")),
      VeloxUserError);
}

TEST_F(RegexFunctionsTest, regexMatchRegistration) {
  EXPECT_THROW(
      evaluateOnce<std::string>(
          "regexp_extract('a', c0)", std::optional<std::string>("a*")),
      VeloxUserError);
  EXPECT_EQ(regexp_extract("abc", "a."), "ab");
}

TEST_F(RegexFunctionsTest, regexpExtractAllEmptyMatch) {
  // After an empty match, the search resumes at the next character, not inside
  // a multi-byte character. A malformed sequence counts as one character, as
  // Java decodes it into one replacement character. Unlike Spark, the search
  // does not resume between the two UTF-16 code units of an emoji.
  const auto data = makeRowVector({
      makeFlatVector<std::string>({"ΟΣ", "中xx文", "\xE4\xB8x", "😀"}),
      makeFlatVector<std::string>({"(x*)", "(x*)", "(x*)", "(x*)"}),
      makeFlatVector<int32_t>({1, 1, 1, 1}),
  });
  const auto expected = makeArrayVector<std::string>({
      {"", "", ""},
      {"", "xx", "", ""},
      {"", "x", ""},
      {"", ""},
  });
  for (const auto& expression : {
           "regexp_extract_all(c0, '(x*)')",
           "regexp_extract_all(c0, '(x*)', 1)",
           "regexp_extract_all(c0, '(x*)', c2)",
           "regexp_extract_all(c0, c1)",
           "regexp_extract_all(c0, c1, c2)",
       }) {
    SCOPED_TRACE(expression);
    assertEqualVectors(expected, evaluate(expression, data));
  }
}

TEST_F(RegexFunctionsTest, regexpReplaceRegistration) {
  std::string output = "teeheebc";
  auto result = testRegexpReplace("abc", "a", "teehee");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceEmptyString) {
  std::string output = "";
  auto result = testRegexpReplace("", "empty string", "nothing");
  EXPECT_EQ(result, output);
  output = "abc";
  result = testRegexpReplace("", "", "abc");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceSimple) {
  std::string output = "HeLLo WorLd";
  auto result = testRegexpReplace("Hello World", "l", "L");
  EXPECT_EQ(result, output);
}
TEST_F(RegexFunctionsTest, badUTF8) {
  std::string badUTF = "\xF0\x82\x82\xAC";
  std::string badHalf = "\xF0\x82";
  std::string overlongA = "\xC1\x81"; // 'A' should not be encoded like this.
  std::string invalidCodePoint =
      "\xED\xA0\x80"; // Start of the surrogate pair range in UTF-8
  std::string incompleteSequence = "\xC3"; // Missing the continuation byte.
  std::string illegalContinuation =
      "\x80"; // This is a continuation byte without a start.
  std::string unexpectedContinuation =
      "\xE0\x80\x80\x80"; // Too many continuation bytes.

  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({badUTF}, {badHalf}, {"Bad"}), "invalid UTF-8");
  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({overlongA}, {badHalf}, {"Bad"}),
      "invalid UTF-8");
  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({invalidCodePoint}, {badHalf}, {"Bad"}),
      "invalid UTF-8");
  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({incompleteSequence}, {badHalf}, {"Bad"}),
      "invalid UTF-8");
  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({illegalContinuation}, {badHalf}, {"Bad"}),
      "invalid UTF-8");
  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows({unexpectedContinuation}, {badHalf}, {"Bad"}),
      "invalid UTF-8");
}

TEST_F(RegexFunctionsTest, regexpReplaceSimplePosition) {
  std::string output = "Hello WorLd";
  auto result = testRegexpReplace("Hello World", "l", "L", {6});
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceNonAscii) {
  std::string output = "♫ Resume is updated!♫ ";
  auto result = testRegexpReplace("♫ Resume is updated¡♫ ", "¡", "!");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceNonAsciiPositionNoChange) {
  std::string output = "♫ Resume is updated¡♫ Some padding";
  auto result =
      testRegexpReplace("♫ Resume is updated¡♫ Some padding", "¡", "!", {21});
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceNonAsciiPositionWithChange) {
  std::string output = "♫ Resume is updated!♫ Some padding";
  auto result =
      testRegexpReplace("♫ Resume is updated¡♫ Some padding", "¡", "!", {20});
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceMatchSparkSqlTestSimple) {
  std::vector<int32_t> positions = {1, 1, 1};
  const std::vector<std::string> outputVector = {"300", "400", "400-400"};
  auto result = testingRegexpReplaceRows(
      {"100-200", "100-200", "100-200"},
      {"(\\d+)-(\\d+)", "(\\d+)-(\\d+)", "(\\d+)"},
      {"300", "400", "400"},
      positions);
  auto output = convertOutput({"300", "400", "400-400"}, 1);
  assertEqualVectors(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceWithEmptyString) {
  std::string output = "bc";
  auto result = testRegexpReplace("abc", "a", "");
  EXPECT_EQ(result, output);
}

// Verifies the handling of backslash escapes in regexp_replace's replacement
// argument. Three families are covered in a single table:
//   1. Two-byte literal '\\X' (e.g. '\\n', '\\b', '\\f', '\\r', '\\t') is
//      preserved verbatim, so a matched control byte is rewritten to a
//      literal backslash plus letter. Inputs include a multibyte UTF-8
//      character to confirm surrounding bytes do not affect the result.
//   2. Replacement of the form '\\X' where X is neither a digit nor '\\'
//      drops the leading backslash and produces literal X, matching
//      java.util.regex semantics (e.g. '\\{' -> '{', '\\$' -> '$').
//
// Patterns use the explicit hex form '\\x08' for backspace because RE2
// interprets '\\b' in patterns as a word boundary anchor; the other letter
// escapes ('\\f', '\\r', '\\t') match the corresponding control bytes
// directly.
TEST_F(RegexFunctionsTest, regexpReplaceBackslashEscapes) {
  auto result = testingRegexpReplaceRows(
      {"A\nB",
       "A\nB\nC",
       "\xE5\x9B\xBD\nA",
       "A\bB",
       "A\fB",
       "A\rB",
       "A\tB",
       "[{}]",
       "a$b"},
      {"\\n", "\\n", "\\n", "\\x08", "\\f", "\\r", "\\t", "\\[\\{", "\\$"},
      {"\\\\n",
       "\\\\n",
       "\\\\n",
       "\\\\b",
       "\\\\f",
       "\\\\r",
       "\\\\t",
       "\\{",
       "#"});
  auto expected = convertOutput(
      {"A\\nB",
       "A\\nB\\nC",
       "\xE5\x9B\xBD\\nA",
       "A\\bB",
       "A\\fB",
       "A\\rB",
       "A\\tB",
       "{}]",
       "a#b"},
      1);
  assertEqualVectors(result, expected);
}

TEST_F(RegexFunctionsTest, regexpReplacePosition) {
  std::string output1 = "abc";
  std::string output2 = "bc";
  std::string output3 = "aaaaa";
  auto result1 = testRegexpReplace("abca", "a", "", {2});
  auto result2 = testRegexpReplace("abca", "a", "", {1});
  auto result3 = testRegexpReplace("abca", "bc", "aaa", {1});
  EXPECT_EQ(result1, output1);
  EXPECT_EQ(result2, output2);
  EXPECT_EQ(result3, output3);
}

TEST_F(RegexFunctionsTest, regexpReplaceNegativePosition) {
  VELOX_ASSERT_THROW(
      testRegexpReplace("abc", "a", "", {-1}),
      "regexp_replace requires a position >= 1");
}

TEST_F(RegexFunctionsTest, regexpReplaceZeroPosition) {
  VELOX_ASSERT_THROW(
      testRegexpReplace("abc", "a", "", {0}),
      "regexp_replace requires a position >= 1");
}

TEST_F(RegexFunctionsTest, regexpReplacePositionTooLarge) {
  std::string output = "abc";
  auto result1 = testRegexpReplace("abc", "a", "", {1000});
  auto result2 = testRegexpReplace("abc", "a", "", {4});
  EXPECT_EQ(result1, output);
  EXPECT_EQ(result2, output);
}

// The arguments are columns, and an expected empty string is not null.
TEST_F(RegexFunctionsTest, regexpReplaceEndPosition) {
  constexpr int32_t kMaxPosition = std::numeric_limits<int32_t>::max();

  // All arguments are ASCII, so the batch uses callAscii. The last character
  // is searched, the next position returns the input, and an empty input is
  // still searched at position 1.
  assertEqualVectors(
      makeFlatVector<std::string>(
          {"abcX", "abc", "abc", "abXcX", "abc", "X", "", "abc"}),
      testingRegexpReplaceRows(
          {"abc", "abc", "abc", "abc", "abc", "", "", "abc"},
          {"$", "$", "x*", "", "", "", "", "a"},
          {"X", "X", "X", "X", "X", "X", "X", "X"},
          std::vector<int32_t>{3, 4, 4, 3, 4, 1, 2, kMaxPosition}));

  // The same cases use the UTF-8 code path. 'ΟΣ' has 2 characters in 4 bytes.
  assertEqualVectors(
      makeFlatVector<std::string>(
          {"ΟΣX", "ΟΣ", "ΟΣ", "ΟXΣX", "ΟΣ", "X", "", "ΟΣ"}),
      testingRegexpReplaceRows(
          {"ΟΣ", "ΟΣ", "ΟΣ", "ΟΣ", "ΟΣ", "", "", "ΟΣ"},
          {"$", "$", "x*", "", "", "", "", "Ο"},
          {"X", "X", "X", "X", "X", "X", "X", "X"},
          std::vector<int32_t>{2, 3, 3, 2, 3, 1, 2, kMaxPosition}));
}

// Position counts code points, as in Spark 4.0.5, 4.1.4, 4.2.1, 4.3.0 and later
// (SPARK-57932). Spark 3.5, 4.0.0 to 4.0.4, 4.1.0 to 4.1.3 and 4.2.0 count
// UTF-16 code units instead, so they count '😀' as 2 characters.
TEST_F(RegexFunctionsTest, regexpReplacePositionCountsCodePoints) {
  assertEqualVectors(
      makeFlatVector<std::string>({
          "😀X",
          "😀",
          "😀",
          "😀Xb",
          "😀ab",
          "😀aX",
          "😀ab",
          "😀aXZ",
          "😀Z",
          "😀😀",
      }),
      testingRegexpReplaceRows(
          {
              "😀",
              "😀",
              "😀",
              "😀ab",
              "😀ab",
              "😀ab",
              "😀ab",
              "😀aXa",
              "😀😀",
              "😀😀",
          },
          {"$", "$", "$", "a", "a", "b", "", "a", "😀", "😀"},
          {"X", "X", "X", "X", "X", "X", "X", "Z", "Z", "Z"},
          std::vector<int32_t>{1, 2, 3, 2, 3, 3, 4, 3, 2, 3}));
}

// Spark decodes the input as Java does: each ill-formed UTF-8 subsequence
// becomes one replacement character and counts as one character. Spark 4.3
// and earlier also change the ill-formed bytes of a replaced row to U+FFFD.
// Velox keeps them, as Spark does since SPARK-62938.
TEST_F(RegexFunctionsTest, regexpReplacePositionInvalidUtf8) {
  // Each prefix has the given number of characters in Java.
  const std::vector<std::pair<std::string, int32_t>> prefixes = {
      // 'a' and a truncated 3-byte character.
      {"a\xE4\xB8", 2},
      // A truncated 4-byte character.
      {"\xF0\x9F\x98", 1},
      // An overlong 2-byte encoding.
      {"\xC0\x80", 2},
      // An encoded surrogate.
      {"\xED\xA0\x80", 1},
      // An overlong 3-byte encoding.
      {"\xE0\x80\x80", 3},
      // A code point above U+10FFFF.
      {"\xF4\x90\x80\x80", 4},
  };

  // 'x' follows the prefix. '^x' matches it only if the search starts at its
  // position, and the next position returns the input.
  std::vector<std::string> inputs;
  std::vector<int32_t> positions;
  std::vector<std::string> expected;
  for (const auto& [prefix, length] : prefixes) {
    inputs.insert(inputs.end(), {prefix + "x", prefix + "x"});
    positions.insert(positions.end(), {length + 1, length + 2});
    expected.insert(expected.end(), {prefix + "y", prefix + "x"});
  }
  assertEqualVectors(
      makeFlatVector<std::string>(expected),
      testingRegexpReplaceRows(
          inputs,
          std::vector<std::string>(inputs.size(), "^x"),
          std::vector<std::string>(inputs.size(), "y"),
          positions));

  // Java decodes 0xC0 and 0x80 to 2 characters, so position 2 starts at 0x80.
  assertEqualVectors(
      makeFlatVector<std::string>({"\xC0#\x80x"}),
      testingRegexpReplaceRows(
          {"\xC0\x80x"}, {"^"}, {"#"}, std::vector<int32_t>{2}));

  // The input ends with a truncated character. '$' matches after it at
  // position 2, and position 3 returns the input.
  assertEqualVectors(
      makeFlatVector<std::string>({"a\xE4\xB8X", "a\xE4\xB8"}),
      testingRegexpReplaceRows(
          {"a\xE4\xB8", "a\xE4\xB8"},
          {"$", "$"},
          {"X", "X"},
          std::vector<int32_t>{2, 3}));

  // The same for a truncated character after 20 'Σ', so the input has 41 to
  // 43 bytes, and the truncated character is after the SIMD blocks of
  // characterByteOffset.
  std::string sigmas;
  for (int i = 0; i < 20; ++i) {
    sigmas += "Σ";
  }
  inputs.clear();
  positions.clear();
  expected.clear();
  for (const auto* truncated :
       {"\xE4", "\xF0", "\xE4\xB8", "\xF0\x9F", "\xF0\x9F\x98"}) {
    const auto input = sigmas + truncated;
    inputs.insert(inputs.end(), {input, input});
    positions.insert(positions.end(), {21, 22});
    expected.insert(expected.end(), {input + "X", input});
  }
  assertEqualVectors(
      makeFlatVector<std::string>(expected),
      testingRegexpReplaceRows(
          inputs,
          std::vector<std::string>(inputs.size(), "$"),
          std::vector<std::string>(inputs.size(), "X"),
          positions));
}

// characterByteOffset counts the characters of blocks of 16 or 32 bytes with
// SIMD. The inputs have 80 bytes or more, and an ASCII prefix moves the
// characters across the block edges. Every position is tested. A batch with a
// non-ASCII input uses 'call' for all rows, also for the ASCII input.
TEST_F(RegexFunctionsTest, regexpReplacePositionLongInput) {
  // Each input is a list of characters.
  std::vector<std::vector<std::string>> inputs;
  const std::vector<std::string> multiByteCharacters{"Σ", "你", "😋"};
  for (const auto& character : multiByteCharacters) {
    for (size_t numAscii = 0; numAscii <= 40; ++numAscii) {
      std::vector<std::string> input(numAscii, "a");
      for (auto numBytes = numAscii; numBytes < 80;
           numBytes += character.size()) {
        input.push_back(character);
      }
      inputs.push_back(std::move(input));
    }
  }
  const std::vector<std::string> mixedCharacters{"a", "Σ", "你", "😋"};
  for (size_t rotation = 0; rotation < mixedCharacters.size(); ++rotation) {
    std::vector<std::string> input;
    for (size_t i = 0; i < 32; ++i) {
      input.push_back(mixedCharacters[(rotation + i) % mixedCharacters.size()]);
    }
    inputs.push_back(std::move(input));
  }
  inputs.emplace_back(80, "a");

  std::vector<std::string> rowInputs;
  std::vector<std::string> patterns;
  std::vector<int32_t> positions;
  std::vector<std::string> expected;
  const auto addRow = [&](const std::string& input,
                          const std::string& pattern,
                          int32_t position,
                          const std::string& result) {
    rowInputs.push_back(input);
    patterns.push_back(pattern);
    positions.push_back(position);
    expected.push_back(result);
  };
  for (const auto& characters : inputs) {
    std::string input;
    bool hasFourByteCharacter{false};
    for (const auto& character : characters) {
      input += character;
      hasFourByteCharacter |= character.size() == 4;
    }
    const auto numCharacters = static_cast<int32_t>(characters.size());
    std::string prefix;
    for (int32_t position = 1; position <= numCharacters + 2; ++position) {
      // '.' replaces each character from 'position'. The empty pattern
      // matches before each of these characters and at the end.
      std::string dotResult{input};
      std::string emptyResult{input};
      if (position <= numCharacters) {
        dotResult = prefix + std::string(numCharacters - position + 1, '#');
        emptyResult = prefix;
        for (auto i = position - 1; i < numCharacters; ++i) {
          emptyResult += "#" + characters[i];
        }
        emptyResult += "#";
        prefix += characters[position - 1];
      }
      addRow(input, ".", position, dotResult);
      // Spark also matches the empty pattern between the two UTF-16 code
      // units of a 4-byte character, so these inputs do not use it.
      if (!hasFourByteCharacter) {
        addRow(input, "", position, emptyResult);
      }
    }
  }
  assertEqualVectors(
      makeFlatVector<std::string>(expected),
      testingRegexpReplaceRows(
          rowInputs,
          patterns,
          std::vector<std::string>(rowInputs.size(), "#"),
          positions));
}

// Each ill-formed UTF-8 subsequence starts at each byte offset from 0 to 40,
// so it crosses the block edges of characterByteOffset. It has the given
// number of characters in Java, as in regexpReplacePositionInvalidUtf8.
TEST_F(RegexFunctionsTest, regexpReplacePositionLongInvalidUtf8) {
  const std::vector<std::pair<std::string, int32_t>> subsequences{
      // Bytes that do not start a well-formed character.
      {"\x80", 1},
      {"\xC0", 1},
      {"\xF5", 1},
      {"\xFF", 1},
      // Overlong encodings.
      {"\xC0\x80", 2},
      {"\xC1\xBF", 2},
      {"\xE0\x80\x80", 3},
      {"\xE0\x9F\xBF", 3},
      {"\xF0\x80\x80\x80", 4},
      {"\xF0\x8F\xBF\xBF", 4},
      // An encoded surrogate.
      {"\xED\xA0\x80", 1},
      // Code points above U+10FFFF.
      {"\xF4\x90\x80\x80", 4},
      {"\xF5\x80\x80\x80", 4},
      // Truncated characters. In the last one, 'A' follows the lead byte.
      {"\xE4\xB8", 1},
      {"\xF0\x9F\x98", 1},
      {"\xE4\x41\x80", 3},
  };
  const std::vector<std::string> characters{"a", "Σ", "你", "😋"};
  std::vector<std::string> inputs;
  std::vector<std::string> patterns;
  std::vector<int32_t> positions;
  std::vector<std::string> expected;
  for (const auto& character : characters) {
    for (size_t numBytesBefore = 0; numBytesBefore <= 40; ++numBytesBefore) {
      // 'before' has 'numBytesBefore' bytes.
      const auto numAscii = numBytesBefore % character.size();
      const auto numCopies = numBytesBefore / character.size();
      std::string before(numAscii, 'a');
      for (size_t i = 0; i < numCopies; ++i) {
        before += character;
      }
      std::string after;
      int32_t numCharactersAfter{0};
      for (auto numBytes = numBytesBefore; numBytes < 80;
           numBytes += character.size()) {
        after += character;
        ++numCharactersAfter;
      }
      for (const auto& [subsequence, numCharacters] : subsequences) {
        // '^x' matches 'x' only if the search starts at its position, and the
        // next position returns the input. '$' matches after the last
        // character.
        const auto input = before + subsequence + "x" + after;
        const auto xPosition =
            static_cast<int32_t>(numAscii + numCopies) + numCharacters + 1;
        const auto lastPosition = xPosition + numCharactersAfter;
        inputs.insert(inputs.end(), 4, input);
        patterns.insert(patterns.end(), {"^x", "^x", "$", "$"});
        positions.insert(
            positions.end(),
            {xPosition, xPosition + 1, lastPosition, lastPosition + 1});
        expected.insert(
            expected.end(),
            {before + subsequence + "#" + after, input, input + "#", input});
      }
    }
  }
  assertEqualVectors(
      makeFlatVector<std::string>(expected),
      testingRegexpReplaceRows(
          inputs,
          patterns,
          std::vector<std::string>(inputs.size(), "#"),
          positions));
}

TEST_F(RegexFunctionsTest, regexpReplacePositionErrors) {
  for (const auto& [input, length] :
       std::vector<std::pair<std::string, int32_t>>{{"abc", 3}, {"ΟΣ", 2}}) {
    SCOPED_TRACE(input);
    // The position is checked before 1 is subtracted from it, so the minimum
    // position does not cause a signed integer overflow.
    VELOX_ASSERT_THROW(
        testingRegexpReplaceRows(
            {input},
            {"a"},
            {"X"},
            std::vector<int32_t>{std::numeric_limits<int32_t>::min()}),
        "regexp_replace requires a position >= 1");

    // A pattern that is not constant is compiled after the position is
    // checked.
    VELOX_ASSERT_THROW(
        testingRegexpReplaceRows(
            {input}, {"["}, {"X"}, std::vector<int32_t>{0}),
        "regexp_replace requires a position >= 1");

    // The pattern is compiled before the position is compared with the
    // length of the input, so an invalid pattern throws for each position, as
    // in Spark. RE2 also rejects some patterns that Java accepts, such as
    // '(?=b)'. Position 6 is after the end and after the last byte.
    for (const auto* pattern : {"[", "(?=b)"}) {
      VELOX_ASSERT_THROW(
          testingRegexpReplaceRows(
              {input}, {pattern}, {"X"}, std::vector<int32_t>{6}),
          "invalid regular expression");
    }

    // The replacement is checked only for a row that is searched, so a
    // position after the end returns the input, as in Spark. The first two
    // checks use a constant pattern and replacement.
    VELOX_ASSERT_THROW(
        testRegexpReplace(input, ".", "${missing}", length), "unknown group");
    EXPECT_EQ(testRegexpReplace(input, ".", "${missing}", length + 1), input);
    VELOX_ASSERT_THROW(
        testingRegexpReplaceRows(
            {input}, {"."}, {"${missing}"}, std::vector<int32_t>{length}),
        "unknown group");
    assertEqualVectors(
        makeFlatVector<std::string>({input}),
        testingRegexpReplaceRows(
            {input}, {"."}, {"${missing}"}, std::vector<int32_t>{length + 1}));
  }
}

TEST_F(RegexFunctionsTest, regexpReplaceSpecialCharacters) {
  std::string output = "abca";
  auto result = testRegexpReplace("a.b.c.a", "\\.", "");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceNoReplacement) {
  std::string output = "abcde";
  auto result = testRegexpReplace("abcde", "f", "z");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceMultipleMatches) {
  std::string output = "bb";
  auto result = testRegexpReplace("aa", "a", "b");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceWord) {
  std::string output = "I like cake";
  auto result = testRegexpReplace("I like pie", "pie", "cake");
}

TEST_F(RegexFunctionsTest, regexpReplaceEscapedCharacters) {
  std::string output = "abcde";
  auto result = testRegexpReplace("abc\\de", "\\\\", "");
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplacePatternBeforePosition) {
  std::string output = "abcdef";
  auto result = testRegexpReplace("abcdef", "d", "z", {5});
  EXPECT_EQ(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceConstantPattern) {
  std::vector<int32_t> positions = {1, 2};
  const std::vector<std::string> outputVector = {
      "the sky was blue", "coding isn't fun"};
  auto result = testingRegexpReplaceConstantPattern(
      {"the sky is blue", "coding is fun"}, "is", {"was", "isn't"}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}

// The pattern and the replacement are constant, so the replacement is prepared
// once, when the function is created. If it is invalid, it throws for each row
// that is searched, and it is not prepared again.
TEST_F(RegexFunctionsTest, regexpReplaceConstantReplacement) {
  assertEqualVectors(
      makeFlatVector<std::string>({"abc", "a<b>c", "abc<b>"}),
      evaluate(
          "regexp_replace(c0, '(b)', '<$1>', c1)",
          makeRowVector({
              makeFlatVector<std::string>({"abc", "abc", "abcb"}),
              makeFlatVector<int32_t>({4, 1, 3}),
          })));

  const auto throwsBefore = threadNumVeloxThrow();
  const auto expr = compileExpression(
      "try(regexp_replace(c0, '.', '${missing}', c1))",
      ROW({{"c0", VARCHAR()}, {"c1", INTEGER()}}));
  // The first input is ASCII and the second input is not.
  assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"abc", std::nullopt, "abc", std::nullopt}),
      evaluate(
          *expr,
          makeRowVector({
              makeFlatVector<std::string>({"abc", "abc", "abc", "abc"}),
              makeFlatVector<int32_t>({4, 3, 4, 1}),
          })));
  assertEqualVectors(
      makeNullableFlatVector<std::string>({"ΟΣ", std::nullopt}),
      evaluate(
          *expr,
          makeRowVector({
              makeFlatVector<std::string>({"ΟΣ", "ΟΣ"}),
              makeFlatVector<int32_t>({3, 2}),
          })));
  EXPECT_EQ(threadNumVeloxThrow() - throwsBefore, 1);

  // If the pattern is not constant, the replacement is prepared with the
  // pattern of each row that is searched. The first row is not searched, and
  // its pattern has no group 'g'.
  assertEqualVectors(
      makeFlatVector<std::string>({"x", "xa", "xb"}),
      evaluate(
          "regexp_replace(c0, c1, '${g}', 2)",
          makeRowVector({
              makeFlatVector<std::string>({"x", "xab", "xab"}),
              makeFlatVector<std::string>({".", "(?<g>a)(b)", "(a)(?<g>b)"}),
          })));
}

TEST_F(RegexFunctionsTest, regexpReplaceDataframe) {
  // Basic Replacement
  std::vector<int32_t> positions = {1, 2};
  const std::vector<std::string> outputVector = {"hi world", "coding was fun"};
  auto result = testingRegexpReplaceRows(
      {"hello world", "coding is fun"},
      {"hello", " is"},
      {"hi", " was"},
      positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeMultiple) {
  // Multiple matches
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {
      "fruit fruit fruit", "fruit fruit fruit"};
  auto result = testingRegexpReplaceRows(
      {"apple apple apple", "banana banana banana"},
      {"apple", "banana"},
      {"fruit", "fruit"},
      positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeSpecial) {
  // Special characters
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {"a-b-c", "coding"};
  auto result = testingRegexpReplaceRows(
      {"a.b.c", "[coding]"}, {R"(\.)", R"(\[|\])"}, {"-", ""}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeSizes) {
  // Replacement with different sizes
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {"fantastic day", "short"};
  auto result = testingRegexpReplaceRows(
      {"good day", "shorter"},
      {"good", "shorter"},
      {"fantastic", "short"},
      positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeNoMatches) {
  // No matches
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {"apple", "banana"};
  auto result = testingRegexpReplaceRows(
      {"apple", "banana"}, {"orange", "grape"}, {"fruit", "fruit"}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeOffsetPosition) {
  // Offset position
  std::vector<int32_t> positions = {9, 6};
  const std::vector<std::string> outputVector = {
      "apple pie fruit", "grape fruit grape"};
  auto result = testingRegexpReplaceRows(
      {"apple pie apple", "grape banana grape"},
      {"apple", "banana"},
      {"fruit", "fruit"},
      positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceEmptyStringsAndPatterns) {
  // Empty strings and patterns
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {"prefix ", "he world"};
  auto result = testingRegexpReplaceRows(
      {"", "hello"}, {"", "llo"}, {"prefix ", " world"}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeCharacterTypes) {
  // Multiple character types
  std::vector<int32_t> positions = {1, 1};
  const std::vector<std::string> outputVector = {"XXXABC", "YYY"};
  auto result = testingRegexpReplaceRows(
      {"123ABC", "!@#"}, {R"(\d)", R"(\W)"}, {"X", "Y"}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceDataframeBadPosition) {
  // Larger offsets than string size
  std::vector<int32_t> positions = {10, 15};
  const std::vector<std::string> outputVector = {"apple", "banana"};
  auto result = testingRegexpReplaceRows(
      {"apple", "banana"}, {"apple", "banana"}, {"fruit", "fruit"}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceDataframeLastCharacter) {
  std::vector<int32_t> positions = {5, 6};
  const std::vector<std::string> outputVector = {"apple", "banana"};
  auto result = testingRegexpReplaceRows(
      {"applez", "bananaz"}, {"z", "z"}, {"", ""}, positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}

// Test to match
// https://github.com/apache/spark/blob/master/sql/core/src/test/scala/org/apache/spark/sql/StringFunctionsSuite.scala#L180-L184
// This test is the crux of why regexp_replace needed to support non-constant
// parameters. Used position {0,0} out of convenience, ideally we create another
// function that does not pass a position parameter.
TEST_F(RegexFunctionsTest, regexpReplaceMatchSparkSqlTest) {
  std::vector<int32_t> positions = {1, 1, 1};
  const std::vector<std::string> outputVector = {"300", "400", "400-400"};
  auto result = testingRegexpReplaceRows(
      {"100-200", "100-200", "100-200"},
      {"(\\d+)-(\\d+)", "(\\d+)-(\\d+)", "(\\d+)"},
      {"300", "400", "400"},
      positions);
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}
TEST_F(RegexFunctionsTest, regexpReplaceRowsNoPosition) {
  const std::vector<std::string> outputVector = {"300", "400", "400-400"};
  auto result = testingRegexpReplaceRows(
      {"100-200", "100-200", "100-200"},
      {"(\\d+)-(\\d+)", "(\\d+)-(\\d+)", "(\\d+)"},
      {"300", "400", "400"});
  auto output = convertOutput(outputVector, 1);
  assertEqualVectors(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceMassiveVectors) {
  std::vector<int32_t> positions = {1, 1, 1};
  const std::vector<std::string> outputVector = {"300", "400", "400-400"};
  auto result = testingRegexpReplaceRows(
      {"100-200", "100-200", "100-200"},
      {"(\\d+)-(\\d+)", "(\\d+)-(\\d+)", "(\\d+)"},
      {"300", "400", "400"},
      positions,
      100000);
  auto output = convertOutput(outputVector, 100000);
  assertEqualVectors(result, output);
}

TEST_F(RegexFunctionsTest, regexpReplaceCacheLimitTest) {
  std::vector<std::string> patterns;
  std::vector<std::string> strings;
  std::vector<std::string> replaces;
  std::vector<std::string> expectedOutputs;
  const core::QueryConfig config({});

  for (int i = 0; i <= config.exprMaxCompiledRegexes(); ++i) {
    patterns.push_back("\\d" + std::to_string(i) + "-\\d" + std::to_string(i));
    strings.push_back("1" + std::to_string(i) + "-2" + std::to_string(i));
    replaces.push_back("X" + std::to_string(i) + "-Y" + std::to_string(i));
    expectedOutputs.push_back(
        "X" + std::to_string(i) + "-Y" + std::to_string(i));
  }

  VELOX_ASSERT_THROW(
      testingRegexpReplaceRows(strings, patterns, replaces),
      "Max number of regex reached");
}

TEST_F(RegexFunctionsTest, regexpReplaceCacheMissLimit) {
  std::vector<std::string> patterns;
  std::vector<std::string> strings;
  std::vector<std::string> replaces;
  std::vector<std::string> expectedOutputs;
  std::vector<int32_t> positions;
  const core::QueryConfig config({});

  for (int i = 0; i <= config.exprMaxCompiledRegexes() - 1; ++i) {
    patterns.push_back("\\d" + std::to_string(i) + "-\\d" + std::to_string(i));
    strings.push_back("1" + std::to_string(i) + "-2" + std::to_string(i));
    replaces.push_back("X" + std::to_string(i) + "-Y" + std::to_string(i));
    expectedOutputs.push_back(
        "X" + std::to_string(i) + "-Y" + std::to_string(i));
    positions.push_back(1);
  }

  auto result =
      testingRegexpReplaceRows(strings, patterns, replaces, positions, 3);
  auto output = convertOutput(expectedOutputs, 3);
  assertEqualVectors(result, output);
}

// The pattern is compiled even if the position is after the end, so each new
// pattern that is not constant counts toward expression.max_compiled_regexes.
TEST_F(RegexFunctionsTest, regexpReplaceCacheLimitAfterEnd) {
  setQueryConfig(core::QueryConfig::kExprMaxCompiledRegexes, "1");
  // Each position is also after the last byte of the input.
  for (const auto& [input, position] :
       std::vector<std::pair<std::string, int32_t>>{{"abc", 5}, {"ΟΣ", 6}}) {
    SCOPED_TRACE(input);
    VELOX_ASSERT_THROW(
        testingRegexpReplaceRows(
            {input, input},
            {"a", "b"},
            {"X", "X"},
            std::vector<int32_t>{position, position}),
        "Max number of regex reached");
    assertEqualVectors(
        makeFlatVector<std::string>({input, input}),
        testingRegexpReplaceRows(
            {input, input},
            {"a", "a"},
            {"X", "X"},
            std::vector<int32_t>{position, position}));
  }
}

TEST_F(RegexFunctionsTest, regexpReplacePreprocess) {
  EXPECT_EQ(
      testRegexpReplace("bdztlszhxz_44", "(.*)(_)([0-9]+$)", "$1$2"),
      "bdztlszhxz_");
  EXPECT_EQ(
      testRegexpReplace("1a 2b 14m", "(\\d+)([ab]) ", "3c$2 "), "3ca 3cb 14m");
  EXPECT_EQ(
      testRegexpReplace("1a 2b 14m", "(\\d+)([ab])", "3c$2"), "3ca 3cb 14m");
  EXPECT_EQ(testRegexpReplace("abc", "(?P<alpha>\\w)", "1${alpha}"), "1a1b1c");
  EXPECT_EQ(
      testRegexpReplace("1a1b1c", "(?<digit>\\d)(?<alpha>\\w)", "${alpha}\\$"),
      "a$b$c$");
  EXPECT_EQ(
      testRegexpReplace(
          "1a2b3c", "(?<digit>\\d)(?<alpha>\\w)", "${alpha}${digit}"),
      "a1b2c3");
  EXPECT_EQ(testRegexpReplace("123", "(\\d)", "\\$"), "$$$");
  EXPECT_EQ(
      testRegexpReplace("123", "(?<digit>(?<nest>\\d))", ".${digit}"),
      ".1.2.3");
  EXPECT_EQ(
      testRegexpReplace("123", "(?<digit>(?<nest>\\d))", ".${nest}"), ".1.2.3");
  EXPECT_EQ(testRegexpReplace("[{}]", "\\[\\{", "\\{"), "{}]");
  EXPECT_EQ(testRegexpReplace("[{}]", "\\}\\]", "\\}"), "[{}");
}

TEST_F(RegexFunctionsTest, regexpInstrBasic) {
  // Basic match at start.
  EXPECT_EQ(regexpInstr("hello world", "world"), 7);
  // Match at position 1.
  EXPECT_EQ(regexpInstr("hello", "h"), 1);
  // No match.
  EXPECT_EQ(regexpInstr("hello", "xyz"), 0);
  // Regex pattern.
  EXPECT_EQ(regexpInstr("abc123def", "[0-9]+"), 4);
  // Empty string input.
  EXPECT_EQ(regexpInstr("", "a"), 0);
  // Match with empty pattern (matches at start).
  EXPECT_EQ(regexpInstr("hello", ""), 1);
  // Null input.
  EXPECT_EQ(regexpInstr(std::nullopt, "a"), std::nullopt);
  // Verify FIRST match is returned when multiple matches exist.
  EXPECT_EQ(regexpInstr("abcabc", "abc"), 1);
  EXPECT_EQ(regexpInstr("xxabcxxabc", "abc"), 3);
  // Pattern with capturing groups — still returns position of whole match.
  EXPECT_EQ(regexpInstr("foo123bar", "(\\d+)"), 4);
  EXPECT_EQ(regexpInstr("hello world", "(wor)(ld)"), 7);
}

TEST_F(RegexFunctionsTest, regexpInstrUnicode) {
  // Unicode: each character is multi-byte but position should be
  // character-based.
  // \xC3\xA9 = é, \xC3\xA8 = è, \xC3\xA0 = à (each 2 bytes, 1 char).
  EXPECT_EQ(regexpInstr("\xC3\xA9\xC3\xA8\xC3\xA0", "\xC3\xA0"), 3);
  // 4-byte UTF-8 characters (emoji): 🌍🌎🌏 each is 4 bytes.
  EXPECT_EQ(
      regexpInstr(
          "\xF0\x9F\x8C\x8D\xF0\x9F\x8C\x8E\xF0\x9F\x8C\x8F",
          "\xF0\x9F\x8C\x8F"),
      3);
  // Mixed ASCII and multi-byte: "aéb" — match 'b' at char pos 3.
  EXPECT_EQ(
      regexpInstr(
          "a\xC3\xA9"
          "b",
          "b"),
      3);
  // 3-byte UTF-8 characters: Chinese chars.
  EXPECT_EQ(
      regexpInstr(
          "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95", "\xE6\xB5\x8B"),
      3);
  // Mixed multi-byte with regex metacharacters.
  EXPECT_EQ(regexpInstr("\xC3\xA9\xC3\xA8.test", "\\."), 3);
  // Single character match at the very start (ASCII fast path).
  EXPECT_EQ(regexpInstr("ascii", "a"), 1);
}

TEST_F(RegexFunctionsTest, regexpInstrDynamicPattern) {
  // Test with non-constant (dynamic) pattern using two column inputs.
  auto strings =
      makeFlatVector({"hello world"_sv, "abc123"_sv, "test"_sv, "foo bar"_sv});
  auto patterns = makeFlatVector({"world"_sv, "[0-9]+"_sv, "xyz"_sv, "bar"_sv});
  auto result =
      evaluate("regexp_instr(c0, c1)", makeRowVector({strings, patterns}));
  auto expected = makeFlatVector<int32_t>({7, 4, 0, 5});
  velox::test::assertEqualVectors(expected, result);
}

TEST_F(RegexFunctionsTest, regexpInstrInvalidPattern) {
  // Invalid regex pattern should throw (constant pattern path).
  VELOX_ASSERT_THROW(
      regexpInstr("hello", "[invalid"), "Invalid regular expression");

  // Invalid regex pattern with dynamic (non-constant) pattern column.
  auto strings = makeFlatVector({"hello"_sv});
  auto patterns = makeFlatVector({"[invalid"_sv});
  VELOX_ASSERT_THROW(
      evaluate("regexp_instr(c0, c1)", makeRowVector({strings, patterns})),
      "invalid regular expression");
}

TEST_F(RegexFunctionsTest, regexpInstrNullPattern) {
  // NULL pattern should return NULL.
  auto strings = makeFlatVector({"hello"_sv, "world"_sv});
  auto patterns =
      makeNullableFlatVector<StringView>({std::nullopt, std::nullopt});
  auto result =
      evaluate("regexp_instr(c0, c1)", makeRowVector({strings, patterns}));
  auto expected = makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt});
  velox::test::assertEqualVectors(expected, result);
}

TEST_F(RegexFunctionsTest, regexpInstrMultipleMatches) {
  // Always returns position of FIRST match.
  EXPECT_EQ(regexpInstr("aaa", "a"), 1);
  EXPECT_EQ(regexpInstr("baa", "a"), 2);
  EXPECT_EQ(regexpInstr("abab", "ab"), 1);
  EXPECT_EQ(regexpInstr("xyzabcxyzabc", "abc"), 4);
  // Overlapping potential matches — first one wins.
  EXPECT_EQ(regexpInstr("aaaa", "aa"), 1);
}

} // namespace
} // namespace facebook::velox::functions::sparksql
