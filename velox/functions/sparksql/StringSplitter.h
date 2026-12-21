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
#pragma once

#include <cctype>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "folly/CPortability.h"
#include "velox/functions/lib/Re2Functions.h"
#include "velox/functions/lib/Utf8Utils.h"
#include "velox/type/StringView.h"

namespace facebook::velox::functions::sparksql::detail {

/// Shared delimiter-splitting helper for Spark's split and str_to_map
/// functions.
///
/// Treats delimiters as regular expressions matching RE2 semantics, with
/// literal fast paths for empty, single-character, escaped-character, octal
/// ASCII, and plain multi-character delimiters. Note that empty regex matches
/// (`^`, `$`) and octal escapes without a leading zero (`\101`) follow Split's
/// RE2/fast-path behavior rather than Java Pattern edge-case rules.
class StringSplitter {
 public:
  StringSplitter() : cache_(0) {}

  /// Configures the regex cache limit and optional constant delimiter.
  ///
  /// When 'constantDelimiter' has a value, fast-path classification is computed
  /// once at initialization and reused on every split() call (which must
  /// receive the same delimiter value). When std::nullopt, split() classifies
  /// the delimiter per row and caches compiled RE2 patterns up to
  /// 'maxCompiledRegexes'. Must be called before split().
  FOLLY_ALWAYS_INLINE void initialize(
      uint64_t maxCompiledRegexes,
      std::optional<std::string_view> constantDelimiter) {
    cache_.setMaxCompiledRegexes(maxCompiledRegexes);
    isConstantDelimiter_ = constantDelimiter.has_value();
    if (isConstantDelimiter_) {
      initializeFastPath(constantDelimiter->data(), constantDelimiter->size());
    } else {
      fastPathKind_ = FastPathKind::kNone;
    }
  }

  /// Splits 'input' around matches of 'delimiter' and invokes 'onPiece' for
  /// each resulting substring in order.
  ///
  /// Contract:
  /// - Every emitted piece is a non-owning view into 'input' (or an empty
  ///   view), valid only while 'input' stays alive.
  /// - When 'delimiter' is non-empty:
  ///   - 'limit == 1' emits 'input' verbatim as a single piece.
  ///   - 'limit > 1' emits at most 'limit' pieces, with the final piece
  ///     containing the unsplit remainder of 'input'.
  ///   - 'limit <= 0' (after normalization to INT32_MAX by callers) applies the
  ///     delimiter as many times as possible.
  /// - When 'delimiter' is empty:
  ///   - Empty 'input' emits a single empty piece.
  ///   - Non-empty 'input' splits by UTF-8 character (or invalid byte run via
  ///     tryGetUtf8CharLength). When 'truncateEmptyRemainder' is true (Spark
  ///     3.x split()), emits at most 'limit' characters and drops the rest;
  ///     when false (Spark 4.3 UTF8String.split()), emits up to 'limit - 1'
  ///     characters followed by the unsplit remainder if bytes remain.
  template <typename OnPiece>
  FOLLY_ALWAYS_INLINE void split(
      std::string_view input,
      std::string_view delimiter,
      int32_t limit,
      OnPiece&& onPiece,
      bool truncateEmptyRemainder = true) {
    if (delimiter.empty()) {
      splitEmptyDelimiter(input, limit, truncateEmptyRemainder, onPiece);
      return;
    }

    // Trivial case of converting string to 1 piece.
    if (limit == 1) {
      onPiece(input);
      return;
    }

    if (!isConstantDelimiter_) {
      initializeFastPath(delimiter.data(), delimiter.size());
    }

    int32_t addedElements{0};
    const size_t end = input.size();
    const char* start = input.data();
    size_t pos = 0;

    if (fastPathKind_ == FastPathKind::kSingleChar) {
      for (size_t i = 0; i < end; ++i) {
        if (start[i] == singleCharDelimiter_) {
          onPiece(std::string_view(start + pos, i - pos));
          pos = i + 1;
          ++addedElements;
          if (addedElements + 1 == limit) {
            break;
          }
        }
      }
    } else if (fastPathKind_ == FastPathKind::kLiteralString) {
      while (true) {
        const size_t found = input.find(literalDelimiter_, pos);
        if (found == std::string_view::npos) {
          break;
        }

        onPiece(std::string_view(start + pos, found - pos));
        pos = found + literalDelimiter_.size();

        ++addedElements;
        // If the next element should be the last, leave the loop.
        if (addedElements + 1 == limit) {
          break;
        }
      }
    } else {
      auto* re = cache_.findOrCompile(StringView(delimiter));
      const auto re2String = re2::StringPiece(start, end);
      re2::StringPiece subMatches[1];
      // Matches a regular expression against a portion of the input string,
      // starting from 'pos' to the end of the input string. The match is not
      // anchored, which means it can start at any position in the string. If a
      // match is found, the matched portion of the string is stored in
      // 'subMatches'. The '1' indicates that we are only interested in the
      // first match found from the current position 'pos' in each iteration of
      // the loop.
      while (re->Match(
          re2String, pos, end, RE2::Anchor::UNANCHORED, subMatches, 1)) {
        const auto fullMatch = subMatches[0];
        auto offset = static_cast<size_t>(fullMatch.data() - start);
        const auto size = fullMatch.size();
        if (offset >= end) {
          break;
        }

        // When hitting an empty match, split the character at the current 'pos'
        // of the input string and put it into the result, followed by an
        // empty tail string at last, e.g., the result for
        // split('abc','d|') is ["a","b","c",""].
        if (size == 0) {
          int32_t codePoint;
          auto charLength =
              tryGetUtf8CharLength(start + pos, end - pos, codePoint);
          if (charLength <= 0) {
            // Invalid UTF-8 character, the length of the invalid
            // character is the absolute value of result of
            // `tryGetUtf8CharLength`.
            charLength = -charLength;
          }
          offset += charLength;
        }
        onPiece(std::string_view(start + pos, offset - pos));
        pos = offset + size;

        ++addedElements;
        // If the next element should be the last, leave the loop.
        if (addedElements + 1 == limit) {
          break;
        }
      }
    }

    // Add the rest of the string and we are done.
    // Note that the rest of the string can be empty - we still add it.
    onPiece(std::string_view(start + pos, end - pos));
  }

 private:
  enum class FastPathKind {
    kNone,
    kSingleChar,
    kLiteralString,
  };

  // Checks if a string represents an octal-escaped ascii character (e.g.,
  // \123). If valid, converts it to its decimal value.
  static bool isOctalString(const char* str, char& decimal, size_t size) {
    if (size < 2 || size > 4 || str[0] != '\\') {
      return false;
    }
    int decimalValue = 0;
    int octalValue = 0;
    for (size_t i = 1; i < size; ++i) {
      const char ch = str[i];
      if (ch < '0' || ch > '7') {
        return false;
      }
      decimalValue = decimalValue * 10 + (ch - '0');
      octalValue = octalValue * 8 + (ch - '0');
    }
    // The ascii octal number should not exceed 177.
    if (decimalValue > 177) {
      return false;
    }
    decimal = static_cast<char>(octalValue);
    return true;
  }

  template <typename OnPiece>
  static void splitEmptyDelimiter(
      std::string_view input,
      int32_t limit,
      bool truncateEmptyRemainder,
      OnPiece&& onPiece) {
    if (input.empty()) {
      onPiece(std::string_view{});
      return;
    }

    const size_t end = input.size();
    const char* start = input.data();
    size_t pos = 0;
    int32_t count = 0;
    const int32_t maxSingleChars = truncateEmptyRemainder
        ? limit
        : (limit > 0 ? limit - 1 : std::numeric_limits<int32_t>::max());
    while (pos < end && count < maxSingleChars) {
      int32_t codePoint;
      auto charLength = tryGetUtf8CharLength(start + pos, end - pos, codePoint);
      if (charLength <= 0) {
        // Invalid UTF-8 character, the length of the invalid
        // character is the absolute value of result of
        // `tryGetUtf8CharLength`.
        charLength = -charLength;
      }
      onPiece(std::string_view(start + pos, charLength));
      pos += charLength;
      count += 1;
    }
    if (!truncateEmptyRemainder && pos < end) {
      onPiece(std::string_view(start + pos, end - pos));
    }
  }

  // Fast path if the delimiter is a
  // (1)one-char string and this character is not one of the RegEx's meta
  // characters ".$|()[{^?*+\\", or
  // (2)two-char string and the first char is the backslash and the second is
  // not the ascii digit or ascii letter, or
  // (3)octal string that falls within the range of ASCII characters, or
  // (4)non-empty plain string without any RegEx meta character.
  void initializeFastPath(const char* delimiterStr, size_t delimiterSize) {
    // Referencing from
    // https://github.com/openjdk/jdk8/blob/master/jdk/src/share/classes/java/lang/String.java#L2325
    // to align with Spark.
    static constexpr std::string_view kReservedChars = ".$|()[{^?*+\\";

    if (delimiterSize == 1) {
      singleCharDelimiter_ = delimiterStr[0];
      if (kReservedChars.find(singleCharDelimiter_) == std::string_view::npos) {
        fastPathKind_ = FastPathKind::kSingleChar;
        return;
      }
    } else if (delimiterSize == 2 && delimiterStr[0] == '\\') {
      singleCharDelimiter_ = delimiterStr[1];
      const auto delimiterChar =
          static_cast<unsigned char>(singleCharDelimiter_);
      if (!std::isdigit(delimiterChar) && !std::isalpha(delimiterChar)) {
        fastPathKind_ = FastPathKind::kSingleChar;
        return;
      }
    } else if (
        isOctalString(delimiterStr, singleCharDelimiter_, delimiterSize)) {
      fastPathKind_ = FastPathKind::kSingleChar;
      return;
    }

    if (delimiterSize > 1 &&
        std::string_view{delimiterStr, delimiterSize}.find_first_of(
            kReservedChars) == std::string_view::npos) {
      fastPathKind_ = FastPathKind::kLiteralString;
      literalDelimiter_.assign(delimiterStr, delimiterSize);
      return;
    }

    fastPathKind_ = FastPathKind::kNone;
  }

  facebook::velox::functions::detail::ReCache cache_;
  FastPathKind fastPathKind_{FastPathKind::kNone};
  // Single character delimiter for fast path.
  char singleCharDelimiter_{};
  // Non-empty delimiter for the literal-string fast path.
  std::string literalDelimiter_;
  bool isConstantDelimiter_{false};
};

} // namespace facebook::velox::functions::sparksql::detail
