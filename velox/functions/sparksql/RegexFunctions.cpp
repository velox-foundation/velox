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
#include <folly/container/F14Map.h>
#include <algorithm>
#include <bit>
#include <exception>
#include <limits>
#include <optional>
#include <string_view>
#include "velox/common/base/SimdUtil.h"
#include "velox/external/utf8proc/utf8procImpl.h"
#include "velox/functions/lib/Re2Functions.h"
#include "velox/functions/lib/Utf8Utils.h"
#include "velox/functions/lib/string/StringCore.h"

namespace facebook::velox::functions::sparksql {
namespace {

using ::re2::RE2;

// Returns the byte offset of the character at the 0-based 'position', or
// std::nullopt if the input has 'position' characters or fewer. Counts
// characters as Spark does: each ill-formed UTF-8 subsequence counts as one
// character, because Java decodes it to one replacement character.
std::optional<size_t> characterByteOffset(
    const StringView& input,
    int32_t position) {
  const size_t size = input.size();
  // Each character has at least one byte.
  if (static_cast<size_t>(position) >= size) {
    return std::nullopt;
  }
  size_t offset{0};
  int32_t numCharacters{0};
  // Walks one character at a time until 'position' characters or byte 'end'.
  // The walk stops at the end of a character, so it can pass 'end'.
  const auto walk = [&](size_t end) {
    const auto* data = reinterpret_cast<const utf8proc_uint8_t*>(input.data());
    for (; numCharacters < position && offset < end; ++numCharacters) {
      const auto remaining = static_cast<int64_t>(size - offset);
      int32_t codePoint{0};
      // The compiler can inline utf8proc_iterate. For a well-formed character,
      // it returns the same length as decodeUtf8CodePointOrReplacement. For an
      // ill-formed subsequence, it returns a negative value. It is called only
      // if 4 bytes or more remain, because near the end it can compute a
      // pointer more than one past the end of the input.
      auto length = remaining >= 4
          ? utf8proc_iterate(data + offset, remaining, &codePoint)
          : 0;
      if (length <= 0) {
        length = decodeUtf8CodePointOrReplacement(
            input.data() + offset, remaining, codePoint);
      }
      offset += length;
    }
  };
  // Counts the characters of a block with SIMD if, inside the block, each lead
  // byte has all of its continuation bytes and no continuation byte is left
  // over. Otherwise walks the block. The checks see only the bytes of the
  // block, so if the last character can continue after the block, the next
  // block starts with it. Each block starts at a character. The comparisons
  // are signed, so the bytes 0x80 to 0xFF are less than the ASCII bytes.
  using Batch = xsimd::batch<int8_t>;
  constexpr int32_t kBatchSize = Batch::size;
  static_assert(kBatchSize <= 32, "The mask of a block must fit in 32 bits.");
  const auto byte = [](uint8_t value) {
    return Batch(static_cast<int8_t>(value));
  };
  while (numCharacters < position && offset + kBatchSize <= size) {
    const auto block = Batch::load_unaligned(
        reinterpret_cast<const int8_t*>(input.data() + offset));
    if (!xsimd::any(block < byte(0x00))) {
      // Each byte of an ASCII block is a character.
      const auto skip = std::min(kBatchSize, position - numCharacters);
      offset += skip;
      numCharacters += skip;
      continue;
    }
    // A continuation byte is 0x80 to 0xBF. It must follow a lead byte 0xC2 to
    // 0xF4 at distance 1, 0xE0 to 0xF4 at distance 2 or 0xF0 to 0xF4 at
    // distance 3. Each of these lead bytes needs all of its continuation
    // bytes.
    const auto continuation = block < byte(0xC0);
    const auto oneByteBefore = xsimd::slide_left<1>(block);
    const auto twoBytesBefore = xsimd::slide_left<2>(block);
    const auto threeBytesBefore = xsimd::slide_left<3>(block);
    const auto expected =
        ((oneByteBefore > byte(0xC1)) & (oneByteBefore < byte(0xF5))) |
        ((twoBytesBefore > byte(0xDF)) & (twoBytesBefore < byte(0xF5))) |
        ((threeBytesBefore > byte(0xEF)) & (threeBytesBefore < byte(0xF5)));
    // After 0xE0, 0xF0 and 0xF4, the second byte has a smaller range. See
    // Table 3-7 of the Unicode Standard. An encoded surrogate starts with 0xED
    // and then 0xA0 to 0xBF. It needs no check, because Java decodes its three
    // bytes to one character.
    const auto outOfRange =
        ((oneByteBefore == byte(0xE0)) & (block < byte(0xA0))) |
        ((oneByteBefore == byte(0xF0)) & (block < byte(0x90))) |
        ((oneByteBefore == byte(0xF4)) & (block > byte(0x8F)));
    if (xsimd::any((continuation ^ expected) | outOfRange)) {
      walk(offset + kBatchSize);
      continue;
    }
    // So each byte that is not a continuation byte starts one character. It
    // starts a well-formed sequence or an encoded surrogate, or it is 0xC0,
    // 0xC1 or 0xF5 to 0xFF without a continuation byte.
    auto starts = static_cast<uint32_t>(simd::toBitMask(block >= byte(0xC0)));
    // If the last character can continue after the block, the next block
    // starts with it. Lane 0 is a start, so 'starts' is not 0.
    const int32_t lastStart = 31 - std::countl_zero(starts);
    const auto lastLead =
        static_cast<uint8_t>(input.data()[offset + lastStart]);
    const int32_t maxLength = lastLead < 0xC0 ? 1
        : lastLead < 0xE0                     ? 2
        : lastLead < 0xF0                     ? 3
                                              : 4;
    int32_t numBytes{kBatchSize};
    if (lastStart + maxLength > kBatchSize) {
      numBytes = lastStart;
      starts &= ~(1u << lastStart);
    }
    const int32_t numStarts = std::popcount(starts);
    if (numStarts > position - numCharacters) {
      // Clears the starts of the characters before 'position'.
      for (int32_t skip = position - numCharacters; skip > 0; --skip) {
        starts &= starts - 1;
      }
      return offset + std::countr_zero(starts);
    }
    numCharacters += numStarts;
    offset += numBytes;
  }
  walk(size);
  if (offset >= size) {
    return std::nullopt;
  }
  return offset;
}

// Implements regexp_replace. See registerRegexpReplace() in RegexFunctions.h.
template <typename T>
struct RegexpReplaceFunction {
  RegexpReplaceFunction() : cache_(0) {}

  VELOX_DEFINE_FUNCTION_TYPES(T);

  static constexpr bool is_default_ascii_behavior = true;

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const arg_type<Varchar>* stringInput,
      const arg_type<Varchar>* pattern,
      const arg_type<Varchar>* replacement) {
    initialize(inputTypes, config, stringInput, pattern, replacement, nullptr);
  }

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*stringInput*/,
      const arg_type<Varchar>* pattern,
      const arg_type<Varchar>* replacement,
      const arg_type<int32_t>* /*position*/) {
    if (pattern) {
      const auto processedPattern = prepareRegexpReplacePattern(*pattern);
      re_.emplace(processedPattern, RE2::Quiet);
      VELOX_USER_CHECK(
          re_->ok(),
          "Invalid regular expression {}: {}.",
          processedPattern,
          re_->error());

      if (replacement) {
        // Only when both the 'replacement' and 'pattern' are constants can they
        // be processed once; otherwise, each row needs to be processed
        // separately. An invalid replacement throws only for a row that is
        // searched, so that a row with a position after the end returns the
        // input, as in Spark.
        try {
          constantReplacement_ =
              prepareRegexpReplaceReplacement(re_.value(), *replacement);
        } catch (const VeloxUserError&) {
          constantReplacementError_ = std::current_exception();
        }
      }
    }
    cache_.setMaxCompiledRegexes(config.exprMaxCompiledRegexes());
  }

  void call(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement) {
    call(result, stringInput, pattern, replacement, 1);
  }

  void call(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement,
      const arg_type<int32_t>& position) {
    doCall<false>(result, stringInput, pattern, replacement, position);
  }

  void callAscii(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement) {
    callAscii(result, stringInput, pattern, replacement, 1);
  }

  void callAscii(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement,
      const arg_type<int32_t>& position) {
    doCall<true>(result, stringInput, pattern, replacement, position);
  }

 private:
  template <bool isAscii>
  void doCall(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement,
      int32_t position) {
    VELOX_USER_CHECK_GE(position, 1, "regexp_replace requires a position >= 1");
    // As in Spark, an invalid pattern throws even if the row is not searched.
    const auto& re = ensurePattern(pattern);
    size_t start{0};
    if (position > 1) {
      std::optional<size_t> offset;
      if constexpr (isAscii) {
        // For an ASCII input, the number of bytes is the number of characters.
        if (static_cast<size_t>(position - 1) < stringInput.size()) {
          offset = position - 1;
        }
      } else {
        offset = characterByteOffset(stringInput, position - 1);
      }
      if (!offset.has_value()) {
        result = stringInput;
        return;
      }
      start = offset.value();
    }
    performReplace(result, stringInput, re, replacement, start);
  }

  // Replaces the matches that start at byte offset 'start' or after.
  void performReplace(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const RE2& re,
      const arg_type<Varchar>& replace,
      size_t start) {
    if (constantReplacementError_) {
      std::rethrow_exception(constantReplacementError_);
    }
    std::string rowReplacement;
    if (!constantReplacement_.has_value()) {
      rowReplacement = prepareRegexpReplaceReplacement(re, replace);
    }
    const auto& processedReplacement = constantReplacement_.has_value()
        ? constantReplacement_.value()
        : rowReplacement;

    std::string prefix(stringInput.data(), start);
    std::string targetString(
        stringInput.data() + start, stringInput.size() - start);

    RE2::GlobalReplace(&targetString, re, processedReplacement);
    result = prefix + targetString;
  }

  RE2& ensurePattern(const arg_type<Varchar>& pattern) {
    if (re_.has_value()) {
      return re_.value();
    }
    // Only Java named groups need rewriting before the cache lookup.
    if (std::string_view(pattern).find("(?<") == std::string_view::npos) {
      return *cache_.findOrCompile(pattern);
    }
    auto processedPattern = prepareRegexpReplacePattern(pattern);
    return *cache_.findOrCompile(StringView(processedPattern));
  }

  // Used when pattern is constant.
  std::optional<RE2> re_;

  // Used when pattern and replacement are constant.
  std::optional<std::string> constantReplacement_;

  // Set instead of 'constantReplacement_' if the constant replacement is
  // invalid. Rethrown for each row that is searched.
  std::exception_ptr constantReplacementError_;

  // Used when pattern is not constant.
  detail::ReCache cache_;
};

} // namespace

// These functions delegate to the RE2-based implementations in
// velox/functions/lib/Re2Functions.h.
std::shared_ptr<exec::VectorFunction> makeRLike(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config) {
  return makeRe2Search(name, inputArgs, config);
}

std::vector<std::shared_ptr<exec::FunctionSignature>> rlikeSignatures() {
  // varchar|unknown, constant varchar|unknown -> boolean
  std::vector<std::shared_ptr<exec::FunctionSignature>> signatures;
  for (const auto* input : {"varchar", "unknown"}) {
    for (const auto* pattern : {"varchar", "unknown"}) {
      signatures.push_back(
          exec::FunctionSignatureBuilder()
              .returnType("boolean")
              .argumentType(input)
              .constantArgumentType(pattern)
              .build());
    }
  }
  return signatures;
}

std::shared_ptr<exec::VectorFunction> makeRegexExtract(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config) {
  return makeRe2Extract(name, inputArgs, config, /*emptyNoMatch=*/true);
}

std::shared_ptr<exec::VectorFunction> makeRegexExtractAll(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config) {
  return makeRe2ExtractAll(
      name, inputArgs, config, /*emptyMatchAdvancesByCharacter=*/true);
}

std::vector<std::shared_ptr<exec::FunctionSignature>>
regexpExtractSignatures() {
  // varchar, constant varchar -> varchar
  // varchar, constant varchar, integer|bigint -> varchar
  std::vector<std::shared_ptr<exec::FunctionSignature>> signatures{
      exec::FunctionSignatureBuilder()
          .returnType("varchar")
          .argumentType("varchar")
          .constantArgumentType("varchar")
          .build()};
  for (const auto* groupId : {"bigint", "integer"}) {
    signatures.push_back(
        exec::FunctionSignatureBuilder()
            .returnType("varchar")
            .argumentType("varchar")
            .constantArgumentType("varchar")
            .argumentType(groupId)
            .build());
  }
  return signatures;
}

void registerRegexpReplace(const std::string& prefix) {
  registerFunction<RegexpReplaceFunction, Varchar, Varchar, Varchar, Varchar>(
      {prefix + "regexp_replace"});
  registerFunction<
      RegexpReplaceFunction,
      Varchar,
      Varchar,
      Varchar,
      Varchar,
      int32_t>({prefix + "regexp_replace"});
}

template <typename T>
struct RegexpInstrFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*stringInput*/,
      const arg_type<Varchar>* pattern) {
    if (pattern) {
      const auto processedPattern = prepareRegexpReplacePattern(*pattern);
      re_.emplace(processedPattern, RE2::Quiet);
      VELOX_USER_CHECK(
          re_->ok(),
          "Invalid regular expression {}: {}.",
          processedPattern,
          re_->error());
    }
    cache_.setMaxCompiledRegexes(config.exprMaxCompiledRegexes());
  }

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern) {
    const re2::StringPiece input(stringInput.data(), stringInput.size());
    const RE2& re = re_.has_value() ? re_.value() : getOrCompileRegex(pattern);

    re2::StringPiece match;
    if (re.Match(input, 0, input.size(), RE2::UNANCHORED, &match, 1)) {
      const size_t byteOffset =
          static_cast<size_t>(match.data() - input.data());
      if (byteOffset == 0) {
        result = 1;
      } else {
        const int64_t charCount =
            functions::stringCore::lengthUnicode(input.data(), byteOffset);
        VELOX_USER_CHECK_LE(
            charCount,
            static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1,
            "regexp_instr: string has too many characters for int32_t result");
        result = static_cast<int32_t>(charCount + 1);
      }
    } else {
      result = 0;
    }
  }

 private:
  const RE2& getOrCompileRegex(const arg_type<Varchar>& pattern) {
    processedPatternBuf_ = prepareRegexpReplacePattern(pattern);
    return *cache_.findOrCompile(StringView(processedPatternBuf_));
  }

  std::optional<RE2> re_;
  detail::ReCache cache_{0};
  std::string processedPatternBuf_;
};

void registerRegexpInstr(const std::string& prefix) {
  registerFunction<RegexpInstrFunction, int32_t, Varchar, Varchar>(
      {prefix + "regexp_instr"});
}

} // namespace facebook::velox::functions::sparksql
