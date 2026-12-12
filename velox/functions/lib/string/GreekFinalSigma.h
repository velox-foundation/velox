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

#include <algorithm>
#include <cstdint>
#include <limits>

#include "folly/CPortability.h"
#include "velox/external/utf8proc/utf8procImpl.h"

namespace facebook::velox::functions {

/// Helper function to check if a character is cased. Compatible with the
/// 'isCased' implementation in 'ConditionalSpecialCasting.java' of JDK, which
/// is used by 'toLowerCase' function in Spark SQL.
FOLLY_ALWAYS_INLINE bool isCased(utf8proc_int32_t ch) {
  auto type = utf8proc_category(ch);
  // Lowercase letter, uppercase letter or titlecase letter.
  if (type == UTF8PROC_CATEGORY_LL || type == UTF8PROC_CATEGORY_LU ||
      type == UTF8PROC_CATEGORY_LT) {
    return true;
  }
  // Modifier letters and special cases.
  if ((ch >= 0x02B0 && ch <= 0x02B8) || (ch >= 0x02C0 && ch <= 0x02C1) ||
      (ch >= 0x02E0 && ch <= 0x02E4) || ch == 0x0345 || ch == 0x037A ||
      (ch >= 0x1D2C && ch <= 0x1D61) || (ch >= 0x2160 && ch <= 0x217F) ||
      (ch >= 0x24B6 && ch <= 0x24E9)) {
    return true;
  }
  return false;
}

namespace detail {

/// Character classes of the word break rules of the JDK ("WordBreakRules" in
/// sun.text.resources.BreakIteratorRules), which a word instance of
/// java.text.BreakIterator for Locale.ROOT uses. A character may belong to
/// several classes.
enum WordBreakClass : uint32_t {
  kLetter = 1 << 0, // <letter-base>: [:L::Mc:] except kanji and kana.
  kDigit = 1 << 1, // <digit-base>: [:N:].
  kMidWord = 1 << 2, // <mid-word>: [:Pd::Pc:\u00ad\u2027\"\'\.].
  kMidNum = 1 << 3, // <mid-num>: [\"\'\,\u066b\.].
  kPreNum = 1 << 4, // <pre-num>: [:Sc:\#\.^\u00a2].
  kPostNum = 1 << 5, // <post-num>: [\%\&\u00a2\u066a\u2030\u2031].
  kWhitespace = 1 << 6, // <ws-base>: [:Zs:\t].
  kCarriageReturn = 1 << 7, // \r.
  kLineSeparator = 1 << 8, // <ls>: [\n\u000c\u2028\u2029].
  kKatakana = 1 << 9, // <kata>.
  kHiragana = 1 << 10, // <hira>.
  kCjkDiacritic = 1 << 11, // <cjk-diacrit>.
  kKanji = 1 << 12, // <kanji>.
  kEnclosing = 1 << 13, // <enclosing>: [:Mn::Me:].
  kDanda = 1 << 14, // <danda>: [\u0964\u0965].
  kBase = 1 << 15, // <base>: [^<enclosing>^[:Cc::Cf::Zl::Zp:]].
  kIgnore = 1 << 16, // <ignore>: [:Cf:]. The rules skip these characters.
  kAny = 1 << 17, // Every character the rules do not skip.
};

/// Returns the WordBreakClass bits of a code point.
FOLLY_ALWAYS_INLINE uint32_t wordBreakClass(utf8proc_int32_t ch) {
  // The soft hyphen is a format character, but <mid-word> names it, so the
  // rules read it as punctuation inside a word instead of skipping it.
  if (ch == 0x00AD) {
    return kMidWord;
  }
  const auto category = utf8proc_category(ch);
  if (category == UTF8PROC_CATEGORY_CF) {
    return kIgnore;
  }
  uint32_t classes = kAny;
  if (ch == 0x3005 || (ch >= 0x4E00 && ch <= 0x9FA5) ||
      (ch >= 0xF900 && ch <= 0xFA2D)) {
    classes |= kKanji;
  }
  if ((ch >= 0x30A1 && ch <= 0x30FA) || ch == 0x30FD || ch == 0x30FE) {
    classes |= kKatakana;
  }
  if ((ch >= 0x3041 && ch <= 0x3094) || ch == 0x309D || ch == 0x309E) {
    classes |= kHiragana;
  }
  if ((ch >= 0x3099 && ch <= 0x309C) || ch == 0x30FB || ch == 0x30FC) {
    classes |= kCjkDiacritic;
  }
  switch (category) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_MC:
      if ((classes & (kKanji | kKatakana | kHiragana | kCjkDiacritic)) == 0) {
        classes |= kLetter;
      }
      break;
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
      classes |= kDigit;
      break;
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_ME:
      classes |= kEnclosing;
      break;
    case UTF8PROC_CATEGORY_PD:
    case UTF8PROC_CATEGORY_PC:
      classes |= kMidWord;
      break;
    case UTF8PROC_CATEGORY_ZS:
      classes |= kWhitespace;
      break;
    case UTF8PROC_CATEGORY_SC:
      if (ch != 0x00A2) {
        classes |= kPreNum;
      }
      break;
    default:
      break;
  }
  switch (ch) {
    case '\t':
      classes |= kWhitespace;
      break;
    case '\r':
      classes |= kCarriageReturn;
      break;
    case '\n':
    case '\f':
    case 0x2028:
    case 0x2029:
      classes |= kLineSeparator;
      break;
    case 0x2027:
      classes |= kMidWord;
      break;
    case '"':
    case '\'':
      classes |= kMidWord | kMidNum;
      break;
    case '.':
      classes |= kMidWord | kMidNum | kPreNum;
      break;
    case ',':
    case 0x066B:
      classes |= kMidNum;
      break;
    case '#':
      classes |= kPreNum;
      break;
    case '%':
    case '&':
    case 0x00A2:
    case 0x066A:
    case 0x2030:
    case 0x2031:
      classes |= kPostNum;
      break;
    case 0x0964:
    case 0x0965:
      classes |= kDanda;
      break;
    default:
      break;
  }
  if ((classes & kEnclosing) == 0 && category != UTF8PROC_CATEGORY_CC &&
      category != UTF8PROC_CATEGORY_ZL && category != UTF8PROC_CATEGORY_ZP) {
    classes |= kBase;
  }
  return classes;
}

/// Splits a UTF-8 string into the words java.text.BreakIterator finds with the
/// JDK's word break rules. Each rule is a regular expression, and a word is the
/// longest match of any of them:
///   .;
///   {<word>}(<number><word>)*{<number>{<post-num>}};
///   <pre-num>(<number><word>)*{<number>{<post-num>}};
///   <ws>*{\r}{<ls>};
///   [<kata><cjk-diacrit>]*;
///   [<hira><cjk-diacrit>]*;
///   <kanji>*;
///   <base><enclosing><enclosing>*;
/// where <word> is <let><let>*(<mid-word><let><let>*)*{<danda>}, <number> is
/// <dgt><dgt>*(<mid-num><dgt><dgt>*)*, and <let>, <dgt> and <ws> are a
/// character of their class followed by any enclosing marks. The rules skip
/// <ignore> characters, and a word never ends before one.
class JavaWordBreaker {
 public:
  /// @param input The UTF-8 string, which must outlive the breaker.
  /// @param length The length of 'input' in bytes.
  JavaWordBreaker(const char* input, size_t length)
      : input_(input), length_(length) {}

  /// Returns the end of the word that starts at 'start'.
  size_t wordEnd(size_t start) const {
    const auto first = charAt(start);
    if (first.classes == 0) {
      return length_;
    }
    // '.' matches any character.
    size_t end = first.end;
    end = std::max(end, matchWordsAndNumbers(start, /*leadingWord=*/true));
    if (first.classes & kPreNum) {
      end =
          std::max(end, matchWordsAndNumbers(first.end, /*leadingWord=*/false));
    }
    end = std::max(end, matchWhitespace(start));
    end = std::max(end, matchRun(start, kKatakana | kCjkDiacritic));
    end = std::max(end, matchRun(start, kHiragana | kCjkDiacritic));
    end = std::max(end, matchRun(start, kKanji));
    if (first.classes & kBase) {
      // <base><enclosing><enclosing>*.
      end = std::max(end, matchUnit(first.end, kEnclosing));
    }
    // Keep the characters the rules skip in the word before them.
    while (end < length_) {
      int size{0};
      const auto ch = codePoint(end, size);
      if (ch == -1 || wordBreakClass(ch) != kIgnore) {
        break;
      }
      end += size;
    }
    return end;
  }

 private:
  static constexpr size_t kNoMatch = 0;

  // A character the rules do not skip.
  struct Char {
    // WordBreakClass bits; 0 at the end of the input.
    uint32_t classes;
    // The byte position after the character.
    size_t end;
  };

  // Decodes the code point at 'pos'. Returns -1 with 'size' 1 for an invalid
  // byte.
  utf8proc_int32_t codePoint(size_t pos, int& size) const {
    const auto ch = utf8proc_codepoint(&input_[pos], input_ + length_, size);
    if (ch == -1) {
      size = 1;
    }
    return ch;
  }

  // Returns the first character at or after 'pos' that the rules do not skip.
  Char charAt(size_t pos) const {
    while (pos < length_) {
      int size{0};
      const auto ch = codePoint(pos, size);
      // An invalid byte breaks words like any other character.
      const auto classes = ch == -1 ? (kAny | kBase) : wordBreakClass(ch);
      if (classes != kIgnore) {
        return {classes, pos + size};
      }
      pos += size;
    }
    return {0, pos};
  }

  // Matches a character of 'unitClass' followed by any enclosing marks.
  // Returns the end of the match, or kNoMatch.
  size_t matchUnit(size_t pos, uint32_t unitClass) const {
    auto character = charAt(pos);
    if ((character.classes & unitClass) == 0) {
      return kNoMatch;
    }
    size_t end = character.end;
    for (character = charAt(end); character.classes & kEnclosing;
         character = charAt(end)) {
      end = character.end;
    }
    return end;
  }

  // Matches <word> ('unitClass' kLetter) or <number> ('unitClass' kDigit).
  size_t matchToken(size_t pos, uint32_t unitClass, uint32_t midClass) const {
    size_t end = matchUnit(pos, unitClass);
    if (end == kNoMatch) {
      return kNoMatch;
    }
    while (true) {
      size_t next = matchUnit(end, unitClass);
      if (next == kNoMatch) {
        const auto mid = charAt(end);
        if (mid.classes & midClass) {
          next = matchUnit(mid.end, unitClass);
        }
      }
      if (next == kNoMatch) {
        break;
      }
      end = next;
    }
    if (unitClass == kLetter) {
      const auto danda = charAt(end);
      if (danda.classes & kDanda) {
        end = danda.end;
      }
    }
    return end;
  }

  // Matches {<word>}(<number><word>)*{<number>{<post-num>}}, without the
  // leading word unless 'leadingWord'.
  size_t matchWordsAndNumbers(size_t pos, bool leadingWord) const {
    size_t end = pos;
    if (leadingWord) {
      const auto word = matchToken(end, kLetter, kMidWord);
      if (word != kNoMatch) {
        end = word;
      }
    }
    while (true) {
      const auto number = matchToken(end, kDigit, kMidNum);
      if (number == kNoMatch) {
        break;
      }
      const auto word = matchToken(number, kLetter, kMidWord);
      if (word != kNoMatch) {
        end = word;
        continue;
      }
      end = number;
      const auto postNum = charAt(end);
      if (postNum.classes & kPostNum) {
        end = postNum.end;
      }
      break;
    }
    return end == pos ? kNoMatch : end;
  }

  // Matches <ws>*{\r}{<ls>}.
  size_t matchWhitespace(size_t pos) const {
    size_t end = pos;
    for (auto next = matchUnit(end, kWhitespace); next != kNoMatch;
         next = matchUnit(end, kWhitespace)) {
      end = next;
    }
    auto character = charAt(end);
    if (character.classes & kCarriageReturn) {
      end = character.end;
      character = charAt(end);
    }
    if (character.classes & kLineSeparator) {
      end = character.end;
    }
    return end == pos ? kNoMatch : end;
  }

  // Matches a run of characters of 'runClasses'.
  size_t matchRun(size_t pos, uint32_t runClasses) const {
    size_t end = pos;
    for (auto character = charAt(end); character.classes & runClasses;
         character = charAt(end)) {
      end = character.end;
    }
    return end == pos ? kNoMatch : end;
  }

  const char* const input_;
  const size_t length_;
};

} // namespace detail

/// Tells whether a Greek capital letter Σ (U+03A3) lower-cases to final sigma
/// (ς) or to regular sigma (σ) as Java's String.toLowerCase decides it, which
/// Spark SQL's lower uses. isFinalCased in ConditionalSpecialCasing.java of the
/// JDK makes Σ final if there is a cased character before it and none after it
/// within the closest word boundaries, which it finds with
/// java.text.BreakIterator. Digits, and connector punctuation such as '_' or
/// dashes between letters, are inside a word. The Final_Sigma condition of the
/// Unicode Standard instead looks past case-ignorable characters only.
///
/// Pass the Σ of a string in order: the string is scanned once.
class FinalSigmaDetector {
 public:
  /// @param input The UTF-8 string, which must outlive the detector.
  /// @param length The length of 'input' in bytes.
  FinalSigmaDetector(const char* input, size_t length)
      : input_(input), length_(length), wordBreaker_(input, length) {}

  /// @param sigmaStartPos The byte position where Σ starts.
  /// @param afterSigmaPos The byte position immediately after Σ.
  bool isFinalSigma(size_t sigmaStartPos, size_t afterSigmaPos) {
    while (segmentEnd_ <= sigmaStartPos) {
      nextSegment();
    }
    const bool casedBefore =
        firstCased_ != kNone && firstCased_ < sigmaStartPos;
    const bool casedAfter = lastCased_ != kNone && lastCased_ >= afterSigmaPos;
    return casedBefore && !casedAfter;
  }

 private:
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();

  // Moves to the next segment: the characters between two positions that
  // isFinalCased sees as word boundaries. isFinalCased asks
  // BreakIterator.isBoundary, which reports a boundary after each
  // supplementary character that does not start the string, since it looks
  // for the next boundary from the low surrogate. So a segment also ends
  // there.
  void nextSegment() {
    const size_t segmentStart = segmentEnd_;
    if (segmentStart >= wordEnd_) {
      wordEnd_ = wordBreaker_.wordEnd(segmentStart);
    }
    segmentEnd_ = wordEnd_;
    firstCased_ = kNone;
    lastCased_ = kNone;
    for (size_t pos = segmentStart; pos < wordEnd_;) {
      int size{0};
      const auto ch = utf8proc_codepoint(&input_[pos], input_ + length_, size);
      if (ch == -1) {
        size = 1;
      } else if (isCased(ch)) {
        if (firstCased_ == kNone) {
          firstCased_ = pos;
        }
        lastCased_ = pos;
      }
      const bool endsSegment = ch >= 0x10000 && pos > 0;
      pos += size;
      if (endsSegment) {
        segmentEnd_ = pos;
        break;
      }
    }
  }

  const char* const input_;
  const size_t length_;
  const detail::JavaWordBreaker wordBreaker_;
  // End of the word that contains the current segment.
  size_t wordEnd_{0};
  // End of the current segment, the one with the last Σ passed in.
  size_t segmentEnd_{0};
  // Byte positions of the first and last cased characters of the current
  // segment, or kNone.
  size_t firstCased_{kNone};
  size_t lastCased_{kNone};
};

/// Write the lowercase form of Greek capital letter Σ (U+03A3) to output.
/// Writes ς (U+03C2) if isFinal is true, otherwise writes σ (U+03C3).
///
/// @param output The output buffer to write to.
/// @param isFinal If true, write final sigma (ς); otherwise write regular
/// sigma (σ).
/// @return The number of bytes written (always 2 for these characters).
FOLLY_ALWAYS_INLINE int writeLowerSigma(char* output, bool isFinal) {
  // ς (U+03C2) = 0xCF 0x82, σ (U+03C3) = 0xCF 0x83
  constexpr utf8proc_int32_t kFinalSigma = 0x03C2;
  constexpr utf8proc_int32_t kRegularSigma = 0x03C3;
  utf8proc_int32_t lowerSigma = isFinal ? kFinalSigma : kRegularSigma;
  return utf8proc_encode_char(
      lowerSigma, reinterpret_cast<unsigned char*>(output));
}

} // namespace facebook::velox::functions
