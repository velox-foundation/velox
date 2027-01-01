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
#include "velox/connectors/paimon/PaimonType.h"

#include <algorithm>
#include <cctype>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {
namespace {

using Kind = PaimonType::Kind;

// Words of the types that Paimon Java's DataType.asSQLString() prints.
struct PaimonTypeName {
  static constexpr std::string_view kBoolean{"BOOLEAN"};
  static constexpr std::string_view kTinyint{"TINYINT"};
  static constexpr std::string_view kSmallint{"SMALLINT"};
  static constexpr std::string_view kInt{"INT"};
  static constexpr std::string_view kBigint{"BIGINT"};
  static constexpr std::string_view kFloat{"FLOAT"};
  static constexpr std::string_view kDouble{"DOUBLE"};
  static constexpr std::string_view kDecimal{"DECIMAL"};
  static constexpr std::string_view kDate{"DATE"};
  static constexpr std::string_view kString{"STRING"};
  static constexpr std::string_view kVarchar{"VARCHAR"};
  static constexpr std::string_view kBytes{"BYTES"};
  static constexpr std::string_view kVarbinary{"VARBINARY"};
  static constexpr std::string_view kBinary{"BINARY"};
  static constexpr std::string_view kTimestamp{"TIMESTAMP"};
  static constexpr std::string_view kArray{"ARRAY"};
  static constexpr std::string_view kMap{"MAP"};
  static constexpr std::string_view kMultiset{"MULTISET"};
  static constexpr std::string_view kRow{"ROW"};

  // Words after the name of a type.
  static constexpr std::string_view kWith{"WITH"};
  static constexpr std::string_view kLocal{"LOCAL"};
  static constexpr std::string_view kTime{"TIME"};
  static constexpr std::string_view kZone{"ZONE"};
  static constexpr std::string_view kNot{"NOT"};
  static constexpr std::string_view kNull{"NULL"};
  static constexpr std::string_view kComment{"COMMENT"};
  static constexpr std::string_view kDefault{"DEFAULT"};
};

// The Velox type that the Paimon types of a name map to.
struct TypeMapping {
  std::string_view name;
  TypePtr veloxType;
  Kind kind{Kind::kOther};
};

// Returns the mappings of all supported Paimon types but DECIMAL, ARRAY, MAP,
// MULTISET and ROW, whose Velox types depend on what follows the name.
const std::vector<TypeMapping>& typeMappings() {
  static const std::vector<TypeMapping> kTypeMappings{
      {PaimonTypeName::kBoolean, BOOLEAN()},
      {PaimonTypeName::kTinyint, TINYINT()},
      {PaimonTypeName::kSmallint, SMALLINT()},
      {PaimonTypeName::kInt, INTEGER()},
      {PaimonTypeName::kBigint, BIGINT()},
      {PaimonTypeName::kFloat, REAL()},
      {PaimonTypeName::kDouble, DOUBLE()},
      {PaimonTypeName::kDate, DATE()},
      {PaimonTypeName::kString, VARCHAR(), Kind::kVarchar},
      {PaimonTypeName::kVarchar, VARCHAR(), Kind::kVarchar},
      {PaimonTypeName::kBytes, VARBINARY(), Kind::kVarbinary},
      {PaimonTypeName::kVarbinary, VARBINARY(), Kind::kVarbinary},
      {PaimonTypeName::kBinary, VARBINARY(), Kind::kBinary},
      {PaimonTypeName::kTimestamp, TIMESTAMP(), Kind::kTimestamp},
  };
  return kTypeMappings;
}

// Parses the Paimon type 'text' of a column along its Velox type 'veloxType',
// which tells the number of the fields of rows.
class PaimonTypeParser {
 public:
  PaimonTypeParser(std::string_view text, const TypePtr& veloxType)
      : text_{text}, veloxType_{veloxType} {}

  PaimonType parse() {
    auto type = parseType(veloxType_);
    skipSpaces();
    if (position_ != text_.size()) {
      fail();
    }
    return type;
  }

 private:
  [[noreturn]] void fail() const {
    VELOX_USER_FAIL(
        "Cannot parse Paimon type at position {}: {}", position_, text_);
  }

  // Fails unless 'matches', which tells whether the type at the position maps
  // to its Velox type.
  void checkVeloxType(bool matches) const {
    VELOX_USER_CHECK(
        matches,
        "Paimon type must map to the Velox type of its column: Paimon type {}, "
        "Velox type {}",
        text_,
        veloxType_->toString());
  }

  void skipSpaces() {
    while (position_ < text_.size() && text_[position_] == ' ') {
      ++position_;
    }
  }

  // Moves past the next word and returns it in uppercase, as Paimon Java reads
  // keywords, or returns an empty string if no word follows.
  std::string nextWord() {
    skipSpaces();
    std::string word;
    while (position_ < text_.size() &&
           (std::isalnum(static_cast<unsigned char>(text_[position_])) ||
            text_[position_] == '_')) {
      word.push_back(
          static_cast<char>(
              std::toupper(static_cast<unsigned char>(text_[position_]))));
      ++position_;
    }
    return word;
  }

  // Moves past the next word if it is 'expected'. Returns whether it did.
  bool acceptWord(std::string_view expected) {
    const auto start = position_;
    if (nextWord() == expected) {
      return true;
    }
    position_ = start;
    return false;
  }

  void expectWord(std::string_view expected) {
    if (!acceptWord(expected)) {
      fail();
    }
  }

  // Moves past the next character if it is 'expected'. Returns whether it did.
  bool accept(char expected) {
    skipSpaces();
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!accept(expected)) {
      fail();
    }
  }

  // Moves past the next number, of digits, and returns it. Fails if it is
  // larger than 'maxValue'.
  int32_t nextNumber(int32_t maxValue) {
    skipSpaces();
    const auto start = position_;
    int64_t value{0};
    while (position_ < text_.size() &&
           std::isdigit(static_cast<unsigned char>(text_[position_]))) {
      value = value * 10 + (text_[position_] - '0');
      if (value > maxValue) {
        fail();
      }
      ++position_;
    }
    if (position_ == start) {
      fail();
    }
    return static_cast<int32_t>(value);
  }

  // Moves past the length or precision in parentheses that follows the name of
  // a type, and returns it.
  int32_t nextParameter(int32_t maxValue) {
    expect('(');
    const auto value = nextNumber(maxValue);
    expect(')');
    return value;
  }

  // Moves past the end of a quoted text whose opening 'quote' it moved past.
  // Two quotes in a row stand for one.
  void skipQuoted(char quote) {
    while (true) {
      if (position_ == text_.size()) {
        fail();
      }
      if (text_[position_++] != quote) {
        continue;
      }
      if (position_ == text_.size() || text_[position_] != quote) {
        return;
      }
      ++position_;
    }
  }

  // Moves past the name of a field of a row, which Paimon Java prints in
  // backquotes.
  void skipFieldName() {
    expect('`');
    skipQuoted('`');
  }

  // Moves past the comment and the default value of a field of a row, if any.
  // Paimon Java prints the default value as it is, so one that has a ',' or '>'
  // fails to parse.
  void skipCommentAndDefault() {
    if (acceptWord(PaimonTypeName::kComment)) {
      expect('\'');
      skipQuoted('\'');
    }
    if (acceptWord(PaimonTypeName::kDefault)) {
      const auto end = text_.find_first_of(",>", position_);
      position_ = end == std::string_view::npos ? text_.size() : end;
    }
  }

  PaimonType parseType(const TypePtr& veloxType) {
    PaimonType type{.veloxType = veloxType};
    const auto name = nextWord();
    if (name.empty()) {
      fail();
    }
    if (name == PaimonTypeName::kRow) {
      parseRow(type);
    } else if (name == PaimonTypeName::kArray) {
      checkVeloxType(veloxType->kind() == TypeKind::ARRAY);
      expect('<');
      type.children.emplace_back(parseType(veloxType->childAt(0)));
      expect('>');
    } else if (name == PaimonTypeName::kMap) {
      checkVeloxType(veloxType->kind() == TypeKind::MAP);
      expect('<');
      type.children.emplace_back(parseType(veloxType->childAt(0)));
      expect(',');
      type.children.emplace_back(parseType(veloxType->childAt(1)));
      expect('>');
    } else if (name == PaimonTypeName::kMultiset) {
      type.kind = Kind::kMultiset;
      checkVeloxType(veloxType->kind() == TypeKind::MAP);
      checkVeloxType(*veloxType->childAt(1) == *INTEGER());
      expect('<');
      type.children.emplace_back(parseType(veloxType->childAt(0)));
      expect('>');
      type.children.emplace_back(
          PaimonType{.veloxType = veloxType->childAt(1)});
    } else if (name == PaimonTypeName::kDecimal) {
      parseDecimal(type);
    } else {
      parseMappedType(name, type);
    }
    if (acceptWord(PaimonTypeName::kNot)) {
      expectWord(PaimonTypeName::kNull);
    }
    return type;
  }

  // The functions below parse the rest of a type whose name they moved past
  // into 'type', which has its Velox type.

  void parseRow(PaimonType& type) {
    checkVeloxType(type.veloxType->kind() == TypeKind::ROW);
    expect('<');
    for (column_index_t i = 0; i < type.veloxType->size(); ++i) {
      if (i > 0) {
        expect(',');
      }
      skipFieldName();
      type.children.emplace_back(parseType(type.veloxType->childAt(i)));
      skipCommentAndDefault();
    }
    expect('>');
  }

  void parseDecimal(PaimonType& type) {
    expect('(');
    const auto precision = nextNumber(LongDecimalType::kMaxPrecision);
    if (precision == 0) {
      fail();
    }
    expect(',');
    const auto scale = nextNumber(precision);
    expect(')');
    checkVeloxType(*type.veloxType == *DECIMAL(precision, scale));
  }

  void parseMappedType(std::string_view name, PaimonType& type) {
    const auto& mappings = typeMappings();
    const auto mapping = std::find_if(
        mappings.begin(), mappings.end(), [&](const TypeMapping& candidate) {
          return candidate.name == name;
        });
    if (mapping == mappings.end()) {
      VELOX_NYI(
          "Paimon type is not supported yet: {}, column type {}", name, text_);
    }
    checkVeloxType(*type.veloxType == *mapping->veloxType);
    type.kind = mapping->kind;
    if (type.kind == Kind::kTimestamp) {
      type.precision = nextParameter(kMaxTimestampPrecision);
      if (acceptWord(PaimonTypeName::kWith)) {
        expectWord(PaimonTypeName::kLocal);
        expectWord(PaimonTypeName::kTime);
        expectWord(PaimonTypeName::kZone);
        type.kind = Kind::kLocalZonedTimestamp;
      }
    } else if (type.kind != Kind::kOther) {
      type.length =
          name == PaimonTypeName::kString || name == PaimonTypeName::kBytes
          ? PaimonType::kMaxLength
          : nextParameter(PaimonType::kMaxLength);
    }
  }

  const std::string_view text_;
  const TypePtr& veloxType_;
  size_t position_{0};
};

// Returns 'name' in backquotes, with each backquote in it doubled, as Paimon
// Java prints the names of fields.
std::string quoteFieldName(std::string_view name) {
  std::string quoted{'`'};
  for (const auto character : name) {
    if (character == '`') {
      quoted.push_back('`');
    }
    quoted.push_back(character);
  }
  quoted.push_back('`');
  return quoted;
}

} // namespace

// static
PaimonType PaimonType::parse(
    std::string_view paimonType,
    const TypePtr& veloxType) {
  return PaimonTypeParser(paimonType, veloxType).parse();
}

// static
PaimonType PaimonType::fromVelox(
    const TypePtr& veloxType,
    int32_t timestampPrecision) {
  PaimonType type{.veloxType = veloxType};
  if (*veloxType == *VARCHAR()) {
    type.kind = Kind::kVarchar;
    type.length = kMaxLength;
  } else if (*veloxType == *VARBINARY()) {
    type.kind = Kind::kVarbinary;
    type.length = kMaxLength;
  } else if (*veloxType == *TIMESTAMP()) {
    type.kind = Kind::kTimestamp;
    type.precision = timestampPrecision;
  }
  type.children.reserve(veloxType->size());
  for (uint32_t i = 0; i < veloxType->size(); ++i) {
    type.children.emplace_back(
        fromVelox(veloxType->childAt(i), timestampPrecision));
  }
  return type;
}

std::string PaimonType::toString() const {
  switch (kind) {
    case Kind::kVarchar:
      return length == kMaxLength
          ? std::string(PaimonTypeName::kString)
          : fmt::format("{}({})", PaimonTypeName::kVarchar, length);
    case Kind::kBinary:
      return fmt::format("{}({})", PaimonTypeName::kBinary, length);
    case Kind::kVarbinary:
      return length == kMaxLength
          ? std::string(PaimonTypeName::kBytes)
          : fmt::format("{}({})", PaimonTypeName::kVarbinary, length);
    case Kind::kTimestamp:
      return fmt::format("{}({})", PaimonTypeName::kTimestamp, precision);
    case Kind::kLocalZonedTimestamp:
      return fmt::format(
          "{}({}) {} {} {} {}",
          PaimonTypeName::kTimestamp,
          precision,
          PaimonTypeName::kWith,
          PaimonTypeName::kLocal,
          PaimonTypeName::kTime,
          PaimonTypeName::kZone);
    case Kind::kMultiset:
      return fmt::format(
          "{}<{}>", PaimonTypeName::kMultiset, children[0].toString());
    case Kind::kOther:
      break;
  }
  if (veloxType->isDecimal()) {
    const auto [decimalPrecision, scale] = getDecimalPrecisionScale(*veloxType);
    return fmt::format(
        "{}({}, {})", PaimonTypeName::kDecimal, decimalPrecision, scale);
  }
  if (veloxType->isArray()) {
    return fmt::format(
        "{}<{}>", PaimonTypeName::kArray, children[0].toString());
  }
  if (veloxType->isMap()) {
    return fmt::format(
        "{}<{}, {}>",
        PaimonTypeName::kMap,
        children[0].toString(),
        children[1].toString());
  }
  if (veloxType->isRow()) {
    const auto& names = veloxType->asRow().names();
    std::vector<std::string> fields;
    fields.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
      fields.emplace_back(
          fmt::format(
              "{} {}", quoteFieldName(names[i]), children[i].toString()));
    }
    return fmt::format("{}<{}>", PaimonTypeName::kRow, fmt::join(fields, ", "));
  }
  for (const auto& mapping : typeMappings()) {
    if (mapping.kind == Kind::kOther && *mapping.veloxType == *veloxType) {
      return std::string(mapping.name);
    }
  }
  // No Paimon type maps to the Velox type.
  return veloxType->toString();
}

} // namespace facebook::velox::connector::paimon
