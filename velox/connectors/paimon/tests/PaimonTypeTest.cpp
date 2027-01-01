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

#include <cstdint>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

using Kind = PaimonType::Kind;

TEST(PaimonTypeTest, supportedTypes) {
  struct TestParam {
    std::string paimonType;
    TypePtr veloxType;
    Kind kind{Kind::kOther};
    int32_t length{0};
    int32_t precision{0};

    std::string debugString() const {
      return fmt::format(
          "paimonType {}, veloxType {}", paimonType, veloxType->toString());
    }
  };
  const std::vector<TestParam> testSettings{
      {"BOOLEAN", BOOLEAN()},
      {"TINYINT", TINYINT()},
      {"SMALLINT", SMALLINT()},
      {"INT", INTEGER()},
      {"BIGINT", BIGINT()},
      {"FLOAT", REAL()},
      {"DOUBLE", DOUBLE()},
      {"DECIMAL(10, 2)", DECIMAL(10, 2)},
      {"DECIMAL(38, 0)", DECIMAL(38, 0)},
      {"DATE", DATE()},
      {"STRING", VARCHAR(), Kind::kVarchar, PaimonType::kMaxLength},
      {"VARCHAR(10)", VARCHAR(), Kind::kVarchar, 10},
      {"BYTES", VARBINARY(), Kind::kVarbinary, PaimonType::kMaxLength},
      {"VARBINARY(5)", VARBINARY(), Kind::kVarbinary, 5},
      {"BINARY(4)", VARBINARY(), Kind::kBinary, 4},
      {"TIMESTAMP(0)", TIMESTAMP(), Kind::kTimestamp, 0, 0},
      {"TIMESTAMP(9)", TIMESTAMP(), Kind::kTimestamp, 0, 9},
      {"TIMESTAMP(6) WITH LOCAL TIME ZONE",
       TIMESTAMP(),
       Kind::kLocalZonedTimestamp,
       0,
       6},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    for (const auto& suffix : {"", " NOT NULL"}) {
      const auto type =
          PaimonType::parse(testData.paimonType + suffix, testData.veloxType);
      EXPECT_EQ(*type.veloxType, *testData.veloxType);
      EXPECT_EQ(type.kind, testData.kind);
      EXPECT_EQ(type.length, testData.length);
      EXPECT_EQ(type.precision, testData.precision);
      EXPECT_TRUE(type.children.empty());
      EXPECT_EQ(type.toString(), testData.paimonType);
    }
  }
}

TEST(PaimonTypeTest, nestedTypes) {
  struct TestParam {
    std::string paimonType;
    TypePtr veloxType;
    std::string expected;

    std::string debugString() const {
      return fmt::format(
          "paimonType {}, veloxType {}", paimonType, veloxType->toString());
    }
  };
  const std::vector<TestParam> testSettings{
      {"ARRAY<TIMESTAMP(3) NOT NULL>",
       ARRAY(TIMESTAMP()),
       "ARRAY<TIMESTAMP(3)>"},
      {"MAP<STRING NOT NULL, ARRAY<BINARY(2)>> NOT NULL",
       MAP(VARCHAR(), ARRAY(VARBINARY())),
       "MAP<STRING, ARRAY<BINARY(2)>>"},
      // A multiset is a map of its elements to their counts.
      {"MULTISET<VARCHAR(3) NOT NULL>",
       MAP(VARCHAR(), INTEGER()),
       "MULTISET<VARCHAR(3)>"},
      {"ROW<>", ROW({}), "ROW<>"},
      // The names of the fields come from the Velox type.
      {"ROW<`A` INT NOT NULL, `b``c` DECIMAL(5, 1)>",
       ROW({{"a", INTEGER()}, {"b`c", DECIMAL(5, 1)}}),
       "ROW<`a` INT, `b``c` DECIMAL(5, 1)>"},
      {"ROW<`a` INT COMMENT 'it''s, or not>' DEFAULT 5, `b` STRING NOT NULL "
       "DEFAULT x y>",
       ROW({{"a", INTEGER()}, {"b", VARCHAR()}}),
       "ROW<`a` INT, `b` STRING>"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto type =
        PaimonType::parse(testData.paimonType, testData.veloxType);
    EXPECT_EQ(*type.veloxType, *testData.veloxType);
    ASSERT_EQ(type.children.size(), testData.veloxType->size());
    for (uint32_t i = 0; i < type.children.size(); ++i) {
      EXPECT_EQ(*type.children[i].veloxType, *testData.veloxType->childAt(i));
    }
    EXPECT_EQ(type.toString(), testData.expected);
  }
}

TEST(PaimonTypeTest, unsupportedTypes) {
  struct TestParam {
    std::string paimonType;
    TypePtr veloxType;
    std::string error;

    std::string debugString() const {
      return fmt::format("paimonType {}", paimonType);
    }
  };
  const std::vector<TestParam> testSettings{
      {"CHAR(3) NOT NULL",
       VARCHAR(),
       "Paimon type is not supported yet: CHAR, column type CHAR(3) NOT NULL"},
      {"TIME(0)",
       INTEGER(),
       "Paimon type is not supported yet: TIME, column type TIME(0)"},
      {"VARIANT",
       VARBINARY(),
       "Paimon type is not supported yet: VARIANT, column type VARIANT"},
      {"BLOB",
       VARBINARY(),
       "Paimon type is not supported yet: BLOB, column type BLOB"},
      {"VECTOR<FLOAT, 3>",
       ARRAY(REAL()),
       "Paimon type is not supported yet: VECTOR, column type VECTOR<FLOAT, 3>"},
      {"ROW<`a` INT, `b` ARRAY<CHAR(3)>>",
       ROW({{"a", INTEGER()}, {"b", ARRAY(VARCHAR())}}),
       "Paimon type is not supported yet: CHAR, column type ROW<`a` INT, `b` "
       "ARRAY<CHAR(3)>>"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_THROW_CODE(
        PaimonType::parse(testData.paimonType, testData.veloxType),
        error_code::kNotImplemented,
        testData.error);
  }
}

TEST(PaimonTypeTest, invalidTypes) {
  struct TestParam {
    std::string paimonType;
    TypePtr veloxType;
    std::string error;

    std::string debugString() const {
      return fmt::format(
          "paimonType {}, veloxType {}", paimonType, veloxType->toString());
    }
  };
  const std::vector<TestParam> testSettings{
      {"INT",
       BIGINT(),
       "Paimon type must map to the Velox type of its column: Paimon "
       "type INT, Velox type BIGINT"},
      {"INT",
       DATE(),
       "Paimon type must map to the Velox type of its column: Paimon "
       "type INT, Velox type DATE"},
      {"DECIMAL(10, 2)",
       DECIMAL(10, 3),
       "Paimon type must map to the Velox type of its column: Paimon "
       "type DECIMAL(10, 2), Velox type DECIMAL(10, 3)"},
      {"ARRAY<INT>",
       ARRAY(BIGINT()),
       "Paimon type must map to the Velox type of its column: Paimon "
       "type ARRAY<INT>, Velox type ARRAY<BIGINT>"},
      {"MULTISET<INT>",
       MAP(INTEGER(), BIGINT()),
       "Paimon type must map to the Velox type of its column: Paimon "
       "type MULTISET<INT>, Velox type MAP<INTEGER,BIGINT>"},
      {"", INTEGER(), "Cannot parse Paimon type at position 0: "},
      {"INT x", INTEGER(), "Cannot parse Paimon type at position 4: INT x"},
      {"VARCHAR", VARCHAR(), "Cannot parse Paimon type at position 7: VARCHAR"},
      {"VARCHAR(10",
       VARCHAR(),
       "Cannot parse Paimon type at position 10: VARCHAR(10"},
      {"VARCHAR(3000000000)",
       VARCHAR(),
       "Cannot parse Paimon type at position 17: VARCHAR(3000000000)"},
      {"TIMESTAMP(10)",
       TIMESTAMP(),
       "Cannot parse Paimon type at position 11: TIMESTAMP(10)"},
      {"DECIMAL(0, 0)",
       DECIMAL(1, 0),
       "Cannot parse Paimon type at position 9: DECIMAL(0, 0)"},
      {"DECIMAL(2, 3)",
       DECIMAL(3, 2),
       "Cannot parse Paimon type at position 11: DECIMAL(2, 3)"},
      {"ROW<`a` INT>",
       ROW({"a", "b"}, INTEGER()),
       "Cannot parse Paimon type at position 11: ROW<`a` INT>"},
      {"ROW<`a` INT, `b` INT>",
       ROW({"a"}, INTEGER()),
       "Cannot parse Paimon type at position 11: ROW<`a` INT, `b` INT>"},
      // Paimon Java prints default values as they are.
      {"ROW<`a` STRING DEFAULT x,y>",
       ROW({"a"}, VARCHAR()),
       "Cannot parse Paimon type at position 24: ROW<`a` STRING DEFAULT x,y>"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_THROW(
        PaimonType::parse(testData.paimonType, testData.veloxType),
        testData.error);
  }
}

TEST(PaimonTypeTest, fromVelox) {
  const auto veloxType = ROW({
      {"i", INTEGER()},
      {"s", VARCHAR()},
      {"m", MAP(VARBINARY(), ARRAY(TIMESTAMP()))},
  });
  EXPECT_EQ(
      PaimonType::fromVelox(veloxType).toString(),
      "ROW<`i` INT, `s` STRING, `m` MAP<BYTES, ARRAY<TIMESTAMP(9)>>>");
  const auto type =
      PaimonType::fromVelox(veloxType, /*timestampPrecision=*/3).toString();
  EXPECT_EQ(
      type, "ROW<`i` INT, `s` STRING, `m` MAP<BYTES, ARRAY<TIMESTAMP(3)>>>");
  EXPECT_EQ(PaimonType::parse(type, veloxType).toString(), type);
}

} // namespace
} // namespace facebook::velox::connector::paimon
