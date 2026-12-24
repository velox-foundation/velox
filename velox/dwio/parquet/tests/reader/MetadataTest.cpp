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

#include "velox/dwio/parquet/reader/Metadata.h"

#include <gtest/gtest.h>
#include "velox/dwio/parquet/thrift/ParquetThrift.h"

namespace facebook::velox::parquet {

namespace {

// Long enough to defeat the small-string optimization on libstdc++,
// libc++, and MSVC, so heap accounting is exercised.
const std::string kLongString(64, 'x');

size_t estimateColumnSize(const thrift::ColumnChunk& column) {
  return ColumnChunkMetaDataPtr(&column).estimateColumnMetadataSize();
}

size_t estimateFileSize(const thrift::FileMetaData& metadata) {
  return FileMetaDataPtr(&metadata).estimateFileMetadataSize();
}

} // namespace

// An empty ColumnChunk has no heap-backed payloads; the estimate must
// equal sizeof(thrift::ColumnChunk) and never double-count inline
// sub-structs like ColumnMetaData or ColumnCryptoMetaData.
TEST(MetadataTest, emptyColumnChunkIsSizeofOnly) {
  thrift::ColumnChunk column;
  EXPECT_EQ(estimateColumnSize(column), sizeof(thrift::ColumnChunk));
}

// file_path is a heap-allocated string on ColumnChunk; setting it must
// add exactly the string capacity.
TEST(MetadataTest, columnChunkAccountsFilePath) {
  thrift::ColumnChunk column;
  column.file_path() = kLongString;
  EXPECT_EQ(
      estimateColumnSize(column),
      sizeof(thrift::ColumnChunk) + column.file_path()->capacity());
}

// SSO strings live inline in the std::string object, which is already
// covered by sizeof(ColumnChunk). The estimator must not add their
// capacity on top.
TEST(MetadataTest, columnChunkSkipsSsoFilePath) {
  thrift::ColumnChunk column;
  // Short string fits in SSO buffer on all supported standard libraries.
  column.file_path() = "short";
  EXPECT_EQ(estimateColumnSize(column), sizeof(thrift::ColumnChunk));
}

// encrypted_column_metadata is a heap-allocated string on ColumnChunk.
TEST(MetadataTest, columnChunkAccountsEncryptedColumnMetadata) {
  thrift::ColumnChunk column;
  column.encrypted_column_metadata() = kLongString;
  EXPECT_EQ(
      estimateColumnSize(column),
      sizeof(thrift::ColumnChunk) +
          column.encrypted_column_metadata()->capacity());
}

// meta_data.encodings is a heap-allocated vector; each element is a
// fixed-size enum.
TEST(MetadataTest, columnChunkAccountsEncodings) {
  thrift::ColumnChunk column;
  column.meta_data().ensure().encodings()->push_back(thrift::Encoding::PLAIN);
  column.meta_data()->encodings()->push_back(thrift::Encoding::RLE);
  EXPECT_EQ(
      estimateColumnSize(column),
      sizeof(thrift::ColumnChunk) + 2 * sizeof(thrift::Encoding));
}

// meta_data.path_in_schema is a heap-allocated vector of strings; the
// vector buffer plus the heap part of each string must be counted.
TEST(MetadataTest, columnChunkAccountsPathInSchema) {
  thrift::ColumnChunk column;
  column.meta_data().ensure().path_in_schema()->push_back(kLongString);
  column.meta_data()->path_in_schema()->push_back(kLongString);
  size_t expected = sizeof(thrift::ColumnChunk) +
      column.meta_data()->path_in_schema()->size() * sizeof(std::string);
  for (const auto& path : *column.meta_data()->path_in_schema()) {
    expected += path.capacity();
  }
  EXPECT_EQ(estimateColumnSize(column), expected);
}

// meta_data.key_value_metadata: each KeyValue holds two heap strings.
TEST(MetadataTest, columnChunkAccountsKeyValueMetadata) {
  thrift::ColumnChunk column;
  thrift::KeyValue kv;
  kv.key() = kLongString;
  kv.value() = kLongString;
  column.meta_data().ensure().key_value_metadata().ensure().push_back(kv);
  const auto& keyValueMetadata = *column.meta_data()->key_value_metadata();
  size_t expected = sizeof(thrift::ColumnChunk) +
      keyValueMetadata.size() * sizeof(thrift::KeyValue) +
      keyValueMetadata[0].key()->capacity() +
      keyValueMetadata[0].value()->capacity();
  EXPECT_EQ(estimateColumnSize(column), expected);
}

// Statistics is an optional member of ColumnMetaData; only its heap-backed
// min/max strings should be added. The struct itself must not be
// double-counted on top of sizeof(ColumnChunk).
TEST(MetadataTest, columnChunkAccountsStatisticsHeapOnly) {
  thrift::ColumnChunk column;
  auto& stats = column.meta_data().ensure().statistics().ensure();
  stats.min() = kLongString;
  stats.max() = kLongString;
  stats.min_value() = kLongString;
  stats.max_value() = kLongString;
  size_t expected = sizeof(thrift::ColumnChunk) + stats.min()->capacity() +
      stats.max()->capacity() + stats.min_value()->capacity() +
      stats.max_value()->capacity();
  EXPECT_EQ(estimateColumnSize(column), expected);
}

TEST(MetadataTest, stringStatisticsRequireTrustedBounds) {
  struct Case {
    std::optional<std::string> min;
    std::optional<std::string> max;
    bool typeOrder;
    std::optional<std::string> expectedMin;
    std::optional<std::string> expectedMax;
  };
  const std::vector<Case> cases = {
      {"m", "n", true, "m", "n"},
      {"m", "n", false, std::nullopt, std::nullopt},
      {std::nullopt, std::nullopt, true, std::nullopt, std::nullopt},
      {"n", "m", true, std::nullopt, std::nullopt},
      {"", "n", true, "", "n"},
      {"m", std::nullopt, true, "m", std::nullopt},
      {std::nullopt, "n", true, std::nullopt, "n"},
  };
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    for (const auto physicalType :
         {thrift::Type::BYTE_ARRAY, thrift::Type::FIXED_LEN_BYTE_ARRAY}) {
      for (const auto& testCase : cases) {
        thrift::ColumnChunk column;
        auto& metadata = column.meta_data().ensure();
        metadata.type() = physicalType;
        auto& stats = metadata.statistics().ensure();
        stats.min() = "legacy-min";
        stats.max() = "legacy-max";
        stats.null_count() = 1;
        if (testCase.min) {
          stats.min_value() = *testCase.min;
        }
        if (testCase.max) {
          stats.max_value() = *testCase.max;
        }
        auto result =
            ColumnChunkMetaDataPtr(&column, testCase.typeOrder)
                .getColumnStatistics(type, 3, std::nullopt, std::nullopt);
        const auto* strings =
            dynamic_cast<const dwio::common::StringColumnStatistics*>(
                result.get());
        ASSERT_NE(strings, nullptr);
        EXPECT_EQ(strings->getMinimum(), testCase.expectedMin);
        EXPECT_EQ(strings->getMaximum(), testCase.expectedMax);
        EXPECT_EQ(strings->getNumberOfValues(), 2);
        EXPECT_EQ(strings->hasNull(), true);
      }
    }
  }
}

TEST(MetadataTest, stringStatisticsRequireByteOrder) {
  thrift::ColumnChunk column;
  auto& metadata = column.meta_data().ensure();
  metadata.type() = thrift::Type::BYTE_ARRAY;
  auto& stats = metadata.statistics().ensure();
  stats.min_value() = "a";
  stats.max_value() = "z";
  stats.null_count() = 1;
  auto check = [&](std::optional<thrift::ConvertedType> converted,
                   const std::optional<thrift::LogicalType>& logical,
                   bool expected) {
    for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
      auto result = ColumnChunkMetaDataPtr(&column, true)
                        .getColumnStatistics(type, 3, converted, logical);
      const auto* strings =
          dynamic_cast<const dwio::common::StringColumnStatistics*>(
              result.get());
      ASSERT_NE(strings, nullptr);
      EXPECT_EQ(strings->getMinimum().has_value(), expected);
      EXPECT_EQ(strings->getMaximum().has_value(), expected);
      EXPECT_EQ(strings->getNumberOfValues(), 2);
      EXPECT_EQ(strings->hasNull(), true);
    }
  };
  check(std::nullopt, std::nullopt, true);
  for (auto converted :
       {thrift::ConvertedType::UTF8,
        thrift::ConvertedType::ENUM,
        thrift::ConvertedType::JSON,
        thrift::ConvertedType::BSON}) {
    check(converted, std::nullopt, true);
  }
  for (auto converted :
       {thrift::ConvertedType::DECIMAL, thrift::ConvertedType::INTERVAL}) {
    check(converted, std::nullopt, false);
  }
  thrift::LogicalType logical;
  // A present but empty union can represent an unknown logical annotation.
  check(std::nullopt, logical, false);
  check(thrift::ConvertedType::UTF8, logical, false);
  logical.set_STRING();
  check(thrift::ConvertedType::UTF8, logical, true);
  check(thrift::ConvertedType::DECIMAL, logical, false);
  logical.set_ENUM();
  check(std::nullopt, logical, true);
  logical.set_JSON();
  check(std::nullopt, logical, true);
  logical.set_BSON();
  check(std::nullopt, logical, true);
  logical.set_UUID();
  metadata.type() = thrift::Type::FIXED_LEN_BYTE_ARRAY;
  check(std::nullopt, logical, true);
  logical.set_DECIMAL();
  check(std::nullopt, logical, false);
  logical.set_UNKNOWN();
  check(std::nullopt, logical, false);
}

TEST(MetadataTest, stringStatisticsWithoutColumnOrder) {
  thrift::ColumnChunk column;
  auto& metadata = column.meta_data().ensure();
  metadata.type() = thrift::Type::BYTE_ARRAY;
  auto& stats = metadata.statistics().ensure();
  stats.min_value() = "a";
  stats.max_value() = "z";
  thrift::LogicalType logical;
  logical.set_STRING();
  for (auto includeAnnotations : {false, true}) {
    auto columnPtr = ColumnChunkMetaDataPtr(&column);
    auto result = includeAnnotations
        ? columnPtr.getColumnStatistics(
              VARCHAR(), 3, thrift::ConvertedType::UTF8, logical)
        : columnPtr.getColumnStatistics(VARCHAR(), 3);
    const auto* strings =
        dynamic_cast<const dwio::common::StringColumnStatistics*>(result.get());
    ASSERT_NE(strings, nullptr);
    EXPECT_FALSE(strings->getMinimum().has_value());
    EXPECT_FALSE(strings->getMaximum().has_value());
  }
}

// A chunk reached through the file inherits the file's column order, so the
// accessor that takes no explicit order still reports string bounds.
TEST(MetadataTest, chunkInheritsColumnOrderFromFile) {
  thrift::FileMetaData file;
  auto& rowGroup = file.row_groups().ensure().emplace_back();
  auto& column = rowGroup.columns().ensure().emplace_back();
  auto& columnMetaData = column.meta_data().ensure();
  columnMetaData.type() = thrift::Type::BYTE_ARRAY;
  auto& stats = columnMetaData.statistics().ensure();
  stats.min_value() = "a";
  stats.max_value() = "z";

  auto checkBounds = [&](std::optional<bool> typeOrdered, bool expected) {
    file.column_orders().reset();
    if (typeOrdered.has_value()) {
      auto& orders = file.column_orders().ensure();
      orders.emplace_back();
      if (*typeOrdered) {
        orders.back().set_TYPE_ORDER();
      }
    }
    auto result =
        FileMetaDataPtr(&file).rowGroup(0).columnChunk(0).getColumnStatistics(
            VARCHAR(), 3);
    const auto* strings =
        dynamic_cast<const dwio::common::StringColumnStatistics*>(result.get());
    ASSERT_NE(strings, nullptr);
    EXPECT_EQ(strings->getMinimum().has_value(), expected);
    EXPECT_EQ(strings->getMaximum().has_value(), expected);
  };
  checkBounds(std::nullopt, false);
  checkBounds(false, false);
  checkBounds(true, true);
}

// Statistics with no isset must contribute nothing beyond sizeof(CC).
TEST(MetadataTest, columnChunkSkipsStatisticsWhenNotSet) {
  thrift::ColumnChunk column;
  EXPECT_EQ(estimateColumnSize(column), sizeof(thrift::ColumnChunk));
}

// An empty FileMetaData estimate must equal sizeof(thrift::FileMetaData)
// and never double-count inline sub-structs.
TEST(MetadataTest, emptyFileMetaDataIsSizeofOnly) {
  thrift::FileMetaData metadata;
  EXPECT_EQ(estimateFileSize(metadata), sizeof(thrift::FileMetaData));
}

// Schema is a heap vector of SchemaElement; each element's name string
// must be counted on top of the inline element bytes.
TEST(MetadataTest, fileMetaDataAccountsSchema) {
  thrift::FileMetaData metadata;
  thrift::SchemaElement element;
  element.name() = kLongString;
  metadata.schema()->push_back(element);
  metadata.schema()->push_back(element);
  size_t expected = sizeof(thrift::FileMetaData) +
      metadata.schema()->size() * sizeof(thrift::SchemaElement) +
      (*metadata.schema())[0].name()->capacity() +
      (*metadata.schema())[1].name()->capacity();
  EXPECT_EQ(estimateFileSize(metadata), expected);
}

// Each RowGroup's columns vector and its element heap payloads must
// flow into the file-level estimate.
TEST(MetadataTest, fileMetaDataAccountsRowGroupColumns) {
  thrift::FileMetaData metadata;
  thrift::RowGroup rowGroup;
  thrift::ColumnChunk column;
  column.file_path() = kLongString;
  rowGroup.columns()->push_back(column);
  rowGroup.columns()->push_back(column);
  metadata.row_groups()->push_back(rowGroup);
  size_t expected = sizeof(thrift::FileMetaData) +
      metadata.row_groups()->size() * sizeof(thrift::RowGroup);
  for (const auto& group : *metadata.row_groups()) {
    for (const auto& col : *group.columns()) {
      expected += estimateColumnSize(col);
    }
  }
  EXPECT_EQ(estimateFileSize(metadata), expected);
}

// created_by is a heap string on FileMetaData.
TEST(MetadataTest, fileMetaDataAccountsCreatedBy) {
  thrift::FileMetaData metadata;
  metadata.created_by() = kLongString;
  EXPECT_EQ(
      estimateFileSize(metadata),
      sizeof(thrift::FileMetaData) + metadata.created_by()->capacity());
}

// key_value_metadata uses the same per-element accounting as on
// ColumnChunk.
TEST(MetadataTest, fileMetaDataAccountsKeyValueMetadata) {
  thrift::FileMetaData metadata;
  thrift::KeyValue kv;
  kv.key() = kLongString;
  kv.value() = kLongString;
  metadata.key_value_metadata().ensure().push_back(kv);
  const auto& keyValueMetadata = *metadata.key_value_metadata();
  size_t expected = sizeof(thrift::FileMetaData) +
      keyValueMetadata.size() * sizeof(thrift::KeyValue) +
      keyValueMetadata[0].key()->capacity() +
      keyValueMetadata[0].value()->capacity();
  EXPECT_EQ(estimateFileSize(metadata), expected);
}

// column_orders is a fixed-size element vector; no string payloads.
TEST(MetadataTest, fileMetaDataAccountsColumnOrders) {
  thrift::FileMetaData metadata;
  metadata.column_orders().ensure().emplace_back();
  metadata.column_orders()->emplace_back();
  EXPECT_EQ(
      estimateFileSize(metadata),
      sizeof(thrift::FileMetaData) +
          metadata.column_orders()->size() * sizeof(thrift::ColumnOrder));
}

// footer_signing_key_metadata is a heap string on FileMetaData.
TEST(MetadataTest, fileMetaDataAccountsFooterSigningKey) {
  thrift::FileMetaData metadata;
  metadata.footer_signing_key_metadata() = kLongString;
  EXPECT_EQ(
      estimateFileSize(metadata),
      sizeof(thrift::FileMetaData) +
          metadata.footer_signing_key_metadata()->capacity());
}

} // namespace facebook::velox::parquet
