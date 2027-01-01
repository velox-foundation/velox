/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/dwio/nimble/common/MetadataSerialization.h"

#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/MetadataGenerated.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"

namespace facebook::nimble {
namespace {

std::string serializeMetadata(
    const std::vector<std::pair<std::string, std::string>>& entries) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<serialization::MetadataEntry>> offsets;
  offsets.reserve(entries.size());
  for (const auto& [key, value] : entries) {
    offsets.push_back(
        serialization::CreateMetadataEntry(
            builder, builder.CreateString(key), builder.CreateString(value)));
  }
  builder.Finish(
      serialization::CreateMetadata(builder, builder.CreateVector(offsets)));
  return std::string(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
}

TEST(MetadataSerializationTest, emptyEntriesReturnsEmptyMap) {
  EXPECT_TRUE(
      MetadataDeserializer::deserialize(
          MetadataSerializer::serialize(std::map<std::string, std::string>{}))
          .empty());
  EXPECT_TRUE(
      MetadataDeserializer::deserialize(
          MetadataSerializer::serialize(
              std::unordered_map<std::string, std::string>{}))
          .empty());
}

TEST(MetadataSerializationTest, roundTripsEntries) {
  const std::map<std::string, std::string> ordered{
      {"alpha", "1"},
      {"beta", ""},
      {"gamma", "hello world"},
  };
  EXPECT_EQ(
      MetadataDeserializer::deserialize(MetadataSerializer::serialize(ordered)),
      ordered);

  const std::unordered_map<std::string, std::string> unordered{
      {"alpha", "1"},
      {"beta", ""},
      {"gamma", "hello world"},
  };
  EXPECT_EQ(
      MetadataDeserializer::deserialize(
          MetadataSerializer::serialize(unordered)),
      ordered);
}

TEST(MetadataSerializationTest, duplicateKeyKeepsFirstValue) {
  const auto bytes = serializeMetadata({
      {"dup", "first"},
      {"dup", "second"},
  });
  const auto decoded = MetadataDeserializer::deserialize(bytes);
  ASSERT_EQ(decoded.size(), 1);
  EXPECT_EQ(decoded.at("dup"), "first");
}

TEST(MetadataSerializationTest, corruptInputThrowsFileError) {
  {
    NIMBLE_ASSERT_FILE_THROW(
        MetadataDeserializer::deserialize(""), "Corrupt metadata section.");
  }
  {
    const auto valid = serializeMetadata({{"alpha", "1"}});
    const std::string_view truncated{valid.data(), valid.size() / 2};
    NIMBLE_ASSERT_FILE_THROW(
        MetadataDeserializer::deserialize(truncated),
        "Corrupt metadata section.");
  }
  {
    flatbuffers::FlatBufferBuilder builder;
    const auto missingKey = serialization::CreateMetadataEntry(
        builder, /*key=*/0, builder.CreateString("value"));
    std::vector<flatbuffers::Offset<serialization::MetadataEntry>> offsets{
        missingKey};
    builder.Finish(
        serialization::CreateMetadata(builder, builder.CreateVector(offsets)));
    const std::string_view bytes{
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize()};
    NIMBLE_ASSERT_FILE_THROW(
        MetadataDeserializer::deserialize(bytes),
        "Corrupt metadata entry key.");
  }
  {
    flatbuffers::FlatBufferBuilder builder;
    const auto missingValue = serialization::CreateMetadataEntry(
        builder, builder.CreateString("key"), /*value=*/0);
    std::vector<flatbuffers::Offset<serialization::MetadataEntry>> offsets{
        missingValue};
    builder.Finish(
        serialization::CreateMetadata(builder, builder.CreateVector(offsets)));
    const std::string_view bytes{
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize()};
    NIMBLE_ASSERT_FILE_THROW(
        MetadataDeserializer::deserialize(bytes),
        "Corrupt metadata entry value.");
  }
}

} // namespace
} // namespace facebook::nimble
