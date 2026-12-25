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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/SharedDictionaryConfig.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"

namespace facebook::nimble {
namespace {

TEST(SharedDictionaryConfigTest, defaultValues) {
  SharedDictionaryConfig dictionary;
  EXPECT_EQ(dictionary.scope, SharedDictionaryScope::Stripe);
  EXPECT_EQ(dictionary.dictionaryId, 0);
  EXPECT_FALSE(dictionary.useExternalAlphabet);
  EXPECT_TRUE(dictionary.alphabetEncodings.empty());

  SharedDictionaryEncodingConfig config;
  EXPECT_TRUE(config.empty());
  EXPECT_FALSE(config.hasStripeDictionary());
  EXPECT_TRUE(config.alphabetEncodings.empty());
  EXPECT_TRUE(config.columns.empty());
  EXPECT_TRUE(config.provided.empty());
  EXPECT_TRUE(config.providedFlatMaps.empty());
  EXPECT_EQ(config.externalResolver, nullptr);
}

TEST(SharedDictionaryConfigTest, enabledColumns) {
  const auto config = SharedDictionaryEncodingConfig::builder()
                          .setAlphabetEncodings({EncodingType::FixedBitWidth})
                          .setCompressAlphabet(true)
                          .addColumn("value")
                          .addColumn("features")
                          .build();

  EXPECT_FALSE(config.empty());
  EXPECT_TRUE(config.hasStripeDictionary());
  EXPECT_EQ(
      config.alphabetEncodings,
      std::vector<EncodingType>{EncodingType::FixedBitWidth});
  EXPECT_TRUE(config.compressAlphabet);
  EXPECT_THAT(
      config.columns, ::testing::UnorderedElementsAre("value", "features"));
  EXPECT_TRUE(config.provided.empty());
  EXPECT_TRUE(config.providedFlatMaps.empty());
}

TEST(SharedDictionaryConfigTest, stripeScopeIsTheDefaultForEnabledColumns) {
  const auto config =
      SharedDictionaryEncodingConfig::builder().addColumn("value").build();
  EXPECT_THAT(config.columns, ::testing::ElementsAre("value"));
  EXPECT_TRUE(config.hasStripeDictionary());
}

TEST(SharedDictionaryConfigTest, providedDictionaries) {
  const auto config =
      SharedDictionaryEncodingConfig::builder()
          .addProvidedDictionary(
              "nested.value",
              SharedDictionaryConfig{
                  .scope = SharedDictionaryScope::External, .dictionaryId = 9})
          .addProvidedDictionary(
              "nested.items[*].value",
              SharedDictionaryConfig{
                  .scope = SharedDictionaryScope::File,
                  .dictionaryId = 11,
                  .useExternalAlphabet = true})
          .addProvidedFlatmapValueDictionary(
              "features",
              /*key=*/42,
              SharedDictionaryConfig{
                  .scope = SharedDictionaryScope::File,
                  .dictionaryId = 17,
                  .useExternalAlphabet = true,
                  .alphabetEncodings = {EncodingType::FixedBitWidth}},
              "items[*].score")
          .addProvidedFlatmapValueDictionary(
              "features",
              /*key=*/43,
              SharedDictionaryConfig{
                  .scope = SharedDictionaryScope::External, .dictionaryId = 18})
          .build();

  EXPECT_FALSE(config.empty());
  EXPECT_FALSE(config.hasStripeDictionary());
  EXPECT_TRUE(config.columns.empty());
  ASSERT_EQ(config.provided.size(), 2);
  ASSERT_EQ(config.providedFlatMaps.size(), 1);

  // Struct members stay reachable here: a provided dictionary addresses one
  // value stream, so a path is meaningful.
  EXPECT_EQ(config.provided[0].fieldPath, "nested.value");
  EXPECT_EQ(
      config.provided[0].dictionary.scope, SharedDictionaryScope::External);
  EXPECT_EQ(config.provided[0].dictionary.dictionaryId, 9);

  EXPECT_EQ(config.provided[1].fieldPath, "nested.items[*].value");
  EXPECT_EQ(config.provided[1].dictionary.scope, SharedDictionaryScope::File);
  EXPECT_TRUE(config.provided[1].dictionary.useExternalAlphabet);
  EXPECT_EQ(config.provided[1].dictionary.dictionaryId, 11);

  const auto& flatMap = config.providedFlatMaps[0];
  EXPECT_EQ(flatMap.fieldPath, "features");
  ASSERT_EQ(flatMap.keys.size(), 2);
  EXPECT_EQ(flatMap.keys[0].key, 42);
  EXPECT_EQ(flatMap.keys[0].valueSubfield, "items[*].score");
  EXPECT_EQ(flatMap.keys[0].dictionary.dictionaryId, 17);
  EXPECT_EQ(
      flatMap.keys[0].dictionary.alphabetEncodings,
      std::vector<EncodingType>{EncodingType::FixedBitWidth});
  EXPECT_EQ(flatMap.keys[1].key, 43);
  EXPECT_EQ(flatMap.keys[1].valueSubfield, "");
  EXPECT_EQ(flatMap.keys[1].dictionary.dictionaryId, 18);
}

TEST(SharedDictionaryConfigTest, builderSeedsExistingConfig) {
  const auto seedConfig =
      SharedDictionaryEncodingConfig::builder().addColumn("value").build();
  auto configCopy = seedConfig;

  const auto config =
      SharedDictionaryEncodingConfig::builder(std::move(configCopy))
          .addProvidedFlatmapValueDictionary(
              "features",
              /*key=*/10,
              SharedDictionaryConfig{
                  .scope = SharedDictionaryScope::External, .dictionaryId = 9})
          .build();

  EXPECT_EQ(config.columns, seedConfig.columns);
  EXPECT_TRUE(seedConfig.providedFlatMaps.empty());
  ASSERT_EQ(config.providedFlatMaps.size(), 1);
  EXPECT_EQ(config.providedFlatMaps[0].fieldPath, "features");
  ASSERT_EQ(config.providedFlatMaps[0].keys.size(), 1);
  EXPECT_EQ(config.providedFlatMaps[0].keys[0].key, 10);
}

TEST(SharedDictionaryConfigTest, builderRejectsDuplicateTargets) {
  const SharedDictionaryConfig external{
      .scope = SharedDictionaryScope::External};
  auto config =
      SharedDictionaryEncodingConfig::builder()
          .addColumn("value")
          .addProvidedDictionary("nested.value", external)
          .addProvidedFlatmapValueDictionary("features", /*key=*/42, external)
          .addProvidedFlatmapValueDictionary(
              "features", /*key=*/42, external, "items[*].value")
          .build();
  auto builder = SharedDictionaryEncodingConfig::builder(std::move(config));

  NIMBLE_ASSERT_USER_THROW(
      builder.addColumn("value"),
      "Duplicate shared dictionary column 'value'.");
  NIMBLE_ASSERT_USER_THROW(
      builder.addProvidedDictionary("nested.value", external),
      "Duplicate provided shared dictionary configuration for path "
      "'nested.value'.");
  NIMBLE_ASSERT_USER_THROW(
      builder.addProvidedFlatmapValueDictionary(
          "features", /*key=*/42, external),
      "Duplicate provided shared dictionary flat-map value configuration for "
      "path 'features', key 42, and value subfield ''.");
  NIMBLE_ASSERT_USER_THROW(
      builder.addProvidedFlatmapValueDictionary(
          "features", /*key=*/42, external, "items[*].value"),
      "Duplicate provided shared dictionary flat-map value configuration for "
      "path 'features', key 42, and value subfield 'items[*].value'.");
}

TEST(SharedDictionaryConfigTest, builderTakesColumnNamesVerbatim) {
  NIMBLE_ASSERT_USER_THROW(
      SharedDictionaryEncodingConfig::builder().addColumn(""),
      "Shared dictionary column name must not be empty.");
  // A name is not parsed as a path, so it may hold path syntax.
  const auto config =
      SharedDictionaryEncodingConfig::builder().addColumn("a.b").build();
  EXPECT_THAT(config.columns, ::testing::ElementsAre("a.b"));
}

TEST(SharedDictionaryConfigTest, builderRejectsWriterAssignedProvidedScopes) {
  auto builder = SharedDictionaryEncodingConfig::builder();
  NIMBLE_ASSERT_USER_THROW(
      builder.addProvidedDictionary(
          "value",
          SharedDictionaryConfig{.scope = SharedDictionaryScope::Stripe}),
      "Provided shared dictionary 'value' must use file or external scope.");
  NIMBLE_ASSERT_USER_THROW(
      builder.addProvidedDictionary(
          "value",
          SharedDictionaryConfig{.scope = SharedDictionaryScope::File}),
      "Provided File shared dictionary 'value' must read a provided alphabet");
}

TEST(SharedDictionaryConfigTest, crossStreamDictionaryGroups) {
  const auto config =
      SharedDictionaryEncodingConfig::builder()
          .addCrossStreamDictionaryGroup({2})
          .addCrossStreamDictionaryGroup({0}, SharedDictionaryScope::Stripe)
          .build();
  ASSERT_EQ(config.crossStreamDictionaryGroups.size(), 2);
  EXPECT_EQ(
      config.crossStreamDictionaryGroups[0].columns, std::vector<uint32_t>{2});
  EXPECT_EQ(
      config.crossStreamDictionaryGroups[0].scope,
      SharedDictionaryScope::Stripe);
  EXPECT_EQ(
      config.crossStreamDictionaryGroups[1].columns, std::vector<uint32_t>{0});
  EXPECT_EQ(
      config.crossStreamDictionaryGroups[1].scope,
      SharedDictionaryScope::Stripe);
  EXPECT_TRUE(config.crossStreamDictionaryGroups[0].compressAlphabet);
  EXPECT_FALSE(config.empty());
  EXPECT_TRUE(config.hasStripeDictionary());
}

TEST(
    SharedDictionaryConfigTest,
    builderRejectsInvalidCrossStreamDictionaryGroups) {
  auto builder = SharedDictionaryEncodingConfig::builder();
  NIMBLE_ASSERT_USER_THROW(
      builder.addCrossStreamDictionaryGroup(
          {0}, SharedDictionaryScope::External),
      "Cross-stream dictionary group must use stripe scope");
  NIMBLE_ASSERT_USER_THROW(
      builder.addCrossStreamDictionaryGroup({0}, SharedDictionaryScope::File),
      "Cross-stream dictionary group must use stripe scope");
  NIMBLE_ASSERT_USER_THROW(
      builder.addCrossStreamDictionaryGroup({}),
      "Cross-stream dictionary group must have exactly one column for now.");
  NIMBLE_ASSERT_USER_THROW(
      builder.addCrossStreamDictionaryGroup({0, 1}),
      "Cross-stream dictionary group must have exactly one column for now.");
  builder.addCrossStreamDictionaryGroup({0});
  NIMBLE_ASSERT_USER_THROW(
      builder.addCrossStreamDictionaryGroup({0}),
      "Column 0 is already in a cross-stream dictionary group.");
}

TEST(SharedDictionaryConfigTest, builderRejectsInvalidPaths) {
  struct TestCase {
    std::string_view name;
    std::string_view fieldPath;
    bool flatMap;
    std::string_view expectedMessage;
  };

  const std::vector<TestCase> testCases{
      {
          .name = "empty column path",
          .fieldPath = "",
          .flatMap = false,
          .expectedMessage = "Shared dictionary path must not be empty.",
      },
      {
          .name = "column path with subscript",
          .fieldPath = "features[10]",
          .flatMap = false,
          .expectedMessage =
              "Shared dictionary column path 'features[10]' only supports "
              "nested row fields and all-subscript array/map elements.",
      },
      {
          .name = "empty flat-map path",
          .fieldPath = "",
          .flatMap = true,
          .expectedMessage = "Shared dictionary path must not be empty.",
      },
      {
          .name = "nested flat-map path",
          .fieldPath = "nested.features",
          .flatMap = true,
          .expectedMessage =
              "Shared dictionary flat-map column path 'nested.features' must "
              "be a top-level writer input column.",
      },
      {
          .name = "flat-map path with subscript",
          .fieldPath = "features[10]",
          .flatMap = true,
          .expectedMessage =
              "Shared dictionary flat-map column path 'features[10]' must be "
              "a top-level writer input column.",
      },
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    auto builder = SharedDictionaryEncodingConfig::builder();
    if (testCase.flatMap) {
      NIMBLE_ASSERT_USER_THROW(
          builder.addProvidedFlatmapValueDictionary(
              std::string{testCase.fieldPath},
              /*key=*/10,
              SharedDictionaryConfig{.scope = SharedDictionaryScope::External}),
          testCase.expectedMessage);
    } else {
      NIMBLE_ASSERT_USER_THROW(
          builder.addProvidedDictionary(
              std::string{testCase.fieldPath},
              SharedDictionaryConfig{.scope = SharedDictionaryScope::External}),
          testCase.expectedMessage);
    }
  }
}

TEST(SharedDictionaryConfigTest, builderRejectsInvalidValueSubfields) {
  struct TestCase {
    std::string_view name;
    std::string_view valueSubfield;
    std::string_view expectedMessage;
  };

  const std::vector<TestCase> testCases{
      {
          .name = "map key subscript",
          .valueSubfield = "items[10].value",
          .expectedMessage =
              "Shared dictionary flat-map value subfield 'items[10].value' "
              "only supports nested row fields and all-subscript array/map "
              "elements.",
      },
      {
          .name = "leading key subscript",
          .valueSubfield = "[10].value",
          .expectedMessage =
              "Shared dictionary path '[10].value' must start with a field "
              "name.",
      },
      {
          .name = "leading all subscript",
          .valueSubfield = "[*]",
          .expectedMessage =
              "Shared dictionary path '[*]' must start with a field name.",
      },
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    auto builder = SharedDictionaryEncodingConfig::builder();
    NIMBLE_ASSERT_USER_THROW(
        builder.addProvidedFlatmapValueDictionary(
            "features",
            /*key=*/10,
            SharedDictionaryConfig{.scope = SharedDictionaryScope::External},
            std::string{testCase.valueSubfield}),
        testCase.expectedMessage);
  }
}

} // namespace
} // namespace facebook::nimble
