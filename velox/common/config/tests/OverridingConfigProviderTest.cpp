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
#include "velox/common/config/OverridingConfigProvider.h"

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/config/ConfigProperty.h"
#include "velox/common/config/ConfigProvider.h"

namespace facebook::velox::config {
namespace {

// Two boolean properties, 'a' and 'b', both false by default. normalize()
// lowercases a value and rejects anything but "true" and "false".
class TestProvider : public ConfigProvider {
 public:
  std::vector<ConfigProperty> properties() const override {
    return {
        {.name = "a",
         .type = ConfigPropertyType::kBoolean,
         .defaultValue = "false"},
        {.name = "b",
         .type = ConfigPropertyType::kBoolean,
         .defaultValue = "false"},
    };
  }

  std::string normalize(std::string_view name, std::string_view value)
      const override {
    std::string result{value};
    std::ranges::transform(result, result.begin(), ::tolower);
    VELOX_USER_CHECK(
        result == "true" || result == "false",
        "Invalid value of {}: {}",
        name,
        value);
    return result;
  }
};

OverridingConfigProvider makeProvider(
    const std::unordered_map<std::string, std::string>& overrides,
    const std::unordered_set<std::string>& fixedProperties) {
  return OverridingConfigProvider{
      std::make_shared<TestProvider>(),
      overrides,
      /*source=*/"test config",
      fixedProperties};
}

// Collects the glog messages logged while it is alive.
class LogCapture : public google::LogSink {
 public:
  LogCapture() {
    google::AddLogSink(this);
  }

  ~LogCapture() override {
    google::RemoveLogSink(this);
  }

  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;

  void send(
      google::LogSeverity /*severity*/,
      const char* /*fullFilename*/,
      const char* /*baseFilename*/,
      int /*line*/,
      const struct ::tm* /*time*/,
      const char* message,
      size_t messageLength) override {
    messages_.emplace_back(message, messageLength);
  }

  const std::vector<std::string>& messages() const {
    return messages_;
  }

 private:
  std::vector<std::string> messages_;
};

// Returns "<name>=<default value>" per property, with " fixed" appended to a
// fixed one.
std::vector<std::string> describe(const ConfigProvider& provider) {
  std::vector<std::string> result;
  for (const auto& property : provider.properties()) {
    result.push_back(
        property.name + "=" + property.defaultValue.value_or("") +
        (property.fixed ? " fixed" : ""));
  }
  return result;
}

// An override replaces the code default in normalized form and stays
// overridable. An unknown override is ignored.
TEST(OverridingConfigProviderTest, overrides) {
  EXPECT_THAT(
      describe(makeProvider(
          /*overrides=*/{{"a", "TRUE"}, {"unknown", "true"}},
          /*fixedProperties=*/{})),
      testing::ElementsAre("a=true", "b=false"));
}

// A fixed property takes its override, or the code default when it has none.
TEST(OverridingConfigProviderTest, fixedProperties) {
  EXPECT_THAT(
      describe(makeProvider(
          /*overrides=*/{{"a", "true"}}, /*fixedProperties=*/{"a", "b"})),
      testing::ElementsAre("a=true fixed", "b=false fixed"));
}

// The warning for an unknown override names where the overrides came from.
TEST(OverridingConfigProviderTest, unknownOverrideWarning) {
  LogCapture log;
  makeProvider(/*overrides=*/{{"unknown", "true"}}, /*fixedProperties=*/{});
  EXPECT_THAT(
      log.messages(),
      testing::ElementsAre("Unknown config property in test config: unknown"));
}

TEST(OverridingConfigProviderTest, invalidOverride) {
  VELOX_ASSERT_USER_THROW(
      makeProvider(/*overrides=*/{{"a", "yes"}}, /*fixedProperties=*/{}),
      "Invalid value of a: yes");
}

TEST(OverridingConfigProviderTest, unknownFixedProperty) {
  VELOX_ASSERT_RUNTIME_THROW(
      makeProvider(/*overrides=*/{}, /*fixedProperties=*/{"unknown"}),
      "Unknown fixed config property: unknown");
}

TEST(OverridingConfigProviderTest, normalize) {
  const auto provider = makeProvider(/*overrides=*/{}, /*fixedProperties=*/{});
  EXPECT_EQ(provider.normalize("a", "TRUE"), "true");
  VELOX_ASSERT_USER_THROW(
      provider.normalize("a", "yes"), "Invalid value of a: yes");
}

} // namespace
} // namespace facebook::velox::config
