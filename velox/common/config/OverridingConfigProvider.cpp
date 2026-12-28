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

#include <utility>

#include <glog/logging.h>
#include "velox/common/base/Exceptions.h"

namespace facebook::velox::config {
namespace {

std::vector<ConfigProperty> buildProperties(
    const ConfigProvider& provider,
    const std::unordered_map<std::string, std::string>& overrides,
    std::string_view source,
    const std::unordered_set<std::string>& fixedProperties) {
  auto properties = provider.properties();

  std::unordered_map<std::string_view, ConfigProperty*> byName;
  for (auto& property : properties) {
    byName.emplace(property.name, &property);
  }

  for (const auto& [name, value] : overrides) {
    if (auto it = byName.find(name); it != byName.end()) {
      it->second->defaultValue = provider.normalize(name, value);
    } else {
      LOG(WARNING) << "Unknown config property in " << source << ": " << name;
    }
  }

  for (const auto& name : fixedProperties) {
    auto it = byName.find(name);
    VELOX_CHECK(it != byName.end(), "Unknown fixed config property: {}", name);
    it->second->fixed = true;
  }

  return properties;
}

} // namespace

OverridingConfigProvider::OverridingConfigProvider(
    std::shared_ptr<const ConfigProvider> provider,
    const std::unordered_map<std::string, std::string>& overrides,
    std::string_view source,
    const std::unordered_set<std::string>& fixedProperties)
    : provider_{std::move(provider)},
      properties_{
          buildProperties(*provider_, overrides, source, fixedProperties)} {}

std::vector<ConfigProperty> OverridingConfigProvider::properties() const {
  return properties_;
}

std::string OverridingConfigProvider::normalize(
    std::string_view name,
    std::string_view value) const {
  return provider_->normalize(name, value);
}

} // namespace facebook::velox::config
