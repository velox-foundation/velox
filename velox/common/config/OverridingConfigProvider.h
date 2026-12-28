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

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "velox/common/config/ConfigProperty.h"
#include "velox/common/config/ConfigProvider.h"

namespace facebook::velox::config {

/// Wraps a provider with the values an application sets for the process, such
/// as config-file values. An override replaces the code default of a property.
/// A property named in 'fixedProperties' is marked ConfigProperty::fixed, such
/// as one that must match how functions were registered.
class OverridingConfigProvider : public ConfigProvider {
 public:
  /// A fixed property takes its value from 'overrides', or the code default
  /// when it has no override. Overrides are normalized by 'provider'. An
  /// override of an unknown property is logged with 'source', where the
  /// overrides came from, such as "catalog 'hive'", and ignored. Throws if a
  /// fixed property is not a property of 'provider'.
  OverridingConfigProvider(
      std::shared_ptr<const ConfigProvider> provider,
      const std::unordered_map<std::string, std::string>& overrides,
      std::string_view source,
      const std::unordered_set<std::string>& fixedProperties);

  std::vector<ConfigProperty> properties() const override;

  std::string normalize(std::string_view name, std::string_view value)
      const override;

 private:
  // The wrapped provider. Normalizes values.
  const std::shared_ptr<const ConfigProvider> provider_;

  // The wrapped provider's properties with overrides and fixed flags applied.
  const std::vector<ConfigProperty> properties_;
};

} // namespace facebook::velox::config
