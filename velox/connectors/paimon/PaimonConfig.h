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

#include "velox/connectors/common/FileConfig.h"

namespace facebook::velox::connector::paimon {

/// Paimon-specific connector configuration.
/// Extends FileConfig with Paimon-specific settings.
class PaimonConfig : public connector::FileConfig {
 public:
  /// Canonical connector name used to scope format-specific config keys.
  static constexpr std::string_view kConnectorName = "paimon";

  /// Session property of WriteCompactionProperty.
  static constexpr const char* kWriteCompactionSession = "write_compaction";

  /// Connector config of WriteCompactionProperty, for queries that do not set
  /// the session property.
  static constexpr const char* kWriteCompaction = "write-compaction";

  /// Whether writes to primary-key tables compact the buckets that they write.
  struct WriteCompactionProperty {
    using type = bool;
    static constexpr const char* key = kWriteCompactionSession;
    static constexpr bool defaultValue = true;
    static constexpr const char* description =
        "Whether writes to primary-key tables compact the buckets that they "
        "write, as Paimon Java's writers do unless the 'write-only' table "
        "option is true. Without compaction, writes add level-0 files only, "
        "and leave compactions to dedicated jobs.";
  };

  /// Returns WriteCompactionProperty of 'session', or else of the connector.
  bool writeCompaction(const config::ConfigBase* session) const {
    return session->get<bool>(
        kWriteCompactionSession,
        config_->get<bool>(
            kWriteCompaction, WriteCompactionProperty::defaultValue));
  }

  static const std::vector<config::ConfigProperty>& registeredProperties() {
    static const auto kProperties = [] {
      auto properties = connector::FileConfig::registeredProperties();
      config::registerConfigProperty<WriteCompactionProperty>(properties);
      registerFormatProperties(properties);
      return properties;
    }();
    return kProperties;
  }

  explicit PaimonConfig(std::shared_ptr<const config::ConfigBase> config)
      : connector::FileConfig(
            std::move(config),
            makeConnectorConfigPrefix(kConnectorName)) {}
};

} // namespace facebook::velox::connector::paimon
