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
#pragma once

#include <map>
#include <string>
#include <string_view>
#include <unordered_map>

namespace facebook::nimble {

/// Serializes a key-value map into a FlatBuffer-encoded Metadata section
/// (kMetadataSection).
class MetadataSerializer {
 public:
  static std::string serialize(
      const std::map<std::string, std::string>& metadata);

  static std::string serialize(
      const std::unordered_map<std::string, std::string>& metadata);
};

/// Deserializes a FlatBuffer-encoded Metadata section (kMetadataSection) into
/// a key-value map.
class MetadataDeserializer {
 public:
  static std::map<std::string, std::string> deserialize(std::string_view input);
};

} // namespace facebook::nimble
