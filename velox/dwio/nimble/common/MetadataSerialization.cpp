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

#include <cstdint>
#include <vector>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/MetadataGenerated.h"

namespace facebook::nimble {
namespace {

template <typename Map>
std::string serializeEntries(const Map& metadata) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<serialization::MetadataEntry>> entries;
  entries.reserve(metadata.size());
  for (const auto& [key, value] : metadata) {
    entries.push_back(
        serialization::CreateMetadataEntry(
            builder, builder.CreateString(key), builder.CreateString(value)));
  }
  builder.Finish(
      serialization::CreateMetadata(builder, builder.CreateVector(entries)));
  return std::string(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
}

} // namespace

std::string MetadataSerializer::serialize(
    const std::map<std::string, std::string>& metadata) {
  return serializeEntries(metadata);
}

std::string MetadataSerializer::serialize(
    const std::unordered_map<std::string, std::string>& metadata) {
  return serializeEntries(metadata);
}

std::map<std::string, std::string> MetadataDeserializer::deserialize(
    std::string_view input) {
  flatbuffers::Verifier verifier{
      reinterpret_cast<const uint8_t*>(input.data()), input.size()};
  NIMBLE_CHECK_FILE(
      verifier.VerifyBuffer<serialization::Metadata>(nullptr),
      "Corrupt metadata section.");

  const auto* metadata =
      flatbuffers::GetRoot<serialization::Metadata>(input.data());
  NIMBLE_CHECK_FILE(metadata != nullptr, "Corrupt metadata section.");

  std::map<std::string, std::string> result;
  const auto* entries = metadata->entries();
  if (entries == nullptr) {
    return result;
  }

  for (uint32_t i = 0; i < entries->size(); ++i) {
    const auto* entry = entries->Get(i);
    NIMBLE_CHECK_FILE(entry != nullptr, "Corrupt metadata entry.");
    NIMBLE_CHECK_FILE(entry->key() != nullptr, "Corrupt metadata entry key.");
    NIMBLE_CHECK_FILE(
        entry->value() != nullptr, "Corrupt metadata entry value.");
    result.emplace(entry->key()->str(), entry->value()->str());
  }
  return result;
}

} // namespace facebook::nimble
