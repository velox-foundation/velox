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

#include <folly/container/F14Map.h>

#include "velox/dwio/common/FlatMapHelper.h"
#include "velox/dwio/common/SelectiveColumnReader.h"
#include "velox/dwio/nimble/selective/NimbleData.h"

namespace facebook::nimble {

std::unique_ptr<velox::dwio::common::SelectiveColumnReader>
createFlatMapColumnReader(
    const velox::TypePtr& requestedType,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
    NimbleParams& params,
    velox::common::ScanSpec& scanSpec);

/// Tells which keys of a FlatMap column its column reader reads under the
/// column's scan spec. A FlatMap read as a struct reads the keys that its scan
/// spec names and does not make constant. One read as a map reads the keys
/// that pass the filter on its map keys, or every key without one. Map keys
/// are never null, so an IsNotNull filter, which the Hive connector puts on
/// them, passes every key.
template <typename T>
class FlatMapKeySelection {
 public:
  explicit FlatMapKeySelection(const velox::common::ScanSpec& scanSpec)
      : asStruct_{scanSpec.isFlatMapAsStruct()} {
    if (asStruct_) {
      // Parses each name as the type of the keys, so that "07" and "7" name
      // the same integer key. The last spec of a key decides.
      for (const auto& child : scanSpec.children()) {
        structSpecs_[velox::dwio::common::flatmap::parseKeyValue<T>(
            child->fieldName())] = child.get();
      }
      return;
    }
    const auto* keysSpec =
        scanSpec.childByName(velox::common::ScanSpec::kMapKeysFieldName);
    if (keysSpec != nullptr && keysSpec->filter() != nullptr &&
        keysSpec->filter()->kind() != velox::common::FilterKind::kIsNotNull) {
      keysFilter_ = keysSpec->filter();
    }
  }

  /// Returns true if the column reader reads every key.
  bool all() const {
    return !asStruct_ && keysFilter_ == nullptr;
  }

  /// Returns true if the column reader reads the values of 'key'.
  bool contains(const velox::dwio::common::flatmap::KeyValue<T>& key) const {
    if (asStruct_) {
      return structChildSpec(key) != nullptr;
    }
    return keysFilter_ == nullptr ||
        velox::common::applyFilter(*keysFilter_, key.get());
  }

  /// Returns the scan spec of 'key' in a FlatMap read as a struct, or null if
  /// the column reader does not read the key.
  velox::common::ScanSpec* structChildSpec(
      const velox::dwio::common::flatmap::KeyValue<T>& key) const {
    const auto it = structSpecs_.find(key);
    if (it == structSpecs_.end() || it->second->isConstant()) {
      return nullptr;
    }
    return it->second;
  }

 private:
  const bool asStruct_;
  // The filter on the map keys of a FlatMap read as a map, or null when the
  // reader reads every key.
  const velox::common::Filter* keysFilter_{nullptr};
  // The scan spec of each key that the scan spec of a FlatMap read as a struct
  // names.
  folly::F14FastMap<
      velox::dwio::common::flatmap::KeyValue<T>,
      velox::common::ScanSpec*,
      velox::dwio::common::flatmap::KeyValueHash<T>>
      structSpecs_;
};

} // namespace facebook::nimble
