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

#include <folly/container/F14Map.h>
#include "velox/common/base/Status.h"
#include "velox/common/base/VeloxException.h"
#include "velox/expression/ComplexViewTypes.h"
#include "velox/functions/Udf.h"
#include "velox/functions/lib/GenericViewEquals.h"

namespace facebook::velox::functions {

template <typename TExec>
struct MultimapFromEntriesFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  Status call(
      out_type<Map<Generic<T1>, Array<Generic<T2>>>>& out,
      const arg_type<Array<Row<Generic<T1>, Generic<T2>>>>& inputArray) {
    // Reuse map and vector between rows to avoid re-allocating memory. The
    // benchmark shows 20-30% performance improvement.
    keyValuesMap_.clear();
    keyValuesMap_.reserve(inputArray.size());

    uniqueKeys_.clear();
    uniqueKeys_.reserve(inputArray.size());

    for (const auto& entry : inputArray) {
      VELOX_USER_RETURN(!entry.has_value(), "map entry cannot be null");
      const auto& key = entry.value().template at<0>();
      const auto& value = entry.value().template at<1>();

      VELOX_USER_RETURN(!key.has_value(), "map key cannot be null");

      const auto& mapKey = key.value();
      if (mapKey.base()->containsNullAt(mapKey.decodedIndex())) [[unlikely]] {
        if (threadSkipErrorDetails()) {
          return Status::UserError();
        }
        // VELOX_USER_RETURN would interpret braces in the rendered key as
        // format fields when constructing the status.
        return Status::UserError(
            "map key cannot be indeterminate: {}", mapKey.toString());
      }

      auto result = keyValuesMap_.insert({mapKey, {}});
      result.first->second.push_back(value);
      if (result.second) {
        uniqueKeys_.push_back(mapKey);
      }
    }

    for (const auto& key : uniqueKeys_) {
      auto [keyWriter, valueWriter] = out.add_item();
      keyWriter.copy_from(key);

      const auto& values = keyValuesMap_[key];

      for (const auto& value : values) {
        valueWriter.push_back(value);
      }
    }
    return Status::OK();
  }

 private:
  folly::F14FastMap<
      exec::GenericView,
      std::vector<std::optional<exec::GenericView>>,
      std::hash<exec::GenericView>,
      lib::GenericViewEqualsNullAsValue>
      keyValuesMap_;

  // List of unique keys in the same order as they appear in inputArray.
  // Used to ensure deterministic order of keys in the result. Without ensuring
  // deterministic order of keys, the results of expressions like
  // map_keys(multimap_from_entries(...)) will be non-deterministic and trigger
  // Fuzzer failures. F14FastMap in debug build returns keys in
  // non-deterministic order (on purpose).
  std::vector<exec::GenericView> uniqueKeys_;
};

} // namespace facebook::velox::functions
