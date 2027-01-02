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

#include "velox/functions/Macros.h"
#include "velox/functions/prestosql/json/SIMDJsonUtil.h"
#include "velox/functions/sparksql/GetJsonObject.h"

namespace facebook::velox::functions::sparksql {

/// json_object_keys(jsonString) -> array(string)
///
/// Returns all the keys of the outermost JSON object as an array if a valid
/// JSON object is given.
template <typename T>
struct JsonObjectKeysFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Array<Varchar>>& out,
      const arg_type<Varchar>& json) {
    // Spark's Jackson parser stops at the end of the root object and ignores
    // the text after it, so the input must not be required to end there. Spark
    // returns NULL for a malformed root object, so the structure, numbers and
    // literals of the root object are validated before its keys are read.
    simdjson::ondemand::document jsonDoc;
    if (simdjsonParseIncomplete(toPaddedStringView(json, paddedJson_))
            .get(jsonDoc)) {
      return false;
    }

    simdjson::ondemand::value root;
    simdjson::ondemand::json_type type;
    if (jsonDoc.get_value().get(root) || root.type().get(type) ||
        type != simdjson::ondemand::json_type::object ||
        !detail::isValidJsonValue(root)) {
      return false;
    }

    jsonDoc.rewind();
    simdjson::ondemand::object jsonObject;
    if (jsonDoc.get_object().get(jsonObject)) {
      return false;
    }

    for (auto field : jsonObject) {
      std::string_view key;
      if (field.unescaped_key().get(key)) {
        return false;
      }
      out.add_item().copy_from(key);
    }
    return true;
  }

 private:
  std::string paddedJson_;
};

} // namespace facebook::velox::functions::sparksql
