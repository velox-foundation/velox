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
#include "velox/functions/sparksql/ToJson.h"
#include "velox/common/base/SimdUtil.h"
#include "velox/functions/prestosql/json/JsonStringUtil.h"

namespace facebook::velox::functions::sparksql::detail {
namespace {

// Returns the position of the first quote, backslash or byte below 0x20 at or
// after 'begin' in 'value', or the size of 'value' if there is none.
size_t findEscape(std::string_view value, size_t begin) {
  constexpr size_t kBatchSize = xsimd::batch<uint8_t>::size;
  const auto* data = reinterpret_cast<const uint8_t*>(value.data());
  const auto space = xsimd::broadcast<uint8_t>(0x20);
  const auto quote = xsimd::broadcast<uint8_t>('"');
  const auto backslash = xsimd::broadcast<uint8_t>('\\');
  auto i = begin;
  for (; i + kBatchSize <= value.size(); i += kBatchSize) {
    const auto batch = xsimd::batch<uint8_t>::load_unaligned(data + i);
    const auto mask = static_cast<uint32_t>(
        simd::toBitMask(batch < space || batch == quote || batch == backslash));
    if (mask != 0) {
      return i + __builtin_ctz(mask);
    }
  }
  for (; i < value.size(); ++i) {
    if (data[i] < 0x20 || data[i] == '"' || data[i] == '\\') {
      return i;
    }
  }
  return value.size();
}

} // namespace

void appendEscaped(std::string_view value, std::string& result) {
  size_t begin{0};
  for (auto i = findEscape(value, begin); i < value.size();
       i = findEscape(value, begin)) {
    result.append(value.data() + begin, i - begin);
    char escape[6];
    char* end{escape};
    encodeAscii(static_cast<int8_t>(value[i]), end);
    result.append(escape, end);
    begin = i + 1;
  }
  result.append(value.data() + begin, value.size() - begin);
}

namespace {

// Returns the number of struct types in 'type', including 'type' itself.
size_t countRowTypes(const Type& type) {
  size_t count{type.kind() == TypeKind::ROW ? 1u : 0u};
  for (uint32_t i = 0; i < type.size(); ++i) {
    count += countRowTypes(*type.childAt(i));
  }
  return count;
}

} // namespace

FieldNameEscapeCache::FieldNameEscapeCache(const Type& inputType)
    : maxEntries_{countRowTypes(inputType)} {}

bool FieldNameEscapeCache::needsEscape(const TypePtr& rowType) {
  if (const auto entry = entries_.find(rowType); entry != entries_.end()) {
    return entry->second;
  }
  if (entries_.size() >= maxEntries_) {
    entries_.clear();
  }
  bool escape{false};
  for (const auto& name : static_cast<const RowType&>(*rowType).names()) {
    if (findEscape(name, 0) < name.size()) {
      escape = true;
      break;
    }
  }
  entries_.emplace(rowType, escape);
  return escape;
}

void appendFieldName(std::string_view name, bool escape, std::string& result) {
  if (escape) {
    appendEscaped(name, result);
  } else {
    result.append(name);
  }
}

} // namespace facebook::velox::functions::sparksql::detail
