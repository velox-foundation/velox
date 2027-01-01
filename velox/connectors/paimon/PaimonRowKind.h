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

#include <fmt/format.h>
#include <cstdint>
#include <ostream>
#include <string>

#include <folly/CPortability.h>

namespace facebook::velox::connector::paimon {

/// Row-level change type stored in the `_VALUE_KIND` column.
/// Values match the Paimon Java RowKind enum (0-3).
///
/// Only meaningful for primary-key tables. Append-only tables have no
/// concept of updates or deletes — every row is implicitly +I.
enum class PaimonRowKind : int8_t {
  /// +I: New row inserted.
  kInsert = 0,
  /// -U: Old value being replaced (retraction). Always followed by +U.
  kUpdateBefore = 1,
  /// +U: New value replacing the old one. Always preceded by -U.
  kUpdateAfter = 2,
  /// -D: Row deleted. Carries the full before-image (all column values).
  kDelete = 3,
};

std::string paimonRowKindString(PaimonRowKind kind);
PaimonRowKind paimonRowKindFromValue(int8_t value);

/// Returns the row kind that 'value' names, as Paimon Java's
/// RowKind.fromShortString() parses it: '+I', '-U', '+U' or '-D' in any
/// capitalization. Throws a user error for other values.
PaimonRowKind paimonRowKindFromShortString(std::string_view value);

/// Returns true for the kinds that withdraw a row, UPDATE_BEFORE and DELETE,
/// as Paimon Java's RowKind.isRetract() does.
constexpr bool isRetract(PaimonRowKind kind) {
  return kind == PaimonRowKind::kUpdateBefore || kind == PaimonRowKind::kDelete;
}

FOLLY_ALWAYS_INLINE std::ostream& operator<<(
    std::ostream& os,
    PaimonRowKind kind) {
  os << paimonRowKindString(kind);
  return os;
}

} // namespace facebook::velox::connector::paimon

template <>
struct fmt::formatter<facebook::velox::connector::paimon::PaimonRowKind>
    : formatter<std::string> {
  auto format(
      facebook::velox::connector::paimon::PaimonRowKind kind,
      format_context& ctx) const {
    return formatter<std::string>::format(
        facebook::velox::connector::paimon::paimonRowKindString(kind), ctx);
  }
};
