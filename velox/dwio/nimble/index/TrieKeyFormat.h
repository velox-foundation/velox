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

#include <bit>
#include <cstdint>
#include <optional>
#include <type_traits>

#include <fmt/format.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/type/Type.h"

namespace facebook::nimble::index {

/// Defines the serialized format shared by the trie key writer and
/// reader.
///
/// The cluster-index descriptor selects the trie reader, so the chunk
/// does not need a separate type marker.
///
/// ```
/// Fixed header (6 bytes)
/// +---------+-----------+----------------+
/// | version | numLevels | rowCount (u32) |
/// |   u8    |    u8     |                |
/// +---------+-----------+----------------+
///
/// Variable metadata
/// +------------------------+--------------------------------+
/// | levelType[level]       | valueCount[level]              |
/// | u8 * numLevels         | u32 * numLevels                |
/// +------------------------+--------------------------------+
///
/// Sequences, in order
/// +------------------------+--------------------------------+
/// | sequenceSize           | values[0]                      |
/// | u32                    | valueCount[0] values           |
/// +------------------------+--------------------------------+
/// | for each level N in [1, numLevels):                     |
/// +------------------------+--------------------------------+
/// | sequenceSize           | childOffsets[N - 1]            |
/// | u32                    | valueCount[N - 1] + 1 values   |
/// +------------------------+--------------------------------+
/// | sequenceSize           | values[N]                      |
/// | u32                    | valueCount[N] values           |
/// +------------------------+--------------------------------+
/// | sequenceSize           | leafRowOffsets (present when   |
/// | u32                    | rowCount > leaf value count)   |
/// |                        | valueCount[lastLevel] + 1      |
/// +------------------------+--------------------------------+
/// ```
///
/// Level 0 holds the distinct values of the first key column. Each value at
/// level N owns a run of children at level N + 1, and childOffsets[N] delimits
/// those runs. Leaf row offsets map each distinct complete key to the source
/// rows it represents.
///
/// values[N] concatenates every run of level N, so a level takes one encoding
/// header however many runs it has. Readers validate the child offsets but
/// trust each run of values to ascend, as the writer enforces key order.
///
/// A string level holds a VARCHAR or VARBINARY key column. Its values are a
/// String sequence, and the strings of each run ascend bytewise in a level of
/// LevelType::kAscendingString. The strings of the whole level need not: the
/// runs ["b"] and ["a", "c"] of two parents make the values ["b", "a", "c"].
///
/// A level of LevelType::kDescendingString holds a descending column, and the
/// strings of each of its runs descend, as in ["c", "a"]. An integral level of
/// a descending column has the type of an ascending one, as its values are
/// inverted and so ascend, see normalizeKeyValue().
class TrieKeyFormat final {
 public:
  TrieKeyFormat() = delete;

  /// What the values of a level are. A chunk stores it in one byte, so the
  /// values must not change. That of an integral level is the byte width of its
  /// integers.
  enum class LevelType : uint8_t {
    /// Strings that ascend in each run.
    kAscendingString = 0,
    /// Strings that descend in each run. A reader from before descending
    /// strings rejects it.
    kDescendingString = 0x80,
    kUint8 = 1,
    kUint16 = 2,
    kUint32 = 4,
    kUint64 = 8,
  };

  /// Identifies the serialized format version within a trie chunk.
  static constexpr uint8_t kVersion{1};
  /// Locates rowCount after the version and level-count fields.
  static constexpr uint32_t kRowCountOffset{2 * sizeof(uint8_t)};
  /// Includes the two one-byte fields and the uint32 row count.
  static constexpr uint32_t kHeaderSize{kRowCountOffset + sizeof(uint32_t)};

  /// Returns the type that a chunk stores as 'value', or nullopt when there is
  /// none.
  static std::optional<LevelType> toLevelType(uint8_t value) {
    const auto type = static_cast<LevelType>(value);
    switch (type) {
      case LevelType::kAscendingString:
      case LevelType::kDescendingString:
      case LevelType::kUint8:
      case LevelType::kUint16:
      case LevelType::kUint32:
      case LevelType::kUint64:
        return type;
    }
    return std::nullopt;
  }

  /// Returns the type of the level of a key column of 'kind', which is
  /// ascending or descending, or nullopt when no level can hold the column.
  static std::optional<LevelType> levelTypeOf(
      velox::TypeKind kind,
      bool ascending) {
    switch (kind) {
      case velox::TypeKind::BOOLEAN:
      case velox::TypeKind::TINYINT:
        return LevelType::kUint8;
      case velox::TypeKind::SMALLINT:
        return LevelType::kUint16;
      case velox::TypeKind::INTEGER:
        return LevelType::kUint32;
      case velox::TypeKind::BIGINT:
        return LevelType::kUint64;
      case velox::TypeKind::VARCHAR:
      case velox::TypeKind::VARBINARY:
        return ascending ? LevelType::kAscendingString
                         : LevelType::kDescendingString;
      default:
        return std::nullopt;
    }
  }

  static constexpr bool isStringLevel(LevelType type) {
    return type == LevelType::kAscendingString ||
        type == LevelType::kDescendingString;
  }

  /// Returns the byte width of the integers of a level of 'type', which must be
  /// integral.
  static uint8_t integerBytes(LevelType type) {
    NIMBLE_DCHECK(!isStringLevel(type), "A string level has no integers.");
    return static_cast<uint8_t>(type);
  }

  /// Returns the value that a level stores for 'value', a key column value. A
  /// level orders its values as unsigned integers, so an integer has its sign
  /// bit flipped, and false is 1 and true is 2. A descending column has every
  /// bit of its values inverted.
  ///
  /// For an ascending TINYINT column, -1 is 0x7F and 1 is 0x81.
  template <typename T>
  static uint64_t normalizeKeyValue(T value, bool ascending) {
    static_assert(std::is_integral_v<T>);
    if constexpr (std::is_same_v<T, bool>) {
      const uint8_t normalized = value ? 2 : 1;
      return ascending ? normalized : static_cast<uint8_t>(~normalized);
    } else {
      using Unsigned = std::make_unsigned_t<T>;
      const auto normalized =
          std::bit_cast<Unsigned>(value) ^ (Unsigned{1} << (sizeof(T) * 8 - 1));
      return ascending ? normalized : static_cast<Unsigned>(~normalized);
    }
  }

  /// Returns the key column value that a level stores as 'normalized', which
  /// normalizeKeyValue() returned for it.
  template <typename T>
  static T denormalizeIntegerKeyValue(uint64_t normalized, bool ascending) {
    static_assert(std::is_integral_v<T>);
    if constexpr (std::is_same_v<T, bool>) {
      const auto value = static_cast<uint8_t>(normalized);
      return (ascending ? value : static_cast<uint8_t>(~value)) == 2;
    } else {
      using Unsigned = std::make_unsigned_t<T>;
      const auto value = static_cast<Unsigned>(normalized);
      return std::bit_cast<T>(static_cast<Unsigned>(
          (ascending ? value : static_cast<Unsigned>(~value)) ^
          (Unsigned{1} << (sizeof(T) * 8 - 1))));
    }
  }
};

} // namespace facebook::nimble::index

template <>
struct fmt::formatter<facebook::nimble::index::TrieKeyFormat::LevelType>
    : fmt::formatter<uint32_t> {
  auto format(
      facebook::nimble::index::TrieKeyFormat::LevelType type,
      format_context& context) const {
    return fmt::formatter<uint32_t>::format(
        static_cast<uint32_t>(type), context);
  }
};
