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

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace facebook::nimble::detail {

// Parses the shared restart table and entry layout of prefix-compressed data.
class PrefixEncodingLayout {
 public:
  struct Entry {
    uint32_t sharedPrefixLength;
    std::string_view suffix;
  };

  // Validates the restart interval before reading it from the encoded data.
  static uint32_t readRestartInterval(
      std::string_view data,
      uint32_t dataOffset);

  // Computes ceil(rowCount / restartInterval) for a positive interval.
  static uint32_t numRestarts(uint32_t rowCount, uint32_t restartInterval);

  // Validates the restart table before returning the first encoded entry.
  static const char*
  dataStart(std::string_view data, uint32_t dataOffset, uint32_t numRestarts);

  // Reads an offset from a validated restart table and bounds it by the
  // entries.
  static uint32_t restartOffset(
      const char* restartOffsets,
      uint32_t restartIndex,
      const char* dataStart,
      const char* dataEnd);

  // Validates the entry and its reconstructed length before advancing position.
  // previousLength bounds the bytes shared with the preceding entry.
  static Entry
  readEntry(const char*& position, const char* end, size_t previousLength);
};

} // namespace facebook::nimble::detail
