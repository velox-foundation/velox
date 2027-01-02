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
#include "velox/dwio/nimble/encodings/common/PrefixEncodingLayout.h"

#include <cstring>
#include <limits>

#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble::detail {
namespace {

uint32_t readUint32(const char* position) {
  uint32_t value;
  std::memcpy(&value, position, sizeof(value));
  return value;
}

} // namespace

uint32_t PrefixEncodingLayout::readRestartInterval(
    std::string_view data,
    uint32_t dataOffset) {
  NIMBLE_CHECK_FILE_LE(
      dataOffset, data.size(), "Truncated prefix restart interval");
  NIMBLE_CHECK_FILE_GE(
      data.size() - dataOffset,
      sizeof(uint32_t),
      "Truncated prefix restart interval");
  const auto interval = readUint32(data.data() + dataOffset);
  NIMBLE_CHECK_FILE_GT(interval, 0, "Prefix restart interval must be positive");
  return interval;
}

uint32_t PrefixEncodingLayout::numRestarts(
    uint32_t rowCount,
    uint32_t restartInterval) {
  return rowCount / restartInterval + (rowCount % restartInterval != 0);
}

const char* PrefixEncodingLayout::dataStart(
    std::string_view data,
    uint32_t dataOffset,
    uint32_t numRestarts) {
  const size_t restartOffset = size_t{dataOffset} + sizeof(uint32_t);
  NIMBLE_CHECK_FILE_LE(
      restartOffset, data.size(), "Truncated prefix restart offsets");
  NIMBLE_CHECK_FILE_LE(
      numRestarts,
      (data.size() - restartOffset) / sizeof(uint32_t),
      "Truncated prefix restart offsets");
  return data.data() + restartOffset + size_t{numRestarts} * sizeof(uint32_t);
}

uint32_t PrefixEncodingLayout::restartOffset(
    const char* restartOffsets,
    uint32_t restartIndex,
    const char* dataStart,
    const char* dataEnd) {
  const auto offset =
      readUint32(restartOffsets + size_t{restartIndex} * sizeof(uint32_t));
  NIMBLE_CHECK_FILE_LE(
      offset,
      static_cast<size_t>(dataEnd - dataStart),
      "Prefix restart offset runs past the encoded data");
  return offset;
}

PrefixEncodingLayout::Entry PrefixEncodingLayout::readEntry(
    const char*& position,
    const char* end,
    size_t previousLength) {
  NIMBLE_CHECK_FILE(position <= end, "Truncated prefix entry header");
  NIMBLE_CHECK_FILE_GE(
      end - position, 2 * sizeof(uint32_t), "Truncated prefix entry header");
  const auto sharedPrefixLength = readUint32(position);
  const auto suffixLength = readUint32(position + sizeof(uint32_t));
  NIMBLE_CHECK_FILE_LE(
      sharedPrefixLength, previousLength, "Invalid shared prefix length");
  const auto* suffix = position + 2 * sizeof(uint32_t);
  NIMBLE_CHECK_FILE_LE(
      suffixLength,
      static_cast<size_t>(end - suffix),
      "Prefix suffix runs past the encoded data");
  NIMBLE_CHECK_FILE_LE(
      suffixLength,
      std::numeric_limits<uint32_t>::max() - sharedPrefixLength,
      "Prefix entry length exceeds uint32 range");
  position = suffix + suffixLength;
  return {sharedPrefixLength, std::string_view{suffix, suffixLength}};
}

} // namespace facebook::nimble::detail
