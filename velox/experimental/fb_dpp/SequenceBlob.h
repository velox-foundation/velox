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

#include <string>
#include <string_view>
#include <vector>

#include <folly/container/F14Map.h>

#include "velox/common/memory/MemoryPool.h"
#include "velox/type/Type.h"

namespace facebook::nimble::serde {
class StreamDataParser;
} // namespace facebook::nimble::serde

namespace facebook::velox::fb_dpp {

/// Header byte of a Sequence Storage value: Nimble serialization, no outer
/// compression.
constexpr uint8_t kSequenceStorageNimbleHeader = 0x04;

/// Maps the streams of the Nimble serializer batches of a Sequence Storage use
/// case to traits. A value is a ROW of flat map columns keyed by trait id, each
/// key an array of the trait's values over the events of a window, e.g.
/// ROW<int_traits: MAP<BIGINT, ARRAY<INTEGER>>, long_traits: MAP<BIGINT,
/// ARRAY<BIGINT>>>. The server projects the values to some keys, which
/// renumbers the streams; 'projected' gives these keys in the server's order.
class SequenceBlobSchema {
 public:
  /// 'projected' has subfields like long_traits["7"].
  SequenceBlobSchema(
      const RowTypePtr& valueType,
      const std::vector<std::string>& projected);

  /// The streams of a trait.
  struct TraitStreams {
    /// Index of the array lengths stream, one row per window.
    int32_t lengths;
    /// Index of the elements stream, one row per event.
    int32_t elements;
    /// INTEGER or BIGINT.
    TypeKind kind;
  };

  /// Returns the streams of 'subfield'. Throws if it is not projected.
  const TraitStreams& streams(const std::string& subfield) const;

 private:
  folly::F14FastMap<std::string, TraitStreams> traits_;
};

/// Sets 'streams' to the bytes of each stream of the Sequence Storage value
/// 'value' by stream index. A stream the value does not have is empty or past
/// the end of 'streams'. 'value' starts
/// with kSequenceStorageNimbleHeader, followed by a Nimble serializer batch of
/// one row. The views borrow from 'value' or 'parser'. Keep both alive, and do
/// not reuse the parser, until all views have been consumed.
void parseSequenceWindow(
    std::string_view value,
    nimble::serde::StreamDataParser& parser,
    std::vector<std::string_view>& streams);

} // namespace facebook::velox::fb_dpp
