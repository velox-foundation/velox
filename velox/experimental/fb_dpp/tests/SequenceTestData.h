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

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "velox/dwio/nimble/serializer/Options.h"
#include "velox/experimental/fb_dpp/SequenceMerge.h"
#include "velox/type/Type.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::velox::fb_dpp::test {

/// The values of the traits of one Sequence Storage window by subfield, e.g.
/// long_traits["7"].
using WindowTraits = std::map<std::string, std::vector<int64_t>>;

/// Makes Sequence Storage values and the expected results of merging them.
class SequenceTestData {
 public:
  SequenceTestData(RowTypePtr valueType, memory::MemoryPool* pool)
      : valueType_(std::move(valueType)), pool_(pool), maker_(pool) {}

  /// Returns a Sequence Storage value: the header byte and a Nimble
  /// serializer batch of one row with 'traits', projected to 'projected' the
  /// way the server projects. 'policyCreator' chooses the encodings.
  std::string makeWindow(
      const WindowTraits& traits,
      const std::vector<std::string>& projected,
      const nimble::EncodingSelectionPolicyCreator& policyCreator =
          nimble::defaultEncodingSelectionPolicyCreator()) const;

  /// Returns the merge of 'trait' for one row on the host: 'windows' newest
  /// first, each with ascending timestamps, and the logged events. The
  /// storage events are cut to 'window', [startTs, endTs], if given, as
  /// cutEvents() in the DataFM index source cuts them. The merge is
  /// datafm_sequence_merge_encoded's.
  static std::vector<int64_t> expectedRow(
      const std::vector<WindowTraits>& windows,
      const std::vector<int64_t>& loggedTimestamps,
      const std::vector<int64_t>& loggedTrait,
      const std::string& timestamp,
      const std::string& trait,
      int32_t cap,
      const std::optional<std::pair<int64_t, int64_t>>& window);

  /// Returns [startTs, endTs] of the storage events that a row with
  /// 'queryTime' keeps, as the row window of the DataFM index source.
  static std::pair<int64_t, int64_t> historyWindow(
      int64_t queryTime,
      const SequenceMergeConfig::HistoryWindow& window);

  /// Writes 'rows' to a Nimble file at 'path', uncompressed, with the columns
  /// in 'flatMapColumns' as flat maps.
  static void writeNimbleFile(
      const RowVectorPtr& rows,
      const std::vector<std::string>& flatMapColumns,
      const std::string& path,
      memory::MemoryPool& pool);

  /// Splits long_traits["7"] into the column and the key.
  static std::pair<std::string, int64_t> splitSubfield(
      const std::string& subfield);

 private:
  VectorPtr makeColumn(
      const TypePtr& type,
      const std::map<int64_t, std::vector<int64_t>>& keys) const;

  const RowTypePtr valueType_;
  memory::MemoryPool* const pool_;
  mutable velox::test::VectorMaker maker_;
};

} // namespace facebook::velox::fb_dpp::test
