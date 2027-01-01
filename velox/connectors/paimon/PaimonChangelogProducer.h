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
#include <string>
#include <string_view>

namespace facebook::velox::connector::paimon {

/// How a primary-key table writes changelog files, which tell streaming reads
/// each change of the rows of the table. Set by the 'changelog-producer' table
/// option. Batch reads do not read changelog files.
enum class PaimonChangelogProducer {
  /// Writes no changelog files.
  kNone,
  /// Writes the input rows, with their row kinds, to changelog files as well.
  /// For input that is a complete changelog, such as the rows of a CDC source.
  kInput,
  /// Writes changelog files in each full compaction, by comparing its result
  /// with that of the previous one. Costs less than kLookup, but the changes
  /// show up only after the next full compaction.
  kFullCompaction,
  /// Writes changelog files in each compaction of level-0 files, by looking up
  /// the old rows of their keys in the higher levels.
  kLookup,
};

/// Returns the 'changelog-producer' option value of the changelog producer,
/// e.g. "full-compaction".
std::string paimonChangelogProducerString(
    PaimonChangelogProducer changelogProducer);

/// Parses a 'changelog-producer' option value, ignoring capitalization as
/// Paimon Java does.
PaimonChangelogProducer paimonChangelogProducerFromString(
    std::string_view value);

} // namespace facebook::velox::connector::paimon

template <>
struct fmt::formatter<
    facebook::velox::connector::paimon::PaimonChangelogProducer>
    : formatter<std::string> {
  auto format(
      facebook::velox::connector::paimon::PaimonChangelogProducer
          changelogProducer,
      format_context& ctx) const {
    return formatter<std::string>::format(
        facebook::velox::connector::paimon::paimonChangelogProducerString(
            changelogProducer),
        ctx);
  }
};
