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

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "velox/dwio/nimble/common/Checksum.h"
#include "velox/dwio/nimble/tablet/MetadataBuffer.h"

namespace facebook::nimble {

/// Marks a Nimble file as suspended rather than finalized: closed so that a
/// later writer can reopen it for append, instead of sealed.
///
/// A suspended file has a valid footer and remains structurally inspectable.
/// It may omit serving artifacts that require the complete file. A resumed
/// writer rebuilds ordinary state from the sections a reader already consumes
/// and restores only the remaining builder state from this class.
///
/// It is meant to stay that way. The write-path implementation should widen
/// this only after establishing that the existing sections cannot recover the
/// state, or that a new field provides a stronger validation than those
/// sections allow.
///
/// Presence of the `columnar.checkpoint` optional section is the signal that
/// a file is not final. A finalized file never carries it.
class Checkpoint {
 public:
  /// Builder state spilled by an index writer whose index has no incremental
  /// on-disk form. Opaque to the reader: only the index implementation that
  /// produced it can interpret the payload at 'state'.
  struct IndexSpill {
    /// Matches index::IndexFamily. Held as a scalar so the tablet layer does
    /// not depend on the index layer.
    uint8_t family{0};

    /// Index implementation name, matching the name the finalized index
    /// section would carry.
    std::string name;

    /// Version of the spill payload, owned by the index implementation.
    uint32_t stateVersion{0};

    /// Location of the spilled payload.
    MetadataSection state;
  };

  /// Builder state for a file-scope shared dictionary. Only the dictionary
  /// implementation can interpret the payload at 'state'.
  struct DictionarySpill {
    /// Identifier matching the dictionary_id the finalized catalog records.
    uint32_t dictionaryId{0};

    /// Nimble DataType of the alphabet values.
    uint8_t dataType{0};

    /// Version of the spill payload, owned by the dictionary implementation.
    uint32_t stateVersion{0};

    /// Location of the spilled builder state.
    MetadataSection state;
  };

  /// Describes the completed stripe groups of an existing tablet, for
  /// TabletWriter::restore(). Resume builds it from the sections a reader
  /// already consumes, not from the checkpoint section.
  struct State {
    /// Records the number of rows in each existing stripe.
    std::vector<uint32_t> stripeRowCounts;

    /// Records each stripe's absolute byte offset in the existing file.
    std::vector<uint64_t> stripeOffsets;

    /// Records each stripe's physical byte span, including stream trailers.
    std::vector<uint32_t> stripeSizes;

    /// Maps each stripe to its completed stripe group.
    std::vector<uint32_t> stripeGroupIndices;

    /// Locates the completed stripe groups without copying their metadata.
    std::vector<MetadataSection> stripeGroups;

    /// Holds a checksum already fed every byte of the existing file.
    std::unique_ptr<Checksum> checksum;
  };

  /// Returns the format version of the checkpoint that was read.
  uint32_t version() const {
    return version_;
  }

  /// Returns the spilled builder state for the indexes this file did not
  /// materialize.
  const std::vector<IndexSpill>& indexSpills() const {
    return indexSpills_;
  }

  /// Returns the next stream offset SchemaBuilder would allocate. Not
  /// derivable from the schema alone; see Checkpoint.fbs.
  uint32_t nextStreamOffset() const {
    return nextStreamOffset_;
  }

  /// Returns the file-scope shared dictionary states captured mid-write.
  const std::vector<DictionarySpill>& dictionarySpills() const {
    return dictionarySpills_;
  }

  /// Returns the accumulators of the whole-file checksum, or std::nullopt if
  /// the checkpoint has none. See Checksum::accumulators().
  const std::optional<std::array<uint64_t, 8>>& checksumAccumulators() const {
    return checksumAccumulators_;
  }

  /// Returns the number of bytes at the start of the file that
  /// checksumAccumulators() cover.
  uint64_t checksumAccumulatedSize() const {
    return checksumAccumulatedSize_;
  }

  /// Serializes a checkpoint with 'nextStreamOffset', the progress of the
  /// whole-file checksum, and no spills.
  static std::string serialize(
      uint32_t nextStreamOffset,
      const std::array<uint64_t, 8>& checksumAccumulators,
      uint64_t checksumAccumulatedSize);

  /// Deserializes the `columnar.checkpoint` section. Throws CORRUPTED_FILE if
  /// it is corrupt or has no version, and NOT_SUPPORTED if its version is
  /// newer than this build supports.
  static Checkpoint deserialize(std::string_view data);

 private:
  Checkpoint() = default;

  uint32_t version_{0};
  std::vector<IndexSpill> indexSpills_;
  uint32_t nextStreamOffset_{0};
  std::vector<DictionarySpill> dictionarySpills_;
  std::optional<std::array<uint64_t, 8>> checksumAccumulators_;
  uint64_t checksumAccumulatedSize_{0};
};

} // namespace facebook::nimble
