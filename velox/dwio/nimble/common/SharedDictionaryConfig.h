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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "folly/container/F14Set.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"

namespace facebook::nimble {

class SharedDictionaryConfigBuilder;

/// Shared dictionary writer configuration for one value stream.
struct SharedDictionaryConfig {
  /// Where the dictionary alphabet is stored or resolved.
  SharedDictionaryScope scope{SharedDictionaryScope::Stripe};
  /// Dictionary id within File or External scope. Stripe scope assigns this
  /// from the generated auxiliary alphabet stream.
  uint32_t dictionaryId{};
  /// Resolves a provided alphabet instead of building one from written values.
  bool useExternalAlphabet{false};
  /// Candidate encodings for alphabets stored in this file.
  std::vector<EncodingType> alphabetEncodings{};
  /// Stripe scope only: an integer stream keeps the dictionary for its stripe
  /// when the estimated distinct / non-null values of the stripe is at most
  /// this. The stripe is evaluated once, over all of its values, and every
  /// chunk follows the result. One chunk is too small to show repetition that
  /// spans chunks: evaluating the opening chunk alone declines the dictionary
  /// exactly where a shared alphabet pays, on values nearly unique within a
  /// chunk that repeat across the stripe.
  float integerEfficacyThreshold{0.7};
  /// As integerEfficacyThreshold, for string and binary streams. An index
  /// replaces far more bytes of a string than of an integer, so strings keep
  /// the dictionary at a higher distinct fraction.
  float stringEfficacyThreshold{0.8};
  /// Compresses the stored alphabet with the writer's compression options.
  ///
  /// A shared alphabet replaces one copy per chunk, and those copies are
  /// compressed. Storing the survivor uncompressed gives back more than the
  /// copies cost, so sharing can enlarge a file whose duplicate alphabets it
  /// removed. Alphabet encoding narrows to the encodings whose views
  /// decompress, since a view that cannot is handed compressed bytes to read
  /// entries from.
  bool compressAlphabet{false};
};

/// Shared dictionary settings for one value stream whose dictionary is named
/// by a caller-owned resolver key.
struct ProvidedDictionary {
  /// Velox subfield from the writer input root to the configured value stream.
  /// When the path resolves to an array or map, the dictionary applies to the
  /// element or value stream recursively.
  std::string fieldPath;

  /// Dictionary encoding settings for the resolved value stream. The scope
  /// must be External, or File with useExternalAlphabet.
  SharedDictionaryConfig dictionary;
};

/// Shared dictionary settings for one flat-map key served by a provided
/// dictionary.
struct ProvidedFlatmapKeyDictionary {
  /// Flat-map key to configure.
  int64_t key{};

  /// Velox subfield below the keyed flat-map value. Empty selects the keyed
  /// value itself; if that value is an array or map, the dictionary applies to
  /// its element or value stream recursively.
  std::string valueSubfield;

  /// Dictionary encoding settings for the key value stream. The scope must be
  /// External, or File with useExternalAlphabet.
  SharedDictionaryConfig dictionary;
};

/// Provided-dictionary settings for one top-level flat-map column.
struct ProvidedFlatmapColumnDictionary {
  /// Row-field path from the writer input root to the configured flat-map
  /// column. This currently names a top-level writer input column.
  std::string fieldPath;

  /// Per-key shared dictionary settings.
  std::vector<ProvidedFlatmapKeyDictionary> keys;
};

/// One cross-stream shared dictionary: every eligible value stream under its
/// columns encodes against a single dictionary, instead of each value stream
/// getting its own. For example, a group holding one flat-map column gives all
/// of the column's keys one alphabet.
///
/// A column in a group cannot also be configured with a per-column or provided
/// dictionary. Only single-column groups are supported for now.
struct CrossStreamDictionaryGroup {
  /// Ordinals of top-level writer input columns.
  std::vector<uint32_t> columns;

  /// Where the group's alphabet is stored. Only Stripe is supported: File and
  /// External dictionaries are named by the caller.
  SharedDictionaryScope scope{SharedDictionaryScope::Stripe};

  /// Compresses the stored alphabet, as
  /// SharedDictionaryConfig::compressAlphabet does. On by default: one alphabet
  /// serves the whole group, and stored uncompressed it can outweigh the
  /// per-stream copies it replaces.
  bool compressAlphabet{true};
};

/// Shared dictionary writer configuration for a file.
///
/// The configuration has two halves, split by who owns the dictionary's
/// identity rather than by scope.
///
/// Stripe dictionaries are named inside the written file and the writer assigns
/// their ids, so one entry can cover however many value streams a column
/// expands into. Those are enabled by naming top-level columns in |columns|,
/// with |alphabetEncodings| and |compressAlphabet| applying to all of them.
/// Each value stream then decides per stripe whether its dictionary pays.
///
/// External dictionaries, and File dictionaries reading a provided alphabet,
/// are named by a caller-owned resolver key. A key means something only in the
/// caller's store and cannot be synthesized, so one has to be supplied per
/// value stream; those configurations stay addressed by path in |provided| and
/// |providedFlatMaps|.
struct SharedDictionaryEncodingConfig {
  /// Candidate encodings for alphabets stored in this file, for |columns|.
  std::vector<EncodingType> alphabetEncodings;

  /// Compresses the alphabets of |columns| with the writer's compression
  /// options, as SharedDictionaryConfig::compressAlphabet does for one stream.
  bool compressAlphabet{false};

  /// Names of the top-level writer input columns whose value streams get a
  /// Stripe dictionary. A name is matched exactly, so 'a.b' names the column
  /// called 'a.b'. File and External dictionaries are named by the caller and
  /// provided per value stream below.
  ///
  /// Every eligible value stream the column expands into gets its own
  /// dictionary: the value stream of a scalar column, the element or value
  /// stream of an array or map column, and one per key for a flat-map column.
  /// Eligible means an integer or string scalar; a named column with no
  /// eligible value stream is an error.
  ///
  /// Struct members cannot be named. Reaching one needs a path, and a path can
  /// address only a single value stream.
  folly::F14FastSet<std::string> columns;

  /// Value streams served by a caller-provided dictionary.
  std::vector<ProvidedDictionary> provided;

  /// Top-level flat-map columns with per-key provided dictionaries.
  std::vector<ProvidedFlatmapColumnDictionary> providedFlatMaps;

  /// Groups of top-level columns whose value streams share one dictionary per
  /// group. Disjoint from |columns|, |provided| and |providedFlatMaps|.
  std::vector<CrossStreamDictionaryGroup> crossStreamDictionaryGroups;

  /// Supplies external alphabets for External shared dictionary configurations
  /// and File configurations that set useExternalAlphabet.
  std::shared_ptr<const ExternalDictionaryResolver> externalResolver;

  /// Returns true when no value streams request shared dictionary encoding.
  bool empty() const {
    return columns.empty() && provided.empty() && providedFlatMaps.empty() &&
        crossStreamDictionaryGroups.empty();
  }

  /// Returns true when any configured dictionary is stripe scoped.
  bool hasStripeDictionary() const;

  /// Creates an empty builder.
  static SharedDictionaryConfigBuilder builder();

  /// Creates a builder seeded from an existing config. Separate from the
  /// overload above rather than a defaulted argument, because a `= {}` here
  /// would need this class's own default member initializers before they are
  /// parsed.
  static SharedDictionaryConfigBuilder builder(
      SharedDictionaryEncodingConfig&& config);
};

/// Builder for SharedDictionaryEncodingConfig.
class SharedDictionaryConfigBuilder {
 public:
  /// Creates an empty builder.
  SharedDictionaryConfigBuilder();

  /// Creates a builder seeded from config.
  explicit SharedDictionaryConfigBuilder(
      SharedDictionaryEncodingConfig&& config);

  /// Sets the resolver used by external dictionaries and provided file
  /// alphabets.
  SharedDictionaryConfigBuilder& setExternalResolver(
      std::shared_ptr<const ExternalDictionaryResolver> externalResolver);

  /// Sets the alphabet encodings shared by every enabled column.
  SharedDictionaryConfigBuilder& setAlphabetEncodings(
      std::vector<EncodingType> alphabetEncodings);

  /// Sets whether every enabled column compresses its alphabets.
  SharedDictionaryConfigBuilder& setCompressAlphabet(bool compressAlphabet);

  /// Enables shared dictionary encoding for one top-level column, by name.
  SharedDictionaryConfigBuilder& addColumn(std::string column);

  /// Adds a cross-stream dictionary group over the top-level column ordinals
  /// |columns|. Only single-column groups are supported for now.
  SharedDictionaryConfigBuilder& addCrossStreamDictionaryGroup(
      std::vector<uint32_t> columns,
      SharedDictionaryScope scope = SharedDictionaryScope::Stripe,
      bool compressAlphabet = true);

  /// Adds a provided dictionary for one value stream.
  SharedDictionaryConfigBuilder& addProvidedDictionary(
      std::string fieldPath,
      SharedDictionaryConfig dictionary);

  /// Adds a provided dictionary for one top-level flat-map key value stream.
  SharedDictionaryConfigBuilder& addProvidedFlatmapValueDictionary(
      std::string fieldPath,
      int64_t key,
      SharedDictionaryConfig dictionary,
      std::string valueSubfield = "");

  /// Returns the completed config.
  SharedDictionaryEncodingConfig build();

 private:
  SharedDictionaryEncodingConfig config_;
};

} // namespace facebook::nimble
