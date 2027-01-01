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

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/vector/ComplexVector.h"

// The interface between Nimble and the codecs of KeyPack nodes
// (Kind::KeyPack).
//
// An KeyPack node's codec stream holds, per stripe, one self-describing
// container that codes the stripe's present rows:
//
//   u8 format version | u8 codec type | varint row count | codec payload
//
// Nimble's writer and readers handle the node's nulls, flat-map keys and
// streams, and call an KeyPackCodecProvider to code and decode containers.
// The provider is compiled in by builds that have it (see
// KeyPackCodecRegistry.h). Without one, writers refuse KeyPack columns and
// readers refuse KeyPack nodes.

namespace facebook::nimble {

class EncodingSelectionPolicyBase;

namespace keypack {

/// Options of the provider's encoders. Defined by the provider; Nimble only
/// carries them from WriterOptions to the provider.
struct KeyPackEncodeOptions;

/// The codec choice of one column or flat-map key, carried by the caller from
/// one stripe to the next so that most stripes are coded with one codec
/// instead of every candidate. Defined by the provider; create one with
/// newCodecChoice().
struct KeyPackCodecChoice;

/// The codec choices of one cross-feature group of keys, carried by the
/// caller from one stripe to the next. Defined by the provider; create one
/// with newGroupChoice().
struct KeyPackGroupChoice;

/// What the provider decoded from a container, kept for decoding the
/// container's followers. Defined by the provider.
struct DecodedContainer;

/// A decoded container.
struct DecodedKeyPack {
  /// The rows, of the type passed to decode().
  velox::VectorPtr vector;
  /// The provider's decoded container, which followers are decoded against.
  /// Empty for id lists.
  std::shared_ptr<const DecodedContainer> container;
};

/// Codes and decodes KeyPack containers. Nimble calls it once per container,
/// so the coding work stays inside the provider.
class KeyPackCodecProvider {
 public:
  /// Creates the policy of the integer streams a provider encodes with Nimble
  /// encodings.
  using EncodingSelectionPolicyCreator =
      std::function<std::unique_ptr<EncodingSelectionPolicyBase>(DataType)>;

  virtual ~KeyPackCodecProvider() = default;

  /// Returns a codec choice with no trials yet, for encode() and encodeIds().
  virtual std::shared_ptr<KeyPackCodecChoice> newCodecChoice() const = 0;

  /// Returns a group choice with no trials yet, for encodeGroup().
  virtual std::shared_ptr<KeyPackGroupChoice> newGroupChoice() const = 0;

  /// Returns the options a writer codes with: 'options' when set, otherwise
  /// the provider's defaults, with 'writerPolicyCreator' as the integer stream
  /// policy when the options leave it empty.
  virtual std::shared_ptr<const KeyPackEncodeOptions> resolveOptions(
      const std::shared_ptr<KeyPackEncodeOptions>& options,
      const EncodingSelectionPolicyCreator& writerPolicyCreator) const = 0;

  /// Like resolveOptions(), but the integer streams always use
  /// 'whiteBoxPolicyCreator', even when 'options' sets a policy, so that
  /// columns written without a general-purpose compressor stay so.
  virtual std::shared_ptr<const KeyPackEncodeOptions> resolveWhiteBoxOptions(
      const std::shared_ptr<KeyPackEncodeOptions>& /*options*/,
      const EncodingSelectionPolicyCreator& /*whiteBoxPolicyCreator*/) const {
    NIMBLE_UNSUPPORTED(
        "This KeyPack codec provider cannot write white-box columns.");
  }

  /// Codes 'rows', of type ARRAY(ARRAY(BIGINT)) with no null rows, reusing
  /// and updating 'choice', the column's choice from earlier stripes.
  virtual std::string encode(
      const velox::ArrayVector& rows,
      const KeyPackEncodeOptions& options,
      velox::memory::MemoryPool& pool,
      KeyPackCodecChoice& choice) const = 0;

  /// Codes 'rows', id lists of type ARRAY(BIGINT) with no null rows, reusing
  /// and updating 'choice' like encode(). Decode with decodeIds().
  virtual std::string encodeIds(
      const velox::ArrayVector& rows,
      const KeyPackEncodeOptions& options,
      velox::memory::MemoryPool& pool,
      KeyPackCodecChoice& choice) const = 0;

  /// Codes the rows of parallel keys of one stripe, one container per key,
  /// reusing and updating 'choice', the group's choice from earlier stripes.
  /// The caller guarantees that the keys' full rows line up.
  virtual std::vector<std::string> encodeGroup(
      std::span<const velox::ArrayVector* const> keys,
      std::span<const std::string> keyNames,
      const KeyPackEncodeOptions& options,
      velox::memory::MemoryPool& pool,
      KeyPackGroupChoice& choice) const = 0;

  /// Decodes 'data' into rows of 'type' (ARRAY(ARRAY(BIGINT))). A kFollower
  /// container needs its decoded 'leader'.
  virtual DecodedKeyPack decode(
      std::string_view data,
      const velox::TypePtr& type,
      velox::memory::MemoryPool& pool,
      const DecodedKeyPack* leader) const = 0;

  /// Decodes a container written by encodeIds() into id lists of type
  /// ARRAY(BIGINT).
  virtual velox::VectorPtr decodeIds(
      std::string_view data,
      velox::memory::MemoryPool& pool) const = 0;

  /// Returns the leader key name of a kFollower container, nullopt for other
  /// codecs.
  virtual std::optional<std::string> leaderKey(std::string_view data) const = 0;
};

} // namespace keypack
} // namespace facebook::nimble
