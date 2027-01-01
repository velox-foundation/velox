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

#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "folly/container/F14Map.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/dwio/nimble/encodings/KeyPackCodecProvider.h"
#include "velox/dwio/nimble/writer/FieldWriter.h"

// Field writers of KeyPack nodes, used by FieldWriter.cpp.
namespace facebook::nimble::detail {

class KeyPackFieldWriter;

// Codes the KeyPack values of one cross-feature group of flat-map keys
// together, so that keys can be coded as followers of a leader key. The first
// member stream the writer materializes in a stripe codes every member. The
// members' codec streams may be materialized on different encoding threads.
class KeyPackGroupEncoder {
 public:
  explicit KeyPackGroupEncoder(FieldWriterContext& context);

  // Adds the value writer of flat-map key 'key'.
  void addMember(std::string key, KeyPackFieldWriter& writer);

  // Returns the container of 'writer' for the current stripe, coding all
  // members with rows in the stripe on the first call.
  std::string encode(const KeyPackFieldWriter& writer);

  // Forgets the current stripe's containers.
  void reset();

 private:
  struct Member {
    std::string key;
    KeyPackFieldWriter* writer;
  };

  FieldWriterContext& context_;
  const keypack::KeyPackCodecProvider& codecProvider_;
  std::mutex mutex_;
  std::vector<Member> members_;
  // The current stripe's containers, by member writer. Empty until a member
  // is encoded.
  folly::F14FastMap<const KeyPackFieldWriter*, std::string> containers_;
  bool encoded_{false};
  // The leader, followers and codecs chosen on earlier stripes, reused by
  // later ones. Kept across stripes; guarded by 'mutex_'.
  // Opaque to the writer: the codec provider creates and updates it.
  const std::shared_ptr<keypack::KeyPackGroupChoice> choice_;
};

// Creates the writer of KeyPack node 'type', an ARRAY(ARRAY(BIGINT)) or an
// ARRAY(BIGINT) id list.
std::unique_ptr<FieldWriter> createKeyPackFieldWriter(
    FieldWriterContext& context,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& type);

// Puts value writer 'valueField' of flat-map key 'key' into its
// cross-feature group, if 'groupOfKey' lists the key.
void joinKeyPackGroup(
    FieldWriter& valueField,
    std::string_view key,
    const folly::F14FastMap<std::string, KeyPackGroupEncoder*>& groupOfKey);

} // namespace facebook::nimble::detail
