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
#include "velox/dwio/nimble/common/Checksum.h"
#include "velox/dwio/nimble/common/Exceptions.h"

#define XXH_INLINE_ALL
#include <xxhash.h>

namespace facebook::nimble {

namespace {
class Xxh3_64Checksum : public Checksum {
 public:
  Xxh3_64Checksum() : state_{XXH3_createState()} {
    NIMBLE_DCHECK_NOT_NULL(state_, "Failed to initialize Xxh3_64Checksum.");
    reset();
  }

  ~Xxh3_64Checksum() override {
    XXH3_freeState(state_);
  }

  void reset() override {
    const auto result = XXH3_64bits_reset(state_);
    NIMBLE_CHECK(result != XXH_ERROR, "XXH3_64bits_reset error.");
  }

  void update(std::string_view data) override {
    const auto result = XXH3_64bits_update(state_, data.data(), data.size());
    NIMBLE_CHECK(result != XXH_ERROR, "XXH3_64bits_update error.");
  }

  uint64_t getChecksum64(bool reset) override {
    auto ret = static_cast<uint64_t>(XXH3_64bits_digest(state_));
    if (UNLIKELY(reset)) {
      this->reset();
    }
    return ret;
  }

  uint32_t getChecksum32(bool reset) override {
    return narrow(getChecksum64(reset));
  }

  // Adds the 8 accumulators, which every 64-byte stripe of input updates, and
  // the number of bytes folded into them. XXH3 folds input in whole stripes
  // and buffers the rest, at most 256 bytes, so the length is a multiple of
  // 64. folly::dynamic holds integers as int64_t, so each accumulator keeps
  // its 64 bits as an int64.
  folly::dynamic serialize() const override {
    folly::dynamic obj = Checksum::serialize();
    folly::dynamic accumulators = folly::dynamic::array;
    for (const uint64_t accumulator : state_->acc) {
      accumulators.push_back(static_cast<int64_t>(accumulator));
    }
    obj["accumulators"] = std::move(accumulators);
    obj["length"] =
        static_cast<int64_t>(state_->totalLen - state_->bufferedSize);
    return obj;
  }

  // Returns a checksum that continues from 'obj', which serialize() returned,
  // with an empty buffer. The digest takes its last 64 bytes from the buffer,
  // so it needs at least 64 bytes fed afterwards.
  static std::unique_ptr<Checksum> create(const folly::dynamic& obj) {
    NIMBLE_CHECK_EQ(
        obj["type"].asString(),
        toString(ChecksumType::XXH3_64),
        "Serialized checksum of another type.");
    const auto& accumulators = obj["accumulators"];
    NIMBLE_CHECK_FILE_EQ(
        accumulators.size(),
        XXH_ACC_NB,
        "Serialized checksum has the wrong number of accumulators.");
    auto checksum = std::make_unique<Xxh3_64Checksum>();
    auto* const state = checksum->state_;
    for (size_t i = 0; i < XXH_ACC_NB; ++i) {
      state->acc[i] = static_cast<uint64_t>(accumulators[i].getInt());
    }
    const auto length = static_cast<uint64_t>(obj["length"].getInt());
    state->totalLen = length;

    // The stripe's position in its block picks the secret for the next stripe
    // and when the accumulators are next scrambled.
    state->nbStripesSoFar =
        (length / XXH_STRIPE_LEN) % state->nbStripesPerBlock;
    return checksum;
  }

  uint64_t computeChecksum64(std::string_view data) override {
    // The one-shot entry point skips the streaming state machine entirely and
    // reaches XXH3's specialized small-input paths. Reset so accumulated state
    // cannot leak into a later getChecksum64().
    reset();
    return static_cast<uint64_t>(XXH3_64bits(data.data(), data.size()));
  }

  uint32_t computeChecksum32(std::string_view data) override {
    return narrow(computeChecksum64(data));
  }

  ChecksumType getType() const override {
    return ChecksumType::XXH3_64;
  }

 private:
  // Folds the high half into the low half, so the result depends on all 64
  // bits even for a digest whose low half is the weaker one.
  //
  // This value is persisted in stripe-group metadata. Changing it invalidates
  // the checksums in every file already written.
  static uint32_t narrow(uint64_t checksum) {
    return static_cast<uint32_t>(checksum ^ (checksum >> 32));
  }

  XXH3_state_t* const state_;
};
} // namespace

folly::dynamic Checksum::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["type"] = toString(getType());
  return obj;
}

std::unique_ptr<Checksum> ChecksumFactory::create(ChecksumType type) {
  switch (type) {
    case ChecksumType::XXH3_64:
      return std::make_unique<Xxh3_64Checksum>();
    default:
      NIMBLE_UNSUPPORTED("Unsupported checksum type: {}", type);
  }
}

std::unique_ptr<Checksum> ChecksumFactory::deserialize(
    const folly::dynamic& obj) {
  // folly reports an object of the wrong shape, such as one that is not an
  // object or lacks a field, with its own exceptions.
  try {
    NIMBLE_CHECK_FILE_EQ(
        obj.count("type"), size_t{1}, "Serialized checksum has no type.");
    if (obj["type"] == toString(ChecksumType::XXH3_64)) {
      return Xxh3_64Checksum::create(obj);
    }
    NIMBLE_UNSUPPORTED("Unsupported checksum type: {}", obj["type"].asString());
  } catch (const NimbleException&) {
    throw;
  } catch (const std::exception& error) {
    NIMBLE_FILE_FAIL("Serialized checksum is malformed: {}", error.what());
  }
}

} // namespace facebook::nimble
