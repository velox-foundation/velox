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

#include <cstdint>

#include <folly/CPortability.h>

#include "velox/functions/lib/Murmur3Hash32Base.h"
#include "velox/functions/sparksql/JavaFloatingPoint.h"
#include "velox/type/DecimalUtil.h"
#include "velox/type/HugeInt.h"
#include "velox/type/StringView.h"
#include "velox/type/Timestamp.h"

namespace facebook::velox::functions::sparksql {

/// Computes Spark-compatible Murmur3 hashes.
///
/// Follows org.apache.spark.unsafe.hash.Murmur3_x86_32, using hashUnsafeBytes
/// for byte sequences. Defines `hashInt32`, `hashInt64`, `hashFloat`,
/// `hashDouble`, `hashBytes`, `hashLongDecimal` and `hashTimestamp` in the
/// header so they can be inlined into per-row hash loops.
class Murmur3Hash final : public Murmur3Hash32Base {
 public:
  using SeedType = int32_t;
  using ReturnType = int32_t;

  /// Hashes a 32-bit integer value.
  static uint32_t hashInt32(int32_t input, uint32_t seed) {
    uint32_t k1 = mixK1(input);
    uint32_t h1 = mixH1(seed, k1);
    return fmix(h1, 4);
  }

  /// Hashes a 64-bit integer value.
  FOLLY_ALWAYS_INLINE static uint32_t hashInt64(int64_t input, uint32_t seed) {
    return Murmur3Hash32Base::hashInt64(input, seed);
  }

  /// Hashes a float value, using canonical NaN bits and treating both zeros
  /// alike.
  static uint32_t hashFloat(float input, uint32_t seed) {
    const auto inputBits = input == 0.0f ? 0 : JavaFloatingPoint::bits(input);
    return hashInt32(static_cast<int32_t>(inputBits), seed);
  }

  /// Hashes a double value, using canonical NaN bits and treating both zeros
  /// alike.
  static uint32_t hashDouble(double input, uint32_t seed) {
    const auto inputBits = input == 0.0 ? 0 : JavaFloatingPoint::bits(input);
    return hashInt64(static_cast<int64_t>(inputBits), seed);
  }

  /// Hashes bytes using Spark's legacy per-byte tail mixing.
  static uint32_t hashBytes(const StringView& input, uint32_t seed) {
    return Murmur3Hash32Base::hashBytes(input.data(), input.size(), seed);
  }

  /// Hashes a long decimal value using Spark's byte representation.
  static uint32_t hashLongDecimal(int128_t input, uint32_t seed) {
    char out[sizeof(int128_t)];
    int32_t length = DecimalUtil::toByteArray(input, out);
    return hashBytes(StringView(out, length), seed);
  }

  /// Hashes a timestamp by its microsecond value.
  static uint32_t hashTimestamp(Timestamp input, uint32_t seed) {
    return hashInt64(input.toMicros(), seed);
  }
};

} // namespace facebook::velox::functions::sparksql
