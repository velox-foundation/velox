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

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace facebook::velox::functions::prestosql {

/// Enables cuVS for the array overloads of Presto cosine_similarity,
/// dot_product and l2_squared. Link velox_cuvs_vector_distance and call this
/// after registering the Presto scalar functions with the same prefix.
void registerCuvsVectorDistanceFunctions(
    const std::string& prefix = "",
    std::string_view defaultOwner = {});

namespace detail {

enum class VectorDistanceMetric { kCosine, kDotProduct, kL2Squared };

struct HostValidityMask {
  std::span<const std::byte> bytes;
  int64_t bitOffset{0};
};

struct FloatMatrix {
  std::span<const float> values;
  int64_t rows;
  HostValidityMask rowValidity{};
  HostValidityMask elementValidity{};

  bool hasValidity() const {
    return !rowValidity.bytes.empty() || !elementValidity.bytes.empty();
  }
};

bool hasCudaDevice();

// A masked call writes one validity bit per score. A score is only defined
// when its bit is set. Pass an empty validity span for inputs without masks.
// Returns false on GPU allocation or CUDA runtime failure so the caller can
// retry on the CPU.
bool tryCuvsVectorDistance(
    VectorDistanceMetric metric,
    FloatMatrix left,
    FloatMatrix right,
    int64_t width,
    std::span<float> scores,
    std::span<uint32_t> validity);

} // namespace detail
} // namespace facebook::velox::functions::prestosql
