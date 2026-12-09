/*
 * Copyright (c) Meta Platforms, Inc. and its affiliates.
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
#include <span>
#include <vector>

namespace raft {
class resources;
}

namespace facebook::velox::cuvs_velox {

/// Trains spherical k-means on the GPU with cuVS.
class CuvsKMeans {
 public:
  /// Returns nullptr when the current CUDA device cannot run cuVS.
  static std::unique_ptr<CuvsKMeans> create();

  ~CuvsKMeans();

  /// Trains on unit-normalized host vectors. Pass an empty assignments span
  /// to return unit-normalized centroids, or one slot per point to receive
  /// the nearest centroid IDs and get an empty return value.
  std::vector<float> train(
      int32_t dimension,
      int64_t numClusters,
      const float* points,
      int64_t numPoints,
      std::span<int64_t> assignments);

 private:
  CuvsKMeans();

  std::unique_ptr<raft::resources> resources_;
};

} // namespace facebook::velox::cuvs_velox
