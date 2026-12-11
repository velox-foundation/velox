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

#include "velox/common/vectorindex/FaissLocalVectorIndex.h"

#include <algorithm>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#ifdef VELOX_TEST_GPU_TRAINING
#include "velox/common/vectorindex/GpuFaissDevice.h"
#include "velox/common/vectorindex/GpuLocalVectorIndex.h"
#endif

namespace facebook::velox::common::vectorindex {
namespace {

// Training returns the requested number of unit-length centroids in one or
// two levels. Fewer embeddings than clusters give one centroid per embedding.
TEST(TrainCentroidsTest, trainCentroids) {
  std::shared_ptr<LocalVectorIndexAccelerator> accelerator;
#ifdef VELOX_TEST_GPU_TRAINING
  if (GpuFaissDevice::numDevices() == 0) {
    GTEST_SKIP() << "No CUDA device";
  }
  accelerator = makeGpuLocalVectorIndexAccelerator({.build = true});
#endif

  constexpr int32_t kDimension{8};
  const CodecOptions options{.maxFlatClusters = 100};
  constexpr int64_t kNumEmbeddings{2'000};
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  std::vector<float> embeddings(kNumEmbeddings * kDimension);
  for (auto& value : embeddings) {
    value = normal(random);
  }
  for (int64_t i = 0; i < kNumEmbeddings; ++i) {
    EmbeddingNormalizer::normalize(
        VectorIndexMetric::kCosine,
        std::span(embeddings).subspan(i * kDimension, kDimension));
  }
  const auto train = [&](int64_t numClusters, int32_t numThreads) {
    return FaissLocalVectorIndex::trainCentroids(
        VectorIndexMetric::kCosine,
        numClusters,
        Embeddings(embeddings, kDimension),
        options,
        numThreads,
        accelerator.get());
  };

  for (const auto& [numClusters, numThreads] :
       {std::pair<int64_t, int32_t>{16, 1},
        {options.maxFlatClusters + 50, 1},
        {options.maxFlatClusters + 50, 2},
        {kNumEmbeddings + 1, 1}}) {
    SCOPED_TRACE(
        fmt::format("{} clusters, {} threads", numClusters, numThreads));
    const auto centroids = train(numClusters, numThreads);
    ASSERT_EQ(
        std::min(numClusters, kNumEmbeddings) * kDimension, centroids.size());
    for (size_t i = 0; i < centroids.size(); i += kDimension) {
      float norm{0};
      for (auto j = i; j < i + kDimension; ++j) {
        norm += centroids[j] * centroids[j];
      }
      EXPECT_NEAR(1, norm, 1e-5);
    }
    EXPECT_EQ(centroids, train(numClusters, numThreads));
  }
}

} // namespace
} // namespace facebook::velox::common::vectorindex
