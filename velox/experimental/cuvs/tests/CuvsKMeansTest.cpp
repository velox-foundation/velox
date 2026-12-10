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

#include "velox/experimental/cuvs/CuvsKMeans.h"

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "velox/common/vectorindex/FaissLocalVectorIndex.h"
#include "velox/common/vectorindex/GpuLocalVectorIndex.h"

namespace facebook::velox::cuvs_velox {
namespace {

using namespace common::vectorindex;

TEST(CuvsKMeansTest, trainsAndAssigns) {
  auto trainer = CuvsKMeans::create();
  if (!trainer) {
    GTEST_SKIP() << "A GPU supported by cuVS is required";
  }

  // The two clusters have distinct normalized means, neither of which is
  // present in the training set. Alternating signs also exercise full-input
  // training because using every other row would miss one cluster.
  const std::vector<float> points{
      0.6,
      0.8,
      -0.6,
      0.8,
      0.8,
      0.6,
      -0.8,
      0.6,
      0.6,
      0.8,
      -0.6,
      0.8,
      0.8,
      0.6,
      -0.8,
      0.6};
  const auto centroids = trainer->train(2, 2, points.data(), 8, {});
  ASSERT_EQ(centroids.size(), 4);
  const auto a = std::sqrt(0.5f);
  EXPECT_NEAR(std::abs(centroids[0]), a, 1e-6);
  EXPECT_NEAR(centroids[1], a, 1e-6);
  EXPECT_NEAR(centroids[2], -centroids[0], 1e-6);
  EXPECT_NEAR(centroids[3], a, 1e-6);

  std::vector<int64_t> assignments(8);
  trainer->train(2, 2, points.data(), 8, assignments);
  ASSERT_NE(assignments[0], assignments[1]);
  for (size_t i = 2; i < assignments.size(); ++i) {
    EXPECT_EQ(assignments[i], assignments[i % 2]);
  }
}

TEST(CuvsKMeansTest, rejectsWrongAssignmentSize) {
  auto trainer = CuvsKMeans::create();
  if (!trainer) {
    GTEST_SKIP() << "A GPU supported by cuVS is required";
  }

  const std::array<float, 4> points{1, 0, 0, 1};
  std::array<int64_t, 3> assignments{-1, -1, -1};
  EXPECT_THROW(
      trainer->train(2, 1, points.data(), 2, std::span(assignments).first(1)),
      std::invalid_argument);
  EXPECT_THROW(
      trainer->train(2, 1, points.data(), 2, assignments),
      std::invalid_argument);
  EXPECT_THAT(assignments, ::testing::ElementsAre(-1, -1, -1));
}

TEST(CuvsKMeansTest, emptyClustersHaveUnitCentroids) {
  auto trainer = CuvsKMeans::create();
  if (!trainer) {
    GTEST_SKIP() << "A GPU supported by cuVS is required";
  }

  // Include a zero input before the training rows with a usable direction.
  const std::vector<float> points{0, 0, 1, 0, 1, 0, 1, 0};
  EXPECT_THAT(
      trainer->train(2, 3, points.data(), 4, {}),
      ::testing::ElementsAre(
          ::testing::FloatEq(1),
          0,
          ::testing::FloatEq(1),
          0,
          ::testing::FloatEq(1),
          0));
}

TEST(CuvsKMeansTest, retriesOnCpuWhenCuvsRunsOutOfMemory) {
  constexpr int32_t kDimension = 4;
  constexpr int64_t kRows = 128;
  constexpr int64_t kClusters = 3;
  if (!CuvsKMeans::create()) {
    GTEST_SKIP() << "A GPU supported by cuVS is required";
  }

  std::vector<float> values(kRows * kDimension, 0);
  for (int64_t row = 0; row < kRows; ++row) {
    values[row * kDimension + row % kClusters] = 1;
  }

  const auto accelerator = makeGpuLocalVectorIndexAccelerator({.build = true});
  const auto searchOnly = makeGpuLocalVectorIndexAccelerator({});
  const auto largeGroupsOnly = makeGpuLocalVectorIndexAccelerator(
      {.build = true, .minBuildSize = kRows + 1});

  rmm::mr::cuda_memory_resource upstream;
  bool failedAllocation = false;
  // Fail the first allocation made through the GPU memory resource.
  auto previousResource = rmm::mr::set_current_device_resource(
      rmm::mr::callback_memory_resource(
          [&](cuda::stream_ref stream, size_t bytes, size_t alignment, void*) {
            if (!failedAllocation) {
              failedAllocation = true;
              throw rmm::out_of_memory("injected GPU allocation failure");
            }
            return upstream.allocate(stream, bytes, alignment);
          },
          [&](cuda::stream_ref stream,
              void* ptr,
              size_t bytes,
              size_t alignment,
              void*) { upstream.deallocate(stream, ptr, bytes, alignment); }));
  SCOPE_EXIT {
    rmm::mr::set_current_device_resource(std::move(previousResource));
  };

  const auto train = [&](const LocalVectorIndexAccelerator* accelerator) {
    return FaissLocalVectorIndex::trainCentroids(
        VectorIndexMetric::kCosine,
        kClusters,
        Embeddings(values, kDimension),
        {},
        1,
        accelerator);
  };
  const auto cpu = train(nullptr);
  EXPECT_EQ(train(searchOnly.get()), cpu);
  EXPECT_EQ(train(largeGroupsOnly.get()), cpu);
  EXPECT_FALSE(failedAllocation);

  const auto centroids = train(accelerator.get());
  EXPECT_TRUE(failedAllocation);
  ASSERT_EQ(centroids.size(), kClusters * kDimension);
  std::vector<std::array<float, kDimension>> centers;
  for (int64_t cluster = 0; cluster < kClusters; ++cluster) {
    std::array<float, kDimension> center;
    std::copy_n(
        centroids.begin() + cluster * kDimension, kDimension, center.begin());
    centers.push_back(center);
  }
  using Center = std::array<float, kDimension>;
  EXPECT_THAT(
      centers,
      ::testing::UnorderedElementsAre(
          Center{1, 0, 0, 0}, Center{0, 1, 0, 0}, Center{0, 0, 1, 0}));
}

} // namespace
} // namespace facebook::velox::cuvs_velox
