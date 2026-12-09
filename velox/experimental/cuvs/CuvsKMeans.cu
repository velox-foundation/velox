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

#include <cuda_runtime_api.h>
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/norm.cuh>

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace facebook::velox::cuvs_velox {
namespace {

struct NormalizeCentroid {
  int64_t dimension;
  const float* squaredNorms;
  const float* fallback;

  __device__ float operator()(int64_t offset, float value) const {
    const auto squaredNorm = squaredNorms[offset / dimension];
    return squaredNorm > 0 ? value * rsqrtf(squaredNorm)
                           : fallback[offset % dimension];
  }
};

} // namespace

std::unique_ptr<CuvsKMeans> CuvsKMeans::create() {
  int device;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
      properties.major < 7) {
    return nullptr;
  }
  return std::unique_ptr<CuvsKMeans>(new CuvsKMeans());
}

CuvsKMeans::CuvsKMeans() : resources_(std::make_unique<raft::resources>()) {}

CuvsKMeans::~CuvsKMeans() = default;

std::vector<float> CuvsKMeans::train(
    int32_t dimension,
    int64_t numClusters,
    const float* points,
    int64_t numPoints,
    std::span<int64_t> assignments) {
  if (!assignments.empty() && std::ssize(assignments) != numPoints) {
    throw std::invalid_argument(
        "K-means requires one assignment slot per point");
  }
  if (numPoints == numClusters && assignments.empty()) {
    return {points, points + numPoints * dimension};
  }

  const auto& resources = *resources_;
  auto devicePoints =
      raft::make_device_matrix<float, int64_t>(resources, numPoints, dimension);
  auto deviceCentroids = raft::make_device_matrix<float, int64_t>(
      resources, numClusters, dimension);
  raft::copy(
      resources,
      devicePoints.view(),
      raft::make_host_matrix_view<const float, int64_t>(
          points, numPoints, dimension));

  const auto input = devicePoints.view();
  const auto centroids = deviceCentroids.view();
  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::InnerProduct;
  cuvs::cluster::kmeans::fit(
      resources, params, raft::make_const_mdspan(input), centroids);

  // cuVS normalizes the centers during its iterations. The final update
  // averages each cluster again, so normalize the returned centers before
  // using them for cosine search. Replace empty or cancelling centers with
  // a direction from the training set when one is available.
  const auto firstNonzero =
      std::find_if(points, points + numPoints * dimension, [](float value) {
        return value != 0;
      });
  const auto firstNonzeroRow = firstNonzero == points + numPoints * dimension
      ? 0
      : (firstNonzero - points) / dimension;
  auto squaredNorms =
      raft::make_device_vector<float, int64_t>(resources, numClusters);
  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
      resources, raft::make_const_mdspan(centroids), squaredNorms.view());
  raft::linalg::map_offset(
      resources,
      centroids,
      NormalizeCentroid{
          dimension,
          squaredNorms.data_handle(),
          devicePoints.data_handle() + firstNonzeroRow * dimension},
      raft::make_const_mdspan(centroids));

  if (!assignments.empty()) {
    auto labels = raft::make_device_vector<int, int64_t>(resources, numPoints);
    cuvs::cluster::kmeans::predict(
        resources,
        params,
        raft::make_const_mdspan(input),
        raft::make_const_mdspan(centroids),
        labels.view());
    std::vector<int> hostLabels(numPoints);
    raft::copy(
        resources,
        raft::make_host_vector_view<int, int64_t>(hostLabels.data(), numPoints),
        raft::make_const_mdspan(labels.view()));
    raft::resource::sync_stream(resources);
    std::copy(hostLabels.begin(), hostLabels.end(), assignments.begin());
    return {};
  }

  std::vector<float> result(numClusters * dimension);
  raft::copy(
      resources,
      raft::make_host_matrix_view<float, int64_t>(
          result.data(), numClusters, dimension),
      raft::make_const_mdspan(centroids));
  raft::resource::sync_stream(resources);
  return result;
}

} // namespace facebook::velox::cuvs_velox
