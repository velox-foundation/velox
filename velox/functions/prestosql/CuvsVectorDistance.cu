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

#include "velox/functions/prestosql/CuvsVectorDistance.h"

#include <cuda_runtime_api.h>
#include <cuvs/distance/distance.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/stream_view.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

namespace facebook::velox::functions::prestosql::detail {
namespace {

cuvs::distance::DistanceType distanceType(VectorDistanceMetric metric) {
  using cuvs::distance::DistanceType;
  switch (metric) {
    case VectorDistanceMetric::kCosine:
      return DistanceType::CosineExpanded;
    case VectorDistanceMetric::kDotProduct:
      return DistanceType::InnerProduct;
    case VectorDistanceMetric::kL2Squared:
      return DistanceType::L2Unexpanded;
  }
  RAFT_FAIL("Unknown vector distance metric");
}

} // namespace

bool hasCudaDevice() {
  int devices = 0;
  return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

bool tryCuvsVectorDistance(
    VectorDistanceMetric metric,
    FloatMatrix left,
    FloatMatrix right,
    int64_t width,
    std::span<float> scores) {
  try {
    rmm::cuda_stream ownedStream;
    const cuda::stream_ref stream{ownedStream.value()};
    raft::resources resources;
    raft::resource::set_cuda_stream(resources, stream);
    rmm::device_uvector<float> deviceValues(
        left.values.size() + right.values.size() + scores.size(), stream);
    auto* x = deviceValues.data();
    auto* y = x + left.values.size();
    auto* out = y + right.values.size();

    try {
      if (width > 0) {
        raft::update_device(x, left.values.data(), left.values.size(), stream);
        raft::update_device(
            y, right.values.data(), right.values.size(), stream);
      }
      cuvs::distance::rowwise_distance(
          resources,
          raft::make_device_matrix_view<const float, int64_t>(
              x, left.rows, width),
          raft::make_device_matrix_view<const float, int64_t>(
              y, right.rows, width),
          raft::make_device_vector_view<float, int64_t>(out, scores.size()),
          distanceType(metric));
      raft::update_host(scores.data(), out, scores.size(), stream);
      raft::resource::sync_stream(resources);
    } catch (...) {
      // The caller owns the host memory referenced by the asynchronous copies.
      // Drain the stream even if the normal wait was interrupted.
      raft::stream_view{stream}.synchronize_no_throw();
      throw;
    }
  } catch (const rmm::out_of_memory&) {
    return false;
  }
  return true;
}

} // namespace facebook::velox::functions::prestosql::detail
