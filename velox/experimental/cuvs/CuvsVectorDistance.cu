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

#include "velox/experimental/cuvs/CuvsVectorDistance.h"

#include <cuda_runtime_api.h>
#include <cuvs/distance/distance.hpp>
#include <glog/logging.h>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/stream_view.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <raft/linalg/init.cuh>

#include <optional>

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

size_t maskWords(HostValidityMask mask) {
  return (mask.bytes.size() + sizeof(uint32_t) - 1) / sizeof(uint32_t);
}

std::optional<cuvs::distance::BitmaskView> uploadMask(
    HostValidityMask mask,
    uint32_t*& destination,
    cuda::stream_ref stream) {
  if (mask.bytes.empty()) {
    return std::nullopt;
  }

  auto* start = destination;
  const auto words = maskWords(mask);
  destination += words;
  if (mask.bytes.size() % sizeof(uint32_t) != 0) {
    // cuVS loads whole words, including the tail of the last word.
    static constexpr uint32_t kZero = 0;
    raft::update_device(destination - 1, &kZero, 1, stream);
  }
  raft::update_device(
      reinterpret_cast<std::byte*>(start),
      mask.bytes.data(),
      mask.bytes.size(),
      stream);
  return cuvs::distance::BitmaskView{
      raft::make_device_vector_view<const uint32_t, int64_t>(start, words),
      mask.bitOffset};
}

cuvs::distance::InputValidity uploadValidity(
    const FloatMatrix& matrix,
    uint32_t*& destination,
    cuda::stream_ref stream) {
  return {
      uploadMask(matrix.rowValidity, destination, stream),
      uploadMask(matrix.elementValidity, destination, stream)};
}

void logCudaFallback(const char* message) {
  LOG_FIRST_N(WARNING, 1)
      << "Using CPU FAISS after a CUDA error in Presto vector distance. "
      << message;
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
    std::span<float> scores,
    std::span<uint32_t> validity) {
  try {
    rmm::cuda_stream ownedStream;
    const cuda::stream_ref stream{ownedStream.value()};
    raft::resources resources;
    raft::resource::set_cuda_stream(resources, stream);
    rmm::device_uvector<float> deviceValues(
        left.values.size() + right.values.size() + scores.size(), stream);
    rmm::device_uvector<uint32_t> deviceMasks(
        maskWords(left.rowValidity) + maskWords(left.elementValidity) +
            maskWords(right.rowValidity) + maskWords(right.elementValidity) +
            validity.size(),
        stream);
    auto* x = deviceValues.data();
    auto* y = x + left.values.size();
    auto* out = y + right.values.size();

    try {
      if (width > 0) {
        raft::update_device(x, left.values.data(), left.values.size(), stream);
        raft::update_device(
            y, right.values.data(), right.values.size(), stream);
      }
      const auto xView = raft::make_device_matrix_view<const float, int64_t>(
          x, left.rows, width);
      const auto yView = raft::make_device_matrix_view<const float, int64_t>(
          y, right.rows, width);
      const auto outView =
          raft::make_device_vector_view<float, int64_t>(out, scores.size());
      if (validity.empty()) {
        cuvs::distance::rowwise_distance(
            resources, xView, yView, outView, distanceType(metric));
      } else {
        // cuVS leaves scores for invalid rows untouched. Initialize them
        // before copying the entire score buffer back to the host.
        raft::linalg::zero(out, static_cast<int>(scores.size()), stream.get());
        auto* mask = deviceMasks.data();
        const auto xValidity = uploadValidity(left, mask, stream);
        const auto yValidity = uploadValidity(right, mask, stream);
        cuvs::distance::rowwise_distance(
            resources,
            xView,
            yView,
            outView,
            distanceType(metric),
            xValidity,
            yValidity,
            raft::make_device_vector_view<uint32_t, int64_t>(
                mask, validity.size()));
        raft::update_host(validity.data(), mask, validity.size(), stream);
      }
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
  } catch (const rmm::cuda_error& error) {
    logCudaFallback(error.what());
    return false;
  } catch (const raft::cuda_error& error) {
    logCudaFallback(error.what());
    return false;
  }
  return true;
}

} // namespace facebook::velox::functions::prestosql::detail
