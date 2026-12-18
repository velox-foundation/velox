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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/prestosql/VectorDistanceKernels.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/stream_view.hpp>
#include <raft/linalg/init.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <cuvs/distance/distance.hpp>
#include <folly/ScopeGuard.h>

#include <algorithm>
#include <map>
#include <optional>
#include <type_traits>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

constexpr int kWarpSize{32};
constexpr int kBlockSize{128};
constexpr cudf::size_type kNullRow{-1};
constexpr cudf::size_type kSizeMismatch{-2};

template <typename T>
struct ListOperand {
  const cudf::size_type* offsets{nullptr};
  const T* values{nullptr};
  const cudf::bitmask_type* rowMask{nullptr};
  const cudf::bitmask_type* elementMask{nullptr};
  cudf::size_type rowOffset{0};
  cudf::size_type elementOffset{0};
  cudf::size_type constantSize{0};

  __device__ bool isNull(cudf::size_type row) const {
    return rowMask && !cudf::bit_is_set(rowMask, rowOffset + row);
  }

  __device__ cudf::size_type size(cudf::size_type row) const {
    return offsets ? offsets[row + 1] - offsets[row] : constantSize;
  }

  __device__ bool hasNullElement(cudf::size_type row, int lane) const {
    if (elementMask) {
      for (int64_t i = offsets[row] + static_cast<int64_t>(lane);
           i < offsets[row + 1];
           i += kWarpSize) {
        if (!cudf::bit_is_set(elementMask, elementOffset + i)) {
          return true;
        }
      }
    }
    return false;
  }
};

template <typename T>
ListOperand<T> listOperand(const VectorDistanceOperand<T>& operand) {
  if (!operand.column) {
    return {
        .constantSize = static_cast<cudf::size_type>(operand.constant.size())};
  }

  const cudf::lists_column_view lists(*operand.column);
  const auto child = lists.child();
  return {
      .offsets = lists.offsets().data<cudf::size_type>() + lists.offset(),
      .values = child.data<T>(),
      .rowMask = lists.has_nulls() ? lists.null_mask() : nullptr,
      .elementMask = child.has_nulls() ? child.null_mask() : nullptr,
      .rowOffset = lists.offset(),
      .elementOffset = child.offset(),
  };
}

template <typename T>
__global__ void inspectRows(
    int64_t numRows,
    ListOperand<T> left,
    ListOperand<T> right,
    cudf::size_type* sizes,
    bool* valid,
    T* output) {
  const auto lane = threadIdx.x % kWarpSize;
  const auto thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x / kWarpSize;
  for (auto row = thread / kWarpSize; row < numRows; row += stride) {
    auto size = kNullRow;
    if (!left.isNull(row) && !right.isNull(row)) {
      // Null elements take precedence over a size mismatch.
      const auto hasNull = __any_sync(
          0xffffffff,
          left.hasNullElement(row, lane) || right.hasNullElement(row, lane));
      if (!hasNull) {
        size = left.size(row);
        if (size != right.size(row)) {
          size = kSizeMismatch;
        }
      }
    }
    if (lane == 0) {
      sizes[row] = size;
      valid[row] = size >= 0;
      // Initialize the scores that the packed distance calls will skip.
      if (size <= 0) {
        output[row] = size == 0 ? static_cast<T>(nanf("")) : T{0};
      }
    }
  }
}

// The FAISS-backed CPU overloads operate on floats, including for DOUBLE
// arrays. Cast while packing the selected list rows into cuVS matrices.
template <typename T>
__global__ void packRows(
    ListOperand<T> left,
    ListOperand<T> right,
    const cudf::size_type* rows,
    int64_t elements,
    int64_t dimensions,
    float* packedLeft,
    float* packedRight) {
  const auto thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto element = thread; element < elements; element += stride) {
    const auto row = rows[element / dimensions];
    const auto index = element % dimensions;
    packedLeft[element] = left.values[left.offsets[row] + index];
    if (packedRight) {
      packedRight[element] = right.values[right.offsets[row] + index];
    }
  }
}

template <typename T>
__global__ void scatterDistances(
    const cudf::size_type* rows,
    int64_t count,
    const float* distances,
    T* output,
    bool cosine) {
  const auto thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = thread; i < count; i += stride) {
    const auto distance = distances[i];
    output[rows[i]] = cosine ? 1.0f - distance : distance;
  }
}

__global__ void convertCosineDistances(
    int64_t rows,
    const cudf::bitmask_type* validity,
    float* scores) {
  const auto thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto row = thread; row < rows; row += stride) {
    if (!validity || cudf::bit_is_set(validity, row)) {
      scores[row] = 1.0f - scores[row];
    }
  }
}

unsigned blocks(int64_t threads) {
  return static_cast<unsigned>(
      std::min<int64_t>((threads + kBlockSize - 1) / kBlockSize, 65536));
}

cuvs::distance::DistanceType rowwiseMetric(VectorDistanceKind kind) {
  using Metric = cuvs::distance::DistanceType;
  switch (kind) {
    case VectorDistanceKind::kDotProduct:
      return Metric::InnerProduct;
    case VectorDistanceKind::kL2Squared:
      return Metric::L2Unexpanded;
    case VectorDistanceKind::kCosineSimilarity:
      return Metric::CosineExpanded;
  }
  CUDF_FAIL("Unsupported vector distance");
}

struct DenseLayout {
  cudf::size_type leftStart;
  cudf::size_type rightStart;
  cudf::size_type width;
  int irregular;
};

__global__ void inspectDenseLayout(
    ListOperand<float> left,
    ListOperand<float> right,
    int64_t rows,
    DenseLayout* layout) {
  const auto leftStart = left.offsets[0];
  const auto rightStart = right.offsets ? right.offsets[0] : 0;
  const auto width = left.size(0);
  const auto thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  bool irregular = width != right.size(0);
  for (auto end = thread + 1; !irregular && end <= rows; end += stride) {
    const auto elements = end * width;
    irregular = left.offsets[end] != leftStart + elements ||
        (right.offsets && right.offsets[end] != rightStart + elements);
  }
  if (thread == 0) {
    layout->leftStart = leftStart;
    layout->rightStart = rightStart;
    layout->width = width;
  }
  if (__syncthreads_or(irregular) && threadIdx.x == 0) {
    atomicExch(&layout->irregular, 1);
  }
}

std::optional<cuvs::distance::BitmaskView>
maskView(const cudf::bitmask_type* mask, int64_t offset, int64_t bits) {
  if (!mask || bits == 0) {
    return std::nullopt;
  }
  const auto words = (offset + bits + kWarpSize - 1) / kWarpSize;
  return cuvs::distance::BitmaskView{
      raft::make_device_vector_view<const cudf::bitmask_type, int64_t>(
          mask, words),
      offset};
}

cuvs::distance::InputValidity inputValidity(
    ListOperand<float> input,
    int64_t rows,
    int64_t start,
    int64_t width) {
  return {
      maskView(input.rowMask, input.rowOffset, rows),
      maskView(input.elementMask, input.elementOffset + start, rows * width)};
}

bool tryDenseDistance(
    const raft::resources& resources,
    cuvs::distance::DistanceType metric,
    ListOperand<float> left,
    ListOperand<float> right,
    const float* deviceConstant,
    cudf::column& result,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const auto rows = result.size();
  rmm::device_uvector<DenseLayout> deviceLayout(1, stream, get_temp_mr());
  CUDF_CUDA_TRY(cudaMemsetAsync(
      deviceLayout.data(), 0, sizeof(DenseLayout), stream.get()));
  raft::launch_kernel(
      resources,
      blocks(rows),
      kBlockSize,
      inspectDenseLayout,
      left,
      right,
      rows,
      deviceLayout.data());
  DenseLayout layout;
  raft::update_host(&layout, deviceLayout.data(), 1, stream);
  raft::stream_view{stream}.synchronize();
  if (layout.irregular) {
    return false;
  }

  const auto rightRows = right.offsets ? rows : 1;
  const auto x = raft::make_device_matrix_view<const float, int64_t>(
      left.values ? left.values + layout.leftStart : nullptr,
      rows,
      layout.width);
  const auto* rightValues = right.offsets ? right.values : deviceConstant;
  const auto y = raft::make_device_matrix_view<const float, int64_t>(
      rightValues ? rightValues + layout.rightStart : nullptr,
      rightRows,
      layout.width);
  const auto out = raft::make_device_vector_view<float, int64_t>(
      result.mutable_view().data<float>(), rows);

  const auto xValidity =
      inputValidity(left, rows, layout.leftStart, layout.width);
  const auto yValidity =
      inputValidity(right, rightRows, layout.rightStart, layout.width);
  if (xValidity.rows || xValidity.elements || yValidity.rows ||
      yValidity.elements) {
    // cuVS leaves invalid scores untouched, and the column can be copied whole.
    raft::linalg::zero(out.data_handle(), rows, stream.get());
    auto mask = cudf::create_null_mask(
        rows, cudf::mask_state::UNINITIALIZED, stream, withTempMr(mr));
    auto outValidity =
        raft::make_device_vector_view<cudf::bitmask_type, int64_t>(
            mask.data(), cudf::num_bitmask_words(rows));
    cuvs::distance::rowwise_distance(
        resources, x, y, out, metric, xValidity, yValidity, outValidity);
    const auto nullCount =
        cudf::null_count(mask.data(), 0, rows, stream, withTempMr(mr));
    if (nullCount > 0) {
      result.set_null_mask(std::move(mask), nullCount);
    }
  } else {
    cuvs::distance::rowwise_distance(resources, x, y, out, metric);
  }
  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    raft::launch_kernel(
        resources,
        blocks(rows),
        kBlockSize,
        convertCosineDistances,
        static_cast<int64_t>(rows),
        result.view().null_mask(),
        out.data_handle());
  }
  return true;
}

template <typename T>
void computePackedDistances(
    const raft::resources& resources,
    cuvs::distance::DistanceType metric,
    const std::map<cudf::size_type, std::vector<cudf::size_type>>& rowsBySize,
    ListOperand<T> left,
    ListOperand<T> right,
    const float* deviceConstant,
    T* output,
    cuda::stream_ref stream) {
  const bool broadcast = right.offsets == nullptr;
  const auto tempMr = get_temp_mr();

  for (const auto& [dimensions, rows] : rowsBySize) {
    constexpr int64_t kTargetPackedElements{1 << 20};
    const int64_t rowCount = rows.size();
    const auto tileRows = std::min(
        rowCount, std::max<int64_t>(1, kTargetPackedElements / dimensions));

    rmm::device_uvector<cudf::size_type> deviceRows(rowCount, stream, tempMr);
    raft::update_device(deviceRows.data(), rows.data(), rows.size(), stream);

    rmm::device_uvector<float> packedLeft(
        tileRows * dimensions, stream, tempMr);
    rmm::device_uvector<float> packedRight(
        broadcast ? 0 : tileRows * dimensions, stream, tempMr);
    rmm::device_uvector<float> distances(tileRows, stream, tempMr);

    for (int64_t start = 0; start < rowCount; start += tileRows) {
      const auto count = std::min(tileRows, rowCount - start);
      const auto elements = count * dimensions;
      const auto* tile = deviceRows.data() + start;
      raft::launch_kernel(
          resources,
          blocks(elements),
          kBlockSize,
          packRows<T>,
          left,
          right,
          tile,
          elements,
          dimensions,
          packedLeft.data(),
          broadcast ? nullptr : packedRight.data());

      const auto x = raft::make_device_matrix_view<const float, int64_t>(
          packedLeft.data(), count, dimensions);
      const auto y = raft::make_device_matrix_view<const float, int64_t>(
          broadcast ? deviceConstant : packedRight.data(),
          broadcast ? 1 : count,
          dimensions);
      const auto out = raft::make_device_vector_view<float, int64_t>(
          distances.data(), count);
      cuvs::distance::rowwise_distance(resources, x, y, out, metric);
      raft::launch_kernel(
          resources,
          blocks(count),
          kBlockSize,
          scatterDistances<T>,
          tile,
          count,
          distances.data(),
          output,
          metric == cuvs::distance::DistanceType::CosineExpanded);
    }
  }
}

} // namespace

template <typename T>
VectorDistanceResult vectorDistance(
    VectorDistanceKind kind,
    const VectorDistanceOperand<T>& left,
    const VectorDistanceOperand<T>& right,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(left.column || right.column, "Expected at least one column");
  // All three operations are symmetric. Place a literal on the right.
  const auto& lhs = left.column ? left : right;
  const auto& rhs = left.column ? right : left;
  const auto numRows = lhs.column->size();
  CUDF_EXPECTS(
      !rhs.column || rhs.column->size() == numRows,
      "Expected two columns of the same size");

  auto result = cudf::make_numeric_column(
      cudf::data_type{
          std::is_same_v<T, double> ? cudf::type_id::FLOAT64
                                    : cudf::type_id::FLOAT32},
      numRows,
      cudf::mask_state::UNALLOCATED,
      stream,
      withTempMr(mr));
  if (numRows == 0) {
    return {std::move(result), false};
  }

  const auto leftList = listOperand(lhs);
  const auto rightList = listOperand(rhs);
  const auto tempMr = get_temp_mr();
  rmm::device_uvector<float> deviceConstant(
      rhs.constant.size(), stream, tempMr);
  // The literal is owned by the caller. Finish any pending upload before an
  // error can destroy it during expression evaluation.
  SCOPE_FAIL {
    if (!rhs.constant.empty()) {
      raft::stream_view{stream}.synchronize_no_throw();
    }
  };
  if (!rhs.constant.empty()) {
    raft::update_device(
        deviceConstant.data(),
        rhs.constant.data(),
        rhs.constant.size(),
        stream);
  }

  raft::resources resources;
  raft::resource::set_cuda_stream(resources, stream);
  const auto metric = rowwiseMetric(kind);
  if constexpr (std::is_same_v<T, float>) {
    if (tryDenseDistance(
            resources,
            metric,
            leftList,
            rightList,
            deviceConstant.data(),
            *result,
            stream,
            mr)) {
      return {std::move(result), false};
    }
  }
  auto* output = result->mutable_view().template data<T>();
  rmm::device_uvector<bool> valid(numRows, stream, tempMr);
  rmm::device_uvector<cudf::size_type> sizes(numRows, stream, tempMr);
  raft::launch_kernel(
      resources,
      blocks(static_cast<int64_t>(numRows) * kWarpSize),
      kBlockSize,
      inspectRows<T>,
      numRows,
      leftList,
      rightList,
      sizes.data(),
      valid.data(),
      output);

  // Only the per-row sizes cross to the host to schedule the cuVS calls.
  std::vector<cudf::size_type> hostSizes(numRows);
  raft::update_host(hostSizes.data(), sizes.data(), hostSizes.size(), stream);
  raft::stream_view{stream}.synchronize();

  std::map<cudf::size_type, std::vector<cudf::size_type>> rowsBySize;
  for (cudf::size_type row = 0; row < numRows; ++row) {
    if (hostSizes[row] == kSizeMismatch) {
      return {nullptr, true};
    }
    if (hostSizes[row] > 0) {
      rowsBySize[hostSizes[row]].push_back(row);
    }
  }
  // Packed uploads borrow row IDs from rowsBySize. Keep them alive if a
  // later allocation or launch fails.
  auto finishRowUploadsOnError = folly::makeGuard([stream]() noexcept {
    raft::stream_view{stream}.synchronize_no_throw();
  });
  if (!rowsBySize.empty()) {
    computePackedDistances<T>(
        resources,
        metric,
        rowsBySize,
        leftList,
        rightList,
        deviceConstant.data(),
        output,
        stream);
  }

  const cudf::column_view validView(
      cudf::data_type{cudf::type_id::BOOL8}, numRows, valid.data(), nullptr, 0);
  auto [nullMask, nullCount] =
      cudf::bools_to_mask(validView, stream, withTempMr(mr));
  // The host null count is ready after the preceding copies on this stream.
  finishRowUploadsOnError.dismiss();
  if (nullCount > 0) {
    result->set_null_mask(std::move(*nullMask), nullCount);
  }
  return {std::move(result), false};
}

template VectorDistanceResult vectorDistance<float>(
    VectorDistanceKind kind,
    const VectorDistanceOperand<float>& left,
    const VectorDistanceOperand<float>& right,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

template VectorDistanceResult vectorDistance<double>(
    VectorDistanceKind kind,
    const VectorDistanceOperand<double>& left,
    const VectorDistanceOperand<double>& right,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox::prestosql
