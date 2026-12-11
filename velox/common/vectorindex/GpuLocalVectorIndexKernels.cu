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

#include "velox/common/vectorindex/GpuLocalVectorIndexKernels.h"

#include <limits>

#include <rmm/exec_policy.hpp>
#include <thrust/transform.h>

namespace facebook::velox::common::vectorindex {
namespace {

struct TranslateLabel {
  const int64_t* idMap;
  int64_t indexSize;
  bool translatePadding;

  __device__ int64_t operator()(int64_t label) const {
    if (idMap != nullptr) {
      return label >= 0 && label < indexSize ? idMap[label] : -1;
    }
    return translatePadding && label == std::numeric_limits<int64_t>::max()
        ? -1
        : label;
  }
};

} // namespace

void translateSearchLabels(
    int64_t* labels,
    int64_t size,
    const int64_t* idMap,
    int64_t indexSize,
    bool translatePadding,
    cudaStream_t stream) {
  thrust::transform(
      rmm::exec_policy_nosync{cuda::stream_ref{stream}},
      labels,
      labels + size,
      labels,
      TranslateLabel{idMap, indexSize, translatePadding});
}

} // namespace facebook::velox::common::vectorindex
