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
#include <thrust/tabulate.h>

namespace facebook::velox::common::vectorindex {
namespace {

struct TranslateLabel {
  const int64_t* labels;
  const float* scores;
  const int64_t* idMap;
  int64_t indexSize;
  bool translatePadding;
  float paddingScore;

  __device__ int64_t operator()(int64_t i) const {
    const auto label = labels[i];
    if (idMap != nullptr) {
      return label >= 0 && label < indexSize ? idMap[label] : -1;
    }
    // A short cuVS IVF result can leave a valid-looking label at its
    // missing-neighbor score. Translate both forms of padding.
    return translatePadding &&
            (label == std::numeric_limits<int64_t>::max() ||
             scores[i] == paddingScore)
        ? -1
        : label;
  }
};

} // namespace

void translateSearchLabels(
    int64_t* labels,
    const float* scores,
    int64_t size,
    const int64_t* idMap,
    int64_t indexSize,
    bool translatePadding,
    float paddingScore,
    cudaStream_t stream) {
  thrust::tabulate(
      rmm::exec_policy_nosync{cuda::stream_ref{stream}},
      labels,
      labels + size,
      TranslateLabel{
          labels, scores, idMap, indexSize, translatePadding, paddingScore});
}

} // namespace facebook::velox::common::vectorindex
