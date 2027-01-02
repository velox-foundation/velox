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

#include <cstdint>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox {

/// Samples whole batches until minRows is reached, then keeps the decision
/// for the lifetime of the caller's probe or split. The row minimum must be
/// positive and the pass percentage must be in [1, 100].
class BloomFilterBypassPolicy {
 public:
  enum class Decision { kSampling, kKeep, kBypass };

  BloomFilterBypassPolicy(uint64_t minRows, uint32_t passPercent)
      : minRows_(minRows), passPercent_(passPercent) {
    VELOX_DCHECK_GT(minRows_, 0);
    VELOX_DCHECK_GT(passPercent_, 0);
    VELOX_DCHECK_LE(passPercent_, 100);
  }

  Decision observe(uint64_t tested, uint64_t accepted) {
    if (decision_ != Decision::kSampling || tested == 0) {
      return decision_;
    }
    VELOX_DCHECK_LE(accepted, tested);
    if (tested < minRows_ - tested_) {
      tested_ += tested;
      accepted_ += accepted;
      return decision_;
    }

    // The batch crossing the minimum can bring the total past UINT64_MAX.
    const auto totalTested = static_cast<__uint128_t>(tested_) + tested;
    const auto totalAccepted = static_cast<__uint128_t>(accepted_) + accepted;
    decision_ = totalAccepted * 100 >= totalTested * passPercent_
        ? Decision::kBypass
        : Decision::kKeep;
    return decision_;
  }

  Decision decision() const {
    return decision_;
  }

 private:
  uint64_t minRows_;
  uint64_t tested_{0};
  uint64_t accepted_{0};
  uint32_t passPercent_;
  Decision decision_{Decision::kSampling};
};

} // namespace facebook::velox
