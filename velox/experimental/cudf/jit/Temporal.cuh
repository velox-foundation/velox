/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include <cudf/wrappers/timestamps.hpp>

#include <cuda/std/chrono>

#include <cmath>
#include <cstdint>

namespace facebook::velox::cudf_velox {

// Returns the proleptic Gregorian year of a timestamp, found the way
// cuda::std::chrono::year_month_day finds it (Howard Hinnant's
// civil_from_days) but in 64-bit arithmetic, since cuda::std::chrono::year
// holds 16 bits.
template <typename Timestamp>
__device__ inline int32_t extractYear(Timestamp timestamp) {
  using Days = cuda::std::chrono::duration<int64_t, cuda::std::ratio<86400>>;
  const int64_t days =
      cuda::std::chrono::floor<Days>(timestamp.time_since_epoch()).count();
  const int64_t z = days + 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const int64_t doe = z - era * 146097;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  const int64_t month = mp < 10 ? mp + 3 : mp - 9;
  return static_cast<int32_t>(yoe + era * 400 + (month <= 2 ? 1 : 0));
}

// Repeats fromUnixtime() in velox/functions/prestosql/DateTimeImpl.h and
// scales its millisecond result to the unit.
// TODO: Reuse fromUnixtime() and toUnixtime() from a compiled kernel once
// DateTimeImpl.h builds under nvcc (#17266), and drop these copies.
__device__ inline Status
fromUnixtime(int64_t& out, double unixtime, int64_t ticksPerSecond) {
  constexpr int64_t kMaxMillis = 9'223'372'036'854'775'807LL;
  constexpr int64_t kMinMillis = -kMaxMillis - 1;
  constexpr int64_t kMaxSeconds = kMaxMillis / 1'000;
  constexpr int64_t kMinSeconds = kMinMillis / 1'000 - 1;
  int64_t millis;
  if (isnan(unixtime)) {
    millis = 0;
  } else if (unixtime >= static_cast<double>(kMaxSeconds)) {
    millis = kMaxMillis;
  } else if (unixtime <= static_cast<double>(kMinSeconds)) {
    millis = kMinMillis;
  } else {
    double seconds = floor(unixtime);
    long long fraction = llround((unixtime - seconds) * 1'000.0);
    if (fraction == 1'000) {
      seconds += 1.0;
      fraction = 0;
    }
    millis = static_cast<int64_t>(seconds) * 1'000 + fraction;
  }
  if (ticksPerSecond == 1) {
    out = millis / 1'000 - (millis % 1'000 < 0 ? 1 : 0);
    return Status::kSuccess;
  }
  // The kernel's only error is a millisecond outside the range of the unit.
  const int64_t ticksPerMilli = ticksPerSecond / 1'000;
  if (millis > kMaxMillis / ticksPerMilli ||
      millis < kMinMillis / ticksPerMilli) {
    return Status::kOverflow;
  }
  out = millis * ticksPerMilli;
  return Status::kSuccess;
}

// Repeats toUnixtime() in velox/functions/prestosql/DateTimeImpl.h: the floor
// of the seconds plus the non-negative nanoseconds, added as doubles in that
// order so the result agrees with the CPU to the last bit.
__device__ inline double toUnixtime(int64_t ticks, int64_t ticksPerSecond) {
  int64_t seconds = ticks / ticksPerSecond;
  int64_t subSecondTicks = ticks % ticksPerSecond;
  if (subSecondTicks < 0) {
    subSecondTicks += ticksPerSecond;
    seconds -= 1;
  }
  const int64_t nanos = subSecondTicks * (1'000'000'000LL / ticksPerSecond);
  double result = static_cast<double>(seconds);
  result += static_cast<double>(nanos) / 1'000'000'000.0;
  return result;
}

} // namespace facebook::velox::cudf_velox
