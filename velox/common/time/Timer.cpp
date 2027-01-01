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

#include "velox/common/time/Timer.h"

#include <sys/resource.h>
#include <ctime>

#include "velox/common/testutil/ScopedTestTime.h"
#include "velox/common/time/CpuWallTimer.h"

namespace facebook::velox {

using namespace std::chrono;
using common::testutil::ScopedTestTime;

namespace {

// Returns 'epochSeconds' as a date and time in the local time zone.
std::tm toLocalTime(int64_t epochSeconds) {
  const std::time_t time{epochSeconds};
  std::tm localTime{};
  localtime_r(&time, &localTime);
  return localTime;
}

// Returns the offset in seconds of the local time zone from UTC at
// 'epochSeconds'.
int64_t localOffsetSeconds(int64_t epochSeconds) {
  return toLocalTime(epochSeconds).tm_gmtoff;
}

} // namespace

ProcessCpuWallTimer::ProcessCpuWallTimer(CpuWallTiming& timing)
    : wallTimeStart_{steady_clock::now()},
      cpuTimeStart_{processCpuNanos()},
      timing_{timing} {
  ++timing_.count;
}

ProcessCpuWallTimer::~ProcessCpuWallTimer() {
  const auto cpuTimeEnd = processCpuNanos();
  if (cpuTimeStart_ != kUnavailableCpuTime &&
      cpuTimeEnd != kUnavailableCpuTime) {
    timing_.cpuNanos += cpuTimeEnd - cpuTimeStart_;
  }
  timing_.wallNanos +=
      duration_cast<nanoseconds>(steady_clock::now() - wallTimeStart_).count();
}

uint64_t ProcessCpuWallTimer::processCpuNanos() noexcept {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return kUnavailableCpuTime;
  }
  const auto toNanos = [](const timeval& value) {
    return static_cast<uint64_t>(value.tv_sec) * 1'000'000'000 +
        static_cast<uint64_t>(value.tv_usec) * 1'000;
  };
  return toNanos(usage.ru_utime) + toNanos(usage.ru_stime);
}

uint64_t EpochTime::nowNanos() {
  const auto systemNanos =
      duration_cast<nanoseconds>(system_clock::now().time_since_epoch())
          .count();
#ifndef NDEBUG
  return ScopedTestTime::getCurrentTestTimeNano().value_or(systemNanos);
#else
  return systemNanos;
#endif
}

int32_t LocalTime::hour() {
  return toLocalTime(static_cast<int64_t>(EpochTime::now<seconds>())).tm_hour;
}

int64_t LocalTime::toEpochMs(int64_t localTimeMs) {
  // The offset depends on the time since the epoch, which is not known yet. So
  // takes the local time for it first, and looks up the offset again at the
  // result, since daylight saving time may start or end between the two.
  const auto localSeconds = localTimeMs / 1'000;
  const auto epochSeconds = localSeconds - localOffsetSeconds(localSeconds);
  return localTimeMs - localOffsetSeconds(epochSeconds) * 1'000;
}

int64_t LocalTime::nowNanos() {
  constexpr int64_t kNanosInSecond{1'000'000'000};
  const auto epochNanos = static_cast<int64_t>(EpochTime::now<nanoseconds>());
  return epochNanos +
      localOffsetSeconds(epochNanos / kNanosInSecond) * kNanosInSecond;
}

} // namespace facebook::velox
