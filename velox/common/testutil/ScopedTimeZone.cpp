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

#include "velox/common/testutil/ScopedTimeZone.h"

#include <cstdlib>
#include <ctime>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::common::testutil {
namespace {

constexpr const char* kTimeZoneVariable{"TZ"};

} // namespace

ScopedTimeZone::ScopedTimeZone(const std::string& timeZone) {
  if (const char* previousTimeZone = std::getenv(kTimeZoneVariable);
      previousTimeZone != nullptr) {
    previousTimeZone_ = previousTimeZone;
  }
  const auto result =
      setenv(kTimeZoneVariable, timeZone.c_str(), /*replace=*/1);
  VELOX_CHECK_EQ(result, 0, "Failed to set the local time zone: {}", timeZone);
  tzset();
}

ScopedTimeZone::~ScopedTimeZone() {
  if (previousTimeZone_.has_value()) {
    setenv(kTimeZoneVariable, previousTimeZone_->c_str(), /*replace=*/1);
  } else {
    unsetenv(kTimeZoneVariable);
  }
  tzset();
}

} // namespace facebook::velox::common::testutil
