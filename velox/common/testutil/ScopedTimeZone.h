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

#include <optional>
#include <string>

namespace facebook::velox::common::testutil {

/// Sets the local time zone of the process for a test, and restores the
/// previous one when it goes out of scope, so that later tests do not see it.
/// For example, this makes the local time 8 hours behind UTC:
///
///   const ScopedTimeZone timeZone("PST8");
///
/// Changes the environment of the process, which other threads must not read at
/// the same time.
class ScopedTimeZone {
 public:
  /// 'timeZone' is a value of the TZ environment variable.
  explicit ScopedTimeZone(const std::string& timeZone);

  ~ScopedTimeZone();

  ScopedTimeZone(const ScopedTimeZone&) = delete;
  ScopedTimeZone& operator=(const ScopedTimeZone&) = delete;

 private:
  // The value of TZ to restore, or std::nullopt if it was not set.
  std::optional<std::string> previousTimeZone_;
};

} // namespace facebook::velox::common::testutil
