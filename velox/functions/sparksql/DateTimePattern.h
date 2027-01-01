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

#include <string_view>

namespace facebook::velox::functions::sparksql {

/// Throws a user error if 'pattern' uses datetime pattern letters that Spark
/// rejects before it builds a formatter. Text inside single quotes is not
/// checked. Outside quotes, these are rejected:
/// - The week-based letters Y, W, w, u, e and c.
/// - The letters A, B, n, N and p.
/// - The letters E, F, q and Q when 'isParsing' is true.
/// - Five or more consecutive G, M, L, E, Q or q, or seven or more y.
void validateDateTimePattern(std::string_view pattern, bool isParsing);

} // namespace facebook::velox::functions::sparksql
