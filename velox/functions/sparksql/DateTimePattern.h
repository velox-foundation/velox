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

/// Throws a user error if 'pattern' is a datetime pattern that Spark rejects.
/// Text inside single quotes is not checked. Outside quotes, these are
/// rejected:
/// - The week-based letters Y, W, w, u, e and c.
/// - The letters A, B, n, N and p.
/// - The letters E, F, q and Q when 'isParsing' is true.
/// - Five or more consecutive G, M, L, E, Q or q, or seven or more y.
/// - The letters that java.time.format.DateTimeFormatter does not recognize:
///   b, C, f, i, I, j, J, l, o, P, r, R, t, T and U.
/// - More consecutive letters than java.time accepts: three or more d, h, H,
///   k, K, m or s, four or more D, two or more a, five or more z, six or more
///   x or Z, or ten or more S.
/// - The reserved characters #, { and }.
/// - '[' and ']'. Velox does not support optional sections, and Spark rejects
///   a ']' that does not close one.
/// - 'x', since Velox does not support the zone offset that it stands for.
///
/// The errors from java.time checks carry Spark's error code, which depends on
/// whether java.text.SimpleDateFormat accepts the whole pattern.
void validateDateTimePattern(std::string_view pattern, bool isParsing);

} // namespace facebook::velox::functions::sparksql
