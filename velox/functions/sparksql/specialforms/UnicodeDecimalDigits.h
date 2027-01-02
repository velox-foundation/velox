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

#include <string>
#include <string_view>

namespace facebook::velox::functions::sparksql {

/// Replaces each decimal digit of 'input' in the Basic Multilingual Plane,
/// e.g. full-width '１', with its ASCII digit, as java.math.BigDecimal reads
/// them, and writes the result to 'output'. Copies other characters. Returns
/// false, leaving 'output' unspecified, if 'input' is ASCII only or has no such
/// digit.
bool normalizeUnicodeDecimalDigits(std::string_view input, std::string& output);

} // namespace facebook::velox::functions::sparksql
