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

/// Error codes for Spark error conditions, as defined in Spark's
/// common/utils/src/main/resources/error/error-conditions.json. Each code is
/// "SPARK:<condition>". The "SPARK:" prefix tells them apart from the error
/// codes of other engines. See SparkErrors.h for how to use and add them.
///
/// A condition with sub-conditions is written as
/// "SPARK:<condition>.<sub-condition>", which is the full name Spark reports.
/// Spark has no general rule for picking a sub-condition: the Spark function
/// that builds the error picks it. For example, QueryExecutionErrors has
/// withSuggestionIntervalArithmeticOverflowError and
/// withoutSuggestionIntervalArithmeticOverflowError. Use the sub-condition that
/// the matching Spark function raises.
namespace facebook::velox::functions::sparksql::spark_error_code {

inline constexpr std::string_view kArithmeticOverflow =
    "SPARK:ARITHMETIC_OVERFLOW";
inline constexpr std::string_view kCannotParseTimestamp =
    "SPARK:CANNOT_PARSE_TIMESTAMP";
/// PARAMETER is a sub-condition of COLLECTION_SIZE_LIMIT_EXCEEDED. Spark raises
/// it when sequence would create an array with more than
/// ByteArrayMethods.MAX_ROUNDED_ARRAY_LENGTH (2147483632) elements.
inline constexpr std::string_view kCollectionSizeLimitExceededParameter =
    "SPARK:COLLECTION_SIZE_LIMIT_EXCEEDED.PARAMETER";
inline constexpr std::string_view kDatetimeFieldOutOfBoundsWithoutSuggestion =
    "SPARK:DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION";
inline constexpr std::string_view kDivideByZero = "SPARK:DIVIDE_BY_ZERO";
inline constexpr std::string_view kIllegalDayOfWeek =
    "SPARK:ILLEGAL_DAY_OF_WEEK";
/// WITHOUT_SUGGESTION is a sub-condition of INTERVAL_ARITHMETIC_OVERFLOW. Spark
/// uses it when no try_* function can be suggested, e.g. negating an interval.
inline constexpr std::string_view kIntervalArithmeticOverflowWithoutSuggestion =
    "SPARK:INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION";
inline constexpr std::string_view kInvalidFractionOfSecond =
    "SPARK:INVALID_FRACTION_OF_SECOND";
/// LENGTH and START are sub-conditions of INVALID_PARAMETER_VALUE. Spark raises
/// them when slice has a negative length or a start of 0.
inline constexpr std::string_view kInvalidParameterValueLength =
    "SPARK:INVALID_PARAMETER_VALUE.LENGTH";
inline constexpr std::string_view kInvalidParameterValueStart =
    "SPARK:INVALID_PARAMETER_VALUE.START";
inline constexpr std::string_view kInvalidTimezone = "SPARK:INVALID_TIMEZONE";
/// Spark raises _LEGACY_ERROR_TEMP_3243 as a SparkIllegalArgumentException
/// when the step of a sequence does not lead from start to stop, e.g. a step
/// of 0 with start != stop.
inline constexpr std::string_view kLegacyErrorTemp3243 =
    "SPARK:_LEGACY_ERROR_TEMP_3243";
inline constexpr std::string_view kRemainderByZero = "SPARK:REMAINDER_BY_ZERO";

} // namespace facebook::velox::functions::sparksql::spark_error_code
