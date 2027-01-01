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
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "velox/connectors/paimon/PaimonConstants.h"
#include "velox/type/Type.h"

namespace facebook::velox::connector::paimon {

/// The Paimon type of a column or nested field. Paimon types map to these Velox
/// types:
///
///   BOOLEAN                              BOOLEAN
///   TINYINT                              TINYINT
///   SMALLINT                             SMALLINT
///   INT                                  INTEGER
///   BIGINT                               BIGINT
///   FLOAT                                REAL
///   DOUBLE                               DOUBLE
///   DECIMAL(p, s)                        DECIMAL(p, s)
///   DATE                                 DATE
///   VARCHAR(n), STRING                   VARCHAR
///   BINARY(n), VARBINARY(n), BYTES       VARBINARY
///   TIMESTAMP(p)                         TIMESTAMP
///   TIMESTAMP(p) WITH LOCAL TIME ZONE    TIMESTAMP
///   ARRAY<t>                             ARRAY(t)
///   MAP<k, v>                            MAP(k, v)
///   MULTISET<t>                          MAP(t, INTEGER), elements to counts
///   ROW<...>                             ROW(...)
///
/// parse() throws for the other types, which reads and writes do not support
/// yet: CHAR(n), whose values Paimon Java pads with spaces, TIME(p), VARIANT,
/// BLOB and VECTOR.
struct PaimonType {
  /// What the Velox type does not tell.
  enum class Kind {
    /// The Velox type tells the Paimon type.
    kOther,
    /// VARCHAR(n) or STRING.
    kVarchar,
    /// BINARY(n).
    kBinary,
    /// VARBINARY(n) or BYTES.
    kVarbinary,
    /// TIMESTAMP(p).
    kTimestamp,
    /// TIMESTAMP(p) WITH LOCAL TIME ZONE.
    kLocalZonedTimestamp,
    /// MULTISET<t>.
    kMultiset,
  };

  /// Length of STRING and BYTES, the VARCHAR and VARBINARY types of the largest
  /// length.
  static constexpr int32_t kMaxLength{std::numeric_limits<int32_t>::max()};

  /// Velox type that the Paimon type maps to.
  TypePtr veloxType;

  /// Which of the Paimon types that map to 'veloxType' the type is.
  Kind kind{Kind::kOther};

  /// Length 'n' of a VARCHAR(n), BINARY(n) or VARBINARY(n), or 0 for other
  /// types.
  int32_t length{0};

  /// Precision 'p' of a TIMESTAMP(p), the number of fractional digits of its
  /// seconds, or 0 for other types.
  int32_t precision{0};

  /// Types of the fields of a ROW, of the element of an ARRAY, of the key and
  /// the value of a MAP, or of the element and the count of a MULTISET. Empty
  /// for other types.
  std::vector<PaimonType> children{};

  /// Parses 'paimonType', the type of a column of Velox type 'veloxType' as
  /// Paimon Java's DataType.asSQLString() prints it, e.g. "VARCHAR(10)" or
  /// "ROW<`x` TIMESTAMP(3) NOT NULL>". Throws a not-implemented error for a
  /// type that is not supported yet, and a user error if the text does not
  /// parse or the type does not map to 'veloxType'.
  static PaimonType parse(
      std::string_view paimonType,
      const TypePtr& veloxType);

  /// Returns the Paimon type of a column of Velox type 'veloxType' whose Paimon
  /// type is unknown: STRING for VARCHAR, BYTES for VARBINARY and
  /// TIMESTAMP('timestampPrecision') for TIMESTAMP. The Velox type tells the
  /// others.
  static PaimonType fromVelox(
      const TypePtr& veloxType,
      int32_t timestampPrecision = kMaxTimestampPrecision);

  /// Returns the type as Paimon Java's DataType.asSQLString() prints it, but
  /// without NOT NULL and without the comments and default values of fields.
  std::string toString() const;
};

} // namespace facebook::velox::connector::paimon
