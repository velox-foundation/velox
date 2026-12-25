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

#include "velox/duckdb/conversion/DuckParser.h"
#include "velox/parse/SqlExpressionsParser.h"

namespace facebook::velox::parse {

/// Hold parsing options.
struct ParseOptions {
  // Retain legacy behavior by default.
  bool parseDecimalAsDouble = true;

  // TODO: Replace or add a new flag with behavior that matches Presto and Spark
  // where small integer literals are INTEGER and large ones are BIGINT, instead
  // of this all-or-nothing flag.
  bool parseIntegerAsBigint = true;

  // Controls whether to parse the values in an IN list as separate arguments or
  // as a single array argument.
  bool parseInListAsArray = true;

  // DuckDB defaults the window frame end bound to CURRENT ROW even when ORDER
  // BY is absent. The SQL standard requires UNBOUNDED FOLLOWING in that case.
  // When true, corrects this default.
  bool correctWindowFrameDefault = false;

  /// When true, sets the tag of each expression whose location DuckDB records
  /// to its 0-based byte offset in the SQL text, for example "2" for '+' in
  /// "a + b". Errors raised while evaluating the expression report the tag in
  /// ExpressionExceptionProperties::tag. DuckDB records the location of column
  /// references, function calls other than if(), and arithmetic, comparison,
  /// string concatenation, LIKE, BETWEEN and IN operators. In NOT BETWEEN only
  /// the NOT has one. Other expressions get no tag, for example constants,
  /// casts, AND, OR, standalone NOT, CASE, COALESCE, IS NULL, IS TRUE,
  /// INTERVAL, ARRAY[...], subscripts (a[i]), field access on an expression
  /// ((f(a)).b) and lambdas. The error for an out-of-bounds a[i] has no tag.
  /// DuckDB also drops the locations inside x in x IS [NOT] TRUE,
  /// x IS [NOT] FALSE and CASE x WHEN ... END, so nothing in x gets a tag. See
  /// core::IExpr::tag().
  bool tagWithQueryLocation = false;

  /// SQL functions could be registered with different prefixes by the user.
  /// This parameter is the registered prefix of presto or spark functions,
  /// which helps generate the correct Velox expression.
  std::string functionPrefix;
};

/// Parses SQL expressions using DuckDB SQL dialect:
/// https://duckdb.org/docs/stable/sql/dialect/overview
class DuckSqlExpressionsParser : public SqlExpressionsParser {
 public:
  DuckSqlExpressionsParser(const ParseOptions& options = {});

  core::ExprPtr parseExpr(const std::string& expr) override;

  std::vector<core::ExprPtr> parseExprs(const std::string& expr) override;

  OrderByClause parseOrderByExpr(const std::string& expr) override;

  core::AggregateCallExprPtr parseAggregateExpr(
      const std::string& expr) override;

  core::WindowCallExprPtr parseWindowExpr(const std::string& expr) override;

  core::ExprPtr parseScalarOrWindowExpr(const std::string& expr) override;

 private:
  const facebook::velox::duckdb::ParseOptions options_;
};

} // namespace facebook::velox::parse
