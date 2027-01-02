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

/// Parses SQL expressions using DuckDB SQL dialect:
/// https://duckdb.org/docs/stable/sql/dialect/overview
/// The tag of each expression is the 0-based byte offset that DuckDB records
/// for it in the expression text. An expression DuckDB records no offset for
/// gets no tag. See core::IExpr::tag().
class DuckSqlExpressionsParser : public SqlExpressionsParser {
 public:
  DuckSqlExpressionsParser(
      const facebook::velox::duckdb::ParseOptions& options = {});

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
