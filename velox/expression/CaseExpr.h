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

#include "velox/expression/CaseExprBase.h"
#include "velox/expression/FunctionCallToSpecialForm.h"
#include "velox/expression/VectorFunction.h"

namespace facebook::velox::exec {

/// Simple CASE expression — evaluates the subject exactly once per row.
///
///   CASE subject
///     WHEN val  THEN result
///     [WHEN val THEN result ...]
///     [ELSE result]
///   END
///
/// Inputs layout:
///   inputs_[0]         = subject expression
///   inputs_[2*i + 1]   = WHEN value for case i  (i = 0..numCases_-1)
///   inputs_[2*i + 2]   = THEN result for case i
///   inputs_.back()     = ELSE result (present only when hasElseClause_)
///
/// Unlike SwitchExpr, which duplicates the subject into each eq() condition
/// (causing non-deterministic subjects like rand() to be re-evaluated per WHEN
/// branch), CaseExpr evaluates the subject once and applies a pre-built
/// equality Expr to the cached subject vector and each WHEN value vector. The
/// Expr preserves dictionary peeling, the registered comparator's null
/// semantics, and per-row error reporting via TRY.
class CaseExpr : public CaseExprBase {
 public:
  /// @param eqExpr Pre-built equality Expr whose children are FieldReferences
  /// over a synthetic two-column row (subject, when). Invoked at evaluation
  /// time against a RowVector populated with the cached subject and each
  /// per-iteration WHEN vector. Must not be null.
  /// @param eqInputType Two-column row type matching eqExpr's FieldReferences.
  CaseExpr(
      TypePtr type,
      const std::vector<ExprPtr>& inputs,
      ExprPtr eqExpr,
      RowTypePtr eqInputType,
      bool inputsSupportFlatNoNullsFastPath);

  /// Constructs a CASE expression using its registered name for SQL replay.
  CaseExpr(
      TypePtr type,
      const std::vector<ExprPtr>& inputs,
      ExprPtr eqExpr,
      RowTypePtr eqInputType,
      bool inputsSupportFlatNoNullsFastPath,
      const std::string& caseName);

  /// Builds an 'eq' Expr over a synthetic two-column row of
  /// type ROW(comparisonType, comparisonType) and constructs a CaseExpr.
  static ExprPtr create(
      TypePtr type,
      std::vector<ExprPtr> inputs,
      const TypePtr& comparisonType,
      bool trackCpuUsage,
      const core::QueryConfig& config);

  void clearCache() override {
    CaseExprBase::clearCache();
    eqRow_.reset();
  }

  /// Serializes bare CASE as standard SQL and emits the registered function
  /// name for other CASE forms so replay resolves the same comparator.
  std::string toSql(
      std::vector<VectorPtr>* complexConstants = nullptr) const override;

 private:
  void evalCondition(
      size_t index,
      const SelectivityVector& rows,
      const VectorPtr& subject,
      EvalCtx& context,
      VectorPtr& result) override;

  // Pre-built equality Expr used to compare the cached subject vector against
  // each WHEN value vector. Holds two FieldReferences over eqInputType_.
  const ExprPtr eqExpr_;

  // Synthetic row type backing eqExpr_'s FieldReferences. Two columns of
  // comparisonType, named "c0" (subject) and "c1" (when).
  const RowTypePtr eqInputType_;

  // Row of type eqInputType_ that holds the subject and a WHEN value while
  // eqExpr_ compares them. Reused across calls.
  RowVectorPtr eqRow_;
};

class CaseCallToSpecialForm : public FunctionCallToSpecialForm {
 public:
  /// Returns the type of the first THEN clause.  Throws if:
  ///   - fewer than 3 arguments are provided,
  ///   - THEN (and optional ELSE) clause types are inconsistent.
  TypePtr resolveType(const std::vector<TypePtr>& argTypes) override;

  /// Like resolveType but also fills in type coercions for the subject and WHEN
  /// values when their types differ. The subject and all WHEN values are
  /// coerced to their least common supertype before looking up the equality
  /// function. THEN/ELSE coercions use the same widening logic as
  /// SwitchCallToSpecialForm.
  TypePtr resolveTypeWithCoercions(
      const std::vector<TypePtr>& argTypes,
      std::vector<TypePtr>& coercions,
      const TypeCoercer& coercer) override;

  ExprPtr constructSpecialForm(
      const TypePtr& type,
      std::vector<ExprPtr>&& compiledChildren,
      bool trackCpuUsage,
      const core::QueryConfig& config) override;

  VectorFunctionMetadata metadata() const override {
    return VectorFunctionMetadataBuilder().defaultNullBehavior(false).build();
  }

  /// Returns signatures for a subject and one WHEN/THEN pair: (X,X,R) -> R for
  /// each equality signature (X,X) -> boolean that accepts two non-constant
  /// inputs. A signature taking a bare type variable covers the others. The
  /// list is partial because a signature cannot repeat WHEN/THEN pairs.
  SpecialFormSignatures signatures() const override;
};

/// Creates a CASE special form that compares inputs with equalityName and
/// preserves caseName in SQL replay.
std::unique_ptr<CaseCallToSpecialForm> makeNamedCaseCallToSpecialForm(
    std::string caseName,
    std::string equalityName);

} // namespace facebook::velox::exec
