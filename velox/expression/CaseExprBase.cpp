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
#include <algorithm>

#include "velox/expression/BooleanMix.h"
#include "velox/expression/CaseExprBase.h"
#include "velox/expression/FieldReference.h"
#include "velox/expression/ScopedVarSetter.h"

namespace facebook::velox::exec {
namespace {

// Returns the number of WHEN, THEN and ELSE clauses.
size_t numClauses(const std::vector<ExprPtr>& inputs, bool hasSubject) {
  return inputs.size() - (hasSubject ? 1 : 0);
}

template <typename TEval>
EvalErrorsPtr
evalCollectingErrors(EvalCtx& context, VectorPtr& result, TEval&& eval) {
  ScopedVarSetter<EvalErrorsPtr> errorsSetter(context.errorsPtr(), nullptr);
  ScopedVarSetter throwOnError(context.mutableThrowOnError(), false);
  eval(result);
  return std::move(*context.errorsPtr());
}

} // namespace

CaseExprBase::CaseExprBase(
    SpecialFormKind kind,
    TypePtr type,
    const std::vector<ExprPtr>& inputs,
    const std::string& name,
    bool hasSubject,
    bool inputsSupportFlatNoNullsFastPath,
    std::string tag)
    : SpecialForm(
          kind,
          std::move(type),
          inputs,
          name,
          numClauses(inputs, hasSubject) % 2 == 1 &&
              inputsSupportFlatNoNullsFastPath,
          false /* trackCpuUsage */,
          std::move(tag)),
      hasSubject_{hasSubject},
      numCases_{numClauses(inputs, hasSubject) / 2},
      hasElseClause_{numClauses(inputs, hasSubject) % 2 == 1} {}

void CaseExprBase::evalSpecialForm(
    const SelectivityVector& rows,
    EvalCtx& context,
    VectorPtr& finalResult) {
  VectorPtr localResult;
  LocalSelectivityVector remainingRows(context, rows);
  LocalSelectivityVector thenRows(context);
  LocalSelectivityVector nullSubjectRows(context);

  // Fix finalSelection at 'rows' unless already fixed by an outer expression.
  ScopedFinalSelectionSetter scopedFinalSelectionSetter(context, &rows);

  if (propagatesNulls_) {
    // Set rows with a null input field to null. Pruning is safe only when
    // those rows are known to return null without a condition error.
    // All result clauses use the same fields, so this doesn't load additional
    // lazy fields.
    auto& remaining = *remainingRows.get();
    for (auto* field : distinctFields_) {
      context.ensureFieldLoaded(field->index(context), remaining);
      const auto& vector = context.getField(field->index(context));
      if (vector->mayHaveNulls()) {
        LocalDecodedVector decoded(context, *vector, remaining);
        if (const auto* nulls = decoded->nulls(&remaining)) {
          addNulls(remaining, nulls, context, localResult);
          remaining.deselectNulls(nulls, remaining.begin(), remaining.end());
          remaining.updateBounds();
          if (!remaining.hasSelections()) {
            break;
          }
        }
      }
    }
  }

  VectorPtr subjectVector;
  if (hasSubject_ && remainingRows->hasSelections()) {
    auto subjectErrors =
        evalCollectingErrors(context, subjectVector, [&](VectorPtr& result) {
          subject()->eval(*remainingRows, context, result);
        });

    if (context.errors()) {
      context.deselectErrors(*remainingRows);
      remainingRows->updateBounds();
    }

    if (subjectErrors) {
      resolveSubjectErrors(subjectErrors, *remainingRows, context, localResult);
    }

    // Route null subjects straight to ELSE when equality propagates nulls.
    if (remainingRows->hasSelections() && subjectVector->mayHaveNulls() &&
        nullSubjectCannotMatch()) {
      LocalDecodedVector decoded(context, *subjectVector, *remainingRows);
      if (const auto* nulls = decoded->nulls(remainingRows.get())) {
        auto* skippedRows = nullSubjectRows.get(*remainingRows);
        skippedRows->deselectNonNulls(
            nulls, skippedRows->begin(), skippedRows->end());
        skippedRows->updateBounds();
        if (skippedRows->hasSelections()) {
          remainingRows->deselect(*skippedRows);
        }
      }
    }
  }

  VectorPtr condition;
  const uint64_t* values;

  for (size_t i = 0; i < numCases_; i++) {
    context.releaseVector(condition);

    if (!remainingRows->hasSelections()) {
      break;
    }

    evalCondition(i, *remainingRows, subjectVector, context, condition);

    if (context.errors()) {
      context.deselectErrors(*remainingRows);
      if (!remainingRows->hasSelections()) {
        break;
      }
    }

    // A null condition doesn't select the THEN clause.
    const auto booleanMix = getFlatBool(
        condition.get(),
        *remainingRows,
        context,
        &tempValues_,
        nullptr,
        true /* mergeNullsToValues */,
        &values,
        nullptr);
    switch (booleanMix) {
      case BooleanMix::kAllTrue:
        thenClause(i)->eval(*remainingRows, context, localResult);
        remainingRows->clearAll();
        continue;
      case BooleanMix::kAllNull:
      case BooleanMix::kAllFalse:
        continue;
      default: {
        thenRows.get(remainingRows->end(), false);
        bits::andBits(
            thenRows->asMutableRange().bits(),
            remainingRows->asRange().bits(),
            values,
            0,
            remainingRows->end());
        thenRows->updateBounds();

        if (thenRows->hasSelections()) {
          thenClause(i)->eval(*thenRows, context, localResult);
          remainingRows->deselect(*thenRows);
        }
      }
    }
  }

  // Evaluate the ELSE clause on rows that match no case.
  if (const auto* skippedRows = nullSubjectRows.get();
      skippedRows && skippedRows->hasSelections()) {
    remainingRows->select(*skippedRows);
  }
  if (remainingRows->hasSelections()) {
    if (hasElseClause_) {
      elseClause()->eval(*remainingRows, context, localResult);
    } else {
      context.ensureWritable(*remainingRows, type(), localResult);
      remainingRows->applyToSelected(
          [&](auto row) { localResult->setNull(row, true); });
    }
  }

  // Some rows may have not been evaluated by any THEN or ELSE clause because
  // the subject or a condition threw an error on these rows. We set those to
  // nulls to make sure the result vector is addressable at those indices.
  if (context.errors()) {
    // TODO: Fix decoding function vector issue #6269.
    if (type()->kind() != TypeKind::FUNCTION) {
      LocalSelectivityVector nonErrorRows(context, rows);
      context.deselectErrors(*nonErrorRows);
      addNulls(rows, nonErrorRows->asRange().bits(), context, localResult);
    }
  }
  // TODO: Fix evaluate lambda expression return vector of size 0 issue #6270.
  if (type()->kind() != TypeKind::FUNCTION) {
    VELOX_CHECK_NOT_NULL(localResult);
    VELOX_CHECK_GE(localResult->size(), rows.end());
  }

  context.moveOrCopyResult(localResult, rows, finalResult);
}

void CaseExprBase::resolveSubjectErrors(
    const EvalErrorsPtr& errors,
    SelectivityVector& rows,
    EvalCtx& context,
    VectorPtr& result) {
  const auto end = std::min(errors->size(), rows.end());
  if (rows.begin() >= end) {
    return;
  }
  LocalSelectivityVector errorRows(context);
  errorRows.get(rows.end(), false);
  bits::andBits(
      errorRows->asMutableRange().bits(),
      rows.asRange().bits(),
      errors->errorFlags(),
      rows.begin(),
      end);
  errorRows->updateBounds();
  if (!errorRows->hasSelections()) {
    return;
  }
  rows.deselect(*errorRows);

  if (type()->isComparable()) {
    LocalSelectivityVector agreedRows(context, *errorRows);
    auto value = evalCommonValue(*agreedRows, context);
    if (agreedRows->hasSelections()) {
      context.moveOrCopyResult(value, *agreedRows, result);
      errorRows->deselect(*agreedRows);
      if (!errorRows->hasSelections()) {
        return;
      }
    }
  }

  if (context.throwOnError()) {
    errors->throwFirstError(*errorRows);
  }
  context.addErrors(*errorRows, errors, *context.errorsPtr());
}

VectorPtr CaseExprBase::evalCommonValue(
    SelectivityVector& rows,
    EvalCtx& context) {
  ScopedVarSetter throwOnError(context.mutableThrowOnError(), false);
  ScopedVarSetter captureErrorDetails(
      context.mutableCaptureErrorDetails(), false);
  ScopedThreadSkipErrorDetails skipErrorDetails(true);
  ScopedVarSetter<EvalErrorsPtr> errorsSetter(context.errorsPtr(), nullptr);

  auto evalValue =
      [&](size_t index, const SelectivityVector& valueRows, VectorPtr& result) {
        context.errorsPtr()->reset();
        if (index < numCases_) {
          thenClause(index)->eval(valueRows, context, result);
        } else if (hasElseClause_) {
          elseClause()->eval(valueRows, context, result);
        } else {
          result = BaseVector::createNullConstant(
              type(), valueRows.end(), context.pool());
        }
      };

  VectorPtr value;
  evalValue(0, rows, value);
  context.deselectErrors(rows);
  if (value == nullptr) {
    rows.clearAll();
  }

  LocalSelectivityVector compareRows(context);
  for (size_t i = 1; i <= numCases_ && rows.hasSelections(); ++i) {
    compareRows.get(rows);
    VectorPtr other;
    evalValue(i, *compareRows, other);
    const auto* errors = context.errors();
    compareRows->applyToSelected([&](auto row) {
      if (other == nullptr || (errors && errors->hasErrorAt(row)) ||
          !value->equalValueAt(other.get(), row, row)) {
        rows.setValid(row, false);
      }
    });
    rows.updateBounds();
  }
  return value;
}

void CaseExprBase::computePropagatesNulls() {
  // Propagates nulls when all of the following conditions are met:
  // - All THEN clauses and the optional ELSE clause propagate nulls.
  // - All THEN clauses and the optional ELSE clause use the same fields.
  // - The subject and all WHEN clauses are literal constants or propagate
  //   nulls from the same fields, unless a simple CASE subject propagates
  //   nulls from those fields and all WHEN clauses use only those fields.
  //   A null subject skips WHEN-value evaluation.
  propagatesNulls_ = false;

  const auto& fields = thenClause(0)->distinctFields();
  auto propagatesNullsOfFields = [&](const ExprPtr& clause) {
    return clause->propagatesNulls() &&
        Expr::isSameFields(fields, clause->distinctFields());
  };
  // Subset-field conditions may still fail when an unrelated result field is
  // null. Without no-throw metadata, conservatively keep null pruning off.
  auto canPruneForCondition = [&](const ExprPtr& clause) {
    return clause->isConstant() || propagatesNullsOfFields(clause);
  };
  if (hasSubject_ && !canPruneForCondition(subject())) {
    return;
  }

  const bool nullSubjectSkipsConditions = hasSubject_ &&
      nullSubjectCannotMatch() && propagatesNullsOfFields(subject()) &&
      Expr::isSameFields(fields, distinctFields_);
  for (size_t i = 0; i < numCases_; ++i) {
    if (!propagatesNullsOfFields(thenClause(i)) ||
        (!nullSubjectSkipsConditions && !canPruneForCondition(whenClause(i)))) {
      return;
    }
  }

  if (hasElseClause_ && !propagatesNullsOfFields(elseClause())) {
    return;
  }

  propagatesNulls_ = true;
}

} // namespace facebook::velox::exec
