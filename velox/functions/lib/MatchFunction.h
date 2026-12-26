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

#include "velox/expression/EvalCtx.h"
#include "velox/expression/Expr.h"
#include "velox/expression/VectorFunction.h"
#include "velox/functions/lib/LambdaFunctionUtil.h"
#include "velox/functions/lib/RowsTranslationUtil.h"
#include "velox/vector/FunctionVector.h"

namespace facebook::velox::functions {

/// Base class for all_match, any_match and none_match style functions over the
/// elements of an array, or the keys or values of a map.
///
/// For each row, the lambda is evaluated on every element. If a predicate
/// result equals 'earlyReturn', the result is !initialValue. Otherwise, an
/// error in an element is raised, or the result is NULL if some predicate
/// result was NULL (see 'threeValuedLogic'), or else 'initialValue'.
///
/// all_match uses initialValue = true and earlyReturn = false, any_match uses
/// false and true, and none_match uses true and true.
///
/// @tparam TContainer Either ArrayVector or MapVector.
/// @tparam initialValue The result when no predicate result equals
/// 'earlyReturn'.
/// @tparam earlyReturn The predicate result that decides the result.
template <typename TContainer, bool initialValue, bool earlyReturn>
class MatchFunction : public exec::VectorFunction {
 public:
  /// @param threeValuedLogic When true (the default), the result is NULL if
  /// the predicate returns NULL for some elements and the result is not
  /// decided by the other elements. When false, NULL predicate results are
  /// ignored and the result is 'initialValue' unless another element decides
  /// it. For any_match this is Spark's legacy two-valued logic for exists().
  explicit MatchFunction(bool threeValuedLogic = true)
      : threeValuedLogic_(threeValuedLogic) {}

 protected:
  // Returns 'input' as a flat container for 'rows'. 'decodedInput' holds the
  // decoded 'input'.
  virtual std::shared_ptr<TContainer> flattenContainer(
      const SelectivityVector& rows,
      const VectorPtr& input,
      DecodedVector& decodedInput) const = 0;

  // Returns the vector the lambda is evaluated on: the elements of an array,
  // or the keys or values of a map.
  virtual const VectorPtr& lambdaArgument(
      const std::shared_ptr<TContainer>& flatContainer) const = 0;

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    exec::LocalDecodedVector decoder(context, *args[0], rows);
    auto& decodedContainer = *decoder.get();

    auto flatContainer = flattenContainer(rows, args[0], decodedContainer);
    auto* rawOffsets = flatContainer->rawOffsets();
    auto* rawSizes = flatContainer->rawSizes();

    std::vector<VectorPtr> lambdaArgs = {lambdaArgument(flatContainer)};
    const auto numElements = lambdaArgs[0]->size();

    context.ensureWritable(rows, BOOLEAN(), result);
    VELOX_CHECK(result->isFlatEncoding());
    auto* flatResult = result->asFlatVector<bool>();

    VectorPtr matchBits;
    exec::LocalDecodedVector bitsDecoder(context);

    const int32_t maxElementRowsPerIteration =
        context.execCtx()
            ->queryCtx()
            ->queryConfig()
            .debugLambdaFunctionEvaluationBatchSize();

    // Loop over lambda functions and apply these to elements of the base array,
    // in most cases there will be only one function and the loop will run once.
    auto it = args[1]->asUnchecked<FunctionVector>()->iterator(&rows);
    while (auto entry = it.next()) {
      exec::EvalErrorsPtr elementErrors;
      exec::LocalSelectivityVector elementRowsLocal(context, numElements);
      exec::LocalSelectivityVector topLevelRowsLocal(context, *entry.rows);
      ElementRowsIterator elementRowsIter(
          maxElementRowsPerIteration, *entry.rows, flatContainer.get());
      while (elementRowsIter.next(*elementRowsLocal, *topLevelRowsLocal)) {
        auto wrapCapture = toWrapCapture<TContainer>(
            numElements, entry.callable, *topLevelRowsLocal, flatContainer);
        entry.callable->applyNoThrow(
            *elementRowsLocal,
            nullptr, // No need to preserve any values in 'matchBits'.
            wrapCapture,
            &context,
            lambdaArgs,
            elementErrors,
            &matchBits);

        bitsDecoder.get()->decode(*matchBits, elementRowsLocal.get());
        topLevelRowsLocal->applyToSelected([&](vector_size_t row) {
          if (flatContainer->isNullAt(row)) {
            flatResult->setNull(row, true);
          } else {
            applyInternal(
                *flatResult,
                context,
                row,
                rawOffsets[row],
                rawSizes[row],
                elementErrors,
                bitsDecoder);
          }
        });
      }
    }
  }

 private:
  // Sets the result for 'arrayRow' from the predicate results of the
  // elements in [offset, offset + size).
  void applyInternal(
      FlatVector<bool>& flatResult,
      exec::EvalCtx& context,
      vector_size_t arrayRow,
      vector_size_t offset,
      vector_size_t size,
      const exec::EvalErrorsPtr& elementErrors,
      const exec::LocalDecodedVector& bitsDecoder) const {
    // all_match, none_match and any_match need to loop over predicate results
    // for element arrays and check for results, nulls and errors.
    // These loops can be generalized using two booleans.
    //
    // Here is what the individual loops look like.
    //
    //---- kAll ----
    // bool allMatch = true
    //
    // loop:
    //   if not match:
    //    allMatch = false;
    //    break;
    //
    // if (!allMatch) -> false
    // else if hasError -> error
    // else if hasNull -> null
    // else -> true
    //
    //---- kAny ----
    //
    // bool anyMatch = false
    //
    // loop:
    //   if match:
    //    anyMatch = true;
    //    break;
    //
    // if (anyMatch) -> true
    // else if hasError -> error
    // else if hasNull -> null
    // else -> false
    //
    //---- kNone ----
    //
    // bool noneMatch = true;
    //
    // loop:
    //   if match:
    //    noneMatch = false;
    //    break;
    //
    // if (!noneMatch) -> false
    // else if hasError -> error
    // else if hasNull -> null
    // else -> true
    //
    // To generalize these loops, we use initialValue and earlyReturn booleans
    // like so:
    //
    //--- generic loop ---
    //
    // bool result = initialValue
    //
    // loop:
    //   if match == earlyReturn:
    //    result = !initialValue;
    //    break;
    //
    // if (result != initialValue) -> result
    // else if hasError -> error
    // else if hasNull && threeValuedLogic -> null
    // else -> result
    bool result = initialValue;
    auto hasNull = false;
    std::exception_ptr errorPtr{nullptr};
    for (auto i = 0; i < size; ++i) {
      auto idx = offset + i;
      if (elementErrors) {
        if (auto error = elementErrors->errorAt(idx)) {
          errorPtr = *error.value();
          continue;
        }
      }

      if (bitsDecoder->isNullAt(idx)) {
        hasNull = true;
      } else if (bitsDecoder->valueAt<bool>(idx) == earlyReturn) {
        result = !result;
        break;
      }
    }

    if (result != initialValue) {
      flatResult.set(arrayRow, result);
    } else if (errorPtr) {
      context.setError(arrayRow, errorPtr);
    } else if (hasNull && threeValuedLogic_) {
      flatResult.setNull(arrayRow, true);
    } else {
      flatResult.set(arrayRow, result);
    }
  }

  // If false, NULL predicate results are ignored instead of making the result
  // NULL. See the constructor.
  const bool threeValuedLogic_;
};

/// MatchFunction over the elements of an array.
template <bool initialValue, bool earlyReturn>
class ArrayMatchFunction
    : public MatchFunction<ArrayVector, initialValue, earlyReturn> {
 public:
  using MatchFunction<ArrayVector, initialValue, earlyReturn>::MatchFunction;

 protected:
  ArrayVectorPtr flattenContainer(
      const SelectivityVector& rows,
      const VectorPtr& input,
      DecodedVector& decodedInput) const override {
    return flattenArray(rows, input, decodedInput);
  }

  const VectorPtr& lambdaArgument(
      const ArrayVectorPtr& flatContainer) const override {
    return flatContainer->elements();
  }
};

} // namespace facebook::velox::functions
