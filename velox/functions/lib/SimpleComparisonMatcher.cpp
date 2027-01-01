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

#include "velox/functions/lib/SimpleComparisonMatcher.h"

#include "velox/expression/ExprConstants.h"
#include "velox/functions/FunctionRegistry.h"

namespace facebook::velox::functions {
namespace {

// Returns false if 'expr' uses both comparator parameters or a nested lambda
// declares a parameter with either name. Otherwise, returns true and sets
// 'input' to the comparator parameter that 'expr' uses, if any. Any other
// input column is a capture.
bool findComparatorInput(
    const core::TypedExprPtr& expr,
    std::string_view leftName,
    std::string_view rightName,
    core::FieldAccessTypedExprPtr& input) {
  if (const auto* lambda =
          dynamic_cast<const core::LambdaTypedExpr*>(expr.get())) {
    // Renaming a comparator parameter must not bind it to a nested lambda.
    for (const auto& name : lambda->signature()->names()) {
      if (name == leftName || name == rightName) {
        return false;
      }
    }
    return findComparatorInput(lambda->body(), leftName, rightName, input);
  }

  if (const auto field =
          std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expr);
      field && field->isInputColumn()) {
    if (field->name() == leftName || field->name() == rightName) {
      if (input && input->name() != field->name()) {
        return false;
      }
      input = field;
    }
    return true;
  }

  for (const auto& child : expr->inputs()) {
    if (!findComparatorInput(child, leftName, rightName, input)) {
      return false;
    }
  }
  return true;
}

// Returns false if 'expr' calls a function that is nondeterministic or not
// registered.
bool isDeterministicTransform(const core::TypedExprPtr& expr) {
  if (const auto* lambda =
          dynamic_cast<const core::LambdaTypedExpr*>(expr.get())) {
    return isDeterministicTransform(lambda->body());
  }
  if (const auto* call = dynamic_cast<const core::CallTypedExpr*>(expr.get());
      call && !velox::isDeterministic(call->name()).value_or(false)) {
    return false;
  }
  for (const auto& child : expr->inputs()) {
    if (!isDeterministicTransform(child)) {
      return false;
    }
  }
  return true;
}

// Matches an operand that uses one comparator parameter and may use captures.
class ComparatorOperandMatcher : public Matcher {
 public:
  ComparatorOperandMatcher(
      std::string_view leftName,
      std::string_view rightName,
      core::TypedExprPtr& operand,
      core::FieldAccessTypedExprPtr& input)
      : leftName_{leftName},
        rightName_{rightName},
        operand_{operand},
        input_{input} {}

  bool match(const core::TypedExprPtr& expr) override {
    core::FieldAccessTypedExprPtr input;
    if (!findComparatorInput(expr, leftName_, rightName_, input) || !input) {
      return false;
    }
    operand_ = expr;
    input_ = std::move(input);
    return true;
  }

 private:
  const std::string_view leftName_;
  const std::string_view rightName_;
  core::TypedExprPtr& operand_;
  core::FieldAccessTypedExprPtr& input_;
};

} // namespace

bool Matcher::allMatch(
    const std::vector<core::TypedExprPtr>& exprs,
    std::vector<std::shared_ptr<Matcher>>& matchers) {
  if (exprs.size() != matchers.size()) {
    return false;
  }
  for (auto i = 0; i < exprs.size(); ++i) {
    if (!matchers[i]->match(exprs[i])) {
      return false;
    }
  }
  return true;
}

bool IfMatcher::match(const core::TypedExprPtr& expr) {
  if (auto call = dynamic_cast<const core::CallTypedExpr*>(expr.get())) {
    if (call->name() == expression::kIf &&
        allMatch(call->inputs(), inputMatchers_)) {
      return true;
    }
  }
  return false;
}

bool ComparisonMatcher::match(const core::TypedExprPtr& expr) {
  if (auto call = dynamic_cast<const core::CallTypedExpr*>(expr.get())) {
    const auto& name = call->name();
    if (exprNameMatch(name)) {
      if (allMatch(call->inputs(), inputMatchers_)) {
        *op_ = name;
        return true;
      }
    }
  }
  return false;
}

bool ComparisonConstantMatcher::match(const core::TypedExprPtr& expr) {
  if (auto constant = asConstant(expr.get())) {
    auto v = constant.value();
    if (v == 0 || v == 1 || v == -1) {
      *value_ = v;
      return true;
    }
  }
  return false;
}

std::optional<int64_t> ComparisonConstantMatcher::asConstant(
    const core::ITypedExpr* expr) {
  if (auto constant = dynamic_cast<const core::ConstantTypedExpr*>(expr)) {
    if (!constant->isNull()) {
      if (constant->hasValueVector()) {
        const auto& vector = constant->valueVector();
        if (constant->type()->isBigint()) {
          return vector->as<SimpleVector<int64_t>>()->valueAt(0);
        } else if (constant->type()->isInteger()) {
          return vector->as<SimpleVector<int32_t>>()->valueAt(0);
        }
      } else {
        if (constant->value().kind() == TypeKind::BIGINT) {
          return constant->value().value<int64_t>();
        }

        if (constant->value().kind() == TypeKind::INTEGER) {
          return constant->value().value<int32_t>();
        }
      }
    }
  }

  return std::nullopt;
}

bool SimpleComparisonChecker::isLessThen(
    const std::string& prefix,
    const std::string& operation,
    const core::FieldAccessTypedExprPtr& left,
    int64_t result,
    const std::string& inputLeft) {
  std::string op =
      (left->name() == inputLeft) ? operation : invert(prefix, operation);

  if (op == ltName(prefix)) {
    return result < 0;
  }

  return result > 0;
}

std::optional<SimpleComparison> SimpleComparisonChecker::isSimpleComparison(
    const std::string& prefix,
    const core::LambdaTypedExpr& expr) {
  if (expr.signature()->size() != 2) {
    return std::nullopt;
  }
  const auto& leftName = expr.signature()->nameOf(0);
  const auto& rightName = expr.signature()->nameOf(1);
  const auto operandMatcher = [&](core::TypedExprPtr& operand,
                                  core::FieldAccessTypedExprPtr& input) {
    return std::make_shared<ComparatorOperandMatcher>(
        leftName, rightName, operand, input);
  };

  // First, check the shape of the expression.
  // if (x(a) < y(b), c1, if (u(c) > v(d), c2, c3))
  core::FieldAccessTypedExprPtr a, b, c, d;
  core::TypedExprPtr x, y, u, v;
  std::string op1, op2;
  int64_t c1, c2, c3;

  auto matcher = ifelse(
      comparison(prefix, operandMatcher(x, a), operandMatcher(y, b), &op1),
      comparisonConstant(&c1),
      ifelse(
          comparison(prefix, operandMatcher(u, c), operandMatcher(v, d), &op2),
          comparisonConstant(&c2),
          comparisonConstant(&c3)));

  if (!matcher->match(expr.body())) {
    return std::nullopt;
  }

  if (a->name() == b->name() || c->name() == d->name()) {
    return std::nullopt;
  }

  // Verify that x, y, u, v are the same (except for input column).
  std::unordered_map<std::string, core::TypedExprPtr> inputMapping;
  inputMapping.emplace(
      a->name(),
      std::make_shared<core::FieldAccessTypedExpr>(a->type(), b->name()));
  const auto xRewritten = x->rewriteInputNames(inputMapping);
  if (!(*xRewritten == *y->rewriteInputNames(inputMapping) &&
        *xRewritten == *u->rewriteInputNames(inputMapping) &&
        *xRewritten == *v->rewriteInputNames(inputMapping))) {
    return std::nullopt;
  }

  // Verify all constants are different.
  if (c1 == c2 || c2 == c3 || c1 == c3) {
    return std::nullopt;
  }

  const auto eq = eqName(prefix);

  // Verify that equality comparisons return zero.
  // if (x(a) = y(a), 0,..) is good. if (x(a) = y(a), 1,..) is not good.
  // Also, verify that non-equality comparisons return non-zero.
  // if (x(a) < y(a), 1,..) is good. if (x(a) < y(a), 0,..) is not good.
  if ((op1 == eq && c1 != 0) || (op1 != eq && c1 == 0)) {
    return std::nullopt;
  }

  if ((op2 == eq && c2 != 0) || (op2 != eq && c2 == 0)) {
    return std::nullopt;
  }

  const auto& transform = a->name() == leftName ? x : y;
  if (!isDeterministicTransform(transform)) {
    return std::nullopt;
  }

  if (op1 == eq) {
    // if (x(a) = y(b), 0,...)
    return {{transform, isLessThen(prefix, op2, c, c2, leftName)}};
  }

  if (op2 == eq) {
    return {{transform, isLessThen(prefix, op1, a, c1, leftName)}};
  }

  // Make sure op1 and op2 are aligned.
  auto b1 = isLessThen(prefix, op1, a, c1, leftName);
  auto b2 = isLessThen(prefix, op2, c, c2, leftName);
  if (b1 != b2) {
    return std::nullopt;
  }

  return {{transform, b1}};
}

} // namespace facebook::velox::functions
