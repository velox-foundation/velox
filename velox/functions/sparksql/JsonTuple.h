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

#include "velox/expression/FunctionCallToSpecialForm.h"

namespace facebook::velox::functions::sparksql {

/// Implements Spark's json_tuple(json, name1, name2, ...). Returns a ROW with
/// one VARCHAR field per name, holding the value of the top-level field with
/// exactly that name. The caller sets the result type, since its width depends
/// on the number of names.
class JsonTupleCallToSpecialForm : public exec::FunctionCallToSpecialForm {
 public:
  /// Throws, because the caller must set the result type.
  TypePtr resolveType(const std::vector<TypePtr>& argTypes) override;

  /// Returns an expression that evaluates json_tuple for 'type', which must be
  /// a ROW with one VARCHAR field per name.
  exec::ExprPtr constructSpecialForm(
      const TypePtr& type,
      std::vector<exec::ExprPtr>&& args,
      bool trackCpuUsage,
      const core::QueryConfig& config) override;

  /// Returns metadata without default null behavior: a NULL argument gives
  /// NULL fields, not a NULL row.
  exec::VectorFunctionMetadata metadata() const override;

  /// Returns an empty list: the caller sets the result type.
  exec::SpecialFormSignatures signatures() const override {
    return {};
  }

  static constexpr const char* kJsonTuple = "json_tuple";
};

} // namespace facebook::velox::functions::sparksql
