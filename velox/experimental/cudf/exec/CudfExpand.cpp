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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfExpand.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/unary.hpp>

namespace facebook::velox::cudf_velox {

namespace {

// Builds 'constant' with the cuDF type that input columns of its Velox type
// have (veloxToCudfDataType()). makeScalarFromConstantExpr() differs only for
// INTERVAL DAY TO SECOND (duration vs. INT64).
std::unique_ptr<cudf::scalar> makeColumnTypedScalar(
    const core::ConstantTypedExprPtr& constant,
    memory::MemoryPool* pool,
    cuda::stream_ref stream) {
  auto scalar =
      makeScalarFromConstantExpr(constant, pool, std::nullopt, stream);
  const auto type = veloxToCudfDataType(constant->type());
  if (scalar->type() != type) {
    auto column = cudf::make_column_from_scalar(*scalar, 1, stream, tempMrs());
    column = cudf::cast(column->view(), type, stream, tempMrs());
    scalar = cudf::get_element(column->view(), 0, stream, tempMrs());
    stream.sync();
  }
  return scalar;
}

ScalarFactory makeConstantFactory(const core::ConstantTypedExprPtr& constant) {
  return [constant](cuda::stream_ref stream, memory::MemoryPool* pool) {
    return makeColumnTypedScalar(constant, pool, stream);
  };
}

std::vector<std::vector<ProjectionColumn>> makeProjections(
    const core::ExpandNode& expandNode) {
  const auto& inputType = expandNode.inputType();
  std::vector<std::vector<ProjectionColumn>> projections;
  projections.reserve(expandNode.projections().size());
  for (const auto& rowProjections : expandNode.projections()) {
    auto& columns = projections.emplace_back();
    columns.reserve(rowProjections.size());
    for (const auto& columnProjection : rowProjections) {
      if (auto field = core::TypedExprs::asFieldAccess(columnProjection)) {
        columns.push_back(
            ProjectionColumn::field(inputType->getChildIdx(field->name())));
      } else if (
          auto constant = core::TypedExprs::asConstant(columnProjection)) {
        columns.push_back(
            ProjectionColumn::constant(makeConstantFactory(constant)));
      } else {
        // ExpandNode only accepts field accesses and constants.
        VELOX_UNREACHABLE(
            "Unexpected Expand projection: {}", columnProjection->toString());
      }
    }
  }
  return projections;
}

} // namespace

CudfExpand::CudfExpand(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::ExpandNode>& expandNode)
    : CudfGroupIdHelper(
          operatorId,
          driverCtx,
          expandNode->outputType(),
          expandNode->id(),
          "CudfExpand",
          nvtx3::rgb{255, 165, 0}, // Orange
          makeProjections(*expandNode),
          expandNode->inputType()->size()) {}

bool CudfExpand::canRunOnGPU(
    const core::ExpandNode& expandNode,
    std::string* reason) {
  // Only the type is checked. The constant itself is built from the same
  // type mapping as an input column, so it cannot disagree with it.
  for (const auto& rowProjections : expandNode.projections()) {
    for (const auto& columnProjection : rowProjections) {
      if (!columnProjection->isConstantKind()) {
        continue;
      }
      const auto& type = columnProjection->type();
      if (!type->isPrimitiveType() || !tryVeloxToCudfDataType(type)) {
        if (reason != nullptr) {
          *reason = fmt::format(
              "Expand constant type is not supported by cuDF: {}",
              type->toString());
        }
        return false;
      }
    }
  }
  return true;
}

} // namespace facebook::velox::cudf_velox
