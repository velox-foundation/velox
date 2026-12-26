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

#include "velox/functions/lib/aggregates/BaseRows.h"

namespace facebook::velox::functions::aggregate {

const SelectivityVector* getBaseRows(
    const DecodedVector& decoded,
    const SelectivityVector& rows,
    SelectivityVector& baseRowsHolder) {
  if (decoded.isIdentityMapping() || !rows.hasSelections()) {
    return &rows;
  }

  if (decoded.isConstantMapping()) {
    // End the rows at the constant row, so a large base does not cost a large
    // bitmap. A null constant reads no base row, and its index can be invalid.
    if (decoded.isNullAt(rows.begin())) {
      baseRowsHolder.resizeFill(0, false);
    } else {
      const auto baseRow = decoded.index(rows.begin());
      baseRowsHolder.resizeFill(baseRow + 1, false);
      baseRowsHolder.setValid(baseRow, true);
    }
  } else {
    baseRowsHolder.resizeFill(decoded.base()->size(), false);
    rows.applyToSelected([&](vector_size_t row) {
      if (!decoded.isNullAt(row)) {
        baseRowsHolder.setValid(decoded.index(row), true);
      }
    });
  }
  baseRowsHolder.updateBounds();
  return &baseRowsHolder;
}

} // namespace facebook::velox::functions::aggregate
