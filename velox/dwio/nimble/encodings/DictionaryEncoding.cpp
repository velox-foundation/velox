/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

// Holds the index decode of fused dictionary reads, so that it compiles once
// for the library instead of in every column reader file that reads through
// DictionaryEncoding.

#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"

#include "velox/dwio/nimble/encodings/common/EncodingUtils.h"

namespace facebook::nimble::detail {

template <bool kIsDense>
void readFusedDictionaryIndices(
    Encoding& indicesEncoding,
    ForwardingIndicesHook& hook,
    velox::dwio::common::SelectiveColumnReader* reader,
    const velox::RowSet& rows,
    vector_size_t rowIndex,
    ReadWithVisitorParams& params) {
  using IndicesExtract =
      velox::dwio::common::ExtractToHook<ForwardingIndicesHook>;
  velox::common::AlwaysTrue indicesFilter;
  DecoderVisitor<int32_t, velox::common::AlwaysTrue, IndicesExtract, kIsDense>
      indicesVisitor{indicesFilter, reader, rows, IndicesExtract(&hook)};
  indicesVisitor.setRowIndex(rowIndex);
  callReadWithVisitor(indicesEncoding, indicesVisitor, params);
}

template void readFusedDictionaryIndices<true>(
    Encoding& indicesEncoding,
    ForwardingIndicesHook& hook,
    velox::dwio::common::SelectiveColumnReader* reader,
    const velox::RowSet& rows,
    vector_size_t rowIndex,
    ReadWithVisitorParams& params);

template void readFusedDictionaryIndices<false>(
    Encoding& indicesEncoding,
    ForwardingIndicesHook& hook,
    velox::dwio::common::SelectiveColumnReader* reader,
    const velox::RowSet& rows,
    vector_size_t rowIndex,
    ReadWithVisitorParams& params);

} // namespace facebook::nimble::detail
