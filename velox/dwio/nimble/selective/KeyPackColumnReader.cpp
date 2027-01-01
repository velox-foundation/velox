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

#include "velox/dwio/nimble/selective/KeyPackColumnReader.h"

#include <limits>

#include "velox/dwio/common/SelectiveColumnReaderInternal.h"
#include "velox/dwio/nimble/common/ChunkedStream.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/encodings/KeyPackCodecRegistry.h"
#include "velox/vector/BaseVector.h"

namespace facebook::nimble {

using namespace facebook::velox;

KeyPackStripeCache::KeyPackStripeCache(
    std::shared_ptr<const Type> flatMapType,
    StripeStreams& streams,
    TypePtr keyPackType,
    memory::MemoryPool& pool)
    : flatMapType_{std::move(flatMapType)},
      streams_{&streams},
      keyPackType_{std::move(keyPackType)},
      pool_{&pool},
      codecProvider_{
          &keypack::requireKeyPackCodecProvider("read KeyPack columns")} {}

void KeyPackStripeCache::addKey(
    const std::string& key,
    std::unique_ptr<StreamLoader> codec) {
  auto& entry = entries_[key];
  NIMBLE_CHECK(
      entry.codec == nullptr && !entry.decoded.has_value(),
      "KeyPack key is registered twice: {}",
      key);
  entry.codec = std::move(codec);
}

std::unique_ptr<StreamLoader> KeyPackStripeCache::readUnregisteredKey(
    const std::string& key) const {
  NIMBLE_CHECK_FILE(
      flatMapType_ != nullptr, "An KeyPack follower must be a flat map value.");
  const auto& flatMap = flatMapType_->asFlatMap();
  for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
    if (flatMap.nameAt(i) != key) {
      continue;
    }
    const auto& child = *flatMap.childAt(i);
    NIMBLE_CHECK_FILE(
        child.isKeyPack(), "KeyPack leader must be an KeyPack: {}", key);
    auto codec = streams_->readWholeStream(
        static_cast<int>(child.asKeyPack().codecDescriptor().offset()));
    NIMBLE_CHECK_FILE(
        codec != nullptr, "KeyPack leader has no rows in the stripe: {}", key);
    return codec;
  }
  NIMBLE_FILE_FAIL("KeyPack leader is not a key of the flat map: {}", key);
}

const keypack::DecodedKeyPack& KeyPackStripeCache::decode(
    const std::string& key) {
  auto& entry = entries_[key];
  if (entry.decoded.has_value()) {
    return *entry.decoded;
  }
  NIMBLE_CHECK_FILE(!entry.decoding, "KeyPack leaders form a cycle: {}", key);
  if (entry.codec == nullptr) {
    entry.codec = readUnregisteredKey(key);
  }
  entry.decoding = true;

  // The writer stores the container as one chunk; walking the chunk header
  // also handles a compressed chunk.
  InMemoryChunkedStream stream{*pool_, std::move(entry.codec)};
  NIMBLE_CHECK_FILE(stream.hasNext(), "KeyPack codec stream has no chunk.");
  const auto container = stream.nextChunk();
  NIMBLE_CHECK_FILE(
      !stream.hasNext(), "KeyPack codec stream must hold one chunk.");

  const keypack::DecodedKeyPack* leader{nullptr};
  if (const auto leaderKey = codecProvider_->leaderKey(container);
      leaderKey.has_value()) {
    leader = &decode(*leaderKey);
  }
  if (keyPackType_->childAt(0)->kind() == TypeKind::BIGINT) {
    // Id lists have no followers.
    NIMBLE_CHECK_FILE(
        leader == nullptr, "KeyPack id lists must not have a leader: {}", key);
    entry.decoded = keypack::DecodedKeyPack{
        .vector = codecProvider_->decodeIds(container, *pool_)};
  } else {
    entry.decoded =
        codecProvider_->decode(container, keyPackType_, *pool_, leader);
  }
  entry.decoding = false;
  return *entry.decoded;
}

KeyPackColumnReader::KeyPackColumnReader(
    const TypePtr& requestedType,
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
    NimbleParams& params,
    common::ScanSpec& scanSpec)
    : SelectiveColumnReader(requestedType, fileType, params, scanSpec) {
  NIMBLE_USER_CHECK(
      scanSpec.extractionType() == common::ScanSpec::ExtractionType::kNone,
      "KeyPack columns do not support extraction: {}",
      scanSpec.fieldName());
  NIMBLE_USER_CHECK_EQ(
      scanSpec.maxArrayElementsCount(),
      std::numeric_limits<vector_size_t>::max(),
      "KeyPack columns do not support limiting array elements");
  const auto& keyPackType = params.nimbleType()->asKeyPack();
  auto codec = params.streams().enqueueWholeStream(
      static_cast<int>(keyPackType.codecDescriptor().offset()),
      params.lazyColumnIo());
  NIMBLE_CHECK(codec != nullptr, "KeyPack codec stream must be present.");
  if (params.keyPackStripeCache() != nullptr) {
    cache_ = params.keyPackStripeCache();
    key_ = params.keyPackKey();
  } else {
    cache_ = std::make_shared<KeyPackStripeCache>(
        /*flatMapType=*/nullptr, params.streams(), fileType->type(), *pool_);
  }
  cache_->addKey(key_, std::move(codec));
}

uint64_t KeyPackColumnReader::skip(uint64_t numValues) {
  const auto numPresentRows = formatData_->skipNulls(numValues);
  numPresentRowsRead_ += static_cast<int64_t>(numPresentRows);
  return numPresentRows;
}

void KeyPackColumnReader::read(
    int64_t offset,
    const RowSet& rows,
    const uint64_t* incomingNulls) {
  prepareRead<char>(offset, rows, incomingNulls);
  const auto numRows = rows.back() + 1;
  decodedRows_.resize(numRows);
  const auto* nulls =
      nullsInReadRange_ ? nullsInReadRange_->as<uint64_t>() : nullptr;
  auto nextDecodedRow = numPresentRowsRead_;
  for (vector_size_t row = 0; row < numRows; ++row) {
    if (nulls != nullptr && bits::isBitNull(nulls, row)) {
      decodedRows_[row] = -1;
    } else {
      decodedRows_[row] = static_cast<vector_size_t>(nextDecodedRow++);
    }
  }
  numPresentRowsRead_ = nextDecodedRow;
  numValues_ = static_cast<vector_size_t>(applyFilter(rows).size());
  readOffset_ = offset + numRows;
}

RowSet KeyPackColumnReader::applyFilter(const RowSet& rows) {
  const auto* filter = scanSpec_->filter();
  if (filter == nullptr) {
    return rows;
  }
  switch (filter->kind()) {
    case common::FilterKind::kIsNull:
      filterNulls<int32_t>(rows, /*isNull=*/true, /*extractValues=*/false);
      break;
    case common::FilterKind::kIsNotNull:
      filterNulls<int32_t>(rows, /*isNull=*/false, /*extractValues=*/false);
      break;
    default:
      NIMBLE_UNSUPPORTED(
          "KeyPack columns support only IS NULL and IS NOT NULL filters: {}",
          filter->toString());
  }
  return outputRows_;
}

bool KeyPackColumnReader::decodedRowsAreConsecutive(const RowSet& rows) const {
  if (rows.empty() || decodedRows_[rows[0]] < 0) {
    return false;
  }
  const auto firstRow = decodedRows_[rows[0]];
  for (vector_size_t i = 1; i < rows.size(); ++i) {
    if (decodedRows_[rows[i]] != firstRow + i) {
      return false;
    }
  }
  return true;
}

void KeyPackColumnReader::getValues(const RowSet& rows, VectorPtr* result) {
  NIMBLE_CHECK_NOT_NULL(result);
  const auto& decoded = cache_->decode(key_);
  const auto numDecodedRows = decoded.vector->size();
  const auto numRows = static_cast<vector_size_t>(rows.size());
  if (numDecodedRows == 0) {
    *result = BaseVector::createNullConstant(requestedType_, numRows, pool_);
    return;
  }

  // Index the decoded rows' own dictionary directly, so the result is one
  // dictionary over the stripe's distinct rows.
  VectorPtr values = decoded.vector;
  const vector_size_t* decodedIndices{nullptr};
  if (values->encoding() == VectorEncoding::Simple::DICTIONARY &&
      !values->mayHaveNulls()) {
    decodedIndices = values->wrapInfo()->as<vector_size_t>();
    values = values->valueVector();
  }

  // Consecutive decoded rows without nulls, the common case of a dense key
  // read without a filter, share the decoded buffers instead of being indexed
  // row by row.
  if (decodedRowsAreConsecutive(rows) &&
      decodedRows_[rows[0]] + numRows <= numDecodedRows) {
    const auto firstRow = decodedRows_[rows[0]];
    if (decodedIndices == nullptr) {
      *result = values->slice(firstRow, numRows);
    } else {
      *result = BaseVector::wrapInDictionary(
          /*nulls=*/nullptr,
          velox::Buffer::slice<vector_size_t>(
              decoded.vector->wrapInfo(), firstRow, numRows, pool_),
          numRows,
          std::move(values));
    }
    return;
  }

  auto indices = AlignedBuffer::allocate<vector_size_t>(numRows, pool_);
  auto* rawIndices = indices->asMutable<vector_size_t>();
  BufferPtr nulls;
  for (vector_size_t i = 0; i < numRows; ++i) {
    const auto decodedRow = decodedRows_[rows[i]];
    if (decodedRow < 0) {
      if (nulls == nullptr) {
        nulls = allocateNulls(numRows, pool_);
      }
      bits::setNull(nulls->asMutable<uint64_t>(), i);
      rawIndices[i] = 0;
      continue;
    }
    NIMBLE_CHECK_FILE_LT(
        decodedRow,
        numDecodedRows,
        "KeyPack codec container has fewer rows than the stripe");
    rawIndices[i] =
        decodedIndices != nullptr ? decodedIndices[decodedRow] : decodedRow;
  }
  *result = BaseVector::wrapInDictionary(
      std::move(nulls), std::move(indices), numRows, std::move(values));
}

bool KeyPackColumnReader::estimateMaterializedSize(
    size_t& /*byteSize*/,
    size_t& /*rowCount*/) const {
  return false;
}

} // namespace facebook::nimble
