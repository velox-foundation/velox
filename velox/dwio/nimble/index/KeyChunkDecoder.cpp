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
#include "velox/dwio/nimble/index/KeyChunkDecoder.h"

#include <cstring>

#include "velox/common/Casts.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/compression/Compression.h"

namespace facebook::nimble::index {

namespace {

// The bytes of a key chunk after its header, and how they are compressed.
struct KeyChunkPayload {
  CompressionType compressionType;
  std::string_view data;
};

// Checks the header of 'chunk' and returns its payload.
KeyChunkPayload readPayload(std::string_view chunk) {
  NIMBLE_CHECK_FILE_GE(
      chunk.size(),
      static_cast<size_t>(kChunkHeaderSize),
      "Key chunk is smaller than a chunk header");
  const auto* header = chunk.data();
  const auto chunkHeader = readChunkHeader(header);
  NIMBLE_CHECK_FILE(
      chunkHeader.compressionType == CompressionType::Uncompressed ||
          chunkHeader.compressionType == CompressionType::Zstd ||
          chunkHeader.compressionType == CompressionType::Lz4,
      "Unsupported key chunk compression type: {}",
      chunkHeader.compressionType);

  const auto dataLen = chunkHeader.length;
  NIMBLE_CHECK_FILE_GE(
      chunk.size() - kChunkHeaderSize,
      dataLen,
      "Key chunk is shorter than its header length");

  // readChunkHeader() advanced 'header' past the chunk header.
  return {chunkHeader.compressionType, {header, dataLen}};
}

} // namespace

std::shared_ptr<DecodedKeyChunk> decodeKeyChunk(
    std::string_view chunk,
    DataInput::Handle handle,
    const KeyReaderFactory& readerFactory,
    velox::memory::MemoryPool* pool) {
  auto result = std::make_shared<DecodedKeyChunk>();
  decodeKeyChunk(chunk, std::move(handle), readerFactory, pool, *result);
  return result;
}

void decodeKeyChunk(
    std::string_view chunk,
    DataInput::Handle handle,
    const KeyReaderFactory& readerFactory,
    velox::memory::MemoryPool* pool,
    DecodedKeyChunk& result) {
  NIMBLE_CHECK_NOT_NULL(pool);
  const auto payload = readPayload(chunk);
  result.handle = std::move(handle);

  // A compressed payload must be decompressed into an owned buffer before
  // decoding keys, so the returned (and cached) DecodedKeyChunk holds
  // uncompressed key bytes. Uses the same Compression::uncompress path as the
  // general chunked-stream reader.
  auto encodedData = payload.data;
  if (payload.compressionType != CompressionType::Uncompressed) {
    auto uncompressed = Compression::uncompress(
        *pool,
        payload.compressionType,
        DataType::String,
        encodedData,
        /*decompressCounter=*/nullptr);
    // Drop the returned chunk's reference to the compressed payload so the
    // cached DecodedKeyChunk holds only the uncompressed key bytes.
    result.handle.reset();
    encodedData =
        std::string_view(uncompressed->as<char>(), uncompressed->size());
    result.stringBuffers.push_back(std::move(uncompressed));
  }

  if (result.reader != nullptr && result.reader->rebind(encodedData)) {
    return;
  }
  auto* raw = &result;
  result.reader = readerFactory(
      encodedData,
      [raw, pool](uint32_t totalLength) {
        auto& buffer = velox::checkedNotNull(raw)->stringBuffers.emplace_back(
            velox::AlignedBuffer::allocate<char>(totalLength, pool));
        return buffer->asMutable<void>();
      },
      pool);
  NIMBLE_CHECK_NOT_NULL(result.reader);
}

void decodeKeyChunkCopy(
    std::string_view chunk,
    const KeyReaderFactory& readerFactory,
    velox::memory::MemoryPool* pool,
    DecodedKeyChunk& result) {
  if (readPayload(chunk).compressionType == CompressionType::Uncompressed) {
    auto& copy = result.chunkCopy;
    if (copy == nullptr || copy->capacity() < chunk.size()) {
      copy = velox::AlignedBuffer::allocate<char>(chunk.size(), pool);
    }
    copy->setSize(chunk.size());
    std::memcpy(copy->asMutable<char>(), chunk.data(), chunk.size());
    chunk = {copy->as<char>(), chunk.size()};
  }
  decodeKeyChunk(chunk, /*handle=*/nullptr, readerFactory, pool, result);
}

std::shared_ptr<DecodedKeyChunk> decodeKeyChunk(
    const IndexLookup::KeyChunk& keyChunk,
    const KeyReaderFactory& readerFactory,
    velox::memory::MemoryPool* pool) {
  return decodeKeyChunk(
      keyChunk.data, keyChunk.dataHandle, readerFactory, pool);
}

} // namespace facebook::nimble::index
