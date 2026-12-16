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

#include "velox/dwio/nimble/selective/ReaderBase.h"

#include <algorithm>
#include <cstring>
#include <functional>

#include "velox/buffer/Buffer.h"
#include "velox/common/file/File.h"
#include "velox/dwio/common/InputStream.h"
#include "velox/dwio/common/Reader.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/tablet/Constants.h"

namespace facebook::nimble {

using namespace facebook::velox;

namespace {
const std::string kSchemaSectionString(kSchemaSection);

class SeekableStreamLoader final : public StreamLoader {
 public:
  SeekableStreamLoader(
      std::unique_ptr<dwio::common::SeekableInputStream> input,
      uint64_t size,
      memory::MemoryPool* pool)
      : input_{std::move(input)} {
    const void* data;
    int32_t length;
    const bool hasData = input_->Next(&data, &length);
    NIMBLE_CHECK(hasData, "Shared dictionary stream ended early.");
    NIMBLE_CHECK_GT(length, 0);
    const auto contiguousSize = static_cast<uint64_t>(length);
    NIMBLE_CHECK_LE(contiguousSize, size);
    if (contiguousSize == size) {
      stream_ = {static_cast<const char*>(data), size};
      return;
    }

    buffer_ = AlignedBuffer::allocateExact<char>(size, pool);
    std::memcpy(buffer_->asMutable<char>(), data, contiguousSize);
    uint64_t copied{contiguousSize};
    while (copied < size) {
      const bool hasMoreData = input_->Next(&data, &length);
      NIMBLE_CHECK(hasMoreData, "Shared dictionary stream ended early.");
      NIMBLE_CHECK_GT(length, 0);
      const auto chunkSize = static_cast<uint64_t>(length);
      NIMBLE_CHECK_LE(copied + chunkSize, size);
      std::memcpy(buffer_->asMutable<char>() + copied, data, chunkSize);
      copied += chunkSize;
    }
    stream_ = {buffer_->as<char>(), buffer_->size()};
  }

  const std::string_view getStream() const final {
    return stream_;
  }

 private:
  // Keeps a contiguous range returned by Next() alive.
  const std::unique_ptr<dwio::common::SeekableInputStream> input_;
  // Allocated only when the input spans multiple ranges.
  BufferPtr buffer_;
  std::string_view stream_;
};

std::shared_ptr<const facebook::nimble::Type> loadSchema(
    const TabletReader& tablet,
    memory::MemoryPool& pool) {
  auto section = tablet.loadOptionalSection(kSchemaSectionString);
  NIMBLE_CHECK(section.has_value());
  return SchemaDeserializer::deserialize(section->content().data(), &pool);
}

TypePtr getFileSchema(
    const dwio::common::ReaderOptions& options,
    const TypePtr& fileSchema) {
  if (options.columnMappingMode() == dwio::common::ColumnMappingMode::kName ||
      !options.fileSchema()) {
    return fileSchema;
  }
  return dwio::common::Reader::updateColumnNames(
      fileSchema, options.fileSchema());
}

// Reads a small file fully in one storage round trip and returns a
// BufferedInput backed by an owning in-memory ReadFile, so footer and stripe
// reads are served from memory. Returns the original input unchanged when the
// file is empty, over the threshold, or an AsyncDataCache is present.
std::unique_ptr<velox::dwio::common::BufferedInput> maybePreloadInput(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const velox::dwio::common::ReaderOptions& options) {
  const auto readFile = input->getReadFile();
  const auto fileSize = readFile->size();
  if (fileSize == 0 || fileSize > options.filePreloadThreshold() ||
      options.cache() != nullptr) {
    return input;
  }
  auto buffer = velox::AlignedBuffer::allocateExact<char>(
      fileSize, &options.memoryPool());
  const auto& inputContext = input->getInputStream()->fileIoContext();
  velox::dwio::common::ReadFileInputStream(
      readFile,
      velox::dwio::common::MetricsLog::voidLog(),
      options.dataIoStats().get(),
      velox::FileIoContext{
          .ioStats = inputContext.ioStats,
          .fileOpts = inputContext.fileOpts,
          .cancellationToken = inputContext.cancellationToken})
      .read(
          buffer->asMutable<char>(),
          fileSize,
          /*offset=*/0,
          velox::dwio::common::LogType::FILE);
  return std::make_unique<velox::dwio::common::BufferedInput>(
      std::make_shared<velox::InMemoryReadFile>(std::move(buffer)),
      velox::FileIoContext{.pool = &options.memoryPool()});
}
} // namespace

std::shared_ptr<ReaderBase> ReaderBase::create(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const velox::dwio::common::ReaderOptions& options) {
  input = maybePreloadInput(std::move(input), options);

  auto tabletOptions = TabletReader::configureOptions(options);
  tabletOptions.fileIoContext = input->getInputStream()->fileIoContext();

  auto tablet = TabletReader::create(
      input->getReadFile(), &options.memoryPool(), tabletOptions);

  auto* pool = &options.memoryPool();
  const auto& randomSkip = options.randomSkip();
  const auto& scanSpec = options.scanSpec();
  const auto nimbleSchema = loadSchema(*tablet, *pool);
  auto fileSchema =
      asRowType(getFileSchema(options, convertToVeloxType(*nimbleSchema)));

  return std::shared_ptr<ReaderBase>(new ReaderBase(
      std::move(input),
      std::move(tablet),
      /*sharedTablet=*/false,
      randomSkip,
      scanSpec,
      nimbleSchema,
      std::move(fileSchema),
      options.nimbleLazyFileStats(),
      pool));
}

std::shared_ptr<ReaderBase> ReaderBase::create(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const std::shared_ptr<CachedTabletReader>& cachedTablet,
    const velox::dwio::common::ReaderOptions& options) {
  NIMBLE_CHECK_NOT_NULL(cachedTablet);
  auto* pool = &options.memoryPool();
  const auto& randomSkip = options.randomSkip();
  const auto& scanSpec = options.scanSpec();
  auto fileSchema =
      asRowType(getFileSchema(options, cachedTablet->veloxSchema()));

  // Aliased onto the entry so this ReaderBase owns it, not just the tablet.
  // The entry owns the IoStatistics the tablet writes its metadata and index
  // reads into, and retiring it stops those totals being watched, so an entry
  // that retired while this reader was still going would lose the rest.
  auto tablet =
      std::shared_ptr<TabletReader>(cachedTablet, cachedTablet->tablet().get());

  return std::shared_ptr<ReaderBase>(new ReaderBase(
      std::move(input),
      std::move(tablet),
      /*sharedTablet=*/true,
      randomSkip,
      scanSpec,
      cachedTablet->nimbleSchema(),
      std::move(fileSchema),
      options.nimbleLazyFileStats(),
      pool));
}

ReaderBase::ReaderBase(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    std::shared_ptr<TabletReader> tablet,
    bool sharedTablet,
    const std::shared_ptr<velox::random::RandomSkipTracker>& randomSkip,
    const std::shared_ptr<velox::common::ScanSpec>& scanSpec,
    std::shared_ptr<const Type> nimbleSchema,
    velox::RowTypePtr fileSchema,
    bool lazyFileStats,
    velox::memory::MemoryPool* pool)
    : input_{std::move(input)},
      tablet_{std::move(tablet)},
      pool_{pool},
      randomSkip_{randomSkip},
      scanSpec_{scanSpec},
      nimbleSchema_{std::move(nimbleSchema)},
      fileSchema_{std::move(fileSchema)},
      fileColumnStats_{[&]() -> std::vector<std::unique_ptr<ColumnStatistics>> {
        if (lazyFileStats) {
          return {};
        }
        auto statsSection = tablet_->loadOptionalSection(
            std::string(kVectorizedStatsSection), /*keepCache=*/sharedTablet);
        if (!statsSection.has_value()) {
          return {};
        }
        auto fileStats =
            VectorizedFileStats::deserialize(statsSection->content(), *pool_);
        if (!fileStats) {
          return {};
        }
        return fileStats->toColumnStatistics(fileSchema_, nimbleSchema_);
      }()},
      lazyStats_{[&]() -> std::unique_ptr<VectorizedFileStats> {
        if (!lazyFileStats) {
          return nullptr;
        }
        auto statsSection = tablet_->loadOptionalSection(
            std::string(kVectorizedStatsSection), /*keepCache=*/sharedTablet);
        if (!statsSection.has_value()) {
          return nullptr;
        }
        auto section =
            std::make_shared<const Section>(std::move(*statsSection));
        const auto payload = section->content();
        return VectorizedFileStats::deserialize(
            payload, std::move(section), fileSchema_, *pool_);
      }()} {}

bool ReaderBase::hasFileColumnStatistics() const {
  return lazyStats_ != nullptr || !fileColumnStats_.empty();
}

const ColumnStatistics* ReaderBase::fileColumnStatistics(
    uint32_t nodeId) const {
  if (lazyStats_ != nullptr) {
    return lazyStats_->columnStatistics(nodeId);
  }
  return nodeId < fileColumnStats_.size() ? fileColumnStats_[nodeId].get()
                                          : nullptr;
}

std::optional<uint64_t> ReaderBase::fileColumnLogicalSize(
    uint32_t nodeId) const {
  if (lazyStats_ != nullptr) {
    return lazyStats_->logicalSize(nodeId);
  }
  const auto* stats = fileColumnStatistics(nodeId);
  if (stats == nullptr) {
    return std::nullopt;
  }
  return stats->getLogicalSize();
}

void LazyInput::load() {
  if (!loaded_) {
    input_->load(velox::dwio::common::LogType::STREAM_BUNDLE);
    loaded_ = true;
  }
}

LazyInput* StripeStreams::createLazyInput() {
  NIMBLE_CHECK_NULL(lazyInput_);
  lazyInput_ = std::make_unique<LazyInput>(readerBase_->input().clone());
  return lazyInput_.get();
}

PreloadedStreams::PreloadedStreams(
    const TabletReader& tablet,
    std::span<const uint32_t> stripes,
    std::span<const uint32_t> streamIds,
    DataInput& dataInput)
    : stripes_(stripes.begin(), stripes.end()),
      numStreams_{streamIds.size()},
      enqueueIndices_(stripes.size() * numStreams_, kEmptyStream),
      stripeHandles_(stripes.size()) {
  NIMBLE_CHECK(
      std::adjacent_find(
          streamIds.begin(), streamIds.end(), std::greater_equal<>()) ==
          streamIds.end(),
      "Preloaded stream ids must be strictly ascending");
  if (numStreams_ > 0) {
    streamPositions_.resize(streamIds.back() + 1, kNotPreloaded);
  }
  for (uint32_t position = 0; position < numStreams_; ++position) {
    streamPositions_[streamIds[position]] = position;
  }

  // Locates the streams of every stripe first, so that the input reserves room
  // for exactly the streams that have bytes.
  const auto stripeIdentifiers = tablet.stripeIdentifiers(stripes);
  std::vector<TabletReader::StreamMetadata> locations(enqueueIndices_.size());
  uint32_t numRegions{0};
  for (size_t stripePosition = 0; stripePosition < stripes.size();
       ++stripePosition) {
    const auto stripeLocations =
        std::span{locations}.subspan(stripePosition * numStreams_, numStreams_);
    tablet.streamLocations(
        stripeIdentifiers[stripePosition], streamIds, stripeLocations);
    numRegions += std::count_if(
        stripeLocations.begin(),
        stripeLocations.end(),
        [](const auto& location) { return location.size > 0; });
  }
  dataInput.clear();
  if (numRegions == 0) {
    return;
  }

  // One load group per stripe with bytes, which caches the stripe whole with a
  // cached input.
  dataInput.reserve(numRegions);
  std::vector<size_t> groupStripePositions;
  for (size_t stripePosition = 0; stripePosition < stripes.size();
       ++stripePosition) {
    const auto stripe = stripes[stripePosition];
    const auto stripeOffset = tablet.stripeOffset(stripe);
    bool groupStarted{false};
    for (size_t position = stripePosition * numStreams_;
         position < (stripePosition + 1) * numStreams_;
         ++position) {
      const auto& location = locations[position];
      if (location.size == 0) {
        continue;
      }
      if (!groupStarted) {
        dataInput.startGroup(
            common::Region{stripeOffset, tablet.stripeSize(stripe)});
        groupStarted = true;
        groupStripePositions.push_back(stripePosition);
      }
      enqueueIndices_[position] = dataInput.enqueue(
          common::Region{stripeOffset + location.offset, location.size});
    }
  }
  auto groupHandles = dataInput.loadGroups();
  NIMBLE_CHECK_EQ(groupHandles.size(), groupStripePositions.size());
  for (size_t group = 0; group < groupHandles.size(); ++group) {
    stripeHandles_[groupStripePositions[group]] =
        std::move(groupHandles[group]);
  }
  bufferRefs_ = dataInput.bufferRefs();
}

void PreloadedStreams::release(size_t stripePosition) {
  NIMBLE_CHECK_LT(stripePosition, stripes_.size());
  stripeHandles_[stripePosition].reset();
}

std::optional<size_t> PreloadedStreams::stripePosition(uint32_t stripe) const {
  const auto it = std::lower_bound(stripes_.begin(), stripes_.end(), stripe);
  if (it == stripes_.end() || *it != stripe) {
    return std::nullopt;
  }
  return it - stripes_.begin();
}

std::optional<std::string_view> PreloadedStreams::bytes(
    size_t stripePosition,
    uint32_t streamId) const {
  NIMBLE_CHECK_LT(stripePosition, stripes_.size());
  if (streamId >= streamPositions_.size() ||
      streamPositions_[streamId] == kNotPreloaded) {
    return std::nullopt;
  }
  const auto enqueueIndex = enqueueIndices_
      [stripePosition * numStreams_ + streamPositions_[streamId]];
  if (enqueueIndex == kEmptyStream) {
    return std::string_view{};
  }
  NIMBLE_CHECK_NOT_NULL(
      stripeHandles_[stripePosition],
      "The preloaded bytes of the stripe are released");
  const auto& bufferRef = bufferRefs_[enqueueIndex];
  return std::string_view{bufferRef.data, bufferRef.length};
}

void StripeStreams::updatePreloadedStripePosition() {
  preloadedStripePosition_ = preloadedStreams_ != nullptr
      ? preloadedStreams_->stripePosition(static_cast<uint32_t>(stripe_))
      : std::nullopt;
}

std::optional<std::string_view> StripeStreams::preloadedBytes(
    int streamId) const {
  if (!preloadedStripePosition_.has_value()) {
    return std::nullopt;
  }
  return preloadedStreams_->bytes(
      *preloadedStripePosition_, static_cast<uint32_t>(streamId));
}

StripeStreams::EnqueuedStream StripeStreams::enqueueStream(
    dwio::common::BufferedInput& input,
    int streamId) {
  if (const auto bytes = preloadedBytes(streamId); bytes.has_value()) {
    if (bytes->empty()) {
      return {};
    }
    return {
        std::make_unique<dwio::common::SeekableArrayInputStream>(
            bytes->data(), bytes->size()),
        bytes->size()};
  }
  const auto region = streamRegion(streamId);
  if (!region.has_value()) {
    return {};
  }
  const dwio::common::StreamIdentifier streamIdentifier{streamId};
  return {input.enqueue(*region, &streamIdentifier), region->length};
}

bool StripeStreams::hasStream(int streamId) const {
  if (const auto bytes = preloadedBytes(streamId); bytes.has_value()) {
    return !bytes->empty();
  }
  return streamRegion(streamId).has_value();
}

std::optional<common::Region> StripeStreams::streamRegion(int streamId) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());
  const auto& tablet = readerBase_->tablet();
  const TabletReader::StreamMetadata location = tablet.streamLocation(
      *stripeIdentifier_, static_cast<uint32_t>(streamId));
  if (location.size == 0) {
    return std::nullopt;
  }
  common::Region region;
  region.offset = tablet.stripeOffset(stripe_) + location.offset;
  region.length = location.size;
  return region;
}

std::unique_ptr<dwio::common::SeekableInputStream> StripeStreams::enqueue(
    int streamId,
    bool lazyColumnIo) {
  auto& input =
      lazyColumnIo ? *lazyInput_->bufferedInput() : readerBase_->input();
  auto valueInput = enqueueStream(input, streamId).input;
  if (valueInput == nullptr) {
    return nullptr;
  }

  const auto dictionaryStreamId =
      readerBase_->tablet().stripeDictionaryStreamId(streamId);
  if (!dictionaryStreamId.has_value()) {
    return valueInput;
  }
  auto dictionaryInput =
      enqueueStream(input, static_cast<int>(dictionaryStreamId.value()));
  // A value stream can use a stripe dictionary in some stripes and direct
  // encoding in others. Direct-encoded stripes omit the dictionary stream.
  if (dictionaryInput.input == nullptr) {
    return valueInput;
  }
  // Each projected value stream is enqueued once and owns a distinct stripe
  // dictionary stream.
  const auto valueStreamId = static_cast<uint32_t>(streamId);
  NIMBLE_DCHECK(
      !dictionaryInputs_.contains(valueStreamId),
      "Stripe dictionary stream is already enqueued.");
  dictionaryInputs_.emplace(valueStreamId, std::move(dictionaryInput));
  return valueInput;
}

DictionaryAlphabetLoader StripeStreams::dictionaryAlphabetLoader(
    uint32_t valueStreamId) {
  NIMBLE_CHECK(stripeIdentifier_.has_value());
  auto inputIt = dictionaryInputs_.find(valueStreamId);
  if (inputIt != dictionaryInputs_.end()) {
    auto dictionaryInput = std::move(inputIt->second);
    dictionaryInputs_.erase(inputIt);
    return [_dictionaryInput = std::move(dictionaryInput),
            readerBase = readerBase_]() mutable {
      std::shared_ptr<const StreamLoader> dictionaryStreamOwner =
          std::make_shared<SeekableStreamLoader>(
              std::move(_dictionaryInput.input),
              _dictionaryInput.size,
              readerBase->pool());
      return SharedDictionaryAlphabet::create(
          dictionaryStreamOwner->getStream(),
          dictionaryStreamOwner,
          readerBase->pool());
    };
  }
  auto dictionaryAlphabet =
      readerBase_->tablet().resolveDictionaryAlphabet(valueStreamId);
  if (dictionaryAlphabet == nullptr) {
    return nullptr;
  }
  return [_dictionaryAlphabet = std::move(dictionaryAlphabet)] {
    return _dictionaryAlphabet;
  };
}

std::vector<std::optional<StreamLocation>> StripeStreams::locateStreams(
    std::span<const uint32_t> streamIds) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());

  const auto& tablet = readerBase_->tablet();
  // File offset where this stripe's data begins.
  const auto stripeOffset = tablet.stripeOffset(stripe_);

  std::vector<TabletReader::StreamMetadata> locations(streamIds.size());
  tablet.streamLocations(*stripeIdentifier_, streamIds, locations);
  std::vector<std::optional<StreamLocation>> fileLocations(streamIds.size());
  for (size_t i = 0; i < streamIds.size(); ++i) {
    // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
    const TabletReader::StreamMetadata& location = locations[i];
    if (location.size == 0) {
      continue;
    }
    fileLocations[i] = StreamLocation{
        streamIds[i],
        common::Region{stripeOffset + location.offset, location.size}};
  }
  return fileLocations;
}

std::shared_ptr<index::StreamIndex> StripeStreams::streamIndex(
    int streamId) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());

  const auto& chunkStats = stripeIdentifier_->chunkStats();
  if (chunkStats == nullptr) {
    return nullptr;
  }
  // A stream absent from this stripe group (e.g. added by later schema
  // evolution or a flat-map feature not present in this group) has no chunk
  // index. Gate on streamCount, so an out-of-range stream id does not reach
  // streamSize(), which check-fails on it.
  if (streamId >= readerBase_->tablet().streamCount(*stripeIdentifier_)) {
    return nullptr;
  }
  const uint32_t streamSize =
      readerBase_->tablet().streamSize(*stripeIdentifier_, streamId);
  return chunkStats->createStreamIndex(stripe_, streamId, streamSize);
}

} // namespace facebook::nimble
