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

#include "velox/dwio/nimble/selective/SelectiveNimbleIndexReader.h"

#include <algorithm>
#include <numeric>
#include <utility>

#include "velox/common/time/CpuWallTimer.h"
#include "velox/common/time/Timer.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/index/ClusterIndex.h"
#include "velox/dwio/nimble/selective/ColumnReader.h"
#include "velox/dwio/nimble/selective/FlatMapColumnReader.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/dwio/nimble/selective/RowSizeTracker.h"
#include "velox/serializers/KeyEncoder.h"

namespace facebook::nimble {

using namespace facebook::velox;
using RuntimeCounter = velox::RuntimeCounter;

namespace {

Encoding::Options encodingOptions(
    const TabletReader& tablet,
    const dwio::common::RowReaderOptions& rowOptions) {
  Encoding::Options options;
  options.useVarintRowCount = tablet.properties().compactRowCountEncoding();
  options.enableFsstDecodeCache = rowOptions.nimbleFsstDecodeRepeatedPayloads();
  return options;
}

// Converts nimble SortOrders to velox::core::SortOrders.
std::vector<velox::core::SortOrder> toVeloxSortOrders(
    const std::vector<SortOrder>& sortOrders,
    size_t numBoundColumns) {
  std::vector<velox::core::SortOrder> veloxSortOrders;
  veloxSortOrders.reserve(numBoundColumns);
  for (size_t i = 0; i < numBoundColumns; ++i) {
    veloxSortOrders.push_back(sortOrders[i].toVeloxSortOrder());
  }
  return veloxSortOrders;
}

// Returns an empty RowVector of 'type' for the column readers to read into. It
// holds a RowVector for each ROW field, recursively, since the struct readers
// fill the vector that they are given. The other fields get no vector: their
// readers set their own buffers, so empty vectors made up front would only add
// allocations that the read replaces. A FlatMap read as a struct has one field
// per key, so a lookup batch would make thousands of them per stripe fragment.
VectorPtr makeReadOutput(const TypePtr& type, memory::MemoryPool* pool) {
  const auto& rowType = type->asRow();
  std::vector<VectorPtr> children(rowType.size());
  for (size_t i = 0; i < children.size(); ++i) {
    if (rowType.childAt(i)->isRow()) {
      children[i] = makeReadOutput(rowType.childAt(i), pool);
    }
  }
  return std::make_shared<RowVector>(
      pool, type, /*nulls=*/nullptr, /*length=*/0, std::move(children));
}

} // namespace

velox::RowTypePtr SelectiveNimbleIndexReader::adaptOutputTypeForReader(
    const velox::RowTypePtr& outputType,
    const velox::RowTypePtr& fileType,
    const velox::common::ScanSpec& scanSpec) {
  auto columnNames = outputType->names();
  auto columnTypes = outputType->children();
  bool adapted = false;
  for (size_t i = 0; i < outputType->size(); ++i) {
    const auto* childSpec = scanSpec.childByName(outputType->nameOf(i));
    // fileTypeIdx may be nullopt when the column exists in the output schema
    // but not in the file schema (schema evolution).
    const auto fileTypeIdx =
        fileType->getChildIdxIfExists(outputType->nameOf(i));
    if (childSpec != nullptr && childSpec->isFlatMapAsStruct() &&
        fileTypeIdx.has_value()) {
      // Flatmap-as-struct: use the file's MAP type so the column reader knows
      // the physical format. The ScanSpec's isFlatMapAsStruct flag tells the
      // reader to produce struct output.
      NIMBLE_CHECK(
          outputType->childAt(i)->isRow() &&
          fileType->childAt(*fileTypeIdx)->isMap());
      columnTypes[i] = fileType->childAt(*fileTypeIdx);
      adapted = true;
    }
  }

  // Adds the columns that 'scanSpec' reads only for their filters, with their
  // file types, so that the column readers can read them. An index lookup
  // leaves them out of its output type, as an index join does with a filter
  // on a column that the query does not return. Their specs have no output
  // channel, so the readers fill only the columns of 'outputType'.
  for (const auto& childSpec : scanSpec.children()) {
    if (childSpec->projectOut() || childSpec->isConstant() ||
        outputType->containsChild(childSpec->fieldName())) {
      continue;
    }
    const auto fileTypeIdx =
        fileType->getChildIdxIfExists(childSpec->fieldName());
    if (fileTypeIdx.has_value()) {
      columnNames.push_back(childSpec->fieldName());
      columnTypes.push_back(fileType->childAt(*fileTypeIdx));
      adapted = true;
    }
  }
  return adapted ? velox::ROW(std::move(columnNames), std::move(columnTypes))
                 : outputType;
}

void SelectiveNimbleIndexReader::RequestState::incPendingStripes() {
  ++pendingStripes;
}

void SelectiveNimbleIndexReader::RequestState::decPendingStripes() {
  NIMBLE_CHECK_GT(pendingStripes, 0);
  --pendingStripes;
}

std::string SelectiveNimbleIndexReader::ReadSegment::toString() const {
  std::string requestIndicesStr;
  for (size_t i = 0; i < requestIndices.size(); ++i) {
    if (i > 0) {
      requestIndicesStr += ", ";
    }
    requestIndicesStr += std::to_string(requestIndices[i]);
  }
  return fmt::format(
      "ReadSegment{{rowRange: {}, requestIndices: [{}]}}",
      rowRange.toString(),
      requestIndicesStr);
}

void SelectiveNimbleIndexReader::OutputChunk::dropRef() {
  NIMBLE_CHECK_GT(refCount, 0);
  if (--refCount == 0) {
    data.reset();
  }
}

namespace {

// Appends to 'streamIds' the value and in-map streams of each key of FlatMap
// column 'flatMapType' that its column reader reads under 'columnSpec'.
template <typename T>
void appendFlatMapKeyStreamIds(
    const FlatMapType& flatMapType,
    const common::ScanSpec& columnSpec,
    std::vector<uint32_t>& streamIds) {
  const FlatMapKeySelection<T> keySelection(columnSpec);
  for (uint32_t key = 0; key < flatMapType.childrenCount(); ++key) {
    if (!keySelection.all() &&
        !keySelection.contains(
            dwio::common::flatmap::parseKeyValue<T>(flatMapType.nameAt(key)))) {
      continue;
    }
    const auto valueStreamIds = projectionStreamOffsets(
        *flatMapType.childAt(key), /*stringStreams=*/nullptr);
    streamIds.insert(
        streamIds.end(), valueStreamIds.begin(), valueStreamIds.end());
    streamIds.push_back(flatMapType.inMapDescriptorAt(key).offset());
  }
}

// Appends to 'streamIds' the streams that the column reader of FlatMap column
// 'flatMapType', with keys of kind 'keyKind', reads under 'columnSpec': the
// nulls, and the streams of the keys it reads. The one child without a name
// that the writer gives an empty FlatMap to carry the value type has none.
void appendFlatMapStreamIds(
    const FlatMapType& flatMapType,
    TypeKind keyKind,
    const common::ScanSpec& columnSpec,
    std::vector<uint32_t>& streamIds) {
  streamIds.push_back(flatMapType.nullsDescriptor().offset());
  if (flatMapType.childrenCount() == 1 && flatMapType.nameAt(0).empty()) {
    return;
  }
  switch (keyKind) {
    case TypeKind::TINYINT:
      return appendFlatMapKeyStreamIds<int8_t>(
          flatMapType, columnSpec, streamIds);
    case TypeKind::SMALLINT:
      return appendFlatMapKeyStreamIds<int16_t>(
          flatMapType, columnSpec, streamIds);
    case TypeKind::INTEGER:
      return appendFlatMapKeyStreamIds<int32_t>(
          flatMapType, columnSpec, streamIds);
    case TypeKind::BIGINT:
      return appendFlatMapKeyStreamIds<int64_t>(
          flatMapType, columnSpec, streamIds);
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return appendFlatMapKeyStreamIds<StringView>(
          flatMapType, columnSpec, streamIds);
    case TypeKind::BOOLEAN:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::TIMESTAMP:
    case TypeKind::HUGEINT:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      break;
  }
  NIMBLE_UNSUPPORTED("Unsupported FlatMap key type: {}", keyKind);
}

// Returns the streams that the column readers of a stripe of 'readerBase'
// read under 'scanSpec', in ascending order: the root nulls, the streams of
// the projected columns, and the stripe dictionaries they use. Leaves out
// Hybrid FlatMap columns, whose streams depend on the groups each stripe
// holds. Takes every stream of a ROW column, including the subfields that
// 'scanSpec' prunes.
std::vector<uint32_t> preloadStreamIds(
    const ReaderBase& readerBase,
    common::ScanSpec& scanSpec) {
  const auto& nimbleRowType = readerBase.nimbleSchema()->asRow();
  const auto& fileRowType = readerBase.fileSchema();
  std::vector<uint32_t> streamIds{nimbleRowType.nullsDescriptor().offset()};
  for (const auto& childSpec : *scanSpec.stableChildren()) {
    if (childSpec->isConstant() || !childSpec->readFromFile()) {
      continue;
    }
    const auto childIndex =
        fileRowType->getChildIdxIfExists(childSpec->fieldName());
    if (!childIndex.has_value()) {
      continue;
    }
    const auto& childType = *nimbleRowType.childAt(*childIndex);
    if (childType.kind() == Kind::HybridFlatMap) {
      continue;
    }
    if (childType.kind() == Kind::FlatMap) {
      appendFlatMapStreamIds(
          childType.asFlatMap(),
          fileRowType->childAt(*childIndex)->childAt(0)->kind(),
          *childSpec,
          streamIds);
      continue;
    }
    const auto childStreamIds =
        projectionStreamOffsets(childType, /*stringStreams=*/nullptr);
    streamIds.insert(
        streamIds.end(), childStreamIds.begin(), childStreamIds.end());
  }
  for (const auto& [_, dictionaryStreamId] :
       readerBase.tablet().stripeDictionaryStreamIds(streamIds)) {
    streamIds.push_back(dictionaryStreamId);
  }

  // Value streams can share a stripe dictionary, which repeats its id.
  std::sort(streamIds.begin(), streamIds.end());
  streamIds.erase(
      std::unique(streamIds.begin(), streamIds.end()), streamIds.end());
  return streamIds;
}

} // namespace

SelectiveNimbleIndexReader::SelectiveNimbleIndexReader(
    std::shared_ptr<ReaderBase> readerBase,
    const dwio::common::RowReaderOptions& options,
    std::unique_ptr<DataInput> dataInput)
    : readerBase_(std::move(readerBase)),
      options_(options),
      encodingFactory_(
          std::make_unique<const EncodingFactory>(
              encodingOptions(readerBase_->tablet(), options))),
      rowSizeTracker_(
          std::make_unique<RowSizeTracker>(readerBase_->fileSchemaWithId())),
      hasFilters_(readerBase_->scanSpec()->hasFilter()),
      outputType_(
          options.requestedType() ? options.requestedType()
                                  : readerBase_->fileSchema()),
      fileOutputType_(adaptOutputTypeForReader(
          outputType_,
          readerBase_->fileSchema(),
          *readerBase_->scanSpec())),
      clusterIndex_{readerBase_->tablet().clusterIndex()},
      numStripes_{static_cast<int32_t>(readerBase_->tablet().stripeCount())},
      dataInput_{std::move(dataInput)},
      preloadStreamIds_{
          dataInput_ != nullptr
              ? preloadStreamIds(*readerBase_, *readerBase_->scanSpec())
              : std::vector<uint32_t>{}},
      streams_{readerBase_},
      stats_{
          {std::string(dwio::common::IndexReader::kIndexStripeLoadWallNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexStripeLoadCpuNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexDataDecodeWallNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexDataDecodeCpuNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(kIndexPreloadWallNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
      } {
  // A pass of several read segments reads its rows without next(), which sets
  // the read length that composite and read range columns take.
  for (const auto& child : readerBase_->scanSpec()->children()) {
    NIMBLE_USER_CHECK_NE(
        child->columnType(),
        common::ScanSpec::ColumnType::kComposite,
        "Index lookups do not support composite columns: {}",
        child->fieldName());
    NIMBLE_USER_CHECK_NE(
        child->columnType(),
        common::ScanSpec::ColumnType::kReadRange,
        "Index lookups do not support read range columns: {}",
        child->fieldName());
  }
}

SelectiveNimbleIndexReader::~SelectiveNimbleIndexReader() {
  columnReader_.reset();
}

void SelectiveNimbleIndexReader::startLookup(
    const velox::serializer::IndexBounds& indexBounds,
    const Options& options) {
  reset();

  numRequests_ = indexBounds.numRows();
  // Encode the index bounds.
  encodedKeyBounds_ = encodeIndexBounds(indexBounds);
  NIMBLE_CHECK_EQ(
      encodedKeyBounds_.size(),
      numRequests_,
      "Encoded key bounds size mismatch");

  // Cache options for use during output tracking.
  requestOptions_ = options;

  // Build stripe to request mapping.
  resolveRequestStripes();
  if (dataInput_ != nullptr) {
    preloadStripeStreams();
  }

  // Initialize request output tracking.
  nextOutputRequest_ = 0;
  lastReadyOutputRequest_ = -1;
  readyOutputRows_ = 0;

  // Report lookup stats.
  addStat(dwio::common::IndexReader::kNumIndexLookupRequests, numRequests_);
  addStat(dwio::common::IndexReader::kNumIndexLookupStripes, stripes_.size());
}

bool SelectiveNimbleIndexReader::hasNext() const {
  return numRequests_ > 0 &&
      (stripeIndex_ < stripes_.size() || readyOutputRows_ > 0 ||
       nextOutputRequest_ <= lastReadyOutputRequest_);
}

std::unique_ptr<connector::IndexSource::Result>
SelectiveNimbleIndexReader::next(vector_size_t maxOutputRows) {
  NIMBLE_CHECK_GT(numRequests_, 0, "No lookup in progress");

  // Process stripes until we can produce output or finish.
  while (stripeIndex_ < stripes_.size() && !canProduceOutput(maxOutputRows)) {
    if (!loadStripe()) {
      continue;
    }
    NIMBLE_CHECK(stripeLoaded_);

    // Process segments within this stripe.
    while (readSegmentIndex_ < readSegments_.size() &&
           !canProduceOutput(maxOutputRows)) {
      const auto numSegments = numSegmentsToRead(maxOutputRows);
      addStripeSegmentOutput(numSegments, readStripeFragment(numSegments));
      advanceStripeReadSegment(numSegments);
    }

    advanceStripe();
  }

  return produceOutput();
}

std::vector<velox::serializer::EncodedKeyBounds>
SelectiveNimbleIndexReader::encodeIndexBounds(
    const velox::serializer::IndexBounds& indexBounds) {
  NIMBLE_CHECK_NOT_NULL(clusterIndex_);
  if (keyEncoder_ == nullptr) {
    const auto& sortOrders = clusterIndex_->sortOrders();
    keyEncoder_ = velox::serializer::KeyEncoder::create(
        indexBounds.indexColumns,
        asRowType(indexBounds.type()),
        toVeloxSortOrders(sortOrders, indexBounds.indexColumns.size()),
        readerBase_->pool());
  }
  return keyEncoder_->encodeIndexBounds(indexBounds);
}

void SelectiveNimbleIndexReader::resolveRequestStripes() {
  NIMBLE_CHECK(stripes_.empty());
  NIMBLE_CHECK(stripeToRequests_.empty());
  requestStates_.resize(numRequests_);

  const auto& tablet = readerBase_->tablet();

  // Batch lookup all requests at once.
  const auto result = clusterIndex_->lookup(
      *index::IndexLookup::LookupRequest::rangeScan(encodedKeyBounds_));

  uint64_t numMatchedRows = 0;
  for (size_t requestIdx = 0; requestIdx < numRequests_; ++requestIdx) {
    const auto locations = result[requestIdx];
    if (locations.empty()) {
      continue;
    }

    numMatchedRows += locations[0].numRows();
    requestStates_[requestIdx].rowRange = locations[0];

    const auto startStripe =
        static_cast<int32_t>(tablet.rowToStripe(locations[0].startRow));
    auto endStripe = std::min(
        numStripes_,
        static_cast<int32_t>(tablet.rowToStripe(locations[0].endRow - 1) + 1));
    NIMBLE_CHECK_LT(startStripe, endStripe);

    // Add stripes to the mapping.
    // For no-filter case, we can prune stripes based on exact row counts
    // since input rows == output rows. We compute the exact row count per
    // stripe by intersecting the file-level row range with the stripe
    // boundaries. For filter case, we cannot prune stripes since we don't
    // know output rows ahead of time. Instead, truncation based on actual
    // output rows happens during output tracking in
    // trackStripeSegmentOutputRefs().
    const auto& rowRange = requestStates_[requestIdx].rowRange;
    uint64_t accumulatedRows = 0;
    for (uint32_t stripe = startStripe; stripe < endStripe; ++stripe) {
      stripeToRequests_[stripe].push_back(requestIdx);
      requestStates_[requestIdx].incPendingStripes();

      if (!hasFilters_ && requestOptions_.maxRowsPerRequest > 0) {
        NIMBLE_CHECK_LT(accumulatedRows, requestOptions_.maxRowsPerRequest);
        accumulatedRows += stripeRowRange(stripe, rowRange).numRows();
        if (accumulatedRows >= requestOptions_.maxRowsPerRequest) {
          break;
        }
      }
    }
  }

  // Collect and sort unique stripes.
  stripes_.reserve(stripeToRequests_.size());
  uint64_t numScannedRows = 0;
  for (const auto& [stripe, _] : stripeToRequests_) {
    stripes_.push_back(stripe);
    numScannedRows += stripeRowCount(stripe);
  }
  std::sort(stripes_.begin(), stripes_.end());

  addStat(dwio::common::IndexReader::kNumIndexScannedRows, numScannedRows);
  addStat(dwio::common::IndexReader::kNumIndexMatchedRows, numMatchedRows);
}

void SelectiveNimbleIndexReader::preloadStripeStreams() {
  if (stripes_.empty()) {
    return;
  }
  // TODO: Bound the memory of the preloaded streams. A lookup holds the
  // streams of all its stripes until it reads each stripe, and with a data
  // cache their regions stay pinned in the cache until then, so a lookup of
  // many stripes holds many stripes' worth of memory.
  uint64_t wallNanos{0};
  {
    NanosecondWallTimer timer(&wallNanos);
    preloadedStreams_ = std::make_unique<PreloadedStreams>(
        readerBase_->tablet(), stripes_, preloadStreamIds_, *dataInput_);
    streams_.setPreloadedStreams(preloadedStreams_.get());
  }
  addStat(kIndexPreloadWallNanos, static_cast<int64_t>(wallNanos));
}

bool SelectiveNimbleIndexReader::loadStripe() {
  if (stripeLoaded_) {
    return true;
  }
  // Skip stripes if all requests have been removed due to stripe pruning.
  while (stripeIndex_ < stripes_.size()) {
    const uint32_t stripeIndex = stripes_[stripeIndex_];
    auto it = stripeToRequests_.find(stripeIndex);
    NIMBLE_CHECK(it != stripeToRequests_.end());
    if (it->second.empty()) {
      releasePreloadedStripe();
      ++stripeIndex_;
      continue;
    }
    prepareStripeReading(stripeIndex);
    NIMBLE_CHECK(!readSegments_.empty());
    stripeLoaded_ = true;
    return true;
  }
  return false;
}

void SelectiveNimbleIndexReader::prepareStripeReading(uint32_t stripeIndex) {
  readSegments_.clear();
  readSegmentIndex_ = 0;

  auto it = stripeToRequests_.find(stripeIndex);
  NIMBLE_CHECK(it != stripeToRequests_.end());
  NIMBLE_CHECK(!it->second.empty());

  auto& requestIndices = it->second;

  // Load the stripe and build column reader.
  initStripeColumnReader(stripeIndex);

  // Compute stripe-relative row ranges from cached file-level row ranges.
  std::vector<RowRange> stripeRowRanges;
  stripeRowRanges.reserve(requestIndices.size());
  for (vector_size_t requestIndex : requestIndices) {
    stripeRowRanges.emplace_back(
        stripeRowRange(stripeIndex, requestStates_[requestIndex].rowRange));
  }

  // Filter out empty ranges and store per-request row ranges.
  // For no-filter case, also truncate row ranges based on
  // requestOptions_.maxRowsPerRequest since input rows == output rows.
  std::vector<std::pair<vector_size_t, RowRange>> requestRanges;
  requestRanges.reserve(requestIndices.size());
  for (size_t i = 0; i < requestIndices.size(); ++i) {
    auto& state = requestStates_[requestIndices[i]];
    NIMBLE_CHECK_GT(state.pendingStripes, 0);
    state.stripeRowRange = stripeRowRanges[i];
    NIMBLE_CHECK(
        !state.stripeRowRange.empty(),
        "Stripe row range should not be empty for a mapped request");

    // For no-filter case, truncate row range if accumulated output would
    // exceed requestOptions_.maxRowsPerRequest. This avoids reading
    // unnecessary data.
    if (!hasFilters_ && requestOptions_.maxRowsPerRequest > 0) {
      NIMBLE_CHECK_GT(requestOptions_.maxRowsPerRequest, state.outputRows);
      const auto remainingRows =
          requestOptions_.maxRowsPerRequest - state.outputRows;
      if (state.stripeRowRange.numRows() >=
          static_cast<vector_size_t>(remainingRows)) {
        state.stripeRowRange.endRow =
            state.stripeRowRange.startRow + remainingRows;
      }
    }

    requestRanges.emplace_back(requestIndices[i], state.stripeRowRange);
  }

  // Sorts the requests by start row, so that mergeStripeRowRanges() and
  // splitStripeRowRanges() build the read segments in one pass over them.
  std::sort(
      requestRanges.begin(),
      requestRanges.end(),
      [](const auto& lhs, const auto& rhs) {
        return lhs.second.startRow < rhs.second.startRow;
      });
  buildStripeReadSegments(requestRanges);
}

void SelectiveNimbleIndexReader::buildStripeReadSegments(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  if (!hasFilters_) {
    mergeStripeRowRanges(requestRanges);
  } else {
    splitStripeRowRanges(requestRanges);
  }
  NIMBLE_CHECK(!readSegments_.empty());
  addStat(
      dwio::common::IndexReader::kNumIndexLookupReadSegments,
      readSegments_.size());

  readSegmentIndex_ = 0;
  prepareStripeSegmentRead();
}

void SelectiveNimbleIndexReader::mergeStripeRowRanges(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  NIMBLE_CHECK(!hasFilters_);
  // No filter case: merge row ranges for efficient reading with seek.
  // Each request will reference the appropriate portion of the merged read.
  // Each request falls in the one merged range that contains it.
  for (const auto& [requestIndex, range] : requestRanges) {
    if (readSegments_.empty() ||
        range.startRow > readSegments_.back().rowRange.endRow) {
      readSegments_.push_back(ReadSegment{.rowRange = range});
    }
    auto& segment = readSegments_.back();
    segment.rowRange.endRow = std::max(segment.rowRange.endRow, range.endRow);
    segment.requestIndices.push_back(requestIndex);
  }
}

void SelectiveNimbleIndexReader::splitStripeRowRanges(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  NIMBLE_CHECK(hasFilters_);
  // Filter case: split overlapping ranges into non-overlapping segments.
  // Example: [0,100) and [50,150) -> [0,50), [50,100), [100,150)
  // Each segment is read separately, and requests reference their segments.

  // Collect all unique boundary points.
  std::vector<uint32_t> boundaries;
  boundaries.reserve(requestRanges.size() * 2);
  for (const auto& [_, range] : requestRanges) {
    boundaries.push_back(range.startRow);
    boundaries.push_back(range.endRow);
  }
  std::sort(boundaries.begin(), boundaries.end());
  boundaries.erase(
      std::unique(boundaries.begin(), boundaries.end()), boundaries.end());

  // Creates segments from consecutive boundary points. A request covers a
  // segment if it starts at or before the segment and ends after its start,
  // since its end is a boundary too. Walks the requests in start row order and
  // keeps those that cover the current segment, with their end rows.
  std::vector<std::pair<vector_size_t, uint32_t>> coveringRequests;
  size_t nextRangeIndex{0};
  for (size_t i = 0; i + 1 < boundaries.size(); ++i) {
    const RowRange segmentRange{boundaries[i], boundaries[i + 1]};
    NIMBLE_CHECK(!segmentRange.empty());
    while (nextRangeIndex < requestRanges.size() &&
           requestRanges[nextRangeIndex].second.startRow <=
               segmentRange.startRow) {
      const auto& [requestIndex, range] = requestRanges[nextRangeIndex++];
      coveringRequests.emplace_back(requestIndex, range.endRow);
    }
    std::erase_if(coveringRequests, [&](const auto& request) {
      return request.second <= segmentRange.startRow;
    });

    // Skip segments in gaps between non-overlapping request ranges.
    if (coveringRequests.empty()) {
      continue;
    }
    auto& segment = readSegments_.emplace_back();
    segment.rowRange = segmentRange;
    segment.requestIndices.reserve(coveringRequests.size());
    for (const auto& [requestIndex, _] : coveringRequests) {
      segment.requestIndices.push_back(requestIndex);
    }
  }
}

void SelectiveNimbleIndexReader::initStripeColumnReader(uint32_t stripeIndex) {
  // advanceStripe() and reset() destroy the tree of the earlier stripe, which
  // puts its FlatMap key readers in 'flatMapKeyNodePool_' for this tree to
  // rebind.
  NIMBLE_CHECK_NULL(
      columnReader_, "The tree of the earlier stripe must be destroyed first.");
  addStat(dwio::common::RowReader::kNumStripeLoads, 1);
  loadedStripes_.insert(stripeIndex);

  CpuWallTiming timing;
  {
    CpuWallTimer timer(timing);

    // buildColumnReader() rebinds the kept FlatMap key readers to the stripe
    // that 'streams_' reads, so move 'streams_' there first.
    streams_.setStripe(stripeIndex);
    NimbleParams params(
        *readerBase_->pool(),
        splitStats_,
        readerBase_->nimbleSchema(),
        streams_,
        options_.trackRowSize() ? rowSizeTracker_.get() : nullptr,
        *encodingFactory_,
        options_.preserveFlatMapsInMemory(),
        /*nimblePreserveDictionaryEncoding=*/false,
        /*lazyIoColumns=*/nullptr,
        /*lazyColumnIo=*/false,
        /*dictionaryAwareReads=*/options_.nimbleDictionaryAwareReads(),
        /*scanFastPath=*/options_.nimbleScanFastPath(),
        &flatMapKeyNodePool_,
        // produceOutput() copies every row right away, so fields read eagerly.
        /*generateLazyChildren=*/false);

    columnReader_ = buildColumnReader(
        fileOutputType_,
        readerBase_->fileSchemaWithId(),
        params,
        *readerBase_->scanSpec(),
        true);
    rowSizeTracker_->finalizeProjection();
    columnReader_->setIsTopLevel();

    streams_.load();
  }
  addStat(
      dwio::common::IndexReader::kIndexStripeLoadWallNanos, timing.wallNanos);
  addStat(dwio::common::IndexReader::kIndexStripeLoadCpuNanos, timing.cpuNanos);
}

size_t SelectiveNimbleIndexReader::numSegmentsToRead(
    vector_size_t maxOutputRows) const {
  NIMBLE_CHECK_LT(readSegmentIndex_, readSegments_.size());

  // With a filter, the output of a pass cannot be split among its segments. A
  // root reader without children produces its rows only through next(), which
  // reads consecutive rows.
  if (hasFilters_ || columnReader_->children().empty()) {
    return 1;
  }
  NIMBLE_CHECK_LT(readyOutputRows_, maxOutputRows);
  const auto remainingOutputRows =
      static_cast<uint64_t>(maxOutputRows - readyOutputRows_);
  uint64_t numRows = readSegments_[readSegmentIndex_].rowRange.numRows();
  size_t numSegments = 1;
  while (readSegmentIndex_ + numSegments < readSegments_.size()) {
    const auto segmentRows =
        readSegments_[readSegmentIndex_ + numSegments].rowRange.numRows();
    if (numRows + segmentRows > remainingOutputRows) {
      break;
    }
    numRows += segmentRows;
    ++numSegments;
  }
  return numSegments;
}

RowVectorPtr SelectiveNimbleIndexReader::readStripeFragment(
    size_t numSegments) {
  NIMBLE_CHECK_GT(numSegments, 0);
  NIMBLE_CHECK_LE(readSegmentIndex_ + numSegments, readSegments_.size());
  const auto& firstSegment = readSegments_[readSegmentIndex_];
  VectorPtr readOutput = makeReadOutput(outputType_, readerBase_->pool());
  CpuWallTiming timing;
  {
    CpuWallTimer timer(timing);
    if (numSegments == 1) {
      columnReader_->next(
          firstSegment.rowRange.numRows(), readOutput, /*mutation=*/nullptr);
    } else {
      sparseReadRows_.clear();
      for (size_t i = 0; i < numSegments; ++i) {
        const auto& rowRange = readSegments_[readSegmentIndex_ + i].rowRange;
        const auto numFilledRows = sparseReadRows_.size();
        sparseReadRows_.resize(numFilledRows + rowRange.numRows());
        std::iota(
            sparseReadRows_.begin() + numFilledRows,
            sparseReadRows_.end(),
            static_cast<vector_size_t>(
                rowRange.startRow - firstSegment.rowRange.startRow));
      }

      // Reads the rows as next() does, without its setup of deletions, which
      // index lookups do not use, and of the read length of composite and read
      // range columns, which the constructor rejects.
      columnReader_->read(
          firstSegment.rowRange.startRow,
          RowSet(sparseReadRows_.data(), sparseReadRows_.size()),
          /*incomingNulls=*/nullptr);
      columnReader_->getValues(columnReader_->outputRows(), &readOutput);
    }
  }
  addStat(
      dwio::common::IndexReader::kIndexDataDecodeWallNanos, timing.wallNanos);
  addStat(dwio::common::IndexReader::kIndexDataDecodeCpuNanos, timing.cpuNanos);
  if (readOutput->size() > 0) {
    readOutput->loadedVector();
  }
  return checkedPointerCast<RowVector>(readOutput);
}

void SelectiveNimbleIndexReader::advanceStripeReadSegment(size_t numSegments) {
  readSegmentIndex_ += numSegments;
  prepareStripeSegmentRead();
}

void SelectiveNimbleIndexReader::prepareStripeSegmentRead() {
  if (readSegmentIndex_ < readSegments_.size()) {
    columnReader_->seekTo(
        readSegments_[readSegmentIndex_].rowRange.startRow,
        /*readsNullsOnly=*/false);
  }
}

void SelectiveNimbleIndexReader::advanceStripe() {
  if (readSegmentIndex_ >= readSegments_.size()) {
    columnReader_.reset();
    releasePreloadedStripe();
    ++stripeIndex_;
    stripeLoaded_ = false;
    readSegments_.clear();
    readSegmentIndex_ = 0;
  }
}

void SelectiveNimbleIndexReader::releasePreloadedStripe() {
  if (preloadedStreams_ != nullptr) {
    preloadedStreams_->release(stripeIndex_);
  }
}

bool SelectiveNimbleIndexReader::canProduceOutput(
    vector_size_t maxOutputRows) const {
  return readyOutputRows_ >= maxOutputRows;
}

void SelectiveNimbleIndexReader::addStripeSegmentOutput(
    size_t numSegments,
    RowVectorPtr output) {
  NIMBLE_CHECK_NOT_NULL(output);
  const auto outputRows = output->size();
  if (outputRows == 0) {
    NIMBLE_CHECK_EQ(numSegments, 1);
    updatePendingStripes(readSegments_[readSegmentIndex_]);
  } else {
    outputSegments_.emplace_back(std::move(output));
    const size_t outputIndex = outputSegments_.size() - 1;
    if (numSegments == 1) {
      trackStripeSegmentOutputRefs(
          readSegments_[readSegmentIndex_],
          outputIndex,
          /*outputOffset=*/0,
          outputRows);
    } else {
      // A pass over several segments has no filter, so it returns every row
      // of each segment, in order.
      vector_size_t outputOffset{0};
      for (size_t i = 0; i < numSegments; ++i) {
        const auto& segment = readSegments_[readSegmentIndex_ + i];
        const auto segmentRows =
            static_cast<vector_size_t>(segment.rowRange.numRows());
        trackStripeSegmentOutputRefs(
            segment, outputIndex, outputOffset, segmentRows);
        outputOffset += segmentRows;
      }
      NIMBLE_CHECK_EQ(outputOffset, outputRows);
    }
    NIMBLE_CHECK_GT(outputSegments_[outputIndex].refCount, 0);
  }
  updateReadyOutputRequests();
}

void SelectiveNimbleIndexReader::trackStripeSegmentOutputRefs(
    const ReadSegment& segment,
    size_t outputIndex,
    vector_size_t outputOffset,
    vector_size_t outputRows) {
  NIMBLE_CHECK_GT(outputRows, 0);
  const auto startRow = segment.rowRange.startRow;
  const auto readRows = segment.rowRange.numRows();

  if (!hasFilters_) {
    // No filter: outputRows == readRows. Each request extracts its portion
    // based on its row range. Row range truncation is already done in
    // prepareStripeReading.
    NIMBLE_CHECK_EQ(outputRows, readRows);
    const auto readEndRow = segment.rowRange.endRow;
    for (vector_size_t requestIdx : segment.requestIndices) {
      auto& state = requestStates_[requestIdx];
      const auto& stripeRange = state.stripeRowRange;
      const auto overlapStart = std::max(startRow, stripeRange.startRow);
      const auto overlapEnd = std::min(readEndRow, stripeRange.endRow);
      const auto overlapRows = overlapEnd - overlapStart;

      state.outputRefs.emplace_back(
          RequestState::OutputReference{
              outputIndex,
              RowRange{
                  outputOffset + overlapStart - startRow,
                  outputOffset + overlapEnd - startRow}});
      outputSegments_[outputIndex].addRef();
      state.outputRows += overlapRows;
      VELOX_DCHECK(
          requestOptions_.maxRowsPerRequest == 0 ||
              state.outputRows <= requestOptions_.maxRowsPerRequest,
          "Output rows {} exceeds maxRowsPerRequest {} for request {}",
          state.outputRows,
          requestOptions_.maxRowsPerRequest,
          requestIdx);
    }
  } else {
    // With filter: outputRows <= readRows. Each request in the segment
    // gets the filtered output. Apply truncation if
    // requestOptions_.maxRowsPerRequest is set. A pass with a filter reads one
    // segment, which starts the output.
    NIMBLE_CHECK_EQ(outputOffset, 0);
    NIMBLE_CHECK_LE(outputRows, readRows);

    for (vector_size_t requestIdx : segment.requestIndices) {
      auto& state = requestStates_[requestIdx];

      // Calculate how many rows to add, respecting the limit.
      auto rowsToAdd = outputRows;
      if (requestOptions_.maxRowsPerRequest > 0) {
        if (requestOptions_.maxRowsPerRequest == state.outputRows) {
          continue;
        }
        const auto remainingRows =
            requestOptions_.maxRowsPerRequest - state.outputRows;
        if (outputRows >= static_cast<vector_size_t>(remainingRows)) {
          rowsToAdd = remainingRows;
          removeRequestFromSubsequentStripes(requestIdx, stripeIndex_ + 1);
        }
      }

      state.outputRefs.emplace_back(
          RequestState::OutputReference{
              outputIndex, RowRange{0, static_cast<uint32_t>(rowsToAdd)}});
      outputSegments_[outputIndex].addRef();
      state.outputRows += rowsToAdd;
    }
  }
  updatePendingStripes(segment);
}

void SelectiveNimbleIndexReader::updatePendingStripes(
    const ReadSegment& segment) {
  for (vector_size_t requestIdx : segment.requestIndices) {
    const auto& stripeRange = requestStates_[requestIdx].stripeRowRange;
    if (segment.rowRange.endRow >= stripeRange.endRow) {
      --requestStates_[requestIdx].pendingStripes;
    }
  }
}

void SelectiveNimbleIndexReader::updateReadyOutputRequests() {
  for (auto i = lastReadyOutputRequest_ + 1;
       i < static_cast<vector_size_t>(numRequests_);
       ++i) {
    if (requestStates_[i].pendingStripes != 0) {
      break;
    }
    lastReadyOutputRequest_ = i;
    readyOutputRows_ += requestStates_[i].outputRows;
    // Skip empty output request.
    if (requestStates_[i].empty() && i == nextOutputRequest_) {
      ++nextOutputRequest_;
    }
  }
}

std::unique_ptr<connector::IndexSource::Result>
SelectiveNimbleIndexReader::produceOutput() {
  if (readyOutputRows_ == 0) {
    NIMBLE_CHECK_EQ(stripeIndex_, stripes_.size());
    reset();
    return nullptr;
  }

  NIMBLE_CHECK_LE(nextOutputRequest_, lastReadyOutputRequest_);

  // Count total output rows from all ready requests.
  vector_size_t totalOutputRows = 0;
  for (auto i = nextOutputRequest_; i <= lastReadyOutputRequest_; ++i) {
    totalOutputRows += requestStates_[i].outputRows;
  }
  NIMBLE_CHECK_EQ(totalOutputRows, readyOutputRows_);

  // Allocate output buffers for all ready requests.
  RowVectorPtr output = BaseVector::create<RowVector>(
      outputType_, totalOutputRows, readerBase_->pool());
  auto inputHits = AlignedBuffer::allocate<vector_size_t>(
      totalOutputRows, readerBase_->pool());
  auto* rawInputHits = inputHits->asMutable<vector_size_t>();

  // Build output for all ready requests. Collects the rows that each output
  // chunk gives, indexed like 'outputSegments_', so that one copyRanges() call
  // per chunk grows the nested children of 'output' once instead of once per
  // request.
  std::vector<std::vector<BaseVector::CopyRange>> chunkRanges(
      outputSegments_.size());
  vector_size_t outputOffset = 0;
  for (auto requestIdx = nextOutputRequest_;
       requestIdx <= lastReadyOutputRequest_;
       ++requestIdx) {
    const auto& state = requestStates_[requestIdx];
    if (state.empty()) {
      continue;
    }

    for (const auto& ref : state.outputRefs) {
      const auto numRows = static_cast<vector_size_t>(
          ref.rowRange.endRow - ref.rowRange.startRow);
      chunkRanges[ref.chunkIndex].push_back({
          static_cast<vector_size_t>(ref.rowRange.startRow),
          outputOffset,
          numRows,
      });

      // Fill inputHits with the request index for each output row.
      std::fill(
          rawInputHits + outputOffset,
          rawInputHits + outputOffset + numRows,
          requestIdx);

      outputOffset += numRows;
    }
  }
  NIMBLE_CHECK_EQ(outputOffset, totalOutputRows);

  for (size_t chunkIndex = 0; chunkIndex < chunkRanges.size(); ++chunkIndex) {
    const auto& ranges = chunkRanges[chunkIndex];
    if (ranges.empty()) {
      continue;
    }
    auto& chunk = outputSegments_[chunkIndex];
    output->copyRanges(chunk.data.get(), ranges);
    for (size_t i = 0; i < ranges.size(); ++i) {
      chunk.dropRef();
    }
  }

  nextOutputRequest_ = lastReadyOutputRequest_ + 1;
  readyOutputRows_ = 0;
  return std::make_unique<connector::IndexSource::Result>(
      std::move(inputHits), std::move(output));
}

void SelectiveNimbleIndexReader::removeRequestFromSubsequentStripes(
    velox::vector_size_t requestIdx,
    size_t startStripeIdx) {
  auto& state = requestStates_[requestIdx];
  // We must have at least one pending stripe (the current stripe) that will
  // be processed. We only remove from subsequent stripes.
  NIMBLE_CHECK_GE(state.pendingStripes, 1);
  for (size_t i = startStripeIdx;
       i < stripes_.size() && state.pendingStripes > 1;
       ++i) {
    const auto stripe = stripes_[i];
    auto& requests = stripeToRequests_[stripe];
    auto it = std::find(requests.begin(), requests.end(), requestIdx);
    NIMBLE_CHECK(
        it != requests.end(),
        "Request {} must exist in stripe {} as stripes are contiguous",
        requestIdx,
        stripe);
    requests.erase(it);
    state.decPendingStripes();
  }
}

void SelectiveNimbleIndexReader::reset() {
  numRequests_ = 0;
  requestOptions_ = {};
  encodedKeyBounds_.clear();
  stripes_.clear();
  stripeToRequests_.clear();
  stripeIndex_ = 0;
  stripeLoaded_ = false;
  readSegments_.clear();
  readSegmentIndex_ = 0;
  requestStates_.clear();
  outputSegments_.clear();
  nextOutputRequest_ = 0;
  lastReadyOutputRequest_ = -1;
  readyOutputRows_ = 0;
  columnReader_.reset();
  streams_.setPreloadedStreams(nullptr);
  preloadedStreams_.reset();
}

folly::F14FastMap<std::string, velox::RuntimeMetric>
SelectiveNimbleIndexReader::stats() const {
  folly::F14FastMap<std::string, velox::RuntimeMetric> result;
  // Only emit metrics that received at least one addValue() call.
  // Pre-initialized timing entries that were never written are skipped.
  for (const auto& [name, metric] : stats_) {
    if (metric.count > 0) {
      result.emplace(name, metric);
    }
  }
  if (!loadedStripes_.empty()) {
    result[std::string(
        dwio::common::IndexReader::kNumIndexDistinctStripesLoaded)] =
        RuntimeMetric(static_cast<int64_t>(loadedStripes_.size()));
  }
  if (const auto numReusedKeyNodes = flatMapKeyNodePool_.numReusedKeyNodes();
      numReusedKeyNodes > 0) {
    result[std::string(kNumReusedFlatMapKeyNodes)] =
        RuntimeMetric(static_cast<int64_t>(numReusedKeyNodes));
  }
  return result;
}

} // namespace facebook::nimble
