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
#include "velox/exec/PrefixSort.h"

#include <cstring>
#include <type_traits>

#include "velox/common/testutil/TestValue.h"

using namespace facebook::velox::exec::prefixsort;

namespace facebook::velox::exec {

namespace {

constexpr uint32_t kAlignment = sizeof(uint64_t);

template <typename T>
FOLLY_ALWAYS_INLINE void encodeRowColumn(
    const PrefixSortLayout& prefixSortLayout,
    column_index_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  const bool hasNullByte = prefixSortLayout.normalizedKeyHasNullByte[index];
  std::optional<T> value;
  if (!hasNullByte || !RowContainer::isNullAt(row, rowColumn)) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(&value.emplace(), row + rowColumn.offset(), sizeof(T));
  }
  auto size = prefixSortLayout.encodeSizes[index];
  if constexpr (std::is_same_v<T, StringView>) {
    // A complete, variable-width string reserves one byte beyond the
    // maximum length to distinguish trailing zeros from padding. A uniform
    // string occupies its entire payload. Nulls have a separate marker.
    if (index < prefixSortLayout.nonPrefixSortStartIndex && value &&
        value->size() < size - hasNullByte) {
      const auto length = value->size();
      --size;
      prefixBuffer[prefixSortLayout.prefixOffsets[index] + size] =
          prefixSortLayout.encoders[index].isAscending() ? length : ~length;
    }
  }
  prefixSortLayout.encoders[index].encode(
      value,
      prefixBuffer + prefixSortLayout.prefixOffsets[index],
      size,
      hasNullByte);
}

FOLLY_ALWAYS_INLINE void extractRowColumnToPrefix(
    TypeKind typeKind,
    const PrefixSortLayout& prefixSortLayout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  switch (typeKind) {
    case TypeKind::BOOLEAN: {
      encodeRowColumn<bool>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::TINYINT: {
      encodeRowColumn<int8_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::SMALLINT: {
      encodeRowColumn<int16_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::INTEGER: {
      encodeRowColumn<int32_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::BIGINT: {
      encodeRowColumn<int64_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::REAL: {
      encodeRowColumn<float>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::DOUBLE: {
      encodeRowColumn<double>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::TIMESTAMP: {
      encodeRowColumn<Timestamp>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::HUGEINT: {
      encodeRowColumn<int128_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::VARCHAR:
      [[fallthrough]];
    case TypeKind::VARBINARY: {
      encodeRowColumn<StringView>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    default:
      VELOX_UNSUPPORTED(
          "prefix-sort does not support type kind: {}",
          TypeKindName::toName(typeKind));
  }
}

FOLLY_ALWAYS_INLINE uint32_t
alignmentPadding(uint32_t size, uint32_t alignment) {
  const auto extra = size % alignment;
  return extra == 0 ? 0 : alignment - extra;
}

FOLLY_ALWAYS_INLINE void bitsSwapByWord(uint64_t* address, uint32_t bytes) {
  while (bytes != 0) {
    *address = __builtin_bswap64(*address);
    ++address;
    bytes -= kAlignment;
  }
}

FOLLY_ALWAYS_INLINE int
compareByWord(uint64_t* left, uint64_t* right, uint32_t bytes) {
  while (bytes != 0) {
    if (*left == *right) {
      ++left;
      ++right;
      bytes -= kAlignment;
      continue;
    }
    if (*left > *right) {
      return 1;
    } else {
      return -1;
    }
  }
  return 0;
}

struct ColumnInfo {
  bool hasNulls;
  std::optional<uint32_t> maxStringLength;
  bool fixedStringLength;
};

template <typename GetColumnInfo>
PrefixSortLayout generateLayout(
    const std::vector<TypePtr>& types,
    const std::vector<CompareFlags>& compareFlags,
    uint32_t maxNormalizedKeySize,
    uint32_t maxStringPrefixLength,
    bool enabledRadixSort,
    GetColumnInfo getColumnInfo) {
  // Leave room for word alignment within the signed 32-bit size limit.
  maxNormalizedKeySize =
      std::min(maxNormalizedKeySize, INT32_MAX - (kAlignment - 1));
  const uint32_t numKeys = types.size();
  std::vector<bool> normalizedKeyHasNullByte;
  normalizedKeyHasNullByte.reserve(numKeys);
  std::vector<uint32_t> prefixOffsets;
  prefixOffsets.reserve(numKeys);
  std::vector<uint32_t> encodeSizes;
  encodeSizes.reserve(numKeys);
  std::vector<PrefixSortEncoder> encoders;
  encoders.reserve(numKeys);

  // Calculate encoders and prefix-offsets, and stop the loop if a key that
  // cannot be normalized is encountered or only partial data of a key is
  // normalized.
  uint32_t normalizedKeySize{0};
  uint32_t numNormalizedKeys{0};

  bool lastPrefixKeyPartial{false};
  for (auto i = 0; i < numKeys; ++i) {
    if (types[i]->providesCustomComparison()) {
      break;
    }
    const auto info = getColumnInfo(i);
    const auto maxLength = info.maxStringLength;
    auto encodedSize = PrefixSortEncoder::encodedSize(
        types[i]->kind(),
        std::min(
            maxLength.value_or(maxStringPrefixLength), maxStringPrefixLength),
        info.hasNulls);
    if (!encodedSize.has_value() ||
        encodedSize.value() > maxNormalizedKeySize - normalizedKeySize) {
      break;
    }
    if (types[i]->isVarchar() || types[i]->isVarbinary()) {
      if (!maxLength || *maxLength > maxStringPrefixLength) {
        lastPrefixKeyPartial = true;
      } else if (!info.fixedStringLength) {
        // A fully stored variable-width string also needs its length byte.
        if (*maxLength <= UINT8_MAX &&
            *encodedSize < maxNormalizedKeySize - normalizedKeySize) {
          ++*encodedSize;
        } else {
          lastPrefixKeyPartial = true;
        }
      }
    }
    prefixOffsets.push_back(normalizedKeySize);
    encoders.push_back({compareFlags[i].ascending, compareFlags[i].nullsFirst});
    encodeSizes.push_back(encodedSize.value());
    normalizedKeyHasNullByte.push_back(info.hasNulls);
    normalizedKeySize += encodedSize.value();
    ++numNormalizedKeys;
    if (lastPrefixKeyPartial) {
      break;
    }
  }

  uint32_t radixKeyBytes = 0;
  if (enabledRadixSort && numNormalizedKeys == numKeys &&
      !lastPrefixKeyPartial &&
      normalizedKeySize <= PrefixSortRunner::kMaxRadixKeyBytes) {
    radixKeyBytes = normalizedKeySize;
  }

  const auto numPaddingBytes = alignmentPadding(normalizedKeySize, kAlignment);
  normalizedKeySize += numPaddingBytes;

  return PrefixSortLayout{
      normalizedKeySize + sizeof(char*),
      normalizedKeySize,
      numNormalizedKeys,
      numKeys,
      compareFlags,
      numNormalizedKeys != 0,
      numNormalizedKeys < numKeys,
      /*nonPrefixSortStartIndex=*/
      lastPrefixKeyPartial ? numNormalizedKeys - 1 : numNormalizedKeys,
      std::move(normalizedKeyHasNullByte),
      std::move(prefixOffsets),
      std::move(encodeSizes),
      std::move(encoders),
      numPaddingBytes,
      radixKeyBytes};
}

} // namespace

// static.
PrefixSortLayout PrefixSortLayout::generate(
    const std::vector<TypePtr>& types,
    const std::vector<bool>& columnHasNulls,
    const std::vector<CompareFlags>& compareFlags,
    uint32_t maxNormalizedKeySize,
    uint32_t maxStringPrefixLength,
    const std::vector<std::optional<uint32_t>>& maxStringLengths,
    bool enabledRadixSort,
    const std::vector<bool>& fixedStringLengths) {
  VELOX_CHECK(
      fixedStringLengths.empty() || fixedStringLengths.size() == types.size());
  return generateLayout(
      types,
      compareFlags,
      maxNormalizedKeySize,
      maxStringPrefixLength,
      enabledRadixSort,
      [&](auto i) {
        return ColumnInfo{
            columnHasNulls[i],
            maxStringLengths[i],
            !fixedStringLengths.empty() && fixedStringLengths[i]};
      });
}

// static.
PrefixSortLayout PrefixSort::generateSortLayout(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const common::PrefixSortConfig& config) {
  const auto& types = rowContainer->keyTypes();
  return generateLayout(
      types,
      compareFlags,
      config.maxNormalizedKeyBytes,
      config.maxStringPrefixLength,
      config.enabledRadixSort,
      [&](auto i) {
        const auto& stats = rowContainer->columnStats(i);
        const bool hasNulls = stats.nullCount() != 0;
        if (!types[i]->isVarchar() && !types[i]->isVarbinary()) {
          return ColumnInfo{hasNulls, std::nullopt, false};
        }
        // A removed value can leave maxBytes above the current maximum.
        // A zero sum proves every remaining value is empty or null.
        // Otherwise the average can reach the upper bound only when every
        // non-null value has exactly that size.
        const uint32_t maxLength = stats.sumBytes() == 0 ? 0 : stats.maxBytes();
        return ColumnInfo{
            hasNulls,
            maxLength,
            stats.avgBytes(rowContainer->numRows()) == maxLength};
      });
}

// static.
void PrefixSortLayout::optimizeSortKeysOrder(
    const RowTypePtr& rowType,
    std::vector<IdentityProjection>& keyColumnProjections) {
  std::vector<std::optional<uint32_t>> encodedKeySizes(
      rowType->size(), std::nullopt);
  for (const auto& projection : keyColumnProjections) {
    // Set maxStringPrefixLength to UINT_MAX - 1 to ensure VARCHAR columns are
    // placed after all other supported types and before un-supported types.
    if (rowType->childAt(projection.inputChannel)->providesCustomComparison()) {
      continue;
    }
    encodedKeySizes[projection.inputChannel] = PrefixSortEncoder::encodedSize(
        rowType->childAt(projection.inputChannel)->kind(), UINT_MAX - 1, true);
  }

  std::sort(
      keyColumnProjections.begin(),
      keyColumnProjections.end(),
      [&](const IdentityProjection& lhs, const IdentityProjection& rhs) {
        const auto& lhsEncodedSize = encodedKeySizes[lhs.inputChannel];
        const auto& rhsEncodedSize = encodedKeySizes[rhs.inputChannel];
        if (lhsEncodedSize.has_value() && !rhsEncodedSize.has_value()) {
          return true;
        }
        if (!lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          return false;
        }
        if (lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          if (lhsEncodedSize.value() < rhsEncodedSize.value()) {
            return true;
          }
          if (lhsEncodedSize.value() > rhsEncodedSize.value()) {
            return false;
          }
        }
        // Tie breaks with the original key column order.
        return lhs.outputChannel < rhs.outputChannel;
      });
}

FOLLY_ALWAYS_INLINE int PrefixSort::compareAllNormalizedKeys(
    char* left,
    char* right) {
  return compareByWord(
      (uint64_t*)left, (uint64_t*)right, sortLayout_.normalizedBufferSize);
}

int PrefixSort::comparePartNormalizedKeys(char* left, char* right) {
  int result = compareAllNormalizedKeys(left, right);
  if (result != 0) {
    return result;
  }

  // If prefixes are equal, compare the remaining sort keys with rowContainer.
  char* leftRow = getRowAddrFromPrefixBuffer(left);
  char* rightRow = getRowAddrFromPrefixBuffer(right);
  for (auto i = sortLayout_.nonPrefixSortStartIndex; i < sortLayout_.numKeys;
       ++i) {
    result = rowContainer_->compare(
        leftRow, rightRow, i, sortLayout_.compareFlags[i]);
    if (result != 0) {
      return result;
    }
  }
  return result;
}

PrefixSort::PrefixSort(
    const RowContainer* rowContainer,
    const PrefixSortLayout& sortLayout,
    memory::MemoryPool* pool)
    : rowContainer_(rowContainer), sortLayout_(sortLayout), pool_(pool) {}

void PrefixSort::extractRowAndEncodePrefixKeys(char* row, char* prefixBuffer) {
  for (auto i = 0; i < sortLayout_.numNormalizedKeys; ++i) {
    extractRowColumnToPrefix(
        rowContainer_->keyTypes()[i]->kind(),
        sortLayout_,
        i,
        rowContainer_->columnAt(i),
        row,
        prefixBuffer);
  }

  std::memset(
      prefixBuffer + sortLayout_.normalizedBufferSize -
          sortLayout_.numPaddingBytes,
      0,
      sortLayout_.numPaddingBytes);

  // When comparing in std::memcmp, each byte is compared. If it is changed to
  // compare every 8 bytes, the number of comparisons will be reduced and the
  // performance will be improved.
  // Use uint64_t compare to implement the above-mentioned comparison of every 8
  // bytes, assuming the system is little-endian, need to reverse bytes for
  // every 8 bytes.
  bitsSwapByWord((uint64_t*)prefixBuffer, sortLayout_.normalizedBufferSize);

  // Set row address.
  getRowAddrFromPrefixBuffer(prefixBuffer) = row;
}

// static.
uint64_t PrefixSort::maxRequiredBytes(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    size_t numRows) {
  VELOX_CHECK_EQ(compareFlags.size(), rowContainer->keyTypes().size());
  if (numRows < 2 || numRows < config.minNumRows ||
      config.maxNormalizedKeyBytes == 0) {
    return 0;
  }
  const auto sortLayout =
      generateSortLayout(rowContainer, compareFlags, config);
  if (!sortLayout.hasNormalizedKeys) {
    return 0;
  }

  const PrefixSort prefixSort(rowContainer, sortLayout, pool);
  return prefixSort.maxRequiredBytes(numRows);
}

namespace {
// Checks cancellation once every kCancellationCheckRowInterval rows or
// comparisons.
class CancellationChecker {
 public:
  static constexpr uint32_t kCancellationCheckRowInterval{1 << 16};

  explicit CancellationChecker(const folly::CancellationToken& token)
      : token_{token} {}

  FOLLY_ALWAYS_INLINE void tick() {
    if (FOLLY_UNLIKELY(--countdown_ == 0)) {
      countdown_ = kCancellationCheckRowInterval;
      common::testutil::TestValue::adjust(
          "facebook::velox::exec::PrefixSort::checkCancellation", nullptr);
      if (FOLLY_UNLIKELY(token_.isCancellationRequested())) {
        VELOX_USER_FAIL("Task cancelled");
      }
    }
  }

 private:
  const folly::CancellationToken& token_;
  uint32_t countdown_{kCancellationCheckRowInterval};
};
} // namespace

// static
void PrefixSort::sortRange(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    std::span<char*> rows,
    const folly::CancellationToken& cancellationToken) {
  VELOX_CHECK_EQ(compareFlags.size(), rowContainer->keyTypes().size());
  if (rows.size() < 2) {
    return;
  }
  if (rows.size() >= config.minNumRows && config.maxNormalizedKeyBytes != 0) {
    auto layout = generateSortLayout(rowContainer, compareFlags, config);
    if (layout.hasNormalizedKeys) {
      PrefixSort(rowContainer, layout, pool)
          .sortInternal(rows, cancellationToken);
      return;
    }
  }
  const auto less = [&](char* lhs, char* rhs) {
    return rowContainer->compareRows(lhs, rhs, compareFlags) < 0;
  };
  if (!cancellationToken.canBeCancelled()) {
    std::sort(rows.begin(), rows.end(), less);
    return;
  }
  if (FOLLY_UNLIKELY(cancellationToken.isCancellationRequested())) {
    VELOX_USER_FAIL("Task cancelled");
  }
  CancellationChecker cancellationChecker{cancellationToken};
  std::sort(rows.begin(), rows.end(), [&](char* lhs, char* rhs) {
    cancellationChecker.tick();
    return less(lhs, rhs);
  });
}

uint64_t PrefixSort::maxRequiredBytes(size_t numRows) const {
  const auto numPages = memory::AllocationTraits::numPages(
      checkedMultiply<uint64_t>(numRows, sortLayout_.entrySize));
  // Prefix data size + swap buffer size.
  return memory::AllocationTraits::pageBytes(numPages) +
      pool_->preferredSize(
          checkedPlus<size_t>(
              sortLayout_.entrySize, AlignedBuffer::kPaddedSize)) +
      2 * pool_->alignment();
}

void PrefixSort::sortInternal(
    std::span<char*> rows,
    const folly::CancellationToken& cancellationToken) {
  const auto numRows = rows.size();
  const auto entrySize = sortLayout_.entrySize;
  memory::ContiguousAllocation prefixBufferAlloc;
  // Allocates prefix sort buffer.
  {
    const auto numPages = memory::AllocationTraits::numPages(
        checkedMultiply<uint64_t>(numRows, entrySize));
    pool_->allocateContiguous(numPages, prefixBufferAlloc);
  }
  char* prefixBuffer = prefixBufferAlloc.data<char>();
  const auto checkCancellation = [&](size_t row) {
    if (cancellationToken.canBeCancelled() &&
        row % CancellationChecker::kCancellationCheckRowInterval == 0 &&
        FOLLY_UNLIKELY(cancellationToken.isCancellationRequested())) {
      VELOX_USER_FAIL("Task cancelled");
    }
  };

  // Extracts rows, and stores the serialized normalized keys plus the row
  // address (in row container) to prefix sort buffer.
  for (size_t i = 0; i < numRows; ++i) {
    checkCancellation(i);
    extractRowAndEncodePrefixKeys(rows[i], prefixBuffer + entrySize * i);
  }

  // Sort rows with the normalized prefix keys.
  {
    const auto swapBuffer = AlignedBuffer::allocate<char>(entrySize, pool_);
    PrefixSortRunner sortRunner(entrySize, swapBuffer->asMutable<char>());
    auto* prefixBufferStart = prefixBuffer;
    auto* prefixBufferEnd = prefixBuffer + numRows * entrySize;
    if (sortLayout_.numNormalizedKeys > 0) {
      addThreadLocalRuntimeStat(
          PrefixSort::kNumPrefixSortKeys,
          RuntimeCounter(
              sortLayout_.numNormalizedKeys, RuntimeCounter::Unit::kNone));
    }
    const auto quickSort = [&](auto compare) {
      if (!cancellationToken.canBeCancelled()) {
        sortRunner.quickSort(prefixBufferStart, prefixBufferEnd, compare);
        return;
      }
      CancellationChecker cancellationChecker{cancellationToken};
      sortRunner.quickSort(
          prefixBufferStart, prefixBufferEnd, [&](char* lhs, char* rhs) {
            cancellationChecker.tick();
            return compare(lhs, rhs);
          });
    };
    if (sortLayout_.hasNonNormalizedKey ||
        sortLayout_.nonPrefixSortStartIndex < sortLayout_.numNormalizedKeys) {
      quickSort([&](char* lhs, char* rhs) {
        return comparePartNormalizedKeys(lhs, rhs);
      });
    } else {
      auto compare = [&](char* lhs, char* rhs) {
        return compareAllNormalizedKeys(lhs, rhs);
      };
      if (sortLayout_.radixKeyBytes > 0 &&
          numRows >= PrefixSortRunner::minRadixRows(entrySize)) {
        addThreadLocalRuntimeStat(
            "numFixedWidthRadixSortRows", RuntimeCounter(numRows));
        if (!cancellationToken.canBeCancelled()) {
          sortRunner.radixSort(
              prefixBufferStart,
              prefixBufferEnd,
              sortLayout_.radixKeyBytes,
              compare);
        } else {
          if (FOLLY_UNLIKELY(cancellationToken.isCancellationRequested())) {
            VELOX_USER_FAIL("Task cancelled");
          }
          CancellationChecker cancellationChecker{cancellationToken};
          sortRunner.radixSort(
              prefixBufferStart,
              prefixBufferEnd,
              sortLayout_.radixKeyBytes,
              [&](char* lhs, char* rhs) {
                cancellationChecker.tick();
                return compare(lhs, rhs);
              },
              /*completeKey=*/true,
              [&] { cancellationChecker.tick(); });
        }
      } else {
        quickSort(compare);
      }
    }
  }

  // Output sorted row addresses.
  for (size_t i = 0; i < numRows; ++i) {
    checkCancellation(i);
    rows[i] = getRowAddrFromPrefixBuffer(prefixBuffer + i * entrySize);
  }
}

} // namespace facebook::velox::exec
