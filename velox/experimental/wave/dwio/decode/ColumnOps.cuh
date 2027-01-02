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

/// Device side decoding of columns that does not depend on the file format:
/// the rank bitmap of null flags, the mapping of top level rows to column rows
/// through enclosing structs and arrays, the result writes of selective
/// decoding, and the element ranges of arrays and maps. A file format provides
/// accessors for its encodings and a format type for decodeColumn(). Must only
/// include headers that are registered for NVRTC (see jit/make_headers.sh).

#include "velox/experimental/wave/common/StringFunctions.h"
#include "velox/experimental/wave/common/StringView.h"
#include "velox/experimental/wave/dwio/decode/DecodeOps.cuh"

namespace facebook::velox::wave::detail {

/// Rows per entry in the rank counts of a RankBitmap.
constexpr int32_t kRankWindow = 256;

/// Layout of a bitmap with rank counts: an int32 count of set bits before
/// each kRankWindow rows, then the bitmap.
struct RankBitmap {
  __device__ RankBitmap(const char* aux, int32_t numRows)
      : counts(reinterpret_cast<const int32_t*>(aux)),
        bits(reinterpret_cast<const uint64_t*>(aux + countBytes(numRows))) {}

  static __host__ __device__ int32_t numWindows(int32_t numRows) {
    return (numRows + kRankWindow - 1) / kRankWindow;
  }

  static __host__ __device__ int32_t countBytes(int32_t numRows) {
    return roundUp(numWindows(numRows) * sizeof(int32_t), sizeof(uint64_t));
  }

  /// Size of the aux data for 'numRows' rows.
  static __host__ __device__ int32_t size(int32_t numRows) {
    return countBytes(numRows) + numWindows(numRows) * (kRankWindow / 8);
  }

  __device__ bool isSet(int32_t row) const {
    return (bits[row >> 6] >> (row & 63)) & 1;
  }

  /// Returns the number of set bits below 'row'.
  __device__ int32_t rank(int32_t row) const {
    int32_t result = counts[row / kRankWindow];
    for (auto word = (row / kRankWindow) * (kRankWindow / 64); word < row >> 6;
         ++word) {
      result += __popcll(bits[word]);
    }
    return result + __popcll(bits[row >> 6] & lowMask<uint64_t>(row & 63));
  }

  const int32_t* counts;
  const uint64_t* bits;
};

/// Returns a StringView of 'size' bytes at 'data'. Strings of up to 12 bytes
/// are inline. A longer string points to 'data', which must stay live. See
/// common/StringView.h.
inline __device__ StringView makeStringView(const char* data, int32_t size) {
  StringView result;
  result.init(data, size);
  return result;
}

/// Tests the filter of 'op' on the non-null 'value'.
template <typename R, WaveFilterKind kFilterKind>
struct ColumnFilter {
  static __device__ bool test(const GpuDecode* op, R value) {
    return testFilter<R, kFilterKind>(op, value);
  }
};

// Returns true if 'value' is in the range of 'filter'.
inline __device__ bool testBytesRange(
    const WaveFilterBase& filter,
    const StringView& value) {
  const auto* bounds =
      reinterpret_cast<const StringView*>(filter._.strings.table);
  if (!filter.lowerUnbounded) {
    const auto result = stringCompare(
        value,
        stringSetData(bounds, bounds[0]),
        static_cast<int32_t>(bounds[0].size()));
    if (result < 0 || (result == 0 && filter.lowerExclusive)) {
      return false;
    }
  }
  if (!filter.upperUnbounded) {
    const auto result = stringCompare(
        value,
        stringSetData(bounds, bounds[1]),
        static_cast<int32_t>(bounds[1].size()));
    if (result > 0 || (result == 0 && filter.upperExclusive)) {
      return false;
    }
  }
  return true;
}

/// Only the code of 'kFilterKind' is instantiated.
template <WaveFilterKind kFilterKind>
struct ColumnFilter<StringView, kFilterKind> {
  static __device__ bool test(const GpuDecode* op, StringView value) {
    if constexpr (kFilterKind == WaveFilterKind::kNull) {
      return false;
    } else if constexpr (
        kFilterKind == WaveFilterKind::kBytesRange ||
        kFilterKind == WaveFilterKind::kNegatedBytesRange) {
      return testBytesRange(op->filter, value) ==
          (kFilterKind == WaveFilterKind::kBytesRange);
    } else if constexpr (
        kFilterKind == WaveFilterKind::kBytesValues ||
        kFilterKind == WaveFilterKind::kNegatedBytesValues) {
      return stringSetContains(
                 reinterpret_cast<const StringView*>(
                     op->filter._.strings.table),
                 op->filter._.strings.size,
                 value) == (kFilterKind == WaveFilterKind::kBytesValues);
    } else {
      return true;
    }
  }
};

/// Returns the chunk of column row 'row'. The chunks of the op cover 'row'.
inline __device__ const ChunkDesc& findChunk(
    const ColumnAccess& column,
    int32_t row) {
  int32_t low = 0;
  int32_t high = column.numChunks - 1;
  while (low < high) {
    const int32_t middle = (low + high + 1) / 2;
    if (column.chunks[middle].firstRow <= row) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return column.chunks[low];
}

/// Maps a top level row to the row of the column through the nulls of the
/// enclosing structs. Returns false if an enclosing struct is null.
inline __device__ bool levelRow(const ColumnAccess& column, int32_t& row) {
  for (auto i = 0; i < column.numLevels; ++i) {
    RankBitmap nonNulls(column.levelAux[i], column.levelRows[i]);
    if (!nonNulls.isSet(row)) {
      return false;
    }
    row = nonNulls.rank(row);
  }
  return true;
}

/// Writes the value, null flag and row of a filter result or the value and
/// null flag of a non-filter result for the 'nthLoop'th kBlockSize rows of
/// the TB.
template <typename T, int32_t kBlockSize, bool kHasFilter, bool kHasResult>
__device__ void writeResult(
    const GpuDecode* op,
    T data,
    bool nonNull,
    int32_t row,
    bool pass,
    int32_t nthLoop) {
  const int32_t base = nthLoop * kBlockSize;
  auto resultIdx = base + threadIdx.x;
  if (kHasFilter) {
    resultIdx = exclusiveSum<int16_t, kBlockSize>(
        static_cast<int16_t>(pass),
        nullptr,
        reinterpret_cast<int16_t*>(op->temp));
    if (threadIdx.x == kBlockSize - 1) {
      op->blockStatus[nthLoop].numRows = resultIdx + pass;
      if (op->filterRowCount) {
        op->filterRowCount[nthLoop] = resultIdx + pass;
      }
    }
    resultIdx += base;
    if (pass) {
      op->resultRows[resultIdx] = row;
    }
  }
  // Without a filter, lanes after the last row have 'pass' false.
  if (pass && kHasResult) {
    reinterpret_cast<T*>(op->result)[resultIdx] = data;
    if (op->resultNulls) {
      op->resultNulls[resultIdx] = nonNull ? kNotNull : kNull;
    }
  }
}

/// Returns the top level row of the 'nthLoop'th kBlockSize rows of the TB for
/// this thread and sets 'valid' to false for a thread without a row. Dense
/// rows run from 'baseRow' to 'maxRow'. Sparse rows are the rows passing the
/// previous filter in 'rows', with the row counts in 'blockStatus'.
template <int32_t kBlockSize>
__device__ int32_t
opRow(const GpuDecode* op, bool sparse, int32_t nthLoop, bool& valid) {
  if (sparse) {
    valid = threadIdx.x < op->blockStatus[nthLoop].numRows;
    return valid ? op->rows[threadIdx.x + nthLoop * kBlockSize] : 0;
  }
  // Row numbers are int32_t.
  int32_t row;
  row = op->baseRow + nthLoop * kBlockSize + threadIdx.x;
  valid = row < op->maxRow;
  return row;
}

/// Selective decode of the values of a column. Each row is read from the
/// chunk that contains it. 'Format' provides
///   static Context context(const GpuDecode*)
///   template <typename R, typename... Accessors>
///   static bool read(int32_t shape, const Context&, int32_t root, int32_t
///   row, R& value)
///   template <typename R, WaveFilterKind, typename... Accessors>
///   static bool readFiltered(int32_t shape, const Context&, int32_t root,
///   int32_t row, const GpuDecode*, R& value, bool& nonNull)
/// where 'shape' selects the accessor of the chunk's encoding tree from
/// 'Accessors'. read() returns false for a null. readFiltered() returns true
/// if the row passes the filter.
template <
    typename Format,
    typename T,
    int32_t kBlockSize,
    WaveFilterKind kFilterKind,
    bool kHasResult,
    bool kSparse,
    typename... Accessors>
__device__ void decodeColumn(GpuDecode* op) {
  constexpr bool kHasFilter = kFilterKind != WaveFilterKind::kAlwaysTrue;
  const auto& column = op->column();
  const auto context = Format::context(op);
  int32_t nthLoop = 0;
  do {
    bool valid;
    const int32_t row = opRow<kBlockSize>(op, kSparse, nthLoop, valid);
    T data{};
    bool pass = false;
    bool nonNull = true;
    int32_t columnRow =
        valid && column.elementRows ? column.elementRows[row] : row;
    if (valid && !levelRow(column, columnRow)) {
      // An enclosing struct is null.
      valid = false;
      nonNull = false;
      pass = kHasFilter ? op->nullsAllowed : true;
    }
    if (valid) {
      const auto& chunk = findChunk(column, columnRow);
      if (kHasFilter) {
        pass = Format::template readFiltered<T, kFilterKind, Accessors...>(
            chunk.shape,
            context,
            chunk.root,
            columnRow - chunk.firstRow,
            op,
            data,
            nonNull);
      } else {
        nonNull = Format::template read<T, Accessors...>(
            chunk.shape, context, chunk.root, columnRow - chunk.firstRow, data);
        pass = true;
      }
    }
    writeResult<T, kBlockSize, kHasFilter, kHasResult>(
        op, data, nonNull, row, pass, nthLoop);
  } while (++nthLoop < op->numRowsPerThread);
  __syncthreads();
}

/// Tests IS NULL if 'kFilterKind' is kNull, else IS NOT NULL, of a struct.
/// The levels of the column are the enclosing nullable structs and the struct
/// itself if it has nulls. Writes the passing rows. See kStructNullFilter.
template <int32_t kBlockSize, WaveFilterKind kFilterKind, bool kSparse>
__device__ void filterStructNulls(GpuDecode* op) {
  static_assert(
      kFilterKind == WaveFilterKind::kNull ||
      kFilterKind == WaveFilterKind::kNotNull);
  const auto& column = op->column();
  int32_t nthLoop = 0;
  do {
    bool valid;
    const int32_t row = opRow<kBlockSize>(op, kSparse, nthLoop, valid);
    int32_t structRow = row;
    const bool nonNull = valid && levelRow(column, structRow);
    const bool pass =
        valid && nonNull == (kFilterKind == WaveFilterKind::kNotNull);
    writeResult<int8_t, kBlockSize, true, false>(
        op, 0, nonNull, row, pass, nthLoop);
  } while (++nthLoop < op->numRowsPerThread);
  __syncthreads();
}

/// Writes the null flags of a struct, from the nulls of the struct and of
/// the structs that enclose it, which are the levels of the column. The rows
/// are laid out as writeResult() lays out values without a filter. See
/// kStructNulls.
template <int32_t kBlockSize, bool kSparse>
__device__ void structNulls(GpuDecode* op) {
  const auto& column = op->column();
  int32_t nthLoop{0};
  do {
    bool valid;
    const int32_t row = opRow<kBlockSize>(op, kSparse, nthLoop, valid);
    int32_t structRow = row;
    if (valid && op->resultNulls) {
      op->resultNulls[nthLoop * kBlockSize + threadIdx.x] =
          levelRow(column, structRow) ? kNotNull : kNull;
    }
  } while (++nthLoop < op->numRowsPerThread);
  __syncthreads();
}

/// Sets bits [begin, end) of 'bits' to 'value'. Other threads may set bits in
/// the same words.
inline __device__ void
setBitRange(uint64_t* bits, int32_t begin, int32_t end, bool value) {
  while (begin < end) {
    const int32_t word = begin >> 6;
    const int32_t wordEnd = min(end, (word + 1) * 64);
    uint64_t mask =
        lowMask<uint64_t>(wordEnd - word * 64) & ~lowMask<uint64_t>(begin & 63);
    auto* address = reinterpret_cast<unsigned long long*>(&bits[word]);
    if (value) {
      atomicOr(address, mask);
    } else {
      atomicAnd(address, ~mask);
    }
    begin = wordEnd;
  }
}

/// Sets bits [first, first + numRows) of 'bits' from 'value' for the words
/// of the range, one word per thread. 'value(lo)' returns 64 bits starting at
/// row 'lo' of the range. Other words of 'bits' are not changed.
template <int32_t kBlockSize, typename Value>
__device__ void
setBitsFrom(uint64_t* bits, int32_t first, int32_t numRows, Value value) {
  const int32_t end = first + numRows;
  for (int32_t word = (first >> 6) + threadIdx.x; word < (end + 63) >> 6;
       word += kBlockSize) {
    const int32_t lo = max(first, word * 64);
    const int32_t hi = min(end, word * 64 + 64);
    const int32_t shift = lo - word * 64;
    const uint64_t mask = lowMask<uint64_t>(hi - lo) << shift;
    const uint64_t data = (value(lo - first) << shift) & mask;
    if (mask == ~0ULL) {
      bits[word] = data;
    } else {
      auto* address = reinterpret_cast<unsigned long long*>(&bits[word]);
      atomicAnd(address, ~mask);
      atomicOr(address, data);
    }
  }
}

/// Makes the count of set bits before each kRankWindow rows of a RankBitmap.
template <int32_t kBlockSize>
__device__ void rankCounts(
    int32_t numRows,
    const uint64_t* bits,
    int32_t* counts,
    int32_t* temp) {
  __shared__ int32_t total;
  constexpr int32_t kWords = kRankWindow / 64;
  const int32_t numWindows = RankBitmap::numWindows(numRows);
  int32_t start = 0;
  for (int32_t first = 0; first < numWindows; first += kBlockSize) {
    const auto window = first + threadIdx.x;
    int32_t count = 0;
    if (window < numWindows) {
      for (auto i = 0; i < kWords; ++i) {
        count += __popcll(bits[window * kWords + i]);
      }
    }
    const int32_t below =
        start + exclusiveSum<int32_t, kBlockSize>(count, &total, temp);
    if (window < numWindows) {
      counts[window] = below;
    }
    start += total;
    __syncthreads();
  }
}

/// Reads the element start, size and null flag of arrays or maps, or the
/// null flag of structs, for the rows of the op from the aux data made by the
/// prepare ops of the lengths or nulls column. For lengths, the aux data is
/// the start of the elements of each column row, the end of the last row,
/// then a null flag per row. For struct nulls, it is a RankBitmap of non-null
/// rows. An array with offsets also has the end of the elements of each row
/// at lengthsEndsOffset(). Top level rows are dense from 'baseRow' to 'maxRow'
/// or sparse after a filter. Rows below an array or map are dense and map to
/// column rows through 'elementRows'. Writes the total size of the TB's rows
/// to 'totals[nthBlock]'.
template <int32_t kBlockSize>
__device__ void nestedRows(GpuDecode* op) {
  const auto& column = op->column();
  const bool sparse = op->nullMode == NullMode::kSparseNonNull;
  auto* starts = reinterpret_cast<const int32_t*>(column.aux);
  auto* streamNulls =
      reinterpret_cast<const uint8_t*>(starts + column.streamRows + 1);
  auto* ends = reinterpret_cast<const int32_t*>(
      column.aux + lengthsEndsOffset(column.streamRows));
  __shared__ int32_t loopTotal;
  int32_t tbTotal = 0;
  int32_t nthLoop = 0;
  do {
    bool valid;
    const int32_t row = opRow<kBlockSize>(op, sparse, nthLoop, valid);
    int32_t columnRow =
        valid && column.elementRows ? column.elementRows[row] : row;
    bool nonNull = valid && levelRow(column, columnRow);
    int32_t start = 0;
    int32_t size = 0;
    if (column.isStruct) {
      // A struct without a nulls stream in the stripe has no aux data and no
      // nulls of its own. Its vector has nulls if an enclosing struct has.
      if (nonNull && column.aux != nullptr) {
        RankBitmap nonNulls(column.aux, column.streamRows);
        nonNull = nonNulls.isSet(columnRow);
      }
    } else if (nonNull) {
      nonNull = streamNulls[columnRow] == kNotNull;
      start = starts[columnRow];
      size = (column.hasEnds ? ends[columnRow] : starts[columnRow + 1]) - start;
    }
    const auto resultIdx = nthLoop * kBlockSize + threadIdx.x;
    if (resultIdx < column.numResults) {
      if (!column.isStruct) {
        column.offsets[resultIdx] = start;
        column.sizes[resultIdx] = size;
      }
      if (op->resultNulls && valid) {
        op->resultNulls[resultIdx] = nonNull ? kNotNull : kNull;
      }
    }
    if (!column.isStruct) {
      inclusiveSum<int32_t, kBlockSize>(size, &loopTotal, op->temp);
      tbTotal += loopTotal;
      __syncthreads();
    }
  } while (++nthLoop < op->numRowsPerThread);
  if (!column.isStruct && threadIdx.x == 0) {
    column.totals[op->nthBlock] = tbTotal;
  }
  __syncthreads();
}

/// Writes the stripe row numbers of the rows of the TB. See
/// GpuDecode::GatherRows.
template <int32_t kBlockSize>
__device__ void gatherRows(GpuDecode* op) {
  const auto& gather = op->data.gatherRows;
  for (int32_t first = 0; first < gather.numRows; first += kBlockSize) {
    const int32_t nthLoop = first / kBlockSize;
    const auto idx = first + threadIdx.x;
    if (idx >= gather.numRows ||
        (gather.useBlockStatus &&
         threadIdx.x >= op->blockStatus[nthLoop].numRows)) {
      continue;
    }
    int32_t position = gather.position + idx;
    if (gather.indices != nullptr && gather.indices[nthLoop] != nullptr) {
      position = gather.indices[nthLoop][threadIdx.x];
    }
    gather.rows[idx] = gather.source != nullptr ? gather.source[position]
                                                : gather.firstRow + position;
  }
  __syncthreads();
}

inline __device__ int64_t mapKeyAt(const void* keys, int32_t width, int32_t i) {
  switch (width) {
    case 1:
      return reinterpret_cast<const int8_t*>(keys)[i];
    case 2:
      return reinterpret_cast<const int16_t*>(keys)[i];
    case 4:
      return reinterpret_cast<const int32_t*>(keys)[i];
    default:
      return reinterpret_cast<const int64_t*>(keys)[i];
  }
}

inline __device__ void copyValue(
    void* to,
    int32_t toIdx,
    const void* from,
    int32_t fromIdx,
    int32_t width) {
  switch (width) {
    case 1:
      reinterpret_cast<int8_t*>(to)[toIdx] =
          reinterpret_cast<const int8_t*>(from)[fromIdx];
      break;
    case 2:
      reinterpret_cast<int16_t*>(to)[toIdx] =
          reinterpret_cast<const int16_t*>(from)[fromIdx];
      break;
    case 4:
      reinterpret_cast<int32_t*>(to)[toIdx] =
          reinterpret_cast<const int32_t*>(from)[fromIdx];
      break;
    case 8:
      reinterpret_cast<int64_t*>(to)[toIdx] =
          reinterpret_cast<const int64_t*>(from)[fromIdx];
      break;
    default:
      for (int32_t i = 0; i < width; ++i) {
        reinterpret_cast<char*>(to)[toIdx * width + i] =
            reinterpret_cast<const char*>(from)[fromIdx * width + i];
      }
  }
}

/// Writes the field of one key of a map read as a struct. Each thread finds
/// the key in the elements of a row. A value that is an array or map is its
/// element range in the elements of the values.
template <int32_t kBlockSize>
__device__ void mapToStruct(GpuDecode* op) {
  const auto& map = op->data.mapToStruct;
  for (auto row = threadIdx.x; row < map.numRows; row += kBlockSize) {
    int32_t found = -1;
    if (map.mapNulls == nullptr || map.mapNulls[row] != kNull) {
      const int32_t begin = map.mapOffsets[row];
      const int32_t end = begin + map.mapSizes[row];
      for (int32_t i = begin; i < end; ++i) {
        if (mapKeyAt(map.keys, map.keyWidth, i) == map.key) {
          found = i;
          break;
        }
      }
    }
    const bool isNull = found < 0 ||
        (map.valueNulls != nullptr && map.valueNulls[found] == kNull);
    map.resultNulls[row] = isNull ? kNull : kNotNull;
    if (map.valueWidth == 0) {
      map.resultOffsets[row] = isNull ? 0 : map.valueOffsets[found];
      map.resultSizes[row] = isNull ? 0 : map.valueSizes[found];
    } else if (!isNull) {
      copyValue(map.result, row, map.values, found, map.valueWidth);
    }
  }
  __syncthreads();
}

/// Makes the null rows of a vector not null with the default of its type.
template <int32_t kBlockSize>
__device__ void padNulls(GpuDecode* op) {
  const auto& pad = op->data.padNulls;
  for (auto row = threadIdx.x; row < pad.numRows; row += kBlockSize) {
    if (pad.nulls[row] != kNull) {
      continue;
    }
    pad.nulls[row] = kNotNull;
    if (pad.valueWidth == 0) {
      pad.offsets[row] = 0;
      pad.sizes[row] = 0;
    } else {
      auto* bytes = reinterpret_cast<char*>(pad.values) +
          static_cast<int64_t>(row) * pad.valueWidth;
      for (int32_t i = 0; i < pad.valueWidth; ++i) {
        bytes[i] = 0;
      }
    }
  }
  __syncthreads();
}

// Returns the integer map key 'index' of 'width' bytes.
inline __device__ int64_t
mapKeyAt(const char* keys, int32_t width, int32_t index) {
  switch (width) {
    case 1:
      return reinterpret_cast<const int8_t*>(keys)[index];
    case 2:
      return reinterpret_cast<const int16_t*>(keys)[index];
    case 4:
      return reinterpret_cast<const int32_t*>(keys)[index];
    default:
      return reinterpret_cast<const int64_t*>(keys)[index];
  }
}

// Returns true if the integer 'key' passes the filter of 'op'.
inline __device__ bool testMapKey(const GpuDecode* op, int64_t key) {
  switch (op->filterKind) {
    case WaveFilterKind::kBigintRange:
      return testFilter<int64_t, WaveFilterKind::kBigintRange>(op, key);
    case WaveFilterKind::kNegatedBigintRange:
      return testFilter<int64_t, WaveFilterKind::kNegatedBigintRange>(op, key);
    case WaveFilterKind::kBigintBitmap:
      return testFilter<int64_t, WaveFilterKind::kBigintBitmap>(op, key);
    case WaveFilterKind::kNegatedBigintBitmap:
      return testFilter<int64_t, WaveFilterKind::kNegatedBigintBitmap>(op, key);
    case WaveFilterKind::kBigintHash:
      return testFilter<int64_t, WaveFilterKind::kBigintHash>(op, key);
    case WaveFilterKind::kNegatedBigintHash:
      return testFilter<int64_t, WaveFilterKind::kNegatedBigintHash>(op, key);
    default:
      return true;
  }
}

/// Counts the entries of each map row whose keys pass the filter of 'op'.
template <int32_t kBlockSize>
__device__ void filterMapKeys(GpuDecode* op) {
  const auto& filter = op->data.filterMapKeys;
  __shared__ int32_t total;
  if (threadIdx.x == 0) {
    total = 0;
  }
  __syncthreads();
  int32_t threadTotal = 0;
  for (auto row = threadIdx.x; row < filter.numRows; row += kBlockSize) {
    const int32_t begin = filter.offsets[row];
    const int32_t end = begin + filter.sizes[row];
    int32_t kept = 0;
    for (int32_t i = begin; i < end; ++i) {
      kept += testMapKey(op, mapKeyAt(filter.keys, filter.keyWidth, i));
    }
    filter.keptSizes[row] = kept;
    threadTotal += kept;
  }
  atomicAdd(&total, threadTotal);
  __syncthreads();
  if (threadIdx.x == 0) {
    *filter.total = total;
  }
}

/// Writes the passing keys of the map rows of 'op' and the element stream
/// rows of their values from 'base' and sets the offsets and sizes of the
/// rows to their place.
template <int32_t kBlockSize>
__device__ void compactMapKeys(GpuDecode* op) {
  const auto& filter = op->data.filterMapKeys;
  __shared__ int32_t loopTotal;
  int32_t base = filter.base;
  for (int32_t first = 0; first < filter.numRows; first += kBlockSize) {
    const auto idx = first + static_cast<int32_t>(threadIdx.x);
    const int32_t kept = idx < filter.numRows ? filter.keptSizes[idx] : 0;
    const int32_t offset =
        exclusiveSum<int32_t, kBlockSize>(kept, &loopTotal, op->temp);
    if (idx < filter.numRows) {
      const int32_t begin = filter.offsets[idx];
      const int32_t end = begin + filter.sizes[idx];
      int32_t fill = base + offset;
      filter.offsets[idx] = fill;
      filter.sizes[idx] = kept;
      for (int32_t i = begin; i < end; ++i) {
        if (!testMapKey(op, mapKeyAt(filter.keys, filter.keyWidth, i))) {
          continue;
        }
        memcpy(
            filter.newKeys + static_cast<int64_t>(fill) * filter.keyWidth,
            filter.keys + static_cast<int64_t>(i) * filter.keyWidth,
            filter.keyWidth);
        filter.newRows[fill] = filter.rows[i];
        ++fill;
      }
    }
    __syncthreads();
    base += loopTotal;
    __syncthreads();
  }
}

/// Replaces the element starts in 'offsets' with offsets in the element
/// vector from 'base' and writes the element column row of each element.
/// The threads of the TB write consecutive elements, each finding its array
/// by binary search in the ends of the arrays of the kBlockSize rows.
template <int32_t kBlockSize>
__device__ void expandLengths(GpuDecode* op) {
  const auto& expand = op->data.expandLengths;
  __shared__ int32_t loopTotal;
  // The end of the elements of each row of the loop, from the loop's first
  // element, and the element stream row of its first element.
  __shared__ int32_t ends[kBlockSize];
  __shared__ int32_t starts[kBlockSize];
  int32_t base = expand.base;
  for (int32_t first = 0; first < expand.numRows; first += kBlockSize) {
    const auto idx = first + threadIdx.x;
    const int32_t size = idx < expand.numRows ? expand.sizes[idx] : 0;
    const int32_t offset =
        exclusiveSum<int32_t, kBlockSize>(size, &loopTotal, op->temp);
    int32_t start = 0;
    if (idx < expand.numRows) {
      start = expand.offsets[idx];
      expand.offsets[idx] = base + offset;
    }
    ends[threadIdx.x] = offset + size;
    starts[threadIdx.x] = start;
    __syncthreads();
    const int32_t total = loopTotal;
    for (int32_t element = static_cast<int32_t>(threadIdx.x); element < total;
         element += kBlockSize) {
      // The first row whose end is after 'element'. Rows with no elements
      // have the end of the row before them and are skipped.
      int32_t low = 0;
      int32_t high = kBlockSize - 1;
      while (low < high) {
        const int32_t middle = (low + high) / 2;
        if (ends[middle] > element) {
          high = middle;
        } else {
          low = middle + 1;
        }
      }
      const int32_t rowFirst = low == 0 ? 0 : ends[low - 1];
      expand.rows[base + element] = starts[low] + element - rowFirst;
    }
    base += total;
    __syncthreads();
  }
}

} // namespace facebook::velox::wave::detail
