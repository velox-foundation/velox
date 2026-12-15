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

#include "velox/experimental/fb_dpp/SequenceReplay.h"

#include <fcntl.h>
#include <unistd.h>

#include <fmt/format.h>

#include "datainfra/sequence/velox/SequenceStorageConnectorContext.h"
#include "velox/common/base/Exceptions.h"

namespace facebook::velox::fb_dpp {
namespace {

using datainfra::sequence::client::GetRequest;
using datainfra::sequence::client::GetResult;
using datainfra::sequence::client::LookupError;
using datainfra::sequence::client::ScanRequest;
using datainfra::sequence::client::ScanResult;

constexpr std::string_view kMagic{"SSREC01\n"};
constexpr uint8_t kGet = 1;
constexpr uint8_t kScan = 2;

std::string scanKey(std::string_view startKey, std::string_view endKey) {
  std::string key;
  key.reserve(startKey.size() + endKey.size() + 1);
  key.append(startKey);
  key.push_back('\0');
  key.append(endKey);
  return key;
}

// Sequential reader of a recording file with pread.
class Reader {
 public:
  Reader(int fd, int64_t offset) : fd_{fd}, offset_{offset} {}

  int64_t offset() const {
    return offset_;
  }

  // Returns false at the end of the file.
  bool tryByte(uint8_t& value) {
    return pread(fd_, &value, 1, offset_) == 1 && (++offset_, true);
  }

  uint8_t byte() {
    uint8_t value;
    VELOX_CHECK(tryByte(value), "Truncated lookup recording");
    return value;
  }

  uint64_t u64() {
    uint64_t value;
    readExact(&value, sizeof(value));
    return value;
  }

  std::string bytes() {
    std::string result(u64(), '\0');
    readExact(result.data(), result.size());
    return result;
  }

  void skipBytes() {
    offset_ += static_cast<int64_t>(u64());
  }

  std::optional<std::string> optionalBytes() {
    if (byte() == 0) {
      return std::nullopt;
    }
    return bytes();
  }

  void skipOptionalBytes() {
    if (byte() != 0) {
      skipBytes();
    }
  }

 private:
  void readExact(void* data, size_t size) {
    auto* out = static_cast<char*>(data);
    while (size > 0) {
      const auto n = pread(fd_, out, size, offset_);
      VELOX_CHECK_GT(n, 0, "Truncated lookup recording");
      out += n;
      size -= n;
      offset_ += n;
    }
  }

  const int fd_;
  int64_t offset_;
};

// The fields of a record up to its rows, which are the same for the index
// and for reading the record.
struct RecordHeader {
  bool isScan;
  std::string useCase;
  std::string key;
  std::string endKey;
  std::optional<int32_t> maxRows;
  bool reverse;
  uint8_t status;
  uint64_t numRows;
};

RecordHeader readHeader(Reader& reader, uint8_t kind) {
  RecordHeader header;
  header.isScan = kind == kScan;
  header.useCase = reader.bytes();
  header.key = reader.bytes();
  header.endKey = reader.bytes();
  reader.u64(); // shard id
  reader.skipOptionalBytes(); // partition
  reader.skipOptionalBytes(); // decoded key
  reader.skipOptionalBytes(); // decoded end key
  const bool hasMaxRows = reader.byte() == 1;
  const auto maxRows = static_cast<int32_t>(reader.u64());
  if (hasMaxRows) {
    header.maxRows = maxRows;
  }
  header.reverse = reader.byte() == 1;
  reader.byte(); // end exclusive
  header.status = reader.byte();
  reader.u64(); // error code
  reader.skipBytes(); // error message
  header.numRows = reader.u64();
  return header;
}

void putU64(std::ostream& out, uint64_t value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void putBytes(std::ostream& out, std::string_view bytes) {
  putU64(out, bytes.size());
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void putOptional(std::ostream& out, const std::optional<std::string>& bytes) {
  out.put(bytes.has_value() ? 1 : 0);
  if (bytes.has_value()) {
    putBytes(out, *bytes);
  }
}

// True if a recorded scan with 'recorded' limit that returned 'numRows' rows
// holds all rows of a scan with 'requested' limit.
bool coversLimit(
    std::optional<int32_t> recorded,
    int64_t numRows,
    std::optional<int32_t> requested) {
  if (!recorded.has_value()) {
    return true;
  }
  if (requested.has_value() && *requested <= *recorded) {
    return true;
  }
  // The recorded scan ended before its limit, so it has every row.
  return numRows < *recorded;
}

} // namespace

LookupRecording::LookupRecording(std::string path) : path_{std::move(path)} {
  fd_ = open(path_.c_str(), O_RDONLY);
  VELOX_CHECK_GE(fd_, 0, "Cannot open lookup recording {}", path_);
  std::string magic(kMagic.size(), '\0');
  VELOX_CHECK_EQ(
      pread(fd_, magic.data(), magic.size(), 0),
      static_cast<ssize_t>(magic.size()));
  VELOX_CHECK_EQ(magic, kMagic, "Not a lookup recording: {}", path_);
  Reader reader(fd_, static_cast<int64_t>(kMagic.size()));
  uint8_t kind;
  while (reader.tryByte(kind)) {
    VELOX_CHECK(kind == kGet || kind == kScan, "Bad record kind in {}", path_);
    const auto offset = reader.offset() - 1;
    auto header = readHeader(reader, kind);
    for (uint64_t i = 0; i < header.numRows; ++i) {
      reader.skipBytes();
      reader.skipBytes();
    }
    reader.skipOptionalBytes(); // storage id
    reader.byte();
    reader.u64(); // schema id
    const Entry entry{
        offset,
        header.maxRows,
        header.reverse,
        static_cast<int64_t>(header.numRows)};
    if (header.isScan) {
      scans_[scanKey(header.key, header.endKey)].push_back(entry);
      ++numScans_;
    } else {
      gets_.emplace(header.key, entry);
      ++numGets_;
    }
  }
}

LookupRecording::~LookupRecording() {
  if (fd_ >= 0) {
    close(fd_);
  }
}

std::string_view LookupRecording::magic() {
  return kMagic;
}

RecordedRequest LookupRecording::read(int64_t offset) const {
  Reader reader(fd_, offset);
  auto header = readHeader(reader, reader.byte());
  RecordedRequest request{
      .isScan = header.isScan,
      .useCase = std::move(header.useCase),
      .key = std::move(header.key),
      .endKey = std::move(header.endKey),
      .maxRows = header.maxRows,
      .reverse = header.reverse,
      .status = header.status};
  request.rows.reserve(header.numRows);
  for (uint64_t i = 0; i < header.numRows; ++i) {
    auto rowKey = reader.bytes();
    request.rows.emplace_back(std::move(rowKey), reader.bytes());
  }
  request.sequenceStorageId = reader.optionalBytes();
  const bool hasSchemaId = reader.byte() == 1;
  const auto schemaId = static_cast<int64_t>(reader.u64());
  if (hasSchemaId) {
    request.schemaId = schemaId;
  }
  return request;
}

std::optional<RecordedRequest> LookupRecording::findScan(
    const ScanRequest& request) const {
  auto it = scans_.find(scanKey(request.startKey(), request.endKey()));
  if (it == scans_.end()) {
    return std::nullopt;
  }
  for (const auto& entry : it->second) {
    if (entry.reverse != request.reverse() ||
        !coversLimit(entry.maxRows, entry.numRows, request.maxRows())) {
      continue;
    }
    auto recorded = read(entry.offset);
    if (request.maxRows().has_value() &&
        recorded.rows.size() > *request.maxRows()) {
      recorded.rows.resize(*request.maxRows());
    }
    return recorded;
  }
  return std::nullopt;
}

std::optional<RecordedRequest> LookupRecording::findGet(
    const std::string& key) const {
  auto it = gets_.find(key);
  if (it == gets_.end()) {
    return std::nullopt;
  }
  return read(it->second.offset);
}

void LookupRecording::write(std::ostream& out, const RecordedRequest& request) {
  out.put(static_cast<char>(request.isScan ? kScan : kGet));
  putBytes(out, request.useCase);
  putBytes(out, request.key);
  putBytes(out, request.endKey);
  putU64(out, 0);
  putOptional(out, std::nullopt);
  putOptional(out, std::nullopt);
  putOptional(out, std::nullopt);
  out.put(request.maxRows.has_value() ? 1 : 0);
  putU64(out, static_cast<uint64_t>(request.maxRows.value_or(0)));
  out.put(request.reverse ? 1 : 0);
  out.put(0);
  out.put(static_cast<char>(request.status));
  putU64(out, 0);
  putBytes(out, "");
  putU64(out, request.rows.size());
  for (const auto& [rowKey, value] : request.rows) {
    putBytes(out, rowKey);
    putBytes(out, value);
  }
  putOptional(out, request.sequenceStorageId);
  out.put(request.schemaId.has_value() ? 1 : 0);
  putU64(out, static_cast<uint64_t>(request.schemaId.value_or(0)));
}

ReplayLookupClient::ReplayLookupClient(
    std::shared_ptr<const LookupRecording> recording,
    std::shared_ptr<ReplayStats> stats)
    : recording_{std::move(recording)}, stats_{std::move(stats)} {}

folly::coro::Task<std::vector<GetResult>> ReplayLookupClient::multiGet(
    std::vector<GetRequest> requests) {
  std::vector<GetResult> results;
  results.reserve(requests.size());
  for (auto& request : requests) {
    ++stats_->gets;
    auto recorded = recording_->findGet(request.key());
    if (!recorded.has_value() || recorded->status == 2) {
      if (!recorded.has_value()) {
        ++stats_->getMisses;
      }
      results.emplace_back(
          std::move(request),
          LookupError(LookupError::Code::kKeyNotFound, "not recorded"));
      continue;
    }
    if (recorded->status != 0 || recorded->rows.empty()) {
      results.emplace_back(
          std::move(request),
          LookupError(LookupError::Code::kUnknown, "recorded error"));
      continue;
    }
    auto& result = results.emplace_back(
        std::move(request), std::move(recorded->rows[0].second));
    if (recorded->sequenceStorageId.has_value()) {
      result.setSequenceStorageId(*recorded->sequenceStorageId);
    }
    if (recorded->schemaId.has_value()) {
      result.setSchemaId(*recorded->schemaId);
    }
  }
  co_return results;
}

folly::coro::Task<std::vector<ScanResult>> ReplayLookupClient::multiScan(
    std::vector<ScanRequest> requests) {
  std::vector<ScanResult> results;
  results.reserve(requests.size());
  for (auto& request : requests) {
    ++stats_->scans;
    auto recorded = recording_->findScan(request);
    if (!recorded.has_value()) {
      ++stats_->scanMisses;
      results.emplace_back(
          std::move(request),
          std::vector<std::pair<std::string, std::string>>{});
      continue;
    }
    if (recorded->status == 1) {
      results.emplace_back(
          std::move(request),
          LookupError(LookupError::Code::kUnknown, "recorded error"));
      continue;
    }
    auto& result =
        results.emplace_back(std::move(request), std::move(recorded->rows));
    if (recorded->sequenceStorageId.has_value()) {
      result.setSequenceStorageId(*recorded->sequenceStorageId);
    }
    if (recorded->schemaId.has_value()) {
      result.setSchemaId(*recorded->schemaId);
    }
  }
  co_return results;
}

std::shared_ptr<ReplayStats> installSequenceReplay(
    std::shared_ptr<const LookupRecording> recording) {
  auto stats = std::make_shared<ReplayStats>();
  datainfra::sequence::velox_integration::getSequenceStorageConnectorContext()
      ->setLookupClientFactory(
          [recording,
           stats](const datainfra::joiner::config::SequenceStorageConfig&) {
            return std::make_shared<ReplayLookupClient>(recording, stats);
          });
  return stats;
}

} // namespace facebook::velox::fb_dpp
