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

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <folly/container/F14Map.h>

#include "datainfra/sequence/client/api/ILookupClient.h" // @manual=//datainfra/sequence/client:lookup_client_api

namespace facebook::velox::fb_dpp {

/// One request with its result as recorded from Sequence Storage.
struct RecordedRequest {
  bool isScan{false};
  std::string useCase;
  // Get key or scan start key.
  std::string key;
  // Scan end key, empty for gets.
  std::string endKey;
  std::optional<int32_t> maxRows;
  bool reverse{false};
  // 0 ok, 1 error, 2 key not found.
  uint8_t status{0};
  // Row keys and values, in the order of the result.
  std::vector<std::pair<std::string, std::string>> rows;
  std::optional<std::string> sequenceStorageId;
  std::optional<int64_t> schemaId;
};

/// The Sequence Storage requests and results of a DPP run, recorded with
/// --sequence_storage_lookup_record_dir (lookups.bin). The constructor reads
/// the requests into an index. Row values stay in the file and are read when
/// a request is found. Thread-safe.
class LookupRecording {
 public:
  explicit LookupRecording(std::string path);

  ~LookupRecording();

  /// Returns the scan of 'request': the recorded scan with the same keys and
  /// direction, cut to the row limit of 'request' if the recorded one had a
  /// larger limit. nullopt if there is none, or if it may have stopped short
  /// of the requested rows.
  std::optional<RecordedRequest> findScan(
      const datainfra::sequence::client::ScanRequest& request) const;

  std::optional<RecordedRequest> findGet(const std::string& key) const;

  int64_t numScans() const {
    return numScans_;
  }

  int64_t numGets() const {
    return numGets_;
  }

  /// Writes 'request' in the recording format. For tests.
  static void write(std::ostream& out, const RecordedRequest& request);

  /// The header of a recording.
  static std::string_view magic();

 private:
  struct Entry {
    // Offset of the record.
    int64_t offset;
    std::optional<int32_t> maxRows;
    bool reverse;
    int64_t numRows;
  };

  RecordedRequest read(int64_t offset) const;

  const std::string path_;
  int fd_{-1};
  // Scans by start key + 0 + end key.
  folly::F14FastMap<std::string, std::vector<Entry>> scans_;
  folly::F14FastMap<std::string, Entry> gets_;
  int64_t numScans_{0};
  int64_t numGets_{0};
};

/// Counts of the requests served by replay clients.
struct ReplayStats {
  std::atomic<int64_t> scans{0};
  std::atomic<int64_t> scanMisses{0};
  std::atomic<int64_t> gets{0};
  std::atomic<int64_t> getMisses{0};
};

/// A Sequence Storage lookup client that answers from a recording. A request
/// that is not in it gets no rows, and is counted in 'stats'.
class ReplayLookupClient : public datainfra::sequence::client::ILookupClient {
 public:
  ReplayLookupClient(
      std::shared_ptr<const LookupRecording> recording,
      std::shared_ptr<ReplayStats> stats);

  void setServerPushdown(const PushdownConfig& /*pushdown*/) override {}

  folly::coro::Task<std::vector<datainfra::sequence::client::GetResult>>
  multiGet(
      std::vector<datainfra::sequence::client::GetRequest> requests) override;

  folly::coro::Task<std::vector<datainfra::sequence::client::ScanResult>>
  multiScan(
      std::vector<datainfra::sequence::client::ScanRequest> requests) override;

  std::string info() const override {
    return "ReplayLookupClient";
  }

  std::string clientType() const override {
    return "replay";
  }

 private:
  const std::shared_ptr<const LookupRecording> recording_;
  const std::shared_ptr<ReplayStats> stats_;
};

/// Makes every Sequence Storage client of the DPP functions and connectors
/// in this process answer from 'recording'. Call before running a plan.
/// Returns the counts of served requests.
std::shared_ptr<ReplayStats> installSequenceReplay(
    std::shared_ptr<const LookupRecording> recording);

} // namespace facebook::velox::fb_dpp
