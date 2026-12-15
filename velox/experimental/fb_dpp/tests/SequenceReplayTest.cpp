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

#include <fstream>

#include <folly/coro/BlockingWait.h>
#include <gtest/gtest.h>

#include "velox/common/testutil/TempFilePath.h"
#include "velox/experimental/fb_dpp/SequenceReplay.h"

namespace facebook::velox::fb_dpp {
namespace {

using datainfra::sequence::client::GetRequest;
using datainfra::sequence::client::ScanRequest;
using Rows = std::vector<std::pair<std::string, std::string>>;

ScanRequest scan(
    const std::string& start,
    const std::string& end,
    std::optional<int32_t> maxRows,
    bool reverse = true) {
  ScanRequest request(start, end, 0, std::nullopt);
  request.setMaxRows(maxRows);
  request.setReverse(reverse);
  return request;
}

Rows makeRows(int32_t n) {
  Rows rows;
  for (auto i = 0; i < n; ++i) {
    rows.emplace_back(fmt::format("k{}", i), fmt::format("value {}", i));
  }
  return rows;
}

class SequenceReplayTest : public testing::Test {
 protected:
  void SetUp() override {
    file_ = common::testutil::TempFilePath::create();
    std::ofstream out(file_->getPath(), std::ios::binary);
    out << LookupRecording::magic();
    // A full scan of 'a' at its limit of 5 rows.
    LookupRecording::write(
        out,
        {.isScan = true,
         .key = "a",
         .endKey = "a9",
         .maxRows = 5,
         .reverse = true,
         .rows = makeRows(5),
         .sequenceStorageId = "ss1"});
    // A scan of 'b' that ended before its limit.
    LookupRecording::write(
        out,
        {.isScan = true,
         .key = "b",
         .endKey = "b9",
         .maxRows = 4,
         .reverse = true,
         .rows = makeRows(2)});
    LookupRecording::write(
        out, {.isScan = false, .key = "g", .rows = {{"", "get value"}}});
  }

  std::shared_ptr<common::testutil::TempFilePath> file_;
};

TEST_F(SequenceReplayTest, findScan) {
  LookupRecording recording(file_->getPath());
  EXPECT_EQ(recording.numScans(), 2);
  EXPECT_EQ(recording.numGets(), 1);

  auto exact = recording.findScan(scan("a", "a9", 5));
  ASSERT_TRUE(exact.has_value());
  EXPECT_EQ(exact->rows, makeRows(5));
  EXPECT_EQ(exact->sequenceStorageId, "ss1");
  // A smaller limit gets the first rows of the recorded scan.
  EXPECT_EQ(recording.findScan(scan("a", "a9", 3))->rows, makeRows(3));
  // A larger limit than a full recorded scan may need rows it does not have.
  EXPECT_FALSE(recording.findScan(scan("a", "a9", 7)).has_value());
  // A recorded scan that ended early has all rows for any limit.
  EXPECT_EQ(recording.findScan(scan("b", "b9", 10))->rows, makeRows(2));
  EXPECT_FALSE(recording.findScan(scan("a", "a9", 5, false)).has_value());
  EXPECT_FALSE(recording.findScan(scan("a", "a8", 5)).has_value());
  EXPECT_EQ(recording.findGet("g")->rows, (Rows{{"", "get value"}}));
}

TEST_F(SequenceReplayTest, client) {
  auto stats = std::make_shared<ReplayStats>();
  ReplayLookupClient client(
      std::make_shared<LookupRecording>(file_->getPath()), stats);
  std::vector<ScanRequest> scans{scan("a", "a9", 2), scan("c", "c9", 2)};
  auto scanResults =
      folly::coro::blockingWait(client.multiScan(std::move(scans)));
  ASSERT_EQ(scanResults.size(), 2);
  EXPECT_EQ(scanResults[0].rows(), makeRows(2));
  EXPECT_TRUE(scanResults[1].rows().empty());
  EXPECT_EQ(stats->scans, 2);
  EXPECT_EQ(stats->scanMisses, 1);

  std::vector<GetRequest> gets{
      GetRequest("g", 0, std::nullopt), GetRequest("h", 0, std::nullopt)};
  auto getResults = folly::coro::blockingWait(client.multiGet(std::move(gets)));
  EXPECT_EQ(getResults[0].valueAsString(), "get value");
  EXPECT_TRUE(getResults[1].keyNotFound());
  EXPECT_EQ(stats->getMisses, 1);
}

} // namespace
} // namespace facebook::velox::fb_dpp
