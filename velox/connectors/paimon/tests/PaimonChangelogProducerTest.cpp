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
#include "velox/connectors/paimon/PaimonChangelogProducer.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

using namespace facebook::velox::connector::paimon;
using namespace facebook::velox;

TEST(PaimonChangelogProducerTest, changelogProducerString) {
  EXPECT_EQ(
      paimonChangelogProducerString(PaimonChangelogProducer::kNone), "none");
  EXPECT_EQ(
      paimonChangelogProducerString(PaimonChangelogProducer::kInput), "input");
  EXPECT_EQ(
      paimonChangelogProducerString(PaimonChangelogProducer::kFullCompaction),
      "full-compaction");
  EXPECT_EQ(
      paimonChangelogProducerString(PaimonChangelogProducer::kLookup),
      "lookup");
  EXPECT_EQ(
      fmt::format("{}", PaimonChangelogProducer::kFullCompaction),
      "full-compaction");
  VELOX_ASSERT_THROW(
      paimonChangelogProducerString(static_cast<PaimonChangelogProducer>(10)),
      "Unknown PaimonChangelogProducer: 10");
}

TEST(PaimonChangelogProducerTest, changelogProducerFromString) {
  for (auto changelogProducer :
       {PaimonChangelogProducer::kNone,
        PaimonChangelogProducer::kInput,
        PaimonChangelogProducer::kFullCompaction,
        PaimonChangelogProducer::kLookup}) {
    SCOPED_TRACE(paimonChangelogProducerString(changelogProducer));
    EXPECT_EQ(
        paimonChangelogProducerFromString(
            paimonChangelogProducerString(changelogProducer)),
        changelogProducer);
  }
  // Ignores capitalization.
  EXPECT_EQ(
      paimonChangelogProducerFromString("Full-Compaction"),
      PaimonChangelogProducer::kFullCompaction);
  EXPECT_EQ(
      paimonChangelogProducerFromString("LOOKUP"),
      PaimonChangelogProducer::kLookup);
  VELOX_ASSERT_USER_THROW(
      paimonChangelogProducerFromString("full_compaction"),
      "Unknown Paimon changelog-producer: full_compaction");
  VELOX_ASSERT_USER_THROW(
      paimonChangelogProducerFromString(""),
      "Unknown Paimon changelog-producer: ");
}
