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

#include <folly/String.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {

std::string paimonChangelogProducerString(
    PaimonChangelogProducer changelogProducer) {
  switch (changelogProducer) {
    case PaimonChangelogProducer::kNone:
      return "none";
    case PaimonChangelogProducer::kInput:
      return "input";
    case PaimonChangelogProducer::kFullCompaction:
      return "full-compaction";
    case PaimonChangelogProducer::kLookup:
      return "lookup";
    default:
      VELOX_FAIL(
          "Unknown PaimonChangelogProducer: {}",
          static_cast<int>(changelogProducer));
  }
}

PaimonChangelogProducer paimonChangelogProducerFromString(
    std::string_view value) {
  std::string lower{value};
  folly::toLowerAscii(lower);
  for (auto changelogProducer :
       {PaimonChangelogProducer::kNone,
        PaimonChangelogProducer::kInput,
        PaimonChangelogProducer::kFullCompaction,
        PaimonChangelogProducer::kLookup}) {
    if (lower == paimonChangelogProducerString(changelogProducer)) {
      return changelogProducer;
    }
  }
  VELOX_USER_FAIL("Unknown Paimon changelog-producer: {}", value);
}

} // namespace facebook::velox::connector::paimon
