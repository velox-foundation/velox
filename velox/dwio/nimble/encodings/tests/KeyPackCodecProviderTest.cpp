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
#include "velox/dwio/nimble/encodings/KeyPackCodecRegistry.h"

#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"

namespace facebook::nimble::keypack {
namespace {

// A provider that codes nothing, to tell providers apart by address.
class FakeProvider : public KeyPackCodecProvider {
 public:
  std::shared_ptr<KeyPackCodecChoice> newCodecChoice() const override {
    return nullptr;
  }

  std::shared_ptr<KeyPackGroupChoice> newGroupChoice() const override {
    return nullptr;
  }

  std::shared_ptr<const KeyPackEncodeOptions> resolveOptions(
      const std::shared_ptr<KeyPackEncodeOptions>& options,
      const EncodingSelectionPolicyCreator& /*writerPolicyCreator*/)
      const override {
    return options;
  }

  std::string encode(
      const velox::ArrayVector& /*rows*/,
      const KeyPackEncodeOptions& /*options*/,
      velox::memory::MemoryPool& /*pool*/,
      KeyPackCodecChoice& /*choice*/) const override {
    return {};
  }

  std::string encodeIds(
      const velox::ArrayVector& /*rows*/,
      const KeyPackEncodeOptions& /*options*/,
      velox::memory::MemoryPool& /*pool*/,
      KeyPackCodecChoice& /*choice*/) const override {
    return {};
  }

  std::vector<std::string> encodeGroup(
      std::span<const velox::ArrayVector* const> /*keys*/,
      std::span<const std::string> /*keyNames*/,
      const KeyPackEncodeOptions& /*options*/,
      velox::memory::MemoryPool& /*pool*/,
      KeyPackGroupChoice& /*choice*/) const override {
    return {};
  }

  DecodedKeyPack decode(
      std::string_view /*data*/,
      const velox::TypePtr& /*type*/,
      velox::memory::MemoryPool& /*pool*/,
      const DecodedKeyPack* /*leader*/) const override {
    return {};
  }

  velox::VectorPtr decodeIds(
      std::string_view /*data*/,
      velox::memory::MemoryPool& /*pool*/) const override {
    return nullptr;
  }

  std::optional<std::string> leaderKey(
      std::string_view /*data*/) const override {
    return std::nullopt;
  }
};

TEST(KeyPackCodecProviderTest, builtInProvider) {
#ifndef DISABLE_META_INTERNAL_KEY_PACK
  ASSERT_NE(keyPackCodecProvider(), nullptr);
  EXPECT_EQ(&requireKeyPackCodecProvider("test"), keyPackCodecProvider());
#else
  EXPECT_EQ(keyPackCodecProvider(), nullptr);
#endif
}

TEST(KeyPackCodecProviderTest, refusesWithoutProvider) {
  const detail::ScopedKeyPackCodecProviderOverride noProvider{nullptr};
  EXPECT_EQ(keyPackCodecProvider(), nullptr);
  try {
    requireKeyPackCodecProvider("read KeyPack columns");
    FAIL() << "Expected an exception";
  } catch (const NimbleUserError& e) {
    EXPECT_EQ(e.errorCode(), "NOT_SUPPORTED");
    EXPECT_EQ(
        e.errorMessage(),
        "KeyPack codecs are not built into this binary, so it cannot read "
        "KeyPack columns.");
  }
}

TEST(KeyPackCodecProviderTest, overridesNestAndRestore) {
  const auto* builtIn = keyPackCodecProvider();
  const FakeProvider outer;
  const FakeProvider inner;
  {
    const detail::ScopedKeyPackCodecProviderOverride outerOverride{&outer};
    EXPECT_EQ(keyPackCodecProvider(), &outer);
    {
      const detail::ScopedKeyPackCodecProviderOverride noProvider{nullptr};
      EXPECT_EQ(keyPackCodecProvider(), nullptr);
      {
        const detail::ScopedKeyPackCodecProviderOverride innerOverride{&inner};
        EXPECT_EQ(&requireKeyPackCodecProvider("test"), &inner);
      }
      EXPECT_EQ(keyPackCodecProvider(), nullptr);
    }
    EXPECT_EQ(keyPackCodecProvider(), &outer);
  }
  EXPECT_EQ(keyPackCodecProvider(), builtIn);
}

} // namespace
} // namespace facebook::nimble::keypack
