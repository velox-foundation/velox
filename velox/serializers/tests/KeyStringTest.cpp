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

#include "velox/serializers/KeyString.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"

namespace facebook::velox::serializer::test {
namespace {

using namespace std::string_literals;

// Returns 'value' as KeyString encodes it, and checks its size.
std::string encode(std::string_view value, bool descending) {
  std::string encoded(KeyString::encodedSize(value), '\0');
  EXPECT_EQ(
      KeyString::encode(value, descending, encoded.data()),
      encoded.data() + encoded.size());
  return encoded;
}

// Encodes 'value' one byte at a time, as the format describes it.
std::string expectedEncoding(std::string_view value, bool descending) {
  std::string encoded;
  for (const char byte : value) {
    if (byte == '\0' || byte == '\1') {
      encoded.push_back('\1');
    }
    encoded.push_back(byte);
  }
  encoded.push_back('\0');
  if (descending) {
    for (auto& byte : encoded) {
      byte = static_cast<char>(~byte);
    }
  }
  return encoded;
}

class KeyStringTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Checks the encoding of 'value', and that decoding it between other bytes of
  // a key returns it.
  void checkRoundTrip(std::string_view value, bool descending) {
    const auto encoded = encode(value, descending);
    ASSERT_EQ(encoded, expectedEncoding(value, descending));

    const auto prefix = "\1\0\7"s;
    const auto key = prefix + encoded + "\0\1\xff"s;
    size_t offset{prefix.size()};
    BufferPtr buffer;
    const auto decoded =
        KeyString::decode(key, descending, pool_.get(), offset, buffer);
    ASSERT_EQ(decoded, value);
    ASSERT_EQ(offset, prefix.size() + encoded.size());

    // Only a string that the key does not hold as it is takes a buffer.
    const bool storedAsIs = !descending && encoded.size() == value.size() + 1;
    ASSERT_EQ(buffer == nullptr, storedAsIs);
    ASSERT_EQ(
        decoded.data(),
        (storedAsIs ? key.data() : buffer->as<char>()) + prefix.size());
  }

  const std::shared_ptr<memory::MemoryPool> pool_{
      memory::memoryManager()->addLeafPool()};
};

TEST_F(KeyStringTest, format) {
  EXPECT_EQ(encode("a\0b"s, /*descending=*/false), "\x61\x01\x00\x62\x00"s);
  EXPECT_EQ(encode("a\0b"s, /*descending=*/true), "\x9e\xfe\xff\x9d\xff"s);
  EXPECT_EQ(encode("\1"s, /*descending=*/false), "\x01\x01\x00"s);
  EXPECT_EQ(encode("\1"s, /*descending=*/true), "\xfe\xfe\xff"s);
  EXPECT_EQ(encode("", /*descending=*/false), "\x00"s);
  EXPECT_EQ(encode("", /*descending=*/true), "\xff"s);
}

// Strings are encoded and decoded in chunks of 8 bytes and of a SIMD batch, so
// covers every length around these sizes with an escaped byte at every
// position, and none.
TEST_F(KeyStringTest, roundTrip) {
  // The bytes next to the escaped ones and those with the high bit set.
  const auto otherBytes = "\x02\x7f\x80\x81\xfe\xff\x03 z"s;
  for (size_t length = 0; length <= 100; ++length) {
    std::string value;
    for (size_t i = 0; i < length; ++i) {
      value.push_back(otherBytes[i % otherBytes.size()]);
    }
    for (const bool descending : {false, true}) {
      SCOPED_TRACE(fmt::format("length {}, descending {}", length, descending));
      checkRoundTrip(value, descending);
      for (size_t position = 0; position < length; ++position) {
        SCOPED_TRACE(fmt::format("escaped byte at {}", position));
        for (const char escaped : {'\0', '\1'}) {
          auto escapedValue = value;
          escapedValue[position] = escaped;
          checkRoundTrip(escapedValue, descending);
        }
      }
      checkRoundTrip(std::string(length, '\0'), descending);
      checkRoundTrip(std::string(length, '\1'), descending);
    }
  }
}

// Strings sort in a key as they compare, whatever bytes follow them.
TEST_F(KeyStringTest, order) {
  const std::vector<std::string> values{
      ""s,
      "\0"s,
      "\0\0"s,
      "\0\1"s,
      "\1"s,
      "\1\0"s,
      "\2"s,
      "a"s,
      "a\0"s,
      "a\0b"s,
      "a\1"s,
      "a\2"s,
      "aa"s,
      "b"s,
      "\xff"s,
  };
  for (size_t i = 0; i < values.size(); ++i) {
    for (size_t j = i + 1; j < values.size(); ++j) {
      SCOPED_TRACE(fmt::format("{} and {}", i, j));
      EXPECT_LT(
          encode(values[i], /*descending=*/false) + "\xff"s,
          encode(values[j], /*descending=*/false) + "\0"s);
      EXPECT_GT(
          encode(values[i], /*descending=*/true) + "\0"s,
          encode(values[j], /*descending=*/true) + "\xff"s);
    }
  }
}

TEST_F(KeyStringTest, sharedBuffer) {
  const std::vector<std::string> values{"a\0b"s, "\1"s, ""s, "c\1"s};
  std::string key;
  for (const auto& value : values) {
    key += encode(value, /*descending=*/true);
  }

  size_t offset{0};
  BufferPtr buffer;
  std::vector<std::string_view> decoded;
  while (offset < key.size()) {
    decoded.push_back(
        KeyString::decode(
            key, /*descending=*/true, pool_.get(), offset, buffer));
  }
  EXPECT_EQ(std::vector<std::string>(decoded.begin(), decoded.end()), values);
}

// A buffer serves the keys that fit in it, and a longer key replaces it.
TEST_F(KeyStringTest, reusedBuffer) {
  BufferPtr buffer;
  const auto roundTrip = [&](const std::string& value) {
    const auto key = encode(value, /*descending=*/true);
    size_t offset{0};
    return std::string{KeyString::decode(
        key, /*descending=*/true, pool_.get(), offset, buffer)};
  };
  EXPECT_EQ(roundTrip("abc"), "abc");

  const auto* const firstBuffer = buffer.get();
  EXPECT_EQ(roundTrip("ab"), "ab");
  EXPECT_EQ(buffer.get(), firstBuffer);

  const std::string longValue(buffer->capacity(), 'a');
  EXPECT_EQ(roundTrip(longValue), longValue);
  EXPECT_GT(buffer->capacity(), longValue.size());
}

TEST_F(KeyStringTest, malformed) {
  const auto decode = [this](std::string_view key, bool descending) {
    size_t offset{0};
    BufferPtr buffer;
    KeyString::decode(key, descending, pool_.get(), offset, buffer);
  };
  VELOX_ASSERT_THROW(
      decode("", /*descending=*/false), "unexpected end of key at offset 0");
  VELOX_ASSERT_THROW(
      decode("a", /*descending=*/false), "unexpected end of key at offset 1");
  VELOX_ASSERT_THROW(
      decode(std::string(40, 'a'), /*descending=*/false),
      "unexpected end of key at offset 40");
  VELOX_ASSERT_THROW(
      decode("a\1"s, /*descending=*/false),
      "unexpected end of key at offset 2");
  VELOX_ASSERT_THROW(
      decode("a\1\0"s, /*descending=*/false),
      "unexpected end of key at offset 3");
  VELOX_ASSERT_THROW(
      decode("a\1\2\0"s, /*descending=*/false),
      "invalid escaped string byte 2 at offset 2");
  VELOX_ASSERT_THROW(
      decode("a\xfe\xfd\xff"s, /*descending=*/true),
      "invalid escaped string byte 2 at offset 2");
}

} // namespace
} // namespace facebook::velox::serializer::test
