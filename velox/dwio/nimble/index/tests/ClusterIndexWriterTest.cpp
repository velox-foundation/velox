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
#include <fmt/ranges.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <array>
#include <limits>

#include "velox/buffer/Buffer.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/PrefixEncoding.h"
#include "velox/dwio/nimble/index/ClusterIndex.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/index/ClusterIndexFactory.h"
#include "velox/dwio/nimble/index/IndexConfig.h"
#include "velox/dwio/nimble/index/IndexKeyEncoder.h"
#include "velox/dwio/nimble/index/KeyChunkDecoder.h"
#include "velox/dwio/nimble/index/KeyComparator.h"
#include "velox/dwio/nimble/index/SortOrder.h"
#include "velox/dwio/nimble/index/TrieClusterIndex.h"
#include "velox/dwio/nimble/index/TrieClusterIndexFactory.h"
#include "velox/dwio/nimble/index/TrieClusterIndexWriter.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"
#include "velox/dwio/nimble/index/tests/ClusterIndexTestUtils.h"
#include "velox/dwio/nimble/tablet/BlockCache.h"
#include "velox/dwio/nimble/tablet/MetadataInput.h"
#include "velox/serializers/KeyEncoder.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble::index::test {
namespace {

velox::BufferPtr toBufferPtr(
    std::string_view data,
    velox::memory::MemoryPool* pool) {
  auto buffer = velox::AlignedBuffer::allocate<char>(data.size(), pool);
  std::memcpy(buffer->asMutable<char>(), data.data(), data.size());
  return buffer;
}

// Orders keys in reverse bytewise order.
class ReverseKeyComparator final : public KeyComparator {
 public:
  int compare(std::string_view lhs, std::string_view rhs) const override {
    return rhs.compare(lhs);
  }
};

// A trie key codec whose keys are the levels big-endian at their
// widths with every bit inverted, so they sort in reverse bytewise order, which
// its comparator gives. It takes only complete keys.
class InvertedKeyCodec final : public TrieKeyCodec {
 public:
  size_t keySize(std::span<const uint8_t> levelWidths) const override {
    size_t bytes{0};
    for (const auto width : levelWidths) {
      bytes += width;
    }
    return bytes;
  }

  void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths,
      char* key) const override {
    for (size_t level = 0; level < levels.size(); ++level) {
      for (int byte = levelWidths[level] - 1; byte >= 0; --byte) {
        *key++ = static_cast<char>(~(levels[level] >> (8 * byte)));
      }
    }
  }

  bool parseKey(
      std::string_view target,
      std::span<const uint8_t> levelWidths,
      std::span<uint64_t> levels) const override {
    size_t offset{0};
    for (size_t level = 0; level < levelWidths.size(); ++level) {
      const auto width = levelWidths[level];
      NIMBLE_CHECK_LE(offset + width, target.size());
      uint64_t value{0};
      for (size_t byte = 0; byte < width; ++byte) {
        value = (value << 8) | static_cast<uint8_t>(~target[offset + byte]);
      }
      levels[level] = value;
      offset += width;
    }
    NIMBLE_CHECK_EQ(offset, target.size());
    return false;
  }

  const KeyComparator* keyComparator() const override {
    return &comparator_;
  }

 private:
  const ReverseKeyComparator comparator_;
};

class ClusterIndexWriterTest : public testing::Test,
                               public velox::test::VectorTestBase {
 public:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

 protected:
  static constexpr std::string_view kCol0{"col0"};
  static constexpr std::string_view kCol1{"col1"};
  static constexpr std::string_view kCol2{"col2"};
  // Stream of each stripe that holds its key chunks in the Stripe layout.
  static constexpr uint32_t kKeyStreamId{5};

  static std::shared_ptr<const IndexConfig> buildIndexConfig(
      std::vector<std::string> columns,
      EncodingLayout encodingLayout =
          EncodingLayout{
              EncodingType::Prefix,
              {},
              CompressionType::Uncompressed},
      std::vector<SortOrder> sortOrders = {},
      bool enforceKeyOrder = false,
      bool noDuplicateKey = false,
      uint64_t maxRowsPerKeyChunk = 10'000,
      CompressionType keyChunkCompressionType = CompressionType::Uncompressed) {
    auto builder = ClusterIndexConfigBuilder{}
                       .withKeyColumns(std::move(columns))
                       .withEncodingLayout(std::move(encodingLayout))
                       .withSortOrders(std::move(sortOrders))
                       .withEnforceKeyOrder(enforceKeyOrder)
                       .withMaxRowsPerKeyChunk(maxRowsPerKeyChunk)
                       .withKeyChunkCompressionType(keyChunkCompressionType);
    if (noDuplicateKey) {
      builder.withNoDuplicateKey(true);
    }
    return builder.build();
  }

  static std::shared_ptr<const IndexConfig> buildTrieIndexConfig(
      std::vector<std::string> columns,
      std::vector<SortOrder> sortOrders,
      bool enforceKeyOrder,
      bool noDuplicateKey = false,
      uint64_t maxRowsPerKeyChunk = 10'000,
      CompressionType keyChunkCompressionType = CompressionType::Uncompressed) {
    auto builder = ClusterIndexConfigBuilder{kTrieClusterIndexName}
                       .withKeyColumns(std::move(columns))
                       .withSortOrders(std::move(sortOrders))
                       .withEnforceKeyOrder(enforceKeyOrder)
                       .withMaxRowsPerKeyChunk(maxRowsPerKeyChunk)
                       .withKeyChunkCompressionType(keyChunkCompressionType);
    if (noDuplicateKey) {
      builder.withNoDuplicateKey(true);
    }
    return builder.build();
  }

  static std::unique_ptr<IndexWriter> createWriter(
      const std::shared_ptr<const IndexConfig>& config,
      const velox::TypePtr& type,
      velox::memory::MemoryPool* pool,
      const ClusterIndexFactory::Options& options = {}) {
    return clusterIndexFactory(config->name)
        .createWriter(*config, type, pool, options);
  }

  void SetUp() override {
    type_ = velox::ROW(
        {{std::string(kCol0), velox::VARCHAR()},
         {std::string(kCol1), velox::INTEGER()},
         {std::string(kCol2), velox::VARCHAR()}});
  }

  static std::shared_ptr<const IndexConfig> indexConfig(
      EncodingType encodingType = EncodingType::Prefix) {
    EncodingLayout layout = encodingType == EncodingType::Prefix
        ? EncodingLayout{EncodingType::Prefix, {}, CompressionType::Zstd}
        : EncodingLayout{
              EncodingType::Trivial,
              {},
              CompressionType::Zstd,
              {EncodingLayout{
                  EncodingType::Trivial, {}, CompressionType::Uncompressed}}};
    return buildIndexConfig({std::string(kCol1)}, std::move(layout));
  }

  static std::shared_ptr<const IndexConfig> orderedIndexConfig(
      bool noDuplicateKey) {
    return buildIndexConfig(
        {std::string(kCol1)},
        EncodingLayout{
            EncodingType::Trivial,
            {},
            CompressionType::Uncompressed,
            {EncodingLayout{
                EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
        {},
        true,
        noDuplicateKey);
  }

  // Returns a batch of type_ whose index column holds 'keys'.
  velox::RowVectorPtr makeKeyBatch(const std::vector<int32_t>& keys) {
    const auto numRows = static_cast<velox::vector_size_t>(keys.size());
    return makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>(
             numRows, [](auto /*row*/) { return velox::StringView{"a"}; }),
         makeFlatVector<int32_t>(keys),
         makeFlatVector<velox::StringView>(
             numRows, [](auto /*row*/) { return velox::StringView{"b"}; })});
  }

  // Creates a writer of indexConfig() that stores its keys in the Stripe
  // layout, in stream kKeyStreamId of each stripe.
  std::unique_ptr<IndexWriter> createStripeKeyStreamWriter() {
    return createWriter(
        indexConfig(),
        type_,
        pool_.get(),
        {.keyStreamLayout = KeyStreamLayout::kStripe,
         .indexStreamIds = {kKeyStreamId}});
  }

  // The key stream and the metadata sections that a writer of an index wrote,
  // the root section last.
  struct WrittenIndex {
    std::string name;
    std::string keyStreamData;
    std::vector<std::string> metadata;
  };

  // Writes 'batches' with a cluster index of 'config' in one stripe group.
  WrittenIndex writeIndex(
      const std::shared_ptr<const IndexConfig>& config,
      const velox::RowTypePtr& type,
      const std::vector<velox::RowVectorPtr>& batches) {
    auto writer = createWriter(config, type, pool_.get());
    for (const auto& batch : batches) {
      writer->write(batch);
    }
    WrittenIndex written;
    const auto writeData =
        [&written](const std::vector<std::string_view>& segments)
        -> std::pair<uint64_t, uint32_t> {
      const auto offset = written.keyStreamData.size();
      for (const auto segment : segments) {
        written.keyStreamData.append(segment);
      }
      return {
          offset,
          static_cast<uint32_t>(written.keyStreamData.size() - offset),
      };
    };
    const auto createMetadata =
        [&written](std::string_view data) -> MetadataSection {
      written.metadata.emplace_back(data);
      return MetadataSection{
          static_cast<uint64_t>(written.keyStreamData.size()),
          static_cast<uint32_t>(data.size()),
          CompressionType::Uncompressed,
          static_cast<uint32_t>(data.size()),
      };
    };
    writer->finishStripeGroup(writeData, createMetadata);
    const auto descriptor = writer->close(writeData, createMetadata);
    NIMBLE_CHECK(descriptor.has_value());
    written.name = descriptor->name;
    return written;
  }

  // Opens the index that writeIndex() wrote. The options of the index stay in
  // ioOptions_ while the test runs.
  std::unique_ptr<ClusterIndexBase> openIndex(const WrittenIndex& written) {
    auto file = std::make_shared<velox::InMemoryReadFile>(
        written.keyStreamData + written.metadata.at(0));
    auto& ioOptions = *ioOptions_.emplace_back(
        std::make_unique<velox::io::ReaderOptions>(pool_.get()));
    ioOptions.setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
    ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
    return clusterIndexFactory(written.name)
        .createReader(
            Section{MetadataBuffer(toPinnedBuffer(
                MetadataBuffer::decompress(
                    toBufferPtr(written.metadata.back(), pool_.get()),
                    CompressionType::Uncompressed,
                    pool_.get())))},
            pool_.get(),
            IndexLookup::Options{.file = file, .ioOptions = &ioOptions});
  }

  velox::RowTypePtr type_;
  // The reader options of the indexes that openIndex() opened.
  std::vector<std::unique_ptr<velox::io::ReaderOptions>> ioOptions_;
};

TEST_F(ClusterIndexWriterTest, createWithValidConfig) {
  auto type = velox::ROW({{"col0", velox::INTEGER()}});
  for (auto compressionType :
       {CompressionType::Uncompressed,
        CompressionType::Zstd,
        CompressionType::MetaInternal}) {
    for (auto encodingType : {EncodingType::Prefix, EncodingType::Trivial}) {
      SCOPED_TRACE(
          fmt::format(
              "compressionType: {}, encodingType: {}",
              compressionType,
              toString(encodingType)));
      EncodingLayout layout = encodingType == EncodingType::Prefix
          ? EncodingLayout{EncodingType::Prefix, {}, compressionType}
          : EncodingLayout{
                EncodingType::Trivial,
                {},
                compressionType,
                {EncodingLayout{
                    EncodingType::Trivial, {}, CompressionType::Uncompressed}}};
      auto config = ClusterIndexConfigBuilder{}
                        .withKeyColumns({"col0"})
                        .withEncodingLayout(std::move(layout))
                        .build();
      auto writer = createWriter(config, type_, pool_.get());
      EXPECT_NE(writer, nullptr);
    }
  }

  auto trieConfig = buildTrieIndexConfig(
      {"col0"},
      {SortOrder{.ascending = true}},
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/false,
      /*maxRowsPerKeyChunk=*/10'000,
      CompressionType::Uncompressed);
  const auto trieWriter = createWriter(
      trieConfig, velox::ROW({{"col0", velox::BIGINT()}}), pool_.get());
  EXPECT_NE(
      dynamic_cast<const TrieClusterIndexWriter*>(trieWriter.get()), nullptr);
}

TEST_F(ClusterIndexWriterTest, createWithInvalidConfig) {
  auto type = velox::ROW({{"col0", velox::INTEGER()}});

  {
    SCOPED_TRACE("non-existent column");
    auto config =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"non_existent_col"})
            .withEncodingLayout(
                EncodingLayout{
                    EncodingType::Trivial, {}, CompressionType::Uncompressed})
            .build();
    VELOX_ASSERT_USER_THROW(
        createWriter(config, type, pool_.get()), "Field not found");
  }

  {
    SCOPED_TRACE("non-supported encoding");
    auto config = ClusterIndexConfigBuilder{}
                      .withKeyColumns({"col0"})
                      .withEncodingLayout(
                          EncodingLayout{
                              EncodingType::FixedBitWidth,
                              {},
                              CompressionType::Uncompressed})
                      .build();
    NIMBLE_ASSERT_THROW(
        createWriter(config, type, pool_.get()),
        "Unsupported flat key encoding");
  }

  {
    SCOPED_TRACE("non-supported key chunk compression");
    auto config =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"col0"})
            .withKeyChunkCompressionType(CompressionType::MetaInternal)
            .build();
    NIMBLE_ASSERT_THROW(
        createWriter(config, type, pool_.get()),
        "Index key chunk compression only supports Uncompressed, Zstd, or Lz4");
  }

  {
    SCOPED_TRACE("trie non-integral column");
    auto config = buildTrieIndexConfig(
        {"col0"},
        {SortOrder{.ascending = true}},
        /*enforceKeyOrder=*/true,
        /*noDuplicateKey=*/false,
        /*maxRowsPerKeyChunk=*/10'000,
        CompressionType::Uncompressed);
    NIMBLE_ASSERT_USER_THROW(
        createWriter(
            config, velox::ROW({{"col0", velox::DOUBLE()}}), pool_.get()),
        "Trie key column must be integral or a string: 'col0', type DOUBLE.");
  }

  {
    SCOPED_TRACE("trie without key order enforcement");
    auto config = buildTrieIndexConfig(
        {"col0"},
        {SortOrder{.ascending = true}},
        /*enforceKeyOrder=*/false,
        /*noDuplicateKey=*/false,
        /*maxRowsPerKeyChunk=*/10'000,
        CompressionType::Uncompressed);
    NIMBLE_ASSERT_USER_THROW(
        createWriter(
            config, velox::ROW({{"col0", velox::BIGINT()}}), pool_.get()),
        "Trie key chunks require enforceKeyOrder=true");
  }
}

TEST_F(ClusterIndexWriterTest, keyChunkCompressionProducesRequestedChunkCodec) {
  // Sorted VARCHAR keys sharing a long common prefix so the encoded key stream
  // is highly compressible and ChunkedStreamWriter emits the requested codec's
  // chunk header (it falls back to Uncompressed when compression would not
  // shrink the payload).
  constexpr int kNumRows = 4000;
  const std::string prefix(64, 'a');
  std::vector<std::string> col0Storage(kNumRows);
  std::vector<velox::StringView> col0(kNumRows);
  std::vector<int32_t> col1(kNumRows);
  std::vector<velox::StringView> col2(kNumRows);
  for (int i = 0; i < kNumRows; ++i) {
    col0Storage[i] = fmt::format("{}{:05d}", prefix, i);
    col0[i] = velox::StringView(col0Storage[i]);
    col1[i] = i;
    col2[i] = velox::StringView("v");
  }
  auto batch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>(col0),
       makeFlatVector<int32_t>(col1),
       makeFlatVector<velox::StringView>(col2)});

  // Decoded keys from the uncompressed run; every codec must decode to these.
  std::vector<std::string> referenceKeys;
  for (const auto compressionType :
       {CompressionType::Uncompressed,
        CompressionType::Zstd,
        CompressionType::Lz4}) {
    SCOPED_TRACE(toString(compressionType));
    auto config = buildIndexConfig(
        {std::string(kCol0)},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Uncompressed},
        {},
        false,
        false,
        10'000,
        compressionType);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);
    writer->write(batch);

    std::string keyStreamData;
    WriteDataFn writeDataFn = [&](const std::vector<std::string_view>& segments)
        -> std::pair<uint64_t, uint32_t> {
      const uint64_t offset = keyStreamData.size();
      uint32_t total = 0;
      for (const auto& segment : segments) {
        keyStreamData.append(segment.data(), segment.size());
        total += segment.size();
      }
      return {offset, total};
    };
    uint32_t nextSectionId = 0;
    CreateMetadataSectionFn createMetadataFn = [&](std::string_view) {
      return MetadataSection{nextSectionId++, 0, CompressionType::Uncompressed};
    };
    writer->finishStripeGroup(writeDataFn, createMetadataFn);

    // The first chunk's header compression-type byte (the last byte of the
    // 5-byte header) reflects the configured codec.
    ASSERT_GE(keyStreamData.size(), kChunkHeaderSize);
    EXPECT_EQ(
        static_cast<uint8_t>(keyStreamData[kChunkHeaderSize - 1]),
        static_cast<uint8_t>(compressionType));

    // Decode the writer's actual output and confirm every codec round-trips to
    // the same keys as the uncompressed run: compression must not alter
    // content.
    auto decoded = decodeKeyChunk(
        keyStreamData,
        /*handle=*/nullptr,
        [](std::string_view encodedKeys,
           std::function<void*(uint32_t)> stringBufferFactory,
           velox::memory::MemoryPool* pool) {
          return createFlatKeyReader(
              encodedKeys,
              std::move(stringBufferFactory),
              /*comparator=*/nullptr,
              pool);
        },
        pool_.get());
    ASSERT_NE(decoded, nullptr);
    ASSERT_NE(decoded->reader, nullptr);
    ASSERT_EQ(decoded->reader->rowCount(), static_cast<uint32_t>(kNumRows));
    auto materialized =
        decoded->reader->materialize(0, static_cast<uint32_t>(kNumRows));
    if (compressionType == CompressionType::Uncompressed) {
      referenceKeys = std::move(materialized);
    } else {
      EXPECT_EQ(materialized, referenceKeys);
    }
  }
}

TEST_F(ClusterIndexWriterTest, rejectNullKeys) {
  // Test that null values in key columns are rejected
  {
    SCOPED_TRACE("null in key column throws");
    auto config = indexConfig();
    auto writer = createWriter(config, type_, pool_.get());

    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});

    NIMBLE_ASSERT_USER_THROW(
        writer->write(batch),
        "Null value not allowed in index key column at index 1: found 1 null(s)");
  }

  // Test multiple nulls in key column
  {
    SCOPED_TRACE("multiple nulls in key column");
    auto config = indexConfig();
    auto writer = createWriter(config, type_, pool_.get());

    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
         makeNullableFlatVector<int32_t>(
             {std::nullopt, 2, std::nullopt, 4, std::nullopt}),
         makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

    NIMBLE_ASSERT_USER_THROW(
        writer->write(batch),
        "Null value not allowed in index key column at index 1: found 3 null(s)");
  }

  // Test no nulls passes validation
  {
    SCOPED_TRACE("no nulls in key column passes");
    auto config = indexConfig();
    auto writer = createWriter(config, type_, pool_.get());

    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int32_t>({1, 2, 3}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});

    EXPECT_NO_THROW(writer->write(batch));
  }
}

TEST_F(ClusterIndexWriterTest, multiColumnWithDifferentSortOrders) {
  const auto type = velox::ROW({
      {"col0", velox::INTEGER()},
      {"col1", velox::VARCHAR()},
      {"col2", velox::BIGINT()},
  });

  {
    SCOPED_TRACE("valid: empty sort orders uses default");
    auto config = buildIndexConfig({"col0", "col1"});
    auto writer = createWriter(config, type, pool_.get());
    EXPECT_NE(writer, nullptr);
  }

  {
    SCOPED_TRACE("invalid: sort orders size mismatch (fewer)");
    auto config = buildIndexConfig(
        {"col0", "col1", "col2"},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Uncompressed},
        {SortOrder{.ascending = true}, SortOrder{.ascending = false}});
    NIMBLE_ASSERT_THROW(
        createWriter(config, type, pool_.get()),
        "Cluster index columns and sort orders must have the same size");
  }

  {
    SCOPED_TRACE("invalid: sort orders size mismatch (more)");
    auto config = buildIndexConfig(
        {"col0", "col1"},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Uncompressed},
        {SortOrder{.ascending = true},
         SortOrder{.ascending = false},
         SortOrder{.ascending = true}});
    NIMBLE_ASSERT_THROW(
        createWriter(config, type, pool_.get()),
        "Cluster index columns and sort orders must have the same size");
  }

  // Data test: write data with multiple columns and different sort orders,
  // then verify the encoded keys match what KeyEncoder produces.
  {
    SCOPED_TRACE("data test: write and verify encoded keys");
    const std::vector<SortOrder> sortOrders = {
        SortOrder{.ascending = true},
        SortOrder{.ascending = false},
        SortOrder{.ascending = true}};
    const std::vector<velox::core::SortOrder> veloxSortOrders = {
        velox::core::kAscNullsLast,
        velox::core::kDescNullsLast,
        velox::core::kAscNullsLast};

    auto config = buildIndexConfig(
        {"col0", "col1", "col2"},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Zstd},
        sortOrders);

    auto writer = createWriter(config, type, pool_.get());
    ASSERT_NE(writer, nullptr);

    // Create input data with 3 rows.
    auto batch = makeRowVector(
        {"col0", "col1", "col2"},
        {makeFlatVector<int32_t>({1, 2, 3}),
         makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int64_t>({100, 200, 300})});

    writer->write(batch);
  }

  // Data test: verify that different sort orders produce different encoded
  // keys for the same input data.
  {
    SCOPED_TRACE("data test: different sort orders produce different keys");
    const auto singleColType = velox::ROW({{"col0", velox::INTEGER()}});

    // Create input data.
    auto batch = makeNamedRowVector("col0", makeFlatVector<int32_t>({1, 2, 3}));

    // Write with ascending order.
    auto configAsc = buildIndexConfig(
        {"col0"},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Zstd},
        {SortOrder{.ascending = true}});
    auto writerAsc = createWriter(configAsc, singleColType, pool_.get());
    writerAsc->write(batch);

    // Write with descending order.
    auto configDesc = buildIndexConfig(
        {"col0"},
        EncodingLayout{EncodingType::Prefix, {}, CompressionType::Zstd},
        {SortOrder{.ascending = false}});
    auto writerDesc = createWriter(configDesc, singleColType, pool_.get());
    writerDesc->write(batch);
  }
}

TEST_F(ClusterIndexWriterTest, emptyWrite) {
  auto config = indexConfig(EncodingType::Trivial);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);
}

TEST_F(ClusterIndexWriterTest, writeEmptyVectorOnly) {
  auto config = indexConfig(EncodingType::Trivial);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  // Write a single empty vector.
  auto emptyBatch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({}),
       makeFlatVector<int32_t>({}),
       makeFlatVector<velox::StringView>({})});

  writer->write(emptyBatch);
}

// Test writing empty vectors at different positions: beginning, middle, and
// end.
TEST_F(ClusterIndexWriterTest, writeEmptyVectorAtDifferentPositions) {
  auto config = indexConfig(EncodingType::Trivial);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  auto emptyBatch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({}),
       makeFlatVector<int32_t>({}),
       makeFlatVector<velox::StringView>({})});

  // Write empty vector at the beginning.
  writer->write(emptyBatch);

  // Write first non-empty vector.
  auto batch1 = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"a", "b"}),
       makeFlatVector<int32_t>({1, 2}),
       makeFlatVector<velox::StringView>({"c", "d"})});
  writer->write(batch1);

  // Write empty vector in the middle.
  writer->write(emptyBatch);

  // Write second non-empty vector.
  auto batch2 = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"e", "f", "g"}),
       makeFlatVector<int32_t>({3, 4, 5}),
       makeFlatVector<velox::StringView>({"h", "i", "j"})});
  writer->write(batch2);

  // Write empty vector at the end.
  writer->write(emptyBatch);
}

TEST_F(ClusterIndexWriterTest, enforceKeyOrderInvalidWithinBatch) {
  for (bool enforceKeyOrder : {true, false}) {
    SCOPED_TRACE(fmt::format("enforceKeyOrder: {}", enforceKeyOrder));
    auto config = buildIndexConfig(
        {std::string(kCol1)},
        EncodingLayout{
            EncodingType::Trivial,
            {},
            CompressionType::Uncompressed,
            {EncodingLayout{
                EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
        {},
        enforceKeyOrder,
        enforceKeyOrder);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
         makeFlatVector<int32_t>({5, 4, 3, 2, 1}),
         makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

    if (enforceKeyOrder) {
      NIMBLE_ASSERT_USER_THROW(
          writer->write(batch),
          "Encoded keys must be in strictly ascending order (duplicates are not allowed)");
    } else {
      EXPECT_NO_THROW(writer->write(batch));
    }
  }
}

TEST_F(ClusterIndexWriterTest, enforceKeyOrderInvalidAcrossBatches) {
  for (bool enforceKeyOrder : {true, false}) {
    SCOPED_TRACE(fmt::format("enforceKeyOrder: {}", enforceKeyOrder));
    auto config = buildIndexConfig(
        {std::string(kCol1)},
        EncodingLayout{
            EncodingType::Trivial,
            {},
            CompressionType::Uncompressed,
            {EncodingLayout{
                EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
        {},
        enforceKeyOrder,
        enforceKeyOrder);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    auto batch1 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int32_t>({1, 2, 3}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});
    auto batch2 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"g", "h", "i"}),
         makeFlatVector<int32_t>({2, 3, 4}),
         makeFlatVector<velox::StringView>({"j", "k", "l"})});

    writer->write(batch1);
    if (enforceKeyOrder) {
      NIMBLE_ASSERT_USER_THROW(
          writer->write(batch2),
          "Encoded keys must be in strictly ascending order (duplicates are not allowed)");
    } else {
      EXPECT_NO_THROW(writer->write(batch2));
    }
  }
}

TEST_F(ClusterIndexWriterTest, enforceKeyOrderDuplicateKeys) {
  // When enforceKeyOrder=true and noDuplicateKey=true, duplicate keys should
  // be rejected.
  auto config = buildIndexConfig(
      {std::string(kCol1)},
      EncodingLayout{
          EncodingType::Trivial,
          {},
          CompressionType::Uncompressed,
          {EncodingLayout{
              EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
      {},
      true,
      true);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  // Batch with duplicate keys (1, 1, 2, 3, 3)
  auto batch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
       makeFlatVector<int32_t>({1, 1, 2, 3, 3}),
       makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

  NIMBLE_ASSERT_USER_THROW(
      writer->write(batch),
      "Encoded keys must be in strictly ascending order (duplicates are not allowed)");
}

TEST_F(ClusterIndexWriterTest, noDuplicateKey) {
  // noDuplicateKey only affects order validation when enforceKeyOrder is set.
  {
    auto config = buildIndexConfig(
        {std::string(kCol1)},
        EncodingLayout{
            EncodingType::Trivial,
            {},
            CompressionType::Uncompressed,
            {EncodingLayout{
                EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
        {},
        false,
        true);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int32_t>({2, 1, 1}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});
    EXPECT_NO_THROW(writer->write(batch));
  }

  // When enforceKeyOrder=true and noDuplicateKey=true, duplicate keys
  // are rejected
  {
    auto config = orderedIndexConfig(true);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    // Batch with duplicate keys (1, 1, 2, 3, 3) - should fail
    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
         makeFlatVector<int32_t>({1, 1, 2, 3, 3}),
         makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

    NIMBLE_ASSERT_USER_THROW(
        writer->write(batch),
        "Encoded keys must be in strictly ascending order (duplicates are not allowed)");
  }

  // Test 4: When enforceKeyOrder=true and noDuplicateKey=true, duplicates
  // across batches are rejected
  {
    auto config = orderedIndexConfig(true);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    auto batch1 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int32_t>({1, 2, 3}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});

    // Second batch starts with same key as last key of first batch
    auto batch2 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"g", "h", "i"}),
         makeFlatVector<int32_t>({3, 4, 5}),
         makeFlatVector<velox::StringView>({"j", "k", "l"})});

    writer->write(batch1);
    NIMBLE_ASSERT_USER_THROW(
        writer->write(batch2),
        "Encoded keys must be in strictly ascending order (duplicates are not allowed)");
  }

  // Test 5: When enforceKeyOrder=true and noDuplicateKey=true, strictly
  // ascending keys succeed
  {
    auto config = orderedIndexConfig(true);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    auto batch1 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c"}),
         makeFlatVector<int32_t>({1, 2, 3}),
         makeFlatVector<velox::StringView>({"d", "e", "f"})});

    auto batch2 = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"g", "h", "i"}),
         makeFlatVector<int32_t>({4, 5, 6}),
         makeFlatVector<velox::StringView>({"j", "k", "l"})});

    EXPECT_NO_THROW(writer->write(batch1));
    EXPECT_NO_THROW(writer->write(batch2));
  }

  // Test 6: When enforceKeyOrder=true but noDuplicateKey=false, duplicates are
  // allowed
  {
    auto config = orderedIndexConfig(false);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    // Batch with duplicate keys (1, 1, 2, 3, 3) - should succeed
    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
         makeFlatVector<int32_t>({1, 1, 2, 3, 3}),
         makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

    EXPECT_NO_THROW(writer->write(batch));
  }

  // Test 7: When enforceKeyOrder=true but noDuplicateKey=false, out-of-order
  // keys are still rejected
  {
    auto config = orderedIndexConfig(false);
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    // Batch with out-of-order keys (5, 4, 3, 2, 1) - should fail
    auto batch = makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {makeFlatVector<velox::StringView>({"a", "b", "c", "d", "e"}),
         makeFlatVector<int32_t>({5, 4, 3, 2, 1}),
         makeFlatVector<velox::StringView>({"f", "g", "h", "i", "j"})});

    NIMBLE_ASSERT_USER_THROW(
        writer->write(batch), "Encoded keys must be in ascending order");
  }
}

TEST_F(ClusterIndexWriterTest, stripeKeyStreams) {
  // Chunks of up to two rows, which the Stripe layout ignores.
  auto writer = createWriter(
      buildIndexConfig(
          {std::string(kCol1)},
          EncodingLayout{
              EncodingType::Prefix, {}, CompressionType::Uncompressed},
          /*sortOrders=*/{},
          /*enforceKeyOrder=*/false,
          /*noDuplicateKey=*/false,
          /*maxRowsPerKeyChunk=*/2),
      type_,
      pool_.get(),
      {.keyStreamLayout = KeyStreamLayout::kStripe,
       .indexStreamIds = {kKeyStreamId}});

  // Two stripes in one stripe group. The first stripe's keys arrive in two
  // batches. Each stripe's keys are one key chunk.
  Buffer buffer{*pool_};
  writer->write(makeKeyBatch({1, 2}));
  writer->write(makeKeyBatch({3, 4, 5}));
  const auto firstStripe = writer->finishStripe(buffer);
  writer->write(makeKeyBatch({6, 7}));
  const auto secondStripe = writer->finishStripe(buffer);
  // Each stripe stores one stream, its key stream.
  ASSERT_EQ(firstStripe.size(), 1);
  ASSERT_EQ(firstStripe[0].size(), 1);
  EXPECT_EQ(firstStripe[0][0].rowCount, 5);
  ASSERT_EQ(secondStripe.size(), 1);
  ASSERT_EQ(secondStripe[0].size(), 1);
  EXPECT_EQ(secondStripe[0][0].rowCount, 2);

  std::string group;
  WriteDataFn writeDataFn = [](const std::vector<std::string_view>&)
      -> std::pair<uint64_t, uint32_t> {
    ADD_FAILURE() << "A Stripe layout index writes no key stream blob";
    return {0, 0};
  };
  CreateMetadataSectionFn createMetadataFn = [&](std::string_view metadata) {
    group = std::string(metadata);
    return MetadataSection{
        0,
        static_cast<uint32_t>(metadata.size()),
        CompressionType::Uncompressed};
  };
  writer->finishStripeGroup(writeDataFn, createMetadataFn);

  std::string root;
  createMetadataFn = [&](std::string_view metadata) {
    root = std::string(metadata);
    return MetadataSection{
        0,
        static_cast<uint32_t>(metadata.size()),
        CompressionType::Uncompressed};
  };
  ASSERT_TRUE(writer->close(writeDataFn, createMetadataFn).has_value());
  const auto* indexRoot =
      flatbuffers::GetRoot<serialization::ClusterIndex>(root.data());
  EXPECT_EQ(
      indexRoot->key_stream_layout(), serialization::KeyStreamLayout_Stripe);
  EXPECT_EQ(indexRoot->key_stream_id(), kKeyStreamId);
  EXPECT_EQ(indexRoot->index_partitions(), nullptr);
  ASSERT_NE(indexRoot->index_groups(), nullptr);
  EXPECT_EQ(indexRoot->index_groups()->size(), 1);
  EXPECT_THAT(
      std::vector<uint32_t>(
          indexRoot->partition_row_counts()->begin(),
          indexRoot->partition_row_counts()->end()),
      testing::ElementsAre(7));

  // The group holds the last key of each stripe. The second is the last key
  // of the group, which the root also holds.
  const auto* stripeKeys =
      flatbuffers::GetRoot<serialization::ClusterIndexGroup>(group.data())
          ->stripe_keys();
  ASSERT_NE(stripeKeys, nullptr);
  ASSERT_EQ(stripeKeys->size(), 2);
  EXPECT_LT(
      stripeKeys->Get(0)->string_view(), stripeKeys->Get(1)->string_view());
  ASSERT_EQ(indexRoot->partition_keys()->size(), 2);
  EXPECT_EQ(
      stripeKeys->Get(1)->string_view(),
      indexRoot->partition_keys()->Get(1)->string_view());
}

// A Partition layout index keeps its keys in one blob per stripe group, so it
// returns no chunks for the stripes.
TEST_F(ClusterIndexWriterTest, partitionKeyStreamsStoreNothingInStripes) {
  auto writer = createWriter(indexConfig(), type_, pool_.get());
  writer->write(makeKeyBatch({1, 2}));
  Buffer buffer{*pool_};
  EXPECT_TRUE(writer->finishStripe(buffer).empty());
}

TEST_F(ClusterIndexWriterTest, stripeKeyStreamsRejectMisuse) {
  WriteDataFn writeDataFn = [](const std::vector<std::string_view>&)
      -> std::pair<uint64_t, uint32_t> { return {0, 0}; };
  CreateMetadataSectionFn createMetadataFn = [](std::string_view) {
    return MetadataSection{0, 0, CompressionType::Uncompressed};
  };
  Buffer buffer{*pool_};
  {
    NIMBLE_ASSERT_THROW(
        createWriter(
            indexConfig(),
            type_,
            pool_.get(),
            {.keyStreamLayout = KeyStreamLayout::kStripe}),
        "A Stripe layout cluster index stores its keys in one stream of each stripe");
  }
  {
    NIMBLE_ASSERT_THROW(
        createWriter(
            indexConfig(),
            type_,
            pool_.get(),
            {.keyStreamLayout = KeyStreamLayout::kStripe,
             .indexStreamIds = {kKeyStreamId, kKeyStreamId + 1}}),
        "A Stripe layout cluster index stores its keys in one stream of each stripe");
  }
  {
    NIMBLE_ASSERT_THROW(
        createWriter(
            indexConfig(),
            type_,
            pool_.get(),
            {.keyStreamLayout = KeyStreamLayout::kPartition,
             .indexStreamIds = {kKeyStreamId}}),
        "A Partition layout cluster index stores no stream in stripes");
  }
  {
    auto writer = createStripeKeyStreamWriter();
    NIMBLE_ASSERT_THROW(
        writer->finishStripe(buffer), "A stripe must have keys");
  }
  {
    auto writer = createStripeKeyStreamWriter();
    writer->write(makeKeyBatch({1, 2}));
    writer->finishStripe(buffer);
    writer->write(makeKeyBatch({3, 4}));
    NIMBLE_ASSERT_THROW(
        writer->finishStripeGroup(writeDataFn, createMetadataFn),
        "Keys written after the last finishStripe() belong to no stripe");
  }
}

struct ClusterIndexWriterDataTestParam {
  EncodingType encodingType;
  SortOrder sortOrder;
  std::optional<uint32_t> prefixRestartInterval;

  std::string toString() const {
    const std::string encodingName =
        encodingType == EncodingType::Prefix ? "Prefix" : "Trivial";
    const std::string sortName = sortOrder.ascending ? "Asc" : "Desc";
    std::string result = encodingName + "_" + sortName;
    if (prefixRestartInterval.has_value()) {
      result += "_restart" + std::to_string(prefixRestartInterval.value());
    }
    return result;
  }
};

class ClusterIndexWriterDataTest
    : public ClusterIndexWriterTest,
      public ::testing::WithParamInterface<ClusterIndexWriterDataTestParam> {
 protected:
  void SetUp() override {
    ClusterIndexWriterTest::SetUp();
    velox::VectorFuzzer::Options opts;
    opts.nullRatio = 0;
    fuzzer_ = std::make_unique<velox::VectorFuzzer>(opts, pool_.get());
  }

  void TearDown() override {
    fuzzer_ = nullptr;
    ClusterIndexWriterTest::TearDown();
  }

  EncodingType encodingType() const {
    return GetParam().encodingType;
  }

  SortOrder sortOrder() const {
    return GetParam().sortOrder;
  }

  std::unique_ptr<velox::serializer::KeyEncoder> createKeyEncoderWithSortOrder()
      const {
    const auto keyType = velox::ROW({{std::string(kCol1), velox::INTEGER()}});
    return velox::serializer::KeyEncoder::create(
        {std::string(kCol1)},
        keyType,
        {sortOrder().toVeloxSortOrder()},
        pool_.get());
  }

  std::shared_ptr<const IndexConfig> indexConfigWithSortOrder(
      EncodingType encodingType = EncodingType::Prefix) const {
    EncodingLayout layout{
        EncodingType::Trivial, {}, CompressionType::Uncompressed};
    if (encodingType == EncodingType::Prefix) {
      EncodingLayout::Config config;
      if (GetParam().prefixRestartInterval.has_value()) {
        config = EncodingLayout::Config{
            {{std::string(PrefixEncoding::kRestartIntervalConfigKey),
              std::to_string(GetParam().prefixRestartInterval.value())}}};
      }
      layout = EncodingLayout{
          EncodingType::Prefix, std::move(config), CompressionType::Zstd};
    } else {
      layout = EncodingLayout{
          EncodingType::Trivial,
          {},
          CompressionType::Zstd,
          {EncodingLayout{
              EncodingType::Trivial, {}, CompressionType::Uncompressed}}};
    }
    return buildIndexConfig(
        {std::string(kCol1)}, std::move(layout), {sortOrder()});
  }

  // Creates a row vector with the given index column values and
  // fuzzer-generated non-index columns.
  velox::RowVectorPtr makeInput(const std::vector<int32_t>& indexValues) {
    auto opts = fuzzer_->getOptions();
    opts.vectorSize = indexValues.size();
    fuzzer_->setOptions(opts);
    auto fuzzed = fuzzer_->fuzzInputFlatRow(type_);
    return makeRowVector(
        {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
        {fuzzed->childAt(0),
         makeFlatVector<int32_t>(indexValues),
         fuzzed->childAt(2)});
  }

  std::unique_ptr<velox::VectorFuzzer> fuzzer_;
};

TEST_P(ClusterIndexWriterDataTest, writeAndFinishStripeNonChunked) {
  auto config = indexConfigWithSortOrder(encodingType());
  auto keyEncoder = createKeyEncoderWithSortOrder();

  struct {
    std::vector<std::vector<int32_t>> batches;

    std::string debugString() const {
      std::vector<std::string> batchStrs;
      batchStrs.reserve(batches.size());
      for (const auto& batch : batches) {
        batchStrs.push_back(fmt::format("[{}]", fmt::join(batch, ", ")));
      }
      return fmt::format("batches: [{}]", fmt::join(batchStrs, ", "));
    }

  } testCases[] = {
      // Single batch, single row
      {{{1}}},
      // Single batch, multiple rows
      {{{1, 2, 3, 4, 5}}},
      // Two batches
      {{{1, 2, 3}, {4, 5, 6}}},
      // Three batches
      {{{1, 2}, {3, 4}, {5, 6}}},
      // Multiple batches with varying sizes
      {{{1}, {2, 3}, {4, 5, 6}, {7, 8, 9, 10}}},
      // Large single batch
      {{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}},
      // Many small batches
      {{{1}, {2}, {3}, {4}, {5}}},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    for (const auto& batchData : testCase.batches) {
      writer->write(makeInput(batchData));
    }
  }
}

TEST_P(ClusterIndexWriterDataTest, writeAndNewStripeMultiBatch) {
  auto config = indexConfig(encodingType());

  struct {
    std::vector<std::vector<int32_t>> batches;

    std::string debugString() const {
      std::vector<std::string> batchStrs;
      batchStrs.reserve(batches.size());
      for (const auto& batch : batches) {
        batchStrs.push_back(fmt::format("[{}]", fmt::join(batch, ", ")));
      }
      return fmt::format("batches: [{}]", fmt::join(batchStrs, ", "));
    }
  } testCases[] = {
      // Single batch with multiple rows.
      {{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}},
      // Multiple batches.
      {{{1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}}},
      // Many small batches.
      {{{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}}},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());
    auto writer = createWriter(config, type_, pool_.get());
    ASSERT_NE(writer, nullptr);

    for (const auto& batchData : testCase.batches) {
      writer->write(makeInput(batchData));
    }
  }
}

TEST_P(ClusterIndexWriterDataTest, multiColumnIndex) {
  auto type = velox::ROW({
      {"col0", velox::INTEGER()},
      {"col1", velox::VARCHAR()},
  });
  EncodingLayout layout = encodingType() == EncodingType::Prefix
      ? EncodingLayout{EncodingType::Prefix, {}, CompressionType::Zstd}
      : EncodingLayout{
            EncodingType::Trivial,
            {},
            CompressionType::Zstd,
            {EncodingLayout{
                EncodingType::Trivial, {}, CompressionType::Uncompressed}}};
  auto config = buildIndexConfig({"col0", "col1"}, std::move(layout));
  auto writer = createWriter(config, type, pool_.get());

  auto batch = makeRowVector(
      {"col0", "col1"},
      {makeFlatVector<int32_t>({1, 2, 3}),
       makeFlatVector<velox::StringView>({"a", "b", "c"})});

  writer->write(batch);
}

TEST_P(ClusterIndexWriterDataTest, close) {
  auto config = indexConfig(encodingType());
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  writer->write(makeInput({1, 2, 3}));
  uint32_t nextSectionId = 0;
  CreateMetadataSectionFn createMetadataFn = [&](std::string_view) {
    return MetadataSection{nextSectionId++, 0, CompressionType::Uncompressed};
  };
  WriteDataFn noopWriteDataFn = [](const std::vector<std::string_view>&)
      -> std::pair<uint64_t, uint32_t> { return {0, 0}; };
  EXPECT_FALSE(writer->close(noopWriteDataFn, createMetadataFn).has_value());
}

TEST_P(ClusterIndexWriterDataTest, writeAfterClose) {
  auto config = indexConfig(encodingType());
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  writer->write(makeInput({1, 2, 3}));
  uint32_t nextSectionId = 0;
  CreateMetadataSectionFn createMetadataFn = [&](std::string_view) {
    return MetadataSection{nextSectionId++, 0, CompressionType::Uncompressed};
  };
  WriteDataFn noopWriteDataFn = [](const std::vector<std::string_view>&)
      -> std::pair<uint64_t, uint32_t> { return {0, 0}; };
  EXPECT_FALSE(writer->close(noopWriteDataFn, createMetadataFn).has_value());

  NIMBLE_ASSERT_THROW(
      writer->write(makeInput({4, 5, 6})), "IndexWriter has been closed");
  NIMBLE_ASSERT_THROW(
      writer->close(noopWriteDataFn, createMetadataFn),
      "close() already called");
}

INSTANTIATE_TEST_SUITE_P(
    ClusterIndexWriterDataTestSuite,
    ClusterIndexWriterDataTest,
    ::testing::Values(
        ClusterIndexWriterDataTestParam{
            EncodingType::Prefix,
            SortOrder{.ascending = true},
            std::nullopt},
        ClusterIndexWriterDataTestParam{
            EncodingType::Prefix,
            SortOrder{.ascending = false},
            std::nullopt},
        ClusterIndexWriterDataTestParam{
            EncodingType::Trivial,
            SortOrder{.ascending = true},
            std::nullopt},
        ClusterIndexWriterDataTestParam{
            EncodingType::Trivial,
            SortOrder{.ascending = false},
            std::nullopt},
        ClusterIndexWriterDataTestParam{
            EncodingType::Prefix,
            SortOrder{.ascending = false},
            1},
        ClusterIndexWriterDataTestParam{
            EncodingType::Prefix,
            SortOrder{.ascending = false},
            1024}),
    [](const ::testing::TestParamInfo<ClusterIndexWriterDataTestParam>& info) {
      return info.param.toString();
    });

TEST_F(ClusterIndexWriterTest, enforceKeyOrderWithEmptyKeys) {
  // Empty strings are valid encoded key values. Verify ordering is enforced
  // correctly when keys include empty strings.
  auto config = buildIndexConfig(
      {std::string(kCol0)},
      EncodingLayout{
          EncodingType::Trivial,
          {},
          CompressionType::Uncompressed,
          {EncodingLayout{
              EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
      {},
      true);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  // Batch with empty string key followed by non-empty keys.
  auto batch1 = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"", "a", "b"}),
       makeFlatVector<int32_t>({1, 2, 3}),
       makeFlatVector<velox::StringView>({"x", "y", "z"})});
  EXPECT_NO_THROW(writer->write(batch1));

  // Second batch starting with empty string should fail (out of order
  // relative to last key "b" from previous batch).
  auto batch2 = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"", "c", "d"}),
       makeFlatVector<int32_t>({4, 5, 6}),
       makeFlatVector<velox::StringView>({"u", "v", "w"})});
  NIMBLE_ASSERT_USER_THROW(
      writer->write(batch2), "Encoded keys must be in ascending order");
}

TEST_F(ClusterIndexWriterTest, enforceKeyOrderAllEmptyKeys) {
  // All keys are empty strings — should be accepted when duplicates are
  // allowed.
  auto config = buildIndexConfig(
      {std::string(kCol0)},
      EncodingLayout{
          EncodingType::Trivial,
          {},
          CompressionType::Uncompressed,
          {EncodingLayout{
              EncodingType::Trivial, {}, CompressionType::Uncompressed}}},
      {},
      true);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  auto batch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>({"", "", ""}),
       makeFlatVector<int32_t>({1, 2, 3}),
       makeFlatVector<velox::StringView>({"x", "y", "z"})});
  EXPECT_NO_THROW(writer->write(batch));

  // Second batch with all empty keys — should work across batch boundary
  // since lastEncodedKey_ is empty string and duplicates are allowed.
  EXPECT_NO_THROW(writer->write(batch));
}

class ClusterIndexWriterChunkTest
    : public ClusterIndexWriterTest,
      public ::testing::WithParamInterface<uint64_t> {};

TEST_F(ClusterIndexWriterTest, trieKeyChunksUseIntegralColumns) {
  const std::vector<std::string> keyColumns{
      "boolKey", "tinyKey", "smallKey", "intKey", "bigKey"};
  const std::vector<SortOrder> sortOrders{
      SortOrder{.ascending = true},
      SortOrder{.ascending = false},
      SortOrder{.ascending = true},
      SortOrder{.ascending = false},
      SortOrder{.ascending = true},
  };
  const auto type = velox::ROW(
      {{keyColumns[0], velox::BOOLEAN()},
       {keyColumns[1], velox::TINYINT()},
       {keyColumns[2], velox::SMALLINT()},
       {keyColumns[3], velox::INTEGER()},
       {keyColumns[4], velox::BIGINT()}});
  auto config = buildTrieIndexConfig(
      keyColumns,
      sortOrders,
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/false,
      /*maxRowsPerKeyChunk=*/3,
      CompressionType::Uncompressed);
  auto writer = createWriter(config, type, pool_.get());
  ASSERT_NE(writer, nullptr);

  const auto firstBatch = makeRowVector(
      keyColumns,
      {makeFlatVector<bool>({false, false, false}),
       makeFlatVector<int8_t>({5, 5, 5}),
       makeFlatVector<int16_t>({-10, -10, -10}),
       makeFlatVector<int32_t>({100, 100, 90}),
       makeFlatVector<int64_t>({-1'000, -1'000, 0})});
  const auto secondBatch = makeRowVector(
      keyColumns,
      {makeFlatVector<bool>({false, false, true}),
       makeFlatVector<int8_t>({5, -1, 127}),
       makeFlatVector<int16_t>({20, 0, std::numeric_limits<int16_t>::min()}),
       makeFlatVector<int32_t>({500, 0, std::numeric_limits<int32_t>::max()}),
       makeFlatVector<int64_t>({1, 0, std::numeric_limits<int64_t>::min()})});
  writer->write(firstBatch);
  writer->write(secondBatch);

  std::string keyStreamData;
  std::vector<std::string> metadata;
  const auto writeData =
      [&keyStreamData](const std::vector<std::string_view>& segments)
      -> std::pair<uint64_t, uint32_t> {
    const auto offset = keyStreamData.size();
    for (const auto segment : segments) {
      keyStreamData.append(segment);
    }
    return {
        offset,
        static_cast<uint32_t>(keyStreamData.size() - offset),
    };
  };
  const auto createMetadata =
      [&keyStreamData, &metadata](std::string_view data) -> MetadataSection {
    metadata.emplace_back(data);
    return MetadataSection{
        static_cast<uint64_t>(keyStreamData.size()),
        static_cast<uint32_t>(data.size()),
        CompressionType::Uncompressed,
        static_cast<uint32_t>(data.size()),
    };
  };
  writer->finishStripeGroup(writeData, createMetadata);
  const auto descriptor = writer->close(writeData, createMetadata);
  ASSERT_TRUE(descriptor.has_value());
  EXPECT_EQ(descriptor->name, kTrieClusterIndexName);
  ASSERT_EQ(metadata.size(), 2);

  const auto makeRootSection = [&]() {
    return Section{MetadataBuffer(toPinnedBuffer(
        MetadataBuffer::decompress(
            toBufferPtr(metadata.at(metadata.size() - 1), pool_.get()),
            CompressionType::Uncompressed,
            pool_.get())))};
  };
  auto file =
      std::make_shared<velox::InMemoryReadFile>(keyStreamData + metadata.at(0));
  velox::io::ReaderOptions ioOptions{pool_.get()};
  ioOptions.setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
  ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  IndexLookup::Options indexOptions{.file = file, .ioOptions = &ioOptions};
  const auto index =
      clusterIndexFactory(descriptor->name)
          .createReader(makeRootSection(), pool_.get(), indexOptions);
  EXPECT_NE(dynamic_cast<const TrieClusterIndex*>(index.get()), nullptr);

  {
    // Trie key chunks keep bytewise order, so a key comparator fails.
    const ReverseKeyComparator comparator;
    auto comparatorOptions = indexOptions;
    comparatorOptions.keyComparator = &comparator;
    NIMBLE_ASSERT_THROW(
        TrieClusterIndex::create(
            makeRootSection(),
            nimbleKeyCodec(),
            pool_.get(),
            comparatorOptions),
        "Trie cluster index requires bytewise key order");
  }

  ASSERT_EQ(index->layout(/*detail=*/true).partitions.at(0).numChunks, 2);

  auto flatKeyEncoder =
      createNimbleIndexKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  std::vector<std::string> flatKeys;
  for (const auto& batch : {firstBatch, secondBatch}) {
    std::vector<std::string_view> encodedKeys;
    auto encodedKeyBuffer = velox::AlignedBuffer::allocate<char>(
        batch->estimateFlatSize(), pool_.get());
    flatKeyEncoder->encode(batch, encodedKeys, [&](size_t bytes) -> void* {
      velox::AlignedBuffer::reallocate<char>(&encodedKeyBuffer, bytes);
      return encodedKeyBuffer->asMutable<void>();
    });
    for (const auto key : encodedKeys) {
      flatKeys.emplace_back(key);
    }
  }
  std::vector<std::string> trieKeys;
  auto keyCursor =
      index->keyCursor(RowRange{0, static_cast<uint32_t>(flatKeys.size())});
  while (keyCursor->hasNext()) {
    trieKeys.emplace_back(keyCursor->next());
  }
  EXPECT_EQ(trieKeys, flatKeys);

  // Batches of trie keys cross the chunk boundary mid-batch, and the
  // keys of the first chunk stay valid past it.
  for (const auto& [startRow, maxKeys] :
       std::vector<std::pair<uint32_t, size_t>>{
           {0, 2}, {0, 6}, {1, 4}, {4, 1}}) {
    SCOPED_TRACE(fmt::format("startRow={} maxKeys={}", startRow, maxKeys));
    auto batchCursor = index->keyCursor(
        RowRange{startRow, static_cast<uint32_t>(flatKeys.size())});
    std::vector<velox::BufferPtr> buffers;
    std::vector<std::string_view> keys;
    while (batchCursor->hasNext()) {
      batchCursor->next(maxKeys, keys, [&](size_t size) {
        return buffers
            .emplace_back(
                velox::AlignedBuffer::allocate<char>(size, pool_.get()))
            ->asMutable<void>();
      });
    }
    EXPECT_EQ(
        std::vector<std::string>(keys.begin(), keys.end()),
        std::vector<std::string>(flatKeys.begin() + startRow, flatKeys.end()));
  }

  {
    // With blockCache, the key stream is read into the block cache.
    auto allocator = std::make_shared<velox::memory::MallocAllocator>(
        velox::memory::MemoryAllocator::Options{
            .capacity = 1UL << 30, .reservationByteLimit = 0});
    auto cache = velox::cache::AsyncDataCache::create(allocator.get());
    testingResetBlockCache();
    auto cachedOptions = indexOptions;
    cachedOptions.blockCache = getBlockCache(cache.get());
    velox::FileHandle fileHandle;
    fileHandle.file = cachedOptions.file;
    fileHandle.uuid = velox::StringIdLease(
        velox::fileIds(),
        "ClusterIndexWriterTest.trieKeyChunksUseIntegralColumns");
    cachedOptions.fileHandle = fileHandle;
    auto cachedIndex =
        clusterIndexFactory(descriptor->name)
            .createReader(makeRootSection(), pool_.get(), cachedOptions);
    std::vector<std::string> cachedKeys;
    auto cachedKeyCursor = cachedIndex->keyCursor(
        RowRange{0, static_cast<uint32_t>(flatKeys.size())});
    while (cachedKeyCursor->hasNext()) {
      cachedKeys.emplace_back(cachedKeyCursor->next());
    }
    EXPECT_EQ(cachedKeys, flatKeys);

    // The file starts with the key stream, so its first chunk is at offset 0.
    velox::io::IoStatistics probeStats;
    EXPECT_FALSE(
        cachedOptions.blockCache
            ->find(
                cachedOptions.fileHandle->uuid.id(), /*offset=*/0, probeStats)
            .empty());
    cachedKeyCursor.reset();
    cachedIndex.reset();
    testingResetBlockCache();
    cache->shutdown();
  }

  const auto keyType = velox::ROW(
      {{keyColumns[0], velox::BOOLEAN()},
       {keyColumns[1], velox::TINYINT()},
       {keyColumns[2], velox::SMALLINT()},
       {keyColumns[3], velox::INTEGER()},
       {keyColumns[4], velox::BIGINT()}});
  auto encoder = velox::serializer::KeyEncoder::create(
      keyColumns,
      keyType,
      {velox::core::SortOrder{true, false},
       velox::core::SortOrder{false, false},
       velox::core::SortOrder{true, false},
       velox::core::SortOrder{false, false},
       velox::core::SortOrder{true, false}},
      pool_.get());
  const auto lookup = [&](bool boolKey,
                          int8_t tinyKey,
                          int16_t smallKey,
                          int32_t intKey,
                          int64_t bigKey) {
    const auto key = makeRowVector(
        keyColumns,
        {makeFlatVector<bool>({boolKey}),
         makeFlatVector<int8_t>({tinyKey}),
         makeFlatVector<int16_t>({smallKey}),
         makeFlatVector<int32_t>({intKey}),
         makeFlatVector<int64_t>({bigKey})});
    velox::serializer::IndexBounds bounds;
    bounds.indexColumns = keyColumns;
    bounds.set(
        velox::serializer::IndexBound{key, true},
        velox::serializer::IndexBound{key, true});
    return index->lookup(*IndexLookup::LookupRequest::rangeScan(
        encoder->encodeIndexBounds(bounds)));
  };

  {
    const auto result = lookup(false, 5, -10, 100, -1'000);
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);
    EXPECT_EQ(result[0][0].startRow, 0);
    EXPECT_EQ(result[0][0].endRow, 2);
  }
  {
    const auto result = lookup(false, -1, 0, 0, 0);
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);
    EXPECT_EQ(result[0][0].startRow, 4);
    EXPECT_EQ(result[0][0].endRow, 5);
  }
}

// A trie index takes VARCHAR and VARBINARY key columns. Its key cursor returns
// the keys of the flat index key encoder across chunks, and lookups with the
// bounds of the Velox key encoder find their rows.
TEST_F(ClusterIndexWriterTest, trieKeyChunksUseStringColumns) {
  const std::vector<std::string> keyColumns{"partId", "paramKey", "version"};
  const std::vector<SortOrder> sortOrders(
      keyColumns.size(), SortOrder{.ascending = true});
  const auto type = velox::ROW(
      {{keyColumns[0], velox::BIGINT()},
       {keyColumns[1], velox::VARCHAR()},
       {keyColumns[2], velox::BIGINT()}});
  auto config = buildTrieIndexConfig(
      keyColumns,
      sortOrders,
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/false,
      /*maxRowsPerKeyChunk=*/2,
      CompressionType::Uncompressed);
  auto writer = createWriter(config, type, pool_.get());
  ASSERT_NE(writer, nullptr);

  const std::string longString{"a string longer than a StringView inlines"};
  const auto firstBatch = makeRowVector(
      keyColumns,
      {makeFlatVector<int64_t>({1, 1, 1, 1}),
       makeFlatVector<std::string>({"", "a", "a", longString}),
       makeFlatVector<int64_t>({0, 1, 2, 0})});
  const auto secondBatch = makeRowVector(
      keyColumns,
      {makeFlatVector<int64_t>({1, 2, 2, 3}),
       makeFlatVector<std::string>({"b", "a", std::string("a\0", 2), "b"}),
       makeFlatVector<int64_t>({0, 5, 5, 7})});
  writer->write(firstBatch);
  writer->write(secondBatch);

  std::string keyStreamData;
  std::vector<std::string> metadata;
  const auto writeData =
      [&keyStreamData](const std::vector<std::string_view>& segments)
      -> std::pair<uint64_t, uint32_t> {
    const auto offset = keyStreamData.size();
    for (const auto segment : segments) {
      keyStreamData.append(segment);
    }
    return {
        offset,
        static_cast<uint32_t>(keyStreamData.size() - offset),
    };
  };
  const auto createMetadata =
      [&keyStreamData, &metadata](std::string_view data) -> MetadataSection {
    metadata.emplace_back(data);
    return MetadataSection{
        static_cast<uint64_t>(keyStreamData.size()),
        static_cast<uint32_t>(data.size()),
        CompressionType::Uncompressed,
        static_cast<uint32_t>(data.size()),
    };
  };
  writer->finishStripeGroup(writeData, createMetadata);
  const auto descriptor = writer->close(writeData, createMetadata);
  ASSERT_TRUE(descriptor.has_value());
  auto file =
      std::make_shared<velox::InMemoryReadFile>(keyStreamData + metadata.at(0));
  velox::io::ReaderOptions ioOptions{pool_.get()};
  ioOptions.setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
  ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  const auto index =
      clusterIndexFactory(descriptor->name)
          .createReader(
              Section{MetadataBuffer(toPinnedBuffer(
                  MetadataBuffer::decompress(
                      toBufferPtr(metadata.back(), pool_.get()),
                      CompressionType::Uncompressed,
                      pool_.get())))},
              pool_.get(),
              IndexLookup::Options{.file = file, .ioOptions = &ioOptions});
  ASSERT_EQ(index->layout(/*detail=*/true).partitions.at(0).numChunks, 4);

  const auto flatKeyEncoder =
      createNimbleIndexKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  std::vector<std::string> flatKeys;
  for (const auto& batch : {firstBatch, secondBatch}) {
    std::vector<std::string_view> encodedKeys;
    auto encodedKeyBuffer = velox::AlignedBuffer::allocate<char>(
        batch->estimateFlatSize(), pool_.get());
    flatKeyEncoder->encode(batch, encodedKeys, [&](size_t bytes) -> void* {
      velox::AlignedBuffer::reallocate<char>(&encodedKeyBuffer, bytes);
      return encodedKeyBuffer->asMutable<void>();
    });
    flatKeys.insert(flatKeys.end(), encodedKeys.begin(), encodedKeys.end());
  }
  const auto numRows = static_cast<uint32_t>(flatKeys.size());
  std::vector<std::string> trieKeys;
  auto keyCursor = index->keyCursor(RowRange{0, numRows});
  while (keyCursor->hasNext()) {
    trieKeys.emplace_back(keyCursor->next());
  }
  EXPECT_EQ(trieKeys, flatKeys);

  // Batches of keys cross the chunk boundaries mid-batch.
  for (const auto& [startRow, maxKeys] :
       std::vector<std::pair<uint32_t, size_t>>{{0, 8}, {1, 4}, {2, 3}}) {
    SCOPED_TRACE(fmt::format("startRow={} maxKeys={}", startRow, maxKeys));
    auto batchCursor = index->keyCursor(RowRange{startRow, numRows});
    std::vector<velox::BufferPtr> buffers;
    std::vector<std::string_view> keys;
    while (batchCursor->hasNext()) {
      batchCursor->next(maxKeys, keys, [&](size_t size) {
        return buffers
            .emplace_back(
                velox::AlignedBuffer::allocate<char>(size, pool_.get()))
            ->asMutable<void>();
      });
    }
    EXPECT_EQ(
        std::vector<std::string>(keys.begin(), keys.end()),
        std::vector<std::string>(flatKeys.begin() + startRow, flatKeys.end()));
  }

  auto encoder = velox::serializer::KeyEncoder::create(
      keyColumns,
      type,
      {velox::core::SortOrder{true, false},
       velox::core::SortOrder{true, false},
       velox::core::SortOrder{true, false}},
      pool_.get());
  struct TestParam {
    std::string testName;
    std::tuple<int64_t, std::string, int64_t> lower;
    bool lowerInclusive;
    std::tuple<int64_t, std::string, int64_t> upper;
    bool upperInclusive;
    uint32_t startRow;
    uint32_t endRow;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"point", {1, "a", 1}, true, {1, "a", 1}, true, 1, 2},
      {"one string", {1, "a", 0}, true, {1, "a", 9}, true, 1, 3},
      {"exclusive bounds", {1, "a", 2}, false, {2, "a", 5}, false, 3, 5},
      {"string followed by zero byte",
       {2, std::string("a\0", 2), 5},
       true,
       {2, std::string("a\0", 2), 5},
       true,
       6,
       7},
      {"absent strings", {1, "ab", 0}, true, {3, "a", 0}, true, 4, 7},
      {"every row", {0, "", 0}, true, {3, "c", 0}, false, 0, 8},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto bound =
        [&](const std::tuple<int64_t, std::string, int64_t>& values) {
          return makeRowVector(
              keyColumns,
              {makeFlatVector<int64_t>({std::get<0>(values)}),
               makeFlatVector<std::string>({std::get<1>(values)}),
               makeFlatVector<int64_t>({std::get<2>(values)})});
        };
    velox::serializer::IndexBounds bounds;
    bounds.indexColumns = keyColumns;
    bounds.set(
        velox::serializer::IndexBound{
            bound(testData.lower), testData.lowerInclusive},
        velox::serializer::IndexBound{
            bound(testData.upper), testData.upperInclusive});
    const auto result = index->lookup(*IndexLookup::LookupRequest::rangeScan(
        encoder->encodeIndexBounds(bounds)));
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);
    EXPECT_EQ(result[0][0].startRow, testData.startRow);
    EXPECT_EQ(result[0][0].endRow, testData.endRow);
  }
}

// A trie index validates the order of string keys bytewise, in the sort order
// of their column, within a batch and against the last key of the batch
// before, and prints their strings in hex. A descending column puts "abc"
// before "ab".
TEST_F(ClusterIndexWriterTest, trieRejectsUnorderedStringKeys) {
  const auto type = velox::ROW({{"col0", velox::VARCHAR()}});
  const auto config = buildTrieIndexConfig(
      {"col0"},
      {SortOrder{.ascending = true}},
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/false,
      /*maxRowsPerKeyChunk=*/1);
  {
    SCOPED_TRACE("within a batch");
    auto writer = createWriter(config, type, pool_.get());
    NIMBLE_ASSERT_USER_THROW(
        writer->write(
            makeRowVector({"col0"}, {makeFlatVector<std::string>({"b", "a"})})),
        "Encoded keys must be in ascending order. Key at index 1 (components: [0x61]) is less than key at index 0 (components: [0x62])");
  }
  {
    SCOPED_TRACE("across batches");
    auto writer = createWriter(config, type, pool_.get());
    writer->write(
        makeRowVector({"col0"}, {makeFlatVector<std::string>({"ab"})}));
    NIMBLE_ASSERT_USER_THROW(
        writer->write(
            makeRowVector({"col0"}, {makeFlatVector<std::string>({"a"})})),
        "(components: [0x61]) is less than key at index 0 (components: [0x6162])");
  }
  {
    SCOPED_TRACE("descending");
    auto writer = createWriter(
        buildTrieIndexConfig(
            {"col0"},
            {SortOrder{.ascending = false}},
            /*enforceKeyOrder=*/true,
            /*noDuplicateKey=*/false,
            /*maxRowsPerKeyChunk=*/1),
        type,
        pool_.get());
    writer->write(
        makeRowVector({"col0"}, {makeFlatVector<std::string>({"b", "ab"})}));
    NIMBLE_ASSERT_USER_THROW(
        writer->write(
            makeRowVector({"col0"}, {makeFlatVector<std::string>({"abc"})})),
        "(components: [0x616263]) is less than key at index 0 (components: [0x6162])");
  }
}

// A level stores a key column value as an unsigned integer in the order of the
// column: an integer with its sign bit flipped, false as 1 and true as 2, and
// every bit inverted for a descending column.
TEST_F(ClusterIndexWriterTest, normalizeTrieKeyValue) {
  const auto normalize = [](const auto& values, bool ascending) {
    std::vector<uint64_t> levels;
    levels.reserve(values.size());
    for (const auto value : values) {
      levels.emplace_back(TrieKeyFormat::normalizeKeyValue(value, ascending));
    }
    return levels;
  };
  {
    const std::array<bool, 2> values{false, true};
    EXPECT_EQ(
        normalize(values, /*ascending=*/true), (std::vector<uint64_t>{1, 2}));
    EXPECT_EQ(
        normalize(values, /*ascending=*/false),
        (std::vector<uint64_t>{0xFE, 0xFD}));
  }
  {
    const std::array<int8_t, 4> values{
        std::numeric_limits<int8_t>::min(),
        -1,
        0,
        std::numeric_limits<int8_t>::max()};
    EXPECT_EQ(
        normalize(values, /*ascending=*/true),
        (std::vector<uint64_t>{0x00, 0x7F, 0x80, 0xFF}));
    EXPECT_EQ(
        normalize(values, /*ascending=*/false),
        (std::vector<uint64_t>{0xFF, 0x80, 0x7F, 0x00}));
  }
  {
    const std::array<int16_t, 4> values{
        std::numeric_limits<int16_t>::min(),
        -1,
        0,
        std::numeric_limits<int16_t>::max()};
    EXPECT_EQ(
        normalize(values, /*ascending=*/true),
        (std::vector<uint64_t>{0x0000, 0x7FFF, 0x8000, 0xFFFF}));
    EXPECT_EQ(
        normalize(values, /*ascending=*/false),
        (std::vector<uint64_t>{0xFFFF, 0x8000, 0x7FFF, 0x0000}));
  }
  {
    const std::array<int32_t, 4> values{
        std::numeric_limits<int32_t>::min(),
        -1,
        0,
        std::numeric_limits<int32_t>::max()};
    EXPECT_EQ(
        normalize(values, /*ascending=*/true),
        (std::vector<uint64_t>{
            0x0000'0000, 0x7FFF'FFFF, 0x8000'0000, 0xFFFF'FFFF}));
    EXPECT_EQ(
        normalize(values, /*ascending=*/false),
        (std::vector<uint64_t>{
            0xFFFF'FFFF, 0x8000'0000, 0x7FFF'FFFF, 0x0000'0000}));
  }
  {
    const std::array<int64_t, 4> values{
        std::numeric_limits<int64_t>::min(),
        -1,
        0,
        std::numeric_limits<int64_t>::max()};
    EXPECT_EQ(
        normalize(values, /*ascending=*/true),
        (std::vector<uint64_t>{
            0x0000'0000'0000'0000,
            0x7FFF'FFFF'FFFF'FFFF,
            0x8000'0000'0000'0000,
            0xFFFF'FFFF'FFFF'FFFF}));
    EXPECT_EQ(
        normalize(values, /*ascending=*/false),
        (std::vector<uint64_t>{
            0xFFFF'FFFF'FFFF'FFFF,
            0x8000'0000'0000'0000,
            0x7FFF'FFFF'FFFF'FFFF,
            0x0000'0000'0000'0000}));
  }
}

// A trie index takes and returns the keys of its codec, in the order
// of the codec's comparator, across the chunks that those keys bound. It opens
// only with that comparator.
TEST_F(ClusterIndexWriterTest, trieIndexTakesTheKeysOfItsCodec) {
  const std::vector<std::string> keyColumns{"first", "second"};
  const auto type = velox::ROW(keyColumns, velox::BIGINT());
  const auto config = buildTrieIndexConfig(
      keyColumns,
      {SortOrder{.ascending = true}, SortOrder{.ascending = true}},
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/false,
      /*maxRowsPerKeyChunk=*/2);
  const std::shared_ptr<const TrieKeyCodec> keyCodec =
      std::make_shared<const InvertedKeyCodec>();
  auto writer =
      TrieClusterIndexWriter::create(*config, type, keyCodec, pool_.get());
  for (const auto& [first, second] :
       std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>>{
           {{1, 1}, {10, 10}},
           {{1, 2}, {20, 5}},
           {{2, 3}, {6, 1}},
       }) {
    writer->write(makeRowVector(
        keyColumns,
        {makeFlatVector<int64_t>(first), makeFlatVector<int64_t>(second)}));
  }

  std::string keyStreamData;
  std::vector<std::string> metadata;
  const auto writeData =
      [&keyStreamData](const std::vector<std::string_view>& segments)
      -> std::pair<uint64_t, uint32_t> {
    const auto offset = keyStreamData.size();
    for (const auto segment : segments) {
      keyStreamData.append(segment);
    }
    return {
        offset,
        static_cast<uint32_t>(keyStreamData.size() - offset),
    };
  };
  const auto createMetadata =
      [&keyStreamData, &metadata](std::string_view data) -> MetadataSection {
    metadata.emplace_back(data);
    return MetadataSection{
        static_cast<uint64_t>(keyStreamData.size()),
        static_cast<uint32_t>(data.size()),
        CompressionType::Uncompressed,
        static_cast<uint32_t>(data.size()),
    };
  };
  writer->finishStripeGroup(writeData, createMetadata);
  ASSERT_TRUE(writer->close(writeData, createMetadata).has_value());
  const auto makeRootSection = [&]() {
    return Section{MetadataBuffer(toPinnedBuffer(
        MetadataBuffer::decompress(
            toBufferPtr(metadata.back(), pool_.get()),
            CompressionType::Uncompressed,
            pool_.get())))};
  };
  auto file =
      std::make_shared<velox::InMemoryReadFile>(keyStreamData + metadata.at(0));
  velox::io::ReaderOptions ioOptions{pool_.get()};
  ioOptions.setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
  ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  IndexLookup::Options options{.file = file, .ioOptions = &ioOptions};

  {
    NIMBLE_ASSERT_THROW(
        TrieClusterIndex::create(
            makeRootSection(), keyCodec, pool_.get(), options),
        "Trie cluster index requires the key order of its codec");
  }
  options.keyComparator = keyCodec->keyComparator();
  const auto index = TrieClusterIndex::create(
      makeRootSection(), keyCodec, pool_.get(), options);
  ASSERT_EQ(index->layout(/*detail=*/true).partitions.at(0).numChunks, 3);

  // The codec's key of a row: the levels hold each BIGINT with its sign bit
  // flipped.
  const auto key = [&](int64_t first, int64_t second) {
    const std::vector<uint64_t> levels{
        std::bit_cast<uint64_t>(first) ^ (uint64_t{1} << 63),
        std::bit_cast<uint64_t>(second) ^ (uint64_t{1} << 63)};
    const std::vector<uint8_t> levelWidths{8, 8};
    return keyCodec->encodeKey(levels, levelWidths);
  };
  std::vector<std::string> keys;
  auto keyCursor = index->keyCursor(RowRange{0, 6});
  while (keyCursor->hasNext()) {
    keys.emplace_back(keyCursor->next());
  }
  EXPECT_EQ(
      keys,
      (std::vector<std::string>{
          key(1, 10),
          key(1, 10),
          key(1, 20),
          key(2, 5),
          key(2, 6),
          key(3, 1)}));

  struct TestParam {
    std::string testName;
    std::string lowerKey;
    std::string upperKey;
    uint32_t startRow;
    uint32_t endRow;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"first chunk", key(1, 10), key(1, 11), 0, 2},
      {"second chunk", key(2, 5), key(2, 6), 3, 4},
      {"third chunk", key(3, 1), key(3, 2), 5, 6},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto result = index->lookup(*IndexLookup::LookupRequest::rangeScan({
        velox::serializer::EncodedKeyBounds{
            .lowerKey = testData.lowerKey,
            .upperKey = testData.upperKey,
        },
    }));
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);
    EXPECT_EQ(result[0][0].startRow, testData.startRow);
    EXPECT_EQ(result[0][0].endRow, testData.endRow);
  }
}

// Returns the key that 'keyEncoder' writes for each row of 'rows'.
std::vector<std::string> encodeKeys(
    IndexKeyEncoder& keyEncoder,
    const velox::RowVectorPtr& rows,
    velox::memory::MemoryPool* pool) {
  std::vector<std::string_view> encodedKeys;
  auto buffer =
      velox::AlignedBuffer::allocate<char>(rows->estimateFlatSize(), pool);
  keyEncoder.encode(rows, encodedKeys, [&](size_t bytes) -> void* {
    velox::AlignedBuffer::reallocate<char>(&buffer, bytes);
    return buffer->asMutable<void>();
  });
  return {encodedKeys.begin(), encodedKeys.end()};
}

// Returns the lower and the upper key of each row of the bounds from 'lower'
// to 'upper' that 'keyEncoder' writes.
std::vector<std::pair<std::optional<std::string>, std::optional<std::string>>>
encodeBounds(
    IndexKeyEncoder& keyEncoder,
    const std::vector<std::string>& keyColumns,
    velox::serializer::IndexBound lower,
    velox::serializer::IndexBound upper) {
  velox::serializer::IndexBounds bounds;
  bounds.indexColumns = keyColumns;
  bounds.set(std::move(lower), std::move(upper));
  std::vector<std::pair<std::optional<std::string>, std::optional<std::string>>>
      keys;
  for (auto& encodedBounds : keyEncoder.encodeIndexBounds(bounds)) {
    keys.emplace_back(
        std::move(encodedBounds.lowerKey), std::move(encodedBounds.upperKey));
  }
  return keys;
}

// The built-in trie index has the default key format, whose key encoder
// writes the keys and the lookup bounds of the Velox key encoder byte for byte.
// An exclusive lower bound and an inclusive upper bound move to the next values
// in sort order, carrying into the columns before. An inclusive upper bound on
// the last values has no upper key, and an exclusive lower bound on them fails.
// The key encoder requires a sort order for each key column.
TEST_F(ClusterIndexWriterTest, trieFactoryKeyEncoderWritesNimbleKeys) {
  const auto& factory = clusterIndexFactory(kTrieClusterIndexName);
  ASSERT_NE(dynamic_cast<const TrieClusterIndexFactory*>(&factory), nullptr);
  EXPECT_EQ(factory.keyComparator(), nullptr);

  const std::vector<std::string> keyColumns{"tinyKey", "smallKey", "bigKey"};
  const std::vector<SortOrder> sortOrders{
      SortOrder{.ascending = true},
      SortOrder{.ascending = false},
      SortOrder{.ascending = true},
  };
  const auto type = velox::ROW({
      {keyColumns[0], velox::TINYINT()},
      {keyColumns[1], velox::SMALLINT()},
      {keyColumns[2], velox::BIGINT()},
  });
  const auto encoder =
      factory.createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  const auto nimbleEncoder =
      createNimbleIndexKeyEncoder(keyColumns, type, sortOrders, pool_.get());

  // The third row carries from its last column into its first, whose next
  // value follows. Every column of the last row has its last value in sort
  // order.
  constexpr auto kMaxTiny = std::numeric_limits<int8_t>::max();
  constexpr auto kMinSmall = std::numeric_limits<int16_t>::min();
  constexpr auto kMaxBig = std::numeric_limits<int64_t>::max();
  const auto rows = makeRowVector(
      keyColumns,
      {makeFlatVector<int8_t>({-5, 7, 7, kMaxTiny}),
       makeFlatVector<int16_t>({100, 3, kMinSmall, kMinSmall}),
       makeFlatVector<int64_t>({0, -1, kMaxBig, kMaxBig})});
  EXPECT_EQ(
      encodeKeys(*encoder, rows, pool_.get()),
      encodeKeys(*nimbleEncoder, rows, pool_.get()));

  {
    const auto keys = encodeBounds(
        *encoder,
        keyColumns,
        velox::serializer::IndexBound{rows, true},
        velox::serializer::IndexBound{rows, true});
    EXPECT_EQ(
        keys,
        encodeBounds(
            *nimbleEncoder,
            keyColumns,
            velox::serializer::IndexBound{rows, true},
            velox::serializer::IndexBound{rows, true}));
    ASSERT_EQ(keys.size(), 4);
    EXPECT_FALSE(keys.back().second.has_value());
  }
  {
    const auto leadingRows = makeRowVector(
        keyColumns,
        {makeFlatVector<int8_t>({-5, 7, 7}),
         makeFlatVector<int16_t>({100, 3, kMinSmall}),
         makeFlatVector<int64_t>({0, -1, kMaxBig})});
    EXPECT_EQ(
        encodeBounds(
            *encoder,
            keyColumns,
            velox::serializer::IndexBound{leadingRows, false},
            velox::serializer::IndexBound{leadingRows, false}),
        encodeBounds(
            *nimbleEncoder,
            keyColumns,
            velox::serializer::IndexBound{leadingRows, false},
            velox::serializer::IndexBound{leadingRows, false}));
  }
  {
    const auto lastRow = makeRowVector(
        keyColumns,
        {makeFlatVector<int8_t>({kMaxTiny}),
         makeFlatVector<int16_t>({kMinSmall}),
         makeFlatVector<int64_t>({kMaxBig})});
    NIMBLE_ASSERT_USER_THROW(
        encodeBounds(
            *encoder,
            keyColumns,
            velox::serializer::IndexBound{lastRow, false},
            velox::serializer::IndexBound{lastRow, true}),
        "Exclusive lower bound of a trie index has no next key");
  }
  {
    NIMBLE_ASSERT_USER_THROW(
        factory.createKeyEncoder(keyColumns, type, {}, pool_.get()),
        "Trie index key encoder requires a sort order for each key column");
  }
}

// With string key columns, ascending or descending, the key encoder of the
// built-in trie index writes the keys and the lookup bounds of the Velox key
// encoder byte for byte. The next value of an ascending string is the string
// followed by a zero byte, and of a descending string the string without its
// last zero byte, so the carry from a TINYINT at its last value stops at the
// string before it.
TEST_F(ClusterIndexWriterTest, trieFactoryKeyEncoderWritesNimbleStringKeys) {
  const auto& factory = clusterIndexFactory(kTrieClusterIndexName);
  const std::vector<std::string> keyColumns{
      "stringKey", "binaryKey", "tinyKey"};
  const auto type = velox::ROW({
      {keyColumns[0], velox::VARCHAR()},
      {keyColumns[1], velox::VARBINARY()},
      {keyColumns[2], velox::TINYINT()},
  });
  constexpr auto kMinTiny = std::numeric_limits<int8_t>::min();
  constexpr auto kMaxTiny = std::numeric_limits<int8_t>::max();
  struct TestParam {
    std::vector<bool> ascending;

    std::string debugString() const {
      return fmt::format("ascending [{}]", fmt::join(ascending, ", "));
    }
  };
  for (const auto& testData : std::vector<TestParam>{
           {{true, true, true}},
           {{false, false, false}},
           {{true, false, true}},
           {{false, true, false}}}) {
    SCOPED_TRACE(testData.debugString());
    std::vector<SortOrder> sortOrders;
    sortOrders.reserve(testData.ascending.size());
    for (const bool ascending : testData.ascending) {
      sortOrders.push_back(SortOrder{.ascending = ascending});
    }
    const auto encoder =
        factory.createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
    const auto nimbleEncoder =
        createNimbleIndexKeyEncoder(keyColumns, type, sortOrders, pool_.get());
    // The last value of the TINYINT in the order of its column, which carries
    // into the string before it.
    const int8_t lastTiny = testData.ascending[2] ? kMaxTiny : kMinTiny;
    // Each binary string ends with a zero byte, the only descending strings
    // with a next value, so Velox's key encoder moves every bound.
    const auto rows = makeRowVector(
        keyColumns,
        {makeFlatVector<std::string>(
             {"",
              "a",
              std::string("\0\x01\xff", 3),
              "a string past the inline size"}),
         makeFlatVector<std::string>(
             {std::string("x\0", 2),
              std::string("\0", 1),
              std::string("\x01\0", 2),
              std::string("y\xff\0", 3)},
             velox::VARBINARY()),
         makeFlatVector<int8_t>({-5, lastTiny, 0, lastTiny})});
    EXPECT_EQ(
        encodeKeys(*encoder, rows, pool_.get()),
        encodeKeys(*nimbleEncoder, rows, pool_.get()));
    for (const bool lowerInclusive : {true, false}) {
      for (const bool upperInclusive : {true, false}) {
        SCOPED_TRACE(
            fmt::format(
                "lowerInclusive {}, upperInclusive {}",
                lowerInclusive,
                upperInclusive));
        EXPECT_EQ(
            encodeBounds(
                *encoder,
                keyColumns,
                velox::serializer::IndexBound{rows, lowerInclusive},
                velox::serializer::IndexBound{rows, upperInclusive}),
            encodeBounds(
                *nimbleEncoder,
                keyColumns,
                velox::serializer::IndexBound{rows, lowerInclusive},
                velox::serializer::IndexBound{rows, upperInclusive}));
      }
    }
  }
}

// A descending string that does not end with a zero byte has no next string,
// so Velox's key encoder cannot move a bound past it. The trie key encoder
// moves such a bound past every key with the levels up to the string: the key
// of those levels followed by 01, the null indicator of a null, which sorts
// after every value. This holds for an exclusive lower bound and an inclusive
// upper bound, with the string last or before integral levels at their last
// values.
TEST_F(
    ClusterIndexWriterTest,
    trieFactoryKeyEncoderMovesPastDescendingStrings) {
  const auto& factory = clusterIndexFactory(kTrieClusterIndexName);
  const std::vector<std::string> keyColumns{"bigKey", "stringKey", "tinyKey"};
  const auto type = velox::ROW({
      {keyColumns[0], velox::BIGINT()},
      {keyColumns[1], velox::VARCHAR()},
      {keyColumns[2], velox::TINYINT()},
  });
  const std::vector<SortOrder> sortOrders{
      SortOrder{.ascending = true},
      SortOrder{.ascending = false},
      SortOrder{.ascending = true}};
  const auto encoder =
      factory.createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  const auto leadingType = velox::ROW(
      {{keyColumns[0], velox::BIGINT()}, {keyColumns[1], velox::VARCHAR()}});
  const auto leadingEncoder = createNimbleIndexKeyEncoder(
      {keyColumns[0], keyColumns[1]},
      leadingType,
      {sortOrders[0], sortOrders[1]},
      pool_.get());

  constexpr auto kMaxTiny = std::numeric_limits<int8_t>::max();
  const std::vector<std::string> strings{
      "", "ab", std::string("a\0b", 3), "\xff"};
  const auto rows = makeRowVector(
      keyColumns,
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<std::string>(strings),
       makeFlatVector<int8_t>({kMaxTiny, kMaxTiny, kMaxTiny, kMaxTiny})});
  std::vector<std::string> expectedKeys;
  for (const auto& key : encodeKeys(
           *leadingEncoder,
           makeRowVector(
               {keyColumns[0], keyColumns[1]},
               {makeFlatVector<int64_t>({1, 2, 3, 4}),
                makeFlatVector<std::string>(strings)}),
           pool_.get())) {
    expectedKeys.push_back(key + '\x01');
  }
  const auto bounds = encodeBounds(
      *encoder,
      keyColumns,
      velox::serializer::IndexBound{rows, false},
      velox::serializer::IndexBound{rows, true});
  ASSERT_EQ(bounds.size(), expectedKeys.size());
  for (size_t row = 0; row < bounds.size(); ++row) {
    SCOPED_TRACE(row);
    EXPECT_EQ(bounds[row].first, expectedKeys[row]);
    EXPECT_EQ(bounds[row].second, expectedKeys[row]);
  }
}

// A trie index with string key columns finds the rows that a flat index over
// the same rows finds: for every point lookup, present or absent, and every
// range with inclusive or exclusive bounds, from the trie key encoder. Both
// return the keys of the Velox key encoder. String levels come first, in the
// middle and last, ascending and descending among integral levels of either
// order, over several chunks with repeated keys. Where Velox's key encoder can
// move a bound, its bounds equal those of the trie key encoder.
TEST_F(ClusterIndexWriterTest, trieMatchesFlatIndexOnStringKeys) {
  using namespace std::string_literals;
  const std::vector<std::string> strings{
      ""s,
      "\0"s,
      "\x01"s,
      "a"s,
      "a\0"s,
      "a\x01"
      "b"s,
      "ab"s,
      "abc"s,
      "a string past the inline size"s,
      "\xff"s,
      "\xff\0"s};
  const std::vector<std::string> absentStrings{
      "0"s, "ab\0"s, "b"s, "\xff\xff"s};
  const std::vector<int64_t> ints{-7, 0, 3, 100};
  const std::vector<int64_t> absentInts{-8, 1, 101};
  struct TestParam {
    std::string name;
    velox::RowTypePtr type;
    std::vector<bool> ascending;

    std::string debugString() const {
      return fmt::format(
          "{}, ascending [{}]", name, fmt::join(ascending, ", "));
    }
  };
  const std::vector<TestParam> testSettings{
      {"string middle",
       velox::ROW(
           {{"partId", velox::BIGINT()},
            {"paramKey", velox::VARCHAR()},
            {"version", velox::BIGINT()}}),
       {true, false, false}},
      {"string first and last",
       velox::ROW({{"first", velox::VARCHAR()}, {"second", velox::VARCHAR()}}),
       {false, true}},
      {"string last",
       velox::ROW({{"id", velox::INTEGER()}, {"name", velox::VARBINARY()}}),
       {false, false}},
      {"string first",
       velox::ROW({{"name", velox::VARCHAR()}, {"id", velox::BIGINT()}}),
       {false, true}},
  };
  std::mt19937 rng{3};
  // The bounds that Velox's key encoder writes too, and the bounds that only
  // the trie key encoder writes.
  uint32_t numVeloxBounds{0};
  uint32_t numTrieOnlyBounds{0};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto& type = testData.type;
    const auto numColumns = type->size();
    const auto& keyColumns = type->names();
    std::vector<SortOrder> sortOrders;
    sortOrders.reserve(testData.ascending.size());
    for (const bool ascending : testData.ascending) {
      sortOrders.push_back(SortOrder{.ascending = ascending});
    }
    const auto isString = [&](uint32_t column) {
      return type->childAt(column)->isVarchar() ||
          type->childAt(column)->isVarbinary();
    };
    // A row holds each integer in 'ints' and each string in 'strings', one
    // entry per column.
    struct Row {
      std::vector<int64_t> ints;
      std::vector<std::string> strings;
    };
    const auto makeRows = [&](const std::vector<Row>& values) {
      std::vector<velox::VectorPtr> children;
      for (uint32_t column = 0; column < numColumns; ++column) {
        if (isString(column)) {
          std::vector<std::string> columnValues;
          columnValues.reserve(values.size());
          for (const auto& row : values) {
            columnValues.push_back(row.strings[column]);
          }
          children.push_back(
              makeFlatVector<std::string>(columnValues, type->childAt(column)));
          continue;
        }
        std::vector<int64_t> columnValues;
        columnValues.reserve(values.size());
        for (const auto& row : values) {
          columnValues.push_back(row.ints[column]);
        }
        if (type->childAt(column)->kind() == velox::TypeKind::INTEGER) {
          children.push_back(
              makeFlatVector<int32_t>(std::vector<int32_t>(
                  columnValues.begin(), columnValues.end())));
        } else {
          children.push_back(makeFlatVector<int64_t>(columnValues));
        }
      }
      return makeRowVector(keyColumns, children);
    };
    std::vector<Row> rows(300);
    for (auto& row : rows) {
      row.ints.resize(numColumns);
      row.strings.resize(numColumns);
      for (uint32_t column = 0; column < numColumns; ++column) {
        row.ints[column] = ints[rng() % ints.size()];
        row.strings[column] = strings[rng() % strings.size()];
      }
    }
    std::sort(rows.begin(), rows.end(), [&](const Row& lhs, const Row& rhs) {
      for (uint32_t column = 0; column < numColumns; ++column) {
        const auto comparison = isString(column)
            ? lhs.strings[column].compare(rhs.strings[column])
            : (lhs.ints[column] > rhs.ints[column]) -
                (lhs.ints[column] < rhs.ints[column]);
        if (comparison != 0) {
          return sortOrders[column].ascending ? comparison < 0 : comparison > 0;
        }
      }
      return false;
    });
    // Two batches, so the writer keeps the order of the keys across them.
    const auto firstBatch = makeRows({rows.begin(), rows.begin() + 150});
    const auto secondBatch = makeRows({rows.begin() + 150, rows.end()});

    const auto trieIndex = openIndex(writeIndex(
        buildTrieIndexConfig(
            keyColumns,
            sortOrders,
            /*enforceKeyOrder=*/true,
            /*noDuplicateKey=*/false,
            /*maxRowsPerKeyChunk=*/40),
        type,
        {firstBatch, secondBatch}));
    const auto flatIndex = openIndex(writeIndex(
        buildIndexConfig(
            keyColumns,
            EncodingLayout{
                EncodingType::Prefix, {}, CompressionType::Uncompressed},
            sortOrders,
            /*enforceKeyOrder=*/true,
            /*noDuplicateKey=*/false,
            /*maxRowsPerKeyChunk=*/40),
        type,
        {firstBatch, secondBatch}));
    ASSERT_GT(trieIndex->layout(/*detail=*/true).partitions.at(0).numChunks, 3);

    const auto veloxEncoder =
        createNimbleIndexKeyEncoder(keyColumns, type, sortOrders, pool_.get());
    std::vector<std::string> keys;
    for (const auto& batch : {firstBatch, secondBatch}) {
      const auto batchKeys = encodeKeys(*veloxEncoder, batch, pool_.get());
      keys.insert(keys.end(), batchKeys.begin(), batchKeys.end());
    }
    ASSERT_TRUE(std::is_sorted(keys.begin(), keys.end()));
    const auto numRows = static_cast<uint32_t>(keys.size());
    for (const auto* index : {trieIndex.get(), flatIndex.get()}) {
      std::vector<std::string> cursorKeys;
      auto cursor = index->keyCursor(RowRange{0, numRows});
      while (cursor->hasNext()) {
        cursorKeys.emplace_back(cursor->next());
      }
      EXPECT_EQ(cursorKeys, keys);
    }

    // A lookup reuses a chunk that nothing holds any more, not one that a
    // cursor still reads: cursors over every chunk stay valid while lookups
    // decode the other chunks.
    for (const auto* index : {trieIndex.get(), flatIndex.get()}) {
      std::vector<std::unique_ptr<KeyCursor>> cursors;
      for (uint32_t row = 0; row < numRows; row += 25) {
        cursors.push_back(index->keyCursor(RowRange{row, numRows}));
        EXPECT_EQ(cursors.back()->next(), keys[row]);
      }
      for (uint32_t row = 0; row < numRows; ++row) {
        EXPECT_EQ(
            index->keyAtRow((row * 37) % numRows), keys[(row * 37) % numRows]);
      }
      for (size_t i = 0; i < cursors.size(); ++i) {
        EXPECT_EQ(cursors[i]->next(), keys[i * 25 + 1]);
      }
    }

    // The levels of the trie, which the cursor passes for ranges that lie in
    // one key chunk or cross several, are those that the codec parses from the
    // keys.
    std::vector<uint8_t> levelWidths;
    levelWidths.reserve(numColumns);
    for (uint32_t column = 0; column < numColumns; ++column) {
      levelWidths.push_back(
          isString(column) ? TrieKeyFormat::kStringLevelWidth
              : type->childAt(column)->kind() == velox::TypeKind::INTEGER
              ? sizeof(int32_t)
              : sizeof(int64_t));
    }
    for (const auto& rowRange :
         {RowRange{0, numRows}, RowRange{35, 45}, RowRange{41, 60}}) {
      for (const size_t maxKeys : {7, 1'000}) {
        SCOPED_TRACE(
            fmt::format("{}, maxKeys {}", rowRange.toString(), maxKeys));
        const auto cursor = trieIndex->keyCursor(rowRange);
        auto row = rowRange.startRow;
        while (cursor->hasNext()) {
          const auto batchStart = row;
          ASSERT_TRUE(cursor->nextLevels(
              maxKeys,
              [&](size_t numKeys,
                  std::span<const uint64_t> levels,
                  std::span<const std::string_view> levelStrings) {
                ASSERT_EQ(levels.size(), numKeys * numColumns);
                ASSERT_EQ(levelStrings.size(), levels.size());
                std::vector<uint64_t> keyLevels(numColumns);
                std::vector<std::string_view> keyStrings(numColumns);
                velox::BufferPtr buffer;
                for (size_t key = 0; key < numKeys; ++key, ++row) {
                  nimbleKeyCodec()->parseKey(
                      keys.at(row),
                      levelWidths,
                      sortOrders,
                      pool_.get(),
                      keyLevels,
                      keyStrings,
                      buffer);
                  for (uint32_t column = 0; column < numColumns; ++column) {
                    const auto entry = key * numColumns + column;
                    if (isString(column)) {
                      EXPECT_EQ(levelStrings[entry], keyStrings[column]);
                    } else {
                      EXPECT_EQ(levels[entry], keyLevels[column]);
                    }
                  }
                }
              }));
          EXPECT_EQ(
              row - batchStart,
              std::min<size_t>(maxKeys, rowRange.endRow - batchStart));
        }
        EXPECT_EQ(row, rowRange.endRow);
      }
    }

    // The smallest and the largest value of integral 'column'.
    const auto extremes = [&](uint32_t column) {
      return type->childAt(column)->kind() == velox::TypeKind::INTEGER
          ? std::pair<
                int64_t,
                int64_t>{std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()}
          : std::pair<int64_t, int64_t>{
                std::numeric_limits<int64_t>::min(),
                std::numeric_limits<int64_t>::max()};
    };
    // Probes: every row, and sampled rows with one column replaced by each
    // value, present or absent. The extremes of an integral column make a
    // bound carry into the column before it.
    std::vector<Row> probes{rows.begin(), rows.end()};
    for (size_t row = 0; row < rows.size(); row += 15) {
      for (uint32_t column = 0; column < numColumns; ++column) {
        if (isString(column)) {
          for (const auto& values : {strings, absentStrings}) {
            for (const auto& value : values) {
              probes.push_back(rows[row]);
              probes.back().strings[column] = value;
            }
          }
          continue;
        }
        const auto [smallest, largest] = extremes(column);
        for (const auto& values :
             {ints, absentInts, std::vector<int64_t>{smallest, largest}}) {
          for (const auto value : values) {
            probes.push_back(rows[row]);
            probes.back().ints[column] = value;
          }
        }
      }
    }
    const auto probeRows = makeRows(probes);
    const auto probeKeys = encodeKeys(*veloxEncoder, probeRows, pool_.get());

    // Returns the rows of each lookup of 'request' in 'index', one range per
    // lookup, empty when none.
    const auto lookupRows = [&](const ClusterIndexBase& index,
                                const IndexLookup::LookupRequest& request) {
      const auto result = index.lookup(request);
      std::vector<std::pair<uint32_t, uint32_t>> rowRanges;
      for (uint32_t i = 0; i < result.size(); ++i) {
        std::pair<uint32_t, uint32_t> merged{0, 0};
        for (const auto& range : result[i]) {
          if (range.endRow == range.startRow) {
            continue;
          }
          EXPECT_TRUE(
              merged.second == merged.first || merged.second == range.startRow);
          merged = merged.second == merged.first
              ? std::pair{range.startRow, range.endRow}
              : std::pair{merged.first, range.endRow};
        }
        rowRanges.push_back(merged);
      }
      return rowRanges;
    };
    // Returns the rows from the first key at or after 'lower' to the first key
    // at or after 'upper', or the end without it.
    const auto expectedRows = [&](const std::optional<std::string>& lower,
                                  const std::optional<std::string>& upper) {
      const auto begin = lower.has_value()
          ? std::lower_bound(keys.begin(), keys.end(), *lower) - keys.begin()
          : 0;
      const auto end = upper.has_value()
          ? std::lower_bound(keys.begin(), keys.end(), *upper) - keys.begin()
          : static_cast<int64_t>(keys.size());
      return begin < end
          ? std::pair{static_cast<uint32_t>(begin), static_cast<uint32_t>(end)}
          : std::pair<uint32_t, uint32_t>{0, 0};
    };

    {
      SCOPED_TRACE("point lookups");
      const auto request = IndexLookup::LookupRequest::pointLookup(probeKeys);
      const auto trieRows = lookupRows(*trieIndex, *request);
      EXPECT_EQ(trieRows, lookupRows(*flatIndex, *request));
      // A point lookup of either index reads only the chunk where the rows of
      // its key start, so it returns the rows of a repeated key up to the end
      // of that chunk. A range scan returns all of them.
      for (size_t i = 0; i < probeKeys.size(); ++i) {
        const auto expected = expectedRows(probeKeys[i], probeKeys[i] + '\0');
        EXPECT_EQ(trieRows[i].first, expected.first);
        EXPECT_EQ(trieRows[i].second == 0, expected.second == 0);
        EXPECT_LE(trieRows[i].second, expected.second);
      }
    }

    // Returns whether Velox's key encoder can move the bound of 'row' to its
    // next key: the carry from the last column over the columns at their last
    // values in the order of the index reaches no descending string that does
    // not end with a zero byte.
    const auto veloxCanMove = [&](const Row& row) {
      for (auto column = numColumns; column-- > 0;) {
        if (isString(column)) {
          return sortOrders[column].ascending ||
              (!row.strings[column].empty() &&
               row.strings[column].back() == '\0');
        }
        const auto [smallest, largest] = extremes(column);
        if (row.ints[column] !=
            (sortOrders[column].ascending ? largest : smallest)) {
          return true;
        }
      }
      return true;
    };
    const auto trieEncoder =
        clusterIndexFactory(kTrieClusterIndexName)
            .createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
    for (const bool lowerInclusive : {true, false}) {
      for (const bool upperInclusive : {true, false}) {
        SCOPED_TRACE(
            fmt::format(
                "lowerInclusive {}, upperInclusive {}",
                lowerInclusive,
                upperInclusive));
        velox::serializer::IndexBounds bounds;
        bounds.indexColumns = keyColumns;
        bounds.set(
            velox::serializer::IndexBound{probeRows, lowerInclusive},
            velox::serializer::IndexBound{probeRows, upperInclusive});
        const auto encodedBounds = trieEncoder->encodeIndexBounds(bounds);
        const auto request =
            IndexLookup::LookupRequest::rangeScan(encodedBounds);
        const auto trieRows = lookupRows(*trieIndex, *request);
        EXPECT_EQ(trieRows, lookupRows(*flatIndex, *request));
        for (size_t i = 0; i < encodedBounds.size(); ++i) {
          EXPECT_EQ(
              trieRows[i],
              expectedRows(
                  encodedBounds[i].lowerKey, encodedBounds[i].upperKey));
        }

        // Velox's key encoder writes the same bounds for the rows whose bound
        // it can move, and fails on the others.
        const bool moves = !lowerInclusive || upperInclusive;
        std::vector<Row> veloxProbes;
        std::copy_if(
            probes.begin(),
            probes.end(),
            std::back_inserter(veloxProbes),
            [&](const Row& row) { return !moves || veloxCanMove(row); });
        numTrieOnlyBounds += probes.size() - veloxProbes.size();
        numVeloxBounds += veloxProbes.size();
        velox::serializer::IndexBounds veloxBounds;
        veloxBounds.indexColumns = keyColumns;
        const auto veloxProbeRows = makeRows(veloxProbes);
        veloxBounds.set(
            velox::serializer::IndexBound{veloxProbeRows, lowerInclusive},
            velox::serializer::IndexBound{veloxProbeRows, upperInclusive});
        const auto expectedBounds = trieEncoder->encodeIndexBounds(veloxBounds);
        const auto veloxEncodedBounds =
            veloxEncoder->encodeIndexBounds(veloxBounds);
        ASSERT_EQ(veloxEncodedBounds.size(), expectedBounds.size());
        for (size_t i = 0; i < expectedBounds.size(); ++i) {
          EXPECT_EQ(veloxEncodedBounds[i].lowerKey, expectedBounds[i].lowerKey);
          EXPECT_EQ(veloxEncodedBounds[i].upperKey, expectedBounds[i].upperKey);
        }
      }
    }
  }
  EXPECT_GT(numVeloxBounds, 0);
  EXPECT_GT(numTrieOnlyBounds, 0);
}

TEST_F(ClusterIndexWriterTest, trieRejectsNullStringKeys) {
  const std::vector<std::string> keyColumns{"col0"};
  const auto type = velox::ROW({{keyColumns[0], velox::VARCHAR()}});
  const std::vector<SortOrder> sortOrders{SortOrder{.ascending = true}};
  const auto rows = makeRowVector(
      keyColumns, {makeNullableFlatVector<std::string>({std::nullopt, "a"})});

  const auto writer = createWriter(
      buildTrieIndexConfig(keyColumns, sortOrders, /*enforceKeyOrder=*/true),
      type,
      pool_.get());
  NIMBLE_ASSERT_USER_THROW(
      writer->write(rows),
      "Null value not allowed in index key column at index 0: found 1 null(s)");

  const auto encoder =
      clusterIndexFactory(kTrieClusterIndexName)
          .createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  const std::string message{"Trie key column must not be null: 'col0'."};
  NIMBLE_ASSERT_USER_THROW(encodeKeys(*encoder, rows, pool_.get()), message);
  NIMBLE_ASSERT_USER_THROW(
      encodeBounds(
          *encoder,
          keyColumns,
          velox::serializer::IndexBound{rows, /*inclusive=*/true},
          velox::serializer::IndexBound{rows, /*inclusive=*/true}),
      message);
}

// A trie needs the sort order of each key column, so an index without them is a
// corrupt file.
TEST_F(ClusterIndexWriterTest, trieRejectsMissingSortOrders) {
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(serialization::CreateClusterIndex(builder));
  NIMBLE_ASSERT_FILE_THROW(
      trieSortOrders(*flatbuffers::GetRoot<serialization::ClusterIndex>(
          builder.GetBufferPointer())),
      "Trie cluster index has no sort orders");
}

// A codec without the string overloads throws at the first key of a string
// column that the writer or the key encoder writes.
TEST_F(ClusterIndexWriterTest, trieRejectsUnsupportedStringColumns) {
  const auto type = velox::ROW({{"col0", velox::VARCHAR()}});
  const TrieClusterIndexFactory factory{
      "test.inverted_keys", std::make_shared<const InvertedKeyCodec>()};
  const std::vector<SortOrder> sortOrders{SortOrder{.ascending = true}};
  const auto config = ClusterIndexConfigBuilder{factory.name()}
                          .withKeyColumns({"col0"})
                          .withSortOrders(sortOrders)
                          .withEnforceKeyOrder(true)
                          .build();
  const auto rows =
      makeRowVector({"col0"}, {makeFlatVector<std::string>({"a"})});
  const auto writer =
      factory.createWriter(*config, type, pool_.get(), /*options=*/{});
  writer->write(rows);
  NIMBLE_ASSERT_THROW(
      writer->finishStripeGroup(
          [](const auto& /*segments*/) {
            return std::pair<uint64_t, uint32_t>{};
          },
          [](std::string_view /*metadata*/) {
            return MetadataSection{0, 0, CompressionType::Uncompressed, 0};
          }),
      "Trie key codec does not support string levels.");
  const auto encoder =
      factory.createKeyEncoder({"col0"}, type, sortOrders, pool_.get());
  NIMBLE_ASSERT_THROW(
      encodeKeys(*encoder, rows, pool_.get()),
      "Trie key codec does not support string levels.");
}

// A trie index factory with its own key codec makes every part of the
// index use it: its writer writes those keys, and its reader opens with their
// order, which the caller does not pass. Its key encoder writes the keys that
// the key cursor returns, and lookup bounds that find their rows.
TEST_F(ClusterIndexWriterTest, trieFactoryUsesItsKeyFormat) {
  const TrieClusterIndexFactory factory{
      "test.inverted_keys", std::make_shared<const InvertedKeyCodec>()};
  EXPECT_NE(factory.keyComparator(), nullptr);

  const std::vector<std::string> keyColumns{"first", "second"};
  const std::vector<SortOrder> sortOrders{
      SortOrder{.ascending = true}, SortOrder{.ascending = true}};
  const auto type = velox::ROW(keyColumns, velox::BIGINT());
  const auto config = ClusterIndexConfigBuilder{factory.name()}
                          .withKeyColumns(keyColumns)
                          .withSortOrders(sortOrders)
                          .withEnforceKeyOrder(true)
                          .withMaxRowsPerKeyChunk(2)
                          .build();
  const auto rows = makeRowVector(
      keyColumns,
      {makeFlatVector<int64_t>({1, 1, 2, 3}),
       makeFlatVector<int64_t>({10, 20, 5, 1})});
  auto writer = factory.createWriter(
      *config,
      type,
      pool_.get(),
      /*options=*/{});
  writer->write(rows);

  std::string keyStreamData;
  std::vector<std::string> metadata;
  const auto writeData =
      [&keyStreamData](const std::vector<std::string_view>& segments)
      -> std::pair<uint64_t, uint32_t> {
    const auto offset = keyStreamData.size();
    for (const auto segment : segments) {
      keyStreamData.append(segment);
    }
    return {
        offset,
        static_cast<uint32_t>(keyStreamData.size() - offset),
    };
  };
  const auto createMetadata =
      [&keyStreamData, &metadata](std::string_view data) -> MetadataSection {
    metadata.emplace_back(data);
    return MetadataSection{
        static_cast<uint64_t>(keyStreamData.size()),
        static_cast<uint32_t>(data.size()),
        CompressionType::Uncompressed,
        static_cast<uint32_t>(data.size()),
    };
  };
  writer->finishStripeGroup(writeData, createMetadata);
  ASSERT_TRUE(writer->close(writeData, createMetadata).has_value());
  auto file =
      std::make_shared<velox::InMemoryReadFile>(keyStreamData + metadata.at(0));
  velox::io::ReaderOptions ioOptions{pool_.get()};
  ioOptions.setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
  ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  const auto index = factory.createReader(
      Section{MetadataBuffer(toPinnedBuffer(
          MetadataBuffer::decompress(
              toBufferPtr(metadata.back(), pool_.get()),
              CompressionType::Uncompressed,
              pool_.get())))},
      pool_.get(),
      IndexLookup::Options{.file = file, .ioOptions = &ioOptions});
  ASSERT_EQ(index->layout(/*detail=*/true).partitions.at(0).numChunks, 2);

  const auto encoder =
      factory.createKeyEncoder(keyColumns, type, sortOrders, pool_.get());
  std::vector<std::string> cursorKeys;
  auto keyCursor = index->keyCursor(RowRange{0, 4});
  while (keyCursor->hasNext()) {
    cursorKeys.emplace_back(keyCursor->next());
  }
  EXPECT_EQ(encodeKeys(*encoder, rows, pool_.get()), cursorKeys);

  struct TestParam {
    std::string testName;
    std::pair<int64_t, int64_t> lower;
    bool lowerInclusive;
    std::pair<int64_t, int64_t> upper;
    bool upperInclusive;
    uint32_t startRow;
    uint32_t endRow;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"point", {1, 20}, true, {1, 20}, true, 1, 2},
      {"exclusive lower", {1, 10}, false, {2, 5}, true, 1, 3},
      {"exclusive upper", {1, 10}, true, {3, 1}, false, 0, 3},
      {"every row", {1, 10}, true, {3, 1}, true, 0, 4},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto bound = [&](std::pair<int64_t, int64_t> values) {
      return makeRowVector(
          keyColumns,
          {makeFlatVector<int64_t>({values.first}),
           makeFlatVector<int64_t>({values.second})});
    };
    velox::serializer::IndexBounds bounds;
    bounds.indexColumns = keyColumns;
    bounds.set(
        velox::serializer::IndexBound{
            bound(testData.lower), testData.lowerInclusive},
        velox::serializer::IndexBound{
            bound(testData.upper), testData.upperInclusive});
    const auto result = index->lookup(*IndexLookup::LookupRequest::rangeScan(
        encoder->encodeIndexBounds(bounds)));
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);
    EXPECT_EQ(result[0][0].startRow, testData.startRow);
    EXPECT_EQ(result[0][0].endRow, testData.endRow);
  }
}

TEST_P(ClusterIndexWriterChunkTest, maxRowsPerKeyChunk) {
  const uint64_t maxRowsPerKeyChunk = GetParam();
  constexpr uint32_t kNumRows = 100;

  auto config = buildIndexConfig(
      {std::string(kCol1)},
      EncodingLayout{EncodingType::Prefix, {}, CompressionType::Uncompressed},
      {SortOrder{.ascending = true}},
      true,
      false,
      maxRowsPerKeyChunk);
  auto writer = createWriter(config, type_, pool_.get());
  ASSERT_NE(writer, nullptr);

  // Write kNumRows sorted integer keys.
  std::vector<std::string> col0Strs(kNumRows);
  std::vector<std::string> col2Strs(kNumRows);
  std::vector<velox::StringView> col0Vals(kNumRows);
  std::vector<int32_t> col1Vals(kNumRows);
  std::vector<velox::StringView> col2Vals(kNumRows);
  for (uint32_t i = 0; i < kNumRows; ++i) {
    col0Strs[i] = fmt::format("s{:04d}", i);
    col0Vals[i] = velox::StringView(col0Strs[i]);
    col1Vals[i] = static_cast<int32_t>(i);
    col2Strs[i] = fmt::format("v{:04d}", i);
    col2Vals[i] = velox::StringView(col2Strs[i]);
  }
  auto batch = makeRowVector(
      {std::string(kCol0), std::string(kCol1), std::string(kCol2)},
      {makeFlatVector<velox::StringView>(col0Vals),
       makeFlatVector<int32_t>(col1Vals),
       makeFlatVector<velox::StringView>(col2Vals)});
  writer->write(batch);

  // Flush partition: captures key stream data and metadata.
  std::string keyStreamData;
  std::vector<std::string> partitionMetadata;
  auto writeDataFn =
      [&keyStreamData](const std::vector<std::string_view>& segments)
      -> std::pair<uint64_t, uint32_t> {
    const uint64_t offset = keyStreamData.size();
    uint32_t totalSize = 0;
    for (const auto& segment : segments) {
      keyStreamData.append(segment);
      totalSize += segment.size();
    }
    return {offset, totalSize};
  };
  auto createMetadataFn =
      [&partitionMetadata](std::string_view metadata) -> MetadataSection {
    partitionMetadata.emplace_back(metadata);
    NIMBLE_CHECK_LE(metadata.size(), std::numeric_limits<uint32_t>::max());
    const auto metadataSize = static_cast<uint32_t>(metadata.size());
    return MetadataSection(
        0, metadataSize, CompressionType::Uncompressed, metadataSize);
  };
  writer->finishStripeGroup(writeDataFn, createMetadataFn);

  // Close the writer and capture the root index payload.
  WriteDataFn noopWriteDataFn2 = [](const std::vector<std::string_view>&)
      -> std::pair<uint64_t, uint32_t> { return {0, 0}; };
  auto descriptor = writer->close(noopWriteDataFn2, createMetadataFn);
  ASSERT_TRUE(descriptor.has_value());
  const auto& rootIndexData = partitionMetadata.back();

  ASSERT_FALSE(rootIndexData.empty());
  ASSERT_EQ(partitionMetadata.size(), 2);

  // Load ClusterIndex from serialized data and verify layout.
  Section rootSection{MetadataBuffer(toPinnedBuffer(
      MetadataBuffer::decompress(
          toBufferPtr(rootIndexData, pool_.get()),
          CompressionType::Uncompressed,
          pool_.get())))};
  auto metadataFile =
      std::make_shared<velox::InMemoryReadFile>(partitionMetadata[0]);
  auto ioStats = std::make_shared<velox::io::IoStatistics>();
  auto metadataInput = MetadataInput::create(
      metadataFile.get(),
      MetadataInput::Options{.pool = pool_.get(), .ioStats = ioStats});
  auto keyStreamFile = std::make_shared<velox::InMemoryReadFile>(keyStreamData);
  auto dataInput = std::make_shared<DirectDataInput>(
      keyStreamFile,
      DirectDataInput::Options{
          .pool = pool_.get(),
          .ioStats = std::make_shared<velox::io::IoStatistics>(),
      });

  auto clusterIndex = test::ClusterIndexTestHelper::create(
      std::move(rootSection),
      pool_.get(),
      std::move(metadataInput),
      std::move(dataInput));

  // Verify partition count and layout.
  EXPECT_EQ(clusterIndex->numPartitions(), 1);

  const auto layout = clusterIndex->layout(/*detail=*/true);
  EXPECT_EQ(layout.numPartitions, 1);
  EXPECT_EQ(layout.indexColumns.size(), 1);
  EXPECT_EQ(layout.indexColumns[0], std::string(kCol1));
  ASSERT_EQ(layout.partitions.size(), 1);

  const auto& partition = layout.partitions[0];
  EXPECT_EQ(partition.numRows, kNumRows);
  EXPECT_GT(partition.metadataSizeBytes, 0);
  ASSERT_EQ(partition.keyStreamRegions.size(), 1);
  EXPECT_GT(partition.keyStreamRegions[0].length, 0);

  // Verify chunk count. encodeKeyChunks absorbs tail when remaining < 2 *
  // maxRows, so expected chunks = floor(numRows / maxRows) when tail is
  // small enough to absorb.
  const uint32_t expectedChunks = maxRowsPerKeyChunk == 0
      ? 1
      : std::max(1u, static_cast<uint32_t>(kNumRows / maxRowsPerKeyChunk));
  EXPECT_EQ(partition.numChunks, expectedChunks)
      << "maxRowsPerKeyChunk=" << maxRowsPerKeyChunk;

  // Verify lookups using minKey/maxKey from the index.
  velox::serializer::EncodedKeyBounds firstBounds{
      .lowerKey = std::string(clusterIndex->minKey()),
      .upperKey = std::nullopt};
  auto firstResult = clusterIndex->lookup(
      *IndexLookup::LookupRequest::rangeScan({firstBounds}));
  ASSERT_EQ(firstResult.size(), 1);
  ASSERT_EQ(firstResult[0].size(), 1);
  EXPECT_EQ(firstResult[0][0].startRow, 0);

  velox::serializer::EncodedKeyBounds lastBounds{
      .lowerKey = std::string(clusterIndex->maxKey()),
      .upperKey = std::nullopt};
  auto lastResult = clusterIndex->lookup(
      *IndexLookup::LookupRequest::rangeScan({lastBounds}));
  ASSERT_EQ(lastResult.size(), 1);
  ASSERT_EQ(lastResult[0].size(), 1);
  EXPECT_EQ(lastResult[0][0].startRow, kNumRows - 1);
  EXPECT_EQ(lastResult[0][0].endRow, kNumRows);
}

INSTANTIATE_TEST_SUITE_P(
    ChunkGranularity,
    ClusterIndexWriterChunkTest,
    ::testing::Values(0, 1, 32, 1'024),
    [](const ::testing::TestParamInfo<uint64_t>& info) {
      return fmt::format("maxRowsPerKeyChunk_{}", info.param);
    });

} // namespace
} // namespace facebook::nimble::index::test
