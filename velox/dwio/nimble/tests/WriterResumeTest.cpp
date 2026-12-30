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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <zstd.h>

#include "flatbuffers/flatbuffers.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/File.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/memory/SharedArbitrator.h"
#include "velox/dwio/nimble/common/Checksum.h"
#include "velox/dwio/nimble/common/ChunkedStream.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/index/HashIndexConfig.h"
#include "velox/dwio/nimble/index/VectorIndexWriter.h" // @manual=//velox/dwio/nimble/index:vector_index
#include "velox/dwio/nimble/reader/BatchReader.h"
#include "velox/dwio/nimble/tablet/Checkpoint.h"
#include "velox/dwio/nimble/tablet/CheckpointGenerated.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/FooterGenerated.h"
#include "velox/dwio/nimble/tablet/Postscript.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tests/WriterTestUtils.h"
#include "velox/dwio/nimble/writer/EncodingLayoutTree.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook {

using nimble::test::makeTestTabletOptions;

namespace {

class WriterResumeTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::SharedArbitrator::registerFactory();
    velox::memory::MemoryManager::Options options;
    options.arbitratorKind = "SHARED";
    velox::memory::MemoryManager::testingSetInstance(options);
  }

  static void TearDownTestCase() {
    // registerFactory() throws if the kind is already registered, and every
    // suite in this binary runs SetUpTestCase. Pairing them leaves the
    // process-global registry as each suite found it, matching
    // OperatorTestBase::TearDownTestCase.
    velox::memory::SharedArbitrator::unregisterFactory();
  }

  void SetUp() override {
    rootPool_ = velox::memory::memoryManager()->addRootPool("default_root");
    leafPool_ = rootPool_->addLeafChild("default_leaf");
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> leafPool_;
};

// Retain cleanup observations after a writer releases its append handle.
struct CheckpointFileState {
  // Record the seal flag for each close in order across writer lifetimes.
  std::vector<bool> seals;
  // Inject a storage error during cleanup.
  bool failClose{false};
  // Count opens of the file for write.
  uint32_t writeOpens{0};
  // Record the offset of each read of the file, in order.
  std::vector<uint64_t> readOffsets;
  // Number the read that fails, counting from 1, as a transient storage error
  // fails it. 0 fails none.
  uint32_t failingRead{0};
  // Open an empty file for write instead of reopening the file at its end, as
  // a file system that replaces the file does. Leaves the file's bytes alone.
  bool replaceOnWriteOpen{false};
};

// Keep the bytes and close observations owned by the caller across lifetimes.
class RecordingCheckpointWriteFile final : public velox::WriteFile {
 public:
  RecordingCheckpointWriteFile(std::string& bytes, CheckpointFileState& state)
      : bytes_{bytes}, state_{state} {}

  void append(std::string_view data) override {
    bytes_.append(data);
  }

  void flush() override {}

  void close(bool seal = true) override {
    state_.seals.push_back(seal);
    if (state_.failClose) {
      throw std::runtime_error("Injected checkpoint close failure");
    }
  }

  uint64_t size() const override {
    return bytes_.size();
  }

 private:
  // Preserve the caller's complete file across handle destruction.
  std::string& bytes_;
  // Leave counters readable after failure cleanup destroys this handle.
  CheckpointFileState& state_;
};

// Read a copy of the file, recording each read in 'state' and failing the one
// that state.failingRead numbers.
class RecordingCheckpointReadFile final : public velox::InMemoryReadFile {
 public:
  RecordingCheckpointReadFile(std::string bytes, CheckpointFileState& state)
      : velox::InMemoryReadFile{std::move(bytes)}, state_{state} {}

  using velox::InMemoryReadFile::pread;

  std::string_view pread(
      uint64_t offset,
      uint64_t length,
      void* buffer,
      const velox::FileIoContext& context) const override {
    state_.readOffsets.push_back(offset);
    if (state_.readOffsets.size() == state_.failingRead) {
      throw std::runtime_error("Injected checkpoint read failure");
    }
    return velox::InMemoryReadFile::pread(offset, length, buffer, context);
  }

  // Reads through the pread() above, as velox::ReadFile does, so that each
  // read is recorded. InMemoryReadFile copies the bytes without calling it.
  std::string pread(
      uint64_t offset,
      uint64_t length,
      const velox::FileIoContext& context) const override {
    return velox::ReadFile::pread(offset, length, context);
  }

 private:
  // Leave the reads readable after resume destroys this handle.
  CheckpointFileState& state_;
};

// Names the one file that CheckpointFileSystem serves.
constexpr std::string_view kCheckpointPath{"checkpoint/file"};

// Serve 'bytes' at kCheckpointPath to Writer::resume(), as a file system does
// after a restart, reporting reads, opens and closes to 'state'.
class CheckpointFileSystem final : public velox::filesystems::FileSystem {
 public:
  CheckpointFileSystem(std::string& bytes, CheckpointFileState& state)
      : velox::filesystems::FileSystem{nullptr}, bytes_{bytes}, state_{state} {}

  std::string name() const override {
    return "CheckpointFileSystem";
  }

  std::unique_ptr<velox::ReadFile> openFileForRead(
      std::string_view path,
      const velox::filesystems::FileOptions& /*options*/) override {
    checkPath(path);
    return std::make_unique<RecordingCheckpointReadFile>(
        std::string{bytes_}, state_);
  }

  // Reopens the file at its end, as the local file system does when asked not
  // to throw on an existing file.
  std::unique_ptr<velox::WriteFile> openFileForWrite(
      std::string_view path,
      const velox::filesystems::FileOptions& options) override {
    checkPath(path);
    VELOX_CHECK(
        !options.shouldThrowOnFileAlreadyExists,
        "File already exists: {}",
        path);
    ++state_.writeOpens;
    return std::make_unique<RecordingCheckpointWriteFile>(
        state_.replaceOnWriteOpen ? replacement_ : bytes_, state_);
  }

  void remove(std::string_view /*path*/) override {
    VELOX_UNSUPPORTED();
  }

  void rename(
      std::string_view /*oldPath*/,
      std::string_view /*newPath*/,
      bool /*overwrite*/) override {
    VELOX_UNSUPPORTED();
  }

  bool exists(std::string_view path) override {
    return path == kCheckpointPath;
  }

  std::vector<std::string> list(std::string_view /*path*/) override {
    VELOX_UNSUPPORTED();
  }

  void mkdir(
      std::string_view /*path*/,
      const velox::filesystems::DirectoryOptions& /*options*/) override {
    VELOX_UNSUPPORTED();
  }

  void rmdir(std::string_view /*path*/) override {
    VELOX_UNSUPPORTED();
  }

 private:
  static void checkPath(std::string_view path) {
    VELOX_CHECK_EQ(path, kCheckpointPath, "No such file or directory");
  }

  // Holds the file, which outlives this file system.
  std::string& bytes_;

  // Holds the empty file that replaceOnWriteOpen opens instead.
  std::string replacement_;

  // Receives the reads, opens and closes of the file.
  CheckpointFileState& state_;
};

// Disable statistics until their checkpoint state can be restored.
nimble::WriterOptions checkpointWriterOptions() {
  nimble::WriterOptions options;
  options.enableStatsCollection = false;
  return options;
}

// Read the caller-visible durable size saved after a successful suspension.
uint64_t suspendedWriterSize(const nimble::Writer& writer) {
  return static_cast<uint64_t>(
      nimble::runtimeStat(
          writer.runtimeStats(), nimble::Writer::RuntimeStats::kWrittenBytes)
          .sum);
}

// Build a suspended file for validation and reconstruction scenarios.
std::string suspendCheckpointRows(
    const velox::VectorPtr& input,
    velox::memory::MemoryPool& pool,
    nimble::WriterOptions options) {
  std::string bytes;
  nimble::Writer writer{
      input->type(),
      std::make_unique<velox::InMemoryWriteFile>(&bytes),
      pool,
      std::move(options)};
  writer.write(input);
  writer.suspend();
  return bytes;
}

// Resume 'bytes' through CheckpointFileSystem, which reports to 'state'.
std::unique_ptr<nimble::Writer> resumeCheckpointWriter(
    const velox::TypePtr& type,
    std::string& bytes,
    uint64_t suspendedSize,
    velox::memory::MemoryPool& pool,
    nimble::WriterOptions options,
    CheckpointFileState& state) {
  CheckpointFileSystem fileSystem{bytes, state};
  return nimble::Writer::resume(
      type,
      fileSystem,
      kCheckpointPath,
      suspendedSize,
      pool,
      std::move(options));
}

// Preserve a file snapshot while resumed writes grow the caller's buffer.
std::shared_ptr<nimble::TabletReader> checkpointTablet(
    const std::string& bytes,
    velox::memory::MemoryPool& pool) {
  return nimble::TabletReader::create(
      std::make_shared<velox::InMemoryReadFile>(std::string{bytes}),
      &pool,
      makeTestTabletOptions(&pool));
}

// Compare all stripes because next() stops at the current stripe boundary.
// BatchReader decodes with default encoding options unless given a factory, so
// pass the file's row count encoding explicitly.
void expectCheckpointRows(
    const std::string& bytes,
    velox::memory::MemoryPool& pool,
    const velox::RowVectorPtr& expected) {
  auto tablet = checkpointTablet(bytes, pool);
  nimble::Encoding::Options encodingOptions;
  encodingOptions.useVarintRowCount =
      tablet->properties().compactRowCountEncoding();
  nimble::BatchReadParams params;
  params.encodingFactory =
      [encodingOptions](
          velox::memory::MemoryPool& encodingPool,
          std::string_view data,
          std::function<void*(uint32_t)> stringBufferFactory)
      -> std::unique_ptr<nimble::Encoding> {
    return nimble::EncodingFactory{encodingOptions}.create(
        encodingPool, data, std::move(stringBufferFactory));
  };
  nimble::BatchReader reader{
      std::move(tablet), pool, /*selector=*/nullptr, std::move(params)};
  velox::VectorPtr output;
  velox::vector_size_t rowOffset{0};
  while (reader.next(expected->size(), output)) {
    ASSERT_LE(rowOffset + output->size(), expected->size());
    for (velox::vector_size_t row = 0; row < output->size(); ++row) {
      EXPECT_TRUE(output->equalValueAt(expected.get(), row, rowOffset + row))
          << "row " << rowOffset + row;
    }
    rowOffset += output->size();
  }
  EXPECT_EQ(rowOffset, expected->size());
}

// Builds a suspended file with no stripes and no schema whose only optional
// section is 'checkpoint', for checkpoints the writer never produces.
std::string suspendedTabletWithCheckpoint(
    velox::memory::MemoryPool& pool,
    std::string_view checkpoint) {
  std::string bytes;
  velox::InMemoryWriteFile file{&bytes};
  auto tabletWriter = nimble::TabletWriter::create(&file, pool, {});
  tabletWriter->writeOptionalSection(
      std::string{nimble::kCheckpointSection}, checkpoint);
  tabletWriter->close();
  file.close();
  return bytes;
}

// Serializes a checkpoint with 'version' and without checksum accumulators.
std::string checkpointWithVersion(uint32_t version) {
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(
      nimble::serialization::CreateCheckpoint(
          builder,
          version,
          /*index_spills=*/0,
          /*next_stream_offset=*/1));
  return std::string{
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize()};
}

// Returns the checksum accumulators that suspend() saves when the checkpoint is
// the first section of the file: those of a checksum that has hashed nothing,
// with an accumulated size of 0.
std::array<uint64_t, 8> initialChecksumAccumulators() {
  return nimble::ChecksumFactory::create(nimble::ChecksumType::XXH3_64)
      ->accumulators();
}

// Serializes a checkpoint carrying one index spill, or one dictionary spill
// when 'indexSpill' is false, and the initial checksum accumulators.
std::string checkpointWithSpills(bool indexSpill) {
  flatbuffers::FlatBufferBuilder builder;
  const auto section = [&] {
    return nimble::serialization::CreateMetadataSection(
        builder,
        /*offset=*/0,
        /*size=*/1,
        static_cast<nimble::serialization::CompressionType>(
            nimble::CompressionType::Uncompressed),
        /*uncompressed_size=*/1);
  };
  std::vector<flatbuffers::Offset<nimble::serialization::IndexSpill>>
      indexSpills;
  std::vector<flatbuffers::Offset<nimble::serialization::DictionarySpill>>
      dictionarySpills;
  if (indexSpill) {
    const auto name = builder.CreateString("spilled_index");
    const auto state = section();
    indexSpills.push_back(
        nimble::serialization::CreateIndexSpill(
            builder, /*family=*/1, name, /*state_version=*/1, state));
  } else {
    const auto state = section();
    dictionarySpills.push_back(
        nimble::serialization::CreateDictionarySpill(
            builder,
            /*dictionary_id=*/1,
            /*data_type=*/0,
            /*state_version=*/1,
            state));
  }
  const auto accumulators = initialChecksumAccumulators();
  builder.Finish(
      nimble::serialization::CreateCheckpoint(
          builder,
          nimble::kCheckpointVersion,
          builder.CreateVector(indexSpills),
          /*next_stream_offset=*/1,
          builder.CreateVector(dictionarySpills),
          builder.CreateVector(accumulators.data(), accumulators.size())));
  return std::string{
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize()};
}

// A failed resume must preserve the bytes and release any handle it opened.
void expectFailedResume(
    const std::string& bytes,
    const std::string& before,
    const CheckpointFileState& state,
    uint32_t expectedWriteOpens) {
  EXPECT_EQ(bytes, before);
  EXPECT_EQ(state.writeOpens, expectedWriteOpens);
  EXPECT_EQ(state.seals, std::vector<bool>(expectedWriteOpens, false));
}

// Returns the encoding layout of every chunk of the scalar column at
// 'columnIndex' in the file that 'tablet' reads, in file order.
std::vector<nimble::EncodingLayout> columnChunkLayouts(
    const nimble::TabletReader& tablet,
    int columnIndex,
    velox::memory::MemoryPool& pool) {
  const auto section =
      tablet.loadOptionalSection(std::string{nimble::kSchemaSection});
  NIMBLE_CHECK(section.has_value(), "Schema not found.");
  const auto schema =
      nimble::SchemaDeserializer::deserialize(section->content().data());
  const auto offset = schema->asRow()
                          .childAt(columnIndex)
                          ->asScalar()
                          .scalarDescriptor()
                          .offset();
  std::vector<nimble::EncodingLayout> layouts;
  for (uint32_t stripe = 0; stripe < tablet.stripeCount(); ++stripe) {
    auto streams = tablet.load(
        tablet.stripeIdentifier(stripe), std::vector<uint32_t>{offset});
    nimble::InMemoryChunkedStream chunkedStream{pool, std::move(streams[0])};
    while (chunkedStream.hasNext()) {
      layouts.push_back(
          nimble::EncodingLayoutCapture::capture(
              chunkedStream.nextChunk(), nimble::Encoding::Options{}));
    }
  }
  return layouts;
}

} // namespace

TEST_F(WriterResumeTest, suspendResumeMatchesSinglePass) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a", "s", "array", "map", "nested"},
      {vectorMaker.flatVector<int64_t>({1, 2, 3, 4}),
       vectorMaker.flatVector<velox::StringView>({"a", "b", "c", "d"}),
       vectorMaker.arrayVector<int32_t>({{1, 2}, {3}, {}, {4, 5}}),
       vectorMaker.mapVector<int64_t, velox::StringView>(
           {{{1, "x"}}, {{2, "y"}}, {}, {{3, "z"}}}),
       vectorMaker.rowVector(
           {"value"}, {vectorMaker.flatVector<double>({1.5, 2.5, 3.5, 4.5})})});
  std::string file;
  CheckpointFileState state;
  nimble::Writer writer{
      input->type(),
      std::make_unique<RecordingCheckpointWriteFile>(file, state),
      *rootPool_,
      checkpointWriterOptions()};
  writer.write(input->slice(0, 2));
  writer.suspend();
  const auto suspendedSize = suspendedWriterSize(writer);
  EXPECT_EQ(suspendedSize, file.size());
  const auto suspendedBytes = file;
  const auto before = checkpointTablet(file, *leafPool_);
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      suspendedSize,
      *rootPool_,
      checkpointWriterOptions(),
      state);
  EXPECT_EQ(file, suspendedBytes);
  resumed->write(input->slice(2, 2));
  resumed->close();

  std::string referenceFile;
  nimble::Writer reference{
      input->type(),
      std::make_unique<velox::InMemoryWriteFile>(&referenceFile),
      *rootPool_,
      checkpointWriterOptions()};
  reference.write(input->slice(0, 2));
  reference.flush();
  reference.write(input->slice(2, 2));
  reference.close();

  const auto after = checkpointTablet(file, *leafPool_);
  const auto referenceTablet = checkpointTablet(referenceFile, *leafPool_);
  EXPECT_FALSE(after->suspended());
  EXPECT_EQ(after->tabletRowCount(), referenceTablet->tabletRowCount());
  ASSERT_EQ(after->stripeCount(), referenceTablet->stripeCount());
  for (uint32_t stripe = 0; stripe < after->stripeCount(); ++stripe) {
    EXPECT_EQ(
        after->stripeRowCount(stripe), referenceTablet->stripeRowCount(stripe));
  }
  for (uint32_t stripe = 0; stripe < before->stripeCount(); ++stripe) {
    EXPECT_EQ(after->stripeOffset(stripe), before->stripeOffset(stripe));
    EXPECT_EQ(after->stripeSize(stripe), before->stripeSize(stripe));
  }
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      after->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  EXPECT_THAT(state.seals, testing::ElementsAre(false, true));
  EXPECT_EQ(suspendedWriterSize(*resumed), file.size());
  expectCheckpointRows(file, *leafPool_, input);
  expectCheckpointRows(referenceFile, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeThenCloseFinalizesInPlace) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3})});
  auto file =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  const auto suspendedBytes = file;
  const auto before = checkpointTablet(file, *leafPool_);
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      file.size(),
      *rootPool_,
      checkpointWriterOptions(),
      state);
  resumed->close();
  EXPECT_EQ(file.substr(0, suspendedBytes.size()), suspendedBytes);
  EXPECT_GT(file.size(), suspendedBytes.size());
  const auto after = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(after->suspended());
  EXPECT_EQ(after->tabletRowCount(), before->tabletRowCount());
  ASSERT_EQ(after->stripeCount(), before->stripeCount());
  EXPECT_EQ(after->stripeOffset(0), before->stripeOffset(0));
  EXPECT_THAT(state.seals, testing::ElementsAre(true));
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      after->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeAcrossSuspendCycles) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8})});
  const auto makeOptions = [] {
    auto options = checkpointWriterOptions();
    options.metadataFlushThreshold = 1;
    return options;
  };
  std::string file;
  CheckpointFileState state;
  auto writer = std::make_unique<nimble::Writer>(
      input->type(),
      std::make_unique<RecordingCheckpointWriteFile>(file, state),
      *rootPool_,
      makeOptions());
  std::vector<uint64_t> originalOffsets;
  for (uint32_t segment = 0; segment < 4; ++segment) {
    writer->write(
        input->slice(static_cast<velox::vector_size_t>(segment * 2), 2));
    if (segment == 3) {
      writer->close();
      break;
    }
    writer->suspend();
    const auto suspendedSize = suspendedWriterSize(*writer);
    const auto tablet = checkpointTablet(file, *leafPool_);
    EXPECT_TRUE(tablet->suspended());
    originalOffsets.push_back(tablet->stripeOffset(segment));
    writer = resumeCheckpointWriter(
        input->type(), file, suspendedSize, *rootPool_, makeOptions(), state);
    EXPECT_EQ(file.size(), suspendedSize);
  }
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  ASSERT_EQ(tablet->stripeCount(), 4);
  for (uint32_t stripe = 0; stripe < originalOffsets.size(); ++stripe) {
    EXPECT_EQ(tablet->stripeOffset(stripe), originalOffsets[stripe]);
    EXPECT_EQ(tablet->stripeRowCount(stripe), 2);
  }
  EXPECT_THAT(state.seals, testing::ElementsAre(false, false, false, true));
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeAfterEmptySuspend) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  std::string file;
  nimble::Writer writer{
      input->type(),
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      checkpointWriterOptions()};
  writer.suspend();
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      suspendedWriterSize(writer),
      *rootPool_,
      checkpointWriterOptions(),
      state);
  resumed->write(input);
  resumed->close();
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  EXPECT_EQ(tablet->tabletRowCount(), input->size());
  EXPECT_EQ(tablet->stripeCount(), 1);
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeAfterEmptySuspendOfResumedWriter) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  auto file = suspendCheckpointRows(
      input->slice(0, 2), *rootPool_, checkpointWriterOptions());
  const auto firstSuspendSize = file.size();
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      firstSuspendSize,
      *rootPool_,
      checkpointWriterOptions(),
      state);

  // Suspend again without rows. The first suspend's tail then lies between
  // the stripe data and the new tail. The saved checksum accumulators cover it,
  // up to at most 256 bytes before the new tail.
  resumed->suspend();
  const auto suspendedSize = file.size();
  {
    const auto tablet = checkpointTablet(file, *leafPool_);
    ASSERT_EQ(tablet->stripeCount(), 1);
    ASSERT_EQ(tablet->stripeGroupsMetadata().size(), 1);
    EXPECT_EQ(suspendTailOffset(*tablet), firstSuspendSize);
  }
  resumed = resumeCheckpointWriter(
      input->type(),
      file,
      suspendedSize,
      *rootPool_,
      checkpointWriterOptions(),
      state);
  resumed->write(input->slice(2, 2));
  resumed->close();

  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  EXPECT_EQ(tablet->tabletRowCount(), input->size());
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeWithoutMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  const auto makeOptions = [] {
    auto options = checkpointWriterOptions();
    options.metadata.clear();
    return options;
  };
  auto file =
      suspendCheckpointRows(input->slice(0, 2), *rootPool_, makeOptions());

  // Start the tail with the schema when there is no metadata section.
  {
    const auto tablet = checkpointTablet(file, *leafPool_);
    const auto& sections = tablet->optionalSections();
    EXPECT_FALSE(sections.contains(std::string{nimble::kMetadataSection}));
    EXPECT_EQ(
        sections.at(std::string{nimble::kSchemaSection}).offset(),
        suspendTailOffset(*tablet));
  }
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, makeOptions(), state);
  resumed->write(input->slice(2, 2));
  resumed->close();

  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeKeepsTopLevelNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  input->setNull(0, true);
  auto file = suspendCheckpointRows(
      input->slice(0, 2), *rootPool_, checkpointWriterOptions());
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      file.size(),
      *rootPool_,
      checkpointWriterOptions(),
      state);
  resumed->write(input->slice(2, 2));
  resumed->close();
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_TRUE(tablet->properties().hasTopLevelNulls());
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeAllowsChunkOptionChanges) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>(4'096, [](auto row) {
        return row % 64;
      })});
  const auto makeOptions = [](bool resumedSegment) {
    auto options = checkpointWriterOptions();
    options.enableChunking = false;
    options.metadataFlushThreshold = 1;
    const auto compression = resumedSegment
        ? nimble::CompressionType::Zstd
        : nimble::CompressionType::Uncompressed;
    options.compressionOptions.compressionType = compression;
    options.compressionOptions.compressionAcceptRatio = 1.0;
    options.compressionOptions.zstdMinCompressionSize = 0;
    options.experimentalStripeGroupEncodingLayout = resumedSegment
        ? nimble::StripeGroup::EncodingLayout::kStreamMajor
        : nimble::StripeGroup::EncodingLayout::kRaw;
    const auto encoding = resumedSegment ? nimble::EncodingType::FixedBitWidth
                                         : nimble::EncodingType::Trivial;
    options.encodingLayoutTree.emplace(
        nimble::EncodingLayoutTree{
            nimble::Kind::Row,
            {},
            "",
            {nimble::EncodingLayoutTree{
                nimble::Kind::Scalar,
                {{nimble::EncodingLayoutTree::StreamIdentifiers::Scalar::
                      ScalarStream,
                  nimble::EncodingLayout{encoding, {}, compression}}},
                "a"}}});
    if (resumedSegment) {
      options.featureReordering.emplace();
    }
    return options;
  };
  auto file = suspendCheckpointRows(
      input->slice(0, 2'048), *rootPool_, makeOptions(false));
  const auto before = checkpointTablet(file, *leafPool_);
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, makeOptions(true), state);
  resumed->write(input->slice(2'048, 2'048));
  resumed->close();
  const auto after = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(after->suspended());
  ASSERT_EQ(after->stripeCount(), 2);
  EXPECT_EQ(after->stripeOffset(0), before->stripeOffset(0));
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  const auto layouts =
      columnChunkLayouts(*after, /*columnIndex=*/0, *leafPool_);
  ASSERT_EQ(layouts.size(), 2);
  EXPECT_EQ(layouts[0].encodingType(), nimble::EncodingType::Trivial);
  EXPECT_EQ(layouts[1].encodingType(), nimble::EncodingType::FixedBitWidth);
  EXPECT_EQ(
      layouts[0].compressionType(), nimble::CompressionType::Uncompressed);
  EXPECT_EQ(layouts[1].compressionType(), nimble::CompressionType::Zstd);
  EXPECT_EQ(
      after->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeReportsOnlyAppendedBytes) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  auto file = suspendCheckpointRows(
      input->slice(0, 2), *rootPool_, checkpointWriterOptions());
  const auto suspendedSize = file.size();
  velox::io::IoStatistics ioStatistics;
  auto options = checkpointWriterOptions();
  options.ioStatistics = &ioStatistics;
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      suspendedSize,
      *rootPool_,
      std::move(options),
      state);
  resumed->flush();
  EXPECT_EQ(ioStatistics.rawBytesWritten(), 0);
  EXPECT_EQ(file.size(), suspendedSize);
  resumed->write(input->slice(2, 2));
  resumed->close();
  EXPECT_EQ(ioStatistics.rawBytesWritten(), file.size() - suspendedSize);
  EXPECT_EQ(suspendedWriterSize(*resumed), file.size());
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeRetryAfterReadFailure) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  const auto suspendedFile = suspendCheckpointRows(
      input->slice(0, 2), *rootPool_, checkpointWriterOptions());

  // Count the reads of resume.
  uint32_t numReads{0};
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    resumeCheckpointWriter(
        input->type(),
        file,
        file.size(),
        *rootPool_,
        checkpointWriterOptions(),
        state)
        ->close();
    numReads = state.readOffsets.size();
    ASSERT_GT(numReads, 0);
  }

  // Fail each read of resume in turn. Every read comes before resume opens the
  // file for write, so a failed one leaves the file unopened for write.
  for (uint32_t failingRead = 1; failingRead <= numReads; ++failingRead) {
    SCOPED_TRACE(fmt::format("failingRead={}", failingRead));
    std::string file{suspendedFile};
    CheckpointFileState state;
    state.failingRead = failingRead;
    EXPECT_THAT(
        [&] {
          static_cast<void>(resumeCheckpointWriter(
              input->type(),
              file,
              file.size(),
              *rootPool_,
              checkpointWriterOptions(),
              state));
        },
        testing::ThrowsMessage<std::runtime_error>(
            testing::HasSubstr("Injected checkpoint read failure")));
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);

    state.failingRead = 0;
    auto resumed = resumeCheckpointWriter(
        input->type(),
        file,
        file.size(),
        *rootPool_,
        checkpointWriterOptions(),
        state);
    resumed->write(input->slice(2, 2));
    resumed->close();
    EXPECT_THAT(state.seals, testing::ElementsAre(true));
    expectCheckpointRows(file, *leafPool_, input);
    const auto tablet = checkpointTablet(file, *leafPool_);
    auto goodReadFile =
        std::make_shared<velox::InMemoryReadFile>(std::string{file});
    EXPECT_EQ(
        tablet->checksum(),
        nimble::TabletReader::calculateChecksum(
            *leafPool_, goodReadFile.get()));
  }
}

TEST_F(WriterResumeTest, resumeIsNotImplementedForBytesPastSuspendedSize) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  std::string file{suspendedFile + "dirty"};
  const auto before = file;
  CheckpointFileState state;
  NIMBLE_ASSERT_THROW(
      resumeCheckpointWriter(
          input->type(),
          file,
          suspendedFile.size(),
          *rootPool_,
          checkpointWriterOptions(),
          state),
      "Resuming a file with bytes past the suspended size is not supported yet");
  expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
}

TEST_F(WriterResumeTest, resumeRejectsInvalidInput) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});
  const auto type = input->type();
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  const uint64_t suspendedSize = suspendedFile.size();

  {
    std::string file;
    nimble::Writer writer{
        type,
        std::make_unique<velox::InMemoryWriteFile>(&file),
        *rootPool_,
        checkpointWriterOptions()};
    writer.write(input);
    writer.close();
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "without a checkpoint");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type,
            file,
            suspendedSize + 1,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Suspended file must not be shorter than the size saved at suspend");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);
  }
  // Reject a file system that opens an empty file for write instead of
  // reopening the file at its end.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    state.replaceOnWriteOpen = true;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type,
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "File system must reopen the file at the end that resume read");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{"short"};
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "too small");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    file.resize(file.size() - 7);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "magic number");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // The checksum does not cover the postscript's checksum type and version.
  {
    std::string file{suspendedFile};
    file.at(file.size() - nimble::kPostscriptSize + 5) = 7;
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "unknown checksum type");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    file.at(file.size() - 6) = 1;
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_UNSUPPORTED_THROW(
        resumeCheckpointWriter(
            type,
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "unsupported major version");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            velox::ROW({"a", "extra"}, velox::BIGINT()),
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "different number of streams");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }

  // Report the restore error when closing the file for write fails too.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    state.failClose = true;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            velox::ROW({"a", "extra"}, velox::BIGINT()),
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "different number of streams");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            velox::ROW("a", velox::INTEGER()),
            file,
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "lay out streams differently");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{suspendedFile};
    auto options = checkpointWriterOptions();
    options.experimentalCompactRowCountEncoding = true;
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize, *rootPool_, std::move(options), state),
        "compact row count encoding");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{suspendedFile};
    auto options = checkpointWriterOptions();
    options.enableStreamChecksums = true;
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize, *rootPool_, std::move(options), state),
        "stream trailer layout");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{suspendedFile};
    auto options = checkpointWriterOptions();
    options.flatMapColumns.emplace("missing", std::set<std::string>{});
    CheckpointFileState state;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize, *rootPool_, std::move(options), state),
        "Cannot resume with these 'type' and 'options'");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }

  // A file that fails a check of its bytes fails before resume opens it for
  // write, even with 'type' and 'options' that the writer rejects.
  {
    std::string file{"short"};
    const auto before = file;
    auto options = checkpointWriterOptions();
    options.flatMapColumns.emplace("missing", std::set<std::string>{});
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type, file, file.size(), *rootPool_, std::move(options), state),
        "too small");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Pass through the storage error for a missing file, without opening any
  // file for write, which could create it.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    CheckpointFileSystem fileSystem{file, state};
    VELOX_ASSERT_THROW(
        nimble::Writer::resume(
            type,
            fileSystem,
            "checkpoint/missing",
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions()),
        "No such file or directory");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        nimble::Checkpoint::serialize(
            1, initialChecksumAccumulators(), /*checksumAccumulatedSize=*/0));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "missing its schema section");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a checkpoint without the checksum accumulators rather than reread
  // the file to validate it.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithVersion(nimble::kCheckpointVersion));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Checkpoint is missing the checksum accumulators that suspend() saves");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject an accumulated size past the bytes that the file checksum covers.
  // It is a whole number of stripes, so the checksum would accept it.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        nimble::Checkpoint::serialize(
            1,
            initialChecksumAccumulators(),
            /*checksumAccumulatedSize=*/1 << 20));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Checkpoint checksum accumulated size is past the checksummed bytes");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject an accumulated size that leaves fewer than 64 bytes to rehash, which
  // the checksum needs to finish.
  {
    // Builds the file with 'accumulatedSize'. Any size but 0, which FlatBuffers
    // omits, gives the same file size.
    const auto fileWithSize = [&](uint64_t accumulatedSize) {
      return suspendedTabletWithCheckpoint(
          *leafPool_,
          nimble::Checkpoint::serialize(
              1, initialChecksumAccumulators(), accumulatedSize));
    };
    const auto checksummedEnd = fileWithSize(64).size() -
        nimble::kPostscriptSize + nimble::kPostscriptChecksumedSize;
    std::string file = fileWithSize(checksummedEnd / 64 * 64);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Checkpoint checksum accumulated size must leave at least 64 bytes to rehash");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // A newer reader may resume a newer writer's checkpoint, so the file is not
  // reported as corrupt.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithVersion(nimble::kCheckpointVersion + 1));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_UNSUPPORTED_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Unsupported checkpoint version");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithVersion(/*version=*/0));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Checkpoint is missing its version");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

TEST_F(WriterResumeTest, resumeRejectsCorruptTail) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>(1'000, [](auto row) {
        return row * 7'919;
      })});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  const auto tablet = checkpointTablet(suspendedFile, *leafPool_);
  const auto checkpointSection =
      tablet->optionalSections().at(std::string{nimble::kCheckpointSection});
  const auto schemaSection =
      tablet->optionalSections().at(std::string{nimble::kSchemaSection});
  const auto checkpoint = tablet->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  ASSERT_TRUE(checkpoint->checksumAccumulators().has_value());
  const auto& accumulators = *checkpoint->checksumAccumulators();
  const auto accumulatorsOffset = suspendedFile.find(
      std::string_view{
          reinterpret_cast<const char*>(accumulators.data()),
          sizeof(accumulators)},
      checkpointSection.offset());
  ASSERT_NE(accumulatorsOffset, std::string::npos);
  const uint64_t postscriptOffset =
      suspendedFile.size() - nimble::kPostscriptSize;
  const auto postscript = nimble::Postscript::parse(
      std::string_view{suspendedFile}.substr(postscriptOffset));
  ASSERT_EQ(
      postscript.footerCompressionType(),
      nimble::CompressionType::Uncompressed);
  const auto footerOffset = postscriptOffset - postscript.footerSize();
  const auto schemaNameOffset =
      suspendedFile.find(nimble::kSchemaSection, footerOffset);
  ASSERT_NE(schemaNameOffset, std::string::npos);

  // Resumes 'file', a corrupt copy of 'suspendedFile', and expects 'message'.
  const auto expectRejected = [&](std::string file, std::string_view message) {
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            input->type(),
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        message);
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  };

  // Resumes 'suspendedFile' with the byte at 'offset' XORed with 'mask'.
  const auto expectFlipRejected =
      [&](uint64_t offset, char mask, std::string_view message) {
        std::string file{suspendedFile};
        file.at(offset) = static_cast<char>(file.at(offset) ^ mask);
        expectRejected(std::move(file), message);
      };

  // Change the first saved checksum accumulator in the checkpoint section. Any
  // value is a valid accumulator, so only the checksum catches it.
  {
    SCOPED_TRACE("saved checksum accumulators");
    expectFlipRejected(
        accumulatorsOffset, 1, "Suspended file fails its checksum");
  }
  {
    SCOPED_TRACE("schema section");
    expectFlipRejected(
        schemaSection.offset(), 1, "Suspended file fails its checksum");
  }
  {
    SCOPED_TRACE("footer");
    expectFlipRejected(
        schemaNameOffset, 1, "Suspended file fails its checksum");
  }

  // Reject a corrupt footer size or footer compression type, the postscript's
  // checksummed bytes, before the checksum check. Resume reads the footer
  // through them to find the checkpoint.
  {
    SCOPED_TRACE("postscript footer size");
    expectFlipRejected(postscriptOffset, 1, "Corrupt footer");
  }
  {
    SCOPED_TRACE("postscript footer size past the file");
    std::string file{suspendedFile};
    const auto footerSize = static_cast<uint32_t>(file.size());
    std::memcpy(
        file.data() + postscriptOffset, &footerSize, sizeof(footerSize));
    expectRejected(std::move(file), "Footer size exceeds file size");
  }

  // Set the top byte of the checkpoint section's offset or size in the footer,
  // which resume reads before the checksum check to find the checkpoint.
  {
    const auto* footerBytes =
        reinterpret_cast<const uint8_t*>(suspendedFile.data()) + footerOffset;
    const auto* sections =
        flatbuffers::GetRoot<nimble::serialization::Footer>(footerBytes)
            ->optional_sections();
    ASSERT_NE(sections, nullptr);
    const auto* names = sections->names();
    uint32_t index{0};
    while (index < names->size() &&
           names->Get(index)->str() != nimble::kCheckpointSection) {
      ++index;
    }
    ASSERT_LT(index, names->size());

    // Returns the file offset of the last byte of entry 'index' in 'values',
    // the top byte of the little-endian value.
    const auto lastByteOffset = [&](const auto* values) {
      const auto* entryEnd =
          reinterpret_cast<const char*>(values->data() + index + 1);
      return static_cast<uint64_t>(entryEnd - suspendedFile.data()) - 1;
    };
    {
      SCOPED_TRACE("checkpoint section offset");
      expectFlipRejected(
          lastByteOffset(sections->offsets()),
          1,
          "Read region starts past the end of the file");
    }
    {
      SCOPED_TRACE("checkpoint section size");
      expectFlipRejected(
          lastByteOffset(sections->sizes()),
          1,
          "Uncompressed size must equal size for uncompressed data");
    }

    // Move the stripes section to the start of the file, so that the reader
    // reads stripe data as the stripes section.
    {
      SCOPED_TRACE("stripes section offset");
      const auto* stripes =
          flatbuffers::GetRoot<nimble::serialization::Footer>(footerBytes)
              ->stripes();
      ASSERT_NE(stripes, nullptr);
      const uint64_t stripesOffset{stripes->offset()};
      const std::string_view offsetValue{
          reinterpret_cast<const char*>(&stripesOffset), sizeof(stripesOffset)};
      const auto valueOffset = suspendedFile.find(offsetValue, footerOffset);
      ASSERT_NE(valueOffset, std::string::npos);
      ASSERT_EQ(
          suspendedFile.find(offsetValue, valueOffset + 1), std::string::npos);
      std::string file{suspendedFile};
      std::memset(file.data() + valueOffset, 0, sizeof(stripesOffset));
      expectRejected(std::move(file), "Corrupt stripes section");
    }
  }

  // Locate the footer compression type, which follows the 4-byte footer size.
  const auto compressionTypeOffset = postscriptOffset + sizeof(uint32_t);
  {
    SCOPED_TRACE("postscript footer compression type");
    std::string file{suspendedFile};
    file.at(compressionTypeOffset) =
        static_cast<char>(nimble::CompressionType::MetaInternal);
    expectRejected(std::move(file), "Unsupported metadata compression type");
  }

  // Read the uncompressed footer as Zstd, as a flip of the compression type's
  // low bit does. Its first 4 bytes then read as an uncompressed size that no
  // Zstd frame follows.
  {
    SCOPED_TRACE("uncompressed footer read as Zstd");
    std::string file{suspendedFile};
    file.at(compressionTypeOffset) =
        static_cast<char>(nimble::CompressionType::Zstd);
    expectRejected(
        std::move(file),
        "must have a Zstd frame that records its uncompressed size");
  }
  {
    SCOPED_TRACE("compressed footer too small for its uncompressed size");
    std::string file{suspendedFile};
    file.at(compressionTypeOffset) =
        static_cast<char>(nimble::CompressionType::Zstd);
    const uint32_t footerSize{3};
    std::memcpy(
        file.data() + postscriptOffset, &footerSize, sizeof(footerSize));
    expectRejected(std::move(file), "missing its uncompressed size");
  }
}

TEST_F(WriterResumeTest, resumeLeavesStripeBytesToFileChecksum) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>(2'000, [](auto row) {
        return row * 7'919;
      })});
  const auto suspendedFile = suspendCheckpointRows(
      input->slice(0, 1'000), *rootPool_, checkpointWriterOptions());

  // Resumes 'file', writes the remaining rows, and returns the closed file.
  const auto resumeAndClose = [&](std::string file) {
    {
      CheckpointFileState state;
      auto resumed = resumeCheckpointWriter(
          input->type(),
          file,
          file.size(),
          *rootPool_,
          checkpointWriterOptions(),
          state);
      resumed->write(input->slice(1'000, 1'000));
      resumed->close();
    }
    return file;
  };

  // Returns the checksum that the postscript of 'file' stores.
  const auto storedChecksum = [](std::string_view file) {
    return nimble::Postscript::parse(
               file.substr(file.size() - nimble::kPostscriptSize))
        .checksum();
  };
  const auto referenceChecksum = storedChecksum(resumeAndClose(suspendedFile));

  // Flip the first stripe byte, which the saved checksum accumulators cover,
  // so resume does not reread it. The closed file stores the checksum of the
  // original bytes, so its checksum reports the flip.
  const auto suspended = checkpointTablet(suspendedFile, *leafPool_);
  const auto checkpoint = suspended->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  const auto stripeOffset = suspended->stripeOffset(0);
  ASSERT_LT(stripeOffset, checkpoint->checksumAccumulatedSize());
  auto corruptFile = suspendedFile;
  corruptFile.at(stripeOffset) =
      static_cast<char>(corruptFile.at(stripeOffset) ^ 1);
  const auto closedFile = resumeAndClose(std::move(corruptFile));
  EXPECT_EQ(storedChecksum(closedFile), referenceChecksum);
  auto readFile = std::make_shared<velox::InMemoryReadFile>(closedFile);
  EXPECT_NE(
      storedChecksum(closedFile),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
}

TEST_F(WriterResumeTest, resumeReadsOnlyTail) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>(2'000, [](auto row) {
        return row * 7'919;
      })});
  auto file = suspendCheckpointRows(
      input->slice(0, 1'000), *rootPool_, checkpointWriterOptions());

  // Resume rereads the file only from the size that the saved checksum
  // accumulators cover, at most 256 bytes before the tail.
  const auto checkpoint = checkpointTablet(file, *leafPool_)->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  const auto accumulatedSize = checkpoint->checksumAccumulatedSize();
  ASSERT_GT(accumulatedSize, 0);
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(),
      file,
      file.size(),
      *rootPool_,
      checkpointWriterOptions(),
      state);
  ASSERT_FALSE(state.readOffsets.empty());
  EXPECT_THAT(state.readOffsets, testing::Each(testing::Ge(accumulatedSize)));
  resumed->write(input->slice(1'000, 1'000));
  resumed->close();
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeReadsCompressedMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4})});

  // Compress every metadata section that shrinks, including the footer, which
  // resume decompresses before the checksum check.
  auto options = checkpointWriterOptions();
  options.metadataCompressionThreshold = 0;
  const auto suspendedFile =
      suspendCheckpointRows(input->slice(0, 2), *rootPool_, options);
  const auto postscript = nimble::Postscript::parse(
      std::string_view{suspendedFile}.substr(
          suspendedFile.size() - nimble::kPostscriptSize));
  ASSERT_EQ(postscript.footerCompressionType(), nimble::CompressionType::Zstd);
  std::string closedFile{suspendedFile};
  {
    CheckpointFileState state;
    auto resumed = resumeCheckpointWriter(
        input->type(),
        closedFile,
        closedFile.size(),
        *rootPool_,
        options,
        state);
    resumed->write(input->slice(2, 2));
    resumed->close();
    expectCheckpointRows(closedFile, *leafPool_, input);
  }

  // Set the type of the footer's first Zstd block to the reserved value 3.
  // The block header follows the footer's 4-byte uncompressed size and the
  // frame header, and holds the type in bits 1 and 2 of its first byte. The
  // frame header still matches the uncompressed size, so only decompression
  // finds the corrupt block.
  {
    const auto frameOffset = suspendedFile.size() - nimble::kPostscriptSize -
        postscript.footerSize() + sizeof(uint32_t);
    const std::string_view frame{
        suspendedFile.data() + frameOffset,
        postscript.footerSize() - sizeof(uint32_t)};

    // Find the end of the frame header as the shortest prefix from which Zstd
    // reads the content size.
    size_t frameHeaderSize{1};
    while (frameHeaderSize < frame.size() &&
           ZSTD_getFrameContentSize(frame.data(), frameHeaderSize) ==
               ZSTD_CONTENTSIZE_ERROR) {
      ++frameHeaderSize;
    }
    ASSERT_LT(frameHeaderSize, frame.size());
    std::string file{suspendedFile};
    file.at(frameOffset + frameHeaderSize) |= static_cast<char>(0x06);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, options, state),
        "Error uncompressing data");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

TEST_F(WriterResumeTest, resumeIsNotImplementedForCheckpointSpills) {
  const auto type = velox::ROW("a", velox::BIGINT());
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithSpills(/*indexSpill=*/true));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Resuming checkpoint index spills is not supported yet");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithSpills(/*indexSpill=*/false));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            type,
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Resuming checkpoint dictionary spills is not supported yet");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

TEST_F(WriterResumeTest, resumeKeepsFileLevelEncodings) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a", "s"},
      {vectorMaker.flatVector<int64_t>({1, 2, 3, 4}),
       vectorMaker.flatVector<velox::StringView>({"a", "b", "c", "d"})});
  const auto runCase = [&](const nimble::WriterOptions& options) {
    std::string file;
    CheckpointFileState state;
    {
      nimble::Writer writer{
          input->type(),
          std::make_unique<RecordingCheckpointWriteFile>(file, state),
          *rootPool_,
          options};
      writer.write(input->slice(0, 2));
      writer.suspend();
    }
    auto resumed = resumeCheckpointWriter(
        input->type(), file, file.size(), *rootPool_, options, state);
    resumed->write(input->slice(2, 2));
    resumed->close();
    expectCheckpointRows(file, *leafPool_, input);
    auto tablet = checkpointTablet(file, *leafPool_);
    auto readFile =
        std::make_shared<velox::InMemoryReadFile>(std::string{file});
    EXPECT_EQ(
        tablet->checksum(),
        nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
    return tablet;
  };

  {
    auto options = checkpointWriterOptions();
    options.enableStreamChecksums = true;
    const auto tablet = runCase(options);
    EXPECT_FALSE(tablet->properties().streamTrailerLayout().fields().empty());
  }
  {
    auto options = checkpointWriterOptions();
    options.experimentalCompactRowCountEncoding = true;
    const auto tablet = runCase(options);
    EXPECT_TRUE(tablet->properties().compactRowCountEncoding());
  }
}

TEST_F(WriterResumeTest, resumeLogsWholeFileClose) {
  // Share the metrics with the test after each writer releases its logger.
  class FileCloseRecordingLogger final : public nimble::MetricsLogger {
   public:
    explicit FileCloseRecordingLogger(
        std::vector<nimble::FileCloseMetrics>& closes)
        : closes_{closes} {}

    void logFileClose(const nimble::FileCloseMetrics& metrics) const override {
      closes_.push_back(metrics);
    }

   private:
    // Records each logged file close.
    std::vector<nimble::FileCloseMetrics>& closes_;
  };

  std::vector<nimble::FileCloseMetrics> closes;
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4, 5})});
  auto options = checkpointWriterOptions();
  options.metricsLogger = std::make_shared<FileCloseRecordingLogger>(closes);
  std::string file;
  CheckpointFileState state;
  {
    nimble::Writer writer{
        input->type(),
        std::make_unique<RecordingCheckpointWriteFile>(file, state),
        *rootPool_,
        options};
    writer.write(input->slice(0, 2));
    writer.suspend();
  }
  EXPECT_TRUE(closes.empty());
  auto resumed = resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, options, state);
  resumed->write(input->slice(2, 3));
  resumed->close();
  ASSERT_EQ(closes.size(), 1);
  EXPECT_EQ(closes[0].rowCount, 5);
  EXPECT_EQ(closes[0].stripeCount, 2);
  EXPECT_EQ(closes[0].fileSize, file.size());
}

TEST_F(WriterResumeTest, resumeIsNotImplementedForUnsupportedOptions) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  const auto rejectResume = [&](nimble::WriterOptions options,
                                std::string_view message) {
    std::string file{suspendedFile};
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            input->type(),
            file,
            file.size(),
            *rootPool_,
            std::move(options),
            state),
        message);
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);
  };

  {
    auto options = checkpointWriterOptions();
    options.experimentalSharedDictionaryEncoding =
        nimble::SharedDictionaryEncodingConfig::builder()
            .addColumnDictionary("a", nimble::SharedDictionaryConfig{})
            .build();
    rejectResume(std::move(options), "shared dictionaries");
  }
  {
    auto options = checkpointWriterOptions();
    options.clusterIndexConfig = nimble::index::ClusterIndexConfigBuilder{}
                                     .withKeyColumns({"a"})
                                     .build();
    rejectResume(std::move(options), "cluster indexes");
  }
  {
    auto options = checkpointWriterOptions();
    options.denseIndexConfigs.push_back(
        nimble::index::HashIndexConfigBuilder{}.withKeyColumns({"a"}).build());
    rejectResume(std::move(options), "dense indexes");
  }
  {
    auto options = checkpointWriterOptions();
    nimble::VectorIndexConfig config;
    config.columnName = "embedding";
    config.dimensions = 2;
    config.indexType = nimble::VectorIndexType::kIvfFlat;
    config.numPartitions = 1;
    options.vectorIndexConfigs.push_back(config);
    options.vectorIndexWriterFactory = nimble::index::VectorIndexWriter::create;
    rejectResume(std::move(options), "vector indexes");
  }
  {
    auto options = checkpointWriterOptions();
    options.enableChunkStats = true;
    options.enableChunking = true;
    rejectResume(std::move(options), "chunk statistics");
  }
  {
    auto options = checkpointWriterOptions();
    options.enableChunkIndex = true;
    options.enableChunking = true;
    rejectResume(std::move(options), "enableChunkIndex");
  }
  {
    auto options = checkpointWriterOptions();
    options.enableStatsCollection = true;
    rejectResume(std::move(options), "column statistics");
  }
  {
    const auto flatMapInput = vectorMaker.rowVector(
        {"fm"},
        {vectorMaker.mapVector<int64_t, int64_t>({{{1, 10}}, {{2, 20}}})});
    auto options = checkpointWriterOptions();
    options.flatMapColumns.emplace("fm", std::set<std::string>{});
    auto file =
        suspendCheckpointRows(flatMapInput, *rootPool_, std::move(options));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            flatMapInput->type(),
            file,
            file.size(),
            *rootPool_,
            checkpointWriterOptions(),
            state),
        "Resuming a file with flat-map columns is not supported yet.");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

} // namespace facebook
