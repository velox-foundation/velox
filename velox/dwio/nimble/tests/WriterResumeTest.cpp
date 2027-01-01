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

#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <folly/json/json.h>
#include <zstd.h>

#include "flatbuffers/flatbuffers.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/File.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/memory/SharedArbitrator.h"
#include "velox/dwio/nimble/common/Checksum.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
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
  // Count closes of the file for write.
  uint32_t closeCalls{0};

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

  void close() override {
    ++state_.closeCalls;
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

// Points to the CheckpointFileSystem that Writer::resume() gets for a path
// under "checkpoint/" while resumeThrough() runs.
CheckpointFileSystem* activeFileSystem{nullptr};

// Resumes the file at 'path' through 'fileSystem' with 'options'.
// Writer::resume() finds the file system of a path in the registry, which
// cannot unregister, so the "checkpoint/" prefix is registered once per
// process.
std::unique_ptr<nimble::Writer> resumeThrough(
    CheckpointFileSystem& fileSystem,
    const velox::TypePtr& type,
    std::string_view path,
    uint64_t suspendedSize,
    velox::memory::MemoryPool& pool,
    nimble::WriterOptions options) {
  [[maybe_unused]] static const bool registered = [] {
    velox::filesystems::registerFileSystem(
        [](std::string_view filePath) {
          return filePath.starts_with("checkpoint/");
        },
        [](std::shared_ptr<const velox::config::ConfigBase> /*config*/,
           std::string_view /*filePath*/) {
          VELOX_CHECK_NOT_NULL(activeFileSystem);
          return std::shared_ptr<velox::filesystems::FileSystem>(
              activeFileSystem, [](velox::filesystems::FileSystem*) {});
        });
    return true;
  }();
  activeFileSystem = &fileSystem;
  SCOPE_EXIT {
    activeFileSystem = nullptr;
  };
  return nimble::Writer::resume(
      type, path, suspendedSize, pool, std::move(options));
}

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

// Resume 'bytes' through CheckpointFileSystem, which reports to 'state', with
// 'options', which must be the ones that suspended 'bytes'.
std::unique_ptr<nimble::Writer> resumeCheckpointWriter(
    const velox::TypePtr& type,
    std::string& bytes,
    uint64_t suspendedSize,
    velox::memory::MemoryPool& pool,
    CheckpointFileState& state,
    nimble::WriterOptions options = checkpointWriterOptions()) {
  CheckpointFileSystem fileSystem{bytes, state};
  return resumeThrough(
      fileSystem,
      type,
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

// Builds a suspended file with no stripes whose optional sections are
// 'checkpoint' and, unless it is empty, the schema section 'schema', for
// checkpoints the writer never produces.
std::string suspendedTabletWithCheckpoint(
    velox::memory::MemoryPool& pool,
    std::string_view checkpoint,
    std::string_view schema) {
  std::string bytes;
  velox::InMemoryWriteFile file{&bytes};
  auto tabletWriter = nimble::TabletWriter::create(&file, pool, {});
  if (!schema.empty()) {
    tabletWriter->writeOptionalSection(
        std::string{nimble::kSchemaSection}, schema);
  }
  tabletWriter->writeOptionalSection(
      std::string{nimble::kCheckpointSection}, checkpoint);
  tabletWriter->close();
  file.close();
  return bytes;
}

// Serializes a checkpoint with 'version' and without a data checksum state.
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

// Returns the JSON of the data checksum state of no bytes, with its length set
// to 'length'.
std::string dataChecksumStateWithLength(uint64_t length) {
  auto state = nimble::ChecksumFactory::create(nimble::ChecksumType::XXH3_64)
                   ->serialize();
  state["length"] = static_cast<int64_t>(length);
  return folly::toJson(state);
}

// Serializes a checkpoint with the data checksum state of no bytes, with its
// length set to 'length'.
std::string checkpointWithDataChecksumStateLength(uint64_t length) {
  return nimble::Checkpoint::serialize(1, dataChecksumStateWithLength(length));
}

// Returns the number of bytes that the data checksum state saved in
// 'checkpoint' covers.
uint64_t savedDataChecksumStateLength(const nimble::Checkpoint& checkpoint) {
  return folly::parseJson(checkpoint.dataChecksumState())["length"].getInt();
}

// Serializes a checkpoint carrying one index spill, or one dictionary spill
// when 'indexSpill' is false, and the data checksum state of no bytes.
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
  const auto dataChecksumState = folly::toJson(
      nimble::ChecksumFactory::create(nimble::ChecksumType::XXH3_64)
          ->serialize());
  builder.Finish(
      nimble::serialization::CreateCheckpoint(
          builder,
          nimble::kCheckpointVersion,
          builder.CreateVector(indexSpills),
          /*next_stream_offset=*/1,
          builder.CreateVector(dictionarySpills),
          builder.CreateVector(
              reinterpret_cast<const uint8_t*>(dataChecksumState.data()),
              dataChecksumState.size())));
  return std::string{
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize()};
}

// A failed resume must preserve the bytes.
void expectFailedResume(
    const std::string& bytes,
    const std::string& before,
    const CheckpointFileState& state,
    uint32_t expectedWriteOpens) {
  EXPECT_EQ(bytes, before);
  EXPECT_EQ(state.writeOpens, expectedWriteOpens);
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
  writer.write(input);
  writer.suspend();
  const auto suspendedSize = suspendedWriterSize(writer);
  EXPECT_EQ(suspendedSize, file.size());
  const auto suspendedBytes = file;
  const auto before = checkpointTablet(file, *leafPool_);
  auto resumed = resumeCheckpointWriter(
      input->type(), file, suspendedSize, *rootPool_, state);
  EXPECT_EQ(file, suspendedBytes);
  EXPECT_EQ(suspendedWriterSize(*resumed), suspendedSize);
  resumed->close();

  std::string referenceFile;
  nimble::Writer reference{
      input->type(),
      std::make_unique<velox::InMemoryWriteFile>(&referenceFile),
      *rootPool_,
      checkpointWriterOptions()};
  reference.write(input);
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
  EXPECT_EQ(state.closeCalls, 2);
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
      input->type(), file, file.size(), *rootPool_, state);
  resumed->close();
  EXPECT_EQ(file.substr(0, suspendedBytes.size()), suspendedBytes);
  EXPECT_GT(file.size(), suspendedBytes.size());
  const auto after = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(after->suspended());
  EXPECT_EQ(after->tabletRowCount(), before->tabletRowCount());
  ASSERT_EQ(after->stripeCount(), before->stripeCount());
  EXPECT_EQ(after->stripeOffset(0), before->stripeOffset(0));
  EXPECT_EQ(state.closeCalls, 1);
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      after->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumedWriterKeepsWriting) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const std::vector<velox::RowVectorPtr> batches{
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})}),
      vectorMaker.rowVector(
          {"a"}, {vectorMaker.flatVector<int64_t>({3, 4, 5})}),
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({6})}),
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({7})}),
  };
  const auto& type = batches[0]->type();
  auto file =
      suspendCheckpointRows(batches[0], *rootPool_, checkpointWriterOptions());

  // Resume, write the second batch and suspend again.
  {
    const auto suspendedFile = file;
    CheckpointFileState state;
    auto resumed =
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state);
    resumed->write(batches[1]);
    resumed->suspend();
    EXPECT_EQ(file.substr(0, suspendedFile.size()), suspendedFile);
    EXPECT_EQ(state.closeCalls, 1);
  }

  // Resume, write the third batch and flush it, then write the last batch and
  // close the file.
  {
    const auto suspendedFile = file;
    CheckpointFileState state;
    auto resumed =
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state);
    resumed->write(batches[2]);
    resumed->flush();
    resumed->write(batches[3]);
    resumed->close();
    EXPECT_EQ(file.substr(0, suspendedFile.size()), suspendedFile);
    EXPECT_EQ(state.closeCalls, 1);
  }

  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  EXPECT_EQ(tablet->stripeCount(), batches.size());
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(
      file,
      *leafPool_,
      vectorMaker.rowVector(
          {"a"}, {vectorMaker.flatVector<int64_t>({1, 2, 3, 4, 5, 6, 7})}));
}

TEST_F(WriterResumeTest, resumeFromLastSuspend) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  auto file =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());

  // Suspend the resumed writer twice more. Each suspend appends a new tail
  // after the file and leaves the tails before it as bytes that no footer
  // references.
  std::vector<std::string> suspendedFiles{file};
  for (int suspend = 0; suspend < 2; ++suspend) {
    CheckpointFileState state;
    resumeCheckpointWriter(input->type(), file, file.size(), *rootPool_, state)
        ->suspend();
    const auto tablet = checkpointTablet(file, *leafPool_);
    EXPECT_TRUE(tablet->suspended());
    EXPECT_EQ(suspendTailOffset(*tablet), suspendedFiles.back().size());
    suspendedFiles.push_back(file);
  }

  // Resume from each former suspend, which fails without changing the file.
  for (size_t former = 0; former + 1 < suspendedFiles.size(); ++former) {
    SCOPED_TRACE(fmt::format("former suspend {}", former));
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            input->type(),
            file,
            suspendedFiles[former].size(),
            *rootPool_,
            state),
        "Suspended file must end at the size saved at suspend");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Resume from the last suspend and finish the file.
  CheckpointFileState state;
  resumeCheckpointWriter(input->type(), file, file.size(), *rootPool_, state)
      ->close();
  EXPECT_EQ(
      file.substr(0, suspendedFiles.back().size()), suspendedFiles.back());
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  ASSERT_EQ(tablet->stripeCount(), 1);
  EXPECT_EQ(tablet->stripeGroupsMetadata().size(), 1);
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeAfterEmptySuspend) {
  const auto type = velox::ROW("a", velox::BIGINT());
  std::string file;
  nimble::Writer writer{
      type,
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      checkpointWriterOptions()};
  writer.suspend();
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      type, file, suspendedWriterSize(writer), *rootPool_, state);
  resumed->close();
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  EXPECT_EQ(tablet->tabletRowCount(), 0);
  EXPECT_EQ(tablet->stripeCount(), 0);
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
}

TEST_F(WriterResumeTest, resumeWithoutMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  const auto makeOptions = [] {
    auto options = checkpointWriterOptions();
    options.metadata.clear();
    return options;
  };
  auto file = suspendCheckpointRows(input, *rootPool_, makeOptions());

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
      input->type(), file, file.size(), *rootPool_, state, makeOptions());
  resumed->close();

  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_FALSE(tablet->suspended());
  auto readFile = std::make_shared<velox::InMemoryReadFile>(std::string{file});
  EXPECT_EQ(
      tablet->checksum(),
      nimble::TabletReader::calculateChecksum(*leafPool_, readFile.get()));
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeKeepsProvidedMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});

  // Give the provider a key of its own and a key that overrides the options.
  const auto makeOptions = [] {
    auto options = checkpointWriterOptions();
    options.metadata = {{"static", "options"}, {"shared", "options"}};
    options.metadataProvider = [] {
      return std::unordered_map<std::string, std::string>{
          {"shared", "provider"}, {"dynamic", "provider"}};
    };
    return options;
  };
  auto file = suspendCheckpointRows(input, *rootPool_, makeOptions());
  CheckpointFileState state;
  resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, state, makeOptions())
      ->close();

  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  const nimble::BatchReader reader(readFile.get(), *leafPool_);
  const std::map<std::string, std::string> expected{
      {"static", "options"}, {"shared", "provider"}, {"dynamic", "provider"}};
  EXPECT_EQ(reader.metadata(), expected);
}

TEST_F(WriterResumeTest, resumeKeepsTopLevelNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  input->setNull(0, true);
  auto file =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, state);
  resumed->close();
  const auto tablet = checkpointTablet(file, *leafPool_);
  EXPECT_TRUE(tablet->properties().hasTopLevelNulls());
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeRetryAfterReadFailure) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());

  // Count the reads of resume.
  uint32_t numReads{0};
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    resumeCheckpointWriter(input->type(), file, file.size(), *rootPool_, state)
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
              input->type(), file, file.size(), *rootPool_, state));
        },
        testing::ThrowsMessage<std::runtime_error>(
            testing::HasSubstr("Injected checkpoint read failure")));
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);

    state.failingRead = 0;
    auto resumed = resumeCheckpointWriter(
        input->type(), file, file.size(), *rootPool_, state);
    resumed->close();
    EXPECT_EQ(state.closeCalls, 1);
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

TEST_F(WriterResumeTest, resumeRejectsBytesPastSuspendedSize) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
  std::string file{suspendedFile + "dirty"};
  const auto before = file;
  CheckpointFileState state;
  NIMBLE_ASSERT_FILE_THROW(
      resumeCheckpointWriter(
          input->type(), file, suspendedFile.size(), *rootPool_, state),
      "Suspended file must end at the size saved at suspend");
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
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "without a checkpoint");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize + 1, *rootPool_, state),
        "Suspended file must end at the size saved at suspend");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);
  }

  // Reject a file system that opens an empty file for write instead of
  // reopening the file at its end.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    state.replaceOnWriteOpen = true;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(type, file, suspendedSize, *rootPool_, state),
        "File system must reopen the file at the end that resume read");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{"short"};
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "is smaller than postscript size");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    file.resize(file.size() - 7);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Magic number mismatch");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // The checksum does not cover the postscript's checksum type and version.
  // The data checksum state names the type too, so a postscript type that
  // differs from it is corrupt.
  {
    std::string file{suspendedFile};
    file.at(file.size() - nimble::kPostscriptSize + 5) = 7;
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, suspendedSize, *rootPool_, state),
        "Checkpoint data checksum state has another checksum type than the file");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file{suspendedFile};
    file.at(file.size() - 6) = 1;
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(type, file, suspendedSize, *rootPool_, state),
        "Unsupported file version");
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
            state),
        "lay out streams differently");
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
            state),
        "lay out streams differently");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }

  // Reject a 'type' that lacks a column that 'options' names. The writer
  // rejects it before it restores the file.
  {
    auto options = checkpointWriterOptions();
    options.dictionaryArrayColumns.insert("a");
    std::string file = suspendCheckpointRows(input, *rootPool_, options);
    const auto before = file;
    CheckpointFileState state;
    VELOX_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            velox::ROW("b", velox::BIGINT()),
            file,
            file.size(),
            *rootPool_,
            state,
            std::move(options)),
        "Field not found: a");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/1);
  }

  // Reject 'options' that change a file property that describes every stripe.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    auto options = checkpointWriterOptions();
    options.experimentalCompactRowCountEncoding = true;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize, *rootPool_, state, std::move(options)),
        "'options' must keep the compact row count encoding of the suspended file");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    auto options = checkpointWriterOptions();
    options.enableStreamChecksums = true;
    NIMBLE_ASSERT_USER_THROW(
        resumeCheckpointWriter(
            type, file, suspendedSize, *rootPool_, state, std::move(options)),
        "'options' must keep the stream trailer layout of the suspended file");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/1);
  }

  // Pass through the storage error for a missing file, without opening any
  // file for write, which could create it.
  {
    std::string file{suspendedFile};
    CheckpointFileState state;
    CheckpointFileSystem fileSystem{file, state};
    VELOX_ASSERT_THROW(
        resumeThrough(
            fileSystem,
            type,
            "checkpoint/missing",
            suspendedSize,
            *rootPool_,
            checkpointWriterOptions()),
        "No such file or directory");
    expectFailedResume(file, suspendedFile, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithDataChecksumStateLength(0), /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "missing its schema section");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a checkpoint without the data checksum state rather than reread the
  // file to validate it.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        checkpointWithVersion(nimble::kCheckpointVersion),
        /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Checkpoint is missing the data checksum state that suspend() saves");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a data checksum state that folly cannot parse although it is valid
  // JSON, here an accumulator written as an unsigned integer above the int64
  // range. folly reports it as a range error.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        nimble::Checkpoint::serialize(
            1,
            R"({"accumulators":[18446744073709551615],"length":0,"type":"XXH3_64"})"),
        /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    EXPECT_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        std::range_error);
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a data checksum state that covers bytes past those that the file
  // checksum covers. ChecksumFactory::deserialize() does not check the
  // length.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        checkpointWithDataChecksumStateLength(1 << 20),
        /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Checkpoint data checksum state covers bytes past the checksummed bytes");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a data checksum state that leaves fewer than 64 bytes to rehash,
  // which the checksum needs to finish.
  {
    // Builds the file with a data checksum state of 'length'. The JSON of the
    // state grows with the digits of the length, so check that the length below
    // keeps the size of the file.
    const auto fileWithLength = [&](uint64_t length) {
      return suspendedTabletWithCheckpoint(
          *leafPool_,
          checkpointWithDataChecksumStateLength(length),
          /*schema=*/"");
    };
    const auto checksummedEnd = fileWithLength(0).size() -
        nimble::kPostscriptSize + nimble::kPostscriptChecksumedSize;
    std::string file = fileWithLength(checksummedEnd / 64 * 64);
    ASSERT_EQ(file.size(), fileWithLength(0).size());
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Checkpoint data checksum state must leave at least 64 bytes to rehash");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Reject a checkpoint that a newer writer wrote.
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_,
        checkpointWithVersion(nimble::kCheckpointVersion + 1),
        /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Unsupported checkpoint version");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithVersion(/*version=*/0), /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Unsupported checkpoint version");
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
  const auto checkpoint = tablet->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  ASSERT_FALSE(checkpoint->dataChecksumState().empty());
  const auto dataChecksumStateOffset = suspendedFile.find(
      checkpoint->dataChecksumState(), checkpointSection.offset());
  ASSERT_NE(dataChecksumStateOffset, std::string::npos);
  const uint64_t postscriptOffset =
      suspendedFile.size() - nimble::kPostscriptSize;
  const auto postscript = nimble::Postscript::parse(
      std::string_view{suspendedFile}.substr(postscriptOffset));
  ASSERT_EQ(
      postscript.footerCompressionType(),
      nimble::CompressionType::Uncompressed);
  const auto footerOffset = postscriptOffset - postscript.footerSize();

  // Resumes 'file', a corrupt copy of 'suspendedFile', and expects 'message'.
  const auto expectRejected = [&](std::string file, std::string_view message) {
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_FILE_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, state),
        message);
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  };

  // Resumes 'file', a corrupt copy of 'suspendedFile', and expects an error
  // with 'message' that TabletReader raises as an internal error.
  const auto expectInternalError = [&](std::string file,
                                       std::string_view message) {
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, state),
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

  // Change the opening brace of the saved data checksum state, so that it is no
  // longer JSON.
  {
    SCOPED_TRACE("saved data checksum state JSON");
    std::string file{suspendedFile};
    file.at(dataChecksumStateOffset) =
        static_cast<char>(file.at(dataChecksumStateOffset) ^ 1);
    const auto before = file;
    CheckpointFileState state;
    EXPECT_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, state),
        folly::json::parse_error);
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Rename the checksum type in the saved data checksum state to XXH3_65. A
  // newer writer may save a type that this build does not know, so resume
  // reports it as not supported.
  {
    SCOPED_TRACE("saved data checksum state type");
    const auto typeOffset =
        suspendedFile.find("\"XXH3_64\"", dataChecksumStateOffset);
    ASSERT_NE(typeOffset, std::string::npos);
    std::string file{suspendedFile};
    file.at(typeOffset + 7) = '5';
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_UNSUPPORTED_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, state),
        "Unsupported checksum type");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }

  // Flip the low bit of the top byte of the size of the data_checksum_state
  // vector, the 4 bytes before the state, so that the state runs past the
  // checkpoint section. The checkpoint's own verification must reject it.
  {
    SCOPED_TRACE("data checksum state vector size");
    expectFlipRejected(
        dataChecksumStateOffset - 1, 1, "Corrupt checkpoint section");
  }

  // Reject a corrupt footer size or footer compression type, the postscript's
  // checksummed bytes. Resume reads the footer through them to find the
  // checkpoint.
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
  // which resume reads to find the checkpoint.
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
      std::string file{suspendedFile};
      const auto sizeOffset = lastByteOffset(sections->sizes());
      file.at(sizeOffset) = static_cast<char>(file.at(sizeOffset) ^ 1);
      expectInternalError(
          std::move(file),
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
    expectInternalError(
        std::move(file), "Unsupported metadata compression type");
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
      {"a"}, {vectorMaker.flatVector<int64_t>(1'000, [](auto row) {
        return row * 7'919;
      })});
  const auto suspendedFile =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());

  // Resumes and closes 'file', and returns the closed file.
  const auto resumeAndClose = [&](std::string file) {
    {
      CheckpointFileState state;
      auto resumed = resumeCheckpointWriter(
          input->type(), file, file.size(), *rootPool_, state);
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

  // Flip the first stripe byte, which the saved data checksum state covers, so
  // resume does not reread it. The closed file stores the checksum of the
  // original bytes, so its checksum reports the flip.
  const auto suspended = checkpointTablet(suspendedFile, *leafPool_);
  const auto checkpoint = suspended->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  const auto stripeOffset = suspended->stripeOffset(0);
  ASSERT_LT(stripeOffset, savedDataChecksumStateLength(*checkpoint));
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
      {"a"}, {vectorMaker.flatVector<int64_t>(1'000, [](auto row) {
        return row * 7'919;
      })});
  auto file =
      suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());

  // Resume reads only the sections after the stripes, and rereads the file
  // from the length of the saved data checksum state, at most 256 bytes before
  // the checkpoint, to continue the checksum. The sections can start before or
  // after that length, depending on the size of the metadata section, which
  // holds the host name by default.
  const auto tablet = checkpointTablet(file, *leafPool_);
  const auto checkpoint = tablet->checkpoint();
  ASSERT_TRUE(checkpoint.has_value());
  const auto length = savedDataChecksumStateLength(*checkpoint);
  ASSERT_GT(length, 0);
  CheckpointFileState state;
  auto resumed = resumeCheckpointWriter(
      input->type(), file, file.size(), *rootPool_, state);
  EXPECT_THAT(state.readOffsets, testing::Contains(length));
  EXPECT_THAT(
      state.readOffsets,
      testing::Each(testing::Ge(std::min(length, suspendTailOffset(*tablet)))));
  resumed->close();
  expectCheckpointRows(file, *leafPool_, input);
}

TEST_F(WriterResumeTest, resumeReadsCompressedMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input =
      vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});

  // Compress every metadata section that shrinks, including the footer, which
  // resume decompresses.
  auto options = checkpointWriterOptions();
  options.metadataCompressionThreshold = 0;
  const auto suspendedFile = suspendCheckpointRows(input, *rootPool_, options);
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
        state,
        options);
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
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            input->type(), file, file.size(), *rootPool_, state),
        "Error uncompressing data");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

TEST_F(WriterResumeTest, resumeIsNotImplementedForCheckpointSpills) {
  const auto type = velox::ROW("a", velox::BIGINT());
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithSpills(/*indexSpill=*/true), /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Resuming checkpoint index spills is not supported yet");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    std::string file = suspendedTabletWithCheckpoint(
        *leafPool_, checkpointWithSpills(/*indexSpill=*/false), /*schema=*/"");
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(type, file, file.size(), *rootPool_, state),
        "Resuming checkpoint dictionary spills is not supported yet");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

TEST_F(WriterResumeTest, resumeKeepsFileLevelEncodings) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"a", "s"},
      {vectorMaker.flatVector<int64_t>({1, 2}),
       vectorMaker.flatVector<velox::StringView>({"a", "b"})});
  const auto runCase = [&](const nimble::WriterOptions& options) {
    std::string file;
    CheckpointFileState state;
    {
      nimble::Writer writer{
          input->type(),
          std::make_unique<RecordingCheckpointWriteFile>(file, state),
          *rootPool_,
          options};
      writer.write(input);
      writer.suspend();
    }
    auto resumed = resumeCheckpointWriter(
        input->type(), file, file.size(), *rootPool_, state, options);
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

TEST_F(WriterResumeTest, resumeKeepsKeyListHybridFlatMap) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // Write key 7, which no configured group lists. A key-list Default group
  // keeps it out of the schema, so the resumed writer lays out the same
  // streams.
  const auto hybridInput = vectorMaker.rowVector(
      {"hybrid"},
      {vectorMaker.mapVector<int32_t, int64_t>({{{1, 10}}, {{7, 70}}})});
  auto options = checkpointWriterOptions();
  options.hybridFlatMapColumns.emplace(
      "hybrid",
      nimble::HybridFlatMap{
          nimble::ScalarKind::Int32,
          {{.groupId = 1, .groupKeys = {"1"}},
           {.groupId = nimble::HybridFlatMap::kDefaultGroupId,
            .groupKeys = {}}},
          nimble::HybridFlatMap::KeyPresenceMode::kKeyList});
  auto file = suspendCheckpointRows(hybridInput, *rootPool_, options);
  CheckpointFileState state;
  resumeCheckpointWriter(
      hybridInput->type(),
      file,
      file.size(),
      *rootPool_,
      state,
      std::move(options))
      ->close();
  expectCheckpointRows(file, *leafPool_, hybridInput);
}

TEST_F(WriterResumeTest, resumeIsNotImplementedForUnsupportedOptions) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  {
    const auto flatMapInput = vectorMaker.rowVector(
        {"fm"},
        {vectorMaker.mapVector<int64_t, int64_t>({{{1, 10}}, {{2, 20}}})});
    auto options = checkpointWriterOptions();
    options.flatMapColumns.emplace("fm", std::set<std::string>{});
    auto file = suspendCheckpointRows(flatMapInput, *rootPool_, options);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            flatMapInput->type(),
            file,
            file.size(),
            *rootPool_,
            state,
            std::move(options)),
        "Resuming a file with flat-map columns is not supported yet.");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    // Write key 7, which no configured group lists, so the bitmap Default
    // group adds it to the schema.
    const auto hybridInput = vectorMaker.rowVector(
        {"hybrid"},
        {vectorMaker.mapVector<int32_t, int64_t>({{{1, 10}}, {{7, 70}}})});
    auto options = checkpointWriterOptions();
    options.hybridFlatMapColumns.emplace(
        "hybrid",
        nimble::HybridFlatMap{
            nimble::ScalarKind::Int32,
            {{.groupId = 1, .groupKeys = {"1"}},
             {.groupId = nimble::HybridFlatMap::kDefaultGroupId,
              .groupKeys = {}}},
            nimble::HybridFlatMap::KeyPresenceMode::kBitmap});
    auto file = suspendCheckpointRows(hybridInput, *rootPool_, options);
    const auto before = file;
    CheckpointFileState state;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            hybridInput->type(),
            file,
            file.size(),
            *rootPool_,
            state,
            std::move(options)),
        "Resuming a file with a bitmap Default group in a hybrid flat-map column is not supported yet.");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
  {
    // Reject resume options with a feature that suspend() rejects before
    // opening the file.
    const auto input =
        vectorMaker.rowVector({"a"}, {vectorMaker.flatVector<int64_t>({1, 2})});
    auto file =
        suspendCheckpointRows(input, *rootPool_, checkpointWriterOptions());
    const auto before = file;
    CheckpointFileState state;
    auto options = checkpointWriterOptions();
    options.enableChunkStats = true;
    NIMBLE_ASSERT_THROW(
        resumeCheckpointWriter(
            input->type(),
            file,
            file.size(),
            *rootPool_,
            state,
            std::move(options)),
        "Suspending or resuming with chunk statistics is not supported yet.");
    expectFailedResume(file, before, state, /*expectedWriteOpens=*/0);
  }
}

} // namespace facebook
