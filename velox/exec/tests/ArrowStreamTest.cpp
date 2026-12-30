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

#include "velox/vector/arrow/Bridge.h"

#include <cerrno>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"

namespace facebook::velox::exec {
namespace {

class ArrowStreamTest : public test::OperatorTestBase {
 protected:
  // A mock Arrow reader returns an Arrow array for each call of getNext.
  class ArrowReader {
   public:
    ArrowReader(
        std::shared_ptr<memory::MemoryPool> pool,
        const std::vector<RowVectorPtr>& vectors,
        const TypePtr& type,
        bool failGetNext = false,
        bool failGetSchema = false,
        bool writeOutputOnFailure = true)
        : pool_(pool),
          vectors_(vectors),
          type_(type),
          failGetNext_(failGetNext),
          failGetSchema_(failGetSchema),
          writeOutputOnFailure_(writeOutputOnFailure) {}

    int getNext(struct ArrowArray* outArray) {
      if (failGetNext_ && !writeOutputOnFailure_) {
        return EIO;
      }
      if (vectorIndex_ < vectors_.size()) {
        exportToArrow(vectors_[vectorIndex_], *outArray, pool_.get(), options_);
        vectorIndex_ += 1;
      } else {
        // End of stream. Mark the array released.
        outArray->release = nullptr;
      }
      return failGetNext_ ? EIO : 0;
    }

    int getArrowSchema(ArrowSchema& out) {
      if (failGetSchema_ && !writeOutputOnFailure_) {
        return EINVAL;
      }
      exportToArrow(BaseVector::create(type_, 0, pool_.get()), out, options_);
      return failGetSchema_ ? EINVAL : 0;
    }

   private:
    ArrowOptions options_;
    const std::shared_ptr<memory::MemoryPool> pool_;
    const std::vector<RowVectorPtr>& vectors_;
    const TypePtr type_;
    const bool failGetNext_;
    const bool failGetSchema_;
    // Whether a failing call exports to its output before returning the
    // error. The C stream interface leaves the output unspecified on error.
    const bool writeOutputOnFailure_;
    int vectorIndex_ = 0;
  };

  // For the export from Arrow reader to Arrow array stream.
  class ExportedArrayStream {
   public:
    ExportedArrayStream() = delete;

    struct PrivateData {
      explicit PrivateData(std::shared_ptr<ArrowReader> reader)
          : reader_(std::move(reader)) {}

      int getSchema(struct ArrowSchema* outSchema) {
        const int errorCode = reader_->getArrowSchema(*outSchema);
        lastError_ = errorCode == 0 ? "" : "get_schema failed.";
        return errorCode;
      }

      int getNext(struct ArrowArray* outArray) {
        const int errorCode = reader_->getNext(outArray);
        lastError_ = errorCode == 0 ? "" : "get_next failed.";
        return errorCode;
      }

      const char* getLastError() {
        return lastError_.empty() ? nullptr : lastError_.c_str();
      }

     private:
      std::shared_ptr<ArrowReader> reader_;
      std::string lastError_;
    };

    static int getSchema(
        struct ArrowArrayStream* stream,
        struct ArrowSchema* outSchema) {
      return privateData(stream)->getSchema(outSchema);
    }

    static int getNext(
        struct ArrowArrayStream* stream,
        struct ArrowArray* outArray) {
      return privateData(stream)->getNext(outArray);
    }

    static void release(struct ArrowArrayStream* stream) {
      if (stream->release == nullptr) {
        // Array stream is released.
        return;
      }
      VELOX_CHECK_NOT_NULL(privateData(stream));
      delete privateData(stream);
      // Mark stream as released.
      stream->release = nullptr;
    }

    static const char* getLastError(struct ArrowArrayStream* stream) {
      return privateData(stream)->getLastError();
    }

   private:
    static PrivateData* privateData(struct ArrowArrayStream* stream) {
      return reinterpret_cast<PrivateData*>(stream->private_data);
    }
  };

  void exportArrowStream(
      std::shared_ptr<ArrowReader> reader,
      struct ArrowArrayStream* out) {
    out->get_schema = ExportedArrayStream::getSchema;
    out->get_next = ExportedArrayStream::getNext;
    out->get_last_error = ExportedArrayStream::getLastError;
    out->release = ExportedArrayStream::release;
    out->private_data = new ExportedArrayStream::PrivateData{std::move(reader)};
  }
};

TEST_F(ArrowStreamTest, basic) {
  vector_size_t size = 1'000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 3; ++i) {
    vectors.push_back(makeRowVector(
        {makeFlatVector<bool>(
             size, [](auto row) { return (row / 10) % 2 == 0; }, nullEvery(3)),
         makeFlatVector<int8_t>(
             size, [](auto row) { return row % 100; }, nullEvery(5)),
         makeFlatVector<int16_t>(
             size, [&](auto row) { return row * i; }, nullEvery(2)),
         makeFlatVector<int32_t>(
             size, [](auto row) { return row; }, nullEvery(5)),
         makeFlatVector<int64_t>(
             size,
             [&](vector_size_t row) { return size * i + row; },
             nullEvery(5)),
         makeFlatVector<float>(
             size, [](vector_size_t row) { return row * 1.1; }, nullEvery(5)),
         makeFlatVector<double>(
             size, [](vector_size_t row) { return row * 1.3; }, nullEvery(11)),
         makeFlatVector<StringView>(
             size,
             [](vector_size_t row) {
               return StringView::makeInline(
                   std::to_string(100000000000 + (uint64_t)(row % 100)));
             },
             nullEvery(7)),
         makeFlatVector<Timestamp>(
             size,
             [&](vector_size_t row) { return Timestamp(row, row * 1000); },
             nullEvery(5))}));
  }
  createDuckDbTable(vectors);
  auto type = asRowType(vectors[0]->type());
  auto reader = std::make_shared<ArrowReader>(pool_, vectors, type);
  struct ArrowArrayStream arrowStream;
  exportArrowStream(reader, &arrowStream);
  auto plan = std::make_shared<core::ArrowStreamNode>(
      "0", type, std::make_shared<ArrowArrayStream>(arrowStream));
  assertQuery(plan, "SELECT * FROM tmp");
}

TEST_F(ArrowStreamTest, error) {
  vector_size_t size = 1'000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 3; ++i) {
    vectors.push_back(makeRowVector({makeFlatVector<int32_t>(
        size, [](auto row) { return row; }, nullEvery(5))}));
  }
  auto type = asRowType(vectors[0]->type());

  auto makeStream =
      [&](bool failGetNext, bool failGetSchema, bool writeOutputOnFailure) {
        struct ArrowArrayStream arrowStream;
        exportArrowStream(
            std::make_shared<ArrowReader>(
                pool_,
                vectors,
                type,
                failGetNext,
                failGetSchema,
                writeOutputOnFailure),
            &arrowStream);
        return arrowStream;
      };

  auto runPlan = [&](const struct ArrowArrayStream& arrowStream) {
    auto plan = std::make_shared<core::ArrowStreamNode>(
        "0", type, std::make_shared<ArrowArrayStream>(arrowStream));
    return test::AssertQueryBuilder(plan).countResults();
  };

  for (bool writeOutputOnFailure : {true, false}) {
    SCOPED_TRACE(fmt::format("writeOutputOnFailure: {}", writeOutputOnFailure));

    VELOX_ASSERT_THROW(
        runPlan(makeStream(
            /*failGetNext=*/true,
            /*failGetSchema=*/false,
            writeOutputOnFailure)),
        "Failed to call get_next on ArrowStream: get_next failed.");

    VELOX_ASSERT_THROW(
        runPlan(makeStream(
            /*failGetNext=*/false,
            /*failGetSchema=*/true,
            writeOutputOnFailure)),
        "Failed to call get_schema on ArrowStream: get_schema failed.");
  }

  // A stream may provide no error message, as either null or an empty string.
  // The error code describes the failure instead.
  auto nullMessage = +[](ArrowArrayStream*) -> const char* { return nullptr; };
  auto emptyMessage = +[](ArrowArrayStream*) -> const char* { return ""; };

  for (auto getLastError : {nullMessage, emptyMessage}) {
    SCOPED_TRACE(
        getLastError == nullMessage ? "Null message" : "Empty message");
    {
      auto arrowStream = makeStream(
          /*failGetNext=*/true,
          /*failGetSchema=*/false,
          /*writeOutputOnFailure=*/false);
      arrowStream.get_last_error = getLastError;
      VELOX_ASSERT_THROW(
          runPlan(arrowStream),
          "Failed to call get_next on ArrowStream: Input/output error");
    }

    {
      auto arrowStream = makeStream(
          /*failGetNext=*/false,
          /*failGetSchema=*/true,
          /*writeOutputOnFailure=*/false);
      arrowStream.get_last_error = getLastError;
      VELOX_ASSERT_THROW(
          runPlan(arrowStream),
          "Failed to call get_schema on ArrowStream: Invalid argument");
    }
  }
}

} // namespace
} // namespace facebook::velox::exec
