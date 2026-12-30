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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/fuzzer/encoding_selection/NimbleWriterFuzzerRunner.h"

DECLARE_int32(nimble_writer_fuzzer_duration_sec);
DECLARE_bool(nimble_writer_fuzzer_require_coverage);
DECLARE_bool(nimble_writer_fuzzer_suspend_and_resume);
DECLARE_uint64(nimble_writer_fuzzer_resume_file_size);

namespace facebook::nimble::fuzzer {
namespace {

TEST(NimbleWriterFuzzerRunnerTest, runsSuspendAndResume) {
  gflags::FlagSaver flagSaver;
  // Set through gflags so that the runner sees the seed as given and keeps
  // it, instead of drawing a random one.
  gflags::SetCommandLineOption("nimble_writer_fuzzer_seed", "1");
  FLAGS_nimble_writer_fuzzer_duration_sec = 0;
  FLAGS_nimble_writer_fuzzer_suspend_and_resume = true;
  // A small target size keeps the run short.
  FLAGS_nimble_writer_fuzzer_resume_file_size = 1 << 20;
  runNimbleWriterFuzzer();
}

TEST(NimbleWriterFuzzerRunnerTest, rejectsZeroResumeFileSize) {
  gflags::FlagSaver flagSaver;
  FLAGS_nimble_writer_fuzzer_resume_file_size = 0;
  NIMBLE_ASSERT_USER_THROW(
      runNimbleWriterFuzzer(),
      "--nimble_writer_fuzzer_resume_file_size must be positive");
}

TEST(NimbleWriterFuzzerRunnerTest, rejectsSuspendAndResumeWithCoverage) {
  gflags::FlagSaver flagSaver;
  FLAGS_nimble_writer_fuzzer_suspend_and_resume = true;
  FLAGS_nimble_writer_fuzzer_require_coverage = true;
  NIMBLE_ASSERT_USER_THROW(
      runNimbleWriterFuzzer(),
      "--nimble_writer_fuzzer_require_coverage cannot be combined with "
      "--nimble_writer_fuzzer_suspend_and_resume");
}

} // namespace
} // namespace facebook::nimble::fuzzer
