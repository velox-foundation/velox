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

#include "velox/common/base/Status.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sstream>
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::test {
namespace {

TEST(StatusTest, testCodeAndMessage) {
  Status ok = Status::OK();
  ASSERT_EQ(StatusCode::kOK, ok.code());
  ASSERT_EQ("", ok.message());
  ASSERT_EQ("OK", ok.codeAsString());
  ASSERT_TRUE(ok.ok());
  ASSERT_FALSE(ok.isIOError());

  Status fileError = Status::IOError("file error");
  ASSERT_EQ(StatusCode::kIOError, fileError.code());
  ASSERT_EQ("file error", fileError.message());
}

TEST(StatusTest, testNoMessage) {
  Status fileError = Status::IOError();
  ASSERT_EQ(StatusCode::kIOError, fileError.code());
  ASSERT_EQ("", fileError.message());
  ASSERT_EQ("IOError: ", fileError.toString());
  ASSERT_EQ("IOError", fileError.codeAsString());
}

TEST(StatusTest, testToString) {
  Status fileError = Status::IOError("file error");
  ASSERT_EQ("IOError: file error", fileError.toString());
  ASSERT_EQ("IOError", fileError.codeAsString());

  std::stringstream ss;
  ss << fileError;
  ASSERT_EQ(fileError.toString(), ss.str());

  // Check that fmt has the right specializations.
  ASSERT_EQ(fileError.toString(), fmt::format("{}", fileError));
  ASSERT_EQ("Unknown error", fmt::format("{}", StatusCode::kUnknownError));
}

TEST(StatusTest, andStatus) {
  Status a = Status::OK();
  Status b = Status::OK();
  Status c = Status::Invalid("invalid value");
  Status d = Status::IOError("file error");

  Status res;
  res = a & b;
  ASSERT_TRUE(res.ok());
  res = a & c;
  ASSERT_TRUE(res.isInvalid());
  res = d & c;
  ASSERT_TRUE(res.isIOError());

  res = Status::OK();
  res &= c;
  ASSERT_TRUE(res.isInvalid());
  res &= d;
  ASSERT_TRUE(res.isInvalid());

  // With rvalues.
  res = Status::OK() & Status::Invalid("foo");
  ASSERT_TRUE(res.isInvalid());
  res = Status::Invalid("foo") & Status::OK();
  ASSERT_TRUE(res.isInvalid());
  res = Status::Invalid("foo") & Status::IOError("bar");
  ASSERT_TRUE(res.isInvalid());

  res = Status::OK();
  res &= Status::OK();
  ASSERT_TRUE(res.ok());
  res &= Status::Invalid("foo");
  ASSERT_TRUE(res.isInvalid());
  res &= Status::IOError("bar");
  ASSERT_TRUE(res.isInvalid());
}

TEST(StatusTest, testEquality) {
  ASSERT_EQ(Status(), Status::OK());
  ASSERT_EQ(Status::Invalid("error"), Status::Invalid("error"));

  ASSERT_NE(Status::Invalid("error"), Status::OK());
  ASSERT_NE(Status::Invalid("error"), Status::Invalid("other error"));
}

TEST(StatusTest, testAbort) {
  Status a = Status::Invalid("will abort process");
  ASSERT_DEATH(a.abort(), "");
}

TEST(StatusTest, errorCode) {
  ASSERT_EQ("", Status::OK().errorCode());
  ASSERT_EQ("", Status::UserError("error").errorCode());
  EXPECT_THAT(
      [] {
        static_cast<void>(Status::OK().withErrorCode("SPARK:DIVIDE_BY_ZERO"));
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Cannot attach error code to ok status")));

  const auto status =
      Status::UserError("division by zero").withErrorCode("SPARK:X");
  ASSERT_TRUE(status.isUserError());
  ASSERT_EQ("division by zero", status.message());
  ASSERT_EQ("SPARK:X", status.errorCode());
  ASSERT_EQ("User error [SPARK:X]: division by zero", status.toString());

  // Copy, move and withMessage keep the error code.
  Status copy = status;
  ASSERT_EQ("SPARK:X", copy.errorCode());
  Status moved = std::move(copy);
  ASSERT_EQ("SPARK:X", moved.errorCode());
  const auto changed = status.withMessage("other");
  ASSERT_EQ("other", changed.message());
  ASSERT_EQ("SPARK:X", changed.errorCode());

  // Equality includes the error code.
  ASSERT_EQ(
      status, Status::UserError("division by zero").withErrorCode("SPARK:X"));
  ASSERT_NE(status, Status::UserError("division by zero"));
  ASSERT_NE(
      status, Status::UserError("division by zero").withErrorCode("SPARK:Y"));
}

TEST(StatusTest, failingExpression) {
  ASSERT_EQ("", Status::OK().failingExpression());
  EXPECT_THAT(
      [] { static_cast<void>(Status::OK().withFailingExpression("a > b")); },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Cannot attach failing expression to ok status")));

  const auto status = Status::UserError("(2 vs. 1) Too big.")
                          .withErrorCode("SPARK:X")
                          .withFailingExpression("2 > 1");
  ASSERT_EQ(
      "User error [SPARK:X]: (2 vs. 1) Too big.\nExpression: 2 > 1",
      status.toString());

  // Copy and withMessage keep the failing expression.
  Status copy = status;
  ASSERT_EQ("2 > 1", copy.failingExpression());
  ASSERT_EQ("2 > 1", status.withMessage("other").failingExpression());

  // Equality includes the failing expression.
  ASSERT_NE(
      status, Status::UserError("(2 vs. 1) Too big.").withErrorCode("SPARK:X"));
}

Status returnIf(bool cond) {
  VELOX_RETURN_IF(cond, Status::Invalid("error"));
  return Status::OK();
}

Status returnNotOk(Status s) {
  VELOX_RETURN_NOT_OK(s);
  return Status::Invalid("invalid");
}

#define STATUS_MACRO_TEST(name, macro) \
  Status returnMacro##name() {         \
    macro;                             \
    return Status::OK();               \
  }

STATUS_MACRO_TEST(NoMessage, VELOX_USER_RETURN(2 > 1));
STATUS_MACRO_TEST(EmptyMessage, VELOX_USER_RETURN_GT(2, 1));
STATUS_MACRO_TEST(Format, VELOX_USER_RETURN_GT(2, 1, "Occurred {} times.", 5));
STATUS_MACRO_TEST(GT, VELOX_USER_RETURN_GT(2, 1, "User error occurred."));
STATUS_MACRO_TEST(GE, VELOX_USER_RETURN_GE(2, 1, "User error occurred."));
STATUS_MACRO_TEST(LT, VELOX_USER_RETURN_LT(1, 2, "User error occurred."));
STATUS_MACRO_TEST(LE, VELOX_USER_RETURN_LE(1, 2, "User error occurred."));
STATUS_MACRO_TEST(EQ, VELOX_USER_RETURN_EQ(1, 1, "User error occurred."));
STATUS_MACRO_TEST(NE, VELOX_USER_RETURN_NE(1, 3, "User error occurred."));
STATUS_MACRO_TEST(
    NULL,
    VELOX_USER_RETURN_NULL(nullptr, "User error occurred."));
STATUS_MACRO_TEST(NullNoMessage, VELOX_USER_RETURN_NULL(nullptr));

Status returnNotNull(Status* status) {
  VELOX_USER_RETURN_NOT_NULL(status, "User error occurred.");
  return Status::OK();
}

Status returnNotNullNoMessage(Status* status) {
  VELOX_USER_RETURN_NOT_NULL(status);
  return Status::OK();
}

Status returnMacroCheck() {
  Status status = Status::OK();
  VELOX_USER_RETURN(
      status.code() != StatusCode::kCancelled, "User error occurred.");
  return Status::OK();
}

TEST(StatusTest, statusMacros) {
  ASSERT_EQ(returnIf(true), Status::Invalid("error"));
  ASSERT_EQ(returnIf(false), Status::OK());

  ASSERT_EQ(returnNotOk(Status::UserError("user")), Status::UserError("user"));
  ASSERT_EQ(returnNotOk(Status::OK()), Status::Invalid("invalid"));

  VELOX_CHECK_OK(Status::OK()); // does not throw.

  bool didThrow = false;
  try {
    VELOX_CHECK_OK(Status::Invalid("invalid"));
  } catch (const VeloxRuntimeError&) {
    didThrow = true;
  }
  ASSERT_TRUE(didThrow) << "VELOX_CHECK_OK did not throw";

  ASSERT_EQ(
      returnMacroCheck(),
      Status::UserError("User error occurred.")
          .withFailingExpression("status.code() != StatusCode::kCancelled"));
  ASSERT_EQ(
      returnMacroNoMessage(),
      Status::UserError("").withFailingExpression("2 > 1"));
  ASSERT_EQ(
      returnMacroEmptyMessage(),
      Status::UserError("(2 vs. 1)").withFailingExpression("2 > 1"));
  ASSERT_EQ(
      returnMacroFormat(),
      Status::UserError("(2 vs. 1) Occurred 5 times.")
          .withFailingExpression("2 > 1"));
  ASSERT_EQ(
      returnMacroGT(),
      Status::UserError("(2 vs. 1) User error occurred.")
          .withFailingExpression("2 > 1"));
  ASSERT_EQ(
      returnMacroGE(),
      Status::UserError("(2 vs. 1) User error occurred.")
          .withFailingExpression("2 >= 1"));
  ASSERT_EQ(
      returnMacroLT(),
      Status::UserError("(1 vs. 2) User error occurred.")
          .withFailingExpression("1 < 2"));
  ASSERT_EQ(
      returnMacroLE(),
      Status::UserError("(1 vs. 2) User error occurred.")
          .withFailingExpression("1 <= 2"));
  ASSERT_EQ(
      returnMacroEQ(),
      Status::UserError("(1 vs. 1) User error occurred.")
          .withFailingExpression("1 == 1"));
  ASSERT_EQ(
      returnMacroNE(),
      Status::UserError("(1 vs. 3) User error occurred.")
          .withFailingExpression("1 != 3"));
  ASSERT_EQ(
      returnMacroNULL(),
      Status::UserError("User error occurred.")
          .withFailingExpression("nullptr == nullptr"));
  Status status = Status::OK();
  ASSERT_EQ(
      returnNotNull(&status),
      Status::UserError("User error occurred.")
          .withFailingExpression("status != nullptr"));
  ASSERT_EQ(
      returnMacroNullNoMessage(),
      Status::UserError("").withFailingExpression("nullptr == nullptr"));
  ASSERT_EQ(
      returnNotNullNoMessage(&status),
      Status::UserError("").withFailingExpression("status != nullptr"));
}

Status returnMacroBracesInMessage() {
  VELOX_USER_RETURN(2 > 1, "Unmatched {");
  return Status::OK();
}

Status returnMacroBracesInArgument(const std::string& input) {
  VELOX_USER_RETURN_NE(input, "x", "Invalid input: {}", input);
  return Status::OK();
}

TEST(StatusTest, bracesInMessageWithoutArguments) {
  // A message without arguments is kept as is, like in the exception macros.
  ASSERT_EQ("Unmatched {", Status::UserError("Unmatched {").message());
  ASSERT_EQ("{0} }{", Status::Invalid(std::string("{0} }{")).message());
  ASSERT_EQ("{{}}", Status::IOError("{{}}").message());
  ASSERT_EQ(
      "Unmatched }",
      Status::UserError("error")
          .withErrorCode("X")
          .withMessage("Unmatched }")
          .message());

  // A message with arguments is still a format string.
  ASSERT_EQ("{5}", Status::UserError("{{{}}}", 5).message());
}

TEST(StatusTest, statusMacrosBraces) {
  // Braces in the message or in its arguments are kept as is.
  auto status = returnMacroBracesInMessage();
  ASSERT_EQ(StatusCode::kUserError, status.code());
  ASSERT_EQ("Unmatched {", status.message());
  ASSERT_EQ("2 > 1", status.failingExpression());

  status = returnMacroBracesInArgument("{}");
  ASSERT_EQ(StatusCode::kUserError, status.code());
  ASSERT_EQ("({} vs. x) Invalid input: {}", status.message());
  ASSERT_EQ("input != \"x\"", status.failingExpression());

  status = returnMacroBracesInArgument("{0} }{");
  ASSERT_EQ("({0} }{ vs. x) Invalid input: {0} }{", status.message());
}

TEST(StatusTest, statusMacrosSkipDetails) {
  ScopedThreadSkipErrorDetails skipErrorDetails(true);
  ASSERT_EQ(returnMacroCheck(), Status::UserError());
  ASSERT_EQ(returnMacroEmptyMessage(), Status::UserError());
  ASSERT_EQ(returnMacroFormat(), Status::UserError());
  ASSERT_EQ(returnMacroGT(), Status::UserError());
  ASSERT_EQ(returnMacroGE(), Status::UserError());
  ASSERT_EQ(returnMacroLT(), Status::UserError());
  ASSERT_EQ(returnMacroLE(), Status::UserError());
  ASSERT_EQ(returnMacroEQ(), Status::UserError());
  ASSERT_EQ(returnMacroNE(), Status::UserError());
  ASSERT_EQ(returnMacroNULL(), Status::UserError());
  Status status = Status::OK();
  ASSERT_EQ(returnNotNull(&status), Status::UserError());
}

Expected<int> modulo(int a, int b) {
  if (b == 0) {
    return folly::makeUnexpected(Status::UserError("division by zero"));
  }

  return a % b;
}

TEST(StatusTest, expected) {
  auto result = modulo(10, 3);
  EXPECT_TRUE(result.hasValue());
  EXPECT_EQ(result.value(), 1);

  result = modulo(10, 0);
  EXPECT_TRUE(result.hasError());
  EXPECT_EQ(result.error(), Status::UserError("division by zero"));
}

Expected<bool> returnUnexpectedIf(bool cond) {
  VELOX_RETURN_UNEXPECTED_IF(cond, Status::Invalid("error"));
  return true;
}

Expected<bool> returnUnexpected(const Expected<int>& expected) {
  VELOX_RETURN_UNEXPECTED(expected);
  return expected.value() == 0;
}

Expected<bool> returnUnexpectedNotOk(Status s) {
  VELOX_RETURN_UNEXPECTED_NOT_OK(s);
  return true;
}

TEST(StatusTest, expectedMacros) {
  auto result = returnUnexpectedIf(true);
  EXPECT_TRUE(result.hasError());
  EXPECT_EQ(result.error(), Status::Invalid("error"));

  result = returnUnexpectedIf(false);
  EXPECT_TRUE(result.hasValue());
  EXPECT_TRUE(result.value());

  result = returnUnexpected(modulo(10, 0));
  EXPECT_TRUE(result.hasError());
  EXPECT_EQ(result.error(), Status::UserError("division by zero"));

  result = returnUnexpected(modulo(10, 3));
  EXPECT_TRUE(result.hasValue());
  EXPECT_FALSE(result.value());

  result = returnUnexpectedNotOk(Status::UserError("user"));
  EXPECT_TRUE(result.hasError());
  EXPECT_EQ(result.error(), Status::UserError("user"));

  result = returnUnexpectedNotOk(Status::OK());
  EXPECT_TRUE(result.hasValue());
  EXPECT_TRUE(result.value());
}

} // namespace
} // namespace facebook::velox::test
