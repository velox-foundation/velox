// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

// In its own file because the header's namespace facebook::velox::nimble
// hides facebook::nimble in the Wave headers.
#include "velox/dwio/nimble/reader/NimbleReaderFactory.h"

namespace facebook::velox::fb_dpp {

void registerCpuNimbleReader() {
  velox::nimble::registerNimbleReaderFactory();
}

} // namespace facebook::velox::fb_dpp
