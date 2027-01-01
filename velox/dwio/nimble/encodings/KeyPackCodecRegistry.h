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
#pragma once

#include <optional>
#include <string_view>

#include "velox/dwio/nimble/encodings/KeyPackCodecProvider.h"

// The KeyPackCodecProvider compiled into this build. Builds that define
// DISABLE_META_INTERNAL_KEY_PACK, as the OSS CMake build does, have none.

namespace facebook::nimble::keypack {

/// Returns the provider this build has, or nullptr when it has none.
const KeyPackCodecProvider* keyPackCodecProvider();

/// Returns the provider this build has. Throws NotSupported when it has none,
/// naming 'use', the operation that needs it.
const KeyPackCodecProvider& requireKeyPackCodecProvider(std::string_view use);

namespace detail {

/// Replaces the build's provider with 'provider' (nullptr for none) while it
/// lives. For tests of builds without a provider. Not thread safe.
class ScopedKeyPackCodecProviderOverride {
 public:
  explicit ScopedKeyPackCodecProviderOverride(
      const KeyPackCodecProvider* provider);

  ~ScopedKeyPackCodecProviderOverride();

  ScopedKeyPackCodecProviderOverride(
      const ScopedKeyPackCodecProviderOverride&) = delete;

  ScopedKeyPackCodecProviderOverride& operator=(
      const ScopedKeyPackCodecProviderOverride&) = delete;

 private:
  // The override this one replaced, restored on destruction.
  std::optional<const KeyPackCodecProvider*> previous_;
};

} // namespace detail

} // namespace facebook::nimble::keypack
