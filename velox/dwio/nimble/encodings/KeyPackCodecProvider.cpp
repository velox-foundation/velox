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

#include "velox/dwio/nimble/common/Exceptions.h"

#ifndef DISABLE_META_INTERNAL_KEY_PACK
#include "fb_velox/dwio/nimble/encodings/experimental/keypack/KeyPackCodecProviderImpl.h"
#endif

namespace facebook::nimble::keypack {

namespace {

// The provider compiled into this build, or nullptr.
const KeyPackCodecProvider* builtInProvider() {
#ifndef DISABLE_META_INTERNAL_KEY_PACK
  return &metaInternalKeyPackCodecProvider();
#else
  return nullptr;
#endif
}

// The test override, when one is active.
std::optional<const KeyPackCodecProvider*>& overrideProvider() {
  static std::optional<const KeyPackCodecProvider*> provider;
  return provider;
}

} // namespace

const KeyPackCodecProvider* keyPackCodecProvider() {
  const auto& override = overrideProvider();
  return override.has_value() ? *override : builtInProvider();
}

const KeyPackCodecProvider& requireKeyPackCodecProvider(std::string_view use) {
  const auto* provider = keyPackCodecProvider();
  if (provider == nullptr) {
    NIMBLE_UNSUPPORTED(
        "KeyPack codecs are not built into this binary, so it cannot {}.", use);
  }
  return *provider;
}

namespace detail {

ScopedKeyPackCodecProviderOverride::ScopedKeyPackCodecProviderOverride(
    const KeyPackCodecProvider* provider)
    : previous_{overrideProvider()} {
  overrideProvider() = provider;
}

ScopedKeyPackCodecProviderOverride::~ScopedKeyPackCodecProviderOverride() {
  overrideProvider() = previous_;
}

} // namespace detail

} // namespace facebook::nimble::keypack
