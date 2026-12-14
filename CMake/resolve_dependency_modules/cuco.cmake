# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
include_guard(GLOBAL)

# Match the cuCollections revision used by the bundled RAPIDS release.
set(
  VELOX_CUCO_SOURCE_URL
  "https://github.com/NVIDIA/cuCollections/archive/8ed532dc0ba3ba664d1d41027269908ddcde04c8.tar.gz"
)
set(
  VELOX_CUCO_BUILD_SHA256_CHECKSUM
  676f95da52d8ac6a6b3f494b33757112755322685d010dfa30779e200b412ec6
)
velox_resolve_dependency_url(CUCO)
block()
  # Use the RAPIDS tooling from the same release as the bundled cuDF.
  include("${CMAKE_CURRENT_LIST_DIR}/rapids-cmake-source.cmake")
  set(rapids-cmake-sha ${VELOX_rapids_cmake_COMMIT})
  set(BUILD_TESTS OFF)
  set(BUILD_BENCHMARKS OFF)
  set(BUILD_EXAMPLES OFF)
  set(INSTALL_CUCO OFF)
  FetchContent_Declare(
    cuco
    URL ${VELOX_CUCO_SOURCE_URL}
    URL_HASH ${VELOX_CUCO_BUILD_SHA256_CHECKSUM}
  )
  FetchContent_MakeAvailable(cuco)
endblock()
