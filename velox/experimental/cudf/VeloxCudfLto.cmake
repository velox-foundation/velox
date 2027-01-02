# Copyright (c) Meta Platforms, Inc. and affiliates.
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

function(velox_cudf_add_fragment embed_target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "FRAGMENT;SOURCE" "")
  set(target ${embed_target}_${ARG_FRAGMENT})
  get_filename_component(source "${ARG_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  add_library(${target} OBJECT "${source}")
  target_link_libraries(${target} PRIVATE cudf::cudf CCCL::CCCL Folly::folly)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}")
  set_target_properties(
    ${target}
    PROPERTIES
      CUDA_STANDARD 20
      CUDA_ARCHITECTURES ${CUDF_LTO_ARCHITECTURE}-real
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_FATBIN_COMPILATION ON
      INTERPROCEDURAL_OPTIMIZATION ON
  )
  rtcx_embed_blob(${embed_target} ID ${ARG_FRAGMENT} TAG ${ARG_FRAGMENT}
    FILE $<TARGET_OBJECTS:${target}> DEST fragments/${ARG_FRAGMENT}.fatbin
  )
endfunction()
