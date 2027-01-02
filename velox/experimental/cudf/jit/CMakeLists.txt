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
if(NOT COMMAND rtcx_add_embed OR NOT TARGET rtcx::hash)
  find_package(rtcx 0.2 CONFIG REQUIRED)
endif()
enable_language(ASM)

add_library(velox_cudf_lto STATIC)
set_target_properties(velox_cudf_lto PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(velox_cudf_lto PUBLIC cudf::cudf)
rtcx_add_embed(velox_cudf_fragments)

if(NOT DEFINED CUDF_LTO_ARCHITECTURE)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
    set(CUDF_LTO_ARCHITECTURE 70)
  else()
    set(CUDF_LTO_ARCHITECTURE 75)
  endif()
endif()

function(velox_cudf_add_lto_fragment name source)
  if(COMMAND add_fragment)
    add_fragment(velox_cudf_fragments FRAGMENT ${name} SOURCE ${source}
      LINK_LIBRARIES cudf::cudf CCCL::CCCL Folly::folly
    )
  else()
    # Installed cuDF does not export its internal add_fragment helper.
    add_library(velox_cudf_fragments_${name} OBJECT ${source})
    target_link_libraries(velox_cudf_fragments_${name} PRIVATE cudf::cudf CCCL::CCCL Folly::folly)
    set_target_properties(
      velox_cudf_fragments_${name}
      PROPERTIES
        CUDA_STANDARD 20
        CUDA_ARCHITECTURES ${CUDF_LTO_ARCHITECTURE}-real
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_FATBIN_COMPILATION ON
        INTERPROCEDURAL_OPTIMIZATION ON
    )
    rtcx_embed_blob(velox_cudf_fragments ID ${name}
      FILE $<TARGET_OBJECTS:velox_cudf_fragments_${name}> DEST fragments/${name}.fatbin
    )
  endif()
  target_include_directories(velox_cudf_fragments_${name} PRIVATE "${PROJECT_SOURCE_DIR}")
  if(name STREQUAL "rounding")
    target_include_directories(velox_cudf_fragments_${name} BEFORE PRIVATE ../functions/gpu_shadows)
    target_compile_options(
      velox_cudf_fragments_${name}
      PRIVATE --expt-relaxed-constexpr --diag-error=20011 --diag-error=940
    )
  endif()
endfunction()

while(velox_cudf_lto_fragments)
  list(POP_FRONT velox_cudf_lto_fragments name source)
  velox_cudf_add_lto_fragment(${name} "${CMAKE_CURRENT_SOURCE_DIR}/../${source}")
endwhile()
# cuDF's add_fragment does not forward rtcx TAG; use the registered IDs as tags.
get_property(fragment_ids TARGET velox_cudf_fragments__embed_props PROPERTY EMBED_SOURCE_FILE_IDS)
set_property(TARGET velox_cudf_fragments__embed_props PROPERTY EMBED_FILE_TAGS ${fragment_ids})
rtcx_embed(velox_cudf_fragments COMPRESSION none OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/embed")
# Some rtcx package exports omit the external zstd dependency of rtcx::hash.
get_target_property(rtcx_hash_imported rtcx::hash IMPORTED)
if(rtcx_hash_imported AND TARGET zstd::zstd)
  target_link_libraries(velox_cudf_fragments__jit_embed_run PRIVATE zstd::zstd)
endif()
target_sources(velox_cudf_lto PRIVATE "${velox_cudf_fragments_SOURCE_DIR}/velox_cudf_fragments.s")
target_include_directories(velox_cudf_lto PUBLIC "${velox_cudf_fragments_INCLUDE_DIRS}")
add_dependencies(velox_cudf_lto velox_cudf_fragments)
