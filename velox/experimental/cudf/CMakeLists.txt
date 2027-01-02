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

include("${CMAKE_CURRENT_LIST_DIR}/VeloxCudfLto.cmake")
enable_language(ASM)

if(NOT COMMAND rtcx_add_embed OR NOT TARGET rtcx::hash)
  find_package(rtcx 0.2 CONFIG REQUIRED)
endif()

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

velox_cudf_add_fragment(velox_cudf_fragments FRAGMENT casts SOURCE jit/Casts.cu)
velox_cudf_add_fragment(velox_cudf_fragments FRAGMENT temporal SOURCE jit/Temporal.cu)
velox_cudf_add_fragment(velox_cudf_fragments FRAGMENT rounding SOURCE jit/Rounding.cu)
velox_cudf_add_fragment(velox_cudf_fragments FRAGMENT decimal_arithmetic SOURCE jit/DecimalArithmetic.cu)

target_include_directories(
  velox_cudf_fragments_rounding
  BEFORE
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/functions/gpu_shadows"
)
target_compile_options(
  velox_cudf_fragments_rounding
  PRIVATE --expt-relaxed-constexpr --diag-error=20011 --diag-error=940
)

rtcx_embed(velox_cudf_fragments COMPRESSION none OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/embed")

# Some rtcx package exports omit the external zstd dependency of rtcx::hash.
get_target_property(rtcx_hash_imported rtcx::hash IMPORTED)
if(rtcx_hash_imported AND TARGET zstd::zstd)
  target_link_libraries(velox_cudf_fragments__jit_embed_run PRIVATE zstd::zstd)
endif()

target_sources(velox_cudf_lto PRIVATE "${velox_cudf_fragments_SOURCE_DIR}/velox_cudf_fragments.s")
target_include_directories(velox_cudf_lto PUBLIC "${velox_cudf_fragments_INCLUDE_DIRS}")

add_dependencies(velox_cudf_lto velox_cudf_fragments)
add_subdirectory(connectors)
add_subdirectory(exec)
add_subdirectory(expression)
add_subdirectory(functions)
add_subdirectory(serializers)
add_subdirectory(vector)

if(VELOX_BUILD_TESTING)
  add_subdirectory(tests)
elseif(VELOX_BUILD_TEST_UTILS)
  add_subdirectory(tests/utils)
endif()

if(VELOX_ENABLE_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
