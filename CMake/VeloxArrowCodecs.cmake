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

function(velox_link_arrow_codecs)
  # Velox's find modules provide these target names even when the package configs do not.
  foreach(package lz4 zstd)
    if(NOT TARGET ${package}::${package})
      find_package(${package} MODULE REQUIRED)
    endif()
  endforeach()
  if(NOT TARGET Snappy::snappy)
    find_package(Snappy REQUIRED)
  endif()
  if(NOT TARGET ZLIB::ZLIB)
    find_package(ZLIB REQUIRED)
  endif()

  foreach(arrow_target IN LISTS ARGN)
    target_link_libraries(${arrow_target} INTERFACE lz4::lz4 Snappy::snappy ZLIB::ZLIB zstd::zstd)
  endforeach()
endfunction()
