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

# Keep the opt-in adapter separate when building a single Velox library.
velox_base_add_library(velox_cuvs_vector_distance CuvsVectorDistance.cpp CuvsVectorDistance.cu)

target_compile_definitions(velox_cuvs_vector_distance PRIVATE VELOX_ENABLE_FAISS)
target_link_libraries(
  velox_cuvs_vector_distance
  velox_expression
  velox_vector
  FAISS::faiss
  cuvs::cuvs
  rmm::rmm
  CUDA::cudart
)

if(VELOX_BUILD_TESTING)
  add_subdirectory(tests)
endif()
