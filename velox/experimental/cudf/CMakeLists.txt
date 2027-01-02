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

# Fragment inventory for the cuDF integration, compiled and embedded by jit/.
set(
  velox_cudf_lto_fragments
  casts
  jit/Casts.cu
  temporal
  jit/Temporal.cu
  rounding
  jit/Rounding.cu
  decimal_arithmetic
  jit/DecimalArithmetic.cu
)
add_subdirectory(jit)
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
