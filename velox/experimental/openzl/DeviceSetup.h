/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "velox/experimental/openzl/ShapeProgram.h"

namespace facebook::velox::openzl {
struct ZstdFrame;
struct BatchCopyPiece;
} // namespace facebook::velox::openzl

namespace facebook::velox::openzl::setup {

/// The device arrays of one batch that the setup and scan kernels read and
/// write.
struct SetupArgs {
  const ShapeProgram* shapes_d;
  const FrameSetupIn* frames_d;
  const uint32_t* sizes_d;
  uint32_t numFrames;
  FrameSetupOut* outs_d;
  FrameOffsets* offsets_d;
  SetupTotals* totals_d;
};

/// What the parse kernel reads and writes.
struct ParseArgs {
  const FrameRef* refs_d;
  uint32_t numFrames;
  ShapeTable table;
  FrameSetupIn* frames_d;
  uint32_t* sizes_d; ///< kSizesPerFrame entries for each frame
};

/// Where the emit kernel writes, after the host allocated by the totals.
struct EmitArgs {
  SetupArgs setup;
  std::byte* workspace_d;
  void* fusedDescs_d; ///< SetupTotals::numFused fused descriptors
  void* graphNodes_d; ///< SetupTotals::numFused graph nodes
  ZstdFrame* zstd_d; ///< SetupTotals::numZstd frames
  BatchCopyPiece* copies_d; ///< SetupTotals::numCopyPieces pieces
};

/// Parses the headers of every frame and finds its shape in the table:
/// fills @c frames_d and @c sizes_d.
cudaError_t launchParse(const ParseArgs& args, cudaStream_t stream);

/// Sizes every stream of every frame: fills @c outs_d.
cudaError_t launchFrameSetup(const SetupArgs& args, cudaStream_t stream);

/// Places the frames' pieces back to back: fills @c offsets_d and
/// @c totals_d from @c outs_d.
cudaError_t launchSetupScan(const SetupArgs& args, cudaStream_t stream);

/// Writes the fused descriptors, their graph nodes, the zstd frames and the
/// copy pieces of every frame whose status is Ok.
cudaError_t launchEmit(const EmitArgs& args, cudaStream_t stream);

/// Bytes of one fused descriptor and of one graph node.
size_t fusedDescBytes();
size_t graphNodeBytes();

/// Caps the pieces that a data-parallel run decodes as (1 to 16).
cudaError_t setMaxPieces(uint32_t maxPieces);

/// Decodes the @p numRuns fused instructions at @p descs_d, in their order,
/// each after the producers that @p nodes_d counts. @p ticket_d is a zeroed
/// word. Persistent: as many blocks as fit, each decoding runs until none
/// is left. Else a block per run, so that other streams' kernels get SMs as
/// the runs end. Runs also wait for the zstd done marks at @p zstdDone_d
/// that their nodes name; a persistent launch then leaves room on every SM
/// for the zstd kernels.
cudaError_t launchFusedGraph(
    const void* descs_d,
    void* nodes_d,
    uint32_t* ticket_d,
    uint32_t numRuns,
    bool persistent,
    const uint32_t* zstdDone_d,
    cudaStream_t stream);

} // namespace facebook::velox::openzl::setup
