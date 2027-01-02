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
#include <folly/Range.h>
#include "velox/experimental/wave/common/Buffer.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/vector/Operand.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox::wave {

class Loader {
 public:
  virtual ~Loader() = default;

  virtual void load(WaveBufferPtr indexBuffer, int32_t begin, int32_t end) = 0;

  /// Notifies 'this' that a load should load, in ddition to the requested rows,
  /// all rows above the last position given in the load indices.
  void loadTailOnLoad() {
    loadTail_ = true;
  }

 protected:
  bool loadTail_{false};
};

int32_t waveTypeKindSize(WaveTypeKind kind);

/// Device memory that holds Operands, e.g. a launch's control block. Results
/// may reference Operands in the block, e.g. a row's elements in
/// Operand::childOverride, so results keep the block live.
class OperandBlock {
 public:
  /// 'arena' has the memory of 'device'.
  OperandBlock(WaveBufferPtr device, std::shared_ptr<GpuArena> arena)
      : arena_(std::move(arena)), device_(std::move(device)) {}

  ~OperandBlock() = default;

  OperandBlock(const OperandBlock&) = delete;
  OperandBlock(OperandBlock&&) = delete;
  OperandBlock& operator=(const OperandBlock&) = delete;
  OperandBlock& operator=(OperandBlock&&) = delete;

 private:
  std::shared_ptr<GpuArena> arena_;
  WaveBufferPtr device_;
};

using OperandBlockPtr = std::shared_ptr<const OperandBlock>;

/// The VarlenAllocator of a level of a variable length result and room for the
/// element Operands of its installments. These travel with the launch's
/// control block, so that the host writes the Operands of an installment in
/// the block's host image and not in device memory.
struct VarlenLevelHeader {
  /// Installments whose Operands fit in the header. A launch and its retries
  /// use at most this many per level; more go to arena memory.
  static constexpr int32_t kInstallmentSlots = 3;
  /// Element Operands of an installment: one for an array, keys and values
  /// for a map.
  static constexpr int32_t kInstallmentOperands = 2;

  VarlenAllocator allocator;
  Operand installments[kInstallmentSlots][kInstallmentOperands];
};

/// Represents a vector of device side intermediate results. Vector is
/// a host side only structure, the WaveBufferPtrs own the device
/// memory. Unlike Velox vectors, these are statically owned by Wave
/// operators and represent their last computed output. Buffers may be
/// shared between these, as with Velox vectors. the values in buffers
/// become well defined on return of the kernel that computes these.
class WaveVector {
 public:
  static std::unique_ptr<WaveVector> create(
      const TypePtr& type,
      GpuArena& arena) {
    return std::make_unique<WaveVector>(type, arena);
  }

  // Constructs a vector. Resize can be used to create buffers for a given size.
  /// Returns a vector of one row with the value of 'row' of 'source'. The
  /// value must be a null or of a scalar type. 'arena' must be host
  /// addressable.
  static std::unique_ptr<WaveVector>
  createFromValue(const BaseVector& source, vector_size_t row, GpuArena& arena);

  WaveVector(const TypePtr& type, GpuArena& arena, bool notNull = false)
      : type_(type),
        kind_(type_->kind()),
        encoding_(encodingOf(kind_)),
        arena_(&arena),
        notNull_(notNull) {}

  WaveVector(
      const TypePtr& type,
      GpuArena& arena,
      std::vector<std::unique_ptr<WaveVector>> children,
      bool notNull = false);

  const TypePtr& type() const {
    return type_;
  }

  vector_size_t size() const {
    return size_;
  }

  /// Sets the size to 'size'. Allocates the backing memory from
  /// 'arena_'. If 'backing' is non-nullptr, uses '*backing' for
  /// backing store, starting at offset *backingOffset'. Returns the
  /// offset of the first unused byte in '*backingOffset'. Leaves
  /// contents uninitialized in all cases.
  void resize(
      vector_size_t size,
      bool nullable = true,
      WaveBufferPtr* backing = nullptr,
      int64_t* backingOffset = nullptr);

  /// Returns the needed alignment for backing memory.
  static int32_t alignment(const TypePtr& type);

  /// True if the null rows of a vector of 'type' can be replaced by the
  /// default of the type: 0 or false for a fixed width scalar, empty for an
  /// ARRAY or MAP.
  static bool canPadNulls(const Type& type);

  /// Returns the size in bytes for 'size' elements of 'type', including nulls
  /// if 'nullable' is true. Does not include string buffers.
  static int64_t backingSize(const TypePtr& type, int32_t size, bool nullable);

  bool mayHaveNulls() const {
    return nulls_ != nullptr;
  }

  // Frees all allocated buffers. resize() can be used to populate the buffers
  // with a selected size.
  void clear();

  /// Frees what belongs to the values of the last batch: the children, the
  /// string bytes and everything that is kept alive for them. Keeps the buffers
  /// that the next resize() and prepareVarlen() can use, except those that
  /// something else references.
  void prepareForReuse();

  /// Starts computation for a kLazy state vector.
  void load();

  WaveVector& childAt(int32_t index) {
    return *children_[index];
  }

  int32_t numChildren() const {
    return static_cast<int32_t>(children_.size());
  }

  /// Returns the children and leaves 'this' without children.
  std::vector<std::unique_ptr<WaveVector>> takeChildren() {
    return std::exchange(children_, {});
  }

  /// Returns a vector with the size, buffers and nulls of 'this' and the
  /// children of 'this' made the same way. Writing one writes the other.
  std::unique_ptr<WaveVector> alias() const;

  /// Copies the bytes of the non-inline strings of 'numRows' rows, also those
  /// in arrays, maps and structs, to new buffers and points the strings there.
  /// Then the memory they were in, e.g. the stripe they were read from, can be
  /// freed. 'rows' has the row numbers in device memory, nullptr for rows 0, 1,
  /// ... Row 0 is copied too, because lanes without a row may read it. The
  /// strings of other rows are not valid after the old memory is freed.
  /// Returns the buffers. The caller gives them to addStringBuffer() of 'this'
  /// and of other vectors that can have the same elements. Waits for 'stream'.
  std::vector<WaveBufferPtr>
  copyStrings(const int32_t* rows, int32_t numRows, Stream& stream);

  /// Sets the elements of an array, the keys and values of a map or the
  /// fields of a struct.
  void setChildren(std::vector<std::unique_ptr<WaveVector>> children) {
    children_ = std::move(children);
  }

  /// Start of the elements of each row of an array or map in its children.
  int32_t* offsets() {
    return values_->as<int32_t>();
  }

  /// Number of elements of each row of an array or map.
  int32_t* sizes() {
    return values_->as<int32_t>() + bits::roundUp(size_, kBlockSize);
  }

  template <typename T>
  T* values() {
    return values_->as<T>();
  }

  uint8_t* nulls() {
    return nulls_;
  }

  /// Keeps 'buffer' alive with 'this'. Used for the bytes of non-inline
  /// strings copied from host and for the pages whose strings and elements
  /// a deserialized vector references.
  void addStringBuffer(WaveBufferPtr buffer) {
    stringBuffers_.push_back(std::move(buffer));
  }

  /// Allocates the per row child overrides of an ARRAY or MAP vector that is
  /// written by expressions. See Operand::childOverride.
  void ensureOverrides();

  /// Makes the field vectors of a ROW vector with the size of 'this'. Fields
  /// that are structs get their fields. If 'withOverrides', fields that are
  /// arrays or maps get child overrides, for a struct that expressions write.
  /// A struct that a scan fills has none, as its arrays and maps have their
  /// elements.
  void ensureFields(bool withOverrides);

  /// Prepares the allocators of a variable length result for a launch. If
  /// 'isRetry' is false, resets the allocation and outcome and makes sure
  /// each level has an installment for at least 'unitsPerRow' units per row.
  /// If 'isRetry' is true, keeps the state of the previous launch. Level 0
  /// allocates the bytes or elements of the rows, level 1 those of the
  /// elements of the rows and so on, 'numLevels' levels. A result that only
  /// references its inputs below the top level has one level, e.g. concat of
  /// arrays of arrays. A function that gives up but allocates nothing has one
  /// level for the give up state.
  ///
  /// 'body' has the call sites that allocate in the lambda bodies of the
  /// function computing the vector. Each gets its own levels after the
  /// levels of the result, see VarlenAllocator::body.
  struct BodySite {
    const Type* type;
    int32_t levels;
    int64_t unitsPerRow;

    bool operator==(const BodySite& other) const {
      return type == other.type && levels == other.levels &&
          unitsPerRow == other.unitsPerRow;
    }
  };

  /// Where the VarlenLevelHeaders of a launch go: consecutive slots in the
  /// host image of the launch's control block, which the launch copies to
  /// device memory at 'host' + 'deviceOffset'. 'block' is the host image,
  /// kept while the headers are in it.
  struct VarlenHeaders {
    VarlenLevelHeader* host{nullptr};
    int64_t deviceOffset{0};
    WaveBufferPtr block;
  };

  /// Number of VarlenAllocator headers of a result with 'numLevels' levels
  /// and the call sites 'body'.
  static int32_t numVarlenHeaders(
      int32_t numLevels,
      const std::vector<BodySite>& body);

  /// Prepares the allocators for a launch. With 'headers', the headers go to
  /// the 'numVarlenHeaders()' slots at 'headers.host', so that they travel
  /// with the launch's control block and the host reads them from its host
  /// image. Without, they are in memory of the vector's arena.
  void prepareVarlen(
      int64_t unitsPerRow,
      bool isRetry,
      int32_t numLevels,
      const std::vector<BodySite>& body = {},
      const VarlenHeaders* headers = nullptr);

  /// Adds an installment of at least 'units' units to 'level' and makes it
  /// the level's allocation target. Called on host between launches.
  void addInstallment(int32_t level, int64_t units);

  /// Adds an installment to each level that rows did not fit in during the
  /// last launch, large enough for these rows. Returns true if any.
  bool growVarlen();

  /// True if rows gave up or did not fit at any level in the last launch.
  bool varlenNeedsRetry() const;

  /// Installments added to variable length results in the process. For
  /// tests.
  static int64_t numVarlenInstallments();

  /// Clears the outcome counters of the allocators before a retry.
  void clearVarlenOutcome();

  /// Adds the units allocated in the current installments since the last
  /// call to numVarlenUnitsAllocated(). Attempts that did not fit and space
  /// left unused because another level did not fit are not counted. Called
  /// on host between launches.
  void countVarlenUnits();

  /// Units allocated by all variable length results in the process. For
  /// tests.
  static int64_t numVarlenUnitsAllocated();

  /// The allocator of 'level' of a variable length result, nullptr if none:
  /// the host copy, which is current after the launch's control block is
  /// copied back. Level 0 has the row states.
  VarlenAllocator* FOLLY_NULLABLE varlen(int32_t level = 0) const;

  /// The device address of the allocator of level 0, the one in
  /// Operand::varlen. nullptr if none.
  VarlenAllocator* FOLLY_NULLABLE varlenDevice() const;

  /// Sets the blocks of Operands that the values of 'this' may reference.
  void setOperandBlocks(std::vector<OperandBlockPtr> blocks) {
    operandBlocks_ = std::move(blocks);
  }

  const std::vector<OperandBlockPtr>& operandBlocks() const {
    return operandBlocks_;
  }

  /// Bytes of the VarlenAllocator headers of all levels, which are contiguous
  /// from varlen(0).
  int64_t varlenHeaderBytes() const {
    return static_cast<int64_t>(
        sizeof(VarlenLevelHeader) * varlenLevels_.size());
  }

  /// Returns a Velox vector with a copy of the values in pinned host memory. If
  /// 'status' and 'operand' are given, the vector has only the selected rows:
  /// 'numBlocks' is the number of kBlockSize blocks the vector was allocated
  /// for, 'status' has the row counts per block and 'operand->indices', if not
  /// nullptr, the rows of each block. These are read on the host. See
  /// VeloxTransfer for copying many vectors at once.
  VectorPtr toVelox(
      memory::MemoryPool* pool,
      int32_t numBlocks = -1,
      const BlockStatus* status = nullptr,
      const Operand* operand = nullptr) const;

  /// Returns a WaveVector over the data of 'vector', a flat vector of a fixed
  /// width type other than BOOLEAN or an array of such values. Vectors whose
  /// buffers the device can read, e.g. made by toVelox(), are wrapped without a
  /// copy if they have the layout of WaveVector, and the result keeps their
  /// buffers alive. Others are copied to buffers from 'arena' on 'stream', and
  /// the call waits for the copy.
  static std::unique_ptr<WaveVector>
  fromVelox(const BaseVector& vector, GpuArena& arena, Stream& stream);

  /// Vectors whose values fromVelox() copied in the process. For tests.
  static int64_t numFromVeloxCopies();

  /// True if fromVelox() takes 'vector' without a copy: a flat vector of a
  /// fixed width type other than BOOLEAN, or an ARRAY, MAP or ROW of such
  /// vectors, whose buffers are device memory. fromVelox() takes structs and
  /// maps only in this case.
  static bool isZeroCopy(const BaseVector& vector);

  /// True if gatherFromVelox() can take rows of 'base': isZeroCopy(), or a
  /// flat VARCHAR or VARBINARY whose string views are device memory.
  static bool canGather(const BaseVector& base);

  /// Returns a vector of indices.size() rows on the device: row i is row
  /// indices[i] of 'base', null if indices[i] is negative. A shallow gather:
  /// fixed width values and string views are copied, for an ARRAY only the
  /// offsets and sizes; the elements and the string bytes stay in 'base',
  /// which the result keeps alive. The values do not leave the device; the
  /// indices and the null flags are computed on the host and copied to the
  /// device. Waits for 'stream'.
  /// True if the buffers of 'this' are not its own, e.g. Velox buffers that
  /// fromVelox() wraps or the buffers of a shallowCopy(). Such a vector is not
  /// resized.
  bool isExternal() const {
    return external_;
  }

  /// Number of gatherFromVelox() and gather() calls in the process. For
  /// tests.
  static int64_t numGathers();

  /// Returns a vector with the rows of 'source' that shares its buffers and
  /// keeps it alive. No device work.
  static std::unique_ptr<WaveVector> shallowCopy(
      const std::shared_ptr<WaveVector>& source);

  /// Rows of 'source' for gather(): indices[i] is the row of 'source' for
  /// row i of the result, kGatherZero for a null row, kGatherSkip for a row
  /// from another part.
  struct GatherPart {
    std::shared_ptr<WaveVector> source;
    std::vector<int32_t> indices;
  };

  /// Returns a vector of 'numRows' rows gathered on the device from the
  /// parts, which have the same type. A shallow gather: values, null flags,
  /// string views, the offsets and sizes of arrays and maps, and the fields of
  /// structs are gathered; elements of arrays and maps and string bytes stay
  /// in the sources, which the result keeps alive. Arrays and maps from
  /// several parts, or with per row element overrides, get per row child
  /// pointers to the sources' elements. Only the indices go from host to
  /// device. Waits for 'stream'.
  static std::unique_ptr<WaveVector> gather(
      const std::vector<GatherPart>& parts,
      int32_t numRows,
      GpuArena& arena,
      Stream& stream);

  static std::unique_ptr<WaveVector> gatherFromVelox(
      const VectorPtr& base,
      folly::Range<const int32_t*> indices,
      GpuArena& arena,
      Stream& stream);

  /// Sets 'operand' to point to the buffers of 'this'. The Operands of the
  /// children are written to memory of the vector.
  void toOperand(Operand* operand) const;

  /// Like toOperand(Operand*), with the Operands of the children, and theirs,
  /// written at '*children', which is advanced past them. They are at
  /// '*children' + 'deviceOffset' for the device, e.g. in a launch's control
  /// block. Needs numChildOperands() Operands.
  void toOperand(Operand* operand, Operand** children, int64_t deviceOffset)
      const;

  /// Number of Operands of the children, grandchildren etc. of a vector of
  /// 'type'.
  static int32_t numChildOperands(const Type& type);

  std::string toString() const;

 private:
  static VectorEncoding::Simple encodingOf(TypeKind kind);

  // Sets the null flags from the nulls of 'vector', which has the size of
  // 'this', in a buffer of their own. Nothing if 'vector' has no nulls.
  void setNullFlags(const BaseVector& vector, Stream& stream);

  // Type of the content.
  TypePtr type_;
  TypeKind kind_;

  // Encoding. FLAT, CONSTANT, DICTIONARY, ROW, ARRAY, MAP are possible
  // values.
  VectorEncoding::Simple encoding_{VectorEncoding::Simple::FLAT};

  // The arena for allocating buffers.
  GpuArena* arena_;

  std::unique_ptr<Loader> loader_;

  vector_size_t size_{0};

  // Values array, cast to pod type or StringView. For an array or map, the
  // offsets followed by the sizes, each rounded up to kBlockSize entries. If
  // there are nulls, the null flags are in this buffer after the values,
  // starting at 'null_'
  WaveBufferPtr values_;

  // Nulls, points to the tail of 'values' or into 'nullsBuffer_'. nullptr if
  // no nulls.
  uint8_t* nulls_{nullptr};

  // Null flags of a vector made by fromVelox() over Velox buffers, whose
  // nulls are a bitmap.
  WaveBufferPtr nullsBuffer_;

  // If dictionary or if wrapped in a selection, vector of indices into
  // 'values'.
  WaveBufferPtr indices_;

  // Lengths and offsets for array/map elements.
  WaveBufferPtr lengths_;
  WaveBufferPtr offsets_;

  // Members of a array/map/struct vector.
  std::vector<std::unique_ptr<WaveVector>> children_;

  // Buffers referenced by non-inline strings in 'values_'.
  std::vector<WaveBufferPtr> stringBuffers_;

  // Operands of 'children_', pointed to by Operand::children.
  mutable WaveBufferPtr childOperands_;

  // Per row Operand* for Operand::childOverride. nullptr if not written by
  // expressions.
  WaveBufferPtr overrides_;

  // Allocation state of one level of a variable length result.
  struct VarlenLevel {
    // The type whose bytes or elements the level allocates.
    const Type* type{nullptr};

    // The VarlenAllocator: its host copy and its device address. Both are in
    // the launch's control block, or both in 'ownHeaders_'.
    VarlenAllocator* host{nullptr};
    VarlenAllocator* device{nullptr};

    // The header that holds 'host', nullptr before the first binding.
    VarlenLevelHeader* header{nullptr};

    // Installment slots of 'header' used by the current launch and its
    // retries.
    int32_t slotsUsed{0};

    // Host address of the element Operands of the current installment: in a
    // slot of 'header' or in an installment buffer.
    Operand* installmentHost{nullptr};

    // Levels linked from this one's 'next' and 'body', -1 if none.
    int32_t nextLevel{-1};
    int32_t bodyLevel{-1};

    // Buffers of the installments, including the element Operands of arrays
    // and maps.
    std::vector<WaveBufferPtr> installments;

    // Index in 'installments' of the first buffer of the current
    // installment.
    int32_t currentInstallment{0};

    // Units used per row in the last batch, for sizing the first installment
    // of the next batch.
    double lastUnitsPerRow{0};

    // Units of the current installment already added by countVarlenUnits().
    int64_t unitsCounted{0};

    // True for a level of a call site in a lambda body. A row that does not
    // fit is computed again from its start, so it needs all of its units in
    // the next installment, not only the ones that did not fit.
    bool isBody{false};

    // Expected units per row of a body level.
    int64_t unitsPerRow{0};
  };

  // Makes 'numLevels' levels and the levels of 'body' for the current size.
  // Returns false if it made new levels, true if the levels stay.
  bool setupVarlenLevels(int32_t numLevels, const std::vector<BodySite>& body);

  // Puts the headers of the levels in 'headers', or in 'ownHeaders_' if
  // nullptr, copying the previous headers if 'keep', and links them.
  void bindVarlenHeaders(const VarlenHeaders* headers, bool keep);

  // Sets up 'op' as 'units' rows of 'type' in new buffers added to
  // 'buffers'. Rows of arrays and maps reference their elements through
  // Operand::childOverride, rows of structs have their fields.
  void allocateElements(
      const Type& type,
      int64_t units,
      Operand& op,
      std::vector<WaveBufferPtr>& buffers);

  std::vector<VarlenLevel> varlenLevels_;

  // The 'body' of the last setupVarlenLevels().
  std::vector<BodySite> varlenBody_;

  // Row states, give up rows and their work, for level 0.
  WaveBufferPtr varlenRowBuffer_;

  // The host image holding the headers of the levels, or 'ownHeaders_'.
  WaveBufferPtr varlenHeaderBlock_;

  // Offset from the host image of the headers to their device copy.
  int64_t varlenDeviceOffset_{0};

  // Headers in memory of the arena, for a vector prepared without a
  // control block.
  WaveBufferPtr ownHeaders_;

  // Blocks with Operands that the values may reference, e.g. the elements of
  // input arrays in Operand::childOverride.
  std::vector<OperandBlockPtr> operandBlocks_;

  // Number of rows covered by the row states of level 0.
  int32_t varlenRows_{0};

  bool notNull_{false};

  // See isExternal().
  bool external_{false};

  // Vectors whose buffers 'this' references, e.g. the sources of a gather.
  std::vector<std::shared_ptr<const WaveVector>> keepAlive_;

  // A vector with the rows of 'other' that shares its buffers.
  static std::unique_ptr<WaveVector> shallowCopyOf(const WaveVector& other);

  // Fills the rows of 'this', resized to 'numRows', from 'sources' with the
  // device indices 'indices', one array per source.
  void gatherFrom(
      const std::vector<const WaveVector*>& sources,
      const std::vector<const int32_t*>& indices,
      const std::vector<bool>& hasZeroRows,
      int32_t numRows,
      Stream& stream);
};

using WaveVectorPtr = std::unique_ptr<WaveVector>;

struct WaveReleaser {
  WaveReleaser(WaveBufferPtr buffer)
      : arena(
            buffer && buffer->arena() ? buffer->arena()->weak_from_this().lock()
                                      : nullptr),
        buffer(std::move(buffer)) {}

  void addRef() const {}

  void release() const {
    buffer.reset();
    arena.reset();
  }

  // BufferView inlines the releaser as const, hence this must have const
  // methods but must mutate the controlled objects. 'arena' keeps the memory
  // of 'buffer' after the Wave driver that made it is gone, e.g. for a
  // result vector of a finished query. It is released after 'buffer'.
  mutable std::shared_ptr<GpuArena> arena;
  mutable WaveBufferPtr buffer;
};

// A BufferView for velox::BaseVector for a view on unified memory.
class VeloxWaveBufferView : public BufferView<WaveReleaser> {
 public:
  /// Takes an additional reference to buffer. 'offset' and 'size'
  /// allow sharing one allocation for many views. This is done when many
  /// vectors have to be moved as a unit between device and host.
  static BufferPtr
  create(WaveBufferPtr buffer, int64_t offset = 0, int64_t size = -1) {
    return BufferView<WaveReleaser>::create(
        buffer->as<uint8_t>() + offset,
        size == -1 ? buffer->capacity() - offset : size,
        WaveReleaser(buffer));
  }
};

} // namespace facebook::velox::wave
