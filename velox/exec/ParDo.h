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

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "velox/core/PlanNode.h"
#include "velox/core/SimpleFunctionMetadata.h"
#include "velox/exec/Operator.h"
#include "velox/expression/SimpleFunctionAdapter.h"
#include "velox/expression/VectorReaders.h"
#include "velox/expression/VectorWriters.h"
#include "velox/type/SimpleFunctionApi.h"
#include "velox/vector/FlatVector.h"

/// ParDo runs a registered function that turns each input row into zero or
/// more output rows. The function writes only per-row logic; ParDoOperator
/// owns batching to the preferred output bytes, pass-through columns and
/// lifecycle. See core::ParDoNode.
///
/// A ParDo function Fn is a class with:
///
///   using Emitter = ...;  // ParDoEmitter<T...> or ArrayRowEmitter<Row<...>>.
///   static std::optional<std::vector<TypePtr>> outputTypes(
///       const std::vector<core::TypedExprPtr>& inputs);
///   Fn(const RowTypePtr& inputType,
///      const std::vector<core::TypedExprPtr>& inputs,
///      const core::QueryConfig& config,
///      memory::MemoryPool* pool);
///   void addInput(const RowVectorPtr& input);
///   bool process(vector_size_t row, Emitter& emitter);
///
/// 'process' emits the outputs of 'row' and returns true when the row is
/// done. When the emitter reports a full batch, 'process' may return false
/// and is called again for the same row in the next batch, so it must keep
/// its own resume position.
namespace facebook::velox::exec {

/// Creates the operator for a ParDoNode.
using ParDoOperatorFactory = std::function<std::unique_ptr<Operator>(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::ParDoNode>& node)>;

/// A function registered for ParDo.
struct ParDoFunctionEntry {
  /// Returns the types of the columns the function emits for 'inputs', or
  /// std::nullopt if the function does not accept 'inputs'.
  std::function<std::optional<std::vector<TypePtr>>(
      const std::vector<core::TypedExprPtr>& inputs)>
      outputTypes;
  /// True if the function can also emit its outputs as one ROW column, as
  /// UNNEST of an array of rows does.
  bool canEmitRowColumn{false};
  ParDoOperatorFactory makeOperator;
};

/// Registers 'entry' under 'name', replacing any earlier registration.
void registerParDoFunction(const std::string& name, ParDoFunctionEntry entry);

/// Returns the function registered under 'name', or nullptr.
std::shared_ptr<const ParDoFunctionEntry> getParDoFunction(
    const std::string& name);

/// Returns a ParDoNode that runs registered function 'functionName' on
/// 'inputs', which must be columns of 'source' or constant expressions such
/// as "CAST(3 AS INTEGER)". Constant expressions are evaluated using 'pool'.
/// The output is the 'replicateColumns' of 'source' followed by the function's
/// outputs named 'outputNames'. Fails with a user error if the function is not
/// registered or does not accept 'inputs'.
std::shared_ptr<const core::ParDoNode> makeParDoNode(
    const core::PlanNodeId& id,
    std::string_view functionName,
    std::vector<core::TypedExprPtr> inputs,
    const std::vector<std::string>& replicateColumns,
    const std::vector<std::string>& outputNames,
    const core::PlanNodePtr& source,
    memory::MemoryPool* pool);

namespace detail {
/// Makes every string vector within 'vector' share all string buffers found in
/// 'source', as the expression evaluator does for functions that reuse input
/// strings.
void acquireStringBuffers(BaseVector* vector, const BaseVector* source);
} // namespace detail

/// Collects emitted rows into flat columns of types T... and records the
/// input row each output row came from.
template <typename... T>
class ParDoEmitter {
 public:
  /// Emits one flat column per output.
  static constexpr bool kCanEmitRowColumn{false};

  ParDoEmitter(
      memory::MemoryPool* pool,
      const RowTypePtr& type,
      vector_size_t targetSize)
      : pool_{pool},
        targetSize_{targetSize},
        capacity_{targetSize},
        parentRows_{allocateIndices(targetSize, pool)} {
    VELOX_CHECK_EQ(type->size(), sizeof...(T));
    createColumns(type, std::index_sequence_for<T...>{});
  }

  /// Sets the input row that subsequent emits belong to.
  void setParentRow(vector_size_t row) {
    parentRow_ = row;
  }

  /// Appends one output row. Returns false once the batch has reached its
  /// target size.
  bool emit(T... values) {
    if (size_ == capacity_) {
      grow();
    }
    write(std::index_sequence_for<T...>{}, values...);
    rawParentRows_[size_] = parentRow_;
    ++size_;
    return size_ < targetSize_;
  }

  bool full() const {
    return size_ >= targetSize_;
  }

  vector_size_t size() const {
    return size_;
  }

  const BufferPtr& parentRows() const {
    return parentRows_;
  }

  /// Keeps the string buffers of 'source' alive for emitted StringView values
  /// that point into it. Emitting a StringView does not copy its bytes.
  void retainStringBuffers(const BaseVector* source) {
    if (std::find(stringSources_.begin(), stringSources_.end(), source) ==
        stringSources_.end()) {
      stringSources_.push_back(source);
    }
  }

  /// Trims the columns to the emitted size and returns them in order.
  std::vector<VectorPtr> finish() {
    return finishColumns(std::index_sequence_for<T...>{});
  }

  /// Returns the bytes of the emitted rows, not counting unused capacity or
  /// the string buffers they share with the input.
  uint64_t outputBytes() const {
    return outputBytes_;
  }

 private:
  template <size_t... I>
  void createColumns(const RowTypePtr& type, std::index_sequence<I...>) {
    ((std::get<I>(columns_) = BaseVector::create<FlatVector<T>>(
          type->childAt(I), capacity_, pool_)),
     ...);
    refreshRawPointers(std::index_sequence_for<T...>{});
  }

  template <size_t... I>
  void write(std::index_sequence<I...>, T... values) {
    (writeValue<I>(values), ...);
  }

  // BOOLEAN values are bits, so they go through set() instead of a raw
  // pointer.
  template <size_t I, typename V>
  void writeValue(V value) {
    if constexpr (std::is_same_v<V, bool>) {
      std::get<I>(columns_)->set(size_, value);
    } else {
      std::get<I>(rawValues_)[size_] = value;
    }
  }

  void grow() {
    capacity_ *= 2;
    resizeColumns(capacity_, std::index_sequence_for<T...>{});
    AlignedBuffer::reallocate<vector_size_t>(&parentRows_, capacity_);
    refreshRawPointers(std::index_sequence_for<T...>{});
  }

  template <size_t... I>
  void resizeColumns(vector_size_t size, std::index_sequence<I...>) {
    (std::get<I>(columns_)->resize(size), ...);
  }

  template <size_t... I>
  void refreshRawPointers(std::index_sequence<I...>) {
    (refreshRawPointer<I>(), ...);
    rawParentRows_ = parentRows_->asMutable<vector_size_t>();
  }

  template <size_t I>
  void refreshRawPointer() {
    if constexpr (!std::is_same_v<
                      std::tuple_element_t<I, std::tuple<T...>>,
                      bool>) {
      std::get<I>(rawValues_) = std::get<I>(columns_)->mutableRawValues();
    }
  }

  template <size_t... I>
  std::vector<VectorPtr> finishColumns(std::index_sequence<I...>) {
    resizeColumns(size_, std::index_sequence_for<T...>{});
    parentRows_->setSize(size_ * sizeof(vector_size_t));
    // Fixed-width slots; emitted strings are inlined or point into the input.
    outputBytes_ = size_ * (sizeof(T) + ... + 0);
    (shareStringBuffers<I>(), ...);
    return {std::get<I>(columns_)...};
  }

  template <size_t I>
  void shareStringBuffers() {
    if constexpr (std::is_same_v<
                      std::tuple_element_t<I, std::tuple<T...>>,
                      StringView>) {
      for (const auto* source : stringSources_) {
        std::get<I>(columns_)->acquireSharedStringBuffersRecursive(source);
      }
    }
  }

  memory::MemoryPool* const pool_;
  const vector_size_t targetSize_;
  vector_size_t capacity_;
  vector_size_t size_{0};
  vector_size_t parentRow_{0};
  std::tuple<FlatVectorPtr<T>...> columns_;
  std::tuple<T*...> rawValues_;
  BufferPtr parentRows_;
  vector_size_t* rawParentRows_;
  // Vectors whose string buffers back emitted StringView values.
  std::vector<const BaseVector*> stringSources_;
  uint64_t outputBytes_{0};
};

/// Emitter that hands a simple function the ArrayWriter<ElementRow> it writes
/// into when it returns ARRAY(ElementRow), and exposes the written elements
/// as the output batch: one column per element field, or, when 'type' is a
/// single column of the element ROW type, that ROW column as UNNEST emits it.
/// One array slot per processed input row.
template <typename ElementRow>
class ArrayRowEmitter {
 public:
  /// Can emit the element ROW as one column; see the constructor.
  static constexpr bool kCanEmitRowColumn{true};

  ArrayRowEmitter(
      memory::MemoryPool* pool,
      const RowTypePtr& type,
      vector_size_t targetSize)
      : targetSize_{targetSize},
        asRowColumn_{isElementRowColumn(type)},
        array_{std::static_pointer_cast<ArrayVector>(BaseVector::create(
            ARRAY(asRowColumn_ ? type->childAt(0) : type),
            0,
            pool))},
        parentRows_{allocateIndices(targetSize, pool)} {
    writer_.init(*array_);
  }

  void setParentRow(vector_size_t row) {
    parentRow_ = row;
  }

  /// Returns the writer for the current input row's elements. Call endRow()
  /// after the function has written them.
  ArrayWriter<ElementRow>& beginRow() {
    if (numSlots_ == array_->size()) {
      writer_.ensureSize(std::max<vector_size_t>(16, numSlots_ * 2));
    }
    writer_.setOffset(numSlots_);
    return writer_.current();
  }

  /// Commits the current row's elements and records their parent row. A
  /// null array, as when 'notNull' is false, emits nothing.
  void endRow(bool notNull) {
    writer_.commit(notNull);
    const auto slot = numSlots_++;
    if (!notNull) {
      return;
    }
    const auto end = array_->offsetAt(slot) + array_->sizeAt(slot);
    if (end * sizeof(vector_size_t) > parentRows_->capacity()) {
      AlignedBuffer::reallocate<vector_size_t>(&parentRows_, end * 2);
    }
    parentRows_->setSize(end * sizeof(vector_size_t));
    auto* rawParentRows = parentRows_->asMutable<vector_size_t>();
    std::fill(rawParentRows + numElements_, rawParentRows + end, parentRow_);
    numElements_ = end;
  }

  bool full() const {
    return numElements_ >= targetSize_;
  }

  /// Returns the number of output rows the batch aims for.
  vector_size_t targetSize() const {
    return targetSize_;
  }

  /// Returns the bytes of the columns finish() returned, not counting the
  /// string buffers they share with the input.
  uint64_t outputBytes() const {
    return outputBytes_;
  }

  /// Keeps the string buffers of 'source' alive for written strings that point
  /// into it, as for a function that declares reuse_strings_from_arg.
  void retainStringBuffers(const BaseVector* source) {
    if (std::find(stringSources_.begin(), stringSources_.end(), source) ==
        stringSources_.end()) {
      stringSources_.push_back(source);
    }
  }

  vector_size_t size() const {
    return numElements_;
  }

  const BufferPtr& parentRows() const {
    return parentRows_;
  }

  /// Returns the output columns, sized to the written elements.
  std::vector<VectorPtr> finish() {
    writer_.finish();
    outputBytes_ = array_->elements()->retainedSize();
    for (const auto* source : stringSources_) {
      detail::acquireStringBuffers(array_->elements().get(), source);
    }
    if (asRowColumn_) {
      return {array_->elements()};
    }
    // UNNEST emits null fields for a null element row.
    const auto* elements = array_->elements()->template as<RowVector>();
    auto columns = elements->children();
    if (elements->mayHaveNulls()) {
      for (vector_size_t i = 0; i < elements->size(); ++i) {
        if (elements->isNullAt(i)) {
          for (auto& column : columns) {
            column->setNull(i, true);
          }
        }
      }
    }
    return columns;
  }

 private:
  static bool isElementRowColumn(const RowTypePtr& type) {
    return type->size() == 1 &&
        type->childAt(0)->equivalent(*CppToType<ElementRow>::create());
  }

  const vector_size_t targetSize_;
  // True when the output is the element ROW as one column.
  const bool asRowColumn_;
  const ArrayVectorPtr array_;
  VectorWriter<Array<ElementRow>> writer_;
  BufferPtr parentRows_;
  vector_size_t parentRow_{0};
  vector_size_t numSlots_{0};
  vector_size_t numElements_{0};
  uint64_t outputBytes_{0};
  // Vectors whose string buffers back written strings.
  std::vector<const BaseVector*> stringSources_;
};

/// Runs one ParDo function of type Fn. Instantiated per registered Fn, so
/// emits are inlined into the function's loop.
template <typename Fn>
class ParDoOperator : public Operator {
 public:
  ParDoOperator(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const core::ParDoNode>& node)
      : Operator(
            driverCtx,
            node->outputType(),
            operatorId,
            node->id(),
            "ParDo"),
        fn_{node->sources()[0]->outputType(),
            node->inputs(),
            driverCtx->queryConfig(),
            pool()},
        functionOutputType_{node->functionOutputType()} {
    const auto& inputType = node->sources()[0]->outputType();
    for (const auto& variable : node->replicateVariables()) {
      replicateChannels_.push_back(inputType->getChildIdx(variable->name()));
    }
    loadChannels_ = replicateChannels_;
    for (const auto& input : node->inputs()) {
      if (input->isFieldAccessKind()) {
        loadChannels_.push_back(inputType->getChildIdx(
            input->asUnchecked<core::FieldAccessTypedExpr>()->name()));
      }
    }
  }

  bool needsInput() const override {
    return input_ == nullptr;
  }

  void addInput(RowVectorPtr input) override {
    input_ = std::move(input);
    for (const auto channel : loadChannels_) {
      input_->childAt(channel)->loadedVector();
    }
    fn_.addInput(input_);
    nextRow_ = 0;
  }

  BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return BlockingReason::kNotBlocked;
  }

  RowVectorPtr getOutput() override {
    if (input_ == nullptr) {
      return nullptr;
    }
    typename Fn::Emitter emitter{
        pool(), functionOutputType_, targetBatchRows()};
    const auto numInputRows = input_->size();
    while (nextRow_ < numInputRows && !emitter.full()) {
      emitter.setParentRow(nextRow_);
      if (!fn_.process(nextRow_, emitter)) {
        break;
      }
      ++nextRow_;
    }
    auto output = makeOutput(emitter);
    if (nextRow_ == numInputRows) {
      input_ = nullptr;
    }
    return output;
  }

  bool isFinished() override {
    return noMoreInput_ && input_ == nullptr;
  }

 private:
  // Until a batch has measured the row size, emits one input row's output so
  // that a wide first batch cannot exceed the preferred bytes by much.
  vector_size_t targetBatchRows() const {
    return averageRowBytes_.has_value() ? outputBatchRows(averageRowBytes_) : 1;
  }

  RowVectorPtr makeOutput(typename Fn::Emitter& emitter) {
    const auto numRows = emitter.size();
    if (numRows == 0) {
      return nullptr;
    }
    std::vector<VectorPtr> children;
    for (const auto channel : replicateChannels_) {
      children.push_back(
          BaseVector::wrapInDictionary(
              nullptr,
              emitter.parentRows(),
              numRows,
              input_->childAt(channel)));
    }
    // The replicated columns share the input's memory; only their indices
    // are new.
    for (auto& column : emitter.finish()) {
      children.push_back(std::move(column));
    }
    averageRowBytes_ =
        (numRows * sizeof(vector_size_t) + emitter.outputBytes()) / numRows;
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, numRows, std::move(children));
  }

  Fn fn_;
  const RowTypePtr functionOutputType_;
  std::vector<column_index_t> replicateChannels_;
  // Input columns the operator reads: replicated columns and function inputs.
  std::vector<column_index_t> loadChannels_;
  // First input row not yet fully processed.
  vector_size_t nextRow_{0};
  // Average retained bytes per row of the last output batch. Sizes the next
  // batch to the preferred output bytes, which matters for wide rows.
  std::optional<uint64_t> averageRowBytes_;
};

/// Registers ParDo function Fn under 'name'.
template <typename Fn>
void registerParDoFunction(const std::string& name) {
  registerParDoFunction(
      name,
      ParDoFunctionEntry{
          .outputTypes = &Fn::outputTypes,
          .canEmitRowColumn = Fn::Emitter::kCanEmitRowColumn,
          .makeOperator =
              [](int32_t operatorId,
                 DriverCtx* driverCtx,
                 const std::shared_ptr<const core::ParDoNode>& node) {
                return std::make_unique<ParDoOperator<Fn>>(
                    operatorId, driverCtx, node);
              },
      });
}

namespace detail {
/// Binds a ParDo function's inputs, source columns or constants of types
/// Args, and reads them per row.
template <typename... Args>
class ParDoInputs {
 public:
  /// Returns true if 'inputs' have types Args.
  static bool accepts(const std::vector<core::TypedExprPtr>& inputs) {
    if (inputs.size() != sizeof...(Args)) {
      return false;
    }
    const std::vector<TypePtr> expected{CppToType<Args>::create()...};
    for (auto i = 0; i < sizeof...(Args); ++i) {
      if (!inputs[i]->type()->equivalent(*expected[i])) {
        return false;
      }
    }
    return true;
  }

  ParDoInputs(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      memory::MemoryPool* pool) {
    if (!accepts(inputs)) {
      std::vector<TypePtr> actualTypes;
      for (const auto& input : inputs) {
        actualTypes.push_back(input->type());
      }
      VELOX_USER_FAIL(
          "ParDo inputs must have types {}: {}",
          CppToType<Row<Args...>>::create()->toString(),
          ROW(std::move(actualTypes))->toString());
    }
    for (auto i = 0; i < sizeof...(Args); ++i) {
      types_.push_back(inputs[i]->type());
      if (inputs[i]->isConstantKind()) {
        constants_[i] =
            std::static_pointer_cast<const core::ConstantTypedExpr>(inputs[i])
                ->toConstantVector(pool);
      } else {
        channels_[i] = inputType->getChildIdx(
            inputs[i]
                ->template asUnchecked<core::FieldAccessTypedExpr>()
                ->name());
      }
    }
  }

  const std::vector<TypePtr>& types() const {
    return types_;
  }

  /// Calls 'func' with a pointer to each non-null constant input's value and
  /// nullptr for the other inputs, as initialize() of a simple function
  /// expects.
  template <typename Func>
  void withConstantValues(Func&& func) const {
    withConstantValues<0>(func);
  }

  /// Decodes the inputs of a new batch.
  void decode(const RowVectorPtr& input) {
    const SelectivityVector allRows{input->size()};
    for (auto i = 0; i < sizeof...(Args); ++i) {
      if (constants_[i] != nullptr) {
        constantVectors_[i] =
            BaseVector::wrapInConstant(input->size(), 0, constants_[i]);
        decoded_[i].decode(*constantVectors_[i], allRows);
      } else {
        decoded_[i].decode(*input->childAt(channels_[i]), allRows);
      }
    }
    makeReaders(std::index_sequence_for<Args...>{});
  }

  bool isNullAt(size_t input, vector_size_t row) const {
    return decoded_[input].isNullAt(row);
  }

  bool anyNullAt(vector_size_t row) const {
    for (const auto& decoded : decoded_) {
      if (decoded.isNullAt(row)) {
        return true;
      }
    }
    return false;
  }

  const DecodedVector& decoded(size_t input) const {
    return decoded_[input];
  }

  /// Returns the value of input I at 'row', as a simple function receives it.
  template <size_t I>
  auto valueAt(vector_size_t row) const {
    return std::get<I>(*readers_)[row];
  }

 private:
  using Readers = std::tuple<VectorReader<Args>...>;

  template <size_t I, typename Func, typename... Values>
  void withConstantValues(Func& func, const Values*... values) const {
    if constexpr (I == sizeof...(Args)) {
      func(values...);
    } else {
      using Arg = std::tuple_element_t<I, std::tuple<Args...>>;
      using Value = typename VectorExec::template resolver<Arg>::in_type;
      if (constants_[I] == nullptr || constants_[I]->isNullAt(0)) {
        withConstantValues<I + 1>(
            func, values..., static_cast<Value*>(nullptr));
      } else {
        const SelectivityVector oneRow{1};
        DecodedVector decoded{*constants_[I], oneRow};
        const VectorReader<Arg> reader{&decoded};
        const Value value = reader[0];
        withConstantValues<I + 1>(func, values..., &value);
      }
    }
  }

  template <size_t... I>
  void makeReaders(std::index_sequence<I...>) {
    readers_.emplace(&decoded_[I]...);
  }

  std::vector<TypePtr> types_;
  std::array<column_index_t, sizeof...(Args)> channels_{};
  // Single-row vectors of the constant inputs; nullptr for columns.
  std::array<VectorPtr, sizeof...(Args)> constants_;
  std::array<VectorPtr, sizeof...(Args)> constantVectors_;
  std::array<DecodedVector, sizeof...(Args)> decoded_;
  // Rebuilt per input batch; points into 'decoded_'.
  std::optional<Readers> readers_;
};
} // namespace detail

/// Hosts an existing simple function that returns ARRAY(ElementRow) as a ParDo
/// function, unchanged: it calls initialize() with the constant inputs, as
/// the expression evaluator does, and then call() or callNullable() per row.
/// Inputs are source columns or constants of types Args. With default null
/// handling, rows with a null input produce no output, as the function's null
/// result followed by UNNEST would.
/// Processing is row-granular: a batch can exceed its target by one input
/// row's elements.
template <template <class> class Udf, typename ElementRow, typename... Args>
class ArrayFunctionParDoFn {
 public:
  using Emitter = ArrayRowEmitter<ElementRow>;

  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (!detail::ParDoInputs<Args...>::accepts(inputs)) {
      return std::nullopt;
    }
    return asRowType(CppToType<ElementRow>::create())->children();
  }

  ArrayFunctionParDoFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& config,
      memory::MemoryPool* pool)
      : inputs_{inputType, inputs, pool} {
    inputs_.withConstantValues([&](const auto*... values) {
      udf_.initialize(inputs_.types(), config, pool, values...);
    });
  }

  void addInput(const RowVectorPtr& input) {
    inputs_.decode(input);
  }

  bool process(vector_size_t row, Emitter& emitter) {
    if constexpr (Holder::is_default_null_behavior) {
      if (inputs_.anyNullAt(row)) {
        return true;
      }
    }
    if constexpr (kReuseStringsFromArg >= 0) {
      emitter.retainStringBuffers(inputs_.decoded(kReuseStringsFromArg).base());
    }
    bool notNull{true};
    const auto status = callUdf(
        emitter.beginRow(), notNull, row, std::index_sequence_for<Args...>{});
    if (!status.ok()) {
      if (status.isUserError()) {
        VELOX_USER_FAIL("{}", status.message());
      }
      VELOX_FAIL("{}", status.message());
    }
    emitter.endRow(notNull);
    return true;
  }

 private:
  // The wrapper the expression evaluator uses for simple functions.
  using Holder = core::UDFHolder<
      Udf<VectorExec>,
      VectorExec,
      Array<ElementRow>,
      ConstantChecker<Args...>,
      Args...>;
  static_assert(
      Holder::udf_has_call || Holder::udf_has_callNullable,
      "ParDo hosts functions with call() or callNullable()");
  // Input whose strings the function may write without copying, or -1.
  static constexpr int32_t kReuseStringsFromArg =
      udf_reuse_strings_from_arg<Udf<VectorExec>>::value;

  template <size_t... I>
  Status callUdf(
      ArrayWriter<ElementRow>& out,
      bool& notNull,
      vector_size_t row,
      std::index_sequence<I...>) {
    if constexpr (Holder::is_default_null_behavior) {
      return udf_.call(out, notNull, inputs_.template valueAt<I>(row)...);
    } else {
      const std::tuple<std::optional<
          typename VectorExec::template resolver<Args>::in_type>...>
          values{
              inputs_.isNullAt(I, row)
                  ? std::nullopt
                  : std::make_optional(inputs_.template valueAt<I>(row))...};
      return udf_.callNullable(
          out,
          notNull,
          (std::get<I>(values).has_value() ? &*std::get<I>(values)
                                           : nullptr)...);
    }
  }

  detail::ParDoInputs<Args...> inputs_;
  Holder udf_;
};

/// Registers simple function Udf, which returns ARRAY(ElementRow) from
/// arguments of types Args, as a ParDo function under 'name'. Register it
/// under the scalar function's own name so the UNNEST rewrite can find it.
template <template <class> class Udf, typename ElementRow, typename... Args>
void registerArrayFunctionParDo(const std::string& name) {
  registerParDoFunction<ArrayFunctionParDoFn<Udf, ElementRow, Args...>>(name);
}

} // namespace facebook::velox::exec
