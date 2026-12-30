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

#include <limits>
#include <optional>
#include <type_traits>

#include "velox/exec/ParDo.h"

/// Simple ParDo functions: per-row logic written like a simple function, with
/// typed inputs, that can stop in the middle of an input row when the output
/// batch is full and resume on the next call.
///
///   template <typename TExec>
///   struct ExpandFunction {
///     VELOX_DEFINE_FUNCTION_TYPES(TExec);
///
///     // Optional; receives the constant inputs, as for a simple function.
///     void initialize(
///         const std::vector<TypePtr>& inputTypes,
///         const core::QueryConfig& config,
///         const int64_t* count);
///
///     // Returns true when the input row is done.
///     bool call(ParDoOutput<Row<int64_t>>& out, const int64_t& count) {
///       for (; next_ < count; ++next_) {
///         if (out.full()) {
///           return false;
///         }
///         out.add().template get_writer_at<0>() = next_;
///       }
///       next_ = 0;
///       return true;
///     }
///
///    private:
///     int64_t next_{0};
///   };
///
/// The function keeps its own resume position, reset when a row is done. Rows
/// with a null input produce no output. As for a simple function, the struct
/// can declare reuse_strings_from_arg, and is_deterministic, which the scalar
/// form reports. initialize() cannot take a MemoryPool. The struct must be
/// copyable: the scalar form restores a copy taken after initialize() when a
/// row fails, so keep large state shared rather than copied. Register the ParDo
/// function with registerSimpleParDo(), and the same struct as the scalar
/// function that SQL UNNEST calls with SimpleParDoArrayFunction:
///
///   registerFunction<
///       SimpleParDoArrayFunction<ExpandFunction, Row<int64_t>, int64_t>::
///           Function,
///       Array<Row<int64_t>>,
///       int64_t>({"expand"});
///   registerSimpleParDo<ExpandFunction, Row<int64_t>, int64_t>("expand");
namespace facebook::velox::exec {

/// Output of a simple ParDo function for one input row: add() appends an
/// output row of type OutRow and returns its writer.
template <typename OutRow>
class ParDoOutput {
 public:
  /// 'base' is the number of rows already in the batch and 'target' the
  /// batch's target size.
  ParDoOutput(
      ArrayWriter<OutRow>* writer,
      vector_size_t base,
      vector_size_t target)
      : writer_{writer}, base_{base}, target_{target} {}

  /// Appends one output row and returns its writer.
  auto& add() {
    return writer_->add_item();
  }

  /// Returns true once the batch has reached its target size. The function
  /// then returns false and continues from the next output row on the next
  /// call.
  bool full() const {
    return base_ + writer_->size() >= target_;
  }

 private:
  // Writer of the current input row's output rows.
  ArrayWriter<OutRow>* const writer_;
  // Rows in the batch before the current input row.
  const vector_size_t base_;
  // Batch size at which full() returns true.
  const vector_size_t target_;
};

namespace detail {
/// True if Udf has initialize() taking the constant inputs of types Args.
template <typename Udf, typename... Args>
concept HasParDoInitialize = requires(
    Udf udf,
    const std::vector<TypePtr>& inputTypes,
    const core::QueryConfig& config,
    const typename VectorExec::template resolver<Args>::in_type*... values) {
  udf.initialize(inputTypes, config, values...);
};

struct InitializeFallback {
  void initialize();
};

template <typename Udf>
struct InitializeProbe : Udf, InitializeFallback {};

/// True if Udf declares any member named initialize, including overloads and
/// templates: the name is then ambiguous in InitializeProbe. A final Udf
/// cannot be probed, so only a single, non-template initialize is found.
template <typename Udf>
concept HasInitializeMember =
    (!std::is_final_v<Udf> && !requires {
      &InitializeProbe<Udf>::initialize;
    }) || (std::is_final_v<Udf> && requires { &Udf::initialize; });

/// False if Udf declares initialize() with a signature that
/// HasParDoInitialize does not match, which would never be called.
template <typename Udf, typename... Args>
inline constexpr bool kValidParDoInitialize =
    !HasInitializeMember<Udf> || HasParDoInitialize<Udf, Args...>;
} // namespace detail

/// Runs simple ParDo function Udf with inputs of types Args, emitting rows of
/// type OutRow. See the comment at the top of this file.
template <template <class> class Udf, typename OutRow, typename... Args>
class SimpleParDoFn {
 public:
  using Emitter = ArrayRowEmitter<OutRow>;

  /// Returns the output column types for 'inputs', or std::nullopt if
  /// 'inputs' do not have types Args.
  static std::optional<std::vector<TypePtr>> outputTypes(
      const std::vector<core::TypedExprPtr>& inputs) {
    if (!detail::ParDoInputs<Args...>::accepts(inputs)) {
      return std::nullopt;
    }
    return asRowType(CppToType<OutRow>::create())->children();
  }

  /// Binds 'inputs', columns of 'inputType' or constants, and calls the
  /// function's initialize() with the constant inputs if it has one.
  SimpleParDoFn(
      const RowTypePtr& inputType,
      const std::vector<core::TypedExprPtr>& inputs,
      const core::QueryConfig& config,
      memory::MemoryPool* pool)
      : inputs_{inputType, inputs, pool} {
    if constexpr (detail::HasParDoInitialize<Udf<VectorExec>, Args...>) {
      inputs_.withConstantValues([&](const auto*... values) {
        udf_.initialize(inputs_.types(), config, values...);
      });
    }
  }

  /// Decodes the inputs of a new batch.
  void addInput(const RowVectorPtr& input) {
    inputs_.decode(input);
  }

  /// Emits the output rows of 'row' into 'emitter'. Returns true when the row
  /// is done, and false when the batch filled first.
  bool process(vector_size_t row, Emitter& emitter) {
    if (inputs_.anyNullAt(row)) {
      return true;
    }
    if constexpr (kReuseStringsFromArg >= 0) {
      emitter.retainStringBuffers(inputs_.decoded(kReuseStringsFromArg).base());
    }
    ParDoOutput<OutRow> output{
        &emitter.beginRow(), emitter.size(), emitter.targetSize()};
    const bool done{callUdf(output, row, std::index_sequence_for<Args...>{})};
    emitter.endRow(/*notNull=*/true);
    // Returning false with room left would call the function again for the
    // same row with nothing new to emit, forever.
    VELOX_CHECK(
        done || emitter.full(),
        "Simple ParDo function must finish a row when the output has room");
    return done;
  }

 private:
  static_assert(
      SimpleTypeTrait<OutRow>::typeKind == TypeKind::ROW &&
          !std::is_same_v<OutRow, DynamicRow>,
      "Simple ParDo functions emit rows: OutRow must be a Row");
  static_assert(
      detail::kValidParDoInitialize<Udf<VectorExec>, Args...>,
      "initialize() must take (inputTypes, config, const Args*...)");

  // Input whose strings the function may write without copying, or -1.
  static constexpr int32_t kReuseStringsFromArg =
      udf_reuse_strings_from_arg<Udf<VectorExec>>::value;
  static_assert(
      kReuseStringsFromArg < static_cast<int32_t>(sizeof...(Args)),
      "reuse_strings_from_arg must name an input");

  template <size_t... I>
  bool callUdf(
      ParDoOutput<OutRow>& out,
      vector_size_t row,
      std::index_sequence<I...>) {
    return udf_.call(out, inputs_.template valueAt<I>(row)...);
  }

  // Decoded inputs of the current batch.
  detail::ParDoInputs<Args...> inputs_;
  // The function, which keeps its resume position between calls.
  Udf<VectorExec> udf_;
};

/// Registers simple ParDo function Udf under 'name'. Register the scalar
/// function SimpleParDoArrayFunction under the same name so SQL UNNEST can
/// call it and the UNNEST rewrite can find the ParDo function.
template <template <class> class Udf, typename OutRow, typename... Args>
void registerSimpleParDo(const std::string& name) {
  registerParDoFunction<SimpleParDoFn<Udf, OutRow, Args...>>(name);
}

/// Wraps simple ParDo function Udf as a simple function that returns all
/// output rows of an input row as ARRAY(OutRow), for SQL UNNEST without
/// ParDo and for comparing the two.
template <template <class> class Udf, typename OutRow, typename... Args>
struct SimpleParDoArrayFunction {
  /// The simple function to register.
  template <typename TExec>
  struct Function {
    template <typename T>
    using arg_type = typename TExec::template resolver<T>::in_type;
    template <typename T>
    using out_type = typename TExec::template resolver<T>::out_type;

    static constexpr bool is_deterministic =
        core::udf_is_deterministic<Udf<TExec>>::value;
    static constexpr int32_t reuse_strings_from_arg =
        udf_reuse_strings_from_arg<Udf<TExec>>::value;
    static_assert(
        detail::kValidParDoInitialize<Udf<TExec>, Args...>,
        "initialize() must take (inputTypes, config, const Args*...)");

    /// Calls the function's initialize() if it has one, and keeps a copy of
    /// the function to restore when a row fails.
    void initialize(
        const std::vector<TypePtr>& inputTypes,
        const core::QueryConfig& config,
        const arg_type<Args>*... values) {
      if constexpr (detail::HasParDoInitialize<Udf<TExec>, Args...>) {
        udf_.initialize(inputTypes, config, values...);
      }
      initialized_ = udf_;
    }

    /// Writes all output rows of one input row into 'out'.
    void call(out_type<Array<OutRow>>& out, const arg_type<Args>&... args) {
      // The batch never fills, so the function finishes the row in one call.
      ParDoOutput<OutRow> output{
          &out,
          /*base=*/0,
          /*target=*/std::numeric_limits<vector_size_t>::max()};
      try {
        const bool done{udf_.call(output, args...)};
        VELOX_CHECK(
            done,
            "Simple ParDo function must finish a row when the output has room");
      } catch (...) {
        // Under TRY, the next row runs on this instance, so it must not
        // resume where the failed row stopped.
        udf_ = initialized_;
        throw;
      }
    }

   private:
    // The function that writes each row's output.
    Udf<TExec> udf_;
    // 'udf_' right after initialize(); restored when a row fails.
    Udf<TExec> initialized_;
  };
};

} // namespace facebook::velox::exec
