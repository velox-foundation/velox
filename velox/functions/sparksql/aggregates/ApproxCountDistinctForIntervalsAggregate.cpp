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

#include "velox/functions/sparksql/aggregates/ApproxCountDistinctForIntervalsAggregate.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <fmt/format.h>
#include <folly/Conv.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/hyperloglog/DenseHll.h"
#include "velox/common/hyperloglog/HllUtils.h"
#include "velox/common/hyperloglog/SparseHll.h"
#include "velox/common/memory/HashStringAllocator.h"
#include "velox/exec/SimpleAggregateAdapter.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/expression/VectorReaders.h"
#include "velox/functions/lib/HllAccumulator.h"
#include "velox/functions/sparksql/Hash.h"
#include "velox/functions/sparksql/XxHash64.h"
#include "velox/type/Conversions.h"
#include "velox/type/DecimalUtil.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::functions::aggregate::sparksql {
namespace {

// Spark hashes values with xxhash64 seeded with 42 before feeding them to
// HLL++, see HyperLogLogPlusPlusHelper.
constexpr uint64_t kXxHash64Seed = 42;

using HllAccumulator =
    common::hll::HllAccumulator<int64_t, false, HashStringAllocator>;

// Scales a decimal's unscaled value into a DOUBLE.
template <typename T>
double decimalToDouble(T unscaledValue, int32_t scale) {
  const auto scaleFactor = DecimalUtil::kPowersOfTen[scale];
  auto converted = util::Converter<TypeKind::DOUBLE>::tryCast(unscaledValue);
  VELOX_USER_CHECK(converted.hasValue(), "Failed to convert decimal to DOUBLE");
  return converted.value() / scaleFactor;
}

template <TypeKind kind>
double toDoubleDispatch(const exec::GenericView& value, const TypePtr& type) {
  if constexpr (
      kind == TypeKind::TINYINT || kind == TypeKind::SMALLINT ||
      kind == TypeKind::INTEGER || kind == TypeKind::BIGINT ||
      kind == TypeKind::REAL || kind == TypeKind::DOUBLE) {
    using T = typename TypeTraits<kind>::NativeType;
    auto converted =
        util::Converter<TypeKind::DOUBLE>::tryCast(value.template castTo<T>());
    VELOX_USER_CHECK(converted.hasValue(), "Failed to convert value to DOUBLE");
    return converted.value();
  } else if constexpr (kind == TypeKind::TIMESTAMP) {
    return static_cast<double>(value.template castTo<Timestamp>().toMicros());
  } else {
    VELOX_UNSUPPORTED(
        "Unsupported type for approx_count_distinct_for_intervals: {}", type);
  }
}

// Converts a value of 'type' to DOUBLE, the type values and endpoints are
// compared in. 'decimalScale' is set when 'type' is DECIMAL. Callers resolve it
// once, since telling DECIMAL apart from BIGINT or HUGEINT takes a
// dynamic_cast.
double toDouble(
    const exec::GenericView& value,
    const TypePtr& type,
    std::optional<int32_t> decimalScale) {
  if (decimalScale.has_value()) {
    if (type->kind() == TypeKind::BIGINT) {
      return decimalToDouble(value.castTo<int64_t>(), decimalScale.value());
    }
    return decimalToDouble(value.castTo<int128_t>(), decimalScale.value());
  }
  return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      toDoubleDispatch, type->kind(), value, type);
}

// Spark converts endpoints with 'toString.toDouble', so a REAL endpoint takes
// the value of its shortest decimal representation (0.1f becomes 0.1), not
// the widened float. Input values are widened, as in Spark.
double endpointToDouble(
    const exec::GenericView& value,
    const TypePtr& type,
    std::optional<int32_t> decimalScale) {
  if (type->kind() == TypeKind::REAL) {
    const auto floatValue = value.castTo<float>();
    if (!std::isfinite(floatValue)) {
      return static_cast<double>(floatValue);
    }
    return folly::to<double>(fmt::format("{}", floatValue));
  }
  return toDouble(value, type, decimalScale);
}

// Hashes 'value' for insertion into an HLL. DATE and short DECIMAL values hash
// their physical value.
template <TypeKind kind>
uint64_t hashValueDispatch(
    const exec::GenericView& value,
    const TypePtr& type) {
  if constexpr (
      kind == TypeKind::TINYINT || kind == TypeKind::SMALLINT ||
      kind == TypeKind::INTEGER || kind == TypeKind::BIGINT ||
      kind == TypeKind::HUGEINT || kind == TypeKind::REAL ||
      kind == TypeKind::DOUBLE || kind == TypeKind::TIMESTAMP) {
    using T = typename TypeTraits<kind>::NativeType;
    return functions::sparksql::hashOne<functions::sparksql::XxHash64>(
        value.template castTo<T>(), kXxHash64Seed);
  } else {
    VELOX_UNSUPPORTED(
        "Unsupported type for approx_count_distinct_for_intervals: {}", type);
  }
}

uint64_t hashValue(const exec::GenericView& value, const TypePtr& type) {
  return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      hashValueDispatch, type->kind(), value, type);
}

// Spark locates the interval with java.util.Arrays.binarySearch, which
// orders -0.0 before 0.0. NaN never reaches here.
bool lessThan(double lhs, double rhs) {
  return lhs < rhs || (lhs == rhs && std::signbit(lhs) && !std::signbit(rhs));
}

// Checks that the 'size' bytes at 'input' hold a complete sparse or dense HLL,
// so that a truncated or malformed intermediate result is rejected before it is
// read. Returns the HLL's index bit length.
int8_t checkSerializedHll(const char* input, int32_t size) {
  VELOX_USER_CHECK(
      common::hll::SparseHlls::canDeserialize(input, size) ||
          common::hll::DenseHlls::canDeserialize(input, size),
      "Invalid serialized HyperLogLog");
  // Sparse and dense HLLs share the same header: the format version followed
  // by the index bit length.
  return common::hll::DenseHlls::deserializeIndexBitLength(input);
}

class ApproxCountDistinctForIntervalsAggregate {
 public:
  using InputType = Row<Generic<T1>, Array<Generic<T2>>, double>;
  using IntermediateType = Row<Array<double>, Array<Varbinary>>;
  using OutputType = Array<int64_t>;

  static constexpr bool default_null_behavior_ = false;

  void initialize(
      core::AggregationNode::Step step,
      const std::vector<TypePtr>& argTypes,
      const TypePtr& /*resultType*/) {
    if (exec::isRawInput(step)) {
      VELOX_CHECK_EQ(argTypes.size(), 3);
      inputType_ = argTypes[0];
      if (inputType_->isDecimal()) {
        inputDecimalScale_ = getDecimalPrecisionScale(*inputType_).second;
      }
    } else {
      VELOX_CHECK_EQ(argTypes.size(), 1);
    }
  }

  // Called by the aggregation operators with the constant arguments of the
  // call, before any input. Initializing here lets a group without input rows
  // return zero counts. Non-constant arguments are null.
  void setConstantInputs(const std::vector<VectorPtr>& constantInputs) {
    if (constantInputs.size() < 3) {
      return;
    }

    if (constantInputs[1] != nullptr) {
      DecodedVector decoded(*constantInputs[1]);
      VELOX_USER_CHECK(
          !decoded.isNullAt(0),
          "Endpoints must not be null for approx_count_distinct_for_intervals");
      const auto* arrayVector = decoded.base()->as<ArrayVector>();
      const auto row = decoded.index(0);
      const auto offset = arrayVector->offsetAt(row);
      DecodedVector decodedElements(*arrayVector->elements());
      exec::VectorReader<Generic<T2>> reader(&decodedElements);
      checkSetEndpoints(arrayVector->sizeAt(row), [&](vector_size_t i) {
        VELOX_USER_CHECK(
            !decodedElements.isNullAt(offset + i),
            "Endpoints must not contain null values");
        return endpointToDouble(
            reader[offset + i], inputType_, inputDecimalScale_);
      });
    }

    if (constantInputs[2] != nullptr) {
      DecodedVector decoded(*constantInputs[2]);
      VELOX_USER_CHECK(
          !decoded.isNullAt(0),
          "relativeSD must not be null for approx_count_distinct_for_intervals");
      checkSetRelativeSd(decoded.valueAt<double>(0));
    }
  }

  struct AccumulatorType {
    // Allocated through the HashStringAllocator so that the per-group HLL
    // array is accounted for by the query's memory pool.
    using HllVector = std::vector<HllAccumulator, StlAllocator<HllAccumulator>>;

    // One HLL per interval, created on the group's first input.
    HllVector hlls;

    // Holds the endpoints and the HLL precision, which all groups share.
    ApproxCountDistinctForIntervalsAggregate* fn;

    static constexpr bool is_fixed_size_ = false;
    static constexpr bool is_aligned_ = true;
    static constexpr bool use_external_memory_ = true;

    AccumulatorType(
        HashStringAllocator* allocator,
        ApproxCountDistinctForIntervalsAggregate* fn)
        : hlls{StlAllocator<HllAccumulator>(allocator)}, fn(fn) {}

    bool addInput(
        HashStringAllocator* allocator,
        exec::optional_arg_type<Generic<T1>> data,
        exec::optional_arg_type<Array<Generic<T2>>> endpoints,
        exec::optional_arg_type<double> relativeSd) {
      // The adapter checks that every row carries the same endpoints and
      // relativeSD, so the first row initializes them when they were not
      // passed as constants.
      if (!fn->endpointsSet_) {
        const auto& view = endpoints.value();
        fn->checkSetEndpoints(view.size(), [&](vector_size_t i) {
          VELOX_USER_CHECK(
              view[i].has_value(), "Endpoints must not contain null values");
          return endpointToDouble(
              view[i].value(), fn->inputType_, fn->inputDecimalScale_);
        });
      }
      if (std::isnan(fn->relativeSd_)) {
        fn->checkSetRelativeSd(relativeSd.value());
      }

      if (!data.has_value()) {
        return false;
      }

      const double inputValue =
          toDouble(data.value(), fn->inputType_, fn->inputDecimalScale_);
      VELOX_USER_CHECK(
          !std::isnan(inputValue),
          "Input must not be NaN for approx_count_distinct_for_intervals");
      if (inputValue < fn->endpoints_.front() ||
          inputValue > fn->endpoints_.back()) {
        return false;
      }

      const auto intervalIndex = fn->findIntervalIndex(inputValue);
      ensureSize(allocator, fn->intervalCount_, fn->indexBitLength_);
      hlls[intervalIndex].insertHash(hashValue(data.value(), fn->inputType_));
      return true;
    }

    bool combine(
        HashStringAllocator* allocator,
        exec::optional_arg_type<IntermediateType> other) {
      if (!other.has_value()) {
        return false;
      }

      auto rowView = other.value();
      auto endpointsView = rowView.template at<0>();
      auto hllsView = rowView.template at<1>();
      VELOX_USER_CHECK(
          endpointsView.has_value(),
          "Endpoints of an intermediate result must not be null for "
          "approx_count_distinct_for_intervals");
      VELOX_USER_CHECK(
          hllsView.has_value(),
          "HLLs of an intermediate result must not be null for "
          "approx_count_distinct_for_intervals");

      // Every intermediate row carries the endpoints it was built with. Verify
      // they match, so that partial states of different calls are never merged.
      const auto& endpointsArray = endpointsView.value();
      fn->checkSetEndpoints(endpointsArray.size(), [&](vector_size_t i) {
        VELOX_USER_CHECK(
            endpointsArray[i].has_value(),
            "Endpoints must not contain null values");
        return endpointsArray[i].value();
      });

      const auto& hllsArray = hllsView.value();
      VELOX_USER_CHECK_EQ(
          hllsArray.size(),
          fn->intervalCount_,
          "Number of serialized HLLs must match the number of intervals");

      for (const auto& entry : hllsArray) {
        VELOX_USER_CHECK(
            entry.has_value(),
            "Serialized HLL entries must not be null for "
            "approx_count_distinct_for_intervals");
        const auto& serialized = entry.value();
        fn->checkSetIndexBitLength(checkSerializedHll(
            serialized.data(), static_cast<int32_t>(serialized.size())));
      }

      ensureSize(allocator, fn->intervalCount_, fn->indexBitLength_);
      for (size_t i = 0; i < hllsArray.size(); ++i) {
        hlls[i].mergeWith(hllsArray[i].value(), allocator);
      }
      return true;
    }

    bool writeIntermediateResult(
        bool nonNullGroup,
        exec::out_type<IntermediateType>& out) {
      if (!fn->endpointsSet_ || fn->indexBitLength_ < 0) {
        return false;
      }

      std::vector<std::string> serializedHlls;
      serializedHlls.reserve(fn->intervalCount_);
      for (int32_t interval = 0; interval < fn->intervalCount_; ++interval) {
        if (nonNullGroup &&
            hlls.size() == static_cast<size_t>(fn->intervalCount_)) {
          auto& hll = hlls[interval];
          std::string buffer(hll.serializedSize(), '\0');
          hll.serialize(buffer.data());
          serializedHlls.push_back(std::move(buffer));
        } else {
          serializedHlls.push_back(fn->emptyHll_);
        }
      }
      out.copy_from(std::make_tuple(fn->endpoints_, serializedHlls));
      return true;
    }

    bool writeFinalResult(bool nonNullGroup, exec::out_type<OutputType>& out) {
      if (!fn->endpointsSet_ || fn->indexBitLength_ < 0) {
        return false;
      }

      for (int32_t interval = 0; interval < fn->intervalCount_; ++interval) {
        int64_t count{0};
        if (nonNullGroup &&
            hlls.size() == static_cast<size_t>(fn->intervalCount_)) {
          count = hlls[interval].cardinality();
        }
        if (fn->duplicateIntervals_[interval]) {
          count = 1;
        }
        out.add_item() = count;
      }
      return true;
    }

   private:
    // Lazily creates one HLL per interval. Groups that never receive input
    // keep an empty vector.
    void ensureSize(
        HashStringAllocator* allocator,
        int32_t targetSize,
        int8_t indexBitLength) {
      if (!hlls.empty()) {
        VELOX_CHECK_EQ(hlls.size(), static_cast<size_t>(targetSize));
        return;
      }
      VELOX_CHECK_GE(indexBitLength, 0);
      hlls.reserve(targetSize);
      for (int32_t i = 0; i < targetSize; ++i) {
        hlls.emplace_back(indexBitLength, allocator);
      }
    }
  };

 private:
  // Initializes the HLL precision from relativeSD, or verifies that
  // 'relativeSd' matches the value already in use.
  void checkSetRelativeSd(double relativeSd) {
    if (!std::isnan(relativeSd_)) {
      VELOX_USER_CHECK_EQ(
          relativeSd,
          relativeSd_,
          "relativeSD must be constant for all input rows of "
          "approx_count_distinct_for_intervals");
      return;
    }

    common::hll::checkMaxStandardError(relativeSd);
    relativeSd_ = relativeSd;
    checkSetIndexBitLength(common::hll::toIndexBitLength(relativeSd));
  }

  // Sets the HLL precision, or verifies that 'indexBitLength' matches the
  // precision already in use.
  void checkSetIndexBitLength(int8_t indexBitLength) {
    if (indexBitLength_ < 0) {
      indexBitLength_ = indexBitLength;
      emptyHll_ = common::hll::SparseHlls::serializeEmpty(indexBitLength);
      return;
    }
    VELOX_USER_CHECK_EQ(
        static_cast<int32_t>(indexBitLength),
        static_cast<int32_t>(indexBitLength_),
        "Cannot merge HLLs with different number of buckets in "
        "approx_count_distinct_for_intervals");
  }

  // Initializes the intervals from the 'size' endpoints returned by
  // 'endpointAt', or verifies that they match the intervals already in use.
  template <typename TEndpointAt>
  void checkSetEndpoints(vector_size_t size, TEndpointAt endpointAt) {
    if (endpointsSet_) {
      VELOX_USER_CHECK_EQ(
          static_cast<size_t>(size),
          endpoints_.size(),
          "Endpoints must be constant for all input rows of "
          "approx_count_distinct_for_intervals");
      for (vector_size_t i = 0; i < size; ++i) {
        const double endpoint = endpointAt(i);
        VELOX_USER_CHECK_EQ(
            endpoint,
            endpoints_[i],
            "Endpoints must be constant for all input rows of "
            "approx_count_distinct_for_intervals");
      }
      return;
    }

    VELOX_USER_CHECK_GE(
        size,
        2,
        "approx_count_distinct_for_intervals requires at least 2 endpoints");
    std::vector<double> endpoints;
    endpoints.reserve(size);
    for (vector_size_t i = 0; i < size; ++i) {
      const double endpoint = endpointAt(i);
      VELOX_USER_CHECK(!std::isnan(endpoint), "Endpoints must not contain NaN");
      VELOX_USER_CHECK(
          endpoints.empty() || !lessThan(endpoint, endpoints.back()),
          "Endpoints must be sorted in ascending order");
      endpoints.push_back(endpoint);
    }

    endpoints_ = std::move(endpoints);
    intervalCount_ = static_cast<int32_t>(endpoints_.size() - 1);
    duplicateIntervals_.resize(intervalCount_);
    for (int32_t i = 0; i < intervalCount_; ++i) {
      duplicateIntervals_[i] = (endpoints_[i] == endpoints_[i + 1]);
    }
    endpointsSet_ = true;
  }

  // Mirrors Spark's findHllppIndex: a value equal to an endpoint goes to the
  // interval ending at the first endpoint with that value.
  int32_t findIntervalIndex(double value) const {
    auto it =
        std::lower_bound(endpoints_.begin(), endpoints_.end(), value, lessThan);
    if (it != endpoints_.end() && !lessThan(value, *it)) {
      auto index = static_cast<int32_t>(it - endpoints_.begin());
      while (index > 0 && endpoints_[index - 1] == value) {
        --index;
      }
      return index == 0 ? 0 : index - 1;
    }

    const auto insertionPoint = static_cast<int32_t>(it - endpoints_.begin());
    return insertionPoint == 0 ? 0 : insertionPoint - 1;
  }

  // Type of the input values and of the endpoints. Set only in steps that read
  // raw input.
  TypePtr inputType_;

  // Scale of a DECIMAL 'inputType_'.
  std::optional<int32_t> inputDecimalScale_;

  // Whether 'endpoints_' holds the endpoints of the call.
  bool endpointsSet_{false};

  // Endpoints converted to DOUBLE, in ascending order.
  std::vector<double> endpoints_;

  // Whether each interval has two equal endpoints. Such an interval counts 1.
  std::vector<char> duplicateIntervals_;

  int32_t intervalCount_{0};

  // NaN until relativeSD is known.
  double relativeSd_{std::numeric_limits<double>::quiet_NaN()};
  // -1 until the precision is known, either from relativeSD or from the
  // serialized HLLs of an intermediate row.
  int8_t indexBitLength_{-1};

  // Serialized empty HLL with the current precision, written for intervals of
  // a group without input.
  std::string emptyHll_;
};

class ApproxCountDistinctForIntervalsAggregateAdapter final
    : public exec::SimpleAggregateAdapter<
          ApproxCountDistinctForIntervalsAggregate> {
 public:
  using Base =
      exec::SimpleAggregateAdapter<ApproxCountDistinctForIntervalsAggregate>;

  ApproxCountDistinctForIntervalsAggregateAdapter(
      core::AggregationNode::Step step,
      const std::vector<TypePtr>& argTypes,
      const TypePtr& resultType)
      : Base(step, argTypes, resultType) {}

  void setConstantInputs(
      const std::vector<VectorPtr>& constantInputs) override {
    // Literal arguments are the reference every input row is checked against.
    if (constantInputs.size() == 3) {
      firstEndpoints_ = constantInputs[1];
      firstRelativeSd_ = constantInputs[2];
    }
    Base::setConstantInputs(constantInputs);
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    checkConstantArguments(rows, args);
    Base::addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    checkConstantArguments(rows, args);
    Base::addSingleGroupRawInput(group, rows, args, mayPushdown);
  }

 private:
  // The function takes its intervals and precision from the literal
  // arguments, or else from the first input row, so every input row must carry
  // the same values.
  void checkConstantArguments(
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args) {
    VELOX_USER_CHECK_EQ(
        args.size(),
        3,
        "approx_count_distinct_for_intervals requires relativeSD");
    if (!rows.hasSelections()) {
      return;
    }
    checkSameValue(*args[1], rows, "Endpoints", firstEndpoints_);
    checkSameValue(*args[2], rows, "relativeSD", firstRelativeSd_);
  }

  // Compares every selected row of 'arg' with 'first', the literal argument or
  // else a copy of the first value seen. A constant-encoded argument is
  // compared once.
  void checkSameValue(
      const BaseVector& arg,
      const SelectivityVector& rows,
      std::string_view name,
      VectorPtr& first) {
    DecodedVector decoded(arg, rows);
    if (first == nullptr) {
      first = BaseVector::create(arg.type(), 1, allocator_->pool());
      first->copy(decoded.base(), 0, decoded.index(rows.begin()), 1);
    }

    auto checkRow = [&](vector_size_t row) {
      VELOX_USER_CHECK(
          !decoded.isNullAt(row),
          "{} must not be null for approx_count_distinct_for_intervals",
          name);
      VELOX_USER_CHECK(
          decoded.base()->equalValueAt(first.get(), decoded.index(row), 0),
          "{} must be constant for all input rows of "
          "approx_count_distinct_for_intervals",
          name);
    };
    if (decoded.isConstantMapping()) {
      checkRow(rows.begin());
    } else {
      rows.applyToSelected(checkRow);
    }
  }

  // Literal endpoints and relativeSD, or else copies of the first values seen.
  VectorPtr firstEndpoints_;
  VectorPtr firstRelativeSd_;
};

exec::AggregateRegistrationResult registerApproxCountDistinctForIntervals(
    const std::string& name,
    bool withCompanionFunctions,
    bool overwrite) {
  // Spark builds histograms for numeric, date and timestamp columns, and passes
  // the endpoints as an array of the column's type.
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures;
  auto addSignature = [&](exec::AggregateFunctionSignatureBuilder builder,
                          std::string_view type) {
    signatures.push_back(
        builder.returnType("array(bigint)")
            .intermediateType("row(array(double), array(varbinary))")
            .argumentType(std::string(type))
            .constantArgumentType(fmt::format("array({})", type))
            .constantArgumentType("double")
            .build());
  };
  for (const auto* type :
       {"tinyint",
        "smallint",
        "integer",
        "bigint",
        "real",
        "double",
        "date",
        "timestamp"}) {
    addSignature(exec::AggregateFunctionSignatureBuilder(), type);
  }
  addSignature(
      exec::AggregateFunctionSignatureBuilder()
          .integerVariable("p")
          .integerVariable("s"),
      "decimal(p, s)");

  return exec::registerAggregateFunction(
      name,
      std::move(signatures),
      [name](
          core::AggregationNode::Step step,
          const std::vector<TypePtr>& argTypes,
          const TypePtr& resultType,
          const core::QueryConfig& /*config*/)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK(
            argTypes.size() == 1 || argTypes.size() == 3,
            "{} takes either 3 arguments (raw input) or 1 argument "
            "(intermediate input)",
            name);
        return std::make_unique<
            ApproxCountDistinctForIntervalsAggregateAdapter>(
            step, argTypes, resultType);
      },
      {.ignoreDuplicates = true, .orderSensitive = false},
      withCompanionFunctions,
      overwrite);
}

} // namespace

void registerApproxCountDistinctForIntervalsAggregate(
    const std::string& prefix,
    bool withCompanionFunctions,
    bool overwrite) {
  registerApproxCountDistinctForIntervals(
      prefix + "approx_count_distinct_for_intervals",
      withCompanionFunctions,
      overwrite);
}

} // namespace facebook::velox::functions::aggregate::sparksql
