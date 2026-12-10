#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include "bridge_position_masks.cuh"

#ifndef NAVIX_BRIDGE_RETURN_PRUNING
#define NAVIX_BRIDGE_RETURN_PRUNING 0
#endif
#ifndef NAVIX_BRIDGE_QUEUE_COMPACTION
#define NAVIX_BRIDGE_QUEUE_COMPACTION 0
#endif

#ifndef NAVIX_BRIDGE_EMPTY_ONLY
#define NAVIX_BRIDGE_EMPTY_ONLY 0
#endif
#ifndef NAVIX_BRIDGE_VISIT_TRACE
#define NAVIX_BRIDGE_VISIT_TRACE 0
#endif

namespace navix_generic {

// Exact bits can be complemented. Conservative possible bits cannot.
struct PossibleSlots {
  uint32_t bits;
  bool exact;
};
__host__ __device__ inline PossibleSlots possible_and(PossibleSlots a, PossibleSlots b) {
  return {a.bits & b.bits, a.exact && b.exact};
}
__host__ __device__ inline PossibleSlots possible_or(PossibleSlots a, PossibleSlots b) {
  return {a.bits | b.bits, a.exact && b.exact};
}
__host__ __device__ inline PossibleSlots possible_not(PossibleSlots value, uint32_t valid) {
  return {value.exact ? valid & ~value.bits : valid, value.exact};
}
__host__ __device__ inline PossibleSlots unsupported_summary(uint32_t valid) {
  return {valid, false};
}
template <typename T>
struct NumericBounds {
  T lo;
  T hi;
};
template <typename T>
__host__ __device__ inline bool bounds_overlap(
    NumericBounds<T> bounds, T lo, T hi, bool closed_lo = true, bool closed_hi = true) {
  if (!(bounds.lo <= bounds.hi)) return false;
  return (closed_lo ? bounds.hi >= lo : bounds.hi > lo) &&
         (closed_hi ? bounds.lo <= hi : bounds.lo < hi);
}

struct BridgeEmptyRows {
  const uint32_t* valid_slots{nullptr};
  const NumericBounds<float>* numeric_bounds{nullptr}; // [row, indexed column]
  uint32_t numeric_columns{0u};
  uint32_t enabled{0u};
  const uint8_t* return_slots{nullptr}; // [source parent, forward edge slot]
  uint32_t return_pruning{0u};
  uint32_t queue_compaction{0u}; // 0 row loop, 1 all predicates, 2 categorical only
};

// Only an exact current-generation visited hit authorizes removing a return.
// A missing or duplicated reverse edge can retain extra work safely.
__host__ __device__ inline uint32_t exclude_visited_return(
    uint32_t possible, uint32_t return_slot, bool parent_visited) {
  return parent_visited && return_slot < 32u
      ? possible & ~(1u << return_slot) : possible;
}

// Overlap retains every slot. Original FP32 values remain authoritative.
// Future exact operators can use unsupported_summary() without a new index.
__host__ __device__ inline uint32_t bridge_numeric_clause_mask(
    const BridgeEmptyRows& summary, uint32_t row, const DnfClause& clause, uint32_t valid) {
  for (uint32_t i = 0u; i < clause.num_range_clauses; ++i) {
    const uint32_t column = clause.range_col_idx[i];
    if (summary.numeric_bounds == nullptr || column >= summary.numeric_columns) continue;
    const auto bounds = summary.numeric_bounds[static_cast<size_t>(row) * summary.numeric_columns + column];
    if (!bounds_overlap(bounds, clause.range_lo[i], clause.range_hi[i])) return 0u;
  }
  return valid;
}

// Each thread evaluates one bridge. Clause slots were resolved once per query.
// Match the warp evaluator's conservative treatment of unindexed attributes.
__host__ __device__ inline uint32_t eval_bridge_empty_row(
    const BridgeEmptyRows& summary, uint32_t row, const uint32_t* words,
    const uint32_t* slots, const QueryPredicateDesc& predicate,
    uint32_t row_stride, uint32_t attribute_stride) {
  const bool categorical_clause = predicate.num_clauses == 1u &&
      predicate.clauses[0].num_range_clauses == 0u;
  const uint32_t valid = categorical_clause || summary.valid_slots == nullptr
      ? 0xffffffffu : load_u32_ro(summary.valid_slots + row);
  uint32_t result = 0u;
  for (uint32_t ci = 0u; ci < predicate.num_clauses; ++ci) {
    const auto& clause = predicate.clauses[ci];
    const bool use_or = predicate.num_clauses == 1u &&
        predicate.legacy_or_mode != 0u && clause.num_cat_attrs != 0u;
    uint32_t mask = use_or ? 0u : valid;
    for (uint32_t ai = 0u; ai < clause.num_cat_attrs; ++ai) {
      const uint32_t slot = slots[ci * kMaxClauseCats + ai];
      const uint32_t bits = slot == 0xffffffffu || words == nullptr ? valid :
          load_u32_ro(words + static_cast<size_t>(row) * row_stride +
                      static_cast<size_t>(slot) * attribute_stride);
      mask = use_or ? mask | bits : mask & bits;
    }
    if (mask != 0u) result |= mask & bridge_numeric_clause_mask(summary, row, clause, valid);
  }
  return result & valid;
}

__device__ __forceinline__ uint32_t eval_bridge_empty_row_warp(
    const BridgeEmptyRows& summary, uint32_t row, const uint32_t* words,
    const uint32_t* slots, const QueryPredicateDesc& predicate,
    uint32_t row_stride, uint32_t attribute_stride) {
  const uint32_t lane = threadIdx.x & 31u;
#if NAVIX_BRIDGE_RETURN_PRUNING
  // Categorical masks already exclude invalid destinations when indexed.
  // Unindexed all-one words remain conservative, including partial rows.
  if (predicate.num_clauses == 1u && predicate.clauses[0].num_range_clauses == 0u) {
    return eval_bridge_position_mask_warp(
        words == nullptr ? nullptr : words + static_cast<size_t>(row) * row_stride,
        slots, predicate, 32u, attribute_stride);
  }
#endif
  uint32_t valid = 0xffffffffu;
  if (lane == 0u && summary.valid_slots != nullptr) valid = __ldg(summary.valid_slots + row);
  valid = __shfl_sync(0xffffffffu, valid, 0u);
  uint32_t result = 0u;
  for (uint32_t ci = 0u; ci < predicate.num_clauses; ++ci) {
    const auto& clause = predicate.clauses[ci];
    const bool use_or = predicate.num_clauses == 1u &&
                        predicate.legacy_or_mode != 0u && clause.num_cat_attrs != 0u;
    uint32_t mask = use_or ? 0u : valid;
    if (lane < clause.num_cat_attrs) {
      const uint32_t slot = slots[ci * kMaxClauseCats + lane];
      mask = (slot == 0xffffffffu || words == nullptr) ? valid :
          __ldg(words + static_cast<size_t>(row) * row_stride +
                static_cast<size_t>(slot) * attribute_stride);
    }
    mask = use_or ? __reduce_or_sync(0xffffffffu, mask) : __reduce_and_sync(0xffffffffu, mask);
    uint32_t numeric = valid;
    if (lane == 0u && mask != 0u) numeric = bridge_numeric_clause_mask(summary, row, clause, valid);
    numeric = __shfl_sync(0xffffffffu, numeric, 0u);
    result |= mask & numeric;
  }
  return result & valid;
}

struct BridgeVisit {
  uint32_t bridge_id;
  uint32_t eligible_slots;
  uint32_t new_slots;
  uint32_t emitted_slots;
  uint32_t first_position;
  uint32_t flags; // 1 claimed, 2 adjacency prefetch issued, 4 consumed, 8 budget partial
  uint32_t consume_order;
  uint32_t edge_budget;
  uint32_t attempted_slots;
  uint32_t reserved;
};
static_assert(sizeof(BridgeVisit) == 40u);

// Separate sidecar preserves compatibility with existing 40-byte visit traces.
struct BridgeVisitOrigin {
  uint32_t source_parent;
  uint32_t visited_generation;
  uint32_t visited_slots;
  uint32_t traversed_slots;
};
static_assert(sizeof(BridgeVisitOrigin) == 16u);

struct BridgeVisitTrace {
  BridgeVisit* visits{nullptr};
  BridgeVisitOrigin* origins{nullptr};
  uint32_t* candidates_before{nullptr};
  uint32_t* candidates_after{nullptr};
  uint32_t iterations{0u};
};
} // namespace navix_generic
