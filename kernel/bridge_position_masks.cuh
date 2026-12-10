#pragma once

#include <cstddef>
#include "generic_predicate.cuh"

namespace navix_generic {

// One word per indexed attribute and graph row. Bits denote edge positions.
// Unindexed attributes contribute all bits, preserving conservative pruning.
struct BridgePositionMasks {
  const uint32_t* words{nullptr};
  const uint32_t* attribute_slots{nullptr};
  uint32_t num_slots{0u};
  uint32_t mode{0u};  // 0 disabled, 1 all predicates, 2 categorical conjunctions
  uint32_t attribute_major{0u};
};

__host__ __device__ __forceinline__ uint32_t bridge_budget_mask(uint32_t budget) {
  return budget >= 32u ? 0xffffffffu : ((1u << budget) - 1u);
}

// Numeric conditions retain the ordinary exact row evaluator. A missing mask
// can increase work but cannot remove a true match, including inside an OR.
__host__ __device__ __forceinline__ uint32_t eval_bridge_position_mask(
    const uint32_t* row_words, const uint32_t* slots,
    const QueryPredicateDesc& predicate, uint32_t budget, uint32_t attribute_stride = 1u) {
  uint32_t result = 0u;
  for (uint32_t ci = 0u; ci < predicate.num_clauses; ++ci) {
    const auto& clause = predicate.clauses[ci];
    const bool use_or = predicate.num_clauses == 1u && predicate.legacy_or_mode != 0u && clause.num_cat_attrs != 0u;
    uint32_t mask = use_or ? 0u : 0xffffffffu;
    for (uint32_t ai = 0u; ai < clause.num_cat_attrs; ++ai) {
      const uint32_t slot = slots[clause.cat_attr_ids[ai]];
      const uint32_t bits = slot == 0xffffffffu ? 0xffffffffu :
          load_u32_ro(row_words + static_cast<size_t>(slot) * attribute_stride);
      if (use_or) mask |= bits;
      else mask &= bits;
    }
    result |= mask;
  }
  return result & bridge_budget_mask(budget);
}

#ifdef __CUDACC__
// Fetch the clause's attributes concurrently. The selected graph positions
// retain their original lane numbers and therefore their compaction order.
__device__ __forceinline__ uint32_t eval_bridge_position_mask_warp(
    const uint32_t* row_words, const uint32_t* clause_slots,
    const QueryPredicateDesc& predicate, uint32_t budget, uint32_t attribute_stride = 1u) {
  const uint32_t lane = threadIdx.x & 31u;
  if (predicate.num_clauses == 1u && predicate.clauses[0].num_cat_attrs <= 2u) {
    const uint32_t count = predicate.clauses[0].num_cat_attrs;
    uint32_t bits = 0xffffffffu;
    if (lane < count) {
      const uint32_t slot = clause_slots[lane];
      if (slot != 0xffffffffu) bits = __ldg(row_words + static_cast<size_t>(slot) * attribute_stride);
    }
    uint32_t mask = __shfl_sync(0xffffffffu, bits, 0u);
    if (count == 2u) {
      const uint32_t second = __shfl_sync(0xffffffffu, bits, 1u);
      mask = predicate.legacy_or_mode != 0u ? mask | second : mask & second;
    }
    return mask & bridge_budget_mask(budget);
  }
  uint32_t result = 0u;
  for (uint32_t ci = 0u; ci < predicate.num_clauses; ++ci) {
    const auto& clause = predicate.clauses[ci];
    const bool use_or = predicate.num_clauses == 1u && predicate.legacy_or_mode != 0u && clause.num_cat_attrs != 0u;
    uint32_t mask = use_or ? 0u : 0xffffffffu;
    if (lane < clause.num_cat_attrs) {
      const uint32_t slot = clause_slots[ci * kMaxClauseCats + lane];
      mask = slot == 0xffffffffu ? 0xffffffffu :
          __ldg(row_words + static_cast<size_t>(slot) * attribute_stride);
    }
    result |= use_or ? __reduce_or_sync(0xffffffffu, mask)
                     : __reduce_and_sync(0xffffffffu, mask);
  }
  return result & bridge_budget_mask(budget);
}
#endif

}  // namespace navix_generic
