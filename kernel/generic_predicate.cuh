#pragma once

#include <cstdint>

namespace navix_generic {

inline constexpr uint32_t kMaxDnfClauses = 4u;
inline constexpr uint32_t kMaxClauseCats = 8u;
inline constexpr uint32_t kMaxClauseRanges = 2u;

struct DnfClause {
  uint32_t cat_attr_ids[kMaxClauseCats];      // arbitrary attr IDs in [0, num_attrs), sorted rarest-first
  uint32_t range_col_idx[kMaxClauseRanges];
  float range_lo[kMaxClauseRanges];
  float range_hi[kMaxClauseRanges];
  uint32_t num_cat_attrs;
  uint32_t num_range_clauses;
  uint32_t q_bloom12_shifted;                 // bits [31:20] for 32-bit edge mode; 0 when bypassed
  uint32_t q_bloom32;                         // full 32-bit Bloom for 64-bit edge mode; 0 when bypassed
  uint64_t q_hop2_bloom64;                    // 64-bit 2-hop summary mask (exact if num_attrs<=64, else k=1 hash); 0 when bypassed
};

struct QueryPredicateDesc {
  DnfClause clauses[kMaxDnfClauses];
  uint32_t num_clauses;     // 1..kMaxDnfClauses; OR across clauses, AND within each clause
  uint32_t legacy_or_mode;  // 1 if single-clause legacy --cat-mode or (>kMaxDnfClauses tags), else 0
};

struct GenericFilterData {
  const uint32_t* attr_bitplanes{nullptr};         // [num_attrs, words_per_attr] 1-bit inverted bitplanes
  const float* base_num_attrs{nullptr};            // SoA: [num_num_cols, n_base]
  const QueryPredicateDesc* query_preds{nullptr};  // [n_queries]
  const uint64_t* graph64{nullptr};                // optional [n_base * 32] (low32=id, high32=bloom32)
  const uint64_t* hop2_bloom64{nullptr};           // optional [n_base] 64-bit OR of 1-hop neighbors' tags
  const uint64_t* hop2_group_bloom64{nullptr};     // optional [n_base, 32 / hop2_group_size] summaries
  const uint64_t* hop2_group_row_bloom64{nullptr}; // optional [n_base] OR of the group summaries
  uint32_t hop2_group_size{0u};                     // 0 disables group summaries, otherwise 4, 8, or 16
  uint32_t hop2_group_shift{0u};                    // log2(hop2_group_size), precomputed for the CUDA hot path
  uint32_t n_base{0u};
  uint32_t num_attrs{0u};
  uint32_t words_per_attr{0u};                     // (n_base + 31u) / 32u
  uint32_t num_num_cols{0u};
  uint32_t use_edge64{0u};                         // 1 => read graph64 (32b ID + 32b Bloom)
  const uint32_t* seed_view_ids{nullptr};         // optional routing-row -> physical-row permutation
};

// Extract a tile from the ordinary attribute bitplanes, including tiles that
// start between words. The caller masks the final partial tile.
__host__ __device__ __forceinline__ uint32_t contiguous_attr_mask(
    const uint32_t* planes, uint32_t words_per_attr, uint32_t attr,
    uint32_t first_row, uint32_t count) {
  const uint32_t word = first_row >> 5u;
  const uint32_t shift = first_row & 31u;
  const size_t offset = static_cast<size_t>(attr) * words_per_attr + word;
#ifdef __CUDA_ARCH__
  uint32_t result = __ldg(planes + offset) >> shift;
  if (shift != 0u && shift + count > 32u) {
    result |= __ldg(planes + offset + 1u) << (32u - shift);
  }
#else
  uint32_t result = planes[offset] >> shift;
  if (shift != 0u && shift + count > 32u) result |= planes[offset + 1u] << (32u - shift);
#endif
  return result & (count == 32u ? 0xffffffffu : ((1u << count) - 1u));
}

__host__ __device__ __forceinline__ uint32_t hash_u32_mix(uint32_t x) {
  x ^= 0x9E3779B9u;
  x ^= x >> 16u;
  x *= 0x85EBCA6Bu;
  x ^= x >> 13u;
  x *= 0xC2B2AE35u;
  x ^= x >> 16u;
  return x;
}

// Universal 12-bit Bloom signature for 32-bit edge mode (N <= 1M).
__host__ __device__ __forceinline__ uint32_t generic_attr_bloom12(
    uint32_t attr_id, uint32_t bloom_k = 2u) {
  const uint32_t x = hash_u32_mix(attr_id);
  const uint32_t b1 = x % 12u;
  if (bloom_k <= 1u) {
    return 1u << b1;
  }
  const uint32_t b2 = (b1 + 1u + ((x >> 8u) % 11u)) % 12u;
  return (1u << b1) | (1u << b2);
}

// Universal 32-bit Bloom signature for 64-bit edge mode (scales up to 4B vectors).
__host__ __device__ __forceinline__ uint32_t generic_attr_bloom32(
    uint32_t attr_id, uint32_t bloom_k = 3u) {
  const uint32_t x = hash_u32_mix(attr_id);
  const uint32_t b1 = x & 31u;
  if (bloom_k <= 1u) {
    return 1u << b1;
  }
  const uint32_t b2 = (b1 + 1u + ((x >> 5u) % 31u)) & 31u;
  uint32_t m = (1u << b1) | (1u << b2);
  if (bloom_k >= 3u) {
    const uint32_t b3 = (b2 + 1u + ((x >> 13u) % 31u)) & 31u;
    m |= (1u << b3);
  }
  return m;
}

// 64-bit 2-hop bridge summary bit: exact when num_attrs <= 64, k=1 hash when num_attrs > 64.
__host__ __device__ __forceinline__ uint64_t generic_attr_hop2_bit64(
    uint32_t attr_id, uint32_t num_attrs) {
  if (num_attrs <= 64u) {
    return 1ull << (attr_id & 63u);
  }
  return 1ull << (hash_u32_mix(attr_id) & 63u);
}

// Returns true if bridge node b could possibly have >=1 matching 2-hop neighbor (0% false negatives).
__host__ __device__ __forceinline__ bool eval_dnf_hop2_bloom64(
    uint64_t b_hop2, const QueryPredicateDesc& pred) {
  if (pred.legacy_or_mode != 0u) {
    return true;
  }
  const uint32_t nc = pred.num_clauses;
  for (uint32_t k = 0u; k < nc; ++k) {
    const uint64_t qm = pred.clauses[k].q_hop2_bloom64;
    if (qm == 0ull || ((b_hop2 & qm) == qm)) {
      return true;
    }
  }
  return false;
}

// Conservative tile summary for categorical filters. Numeric ranges are not
// summarized here, so a range-bearing clause remains possible whenever its
// categorical part is possible. Bloom collisions can add work but cannot drop
// a matching row.
__host__ __device__ __forceinline__ bool eval_generic_tile_may_match(
    uint64_t tile_attrs,
    const QueryPredicateDesc& pred,
    uint32_t num_attrs) {
  for (uint32_t clause_idx = 0u; clause_idx < pred.num_clauses; ++clause_idx) {
    const DnfClause& clause = pred.clauses[clause_idx];
    if (clause.num_cat_attrs == 0u) return true;
    uint64_t required = 0ull;
    for (uint32_t attr_idx = 0u; attr_idx < clause.num_cat_attrs; ++attr_idx) {
      required |= generic_attr_hop2_bit64(clause.cat_attr_ids[attr_idx], num_attrs);
    }
    if (pred.legacy_or_mode != 0u) {
      if ((tile_attrs & required) != 0ull) return true;
    } else if ((tile_attrs & required) == required) {
      return true;
    }
  }
  return false;
}

__host__ __device__ __forceinline__ uint32_t load_u32_ro(const uint32_t* ptr) {
#ifdef __CUDA_ARCH__
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

__host__ __device__ __forceinline__ float load_f32_ro(const float* ptr) {
#ifdef __CUDA_ARCH__
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

// DNF Bloom pre-filter check for 32-bit edge mode (0% false negatives).
__host__ __device__ __forceinline__ bool eval_dnf_bloom12(
    uint32_t raw_edge, const QueryPredicateDesc& pred) {
  if (pred.legacy_or_mode != 0u) return true;
  const uint32_t nc = pred.num_clauses;
  if (nc == 1u) {
    const uint32_t qm = pred.clauses[0].q_bloom12_shifted;
    return (raw_edge & qm) == qm;
  }
  for (uint32_t k = 0u; k < nc; ++k) {
    const uint32_t qm = pred.clauses[k].q_bloom12_shifted;
    if ((raw_edge & qm) == qm) return true;
  }
  return false;
}

// DNF Bloom pre-filter check for 64-bit edge mode (0% false negatives).
__host__ __device__ __forceinline__ bool eval_dnf_bloom32(
    uint32_t edge_bloom32, const QueryPredicateDesc& pred) {
  if (pred.legacy_or_mode != 0u) return true;
  const uint32_t nc = pred.num_clauses;
  if (nc == 1u) {
    const uint32_t qm = pred.clauses[0].q_bloom32;
    return (edge_bloom32 & qm) == qm;
  }
  for (uint32_t k = 0u; k < nc; ++k) {
    const uint32_t qm = pred.clauses[k].q_bloom32;
    if ((edge_bloom32 & qm) == qm) return true;
  }
  return false;
}

__host__ __device__ __forceinline__ bool eval_clause_ranges(
    const DnfClause& cl,
    uint32_t id,
    uint32_t n_base,
    const float* __restrict__ base_num_attrs) {
  const uint32_t n_rng = cl.num_range_clauses;
  for (uint32_t r = 0u; r < n_rng; ++r) {
    const size_t idx = static_cast<size_t>(cl.range_col_idx[r]) * n_base + id;
    const float v = load_f32_ro(&base_num_attrs[idx]);
    if (!(v >= cl.range_lo[r] && v <= cl.range_hi[r])) {
      return false;
    }
  }
  return true;
}

__host__ __device__ __forceinline__ bool eval_single_clause(
    const DnfClause& cl,
    uint32_t id,
    uint32_t n_base,
    uint32_t words_per_attr,
    const uint32_t* __restrict__ attr_bitplanes,
    const float* __restrict__ base_num_attrs,
    bool or_within_clause) {
  const uint32_t n_cat = cl.num_cat_attrs;
  if (n_cat > 0u) {
    const uint32_t w_off = id >> 5u;
    const uint32_t bit_mask = 1u << (id & 31u);
    if (!or_within_clause) {
      for (uint32_t c = 0u; c < n_cat; ++c) {
        const size_t idx = static_cast<size_t>(cl.cat_attr_ids[c]) * words_per_attr + w_off;
        if ((load_u32_ro(&attr_bitplanes[idx]) & bit_mask) == 0u) {
          return false;
        }
      }
    } else {
      bool any_hit = false;
      for (uint32_t c = 0u; c < n_cat; ++c) {
        const size_t idx = static_cast<size_t>(cl.cat_attr_ids[c]) * words_per_attr + w_off;
        if ((load_u32_ro(&attr_bitplanes[idx]) & bit_mask) != 0u) {
          any_hit = true;
          break;
        }
      }
      if (!any_hit) return false;
    }
  }
  return eval_clause_ranges(cl, id, n_base, base_num_attrs);
}

__host__ __device__ __forceinline__ bool eval_generic_predicate(
    const QueryPredicateDesc& pred,
    uint32_t id,
    uint32_t n_base,
    uint32_t words_per_attr,
    const uint32_t* __restrict__ attr_bitplanes,
    const float* __restrict__ base_num_attrs) {
  const uint32_t nc = pred.num_clauses;
  if (nc == 1u) {
    return eval_single_clause(
        pred.clauses[0], id, n_base, words_per_attr, attr_bitplanes, base_num_attrs,
        pred.legacy_or_mode != 0u);
  }
  for (uint32_t k = 0u; k < nc; ++k) {
    if (eval_single_clause(
            pred.clauses[k], id, n_base, words_per_attr, attr_bitplanes, base_num_attrs, false)) {
      return true;
    }
  }
  return false;
}

// Fast-path Stage-D helper when clauses[0].cat_attr_ids[0] was prefetched (for num_clauses == 1).
__device__ __forceinline__ bool eval_generic_predicate_prefetched(
    const QueryPredicateDesc& pred,
    uint32_t id,
    uint32_t n_base,
    uint32_t words_per_attr,
    uint32_t prefetched_attr0_word,
    const uint32_t* __restrict__ attr_bitplanes,
    const float* __restrict__ base_num_attrs) {
  if (pred.num_clauses > 1u) {
    return eval_generic_predicate(pred, id, n_base, words_per_attr, attr_bitplanes, base_num_attrs);
  }
  const DnfClause& cl = pred.clauses[0];
  const uint32_t n_cat = cl.num_cat_attrs;
  if (n_cat > 0u) {
    const uint32_t bit_mask = 1u << (id & 31u);
    const bool hit0 = (prefetched_attr0_word & bit_mask) != 0u;
    if (pred.legacy_or_mode == 0u) {
      if (!hit0) return false;
      if (n_cat > 1u) {
        const uint32_t w_off = id >> 5u;
        for (uint32_t c = 1u; c < n_cat; ++c) {
          const size_t idx = static_cast<size_t>(cl.cat_attr_ids[c]) * words_per_attr + w_off;
          if ((__ldg(&attr_bitplanes[idx]) & bit_mask) == 0u) return false;
        }
      }
    } else {
      bool any_hit = hit0;
      if (!any_hit && n_cat > 1u) {
        const uint32_t w_off = id >> 5u;
        for (uint32_t c = 1u; c < n_cat; ++c) {
          const size_t idx = static_cast<size_t>(cl.cat_attr_ids[c]) * words_per_attr + w_off;
          if ((__ldg(&attr_bitplanes[idx]) & bit_mask) != 0u) {
            any_hit = true;
            break;
          }
        }
      }
      if (!any_hit) return false;
    }
  }
  return eval_clause_ranges(cl, id, n_base, base_num_attrs);
}

}  // namespace navix_generic
