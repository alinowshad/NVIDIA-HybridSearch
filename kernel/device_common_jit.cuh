#include "generic_predicate.cuh"
#include "stage_profiler.cuh"
#include "bridge_empty_rows.cuh"
#if NAVIX_BRIDGE_QUEUE_COMPACTION
#include "bridge_queue_compaction.cuh"
#endif
#ifndef NAVIX_BRIDGE_POSITION_MASKS
#define NAVIX_BRIDGE_POSITION_MASKS 0
#endif
#ifndef NAVIX_REGION_LOCAL_LOOKUP
#define NAVIX_REGION_LOCAL_LOOKUP 0
#endif
#ifndef NAVIX_REGION_PARALLEL_COMPACTION
#define NAVIX_REGION_PARALLEL_COMPACTION 0
#endif
namespace {
__shared__ uint32_t s_expanded_bridges[512];
__shared__ uint32_t s_bridge_queue[128];
#if NAVIX_BRIDGE_RETURN_PRUNING
__shared__ uint8_t s_bridge_return_slots[128];
__shared__ uint8_t s_bridge_parent_visited[128];
#endif
#if NAVIX_BRIDGE_QUEUE_COMPACTION
__shared__ uint32_t s_bridge_compaction_counts[32];
__shared__ uint32_t s_bridge_compaction_active;
#endif
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
__shared__ uint32_t s_bridge_parent[128];
#endif
#if NAVIX_REGION_LOCAL_LOOKUP
// Sparse per-query cursors avoid reserving shared memory for every region.
// Each word stores region_id in the low bits and packed (tile << 5 | lane)
// state in the high bits. Unseen regions beyond this table fall back to graph search.
__shared__ unsigned long long s_region_state[128];
__shared__ uint32_t s_region_scan_seen[256];
__shared__ uint32_t s_region_scan_ids[32];
__shared__ uint32_t s_region_scan_state_slots[32];
__shared__ uint32_t s_region_scan_hits[32];
#endif
#if NAVIX_BRIDGE_VISIT_TRACE
__shared__ uint32_t s_bridge_trace_order;
__shared__ navix_generic::BridgeVisitTrace s_bridge_trace;
#endif
__shared__ uint32_t s_num_bridges;
__shared__ uint32_t s_next_bridge;
__shared__ navix_generic::QueryPredicateDesc s_generic_pred;
__shared__ const uint32_t* s_attr_bitplanes;
__shared__ const float* s_base_num_attrs;
__shared__ const uint64_t* s_graph64;
__shared__ const uint64_t* s_hop2_bloom64;
__shared__ const uint64_t* s_hop2_group_bloom64;
__shared__ const uint64_t* s_hop2_group_row_bloom64;
__shared__ uint32_t s_hop2_group_size;
__shared__ uint32_t s_hop2_group_shift;
#if NAVIX_BRIDGE_POSITION_MASKS
__shared__ const uint32_t* s_bridge_mask_words;
__shared__ uint32_t s_bridge_mask_stride;
__shared__ uint32_t s_bridge_mask_row_stride;
__shared__ uint32_t s_bridge_mask_exact;
__shared__ uint32_t s_bridge_mask_slots[32];
__shared__ uint32_t s_bridge_mask_words_per_row;
#if NAVIX_BRIDGE_EMPTY_ONLY
__shared__ navix_generic::BridgeEmptyRows s_bridge_empty_rows;
#endif
#endif
__shared__ uint32_t s_generic_n_base;
__shared__ uint32_t s_generic_words_per_attr;
__shared__ uint32_t s_use_generic_filter;
__shared__ uint32_t s_use_edge64;
#if NAVIX_HOIST_TAG_BASE
__shared__ const uint32_t* s_query_tag_bitset;
#endif
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
__shared__ uint32_t s_query_sig_mask;
__shared__ uint32_t s_sig_mode_flags;
#endif
#if NAVIX_TOP_M_CUTOFF
__shared__ uint32_t s_packed_parent_edge_caps;
__shared__ uint32_t s_deficit_scale;
__shared__ uint32_t s_emit_cap;
__shared__ uint32_t s_packed_parent_fanout;
__shared__ uint32_t s_ordered_bridge_queue;
__shared__ uint32_t s_warp_bridge_counts[4];
#endif
#if NAVIX_ADAPTIVE_BUDGET
__shared__ uint32_t s_emit_early;
__shared__ uint32_t s_emit_late;
__shared__ uint32_t s_budget_early;
__shared__ uint32_t s_budget_late;
__shared__ uint32_t s_iter_split;
__shared__ uint32_t s_rank_split;
__shared__ uint32_t s_hard_wave_clamp;
__shared__ uint32_t s_navix_iter;
__shared__ uint32_t s_cur_emit_cap;
__shared__ uint32_t s_cur_two_hop_budget;
#endif
#if NAVIX_PHASE_H
__shared__ uint32_t s_seed_pickup;
__shared__ uint32_t s_seed_tag_probes;
__shared__ uint32_t s_all_seeds_valid;
__shared__ uint32_t s_visited_gen_tag;
#endif
}
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../neighbors_device_intrinsics.cuh"
#include "../hashmap.hpp"
#include "cagra_filter_payload.cuh"
#include "extern_device_functions.cuh"

#include <cuvs/distance/distance.hpp>
#include <raft/core/operators.hpp>
#include <raft/util/integer_utils.hpp>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::device {

using cuvs::neighbors::detail::sample_filter;

#if NAVIX_PROFILE_STAGES
RAFT_DEVICE_INLINE_FUNCTION void navix_profile_bridge_row_loaded(
    uint32_t adjacency_entries, uint32_t bytes_per_entry)
{
  if ((threadIdx.x & 31u) == 0u) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsLoaded], 1ULL);
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeAdjacencyEntriesLoaded],
              static_cast<unsigned long long>(adjacency_entries));
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeGraphBytesLoaded],
              static_cast<unsigned long long>(adjacency_entries) * bytes_per_entry);
  }
}
#endif

#if NAVIX_REGION_LOCAL_LOOKUP
// Every mask bit denotes one member row. Intersections therefore reject
// conjunctions whose attributes occur on different members of the same tile.
RAFT_DEVICE_INLINE_FUNCTION uint32_t navix_region_tile_mask(
    const cuvs::neighbors::detail::FilterContext* ctx, uint32_t tile,
    uint32_t begin, uint32_t count, uint32_t row_id)
{
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t valid = count == 32u ? 0xffffffffu : ((1u << count) - 1u);
  uint32_t result = 0u;
  for (uint32_t clause_idx = 0u; clause_idx < s_generic_pred.num_clauses; ++clause_idx) {
    const auto& clause = s_generic_pred.clauses[clause_idx];
    uint32_t mask = valid;
    if (lane == 0u) {
      const bool use_or = s_generic_pred.legacy_or_mode != 0u;
      if (use_or && clause.num_cat_attrs != 0u) mask = 0u;
      for (uint32_t attr_idx = 0u; attr_idx < clause.num_cat_attrs; ++attr_idx) {
        const uint32_t attr = clause.cat_attr_ids[attr_idx];
        const uint32_t bits = ctx->region_members_contiguous != 0u
            ? navix_generic::contiguous_attr_mask(s_attr_bitplanes,
                s_generic_words_per_attr, attr, begin, count)
            : __ldg(&ctx->region_tile_bitplanes[static_cast<size_t>(attr) * ctx->region_tile_count + tile]);
        if (use_or) mask |= bits;
        else mask &= bits;
#if NAVIX_PROFILE_STAGES
        atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalDirectoryBytes],
            ctx->region_members_contiguous != 0u && (begin & 31u) + count > 32u ? 8ULL : 4ULL);
#endif
        if (!use_or && mask == 0u) break;
      }
    }
    mask = __shfl_sync(0xffffffffu, mask, 0u) & valid;
    if (clause.num_range_clauses != 0u) {
      const bool match = ((mask >> lane) & 1u) != 0u &&
          navix_generic::eval_clause_ranges(clause, row_id, s_generic_n_base, s_base_num_attrs);
      mask = __ballot_sync(0xffffffffu, match);
    }
    result |= mask;
  }
  return result;
}

RAFT_DEVICE_INLINE_FUNCTION uint32_t navix_region_state_slot(
    uint32_t region_id, uint32_t* cursor_state)
{
  constexpr uint32_t kRegionStateMask = 127u;
  constexpr unsigned long long kEmptyRegionState = 0xFFFFFFFFFFFFFFFFULL;
  const uint32_t start = (region_id * 2654435761u) & kRegionStateMask;
  for (uint32_t probe = 0u; probe < 128u; ++probe) {
    const uint32_t slot = (start + probe) & kRegionStateMask;
    const unsigned long long old = atomicCAS(
        &s_region_state[slot], kEmptyRegionState, static_cast<unsigned long long>(region_id));
    if (old == kEmptyRegionState) {
#if NAVIX_PROFILE_STAGES
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalUniqueRegions], 1ULL);
#endif
      *cursor_state = 0u;
      return slot;
    }
    if (static_cast<uint32_t>(old) == region_id) {
      *cursor_state = static_cast<uint32_t>(old >> 32u);
      return slot;
    }
  }
  return 0xFFFFFFFFu;
}

RAFT_DEVICE_INLINE_FUNCTION void navix_store_region_cursor(
    uint32_t state_slot, uint32_t region_id, uint32_t cursor_state)
{
  atomicExch(&s_region_state[state_slot],
             (static_cast<unsigned long long>(cursor_state) << 32u) | region_id);
}
#endif

#if NAVIX_HOIST_TAG_BASE
RAFT_DEVICE_INLINE_FUNCTION bool navix_check_hoisted_tag(
  uint32_t id, const uint32_t* __restrict__ query_tag_bitset)
{
  if (s_use_generic_filter != 0u) {
    return navix_generic::eval_generic_predicate(
      s_generic_pred, id, s_generic_n_base, s_generic_words_per_attr, s_attr_bitplanes, s_base_num_attrs);
  }
  const uint32_t word = __ldg(&query_tag_bitset[id >> 5]);
  return ((word >> (id & 31u)) & 1u) != 0u;
}
#endif

#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
RAFT_DEVICE_INLINE_FUNCTION uint32_t navix_unpack_edge_id(uint32_t raw_edge)
{
  return (s_use_generic_filter != 0u && (s_use_edge64 != 0u || s_generic_n_base > 0x100000u))
           ? raw_edge
           : (raw_edge & 0xFFFFFu);
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_sig_match(
  uint32_t raw_edge, uint32_t q_sig_mask, uint32_t sig_flags)
{
  if (s_use_generic_filter != 0u) {
    return navix_generic::eval_dnf_bloom12(raw_edge, s_generic_pred);
  }
  return (sig_flags & 1u) != 0u ? ((raw_edge & q_sig_mask) == q_sig_mask)
                                : ((raw_edge & q_sig_mask) != 0u);
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_packed_edge_valid(
  uint32_t raw_edge,
  uint32_t child_id,
  uint32_t q_sig_mask,
  uint32_t sig_flags,
  const uint32_t* __restrict__ q_tag_bitset)
{
  if (s_use_generic_filter != 0u) {
    if (!navix_generic::eval_dnf_bloom12(raw_edge, s_generic_pred)) { return false; }
    const uint32_t word0 = (q_tag_bitset != nullptr) ? __ldg(&q_tag_bitset[child_id >> 5u]) : 0u;
    return navix_generic::eval_generic_predicate_prefetched(
      s_generic_pred, child_id, s_generic_n_base, s_generic_words_per_attr, word0, s_attr_bitplanes, s_base_num_attrs);
  }
  if (!navix_sig_match(raw_edge, q_sig_mask, sig_flags)) { return false; }
  if ((sig_flags & 2u) != 0u) { return true; }
  const uint32_t word = __ldg(&q_tag_bitset[child_id >> 5]);
  return ((word >> (child_id & 31u)) & 1u) != 0u;
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_edge64_valid(
  uint32_t edge_bloom32,
  uint32_t child_id,
  const uint32_t* __restrict__ q_tag_bitset)
{
  if (!navix_generic::eval_dnf_bloom32(edge_bloom32, s_generic_pred)) { return false; }
  const uint32_t word0 = (q_tag_bitset != nullptr) ? __ldg(&q_tag_bitset[child_id >> 5u]) : 0u;
  return navix_generic::eval_generic_predicate_prefetched(
    s_generic_pred, child_id, s_generic_n_base, s_generic_words_per_attr, word0, s_attr_bitplanes, s_base_num_attrs);
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_prefetched_edge_valid(
  bool room,
  bool cur_sig_ok,
  uint32_t cur_tag_word,
  uint32_t child_id,
  uint32_t sig_flags)
{
  if (!room || !cur_sig_ok) { return false; }
#if NAVIX_BRIDGE_POSITION_MASKS
  if (s_bridge_mask_exact != 0u) return true;
#endif
  if (s_use_generic_filter != 0u) {
    return navix_generic::eval_generic_predicate_prefetched(
      s_generic_pred, child_id, s_generic_n_base, s_generic_words_per_attr, cur_tag_word, s_attr_bitplanes, s_base_num_attrs);
  }
  if ((sig_flags & 2u) != 0u) { return true; }
  return ((cur_tag_word >> (child_id & 31u)) & 1u) != 0u;
}
#endif

// Helper to check if DescriptorT has kPqBits (VPQ descriptor)
template <typename T>
struct has_kpq_bits {
  template <typename U>
  static auto test(int) -> decltype(U::kPqBits, std::true_type{});
  template <typename>
  static std::false_type test(...);
  static constexpr bool value = decltype(test<T>(0))::value;
};

template <typename T>
inline constexpr bool has_kpq_bits_v = has_kpq_bits<T>::value;

// JIT version of compute_distance_to_random_nodes - uses const dataset_descriptor_base_t* (smem)
// Shared between single_cta and multi_cta JIT kernels
template <typename IndexT, typename DistanceT, typename DataT>
RAFT_DEVICE_INLINE_FUNCTION void compute_distance_to_random_nodes_jit(
  IndexT* __restrict__ result_indices_ptr,       // [num_pickup]
  DistanceT* __restrict__ result_distances_ptr,  // [num_pickup]
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const uint32_t num_pickup,
  const uint32_t num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* __restrict__ seed_ptr,  // [num_seeds]
  const uint32_t num_seeds,
  IndexT* __restrict__ visited_hash_ptr,
  const uint32_t visited_hash_bitlen,
  IndexT* __restrict__ traversed_hash_ptr,
  const uint32_t traversed_hash_bitlen,
  const uint32_t block_id   = 0,
  const uint32_t num_blocks = 1,
  const IndexT graph_size   = 0)
{
  uint32_t team_size_bits = smem_desc->team_size_bitshift_from_smem();
  IndexT dataset_size     = smem_desc->size;
  const auto args_load    = smem_desc->args.load();

#if NAVIX_PHASE_H
  const uint32_t eff_pickup = (s_seed_pickup > 0u && s_seed_pickup < num_pickup) ? s_seed_pickup : num_pickup;
  for (uint32_t k = eff_pickup + threadIdx.x; k < num_pickup; k += blockDim.x) {
    result_distances_ptr[k] = raft::upper_bound<DistanceT>();
    result_indices_ptr[k]   = raft::upper_bound<IndexT>();
  }
  const auto max_i = raft::round_up_safe<uint32_t>(eff_pickup, device::warp_size >> team_size_bits);
#else
  const auto max_i = raft::round_up_safe<uint32_t>(num_pickup, device::warp_size >> team_size_bits);
#endif
  const IndexT seed_index_limit = graph_size > 0 ? graph_size : dataset_size;

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += (blockDim.x >> team_size_bits)) {
#if NAVIX_PHASE_H
    const bool valid_i = (i < eff_pickup);
#else
    const bool valid_i = (i < num_pickup);
#endif

    IndexT best_index_team_local    = raft::upper_bound<IndexT>();
    DistanceT best_norm2_team_local = raft::upper_bound<DistanceT>();
    for (uint32_t j = 0; j < num_distilation; j++) {
      IndexT seed_index = 0;
#if NAVIX_PHASE_H
      IndexT chosen_seed = 0;
      const unsigned lane_id = threadIdx.x & ((1u << team_size_bits) - 1u);
      if (valid_i && lane_id == 0) {
        const uint32_t gid = block_id + (num_blocks * (i + (num_pickup * j)));
        bool used_supplied = false;
        if (seed_ptr != nullptr && (gid < num_seeds)) {
          const IndexT supplied_cand = seed_ptr[gid];
          const bool supplied_unpacked =
            (s_use_generic_filter != 0u && s_generic_n_base > 0x100000u) ||
            ((static_cast<uint32_t>(supplied_cand) >> 20u) == 0u);
          const bool supplied_in_range = (supplied_cand < seed_index_limit);
          const bool can_check_seed = (s_use_generic_filter != 0u) || (s_query_tag_bitset != nullptr);
          const bool supplied_tag_ok =
            can_check_seed && supplied_unpacked && supplied_in_range &&
            navix_check_hoisted_tag(supplied_cand, s_query_tag_bitset);
          if (supplied_tag_ok) {
            chosen_seed = supplied_cand;
            used_supplied = true;
          }
        }
        if (!used_supplied) {
          if (s_seed_tag_probes > 0u && s_use_generic_filter != 0u) {
            bool found_valid_seed = false;
            uint64_t rng_state = gid ^ rand_xor_mask;
            for (uint32_t p = 0; p < s_seed_tag_probes; ++p) {
              rng_state = device::xorshift64(rng_state + p * 0x9E3779B97F4A7C15ULL);
              const IndexT cand = static_cast<IndexT>(rng_state % seed_index_limit);
              if (navix_generic::eval_generic_predicate(
                    s_generic_pred, cand, s_generic_n_base, s_generic_words_per_attr, s_attr_bitplanes, s_base_num_attrs)) {
                chosen_seed = cand;
                found_valid_seed = true;
                break;
              }
            }
            if (!found_valid_seed) {
              chosen_seed = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
              s_all_seeds_valid = 0u;
            }
          } else if (s_seed_tag_probes > 0u && s_query_tag_bitset != nullptr) {
            bool found_valid_seed = false;
            const uint32_t num_words = (seed_index_limit + 31u) >> 5u;
            uint64_t rng_state = gid ^ rand_xor_mask;
            for (uint32_t p = 0; p < s_seed_tag_probes; ++p) {
              rng_state = device::xorshift64(rng_state + p * 0x9E3779B97F4A7C15ULL);
              const uint32_t w_idx = static_cast<uint32_t>(rng_state % num_words);
              const uint32_t word = __ldg(&s_query_tag_bitset[w_idx]);
              if (word != 0u) {
                const uint32_t rot = static_cast<uint32_t>((rng_state >> 32) & 31u);
                const uint32_t rot_word = (word >> rot) | (word << ((32u - rot) & 31u));
                const uint32_t bit_off = static_cast<uint32_t>(__ffs(rot_word) - 1);
                const uint32_t bit = (rot + bit_off) & 31u;
                const IndexT cand = (w_idx << 5u) + bit;
                if (cand < seed_index_limit) {
                  chosen_seed = cand;
                  found_valid_seed = true;
                  break;
                }
              }
            }
            if (!found_valid_seed) {
              chosen_seed = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
              s_all_seeds_valid = 0u;
            }
          } else {
            chosen_seed = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
            s_all_seeds_valid = 0u;
          }
        }
      }
      const unsigned lead_lane = (threadIdx.x & 31u) & ~((1u << team_size_bits) - 1u);
      seed_index = __shfl_sync(0xffffffffu, chosen_seed, lead_lane);
#else
      if (valid_i) {
        const uint32_t gid = block_id + (num_blocks * (i + (num_pickup * j)));
        if (seed_ptr != nullptr && (gid < num_seeds)) {
          const IndexT supplied_cand = seed_ptr[gid];
          if (supplied_cand < seed_index_limit && ((static_cast<uint32_t>(supplied_cand) >> 20u) == 0u)) {
            seed_index = supplied_cand;
          } else {
            seed_index = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
          }
        } else {
          seed_index = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
        }
      }
#endif

      const auto norm2 = cuvs::neighbors::cagra::detail::compute_distance<DataT, IndexT, DistanceT>(
        args_load, seed_index, valid_i, team_size_bits);

      if (valid_i && (norm2 < best_norm2_team_local)) {
        best_norm2_team_local = norm2;
        best_index_team_local = seed_index;
      }
    }

    const unsigned lane_id = threadIdx.x & ((1u << team_size_bits) - 1u);
    if (valid_i && lane_id == 0) {
      if (best_index_team_local != raft::upper_bound<IndexT>()) {
#if NAVIX_GEN_VISITED_HASH
        if (hashmap::insert_gen(visited_hash_ptr, visited_hash_bitlen, best_index_team_local, s_visited_gen_tag) == 0) {
#else
        if (hashmap::insert(visited_hash_ptr, visited_hash_bitlen, best_index_team_local) == 0) {
#endif
          // Deactivate this entry as insertion into visited hash table has failed.
          best_norm2_team_local = raft::upper_bound<DistanceT>();
          best_index_team_local = raft::upper_bound<IndexT>();
        } else if ((traversed_hash_ptr != nullptr) &&
                   hashmap::search<IndexT, 1>(
                     traversed_hash_ptr, traversed_hash_bitlen, best_index_team_local)) {
          // Deactivate this entry as it has been already used by others.
          best_norm2_team_local = raft::upper_bound<DistanceT>();
          best_index_team_local = raft::upper_bound<IndexT>();
        }
      }
      result_distances_ptr[i] = best_norm2_team_local;
      result_indices_ptr[i]   = best_index_team_local;
    }
  }
}

// JIT version of compute_distance_to_child_nodes - uses const dataset_descriptor_base_t* (smem)
// Shared between single_cta and multi_cta JIT kernels
template <typename IndexT, typename DistanceT, typename DataT, int STATIC_RESULT_POSITION = 1>
RAFT_DEVICE_INLINE_FUNCTION void compute_distance_to_child_nodes_jit(
  IndexT* __restrict__ result_child_indices_ptr,
  DistanceT* __restrict__ result_child_distances_ptr,
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const IndexT* __restrict__ knn_graph,
  const uint32_t knn_k,
  IndexT* __restrict__ visited_hashmap_ptr,
  const uint32_t visited_hash_bitlen,
  IndexT* __restrict__ traversed_hashmap_ptr,
  const uint32_t traversed_hash_bitlen,
  const IndexT* __restrict__ parent_indices,
  const IndexT* __restrict__ internal_topk_list,
  const uint32_t search_width,
  int* __restrict__ result_position = nullptr,
  const int max_result_position     = 0)
{
  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  constexpr IndexT invalid_index    = ~static_cast<IndexT>(0);

  // Read child indices of parents from knn graph and check if the distance computation is
  // necessary.
  for (uint32_t i = threadIdx.x; i < knn_k * search_width; i += blockDim.x) {
    const IndexT smem_parent_id = parent_indices[i / knn_k];
    IndexT child_id             = invalid_index;
    if (smem_parent_id != invalid_index) {
      const auto parent_id = internal_topk_list[smem_parent_id] & ~index_msb_1_mask;
      child_id             = knn_graph[(i % knn_k) + (static_cast<int64_t>(knn_k) * parent_id)];
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
      if (child_id != invalid_index) {
        child_id = child_id & 0xFFFFFu;
      }
#endif
    }
    if (child_id != invalid_index) {
      if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, child_id) == 0) {
        child_id = invalid_index;
      } else if ((traversed_hashmap_ptr != nullptr) &&
                 hashmap::search<IndexT, 1>(
                   traversed_hashmap_ptr, traversed_hash_bitlen, child_id)) {
        child_id = invalid_index;
      }
    }
    if (STATIC_RESULT_POSITION) {
      result_child_indices_ptr[i] = child_id;
    } else if (child_id != invalid_index) {
      int j                       = atomicSub(result_position, 1) - 1;
      result_child_indices_ptr[j] = child_id;
    }
  }
  __syncthreads();

  // Same inline distance pattern as search_single_cta_jit.cuh / device helpers
  const auto team_size_bits = smem_desc->team_size_bitshift_from_smem();
  const auto num_k          = knn_k * search_width;
  const auto max_i          = raft::round_up_safe(num_k, device::warp_size >> team_size_bits);
  const auto args           = smem_desc->args.load();
  const bool lead_lane      = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;
  const uint32_t ofst       = STATIC_RESULT_POSITION ? 0 : result_position[0];

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += blockDim.x >> team_size_bits) {
    const auto j        = i + ofst;
    const bool valid_i  = STATIC_RESULT_POSITION ? (j < num_k) : (j < max_result_position);
    const auto child_id = valid_i ? result_child_indices_ptr[j] : invalid_index;

    const auto per_thread =
      (child_id != invalid_index)
        ? cuvs::neighbors::cagra::detail::compute_distance_per_thread<DataT, IndexT, DistanceT>(
            args, child_id)
        : (lead_lane ? raft::upper_bound<DistanceT>() : 0);
    const DistanceT child_dist = device::team_sum(per_thread, team_size_bits);
    __syncwarp();

    // Store the distance
    if (valid_i && lead_lane) { result_child_distances_ptr[j] = child_dist; }
  }
}

RAFT_DEVICE_INLINE_FUNCTION uint32_t navix_parent_fanout_cap(uint32_t parent_slot)
{
#if NAVIX_TOP_M_CUTOFF
  return (s_packed_parent_fanout >> ((parent_slot & 3u) * 8u)) & 0xFFu;
#else
  return 32u;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_bridge_row_may_match(uint32_t bridge_id)
{
  if (s_hop2_group_bloom64 == nullptr || s_hop2_group_row_bloom64 == nullptr ||
      s_hop2_group_size == 0u) {
    return true;
  }
  uint32_t row_may_match = 0u;
  if ((threadIdx.x & 31u) == 0u) {
    const uint64_t row_summary = __ldg(s_hop2_group_row_bloom64 + bridge_id);
    row_may_match = navix_generic::eval_dnf_hop2_bloom64(row_summary, s_generic_pred) ? 1u : 0u;
  }
  row_may_match = __shfl_sync(0xffffffffu, row_may_match, 0);
  return row_may_match != 0u;
}

RAFT_DEVICE_INLINE_FUNCTION bool navix_bridge_edge_group_may_match(
  uint32_t bridge_id, uint32_t edge_slot)
{
  if (s_hop2_group_bloom64 == nullptr || s_hop2_group_size == 0u) { return true; }
  const uint32_t group_id = edge_slot >> s_hop2_group_shift;
  const uint32_t group_mask = (1u << s_hop2_group_shift) - 1u;
  const uint32_t group_leader = edge_slot & ~group_mask;
  uint32_t group_may_match = 0u;
  if ((threadIdx.x & 31u) == group_leader) {
    const uint32_t groups_per_row = 32u >> s_hop2_group_shift;
    const size_t summary_offset = static_cast<size_t>(bridge_id) * groups_per_row + group_id;
    const uint64_t group_summary = __ldg(s_hop2_group_bloom64 + summary_offset);
    group_may_match = navix_generic::eval_dnf_hop2_bloom64(group_summary, s_generic_pred) ? 1u : 0u;
  }
  group_may_match = __shfl_sync(0xffffffffu, group_may_match, group_leader);
  return group_may_match != 0u;
}

#if NAVIX_BRIDGE_RETURN_PRUNING
template <typename IndexT>
RAFT_DEVICE_INLINE_FUNCTION uint8_t navix_queue_return_slot(
    uint32_t parent_slot, uint32_t edge_slot,
    const IndexT* parent_indices, const IndexT* internal_topk_list) {
  if (s_bridge_empty_rows.return_pruning == 0u || parent_slot >= 128u ||
      s_bridge_parent_visited[parent_slot] == 0u) return 255u;
  const IndexT parent_entry = parent_indices[parent_slot];
  const IndexT parent = internal_topk_list[parent_entry] &
      ~utils::gen_index_msb_1_mask<IndexT>::value;
  return __ldg(s_bridge_empty_rows.return_slots + static_cast<size_t>(parent) * 32u + edge_slot);
}
#endif

RAFT_DEVICE_INLINE_FUNCTION bool navix_bridge_edge_slot_enabled(
  uint32_t bridge_id, uint32_t edge_slot, uint32_t edge_budget,
  uint32_t visited_return_slot = 255u)
{
  const bool group_may_match = navix_bridge_edge_group_may_match(bridge_id, edge_slot);
#if NAVIX_BRIDGE_POSITION_MASKS
#if NAVIX_BRIDGE_EMPTY_ONLY
  if (s_bridge_empty_rows.enabled != 0u) {
#if NAVIX_BRIDGE_QUEUE_COMPACTION
    if (s_bridge_compaction_active != 0u || s_bridge_empty_rows.queue_compaction == 2u) {
      return edge_slot < edge_budget && group_may_match;
    }
#endif
    uint32_t mask = navix_generic::eval_bridge_empty_row_warp(
        s_bridge_empty_rows, bridge_id, s_bridge_mask_words, s_bridge_mask_slots,
        s_generic_pred, s_bridge_mask_row_stride, s_bridge_mask_stride);
#if NAVIX_BRIDGE_RETURN_PRUNING
    const uint32_t original_mask = mask;
    mask = navix_generic::exclude_visited_return(mask, visited_return_slot, true);
#if NAVIX_PROFILE_STAGES
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeReturnOnlyRejected],
          static_cast<unsigned long long>(original_mask != 0u && mask == 0u));
    }
#endif
#endif
#if NAVIX_PROFILE_STAGES
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsTested], 1ULL);
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsRejected],
                static_cast<unsigned long long>(mask == 0u));
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskWordsLoaded],
                static_cast<unsigned long long>(s_bridge_mask_words_per_row));
    }
#endif
    return mask != 0u && edge_slot < edge_budget && group_may_match;
  }
#else
  if (s_bridge_mask_words != nullptr) {
    const uint32_t mask = navix_generic::eval_bridge_position_mask_warp(
        s_bridge_mask_words + static_cast<size_t>(bridge_id) * s_bridge_mask_row_stride,
        s_bridge_mask_slots, s_generic_pred, edge_budget, s_bridge_mask_stride);
#if NAVIX_PROFILE_STAGES
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsTested], 1ULL);
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsRejected],
                static_cast<unsigned long long>(mask == 0u));
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskWordsLoaded],
                static_cast<unsigned long long>(s_bridge_mask_words_per_row));
    }
#endif
    return ((mask >> edge_slot) & 1u) != 0u && group_may_match;
  }
#endif
#endif
  return edge_slot < edge_budget && group_may_match;
}

// GPU-oriented NaviX traversal for the single-CTA path. The global CAGRA graph remains
// unchanged. First-hop IDs are staged separately from the CAGRA candidate buffer. This lets a
// sparse parent compact many predicate-valid two-hop nodes into its fixed graph-degree output
// range, rather than replacing every rejected bridge with only one grandchild.
template <typename IndexT, typename DistanceT, typename DataT, typename SourceIndexT>
RAFT_DEVICE_INLINE_FUNCTION void compute_distance_to_child_nodes_navix_jit(
  IndexT* __restrict__ result_child_indices_ptr,
  DistanceT* __restrict__ result_child_distances_ptr,
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const IndexT* __restrict__ knn_graph,
  const uint32_t knn_k,
  const IndexT graph_size,
  IndexT* __restrict__ visited_hashmap_ptr,
  const uint32_t visited_hash_bitlen,
  IndexT* __restrict__ traversed_hashmap_ptr,
  const uint32_t traversed_hash_bitlen,
  const IndexT* __restrict__ parent_indices,
  const IndexT* __restrict__ internal_topk_list,
  const uint32_t search_width,
  const SourceIndexT* __restrict__ source_indices_ptr,
  const uint32_t query_id,
  uint32_t* __restrict__ local_valid_counts,
  uint32_t* __restrict__ global_emit_count,
  IndexT* __restrict__ first_hop_indices,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  constexpr IndexT invalid_index    = ~static_cast<IndexT>(0);
  const uint32_t filter_query_id   = query_id + filter_payload.query_id_offset;
#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_bc_start = (threadIdx.x == 0) ? clock64() : 0ULL;
#endif

  auto to_source_index = [source_indices_ptr](IndexT x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };

#if NAVIX_HOIST_TAG_BASE
  const uint32_t* __restrict__ q_tag_bitset = s_query_tag_bitset;
#endif
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
  const uint32_t q_sig_mask = s_query_sig_mask;
#endif

  const uint32_t num_k = knn_k * search_width;
#if NAVIX_BRIDGE_RETURN_PRUNING
  // No hash resets or deletions occur during this expansion call. Check once
  // per parent, including after a generation reset, before authorizing returns.
  for (uint32_t slot = threadIdx.x; slot < min(search_width, 128u); slot += blockDim.x) {
    bool seen = false;
    const IndexT entry = parent_indices[slot];
    if (s_bridge_empty_rows.return_pruning != 0u && entry != invalid_index) {
      const IndexT parent = internal_topk_list[entry] & ~index_msb_1_mask;
      if (parent < graph_size) {
#if NAVIX_GEN_VISITED_HASH
        seen = hashmap::search_gen(visited_hashmap_ptr, visited_hash_bitlen, parent, s_visited_gen_tag);
#else
        seen = hashmap::search<IndexT, 1>(visited_hashmap_ptr, visited_hash_bitlen, parent);
#endif
      }
    }
    s_bridge_parent_visited[slot] = static_cast<uint8_t>(seen);
  }
#endif
#if !NAVIX_FUSED_STAGE_BC
  for (uint32_t parent_slot = threadIdx.x; parent_slot < search_width; parent_slot += blockDim.x) {
    local_valid_counts[parent_slot] = 0;
  }
#else
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_VALID_COUNTS_V1 */
  if (!(blockDim.x == 128 && knn_k == 32 && search_width <= 4)) {
    for (uint32_t parent_slot = threadIdx.x; parent_slot < search_width; parent_slot += blockDim.x) {
      local_valid_counts[parent_slot] = 0;
    }
  }
/* G0_SHARED_CORRECTION_END */
#endif
  if (threadIdx.x == 0) {
    global_emit_count[0] = 0;
    s_num_bridges        = 0;
    s_next_bridge        = 0;
#if NAVIX_BRIDGE_VISIT_TRACE
    s_bridge_trace_order = 0u;
#endif
#if NAVIX_ADAPTIVE_BUDGET
    const uint32_t cur_iter = s_navix_iter;
    s_navix_iter            = cur_iter + 1u;
    const IndexT p0_rank    = parent_indices[0];
    const bool is_late      = (cur_iter >= s_iter_split) &&
                              (s_rank_split == 0u ||
                               (p0_rank != invalid_index && p0_rank >= s_rank_split));
    const uint32_t raw_emit = is_late ? s_emit_late : s_emit_early;
    s_cur_emit_cap          = (raw_emit < num_k) ? raw_emit : num_k;
    const uint32_t raw_bud  = is_late ? s_budget_late : s_budget_early;
    s_cur_two_hop_budget    = (raw_bud == 0u || raw_bud > knn_k) ? knn_k : raw_bud;
#endif
  }
#if !NAVIX_FAST_SORT_BARRIERS
  for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
    result_child_indices_ptr[out_i]   = invalid_index;
    result_child_distances_ptr[out_i] = raft::upper_bound<DistanceT>();
    first_hop_indices[out_i]        = invalid_index;
  }
#endif
  __syncthreads();

#if NAVIX_FUSED_STAGE_BC
  if (blockDim.x == 128 && knn_k == 32 && search_width <= 4) {
    const uint32_t parent_slot = threadIdx.x >> 5;
    const uint32_t edge_slot   = threadIdx.x & 31u;
    const uint32_t lane_id     = edge_slot;
    const IndexT parent_entry  = (parent_slot < search_width) ? parent_indices[parent_slot] : invalid_index;
    const uint32_t f_p         = navix_parent_fanout_cap(parent_slot);

    IndexT raw_edge = invalid_index;
    IndexT child_id = invalid_index;
    IndexT encoded  = invalid_index;
    bool valid      = false;

    if (parent_entry != invalid_index && edge_slot < f_p) {
      const IndexT parent_id = internal_topk_list[parent_entry] & ~index_msb_1_mask;
      if (graph_size == 0 || parent_id < graph_size) {
        if (s_use_edge64 != 0u) {
          const uint64_t e64 = s_graph64[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
          child_id = static_cast<IndexT>(e64 & 0xFFFFFFFFULL);
          if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
            valid = navix_edge64_valid(static_cast<uint32_t>(e64 >> 32u), child_id, q_tag_bitset);
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
          }
        } else {
        raw_edge = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
        if (raw_edge != invalid_index) {
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
          child_id = navix_unpack_edge_id(raw_edge);
          if (graph_size == 0 || child_id < graph_size) {
            valid = navix_packed_edge_valid(
              raw_edge, child_id, q_sig_mask, s_sig_mode_flags, q_tag_bitset);
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
          }
#elif NAVIX_HOIST_TAG_BASE
          child_id = raw_edge;
          if (graph_size == 0 || child_id < graph_size) {
            valid = navix_check_hoisted_tag(child_id, q_tag_bitset);
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
          }
#else
          child_id = raw_edge;
          if (graph_size == 0 || child_id < graph_size) {
            valid = sample_filter<SourceIndexT>(
              filter_query_id, to_source_index(child_id), filter_payload.sample_filter_data());
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
          }
#endif
        }
        }
      }
    }

    const unsigned valid_mask_1hop = __ballot_sync(0xffffffffu, valid);
    const uint32_t v_p = __popc(valid_mask_1hop);
    if (lane_id == 0u) {
      local_valid_counts[parent_slot] = v_p;
    }

    // 1-hop emit for valid candidates (warp-aggregated atomic emit)
    bool emit = false;
    if (valid) {
#if NAVIX_GEN_VISITED_HASH
      if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, child_id, s_visited_gen_tag) != 0 &&
          ((traversed_hashmap_ptr == nullptr) ||
           !hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, child_id))) {
        emit = true;
      }
#else
      if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, child_id) != 0 &&
          ((traversed_hashmap_ptr == nullptr) ||
           !hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, child_id))) {
        emit = true;
      }
#endif
    }
    const unsigned emit_mask = __ballot_sync(0xffffffffu, emit);
    if (emit_mask != 0) {
      uint32_t first_pos = 0;
      if (lane_id == 0) {
        first_pos = atomicAdd(global_emit_count, __popc(emit_mask));
      }
      first_pos = __shfl_sync(0xffffffffu, first_pos, 0);
      const uint32_t rank = __popc(emit_mask & ((1u << lane_id) - 1u));
      if (emit && first_pos + rank < num_k) {
        result_child_indices_ptr[first_pos + rank] = child_id;
      }
    }

    // Bridge queue insertion for sparse parents
    bool want_bridge = false;
    uint32_t first_hop = 0u;
    if (encoded != invalid_index && !valid) {
      if (v_p < filter_payload.navix_min_valid_neighbors) {
#if NAVIX_TOP_M_CUTOFF
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_DC_V1 */
        uint32_t k_p = (s_packed_parent_edge_caps >> ((parent_slot & 3u) * 8u)) & 0xFFu;
/* G0_SHARED_CORRECTION_END */
        if (s_deficit_scale != 0u) {
          const uint32_t def_cap = (filter_payload.navix_min_valid_neighbors - v_p) * s_deficit_scale;
          if (def_cap < k_p) {
            k_p = def_cap;
          }
        }
        if (edge_slot < k_p) {
          first_hop = static_cast<uint32_t>(child_id);
          const bool hop2_ok =
              (s_hop2_bloom64 == nullptr) ||
              navix_generic::eval_dnf_hop2_bloom64(__ldg(s_hop2_bloom64 + first_hop), s_generic_pred);
          if (hop2_ok) {
            const uint32_t h = (first_hop * 2654435761u) & 511u;
            if (atomicExch(&s_expanded_bridges[h], first_hop) != first_hop) {
              want_bridge = true;
            }
          }
        }
#else
        first_hop = static_cast<uint32_t>(child_id);
        const bool hop2_ok =
            (s_hop2_bloom64 == nullptr) ||
            navix_generic::eval_dnf_hop2_bloom64(__ldg(s_hop2_bloom64 + first_hop), s_generic_pred);
        if (hop2_ok) {
          const uint32_t h = (first_hop * 2654435761u) & 511u;
          if (atomicExch(&s_expanded_bridges[h], first_hop) != first_hop) {
            want_bridge = true;
          }
        }
#endif
      }
    }
#if NAVIX_TOP_M_CUTOFF
    if (s_ordered_bridge_queue != 0u) {
      const unsigned b_mask = __ballot_sync(0xffffffffu, want_bridge);
      if (lane_id == 0) {
        s_warp_bridge_counts[parent_slot] = __popc(b_mask);
      }
      __syncthreads();
      uint32_t warp_off = 0u;
      for (uint32_t p = 0u; p < parent_slot; ++p) {
        warp_off += s_warp_bridge_counts[p];
      }
      if (threadIdx.x == 0) {
        s_num_bridges = s_warp_bridge_counts[0] + s_warp_bridge_counts[1] +
                        s_warp_bridge_counts[2] + s_warp_bridge_counts[3];
      }
      const uint32_t b_rank = __popc(b_mask & ((1u << lane_id) - 1u));
      if (want_bridge && (warp_off + b_rank) < 128u) {
        s_bridge_queue[warp_off + b_rank] = first_hop;
#if NAVIX_BRIDGE_RETURN_PRUNING
        s_bridge_return_slots[warp_off + b_rank] = navix_queue_return_slot(
            parent_slot, edge_slot, parent_indices, internal_topk_list);
#endif
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
        s_bridge_parent[warp_off + b_rank] = parent_slot;
#endif
      }
      __syncthreads();
    } else
#endif
    {
      if (want_bridge) {
        const uint32_t b_slot = atomicAdd(&s_num_bridges, 1u);
        if (b_slot < 128u) {
          s_bridge_queue[b_slot] = first_hop;
#if NAVIX_BRIDGE_RETURN_PRUNING
        s_bridge_return_slots[b_slot] = navix_queue_return_slot(
            parent_slot, edge_slot, parent_indices, internal_topk_list);
#endif
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
          s_bridge_parent[b_slot] = parent_slot;
#endif
        }
      }
      __syncthreads();
    }
  } else {
    // Unfused fallback Stage B
    for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
      const uint32_t parent_slot = out_i / knn_k;
      const uint32_t edge_slot   = out_i % knn_k;
      const IndexT parent_entry  = parent_indices[parent_slot];
      IndexT encoded              = invalid_index;
      const uint32_t f_p         = navix_parent_fanout_cap(parent_slot);

      if (parent_entry != invalid_index && edge_slot < f_p) {
        const IndexT parent_id = internal_topk_list[parent_entry] & ~index_msb_1_mask;
        if (graph_size == 0 || parent_id < graph_size) {
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
          const IndexT raw_edge = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
          if (raw_edge != invalid_index) {
            const IndexT child_id = navix_unpack_edge_id(raw_edge);
            if (graph_size == 0 || child_id < graph_size) {
              const bool valid = navix_packed_edge_valid(
                raw_edge, child_id, q_sig_mask, s_sig_mode_flags, q_tag_bitset);
              encoded = valid ? child_id : (child_id | index_msb_1_mask);
              if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
            }
          }
#elif NAVIX_HOIST_TAG_BASE
          const IndexT child_id = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
          if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
            const bool valid = navix_check_hoisted_tag(child_id, q_tag_bitset);
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
            if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
          }
#else
          const IndexT child_id = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
          if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
            const bool valid = sample_filter<SourceIndexT>(
              filter_query_id, to_source_index(child_id), filter_payload.sample_filter_data());
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
            if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
          }
#endif
        }
      }
      first_hop_indices[out_i] = encoded;
    }
    __syncthreads();
  }
#else
  // Classify every parent-edge pair concurrently.
  for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
    const uint32_t parent_slot = out_i / knn_k;
    const uint32_t edge_slot   = out_i % knn_k;
    const IndexT parent_entry  = parent_indices[parent_slot];
    IndexT encoded              = invalid_index;
    const uint32_t f_p         = navix_parent_fanout_cap(parent_slot);

    if (parent_entry != invalid_index && edge_slot < f_p) {
      const IndexT parent_id = internal_topk_list[parent_entry] & ~index_msb_1_mask;
      if (graph_size == 0 || parent_id < graph_size) {
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
        const IndexT raw_edge = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
        if (raw_edge != invalid_index) {
          const IndexT child_id = navix_unpack_edge_id(raw_edge);
          if (graph_size == 0 || child_id < graph_size) {
            const bool valid = navix_packed_edge_valid(
              raw_edge, child_id, q_sig_mask, s_sig_mode_flags, q_tag_bitset);
            encoded = valid ? child_id : (child_id | index_msb_1_mask);
            if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
          }
        }
#elif NAVIX_HOIST_TAG_BASE
        const IndexT child_id = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
        if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
          const bool valid = navix_check_hoisted_tag(child_id, q_tag_bitset);
          encoded = valid ? child_id : (child_id | index_msb_1_mask);
          if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
        }
#else
        const IndexT child_id = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
        if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
          const bool valid = sample_filter<SourceIndexT>(
            filter_query_id, to_source_index(child_id), filter_payload.sample_filter_data());
          encoded = valid ? child_id : (child_id | index_msb_1_mask);
          if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
        }
#endif
      }
    }
    first_hop_indices[out_i] = encoded;
  }
  __syncthreads();
#endif

#if NAVIX_FUSED_STAGE_BC
  if (!(blockDim.x == 128 && knn_k == 32 && search_width <= 4))
#endif
  {
    // Unfused Stage C
    for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
      const IndexT encoded = first_hop_indices[out_i];
      if (encoded != invalid_index) {
        if ((encoded & index_msb_1_mask) == 0) {
          IndexT candidate_id = encoded;
#if NAVIX_GEN_VISITED_HASH
          if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, candidate_id, s_visited_gen_tag) == 0 ||
              ((traversed_hashmap_ptr != nullptr) &&
               hashmap::search<IndexT, 1>(
                 traversed_hashmap_ptr, traversed_hash_bitlen, candidate_id))) {
            candidate_id = invalid_index;
          }
#else
          if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, candidate_id) == 0 ||
              ((traversed_hashmap_ptr != nullptr) &&
               hashmap::search<IndexT, 1>(
                 traversed_hashmap_ptr, traversed_hash_bitlen, candidate_id))) {
            candidate_id = invalid_index;
          }
#endif
          if (candidate_id != invalid_index) {
            const uint32_t position = atomicAdd(global_emit_count, 1u);
            if (position < num_k) {
              result_child_indices_ptr[position] = candidate_id;
            }
          }
        } else {
          const uint32_t parent_slot = out_i / knn_k;
          const uint32_t edge_slot   = out_i % knn_k;
          const uint32_t v_p         = local_valid_counts[parent_slot];
          if (v_p < filter_payload.navix_min_valid_neighbors) {
#if NAVIX_TOP_M_CUTOFF
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_DC_V1 */
            uint32_t k_p = (s_packed_parent_edge_caps >> ((parent_slot & 3u) * 8u)) & 0xFFu;
/* G0_SHARED_CORRECTION_END */
            if (s_deficit_scale != 0u) {
              const uint32_t def_cap = (filter_payload.navix_min_valid_neighbors - v_p) * s_deficit_scale;
              if (def_cap < k_p) {
                k_p = def_cap;
              }
            }
            if (edge_slot < k_p) {
              const uint32_t first_hop = static_cast<uint32_t>(encoded & ~index_msb_1_mask);
              const bool hop2_ok =
                  (s_hop2_bloom64 == nullptr) ||
                  navix_generic::eval_dnf_hop2_bloom64(__ldg(s_hop2_bloom64 + first_hop), s_generic_pred);
              if (hop2_ok) {
                const uint32_t h = (first_hop * 2654435761u) & 511u;
                if (atomicExch(&s_expanded_bridges[h], first_hop) != first_hop) {
                  const uint32_t b_slot = atomicAdd(&s_num_bridges, 1u);
                  if (b_slot < 128u) {
                    s_bridge_queue[b_slot] = first_hop;
#if NAVIX_BRIDGE_RETURN_PRUNING
        s_bridge_return_slots[b_slot] = navix_queue_return_slot(
            parent_slot, edge_slot, parent_indices, internal_topk_list);
#endif
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
                    s_bridge_parent[b_slot] = parent_slot;
#endif
                  }
                }
              }
            }
#else
            const uint32_t first_hop = static_cast<uint32_t>(encoded & ~index_msb_1_mask);
            const uint32_t h = (first_hop * 2654435761u) & 511u;
            if (atomicExch(&s_expanded_bridges[h], first_hop) != first_hop) {
              const uint32_t b_slot = atomicAdd(&s_num_bridges, 1u);
              if (b_slot < 128u) {
                s_bridge_queue[b_slot] = first_hop;
#if NAVIX_BRIDGE_RETURN_PRUNING
        s_bridge_return_slots[b_slot] = navix_queue_return_slot(
            parent_slot, edge_slot, parent_indices, internal_topk_list);
#endif
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
                s_bridge_parent[b_slot] = parent_slot;
#endif
              }
            }
#endif
          }
        }
      }
    }
    __syncthreads();
  }
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_CLAMP_V1 */
  uint32_t max_bridges = (s_num_bridges < 128u) ? s_num_bridges : 128u;
/* G0_SHARED_CORRECTION_END */
  const uint32_t bridge_rows_requested = max_bridges;
  uint32_t bridge_rows_avoided = 0u;
#if NAVIX_PROFILE_STAGES
  if (threadIdx.x == 0u) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsRequested],
              static_cast<unsigned long long>(bridge_rows_requested));
  }
#endif
#if NAVIX_REGION_LOCAL_LOOKUP
  const auto* region_ctx = static_cast<const cuvs::neighbors::detail::FilterContext*>(
      filter_payload.sample_filter_data());
  if (region_ctx != nullptr && region_ctx->region_local_lookup != 0u &&
      region_ctx->region_count <= 8192u && search_width <= 32u) {
    const uint32_t local_bridge_threshold = region_ctx->region_bridge_threshold != 0u
        ? region_ctx->region_bridge_threshold : filter_payload.navix_min_valid_neighbors;
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
      s_region_scan_seen[i] = 0u;
    }
    for (uint32_t i = threadIdx.x; i < search_width; i += blockDim.x) {
      s_region_scan_ids[i] = invalid_index;
      s_region_scan_state_slots[i] = invalid_index;
      s_region_scan_hits[i] = 0u;
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t local_lane = threadIdx.x & 31u;
    const uint32_t filter_query_id = query_id + filter_payload.query_id_offset;
#if NAVIX_ADAPTIVE_BUDGET
    const uint32_t local_emit_limit = s_cur_emit_cap;
#elif NAVIX_TOP_M_CUTOFF
    const uint32_t local_emit_limit = s_emit_cap;
#else
    const uint32_t local_emit_limit = num_k;
#endif
    for (uint32_t parent_slot = warp_id; parent_slot < search_width; parent_slot += (blockDim.x >> 5u)) {
      const IndexT parent_entry = parent_indices[parent_slot];
      const IndexT parent_id = (parent_entry == invalid_index)
          ? invalid_index
          : (internal_topk_list[parent_entry] & ~index_msb_1_mask);
      uint32_t region_id = invalid_index;
      uint32_t cursor_begin = 0u;
      uint32_t cursor_end = 0u;
      uint32_t cursor_lane_begin = 0u;
      uint32_t state_slot = invalid_index;
      uint32_t claim_region = 0u;
      if (local_lane == 0u && parent_id < graph_size &&
          local_valid_counts[parent_slot] < filter_payload.navix_min_valid_neighbors &&
          global_emit_count[0] < local_emit_limit) {
        region_id = __ldg(&region_ctx->node_regions[parent_id]);
        if (region_id < region_ctx->region_count) {
          const uint32_t old = atomicOr(&s_region_scan_seen[region_id >> 5u], 1u << (region_id & 31u));
          if ((old & (1u << (region_id & 31u))) == 0u) {
            const uint32_t first_tile = __ldg(&region_ctx->region_tile_offsets[region_id]);
            const uint32_t last_tile = __ldg(&region_ctx->region_tile_offsets[region_id + 1u]);
            const uint32_t region_tiles = last_tile - first_tile;
            uint32_t cursor_state = 0u;
            state_slot = navix_region_state_slot(region_id, &cursor_state);
            if (state_slot != invalid_index) {
              cursor_begin = cursor_state >> 5u;
              cursor_end = min(region_tiles, cursor_begin + region_ctx->region_local_tile_budget);
              cursor_lane_begin = cursor_state & 31u;
              s_region_scan_ids[parent_slot] = region_id;
              s_region_scan_state_slots[parent_slot] = state_slot;
              claim_region = cursor_begin < cursor_end ? 1u : 0u;
#if NAVIX_PROFILE_STAGES
            } else {
              atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalStateOverflows], 1ULL);
#endif
            }
          }
        }
      }
      region_id = __shfl_sync(0xffffffffu, region_id, 0);
      cursor_begin = __shfl_sync(0xffffffffu, cursor_begin, 0);
      cursor_end = __shfl_sync(0xffffffffu, cursor_end, 0);
      cursor_lane_begin = __shfl_sync(0xffffffffu, cursor_lane_begin, 0);
      state_slot = __shfl_sync(0xffffffffu, state_slot, 0);
      claim_region = __shfl_sync(0xffffffffu, claim_region, 0);
      if (claim_region != 0u) {
#if NAVIX_PROFILE_STAGES
        if (local_lane == 0u) {
          atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalRegionsClaimed], 1ULL);
        }
#endif
        for (uint32_t tile_in_region = cursor_begin; tile_in_region < cursor_end; ++tile_in_region) {
          if (global_emit_count[0] >= local_emit_limit) break;
          const uint32_t tile_id = __ldg(&region_ctx->region_tile_offsets[region_id]) + tile_in_region;
#if NAVIX_PROFILE_STAGES
          if (local_lane == 0u) {
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalTilesConsidered], 1ULL);
          }
#endif
          const uint32_t tile_begin = __ldg(&region_ctx->region_tile_row_offsets[tile_id]);
          const uint32_t tile_end = __ldg(&region_ctx->region_tile_row_offsets[tile_id + 1u]);
          const uint32_t count = tile_end - tile_begin;
          const bool exact_masks = region_ctx->region_exact_masks != 0u;
          uint32_t vector_id = invalid_index;
          uint32_t row_mask = 0xffffffffu;
          bool tile_possible = true;
          if (exact_masks) {
            vector_id = local_lane < count
                ? (region_ctx->region_members_contiguous != 0u ? tile_begin + local_lane
                    : __ldg(&region_ctx->region_members[tile_begin + local_lane]))
                : static_cast<uint32_t>(invalid_index);
            row_mask = navix_region_tile_mask(region_ctx, tile_id, tile_begin, count, vector_id);
            tile_possible = row_mask != 0u;
          } else if (s_use_generic_filter != 0u && region_ctx->region_tile_tag_summaries != nullptr) {
            if (local_lane == 0u) {
              const uint64_t summary = __ldg(&region_ctx->region_tile_tag_summaries[tile_id]);
#if NAVIX_PROFILE_STAGES
              atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalDirectoryBytes], sizeof(uint64_t));
#endif
              const auto& predicate = region_ctx->generic_filter.query_preds[filter_query_id];
              tile_possible = navix_generic::eval_generic_tile_may_match(
                  summary, predicate, region_ctx->generic_filter.num_attrs);
            }
            tile_possible = __shfl_sync(0xffffffffu, static_cast<uint32_t>(tile_possible), 0) != 0u;
          }
          if (!tile_possible) {
            if (local_lane == 0u) navix_store_region_cursor(
                state_slot, region_id, (tile_in_region + 1u) << 5u);
            __syncwarp();
            continue;
          }
#if NAVIX_PROFILE_STAGES
          if (local_lane == 0u) {
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalTilesOpened], 1ULL);
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalRowsExactTested],
                      static_cast<unsigned long long>(count));
            if (!exact_masks) {
              atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalDirectoryBytes],
                        static_cast<unsigned long long>(count) * sizeof(uint32_t));
            }
          }
#endif

          if (!exact_masks) vector_id = (local_lane < count)
              ? __ldg(&region_ctx->region_members[tile_begin + local_lane])
              : static_cast<uint32_t>(invalid_index);
          bool eligible = local_lane < count && vector_id < static_cast<uint32_t>(graph_size) &&
              (tile_in_region != cursor_begin || local_lane >= cursor_lane_begin) &&
              (exact_masks ? ((row_mask >> local_lane) & 1u) != 0u : sample_filter<SourceIndexT>(
                  filter_query_id, to_source_index(static_cast<IndexT>(vector_id)),
                  filter_payload.sample_filter_data()));
          if (eligible) {
#if NAVIX_GEN_VISITED_HASH
            eligible = !hashmap::search_gen(
                visited_hashmap_ptr, visited_hash_bitlen, static_cast<IndexT>(vector_id), s_visited_gen_tag) &&
                ((traversed_hashmap_ptr == nullptr) ||
                 !hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen,
                                             static_cast<IndexT>(vector_id)));
#else
            eligible = !hashmap::search<IndexT, 1>(visited_hashmap_ptr, visited_hash_bitlen,
                                                    static_cast<IndexT>(vector_id)) &&
                ((traversed_hashmap_ptr == nullptr) ||
                 !hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen,
                                             static_cast<IndexT>(vector_id)));
#endif
          }
          const unsigned eligible_mask = __ballot_sync(0xffffffffu, eligible);
          const uint32_t eligible_count = __popc(eligible_mask);
          uint32_t first_position = 0u;
          uint32_t reserved = 0u;
          if (local_lane == 0u && eligible_count != 0u) {
            uint32_t old_count = global_emit_count[0];
            while (old_count < local_emit_limit) {
              const uint32_t available = local_emit_limit - old_count;
              reserved = min(eligible_count, available);
              const uint32_t observed = atomicCAS(global_emit_count, old_count, old_count + reserved);
              if (observed == old_count) {
                first_position = old_count;
                break;
              }
              old_count = observed;
            }
            s_region_scan_hits[parent_slot] += reserved;
#if NAVIX_PROFILE_STAGES
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kLocalCandidates],
                      static_cast<unsigned long long>(reserved));
#endif
          }
          first_position = __shfl_sync(0xffffffffu, first_position, 0);
          reserved = __shfl_sync(0xffffffffu, reserved, 0);
          const uint32_t rank = __popc(eligible_mask & ((1u << local_lane) - 1u));
          if (eligible && rank < reserved && first_position + rank < num_k) {
#if NAVIX_GEN_VISITED_HASH
            hashmap::insert_gen(
                visited_hashmap_ptr, visited_hash_bitlen, static_cast<IndexT>(vector_id), s_visited_gen_tag);
#else
            hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, static_cast<IndexT>(vector_id));
#endif
            result_child_indices_ptr[first_position + rank] = static_cast<IndexT>(vector_id);
          }
          __syncwarp();
          if (local_lane == 0u) {
            uint32_t unreserved_mask = eligible_mask;
            for (uint32_t emitted = 0u; emitted < reserved; ++emitted) {
              unreserved_mask &= unreserved_mask - 1u;
            }
            if (unreserved_mask != 0u) {
              const uint32_t next_lane = static_cast<uint32_t>(__ffs(unreserved_mask) - 1);
              navix_store_region_cursor(state_slot, region_id, (tile_in_region << 5u) | next_lane);
            } else {
              navix_store_region_cursor(state_slot, region_id, (tile_in_region + 1u) << 5u);
            }
          }
          __syncwarp();
          const uint32_t local_hits = __shfl_sync(
              0xffffffffu, s_region_scan_hits[parent_slot], 0);
          if (local_hits != 0u && local_valid_counts[parent_slot] + local_hits >=
              local_bridge_threshold) {
            break;
          }
        }
      }
    }
    __syncthreads();

#if NAVIX_REGION_PARALLEL_COMPACTION
    // Resolve each parent's decision once. A warp then stably compacts the
    // bridge queue, preserving its existing order before any row is loaded.
    for (uint32_t parent_slot = threadIdx.x; parent_slot < search_width; parent_slot += blockDim.x) {
      const IndexT parent_entry = parent_indices[parent_slot];
      const IndexT parent_id = parent_entry == invalid_index ? invalid_index
          : (internal_topk_list[parent_entry] & ~index_msb_1_mask);
      const uint32_t parent_region = parent_id < graph_size
          ? __ldg(&region_ctx->node_regions[parent_id]) : invalid_index;
      uint32_t local_hits = 0u;
      for (uint32_t slot = 0u; slot < search_width; ++slot) {
        if (s_region_scan_ids[slot] == parent_region) {
          local_hits = s_region_scan_hits[slot];
          break;
        }
      }
      s_region_scan_state_slots[parent_slot] =
          local_hits == 0u || local_valid_counts[parent_slot] + local_hits < local_bridge_threshold;
    }
    __syncthreads();
    if (warp_id == 0u) {
      uint32_t out_count = 0u;
      for (uint32_t begin = 0u; begin < bridge_rows_requested; begin += 32u) {
        const uint32_t bridge = begin + local_lane;
        const bool in_queue = bridge < bridge_rows_requested;
        const uint32_t bridge_id = in_queue ? s_bridge_queue[bridge] : invalid_index;
        const uint32_t parent_slot = in_queue ? s_bridge_parent[bridge] : 0u;
        const bool keep = in_queue && s_region_scan_state_slots[parent_slot] != 0u;
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        const uint32_t rank = __popc(mask & ((1u << local_lane) - 1u));
        __syncwarp();
        if (keep) {
          s_bridge_queue[out_count + rank] = bridge_id;
          s_bridge_parent[out_count + rank] = parent_slot;
        }
        out_count += __popc(mask);
        __syncwarp();
      }
      if (local_lane == 0u) {
        s_num_bridges = out_count;
#if NAVIX_PROFILE_STAGES
        atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsAvoided],
                  static_cast<unsigned long long>(bridge_rows_requested - out_count));
#endif
      }
    }
#else
    if (threadIdx.x == 0u) {
      uint32_t out_count = 0u;
      for (uint32_t bridge = 0u; bridge < bridge_rows_requested; ++bridge) {
        const uint32_t parent_slot = s_bridge_parent[bridge];
        const IndexT parent_entry = parent_indices[parent_slot];
        const IndexT parent_id = (parent_entry == invalid_index)
            ? invalid_index
            : (internal_topk_list[parent_entry] & ~index_msb_1_mask);
        const uint32_t parent_region = (parent_id < graph_size)
            ? __ldg(&region_ctx->node_regions[parent_id])
            : invalid_index;
        uint32_t nearby_local_hits = 0u;
        for (uint32_t slot = 0u; slot < search_width; ++slot) {
          if (s_region_scan_ids[slot] == parent_region) {
            nearby_local_hits = s_region_scan_hits[slot];
            break;
          }
        }
        if (nearby_local_hits == 0u || local_valid_counts[parent_slot] + nearby_local_hits <
            local_bridge_threshold) {
          s_bridge_queue[out_count] = s_bridge_queue[bridge];
          s_bridge_parent[out_count] = parent_slot;
          ++out_count;
        }
      }
      s_num_bridges = out_count;
      bridge_rows_avoided = bridge_rows_requested - out_count;
#if NAVIX_PROFILE_STAGES
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsAvoided],
                static_cast<unsigned long long>(bridge_rows_avoided));
#endif
    }
#endif
    __syncthreads();
    max_bridges = (s_num_bridges < 128u) ? s_num_bridges : 128u;
  }
#endif

#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_d_start = (threadIdx.x == 0) ? clock64() : 0ULL;
  if (threadIdx.x == 0) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kStageBC1Hop],
              static_cast<unsigned long long>(prof_t_d_start - prof_t_bc_start));
  }
#endif

#if NAVIX_TWOHOP_FEATURE_CACHE
  const auto* twohop_ctx = static_cast<const cuvs::neighbors::detail::FilterContext*>(
      filter_payload.sample_filter_data());
  if (twohop_ctx != nullptr && twohop_ctx->twohop_feature_cache_enabled != 0u &&
      twohop_ctx->twohop_offsets != nullptr && twohop_ctx->twohop_candidate_ids != nullptr &&
      twohop_ctx->twohop_group_offsets != nullptr &&
      twohop_ctx->twohop_group_tag_summaries != nullptr) {
#if NAVIX_ADAPTIVE_BUDGET
    const uint32_t cache_emit_limit = s_cur_emit_cap;
#elif NAVIX_TOP_M_CUTOFF
    const uint32_t cache_emit_limit = min(s_emit_cap, num_k);
#else
    const uint32_t cache_emit_limit = num_k;
#endif
    const uint32_t cache_warp_id = threadIdx.x >> 5u;
    const uint32_t cache_lane = threadIdx.x & 31u;
    const uint32_t cache_half = cache_lane >> 4u;
    const uint32_t cache_lane16 = cache_lane & 15u;
    for (uint32_t parent_slot = cache_warp_id;
         parent_slot < search_width;
         parent_slot += (blockDim.x >> 5u)) {
      const IndexT parent_entry = parent_indices[parent_slot];
      const IndexT parent_id = parent_entry == invalid_index
          ? invalid_index
          : (internal_topk_list[parent_entry] & ~index_msb_1_mask);
      if (parent_id < graph_size &&
          local_valid_counts[parent_slot] < filter_payload.navix_min_valid_neighbors) {
        const uint64_t group_begin = __ldg(&twohop_ctx->twohop_group_offsets[parent_id]);
        const uint64_t group_end = __ldg(&twohop_ctx->twohop_group_offsets[parent_id + 1u]);
        const uint64_t candidate_begin = __ldg(&twohop_ctx->twohop_offsets[parent_id]);
        const uint64_t candidate_end = __ldg(&twohop_ctx->twohop_offsets[parent_id + 1u]);
        const uint32_t tile_size = twohop_ctx->twohop_feature_tile_size;
        for (uint64_t tile_pair = 0u; tile_pair < group_end - group_begin; tile_pair += 2u) {
          const uint32_t emit_count_snapshot = cache_lane == 0u ? global_emit_count[0] : 0u;
          const bool cache_room = __shfl_sync(
              0xffffffffu, emit_count_snapshot < cache_emit_limit ? 1u : 0u, 0u) != 0u;
          if (!cache_room) break;
          const uint32_t group_id = static_cast<uint32_t>(group_begin + tile_pair + cache_half);
          uint32_t tile_may_match = 0u;
          if (cache_lane16 == 0u && group_id < group_end) {
            const uint64_t summary = __ldg(
                &twohop_ctx->twohop_group_tag_summaries[group_id]);
            tile_may_match = navix_generic::eval_dnf_hop2_bloom64(
                summary, s_generic_pred) ? 1u : 0u;
#if NAVIX_PROFILE_STAGES
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kFeatureCacheGroupsTested], 1ULL);
            if (tile_may_match != 0u) {
              atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kFeatureCacheGroupsPassed], 1ULL);
            }
#endif
          }
          tile_may_match = __shfl_sync(
              0xffffffffu, tile_may_match, cache_half << 4u);
          const uint64_t tile_candidate_begin = candidate_begin + tile_pair * tile_size +
                                                cache_half * tile_size;
          const uint64_t candidate_position = tile_candidate_begin + cache_lane16;
          IndexT candidate_id = invalid_index;
          bool eligible = false;
          const bool candidate_is_loaded = group_id < group_end && tile_may_match != 0u &&
              cache_room && candidate_position < candidate_end;
          if (candidate_is_loaded) {
            candidate_id = static_cast<IndexT>(
                __ldg(&twohop_ctx->twohop_candidate_ids[candidate_position]));
#if NAVIX_PROFILE_STAGES
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kFeatureCacheCandidateIdsLoaded], 1ULL);
#endif
            eligible = candidate_id < graph_size &&
                navix_generic::eval_generic_predicate(
                    s_generic_pred, candidate_id, s_generic_n_base,
                    s_generic_words_per_attr, s_attr_bitplanes, s_base_num_attrs);
          }
#if NAVIX_PROFILE_STAGES
          const unsigned predicate_match_mask = __ballot_sync(0xffffffffu, eligible);
          if (cache_lane == 0u && predicate_match_mask != 0u) {
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kFeatureCacheExactMatches],
                      static_cast<unsigned long long>(__popc(predicate_match_mask)));
          }
#endif
          if (eligible) {
#if NAVIX_GEN_VISITED_HASH
            eligible = hashmap::insert_gen(
                visited_hashmap_ptr, visited_hash_bitlen, candidate_id,
                s_visited_gen_tag) != 0 &&
                ((traversed_hashmap_ptr == nullptr) ||
                 !hashmap::search<IndexT, 1>(
                     traversed_hashmap_ptr, traversed_hash_bitlen, candidate_id));
#else
            eligible = hashmap::insert(
                visited_hashmap_ptr, visited_hash_bitlen, candidate_id) != 0 &&
                ((traversed_hashmap_ptr == nullptr) ||
                 !hashmap::search<IndexT, 1>(
                     traversed_hashmap_ptr, traversed_hash_bitlen, candidate_id));
#endif
          }
          const unsigned eligible_mask = __ballot_sync(0xffffffffu, eligible);
          if (eligible_mask != 0u) {
            uint32_t first_position = 0u;
            if (cache_lane == 0u) {
              first_position = atomicAdd(global_emit_count, __popc(eligible_mask));
            }
            first_position = __shfl_sync(0xffffffffu, first_position, 0u);
            const uint32_t rank = __popc(
                eligible_mask & ((1u << cache_lane) - 1u));
            if (eligible && first_position + rank < num_k) {
              result_child_indices_ptr[first_position + rank] = candidate_id;
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
      bridge_rows_avoided = bridge_rows_requested;
      s_num_bridges = 0u;
#if NAVIX_PROFILE_STAGES
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsAvoided],
                static_cast<unsigned long long>(bridge_rows_avoided));
#endif
    }
    __syncthreads();
    max_bridges = 0u;
  }
#endif

#if NAVIX_BRIDGE_QUEUE_COMPACTION
  if (s_bridge_compaction_active != 0u && max_bridges != 0u) {
#if NAVIX_PROFILE_STAGES
    const uint64_t compact_start = threadIdx.x == 0u ? clock64() : 0u;
#endif
    const auto stats = navix_generic::compact_bridge_queue(
        s_bridge_queue, s_bridge_return_slots,
#if NAVIX_REGION_LOCAL_LOOKUP || NAVIX_BRIDGE_VISIT_TRACE
        s_bridge_parent,
#else
        nullptr,
#endif
        max_bridges, s_bridge_compaction_counts, s_bridge_empty_rows,
        s_bridge_mask_words, s_bridge_mask_slots, s_generic_pred,
        s_bridge_mask_row_stride, s_bridge_mask_stride, &s_num_bridges);
#if NAVIX_PROFILE_STAGES
    const uint32_t tested = __reduce_add_sync(0xffffffffu, stats.tested);
    const uint32_t rejected = __reduce_add_sync(0xffffffffu, stats.rejected);
    const uint32_t returns = __reduce_add_sync(0xffffffffu, stats.return_only);
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsTested],
                static_cast<unsigned long long>(tested));
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskRowsRejected],
                static_cast<unsigned long long>(rejected));
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeReturnOnlyRejected],
                static_cast<unsigned long long>(returns));
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeMaskWordsLoaded],
                static_cast<unsigned long long>(tested) * s_bridge_mask_words_per_row);
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeQueueRowsRemoved],
                static_cast<unsigned long long>(rejected));
    }
    if (threadIdx.x == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeQueueCompaction],
                static_cast<unsigned long long>(clock64() - compact_start));
    }
#endif
    max_bridges = s_num_bridges;
  }
#endif
#if NAVIX_PROFILE_STAGES
  if (threadIdx.x == 0u) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kTotalBridges],
              static_cast<unsigned long long>(max_bridges));
  }
#endif

#if NAVIX_ADAPTIVE_BUDGET
  const uint32_t two_hop_budget = s_cur_two_hop_budget;
#else
  const uint32_t two_hop_budget = filter_payload.navix_two_hop_budget == 0
                                    ? knn_k
                                    : (filter_payload.navix_two_hop_budget < knn_k
                                         ? filter_payload.navix_two_hop_budget
                                         : knn_k);
#endif

  // Each warp resolves one rejected bridge at a time. Valid grandchildren are deduplicated in
  // the existing visited table and compacted into a CTA-wide candidate stream. Its fixed
  // graph-degree * search-width capacity is unchanged, but strong sparse parents can use slots
  // that weak parents leave empty before the normal CAGRA sort selects the best internal top-k.
  const uint32_t warp_id   = threadIdx.x >> 5;
  const uint32_t lane_id   = threadIdx.x & 31u;
  const uint32_t num_warps = blockDim.x >> 5;

#if NAVIX_ADAPTIVE_BUDGET
  const uint32_t eff_emit_cap = s_cur_emit_cap;
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_WRITECAP_V1 */
  const uint32_t raw_write_cap = (s_hard_wave_clamp != 0u) ? eff_emit_cap : num_k;
  const uint32_t write_cap = (raw_write_cap < 128u) ? raw_write_cap : 128u;
/* G0_SHARED_CORRECTION_END */
#elif NAVIX_TOP_M_CUTOFF
  const uint32_t eff_emit_cap = (s_emit_cap < num_k) ? s_emit_cap : num_k;
  const uint32_t write_cap = num_k;
#else
  const uint32_t eff_emit_cap = num_k;
  const uint32_t write_cap = num_k;
#endif

#ifndef NAVIX_STAGE_D_PREFETCH2
#define NAVIX_STAGE_D_PREFETCH2 0
#endif

#if NAVIX_BRIDGE_VISIT_TRACE
  const size_t trace_base = (static_cast<size_t>(filter_query_id) *
      s_bridge_trace.iterations + s_navix_iter - 1u) * 128u;
  const bool tracing = s_bridge_trace.visits != nullptr &&
      s_navix_iter <= s_bridge_trace.iterations;
  if (tracing) {
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) {
      s_bridge_trace.candidates_before[trace_base + i] = result_child_indices_ptr[i];
    }
  }
  __syncthreads();
#endif

  // Prologue: claim first bridge (and second bridge when NAVIX_STAGE_D_PREFETCH2=1) and issue row loads.
  uint32_t b_cur = 0;
  if (lane_id == 0) {
#if NAVIX_STAGE_D_PREFETCH2
    b_cur = atomicAdd(&s_next_bridge, 2u);
#else
    b_cur = atomicAdd(&s_next_bridge, 1u);
#endif
  }
  b_cur = __shfl_sync(0xffffffffu, b_cur, 0);
  IndexT fh_cur = 0;
  IndexT g_cur  = invalid_index;
  uint64_t g64_cur = 0xFFFFFFFFULL;
  bool cur_row_may_match = true;
  if (b_cur < max_bridges) {
    fh_cur = s_bridge_queue[b_cur];
    cur_row_may_match = navix_bridge_row_may_match(static_cast<uint32_t>(fh_cur));
    const bool cur_load_edge = cur_row_may_match && navix_bridge_edge_slot_enabled(
      static_cast<uint32_t>(fh_cur), lane_id, two_hop_budget
#if NAVIX_BRIDGE_RETURN_PRUNING
        , s_bridge_return_slots[b_cur]
#endif
      );
#if NAVIX_PROFILE_STAGES
    const unsigned cur_load_mask = __ballot_sync(0xffffffffu, cur_load_edge);
    if (lane_id == 0u && cur_load_mask != 0u) {
      navix_profile_bridge_row_loaded(
        __popc(cur_load_mask), s_use_edge64 != 0u ? 8u : 4u);
    }
#endif
    if (cur_load_edge) {
      if (s_use_edge64 != 0u) {
        g64_cur = s_graph64[lane_id + (static_cast<int64_t>(knn_k) * fh_cur)];
      } else {
        g_cur = knn_graph[lane_id + (static_cast<int64_t>(knn_k) * fh_cur)];
      }
    }

#if NAVIX_BRIDGE_VISIT_TRACE
    if (tracing && lane_id == 0u) {
      auto& visit = s_bridge_trace.visits[trace_base + b_cur];
      visit.bridge_id = static_cast<uint32_t>(fh_cur);
      visit.edge_budget = two_hop_budget;
      visit.flags = 1u | (cur_load_edge ? 2u : 0u);
    }
#endif
}
#if NAVIX_STAGE_D_PREFETCH2
  uint32_t b_nxt1 = b_cur + 1u;
  IndexT fh_nxt1 = 0;
  IndexT g_nxt1  = invalid_index;
  uint64_t g64_nxt1 = 0xFFFFFFFFULL;
  bool nxt1_row_may_match = true;
  if (b_nxt1 < max_bridges) {
    fh_nxt1 = s_bridge_queue[b_nxt1];
    nxt1_row_may_match = navix_bridge_row_may_match(static_cast<uint32_t>(fh_nxt1));
    const bool nxt1_load_edge = nxt1_row_may_match && navix_bridge_edge_slot_enabled(
      static_cast<uint32_t>(fh_nxt1), lane_id, two_hop_budget
#if NAVIX_BRIDGE_RETURN_PRUNING
        , s_bridge_return_slots[b_nxt1]
#endif
      );
#if NAVIX_PROFILE_STAGES
    const unsigned nxt1_load_mask = __ballot_sync(0xffffffffu, nxt1_load_edge);
    if (lane_id == 0u && nxt1_load_mask != 0u) {
      navix_profile_bridge_row_loaded(
        __popc(nxt1_load_mask), s_use_edge64 != 0u ? 8u : 4u);
    }
#endif
    if (nxt1_load_edge) {
      if (s_use_edge64 != 0u) {
        g64_nxt1 = s_graph64[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt1)];
      } else {
        g_nxt1 = knn_graph[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt1)];
      }
    }
  }
#endif

  while (true) {
    if (b_cur >= max_bridges || global_emit_count[0] >= eff_emit_cap) {
      break;
    }

#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
    const IndexT cur_child_id = (s_use_edge64 != 0u)
                                  ? static_cast<IndexT>(g64_cur & 0xFFFFFFFFULL)
                                  : navix_unpack_edge_id(g_cur);
    const bool cur_sig_ok = cur_row_may_match && ((s_use_edge64 != 0u)
                              ? ((lane_id < two_hop_budget) &&
                                 (cur_child_id != invalid_index) &&
                                 (graph_size == 0 || cur_child_id < graph_size) &&
                                 navix_generic::eval_dnf_bloom32(
                                   static_cast<uint32_t>(g64_cur >> 32u), s_generic_pred))
                              : ((lane_id < two_hop_budget) &&
                                 (g_cur != invalid_index) &&
                                 (graph_size == 0 || cur_child_id < graph_size) &&
                                 navix_sig_match(g_cur, q_sig_mask, s_sig_mode_flags)));
    uint32_t cur_tag_word = 0u;
    if (cur_sig_ok && q_tag_bitset != nullptr &&
#if NAVIX_BRIDGE_POSITION_MASKS
        s_bridge_mask_exact == 0u &&
#endif
        (s_use_generic_filter != 0u || (s_sig_mode_flags & 2u) == 0u)) {
      cur_tag_word = __ldg(&q_tag_bitset[cur_child_id >> 5]);
    }

    // Claim bridge n+1 and issue its row load BEFORE consuming g_cur.
    uint32_t b_nxt = 0;
    if (lane_id == 0) {
      b_nxt = atomicAdd(&s_next_bridge, 1u);
    }
    b_nxt = __shfl_sync(0xffffffffu, b_nxt, 0);
    IndexT fh_nxt = 0;
    IndexT g_nxt  = invalid_index;
    uint64_t g64_nxt = 0xFFFFFFFFULL;
    bool nxt_row_may_match = true;
    if (b_nxt < max_bridges) {
      fh_nxt = s_bridge_queue[b_nxt];
      nxt_row_may_match = navix_bridge_row_may_match(static_cast<uint32_t>(fh_nxt));
      const bool nxt_load_edge = nxt_row_may_match && navix_bridge_edge_slot_enabled(
        static_cast<uint32_t>(fh_nxt), lane_id, two_hop_budget
#if NAVIX_BRIDGE_RETURN_PRUNING
        , s_bridge_return_slots[b_nxt]
#endif
      );
#if NAVIX_PROFILE_STAGES
      const unsigned nxt_load_mask = __ballot_sync(0xffffffffu, nxt_load_edge);
      if (lane_id == 0u && nxt_load_mask != 0u) {
        navix_profile_bridge_row_loaded(
          __popc(nxt_load_mask), s_use_edge64 != 0u ? 8u : 4u);
      }
#endif
      if (nxt_load_edge) {
        if (s_use_edge64 != 0u) {
          g64_nxt = s_graph64[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt)];
        } else {
          g_nxt = knn_graph[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt)];
        }
      }

#if NAVIX_BRIDGE_VISIT_TRACE
    if (tracing && lane_id == 0u) {
      auto& visit = s_bridge_trace.visits[trace_base + b_nxt];
      visit.bridge_id = static_cast<uint32_t>(fh_nxt);
      visit.edge_budget = two_hop_budget;
      visit.flags = 1u | (nxt_load_edge ? 2u : 0u);
    }
#endif
}

#if NAVIX_BRIDGE_VISIT_TRACE
    uint32_t trace_eligible = 0u;
    uint32_t trace_child_id = invalid_index;
    if (tracing) {
      // Independent of Bloom signatures and of the production summary decision.
      const uint32_t id = navix_unpack_edge_id(
          knn_graph[static_cast<size_t>(fh_cur) * knn_k + lane_id]);
      trace_child_id = id;
      const bool exact = lane_id < two_hop_budget && id < graph_size &&
          navix_generic::eval_generic_predicate(s_generic_pred, id, s_generic_n_base,
              s_generic_words_per_attr, s_attr_bitplanes, s_base_num_attrs);
      trace_eligible = __ballot_sync(0xffffffffu, exact);
      if (lane_id == 0u) {
        auto& visit = s_bridge_trace.visits[trace_base + b_cur];
        visit.flags |= 4u;
        visit.eligible_slots = trace_eligible;
        visit.consume_order = atomicAdd(&s_bridge_trace_order, 1u);
        visit.first_position = 0xffffffffu;
        auto& origin = s_bridge_trace.origins[trace_base + b_cur];
        const uint32_t parent_entry = parent_indices[s_bridge_parent[b_cur]];
        origin.source_parent = parent_entry == invalid_index ? invalid_index :
            internal_topk_list[parent_entry] & ~index_msb_1_mask;
        origin.visited_generation = s_visited_gen_tag;
      }
    }
#endif

#if NAVIX_PROFILE_STAGES
    const bool any_adjacency = __any_sync(0xffffffffu,
        s_use_edge64 != 0u ? g64_cur != 0xFFFFFFFFULL : g_cur != invalid_index);
    if (lane_id == 0u) {
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeRowsConsumed], 1ULL);
      atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kBridgeConsumedWithAdjacency],
                static_cast<unsigned long long>(any_adjacency));
    }
#endif
    // Consume bridge n:
#if NAVIX_STAGE_D_OPT
    if (two_hop_budget <= 32u) {
      const bool room = global_emit_count[0] < eff_emit_cap;
      IndexT grandchild = cur_child_id;
      bool valid = navix_prefetched_edge_valid(
        room, cur_sig_ok, cur_tag_word, cur_child_id, s_sig_mode_flags);
      if (global_emit_count[0] >= eff_emit_cap) {
        valid = false;
      }
#if NAVIX_BRIDGE_VISIT_TRACE
      const uint32_t trace_attempted = __ballot_sync(0xffffffffu, valid);
      bool trace_visited = false;
      bool trace_traversed = false;
      if (tracing && ((trace_eligible >> lane_id) & 1u) != 0u) {
#if NAVIX_GEN_VISITED_HASH
        trace_visited = hashmap::search_gen(visited_hashmap_ptr, visited_hash_bitlen,
                                           trace_child_id, s_visited_gen_tag);
#else
        trace_visited = hashmap::search<IndexT, 1>(
            visited_hashmap_ptr, visited_hash_bitlen, trace_child_id);
#endif
        trace_traversed = traversed_hashmap_ptr != nullptr &&
            hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, trace_child_id);
      }
      const uint32_t trace_visited_mask = __ballot_sync(0xffffffffu, trace_visited);
      const uint32_t trace_traversed_mask = __ballot_sync(0xffffffffu, trace_traversed);
      const uint32_t trace_new_mask = trace_eligible & ~trace_visited_mask & ~trace_traversed_mask;
#endif
      if (valid) {
#if NAVIX_GEN_VISITED_HASH
        if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, grandchild, s_visited_gen_tag) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#else
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#endif
      }
      const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
#if NAVIX_BRIDGE_VISIT_TRACE
      uint32_t trace_first_position = 0xffffffffu;
#endif
      if (valid_mask != 0) {
        uint32_t first_position = 0;
        if (lane_id == 0) {
          first_position = atomicAdd(global_emit_count, __popc(valid_mask));
        }
        first_position = __shfl_sync(0xffffffffu, first_position, 0);
#if NAVIX_BRIDGE_VISIT_TRACE
        trace_first_position = first_position;
#endif
        const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
        if (valid && first_position + rank < write_cap) {
          result_child_indices_ptr[first_position + rank] = grandchild;
        }
      }
#if NAVIX_BRIDGE_VISIT_TRACE
      if (tracing) {
        const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
        const uint32_t emitted = __ballot_sync(0xffffffffu,
            valid && trace_first_position + rank < write_cap);
        if (lane_id == 0u) {
          auto& visit = s_bridge_trace.visits[trace_base + b_cur];
          visit.new_slots = trace_new_mask;
          auto& origin = s_bridge_trace.origins[trace_base + b_cur];
          origin.visited_slots = trace_visited_mask;
          origin.traversed_slots = trace_traversed_mask;
          visit.attempted_slots = trace_attempted;
          visit.emitted_slots = emitted;
          visit.first_position = trace_first_position;
          if (trace_attempted != trace_eligible || emitted != valid_mask) visit.flags |= 8u;
          visit.reserved = valid_mask; // successful visited insertions, before output clipping
        }
      }
#endif
    } else {
      for (uint32_t base = 0; base < two_hop_budget; base += 32) {
        const bool room = global_emit_count[0] < eff_emit_cap;
        const uint32_t hop = base + lane_id;
        IndexT grandchild  = invalid_index;
        bool valid         = false;
        if (base == 0) {
          grandchild = cur_child_id;
          valid = navix_prefetched_edge_valid(
            room, cur_sig_ok, cur_tag_word, cur_child_id, s_sig_mode_flags);
        } else {
          if (room && hop < two_hop_budget && cur_row_may_match &&
              navix_bridge_edge_group_may_match(
                static_cast<uint32_t>(fh_cur), hop)) {
            const IndexT raw_edge = knn_graph[hop + (static_cast<int64_t>(knn_k) * fh_cur)];
            if (raw_edge != invalid_index) {
              grandchild = navix_unpack_edge_id(raw_edge);
              if (graph_size == 0 || grandchild < graph_size) {
                valid = navix_packed_edge_valid(
                  raw_edge, grandchild, q_sig_mask, s_sig_mode_flags, q_tag_bitset);
              }
            }
          }
        }
        if (global_emit_count[0] >= eff_emit_cap) {
          valid = false;
        }
        if (valid) {
#if NAVIX_GEN_VISITED_HASH
          if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, grandchild, s_visited_gen_tag) == 0 ||
              ((traversed_hashmap_ptr != nullptr) &&
               hashmap::search<IndexT, 1>(
                 traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
            valid = false;
          }
#else
          if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
              ((traversed_hashmap_ptr != nullptr) &&
               hashmap::search<IndexT, 1>(
                 traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
            valid = false;
          }
#endif
        }
        const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
        if (valid_mask != 0) {
          uint32_t first_position = 0;
          if (lane_id == 0) {
            first_position = atomicAdd(global_emit_count, __popc(valid_mask));
          }
          first_position = __shfl_sync(0xffffffffu, first_position, 0);
          const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
          if (valid && first_position + rank < write_cap) {
            result_child_indices_ptr[first_position + rank] = grandchild;
          }
        }
      }
    }
#else
    for (uint32_t base = 0; base < two_hop_budget; base += 32) {
      const bool room = global_emit_count[0] < eff_emit_cap;
      const uint32_t hop = base + lane_id;
      IndexT grandchild  = invalid_index;
      bool valid         = false;
      if (base == 0) {
        grandchild = cur_child_id;
        valid = navix_prefetched_edge_valid(
          room, cur_sig_ok, cur_tag_word, cur_child_id, s_sig_mode_flags);
      } else {
        if (room && cur_row_may_match && navix_bridge_edge_group_may_match(
              static_cast<uint32_t>(fh_cur), hop) && hop < two_hop_budget) {
          const IndexT raw_edge = knn_graph[hop + (static_cast<int64_t>(knn_k) * fh_cur)];
          if (raw_edge != invalid_index) {
            grandchild = navix_unpack_edge_id(raw_edge);
            if (graph_size == 0 || grandchild < graph_size) {
              valid = navix_packed_edge_valid(
                raw_edge, grandchild, q_sig_mask, s_sig_mode_flags, q_tag_bitset);
            }
          }
        }
      }
      if (global_emit_count[0] >= eff_emit_cap) {
        valid = false;
      }
      if (valid) {
#if NAVIX_GEN_VISITED_HASH
        if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, grandchild, s_visited_gen_tag) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#else
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#endif
      }
      const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
      if (valid_mask != 0) {
        uint32_t first_position = 0;
        if (lane_id == 0) {
          first_position = atomicAdd(global_emit_count, __popc(valid_mask));
        }
        first_position = __shfl_sync(0xffffffffu, first_position, 0);
        const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
        if (valid && first_position + rank < write_cap) {
          result_child_indices_ptr[first_position + rank] = grandchild;
        }
      }
    }
#endif
#elif NAVIX_HOIST_TAG_BASE
    const bool cur_id_ok = (lane_id < two_hop_budget) &&
                           (g_cur != invalid_index) &&
                           (graph_size == 0 || g_cur < graph_size);
    uint32_t cur_tag_word = 0u;
    if (cur_id_ok && q_tag_bitset != nullptr) {
      cur_tag_word = __ldg(&q_tag_bitset[g_cur >> 5]);
    }

    // Claim bridge n+1 and issue its row load BEFORE consuming g_cur.
    uint32_t b_nxt = 0;
    if (lane_id == 0) {
      b_nxt = atomicAdd(&s_next_bridge, 1u);
    }
    b_nxt = __shfl_sync(0xffffffffu, b_nxt, 0);
    IndexT fh_nxt = 0;
    IndexT g_nxt  = invalid_index;
    if (b_nxt < max_bridges) {
      fh_nxt = s_bridge_queue[b_nxt];
#if NAVIX_PROFILE_STAGES
      if (two_hop_budget != 0u) {
        navix_profile_bridge_row_loaded(two_hop_budget, 4u);
      }
#endif
      if (lane_id < two_hop_budget) {
        g_nxt = knn_graph[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt)];
      }
    }

    // Consume bridge n:
    for (uint32_t base = 0; base < two_hop_budget; base += 32) {
      const bool room = global_emit_count[0] < eff_emit_cap;
      const uint32_t hop = base + lane_id;
      IndexT grandchild  = invalid_index;
      bool valid         = false;
      if (base == 0) {
        grandchild = g_cur;
        if (room && cur_id_ok) {
          valid = (s_use_generic_filter != 0u)
                    ? navix_generic::eval_generic_predicate_prefetched(
                        s_generic_pred, g_cur, s_generic_n_base, s_generic_words_per_attr, cur_tag_word, s_attr_bitplanes, s_base_num_attrs)
                    : (((cur_tag_word >> (g_cur & 31u)) & 1u) != 0u);
        }
      } else {
        if (room && hop < two_hop_budget) {
          grandchild = knn_graph[hop + (static_cast<int64_t>(knn_k) * fh_cur)];
          valid = grandchild != invalid_index && (graph_size == 0 || grandchild < graph_size) &&
                  navix_check_hoisted_tag(grandchild, q_tag_bitset);
        }
      }
      if (valid) {
#if NAVIX_GEN_VISITED_HASH
        if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, grandchild, s_visited_gen_tag) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#else
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#endif
      }
      const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
      if (valid_mask != 0) {
        uint32_t first_position = 0;
        if (lane_id == 0) {
          first_position = atomicAdd(global_emit_count, __popc(valid_mask));
        }
        first_position = __shfl_sync(0xffffffffu, first_position, 0);
        const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
        if (valid && first_position + rank < write_cap) {
          result_child_indices_ptr[first_position + rank] = grandchild;
        }
      }
    }
#else
    // Claim bridge n+1 and issue its row load BEFORE consuming g_cur.
    uint32_t b_nxt = 0;
    if (lane_id == 0) {
      b_nxt = atomicAdd(&s_next_bridge, 1u);
    }
    b_nxt = __shfl_sync(0xffffffffu, b_nxt, 0);
    IndexT fh_nxt = 0;
    IndexT g_nxt  = invalid_index;
    if (b_nxt < max_bridges) {
      fh_nxt = s_bridge_queue[b_nxt];
      if (lane_id < two_hop_budget) {
        g_nxt = knn_graph[lane_id + (static_cast<int64_t>(knn_k) * fh_nxt)];
      }
    }

    // Consume bridge n: identical body to baseline, chunk 0 uses prefetched g_cur.
    for (uint32_t base = 0; base < two_hop_budget; base += 32) {
      const bool room = global_emit_count[0] < eff_emit_cap;
      const uint32_t hop = base + lane_id;
      IndexT grandchild  = invalid_index;
      bool valid         = false;
      if (room && hop < two_hop_budget) {
        grandchild = (base == 0) ? g_cur
                                 : knn_graph[hop + (static_cast<int64_t>(knn_k) * fh_cur)];
        valid = grandchild != invalid_index && (graph_size == 0 || grandchild < graph_size) &&
                sample_filter<SourceIndexT>(
                  filter_query_id, to_source_index(grandchild), filter_payload.sample_filter_data());
      }
      if (valid) {
#if NAVIX_GEN_VISITED_HASH
        if (hashmap::insert_gen(visited_hashmap_ptr, visited_hash_bitlen, grandchild, s_visited_gen_tag) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#else
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
            ((traversed_hashmap_ptr != nullptr) &&
             hashmap::search<IndexT, 1>(
               traversed_hashmap_ptr, traversed_hash_bitlen, grandchild))) {
          valid = false;
        }
#endif
      }
      const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
      if (valid_mask != 0) {
        uint32_t first_position = 0;
        if (lane_id == 0) {
          first_position = atomicAdd(global_emit_count, __popc(valid_mask));
        }
        first_position = __shfl_sync(0xffffffffu, first_position, 0);
        const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
        if (valid && first_position + rank < write_cap) {
          result_child_indices_ptr[first_position + rank] = grandchild;
        }
      }
    }
#endif
#if NAVIX_STAGE_D_PREFETCH2
    b_cur = b_nxt1;
    fh_cur = fh_nxt1;
    g_cur = g_nxt1;
    g64_cur = g64_nxt1;
    cur_row_may_match = nxt1_row_may_match;
    b_nxt1 = b_nxt;
    fh_nxt1 = fh_nxt;
    g_nxt1 = g_nxt;
    g64_nxt1 = g64_nxt;
    nxt1_row_may_match = nxt_row_may_match;
#else
    b_cur = b_nxt;
    fh_cur = fh_nxt;
    g_cur = g_nxt;
    g64_cur = g64_nxt;
    cur_row_may_match = nxt_row_may_match;
#endif
  }
#if NAVIX_DIAGNOSTIC
  if (lane_id == 0) {
    s_warp_done_d[warp_id] = clock64();
  }
#endif
  __syncthreads();
#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_e_start = (threadIdx.x == 0) ? clock64() : 0ULL;
  if (threadIdx.x == 0) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kStageD2Hop],
              static_cast<unsigned long long>(prof_t_e_start - prof_t_d_start));
  }
#endif

#if NAVIX_BRIDGE_VISIT_TRACE
  if (tracing) {
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) {
      s_bridge_trace.candidates_after[trace_base + i] = result_child_indices_ptr[i];
    }
  }
  __syncthreads();
#endif

  // The candidates were inserted before compaction, so only distances remain. Invalid slots
  // receive an upper-bound distance and are ignored by the normal CAGRA merge.

  const auto team_size_bits = smem_desc->team_size_bitshift_from_smem();
#if NAVIX_ADAPTIVE_BUDGET
  const uint32_t actual_k   = min(global_emit_count[0], write_cap);
#else
  const uint32_t actual_k   = min(global_emit_count[0], num_k);
#endif
  const auto max_i          = raft::round_up_safe(actual_k, device::warp_size >> team_size_bits);
  const auto args           = smem_desc->args.load();
  const bool lead_lane      = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i;
       i += blockDim.x >> team_size_bits) {
    const bool valid_i = i < actual_k;
    const IndexT child = valid_i ? result_child_indices_ptr[i] : invalid_index;
    const auto per_thread =
      (child != invalid_index)
        ? cuvs::neighbors::cagra::detail::compute_distance_per_thread<DataT, IndexT, DistanceT>(
            args, child)
        : (lead_lane ? raft::upper_bound<DistanceT>() : 0);
    const DistanceT child_dist = device::team_sum(per_thread, team_size_bits);
    __syncwarp();
    if (valid_i && lead_lane) { result_child_distances_ptr[i] = child_dist; }
  }
#if NAVIX_PROFILE_STAGES
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t prof_t_e_end = clock64();
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kStageEDist],
              static_cast<unsigned long long>(prof_t_e_end - prof_t_e_start));
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kTotalCandidates],
              static_cast<unsigned long long>(actual_k));
  }
#endif
}

}  // namespace cuvs::neighbors::cagra::detail::device
