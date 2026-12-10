/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Device-only helpers - split out to avoid pulling host launcher code into JIT translation units
#include "search_single_cta_device_helpers.cuh"

// neighbors_device_intrinsics / memory_ops come via search_single_cta_device_helpers.cuh
#include "../hashmap.hpp"
#include "../multi_partition_desc.hpp"
#include "../topk_by_radix.cuh"

#include <raft/core/operators.hpp>      // For raft::shfl_xor
#include <raft/util/integer_utils.hpp>  // For raft::round_up_safe
#include <raft/util/pow2_utils.cuh>

#include <cub/warp/warp_scan.cuh>

#include <cuda/atomic>
#include <cuda/std/atomic>

#include <cassert>  // For assert()

#ifdef _CLK_BREAKDOWN
#include <cstdio>  // For printf() in debug mode
#endif

// Include extern function declarations before namespace so they're available to kernel definitions
#include "cagra_filter_payload.cuh"
#include "extern_device_functions.cuh"
// Include shared JIT device functions
#include "device_common_jit.cuh"

namespace cuvs::neighbors::cagra::detail::single_cta_search {

// Sample filter extern function
// sample_filter is declared in extern_device_functions.cuh
using cuvs::neighbors::detail::sample_filter;

#if NAVIX_HOIST_TAG_BASE
using cuvs::neighbors::cagra::detail::device::navix_check_hoisted_tag;
#endif

#if NAVIX_WARP_SYNC_OR
template <bool TOPK_BY_BITONIC_SORT, class INDEX_T>
RAFT_DEVICE_INLINE_FUNCTION bool pickup_next_parents_readonly(
  INDEX_T* const next_parent_indices,
  INDEX_T* const internal_topk_indices,
  const std::size_t internal_topk_size,
  const std::uint32_t search_width)
{
  constexpr unsigned full_mask = 0xffffffffu;
  constexpr INDEX_T index_msb_1_mask = utils::gen_index_msb_1_mask<INDEX_T>::value;
  constexpr INDEX_T invalid_index = utils::get_max_value<INDEX_T>();
  const unsigned lane = threadIdx.x & 31u;

  if (search_width == 0) { return true; }

  for (std::uint32_t i = lane; i < search_width; i += 32) {
    next_parent_indices[i] = invalid_index;
  }
  __syncwarp(full_mask);

  std::uint32_t itopk_max = internal_topk_size;
  if (itopk_max % 32) { itopk_max += 32 - (itopk_max % 32); }
  std::uint32_t num_new_parents = 0;

  for (std::uint32_t j = lane; j < itopk_max; j += 32) {
    std::uint32_t jj = j;
    if (TOPK_BY_BITONIC_SORT) { jj = device::swizzling(j); }
    INDEX_T index = invalid_index;
    int new_parent = 0;
    if (j < internal_topk_size) {
      index = internal_topk_indices[jj];
      if ((index & index_msb_1_mask) == 0) {
        new_parent = 1;
      }
    }
    const std::uint32_t ballot_mask = __ballot_sync(full_mask, new_parent);
    if (new_parent) {
      const auto i = __popc(ballot_mask & ((1u << lane) - 1u)) + num_new_parents;
      if (i < search_width) {
        next_parent_indices[i] = jj;
#if NAVIX_PHASE_H
        if (s_all_seeds_valid != 0u) {
          internal_topk_indices[jj] = index | index_msb_1_mask;
        }
#endif
      }
    }
    num_new_parents += __popc(ballot_mask);
    if (num_new_parents >= search_width) { break; }
  }
  __syncwarp(full_mask);

  return (num_new_parents == 0);
}
#endif

// JIT versions of compute_distance_to_random_nodes and compute_distance_to_child_nodes
// are now shared in device_common_jit.cuh - use fully qualified names
using cuvs::neighbors::cagra::detail::device::compute_distance_to_child_nodes_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_child_nodes_navix_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_random_nodes_jit;

// JIT search_core - setup_workspace/compute_distance via function pointers
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename BitsetT = cagra_bitset<SourceIndexT>>
__device__ __forceinline__ void search_core(
  uintptr_t result_indices_ptr,
  DistanceT* const result_distances_ptr,
  const std::uint32_t top_k,
  const DataT* const queries_ptr,
  const IndexT* const knn_graph,
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_in,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  cagra_sample_filter<SourceIndexT> filter_payload,
  const IndexT graph_size = 0)  // Original number of bits
{
  using LOAD_T = device::LOAD_128BIT_T;

  // Maps a graph node id to its source index (for output and filtering). The multi-partition bit
  // offset is NOT folded in here — it applies only to the bitset test below, not to output indices.
  auto to_source_index = [source_indices_ptr](IndexT x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };

#ifdef _CLK_BREAKDOWN
  std::uint64_t clk_init                 = 0;
  std::uint64_t clk_compute_1st_distance = 0;
  std::uint64_t clk_topk                 = 0;
  std::uint64_t clk_reset_hash           = 0;
  std::uint64_t clk_pickup_parents       = 0;
  std::uint64_t clk_restore_hash         = 0;
  std::uint64_t clk_compute_distance     = 0;
  std::uint64_t clk_start;
#define _CLK_START() clk_start = clock64()
#define _CLK_REC(V)  V += clock64() - clk_start;
#else
#define _CLK_START()
#define _CLK_REC(V)
#endif
  _CLK_START();

  extern __shared__ uint8_t smem[];

  // Layout of result_buffer
  const auto result_buffer_size    = internal_topk + (search_width * graph_degree);
  const auto result_buffer_size_32 = raft::round_up_safe<uint32_t>(result_buffer_size, 32);
  const auto small_hash_size       = hashmap::get_size(small_hash_bitlen);

  // Get dim and smem_ws_size directly from base descriptor
  uint32_t dim                   = dataset_desc->args.dim;
  uint32_t smem_ws_size_in_bytes = dataset_desc->smem_ws_size_in_bytes();

  auto* __restrict__ result_indices_buffer =
    reinterpret_cast<IndexT*>(smem + smem_ws_size_in_bytes);
  auto* __restrict__ result_distances_buffer =
    reinterpret_cast<DistanceT*>(result_indices_buffer + result_buffer_size_32);
  auto* __restrict__ visited_hash_buffer =
    reinterpret_cast<IndexT*>(result_distances_buffer + result_buffer_size_32);
  auto* __restrict__ parent_list_buffer =
    reinterpret_cast<IndexT*>(visited_hash_buffer + small_hash_size);
  auto* __restrict__ topk_ws = reinterpret_cast<std::uint32_t*>(parent_list_buffer + search_width);
  auto* terminate_flag       = reinterpret_cast<std::uint32_t*>(topk_ws + 3);
  auto* __restrict__ navix_valid_counts = reinterpret_cast<std::uint32_t*>(terminate_flag + 1);
  auto* __restrict__ navix_global_emit_count = navix_valid_counts + search_width;
  auto* __restrict__ navix_first_hops = reinterpret_cast<IndexT*>(navix_global_emit_count + search_width);
  auto* __restrict__ smem_work_ptr      = navix_valid_counts;
  if (filter_payload.navix_enabled != 0) {
    smem_work_ptr = reinterpret_cast<std::uint32_t*>(navix_first_hops + search_width * graph_degree);
  }

  // A flag for filtering.
  auto filter_flag = terminate_flag;

  // Init hashmap pointer
  IndexT* local_visited_hashmap_ptr;
  if (small_hash_bitlen) {
    local_visited_hashmap_ptr = visited_hash_buffer;
  } else {
    local_visited_hashmap_ptr = visited_hashmap_ptr + (hashmap::get_size(hash_bitlen) * blockIdx.y);
  }

#if NAVIX_PERSISTENT_WORKERS
  const auto* fctx_p = static_cast<const cuvs::neighbors::detail::FilterContext*>(
    filter_payload.sample_filter_data());
  const bool is_persistent = (fctx_p != nullptr && fctx_p->persistent_workers > 0u);
  if (is_persistent) {
    for (uint32_t i = threadIdx.x; i < hashmap::get_size(hash_bitlen); i += blockDim.x) {
      local_visited_hashmap_ptr[i] = 0u;
    }
    __syncthreads();
  }

  __shared__ uint32_t s_claimed_q;
  for (uint32_t worker_gen = 1u; ; ++worker_gen) {
    uint32_t query_id;
    if (is_persistent) {
      if (threadIdx.x == 0) {
        s_claimed_q = atomicAdd(fctx_p->d_next_query, 1u);
      }
      __syncthreads();
      if (s_claimed_q >= fctx_p->total_queries) {
        break;
      }
#if NAVIX_PHASE_H
      query_id = (fctx_p->sorted_qids != nullptr)
                     ? __ldg(&fctx_p->sorted_qids[s_claimed_q])
                     : s_claimed_q;
#else
      query_id = s_claimed_q;
#endif
      if (worker_gen == 4095u) {
        for (uint32_t i = threadIdx.x; i < hashmap::get_size(hash_bitlen); i += blockDim.x) {
          local_visited_hashmap_ptr[i] = 0u;
        }
        __syncthreads();
        worker_gen = 1u;
      }
#if NAVIX_PHASE_H
      if (threadIdx.x == 0) {
        s_visited_gen_tag = worker_gen << 20u;
      }
      __syncthreads();
#endif
    } else {
      if (worker_gen > 1u) break;
      query_id = query_id_in;
    }
#else
  const uint32_t query_id = query_id_in;
#endif

#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_q_start = (threadIdx.x == 0) ? clock64() : 0ULL;
#endif
  auto smem_desc =
    setup_workspace<DataT, IndexT, DistanceT>(dataset_desc, smem, queries_ptr, query_id);

  if (threadIdx.x == 0) {
    terminate_flag[0] = 0;
    topk_ws[0]        = ~0u;
  }

#if NAVIX_GEN_VISITED_HASH
  if (s_visited_gen_tag == 0u) {
    hashmap::init(local_visited_hashmap_ptr, hash_bitlen, 0);
  }
#else
  hashmap::init(local_visited_hashmap_ptr, hash_bitlen, 0);
#endif
  for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) {
    s_expanded_bridges[i] = ~0u;
  }
#if NAVIX_REGION_LOCAL_LOOKUP
  const auto* region_ctx = static_cast<const cuvs::neighbors::detail::FilterContext*>(
      filter_payload.sample_filter_data());
  if (region_ctx != nullptr && region_ctx->region_local_lookup != 0u) {
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) {
      s_region_state[i] = 0xFFFFFFFFFFFFFFFFULL;
    }
  }
#endif
#if NAVIX_HOIST_TAG_BASE
  if (threadIdx.x == 0) {
    const auto* fctx = static_cast<const cuvs::neighbors::detail::FilterContext*>(
      filter_payload.sample_filter_data());
    const uint32_t q_global = query_id + query_id_offset;
#if NAVIX_BRIDGE_VISIT_TRACE
    s_bridge_trace = fctx->bridge_visit_trace;
#endif
    s_use_generic_filter = fctx->use_generic_filter;
#if NAVIX_BRIDGE_POSITION_MASKS
    s_bridge_mask_words = nullptr;
    s_bridge_mask_stride = fctx->bridge_masks.attribute_major != 0u ? fctx->generic_filter.n_base : 1u;
    s_bridge_mask_row_stride = fctx->bridge_masks.attribute_major != 0u ? 1u : fctx->bridge_masks.num_slots;
    s_bridge_mask_exact = 0u;
    s_bridge_mask_words_per_row = 0u;
#if NAVIX_BRIDGE_EMPTY_ONLY
    s_bridge_empty_rows = fctx->bridge_empty_rows;
#if NAVIX_BRIDGE_QUEUE_COMPACTION
    s_bridge_compaction_active = 0u;
    if (fctx->use_generic_filter != 0u && s_bridge_empty_rows.enabled != 0u &&
        s_bridge_empty_rows.queue_compaction != 0u) {
      bool categorical_only = true;
      const auto& compact_predicate = fctx->generic_filter.query_preds[q_global];
      for (uint32_t ci = 0u; ci < compact_predicate.num_clauses; ++ci) {
        categorical_only &= compact_predicate.clauses[ci].num_range_clauses == 0u;
      }
      s_bridge_compaction_active = s_bridge_empty_rows.queue_compaction == 1u || categorical_only;
    }
#endif
#endif
#endif
    if (s_use_generic_filter != 0u) {
      s_generic_pred = fctx->generic_filter.query_preds[q_global];
#if NAVIX_BRIDGE_POSITION_MASKS
      const bool use_masks = fctx->bridge_masks.mode == 1u ||
          (fctx->bridge_masks.mode == 2u && s_generic_pred.legacy_or_mode == 0u &&
           (s_generic_pred.num_clauses > 1u || s_generic_pred.clauses[0].num_cat_attrs > 1u));
      if (use_masks) {
        s_bridge_mask_words = fctx->bridge_masks.words;
#if !NAVIX_BRIDGE_EMPTY_ONLY
        s_bridge_mask_exact = 1u;
#endif
        for (uint32_t ci = 0u; ci < s_generic_pred.num_clauses; ++ci) {
          if (s_generic_pred.clauses[ci].num_range_clauses != 0u) s_bridge_mask_exact = 0u;
          for (uint32_t ai = 0u; ai < s_generic_pred.clauses[ci].num_cat_attrs; ++ai) {
            const uint32_t attr = s_generic_pred.clauses[ci].cat_attr_ids[ai];
            const uint32_t slot = fctx->bridge_masks.attribute_slots == nullptr ? 0xffffffffu : fctx->bridge_masks.attribute_slots[attr];
            s_bridge_mask_slots[ci * navix_generic::kMaxClauseCats + ai] = slot;
            s_bridge_mask_words_per_row += slot != 0xffffffffu;
            if (slot == 0xffffffffu) s_bridge_mask_exact = 0u;
          }
        }
      }
#endif
      s_attr_bitplanes = fctx->generic_filter.attr_bitplanes;
      s_base_num_attrs = fctx->generic_filter.base_num_attrs;
      s_graph64 = fctx->generic_filter.graph64;
      s_hop2_bloom64 = fctx->generic_filter.hop2_bloom64;
      s_hop2_group_bloom64 = fctx->generic_filter.hop2_group_bloom64;
      s_hop2_group_row_bloom64 = fctx->generic_filter.hop2_group_row_bloom64;
      s_hop2_group_size = fctx->generic_filter.hop2_group_size;
      s_hop2_group_shift = fctx->generic_filter.hop2_group_shift;
      s_generic_n_base = fctx->generic_filter.n_base;
      s_generic_words_per_attr = fctx->generic_filter.words_per_attr;
      s_use_edge64 = fctx->generic_filter.use_edge64;
      s_query_tag_bitset =
        (s_generic_pred.num_clauses == 1u && s_generic_pred.clauses[0].num_cat_attrs > 0u)
          ? (fctx->generic_filter.attr_bitplanes +
             static_cast<size_t>(s_generic_pred.clauses[0].cat_attr_ids[0]) * fctx->generic_filter.words_per_attr)
          : nullptr;
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
      s_query_sig_mask = s_generic_pred.clauses[0].q_bloom12_shifted;
      s_sig_mode_flags = 1u;  // exact AND Bloom check; never skip exact verification
#endif
    } else {
      s_graph64 = nullptr;
      s_hop2_bloom64 = nullptr;
      s_hop2_group_bloom64 = nullptr;
      s_hop2_group_row_bloom64 = nullptr;
      s_hop2_group_size = 0u;
      s_hop2_group_shift = 0u;
      s_use_edge64 = 0u;
      const uint32_t q_tag = __ldg(&fctx->query_tags[q_global]);
      s_query_tag_bitset = fctx->tag_bitsets + static_cast<size_t>(q_tag) * 31250u;
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
      s_query_sig_mask = __ldg(&fctx->query_sig_masks[q_global]);
      s_sig_mode_flags = fctx->sig_mode_flags;
#endif
    }
#if NAVIX_TOP_M_CUTOFF
    s_packed_parent_edge_caps = fctx->packed_parent_edge_caps;
    s_deficit_scale = fctx->deficit_scale;
    s_emit_cap = fctx->emit_cap;
    s_packed_parent_fanout = fctx->packed_parent_fanout;
    s_ordered_bridge_queue = fctx->ordered_bridge_queue;
#endif
#if NAVIX_ADAPTIVE_BUDGET
    s_emit_early = fctx->emit_early;
    s_emit_late = fctx->emit_late;
    s_budget_early = fctx->budget_early;
    s_budget_late = fctx->budget_late;
    s_iter_split = fctx->iter_split;
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_PARENT_RANK_CAP_INIT_V1 */
    s_rank_split = fctx->rank_split & 0xFFFFu;
/* G0_SHARED_CORRECTION_END */
    s_hard_wave_clamp = fctx->hard_wave_clamp;
    s_navix_iter = 0u;
#endif
#if NAVIX_PHASE_H
    s_seed_pickup = fctx->seed_pickup;
    s_seed_tag_probes = fctx->seed_tag_probes;
    s_all_seeds_valid = (fctx->seed_tag_probes > 0u &&
                         (s_use_generic_filter != 0u || s_query_tag_bitset != nullptr)) ? 1u : 0u;
#if !NAVIX_PERSISTENT_WORKERS
    s_visited_gen_tag = 0u;
#endif
#endif
  }
#endif
  __syncthreads();
  _CLK_REC(clk_init);
#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_after_init = (threadIdx.x == 0) ? clock64() : 0ULL;
  if (threadIdx.x == 0) {
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kInit],
              static_cast<unsigned long long>(prof_t_after_init - prof_t_q_start));
  }
#endif

  // compute distance to randomly selecting nodes using JIT version
  _CLK_START();
  const IndexT* const local_seed_ptr =
    (seed_ptr != nullptr && num_seeds > 0u)
      ? seed_ptr + (static_cast<size_t>(num_seeds) * static_cast<size_t>(query_id))
      : nullptr;
  // Get dataset_size directly from base descriptor
  IndexT dataset_size = smem_desc->size;
  compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(result_indices_buffer,
                                                                 result_distances_buffer,
                                                                 smem_desc,
                                                                 result_buffer_size,
                                                                 num_distilation,
                                                                 rand_xor_mask,
                                                                 local_seed_ptr,
                                                                 num_seeds,
                                                                 local_visited_hashmap_ptr,
                                                                 hash_bitlen,
                                                                 (IndexT*)nullptr,
                                                                 0,
                                                                 0,
                                                                 1,
                                                                 graph_size);
  __syncthreads();
  _CLK_REC(clk_compute_1st_distance);
#if NAVIX_PROFILE_STAGES
  if (threadIdx.x == 0) {
    const uint64_t prof_t_after_seed = clock64();
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kSeed1stDist],
              static_cast<unsigned long long>(prof_t_after_seed - prof_t_after_init));
  }
#endif

  std::uint32_t iter = 0;
#if NAVIX_FAST_SORT_BARRIERS
  uint32_t prev_actual_k = search_width * graph_degree;
#endif
#if NAVIX_WARP_SYNC_OR
  bool warp0_has_filter = false;
#endif
#if NAVIX_PHASE_H
  float adapt_prev_d10 = static_cast<float>(utils::get_max_value<DistanceT>());
  std::uint32_t adapt_stable = 0u;
#endif
  while (1) {
#if NAVIX_WARP_SYNC_OR
    const bool last_iteration = (iter + 1 == max_iteration);
    bool no_new_parents = false;
#endif
#if NAVIX_PHASE_H
    std::uint32_t eff_search_width = search_width;
    if (fctx_p != nullptr && fctx_p->dynamic_w_packed != 0u) {
      const std::uint32_t w_early = fctx_p->dynamic_w_packed & 0xFFFFu;
      const std::uint32_t w_split = fctx_p->dynamic_w_packed >> 16u;
      if (iter < w_split && w_early > 0u && w_early <= search_width) {
        eff_search_width = w_early;
      }
    }
#else
    const std::uint32_t eff_search_width = search_width;
#endif
    // sort
    if constexpr (TOPK_BY_BITONIC_SORT) {
      assert(blockDim.x >= 64);
      const bool bitonic_sort_and_full_multi_warps = (max_candidates > 128) ? true : false;

      // reset small-hash table.
      if ((iter + 1) % small_hash_reset_interval == 0) {
        _CLK_START();
        unsigned hash_start_tid;
        if (blockDim.x == 32) {
          hash_start_tid = 0;
        } else if (blockDim.x == 64) {
          if (bitonic_sort_and_full_multi_warps || BITONIC_SORT_AND_MERGE_MULTI_WARPS) {
            hash_start_tid = 0;
          } else {
            hash_start_tid = 32;
          }
        } else {
          if (bitonic_sort_and_full_multi_warps || BITONIC_SORT_AND_MERGE_MULTI_WARPS) {
            hash_start_tid = 64;
          } else {
            hash_start_tid = 32;
          }
        }
        hashmap::init(local_visited_hashmap_ptr, hash_bitlen, hash_start_tid);
        _CLK_REC(clk_reset_hash);
      }

#if NAVIX_WARP_SYNC_OR
      if (threadIdx.x < 32) {
        _CLK_START();
#if NAVIX_PROFILE_STAGES
        const uint64_t prof_t_topk0 = (threadIdx.x == 0) ? clock64() : 0ULL;
#endif

        // Compact invalid entries if flagged in prior iteration
        if (warp0_has_filter) {
          for (unsigned i = 0; i < search_width; i++) {
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_MOVE_INVALID_CALL_WARP_SYNC_V1 */
            move_invalid_to_end_of_list<IndexT, TOPK_BY_BITONIC_SORT>(
              result_indices_buffer, result_distances_buffer, internal_topk);
/* G0_SHARED_CORRECTION_END */
            __syncwarp(0xffffffffu);
          }
        }

#if NAVIX_PHASE_H
        const std::uint32_t cur_num_cands = (iter == 0) ? ((s_seed_pickup <= internal_topk) ? 0u : (s_seed_pickup - internal_topk)) : prev_actual_k;
        const std::uint32_t cur_max_cands = (cur_num_cands <= 32u) ? 32u : ((cur_num_cands <= 64u) ? 64u : max_candidates);
        topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
          result_distances_buffer,
          result_indices_buffer,
          max_itopk,
          internal_topk,
          result_distances_buffer + internal_topk,
          result_indices_buffer + internal_topk,
          cur_max_cands,
          cur_num_cands,
          topk_ws,
          (iter == 0));
#elif NAVIX_FAST_SORT_BARRIERS
        const std::uint32_t cur_num_cands = (iter == 0) ? (search_width * graph_degree) : prev_actual_k;
        const std::uint32_t cur_max_cands = (iter == 0) ? max_candidates : ((cur_num_cands <= 64u) ? 64u : max_candidates);
        topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
          result_distances_buffer,
          result_indices_buffer,
          max_itopk,
          internal_topk,
          result_distances_buffer + internal_topk,
          result_indices_buffer + internal_topk,
          cur_max_cands,
          cur_num_cands,
          topk_ws,
          (iter == 0));
#else
        topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
          result_distances_buffer,
          result_indices_buffer,
          max_itopk,
          internal_topk,
          result_distances_buffer + internal_topk,
          result_indices_buffer + internal_topk,
          max_candidates,
          search_width * graph_degree,
          topk_ws,
          (iter == 0));
#endif
        __syncwarp(0xffffffffu);
        _CLK_REC(clk_topk);
#if NAVIX_PROFILE_STAGES
        const uint64_t prof_t_topk1 = (threadIdx.x == 0) ? clock64() : 0ULL;
        if (threadIdx.x == 0) {
          atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kTopkSort],
                    static_cast<unsigned long long>(prof_t_topk1 - prof_t_topk0));
        }
#endif

        if (!last_iteration) {
          _CLK_START();
#if NAVIX_PROFILE_STAGES
          const uint64_t prof_t_pick0 = (threadIdx.x == 0) ? clock64() : 0ULL;
#endif
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_PARENT_RANK_CAP_PICKUP_V1 */
          const auto* fctx_prc = static_cast<const cuvs::neighbors::detail::FilterContext*>(
            filter_payload.sample_filter_data());
          const std::uint32_t cfg_parent_rank_cap =
            (fctx_prc != nullptr) ? (fctx_prc->rank_split >> 16u) : 0u;
          const std::uint32_t eff_parent_rank_cap =
            (cfg_parent_rank_cap > 0u && cfg_parent_rank_cap < internal_topk)
              ? cfg_parent_rank_cap
              : internal_topk;
          no_new_parents = pickup_next_parents_readonly<true, IndexT>(
            parent_list_buffer,
            result_indices_buffer,
            eff_parent_rank_cap,
            eff_search_width);
/* G0_SHARED_CORRECTION_END */
#if NAVIX_PHASE_H
          if (threadIdx.x == 0u && fctx_prc != nullptr &&
              fctx_prc->adaptive_stop_packed != 0u && internal_topk >= 32u) {
            const std::uint32_t t_min = fctx_prc->adaptive_stop_packed & 0xFFFFu;
            const std::uint32_t patience = fctx_prc->adaptive_stop_packed >> 16u;
            const float d10 = static_cast<float>(result_distances_buffer[device::swizzling(9u)]);
            const float d32 = static_cast<float>(result_distances_buffer[device::swizzling(31u)]);
            const float d_last =
              static_cast<float>(result_distances_buffer[device::swizzling(internal_topk - 1u)]);
            if (d10 < adapt_prev_d10 - 1e-5f * fmaxf(d10, 1.0f)) {
              adapt_prev_d10 = d10;
              adapt_stable = 0u;
            } else {
              ++adapt_stable;
            }
            if ((iter + 1u) >= t_min && adapt_stable >= patience &&
                d_last < static_cast<float>(utils::get_max_value<DistanceT>()) &&
                d10 > 0.0f && d32 >= fctx_prc->adaptive_stop_ratio * d10) {
              no_new_parents = true;
            }
          }
#endif
          _CLK_REC(clk_pickup_parents);
#if NAVIX_PROFILE_STAGES
          if (threadIdx.x == 0) {
            const uint64_t prof_t_pick1 = clock64();
            atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kPickupParents],
                      static_cast<unsigned long long>(prof_t_pick1 - prof_t_pick0));
          }
#endif
        }
      }
#else
      // topk with bitonic sort
      _CLK_START();
      // For JIT version, we always check filter_flag at runtime since sample_filter is extern
      if (*filter_flag != 0) {
        // Move the filtered out index to the end of the itopk list
        for (unsigned i = 0; i < search_width; i++) {
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_MOVE_INVALID_CALL_LEGACY_V1 */
          move_invalid_to_end_of_list<IndexT, TOPK_BY_BITONIC_SORT>(
            result_indices_buffer, result_distances_buffer, internal_topk);
/* G0_SHARED_CORRECTION_END */
        }
        if (threadIdx.x == 0) { *terminate_flag = 0; }
      }
#if NAVIX_PHASE_H
      const std::uint32_t cur_num_cands = (iter == 0) ? ((s_seed_pickup <= internal_topk) ? 0u : (s_seed_pickup - internal_topk)) : prev_actual_k;
      const std::uint32_t cur_max_cands = (cur_num_cands <= 32u) ? 32u : ((cur_num_cands <= 64u) ? 64u : max_candidates);
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        cur_max_cands,
        cur_num_cands,
        topk_ws,
        (iter == 0));
#elif NAVIX_FAST_SORT_BARRIERS
      const std::uint32_t cur_num_cands = (iter == 0) ? (search_width * graph_degree) : prev_actual_k;
      const std::uint32_t cur_max_cands = (iter == 0) ? max_candidates : ((cur_num_cands <= 64u) ? 64u : max_candidates);
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        cur_max_cands,
        cur_num_cands,
        topk_ws,
        (iter == 0));
#else
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        max_candidates,
        search_width * graph_degree,
        topk_ws,
        (iter == 0));
#endif
      __syncthreads();
      _CLK_REC(clk_topk);
#endif
    } else {
      _CLK_START();
      // topk with radix block sort
      topk_by_radix_sort<IndexT>{}(max_itopk,
                                   internal_topk,
                                   result_buffer_size,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   nullptr,
                                   topk_ws,
                                   true,
                                   smem_work_ptr);
      _CLK_REC(clk_topk);

      // reset small-hash table
      if ((iter + 1) % small_hash_reset_interval == 0) {
        _CLK_START();
        hashmap::init(local_visited_hashmap_ptr, hash_bitlen);
        _CLK_REC(clk_reset_hash);
      }
    }
#if NAVIX_WARP_SYNC_OR
    if (last_iteration) {
      __syncthreads();
      break;
    }
    const bool terminate = (__syncthreads_or(no_new_parents) != 0);
    if (terminate && iter >= min_iteration) {
      break;
    }
#else
#if !NAVIX_FAST_SORT_BARRIERS
    __syncthreads();
#endif

    if (iter + 1 == max_iteration) { break; }

    // pick up next parents
    if (threadIdx.x < 32) {
      _CLK_START();
      pickup_next_parents<TOPK_BY_BITONIC_SORT, IndexT>(
        terminate_flag, parent_list_buffer, result_indices_buffer, internal_topk, search_width);
      _CLK_REC(clk_pickup_parents);
    }

    // restore small-hash table by putting internal-topk indices in it
    if ((iter + 1) % small_hash_reset_interval == 0) {
      const unsigned first_tid = ((blockDim.x <= 32) ? 0 : 32);
      _CLK_START();
      hashmap_restore(
        local_visited_hashmap_ptr, hash_bitlen, result_indices_buffer, internal_topk, first_tid);
      _CLK_REC(clk_restore_hash);
    }
#if !NAVIX_FAST_SORT_BARRIERS
    __syncthreads();
#endif

    if (*terminate_flag && iter >= min_iteration) { break; }

#if !NAVIX_FAST_SORT_BARRIERS
    __syncthreads();
#endif
#endif
    // compute the norms between child nodes and query node using JIT version
    _CLK_START();
    if (filter_payload.navix_enabled != 0) {
      compute_distance_to_child_nodes_navix_jit<IndexT, DistanceT, DataT, SourceIndexT>(
        result_indices_buffer + internal_topk,
        result_distances_buffer + internal_topk,
        smem_desc,
        knn_graph,
        graph_degree,
        graph_size,
        local_visited_hashmap_ptr,
        hash_bitlen,
        (IndexT*)nullptr,
        0u,
        parent_list_buffer,
        result_indices_buffer,
        eff_search_width,
        source_indices_ptr,
        query_id,
        navix_valid_counts,
        navix_global_emit_count,
        navix_first_hops,
        filter_payload);
    } else {
      compute_distance_to_child_nodes_jit<IndexT, DistanceT, DataT>(
        result_indices_buffer + internal_topk,
        result_distances_buffer + internal_topk,
        smem_desc,
        knn_graph,
        graph_degree,
        local_visited_hashmap_ptr,
        hash_bitlen,
        (IndexT*)nullptr,
        0u,
        parent_list_buffer,
        result_indices_buffer,
        eff_search_width);
    }
    // Critical: __syncthreads() must be reached by ALL threads
    // If any thread is stuck in compute_distance_to_child_nodes_jit, this will hang
    __syncthreads();
    _CLK_REC(clk_compute_distance);

#if NAVIX_FAST_SORT_BARRIERS
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_WIDE_WIDTH_PREVK_V1 */
    prev_actual_k = min(navix_global_emit_count[0], min(128u, eff_search_width * graph_degree));
/* G0_SHARED_CORRECTION_END */
#endif

#if NAVIX_PHASE_H
    if (s_all_seeds_valid == 0u)
#endif
    {
#if NAVIX_WARP_SYNC_OR
      constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
      const IndexT invalid_index        = utils::get_max_value<IndexT>();

      if (threadIdx.x < 32) {
        bool removed_parent = false;
        if (threadIdx.x < search_width) {
          const unsigned p = threadIdx.x;
          const IndexT slot = parent_list_buffer[p];
          if (slot != invalid_index) {
            const auto parent_id = result_indices_buffer[slot] & ~index_msb_1_mask;
#if NAVIX_HOIST_TAG_BASE
            if (navix_check_hoisted_tag(to_source_index(parent_id), s_query_tag_bitset)) {
#else
            if (sample_filter<SourceIndexT>(query_id + query_id_offset,
                                            to_source_index(parent_id),
                                            filter_payload.sample_filter_data())) {
#endif
              result_indices_buffer[slot] = parent_id | index_msb_1_mask;
            } else {
              result_distances_buffer[slot] = utils::get_max_value<DistanceT>();
              result_indices_buffer[slot]   = invalid_index;
              removed_parent = true;
            }
          }
        }
        warp0_has_filter = (__any_sync(0xffffffffu, removed_parent) != 0);
        __syncwarp(0xffffffffu);
      }
#elif NAVIX_FAST_SORT_BARRIERS
      constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
      const IndexT invalid_index        = utils::get_max_value<IndexT>();

      if (threadIdx.x < 32) {
        bool bad_parent = false;
        if (threadIdx.x < search_width) {
          const unsigned p = threadIdx.x;
          if (parent_list_buffer[p] != invalid_index) {
            const auto parent_id = result_indices_buffer[parent_list_buffer[p]] & ~index_msb_1_mask;
#if NAVIX_HOIST_TAG_BASE
            if (!navix_check_hoisted_tag(to_source_index(parent_id), s_query_tag_bitset)) {
#else
            if (!sample_filter<SourceIndexT>(query_id + query_id_offset,
                                             to_source_index(parent_id),
                                             filter_payload.sample_filter_data())) {
#endif
              result_distances_buffer[parent_list_buffer[p]] = utils::get_max_value<DistanceT>();
              result_indices_buffer[parent_list_buffer[p]]   = invalid_index;
              bad_parent = true;
            }
          }
        }
        const unsigned bad_mask = __ballot_sync(0xffffffffu, bad_parent);
        if (threadIdx.x == 0) {
          *filter_flag = (bad_mask != 0u) ? 1u : 0u;
        }
      }
      __syncthreads();
#else
      // Filtering - use extern sample_filter function
      if (threadIdx.x == 0) { *filter_flag = 0; }
      __syncthreads();

      constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
      const IndexT invalid_index        = utils::get_max_value<IndexT>();

      for (unsigned p = threadIdx.x; p < eff_search_width; p += blockDim.x) {
        if (parent_list_buffer[p] != invalid_index) {
          const auto parent_id = result_indices_buffer[parent_list_buffer[p]] & ~index_msb_1_mask;
#if NAVIX_HOIST_TAG_BASE
          if (!navix_check_hoisted_tag(to_source_index(parent_id), s_query_tag_bitset)) {
#else
          if (!sample_filter<SourceIndexT>(query_id + query_id_offset,
                                           to_source_index(parent_id),
                                           filter_payload.sample_filter_data())) {
#endif
            result_distances_buffer[parent_list_buffer[p]] = utils::get_max_value<DistanceT>();
            result_indices_buffer[parent_list_buffer[p]]   = invalid_index;
            *filter_flag                                   = 1;
          }
        }
      }
      __syncthreads();
#endif
    }

    iter++;
  }

  // Post process for filtering - use extern sample_filter function
#if NAVIX_PROFILE_STAGES
  const uint64_t prof_t_post0 = (threadIdx.x == 0) ? clock64() : 0ULL;
#endif
  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  const IndexT invalid_index        = utils::get_max_value<IndexT>();

#if NAVIX_PHASE_H
  if (s_all_seeds_valid == 0u)
#endif
  {
/* G0_SHARED_CORRECTION_BEGIN G0_SHARED_CORRECTION_CLEANUP_V1 */
    if constexpr (!TOPK_BY_BITONIC_SORT) {
      if (threadIdx.x == 0u) { __trap(); }
      __syncthreads();
    }
    if (top_k != 10u ||
        (internal_topk != 32u && internal_topk != 48u && internal_topk != 64u) ||
        (max_itopk != 32u && max_itopk != 64u) ||
        internal_topk > max_itopk) {
      if (threadIdx.x == 0u) { __trap(); }
      __syncthreads();
    }

#if NAVIX_PHASE_H
    const std::uint32_t init_excess_cands =
      (s_seed_pickup <= internal_topk) ? 0u : (s_seed_pickup - internal_topk);
    const std::uint32_t raw_retained_cands =
      (iter == 0) ? init_excess_cands : prev_actual_k;
#elif NAVIX_FAST_SORT_BARRIERS
    const std::uint32_t raw_retained_cands =
      (iter == 0) ? (search_width * graph_degree) : prev_actual_k;
#else
    const std::uint32_t raw_retained_cands = search_width * graph_degree;
#endif
    const std::uint32_t retained_cands =
      (raw_retained_cands < internal_topk) ? raw_retained_cands : internal_topk;

    const IndexT invalid_key = invalid_index & ~index_msb_1_mask;
    auto is_tag_eligible_raw = [&](IndexT raw_idx) -> bool {
      const IndexT node_id = raw_idx & ~index_msb_1_mask;
      if (node_id == invalid_key) { return false; }
#if NAVIX_HOIST_TAG_BASE
      return navix_check_hoisted_tag(to_source_index(node_id), s_query_tag_bitset);
#else
      return sample_filter<SourceIndexT>(
        query_id + query_id_offset, to_source_index(node_id), filter_payload.sample_filter_data());
#endif
    };
    auto normalize_cmp_id = [invalid_key](IndexT raw_idx) -> IndexT {
      const IndexT unflagged = raw_idx & ~index_msb_1_mask;
      if (unflagged == invalid_key) { return invalid_key; }
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
      return unflagged & static_cast<IndexT>(0xFFFFFu);
#else
      return unflagged;
#endif
    };

    for (std::uint32_t i = threadIdx.x; i < internal_topk; i += blockDim.x) {
      if ((result_indices_buffer[i] & ~index_msb_1_mask) != invalid_key &&
          !is_tag_eligible_raw(result_indices_buffer[i])) {
        result_distances_buffer[i] = utils::get_max_value<DistanceT>();
        result_indices_buffer[i]   = invalid_index;
      }
    }
    for (std::uint32_t j = threadIdx.x; j < retained_cands; j += blockDim.x) {
      const std::uint32_t phys = internal_topk + device::swizzling(j);
      if ((result_indices_buffer[phys] & ~index_msb_1_mask) != invalid_key &&
          !is_tag_eligible_raw(result_indices_buffer[phys])) {
        result_distances_buffer[phys] = utils::get_max_value<DistanceT>();
        result_indices_buffer[phys]   = invalid_index;
      }
    }

    __syncthreads();
    using scan_op_t    = cub::WarpScan<unsigned>;
    auto& temp_storage = *reinterpret_cast<typename scan_op_t::TempStorage*>(smem_work_ptr);

    constexpr std::uint32_t warp_size = 32u;
    if (threadIdx.x < warp_size) {
      const std::uint32_t lane = threadIdx.x;
      const std::uint32_t phys0 = device::swizzling(lane);
      const IndexT raw_idx0     = result_indices_buffer[phys0];
      const DistanceT raw_dst0  = result_distances_buffer[phys0];
      const bool ok0            = ((raw_idx0 & ~index_msb_1_mask) != invalid_key);
      std::uint32_t pos0        = 0u;
      scan_op_t(temp_storage).InclusiveSum(ok0 ? 1u : 0u, pos0);
      const std::uint32_t pass0_total = raft::shfl(pos0, 31);
      __syncwarp(0xffffffffu);

      const bool in_range1      = (warp_size + lane < internal_topk);
      const std::uint32_t phys1 = device::swizzling(warp_size + lane);
      const IndexT raw_idx1     = in_range1 ? result_indices_buffer[phys1] : invalid_index;
      const DistanceT raw_dst1  = in_range1 ? result_distances_buffer[phys1] : utils::get_max_value<DistanceT>();
      const bool ok1            = in_range1 && ((raw_idx1 & ~index_msb_1_mask) != invalid_key);
      std::uint32_t pos1        = 0u;
      scan_op_t(temp_storage).InclusiveSum(ok1 ? 1u : 0u, pos1);
      const std::uint32_t pass1_total     = raft::shfl(pos1, 31);
      const std::uint32_t num_found_valid = pass0_total + pass1_total;

      __syncwarp(0xffffffffu);
      if (ok0) {
        const std::uint32_t dst_phys0 = device::swizzling(pos0 - 1u);
        result_indices_buffer[dst_phys0]   = raw_idx0;
        result_distances_buffer[dst_phys0] = raw_dst0;
      }
      if (ok1) {
        const std::uint32_t dst_phys1 = device::swizzling(pass0_total + pos1 - 1u);
        result_indices_buffer[dst_phys1]   = raw_idx1;
        result_distances_buffer[dst_phys1] = raw_dst1;
      }
      for (std::uint32_t k = num_found_valid + lane; k < internal_topk; k += warp_size) {
        const std::uint32_t clr_phys = device::swizzling(k);
        result_indices_buffer[clr_phys]   = invalid_index;
        result_distances_buffer[clr_phys] = utils::get_max_value<DistanceT>();
      }
      __syncwarp(0xffffffffu);

      std::uint32_t fb_cands = 0u;
      if (num_found_valid < top_k && retained_cands > 0u) {
        const IndexT ret_id = (lane < num_found_valid)
          ? normalize_cmp_id(result_indices_buffer[device::swizzling(lane)])
          : invalid_key;

        IndexT c_idx0    = invalid_index;
        DistanceT c_dst0 = utils::get_max_value<DistanceT>();
        if (lane < retained_cands) {
          const std::uint32_t p0 = internal_topk + device::swizzling(lane);
          c_idx0 = result_indices_buffer[p0];
          c_dst0 = result_distances_buffer[p0];
        }
        const IndexT c_id0 = normalize_cmp_id(c_idx0);
        bool cand_ok0      = (c_id0 != invalid_key);

        IndexT c_idx1    = invalid_index;
        DistanceT c_dst1 = utils::get_max_value<DistanceT>();
        if (warp_size + lane < retained_cands) {
          const std::uint32_t p1 = internal_topk + device::swizzling(warp_size + lane);
          c_idx1 = result_indices_buffer[p1];
          c_dst1 = result_distances_buffer[p1];
        }
        const IndexT c_id1 = normalize_cmp_id(c_idx1);
        bool cand_ok1      = (c_id1 != invalid_key);

        for (std::uint32_t r = 0u; r < num_found_valid; ++r) {
          const IndexT r_id = raft::shfl(ret_id, r);
          if (cand_ok0 && c_id0 == r_id) { cand_ok0 = false; }
          if (cand_ok1 && c_id1 == r_id) { cand_ok1 = false; }
        }
        for (std::uint32_t k = 0u; k < warp_size; ++k) {
          const IndexT k_id0 = raft::shfl(c_id0, k);
          if (k_id0 != invalid_key) {
            if (cand_ok0 && k < lane && c_id0 == k_id0) { cand_ok0 = false; }
            if (cand_ok1 && c_id1 == k_id0) { cand_ok1 = false; }
          }
        }
        for (std::uint32_t k = 0u; k < warp_size; ++k) {
          const IndexT k_id1 = raft::shfl(c_id1, k);
          if (k_id1 != invalid_key && cand_ok1 && k < lane && c_id1 == k_id1) {
            cand_ok1 = false;
          }
        }

        std::uint32_t fb_pos0 = 0u;
        scan_op_t(temp_storage).InclusiveSum(cand_ok0 ? 1u : 0u, fb_pos0);
        const std::uint32_t fb_p0_total = raft::shfl(fb_pos0, 31);
        __syncwarp(0xffffffffu);

        std::uint32_t fb_pos1 = 0u;
        scan_op_t(temp_storage).InclusiveSum(cand_ok1 ? 1u : 0u, fb_pos1);
        const std::uint32_t fb_p1_total = raft::shfl(fb_pos1, 31);
        fb_cands = fb_p0_total + fb_p1_total;

        __syncwarp(0xffffffffu);
        if (cand_ok0) {
          const std::uint32_t d0 = internal_topk + (fb_pos0 - 1u);
          result_indices_buffer[d0]   = c_idx0;
          result_distances_buffer[d0] = c_dst0;
        }
        if (cand_ok1) {
          const std::uint32_t d1 = internal_topk + fb_p0_total + (fb_pos1 - 1u);
          result_indices_buffer[d1]   = c_idx1;
          result_distances_buffer[d1] = c_dst1;
        }
        __syncwarp(0xffffffffu);
      }
      if (lane == 0u) { *filter_flag = fb_cands; }
    }

    __syncthreads();
    const std::uint32_t fb_cands = *filter_flag;
    if (fb_cands > 0u) {
      const std::uint32_t fallback_max_cands = (fb_cands <= 32u) ? 32u : 64u;
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        fallback_max_cands,
        fb_cands,
        topk_ws,
        false);
    }
    __syncthreads();
/* G0_SHARED_CORRECTION_END */
  }

  // NB: The indices pointer is tagged with its element size.
  const uint32_t index_element_tag = result_indices_ptr & 0x3;
  const uintptr_t base_indices_ptr = result_indices_ptr & ~uintptr_t(0x3);
  auto write_indices =
    index_element_tag == 3
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint64_t*>(ptr)[i] = static_cast<uint64_t>(x); }
    : index_element_tag == 2
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint32_t*>(ptr)[i] = static_cast<uint32_t>(x); }
    : index_element_tag == 1
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint16_t*>(ptr)[i] = static_cast<uint16_t>(x); }
      : [](uintptr_t ptr, uint32_t i, SourceIndexT x) {
          reinterpret_cast<uint8_t*>(ptr)[i] = static_cast<uint8_t>(x);
        };
  for (std::uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
    unsigned j  = i + (top_k * query_id);
    unsigned ii = i;
    if constexpr (TOPK_BY_BITONIC_SORT) { ii = device::swizzling(i); }
    if (result_distances_ptr != nullptr) { result_distances_ptr[j] = result_distances_buffer[ii]; }

    auto internal_index =
      result_indices_buffer[ii] & ~index_msb_1_mask;  // clear most significant bit
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
    if (internal_index != (invalid_index & ~index_msb_1_mask) &&
        !(s_use_generic_filter != 0u && (s_use_edge64 != 0u || s_generic_n_base > 0x100000u))) {
      internal_index &= 0xFFFFFu;
    }
#endif
    auto source_index = to_source_index(internal_index);
    const auto* result_ctx = static_cast<const cuvs::neighbors::detail::FilterContext*>(
        filter_payload.sample_filter_data());
    if (result_ctx != nullptr && result_ctx->result_id_map != nullptr &&
        static_cast<uint64_t>(source_index) < static_cast<uint64_t>(graph_size)) {
      source_index = static_cast<SourceIndexT>(__ldg(&result_ctx->result_id_map[source_index]));
    }
    write_indices(base_indices_ptr, j, source_index);
  }
  if (threadIdx.x == 0 && num_executed_iterations != nullptr) {
    num_executed_iterations[query_id] = iter + 1;
  }
#if NAVIX_PROFILE_STAGES
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t prof_t_post1 = clock64();
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kPostFilterWrite],
              static_cast<unsigned long long>(prof_t_post1 - prof_t_post0));
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kTotalIters],
              static_cast<unsigned long long>(iter + 1u));
    atomicAdd(&navix_prof::g_stage_cycles[navix_prof::kTotalQueries], 1ULL);
  }
#endif
#if NAVIX_PERSISTENT_WORKERS
    __syncthreads();
  }
#endif
#ifdef _CLK_BREAKDOWN
  if ((threadIdx.x == 0 || threadIdx.x == blockDim.x - 1) && ((query_id * 3) % gridDim.y < 3)) {
    printf(
      "%s:%d "
      "query, %d, thread, %d"
      ", init, %lu"
      ", 1st_distance, %lu"
      ", topk, %lu"
      ", reset_hash, %lu"
      ", pickup_parents, %lu"
      ", restore_hash, %lu"
      ", distance, %lu"
      "\n",
      __FILE__,
      __LINE__,
      query_id,
      threadIdx.x,
      clk_init,
      clk_compute_1st_distance,
      clk_topk,
      clk_reset_hash,
      clk_pickup_parents,
      clk_restore_hash,
      clk_compute_distance);
  }
#endif
}

// JIT device implementation - called from extern "C" __global__ entry in generated .cu
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT>
__device__ void search_kernel_jit(
  uintptr_t result_indices_ptr,
  DistanceT* const result_distances_ptr,
  const std::uint32_t top_k,
  const DataT* const queries_ptr,
  const IndexT* const knn_graph,
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const IndexT graph_size,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  const auto query_id = blockIdx.y;
  search_core<TOPK_BY_BITONIC_SORT,
              BITONIC_SORT_AND_MERGE_MULTI_WARPS,
              DataT,
              IndexT,
              DistanceT,
              SourceIndexT>(result_indices_ptr,
                            result_distances_ptr,
                            top_k,
                            queries_ptr,
                            knn_graph,
                            graph_degree,
                            source_indices_ptr,
                            num_distilation,
                            rand_xor_mask,
                            seed_ptr,
                            num_seeds,
                            visited_hashmap_ptr,
                            max_candidates,
                            max_itopk,
                            internal_topk,
                            search_width,
                            min_iteration,
                            max_iteration,
                            num_executed_iterations,
                            hash_bitlen,
                            small_hash_bitlen,
                            small_hash_reset_interval,
                            query_id,
                            query_id_offset,
                            dataset_desc,
                            filter_payload,
                            graph_size);
}

// JIT persistent device implementation - called from extern "C" __global__ entry in generated .cu
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT>
__device__ void search_single_cta_p_impl(
  worker_handle_t* worker_handles,
  job_desc_t<job_desc_traits<DataT, IndexT, DistanceT>>* job_descriptors,
  uint32_t* completion_counters,
  const IndexT* const knn_graph,  // [dataset_size, graph_degree]
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,  // [num_queries, num_seeds]
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,  // [num_queries, 1 << hash_bitlen]
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,  // [num_queries]
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  using job_desc_type = job_desc_t<job_desc_traits<DataT, IndexT, DistanceT>>;
  __shared__ typename job_desc_type::input_t job_descriptor;
  __shared__ worker_handle_t::data_t worker_data;

  auto& worker_handle = worker_handles[blockIdx.y].data;
  uint32_t job_ix;

  while (true) {
    // wait the writing phase
    if (threadIdx.x == 0) {
      worker_handle_t::data_t worker_data_local;
      do {
        worker_data_local = worker_handle.load(cuda::memory_order_relaxed);
      } while (worker_data_local.handle == kWaitForWork);
      if (worker_data_local.handle != kNoMoreWork) {
        worker_handle.store({kWaitForWork}, cuda::memory_order_relaxed);
      }
      job_ix = worker_data_local.value.desc_id;
      cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
      worker_data = worker_data_local;
    }
    if (threadIdx.x < raft::WarpSize) {
      // Sync one warp and copy descriptor data
      static_assert(job_desc_type::kBlobSize <= raft::WarpSize);
      constexpr uint32_t kMaxJobsNum = 8192;
      job_ix                         = raft::shfl(job_ix, 0);
      if (threadIdx.x < job_desc_type::kBlobSize && job_ix < kMaxJobsNum) {
        job_descriptor.blob[threadIdx.x] = job_descriptors[job_ix].input.blob[threadIdx.x];
      }
    }
    __syncthreads();
    if (worker_data.handle == kNoMoreWork) { break; }

    // reading phase
    auto result_indices_ptr    = job_descriptor.value.result_indices_ptr;
    auto* result_distances_ptr = job_descriptor.value.result_distances_ptr;
    auto* queries_ptr          = job_descriptor.value.queries_ptr;
    auto top_k                 = job_descriptor.value.top_k;
    auto n_queries             = job_descriptor.value.n_queries;
    auto query_id              = worker_data.value.query_id;

    // work phase - use JIT search_core
    search_core<TOPK_BY_BITONIC_SORT,
                BITONIC_SORT_AND_MERGE_MULTI_WARPS,
                DataT,
                IndexT,
                DistanceT,
                SourceIndexT>(result_indices_ptr,
                              result_distances_ptr,
                              top_k,
                              queries_ptr,
                              knn_graph,
                              graph_degree,
                              source_indices_ptr,
                              num_distilation,
                              rand_xor_mask,
                              seed_ptr,
                              num_seeds,
                              visited_hashmap_ptr,
                              max_candidates,
                              max_itopk,
                              internal_topk,
                              search_width,
                              min_iteration,
                              max_iteration,
                              num_executed_iterations,
                              hash_bitlen,
                              small_hash_bitlen,
                              small_hash_reset_interval,
                              query_id,
                              query_id_offset,
                              dataset_desc,
                              filter_payload);

    // make sure all writes are visible even for the host
    //     (e.g. when result buffers are in pinned memory)
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);

    // arrive to mark the end of the work phase
    __syncthreads();
    if (threadIdx.x == 0) {
      auto completed_count = atomicInc(completion_counters + job_ix, n_queries - 1) + 1;
      if (completed_count >= n_queries) {
        job_descriptors[job_ix].completion_flag.store(true, cuda::memory_order_relaxed);
      }
    }
  }
}

// Multi-partition variant of search_kernel_jit. Grid is (1, num_queries, num_partitions); each
// CTA handles one (query, partition) pair via search_core with that partition's dataset_desc,
// graph, and graph_degree. Hashmap is partition-major [num_partitions, num_queries, hash_size];
// result buffers are partition-major [num_partitions, num_queries, top_k].
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT>
__device__ void search_single_cta_mp_impl(
  const multi_partition_desc_t<DataT, IndexT, DistanceT>* partitions,
  const DataT* queries_ptr,
  IndexT* intermediate_neighbors_ptr,
  DistanceT* intermediate_distances_ptr,
  const std::uint32_t top_k,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const std::uint32_t num_seeds,
  IndexT* visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset)
{
  const uint32_t query_id = blockIdx.y;
  const uint32_t part_id  = blockIdx.z;
  const auto& part        = partitions[part_id];

  // Each partition carries its own bitset (a view into the combined buffer); test it with the plain
  // bitset sample_filter fragment at partition-local indices.
  cagra_bitset<SourceIndexT> part_bitset{part.bitset_ptr,
                                         static_cast<SourceIndexT>(part.bitset_len),
                                         static_cast<SourceIndexT>(part.original_nbits)};
  cagra_sample_filter<SourceIndexT> filter_payload{};
  filter_payload.filter_data = (part.bitset_ptr != nullptr) ? &part_bitset : nullptr;

  IndexT* part_hashmap_ptr = (visited_hashmap_ptr != nullptr)
                               ? visited_hashmap_ptr + part_id * static_cast<size_t>(gridDim.y) *
                                                         hashmap::get_size(hash_bitlen)
                               : nullptr;

  const size_t partition_offset    = static_cast<size_t>(part_id) * gridDim.y * top_k;
  IndexT* part_result_indices      = intermediate_neighbors_ptr + partition_offset;
  DistanceT* part_result_distances = intermediate_distances_ptr + partition_offset;

  constexpr uintptr_t kTag           = raft::Pow2<sizeof(IndexT)>::Log2;
  const uintptr_t tagged_indices_ptr = reinterpret_cast<uintptr_t>(part_result_indices) | kTag;

  search_core<TOPK_BY_BITONIC_SORT,
              BITONIC_SORT_AND_MERGE_MULTI_WARPS,
              DataT,
              IndexT,
              DistanceT,
              SourceIndexT>(tagged_indices_ptr,
                            part_result_distances,
                            top_k,
                            queries_ptr,
                            part.graph,
                            part.graph_degree,
                            static_cast<const SourceIndexT*>(nullptr),
                            num_distilation,
                            rand_xor_mask,
                            static_cast<const IndexT*>(nullptr),
                            num_seeds,
                            part_hashmap_ptr,
                            max_candidates,
                            max_itopk,
                            internal_topk,
                            search_width,
                            min_iteration,
                            max_iteration,
                            num_executed_iterations,
                            hash_bitlen,
                            small_hash_bitlen,
                            small_hash_reset_interval,
                            query_id,
                            query_id_offset,
                            part.dataset_desc,
                            filter_payload,
                            /*graph_size=*/IndexT{0});
}

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
