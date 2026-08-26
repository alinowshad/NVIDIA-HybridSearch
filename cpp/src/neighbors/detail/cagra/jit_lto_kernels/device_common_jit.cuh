/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../neighbors_device_intrinsics.cuh"
#include "../hashmap.hpp"
#include "../utils.hpp"
#include "cagra_filter_payload.cuh"
#include "extern_device_functions.cuh"

#include <cuvs/distance/distance.hpp>
#include <raft/core/operators.hpp>
#include <raft/util/integer_utils.hpp>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::device {

using cuvs::neighbors::detail::sample_filter;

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

  const auto max_i = raft::round_up_safe<uint32_t>(num_pickup, device::warp_size >> team_size_bits);
  const IndexT seed_index_limit = graph_size > 0 ? graph_size : dataset_size;

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += (blockDim.x >> team_size_bits)) {
    const bool valid_i = (i < num_pickup);

    IndexT best_index_team_local    = raft::upper_bound<IndexT>();
    DistanceT best_norm2_team_local = raft::upper_bound<DistanceT>();
    for (uint32_t j = 0; j < num_distilation; j++) {
      IndexT seed_index = 0;
      if (valid_i) {
        uint32_t gid = block_id + (num_blocks * (i + (num_pickup * j)));
        if (seed_ptr && (gid < num_seeds)) {
          seed_index = seed_ptr[gid];
        } else {
          seed_index = device::xorshift64(gid ^ rand_xor_mask) % seed_index_limit;
        }
      }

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
        if (hashmap::insert(visited_hash_ptr, visited_hash_bitlen, best_index_team_local) == 0) {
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

  auto to_source_index = [source_indices_ptr](IndexT x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };

  const uint32_t num_k = knn_k * search_width;
  for (uint32_t parent_slot = threadIdx.x; parent_slot < search_width; parent_slot += blockDim.x) {
    local_valid_counts[parent_slot] = 0;
  }
  if (threadIdx.x == 0) {
    global_emit_count[0] = 0;
  }
  for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
    result_child_indices_ptr[out_i] = invalid_index;
    first_hop_indices[out_i]        = invalid_index;
  }
  __syncthreads();

  // Classify every parent-edge pair concurrently. This caches each first-hop predicate result
  // and gives every parent its own local-density count.
  for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
    const uint32_t parent_slot = out_i / knn_k;
    const uint32_t edge_slot   = out_i % knn_k;
    const IndexT parent_entry  = parent_indices[parent_slot];
    IndexT encoded              = invalid_index;

    if (parent_entry != invalid_index) {
      const IndexT parent_id = internal_topk_list[parent_entry] & ~index_msb_1_mask;
      if (graph_size == 0 || parent_id < graph_size) {
        const IndexT child_id = knn_graph[edge_slot + (static_cast<int64_t>(knn_k) * parent_id)];
        if (child_id != invalid_index && (graph_size == 0 || child_id < graph_size)) {
          const bool valid = sample_filter<SourceIndexT>(
            filter_query_id, to_source_index(child_id), filter_payload.sample_filter_data());
          encoded = valid ? child_id : (child_id | index_msb_1_mask);
          if (valid) { atomicAdd(&local_valid_counts[parent_slot], 1u); }
        }
      }
    }
    first_hop_indices[out_i] = encoded;
  }
  __syncthreads();

  // Dense parents keep their valid first-hop candidates. Insert before reserving an output slot
  // so duplicate edges cannot consume capacity needed by a distinct candidate.
  for (uint32_t out_i = threadIdx.x; out_i < num_k; out_i += blockDim.x) {
    const IndexT encoded       = first_hop_indices[out_i];
    if (encoded != invalid_index && (encoded & index_msb_1_mask) == 0) {
      IndexT candidate_id = encoded;
      if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, candidate_id) == 0 ||
          ((traversed_hashmap_ptr != nullptr) &&
           hashmap::search<IndexT, 1>(
             traversed_hashmap_ptr, traversed_hash_bitlen, candidate_id))) {
        candidate_id = invalid_index;
      }
      if (candidate_id != invalid_index) {
        const uint32_t position = atomicAdd(global_emit_count, 1u);
        if (position < num_k) {
          result_child_indices_ptr[position] = candidate_id;
        }
      }
    }
  }
  __syncthreads();

  const uint32_t two_hop_budget = filter_payload.navix_two_hop_budget == 0
                                    ? knn_k
                                    : (filter_payload.navix_two_hop_budget < knn_k
                                         ? filter_payload.navix_two_hop_budget
                                         : knn_k);

  // Each warp resolves one rejected bridge at a time. Valid grandchildren are deduplicated in
  // the existing visited table and compacted into a CTA-wide candidate stream. Its fixed
  // graph-degree * search-width capacity is unchanged, but strong sparse parents can use slots
  // that weak parents leave empty before the normal CAGRA sort selects the best internal top-k.
  const uint32_t warp_id   = threadIdx.x >> 5;
  const uint32_t lane_id   = threadIdx.x & 31u;
  const uint32_t num_warps = blockDim.x >> 5;
  for (uint32_t out_i = warp_id; out_i < num_k; out_i += num_warps) {
    const uint32_t parent_slot = out_i / knn_k;
    const IndexT encoded       = first_hop_indices[out_i];
    const bool sparse_parent = local_valid_counts[parent_slot] < filter_payload.navix_min_valid_neighbors;
    if (encoded != invalid_index && (encoded & index_msb_1_mask) != 0 && sparse_parent) {
      const IndexT first_hop = encoded & ~index_msb_1_mask;
      // Recheck the CTA-wide bounded output count before each 32-node vector load. This avoids
      // work once other warps have already supplied all candidate slots.
      for (uint32_t base = 0; base < two_hop_budget; base += 32) {
        const bool room = global_emit_count[0] < num_k;
        const uint32_t hop = base + lane_id;
        IndexT grandchild  = invalid_index;
        bool valid         = false;
        if (room && hop < two_hop_budget) {
          grandchild = knn_graph[hop + (static_cast<int64_t>(knn_k) * first_hop)];
          valid = grandchild != invalid_index && (graph_size == 0 || grandchild < graph_size) &&
                  sample_filter<SourceIndexT>(
                    filter_query_id, to_source_index(grandchild), filter_payload.sample_filter_data());
        }
        if (valid &&
            (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, grandchild) == 0 ||
             ((traversed_hashmap_ptr != nullptr) &&
              hashmap::search<IndexT, 1>(
                traversed_hashmap_ptr, traversed_hash_bitlen, grandchild)))) {
          valid = false;
        }
        const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
        if (valid_mask != 0) {
          uint32_t first_position = 0;
          if (lane_id == 0) {
            first_position = atomicAdd(global_emit_count, __popc(valid_mask));
          }
          first_position = __shfl_sync(0xffffffffu, first_position, 0);
          const uint32_t rank = __popc(valid_mask & ((1u << lane_id) - 1u));
          if (valid && first_position + rank < num_k) {
            result_child_indices_ptr[first_position + rank] = grandchild;
          }
        }
      }
    }
  }
  __syncthreads();

  // The candidates were inserted before compaction, so only distances remain. Invalid slots
  // receive an upper-bound distance and are ignored by the normal CAGRA merge.

  const auto team_size_bits = smem_desc->team_size_bitshift_from_smem();
  const auto max_i          = raft::round_up_safe(num_k, device::warp_size >> team_size_bits);
  const auto args           = smem_desc->args.load();
  const bool lead_lane      = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i;
       i += blockDim.x >> team_size_bits) {
    const bool valid_i = i < num_k;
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
}

}  // namespace cuvs::neighbors::cagra::detail::device
