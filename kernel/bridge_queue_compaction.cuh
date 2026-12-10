#pragma once

#include "bridge_empty_rows.cuh"

namespace navix_generic {

struct BridgeCompactionStats {
  uint32_t tested{0u};
  uint32_t rejected{0u};
  uint32_t return_only{0u};
};

// All CTA threads participate. Read each chunk before writing it in place.
// Stable ranks preserve the original order of every surviving request.
__device__ __forceinline__ BridgeCompactionStats compact_bridge_queue(
    uint32_t* queue, uint8_t* return_slots, uint32_t* parents, uint32_t count,
    uint32_t* warp_counts, const BridgeEmptyRows& summary, const uint32_t* words,
    const uint32_t* clause_slots, const QueryPredicateDesc& predicate,
    uint32_t row_stride, uint32_t attribute_stride, uint32_t* output_count) {
  BridgeCompactionStats stats;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5u;
  const uint32_t warps = blockDim.x >> 5u;
  uint32_t written = 0u;
  for (uint32_t begin = 0u; begin < count; begin += blockDim.x) {
    const uint32_t index = begin + threadIdx.x;
    const bool active = index < count;
    uint32_t bridge = 0u;
    uint32_t parent = 0u;
    uint8_t reverse = 255u;
    bool keep = false;
    if (active) {
      bridge = queue[index];
      reverse = return_slots[index];
      if (parents != nullptr) parent = parents[index];
      const uint32_t possible = eval_bridge_empty_row(
          summary, bridge, words, clause_slots, predicate, row_stride, attribute_stride);
      keep = exclude_visited_return(possible, reverse, true) != 0u;
      ++stats.tested;
      stats.rejected += !keep;
      stats.return_only += !keep && possible != 0u;
    }
    const uint32_t survivors = __ballot_sync(0xffffffffu, keep);
    if (lane == 0u) warp_counts[warp] = __popc(survivors);
    __syncthreads();
    uint32_t preceding = 0u;
    uint32_t chunk_count = 0u;
    for (uint32_t w = 0u; w < warps; ++w) {
      const uint32_t n = warp_counts[w];
      if (w < warp) preceding += n;
      chunk_count += n;
    }
    const uint32_t rank = __popc(survivors & ((1u << lane) - 1u));
    if (keep) {
      const uint32_t destination = written + preceding + rank;
      queue[destination] = bridge;
      return_slots[destination] = reverse;
      if (parents != nullptr) parents[destination] = parent;
    }
    // Protect both the next input chunk and the shared counts before reuse.
    __syncthreads();
    written += chunk_count;
  }
  if (threadIdx.x == 0u) *output_count = written;
  __syncthreads();
  return stats;
}

} // namespace navix_generic
