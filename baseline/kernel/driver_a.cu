/*
 * Standalone Single-CTA NaviX G0 Baseline & Diagnostic Driver
 * Evaluates monolithic G0 graph (1,000,000 SIFT1M vectors) under single-tag filtering
 * without K-Means, centroid routing, leaf seeds, or virtual portals.
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "diagnostic_hooks.cuh"
#include "device_specializations.cuh"
#include <neighbors/detail/cagra/jit_lto_kernels/cagra_bitset.cuh>
#include <neighbors/detail/cagra/jit_lto_kernels/search_single_cta_jit.cuh>

namespace fs = std::filesystem;
namespace cagra = cuvs::neighbors::cagra::detail;
using u32 = uint32_t;
using Descriptor = cagra::BoundaryDescriptor;
using FilterCtx = cuvs::neighbors::detail::FilterContext;

#ifndef NAVIX_ENABLED
#define NAVIX_ENABLED 1
#endif

#ifndef NAVIX_DIAGNOSTIC
#define NAVIX_DIAGNOSTIC 0
#endif

#ifndef NAVIX_HASH_BITLEN
#define NAVIX_HASH_BITLEN 14
#endif

static void cuda_check(cudaError_t code, const char* what, const char* file, int line)
{
  if (code != cudaSuccess) {
    std::string msg = std::string(what) + " failed (" + cudaGetErrorString(code) + ") at " + file + ":" + std::to_string(line);
    throw std::runtime_error(msg);
  }
}
#define CUDA(call) cuda_check((call), #call, __FILE__, __LINE__)

template <class T> struct Device {
  T* ptr = nullptr;
  size_t count;
  explicit Device(size_t n) : count(n) { CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
  ~Device() { if (ptr) cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

template <class T> struct Pinned {
  T* ptr = nullptr;
  size_t count;
  explicit Pinned(size_t n) : count(n) { CUDA(cudaMallocHost(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
  ~Pinned() { if (ptr) cudaFreeHost(ptr); }
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
};

struct Stream {
  cudaStream_t value;
  Stream() { CUDA(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};

struct Event {
  cudaEvent_t value;
  Event() { CUDA(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
};

// ----------------------------------------------------------------------------
// Single-CTA Kernel Dispatchers across internal_topk sizes
// ----------------------------------------------------------------------------
template <uint32_t MAX_ITOPK, uint32_t BLOCK_SIZE>
__global__ void
#if __CUDA_ARCH__ >= 800
#if NAVIX_FAST_SORT_BARRIERS || NAVIX_PHASE_H || NAVIX_PERSISTENT_WORKERS
__launch_bounds__(BLOCK_SIZE, (BLOCK_SIZE == 128 ? 6 : 2))
#else
__launch_bounds__(BLOCK_SIZE, (BLOCK_SIZE == 128 ? 4 : 2))
#endif
#endif
search_entry(
  u32* ids, float* distances, const float* queries, const u32* graph,
  u32* visited, u32* iters, uint32_t itopk, uint32_t cap,
  uint32_t search_width, uint32_t budget, uint32_t min_valid,
  uint32_t offset, const cagra::BoundaryBase* desc, uint32_t rows,
  FilterCtx* ctx, uint32_t hash_bitlen)
{
  cagra::cagra_sample_filter<u32> payload{};
  payload.filter_data = ctx;
  payload.query_id_offset = offset;
  payload.navix_enabled = NAVIX_ENABLED;
  payload.navix_min_valid_neighbors = min_valid;
  payload.navix_two_hop_budget = budget;

  cagra::single_cta_search::search_kernel_jit<true, false, float, u32, float, u32>(
    reinterpret_cast<uintptr_t>(ids) | uintptr_t(2),
    distances,
    10, // topk
    queries,
    graph,
    32, // graph_degree
    nullptr, // source_indices_ptr
    1, // num_distilation
    0x128394ULL, // rand_xor_mask
    nullptr, // seed_ptr (null for implicit random seeds)
    0, // num_seeds (0 for random seeds)
    visited,
    128, // max_candidates
    MAX_ITOPK, // max_itopk
    itopk, // internal_topk
    search_width,
    0, // min_iteration
    cap, // max_iteration
    iters, // num_executed_iterations
    hash_bitlen,
    0, // small_hash_bitlen
    1048576, // small_hash_reset_interval
    offset,
    desc,
    rows,
    payload);
}

#include "host_runtime_utils.hpp"

namespace {

struct ArmHooksA {
  struct TraceBuffers {
    explicit TraceBuffers(uint32_t /*q*/, bool /*enabled*/) {}
  };

  static g0_guided_seeds_host::ArmCompileConfig compile_config() {
    return g0_guided_seeds_host::ArmCompileConfig{"A", false, false, 0u, "A_corrected", "g0_shared_sparse_cleanup_sync_v1", false, "g0_guided_seeds_protocol_amendment_step5_v11_shared_correction_v1", "5ac4cf1ded53bfe85098cbfa5de31c2b31767bbe67004afd766193a048bdd1f6"};
  }

  static size_t dynamic_shared_bytes() {
    return Descriptor::get_smem_ws_size_in_bytes(128) +
           (sizeof(u32) + sizeof(float)) * raft::round_up_safe<u32>(64u + 128u, 32u) +
           sizeof(u32) * 4u + sizeof(u32) * 3u + sizeof(u32) +
           sizeof(u32) * 8u + sizeof(u32) * 128u +
           sizeof(cub::WarpScan<unsigned>::TempStorage) + 2048u;
  }

  static const void* entry_32_128_fn() {
    return reinterpret_cast<const void*>(&search_entry<32, 128>);
  }

  static const void* entry_64_128_fn() {
    return reinterpret_cast<const void*>(&search_entry<64, 128>);
  }

  static FilterCtx make_filter_ctx(
      const uint64_t* base_masks,
      const uint64_t* query_masks,
      const uint32_t* tag_bitsets,
      const uint32_t* query_tags,
      const uint32_t* query_sig_masks,
      const g0_guided_seeds_host::SearchOptions& o,
      uint32_t* d_next_query,
      TraceBuffers& /*trace_bufs*/,
      const uint32_t* sorted_qids = nullptr,
      const navix_generic::GenericFilterData& generic_filter = {},
      uint32_t use_generic_filter = 0u) {
    const uint32_t packed_caps = g0_guided_seeds_host::pack_u8x4(o.bridge_caps);
    const uint32_t packed_fanout = g0_guided_seeds_host::pack_u8x4(o.parent_fanout);
    const uint32_t packed_rank_split =
        (o.rank_split & 0xFFFFu) |
        (((o.parent_rank_cap > 0u && o.parent_rank_cap < 64u) ? (o.parent_rank_cap & 0xFFFFu) : 0u) << 16u);
    const uint32_t packed_adapt =
        (o.adaptive_stop_tmin > 0u)
            ? ((o.adaptive_stop_tmin & 0xFFFFu) | ((o.adaptive_stop_patience & 0xFFFFu) << 16u))
            : 0u;
    const uint32_t packed_dyn_w =
        (o.dynamic_w_early > 0u && o.dynamic_w_early <= o.search_width && o.dynamic_w_split > 0u)
            ? ((o.dynamic_w_early & 0xFFFFu) | ((o.dynamic_w_split & 0xFFFFu) << 16u))
            : 0u;
    return FilterCtx{
        base_masks, query_masks, nullptr, tag_bitsets, query_tags,
        query_sig_masks, o.effective_sig_flags, packed_caps, o.deficit_scale, o.emit_cap,
        packed_fanout, o.ordered_bridge_queue,
        o.emit_early, o.emit_late, o.budget_early, o.budget_late,
        o.iter_split, packed_rank_split, o.hard_wave_clamp,
        o.seed_pickup, o.seed_tag_probes, o.persistent_workers, o.queries, d_next_query,
        packed_adapt, o.adaptive_stop_ratio, sorted_qids, packed_dyn_w,
        generic_filter, use_generic_filter};
  }

  static cudaError_t launch_guidance(
      const float*, const int32_t*, uint32_t, const float*, const uint32_t*,
      uint16_t*, uint32_t*, cudaStream_t, uint32_t = 1u) {
    return cudaSuccess;
  }

  static void launch_search(
      u32* d_ids, float* d_dists, const float* d_queries, const u32* d_graph,
      u32* d_visited, u32* d_iters, uint32_t itopk, uint32_t cap,
      uint32_t search_width, uint32_t budget, uint32_t min_valid,
      uint32_t offset, const cagra::BoundaryBase* d_desc, uint32_t n_base,
      FilterCtx* d_ctx, const u32* /*d_seeds*/, uint32_t /*num_seeds*/,
      uint32_t persistent_workers, uint32_t batch_size, size_t shared_bytes, cudaStream_t stream,
      uint32_t hash_bitlen = NAVIX_HASH_BITLEN) {
    const uint32_t block_size = (itopk <= 64u) ? 128u : 256u;
    auto dispatch = [&](uint32_t off, uint32_t workers_or_bs) {
      dim3 grid(1, workers_or_bs, 1);
      dim3 block(block_size, 1, 1);
      if (itopk <= 32u) {
        search_entry<32, 128><<<grid, block, shared_bytes, stream>>>(
            d_ids + size_t(off) * 10u, d_dists + size_t(off) * 10u, d_queries + size_t(off) * 128u,
            d_graph, d_visited, d_iters + off, itopk, cap, search_width, budget, min_valid,
            off, d_desc, n_base, d_ctx, hash_bitlen);
      } else if (itopk <= 64u) {
        search_entry<64, 128><<<grid, block, shared_bytes, stream>>>(
            d_ids + size_t(off) * 10u, d_dists + size_t(off) * 10u, d_queries + size_t(off) * 128u,
            d_graph, d_visited, d_iters + off, itopk, cap, search_width, budget, min_valid,
            off, d_desc, n_base, d_ctx, hash_bitlen);
      } else if (itopk <= 128u) {
        search_entry<128, 256><<<grid, block, shared_bytes, stream>>>(
            d_ids + size_t(off) * 10u, d_dists + size_t(off) * 10u, d_queries + size_t(off) * 128u,
            d_graph, d_visited, d_iters + off, itopk, cap, search_width, budget, min_valid,
            off, d_desc, n_base, d_ctx, hash_bitlen);
      } else {
        search_entry<256, 256><<<grid, block, shared_bytes, stream>>>(
            d_ids + size_t(off) * 10u, d_dists + size_t(off) * 10u, d_queries + size_t(off) * 128u,
            d_graph, d_visited, d_iters + off, itopk, cap, search_width, budget, min_valid,
            off, d_desc, n_base, d_ctx, hash_bitlen);
      }
    };
    if (persistent_workers > 0u) {
      dispatch(0u, persistent_workers);
    } else {
      (void)batch_size;
    }
  }

  static void download_and_write_trace(
      const fs::path&, TraceBuffers&, cudaStream_t, std::vector<g0_guided_seeds_host::FileDigest>&) {}
};

}  // namespace

int main(int argc, char** argv) {
  return g0_guided_seeds_host::run_search_driver_impl<
      Device, Pinned, Stream, Event, Descriptor, FilterCtx, ArmHooksA>(argc, argv);
}
