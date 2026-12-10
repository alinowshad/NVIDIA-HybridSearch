#pragma once
#include "diagnostic_hooks.cuh"
#include "generic_predicate.cuh"
#include "bridge_position_masks.cuh"
#include "bridge_empty_rows.cuh"
#include <neighbors/detail/cagra/jit_lto_kernels/extern_device_functions.cuh>
#include <neighbors/detail/cagra/jit_lto_kernels/setup_workspace_impl.cuh>
#include <neighbors/detail/cagra/jit_lto_kernels/compute_distance_impl.cuh>
#include <neighbors/detail/cagra/jit_lto_kernels/dist_op_impl.cuh>
#include <neighbors/detail/cagra/jit_lto_kernels/apply_normalization_standard_impl.cuh>

namespace cuvs::neighbors::cagra::detail {
using BoundaryBase = dataset_descriptor_base_t<float, uint32_t, float>;
using BoundaryDescriptor = standard_dataset_descriptor_t<8, 128, float, uint32_t, float, float>;

template <> __device__ float dist_op<float, float>(float a, float b)
{
  return dist_op_l2_impl<float, float>(a, b);
}

template <> __device__ float apply_normalization_standard<8, 128, float, uint32_t, float, float>(
  float distance, BoundaryBase::args_t args, uint32_t id)
{
  return apply_normalization_standard_noop_impl<8, 128, float, uint32_t, float, float>(distance, args, id);
}

template <> __device__ const BoundaryBase* setup_workspace<float, uint32_t, float>(
  const BoundaryBase* desc, void* smem, const float* queries, uint32_t q)
{
  return setup_workspace_impl<8, 128, 0, 0, void, float, uint32_t, float, float,
                              cuvs::neighbors::cagra::internal_dtype::F16>(desc, smem, queries, q);
}

#if NAVIX_INLINE_DISTANCE
template <> __device__ __forceinline__ float compute_distance<float, uint32_t, float>(
  BoundaryBase::args_t args, uint32_t id, bool valid, uint32_t team_bits)
{
  const float partial = valid ? compute_distance_standard_impl<BoundaryDescriptor>(args, id) : 0.0f;
  return device::team_sum(partial, team_bits);
}

template <> __device__ __forceinline__ float compute_distance_per_thread<float, uint32_t, float>(
  BoundaryBase::args_t args, uint32_t id)
{
  return compute_distance_standard_impl<BoundaryDescriptor>(args, id);
}
#else
template <> __device__ float compute_distance<float, uint32_t, float>(
  BoundaryBase::args_t args, uint32_t id, bool valid, uint32_t team_bits)
{
  const float partial = valid ? compute_distance_standard_impl<BoundaryDescriptor>(args, id) : 0.0f;
  return device::team_sum(partial, team_bits);
}

template <> __device__ float compute_distance_per_thread<float, uint32_t, float>(
  BoundaryBase::args_t args, uint32_t id)
{
  return compute_distance_standard_impl<BoundaryDescriptor>(args, id);
}
#endif
}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::detail {
struct FilterContext {
  const uint64_t* base_tag_masks;
  const uint64_t* query_tag_masks;
  navix_diag::G0DiagStats* diag_stats{nullptr};
  const uint32_t* tag_bitsets{nullptr};
  const uint32_t* query_tags{nullptr};
#if NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG
  const uint32_t* query_sig_masks{nullptr};
  uint32_t sig_mode_flags{0u};
#endif
#if NAVIX_TOP_M_CUTOFF
  uint32_t packed_parent_edge_caps{0x20202020u};
  uint32_t deficit_scale{0u};
  uint32_t emit_cap{128u};
  uint32_t packed_parent_fanout{0x20202020u};
  uint32_t ordered_bridge_queue{0u};
#endif
#if NAVIX_ADAPTIVE_BUDGET
  uint32_t emit_early{80u};
  uint32_t emit_late{64u};
  uint32_t budget_early{32u};
  uint32_t budget_late{32u};
  uint32_t iter_split{255u};
  uint32_t rank_split{0u};
  uint32_t hard_wave_clamp{1u};
#endif
#if NAVIX_PHASE_H
  uint32_t seed_pickup{192u};
  uint32_t seed_tag_probes{0u};
  uint32_t persistent_workers{0u};
  uint32_t total_queries{10000u};
  uint32_t* d_next_query{nullptr};
  uint32_t adaptive_stop_packed{0u};  // low 16 bits: t_min (0 = off), high 16 bits: patience P
  float adaptive_stop_ratio{1.15f};
  const uint32_t* sorted_qids{nullptr};
  uint32_t dynamic_w_packed{0u};  // low 16 bits: w_early (0 = off), high 16 bits: w_split_iter
#endif
  navix_generic::GenericFilterData generic_filter{};
  uint32_t use_generic_filter{0u};
  const uint32_t* region_offsets{nullptr};
  const uint32_t* region_members{nullptr};
  const uint32_t* node_regions{nullptr};
  const uint32_t* region_tile_offsets{nullptr};
  const uint32_t* region_tile_row_offsets{nullptr};
  const uint64_t* region_tile_tag_summaries{nullptr};
  uint32_t region_count{0u};
  uint32_t region_local_lookup{0u};
  uint32_t region_local_tile_budget{4u};
  uint32_t region_bridge_threshold{0u};
  const uint32_t* result_id_map{nullptr};  // physical row -> baseline application ID
  const uint32_t* region_tile_bitplanes{nullptr};
  uint32_t region_tile_count{0u};
  uint32_t region_members_contiguous{0u};
  uint32_t region_exact_masks{0u};
  const uint64_t* twohop_offsets{nullptr};
  const uint32_t* twohop_candidate_ids{nullptr};
  const uint64_t* twohop_group_offsets{nullptr};
  const uint64_t* twohop_group_tag_summaries{nullptr};
  uint32_t twohop_feature_cache_enabled{0u};
  uint32_t twohop_feature_tile_size{16u};
  navix_generic::BridgePositionMasks bridge_masks{};
  navix_generic::BridgeEmptyRows bridge_empty_rows{};
  navix_generic::BridgeVisitTrace bridge_visit_trace{};
};

template <> __device__ bool sample_filter<uint32_t>(uint32_t q, uint32_t id, void* data)
{
  const auto* ctx = static_cast<const FilterContext*>(data);
  if (ctx->use_generic_filter != 0u) {
    return navix_generic::eval_generic_predicate(
        ctx->generic_filter.query_preds[q],
        id,
        ctx->generic_filter.n_base,
        ctx->generic_filter.words_per_attr,
        ctx->generic_filter.attr_bitplanes,
        ctx->generic_filter.base_num_attrs);
  }
#if NAVIX_STEP >= 2
  const uint32_t tag = __ldg(&ctx->query_tags[q]);
  const uint32_t word = __ldg(&ctx->tag_bitsets[static_cast<size_t>(tag) * 31250u + (id >> 5)]);
  return ((word >> (id & 31u)) & 1u) != 0;
#else
  const uint64_t req = ctx->query_tag_masks[q];
  return (ctx->base_tag_masks[id] & req) == req;
#endif
}
}  // namespace cuvs::neighbors::detail
