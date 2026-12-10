/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/detail/macros.hpp>

#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::filtering {

struct none_sample_filter {
  constexpr __forceinline__ _RAFT_HOST_DEVICE bool operator()(
    const uint32_t /*query_ix*/,
    const uint32_t /*cluster_ix*/,
    const uint32_t /*sample_ix*/) const
  {
    return true;
  }

  constexpr __forceinline__ _RAFT_HOST_DEVICE bool operator()(
    const uint32_t /*query_ix*/,
    const uint32_t /*sample_ix*/) const
  {
    return true;
  }
};

}  // namespace cuvs::neighbors::filtering

namespace cuvs::neighbors::detail {

template <typename SourceIndexT>
struct bitset_filter_data_t {
  std::uint32_t* bitset_ptr{nullptr};
  SourceIndexT bitset_len{};
  SourceIndexT original_nbits{};
};

}  // namespace cuvs::neighbors::detail

// The single-partition sample-filter payload (cagra_sample_filter, is_bitset_filter,
// extract_cagra_sample_filter) lives in cagra_filter_payload.{hpp,cuh}. This header retains only
// the CAGRA-side alias for the bitset payload passed by value into the (multi-partition) kernels.
namespace cuvs::neighbors::cagra::detail {

template <typename SourceIndexT>
using cagra_bitset = cuvs::neighbors::detail::bitset_filter_data_t<SourceIndexT>;

}  // namespace cuvs::neighbors::cagra::detail
