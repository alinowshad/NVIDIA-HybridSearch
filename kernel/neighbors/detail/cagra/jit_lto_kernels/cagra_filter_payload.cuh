/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

/// Device payload for linked CAGRA sample filters plus query offset for wrapped filters.
template <typename SourceIndexT>
struct cagra_sample_filter {
  void* filter_data{nullptr};
  std::uint32_t query_id_offset{0};

  // Optional NaviX traversal controls. These fields are deliberately part of the
  // common payload so the existing JIT kernel ABI remains unchanged. A zero
  // navix_enabled value preserves the ordinary CAGRA traversal path.
  std::uint32_t navix_enabled{0};
  std::uint32_t navix_min_valid_neighbors{0};
  std::uint32_t navix_two_hop_budget{0};

  __device__ __forceinline__ void* sample_filter_data() { return filter_data; }
};

}  // namespace cuvs::neighbors::cagra::detail
