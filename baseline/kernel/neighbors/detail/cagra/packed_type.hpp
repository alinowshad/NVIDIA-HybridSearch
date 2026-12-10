/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <raft/core/detail/macros.hpp>

#include <cuda_fp16.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp8.h>
#define NAVIX_HAS_CUDA_FP8 1
#else
#define NAVIX_HAS_CUDA_FP8 0
#endif

namespace cuvs::neighbors::cagra::detail::device {
template <uint32_t Bit>
struct uintN_t {};
template <>
struct uintN_t<32> {
  using type = uint32_t;
};
template <>
struct uintN_t<64> {
  using type = uint64_t;
};

template <uint32_t NumPacked, uint32_t ExpBits>
struct fp8xN {};

template <uint32_t NumPacked>
struct fp8xN<NumPacked, 5> {
  using uint_t                           = typename uintN_t<8 * NumPacked>::type;
#if NAVIX_HAS_CUDA_FP8
  using unit_t                           = __nv_fp8_e5m2;
  using x2_t                             = __nv_fp8x2_storage_t;
#else
  using unit_t                           = uint8_t;
  using x2_t                             = uint16_t;
#endif
  static constexpr uint32_t num_elements = NumPacked;

  union {
    unit_t x1[num_elements];
    x2_t x2[num_elements / 2];
    uint_t u;
  } data;

  HDI fp8xN() { data.u = 0; }

  HDI uint_t& as_uint() { return data.u; }
  HDI uint_t as_uint() const { return data.u; }
  HDI half2 as_half2(const uint32_t i) const
  {
#if NAVIX_HAS_CUDA_FP8
    return __nv_cvt_fp8x2_to_halfraw2(data.x2[i], __NV_E5M2);
#else
    (void)i;
    return half2{};
#endif
  }
};
}  // namespace cuvs::neighbors::cagra::detail::device
