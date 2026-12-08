/*
 * Self-contained RAFT & cuVS device/host compatibility layer for standalone nvcc builds.
 * Replaces external rapidsai/raft, rapidsai/cuvs, rmm, and cuco header dependencies.
 */
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#ifndef _RAFT_HOST_DEVICE
#define _RAFT_HOST_DEVICE __host__ __device__
#endif

#ifndef _RAFT_DEVICE
#define _RAFT_DEVICE __device__
#endif

#ifndef RAFT_INLINE_FUNCTION
#define RAFT_INLINE_FUNCTION __host__ __device__ __forceinline__
#endif

#ifndef HDI
#define HDI __host__ __device__ __forceinline__
#endif

#ifndef RAFT_DEVICE_INLINE_FUNCTION
#define RAFT_DEVICE_INLINE_FUNCTION __device__ __forceinline__
#endif

#ifndef RAFT_KERNEL
#define RAFT_KERNEL __global__ void
#endif

#ifndef RAFT_LOG_DEBUG
#define RAFT_LOG_DEBUG(...) \
  do {                      \
  } while (0)
#endif

#ifndef RAFT_CUDA_TRY
#define RAFT_CUDA_TRY(call)                                                      \
  do {                                                                           \
    cudaError_t const err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                                  \
      throw std::runtime_error(std::string("CUDA error: ") +                     \
                               cudaGetErrorString(err__));                       \
    }                                                                            \
  } while (0)
#endif

#ifndef RAFT_CUDA_TRY_NO_THROW
#define RAFT_CUDA_TRY_NO_THROW(call) \
  do {                               \
    (void)(call);                    \
  } while (0)
#endif

#ifndef RAFT_EXPECTS
#define RAFT_EXPECTS(cond, ...)                                           \
  do {                                                                    \
    if (!(cond)) {                                                        \
      throw std::runtime_error("RAFT expectation failed: " #cond);        \
    }                                                                     \
  } while (0)
#endif

namespace raft {

inline constexpr int WarpSize = 32;

RAFT_DEVICE_INLINE_FUNCTION constexpr int warp_size() noexcept { return 32; }

template <typename T>
RAFT_INLINE_FUNCTION constexpr T abs(T x) noexcept
{
  return x < T(0) ? -x : x;
}

template <typename T>
RAFT_INLINE_FUNCTION constexpr T upper_bound() noexcept
{
  if constexpr (std::is_same_v<T, float>) {
    return FLT_MAX;
  } else if constexpr (std::is_same_v<T, double>) {
    return DBL_MAX;
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return UINT8_MAX;
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    return UINT16_MAX;
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    return UINT32_MAX;
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    return UINT64_MAX;
  } else if constexpr (std::is_same_v<T, int8_t>) {
    return INT8_MAX;
  } else if constexpr (std::is_same_v<T, int16_t>) {
    return INT16_MAX;
  } else if constexpr (std::is_same_v<T, int32_t>) {
    return INT32_MAX;
  } else if constexpr (std::is_same_v<T, int64_t>) {
    return INT64_MAX;
  } else {
    return ~T(0);
  }
}

template <typename IntType>
RAFT_INLINE_FUNCTION constexpr IntType div_rounding_up_unsafe(IntType a, IntType b) noexcept
{
  return (a + b - 1) / b;
}

template <typename IntType>
RAFT_INLINE_FUNCTION constexpr IntType div_rounding_up_safe(IntType a, IntType b) noexcept
{
  return (a > 0) ? (1 + (a - 1) / b) : IntType(0);
}

template <typename IntType>
RAFT_INLINE_FUNCTION constexpr IntType round_up_safe(IntType num, IntType mult) noexcept
{
  return div_rounding_up_safe(num, mult) * mult;
}

template <uint64_t Val>
struct Pow2 {
  static_assert(Val != 0 && (Val & (Val - 1)) == 0, "Pow2 requires a power of 2");

  static constexpr uint32_t compute_log2(uint64_t v) noexcept
  {
    uint32_t r = 0;
    while (v > 1) {
      v >>= 1;
      ++r;
    }
    return r;
  }

  static constexpr uint64_t Value = Val;
  static constexpr uint32_t Log2  = compute_log2(Val);
  static constexpr uint64_t Mask  = Val - 1;

  template <typename T>
  RAFT_INLINE_FUNCTION static constexpr T mod(T x) noexcept
  {
    return x & static_cast<T>(Mask);
  }
  template <typename T>
  RAFT_INLINE_FUNCTION static constexpr T div(T x) noexcept
  {
    return x >> Log2;
  }
  template <typename T>
  RAFT_INLINE_FUNCTION static constexpr T roundUp(T x) noexcept
  {
    return (x + static_cast<T>(Mask)) & ~static_cast<T>(Mask);
  }
  template <typename T>
  RAFT_INLINE_FUNCTION static constexpr T roundDown(T x) noexcept
  {
    return x & ~static_cast<T>(Mask);
  }
};

template <typename T>
RAFT_DEVICE_INLINE_FUNCTION T shfl(T val, int src_lane, int width = WarpSize, uint32_t mask = 0xffffffffu)
{
  return __shfl_sync(mask, val, src_lane, width);
}

template <typename T>
RAFT_DEVICE_INLINE_FUNCTION T shfl_xor(T val, int lane_mask, int width = WarpSize, uint32_t mask = 0xffffffffu)
{
  return __shfl_xor_sync(mask, val, lane_mask, width);
}

RAFT_DEVICE_INLINE_FUNCTION uint32_t ballot(bool predicate, uint32_t mask = 0xffffffffu)
{
  return __ballot_sync(mask, predicate);
}

RAFT_DEVICE_INLINE_FUNCTION void lds(uint32_t& x, const uint32_t* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(x) : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION void lds(float& x, const float* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(x) : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION void lds(uint2& x, const uint2* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x.x), "=r"(x.y) : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION void lds(uint4& x, const uint4* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
               : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION void lds(float2& x, const float2* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(x.x), "=f"(x.y) : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

RAFT_DEVICE_INLINE_FUNCTION void lds(float4& x, const float4* addr)
{
#ifdef __CUDA_ARCH__
  uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w)
               : "r"(smem_ptr));
#else
  x = *addr;
#endif
}

inline std::pair<int, int> getComputeCapability()
{
  int dev = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  int major = 0, minor = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  return {major, minor};
}

}  // namespace raft

namespace cuvs::distance {

enum class DistanceType : int {
  L2Expanded = 0,
  CosineExpanded = 1,
  InnerProduct = 2,
  BitwiseHamming = 3,
  L2SqrtExpanded = 4,
  L1 = 5,
  Canberra = 6,
  LInf = 7,
  Correlation = 8,
  Jaccard = 9,
  HellingerExpanded = 10,
  JensenShannon = 11,
  RussellRao = 12,
  DiceExpanded = 13,
};

}  // namespace cuvs::distance

namespace cuvs::neighbors::cagra {

enum class internal_dtype {
  F16,
  E5M2,
  F32,
  U8,
  I8,
};

}  // namespace cuvs::neighbors::cagra

namespace cuvs::neighbors::cagra::detail::utils {

template <class T>
_RAFT_HOST_DEVICE constexpr unsigned size_of() noexcept
{
  return static_cast<unsigned>(sizeof(T));
}

template <class BS_T, class FP_T>
union fp_conv {
  BS_T bs;
  FP_T fp;
};

template <class T>
_RAFT_HOST_DEVICE constexpr inline T get_max_value() noexcept
{
  if constexpr (std::is_same_v<T, float>) {
    return FLT_MAX;
  } else if constexpr (std::is_same_v<T, double>) {
    return DBL_MAX;
  } else if constexpr (std::is_same_v<T, std::uint32_t>) {
    return 0xffffffffu;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    return 0xffffffffffffffffULL;
  } else if constexpr (std::is_same_v<T, std::int32_t>) {
    return INT32_MAX;
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    return INT64_MAX;
  } else if constexpr (std::is_same_v<T, half>) {
    return fp_conv<std::uint16_t, half>{.bs = 0x7aff}.fp;
  } else {
    return ~T(0);
  }
}

template <int A, int B, class = void>
struct constexpr_max {
  static constexpr int value = A;
};

template <int A, int B>
struct constexpr_max<A, B, std::enable_if_t<(B > A), void>> {
  static constexpr int value = B;
};

template <class IdxT>
struct gen_index_msb_1_mask {
  static constexpr IdxT value = static_cast<IdxT>(1) << (sizeof(IdxT) * 8 - 1);
};

}  // namespace cuvs::neighbors::cagra::detail::utils

namespace cuvs::spatial::knn::detail::utils {

template <typename T>
struct config {};

template <>
struct config<double> {
  using value_t                    = double;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<float> {
  using value_t                    = float;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<half> {
  using value_t                    = half;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<uint8_t> {
  using value_t                    = uint32_t;
  static constexpr double kDivisor = 256.0;
};
template <>
struct config<int8_t> {
  using value_t                    = int32_t;
  static constexpr double kDivisor = 128.0;
};

template <typename T>
struct mapping {
  template <typename S>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x) const
    -> std::enable_if_t<std::is_same_v<S, T>, T>
  {
    return x;
  }

  template <typename S>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x) const
    -> std::enable_if_t<!std::is_same_v<S, T>, T>
  {
    constexpr double kMult = config<T>::kDivisor / config<S>::kDivisor;
    if constexpr (std::is_floating_point_v<S>) { return static_cast<T>(x * static_cast<S>(kMult)); }
    if constexpr (std::is_floating_point_v<T>) { return static_cast<T>(x) * static_cast<T>(kMult); }
    return static_cast<T>(static_cast<float>(x) * static_cast<float>(kMult));
  }

  template <typename S, typename... UnusedArgs>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x, UnusedArgs...) const
    -> std::enable_if_t<(sizeof...(UnusedArgs) > 0), T>
  {
    return (*this)(x);
  }
};

}  // namespace cuvs::spatial::knn::detail::utils
