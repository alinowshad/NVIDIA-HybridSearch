/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2024, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// TODO: This shouldn't be invoking anything from detail outside of neighbors/
#include <raft/core/detail/macros.hpp>
#include <raft/util/device_atomics.cuh>

#include <cstdint>

#define HASHMAP_LINEAR_PROBING

// #pragma GCC diagnostic push
// #pragma GCC diagnostic ignored
// #pragma GCC diagnostic pop
namespace cuvs::neighbors::cagra::detail {
namespace hashmap {

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION IdxT relaxed_device_load(const IdxT* ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  if constexpr (sizeof(IdxT) == 4) {
    uint32_t val;
    asm volatile("ld.global.relaxed.gpu.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return static_cast<IdxT>(val);
  }
#endif
  return *static_cast<const volatile IdxT*>(ptr);
}

RAFT_INLINE_FUNCTION uint32_t get_size(const uint32_t bitlen) { return 1U << bitlen; }

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION void init(IdxT* const table,
                                      const unsigned bitlen,
                                      unsigned FIRST_TID = 0)
{
  if (threadIdx.x < FIRST_TID) return;
  for (unsigned i = threadIdx.x - FIRST_TID; i < get_size(bitlen); i += blockDim.x - FIRST_TID) {
    table[i] = ~static_cast<IdxT>(0);
  }
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t insert(IdxT* const table,
                                            const uint32_t bitlen,
                                            const IdxT key)
{
  // Open addressing is used for collision resolution
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  uint32_t index        = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    if (SUPPORT_REMOVE == 0) {
      const IdxT existing = relaxed_device_load(&table[index]);
      if (existing == key) {
        return 0;
      }
      if (existing == hashval_empty) {
        const IdxT old = atomicCAS(&table[index], hashval_empty, key);
        if (old == hashval_empty) {
          return 1;
        } else if (old == key) {
          return 0;
        }
      }
    } else {
      const IdxT old = atomicCAS(&table[index], hashval_empty, key);
      if (old == hashval_empty) {
        return 1;
      } else if (old == key) {
        return 0;
      } else if (SUPPORT_REMOVE) {
        // Checks if this key has been removed before.
        const uint32_t old_rem = atomicCAS(&table[index], removed_key, key);
        if (old_rem == removed_key) {
          return 1;
        } else if (old_rem == key) {
          return 0;
        }
      }
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t search(IdxT* table, const uint32_t bitlen, const IdxT key)
{
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  IdxT index            = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    const IdxT val = table[index];
    if (val == key) {
      return 1;
    } else if (val == hashval_empty) {
      return 0;
    } else if (SUPPORT_REMOVE) {
      // Check if this key has been removed.
      if (val == removed_key) { return 0; }
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION uint32_t remove(IdxT* table, const uint32_t bitlen, const IdxT key)
{
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  IdxT index            = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    // To remove a key, set the MSB to 1.
    const uint32_t old = atomicCAS(&table[index], key, removed_key);
    if (old == key) {
      return 1;
    } else if (old == hashval_empty) {
      return 0;
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t
insert(unsigned team_size, IdxT* const table, const uint32_t bitlen, const IdxT key)
{
  IdxT ret = 0;
  if (threadIdx.x % team_size == 0) { ret = insert(table, bitlen, key); }
  for (unsigned offset = 1; offset < team_size; offset *= 2) {
    ret |= __shfl_xor_sync(0xffffffff, ret, offset);
  }
  return ret;
}

#if NAVIX_GEN_VISITED_HASH
template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION uint32_t insert_gen(IdxT* const table,
                                                const uint32_t bitlen,
                                                const IdxT key,
                                                const uint32_t gen_tag)
{
  if (gen_tag == 0u) {
    return insert<IdxT, 0>(table, bitlen, key);
  }
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1u;
  const IdxT clean_key    = key & 0xFFFFFu;
  const IdxT stamped_key  = clean_key | gen_tag;
  IdxT index              = (clean_key ^ (clean_key >> bitlen)) & bit_mask;

  for (unsigned i = 0; i < size; i++) {
    const IdxT existing = relaxed_device_load(&table[index]);
    if (existing == stamped_key) {
      return 0;
    }
    if ((existing & 0xFFF00000u) != gen_tag) {
      const IdxT old = atomicCAS(&table[index], existing, stamped_key);
      if (old == existing) {
        return 1;
      }
      if (old == stamped_key) {
        return 0;
      }
    }
    index = (index + 1u) & bit_mask;
  }
  return 0;
}

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION uint32_t insert_gen(unsigned team_size,
                                                IdxT* const table,
                                                const uint32_t bitlen,
                                                const IdxT key,
                                                const uint32_t gen_tag)
{
  IdxT ret = 0;
  if (threadIdx.x % team_size == 0) { ret = insert_gen(table, bitlen, key, gen_tag); }
  for (unsigned offset = 1; offset < team_size; offset *= 2) {
    ret |= __shfl_xor_sync(0xffffffff, ret, offset);
  }
  return ret;
}

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION uint32_t search_gen(IdxT* table,
                                                const uint32_t bitlen,
                                                const IdxT key,
                                                const uint32_t gen_tag)
{
  if (gen_tag == 0u) return search<IdxT, 0>(table, bitlen, key);
  const uint32_t size = get_size(bitlen);
  const uint32_t bit_mask = size - 1u;
  const IdxT clean_key = key & 0xFFFFFu;
  const IdxT stamped_key = clean_key | gen_tag;
  uint32_t index = (clean_key ^ (clean_key >> bitlen)) & bit_mask;
  for (uint32_t probe = 0u; probe < size; ++probe) {
    const IdxT existing = relaxed_device_load(&table[index]);
    if (existing == stamped_key) return 1u;
    if ((existing & 0xFFF00000u) != gen_tag) return 0u;
    index = (index + 1u) & bit_mask;
  }
  return 0u;
}
#endif

}  // namespace hashmap
}  // namespace cuvs::neighbors::cagra::detail
