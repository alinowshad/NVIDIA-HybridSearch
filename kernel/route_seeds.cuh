#pragma once

#include "generic_predicate.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace g0_guided_seeds {

inline constexpr uint32_t kNumClusters = 256u;
inline constexpr uint32_t kDim = 128u;
inline constexpr uint32_t kRoutedClusters = 32u;
inline constexpr uint32_t kNumTags = 50u;
inline constexpr uint32_t kMissingSeedId = 0xFFFFFFFFu;

__device__ __forceinline__ bool pair_greater(float da, uint16_t ia, float db, uint16_t ib) {
  return (da > db) || (da == db && ia > ib);
}

/**
 * Ranks all 256 centroids per query by exact (computed FP32 squared-L2, cluster_id) order
 * and gathers the top-32 representative node IDs from entry_ids[cluster * 50 + tag].
 *
 * Arithmetic note:
 *   Compiled under standard nvcc -O3 IEEE FP32 semantics without --use_fast_math.
 *   By default nvcc contracts `dist += dx * dx` into FMA (`fmaf`), while `dx = qv - cv`
 *   stays an unfused FP32 subtract. Rankings are exact with respect to the device-computed
 *   FP32 distances `dist` rather than guaranteeing FP64-identical ordering on near-ties.
 */
template <bool RecordDiagDists>
__global__ void route_and_gather_kernel(
    const float* __restrict__ queries,
    const int32_t* __restrict__ tags,
    uint32_t query_count,
    const float* __restrict__ centroids,
    const uint32_t* __restrict__ entry_ids,
    uint16_t* __restrict__ routes,
    uint32_t* __restrict__ seeds,
    float* __restrict__ diag_dists_out,
    uint32_t leaves_per_cluster = 1u) {
  const uint32_t q = blockIdx.x;
  if (q >= query_count) {
    return;
  }

  const uint32_t c = threadIdx.x;
  __shared__ float s_dist[kNumClusters];
  __shared__ uint16_t s_idx[kNumClusters];
  __shared__ uint32_t s_out_seeds[kRoutedClusters];

  float dist = 0.0f;
  if (c < kNumClusters) {
    const float4* q_ptr4 = reinterpret_cast<const float4*>(queries + static_cast<size_t>(q) * kDim);
    const float4* c_ptr4 = reinterpret_cast<const float4*>(centroids + static_cast<size_t>(c) * kDim);
#pragma unroll 8
    for (uint32_t d4 = 0; d4 < (kDim >> 2); ++d4) {
      const float4 qv = __ldg(&q_ptr4[d4]);
      const float4 cv = __ldg(&c_ptr4[d4]);
      const float dx = qv.x - cv.x;
      const float dy = qv.y - cv.y;
      const float dz = qv.z - cv.z;
      const float dw = qv.w - cv.w;
      dist += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    s_dist[c] = dist;
    s_idx[c] = static_cast<uint16_t>(c);
    if constexpr (RecordDiagDists) {
      diag_dists_out[static_cast<size_t>(q) * kNumClusters + c] = dist;
    }
  }
  __syncthreads();

  // Bitonic sort across all 256 (distance, cluster_id) pairs establishes a strict total order.
  for (uint32_t k = 2u; k <= kNumClusters; k <<= 1u) {
    for (uint32_t j = (k >> 1u); j > 0u; j >>= 1u) {
      if (c < kNumClusters) {
        const uint32_t ixj = c ^ j;
        if (ixj > c && ixj < kNumClusters) {
          const bool ascending = ((c & k) == 0u);
          const float dc = s_dist[c];
          const float dx = s_dist[ixj];
          const uint16_t ic = s_idx[c];
          const uint16_t ix = s_idx[ixj];
          const bool do_swap = ascending ? pair_greater(dc, ic, dx, ix)
                                         : pair_greater(dx, ix, dc, ic);
          if (do_swap) {
            s_dist[c] = dx;
            s_dist[ixj] = dc;
            s_idx[c] = ix;
            s_idx[ixj] = ic;
          }
        }
      }
      __syncthreads();
    }
  }

  // Overwrite every output slot on every invocation, including missing sentinels 0xffffffff.
  if (leaves_per_cluster == 1u) {
    if (c < kRoutedClusters) {
      const uint16_t cid = s_idx[c];
      const int32_t tag = tags[q];
      const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + c;
      routes[out_slot] = cid;
      seeds[out_slot] = entry_ids[static_cast<size_t>(cid) * kNumTags + static_cast<size_t>(tag)];
    }
  } else {
    if (c < kRoutedClusters) {
      const int32_t tag = tags[q];
      uint32_t collected = 0u;
      for (uint32_t r = 0u; r < kNumClusters && collected < kRoutedClusters; ++r) {
        const uint16_t cid = s_idx[r];
        uint32_t leaf_id = kMissingSeedId;
        if (c < leaves_per_cluster) {
          leaf_id = entry_ids[(static_cast<size_t>(cid) * kNumTags + static_cast<size_t>(tag)) *
                                  static_cast<size_t>(leaves_per_cluster) +
                              static_cast<size_t>(c)];
        }
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, leaf_id != kMissingSeedId);
        const uint32_t n_valid = __popc(valid_mask);
        if (n_valid > 0u) {
          if (leaf_id != kMissingSeedId) {
            const uint32_t rank = __popc(valid_mask & ((1u << c) - 1u));
            const uint32_t slot = collected + rank;
            if (slot < kRoutedClusters) {
              s_out_seeds[slot] = leaf_id;
            }
          }
          collected += n_valid;
        }
      }
      __syncwarp(0xffffffffu);
      const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + c;
      routes[out_slot] = s_idx[c];
      seeds[out_slot] = (c < collected) ? s_out_seeds[c] : kMissingSeedId;
    }
  }
}

__global__ void bitonic_gather_from_scores_kernel(
    const float* __restrict__ d_scores,
    const float* __restrict__ d_c_norm2,
    const int32_t* __restrict__ tags,
    uint32_t query_count,
    const uint32_t* __restrict__ entry_ids,
    uint16_t* __restrict__ routes,
    uint32_t* __restrict__ seeds,
    uint32_t leaves_per_cluster) {
  const uint32_t q = blockIdx.x;
  if (q >= query_count) {
    return;
  }

  const uint32_t c = threadIdx.x;
  __shared__ float s_dist[kNumClusters];
  __shared__ uint16_t s_idx[kNumClusters];
  __shared__ uint32_t s_out_seeds[kRoutedClusters];

  if (c < kNumClusters) {
    s_dist[c] = d_scores[static_cast<size_t>(q) * kNumClusters + c] + d_c_norm2[c];
    s_idx[c] = static_cast<uint16_t>(c);
  }
  __syncthreads();

  for (uint32_t k = 2u; k <= kNumClusters; k <<= 1u) {
    for (uint32_t j = (k >> 1u); j > 0u; j >>= 1u) {
      if (c < kNumClusters) {
        const uint32_t ixj = c ^ j;
        if (ixj > c && ixj < kNumClusters) {
          const bool ascending = ((c & k) == 0u);
          const float dc = s_dist[c];
          const float dx = s_dist[ixj];
          const uint16_t ic = s_idx[c];
          const uint16_t ix = s_idx[ixj];
          const bool do_swap = ascending ? pair_greater(dc, ic, dx, ix)
                                         : pair_greater(dx, ix, dc, ic);
          if (do_swap) {
            s_dist[c] = dx;
            s_dist[ixj] = dc;
            s_idx[c] = ix;
            s_idx[ixj] = ic;
          }
        }
      }
      __syncthreads();
    }
  }

  if (leaves_per_cluster == 1u) {
    if (c < kRoutedClusters) {
      const uint16_t cid = s_idx[c];
      const int32_t tag = tags[q];
      const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + c;
      routes[out_slot] = cid;
      seeds[out_slot] = entry_ids[static_cast<size_t>(cid) * kNumTags + static_cast<size_t>(tag)];
    }
  } else {
    if (c < kRoutedClusters) {
      const int32_t tag = tags[q];
      uint32_t collected = 0u;
      for (uint32_t r = 0u; r < kNumClusters && collected < kRoutedClusters; ++r) {
        const uint16_t cid = s_idx[r];
        uint32_t leaf_id = kMissingSeedId;
        if (c < leaves_per_cluster) {
          leaf_id = entry_ids[(static_cast<size_t>(cid) * kNumTags + static_cast<size_t>(tag)) *
                                  static_cast<size_t>(leaves_per_cluster) +
                              static_cast<size_t>(c)];
        }
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, leaf_id != kMissingSeedId);
        const uint32_t n_valid = __popc(valid_mask);
        if (n_valid > 0u) {
          if (leaf_id != kMissingSeedId) {
            const uint32_t rank = __popc(valid_mask & ((1u << c) - 1u));
            const uint32_t slot = collected + rank;
            if (slot < kRoutedClusters) {
              s_out_seeds[slot] = leaf_id;
            }
          }
          collected += n_valid;
        }
      }
      __syncwarp(0xffffffffu);
      const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + c;
      routes[out_slot] = s_idx[c];
      seeds[out_slot] = (c < collected) ? s_out_seeds[c] : kMissingSeedId;
    }
  }
}

__device__ __forceinline__ uint16_t warp_argmin_8(float reg_d[8], uint32_t lane) {
  float best_d = reg_d[0];
  uint32_t best_i = 0u;
#pragma unroll
  for (uint32_t i = 1u; i < 8u; ++i) {
    if (reg_d[i] < best_d) {
      best_d = reg_d[i];
      best_i = i;
    }
  }
  uint32_t best_cid = best_i * 32u + lane;

#pragma unroll
  for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
    const float other_d = __shfl_xor_sync(0xffffffffu, best_d, offset);
    const uint32_t other_cid = __shfl_xor_sync(0xffffffffu, best_cid, offset);
    if ((other_d < best_d) || (other_d == best_d && other_cid < best_cid)) {
      best_d = other_d;
      best_cid = other_cid;
    }
  }

  if ((best_cid & 31u) == lane) {
    reg_d[best_cid >> 5u] = FLT_MAX;
  }
  return static_cast<uint16_t>(best_cid);
}

__global__ void fast_topk_gather_kernel(
    const float* __restrict__ d_scores,
    const float* __restrict__ d_c_norm2,
    const int32_t* __restrict__ tags,
    uint32_t query_count,
    const uint32_t* __restrict__ entry_ids,
    uint16_t* __restrict__ routes,
    uint32_t* __restrict__ seeds,
    uint32_t leaves_per_cluster) {
  constexpr uint32_t kWarpsPerBlock = 4u;
  __shared__ float s_c_norm2[kNumClusters];
  __shared__ uint32_t s_out_seeds[kWarpsPerBlock][kRoutedClusters];
  __shared__ uint16_t s_out_routes[kWarpsPerBlock][kRoutedClusters];

  const uint32_t tid = threadIdx.x;
  s_c_norm2[tid] = d_c_norm2[tid];
  s_c_norm2[tid + 128u] = d_c_norm2[tid + 128u];
  __syncthreads();

  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t q = blockIdx.x * kWarpsPerBlock + warp_id;
  if (q >= query_count) {
    return;
  }

  float reg_d[8];
  const float* q_scores = d_scores + static_cast<size_t>(q) * kNumClusters;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t cid = i * 32u + lane;
    reg_d[i] = q_scores[cid] + s_c_norm2[cid];
  }

  const int32_t tag = tags[q];
  const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + lane;

  if (leaves_per_cluster == 1u) {
    uint16_t my_cid = 0u;
#pragma unroll 4
    for (uint32_t r = 0u; r < kRoutedClusters; ++r) {
      const uint16_t cid = warp_argmin_8(reg_d, lane);
      if (lane == r) {
        my_cid = cid;
      }
    }
    routes[out_slot] = my_cid;
    seeds[out_slot] =
        entry_ids[static_cast<size_t>(my_cid) * kNumTags + static_cast<size_t>(tag)];
    return;
  }

  uint32_t collected = 0u;
  uint32_t r_count = 0u;
  uint16_t last_cid = 0u;
  for (uint32_t r = 0u; r < kNumClusters && collected < kRoutedClusters; ++r) {
    const uint16_t cid = warp_argmin_8(reg_d, lane);
    last_cid = cid;
    if (r < kRoutedClusters) {
      if (lane == 0u) {
        s_out_routes[warp_id][r] = cid;
      }
      r_count = r + 1u;
    }
    uint32_t leaf_id = kMissingSeedId;
    if (lane < leaves_per_cluster) {
      leaf_id = entry_ids[(static_cast<size_t>(cid) * kNumTags + static_cast<size_t>(tag)) *
                              static_cast<size_t>(leaves_per_cluster) +
                          static_cast<size_t>(lane)];
    }
    const uint32_t valid_mask = __ballot_sync(0xffffffffu, leaf_id != kMissingSeedId);
    const uint32_t n_valid = __popc(valid_mask);
    if (n_valid > 0u) {
      if (leaf_id != kMissingSeedId) {
        const uint32_t rank = __popc(valid_mask & ((1u << lane) - 1u));
        const uint32_t slot = collected + rank;
        if (slot < kRoutedClusters) {
          s_out_seeds[warp_id][slot] = leaf_id;
        }
      }
      collected += n_valid;
    }
  }
  __syncwarp(0xffffffffu);
  uint16_t route_cid = last_cid;
  if (lane < r_count) {
    route_cid = s_out_routes[warp_id][lane];
  }
  routes[out_slot] = route_cid;
  seeds[out_slot] = (lane < collected) ? s_out_seeds[warp_id][lane] : kMissingSeedId;
}

__global__ void compute_centroid_norms_kernel(
    const float* __restrict__ centroids,
    float* __restrict__ d_c_norm2) {
  const uint32_t c = blockIdx.x;
  if (c >= kNumClusters) {
    return;
  }
  const uint32_t lane = threadIdx.x;
  const float* row = centroids + static_cast<size_t>(c) * kDim;
  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const float v = row[i * 32u + lane];
    sum += v * v;
  }
#pragma unroll
  for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (lane == 0u) {
    d_c_norm2[c] = sum;
  }
}

struct alignas(8) Half4 {
  __half2 lo;
  __half2 hi;
};

__global__ void cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t num_float4) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const float4* src4 = reinterpret_cast<const float4*>(src);
  Half4* dst4 = reinterpret_cast<Half4*>(dst);
  for (size_t i = idx; i < num_float4; i += stride) {
    const float4 v = __ldg(&src4[i]);
    Half4 out;
    out.lo = __float22half2_rn(make_float2(v.x, v.y));
    out.hi = __float22half2_rn(make_float2(v.z, v.w));
    dst4[i] = out;
  }
}

__global__ void build_query_schedule_keys_kernel(
    const int32_t* __restrict__ tags,
    const uint16_t* __restrict__ routes,
    uint32_t query_count,
    const uint16_t* __restrict__ d_cluster_rank,
    uint16_t* __restrict__ keys_in,
    uint32_t* __restrict__ qids_in) {
  const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= query_count) {
    return;
  }
  const uint16_t tag = static_cast<uint16_t>(tags[q]);
  const uint16_t top1_c = routes[static_cast<size_t>(q) * kRoutedClusters];
  const uint16_t c_rank = d_cluster_rank[top1_c];
  keys_in[q] = static_cast<uint16_t>((tag << 8u) | (c_rank & 0xFFu));
  qids_in[q] = q;
}

namespace detail {

inline int get_router_mode() {
  const char* env = std::getenv("NAVIX_ROUTER_MODE");
  if (!env || env[0] == '\0') {
    return 2;
  }
  if (env[1] == '\0') {
    if (env[0] == '0') return 0;
    if (env[0] == '1') return 1;
    if (env[0] == '2') return 2;
    if (env[0] == '3') return 3;
  }
  return 2;
}

class FastRouterContext {
 public:
  cublasHandle_t handle = nullptr;
  int device_id = -1;
  float* d_c_norm2 = nullptr;
  const float* last_centroids = nullptr;
  __half* d_centroids_fp16 = nullptr;
  bool centroids_fp16_valid = false;
  float* d_scores = nullptr;
  size_t scores_capacity = 0u;
  __half* d_queries_fp16 = nullptr;
  size_t queries_fp16_capacity = 0u;
  uint16_t* d_sched_keys_in = nullptr;
  uint16_t* d_sched_keys_out = nullptr;
  uint32_t* d_sched_qids_in = nullptr;
  size_t sched_capacity = 0u;
  void* d_cub_temp = nullptr;
  size_t cub_temp_bytes = 0u;

  FastRouterContext() = default;
  FastRouterContext(const FastRouterContext&) = delete;
  FastRouterContext& operator=(const FastRouterContext&) = delete;

  ~FastRouterContext() {
    release();
  }

  void release() {
    if (d_cub_temp) {
      cudaFree(d_cub_temp);
      d_cub_temp = nullptr;
    }
    cub_temp_bytes = 0u;
    if (d_sched_qids_in) {
      cudaFree(d_sched_qids_in);
      d_sched_qids_in = nullptr;
    }
    if (d_sched_keys_out) {
      cudaFree(d_sched_keys_out);
      d_sched_keys_out = nullptr;
    }
    if (d_sched_keys_in) {
      cudaFree(d_sched_keys_in);
      d_sched_keys_in = nullptr;
    }
    sched_capacity = 0u;
    if (d_queries_fp16) {
      cudaFree(d_queries_fp16);
      d_queries_fp16 = nullptr;
    }
    queries_fp16_capacity = 0u;
    if (d_scores) {
      cudaFree(d_scores);
      d_scores = nullptr;
    }
    scores_capacity = 0u;
    if (d_centroids_fp16) {
      cudaFree(d_centroids_fp16);
      d_centroids_fp16 = nullptr;
    }
    centroids_fp16_valid = false;
    if (d_c_norm2) {
      cudaFree(d_c_norm2);
      d_c_norm2 = nullptr;
    }
    last_centroids = nullptr;
    if (handle) {
      cublasDestroy(handle);
      handle = nullptr;
    }
    device_id = -1;
    (void)cudaGetLastError();
  }

  void invalidate_centroids() {
    last_centroids = nullptr;
    centroids_fp16_valid = false;
  }

  cudaError_t ensure_ready(cudaStream_t stream) {
    int cur_dev = 0;
    cudaError_t err = cudaGetDevice(&cur_dev);
    if (err != cudaSuccess) {
      return err;
    }
    if ((handle != nullptr || sched_capacity > 0u || d_cub_temp != nullptr) && device_id != cur_dev) {
      release();
    }
    if (handle == nullptr) {
      if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        handle = nullptr;
        return cudaErrorInitializationError;
      }
      device_id = cur_dev;
    }
    if (d_c_norm2 == nullptr) {
      err = cudaMalloc(reinterpret_cast<void**>(&d_c_norm2),
                       static_cast<size_t>(kNumClusters) * sizeof(float));
      if (err != cudaSuccess) {
        d_c_norm2 = nullptr;
        return err;
      }
    }
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
      return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  }

  cudaError_t ensure_scores_capacity(size_t needed_elems) {
    if (needed_elems <= scores_capacity) {
      return cudaSuccess;
    }
    if (d_scores) {
      cudaFree(d_scores);
      d_scores = nullptr;
      scores_capacity = 0u;
    }
    const cudaError_t err =
        cudaMalloc(reinterpret_cast<void**>(&d_scores), needed_elems * sizeof(float));
    if (err != cudaSuccess) {
      d_scores = nullptr;
      return err;
    }
    scores_capacity = needed_elems;
    return cudaSuccess;
  }

  cudaError_t ensure_fp16_buffers(size_t needed_q_elems) {
    if (d_centroids_fp16 == nullptr) {
      const cudaError_t err = cudaMalloc(
          reinterpret_cast<void**>(&d_centroids_fp16),
          static_cast<size_t>(kNumClusters) * kDim * sizeof(__half));
      if (err != cudaSuccess) {
        d_centroids_fp16 = nullptr;
        return err;
      }
      centroids_fp16_valid = false;
    }
    if (needed_q_elems > queries_fp16_capacity) {
      if (d_queries_fp16) {
        cudaFree(d_queries_fp16);
        d_queries_fp16 = nullptr;
        queries_fp16_capacity = 0u;
      }
      const cudaError_t err =
          cudaMalloc(reinterpret_cast<void**>(&d_queries_fp16), needed_q_elems * sizeof(__half));
      if (err != cudaSuccess) {
        d_queries_fp16 = nullptr;
        return err;
      }
      queries_fp16_capacity = needed_q_elems;
    }
    return cudaSuccess;
  }

  cudaError_t ensure_schedule_buffers(
      uint32_t query_count,
      uint32_t* d_sorted_qids_out,
      cudaStream_t stream) {
    if (query_count == 0u) {
      return cudaSuccess;
    }
    int cur_dev = 0;
    cudaError_t err = cudaGetDevice(&cur_dev);
    if (err != cudaSuccess) {
      return err;
    }
    if ((handle != nullptr || sched_capacity > 0u || d_cub_temp != nullptr) && device_id != cur_dev) {
      release();
    }
    if (device_id < 0) {
      device_id = cur_dev;
    }

    if (static_cast<size_t>(query_count) > sched_capacity) {
      if (d_sched_qids_in) {
        cudaFree(d_sched_qids_in);
        d_sched_qids_in = nullptr;
      }
      if (d_sched_keys_out) {
        cudaFree(d_sched_keys_out);
        d_sched_keys_out = nullptr;
      }
      if (d_sched_keys_in) {
        cudaFree(d_sched_keys_in);
        d_sched_keys_in = nullptr;
      }
      sched_capacity = 0u;

      const size_t cap = static_cast<size_t>(query_count);
      err = cudaMalloc(reinterpret_cast<void**>(&d_sched_keys_in), cap * sizeof(uint16_t));
      if (err != cudaSuccess) {
        d_sched_keys_in = nullptr;
        return err;
      }
      err = cudaMalloc(reinterpret_cast<void**>(&d_sched_keys_out), cap * sizeof(uint16_t));
      if (err != cudaSuccess) {
        cudaFree(d_sched_keys_in);
        d_sched_keys_in = nullptr;
        d_sched_keys_out = nullptr;
        return err;
      }
      err = cudaMalloc(reinterpret_cast<void**>(&d_sched_qids_in), cap * sizeof(uint32_t));
      if (err != cudaSuccess) {
        cudaFree(d_sched_keys_out);
        cudaFree(d_sched_keys_in);
        d_sched_keys_in = nullptr;
        d_sched_keys_out = nullptr;
        d_sched_qids_in = nullptr;
        return err;
      }
      sched_capacity = cap;
    }

    size_t needed_temp_bytes = 0u;
    err = cub::DeviceRadixSort::SortPairs(
        nullptr,
        needed_temp_bytes,
        d_sched_keys_in,
        d_sched_keys_out,
        d_sched_qids_in,
        d_sorted_qids_out,
        static_cast<int>(query_count),
        0,
        14,
        stream);
    if (err != cudaSuccess) {
      return err;
    }
    if (needed_temp_bytes == 0u) {
      needed_temp_bytes = 1u;
    }
    if (needed_temp_bytes > cub_temp_bytes) {
      if (d_cub_temp) {
        cudaFree(d_cub_temp);
        d_cub_temp = nullptr;
        cub_temp_bytes = 0u;
      }
      err = cudaMalloc(&d_cub_temp, needed_temp_bytes);
      if (err != cudaSuccess) {
        d_cub_temp = nullptr;
        return err;
      }
      cub_temp_bytes = needed_temp_bytes;
    }
    return cudaSuccess;
  }
};

inline FastRouterContext& get_fast_router_context() {
  static FastRouterContext ctx;
  return ctx;
}

inline void invalidate_fast_router_cache() {
  get_fast_router_context().invalidate_centroids();
}

inline cudaError_t validate_launch_args(
    const float* queries,
    const int32_t* tags,
    uint32_t query_count,
    const float* centroids,
    const uint32_t* entry_ids,
    const uint16_t* routes,
    const uint32_t* seeds,
    const float* diag_dists_out,
    bool require_diag,
    uint32_t leaves_per_cluster = 1u) {
  if (leaves_per_cluster == 0u || leaves_per_cluster > kRoutedClusters) {
    return cudaErrorInvalidValue;
  }
  if (query_count == 0u) {
    return cudaSuccess;
  }
  if (!queries || !tags || !centroids || !entry_ids || !routes || !seeds) {
    return cudaErrorInvalidDevicePointer;
  }
  if (require_diag && !diag_dists_out) {
    return cudaErrorInvalidDevicePointer;
  }
  if (((reinterpret_cast<uintptr_t>(queries) | reinterpret_cast<uintptr_t>(centroids)) & 0xFu) != 0u) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

}  // namespace detail

/**
 * Raw device launcher for online centroid routing and seed-table gather.
 *
 * Preconditions (enforced by caller at host/fixture boundary; no serving-path D2H checks):
 *   - All non-empty pointers refer to device-resident storage on `stream`'s active GPU.
 *   - `queries` is contiguous [query_count, 128] finite float32, 16-byte aligned.
 *   - `tags` is contiguous [query_count] int32 with every tag in [0, 49].
 *   - `centroids` is contiguous [256, 128] finite float32, 16-byte aligned.
 *   - `entry_ids` is contiguous [256, 50, leaves_per_cluster] uint32 (valid node ID or 0xffffffff).
 *   - `routes` is contiguous [query_count, 32] uint16; `seeds` is contiguous [query_count, 32] uint32.
 *   - If `query_count == 0`, returns `cudaSuccess` immediately without launching a CUDA kernel.
 */
inline cudaError_t launch_guidance(
    const float* queries,
    const int32_t* tags,
    uint32_t query_count,
    const float* centroids,
    const uint32_t* entry_ids,
    uint16_t* routes,
    uint32_t* seeds,
    cudaStream_t stream,
    uint32_t leaves_per_cluster = 1u) {
  if (query_count == 0u) {
    return cudaSuccess;
  }
  const cudaError_t arg_err = detail::validate_launch_args(
      queries, tags, query_count, centroids, entry_ids, routes, seeds, nullptr, false, leaves_per_cluster);
  if (arg_err != cudaSuccess) {
    return arg_err;
  }

  const int mode = detail::get_router_mode();
  if (mode == 0) {
    route_and_gather_kernel<false><<<query_count, kNumClusters, 0, stream>>>(
        queries, tags, query_count, centroids, entry_ids, routes, seeds, nullptr, leaves_per_cluster);
    return cudaPeekAtLastError();
  }

  detail::FastRouterContext& ctx = detail::get_fast_router_context();
  cudaError_t err = ctx.ensure_ready(stream);
  if (err != cudaSuccess) {
    return err;
  }

  if (ctx.last_centroids != centroids) {
    compute_centroid_norms_kernel<<<kNumClusters, 32u, 0, stream>>>(centroids, ctx.d_c_norm2);
    err = cudaPeekAtLastError();
    if (err != cudaSuccess) {
      return err;
    }
    ctx.last_centroids = centroids;
    ctx.centroids_fp16_valid = false;
  }

  const size_t needed_scores = static_cast<size_t>(query_count) * kNumClusters;
  err = ctx.ensure_scores_capacity(needed_scores);
  if (err != cudaSuccess) {
    return err;
  }

  const float alpha = -2.0f;
  const float beta = 0.0f;

  if (mode == 1 || mode == 2) {
#if CUDART_VERSION >= 11000
    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
#else
    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
#endif
    const cublasStatus_t st = cublasGemmEx(
        ctx.handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(kNumClusters),
        static_cast<int>(query_count),
        static_cast<int>(kDim),
        &alpha,
        centroids,
        CUDA_R_32F,
        static_cast<int>(kDim),
        queries,
        CUDA_R_32F,
        static_cast<int>(kDim),
        &beta,
        ctx.d_scores,
        CUDA_R_32F,
        static_cast<int>(kNumClusters),
        compute_type,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      return cudaErrorInvalidValue;
    }

    if (mode == 1) {
      bitonic_gather_from_scores_kernel<<<query_count, kNumClusters, 0, stream>>>(
          ctx.d_scores, ctx.d_c_norm2, tags, query_count, entry_ids, routes, seeds, leaves_per_cluster);
    } else {
      const uint32_t grid = (query_count + 3u) / 4u;
      fast_topk_gather_kernel<<<grid, 128u, 0, stream>>>(
          ctx.d_scores, ctx.d_c_norm2, tags, query_count, entry_ids, routes, seeds, leaves_per_cluster);
    }
    return cudaPeekAtLastError();
  }

  // Mode 3: FP16 Tensor Core GEMM + 1-warp/query register warp_argmin_8 early-exit gather
  const size_t needed_q_elems = static_cast<size_t>(query_count) * kDim;
  err = ctx.ensure_fp16_buffers(needed_q_elems);
  if (err != cudaSuccess) {
    return err;
  }

  if (!ctx.centroids_fp16_valid) {
    const size_t c_float4 = static_cast<size_t>(kNumClusters) * (kDim / 4u);
    const uint32_t c_grid = static_cast<uint32_t>((c_float4 + 255u) / 256u);
    cast_f32_to_f16_kernel<<<c_grid, 256u, 0, stream>>>(centroids, ctx.d_centroids_fp16, c_float4);
    err = cudaPeekAtLastError();
    if (err != cudaSuccess) {
      return err;
    }
    ctx.centroids_fp16_valid = true;
  }

  const size_t q_float4 = static_cast<size_t>(query_count) * (kDim / 4u);
  const uint32_t q_grid = static_cast<uint32_t>(std::min<size_t>((q_float4 + 255u) / 256u, 65535u));
  cast_f32_to_f16_kernel<<<q_grid, 256u, 0, stream>>>(queries, ctx.d_queries_fp16, q_float4);
  err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    return err;
  }

  const cublasStatus_t st = cublasGemmEx(
      ctx.handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      static_cast<int>(kNumClusters),
      static_cast<int>(query_count),
      static_cast<int>(kDim),
      &alpha,
      ctx.d_centroids_fp16,
      CUDA_R_16F,
      static_cast<int>(kDim),
      ctx.d_queries_fp16,
      CUDA_R_16F,
      static_cast<int>(kDim),
      &beta,
      ctx.d_scores,
      CUDA_R_32F,
      static_cast<int>(kNumClusters),
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorInvalidValue;
  }

  const uint32_t grid = (query_count + 3u) / 4u;
  fast_topk_gather_kernel<<<grid, 128u, 0, stream>>>(
      ctx.d_scores, ctx.d_c_norm2, tags, query_count, entry_ids, routes, seeds, leaves_per_cluster);
  return cudaPeekAtLastError();
}

/**
 * Diagnostic twin of `launch_guidance` recording all unsorted 256 device distances per query
 * into `diag_dists_out` ([query_count, 256] float32) outside production serving paths.
 */
inline cudaError_t launch_guidance_diagnostic(
    const float* queries,
    const int32_t* tags,
    uint32_t query_count,
    const float* centroids,
    const uint32_t* entry_ids,
    uint16_t* routes,
    uint32_t* seeds,
    float* diag_dists_out,
    cudaStream_t stream,
    uint32_t leaves_per_cluster = 1u) {
  if (query_count == 0u) {
    return cudaSuccess;
  }
  const cudaError_t arg_err = detail::validate_launch_args(
      queries, tags, query_count, centroids, entry_ids, routes, seeds, diag_dists_out, true, leaves_per_cluster);
  if (arg_err != cudaSuccess) {
    return arg_err;
  }
  route_and_gather_kernel<true><<<query_count, kNumClusters, 0, stream>>>(
      queries, tags, query_count, centroids, entry_ids, routes, seeds, diag_dists_out, leaves_per_cluster);
  return cudaPeekAtLastError();
}

/**
 * Compute deterministic SVD principal-axis ranks (0 .. n_clusters-1) for centroids
 * via 20-step power iteration on centered centroids.
 */
inline void compute_centroid_svd_ranks_host(
    const float* centroids,
    uint32_t n_clusters,
    uint32_t dim,
    std::vector<uint16_t>& out_ranks) {
  out_ranks.clear();
  if (n_clusters == 0u) {
    return;
  }
  if (n_clusters == 1u || dim == 0u || centroids == nullptr) {
    out_ranks.resize(n_clusters);
    for (uint32_t c = 0u; c < n_clusters; ++c) {
      out_ranks[c] = static_cast<uint16_t>(c);
    }
    return;
  }

  std::vector<double> mean(dim, 0.0);
  for (uint32_t c = 0u; c < n_clusters; ++c) {
    const float* row = centroids + static_cast<size_t>(c) * dim;
    for (uint32_t d = 0u; d < dim; ++d) {
      mean[d] += static_cast<double>(row[d]);
    }
  }
  const double inv_n = 1.0 / static_cast<double>(n_clusters);
  for (uint32_t d = 0u; d < dim; ++d) {
    mean[d] *= inv_n;
  }

  std::vector<double> centered(static_cast<size_t>(n_clusters) * dim);
  for (uint32_t c = 0u; c < n_clusters; ++c) {
    const float* row = centroids + static_cast<size_t>(c) * dim;
    double* dst = centered.data() + static_cast<size_t>(c) * dim;
    for (uint32_t d = 0u; d < dim; ++d) {
      dst[d] = static_cast<double>(row[d]) - mean[d];
    }
  }

  std::vector<double> v(dim, 0.0);
  double init_norm2 = 0.0;
  for (uint32_t d = 0u; d < dim; ++d) {
    const double val = std::sin(static_cast<double>(d + 1u) * 1.23456789) + 1.0;
    v[d] = val;
    init_norm2 += val * val;
  }
  const double inv_init = 1.0 / std::sqrt(init_norm2);
  for (uint32_t d = 0u; d < dim; ++d) {
    v[d] *= inv_init;
  }

  std::vector<double> u(n_clusters, 0.0);
  std::vector<double> w(dim, 0.0);
  for (uint32_t it = 0u; it < 20u; ++it) {
    for (uint32_t c = 0u; c < n_clusters; ++c) {
      const double* row = centered.data() + static_cast<size_t>(c) * dim;
      double dot = 0.0;
      for (uint32_t d = 0u; d < dim; ++d) {
        dot += row[d] * v[d];
      }
      u[c] = dot;
    }
    std::fill(w.begin(), w.end(), 0.0);
    for (uint32_t c = 0u; c < n_clusters; ++c) {
      const double* row = centered.data() + static_cast<size_t>(c) * dim;
      const double uc = u[c];
      for (uint32_t d = 0u; d < dim; ++d) {
        w[d] += row[d] * uc;
      }
    }
    double norm2 = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) {
      norm2 += w[d] * w[d];
    }
    const double norm = std::sqrt(norm2);
    if (norm <= 1e-18) {
      break;
    }
    const double inv_norm = 1.0 / norm;
    for (uint32_t d = 0u; d < dim; ++d) {
      v[d] = w[d] * inv_norm;
    }
  }

  std::vector<double> proj(n_clusters, 0.0);
  for (uint32_t c = 0u; c < n_clusters; ++c) {
    const double* row = centered.data() + static_cast<size_t>(c) * dim;
    double dot = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) {
      dot += row[d] * v[d];
    }
    proj[c] = dot;
  }

  std::vector<uint32_t> order(n_clusters);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (proj[a] != proj[b]) return proj[a] < proj[b];
    return a < b;
  });

  out_ranks.assign(n_clusters, 0u);
  for (uint32_t r = 0u; r < n_clusters; ++r) {
    out_ranks[order[r]] = static_cast<uint16_t>(r);
  }
}

/**
 * Pre-allocate scratch buffers in FastRouterContext outside the timed search loop.
 */
inline cudaError_t prepare_online_query_schedule(
    uint32_t query_count,
    uint32_t* d_sorted_qids_out,
    cudaStream_t stream) {
  if (query_count == 0u) {
    return cudaSuccess;
  }
  if (!d_sorted_qids_out) {
    return cudaErrorInvalidDevicePointer;
  }
  return detail::get_fast_router_context().ensure_schedule_buffers(
      query_count, d_sorted_qids_out, stream);
}

/**
 * Online GPU (Tag, Cluster) query batch scheduling via CUB 14-bit radix SortPairs.
 * Zero per-batch cudaMalloc when buffers are pre-allocated or capacity >= query_count.
 */
inline cudaError_t launch_online_query_schedule(
    const int32_t* tags,
    const uint16_t* routes,
    uint32_t query_count,
    const uint16_t* d_cluster_rank,
    uint32_t* d_sorted_qids_out,
    cudaStream_t stream) {
  if (query_count == 0u) {
    return cudaSuccess;
  }
  if (!tags || !routes || !d_cluster_rank || !d_sorted_qids_out) {
    return cudaErrorInvalidDevicePointer;
  }

  detail::FastRouterContext& ctx = detail::get_fast_router_context();
  cudaError_t err = ctx.ensure_schedule_buffers(query_count, d_sorted_qids_out, stream);
  if (err != cudaSuccess) {
    return err;
  }

  const uint32_t grid = (query_count + 255u) / 256u;
  build_query_schedule_keys_kernel<<<grid, 256u, 0, stream>>>(
      tags,
      routes,
      query_count,
      d_cluster_rank,
      ctx.d_sched_keys_in,
      ctx.d_sched_qids_in);
  err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    return err;
  }

  size_t temp_bytes = ctx.cub_temp_bytes;
  err = cub::DeviceRadixSort::SortPairs(
      ctx.d_cub_temp,
      temp_bytes,
      ctx.d_sched_keys_in,
      ctx.d_sched_keys_out,
      ctx.d_sched_qids_in,
      d_sorted_qids_out,
      static_cast<int>(query_count),
      0,
      14,
      stream);
  if (err != cudaSuccess) {
    return err;
  }
  return cudaPeekAtLastError();
}

/**
 * Predicate-agnostic GPU bitplane warp cluster-scan seed gather.
 * Uses only cluster_offsets[0..256] (1 KB, zero tag knowledge) and evaluates
 * arbitrary QueryPredicateDesc (multi-attribute AND/OR, >64 attrs, numeric ranges)
 * at 1,024 nodes per warp iteration (32 lanes x 32-bit bitplane words).
 */
__global__ void fast_topk_generic_gather_kernel(
    const float* __restrict__ d_scores,
    const float* __restrict__ d_c_norm2,
    uint32_t query_count,
    uint32_t query_id_offset,
    const uint32_t* __restrict__ cluster_offsets,
    navix_generic::GenericFilterData filter_data,
    uint16_t* __restrict__ routes,
    uint32_t* __restrict__ seeds,
    uint32_t max_clusters_to_scan = 64u) {
  constexpr uint32_t kWarpsPerBlock = 4u;
  __shared__ float s_c_norm2[kNumClusters];
  __shared__ uint32_t s_out_seeds[kWarpsPerBlock][kRoutedClusters];
  __shared__ uint16_t s_out_routes[kWarpsPerBlock][kRoutedClusters];
  __shared__ navix_generic::QueryPredicateDesc s_preds[kWarpsPerBlock];

  const uint32_t tid = threadIdx.x;
  s_c_norm2[tid] = d_c_norm2[tid];
  s_c_norm2[tid + 128u] = d_c_norm2[tid + 128u];
  __syncthreads();

  const uint32_t warp_id = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t q = blockIdx.x * kWarpsPerBlock + warp_id;
  if (q >= query_count) {
    return;
  }

  if (lane == 0u) {
    s_preds[warp_id] = filter_data.query_preds[q + query_id_offset];
  }
  __syncwarp(0xffffffffu);
  const navix_generic::QueryPredicateDesc& pred = s_preds[warp_id];

  float reg_d[8];
  const float* q_scores = d_scores + static_cast<size_t>(q) * kNumClusters;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t cid = i * 32u + lane;
    reg_d[i] = q_scores[cid] + s_c_norm2[cid];
  }

  const uint32_t scan_limit = (max_clusters_to_scan > kNumClusters) ? kNumClusters : max_clusters_to_scan;
  const uint32_t num_clauses = pred.num_clauses;
  const uint32_t wpa = filter_data.words_per_attr;
  const uint32_t n_base = filter_data.n_base;

  uint32_t collected = 0u;
  uint32_t r_count = 0u;
  uint16_t last_cid = 0u;

  for (uint32_t r = 0u; r < scan_limit && collected < kRoutedClusters; ++r) {
    const uint16_t cid = warp_argmin_8(reg_d, lane);
    last_cid = cid;
    if (r < kRoutedClusters) {
      if (lane == 0u) {
        s_out_routes[warp_id][r] = cid;
      }
      r_count = r + 1u;
    }

    const uint32_t c_lo = __ldg(&cluster_offsets[cid]);
    const uint32_t c_hi = __ldg(&cluster_offsets[cid + 1u]);
    if (c_hi <= c_lo) {
      continue;
    }

    // Match L=16 per cluster: takes up to 16 centroid-nearest seeds per cluster (2 clusters for 1-tag)
    const uint32_t max_from_cluster = 16u;
    const uint32_t cluster_cap = (collected + max_from_cluster < kRoutedClusters)
                                     ? (collected + max_from_cluster)
                                     : kRoutedClusters;

    const uint32_t w_start = c_lo >> 5u;
    const uint32_t w_end = (c_hi + 31u) >> 5u;

    for (uint32_t w_base = w_start; w_base < w_end && collected < cluster_cap; w_base += 32u) {
      const uint32_t w = w_base + lane;
      uint32_t m = 0u;
      if (w < w_end) {
        const uint32_t id_base = w << 5u;
        uint32_t bounds_mask = 0xFFFFFFFFu;
        if (id_base < c_lo) {
          bounds_mask &= ~((1u << (c_lo - id_base)) - 1u);
        }
        if (id_base + 32u > c_hi) {
          const uint32_t keep = c_hi - id_base;
          bounds_mask &= (keep >= 32u) ? 0xFFFFFFFFu : ((1u << keep) - 1u);
        }

        for (uint32_t k = 0u; k < num_clauses; ++k) {
          const navix_generic::DnfClause& cl = pred.clauses[k];
          const uint32_t n_cat = cl.num_cat_attrs;
          uint32_t cm = bounds_mask;
          if (n_cat > 0u) {
            if (num_clauses == 1u && pred.legacy_or_mode != 0u) {
              uint32_t or_m = 0u;
              for (uint32_t c = 0u; c < n_cat; ++c) {
                or_m |= __ldg(&filter_data.attr_bitplanes[static_cast<size_t>(cl.cat_attr_ids[c]) * wpa + w]);
              }
              cm &= or_m;
            } else {
              for (uint32_t c = 0u; c < n_cat; ++c) {
                cm &= __ldg(&filter_data.attr_bitplanes[static_cast<size_t>(cl.cat_attr_ids[c]) * wpa + w]);
                if (cm == 0u) break;
              }
            }
          }
          if (cl.num_range_clauses > 0u && cm != 0u) {
            uint32_t filtered_m = 0u;
            uint32_t tmp = cm;
            while (tmp != 0u) {
              const uint32_t b = static_cast<uint32_t>(__ffs(tmp) - 1);
              tmp &= (tmp - 1u);
              const uint32_t cand = id_base + b;
              if (cand < n_base && navix_generic::eval_clause_ranges(cl, cand, n_base, filter_data.base_num_attrs)) {
                filtered_m |= (1u << b);
              }
            }
            cm = filtered_m;
          }
          m |= cm;
          if (m == bounds_mask) break;
        }
      }

      uint32_t hit_lanes = __ballot_sync(0xffffffffu, m != 0u);
      while (hit_lanes != 0u && collected < cluster_cap) {
        const uint32_t src_lane = static_cast<uint32_t>(__ffs(hit_lanes) - 1);
        hit_lanes &= (hit_lanes - 1u);
        uint32_t lane_m = __shfl_sync(0xffffffffu, m, src_lane);
        const uint32_t lane_id_base = (w_base + src_lane) << 5u;
        while (lane_m != 0u && collected < cluster_cap) {
          const uint32_t b = static_cast<uint32_t>(__ffs(lane_m) - 1);
          lane_m &= (lane_m - 1u);
          if (lane == 0u) {
            s_out_seeds[warp_id][collected] = lane_id_base + b;
          }
          collected += 1u;
        }
      }
    }
  }

  __syncwarp(0xffffffffu);
  const size_t out_slot = static_cast<size_t>(q) * kRoutedClusters + lane;
  routes[out_slot] = (lane < r_count) ? s_out_routes[warp_id][lane] : last_cid;
  const uint32_t routed_id = (lane < collected) ? s_out_seeds[warp_id][lane] : kMissingSeedId;
  seeds[out_slot] = routed_id != kMissingSeedId && filter_data.seed_view_ids != nullptr
      ? __ldg(&filter_data.seed_view_ids[routed_id]) : routed_id;
}

inline cudaError_t launch_generic_guidance(
    const float* queries,
    uint32_t query_count,
    uint32_t query_id_offset,
    const float* centroids,
    const uint32_t* cluster_offsets,
    const navix_generic::GenericFilterData& filter_data,
    uint16_t* routes,
    uint32_t* seeds,
    cudaStream_t stream) {
  if (query_count == 0u) {
    return cudaSuccess;
  }
  if (!queries || !centroids || !cluster_offsets || !routes || !seeds || !filter_data.query_preds) {
    return cudaErrorInvalidDevicePointer;
  }

  detail::FastRouterContext& ctx = detail::get_fast_router_context();
  cudaError_t err = ctx.ensure_ready(stream);
  if (err != cudaSuccess) {
    return err;
  }

  if (ctx.last_centroids != centroids) {
    compute_centroid_norms_kernel<<<kNumClusters, 32u, 0, stream>>>(centroids, ctx.d_c_norm2);
    err = cudaPeekAtLastError();
    if (err != cudaSuccess) {
      return err;
    }
    ctx.last_centroids = centroids;
    ctx.centroids_fp16_valid = false;
  }

  const size_t needed_scores = static_cast<size_t>(query_count) * kNumClusters;
  err = ctx.ensure_scores_capacity(needed_scores);
  if (err != cudaSuccess) {
    return err;
  }

  const float alpha = -2.0f;
  const float beta = 0.0f;
#if CUDART_VERSION >= 11000
  const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
#else
  const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
#endif
  const cublasStatus_t st = cublasGemmEx(
      ctx.handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      static_cast<int>(kNumClusters),
      static_cast<int>(query_count),
      static_cast<int>(kDim),
      &alpha,
      centroids,
      CUDA_R_32F,
      static_cast<int>(kDim),
      queries,
      CUDA_R_32F,
      static_cast<int>(kDim),
      &beta,
      ctx.d_scores,
      CUDA_R_32F,
      static_cast<int>(kNumClusters),
      compute_type,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorInvalidValue;
  }

  const uint32_t grid = (query_count + 3u) / 4u;
  fast_topk_generic_gather_kernel<<<grid, 128u, 0, stream>>>(
      ctx.d_scores,
      ctx.d_c_norm2,
      query_count,
      query_id_offset,
      cluster_offsets,
      filter_data,
      routes,
      seeds);
  return cudaPeekAtLastError();
}

}  // namespace g0_guided_seeds
