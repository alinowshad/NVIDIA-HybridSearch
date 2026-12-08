/*
 * Unit Test & Per-Phase Microbenchmark for Fast Centroid Routing (route_seeds.cuh).
 *
 * Exercises all 4 runtime-selectable phases (NAVIX_ROUTER_MODE = 0, 1, 2, 3):
 *   0: Legacy SIMT uncoalesced distances + 256-elem bitonic sort
 *   1: TF32 Tensor Core GEMM (-2 Q*C^T + ||C||^2) + 256-elem bitonic sort
 *   2: TF32 Tensor Core GEMM + 1-warp/query register warp_argmin_8 early-exit gather (default)
 *   3: FP16 Tensor Core GEMM + 1-warp/query register warp_argmin_8 early-exit gather
 *
 * Modes:
 *   - Default (no --queries): runs synthetic edge-case & correctness suite across all 4 modes.
 *   - Real-data mode (--queries query.fbin --tags query.spmat --centroids centroids.f32
 *     --entry-ids entry_ids_L16.u32 --leaves 16 --reps 20): prints isolated launch_guidance
 *     median latency (ms), speedup vs mode 0, and Top-1 / Top-4 cluster agreement (%) vs mode 0.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "route_seeds.cuh"

namespace fs = std::filesystem;

namespace {

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t err__ = (call);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      throw std::runtime_error(std::string(#call) + " failed: " + cudaGetErrorString(err__)); \
    }                                                                                        \
  } while (0)

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  size_t count = 0;
  explicit DeviceBuf(size_t n) : count(n) {
    if (n > 0) {
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
  }
  ~DeviceBuf() {
    if (ptr) {
      cudaFree(ptr);
    }
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

struct StreamWrap {
  cudaStream_t s = nullptr;
  StreamWrap() { CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~StreamWrap() {
    if (s) cudaStreamDestroy(s);
  }
};

struct EventWrap {
  cudaEvent_t e = nullptr;
  EventWrap() { CUDA_CHECK(cudaEventCreate(&e)); }
  ~EventWrap() {
    if (e) cudaEventDestroy(e);
  }
};

void set_router_mode_env(int mode) {
  std::string s = std::to_string(mode);
  if (setenv("NAVIX_ROUTER_MODE", s.c_str(), 1) != 0) {
    throw std::runtime_error("Failed to set NAVIX_ROUTER_MODE");
  }
}

const char* mode_label(int mode) {
  switch (mode) {
    case 0: return "Phase 0 (Legacy SIMT + Bitonic)";
    case 1: return "Phase 1 (TF32 GEMM + Bitonic)";
    case 2: return "Phase 2 (TF32 GEMM + WarpTopK)";
    case 3: return "Phase 3 (FP16 GEMM + WarpTopK)";
    default: return "Unknown";
  }
}

double compute_median_ms(std::vector<float> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if ((n & 1u) == 1u) {
    return static_cast<double>(v[n / 2u]);
  }
  return 0.5 * (static_cast<double>(v[n / 2u - 1u]) + static_cast<double>(v[n / 2u]));
}

void compute_cpu_reference(
    const std::vector<float>& queries,
    const std::vector<int32_t>& tags,
    uint32_t query_count,
    const std::vector<float>& centroids,
    const std::vector<uint32_t>& entry_ids,
    uint32_t leaves_per_cluster,
    std::vector<uint16_t>& out_routes,
    std::vector<uint32_t>& out_seeds) {
  out_routes.assign(static_cast<size_t>(query_count) * g0_guided_seeds::kRoutedClusters, 0u);
  out_seeds.assign(static_cast<size_t>(query_count) * g0_guided_seeds::kRoutedClusters,
                   g0_guided_seeds::kMissingSeedId);

  std::vector<std::pair<double, uint16_t>> dists(g0_guided_seeds::kNumClusters);
  for (uint32_t q = 0; q < query_count; ++q) {
    const float* qp = &queries[static_cast<size_t>(q) * g0_guided_seeds::kDim];
    for (uint32_t c = 0; c < g0_guided_seeds::kNumClusters; ++c) {
      const float* cp = &centroids[static_cast<size_t>(c) * g0_guided_seeds::kDim];
      double sum = 0.0;
      for (uint32_t d = 0; d < g0_guided_seeds::kDim; ++d) {
        const double diff = static_cast<double>(qp[d]) - static_cast<double>(cp[d]);
        sum += diff * diff;
      }
      dists[c] = {sum, static_cast<uint16_t>(c)};
    }
    std::sort(dists.begin(), dists.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });

    for (uint32_t c = 0; c < g0_guided_seeds::kRoutedClusters; ++c) {
      out_routes[static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters + c] = dists[c].second;
    }

    const int32_t tag = tags[q];
    if (leaves_per_cluster == 1u) {
      for (uint32_t c = 0; c < g0_guided_seeds::kRoutedClusters; ++c) {
        const uint16_t cid = dists[c].second;
        out_seeds[static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters + c] =
            entry_ids[static_cast<size_t>(cid) * g0_guided_seeds::kNumTags + static_cast<size_t>(tag)];
      }
    } else {
      uint32_t collected = 0u;
      for (uint32_t r = 0; r < g0_guided_seeds::kNumClusters && collected < g0_guided_seeds::kRoutedClusters; ++r) {
        const uint16_t cid = dists[r].second;
        for (uint32_t l = 0; l < leaves_per_cluster && collected < g0_guided_seeds::kRoutedClusters; ++l) {
          const uint32_t sid = entry_ids[(static_cast<size_t>(cid) * g0_guided_seeds::kNumTags +
                                          static_cast<size_t>(tag)) *
                                             static_cast<size_t>(leaves_per_cluster) +
                                         static_cast<size_t>(l)];
          if (sid != g0_guided_seeds::kMissingSeedId) {
            out_seeds[static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters + collected] = sid;
            ++collected;
          }
        }
      }
    }
  }
}

void assert_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILURE: " + msg);
  }
}

std::vector<int> modes_to_run(int mode_filter) {
  if (mode_filter >= 0) {
    return {mode_filter};
  }
  return {0, 1, 2, 3};
}

void test_validation_and_zero_queries(cudaStream_t stream, int mode_filter) {
  DeviceBuf<float> d_q(g0_guided_seeds::kDim);
  DeviceBuf<int32_t> d_t(1);
  DeviceBuf<float> d_c(g0_guided_seeds::kNumClusters * g0_guided_seeds::kDim);
  DeviceBuf<uint32_t> d_e(g0_guided_seeds::kNumClusters * g0_guided_seeds::kNumTags);
  DeviceBuf<uint16_t> d_r(g0_guided_seeds::kRoutedClusters);
  DeviceBuf<uint32_t> d_s(g0_guided_seeds::kRoutedClusters);

  for (int m : modes_to_run(mode_filter)) {
    set_router_mode_env(m);
    assert_true(
        g0_guided_seeds::launch_guidance(
            nullptr, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, stream, 1u) == cudaSuccess,
        "query_count == 0 must return cudaSuccess");

    assert_true(
        g0_guided_seeds::launch_guidance(
            d_q.ptr, d_t.ptr, 1u, d_c.ptr, d_e.ptr, d_r.ptr, d_s.ptr, stream, 0u) == cudaErrorInvalidValue,
        "leaves_per_cluster == 0 must return cudaErrorInvalidValue");
    assert_true(
        g0_guided_seeds::launch_guidance(
            d_q.ptr, d_t.ptr, 1u, d_c.ptr, d_e.ptr, d_r.ptr, d_s.ptr, stream, 33u) == cudaErrorInvalidValue,
        "leaves_per_cluster == 33 must return cudaErrorInvalidValue");
    assert_true(
        g0_guided_seeds::launch_guidance(
            nullptr, d_t.ptr, 1u, d_c.ptr, d_e.ptr, d_r.ptr, d_s.ptr, stream, 1u) == cudaErrorInvalidDevicePointer,
        "null queries must return cudaErrorInvalidDevicePointer");
    assert_true(
        g0_guided_seeds::launch_guidance(
            d_q.ptr + 1, d_t.ptr, 1u, d_c.ptr, d_e.ptr, d_r.ptr, d_s.ptr, stream, 1u) == cudaErrorInvalidValue,
        "misaligned queries must return cudaErrorInvalidValue");
  }
}

void test_boundary_counts_and_leaves(cudaStream_t stream, int mode_filter) {
  const std::vector<uint32_t> q_counts = {1u, 3u, 4u, 5u, 513u};
  const std::vector<uint32_t> leaf_counts = {1u, 4u, 8u, 16u, 32u};

  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  // Build well-separated centroids so FP32/TF32/FP16 cluster rankings match unambiguously.
  std::vector<float> h_centroids(g0_guided_seeds::kNumClusters * g0_guided_seeds::kDim, 0.0f);
  for (uint32_t c = 0; c < g0_guided_seeds::kNumClusters; ++c) {
    for (uint32_t d = 0; d < g0_guided_seeds::kDim; ++d) {
      h_centroids[c * g0_guided_seeds::kDim + d] = (d == (c % 128u)) ? (16.0f + 0.5f * static_cast<float>(c)) : (0.1f * norm(rng));
    }
  }
  DeviceBuf<float> d_centroids(h_centroids.size());
  CUDA_CHECK(cudaMemcpyAsync(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  g0_guided_seeds::detail::invalidate_fast_router_cache();

  for (uint32_t Q : q_counts) {
    std::vector<float> h_queries(static_cast<size_t>(Q) * g0_guided_seeds::kDim);
    std::vector<int32_t> h_tags(Q);
    for (uint32_t q = 0; q < Q; ++q) {
      const uint32_t target_c = (q * 17u + 3u) % g0_guided_seeds::kNumClusters;
      h_tags[q] = static_cast<int32_t>((q * 7u) % g0_guided_seeds::kNumTags);
      for (uint32_t d = 0; d < g0_guided_seeds::kDim; ++d) {
        h_queries[static_cast<size_t>(q) * g0_guided_seeds::kDim + d] =
            h_centroids[target_c * g0_guided_seeds::kDim + d] + 0.05f * norm(rng);
      }
    }

    DeviceBuf<float> d_queries(h_queries.size());
    DeviceBuf<int32_t> d_tags(h_tags.size());
    DeviceBuf<uint16_t> d_routes(static_cast<size_t>(Q) * g0_guided_seeds::kRoutedClusters);
    DeviceBuf<uint32_t> d_seeds(static_cast<size_t>(Q) * g0_guided_seeds::kRoutedClusters);
    CUDA_CHECK(cudaMemcpyAsync(d_queries.ptr, h_queries.data(), h_queries.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_tags.ptr, h_tags.data(), h_tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    for (uint32_t L : leaf_counts) {
      std::vector<uint32_t> h_entry_ids(
          static_cast<size_t>(g0_guided_seeds::kNumClusters) * g0_guided_seeds::kNumTags * L,
          g0_guided_seeds::kMissingSeedId);
      for (uint32_t c = 0; c < g0_guided_seeds::kNumClusters; ++c) {
        for (uint32_t t = 0; t < g0_guided_seeds::kNumTags; ++t) {
          for (uint32_t l = 0; l < L; ++l) {
            if (((c + t + l) % 3u) != 0u) {
              h_entry_ids[(static_cast<size_t>(c) * g0_guided_seeds::kNumTags + t) * L + l] =
                  (c * 1000u + t * 20u + l) % 900000u;
            }
          }
        }
      }
      DeviceBuf<uint32_t> d_entry_ids(h_entry_ids.size());
      CUDA_CHECK(cudaMemcpyAsync(d_entry_ids.ptr, h_entry_ids.data(), h_entry_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

      std::vector<uint16_t> cpu_routes;
      std::vector<uint32_t> cpu_seeds;
      compute_cpu_reference(h_queries, h_tags, Q, h_centroids, h_entry_ids, L, cpu_routes, cpu_seeds);

      std::vector<uint16_t> h_routes(static_cast<size_t>(Q) * g0_guided_seeds::kRoutedClusters);
      std::vector<uint32_t> h_seeds(static_cast<size_t>(Q) * g0_guided_seeds::kRoutedClusters);

      for (int m : modes_to_run(mode_filter)) {
        set_router_mode_env(m);
        CUDA_CHECK(cudaMemsetAsync(d_routes.ptr, 0xFF, d_routes.count * sizeof(uint16_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_seeds.ptr, 0xAA, d_seeds.count * sizeof(uint32_t), stream));
        CUDA_CHECK(g0_guided_seeds::launch_guidance(
            d_queries.ptr, d_tags.ptr, Q, d_centroids.ptr, d_entry_ids.ptr,
            d_routes.ptr, d_seeds.ptr, stream, L));
        CUDA_CHECK(cudaMemcpyAsync(h_routes.data(), d_routes.ptr, h_routes.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_seeds.data(), d_seeds.ptr, h_seeds.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (size_t i = 0; i < h_routes.size(); ++i) {
          if (h_routes[i] >= g0_guided_seeds::kNumClusters) {
            std::ostringstream oss;
            oss << "Invalid route >= 256 at mode=" << m << " Q=" << Q << " L=" << L << " idx=" << i << " val=" << h_routes[i];
            throw std::runtime_error(oss.str());
          }
        }

        if (L == 1u) {
          size_t exact_matches = 0u;
          for (uint32_t q = 0; q < Q; ++q) {
            const size_t idx0 = static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters;
            assert_true(h_routes[idx0] == cpu_routes[idx0],
                        "Top-1 route mismatch at mode=" + std::to_string(m) + " Q=" + std::to_string(Q) +
                            " L=1 q=" + std::to_string(q));
            for (uint32_t r = 0; r < g0_guided_seeds::kRoutedClusters; ++r) {
              if (h_routes[idx0 + r] == cpu_routes[idx0 + r]) {
                ++exact_matches;
              }
            }
          }
          const double match_rate =
              static_cast<double>(exact_matches) / static_cast<double>(h_routes.size());
          if (m == 0) {
            assert_true(exact_matches == h_routes.size(),
                        "Mode 0 L=1 must match CPU FP32 routes 100%");
          } else {
            assert_true(match_rate >= 0.99,
                        "Mode " + std::to_string(m) + " L=1 route agreement too low: " +
                            std::to_string(match_rate));
          }
        } else {
          for (uint32_t q = 0; q < Q; ++q) {
            const size_t idx0 = static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters;
            assert_true(h_routes[idx0] == cpu_routes[idx0],
                        "Top-1 route mismatch at mode=" + std::to_string(m) + " Q=" + std::to_string(Q) +
                            " L=" + std::to_string(L));
          }
        }

        size_t seed_matches = 0u;
        for (size_t i = 0; i < h_seeds.size(); ++i) {
          assert_true(h_seeds[i] < 900000u || h_seeds[i] == g0_guided_seeds::kMissingSeedId,
                      "Out-of-range seed at mode=" + std::to_string(m));
          if (h_seeds[i] == cpu_seeds[i]) {
            ++seed_matches;
          }
        }
        const double seed_match_rate =
            static_cast<double>(seed_matches) / static_cast<double>(h_seeds.size());
        if (m == 0) {
          assert_true(seed_matches == h_seeds.size(),
                      "Mode 0 seeds must match CPU FP32 reference 100%");
        } else {
          assert_true(seed_match_rate >= 0.99,
                      "Mode " + std::to_string(m) + " Q=" + std::to_string(Q) +
                          " L=" + std::to_string(L) + " seed agreement too low: " +
                          std::to_string(seed_match_rate));
        }
      }
    }
  }
}

void test_sparse_empty_tag_cells(cudaStream_t stream, int mode_filter) {
  constexpr uint32_t Q = 5u;
  constexpr uint32_t L = 16u;

  std::vector<float> h_centroids(g0_guided_seeds::kNumClusters * g0_guided_seeds::kDim, 0.0f);
  for (uint32_t c = 0; c < g0_guided_seeds::kNumClusters; ++c) {
    // Distance from origin query will be strictly increasing with cluster id c.
    h_centroids[c * g0_guided_seeds::kDim] = static_cast<float>(c + 1u);
  }
  std::vector<float> h_queries(Q * g0_guided_seeds::kDim, 0.0f);
  std::vector<int32_t> h_tags = {0, 1, 2, 3, 4};

  std::vector<uint32_t> h_entry_ids(
      static_cast<size_t>(g0_guided_seeds::kNumClusters) * g0_guided_seeds::kNumTags * L,
      g0_guided_seeds::kMissingSeedId);

  // Tag 0: top 10 clusters (0..9) completely empty; clusters 10..15 populated -> fills all 32 slots.
  for (uint32_t c = 10u; c < 16u; ++c) {
    for (uint32_t l = 0; l < L; ++l) {
      if ((l % 2u) == 0u) {
        h_entry_ids[(static_cast<size_t>(c) * g0_guided_seeds::kNumTags + 0u) * L + l] = c * 100u + l;
      }
    }
  }
  // Tag 1: top 200 clusters empty; only 12 valid entries in clusters 240..242 -> remaining 20 slots must be 0xFFFFFFFF.
  for (uint32_t l = 0; l < 12u; ++l) {
    const uint32_t c = 240u + (l / 4u);
    h_entry_ids[(static_cast<size_t>(c) * g0_guided_seeds::kNumTags + 1u) * L + (l % 4u)] = 50000u + l;
  }
  // Tag 2: completely empty across all 256 clusters -> all 32 slots 0xFFFFFFFF.
  // Tag 3 & 4: only cluster 255 has 5 leaves.
  for (uint32_t l = 0; l < 5u; ++l) {
    h_entry_ids[(255u * g0_guided_seeds::kNumTags + 3u) * L + l] = 70000u + l;
    h_entry_ids[(255u * g0_guided_seeds::kNumTags + 4u) * L + l] = 80000u + l;
  }

  std::vector<uint16_t> cpu_routes;
  std::vector<uint32_t> cpu_seeds;
  compute_cpu_reference(h_queries, h_tags, Q, h_centroids, h_entry_ids, L, cpu_routes, cpu_seeds);

  DeviceBuf<float> d_centroids(h_centroids.size());
  DeviceBuf<float> d_queries(h_queries.size());
  DeviceBuf<int32_t> d_tags(h_tags.size());
  DeviceBuf<uint32_t> d_entry_ids(h_entry_ids.size());
  DeviceBuf<uint16_t> d_routes(Q * g0_guided_seeds::kRoutedClusters);
  DeviceBuf<uint32_t> d_seeds(Q * g0_guided_seeds::kRoutedClusters);

  CUDA_CHECK(cudaMemcpyAsync(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_queries.ptr, h_queries.data(), h_queries.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tags.ptr, h_tags.data(), h_tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_entry_ids.ptr, h_entry_ids.data(), h_entry_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  g0_guided_seeds::detail::invalidate_fast_router_cache();

  std::vector<uint16_t> h_routes(Q * g0_guided_seeds::kRoutedClusters);
  std::vector<uint32_t> h_seeds(Q * g0_guided_seeds::kRoutedClusters);

  for (int m : modes_to_run(mode_filter)) {
    set_router_mode_env(m);
    CUDA_CHECK(g0_guided_seeds::launch_guidance(
        d_queries.ptr, d_tags.ptr, Q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, L));
    CUDA_CHECK(cudaMemcpyAsync(h_routes.data(), d_routes.ptr, h_routes.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_seeds.data(), d_seeds.ptr, h_seeds.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (size_t i = 0; i < h_routes.size(); ++i) {
      assert_true(h_routes[i] < g0_guided_seeds::kNumClusters,
                  "Sparse test route out of range at mode=" + std::to_string(m));
    }
    for (size_t i = 0; i < h_seeds.size(); ++i) {
      assert_true(h_seeds[i] == cpu_seeds[i],
                  "Sparse test seed mismatch at mode=" + std::to_string(m) + " idx=" + std::to_string(i));
    }
  }
}

void test_tie_breaking_and_diagnostic(cudaStream_t stream, int mode_filter) {
  constexpr uint32_t Q = 4u;
  constexpr uint32_t L = 1u;

  std::vector<float> h_centroids(g0_guided_seeds::kNumClusters * g0_guided_seeds::kDim, 10.0f);
  // Make clusters 5, 17, 200 tied at distance 0 from origin, all others further away.
  for (uint32_t c : {5u, 17u, 200u}) {
    std::fill_n(&h_centroids[c * g0_guided_seeds::kDim], g0_guided_seeds::kDim, 0.0f);
  }
  std::vector<float> h_queries(Q * g0_guided_seeds::kDim, 0.0f);
  std::vector<int32_t> h_tags(Q, 0);
  std::vector<uint32_t> h_entry_ids(g0_guided_seeds::kNumClusters * g0_guided_seeds::kNumTags);
  for (uint32_t c = 0; c < g0_guided_seeds::kNumClusters; ++c) {
    h_entry_ids[c * g0_guided_seeds::kNumTags] = c;
  }

  DeviceBuf<float> d_centroids(h_centroids.size());
  DeviceBuf<float> d_queries(h_queries.size());
  DeviceBuf<int32_t> d_tags(h_tags.size());
  DeviceBuf<uint32_t> d_entry_ids(h_entry_ids.size());
  DeviceBuf<uint16_t> d_routes(Q * g0_guided_seeds::kRoutedClusters);
  DeviceBuf<uint32_t> d_seeds(Q * g0_guided_seeds::kRoutedClusters);
  DeviceBuf<float> d_diag(Q * g0_guided_seeds::kNumClusters);

  CUDA_CHECK(cudaMemcpyAsync(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_queries.ptr, h_queries.data(), h_queries.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tags.ptr, h_tags.data(), h_tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_entry_ids.ptr, h_entry_ids.data(), h_entry_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  g0_guided_seeds::detail::invalidate_fast_router_cache();

  std::vector<uint16_t> h_routes(Q * g0_guided_seeds::kRoutedClusters);
  for (int m : modes_to_run(mode_filter)) {
    set_router_mode_env(m);
    CUDA_CHECK(g0_guided_seeds::launch_guidance(
        d_queries.ptr, d_tags.ptr, Q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, L));
    CUDA_CHECK(cudaMemcpyAsync(h_routes.data(), d_routes.ptr, h_routes.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (uint32_t q = 0; q < Q; ++q) {
      const size_t base = static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters;
      assert_true(h_routes[base + 0] == 5u && h_routes[base + 1] == 17u && h_routes[base + 2] == 200u,
                  "Tie-breaking order mismatch at mode=" + std::to_string(m));
    }
  }

  // Verify launch_guidance_diagnostic remains bit-exact.
  CUDA_CHECK(g0_guided_seeds::launch_guidance_diagnostic(
      d_queries.ptr, d_tags.ptr, Q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, d_diag.ptr, stream, L));
  std::vector<float> h_diag(Q * g0_guided_seeds::kNumClusters);
  CUDA_CHECK(cudaMemcpyAsync(h_diag.data(), d_diag.ptr, h_diag.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  assert_true(h_diag[5] == 0.0f && h_diag[17] == 0.0f && h_diag[200] == 0.0f,
              "Diagnostic distance mismatch on tied zero centroids");
  assert_true(std::fabs(h_diag[0] - 12800.0f) < 1e-3f, "Diagnostic distance mismatch on non-zero centroid");
}

void run_synthetic_suite(cudaStream_t stream, int mode_filter) {
  test_validation_and_zero_queries(stream, mode_filter);
  test_boundary_counts_and_leaves(stream, mode_filter);
  test_sparse_empty_tag_cells(stream, mode_filter);
  test_tie_breaking_and_diagnostic(stream, mode_filter);
  std::cout << "[PASS] Synthetic edge-case tests passed (mode_filter=" << mode_filter << ").\n";
}

void read_fbin(const fs::path& path, uint32_t max_rows, std::vector<float>& out, uint32_t& rows, uint32_t& dim) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot open fbin file: " + path.string());
  int32_t r = 0, d = 0;
  in.read(reinterpret_cast<char*>(&r), sizeof(r));
  in.read(reinterpret_cast<char*>(&d), sizeof(d));
  if (!in || r <= 0 || d != static_cast<int32_t>(g0_guided_seeds::kDim)) {
    throw std::runtime_error("Invalid fbin header in " + path.string());
  }
  rows = (max_rows > 0u) ? std::min<uint32_t>(max_rows, static_cast<uint32_t>(r)) : static_cast<uint32_t>(r);
  dim = static_cast<uint32_t>(d);
  out.resize(static_cast<size_t>(rows) * dim);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
  if (!in) throw std::runtime_error("Truncated fbin payload in " + path.string());
}

void read_spmat_first_tags(const fs::path& path, uint32_t expected_rows, std::vector<int32_t>& out_tags) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot open spmat file: " + path.string());
  int64_t rows = 0, cols = 0, nnz = 0;
  in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  in.read(reinterpret_cast<char*>(&nnz), sizeof(nnz));
  if (!in || rows < static_cast<int64_t>(expected_rows) || nnz < 0) {
    throw std::runtime_error("Invalid spmat header in " + path.string());
  }
  std::vector<int64_t> offsets(static_cast<size_t>(rows) + 1u);
  std::vector<int32_t> col_ids(static_cast<size_t>(nnz));
  in.read(reinterpret_cast<char*>(offsets.data()), static_cast<std::streamsize>(offsets.size() * sizeof(int64_t)));
  in.read(reinterpret_cast<char*>(col_ids.data()), static_cast<std::streamsize>(col_ids.size() * sizeof(int32_t)));
  if (!in) throw std::runtime_error("Truncated spmat payload in " + path.string());

  out_tags.resize(expected_rows);
  for (uint32_t q = 0; q < expected_rows; ++q) {
    const int64_t s = offsets[q];
    const int64_t e = offsets[q + 1u];
    if (e <= s) {
      throw std::runtime_error("Empty tag row in spmat at query " + std::to_string(q));
    }
    const int32_t t = col_ids[static_cast<size_t>(s)];
    if (t < 0 || t >= static_cast<int32_t>(g0_guided_seeds::kNumTags)) {
      throw std::runtime_error("Out-of-range tag in spmat at query " + std::to_string(q));
    }
    out_tags[q] = t;
  }
}

template <typename T>
void read_raw_exact(const fs::path& path, size_t expected_count, std::vector<T>& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot open raw file: " + path.string());
  out.resize(expected_count);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_count * sizeof(T)));
  if (!in) throw std::runtime_error("Truncated raw file: " + path.string());
}

struct PhaseResult {
  int mode = 0;
  std::string label;
  double median_ms = 0.0;
  double speedup_vs_m0 = 1.0;
  double top1_agree_pct = 100.0;
  double top4_agree_pct = 100.0;
  double top4_set_agree_pct = 100.0;
};

struct CliArgs {
  fs::path queries_path;
  fs::path tags_path;
  fs::path centroids_path;
  fs::path entry_ids_path;
  fs::path json_path;
  uint32_t leaves = 16u;
  uint32_t reps = 20u;
  uint32_t warmup = 5u;
  uint32_t max_queries = 0u;
  int mode_filter = -1;
  bool skip_synthetic = false;
};

CliArgs parse_cli(int argc, char** argv) {
  CliArgs a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto need_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
      return argv[++i];
    };
    if (k == "--queries") a.queries_path = need_val("--queries");
    else if (k == "--tags") a.tags_path = need_val("--tags");
    else if (k == "--centroids") a.centroids_path = need_val("--centroids");
    else if (k == "--entry-ids") a.entry_ids_path = need_val("--entry-ids");
    else if (k == "--json") a.json_path = need_val("--json");
    else if (k == "--leaves") a.leaves = static_cast<uint32_t>(std::stoul(need_val("--leaves")));
    else if (k == "--reps") a.reps = static_cast<uint32_t>(std::stoul(need_val("--reps")));
    else if (k == "--warmup") a.warmup = static_cast<uint32_t>(std::stoul(need_val("--warmup")));
    else if (k == "--max-queries") a.max_queries = static_cast<uint32_t>(std::stoul(need_val("--max-queries")));
    else if (k == "--mode") a.mode_filter = std::stoi(need_val("--mode"));
    else if (k == "--skip-synthetic") a.skip_synthetic = true;
    else throw std::runtime_error("Unknown CLI argument: " + k);
  }
  return a;
}

void run_real_benchmark(const CliArgs& a, cudaStream_t stream) {
  std::vector<float> h_queries;
  uint32_t n_q = 0, dim = 0;
  read_fbin(a.queries_path, a.max_queries, h_queries, n_q, dim);

  std::vector<int32_t> h_tags;
  read_spmat_first_tags(a.tags_path, n_q, h_tags);

  std::vector<float> h_centroids;
  read_raw_exact(a.centroids_path, static_cast<size_t>(g0_guided_seeds::kNumClusters) * g0_guided_seeds::kDim, h_centroids);

  std::vector<uint32_t> h_entry_ids;
  read_raw_exact(
      a.entry_ids_path,
      static_cast<size_t>(g0_guided_seeds::kNumClusters) * g0_guided_seeds::kNumTags * a.leaves,
      h_entry_ids);

  DeviceBuf<float> d_queries(h_queries.size());
  DeviceBuf<int32_t> d_tags(h_tags.size());
  DeviceBuf<float> d_centroids(h_centroids.size());
  DeviceBuf<uint32_t> d_entry_ids(h_entry_ids.size());
  DeviceBuf<uint16_t> d_routes(static_cast<size_t>(n_q) * g0_guided_seeds::kRoutedClusters);
  DeviceBuf<uint32_t> d_seeds(static_cast<size_t>(n_q) * g0_guided_seeds::kRoutedClusters);

  CUDA_CHECK(cudaMemcpyAsync(d_queries.ptr, h_queries.data(), h_queries.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tags.ptr, h_tags.data(), h_tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_entry_ids.ptr, h_entry_ids.data(), h_entry_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  g0_guided_seeds::detail::invalidate_fast_router_cache();

  // Mode 0 reference routes at L=1 (exact Top-32 cluster ranking for Top-1 & Top-4 comparison).
  set_router_mode_env(0);
  CUDA_CHECK(g0_guided_seeds::launch_guidance(
      d_queries.ptr, d_tags.ptr, n_q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, 1u));
  std::vector<uint16_t> ref_routes_l1(static_cast<size_t>(n_q) * g0_guided_seeds::kRoutedClusters);
  CUDA_CHECK(cudaMemcpyAsync(ref_routes_l1.data(), d_routes.ptr, ref_routes_l1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  EventWrap ev_start, ev_stop;
  std::vector<PhaseResult> results;
  std::vector<uint16_t> cur_routes_l1(static_cast<size_t>(n_q) * g0_guided_seeds::kRoutedClusters);
  std::vector<uint16_t> cur_routes_l(static_cast<size_t>(n_q) * g0_guided_seeds::kRoutedClusters);

  for (int m : {0, 1, 2, 3}) {
    set_router_mode_env(m);

    // 1. Accuracy check at L=1 (same distance + warp_argmin_8 ranking as L=leaves).
    CUDA_CHECK(g0_guided_seeds::launch_guidance(
        d_queries.ptr, d_tags.ptr, n_q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, 1u));
    CUDA_CHECK(cudaMemcpyAsync(cur_routes_l1.data(), d_routes.ptr, cur_routes_l1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    uint64_t top1_hits = 0;
    uint64_t top4_slot_hits = 0;
    uint64_t top4_set_hits = 0;
    for (uint32_t q = 0; q < n_q; ++q) {
      const size_t base = static_cast<size_t>(q) * g0_guided_seeds::kRoutedClusters;
      if (cur_routes_l1[base] == ref_routes_l1[base]) {
        ++top1_hits;
      }
      for (uint32_t k = 0; k < 4u; ++k) {
        if (cur_routes_l1[base + k] == ref_routes_l1[base + k]) {
          ++top4_slot_hits;
        }
        for (uint32_t rk = 0; rk < 4u; ++rk) {
          if (cur_routes_l1[base + k] == ref_routes_l1[base + rk]) {
            ++top4_set_hits;
            break;
          }
        }
      }
    }

    // 2. Verify valid < 256 routes at L=a.leaves.
    CUDA_CHECK(g0_guided_seeds::launch_guidance(
        d_queries.ptr, d_tags.ptr, n_q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, a.leaves));
    CUDA_CHECK(cudaMemcpyAsync(cur_routes_l.data(), d_routes.ptr, cur_routes_l.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < cur_routes_l.size(); ++i) {
      assert_true(cur_routes_l[i] < g0_guided_seeds::kNumClusters,
                  "Real-data route >= 256 at mode=" + std::to_string(m));
    }

    // 3. Warmup + Timed reps of isolated launch_guidance(..., a.leaves).
    for (uint32_t w = 0; w < a.warmup; ++w) {
      CUDA_CHECK(g0_guided_seeds::launch_guidance(
          d_queries.ptr, d_tags.ptr, n_q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, a.leaves));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> rep_ms(a.reps, 0.0f);
    for (uint32_t r = 0; r < a.reps; ++r) {
      CUDA_CHECK(cudaEventRecord(ev_start.e, stream));
      CUDA_CHECK(g0_guided_seeds::launch_guidance(
          d_queries.ptr, d_tags.ptr, n_q, d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream, a.leaves));
      CUDA_CHECK(cudaEventRecord(ev_stop.e, stream));
      CUDA_CHECK(cudaEventSynchronize(ev_stop.e));
      CUDA_CHECK(cudaEventElapsedTime(&rep_ms[r], ev_start.e, ev_stop.e));
    }

    PhaseResult pr;
    pr.mode = m;
    pr.label = mode_label(m);
    pr.median_ms = compute_median_ms(rep_ms);
    pr.top1_agree_pct = 100.0 * static_cast<double>(top1_hits) / static_cast<double>(n_q);
    pr.top4_agree_pct = 100.0 * static_cast<double>(top4_slot_hits) / static_cast<double>(4u * n_q);
    pr.top4_set_agree_pct = 100.0 * static_cast<double>(top4_set_hits) / static_cast<double>(4u * n_q);
    results.push_back(pr);
  }

  const double m0_ms = results[0].median_ms;
  for (auto& pr : results) {
    pr.speedup_vs_m0 = (pr.median_ms > 0.0) ? (m0_ms / pr.median_ms) : 0.0;
  }

  std::cout << "\n[test_fast_router] Real-Data Isolated Router Benchmark"
            << " (queries=" << n_q << ", L=" << a.leaves << ", warmup=" << a.warmup << ", reps=" << a.reps << ")\n";
  std::cout << std::string(96, '=') << "\n";
  std::cout << std::left << std::setw(34) << "Phase"
            << " | " << std::right << std::setw(4) << "Mode"
            << " | " << std::setw(12) << "Median (ms)"
            << " | " << std::setw(10) << "Speedup"
            << " | " << std::setw(11) << "Top-1 (%)"
            << " | " << std::setw(11) << "Top-4 (%)" << "\n";
  std::cout << std::string(96, '-') << "\n";
  for (const auto& pr : results) {
    std::cout << std::left << std::setw(34) << pr.label
              << " | " << std::right << std::setw(4) << pr.mode
              << " | " << std::setw(12) << std::fixed << std::setprecision(4) << pr.median_ms
              << " | " << std::setw(9) << std::fixed << std::setprecision(2) << pr.speedup_vs_m0 << "x"
              << " | " << std::setw(10) << std::fixed << std::setprecision(2) << pr.top1_agree_pct << "%"
              << " | " << std::setw(10) << std::fixed << std::setprecision(2) << pr.top4_agree_pct << "%"
              << "\n";
  }
  std::cout << std::string(96, '=') << "\n";

  if (!a.json_path.empty()) {
    fs::create_directories(a.json_path.parent_path().empty() ? fs::path(".") : a.json_path.parent_path());
    std::ofstream jf(a.json_path);
    if (!jf) throw std::runtime_error("Cannot open --json path: " + a.json_path.string());
    jf << "{\n"
       << "  \"queries\": " << n_q << ",\n"
       << "  \"leaves_per_cluster\": " << a.leaves << ",\n"
       << "  \"warmup\": " << a.warmup << ",\n"
       << "  \"reps\": " << a.reps << ",\n"
       << "  \"phases\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& pr = results[i];
      jf << "    {\n"
         << "      \"mode\": " << pr.mode << ",\n"
         << "      \"label\": \"" << pr.label << "\",\n"
         << "      \"median_ms\": " << std::setprecision(6) << pr.median_ms << ",\n"
         << "      \"speedup_vs_mode0\": " << std::setprecision(6) << pr.speedup_vs_m0 << ",\n"
         << "      \"top1_agree_pct\": " << std::setprecision(4) << pr.top1_agree_pct << ",\n"
         << "      \"top4_agree_pct\": " << std::setprecision(4) << pr.top4_agree_pct << ",\n"
         << "      \"top4_set_agree_pct\": " << std::setprecision(4) << pr.top4_set_agree_pct << "\n"
         << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const CliArgs args = parse_cli(argc, argv);
    CUDA_CHECK(cudaSetDevice(0));
    StreamWrap stream;

    if (!args.skip_synthetic) {
      run_synthetic_suite(stream.s, args.mode_filter);
    }

    const bool any_real = !args.queries_path.empty() || !args.tags_path.empty() ||
                          !args.centroids_path.empty() || !args.entry_ids_path.empty();
    if (any_real) {
      if (args.queries_path.empty() || args.tags_path.empty() ||
          args.centroids_path.empty() || args.entry_ids_path.empty()) {
        throw std::runtime_error(
            "Real-data mode requires all of --queries, --tags, --centroids, and --entry-ids");
      }
      run_real_benchmark(args, stream.s);
    }
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "ERROR: " << exc.what() << "\n";
    return 1;
  }
}
