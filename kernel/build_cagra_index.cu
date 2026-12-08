/*
 * Standalone GPU CAGRA v6 Index Builder (pure CUDA + cuBLAS).
 *
 * 1. Reads base vectors from a float32 .fbin file (<i4 rows, <i4 dim).
 * 2. Builds an initial degree-M (default 64) nearest-neighbor graph on GPU using
 *    cublasSgemm (cluster-routed over top --probes clusters when --centroids and
 *    --assignments are provided and rows > 65536, or exact all-pairs otherwise).
 * 3. Runs a CUDA 2-hop triangle diversification kernel (`cagra_prune_kernel`) on GPU
 *    to prune M candidates down to --degree (default 32) forward neighbors.
 * 4. Runs CAGRA reverse-edge symmetrization (`symmetrize_cagra_graph`) to merge the
 *    top degree/2 forward edges with rank-prioritized incoming reverse edges (bidirectional
 *    connectivity, matching cuVS CAGRA's optimize step).
 * 5. Writes the CAGRA v6 .bin file (<f4\x00 + 6 NUMPY v1 scalar records + (rows, degree) <u4).
 */

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kMissingId = 0xFFFFFFFFu;
static constexpr uint32_t kQueryChunk = 2048u;
static constexpr uint32_t kBaseChunk = 32768u;

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t err__ = (call);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      throw std::runtime_error(std::string(#call) + " failed: " + cudaGetErrorString(err__)); \
    }                                                                                        \
  } while (0)

#define CUBLAS_CHECK(call)                                                            \
  do {                                                                                \
    cublasStatus_t st__ = (call);                                                     \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                              \
      throw std::runtime_error(std::string(#call) + " failed (cublasStatus=" +        \
                               std::to_string(static_cast<int>(st__)) + ")");         \
    }                                                                                 \
  } while (0)

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  size_t count = 0;
  explicit DeviceBuf(size_t n) : count(n) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  ~DeviceBuf() {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

__global__ void compute_norms_kernel(
    const float* __restrict__ x, float* __restrict__ norms, uint32_t rows, uint32_t dim) {
  const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= rows) return;
  const uint32_t lane = threadIdx.x;
  const float* row_ptr = x + static_cast<size_t>(row) * dim;
  float sum = 0.0f;
  for (uint32_t d = lane; d < dim; d += 32u) {
    const float v = row_ptr[d];
    sum += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  if (lane == 0) norms[row] = sum;
}

__global__ void add_norms_and_mask_self_kernel(
    float* __restrict__ dists,
    const float* __restrict__ q_norms,
    const float* __restrict__ b_norms,
    uint32_t q_count,
    uint32_t b_count,
    const uint32_t* __restrict__ q_ids,
    const uint32_t* __restrict__ b_ids,
    uint32_t q_offset,
    uint32_t b_offset) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(q_count) * b_count;
  if (idx >= total) return;
  const uint32_t q = static_cast<uint32_t>(idx / b_count);
  const uint32_t b = static_cast<uint32_t>(idx % b_count);
  const uint32_t q_gid = q_ids ? q_ids[q] : (q_offset + q);
  const uint32_t b_gid = b_ids ? b_ids[b] : (b_offset + b);
  if (q_gid == b_gid) {
    dists[idx] = FLT_MAX;
    return;
  }
  float d = dists[idx] + q_norms[q] + b_norms[b];
  dists[idx] = (d > 0.0f) ? d : 0.0f;
}

__device__ __forceinline__ void bitonic_sort_512(float* s_d, uint32_t* s_id) {
  const uint32_t tid = threadIdx.x;
  for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
    for (uint32_t j = (k >> 1u); j > 0u; j >>= 1u) {
      for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t idx = tid + pass * 256u;
        const uint32_t ixj = idx ^ j;
        if (ixj > idx) {
          const bool asc = ((idx & k) == 0u);
          const float da = s_d[idx];
          const float db = s_d[ixj];
          const uint32_t ia = s_id[idx];
          const uint32_t ib = s_id[ixj];
          const bool swap = asc
              ? ((da > db) || (da == db && ia > ib))
              : ((da < db) || (da == db && ia < ib));
          if (swap) {
            s_d[idx] = db;
            s_d[ixj] = da;
            s_id[idx] = ib;
            s_id[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }
}

// 1 block of 256 threads per query row; merges `dists[q, 0..b_count-1]` into running top-M.
// Requires M <= 256.
__global__ void merge_topk_chunk_kernel(
    const float* __restrict__ dists,
    const uint32_t* __restrict__ q_ids,
    const uint32_t* __restrict__ b_ids,
    uint32_t q_offset,
    uint32_t b_offset,
    uint32_t q_count,
    uint32_t b_count,
    uint32_t M,
    float* __restrict__ best_dists,
    uint32_t* __restrict__ best_ids) {
  const uint32_t q = blockIdx.x;
  if (q >= q_count) return;

  const uint32_t q_gid = q_ids ? q_ids[q] : (q_offset + q);
  const size_t out_base = static_cast<size_t>(q_gid) * M;
  const float* row_dists = dists + static_cast<size_t>(q) * b_count;

  __shared__ float s_d[512];
  __shared__ uint32_t s_id[512];
  __shared__ uint32_t s_cnt;
  __shared__ float s_thresh;

  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < 512u; i += 256u) {
    if (i < M) {
      s_d[i] = best_dists[out_base + i];
      s_id[i] = best_ids[out_base + i];
    } else {
      s_d[i] = FLT_MAX;
      s_id[i] = kMissingId;
    }
  }
  __syncthreads();
  if (tid == 0) {
    s_cnt = M;
    s_thresh = s_d[M - 1];
  }
  __syncthreads();

  for (uint32_t base = 0; base < b_count; base += 256u) {
    const uint32_t j = base + tid;
    if (j < b_count) {
      const float d = row_dists[j];
      if (d < s_thresh) {
        const uint32_t pos = atomicAdd(&s_cnt, 1u);
        if (pos < 512u) {
          s_d[pos] = d;
          s_id[pos] = b_ids ? b_ids[j] : (b_offset + j);
        }
      }
    }
    __syncthreads();

    if (s_cnt >= 256u) {
      for (uint32_t i = s_cnt + tid; i < 512u; i += 256u) {
        s_d[i] = FLT_MAX;
        s_id[i] = kMissingId;
      }
      __syncthreads();
      bitonic_sort_512(s_d, s_id);
      if (tid == 0) {
        s_cnt = M;
        s_thresh = s_d[M - 1];
      }
      __syncthreads();
    }
  }

  if (s_cnt > M) {
    for (uint32_t i = s_cnt + tid; i < 512u; i += 256u) {
      s_d[i] = FLT_MAX;
      s_id[i] = kMissingId;
    }
    __syncthreads();
    bitonic_sort_512(s_d, s_id);
  }

  if (tid < M) {
    best_dists[out_base + tid] = s_d[tid];
    best_ids[out_base + tid] = s_id[tid];
  }
}

__global__ void select_top_probes_kernel(
    const float* __restrict__ q_c_dists,
    uint32_t q_count,
    uint32_t n_clusters,
    uint32_t probes,
    uint32_t* __restrict__ out_clusters) {
  const uint32_t q = blockIdx.x;
  if (q >= q_count) return;
  const float* row = q_c_dists + static_cast<size_t>(q) * n_clusters;
  extern __shared__ float smem[];
  float* s_d = smem;
  uint32_t* s_id = reinterpret_cast<uint32_t*>(s_d + n_clusters);
  for (uint32_t c = threadIdx.x; c < n_clusters; c += blockDim.x) {
    s_d[c] = row[c];
    s_id[c] = c;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (uint32_t p = 0; p < probes; ++p) {
      uint32_t best = p;
      for (uint32_t c = p + 1; c < n_clusters; ++c) {
        if (s_d[c] < s_d[best] || (s_d[c] == s_d[best] && s_id[c] < s_id[best])) {
          best = c;
        }
      }
      if (best != p) {
        float td = s_d[p]; s_d[p] = s_d[best]; s_d[best] = td;
        uint32_t ti = s_id[p]; s_id[p] = s_id[best]; s_id[best] = ti;
      }
      out_clusters[static_cast<size_t>(q) * probes + p] = s_id[p];
    }
  }
}

__global__ void init_knn_buffers_kernel(float* dists, uint32_t* ids, size_t total) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total) {
    dists[idx] = FLT_MAX;
    ids[idx] = kMissingId;
  }
}

__global__ void gather_vectors_kernel(
    const float* __restrict__ base,
    const float* __restrict__ norms,
    const uint32_t* __restrict__ ids,
    float* __restrict__ out_vecs,
    float* __restrict__ out_norms,
    uint32_t count,
    uint32_t dim) {
  const uint32_t row = blockIdx.x;
  if (row >= count) return;
  const uint32_t gid = ids[row];
  const float* src = base + static_cast<size_t>(gid) * dim;
  float* dst = out_vecs + static_cast<size_t>(row) * dim;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    dst[d] = src[d];
  }
  if (threadIdx.x == 0) {
    out_norms[row] = norms[gid];
  }
}

// 2-hop triangle diversification kernel (1 block of 128 threads per node u).
// Counts detour edges u -> w -> v (i < j where dist(w, v) < dist(u, v))
// and selects `degree` neighbors in ascending order of (detour_count, rank).
__global__ void cagra_prune_kernel(
    const float* __restrict__ base,
    const uint32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_dists,
    uint32_t* __restrict__ out_graph,
    uint32_t rows,
    uint32_t dim,
    uint32_t eff_M,
    uint32_t degree,
    bool use_smem_vecs) {
  const uint32_t u = blockIdx.x;
  if (u >= rows) return;

  extern __shared__ uint8_t raw_smem[];
  uint32_t* s_id = reinterpret_cast<uint32_t*>(raw_smem);
  float* s_dist = reinterpret_cast<float*>(s_id + eff_M);
  uint32_t* s_detour = reinterpret_cast<uint32_t*>(s_dist + eff_M);
  float* s_vecs = use_smem_vecs ? reinterpret_cast<float*>(s_detour + eff_M) : nullptr;

  for (uint32_t k = threadIdx.x; k < eff_M; k += blockDim.x) {
    s_id[k] = cand_ids[static_cast<size_t>(u) * eff_M + k];
    s_dist[k] = cand_dists[static_cast<size_t>(u) * eff_M + k];
    s_detour[k] = 0u;
  }
  __syncthreads();

  if (use_smem_vecs) {
    const uint32_t total_elems = eff_M * dim;
    for (uint32_t idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
      const uint32_t k = idx / dim;
      const uint32_t d = idx % dim;
      const uint32_t nid = s_id[k];
      s_vecs[idx] = (nid != kMissingId) ? __ldg(&base[static_cast<size_t>(nid) * dim + d]) : 0.0f;
    }
    __syncthreads();
  }

  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t num_warps = blockDim.x >> 5;

  for (uint32_t j = 1u; j < eff_M; ++j) {
    const uint32_t v_id = s_id[j];
    if (v_id == kMissingId) continue;
    const float d_uv = s_dist[j];
    const float* v_ptr = use_smem_vecs
        ? (s_vecs + static_cast<size_t>(j) * dim)
        : (base + static_cast<size_t>(v_id) * dim);

    for (uint32_t i = warp_id; i < j; i += num_warps) {
      const uint32_t w_id = s_id[i];
      if (w_id == kMissingId) continue;
      const float* w_ptr = use_smem_vecs
          ? (s_vecs + static_cast<size_t>(i) * dim)
          : (base + static_cast<size_t>(w_id) * dim);

      float d_wv = 0.0f;
      for (uint32_t d = lane; d < dim; d += 32u) {
        const float wv = use_smem_vecs ? w_ptr[d] : __ldg(&w_ptr[d]);
        const float vv = use_smem_vecs ? v_ptr[d] : __ldg(&v_ptr[d]);
        const float diff = wv - vv;
        d_wv += diff * diff;
      }
      for (int off = 16; off > 0; off >>= 1) {
        d_wv += __shfl_xor_sync(0xffffffffu, d_wv, off);
      }
      if (lane == 0 && d_wv < d_uv) {
        atomicAdd(&s_detour[j], 1u);
      }
    }
  }
  __syncthreads();

  for (uint32_t k = threadIdx.x; k < eff_M; k += blockDim.x) {
    const uint32_t nid = s_id[k];
    const uint32_t dk = (nid == kMissingId) ? 0xFFFFFFFFu : s_detour[k];
    uint32_t pos = 0u;
    for (uint32_t r = 0u; r < eff_M; ++r) {
      const uint32_t dr = (s_id[r] == kMissingId) ? 0xFFFFFFFFu : s_detour[r];
      if (dr < dk || (dr == dk && r < k)) {
        ++pos;
      }
    }
    if (pos < degree) {
      out_graph[static_cast<size_t>(u) * degree + pos] = nid;
    }
  }
  for (uint32_t k = eff_M + threadIdx.x; k < degree; k += blockDim.x) {
    out_graph[static_cast<size_t>(u) * degree + k] = kMissingId;
  }
}

struct CliArgs {
  fs::path dataset;
  fs::path output;
  fs::path centroids;
  fs::path assignments;
  uint32_t degree = 32u;
  uint32_t intermediate_degree = 64u;
  uint32_t probes = 32u;
};

static CliArgs parse_cli(int argc, char** argv) {
  CliArgs a;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    auto next = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
      return std::string(argv[++i]);
    };
    if (arg == "--dataset") a.dataset = next("--dataset");
    else if (arg == "--output") a.output = next("--output");
    else if (arg == "--centroids") a.centroids = next("--centroids");
    else if (arg == "--assignments") a.assignments = next("--assignments");
    else if (arg == "--degree") a.degree = static_cast<uint32_t>(std::stoul(next("--degree")));
    else if (arg == "--intermediate-degree") a.intermediate_degree = static_cast<uint32_t>(std::stoul(next("--intermediate-degree")));
    else if (arg == "--probes") a.probes = static_cast<uint32_t>(std::stoul(next("--probes")));
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: build_cagra_index --dataset base.fbin --output cagra_index.bin "
                << "[--centroids centroids.f32 --assignments assignments.u32] "
                << "[--degree 32] [--intermediate-degree 64] [--probes 32]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown CLI argument: " + arg);
    }
  }
  if (a.dataset.empty() || a.output.empty()) {
    throw std::runtime_error("Both --dataset and --output are required");
  }
  if (a.degree == 0 || a.intermediate_degree == 0 || a.intermediate_degree > 256) {
    throw std::runtime_error("Expected degree > 0 and 1 <= intermediate-degree <= 256");
  }
  return a;
}

static void read_fbin(const fs::path& path, std::vector<float>& out, uint32_t& rows, uint32_t& dim) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open fbin file: " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  if (fsize < 8) throw std::runtime_error("Truncated fbin header: " + path.string());
  int32_t r = 0, d = 0;
  in.read(reinterpret_cast<char*>(&r), 4);
  in.read(reinterpret_cast<char*>(&d), 4);
  if (!in || r <= 0 || d <= 0) throw std::runtime_error("Invalid fbin header in " + path.string());
  rows = static_cast<uint32_t>(r);
  dim = static_cast<uint32_t>(d);
  const uint64_t expected_bytes = 8ULL + static_cast<uint64_t>(rows) * dim * sizeof(float);
  if (static_cast<uint64_t>(fsize) != expected_bytes) {
    throw std::runtime_error("fbin file size mismatch in " + path.string());
  }
  out.resize(static_cast<size_t>(rows) * dim);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
  if (!in) throw std::runtime_error("Failed reading fbin payload: " + path.string());
}

static std::string make_npy_header_record(const std::string& dict_str) {
  // 10-byte prefix: "\x93NUMPY\x01\x00" + uint16_t header_len
  size_t total = 10 + dict_str.size() + 1;
  size_t pad = (16 - (total % 16)) % 16;
  std::string hdr = dict_str + std::string(pad, ' ') + "\n";
  uint16_t hlen = static_cast<uint16_t>(hdr.size());
  std::string out;
  out.reserve(10 + hlen);
  out.append("\x93NUMPY\x01\x00", 8);
  out.append(reinterpret_cast<const char*>(&hlen), 2);
  out.append(hdr);
  return out;
}

template <typename T>
static void write_npy_scalar(std::ofstream& out, const char* descr, T val) {
  std::ostringstream oss;
  oss << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (), }";
  std::string rec = make_npy_header_record(oss.str());
  out.write(rec.data(), static_cast<std::streamsize>(rec.size()));
  out.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

static void symmetrize_cagra_graph(std::vector<uint32_t>& graph, uint32_t rows, uint32_t degree) {
  if (rows <= 1u || degree <= 1u) return;

  // Pass 1: count incoming reverse edges for each node v
  std::vector<uint32_t> rev_counts(rows, 0u);
  for (uint32_t u = 0; u < rows; ++u) {
    const size_t row_off = static_cast<size_t>(u) * degree;
    for (uint32_t r = 0; r < degree; ++r) {
      const uint32_t v = graph[row_off + r];
      if (v < rows && v != u) {
        ++rev_counts[v];
      }
    }
  }

  std::vector<size_t> rev_offsets(static_cast<size_t>(rows) + 1u, 0u);
  for (uint32_t v = 0; v < rows; ++v) {
    rev_offsets[static_cast<size_t>(v) + 1u] = rev_offsets[v] + rev_counts[v];
  }
  const size_t total_rev = rev_offsets[rows];
  std::vector<uint32_t> rev_src(total_rev);
  std::vector<size_t> write_pos = rev_offsets;

  // Pass 2: scatter reverse edges with rank r as outer loop so each node's
  // incoming list is naturally sorted by ascending (forward_rank, src_id).
  for (uint32_t r = 0; r < degree; ++r) {
    for (uint32_t u = 0; u < rows; ++u) {
      const uint32_t v = graph[static_cast<size_t>(u) * degree + r];
      if (v < rows && v != u) {
        rev_src[write_pos[v]++] = u;
      }
    }
  }

  // Pass 3: merge top degree/2 forward edges with rank-prioritized reverse edges,
  // backfilling any unused slots from the remaining forward edges.
  const uint32_t keep_fwd = degree / 2u;
  std::vector<uint32_t> merged(static_cast<size_t>(rows) * degree, kMissingId);

  for (uint32_t v = 0; v < rows; ++v) {
    const uint32_t* fwd = graph.data() + static_cast<size_t>(v) * degree;
    uint32_t* out = merged.data() + static_cast<size_t>(v) * degree;
    uint32_t cnt = 0u;

    auto contains = [&](uint32_t cand) -> bool {
      for (uint32_t k = 0; k < cnt; ++k) {
        if (out[k] == cand) return true;
      }
      return false;
    };

    // 1. Keep up to keep_fwd highest-priority forward neighbors
    for (uint32_t r = 0; r < degree && cnt < keep_fwd; ++r) {
      const uint32_t nb = fwd[r];
      if (nb < rows && nb != v && !contains(nb)) {
        out[cnt++] = nb;
      }
    }

    // 2. Fill remaining slots with rank-prioritized incoming reverse edges
    const size_t rev_beg = rev_offsets[v];
    const size_t rev_end = rev_offsets[static_cast<size_t>(v) + 1u];
    for (size_t idx = rev_beg; idx < rev_end && cnt < degree; ++idx) {
      const uint32_t src = rev_src[idx];
      if (src != v && !contains(src)) {
        out[cnt++] = src;
      }
    }

    // 3. Backfill any remaining slots from the remaining forward neighbors
    for (uint32_t r = keep_fwd; r < degree && cnt < degree; ++r) {
      const uint32_t nb = fwd[r];
      if (nb < rows && nb != v && !contains(nb)) {
        out[cnt++] = nb;
      }
    }
  }

  graph.swap(merged);
}

static void write_cagra_v6(
    const fs::path& path, const std::vector<uint32_t>& graph, uint32_t rows, uint32_t dim, uint32_t degree) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("Unable to open output file: " + path.string());

  const char prefix[4] = {'<', 'f', '4', '\0'};
  out.write(prefix, 4);

  write_npy_scalar<int32_t>(out, "<i4", 6);
  write_npy_scalar<uint32_t>(out, "<u4", 0u);
  write_npy_scalar<uint32_t>(out, "<u4", rows);
  write_npy_scalar<uint32_t>(out, "<u4", dim);
  write_npy_scalar<uint32_t>(out, "<u4", degree);
  write_npy_scalar<int32_t>(out, "<i4", 0);

  std::ostringstream g_dict;
  g_dict << "{'descr': '<u4', 'fortran_order': False, 'shape': (" << rows << ", " << degree << "), }";
  std::string g_rec = make_npy_header_record(g_dict.str());
  out.write(g_rec.data(), static_cast<std::streamsize>(g_rec.size()));
  out.write(reinterpret_cast<const char*>(graph.data()),
            static_cast<std::streamsize>(graph.size() * sizeof(uint32_t)));
  out.flush();
  if (!out) throw std::runtime_error("Failed writing CAGRA v6 index: " + path.string());
}

int main(int argc, char** argv) {
  try {
    const CliArgs args = parse_cli(argc, argv);

    std::vector<float> h_base;
    uint32_t rows = 0, dim = 0;
    read_fbin(args.dataset, h_base, rows, dim);

    const uint32_t eff_M = (rows <= 1u) ? 0u : std::min(args.intermediate_degree, rows - 1u);
    std::vector<uint32_t> h_graph(static_cast<size_t>(rows) * args.degree, kMissingId);

    if (eff_M == 0u) {
      write_cagra_v6(args.output, h_graph, rows, dim, args.degree);
      std::cout << "[build_cagra_index] Wrote trivial graph rows=" << rows << " degree=" << args.degree << "\n";
      return 0;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    DeviceBuf<float> d_base(static_cast<size_t>(rows) * dim);
    CUDA_CHECK(cudaMemcpy(d_base.ptr, h_base.data(), d_base.count * sizeof(float), cudaMemcpyHostToDevice));

    DeviceBuf<float> d_norms(rows);
    {
      const uint32_t warps_per_block = 4u;
      const uint32_t grid = (rows + warps_per_block - 1u) / warps_per_block;
      compute_norms_kernel<<<grid, dim3(32u, warps_per_block)>>>(d_base.ptr, d_norms.ptr, rows, dim);
      CUDA_CHECK(cudaPeekAtLastError());
    }

    DeviceBuf<float> d_knn_dists(static_cast<size_t>(rows) * eff_M);
    DeviceBuf<uint32_t> d_knn_ids(static_cast<size_t>(rows) * eff_M);
    {
      const size_t total = static_cast<size_t>(rows) * eff_M;
      const size_t grid = (total + 255u) / 256u;
      init_knn_buffers_kernel<<<static_cast<uint32_t>(grid), 256u>>>(d_knn_dists.ptr, d_knn_ids.ptr, total);
      CUDA_CHECK(cudaPeekAtLastError());
    }

    const bool have_clusters = !args.centroids.empty() && !args.assignments.empty();
    const bool use_cluster_routing = have_clusters && (rows > 65536u);

    if (!use_cluster_routing) {
      DeviceBuf<float> d_dists(static_cast<size_t>(std::min(rows, kQueryChunk)) *
                               std::min(rows, kBaseChunk));
      const float alpha = -2.0f;
      const float beta = 0.0f;
      for (uint32_t q0 = 0; q0 < rows; q0 += kQueryChunk) {
        const uint32_t qn = std::min(kQueryChunk, rows - q0);
        for (uint32_t b0 = 0; b0 < rows; b0 += kBaseChunk) {
          const uint32_t bn = std::min(kBaseChunk, rows - b0);
          CUBLAS_CHECK(cublasSgemm(
              handle,
              CUBLAS_OP_T,
              CUBLAS_OP_N,
              static_cast<int>(bn),
              static_cast<int>(qn),
              static_cast<int>(dim),
              &alpha,
              d_base.ptr + static_cast<size_t>(b0) * dim,
              static_cast<int>(dim),
              d_base.ptr + static_cast<size_t>(q0) * dim,
              static_cast<int>(dim),
              &beta,
              d_dists.ptr,
              static_cast<int>(bn)));
          const size_t total = static_cast<size_t>(qn) * bn;
          add_norms_and_mask_self_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256u>>>(
              d_dists.ptr,
              d_norms.ptr + q0,
              d_norms.ptr + b0,
              qn,
              bn,
              nullptr,
              nullptr,
              q0,
              b0);
          CUDA_CHECK(cudaPeekAtLastError());
          merge_topk_chunk_kernel<<<qn, 256u>>>(
              d_dists.ptr, nullptr, nullptr, q0, b0, qn, bn, eff_M, d_knn_dists.ptr, d_knn_ids.ptr);
          CUDA_CHECK(cudaPeekAtLastError());
        }
      }
    } else {
      // Cluster-routed SGEMM for large N
      std::ifstream cin(args.centroids, std::ios::binary);
      if (!cin) throw std::runtime_error("Unable to open centroids: " + args.centroids.string());
      cin.seekg(0, std::ios::end);
      const uint64_t cbytes = static_cast<uint64_t>(cin.tellg());
      cin.seekg(0, std::ios::beg);
      if (cbytes == 0 || (cbytes % (static_cast<uint64_t>(dim) * sizeof(float))) != 0) {
        throw std::runtime_error("Invalid centroids file size: " + args.centroids.string());
      }
      const uint32_t n_clusters = static_cast<uint32_t>(cbytes / (static_cast<uint64_t>(dim) * sizeof(float)));
      std::vector<float> h_centroids(static_cast<size_t>(n_clusters) * dim);
      cin.read(reinterpret_cast<char*>(h_centroids.data()), static_cast<std::streamsize>(cbytes));

      std::ifstream ain(args.assignments, std::ios::binary);
      if (!ain) throw std::runtime_error("Unable to open assignments: " + args.assignments.string());
      std::vector<uint32_t> h_assign(rows);
      ain.read(reinterpret_cast<char*>(h_assign.data()), static_cast<std::streamsize>(rows * sizeof(uint32_t)));
      if (!ain) throw std::runtime_error("Failed reading assignments: " + args.assignments.string());

      // Group base IDs by cluster
      std::vector<std::vector<uint32_t>> cluster_members(n_clusters);
      for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t c = h_assign[i];
        if (c >= n_clusters) throw std::runtime_error("Out-of-range cluster assignment");
        cluster_members[c].push_back(i);
      }

      // Compute top-probes clusters for every vector on GPU
      const uint32_t eff_probes = std::min(args.probes, n_clusters);
      DeviceBuf<float> d_centroids(h_centroids.size());
      CUDA_CHECK(cudaMemcpy(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice));
      DeviceBuf<float> d_c_norms(n_clusters);
      {
        const uint32_t grid = (n_clusters + 3u) / 4u;
        compute_norms_kernel<<<grid, dim3(32u, 4u)>>>(d_centroids.ptr, d_c_norms.ptr, n_clusters, dim);
        CUDA_CHECK(cudaPeekAtLastError());
      }

      std::vector<uint32_t> h_routes(static_cast<size_t>(rows) * eff_probes);
      {
        const uint32_t r_chunk = 16384u;
        DeviceBuf<float> d_qc_dists(static_cast<size_t>(r_chunk) * n_clusters);
        DeviceBuf<uint32_t> d_routes_chunk(static_cast<size_t>(r_chunk) * eff_probes);
        const float alpha = -2.0f;
        const float beta = 0.0f;
        for (uint32_t q0 = 0; q0 < rows; q0 += r_chunk) {
          const uint32_t qn = std::min(r_chunk, rows - q0);
          CUBLAS_CHECK(cublasSgemm(
              handle,
              CUBLAS_OP_T,
              CUBLAS_OP_N,
              static_cast<int>(n_clusters),
              static_cast<int>(qn),
              static_cast<int>(dim),
              &alpha,
              d_centroids.ptr,
              static_cast<int>(dim),
              d_base.ptr + static_cast<size_t>(q0) * dim,
              static_cast<int>(dim),
              &beta,
              d_qc_dists.ptr,
              static_cast<int>(n_clusters)));
          const size_t total = static_cast<size_t>(qn) * n_clusters;
          add_norms_and_mask_self_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256u>>>(
              d_qc_dists.ptr,
              d_norms.ptr + q0,
              d_c_norms.ptr,
              qn,
              n_clusters,
              nullptr,
              nullptr,
              q0,
              n_clusters + 1u);  // disjoint offsets -> never masks
          CUDA_CHECK(cudaPeekAtLastError());
          const size_t smem_bytes = static_cast<size_t>(n_clusters) * (sizeof(float) + sizeof(uint32_t));
          select_top_probes_kernel<<<qn, 128u, smem_bytes>>>(
              d_qc_dists.ptr, qn, n_clusters, eff_probes, d_routes_chunk.ptr);
          CUDA_CHECK(cudaPeekAtLastError());
          CUDA_CHECK(cudaMemcpy(
              h_routes.data() + static_cast<size_t>(q0) * eff_probes,
              d_routes_chunk.ptr,
              static_cast<size_t>(qn) * eff_probes * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
        }
      }

      // Build inverted query lists per cluster
      std::vector<std::vector<uint32_t>> cluster_queries(n_clusters);
      for (uint32_t q = 0; q < rows; ++q) {
        for (uint32_t p = 0; p < eff_probes; ++p) {
          cluster_queries[h_routes[static_cast<size_t>(q) * eff_probes + p]].push_back(q);
        }
      }

      // Process each cluster via SGEMM
      size_t max_c_base = 1;
      for (const auto& m : cluster_members) max_c_base = std::max(max_c_base, m.size());
      const uint32_t q_sub = 2048u;
      DeviceBuf<float> d_c_base(max_c_base * dim);
      DeviceBuf<float> d_c_bnorms(max_c_base);
      DeviceBuf<uint32_t> d_c_bids(max_c_base);
      DeviceBuf<float> d_q_sub(static_cast<size_t>(q_sub) * dim);
      DeviceBuf<float> d_q_sub_norms(q_sub);
      DeviceBuf<uint32_t> d_q_sub_ids(q_sub);
      DeviceBuf<float> d_sub_dists(static_cast<size_t>(q_sub) * std::min<size_t>(max_c_base, kBaseChunk));

      const float alpha = -2.0f;
      const float beta = 0.0f;
      for (uint32_t c = 0; c < n_clusters; ++c) {
        const auto& bids = cluster_members[c];
        const auto& qids = cluster_queries[c];
        if (bids.empty() || qids.empty()) continue;

        const uint32_t bn_total = static_cast<uint32_t>(bids.size());
        CUDA_CHECK(cudaMemcpy(d_c_bids.ptr, bids.data(), bn_total * sizeof(uint32_t), cudaMemcpyHostToDevice));
        gather_vectors_kernel<<<bn_total, 128u>>>(
            d_base.ptr, d_norms.ptr, d_c_bids.ptr, d_c_base.ptr, d_c_bnorms.ptr, bn_total, dim);
        CUDA_CHECK(cudaPeekAtLastError());

        for (uint32_t qs = 0; qs < qids.size(); qs += q_sub) {
          const uint32_t qn = static_cast<uint32_t>(std::min<size_t>(q_sub, qids.size() - qs));
          CUDA_CHECK(cudaMemcpy(d_q_sub_ids.ptr, qids.data() + qs, qn * sizeof(uint32_t), cudaMemcpyHostToDevice));
          gather_vectors_kernel<<<qn, 128u>>>(
              d_base.ptr, d_norms.ptr, d_q_sub_ids.ptr, d_q_sub.ptr, d_q_sub_norms.ptr, qn, dim);
          CUDA_CHECK(cudaPeekAtLastError());

          for (uint32_t bs = 0; bs < bn_total; bs += kBaseChunk) {
            const uint32_t bn = std::min(kBaseChunk, bn_total - bs);
            CUBLAS_CHECK(cublasSgemm(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                static_cast<int>(bn),
                static_cast<int>(qn),
                static_cast<int>(dim),
                &alpha,
                d_c_base.ptr + static_cast<size_t>(bs) * dim,
                static_cast<int>(dim),
                d_q_sub.ptr,
                static_cast<int>(dim),
                &beta,
                d_sub_dists.ptr,
                static_cast<int>(bn)));
            const size_t total = static_cast<size_t>(qn) * bn;
            add_norms_and_mask_self_kernel<<<static_cast<uint32_t>((total + 255u) / 256u), 256u>>>(
                d_sub_dists.ptr,
                d_q_sub_norms.ptr,
                d_c_bnorms.ptr + bs,
                qn,
                bn,
                d_q_sub_ids.ptr,
                d_c_bids.ptr + bs,
                0u,
                0u);
            CUDA_CHECK(cudaPeekAtLastError());
            merge_topk_chunk_kernel<<<qn, 256u>>>(
                d_sub_dists.ptr,
                d_q_sub_ids.ptr,
                d_c_bids.ptr + bs,
                0u,
                0u,
                qn,
                bn,
                eff_M,
                d_knn_dists.ptr,
                d_knn_ids.ptr);
            CUDA_CHECK(cudaPeekAtLastError());
          }
        }
      }
    }

    // 2-hop triangle diversification pruning on GPU
    DeviceBuf<uint32_t> d_out_graph(static_cast<size_t>(rows) * args.degree);
    const size_t meta_bytes = static_cast<size_t>(eff_M) * (sizeof(uint32_t) * 2 + sizeof(float));
    const size_t vec_bytes = static_cast<size_t>(eff_M) * dim * sizeof(float);
    const bool use_smem_vecs = (meta_bytes + vec_bytes) <= 45056u;
    const size_t smem_bytes = meta_bytes + (use_smem_vecs ? vec_bytes : 0u);
    cagra_prune_kernel<<<rows, 128u, smem_bytes>>>(
        d_base.ptr,
        d_knn_ids.ptr,
        d_knn_dists.ptr,
        d_out_graph.ptr,
        rows,
        dim,
        eff_M,
        args.degree,
        use_smem_vecs);
    CUDA_CHECK(cudaPeekAtLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_graph.data(), d_out_graph.ptr, h_graph.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUBLAS_CHECK(cublasDestroy(handle));

    symmetrize_cagra_graph(h_graph, rows, args.degree);

    write_cagra_v6(args.output, h_graph, rows, dim, args.degree);
    std::cout << "[build_cagra_index] Wrote CAGRA v6 index to " << args.output
              << " (rows=" << rows << ", dim=" << dim << ", degree=" << args.degree
              << ", M=" << eff_M << ")\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[build_cagra_index] ERROR: " << ex.what() << "\n";
    return 1;
  }
}
