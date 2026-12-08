// Standalone multi-level connected, distance-weighted bottom-up balanced
// graph partitioner (v2) for CAGRA v6 graphs (Plan Report 95).
//
// Usage:
//   partition_cagra_graph <graph_u32_bin> <base_fbin> <rows> <degree> <k_parts> <max_part_size> <out_labels_u32> [seed]
//
// Algorithm:
//   1. Load base vectors (.fbin) and raw CAGRA directed graph (.u32). Compute
//      mean squared edge distance d2_bar and build closeness-weighted
//      symmetrized undirected CSR graph:
//        w(u, v) = max(1, round(1000 * mult / (1 + d2(u, v) / d2_bar)))
//   2. Size-penalized bottom-up heavy-edge coarsening tracking vwgt and vsum,
//      scoring neighbors by (w / sqrt(vwgt[u] * vwgt[v])) / (1 + dist2(cu, cv) / d2_bar).
//   3. Farthest-Point Sampling of k_parts seeds on coarsest centroids, followed
//      by simultaneous priority-queue contiguous region growing (nearest-centroid
//      fallback under max_part_size; never blind global lightest while capacity exists).
//   4. Uncoarsening with hybrid edge+centroid refinement (alpha = 250,
//      min_part_size = 70% of target_size), level-0 Disconnected-Island Repair
//      Pass, and Adjacent/Nearest-Centroid Overflow Safety Pass.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kMissingId = 0xFFFFFFFFu;

struct GraphLevel {
  uint32_t n = 0;
  uint32_t dim = 0;
  std::vector<uint64_t> xadj;
  std::vector<uint32_t> adjncy;
  std::vector<uint32_t> adjwgt;
  std::vector<uint32_t> vwgt;
  // For level 0 (vwgt == 1), vsum is empty and base_vecs_ptr points to raw float32 vectors.
  // For coarse levels (level >= 1), vsum holds n * dim doubles.
  const float* base_vecs_ptr = nullptr;
  std::vector<double> vsum;
  // cmap[u] = coarse vertex id in next level (populated during coarsening)
  std::vector<uint32_t> cmap;
};

double sq_l2_ff(const float* a, const float* b, uint32_t dim) {
  double acc = 0.0;
  for (uint32_t d = 0; d < dim; ++d) {
    const double diff = static_cast<double>(a[d]) - static_cast<double>(b[d]);
    acc += diff * diff;
  }
  return acc;
}

double sq_l2_fd(const float* a, const double* b, uint32_t dim) {
  double acc = 0.0;
  for (uint32_t d = 0; d < dim; ++d) {
    const double diff = static_cast<double>(a[d]) - b[d];
    acc += diff * diff;
  }
  return acc;
}

std::vector<float> compute_level_centroids(const GraphLevel& g) {
  std::vector<float> cents(static_cast<size_t>(g.n) * g.dim);
  if (g.vsum.empty()) {
    std::copy(g.base_vecs_ptr,
              g.base_vecs_ptr + static_cast<size_t>(g.n) * g.dim,
              cents.begin());
  } else {
    for (uint32_t u = 0; u < g.n; ++u) {
      const double inv_w = (g.vwgt[u] > 0) ? (1.0 / static_cast<double>(g.vwgt[u])) : 0.0;
      const size_t off = static_cast<size_t>(u) * g.dim;
      for (uint32_t d = 0; d < g.dim; ++d) {
        cents[off + d] = static_cast<float>(g.vsum[off + d] * inv_w);
      }
    }
  }
  return cents;
}

void add_node_to_vsum(const GraphLevel& g, uint32_t u, double* dst_sum) {
  const size_t off = static_cast<size_t>(u) * g.dim;
  if (g.vsum.empty()) {
    const float* vec = g.base_vecs_ptr + off;
    for (uint32_t d = 0; d < g.dim; ++d) {
      dst_sum[d] += static_cast<double>(vec[d]);
    }
  } else {
    const double* vec = g.vsum.data() + off;
    for (uint32_t d = 0; d < g.dim; ++d) {
      dst_sum[d] += vec[d];
    }
  }
}

void sub_node_from_vsum(const GraphLevel& g, uint32_t u, double* dst_sum) {
  const size_t off = static_cast<size_t>(u) * g.dim;
  if (g.vsum.empty()) {
    const float* vec = g.base_vecs_ptr + off;
    for (uint32_t d = 0; d < g.dim; ++d) {
      dst_sum[d] -= static_cast<double>(vec[d]);
    }
  } else {
    const double* vec = g.vsum.data() + off;
    for (uint32_t d = 0; d < g.dim; ++d) {
      dst_sum[d] -= vec[d];
    }
  }
}

void update_part_centroid(const double* psum, uint32_t pw, uint32_t dim, double* out_cent) {
  if (pw == 0u) {
    std::fill(out_cent, out_cent + dim, 0.0);
    return;
  }
  const double inv_w = 1.0 / static_cast<double>(pw);
  for (uint32_t d = 0; d < dim; ++d) {
    out_cent[d] = psum[d] * inv_w;
  }
}

std::vector<float> load_base_fbin(const std::string& path, uint32_t rows, uint32_t& out_dim) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open base fbin: " + path);
  }
  uint32_t header[2] = {0u, 0u};
  if (!ifs.read(reinterpret_cast<char*>(header), sizeof(header))) {
    throw std::runtime_error("Failed to read 8-byte header from base fbin: " + path);
  }
  const uint32_t f_rows = header[0];
  const uint32_t f_dim = header[1];
  if (f_rows < rows || f_dim == 0u) {
    throw std::runtime_error("Invalid base fbin header (f_rows=" + std::to_string(f_rows) +
                             ", f_dim=" + std::to_string(f_dim) +
                             ", expected rows=" + std::to_string(rows) + ")");
  }
  out_dim = f_dim;
  const size_t total = static_cast<size_t>(rows) * f_dim;
  std::vector<float> vecs(total);
  if (!ifs.read(reinterpret_cast<char*>(vecs.data()),
                static_cast<std::streamsize>(total * sizeof(float)))) {
    throw std::runtime_error("Failed to read expected float32 payload from base fbin: " + path);
  }
  return vecs;
}

std::vector<uint32_t> load_raw_graph(const std::string& path, uint32_t rows, uint32_t deg) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open graph binary: " + path);
  }
  const size_t total = static_cast<size_t>(rows) * deg;
  std::vector<uint32_t> raw(total);
  if (!ifs.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(total * sizeof(uint32_t)))) {
    throw std::runtime_error("Failed to read expected graph bytes from: " + path);
  }
  return raw;
}

GraphLevel build_closeness_weighted_graph(const std::vector<uint32_t>& raw,
                                          const std::vector<float>& base_vecs,
                                          uint32_t rows,
                                          uint32_t deg,
                                          uint32_t dim,
                                          double& out_d2_bar) {
  std::vector<uint64_t> deg_cnt(rows + 1, 0);
  double d2_sum = 0.0;
  uint64_t valid_edges = 0;

  for (uint32_t u = 0; u < rows; ++u) {
    const size_t base = static_cast<size_t>(u) * deg;
    const float* xu = base_vecs.data() + static_cast<size_t>(u) * dim;
    for (uint32_t j = 0; j < deg; ++j) {
      const uint32_t v = raw[base + j];
      if (v != kMissingId && v < rows && v != u) {
        deg_cnt[u + 1]++;
        deg_cnt[v + 1]++;
        const float* xv = base_vecs.data() + static_cast<size_t>(v) * dim;
        d2_sum += sq_l2_ff(xu, xv, dim);
        ++valid_edges;
      }
    }
  }
  out_d2_bar = (valid_edges > 0) ? (d2_sum / static_cast<double>(valid_edges)) : 1.0;
  if (out_d2_bar < 1e-12) {
    out_d2_bar = 1e-12;
  }

  for (uint32_t u = 0; u < rows; ++u) {
    deg_cnt[u + 1] += deg_cnt[u];
  }

  std::vector<uint32_t> tmp_adj(deg_cnt[rows]);
  std::vector<uint64_t> cursor = deg_cnt;
  for (uint32_t u = 0; u < rows; ++u) {
    const size_t base = static_cast<size_t>(u) * deg;
    for (uint32_t j = 0; j < deg; ++j) {
      const uint32_t v = raw[base + j];
      if (v != kMissingId && v < rows && v != u) {
        tmp_adj[cursor[u]++] = v;
        tmp_adj[cursor[v]++] = u;
      }
    }
  }

  GraphLevel g;
  g.n = rows;
  g.dim = dim;
  g.base_vecs_ptr = base_vecs.data();
  g.vwgt.assign(rows, 1u);
  g.xadj.assign(rows + 1, 0);
  g.adjncy.reserve(tmp_adj.size());
  g.adjwgt.reserve(tmp_adj.size());

  for (uint32_t u = 0; u < rows; ++u) {
    const uint64_t s = deg_cnt[u];
    const uint64_t e = deg_cnt[u + 1];
    std::sort(tmp_adj.begin() + static_cast<std::ptrdiff_t>(s),
              tmp_adj.begin() + static_cast<std::ptrdiff_t>(e));
    const float* xu = base_vecs.data() + static_cast<size_t>(u) * dim;
    uint64_t i = s;
    while (i < e) {
      const uint32_t v = tmp_adj[i];
      uint32_t mult = 0;
      while (i < e && tmp_adj[i] == v) {
        ++mult;
        ++i;
      }
      const float* xv = base_vecs.data() + static_cast<size_t>(v) * dim;
      const double d2 = sq_l2_ff(xu, xv, dim);
      const double raw_w = 1000.0 * static_cast<double>(mult) / (1.0 + d2 / out_d2_bar);
      const uint32_t w = std::max<uint32_t>(1u, static_cast<uint32_t>(std::llround(raw_w)));
      g.adjncy.push_back(v);
      g.adjwgt.push_back(w);
    }
    g.xadj[u + 1] = static_cast<uint64_t>(g.adjncy.size());
  }
  return g;
}

GraphLevel coarsen_heavy_edge(GraphLevel& fine,
                                uint32_t max_super_wgt,
                                double d2_bar,
                                std::mt19937& rng) {
  const uint32_t n = fine.n;
  const uint32_t dim = fine.dim;
  const std::vector<float> cents = compute_level_centroids(fine);

  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin(), order.end(), rng);

  std::vector<uint32_t> match(n, kMissingId);
  fine.cmap.assign(n, kMissingId);

  uint32_t cn = 0;
  for (uint32_t u : order) {
    if (match[u] != kMissingId) continue;
    uint32_t best_v = kMissingId;
    double best_score = -1.0;
    uint32_t best_vw = std::numeric_limits<uint32_t>::max();
    const float* cu = cents.data() + static_cast<size_t>(u) * dim;

    const uint64_t s = fine.xadj[u];
    const uint64_t e = fine.xadj[u + 1];
    for (uint64_t idx = s; idx < e; ++idx) {
      const uint32_t v = fine.adjncy[idx];
      if (match[v] != kMissingId) continue;
      if (fine.vwgt[u] + fine.vwgt[v] > max_super_wgt) continue;
      const float* cv = cents.data() + static_cast<size_t>(v) * dim;
      const double d2 = sq_l2_ff(cu, cv, dim);
      const double denom =
          std::sqrt(static_cast<double>(fine.vwgt[u]) * static_cast<double>(fine.vwgt[v])) *
          (1.0 + d2 / d2_bar);
      const double score = static_cast<double>(fine.adjwgt[idx]) / denom;
      if (score > best_score || (score == best_score && fine.vwgt[v] < best_vw)) {
        best_score = score;
        best_v = v;
        best_vw = fine.vwgt[v];
      }
    }

    if (best_v != kMissingId) {
      match[u] = best_v;
      match[best_v] = u;
      fine.cmap[u] = cn;
      fine.cmap[best_v] = cn;
      ++cn;
    } else {
      match[u] = u;
      fine.cmap[u] = cn;
      ++cn;
    }
  }

  GraphLevel coarse;
  coarse.n = cn;
  coarse.dim = dim;
  coarse.vwgt.assign(cn, 0u);
  coarse.vsum.assign(static_cast<size_t>(cn) * dim, 0.0);

  for (uint32_t u = 0; u < n; ++u) {
    const uint32_t c = fine.cmap[u];
    coarse.vwgt[c] += fine.vwgt[u];
    add_node_to_vsum(fine, u, coarse.vsum.data() + static_cast<size_t>(c) * dim);
  }

  // Group fine vertices by coarse id
  std::vector<uint32_t> c_off(cn + 1, 0);
  for (uint32_t u = 0; u < n; ++u) {
    c_off[fine.cmap[u] + 1]++;
  }
  for (uint32_t c = 0; c < cn; ++c) {
    c_off[c + 1] += c_off[c];
  }
  std::vector<uint32_t> c_nodes(n);
  std::vector<uint32_t> c_cur = c_off;
  for (uint32_t u = 0; u < n; ++u) {
    c_nodes[c_cur[fine.cmap[u]]++] = u;
  }

  coarse.xadj.assign(cn + 1, 0);
  std::vector<std::pair<uint32_t, uint32_t>> buf;
  for (uint32_t cu = 0; cu < cn; ++cu) {
    buf.clear();
    for (uint32_t pos = c_off[cu]; pos < c_off[cu + 1]; ++pos) {
      const uint32_t u = c_nodes[pos];
      for (uint64_t idx = fine.xadj[u]; idx < fine.xadj[u + 1]; ++idx) {
        const uint32_t cv = fine.cmap[fine.adjncy[idx]];
        if (cv != cu) {
          buf.emplace_back(cv, fine.adjwgt[idx]);
        }
      }
    }
    std::sort(buf.begin(), buf.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t i = 0;
    while (i < buf.size()) {
      const uint32_t cv = buf[i].first;
      uint32_t w = 0;
      while (i < buf.size() && buf[i].first == cv) {
        w += buf[i].second;
        ++i;
      }
      coarse.adjncy.push_back(cv);
      coarse.adjwgt.push_back(w);
    }
    coarse.xadj[cu + 1] = static_cast<uint64_t>(coarse.adjncy.size());
  }
  return coarse;
}

uint32_t find_nearest_centroid_part(const float* cu,
                                    uint32_t dim,
                                    uint32_t wu,
                                    uint32_t exclude_p,
                                    uint32_t k_parts,
                                    uint32_t max_part_size,
                                    const std::vector<uint32_t>& pwgt,
                                    const std::vector<double>& part_cent) {
  uint32_t best_p = kMissingId;
  double best_d2 = std::numeric_limits<double>::max();
  for (uint32_t p = 0; p < k_parts; ++p) {
    if (p == exclude_p) continue;
    if (pwgt[p] + wu > max_part_size) continue;
    const double d2 =
        (pwgt[p] > 0u) ? sq_l2_fd(cu, part_cent.data() + static_cast<size_t>(p) * dim, dim) : 0.0;
    if (best_p == kMissingId || d2 < best_d2) {
      best_d2 = d2;
      best_p = p;
    }
  }
  return best_p;
}

std::vector<uint32_t> initial_connected_partition(const GraphLevel& g,
                                                    uint32_t k_parts,
                                                    uint32_t max_part_size,
                                                    double d2_bar) {
  const uint32_t n = g.n;
  const uint32_t dim = g.dim;
  const std::vector<float> cents = compute_level_centroids(g);

  // Global weighted mean vector
  std::vector<double> global_mean(dim, 0.0);
  uint64_t total_w = 0;
  for (uint32_t u = 0; u < n; ++u) {
    add_node_to_vsum(g, u, global_mean.data());
    total_w += g.vwgt[u];
  }
  if (total_w > 0) {
    const double inv_tw = 1.0 / static_cast<double>(total_w);
    for (uint32_t d = 0; d < dim; ++d) {
      global_mean[d] *= inv_tw;
    }
  }

  // Step 3.1: Farthest-Point Sampling of seeds on supernode centroids
  const uint32_t seeds_cnt = std::min(k_parts, n);
  std::vector<uint8_t> is_seed(n, 0);
  std::vector<uint32_t> seeds;
  seeds.reserve(seeds_cnt);

  uint32_t first_seed = 0;
  double best_mean_d2 = std::numeric_limits<double>::max();
  for (uint32_t u = 0; u < n; ++u) {
    const double d2 = sq_l2_fd(cents.data() + static_cast<size_t>(u) * dim, global_mean.data(), dim);
    if (d2 < best_mean_d2) {
      best_mean_d2 = d2;
      first_seed = u;
    }
  }
  seeds.push_back(first_seed);
  is_seed[first_seed] = 1;

  std::vector<double> min_d2(n, std::numeric_limits<double>::max());
  for (uint32_t s_idx = 1; s_idx < seeds_cnt; ++s_idx) {
    const float* last_c = cents.data() + static_cast<size_t>(seeds.back()) * dim;
    uint32_t next_seed = kMissingId;
    double max_min_d2 = -1.0;
    for (uint32_t u = 0; u < n; ++u) {
      if (is_seed[u]) continue;
      const double d2 = sq_l2_ff(cents.data() + static_cast<size_t>(u) * dim, last_c, dim);
      if (d2 < min_d2[u]) {
        min_d2[u] = d2;
      }
      if (min_d2[u] > max_min_d2) {
        max_min_d2 = min_d2[u];
        next_seed = u;
      }
    }
    if (next_seed == kMissingId) break;
    seeds.push_back(next_seed);
    is_seed[next_seed] = 1;
  }

  std::vector<uint32_t> part(n, kMissingId);
  std::vector<uint32_t> pwgt(k_parts, 0u);
  std::vector<double> part_vsum(static_cast<size_t>(k_parts) * dim, 0.0);
  std::vector<double> part_cent(static_cast<size_t>(k_parts) * dim, 0.0);

  struct PQItem {
    double aff;
    uint32_t u;
    uint32_t p;
    bool operator<(const PQItem& o) const {
      if (aff != o.aff) return aff < o.aff;
      if (u != o.u) return u > o.u;
      return p > o.p;
    }
  };
  std::priority_queue<PQItem> pq;

  auto push_neighbors = [&](uint32_t u, uint32_t p) {
    for (uint64_t idx = g.xadj[u]; idx < g.xadj[u + 1]; ++idx) {
      const uint32_t nb = g.adjncy[idx];
      if (part[nb] != kMissingId) continue;
      if (pwgt[p] + g.vwgt[nb] > max_part_size) continue;
      uint64_t w_sum = 0;
      for (uint64_t j = g.xadj[nb]; j < g.xadj[nb + 1]; ++j) {
        if (part[g.adjncy[j]] == p) {
          w_sum += g.adjwgt[j];
        }
      }
      const double d2 = sq_l2_fd(
          cents.data() + static_cast<size_t>(nb) * dim,
          part_cent.data() + static_cast<size_t>(p) * dim,
          dim);
      const double aff = static_cast<double>(w_sum) / (1.0 + d2 / d2_bar);
      pq.push({aff, nb, p});
    }
  };

  auto assign_node = [&](uint32_t u, uint32_t p) {
    part[u] = p;
    pwgt[p] += g.vwgt[u];
    double* psum = part_vsum.data() + static_cast<size_t>(p) * dim;
    add_node_to_vsum(g, u, psum);
    update_part_centroid(psum, pwgt[p], dim, part_cent.data() + static_cast<size_t>(p) * dim);
    push_neighbors(u, p);
  };

  for (uint32_t p = 0; p < static_cast<uint32_t>(seeds.size()); ++p) {
    assign_node(seeds[p], p);
  }

  auto drain_pq = [&]() {
    while (!pq.empty()) {
      const PQItem item = pq.top();
      pq.pop();
      if (part[item.u] != kMissingId) continue;
      if (pwgt[item.p] + g.vwgt[item.u] > max_part_size) continue;
      assign_node(item.u, item.p);
    }
  };

  // Step 3.2: Simultaneous priority-queue contiguous region growing
  drain_pq();

  // Fallback for any leftover unassigned supernodes (disconnected components or
  // nodes blocked by capacity on adjacent partitions):
  // nearest partition centroid in L2^2 with capacity (or lightest if all full),
  // then re-drain PQ so connected components stay grouped together.
  for (uint32_t u = 0; u < n; ++u) {
    if (part[u] != kMissingId) continue;
    const uint32_t wu = g.vwgt[u];
    const float* cu = cents.data() + static_cast<size_t>(u) * dim;

    // Check graph-adjacent partitions with capacity first
    uint32_t best_p = kMissingId;
    double best_aff = -1.0;
    for (uint64_t idx = g.xadj[u]; idx < g.xadj[u + 1]; ++idx) {
      const uint32_t pv = part[g.adjncy[idx]];
      if (pv == kMissingId || pwgt[pv] + wu > max_part_size) continue;
      const double d2 = sq_l2_fd(cu, part_cent.data() + static_cast<size_t>(pv) * dim, dim);
      const double aff = static_cast<double>(g.adjwgt[idx]) / (1.0 + d2 / d2_bar);
      if (aff > best_aff) {
        best_aff = aff;
        best_p = pv;
      }
    }

    if (best_p == kMissingId) {
      best_p = find_nearest_centroid_part(
          cu, dim, wu, kMissingId, k_parts, max_part_size, pwgt, part_cent);
    }

    if (best_p == kMissingId) {
      uint32_t min_w = std::numeric_limits<uint32_t>::max();
      for (uint32_t p = 0; p < k_parts; ++p) {
        if (pwgt[p] < min_w) {
          min_w = pwgt[p];
          best_p = p;
        }
      }
    }

    assign_node(u, best_p);
    drain_pq();
  }

  return part;
}

void init_partition_stats(const GraphLevel& g,
                          const std::vector<uint32_t>& part,
                          uint32_t k_parts,
                          std::vector<uint32_t>& pwgt,
                          std::vector<double>& part_vsum,
                          std::vector<double>& part_cent) {
  const uint32_t dim = g.dim;
  pwgt.assign(k_parts, 0u);
  part_vsum.assign(static_cast<size_t>(k_parts) * dim, 0.0);
  part_cent.assign(static_cast<size_t>(k_parts) * dim, 0.0);
  for (uint32_t u = 0; u < g.n; ++u) {
    const uint32_t p = part[u];
    pwgt[p] += g.vwgt[u];
    add_node_to_vsum(g, u, part_vsum.data() + static_cast<size_t>(p) * dim);
  }
  for (uint32_t p = 0; p < k_parts; ++p) {
    update_part_centroid(part_vsum.data() + static_cast<size_t>(p) * dim,
                         pwgt[p],
                         dim,
                         part_cent.data() + static_cast<size_t>(p) * dim);
  }
}

void move_node_update_stats(const GraphLevel& g,
                            uint32_t u,
                            uint32_t from_p,
                            uint32_t to_p,
                            std::vector<uint32_t>& part,
                            std::vector<uint32_t>& pwgt,
                            std::vector<double>& part_vsum,
                            std::vector<double>& part_cent) {
  const uint32_t dim = g.dim;
  const uint32_t wu = g.vwgt[u];
  part[u] = to_p;
  pwgt[from_p] -= wu;
  pwgt[to_p] += wu;

  double* from_sum = part_vsum.data() + static_cast<size_t>(from_p) * dim;
  double* to_sum = part_vsum.data() + static_cast<size_t>(to_p) * dim;
  sub_node_from_vsum(g, u, from_sum);
  add_node_to_vsum(g, u, to_sum);
  update_part_centroid(from_sum, pwgt[from_p], dim, part_cent.data() + static_cast<size_t>(from_p) * dim);
  update_part_centroid(to_sum, pwgt[to_p], dim, part_cent.data() + static_cast<size_t>(to_p) * dim);
}

void refine_hybrid(const GraphLevel& g,
                   std::vector<uint32_t>& part,
                   uint32_t k_parts,
                   uint32_t min_part_size,
                   uint32_t max_part_size,
                   double d2_bar,
                   double alpha,
                   int n_sweeps,
                   std::mt19937& rng) {
  const uint32_t n = g.n;
  const uint32_t dim = g.dim;
  const std::vector<float> cents = compute_level_centroids(g);

  std::vector<uint32_t> pwgt;
  std::vector<double> part_vsum;
  std::vector<double> part_cent;
  init_partition_stats(g, part, k_parts, pwgt, part_vsum, part_cent);

  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::vector<uint32_t> pscore(k_parts, 0u);
  std::vector<uint32_t> touched;

  for (int sweep = 0; sweep < n_sweeps; ++sweep) {
    std::shuffle(order.begin(), order.end(), rng);
    size_t moves = 0;
    for (uint32_t u : order) {
      const uint32_t pu = part[u];
      const uint32_t wu = g.vwgt[u];
      const bool pu_over = (pwgt[pu] > max_part_size);
      if (!pu_over && pwgt[pu] < min_part_size + wu) {
        continue;
      }

      touched.clear();
      uint32_t stay_w = 0;
      for (uint64_t idx = g.xadj[u]; idx < g.xadj[u + 1]; ++idx) {
        const uint32_t pv = part[g.adjncy[idx]];
        const uint32_t ew = g.adjwgt[idx];
        if (pv == pu) {
          stay_w += ew;
        } else {
          if (pscore[pv] == 0u) touched.push_back(pv);
          pscore[pv] += ew;
        }
      }

      if (touched.empty()) continue;

      const float* cu = cents.data() + static_cast<size_t>(u) * dim;
      const double d2_pu = sq_l2_fd(cu, part_cent.data() + static_cast<size_t>(pu) * dim, dim);

      uint32_t best_p = pu;
      double best_gain = 1e-9;

      for (uint32_t pv : touched) {
        if (pwgt[pv] + wu <= max_part_size) {
          const double d2_pv = sq_l2_fd(cu, part_cent.data() + static_cast<size_t>(pv) * dim, dim);
          const double edge_diff = static_cast<double>(pscore[pv]) - static_cast<double>(stay_w);
          const double geom_diff = alpha * (d2_pu - d2_pv) / d2_bar;
          const double gain = edge_diff + geom_diff;
          if (pu_over) {
            if (best_p == pu || gain > best_gain) {
              best_gain = gain;
              best_p = pv;
            }
          } else if (gain > best_gain) {
            best_gain = gain;
            best_p = pv;
          }
        }
        pscore[pv] = 0u;
      }

      if (best_p != pu) {
        move_node_update_stats(g, u, pu, best_p, part, pwgt, part_vsum, part_cent);
        ++moves;
      }
    }
    if (moves == 0) break;
  }
}

void repair_disconnected_islands(const GraphLevel& g0,
                                 std::vector<uint32_t>& part,
                                 uint32_t k_parts,
                                 uint32_t max_part_size) {
  const uint32_t n = g0.n;
  const uint32_t dim = g0.dim;

  std::vector<uint32_t> pwgt;
  std::vector<double> part_vsum;
  std::vector<double> part_cent;
  init_partition_stats(g0, part, k_parts, pwgt, part_vsum, part_cent);

  std::vector<uint8_t> visited(n, 0);
  std::vector<uint32_t> bfs_q;

  for (int pass = 0; pass < 2; ++pass) {
    std::fill(visited.begin(), visited.end(), 0);
    std::vector<std::vector<uint32_t>> part_nodes(k_parts);
    for (uint32_t u = 0; u < n; ++u) {
      part_nodes[part[u]].push_back(u);
    }

    size_t moved_in_pass = 0;
    for (uint32_t p = 0; p < k_parts; ++p) {
      if (part_nodes[p].empty()) continue;

      std::vector<std::vector<uint32_t>> comps;
      for (uint32_t start : part_nodes[p]) {
        if (visited[start] || part[start] != p) continue;
        visited[start] = 1;
        bfs_q.clear();
        bfs_q.push_back(start);
        size_t head = 0;
        while (head < bfs_q.size()) {
          const uint32_t u = bfs_q[head++];
          for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
            const uint32_t v = g0.adjncy[idx];
            if (!visited[v] && part[v] == p) {
              visited[v] = 1;
              bfs_q.push_back(v);
            }
          }
        }
        comps.push_back(std::move(bfs_q));
        bfs_q.clear();
      }

      if (comps.size() <= 1) continue;

      size_t largest_idx = 0;
      for (size_t i = 1; i < comps.size(); ++i) {
        if (comps[i].size() > comps[largest_idx].size()) {
          largest_idx = i;
        }
      }

      for (size_t i = 0; i < comps.size(); ++i) {
        if (i == largest_idx) continue;
        std::vector<uint32_t>& island = comps[i];
        std::vector<uint8_t> remaining(island.size(), 1);
        size_t rem_cnt = island.size();

        // Wave-peel nodes from the island that touch graph-adjacent partitions with capacity
        while (rem_cnt > 0) {
          bool any_moved = false;
          for (size_t k = 0; k < island.size(); ++k) {
            if (!remaining[k]) continue;
            const uint32_t u = island[k];
            uint32_t best_q = kMissingId;
            uint32_t best_ew = 0;
            for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
              const uint32_t q = part[g0.adjncy[idx]];
              if (q != p && pwgt[q] + 1u <= max_part_size && g0.adjwgt[idx] > best_ew) {
                best_ew = g0.adjwgt[idx];
                best_q = q;
              }
            }
            if (best_q != kMissingId) {
              move_node_update_stats(g0, u, p, best_q, part, pwgt, part_vsum, part_cent);
              remaining[k] = 0;
              --rem_cnt;
              ++moved_in_pass;
              any_moved = true;
            }
          }
          if (!any_moved) break;
        }

        // Fallback for isolated island nodes: nearest-centroid partition with capacity
        if (rem_cnt > 0) {
          for (size_t k = 0; k < island.size(); ++k) {
            if (!remaining[k]) continue;
            const uint32_t u = island[k];
            const float* cu = g0.base_vecs_ptr + static_cast<size_t>(u) * dim;
            const uint32_t best_q = find_nearest_centroid_part(
                cu, dim, 1u, p, k_parts, max_part_size, pwgt, part_cent);
            if (best_q != kMissingId) {
              move_node_update_stats(g0, u, p, best_q, part, pwgt, part_vsum, part_cent);
              remaining[k] = 0;
              --rem_cnt;
              ++moved_in_pass;
            }
          }
        }
      }
    }
    if (moved_in_pass == 0) break;
  }
}

void enforce_overflow_safety(const GraphLevel& g0,
                             std::vector<uint32_t>& part,
                             uint32_t k_parts,
                             uint32_t max_part_size,
                             double d2_bar,
                             double alpha,
                             std::mt19937& rng) {
  const uint32_t n = g0.n;
  const uint32_t dim = g0.dim;

  std::vector<uint32_t> pwgt;
  std::vector<double> part_vsum;
  std::vector<double> part_cent;
  init_partition_stats(g0, part, k_parts, pwgt, part_vsum, part_cent);

  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin(), order.end(), rng);

  for (int pass = 0; pass < 8; ++pass) {
    bool any_over = false;
    for (uint32_t p = 0; p < k_parts; ++p) {
      if (pwgt[p] > max_part_size) {
        any_over = true;
        break;
      }
    }
    if (!any_over) break;

    // Pass A: Move boundary nodes of overloaded partitions to graph-adjacent under-capacity partitions
    size_t moved = 0;
    for (uint32_t u : order) {
      const uint32_t pu = part[u];
      if (pwgt[pu] <= max_part_size) continue;

      const float* xu = g0.base_vecs_ptr + static_cast<size_t>(u) * dim;
      const double d2_pu = sq_l2_fd(xu, part_cent.data() + static_cast<size_t>(pu) * dim, dim);
      uint32_t stay_w = 0;
      for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
        if (part[g0.adjncy[idx]] == pu) stay_w += g0.adjwgt[idx];
      }

      uint32_t best_q = kMissingId;
      double best_score = -std::numeric_limits<double>::max();
      for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
        const uint32_t q = part[g0.adjncy[idx]];
        if (q == pu || pwgt[q] + 1u > max_part_size) continue;
        const double d2_q = sq_l2_fd(xu, part_cent.data() + static_cast<size_t>(q) * dim, dim);
        const double score =
            (static_cast<double>(g0.adjwgt[idx]) - static_cast<double>(stay_w)) +
            alpha * (d2_pu - d2_q) / d2_bar;
        if (score > best_score) {
          best_score = score;
          best_q = q;
        }
      }
      if (best_q != kMissingId) {
        move_node_update_stats(g0, u, pu, best_q, part, pwgt, part_vsum, part_cent);
        ++moved;
      }
    }

    // Pass B: If any partition is still overloaded, move nodes to nearest-centroid under-capacity partition
    if (moved == 0) {
      for (uint32_t u : order) {
        const uint32_t pu = part[u];
        if (pwgt[pu] <= max_part_size) continue;
        const float* xu = g0.base_vecs_ptr + static_cast<size_t>(u) * dim;
        const uint32_t best_q = find_nearest_centroid_part(
            xu, dim, 1u, pu, k_parts, max_part_size, pwgt, part_cent);
        if (best_q != kMissingId) {
          move_node_update_stats(g0, u, pu, best_q, part, pwgt, part_vsum, part_cent);
          ++moved;
        }
      }
      if (moved == 0) break;
    }
  }
}

std::pair<uint32_t, uint32_t> count_connected_partitions(const GraphLevel& g0,
                                                       const std::vector<uint32_t>& part,
                                                       uint32_t k_parts) {
  const uint32_t n = g0.n;
  std::vector<std::vector<uint32_t>> part_nodes(k_parts);
  for (uint32_t u = 0; u < n; ++u) {
    part_nodes[part[u]].push_back(u);
  }
  std::vector<uint8_t> visited(n, 0);
  std::vector<uint32_t> q;
  uint32_t connected = 0;
  uint32_t total_comps = 0;

  for (uint32_t p = 0; p < k_parts; ++p) {
    if (part_nodes[p].empty()) continue;
    uint32_t num_comps = 0;
    for (uint32_t start : part_nodes[p]) {
      if (visited[start]) continue;
      ++num_comps;
      visited[start] = 1;
      q.clear();
      q.push_back(start);
      size_t head = 0;
      while (head < q.size()) {
        const uint32_t u = q[head++];
        for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
          const uint32_t v = g0.adjncy[idx];
          if (!visited[v] && part[v] == p) {
            visited[v] = 1;
            q.push_back(v);
          }
        }
      }
    }
    total_comps += num_comps;
    if (num_comps == 1) {
      ++connected;
    }
  }
  return {connected, total_comps};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 8) {
    std::cerr << "Usage: " << argv[0]
              << " <graph_u32_bin> <base_fbin> <rows> <degree> <k_parts> <max_part_size> <out_labels_u32> [seed]\n";
    return 1;
  }

  const std::string graph_path = argv[1];
  const std::string base_fbin_path = argv[2];
  const uint32_t rows = static_cast<uint32_t>(std::stoul(argv[3]));
  const uint32_t deg = static_cast<uint32_t>(std::stoul(argv[4]));
  const uint32_t k_parts = static_cast<uint32_t>(std::stoul(argv[5]));
  const uint32_t max_part_size = static_cast<uint32_t>(std::stoul(argv[6]));
  const std::string out_path = argv[7];
  const uint32_t seed = (argc >= 9) ? static_cast<uint32_t>(std::stoul(argv[8])) : 42u;

  if (rows == 0u || deg == 0u || k_parts == 0u || max_part_size == 0u) {
    std::cerr << "Error: rows, degree, k_parts, and max_part_size must all be > 0.\n";
    return 1;
  }

  uint32_t dim = 0;
  const std::vector<float> base_vecs = load_base_fbin(base_fbin_path, rows, dim);
  const std::vector<uint32_t> raw_graph = load_raw_graph(graph_path, rows, deg);

  std::mt19937 rng(seed);
  double d2_bar = 1.0;
  std::vector<GraphLevel> levels;
  levels.push_back(build_closeness_weighted_graph(raw_graph, base_vecs, rows, deg, dim, d2_bar));

  const uint32_t target_size = (rows + k_parts - 1u) / k_parts;
  const uint32_t min_part_size = (target_size * 70u) / 100u;
  const uint32_t coarse_stop = std::max(k_parts * 16u, 2048u);
  const uint32_t max_super_wgt = std::max(2u, target_size / 2u);
  constexpr double kHybridAlpha = 250.0;

  while (levels.back().n > coarse_stop && levels.size() < 16) {
    const uint32_t prev_n = levels.back().n;
    GraphLevel next = coarsen_heavy_edge(levels.back(), max_super_wgt, d2_bar, rng);
    if (next.n >= static_cast<uint32_t>(prev_n * 0.90)) {
      levels.push_back(std::move(next));
      break;
    }
    levels.push_back(std::move(next));
  }

  std::vector<uint32_t> part = initial_connected_partition(levels.back(), k_parts, max_part_size, d2_bar);
  refine_hybrid(levels.back(), part, k_parts, min_part_size, max_part_size, d2_bar, kHybridAlpha, 8, rng);

  for (int lvl = static_cast<int>(levels.size()) - 2; lvl >= 0; --lvl) {
    const GraphLevel& fine = levels[static_cast<size_t>(lvl)];
    std::vector<uint32_t> fine_part(fine.n);
    for (uint32_t u = 0; u < fine.n; ++u) {
      fine_part[u] = part[fine.cmap[u]];
    }
    part = std::move(fine_part);
    const int sweeps = (lvl == 0) ? 6 : 4;
    refine_hybrid(fine, part, k_parts, min_part_size, max_part_size, d2_bar, kHybridAlpha, sweeps, rng);
  }

  repair_disconnected_islands(levels[0], part, k_parts, max_part_size);
  enforce_overflow_safety(levels[0], part, k_parts, max_part_size, d2_bar, kHybridAlpha, rng);

  // Diagnostics
  std::vector<uint32_t> pwgt(k_parts, 0u);
  for (uint32_t p : part) pwgt[p]++;
  uint32_t min_sz = rows;
  uint32_t max_sz = 0;
  for (uint32_t p = 0; p < k_parts; ++p) {
    min_sz = std::min(min_sz, pwgt[p]);
    max_sz = std::max(max_sz, pwgt[p]);
  }

  uint64_t total_raw_edges = 0;
  uint64_t same_raw_edges = 0;
  for (uint32_t u = 0; u < rows; ++u) {
    const size_t base = static_cast<size_t>(u) * deg;
    for (uint32_t j = 0; j < deg; ++j) {
      const uint32_t v = raw_graph[base + j];
      if (v != kMissingId && v < rows && v != u) {
        ++total_raw_edges;
        if (part[u] == part[v]) ++same_raw_edges;
      }
    }
  }
  const double unweighted_pct =
      total_raw_edges > 0 ? (100.0 * static_cast<double>(same_raw_edges) / total_raw_edges) : 0.0;

  uint64_t total_w = 0;
  uint64_t intra_w = 0;
  const GraphLevel& g0 = levels[0];
  for (uint32_t u = 0; u < rows; ++u) {
    for (uint64_t idx = g0.xadj[u]; idx < g0.xadj[u + 1]; ++idx) {
      total_w += g0.adjwgt[idx];
      if (part[u] == part[g0.adjncy[idx]]) intra_w += g0.adjwgt[idx];
    }
  }
  const double weighted_pct = total_w > 0 ? (100.0 * static_cast<double>(intra_w) / total_w) : 0.0;
  const auto [connected_parts, total_components] = count_connected_partitions(g0, part, k_parts);

  std::cout << "[partition_cagra_graph] levels=" << levels.size()
            << " coarsest_n=" << levels.back().n
            << " part_size_min=" << min_sz
            << " part_size_max=" << max_sz
            << " unweighted_same_part_pct=" << unweighted_pct << "%"
            << " weighted_intra_pct=" << weighted_pct << "%"
            << " connected_parts=" << connected_parts << "/" << k_parts
            << " total_components=" << total_components << "\n";

  std::ofstream ofs(out_path, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("Failed to open output labels file: " + out_path);
  }
  ofs.write(reinterpret_cast<const char*>(part.data()),
            static_cast<std::streamsize>(part.size() * sizeof(uint32_t)));
  if (!ofs) {
    throw std::runtime_error("Failed to write output labels file: " + out_path);
  }
  return 0;
}
