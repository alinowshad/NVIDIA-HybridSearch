// Fast OpenMP 1-hop & deduplicated 2-hop per-tag graph reachability scorer for CAGRA v6 graphs.
//
// Usage:
//   compute_hub_scores <graph_u32_bin> <spmat_bin> <rows> <degree> <out_deg1_u16> <out_reach2_u16>
//
// For each row u in [0, rows) and each tag t present on u in `spmat_bin` (CSR format):
//   Actually, since base.spmat has nnz entries (u, t), we output two flat uint16 arrays of length
//   `nnz` aligned 1-to-1 with `col_ids` of `base.spmat`!
//   - deg1_nnz[idx]   = number of 1-hop neighbors v of u that have tag t
//   - reach2_nnz[idx] = number of DISTINCT nodes w != u reachable in 1 or 2 hops from u that have tag t

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr uint32_t kMissingId = 0xFFFFFFFFu;
constexpr int kMaxTags = 64;

inline bool node_has_tag(uint64_t mask, int t) {
  return (t >= 0 && t < kMaxTags) ? ((mask >> t) & 1ULL) != 0ULL : false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::cerr << "Usage: " << argv[0]
              << " <graph_u32_bin> <base_spmat> <rows> <degree> <out_deg1_u16> <out_reach2_u16>\n";
    return 1;
  }
  const std::string graph_path = argv[1];
  const std::string spmat_path = argv[2];
  const uint32_t rows = static_cast<uint32_t>(std::stoul(argv[3]));
  const uint32_t deg = static_cast<uint32_t>(std::stoul(argv[4]));
  const std::string out_deg1 = argv[5];
  const std::string out_reach2 = argv[6];

  // 1. Read raw CAGRA graph [rows * deg]
  std::vector<uint32_t> graph(static_cast<size_t>(rows) * deg);
  {
    std::ifstream ifs(graph_path, std::ios::binary);
    if (!ifs || !ifs.read(reinterpret_cast<char*>(graph.data()),
                          static_cast<std::streamsize>(graph.size() * sizeof(uint32_t)))) {
      throw std::runtime_error("Failed to read graph binary: " + graph_path);
    }
  }

  // 2. Read CSR base.spmat: int64 nrow, int64 ncol, int64 nnz, int64 indptr[nrow+1], int32 indices[nnz]
  int64_t s_rows = 0, s_cols = 0, nnz = 0;
  std::vector<int64_t> indptr;
  std::vector<int32_t> indices;
  {
    std::ifstream ifs(spmat_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open spmat: " + spmat_path);
    ifs.read(reinterpret_cast<char*>(&s_rows), sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(&s_cols), sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(&nnz), sizeof(int64_t));
    if (static_cast<uint32_t>(s_rows) != rows || s_cols > kMaxTags) {
      throw std::runtime_error("Unexpected spmat shape in compute_hub_scores");
    }
    indptr.resize(static_cast<size_t>(rows) + 1);
    indices.resize(static_cast<size_t>(nnz));
    ifs.read(reinterpret_cast<char*>(indptr.data()),
             static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(indices.data()),
             static_cast<std::streamsize>(indices.size() * sizeof(int32_t)));
  }

  // Build 64-bit tag bitmask per node for O(1) tag membership test
  std::vector<uint64_t> tag_mask(rows, 0ULL);
  for (uint32_t u = 0; u < rows; ++u) {
    uint64_t m = 0ULL;
    for (int64_t p = indptr[u]; p < indptr[u + 1]; ++p) {
      const int t = indices[static_cast<size_t>(p)];
      if (t >= 0 && t < kMaxTags) m |= (1ULL << t);
    }
    tag_mask[u] = m;
  }

  std::vector<uint16_t> deg1_out(static_cast<size_t>(nnz), 0u);
  std::vector<uint16_t> reach2_out(static_cast<size_t>(nnz), 0u);

#pragma omp parallel
  {
    std::vector<uint32_t> cand;
    cand.reserve(deg * (deg + 1));

#pragma omp for schedule(static, 256)
    for (uint32_t u = 0; u < rows; ++u) {
      const int64_t p_start = indptr[u];
      const int64_t p_end = indptr[u + 1];
      if (p_start >= p_end) continue;

      // Gather all 1-hop and 2-hop candidate IDs once for node u
      cand.clear();
      const size_t u_base = static_cast<size_t>(u) * deg;
      for (uint32_t j = 0; j < deg; ++j) {
        const uint32_t v = graph[u_base + j];
        if (v == kMissingId || v >= rows || v == u) continue;
        cand.push_back(v);
        const size_t v_base = static_cast<size_t>(v) * deg;
        for (uint32_t k = 0; k < deg; ++k) {
          const uint32_t w = graph[v_base + k];
          if (w != kMissingId && w < rows && w != u) {
            cand.push_back(w);
          }
        }
      }
      std::sort(cand.begin(), cand.end());
      cand.erase(std::unique(cand.begin(), cand.end()), cand.end());

      for (int64_t p = p_start; p < p_end; ++p) {
        const int t = indices[static_cast<size_t>(p)];
        uint32_t d1 = 0;
        for (uint32_t j = 0; j < deg; ++j) {
          const uint32_t v = graph[u_base + j];
          if (v != kMissingId && v < rows && v != u && node_has_tag(tag_mask[v], t)) {
            ++d1;
          }
        }
        uint32_t r2 = 0;
        for (uint32_t w : cand) {
          if (node_has_tag(tag_mask[w], t)) {
            ++r2;
          }
        }
        deg1_out[static_cast<size_t>(p)] = static_cast<uint16_t>(std::min<uint32_t>(d1, 65535u));
        reach2_out[static_cast<size_t>(p)] = static_cast<uint16_t>(std::min<uint32_t>(r2, 65535u));
      }
    }
  }

  {
    std::ofstream ofs1(out_deg1, std::ios::binary);
    std::ofstream ofs2(out_reach2, std::ios::binary);
    if (!ofs1 || !ofs2) throw std::runtime_error("Failed to open hub score output files");
    ofs1.write(reinterpret_cast<const char*>(deg1_out.data()),
               static_cast<std::streamsize>(deg1_out.size() * sizeof(uint16_t)));
    ofs2.write(reinterpret_cast<const char*>(reach2_out.data()),
               static_cast<std::streamsize>(reach2_out.size() * sizeof(uint16_t)));
  }
  return 0;
}
