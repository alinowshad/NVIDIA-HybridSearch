#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr uint32_t kInvalid = 0xFFFFFFFFu;

template <typename T>
std::vector<T> read_raw(const std::string& path, size_t count)
{
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open input: " + path);
  std::vector<T> values(count);
  if (!file.read(reinterpret_cast<char*>(values.data()),
                 static_cast<std::streamsize>(count * sizeof(T)))) {
    throw std::runtime_error("short read: " + path);
  }
  return values;
}

template <typename T>
void write_raw(const std::string& path, const std::vector<T>& values)
{
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open output: " + path);
  file.write(reinterpret_cast<const char*>(values.data()),
             static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!file) throw std::runtime_error("failed writing: " + path);
}

uint32_t pair_index(uint32_t left, uint32_t right, uint32_t n_attrs)
{
  if (left > right) std::swap(left, right);
  return left * (2u * n_attrs - left - 1u) / 2u + (right - left - 1u);
}

void add_signature(uint64_t signature,
                   uint64_t& covered_tags,
                   std::array<uint64_t, 32>& covered_pairs,
                   uint32_t n_attrs)
{
  covered_tags |= signature;
  std::array<uint32_t, 64> tags{};
  uint32_t count = 0;
  while (signature != 0) {
    const uint32_t tag = static_cast<uint32_t>(__builtin_ctzll(signature));
    tags[count++] = tag;
    signature &= signature - 1;
  }
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t j = i + 1; j < count; ++j) {
      const uint32_t index = pair_index(tags[i], tags[j], n_attrs);
      covered_pairs[index >> 6u] |= uint64_t{1} << (index & 63u);
    }
  }
}

uint32_t marginal_pair_count(uint64_t signature,
                             const std::array<uint64_t, 32>& covered_pairs,
                             uint32_t n_attrs)
{
  std::array<uint32_t, 64> tags{};
  uint32_t count = 0;
  while (signature != 0) {
    const uint32_t tag = static_cast<uint32_t>(__builtin_ctzll(signature));
    tags[count++] = tag;
    signature &= signature - 1;
  }
  uint32_t novel = 0;
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t j = i + 1; j < count; ++j) {
      const uint32_t index = pair_index(tags[i], tags[j], n_attrs);
      novel += (covered_pairs[index >> 6u] & (uint64_t{1} << (index & 63u))) == 0;
    }
  }
  return novel;
}

bool contains(const std::array<uint32_t, 64>& values, uint32_t count, uint32_t value)
{
  for (uint32_t i = 0; i < count; ++i) {
    if (values[i] == value) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc != 14) {
      std::cerr << "Usage: rewire_feature_graph rows degree attrs candidates replacements max_replacements distance_guard "
                   "graph.u32 candidates.u32 distances.f32 signatures.u64 replaced_edge_distances.f32 output.u32\n";
      return 2;
    }
    const uint32_t rows = static_cast<uint32_t>(std::stoul(argv[1]));
    const uint32_t degree = static_cast<uint32_t>(std::stoul(argv[2]));
    const uint32_t n_attrs = static_cast<uint32_t>(std::stoul(argv[3]));
    const uint32_t candidate_count = static_cast<uint32_t>(std::stoul(argv[4]));
    const uint32_t replacements = static_cast<uint32_t>(std::stoul(argv[5]));
    const uint32_t max_replacements = static_cast<uint32_t>(std::stoul(argv[6]));
    const bool distance_guard = std::stoul(argv[7]) != 0u;
    if (n_attrs == 0 || n_attrs > 64 || degree > 64 || candidate_count > 64 || replacements == 0 ||
        replacements >= degree || max_replacements < replacements || max_replacements >= degree ||
        n_attrs * (n_attrs - 1u) / 2u > 2016u) {
      throw std::runtime_error("unsupported dimensions or replacement count");
    }

    const auto graph = read_raw<uint32_t>(argv[8], static_cast<size_t>(rows) * degree);
    const auto candidates = read_raw<uint32_t>(argv[9], static_cast<size_t>(rows) * candidate_count);
    const auto distances = read_raw<float>(argv[10], static_cast<size_t>(rows) * candidate_count);
    const auto signatures = read_raw<uint64_t>(argv[11], rows);
    const auto replaced_edge_distances = read_raw<float>(argv[12], static_cast<size_t>(rows) * max_replacements);
    const std::string destination = argv[13];
    std::vector<uint32_t> rewired(graph.size(), kInvalid);
    uint64_t replaced_edges = 0;
    uint64_t rows_changed = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : replaced_edges, rows_changed) schedule(static)
#endif
    for (int64_t row_signed = 0; row_signed < static_cast<int64_t>(rows); ++row_signed) {
      const uint32_t row = static_cast<uint32_t>(row_signed);
      const size_t graph_offset = static_cast<size_t>(row) * degree;
      const size_t candidate_offset = static_cast<size_t>(row) * candidate_count;
      const uint32_t anchor_count = degree - replacements;
      std::array<uint32_t, 64> selected{};
      uint32_t selected_count = 0;
      uint64_t covered_tags = 0;
      std::array<uint64_t, 32> covered_pairs{};

      for (uint32_t i = 0; i < anchor_count; ++i) {
        const uint32_t id = graph[graph_offset + i];
        if (id == kInvalid || id >= rows || id == row || contains(selected, selected_count, id)) continue;
        selected[selected_count++] = id;
        add_signature(signatures[id], covered_tags, covered_pairs, n_attrs);
      }

      float distance_scale = 0.0f;
      uint32_t valid_distances = 0;
      for (uint32_t i = 0; i < candidate_count; ++i) {
        const uint32_t id = candidates[candidate_offset + i];
        const float distance = distances[candidate_offset + i];
        if (id < rows && id != row && std::isfinite(distance) && distance >= 0.0f) {
          distance_scale += distance;
          ++valid_distances;
        }
      }
      distance_scale = valid_distances ? distance_scale / valid_distances : 1.0f;
      if (distance_scale < 1e-8f) distance_scale = 1e-8f;

      for (uint32_t slot = 0; slot < replacements; ++slot) {
        uint32_t best_id = kInvalid;
        float best_score = -1.0f;
        float best_distance = std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < candidate_count; ++i) {
          const uint32_t id = candidates[candidate_offset + i];
          const float distance = distances[candidate_offset + i];
          const float replaced_distance = replaced_edge_distances[
              static_cast<size_t>(row) * max_replacements + max_replacements - replacements + slot];
          if (id >= rows || id == row || !std::isfinite(distance) || distance < 0.0f ||
              (distance_guard && distance > replaced_distance) ||
              contains(selected, selected_count, id)) {
            continue;
          }
          const uint64_t signature = signatures[id];
          const uint32_t novel_tags = static_cast<uint32_t>(__builtin_popcountll(signature & ~covered_tags));
          const uint32_t novel_pairs = marginal_pair_count(signature, covered_pairs, n_attrs);
          const float gain = static_cast<float>(novel_tags + 2u * novel_pairs);
          const float score = gain > 0.0f ? gain / (1.0f + distance / distance_scale)
                                         : 1.0f / (1.0f + distance / distance_scale);
          if (score > best_score ||
              (score == best_score && (distance < best_distance ||
               (distance == best_distance && id < best_id)))) {
            best_id = id;
            best_score = score;
            best_distance = distance;
          }
        }

        if (best_id == kInvalid) {
          for (uint32_t i = 0; i < degree; ++i) {
            const uint32_t id = graph[graph_offset + i];
            if (id < rows && id != row && !contains(selected, selected_count, id)) {
              best_id = id;
              break;
            }
          }
        }
        if (best_id == kInvalid) break;
        selected[selected_count++] = best_id;
        add_signature(signatures[best_id], covered_tags, covered_pairs, n_attrs);
      }

      for (uint32_t i = 0; selected_count < degree && i < degree; ++i) {
        const uint32_t id = graph[graph_offset + i];
        if (id < rows && id != row && !contains(selected, selected_count, id)) selected[selected_count++] = id;
      }
      for (uint32_t i = 0; selected_count < degree && i < candidate_count; ++i) {
        const uint32_t id = candidates[candidate_offset + i];
        if (id < rows && id != row && !contains(selected, selected_count, id)) selected[selected_count++] = id;
      }

      const uint32_t written = std::min(selected_count, degree);
      for (uint32_t i = 0; i < written; ++i) rewired[graph_offset + i] = selected[i];
      for (uint32_t i = 0; i < anchor_count && i < degree; ++i) {
        if (rewired[graph_offset + i] != graph[graph_offset + i]) ++rows_changed;
      }
      for (uint32_t i = anchor_count; i < degree; ++i) {
        if (rewired[graph_offset + i] != graph[graph_offset + i]) ++replaced_edges;
      }
    }

    write_raw<uint32_t>(destination, rewired);
    std::cout << "rows=" << rows << " degree=" << degree << " replacements=" << replacements
              << " changed_tail_edges=" << replaced_edges << " prefix_changes=" << rows_changed << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
