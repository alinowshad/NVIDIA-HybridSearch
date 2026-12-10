#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace navix_generic {

struct HostBridgePositionMasks {
  std::vector<uint32_t> words;
  std::vector<uint32_t> attribute_slots;
  uint32_t num_slots{0u};
};

// Consume raw, unannotated graph IDs. Frequency selection is independent of
// query logs. Duplicate CSR tags are harmless because construction uses OR.
template <typename Offsets, typename Attributes>
HostBridgePositionMasks build_bridge_position_masks(
    const Offsets& indptr, const Attributes& attributes, uint32_t num_attrs,
    uint32_t rows, const std::vector<uint32_t>& graph, uint64_t byte_budget,
    bool attribute_major = false) {
  HostBridgePositionMasks output;
  if (rows == 0u || graph.size() != static_cast<size_t>(rows) * 32u) {
    throw std::runtime_error("Bridge position masks require a degree-32 graph");
  }
  const uint64_t map_bytes = static_cast<uint64_t>(num_attrs) * sizeof(uint32_t);
  if (byte_budget < map_bytes) return output;
  const uint64_t available_slots = (byte_budget - map_bytes) / (sizeof(uint32_t) * rows);
  const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(num_attrs, available_slots));
  if (count == 0u) return output;
  std::vector<uint64_t> frequency(num_attrs, 0u);
  for (const auto attr : attributes) ++frequency.at(static_cast<size_t>(attr));
  std::vector<uint32_t> selected(num_attrs);
  std::iota(selected.begin(), selected.end(), 0u);
  std::partial_sort(selected.begin(), selected.begin() + count, selected.end(),
      [&](uint32_t a, uint32_t b) {
        return frequency[a] != frequency[b] ? frequency[a] > frequency[b] : a < b;
      });
  selected.resize(count);
  std::sort(selected.begin(), selected.end());
  output.attribute_slots.assign(num_attrs, 0xffffffffu);
  for (uint32_t i = 0u; i < count; ++i) output.attribute_slots[selected[i]] = i;
  output.num_slots = count;
  output.words.assign(static_cast<size_t>(rows) * count, 0u);
  for (uint32_t row = 0u; row < rows; ++row) {
    uint32_t* words = output.words.data() + (attribute_major ? row : static_cast<size_t>(row) * count);
    const uint32_t attribute_stride = attribute_major ? rows : 1u;
    for (uint32_t edge = 0u; edge < 32u; ++edge) {
      const uint32_t neighbor = graph[static_cast<size_t>(row) * 32u + edge];
      if (neighbor >= rows) continue;
      for (auto pos = indptr[neighbor]; pos < indptr[neighbor + 1u]; ++pos) {
        const uint32_t slot = output.attribute_slots[attributes[pos]];
        if (slot != 0xffffffffu) words[static_cast<size_t>(slot) * attribute_stride] |= 1u << edge;
      }
    }
  }
  return output;
}

}  // namespace navix_generic
