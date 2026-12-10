#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "bridge_empty_rows.cuh"

namespace navix_generic {
// Raw graph IDs are required, before packed predicate signatures are added.
// Keeping the first reverse slot is conservative when a row contains duplicates.
inline std::vector<uint8_t> build_bridge_return_slots(
    const std::vector<uint32_t>& graph, uint32_t rows) {
  if (rows == 0u || graph.size() != static_cast<size_t>(rows) * 32u) {
    throw std::runtime_error("Return slots require a degree-32 graph");
  }
  std::vector<uint8_t> result(graph.size(), 255u);
  for (uint32_t parent = 0u; parent < rows; ++parent) {
    for (uint32_t edge = 0u; edge < 32u; ++edge) {
      const uint32_t bridge = graph[static_cast<size_t>(parent) * 32u + edge];
      if (bridge >= rows) continue;
      for (uint32_t reverse = 0u; reverse < 32u; ++reverse) {
        if (graph[static_cast<size_t>(bridge) * 32u + reverse] == parent) {
          result[static_cast<size_t>(parent) * 32u + edge] = static_cast<uint8_t>(reverse);
          break;
        }
      }
    }
  }
  return result;
}

struct HostBridgeEmptyRows {
  std::vector<uint32_t> valid_slots;
  std::vector<NumericBounds<float>> numeric_bounds;
  uint32_t numeric_columns{0u};
};
inline HostBridgeEmptyRows build_bridge_empty_rows(
    const std::vector<uint32_t>& graph, uint32_t rows,
    const std::vector<float>& columns, uint32_t num_columns, uint64_t budget) {
  HostBridgeEmptyRows output;
  const uint64_t valid_bytes = static_cast<uint64_t>(rows) * 4u;
  if (budget < valid_bytes) return output;
  output.valid_slots.assign(rows, 0u);
  output.numeric_columns = static_cast<uint32_t>(std::min<uint64_t>(
      num_columns, (budget - valid_bytes) / (static_cast<uint64_t>(rows) * sizeof(NumericBounds<float>))));
  const uint32_t count = output.numeric_columns;
  output.numeric_bounds.assign(static_cast<size_t>(rows) * count,
      {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()});
  for (uint32_t row = 0u; row < rows; ++row) {
    for (uint32_t slot = 0u; slot < 32u; ++slot) {
      const uint32_t id = graph[static_cast<size_t>(row) * 32u + slot];
      if (id >= rows) continue;
      output.valid_slots[row] |= 1u << slot;
      for (uint32_t col = 0u; col < count; ++col) {
        const float value = columns[static_cast<size_t>(col) * rows + id];
        if (std::isnan(value)) continue;
        auto& bounds = output.numeric_bounds[static_cast<size_t>(row) * count + col];
        bounds.lo = std::min(bounds.lo, value);
        bounds.hi = std::max(bounds.hi, value);
      }
    }
  }
  return output;
}
} // namespace navix_generic
