#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "bridge_position_masks.cuh"
#include "build_bridge_position_masks.hpp"
#include "build_bridge_empty_rows.hpp"
#if NAVIX_BRIDGE_QUEUE_COMPACTION
#include "bridge_queue_compaction.cuh"
#endif

using navix_generic::QueryPredicateDesc;

void checked(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <class T> T* upload(const std::vector<T>& values) {
  T* pointer;
  checked(cudaMalloc(&pointer, std::max<size_t>(1u, values.size()) * sizeof(T)));
  if (!values.empty()) checked(cudaMemcpy(pointer, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return pointer;
}

__global__ void check_masks(const uint32_t* words, const uint32_t* attribute_slots,
    uint32_t stride, const uint32_t* graph, uint32_t rows, bool attribute_major,
    const QueryPredicateDesc* predicates, uint32_t count, uint32_t budget,
    const uint32_t* bitplanes, uint32_t words_per_attr, const float* numbers,
    uint32_t* masks, uint32_t* exact) {
  const uint32_t task = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
  if (task >= rows * count) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = task % rows;
  const auto& pred = predicates[task / rows];
  uint32_t slots[navix_generic::kMaxDnfClauses * navix_generic::kMaxClauseCats];
  for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
    for (uint32_t ai = 0u; ai < pred.clauses[ci].num_cat_attrs; ++ai) {
      slots[ci * navix_generic::kMaxClauseCats + ai] = attribute_slots[pred.clauses[ci].cat_attr_ids[ai]];
    }
  }
  const uint32_t mask = navix_generic::eval_bridge_position_mask_warp(
      words + (attribute_major ? row : static_cast<size_t>(row) * stride), slots, pred, budget,
      attribute_major ? rows : 1u);
  bool known_exact = true;
  for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
    if (pred.clauses[ci].num_range_clauses != 0u) known_exact = false;
    for (uint32_t ai = 0u; ai < pred.clauses[ci].num_cat_attrs; ++ai) {
      if (slots[ci * navix_generic::kMaxClauseCats + ai] == 0xffffffffu) known_exact = false;
    }
  }
  const uint32_t id = graph[row * 32u + lane];
  const bool match = lane < budget && id < rows && ((mask >> lane) & 1u) != 0u &&
      (known_exact || navix_generic::eval_generic_predicate(pred, id, rows, words_per_attr, bitplanes, numbers));
  const uint32_t exact_mask = __ballot_sync(0xffffffffu, match);
  if (lane == 0u) {
    masks[task] = mask;
    exact[task] = exact_mask;
  }
}

__global__ void check_empty_rows(navix_generic::BridgeEmptyRows summary,
    const uint32_t* words, const uint32_t* attribute_slots, uint32_t stride,
    uint32_t rows, bool attribute_major, const QueryPredicateDesc* predicates,
    uint32_t count, uint32_t* masks) {
  const uint32_t task = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
  if (task >= rows * count) return;
  const auto& pred = predicates[task / rows];
  uint32_t slots[navix_generic::kMaxDnfClauses * navix_generic::kMaxClauseCats];
  for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
    for (uint32_t ai = 0u; ai < pred.clauses[ci].num_cat_attrs; ++ai) {
      slots[ci * navix_generic::kMaxClauseCats + ai] =
          attribute_slots[pred.clauses[ci].cat_attr_ids[ai]];
    }
  }
  const uint32_t mask = navix_generic::eval_bridge_empty_row_warp(summary, task % rows,
      words, slots, pred, attribute_major ? 1u : stride, attribute_major ? rows : 1u);
  if ((threadIdx.x & 31u) == 0u) masks[task] = mask;
}

// Independent evaluator reads the original row attributes and FP32 values.
// It shares neither the bitplanes nor mask algebra with the GPU implementation.
bool cpu_match(const QueryPredicateDesc& pred, uint32_t id, uint32_t rows,
    uint32_t attrs, const std::vector<uint8_t>& values, const std::vector<float>& numbers) {
  for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
    const auto& clause = pred.clauses[ci];
    bool cat = true;
    if (clause.num_cat_attrs != 0u && pred.legacy_or_mode != 0u) cat = false;
    for (uint32_t ai = 0u; ai < clause.num_cat_attrs; ++ai) {
      const bool present = values[id * attrs + clause.cat_attr_ids[ai]] != 0;
      if (pred.legacy_or_mode != 0u) cat = cat || present;
      else cat = cat && present;
    }
    bool ranges = true;
    for (uint32_t ri = 0u; ri < clause.num_range_clauses; ++ri) {
      const float value = numbers[clause.range_col_idx[ri] * rows + id];
      ranges = ranges && value >= clause.range_lo[ri] && value <= clause.range_hi[ri];
    }
    if (cat && ranges) return true;
  }
  return false;
}

__global__ void check_return_masks(const uint32_t* masks, const uint32_t* graph,
    const uint8_t* reverse_slots, uint32_t rows, uint32_t count, uint32_t* output) {
  const uint32_t task = blockIdx.x * blockDim.x + threadIdx.x;
  if (task >= rows * 32u * count) return;
  const uint32_t edge = task % (rows * 32u);
  const uint32_t query = task / (rows * 32u);
  const uint32_t bridge = graph[edge];
  const uint32_t possible = bridge < rows ? masks[query * rows + bridge] : 0u;
  output[task] = navix_generic::exclude_visited_return(
      possible, reverse_slots[edge], (query & 1u) != 0u);
}

#if NAVIX_BRIDGE_QUEUE_COMPACTION
__global__ void check_scalar_rows(navix_generic::BridgeEmptyRows summary,
    const uint32_t* words, const uint32_t* attribute_slots, uint32_t stride,
    uint32_t rows, bool attribute_major, const QueryPredicateDesc* predicates,
    uint32_t count, uint32_t* output) {
  const uint32_t task = blockIdx.x * blockDim.x + threadIdx.x;
  if (task >= rows * count) return;
  const auto& pred = predicates[task / rows];
  uint32_t slots[navix_generic::kMaxDnfClauses * navix_generic::kMaxClauseCats];
  for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
    for (uint32_t ai = 0u; ai < pred.clauses[ci].num_cat_attrs; ++ai) {
      slots[ci * navix_generic::kMaxClauseCats + ai] =
          attribute_slots[pred.clauses[ci].cat_attr_ids[ai]];
    }
  }
  output[task] = navix_generic::eval_bridge_empty_row(summary, task % rows, words,
      slots, pred, attribute_major ? 1u : stride, attribute_major ? rows : 1u);
}

__global__ void check_compacted_queues(navix_generic::BridgeEmptyRows summary,
    const uint32_t* words, const uint32_t* attribute_slots, uint32_t stride,
    uint32_t rows, bool attribute_major, const QueryPredicateDesc* predicates,
    uint32_t* output) {
  __shared__ uint32_t queue[128], parents[128], warp_counts[32], size;
  __shared__ uint8_t returns[128];
  __shared__ uint32_t slots[navix_generic::kMaxDnfClauses * navix_generic::kMaxClauseCats];
  const uint32_t query = blockIdx.x;
  const auto& pred = predicates[query];
  const uint32_t lengths[] = {0u, 1u, 31u, 32u, 33u, 97u, 127u, 128u};
  const uint32_t count = lengths[query % 8u];
  if (threadIdx.x == 0u) {
    for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
      for (uint32_t ai = 0u; ai < pred.clauses[ci].num_cat_attrs; ++ai) {
        slots[ci * navix_generic::kMaxClauseCats + ai] =
            attribute_slots[pred.clauses[ci].cat_attr_ids[ai]];
      }
    }
  }
  for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
    queue[i] = (i * 13u + query) % rows;
    returns[i] = i % 3u == 0u ? 255u : i % 32u;
    parents[i] = i;
  }
  __syncthreads();
  navix_generic::compact_bridge_queue(queue, returns, parents, count, warp_counts,
      summary, words, slots, pred, attribute_major ? 1u : stride,
      attribute_major ? rows : 1u, &size);
  if (threadIdx.x == 0u) output[query * 385u] = size;
  for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) {
    output[query * 385u + 1u + i * 3u] = queue[i];
    output[query * 385u + 2u + i * 3u] = returns[i];
    output[query * 385u + 3u + i * 3u] = parents[i];
  }
}
#endif

int main(int argc, char** argv) {
  try {
    const bool cpu_only = argc > 1 && std::string(argv[1]) == "--cpu-only";
    constexpr uint32_t rows = 97u, attrs = 257u, count = 200u;
    std::mt19937 random(20261208u);
    std::vector<uint8_t> values(rows * attrs, 0u);
    std::vector<int64_t> indptr{0};
    std::vector<int32_t> attributes;
    std::vector<uint32_t> planes(attrs * ((rows + 31u) / 32u), 0u);
    std::vector<float> numbers(rows * 2u);
    for (uint32_t row = 0u; row < rows; ++row) {
      for (uint32_t attr = 0u; attr < attrs; ++attr) {
        // Attributes 0 and 1 are deliberately disjoint across rows.
        const bool present = attr < 2u ? (row % 2u == attr) :
            (attr == attrs - 1u ? false : random() % 9u == 0u);
        if (present) {
          values[row * attrs + attr] = 1u;
          attributes.push_back(attr);
          if (attr == 3u) attributes.push_back(attr);  // duplicate tag
          planes[attr * ((rows + 31u) / 32u) + row / 32u] |= 1u << (row % 32u);
        }
      }
      indptr.push_back(attributes.size());
      numbers[row] = static_cast<float>(row % 7u);
      numbers[rows + row] = row % 11u == 0u ? std::numeric_limits<float>::quiet_NaN() : -static_cast<float>(row);
    }
    std::vector<uint32_t> graph(rows * 32u);
    for (auto& id : graph) id = random() % (rows + 4u);
    graph[0] = 0u;
    graph[1] = 1u;
    graph[31] = 0xffffffffu;
    std::vector<QueryPredicateDesc> predicates(count);
    for (uint32_t qi = 0u; qi < count; ++qi) {
      auto& pred = predicates[qi];
      pred.num_clauses = 1u + random() % 4u;
      pred.legacy_or_mode = qi % 7u == 0u && pred.num_clauses == 1u;
      for (uint32_t ci = 0u; ci < pred.num_clauses; ++ci) {
        auto& clause = pred.clauses[ci];
        clause.num_cat_attrs = random() % 9u;
        clause.num_range_clauses = random() % 3u;
        for (uint32_t ai = 0u; ai < clause.num_cat_attrs; ++ai) clause.cat_attr_ids[ai] = random() % attrs;
        for (uint32_t ri = 0u; ri < clause.num_range_clauses; ++ri) {
          clause.range_col_idx[ri] = ri;
          clause.range_lo[ri] = ri == 0u ? 2.0f : -70.0f;
          clause.range_hi[ri] = ri == 0u ? 4.0f : -20.0f;
        }
      }
    }
    // Explicit disjoint-row conjunction, absent attribute, tautology, endpoint range.
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      predicates[qi] = {};
      predicates[qi].num_clauses = 1u;
    }
    predicates[0].clauses[0].num_cat_attrs = 2u;
    predicates[0].clauses[0].cat_attr_ids[0] = 0u;
    predicates[0].clauses[0].cat_attr_ids[1] = 1u;
    predicates[1].clauses[0].num_cat_attrs = 1u;
    predicates[1].clauses[0].cat_attr_ids[0] = attrs - 1u;
    predicates[3].clauses[0].num_range_clauses = 1u;
    predicates[3].clauses[0].range_lo[0] = 3.0f;
    predicates[3].clauses[0].range_hi[0] = 3.0f;

    const uint32_t valid_slots = 0x7u;
    const auto unknown = navix_generic::unsupported_summary(valid_slots);
    if (navix_generic::possible_not(unknown, valid_slots).bits != valid_slots ||
        navix_generic::possible_and(unknown, {0u, true}).bits != 0u ||
        navix_generic::possible_or(unknown, {0u, true}).bits != valid_slots ||
        navix_generic::possible_not({1u, true}, valid_slots).bits != 6u) {
      throw std::runtime_error("Unsupported or NOT summary is unsafe");
    }
    const int64_t timestamp = INT64_C(9007199254740993);
    const navix_generic::NumericBounds<int64_t> precise{timestamp, timestamp};
    if (!navix_generic::bounds_overlap(precise, timestamp, timestamp) ||
        navix_generic::bounds_overlap(precise, timestamp - 1, timestamp - 1) ||
        navix_generic::bounds_overlap(precise, timestamp, timestamp + 1, false, true)) {
      throw std::runtime_error("Typed bound precision or endpoint failure");
    }
    uint64_t comparisons = 0u;
    uint64_t compacted_queues = 0u;
    for (bool attribute_major : {false, true}) {
    for (uint32_t indexed : {3u, attrs}) {
      const uint64_t budget_bytes = static_cast<uint64_t>(attrs + rows * indexed) * 4u;
      const auto built = navix_generic::build_bridge_position_masks(
          indptr, attributes, attrs, rows, graph, budget_bytes, attribute_major);
      if (built.num_slots != indexed) throw std::runtime_error("Incorrect capped slot count");
      for (uint32_t row = 0u; row < rows; ++row) {
        for (uint32_t attr = 0u; attr < attrs; ++attr) {
          const uint32_t slot = built.attribute_slots[attr];
          if (slot == 0xffffffffu) continue;
          uint32_t expected = 0u;
          for (uint32_t edge = 0u; edge < 32u; ++edge) {
            const uint32_t id = graph[row * 32u + edge];
            if (id < rows && values[id * attrs + attr]) expected |= 1u << edge;
          }
          if (built.words[attribute_major ? static_cast<size_t>(slot) * rows + row : row * indexed + slot] != expected) throw std::runtime_error("Incorrect constructed mask");
        }
      }
      uint32_t *d_words = nullptr, *d_slots = nullptr, *d_graph = nullptr, *d_planes = nullptr;
      uint32_t *d_masks = nullptr, *d_exact = nullptr;
      QueryPredicateDesc* d_predicates = nullptr;
      float* d_numbers = nullptr;
      if (!cpu_only) {
        d_words = upload(built.words); d_slots = upload(built.attribute_slots);
        d_graph = upload(graph); d_planes = upload(planes); d_predicates = upload(predicates);
        d_numbers = upload(numbers);
        checked(cudaMalloc(&d_masks, rows * count * sizeof(uint32_t)));
        checked(cudaMalloc(&d_exact, rows * count * sizeof(uint32_t)));
      }
      const auto reverse_slots = navix_generic::build_bridge_return_slots(graph, rows);
      for (uint32_t parent = 0u; parent < rows; ++parent) {
        for (uint32_t edge = 0u; edge < 32u; ++edge) {
          const uint32_t bridge = graph[parent * 32u + edge];
          uint32_t expected = 255u;
          if (bridge < rows) {
            for (uint32_t slot = 0u; slot < 32u; ++slot) {
              if (graph[bridge * 32u + slot] == parent) { expected = slot; break; }
            }
          }
          if (reverse_slots[parent * 32u + edge] != expected) {
            throw std::runtime_error("Reverse slot differs from independent search");
          }
        }
      }
      const auto summaries = navix_generic::build_bridge_empty_rows(
          graph, rows, numbers, 2u, rows * 20u);
      if (!cpu_only) {
        auto* d_valid = upload(summaries.valid_slots);
        auto* d_bounds = upload(summaries.numeric_bounds);
        navix_generic::BridgeEmptyRows summary{d_valid, d_bounds, 2u, 1u};
        check_empty_rows<<<(rows * count + 3u) / 4u, 128>>>(summary,
            d_words, d_slots, indexed, rows, attribute_major, d_predicates, count, d_masks);
        checked(cudaGetLastError());
        std::vector<uint32_t> empty_masks(rows * count);
        checked(cudaMemcpy(empty_masks.data(), d_masks, empty_masks.size() * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
        for (uint32_t qi = 0u; qi < count; ++qi) {
          for (uint32_t row = 0u; row < rows; ++row) {
            for (uint32_t slot = 0u; slot < 32u; ++slot) {
              const uint32_t id = graph[row * 32u + slot];
              const bool match = id < rows && cpu_match(predicates[qi], id, rows, attrs, values, numbers);
              if (match && ((empty_masks[qi * rows + row] >> slot) & 1u) == 0u) {
                throw std::runtime_error("Empty-row summary false negative");
              }
            }
          }
        }
#if NAVIX_BRIDGE_QUEUE_COMPACTION
        check_scalar_rows<<<(rows * count + 127u) / 128u, 128>>>(summary,
            d_words, d_slots, indexed, rows, attribute_major, d_predicates, count, d_exact);
        checked(cudaGetLastError());
        std::vector<uint32_t> scalar_masks(rows * count);
        checked(cudaMemcpy(scalar_masks.data(), d_exact, scalar_masks.size() * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
        if (scalar_masks != empty_masks) throw std::runtime_error("Scalar and warp mask disagreement");
        uint32_t* d_compacted = nullptr;
        checked(cudaMalloc(&d_compacted, count * 385u * sizeof(uint32_t)));
        for (uint32_t threads : {32u, 64u, 128u, 256u}) {
          check_compacted_queues<<<count, threads>>>(summary, d_words, d_slots,
              indexed, rows, attribute_major, d_predicates, d_compacted);
          checked(cudaGetLastError());
          std::vector<uint32_t> compacted(count * 385u);
          checked(cudaMemcpy(compacted.data(), d_compacted, compacted.size() * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost));
          const uint32_t lengths[] = {0u, 1u, 31u, 32u, 33u, 97u, 127u, 128u};
          for (uint32_t qi = 0u; qi < count; ++qi) {
            uint32_t kept = 0u;
            for (uint32_t i = 0u; i < lengths[qi % 8u]; ++i) {
              const uint32_t row = (i * 13u + qi) % rows;
              const uint32_t reverse = i % 3u == 0u ? 255u : i % 32u;
              const uint32_t possible = empty_masks[qi * rows + row];
              const uint32_t remaining = reverse < 32u ? possible & ~(1u << reverse) : possible;
              if (remaining == 0u) continue;
              if (compacted[qi * 385u + 1u + kept * 3u] != row ||
                  compacted[qi * 385u + 2u + kept * 3u] != reverse ||
                  compacted[qi * 385u + 3u + kept * 3u] != i) {
                throw std::runtime_error("Stable bridge queue or sidecar mismatch");
              }
              ++kept;
            }
            if (compacted[qi * 385u] != kept) throw std::runtime_error("Compacted count mismatch");
            ++compacted_queues;
          }
        }
        checked(cudaFree(d_compacted));
#endif
        auto* d_reverse = upload(reverse_slots);
        uint32_t* d_return_masks = nullptr;
        const size_t return_tasks = static_cast<size_t>(rows) * 32u * count;
        checked(cudaMalloc(&d_return_masks, return_tasks * sizeof(uint32_t)));
        check_return_masks<<<(return_tasks + 127u) / 128u, 128>>>(
            d_masks, d_graph, d_reverse, rows, count, d_return_masks);
        checked(cudaGetLastError());
        std::vector<uint32_t> return_masks(return_tasks);
        checked(cudaMemcpy(return_masks.data(), d_return_masks,
            return_tasks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t qi = 0u; qi < count; ++qi) {
          for (uint32_t edge = 0u; edge < rows * 32u; ++edge) {
            const uint32_t bridge = graph[edge];
            if (bridge >= rows) continue;
            const uint32_t parent = edge / 32u;
            const uint32_t result = return_masks[qi * rows * 32u + edge];
            for (uint32_t slot = 0u; slot < 32u; ++slot) {
              const uint32_t id = graph[bridge * 32u + slot];
              const bool live = id < rows && (!(qi & 1u) || id != parent) &&
                  cpu_match(predicates[qi], id, rows, attrs, values, numbers);
              if (live && ((result >> slot) & 1u) == 0u) {
                throw std::runtime_error("Visited-return pruning removed a new matching candidate");
              }
            }
          }
        }
        checked(cudaFree(d_reverse)); checked(cudaFree(d_return_masks));
        checked(cudaFree(d_valid)); checked(cudaFree(d_bounds));
      }
      // Validate conservative numerical bounds against original values on CPU.
      for (uint32_t row = 0u; row < rows; ++row) {
        for (uint32_t slot = 0u; slot < 32u; ++slot) {
          const uint32_t id = graph[row * 32u + slot];
          if (((summaries.valid_slots[row] >> slot) & 1u) != (id < rows)) {
            throw std::runtime_error("Incorrect partial-row mask");
          }
          if (id >= rows) continue;
          for (uint32_t col = 0u; col < 2u; ++col) {
            const float value = numbers[col * rows + id];
            if (!std::isnan(value) && !navix_generic::bounds_overlap(
                  summaries.numeric_bounds[row * 2u + col], value, value)) {
              throw std::runtime_error("Numerical endpoint lost");
            }
          }
        }
      }
      for (uint32_t budget : {0u, 13u, 32u}) {
        std::vector<uint32_t> masks(rows * count), exact(rows * count);
        if (!cpu_only) {
          check_masks<<<(rows * count + 3u) / 4u, 128>>>(d_words, d_slots, indexed,
              d_graph, rows, attribute_major, d_predicates, count, budget, d_planes, (rows + 31u) / 32u,
              d_numbers, d_masks, d_exact);
          checked(cudaGetLastError());
          checked(cudaMemcpy(masks.data(), d_masks, masks.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          checked(cudaMemcpy(exact.data(), d_exact, exact.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        for (uint32_t qi = 0u; qi < count; ++qi) {
          for (uint32_t row = 0u; row < rows; ++row) {
            const uint32_t mask = navix_generic::eval_bridge_position_mask(
                built.words.data() + (attribute_major ? row : row * indexed),
                built.attribute_slots.data(), predicates[qi], budget, attribute_major ? rows : 1u);
            uint32_t expected = 0u;
            for (uint32_t edge = 0u; edge < budget; ++edge) {
              const uint32_t id = graph[row * 32u + edge];
              if (id < rows && cpu_match(predicates[qi], id, rows, attrs, values, numbers)) expected |= 1u << edge;
              ++comparisons;
            }
            if ((expected & ~mask) != 0u) throw std::runtime_error("Conservative mask removed true row");
            if (!cpu_only && (masks[qi * rows + row] != mask || exact[qi * rows + row] != expected)) {
              throw std::runtime_error("GPU differs from independent CPU evaluator");
            }
          }
        }
      }
      if (!cpu_only) {
        checked(cudaFree(d_words)); checked(cudaFree(d_slots)); checked(cudaFree(d_graph));
        checked(cudaFree(d_planes)); checked(cudaFree(d_predicates)); checked(cudaFree(d_numbers));
        checked(cudaFree(d_masks)); checked(cudaFree(d_exact));
      }
    }
    }
    const auto empty = navix_generic::build_bridge_position_masks(indptr, attributes, attrs, rows, graph, 0u);
    if (!empty.words.empty() || !empty.attribute_slots.empty()) throw std::runtime_error("Zero budget allocated masks");
    const auto high_cardinality = navix_generic::build_bridge_position_masks(
        indptr, attributes, 1000000u, rows, graph, 4000000u + rows * 4u * 3u);
    if (high_cardinality.num_slots != 3u) throw std::runtime_error("High-cardinality cap failed");
    std::cout << "{\"cpu_only\":" << (cpu_only ? "true" : "false")
              << ",\"independent_edge_comparisons\":" << comparisons
              << ",\"compaction_queues_checked\":" << compacted_queues
              << ",\"mask_false_negatives\":0,\"gpu_mismatches\":0,\"passed\":true}\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
