# NVIDIA Hybrid Search Research

This repository is an experimental GPU hybrid-search project built from the NVIDIA cuVS source
baseline at commit `fdd404f0` (`update_dataset` CAGRA, upstream branch `main`). It adds a
NaviX-style filtered traversal to CAGRA while retaining one global vector graph.

## Design

The index remains a single CAGRA graph constructed from vector similarity. A query-specific
predicate determines whether a node is eligible for the result set. During search, a parent with a
dense eligible neighborhood contributes eligible one-hop neighbors. A sparse parent may use
ineligible first-hop nodes as traversal-only bridges to discover eligible two-hop nodes. Bridge
nodes are never returned as results.

The current GPU implementation:

- evaluates first-hop predicate results in parallel for the CAGRA search width;
- stages first-hop state locally, removes duplicate candidate IDs, and uses one shared bounded
  candidate collector;
- scans second-hop rows for sparse parents and compacts eligible grandchildren;
- leaves CAGRA's normal vector-distance ranking and internal top-k selection in place;
- keeps one graph only, with no graph per label and no per-label result merge.

The full NaviX policy also has a directed two-hop mode, which ranks a small number of promising
bridge nodes before expansion. That throughput-oriented mode is the next implementation target;
the current sparse fallback favors recall by scanning full second-hop rows.

## Relevant Source

- `cpp/include/cuvs/neighbors/cagra.hpp`: experimental NaviX CAGRA search parameters.
- `cpp/src/neighbors/detail/cagra/jit_lto_kernels/device_common_jit.cuh`: GPU candidate discovery,
  bridge traversal, duplicate removal, and distance preparation.
- `cpp/src/neighbors/detail/cagra/jit_lto_kernels/search_single_cta_jit.cuh`: single-CTA kernel
  integration.
- `cpp/src/neighbors/detail/cagra/search_single_cta.cuh`: shared-memory allocation for the
  NaviX-style traversal state.
- `cpp/src/neighbors/detail/cagra/search_plan.cuh` and
  `cpp/src/neighbors/detail/cagra/search_single_cta_kernel_launcher_jit.cuh`: parameter validation
  and kernel payload setup.

## Measured SIFT1M Result

The current full-two-hop version was measured with one global CAGRA graph, 256 SIFT1M queries,
final top-k 10, search width 4, 6.4133% average allowed-label selectivity, and exact filtered
ground truth.

| Internal top-k | Recall@10 | QPS |
| ---: | ---: | ---: |
| 16 | 0.9766 | 92,878 |
| 32 | 0.9855 | 72,972 |
| 64 | 0.9895 | 35,721 |
| 128 | 0.9855 | 20,550 |
| 256 | 0.9852 | 10,065 |

The documentation below explains the algorithm separately from the implementation details:

- `research/navix-cagra-overleaf/main.tex`: Overleaf-ready technical explainer.
- `research/navix-cagra-slides/index.html`: self-contained interactive HTML slide deck.

## Build Note

The source contains optional CMake switches used to make SIFT1M iteration practical:
`CUVS_CAGRA_JIT_LTO_ONLY` and `CUVS_CAGRA_JIT_LTO_SIFT1M_ONLY`. They reduce JIT LTO kernel
generation to the CAGRA paths required for this experiment. They are not required for a normal
cuVS build.

The repository includes source only. It intentionally excludes generated build directories,
compiled binaries, and datasets.
