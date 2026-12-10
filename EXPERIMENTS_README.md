# Feature-Aware Grouping and Region-Local Search Experiments

This file is the running record for experiments on feature-aware grouping and
region-local search. Every run gets an entry with its hypothesis, exact
configuration, command, correctness checks, raw timings, and interpretation.
Keep baseline, development, and held-out measurements distinct. Never replace
an earlier result when a later run uses different inputs or parameters.

## Established comparison reference

The user selected the established generic-predicate result as the comparison
reference on 2026-12-08. Use 615,292 caller QPS, 88.394% mixed Recall@10,
96.772% one-tag recall, and 80.016% two-tag AND recall for headline comparisons
from Experiment 6 onward. The fresh, uncontended reproductions near 614–615K
QPS support this reference. Keep every later baseline rerun in the raw tables
to expose changes in GPU conditions.

Each query retains its input position and independent search state. The new
experiments organize graph candidate IDs during index construction. Their
performance inputs contain every base vector and every query in the workload.

## Research question

The experiment asks whether grouping nearby vectors that share useful filter
properties can reduce two-hop graph-row reads while retaining the same
filtered Recall@10. The experiment keeps one shared degree-32 graph. It does
not create a graph per tag. The first GPU change is intended to inspect a
parent's geometric region after that parent has fewer than 13 exact-filter
matches among its 32 direct neighbors and before loading bridge rows.

The long-term comparison is caller-visible QPS at matched recall for each
filter family. A 2x speedup is a stretch target. A negative result should
identify whether the limiting factor is region coverage, grouping quality,
summary selectivity, memory traffic, or fallback work.

## Repository and baseline map

There is no file named `README(8).md` in the repository or under the home
directory. The current repository README and the actual implementation were
used as the baseline description.

| Stage | Current implementation entry point | Role |
|---|---|---|
| Coarse layout and benchmark workspace | `scripts/23_final_best_summary_benchmark.py`, `main`, `build_cluster_centroid_dist_perm` from the generic benchmark helper, and `scripts/common_ordering.py::materialize_benchmark_workspace` | Assigns vectors to 256 coarse centroids, sorts each cluster by centroid distance, permutes metadata, and remaps graph rows and edge IDs. |
| Shared graph construction | `kernel/build_cagra_index.cu::main`, `build_cagra_index`, `cagra_prune_kernel`, and `symmetrize_cagra_graph` | Builds the single shared degree-32 geometric graph. The current benchmark reuses a prebuilt graph. |
| Attribute bitplanes and edge signatures | `kernel/host_runtime_utils.hpp::build_generic_base_attrs_and_annotate_graph` | Builds the exact categorical bitplanes and packs Bloom signatures into graph edges. |
| Predicate decoding and preparation | `kernel/host_runtime_utils.hpp::read_query_dnf_strict` and `finalize_dnf_clause` | Validates the bounded DNF request, orders categorical tests by frequency, and creates query Bloom masks. |
| Exact predicate evaluation | `kernel/generic_predicate.cuh::eval_generic_predicate`, `eval_generic_predicate_prefetched`, and `eval_clause_ranges` | Applies categorical AND/OR and inclusive FP32 range checks. |
| Coarse centroid routing and seed gather | `kernel/route_seeds.cuh::fast_topk_generic_gather_kernel` and `launch_generic_guidance` | Ranks 256 centroids and gathers up to 32 exact-filter-valid seeds, at most 16 from each scanned cluster, scanning up to 64 clusters. |
| Search frontier and direct expansion | `kernel/search_single_cta_jit.cuh::search_core` and `kernel/device_common_jit.cuh::compute_distance_to_child_nodes_navix_jit` | Runs the persistent per-query search, checks direct edges, deduplicates nodes, scores candidates, and updates the frontier. |
| Bridge queue and bridge-row expansion | `kernel/device_common_jit.cuh::compute_distance_to_child_nodes_navix_jit` | Queues rejected first-hop nodes for sparse parents, loads their graph rows, filters grandchildren, and emits exact candidates. |
| Caller and resident timing | `scripts/common_ordering.py::run_gpu_benchmark`, `kernel/host_runtime_utils.hpp::run_search_driver_impl`, and the emitted `timings.json` | Runs warmups and repetitions, measures resident-pipeline and caller-visible batch latency, and saves per-repetition records. |
| Stage profiling | `kernel/stage_profiler.cuh`, instrumentation in `kernel/device_common_jit.cuh`, and `kernel/driver_b.cu::main` | Reports instrumented `clock64` stage cycles. Its existing `total_bridges` counter counts bridge queue rows before Stage D, not adjacency rows proven loaded. |

The current baseline has no finer region hierarchy within a coarse cluster.
Its centroid router provides starting seeds only. Search can traverse anywhere
in the shared graph after initialization.

## Switches and control matrix

The comparison is designed around these independent factors:

| Switch | Current control | Current implementation state |
|---|---|---|
| Layout | `--region-layout none`, `geometry`, or `feature` | Implemented for the benchmarked region-member layouts |
| Local lookup | `--local-lookup 0` or `1`, with `--local-tile-budget` | Implemented before bridge-row loading for sparse parents |
| Regional search | Planned unrestricted/adaptive mode selector | Design recorded, CUDA policy and runtime switch remain unimplemented |
| Certified stopping | Planned approximate/certified mode selector | Lower-bound oracle is offline, CUDA certification and runtime switch remain unimplemented |

The serving baseline is the generic-predicate engine from the supplied ZIP,
not a tag-only filter path. It evaluates categorical attribute IDs from the
metadata bitplanes, inclusive FP32 numeric ranges, and bounded DNF expressions.
The descriptor supports up to four OR-joined clauses, eight categorical
conditions per clause, and two numeric ranges per clause. The ZIP benchmarks
include schemas with 50, 256, and 1,024 or more attributes, along with
categorical AND/OR, tag-plus-range, and mixed DNF queries.

The region-grouping experiments use the same exact generic predicate
evaluator. Their SIFT workload primarily exercises categorical tags, so those
measurements do not establish grouping performance for every ZIP workload.
The separate typed expression evaluator is a CPU reference for additional
types and operators such as 64-bit timestamps, nulls, multi-valued fields, and
unbounded boolean expressions. It is not part of the current CUDA serving
baseline.

### Build and CPU correctness commands

Build all configured CUDA targets from the repository root:

```bash
cmake --build build -j8
```

Run the focused region and predicate correctness suite with the prepared
Python environment:

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_feature_regions.py \
  scripts/test_typed_predicates.py \
  scripts/test_generic_predicates.py
```

The suite currently reports 20 passing tests. The system `python3` on this
machine does not have `pytest` installed. Python syntax checks can run with:

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python -m py_compile \
  scripts/feature_region_study.py \
  scripts/typed_predicates.py \
  scripts/24_run_region_ablation.py
```

## Fresh current-baseline reproduction

### Inputs and protocol

- Dataset: all 1,000,000 SIFT1M base vectors and all 10,000 original-order query vectors.
- Query batch: 5,000 one-tag queries followed by 5,000 two-tag AND queries.
- Graph: the same shared directed degree-32 graph used by the generic-predicate baseline.
- Layout: the existing 256 coarse clusters, centroid-distance order, and exact categorical bitplanes.
- Predicate: generic DNF, one clause per query, 32-bit edge encoding, two-hop Bloom summary disabled.
- Search: `itopk=64`, 32 routed seeds, `cap=24`, `search_width=4`, `emit_cap=76`, 504 persistent workers.
- Query handling: original query order, no online scheduling.
- Timing: two warmups and five measured repetitions. The table reports median caller and resident batch times.
- Hardware: physical GPU 0, NVIDIA RTX A6000, 84 SMs. GPUs 1–3 were occupied. GPU 0 showed 0% utilization before the run.
- Software at measurement: CUDA runtime 12 from the prepared C++ environment, CMake 3.28.3, Python 3.14.7, NumPy 2.5.4. The build uses the cached CUDA compiler at `/data2/ali/envs/cuvs-cpp-129/bin/nvcc`, since `nvcc` is not on the shell `PATH`.
- Data and executable hashes are recorded with the run artifacts. The full query vector file has SHA-256 `9b0082b67d0ac55b4c7d42216560344567ad87ce3e75a9d5214a0762f1c15d65`; the generic query descriptor has SHA-256 `ed4d6a3ba1af0074f4c40203868d764d10dc3af7ec449100588b1403b6980e1a`; the graph has SHA-256 `df790cd9a160f2e03ef64d0fe1890bd4d81018da78a7eefdae11a34b24d36189`.

The filtered reference was generated from the original IDs and remapped to the
current centroid-ordered layout. Before remapping, the newly generated coarse
permutation was checked against every vector in the stored ordered dataset.
This prevents a layout-mismatch from corrupting Recall@10.

### Build command

```bash
cmake --build build -j8
```

### Benchmark command

```bash
CUDA_VISIBLE_DEVICES=0 ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261207/baseline/run_verified \
  --run-name feature_group_current_baseline_full10k \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 --search-width 4 --emit-cap 76 \
  --warmup 2 --repetitions 5 --strict-unsorted-queries 1 \
  --filter-mode generic \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --edge-bits 32 --hop2-bloom 0 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32
```

The binary writes `timings.json`, the final IDs and distances, per-query
iterations, and all five repetition arrays in the output directory. Those
files are the raw result for this run.

### Baseline result

| Configuration | Queries | Caller QPS | Caller median ms | Resident QPS | Resident median ms | Mixed Recall@10 | One-tag recall | Two-tag AND recall | Violations | Duplicate IDs | Mean iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh generic baseline | 10,000 | 613,974.778 | 16.287314 | 630,087.316 | 15.8708162 | 88.391% | 96.764% | 80.018% | 0 | 0 | 16.7145 |

The five caller batch times were 16.306183, 16.287314, 16.278174, 16.250312,
and 16.292752 ms. The five resident batch times were 15.9092159, 15.8708801,
15.8626556, 15.8505602, and 15.8708162 ms. Every query returned ten valid
unique IDs.

The README's historical matched generic result was 615,292 caller QPS and
88.394% mixed recall. This fresh run is 0.2% lower in caller QPS and 0.003
percentage points lower in mixed recall. Use the fresh run as the denominator
for new comparisons. A later same-run A-D repeat measured 615,498 caller QPS
for the baseline and serves as the denominator for that comparison.

### Baseline instrumented profile

The profile binary ran the same full 10,000-query batch once with zero
warmups. These cycle shares come from an instrumented run and are not used as
QPS measurements.

| Stage | GPU cycle share |
|---|---:|
| Seed setup and first seed distances | 1.722% combined |
| Direct-edge filtering and bridge selection | 5.238% |
| Two-hop bridge stage | 83.225% |
| Exact vector distances | 5.598% |
| Top-k sort | 2.905% |
| Parent pickup | 1.254% |
| Output filtering and write | 0.058% |

The profiler reported 16,714.6 total iterations, 4,626,817 candidate distance
calculations, and 17,575,657 bridge rows queued across the batch. The local
search experiment below adds separate counts for bridge rows requested and
actually loaded, local tile work, and estimated local directory bytes.

## Experiment entry template

Copy this section for every run, including unsuccessful runs.

### Experiment ID and date

- **Hypothesis:**
- **Change under test:**
- **Control configuration:**
- **Data split:** development or held-out test
- **Dataset and query hashes:**
- **Predicate families and selectivity:**
- **GPU and competing utilization:**
- **Build and index parameters:**
- **Search parameters:**
- **Exact command:**
- **Correctness tests and outcomes:**
- **Index build time and peak host/GPU memory:**
- **Resident index memory:**
- **Raw per-repetition caller/resident times:**
- **Caller QPS and resident QPS:**
- **Recall@10 by family and recall denominator:**
- **Filter violations, duplicate IDs, short results:**
- **Bridge rows requested and actually loaded per query:**
- **Local regions and tiles opened per query:**
- **Eligible candidates, exact vector distances, and bytes read:**
- **Fraction finishing inside active regions and escape rate:**
- **Matched-recall operating point:**
- **Interpretation and next decision:**

## Experiment 1. Local region lookup and feature-grouped tiles

### Question and prediction

The test asks whether scanning a parent's geometric region before loading its
two-hop bridge rows can reduce graph reads and improve hard-conjunction recall.
Within each region, the feature layout orders rows by tag-presence splits.
The prediction was that local candidates would replace enough bridge work to
offset tile-summary checks, exact row predicates, and extra index memory.

### Scope and baseline inputs

`README(8).md` was not present in this checkout. The fresh generic baseline
above is the control. It uses all 1,000,000 vectors, all 10,000 original-order
queries, the shared degree-32 graph, 256 coarse clusters, 32 routed seeds,
`cap=24`, `search_width=4`, and `emit_cap=76`. The workload contains 5,000
single-tag queries and 5,000 two-tag AND queries. Ground truth and results use
the centroid-ordered vector IDs.

The region build uses the full base data. For its 5,000 development query IDs,
the builder samples 2,500 IDs from each half of the ordered workload. The
balanced filter sampler then selects eight one-tag filters and eight two-tag
AND filters. The resulting filter sample contains 16 predicates. The GPU
benchmark still runs all 10,000 queries. The measured query set includes the
development queries, so this run is a development experiment rather than a
held-out test.

The build-time inputs were the centroid-ordered SIFT1M vectors and tag CSR,
the 256 coarse centroids, and the generic DNF descriptors. The region builder
used local GPU k-means, target region size 256, tile size 32, 20 k-means
iterations, 64 nearby coarse centroids, seed 20261207, and tag-summary split
scoring. There were no numeric columns in this SIFT1M workload, so numeric
quantile and missing-value cuts were unavailable.

The generated partition has 4,040 regions with mean size 247.52, minimum size
1, and maximum size 828. It reports 3,005 selected feature splits and an
estimated 252,230,016 bytes saved across the build-time sample. That figure is
the splitter's sampled directory-work estimate. It is not measured GPU traffic
or query latency.

### Region construction command

Run from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/feature_region_study.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --region-target 256 --tile-size 32 --max-coarse 64 --filter-sample 32 \
  --seed 20261207 --device 0 --kmeans-iterations 20 --development-queries 5000
```

The study writes geometry-only, existing-order, and feature-grouped region
member lists. It also writes a row-offset directory for each tile. The GPU
kernel reads one 64-bit conservative tag-union summary per tile, then evaluates
the exact predicate on every row in a surviving tile. A summary can admit a
tile where the requested tags occur on different rows. Exact row evaluation
removes those false positives.

The output `feature_group_offsets.u32` records feature-group boundaries. The
region membership files contain vector IDs in the existing centroid-ordered
ID space. The base-vector array and graph are not physically permuted by this
experiment. The contiguous objects are the tile member-ID lists and summary
directories. Exact vector distances still gather the original vector rows.

### Offline routing oracle

Routing ranks region centroids within the 64 closest coarse clusters. This is
an oracle diagnostic and does not restrict the production graph traversal.
Coverage is the fraction of exact filtered top-10 IDs contained in the union
of the first regions.

| Filter family | First 2 regions | First 8 regions | First 32 regions | All 10 neighbors in first 2 |
|---|---:|---:|---:|---:|
| One tag | 21.44% | 47.44% | 77.41% | 0.68% of queries |
| Two-tag AND | 5.56% | 16.32% | 39.77% | 0.02% of queries |
| Mixed workload | 13.50% | 31.88% | 58.59% | 0.35% of queries |

The first two regions therefore cannot support a high-recall local-only
search. Most queries need graph traversal or widening to other regions. After
the first two regions, tag summaries alone reject 1.54% of the remaining
regions. Four-pivot distance bounds reject 17.46%, and their union rejects
18.80%. These are offline diagnostics. No certified stopping policy uses
these bounds in the CUDA search.

At a two-region prefix, the sampled mixed workload estimates 137,642 bytes for
geometry tiles and 135,167 bytes for feature tiles. The estimate improves by
about 1.8%. The region-local lookup kernel does not materialize one vector
copy per group.

### GPU implementation

The kernel checks a parent's region when fewer than 13 direct neighbors pass
the exact query predicate. It scans up to four 32-row tiles from that region
before bridge adjacency rows are loaded. Multiple parents requesting the same
region in one iteration share one local scan. The search uses a conservative
tag-union tile summary, exact row-level generic-DNF evaluation, the existing
visited table, and the existing candidate emission budget. A region cursor
resumes at the first unconsumed row, including inside a partially used tile.
If the bounded per-query sparse cursor table cannot track another region, that
region uses ordinary graph traversal.

The GPU run keeps the routed seed view and logical graph unchanged. The local
lookup is independent of region member ordering. The three enabled layouts
were current row order within each region, geometric center-distance tile
order, and feature-split tile order. The baseline has no region files and no
local lookup.

The sparse cursor table was introduced after an initial implementation stored
one cursor for every possible region in static shared memory. That first build
used 21,232 static shared bytes and allowed three active CTAs per SM. The
baseline uses 3,056 static shared bytes and allows six active CTAs per SM. Its
local throughput result was rejected. The corrected sparse-state build uses
5,872 static shared bytes and restores six active CTAs per SM. The corrected
build is the one used for the A-D results below.

### Full A-D command

The runner validates that the complete SIFT1M base data and exactly 10,000
descriptors are present. It runs the baseline, then existing-order local
lookup, geometry tiles, and feature tiles. Each run uses two warmups and five
timed repetitions, preserves query order, checks every returned ID against the
exact predicate, checks duplicates, checks short results, computes overall
and per-family recall, and stores commands, manifests, and raw timings.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v1 \
  --gpu 0 --warmup 2 --repetitions 5
```

### GPU results

The runner's A-D sequence completed while a separate Python CUDA process was
visible on GPU 0. An immediate post-run sample showed 12% GPU utilization and
about 1 GiB used by that process. Treat these caller QPS values as measured but
contended. The separate clean baseline run earlier in this log reached
615,559 caller QPS. The relative A-D pattern and recall results are more
informative than comparing the contended absolute QPS with that earlier run.

| Arm | Change | Caller QPS | Recall@10 | One-tag recall | Two-tag AND recall | Bridge rows requested/query | Bridge rows loaded/query | Rows avoided/query | Regions claimed/query | Local tiles opened/query | Extra guidance bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Current unrestricted baseline | 527,574 | 88.398% | 96.782% | 80.014% | 1,757.7 | 1,646.8 | 0.0 | 0.0 | 0.0 | 132,100 |
| B | Local lookup, existing member order | 297,515 | 88.908% | 96.770% | 81.046% | 1,767.6 | 1,612.7 | 72.4 | 53.5 | 117.2 | 8,562,844 |
| C | Local lookup, geometry tile order | 296,190 | 88.904% | 96.774% | 81.034% | 1,767.8 | 1,612.7 | 72.8 | 53.5 | 117.0 | 8,562,844 |
| D | Local lookup, feature-grouped tiles | 297,485 | 88.898% | 96.822% | 80.974% | 1,767.1 | 1,613.5 | 69.3 | 53.7 | 109.0 | 8,581,072 |

The bridge, region, and tile counters come from one separate instrumented
10,000-query pass for each arm. A loaded 16,468,162 bridge rows, or 1,646.8
per query. B, C, and D loaded 16,126,575, 16,127,415, and 16,134,969 rows.
They requested more bridge rows than A and avoided 72.4, 72.8, and 69.3 rows
per query before loading. The net loaded-row reductions are 34.2, 34.1, and
33.3 rows per query. These are about 2.0% of A's loaded rows.

B, C, and D claimed 53.5, 53.5, and 53.7 region scans per query. They opened
117.2, 117.0, and 109.0 tiles per query and exact-tested 3,725, 3,720, and
3,363 rows per query. Their local-candidate counts were 86.7, 87.3, and 85.1
per query. Estimated region-directory reads were 16.5, 16.5, and 15.1 KB per
query. These logical byte counts do not include every bitplane, hash-table,
or cache-line access. Full integer counters are retained in each arm's
`[NAVIX_STAGE_PROFILE]` console record.

The five caller batch times in milliseconds were as follows.

| Arm | Repetition times |
|---|---|
| A | 18.954692, 18.485762, 18.510942, 19.054834, 20.763936 |
| B | 33.493571, 35.978629, 34.738518, 33.611762, 33.282240 |
| C | 33.608720, 36.051218, 34.927102, 33.633939, 33.762169 |
| D | 35.919308, 33.615132, 31.888656, 31.741592, 34.093660 |

All arms returned ten unique IDs for all queries. Each returned vector passed
the exact row predicate. There were zero filter violations, zero duplicate
queries, and zero short results. Recall uses 10,000 queries times 10 results
as the denominator.

The contended A-D result has local QPS at 0.56 times baseline. Local lookup
raises the two-tag recall by about 0.96 to 1.03 percentage points while
leaving one-tag recall nearly unchanged. It does not improve QPS at the
baseline operating point. B, C, and D have almost identical timing. Geometry
ordering and feature grouping do not recover the local scan cost in this
workload.

### Full A-D repeat with GPU 0 idle at pre/post samples

The full run was repeated after the earlier contended run. GPU 0 reported 0%
utilization immediately before and after the batch. Several runtime processes
held approximately 1,417 MiB on GPU 0 at both samples. The run is therefore
recorded as idle at sampled times, with other GPU processes resident. The
sampling does not prove that GPU 0 was exclusively available throughout the
run.

The command was:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2 \
  --gpu 0 --warmup 2 --repetitions 5
```

| Arm | Caller QPS | Caller median ms | Resident QPS | Mixed recall@10 | One-tag recall | Two-tag AND recall | Extra index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 615,498 | 16.247016 | 630,253 | 88.386% | 96.774% | 79.998% | 132,100 |
| B local, existing order | 343,188 | 29.138528 | 347,731 | 88.883% | 96.720% | 81.046% | 8,562,844 |
| C local, geometry tiles | 358,267 | 27.912150 | 363,256 | 88.902% | 96.764% | 81.040% | 8,562,844 |
| D local, feature groups | 343,887 | 29.079336 | 348,508 | 88.870% | 96.766% | 80.974% | 8,581,072 |

The raw caller batch times in milliseconds were as follows.

| Arm | Repetition times |
|---|---|
| A | 16.343338, 16.246490, 16.241825, 16.320001, 16.247016 |
| B | 29.158586, 29.148357, 29.138528, 29.122160, 28.980102 |
| C | 29.248715, 28.616187, 27.911068, 27.884147, 27.912150 |
| D | 29.079336, 29.048479, 29.090002, 29.087808, 27.964520 |

The corresponding resident-pipeline batch times in milliseconds were:

| Arm | Repetition times |
|---|---|
| A | 15.964224, 15.862208, 15.856352, 15.941376, 15.866656 |
| B | 28.776640, 28.761025, 28.757856, 28.742016, 28.594849 |
| C | 28.867647, 28.231936, 27.528799, 27.503361, 27.526465 |
| D | 28.693760, 28.664385, 28.705473, 28.705343, 27.574593 |

The combined A-D comparison uses caller QPS and recall from this uninstrumented
repeat. Bridge rows and region counts come from separate instrumented passes
with the same search parameters. Index memory is the additional resident
guidance and region storage reported by each arm.

| Arm | Caller QPS | Recall@10 | Bridge rows loaded/query | Regions claimed/query | Additional index bytes |
|---|---:|---:|---:|---:|---:|
| A baseline | 615,498 | 88.386% | 1,646.8 | 0.0 | 132,100 |
| B existing-order local lookup | 343,188 | 88.883% | 1,612.7 | 53.5 | 8,562,844 |
| C geometry-tile local lookup | 358,267 | 88.902% | 1,612.7 | 53.5 | 8,562,844 |
| D feature-grouped local lookup | 343,887 | 88.870% | 1,613.5 | 53.7 | 8,581,072 |

### Why feature grouping did not raise QPS

Feature grouping made the local tile test more selective. In the instrumented
passes, D opened 109.0 tiles per query versus 117.0 for C, exact-tested about
3,363 rows versus 3,720, and reduced estimated region-directory reads from
16.5 KB to 15.1 KB. That is a real reduction in local scan work.

The saved graph work was much smaller. D loaded 1,613.5 bridge rows per query
versus 1,646.8 for A, a reduction of 33.3 rows. A degree-32 row holds 128
bytes of neighbor IDs, so this corresponds to about 4.3 KB of graph data per
query. D still reads about 15.1 KB of region directories and exact-tests
thousands of row predicates. These counts omit some cache-line and control
costs. The local path therefore adds more logical data work than the graph
bytes it removes.

The search also claims about 53.7 regions per query. A local lookup is an
extra stage before bridge expansion. If local candidates do not meet the
existing threshold, the bridge rows are still loaded. The requested bridge
row count rose from 1,757.7 for A to about 1,767 for the local arms. After
local pruning, the net loaded-row reduction is only about 2%.

The grouping changes the order of IDs in region-member lists. It leaves the
base-vector array and graph rows in their existing physical layout, so exact
distance evaluation still gathers vectors from their original locations. It
does not create contiguous vector loads for a tile.

The tile summary is the OR of tag bits across all rows in a tile. For an AND
filter, a tile passes that summary when each requested tag appears somewhere
in the tile, even when the tags belong to different vectors. Exact row checks
must then inspect the tile. Feature grouping cuts some of these false
positives, but it cannot make the summary equal to the exact row conjunction.

The offline region oracle also shows that the two closest regions contain only
5.56% of the true top-10 results for two-tag AND queries. Only 0.02% of those
queries have all ten answers in those two regions. Restricting search to a
small region set would lose substantial recall, so the current lookup keeps
the graph fallback and pays for both paths on many queries.

The build-time filter sample was balanced across the one-tag and two-tag
families, with eight sampled predicates from each. It was not a single-tag-only
sample. It still represents only 16 predicates and covers no numeric or
unseen filter combinations in this SIFT workload.

The new baseline agrees with the previous fresh baseline near 615,000 caller
QPS. C is the fastest local configuration in this repeat. It is 41.8% slower
than A. B and D are 44.2% and 44.1% slower. All local arms raise two-tag
recall by approximately 0.98 to 1.05 percentage points while keeping one-tag
recall within 0.06 percentage points of A. Feature grouping does not improve
over geometry-only tile ordering. D is about 4.0% slower than C and has 0.066
percentage points lower two-tag recall.

Every arm returned ten unique rows for all queries. Exact output validation
found zero filter violations, zero duplicate IDs, and zero short results. The
raw predictions, commands, manifests, hashes, and timing repetitions are in
`/data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/`.
This repeat did not run an instrumented profile. The bridge and tile counters
in the preceding profile table belong to the earlier A-D profile pass.

### Search-cap operating-point check

The runner now accepts `--cap`, `--emit-cap`, `--local-tile-budget`, and
`--arms`. The cap check compares the baseline and feature-local D arm at cap
16 and cap 32. It uses the same full dataset, all 10,000 unsorted queries,
two warmups, five timed repetitions, and exact output validation. The exact
commands were:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/operating_points_cap16 \
  --gpu 0 --warmup 2 --repetitions 5 --cap 16 --arms A D

CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/operating_points_cap32 \
  --gpu 0 --warmup 2 --repetitions 5 --cap 32 --arms A D
```

| Cap | Arm | Caller QPS | Caller median ms | Mixed recall@10 | One-tag recall | Two-tag AND recall | Extra index bytes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | A baseline | 666,850 | 14.995869 | 87.629% | 95.856% | 79.402% | 132,100 |
| 16 | D feature groups | 372,852 | 26.820271 | 88.144% | 95.954% | 80.334% | 8,581,072 |
| 32 | A baseline | 615,226 | 16.254190 | 88.369% | 96.740% | 79.998% | 132,100 |
| 32 | D feature groups | 344,150 | 29.057130 | 88.875% | 96.798% | 80.952% | 8,581,072 |

Raw caller and resident batch times in milliseconds were:

| Cap and arm | Caller repetitions | Resident repetitions |
|---|---|---|
| 16 A | 14.985824, 14.984125, 14.995869, 15.017094, 15.030955 | 14.603104, 14.594144, 14.610304, 14.628928, 14.647680 |
| 16 D | 26.843506, 26.820271, 26.826812, 25.948410, 25.644637 | 26.462048, 26.436129, 26.441952, 25.563135, 25.262209 |
| 32 A | 16.244512, 16.273902, 16.229692, 16.254190, 16.318893 | 15.858368, 15.887711, 15.843808, 15.869056, 15.937248 |
| 32 D | 29.116622, 29.108244, 29.057130, 28.012054, 27.845929 | 28.732639, 28.723007, 28.677984, 27.628737, 27.466335 |

The cap-16 local arm improves two-tag recall by 0.932 percentage points and
one-tag recall by 0.098 points over its cap-16 baseline, while caller QPS is
44.1% lower. At cap 32, local QPS is 44.1% lower. Baseline two-tag recall is
unchanged from cap 24 at three decimal places. Raising the iteration cap from
24 to 32 therefore does not close the observed two-tag recall gap on this
workload. The cap sweep supplies additional operating points, but it does not
produce a family-matched QPS win. Raw records are under
`/data1/ali/navix-feature-group-study_20261207/operating_points_cap16/` and
`/data1/ali/navix-feature-group-study_20261207/operating_points_cap32/`.
GPU utilization was not sampled continuously during the cap sweep. Keep these
results separate from a claim of exclusive-GPU timing.

### Emission-budget check

This experiment increased `emit_cap` from 76 to 96 for the baseline and D arm.
The other search settings remained at `itopk=64`, 32 routed seeds, `cap=24`,
and `search_width=4`. It tested whether allowing more candidate emissions
would raise baseline two-tag recall toward the local-search result.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/operating_points_emit96 \
  --gpu 0 --warmup 2 --repetitions 5 --cap 24 --emit-cap 96 --arms A D
```

| Arm | Caller QPS | Caller median ms | Resident QPS | Mixed recall@10 | One-tag recall | Two-tag AND recall |
|---|---:|---:|---:|---:|---:|---:|
| A baseline | 615,168 | 16.255726 | 630,167 | 88.362% | 96.716% | 80.008% |
| D feature groups | 343,906 | 29.077714 | 348,479 | 88.867% | 96.782% | 80.952% |

Caller batch times were A `16.241990, 16.234162, 16.265109, 16.255726,
16.258592` ms and D `29.060720, 29.072876, 29.077714, 29.099021,
29.084507` ms. Resident batch times were A `15.858464, 15.846400, 15.879776,
15.868800, 15.870112` ms and D `28.676128, 28.689217, 28.696129, 28.711872,
28.696640` ms. The larger emission budget did not materially change recall or
throughput. It did not close the two-tag recall gap.

### Search-width check

This full-workload run tested the baseline at `search_width=8`, with
`itopk=64`, 32 routed seeds, `cap=24`, and `emit_cap=76`. It identifies a
faster baseline operating point and records its recall cost.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/24_run_region_ablation.py \
  --baseline-binary ./build/search_b_corrected \
  --region-binary ./build/search_b_region \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --region-dir /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output-root /data1/ali/navix-feature-group-study_20261207/operating_point_width8_baseline \
  --gpu 0 --warmup 2 --repetitions 5 --cap 24 --search-width 8 --arms A
```

The baseline measured 937,549 caller QPS and 972,881 resident QPS at 84.655%
mixed recall. One-tag recall was 93.230% and two-tag AND recall was 76.080%.
The raw caller batch times were `10.650900, 10.694727, 10.668030, 10.659143,
10.666113` ms. Resident batch times were `10.261056, 10.302112, 10.278752,
10.271808, 10.280544` ms. The faster width-8 point has substantially lower
recall and is not a matched-recall improvement.

### Profile interpretation

The stage-cycle comparison uses one full 10,000-query instrumented pass for A
and D, with no warmup. It records device cycle sums across the persistent CTA
workload, not end-to-end elapsed time. The bridge and local-work counters below
come from one full instrumented pass for each of A, B, C, and D, also without
warmup. Their console outputs are stored separately from uninstrumented QPS.

| Counter | A baseline | D feature-local |
|---|---:|---:|
| Total iterations | 167,140 | 167,569 |
| Bridge rows requested | 1,757.7/query | 1,767.1/query |
| Bridge rows loaded | 1,646.8/query | 1,613.5/query |
| Bridge adjacency entries loaded | 52,698/query | 51,632/query |
| Local regions claimed | 0 | 53.7/query |
| Local tiles considered | 0 | 205.3/query |
| Local tiles opened | 0 | 109.0/query |
| Local rows exact-tested | 0 | 3,362.8/query |
| Local candidates emitted | 0 | 85.1/query |
| Estimated local directory bytes | 0 | 15.1 KB/query |

The instrumented two-hop stage fell from 27.53 billion accumulated cycles to
19.31 billion, a 29.8% reduction. Direct-edge, local lookup, and bridge-queue
work rose from 1.53 billion to 15.29 billion accumulated cycles. Across the
reported stage counters, the sum rose by about 15.6%. The uninstrumented QPS
also fell. Local lookup removes some bridge expansion work but scans many
regions and rows to do it. The implementation adds enough work and control
overhead to outweigh the saved graph reads.

### Index memory

The baseline run reported 132,100 extra guidance bytes. The local-region runs
reported 8,562,844 bytes for B and C and 8,581,072 bytes for D. D therefore
adds 8,448,972 bytes over A. This includes the region offsets, one member ID
per vector, node-to-region mapping, tile boundaries, tile summaries, and
existing routing guidance. It does not include an additional vector copy
because this experiment does not physically reorder vector storage.

### Corrected clean spot run

Before the contended A-D sequence, the corrected sparse-cursor build completed
a full D run with 2 warmups and 5 repetitions. It measured 353,928 caller QPS
and 88.898% recall at the same 32-tile budget, with six active CTAs per SM.
The five caller times were 29.080742, 29.069453, 28.254361, 27.701396, and
27.761520 ms. A preceding fresh baseline run measured 615,559 caller QPS and
88.381% recall. These two runs were not interleaved, so use the same-run A-D
set above for the within-experiment ordering and treat this clean spot result
as a corroborating point.

The initial all-region shared cursor build measured only 198,785 caller QPS
for D and used three active CTAs per SM. That measurement is retained as a
diagnostic, not included in the A-D table. Replacing it with a 128-entry sparse
cursor table restored six active CTAs and improved D to 353,928 QPS.

### Filter tile-budget check

An additional full D run used two local tiles instead of four. It measured
357,756 caller QPS at six active CTAs per SM. This was only 1.1% faster than
the corrected four-tile spot run and was not interleaved with a new baseline.
The raw caller times were 27.957187, 27.952050, 27.953533, 27.015771, and
26.655571 ms. The full A-D runner remains the controlled four-tile
comparison. An eight-tile GPU run was not completed.

### Implementation boundaries and outstanding experiments

The GPU serving baseline supports exact bitplanes for generic categorical
attribute IDs, inclusive FP32 numeric ranges, and bounded DNF. Its current
region tile summary is a conservative categorical-attribute union. It does
not summarize numeric ranges, so range-bearing tiles remain possible and
surviving rows use the exact baseline predicate evaluator. The new typed
expression evaluator in `scripts/typed_predicates.py` is a CPU reference, not
part of the CUDA serving baseline. It covers typed comparisons and sets,
multi-valued contains-any/all, ranges, nulls, AND/OR/NOT, and conservative block
checks. Its tests include large integer timestamps, null logic, unknown
categories, custom operators, and same-row conjunction checks.

The CUDA work does not yet implement adaptive regional search, widening from
the best deferred region, distance-certified stopping, exact all-region
completion, sparse postings for high-cardinality attributes, or custom exact
eligibility bitmaps. It also does not physically permute base vectors, graph
rows, graph targets, attributes, and stable application-ID maps into the new
layout. Those requirements remain open. The current B/C/D comparison measures
region member-list organization and local lookup over the existing physical
vector layout.

Not tested in this experiment were 3- or 4-condition conjunctions, numeric
range tiles, unseen field combinations, null-bearing GPU data, zero-match
queries, broad-filter full scans, real mixed metadata, held-out query
endpoints, GPU exact filtered prefiltering, and certified stopping. The 2x
throughput target is not supported by these measurements. At the tested point,
local lookup improves two-tag recall modestly but reduces caller throughput.

### Raw artifact locations

- A-D metrics and input hashes are in
  `/data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v1/ablation_summary.json`.
- The repeated full A-D run is in
  `/data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/ablation_summary.json`.
- Cap 16, cap 32, emission-cap 96, and width-8 operating points are in
  `/data1/ali/navix-feature-group-study_20261207/operating_points_cap16/`,
  `/data1/ali/navix-feature-group-study_20261207/operating_points_cap32/`,
  `/data1/ali/navix-feature-group-study_20261207/operating_points_emit96/`, and
  `/data1/ali/navix-feature-group-study_20261207/operating_point_width8_baseline/`.
- Each arm directory contains its exact command, console output, run manifest,
  timing JSON, predictions, distances, and iteration data.
- The region oracle and construction statistics are in
  `/data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4/study.json`.
- The local profile output is in
  `/data1/ali/navix-feature-group-study_20261207/gpu_profile_D_feature_local_sparse_cursor.console.log`.
- The B and C profile outputs are in
  `/data1/ali/navix-feature-group-study_20261207/profile_B_existing_order.console.log` and
  `/data1/ali/navix-feature-group-study_20261207/profile_C_geometry_tiles.console.log`.
  Their run manifests store complete arguments for reproducing the instrumented passes.

## Experiment 2. Feature-diverse fixed-degree graph rewiring

### Question and hypothesis

The local-region experiment added work inside the expansion loop and did not
reduce bridge rows enough to pay for that work. This experiment moves feature
awareness into offline graph construction. It preserves the degree-32 shared
graph and the ordinary query-time search kernel. For each source node, it
keeps most original outgoing edges and replaces a small tail of the adjacency
list with nearby two-hop endpoints chosen for new tag and tag-pair coverage.
The hypothesis is that useful conjunction candidates will appear more often
among direct neighbors while the retained geometric prefix preserves
single-tag search behavior.

### Construction algorithm

The full centroid-ordered base vectors, 50-attribute CSR tag matrix, and
degree-32 CAGRA graph are used. All graph and vector IDs remain unchanged.
Every output graph has the same 32 entries per row and uses the original
CAGRA v6 header and metadata.

For each source node, candidate endpoints come from the first eight original
neighbors and the first four neighbors of each of those rows. This gives at
most 32 two-hop candidates. Squared-L2 distances from the source to those
candidates are computed on GPU 0 in batches of 4,096 source rows. Tag
signatures are built from the base CSR as one 64-bit mask per vector.

For a replacement count r, the first 32-r outgoing edges are retained in
their original order. The last r positions are filled greedily. For each
candidate, the score rewards tags absent from the retained/selected neighbors
and tag pairs not yet represented among those neighbors. A new tag contributes
one point and a new co-occurring tag pair contributes two points. The gain is
discounted by `1 + candidate_squared_distance / mean_candidate_squared_distance`
for that source node. In the distance-constrained version, a candidate must
also be no farther from the source than the original edge in the slot being
replaced. Ties resolve by smaller squared-L2 distance, then smaller stable
vector ID. Duplicates and self-edges are rejected. If no candidate qualifies,
an unused original neighbor fills the slot.

The pair representation is used only while choosing neighbors. It does not
create a separate graph or an inference-time table for each filter
combination. The inference path still evaluates the user's exact predicate
with the existing bitplanes and generic DNF evaluator.

Two versions were tested. Version 1 used the feature score and distance
discount without the per-slot distance upper bound. Version 2 required each
replacement candidate to be no farther than the original edge it replaced.
Both versions preserved the original graph prefix and passed checks for
degree, self-edges, and duplicate targets on all one million rows.

### Build command

Build the existing CUDA targets and the OpenMP graph selector:

```bash
cmake --build build -j8
```

Build the version-1 variants with four, eight, and twelve replacement edges
per node:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/25_build_feature_diverse_graph.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --output-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v1_command \
  --selector ./build/rewire_feature_graph --gpu 0 \
  --candidate-parents 8 --children-per-parent 4 \
  --replacements 4 8 12 --batch-rows 4096 --no-distance-guard
```

Build the distance-constrained variants with one, two, and four replacement
edges per node:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/25_build_feature_diverse_graph.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --output-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v2_command \
  --selector ./build/rewire_feature_graph --gpu 0 \
  --candidate-parents 8 --children-per-parent 4 \
  --replacements 1 2 4 --batch-rows 4096
```

The version-2 graph construction took 11.73 seconds, including candidate
distance calculation, greedy edge selection, and writing the three CAGRA
indexes. Each output index is 128,000,588 bytes, the same file size as the
baseline. The build summary records source hashes and output hashes. The
two-replacement variant changed 1,515,016 of the two million tail positions.
All variants preserved the configured prefix and contain unique, non-self
neighbors in every row. After adding the reproducibility switch for version 1,
the no-distance-guard build was rerun. Its three graph SHA-256 values exactly
matched the measured version-1 artifacts.

### Benchmark protocol and command

The benchmark uses the full one-million-vector SIFT1M base and all 10,000
original-order queries. It keeps the shared degree-32 graph interface,
centroid router, exact generic DNF predicate evaluation, and the baseline
search settings `itopk=64`, 32 routed seeds, `cap=24`, `search_width=4`,
`emit_cap=76`, 32-bit edge signatures, and disabled two-hop Bloom. Each arm
uses two warmups and five timed repetitions. All outputs are checked for exact
filter validity, duplicate IDs, and short results.

The interleaved comparison alternates baseline and the two-replacement graph
three times:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/26_run_feature_graph_rewire.py \
  --binary ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --baseline-index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --variant-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v2_command \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --output-root /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_interleaved_v1_reproduced \
  --gpu 0 --warmup 2 --repetitions 5 --cap 24 \
  --search-width 4 --emit-cap 76 --order A R2 A R2 A R2
```

### Replacement-count sweep, without the distance upper bound

This first full run compared three strengths of feature rewiring. The A and
variant arms ran once in sequence. GPU 0 showed no utilization at its sampled
pre-run and between-arm snapshots. The table is a construction sweep, not the
final timing comparison.

The exact version-1 benchmark command was:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/26_run_feature_graph_rewire.py \
  --binary ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --baseline-index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --variant-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v1_command \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --output-root /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_bench_v1_reproduced \
  --gpu 0 --warmup 2 --repetitions 5 --cap 24 \
  --search-width 4 --emit-cap 76 --replacements 4 8 12
```

| Edges replaced per node | Caller QPS | Mixed recall@10 | One-tag recall | Two-tag AND recall | Index bytes |
|---:|---:|---:|---:|---:|---:|
| Baseline | 615,344 | 88.356% | 96.706% | 80.006% | 128,000,588 |
| 4 | 609,875 | 89.215% | 96.298% | 82.132% | 128,000,588 |
| 8 | 613,513 | 88.885% | 95.436% | 82.334% | 128,000,588 |
| 12 | 626,900 | 87.753% | 93.756% | 81.750% | 128,000,588 |

Replacing more edges raised two-tag recall and reduced single-tag recall. The
twelve-edge variant was about 1.9% faster, with a 2.95-point loss in one-tag
recall. It does not satisfy a matched-recall comparison.

The five caller times and resident-pipeline times, in milliseconds, were:

| Arm | Caller repetitions | Resident repetitions |
|---|---|---|
| A | 16.256225, 16.242811, 16.257518, 16.237419, 16.251074 | 15.865664, 15.853408, 15.863168, 15.853856, 15.867392 |
| R4 | 16.427903, 16.391932, 16.396799, 16.386273, 16.409805 | 16.040705, 16.007488, 16.008097, 16.003616, 16.024769 |
| R8 | 16.275472, 16.323674, 16.283978, 16.299585, 16.317163 | 15.885984, 15.937280, 15.897792, 15.913088, 15.927584 |
| R12 | 15.931271, 15.952285, 15.951507, 15.954484, 15.926712 | 15.546080, 15.561376, 15.561408, 15.567104, 15.536256 |

### Distance-constrained sweep

The second sweep required each selected endpoint to be no farther than the
edge replaced in its row. The single run per arm measured:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/26_run_feature_graph_rewire.py \
  --binary ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --baseline-index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --variant-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v2_command \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --output-root /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_bench_v2_reproduced \
  --gpu 0 --warmup 2 --repetitions 5 --cap 24 \
  --search-width 4 --emit-cap 76 --replacements 1 2 4
```

| Edges replaced per node | Caller QPS | Mixed recall@10 | One-tag recall | Two-tag AND recall | Index bytes |
|---:|---:|---:|---:|---:|---:|
| Baseline | 615,018 | 88.387% | 96.754% | 80.020% | 128,000,588 |
| 1 | 614,430 | 88.687% | 96.794% | 80.580% | 128,000,588 |
| 2 | 619,436 | 88.830% | 96.746% | 80.914% | 128,000,588 |
| 4 | 622,940 | 88.903% | 96.460% | 81.346% | 128,000,588 |

The two-edge variant was the most balanced point in this sweep. It increased
two-tag recall by 0.894 points and mixed recall by 0.443 points. One-tag
recall was 0.008 points below baseline in this run. Its caller QPS was 0.72%
higher in this sequential pass, which required interleaving before judging
that timing difference. The five caller and resident-pipeline times, in
milliseconds, were:

| Arm | Caller repetitions | Resident repetitions |
|---|---|---|
| A | 16.259693, 16.251367, 16.285672, 16.275867, 15.926076 | 15.874720, 15.867360, 15.889440, 15.884512, 15.541440 |
| R1 | 16.274491, 16.308204, 16.264592, 16.275241, 16.276141 | 15.890720, 15.923072, 15.877408, 15.889408, 15.887808 |
| R2 | 16.355343, 16.274759, 16.143716, 16.042607, 16.005923 | 15.970816, 15.890048, 15.756192, 15.657888, 15.623904 |
| R4 | 16.183067, 16.151732, 16.052922, 15.907052, 15.888694 | 15.796160, 15.768992, 15.667680, 15.522624, 15.506016 |

The baseline's last repetition and the last repetitions of R2 and R4 were
faster than their earlier repetitions. This is another reason to rely on the
interleaved run for timing interpretation.

### Interleaved result for two-edge rewiring

Across three interleaved runs per index, the median of the three run-median
caller times was 16.247092 ms for A and 16.274297 ms for R2. Their median
caller QPS values were 615,495 and 614,466. The R2 median is 0.17% lower.
GPU 0 reported 0% utilization immediately before each arm. Other processes
held about 1.4 GiB on GPU 0, and GPU 1 showed varying utilization in these
snapshots. Utilization was not sampled continuously.

| Index | Caller QPS median | Recall@10 median | One-tag recall median | Two-tag AND recall median | Bridge rows loaded/query | Regions/query | Index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 615,495 | 88.371% | 96.730% | 80.012% | 1,646.5 | 0 | 128,000,588 |
| R2 feature-diverse | 614,466 | 88.814% | 96.708% | 80.918% | 1,649.3 | 0 | 128,000,588 |

The exact run-median caller times in milliseconds were A `16.248398,
16.247092, 16.235881` and R2 `16.274297, 16.289155, 16.156795`. The
one-tag difference was -0.022 percentage points and the two-tag gain was
0.906 points. All six runs returned ten unique, filter-valid results per
query. They had zero violations, duplicates, and short results. This is
essentially recall-preserving with nearly unchanged QPS, but it does not show
a throughput gain at matched per-family recall.

The per-run values were:

| Run | Caller QPS | Mixed recall@10 | One-tag recall | Two-tag AND recall |
|---|---:|---:|---:|---:|
| A1 | 615,445 | 88.350% | 96.684% | 80.016% |
| R2-1 | 614,466 | 88.814% | 96.708% | 80.920% |
| A2 | 615,495 | 88.390% | 96.780% | 80.000% |
| R2-2 | 613,905 | 88.820% | 96.738% | 80.902% |
| A3 | 615,920 | 88.371% | 96.730% | 80.012% |
| R2-3 | 618,935 | 88.782% | 96.646% | 80.918% |

The five caller-time repetitions in milliseconds were:

| Run | Raw caller batch times |
|---|---|
| A1 | 16.248398, 16.252767, 16.233468, 16.247619, 16.251004 |
| R2-1 | 16.279559, 16.284080, 16.273394, 16.274297, 16.249537 |
| A2 | 16.247092, 16.245338, 16.251856, 16.281709, 16.238346 |
| R2-2 | 16.289687, 16.304661, 16.269788, 16.289155, 16.009880 |
| A3 | 16.328709, 16.256273, 16.235881, 16.222812, 16.163523 |
| R2-3 | 16.369493, 16.267188, 16.156795, 16.032087, 16.001742 |

### Cap-32 check

The cap-32 run used the same full dataset and query order, with two warmups and
five repetitions. Baseline caller QPS was 615,398 at 96.732% one-tag and
80.006% two-tag recall. R2 measured 592,520 QPS at 96.674% and 80.908%
respectively. The R2 time varied from 16.18 to 17.19 ms across repetitions.
This run does not support a QPS improvement at cap 32. Its raw records and
GPU snapshots are in
`/data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_cap32/`.
The caller times were A `16.249651, 16.265091, 16.233706, 16.239176,
16.252433` ms and R2 `16.877065, 17.189825, 16.869832, 16.183825,
17.108666` ms. Resident-pipeline times were A `15.864000, 15.877024,
15.852256, 15.854432, 15.869568` ms and R2 `16.492992, 16.799040,
16.479008, 15.769888, 16.715937` ms.

### Profile and interpretation

One instrumented 10,000-query pass per graph measured bridge rows loaded at
1,646.5 per query for A and 1,649.3 for R2. Bridge adjacency entries were
52,687 and 52,777 per query. The two-hop stage took 2,756,620 and 2,755,531
accumulated cycles per query. These values show essentially unchanged bridge
work. The two-edge graph improves filtered candidate quality, especially for
two-tag AND, while the traversal continues to perform about the same amount
of bridge expansion. This explains why the recall gain did not become a
throughput gain.

The strict result is therefore a useful graph-quality tradeoff, rather than
a demonstrated speedup. R2 keeps one-tag recall within 0.022 percentage
points of the interleaved baseline median and adds 0.906 points for two-tag
AND, at a 0.17% lower caller-QPS median. Further construction work should
target a measurable reduction in sparse parents and loaded bridge rows while
retaining the current geometric-distance bound. The stretch target of 2x is
not supported.

The profile passes used `search_b_profile`, the same full workload, graph
index, routing inputs, and cap-24 search settings. They used zero warmups and
one instrumented pass. The exact stage records are in the profile output
directory listed below. Both graphs loaded 16.46–16.49 million bridge rows
across 10,000 queries. The measured difference is too small to explain any
reliable throughput improvement.

The baseline profile command was:

```bash
CUDA_VISIBLE_DEVICES=0 ./build/search_b_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_profile_v2_reproduced/A_baseline_repeat \
  --run-name feature_diverse_profile_A_full10k_repeat \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 --search-width 4 \
  --emit-cap 76 --warmup 0 --repetitions 1 --strict-unsorted-queries 1 \
  --filter-mode generic \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --edge-bits 32 --hop2-bloom 0 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  2>&1 | tee /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_profile_v2_reproduced/A_baseline_repeat.console.log
```

The R2 profile used the same command with the R2 CAGRA index and output paths:

```bash
CUDA_VISIBLE_DEVICES=0 ./build/search_b_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v2_command/cagra_index_feature_diverse_r2.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_profile_v2_reproduced/R2_feature_diverse \
  --run-name feature_diverse_profile_R2_full10k \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 --search-width 4 \
  --emit-cap 76 --warmup 0 --repetitions 1 --strict-unsorted-queries 1 \
  --filter-mode generic \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --edge-bits 32 --hop2-bloom 0 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  2>&1 | tee /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_profile_v2_reproduced/R2_feature_diverse.console.log
```

### Reproduction commands for interleaved and cap checks

The cap-32 comparison changes only the cap and restricts the order to A and
R2:

```bash
CUDA_VISIBLE_DEVICES=0 /data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/26_run_feature_graph_rewire.py \
  --binary ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --baseline-index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --variant-dir /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_build_v2_command \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --output-root /data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_cap32_reproduced \
  --gpu 0 --warmup 2 --repetitions 5 --cap 32 \
  --search-width 4 --emit-cap 76 --order A R2
```

The interleaved raw timings, per-family recall, index hashes, and sampled GPU
utilization are in
`/data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_interleaved_v1/benchmark_summary.json`.
The replacement sweeps are in the corresponding
`feature_diverse_graph_bench_v1/` and `feature_diverse_graph_bench_v2/`
directories. The instrumented A and R2 outputs are in
`/data1/ali/navix-feature-group-study_20261207/feature_diverse_graph_profile_v2/`.

## Experiment 3. Baseline stage profile and bridge-work diagnosis

### Question and prediction

The goal was to identify which baseline search stage is the best target for
index construction changes. The run used the complete SIFT1M base and all
10,000 original-order queries, with 5,000 one-tag predicates and 5,000 two-tag
AND predicates. It did not change the graph or serving algorithm.

### Reproduction configuration

- Date: 2026-12-08.
- GPU: NVIDIA RTX A6000, physical GPU 0, 84 SMs.
- Base rows: 1,000,000. Query rows: 10,000.
- Graph: the existing shared degree-32 index, 128,000,588 bytes.
- Routing: 32 seeds from up to 64 centroid-ranked coarse clusters.
- Search: `itopk=64`, `cap=24`, `search_width=4`, `emit_cap=76`.
- Filter path: generic DNF, 32-bit edge signatures, two-hop Bloom disabled.
- Query order: original unsorted order. No query scheduling.
- Instrumented profile: zero warmups and one pass. Its counters add overhead
  and its elapsed time is excluded from QPS comparisons.
- Uninstrumented timing: two warmups and five repetitions.
- Input hashes: base vectors `5018044efb0626f87d6ec32c2d8cd708ecf9c69e44fb6502f8d574d9257e9938`,
  queries `9b0082b67d0ac55b4c7d42216560344567ad87ce3e75a9d5214a0762f1c15d65`,
  base tags `413a50a24e11637c37365da43f30b6370f617222f8f996599d64e8b619f8d380`,
  graph index `df790cd9a160f2e03ef64d0fe1890bd4d81018da78a7eefdae11a34b24d36189`,
  query DNF `ed4d6a3ba1af0074f4c40203868d764d10dc3af7ec449100588b1403b6980e1a`,
  and filtered ground truth `a97b629fc0dfe8c4da3ca36ad8f0b14eee77d3ff1d7553571eabebdef1634ef6`.

### Instrumented profile command

```bash
CUDA_VISIBLE_DEVICES=0 ./build/search_b_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261208/baseline_profile/full10k_cap24 \
  --run-name baseline_profile_20261208_full10k \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 \
  --search-width 4 --emit-cap 76 --warmup 0 --repetitions 1 \
  --strict-unsorted-queries 1 --filter-mode generic \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --edge-bits 32 --hop2-bloom 0 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  2>&1 | tee /data1/ali/navix-feature-group-study_20261208/baseline_profile/full10k_cap24.console.log
```

### Stage profile results

The profile binary accumulates `clock64` intervals around search stages across
the persistent query CTAs. These are accumulated stage cycles, not elapsed
batch time or hardware-counter percentages. Stage intervals are summed below
to make the relative distribution readable.

| Stage | Accumulated cycles | Share |
|---|---:|---:|
| Initialization | 288,185,894 | 0.901% |
| Seed first distances | 319,465,901 | 0.999% |
| Direct-edge filtering and bridge selection | 1,528,501,350 | 4.780% |
| Two-hop bridge expansion | 27,552,153,100 | 86.159% |
| Exact candidate distances | 1,724,000,858 | 5.391% |
| Top-k sort | 353,768,655 | 1.106% |
| Parent pickup | 205,591,647 | 0.643% |
| Output filtering and write | 6,748,744 | 0.021% |
| **Sum** | **31,978,416,149** | **100.000%** |

The search completed 167,085 iterations, or 16.71 per query, and evaluated
4,631,924 candidate distances, or 463.2 per query. It requested 17,573,215
bridge rows and loaded 16,466,640. The loaded rows contain 526,932,480
32-bit adjacency entries, equal to 2,107,729,920 logical adjacency bytes for
the batch, or about 210.8 KB per query. These are bytes represented by loaded
edge IDs. They are not measured DRAM traffic because cache hits and transaction
granularity are not included. The explicit `bridge_rows_avoided` counter was
zero because this baseline has no local-region pruning.

The profile localizes most search work to the two-hop stage. That stage reads
each queued bridge node's adjacency row, checks edge signatures and exact
predicate bitplanes, probes the visited hash table, and compacts valid
candidates. This run does not subdivide those operations, so it does not show
which of those sub-operations dominates within the two-hop stage. The exact
distance stage accounts for 5.391% of accumulated stage cycles. Reducing vector
distance calculations alone is therefore unlikely to deliver the required
throughput gain.

### Uninstrumented timing and correctness

The separate uninstrumented full-batch run used the same input files and
search parameters, with two warmups and five repetitions. Caller batch times
were `16.256114, 16.249583, 16.199639, 16.046681, 15.961298` ms. Resident
pipeline times were `15.841088, 15.859808, 15.815712, 15.657664, 15.575296`
ms. The median caller result was 16.199639 ms, or 617,298 caller QPS. Resident
QPS was 632,283. Recall@10 was 88.385% overall, 96.770% for the 5,000 one-tag
queries, and 80.000% for the 5,000 two-tag AND queries. There were zero filter
violations, duplicate result rows, or short results.

GPU 0 was not demonstrably exclusive during the uninstrumented run. One-second
samples recorded utilization from 0% to 54% and used memory from 1.7 GB to
22.7 GB. Treat this timing as a same-configuration sanity check, not an
exclusive-GPU benchmark. The clean historical A-D baseline reference remains
615,498 caller QPS at 88.386% mixed recall. The instrumented run took 104.59 ms
caller-visible, which demonstrates the profiler overhead and is not a QPS
result.

A first uninstrumented attempt before enabling GPU sampling measured 544,837
caller QPS with a 18.354107 ms median. GPU 0 was at 0% utilization before the
run, then showed 38% utilization and 22.4 GB of used memory afterward. Its
caller repetition times were `18.655311, 16.901660, 18.966447, 18.354107,
18.152075` ms. This result is retained at
`/data1/ali/navix-feature-group-study_20261208/baseline_profile/full10k_uninstrumented/`
but excluded from baseline comparison because concurrent GPU use was observed.

The uninstrumented command was:

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
  --format=csv,noheader --loop=1 \
  > /data1/ali/navix-feature-group-study_20261208/baseline_profile/gpu_monitor_uninstrumented.csv &
watcher_pid=$!
CUDA_VISIBLE_DEVICES=0 ./build/search_b_corrected \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --output /data1/ali/navix-feature-group-study_20261208/baseline_profile/full10k_uninstrumented_idlecheck \
  --run-name baseline_profile_20261208_full10k_uninstrumented_idlecheck \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 \
  --search-width 4 --emit-cap 76 --warmup 2 --repetitions 5 \
  --strict-unsorted-queries 1 --filter-mode generic \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --edge-bits 32 --hop2-bloom 0 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  2>&1 | tee /data1/ali/navix-feature-group-study_20261208/baseline_profile/full10k_uninstrumented_idlecheck.console.log
benchmark_rc=${PIPESTATUS[0]}
kill "$watcher_pid" 2>/dev/null || true
wait "$watcher_pid" 2>/dev/null || true
exit "$benchmark_rc"
```

The raw profile, run manifests, console output, GPU samples, predictions, and
timing records are in
`/data1/ali/navix-feature-group-study_20261208/baseline_profile/`. The
instrumented executable hash is
`748bce234659cbdd5a4342026d1c5ae7a9e34f3b4d227fbe33697ca52afdf7e3`. Nsight
Compute and Nsight Systems executables were unavailable on this host, so this
experiment reports the existing stage instrumentation and sampled GPU state,
not hardware DRAM, L2, or stall counters.

### Index-construction direction for the next experiment

The earlier feature-edge rewiring changed two-tag recall but left loaded
bridge rows essentially unchanged. The profile confirms that an index change
needs to replace or avoid bridge-row expansion itself to target the dominant
stage.

The next candidate is a compact, query-independent continuation segment in
each graph row. Keep the 32 existing direct edges unchanged. During index
construction, for each graph node `u`, form the deduplicated two-hop candidate
set from `G(v)` for `v` in `G(u)`, remove `u` and its direct neighbors, then
retain a fixed-size shortlist. Rank endpoints using graph-path support and
geometric distance, with a secondary reward for categorical signature
coverage. Store one shared continuation segment per node. Do not create a
separate list or bitmap for each filter combination.

When a search parent has too few eligible direct neighbors, the serving path
would filter and score that parent's contiguous shortcut row before loading
the individual bridge rows. The existing bridge traversal remains the
fallback when the shortlist does not produce enough useful candidates. The
first offline sweep should compare shortlist lengths 32, 64, and 128, report
top-10 coverage of each shortlist, and measure index bytes. At one million
nodes, 64 32-bit IDs per node cost 256 MB, and 128 IDs cost 512 MB. The online
ablation must report bridge rows actually avoided, QPS, and recall by filter
family. This is a proposed experiment, not a measured improvement.

At 10,000 queries, one million QPS requires a 10 ms caller batch. Relative to
the 16.20 ms uninstrumented median here, that requires about a 38% latency
reduction while retaining the 88.39% mixed and per-family baseline recall.
The shortcut experiment should be judged against that measured target, while
also publishing results for each filter family so a mixed-average gain does
not conceal a two-tag recall loss.

## Future experiment log

Use the template above for every new experiment. Record the hypothesis,
configuration, exact command, full input hashes, correctness, raw repetitions,
and any competing GPU workload. Keep contended, profiling, development, and
held-out measurements identified separately. The builder and benchmark runner
create new output directories and fail if their output path already exists.
The build commands use fresh `_command` directories, and the benchmark
commands consume those directories. Benchmark and profile outputs use fresh
`_reproduced` directories. For another rerun, change those suffixes to unused
names. The measured result paths in the tables remain the original run
artifacts. Hash-identical graph rebuilds were also verified in the
`_reproduced` build directories.


## Experiment 4 — shared continuation shortlist, 2026-12-08

### Hypothesis and construction

A short, shared list of two-hop endpoints might produce enough eligible
candidates to avoid loading individual bridge rows. For each of the 1M graph
rows, collect distinct two-hop endpoints, excluding the source and its direct
neighbors. Greedily select 16 endpoints using marginal tag and observed
same-vector tag-pair coverage, path support, and adjacency rank. Evaluate
prefixes of length 4, 8, and 16. The list is shared by all query predicates.

The offline evaluation uses every graph row and all 10,000 workload predicates.
It combines identical predicates with their original multiplicities, giving
1,220 unique predicates. It checks whether the direct eligible count plus the
eligible shortlist count reaches the existing threshold of 13. It does not
simulate query-specific visited state, emission caps, or actual traversal.

### Measurements

| Shortlist IDs per node | Extra ID bytes | One-tag bridge-needed cases reaching 13 | Two-tag AND bridge-needed cases reaching 13 |
|---|---:|---:|---:|
| 4 | 16,000,000 | 0.3003% | 0.00969% |
| 8 | 32,000,000 | 0.9004% | 0.02706% |
| 16 | 64,000,000 | 2.7032% | 0.07498% |

The builder reported 723.715 unique two-hop candidates per node and selected
16 per node. Construction including preparation took 30.0013 seconds with
64 CPU threads. Predicate evaluation took 14.4686 seconds. This shortlist
rarely reaches the threshold for two-tag AND. Search QPS and recall were
unmeasured for this shortlist.

The raw JSON is
`/data1/ali/navix-feature-group-study_20261208/feature_continuation_cache_full/summary.json`.
Its `estimated_bridge_rows_avoided_per_query` sums hypothetical work over all
1M parent rows for each query. Use the case percentages above when assessing
feasibility. That field cannot be compared with rows loaded by one actual
ANN search.

Reproduce the study with a fresh output directory from the repository root.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/29_study_feature_continuation_cache.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --output-dir /data1/ali/navix-feature-group-study_20261208/continuation_shortlist_reproduced \
  --threads 64 --gpu 2
```

## Experiment 5 — complete feature-grouped two-hop tiles, 2026-12-08

### Hypothesis and construction

Precompute the complete unique two-hop endpoint list for each node. Each list
contains every valid endpoint except its source and direct neighbors. A path
control retains first-occurrence order from the original adjacency rows. A
feature layout sorts by ascending 64-bit categorical signature, then first
path rank, then node ID. Split each list into tiles of 8, 16, or 32 IDs.
Store the OR of member signatures for every tile.

For up to 64 attributes each signature has one bit per attribute. Larger
schemas use `hash_u32_mix(attribute_id) & 63` and OR the resulting bits.
Hash collisions can increase the number of surviving tiles. Exact categorical
bitplanes and original numeric values determine row eligibility.

For an AND clause, a missing required bit proves the whole tile empty. A
surviving union summary still requires exact checks on individual rows.
For OR-joined clauses, reject a tile only when every clause is impossible.
A clause containing only ranges permits every tile in this initial summary
format. Existing numeric conditions are evaluated exactly after ID loading.

Every graph node has a complete list, so this experiment targets the bridge
stage without confining search to a geometric region. Candidate order and
finite emission budgets can change approximate recall. Measuring recall is
required even though the candidate universe is complete.

### Offline traffic study

All 1M graph rows and all 10K mixed query predicates are included. The values
below estimate summary bytes plus surviving candidate-ID bytes per parent.
They exclude exact bitplane reads, visited-state work, vector reads, caps, and
query-specific traversal frequencies.

| Tile size | Order | Mixed bytes | One-tag bytes | Two-tag AND bytes |
|---|---|---:|---:|---:|
| 8 | Path | 1,295.354 | 1,607.721 | 982.987 |
| 8 | Feature | 1,089.718 | 1,315.131 | 864.305 |
| 16 | Path | 1,324.288 | 1,690.964 | 957.613 |
| 16 | Feature | 919.160 | 1,189.067 | 649.254 |
| 32 | Path | 1,708.019 | 2,047.441 | 1,368.597 |
| 32 | Feature | 967.298 | 1,248.169 | 686.427 |

The baseline profile supplies a 3,204-byte bridge-adjacency payload reference
per parent. The different workload weighting and omitted costs make this a
screening estimate. GPU performance is measured separately in Experiment 6.

There are 723,714,984 unique endpoint IDs in total. Per-node counts have median
744, p95 857, p99 888, and maximum 956. The 16-ID feature layout needs
2,894,859,936 bytes of IDs, 365,608,720 bytes of summaries, and two offset arrays
of 8,000,008 bytes each. Total additional serving memory is 3,276,468,672 bytes.
One vector copy is used. Each endpoint ID can occur in many parents' lists.
This replication is the principal memory cost.

The original offline summary omitted the second offset array from its memory
total. The corrected total above includes it. The original raw summary is
retained at
`/data1/ali/navix-feature-group-study_20261208/feature_grouped_twohop_tiles_full/summary.json`.
Its reported 95.6087-second build timer includes the offline GPU evaluation.
The fresh serving build below took 28.957 seconds including preparation,
compilation, output, and checksum generation, with 24 CPU threads.

Reproduce the offline study with a fresh directory.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/30_study_twohop_feature_tiles.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --output-dir /data1/ali/navix-feature-group-study_20261208/twohop_offline_reproduced \
  --threads 64 --gpu 2
```

The serving arrays used in the GPU experiment were built with this command.
The output directory already exists and contains the measured artifacts.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/30_study_twohop_feature_tiles.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --output-dir /data1/ali/navix-feature-group-study_20261208/twohop_serving_cache_v2 \
  --threads 24 --build-only
```

The serving manifest records graph and metadata hashes and every serving-array
hash. Startup validates them before uploading the cache. The builder supports
larger categorical schemas through `--build-only`. The offline traffic study
currently accepts tag-only predicates on schemas with at most 64 attributes.

### Correctness and implementation checks

The focused CPU suite passes 22 tests. New fixtures verify complete two-hop
coverage, exact path order, deterministic feature order, all three tile sizes,
partial tiles, duplicate edges, self edges, invalid edges, and multiword-schema
signature hashing. They include a random 73-node degree-7 graph. Small inputs
are correctness fixtures. Performance inputs contain all 1M vectors and 10K
queries.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_twohop_feature_tiles.py scripts/test_feature_regions.py \
  scripts/test_typed_predicates.py scripts/test_generic_predicates.py
```

A fixture initially attempted to inspect outputs before executing its builder.
The test order was corrected before the 22-test run. An initial build invocation
also requested the new targets before an explicit CMake configuration step.
The configured build command for Experiment 6 corrects that sequencing.


## Experiment 6 — GPU two-hop cache, complete feature sorting, 2026-12-08

### Hypothesis and exact changes

Reuse the complete two-hop lists from Experiment 5 in the serving kernel.
The path control preserves first-occurrence order. The feature configuration
sorts the complete per-parent list by its categorical signature. Both use
16-ID tiles with conservative OR summaries and the original exact generic
predicate evaluator. A parent requests the cache after it has fewer than 13
qualifying direct neighbors. Four warps process up to four parents in parallel.
Each warp handles two tiles per round, checks surviving rows, updates the
existing visited state, and emits candidates into the normal frontier.

The shared degree-32 graph and original vector storage remain the source index.
The extra cache materializes unique two-hop endpoints. It includes endpoints
through every first-hop neighbor, while the original bridge stage queues
rejected first-hop neighbors. Finite emission budgets and candidate order can
therefore change the selected candidate set. Recall is measured explicitly.

The search parameters are `itopk=64`, 32 routed seeds, `cap=24`, `search_width=4`,
and `emit_cap=76`. All 1M vectors and all 10K original-order queries are included.
The mixed workload contains 5K one-tag and 5K two-tag AND queries. All variants
use two warmups and five timed repetitions, in two sequences of baseline,
path cache, and feature cache. Instrumented profiles run afterward.

### Build and run

```bash
cmake -S . -B build
cmake --build build -j8 --target \
  search_b_corrected search_b_profile search_b_twohop search_b_twohop_profile
```

The ordinary baseline target compiles out the cache branch. The experimental
cache uses separate executables. The build log is at
`/data1/ali/navix-feature-group-study_20261208/twohop_serving_cache_v2/cuda_build.log`.

The measured command was the following. A reproduction requires a fresh work
directory to preserve these artifacts.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/31_benchmark_twohop_feature_cache.py \
  --baseline-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_corrected \
  --binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop \
  --baseline-profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_profile \
  --profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --base-fbin /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/dataset/base.fbin \
  --query-fbin /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset/query.fbin \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --twohop-feature-cache /data1/ali/navix-feature-group-study_20261208/twohop_serving_cache_v2 \
  --work-dir /data1/ali/navix-feature-group-study_20261208/twohop_gpu_full10k_v1 \
  --gpu 0
```

### Timing conditions and results

The physical GPU was RTX A6000 GPU 0. Competing GPU processes were active.
The depressed baseline and varying repetitions make the measured throughput
provisional. The reference remains the established 615,292 caller QPS.

| Sequence | Variant | Cap | Caller QPS | Versus established QPS | Mixed recall | One tag | Two-tag AND |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | baseline | 24 | 465,476 | -24.35% | 88.363% | 96.724% | 80.002% |
| 1 | path_cache | 24 | 534,466 | -13.14% | 88.485% | 96.954% | 80.016% |
| 1 | feature_cache | 24 | 652,924 | +6.12% | 87.593% | 95.224% | 79.962% |
| 2 | baseline | 24 | 466,724 | -24.15% | 88.374% | 96.744% | 80.004% |
| 2 | path_cache | 24 | 534,635 | -13.11% | 88.468% | 96.916% | 80.020% |
| 2 | feature_cache | 24 | 656,154 | +6.64% | 87.567% | 95.178% | 79.956% |

Recall columns use the final timed output of each sequence. Every repetition
has its own correctness and family-recall record in the raw JSON.

### Raw uninstrumented repetitions

| Sequence | Variant | Caller batch ms, five repetitions | Resident pipeline ms, five repetitions |
|---|---|---|---|
| 1 | baseline | 19.463954, 21.571827, 21.463730, 21.483366, 21.483372 | 19.081408, 21.184223, 21.077791, 21.093697, 21.097088 |
| 1 | path_cache | 18.631231, 18.704791, 18.715999, 18.710267, 18.741403 | 18.241119, 18.321247, 18.332993, 18.328096, 18.360001 |
| 1 | feature_cache | 13.172032, 14.797244, 15.405409, 15.441707, 15.315710 | 12.782400, 14.407616, 15.018176, 15.050176, 14.929952 |
| 2 | baseline | 19.456512, 21.238208, 21.452962, 21.442012, 21.425945 | 19.068031, 20.852703, 21.063616, 21.053600, 21.042015 |
| 2 | path_cache | 18.530006, 18.709019, 18.704348, 18.696327, 18.718805 | 18.146433, 18.320959, 18.323105, 18.314560, 18.331648 |
| 2 | feature_cache | 15.240320, 15.393747, 15.204138, 13.120984, 15.401250 | 14.853280, 15.011840, 14.819872, 12.737184, 15.017024 |

### Instrumented work counters

| Variant | Bridge rows requested/query | Bridge rows loaded/query | Tile summaries tested/query | Cached IDs loaded/query | Candidate distances/query | Regions opened/query | Accounted index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1,757.0695 | 1,646.4431 | 0.0000 | 0.0000 | 462.9848 | 0.0 | 646,382,100 |
| path_cache | 1,755.9204 | 0.0000 | 2,497.0687 | 11,949.6229 | 465.1188 | 0.0 | 3,922,850,772 |
| feature_cache | 1,761.5760 | 0.0000 | 2,521.4629 | 5,695.6441 | 476.5852 | 0.0 | 3,922,850,772 |

Bridge counters count actual adjacency loads. The cache replaces that stage
with summary and candidate-ID reads. Hardware DRAM traffic was unmeasured.
The index accounting includes vectors, degree-32 edges, categorical bitplanes,
routing arrays, and cache arrays. Workspace and allocation padding are excluded.

Full raw measurements and input hashes are in `/data1/ali/navix-feature-group-study_20261208/twohop_gpu_full10k_v1/summary.json`.
Each run directory contains the native command, software and GPU manifest,
five output-ID arrays, timing records, and console log. `gpu_monitor.csv`
records the GPU conditions. The console log beside the run directory
contains the complete runner output.

### Findings and correctness

Path order keeps the baseline family recall in these runs. Complete feature
sorting reduces loaded candidate IDs by about 52.3% compared with path order,
but one-tag recall falls to about 95.2%. The feature configurations therefore
fail the matched-recall objective. The path configuration is below the
established QPS reference in this contended run.

The cache adds 3,276,468,672 bytes, bringing accounted index memory to
3,922,850,772 bytes. Replicated per-parent endpoints dominate this cost.
Both cache configurations use six active CTAs per SM, 80 registers, and 16
local bytes. The baseline uses six CTAs per SM, 78 registers, and 8 local bytes.

All 30 timed outputs contain zero filter violations, duplicate IDs, empty
results, or short results. Each output checks 100,000 returned IDs. Correct
filter evaluation and approximate-neighbor recall are measured separately.
These GPU measurements cover the mixed categorical workload. Range-heavy,
large-schema, held-out, and real mixed-metadata performance remains unmeasured
for this cache. The serving evaluator retains its existing bounded-DNF and
inclusive-FP32 range support.

## Experiment 7 — increase the cache iteration cap, 2026-12-08

### Hypothesis and exact changes

Test whether the recall loss comes from exhausting the iteration budget.
Use the same complete-list layouts and the same emission cap. Increase only
the cache iteration cap from 24 to 32. The baseline stays at cap 24. The full
1M/10K inputs and original query order are preserved. Physical GPU 2 is an
RTX A6000 with competing processes, including an inference server.

An initial cap-28 invocation completed a baseline run, then the native
validator rejected cap 28 because its supported grid is 16, 24, or 32. It did
not produce a cache search measurement. Its failure log and baseline output
are retained in
`/data1/ali/navix-feature-group-study_20261208/twohop_gpu_full10k_cap28_gpu2`.
The runner now checks the supported cap before starting a benchmark.

The completed cap-32 command was the following.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/31_benchmark_twohop_feature_cache.py \
  --baseline-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_corrected \
  --binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop \
  --baseline-profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_profile \
  --profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --base-fbin /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/dataset/base.fbin \
  --query-fbin /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset/query.fbin \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --twohop-feature-cache /data1/ali/navix-feature-group-study_20261208/twohop_serving_cache_v2 \
  --work-dir /data1/ali/navix-feature-group-study_20261208/twohop_gpu_full10k_cap32_gpu2 \
  --gpu 2 --cache-cap 32
```

| Sequence | Variant | Cap | Caller QPS | Versus established QPS | Mixed recall | One tag | Two-tag AND |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | baseline | 24 | 576,025 | -6.38% | 88.383% | 96.766% | 80.000% |
| 1 | path_cache | 32 | 609,609 | -0.92% | 88.461% | 96.904% | 80.018% |
| 1 | feature_cache | 32 | 499,456 | -18.83% | 87.556% | 95.166% | 79.946% |
| 2 | baseline | 24 | 587,362 | -4.54% | 88.358% | 96.722% | 79.994% |
| 2 | path_cache | 32 | 605,643 | -1.57% | 88.483% | 96.950% | 80.016% |
| 2 | feature_cache | 32 | 876,401 | +42.44% | 87.606% | 95.260% | 79.952% |

Recall columns use the final timed output of each sequence. Every repetition
has its own correctness and family-recall record in the raw JSON.

### Raw uninstrumented repetitions

| Sequence | Variant | Caller batch ms, five repetitions | Resident pipeline ms, five repetitions |
|---|---|---|---|
| 1 | baseline | 17.360371, 17.377036, 17.360764, 17.344337, 17.345763 | 16.978016, 16.984768, 16.976320, 16.961697, 16.959040 |
| 1 | path_cache | 16.956758, 16.570886, 16.403966, 16.378335, 16.369443 | 16.571936, 16.187967, 16.017696, 15.989984, 15.978880 |
| 1 | feature_cache | 20.605070, 20.158865, 20.021801, 13.333924, 13.350903 | 20.217600, 19.774849, 19.638271, 12.947360, 12.964576 |
| 2 | baseline | 17.102052, 17.120706, 17.025286, 16.972377, 16.904383 | 16.712193, 16.732992, 16.640928, 16.583103, 16.520000 |
| 2 | path_cache | 24.867897, 21.964187, 16.511386, 16.407281, 16.398532 | 24.483072, 21.572865, 16.124895, 16.023424, 16.011167 |
| 2 | feature_cache | 11.406603, 11.646742, 11.399466, 11.410308, 11.430390 | 11.020960, 11.261408, 11.019168, 11.027776, 11.047392 |

### Instrumented work counters

| Variant | Bridge rows requested/query | Bridge rows loaded/query | Tile summaries tested/query | Cached IDs loaded/query | Candidate distances/query | Regions opened/query | Accounted index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1,757.4545 | 1,646.1993 | 0.0000 | 0.0000 | 462.9466 | 0.0 | 646,382,100 |
| path_cache | 1,756.1804 | 0.0000 | 2,497.4498 | 11,952.1259 | 465.2850 | 0.0 | 3,922,850,772 |
| feature_cache | 1,762.7227 | 0.0000 | 2,522.8717 | 5,707.0237 | 477.8083 | 0.0 | 3,922,850,772 |

Bridge counters count actual adjacency loads. The cache replaces that stage
with summary and candidate-ID reads. Hardware DRAM traffic was unmeasured.
The index accounting includes vectors, degree-32 edges, categorical bitplanes,
routing arrays, and cache arrays. Workspace and allocation padding are excluded.

Full raw measurements and input hashes are in `/data1/ali/navix-feature-group-study_20261208/twohop_gpu_full10k_cap32_gpu2/summary.json`.
Each run directory contains the native command, software and GPU manifest,
five output-ID arrays, timing records, and console log. `gpu_monitor.csv`
records the GPU conditions. The console log beside the run directory
contains the complete runner output.

### Findings

Complete feature sorting still gives about 95.2% one-tag recall. Raising the
iteration cap does not recover the loss. Most searches converge before cap
24, so changing candidate priority under the emission cap is the more likely
cause. This is a diagnosis from recall and iteration distributions. The
experiment does not isolate every ordering and visited-state effect.

Contention is visible inside individual sequences. One feature run takes
20.02–20.61 ms for its first three repetitions and 13.33–13.35 ms for its last
two. The other feature run takes about 11.4 ms. Reporting the largest QPS as
a clean improvement would conceal this instability and the recall gap.
All 30 timed outputs again pass the filter, duplicate, and result-length checks.

## Experiment 8 — feature sorting inside 64-candidate path windows, 2026-12-08

### Hypothesis and construction

Preserve the coarse priority of the original two-hop path order. Divide each
parent's path-ordered unique endpoint list into successive windows of at most
64 IDs. Sort signatures only inside each window. Every window retains exactly
its original endpoint set. Early windows precede late windows. Tile summaries
use the same 16-ID format. The serving kernel and search budgets are identical
to Experiment 6. This changes only the offline candidate ordering.

The window is a build-time parameter. Zero requests complete-list sorting.
Positive windows are multiples of 32, matching two serving tiles per warp
round. The partial final window retains every valid candidate. The existing
path control is rebuilt alongside it. Its ID and summary hashes equal the
previous path control. The manifest records the window and builder-source hash.

The build took 26.7775 seconds inside the script and 27.13 seconds wall time
under `/usr/bin/time`. Peak process resident memory was 8,475,780 KiB. Serving
memory is the same 3,276,468,672 additional bytes. Build output includes both
controls and several diagnostic summary sizes, so disk usage exceeds the
single selected serving layout.

```bash
/usr/bin/time -v /data2/ali/envs/cuvs-cpp-129/bin/python scripts/30_study_twohop_feature_tiles.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --output-dir /data1/ali/navix-feature-group-study_20261208/twohop_serving_window64 \
  --threads 24 --build-only --feature-window 64
```

The output and peak-memory report are also captured in
`/data1/ali/navix-feature-group-study_20261208/twohop_serving_window64.console.log`.

### Correctness and benchmark command

The focused suite passes 22 tests after this change. The builder fixture now
checks window sizes 32, 64, and 128, verifies each window's exact endpoint set,
checks conservative summaries and partial tiles, and rejects an invalid window
size. The final random fixture has 257 nodes and degree 17. Its lists exceed
128 candidates, exercising boundaries for every tested window size. The final
suite rerun passes in 7.31 seconds. Python syntax checks also pass.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_twohop_feature_tiles.py scripts/test_feature_regions.py \
  scripts/test_typed_predicates.py scripts/test_generic_predicates.py

/data2/ali/envs/cuvs-cpp-129/bin/python scripts/31_benchmark_twohop_feature_cache.py \
  --baseline-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_corrected \
  --binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop \
  --baseline-profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_profile \
  --profile-binary /home/ali/GPU-Graph-FilteredSearch/build/search_b_twohop_profile \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --base-fbin /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/dataset/base.fbin \
  --query-fbin /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset/query.fbin \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --twohop-feature-cache /data1/ali/navix-feature-group-study_20261208/twohop_serving_window64 \
  --work-dir /data1/ali/navix-feature-group-study_20261208/twohop_gpu_window64_gpu2 \
  --gpu 2
```

The benchmark uses all 1M vectors, all 10K queries, cap 24 for every variant,
two warmups, and five timed repetitions in each of two comparison sequences.
GPU 2 remains shared. Results are appended when timing and profiles finish.

### Completed results

The table uses the established 615,292 caller-QPS reference. Individual
sequence timing remains visible because GPU interference varies within
and between sequences.

| Sequence | Variant | Caller QPS | Versus established QPS | Mixed recall | One tag | Two-tag AND |
|---|---|---:|---:|---:|---:|---:|
| 1 | baseline | 586,334 | -4.71% | 88.408% | 96.802% | 80.014% |
| 1 | path_cache | 694,682 | +12.90% | 88.481% | 96.942% | 80.020% |
| 1 | feature_cache | 630,622 | +2.49% | 88.480% | 96.948% | 80.012% |
| 2 | baseline | 509,029 | -17.27% | 88.401% | 96.788% | 80.014% |
| 2 | path_cache | 609,512 | -0.94% | 88.485% | 96.950% | 80.020% |
| 2 | feature_cache | 706,152 | +14.77% | 88.485% | 96.956% | 80.014% |

These sequence recall columns use each final timed output. The summary
below instead pools all ten timed repetitions of each configuration.
Caller QPS equals 10,000 divided by the pooled median batch time.
Recall columns use the median of the ten independently checked outputs.
The reference values come from the established published workload result.

| Configuration | Median caller ms | Caller QPS | Versus established QPS | Resident QPS | Mixed recall | One tag | Two-tag AND | Accounted index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Established generic baseline | 16.252 | 615,292 | reference | — | 88.3940% | 96.7720% | 80.0160% | 646,382,100 |
| baseline in this shared-GPU run | 18.377472 | 544,144 | -11.56% | 555,901 | 88.3865% | 96.7680% | 80.0100% | 646,382,100 |
| path_cache in this shared-GPU run | 15.369395 | 650,644 | +5.75% | 667,334 | 88.4725% | 96.9330% | 80.0140% | 3,922,850,772 |
| feature_cache in this shared-GPU run | 15.014838 | 666,008 | +8.24% | 683,809 | 88.4775% | 96.9430% | 80.0120% | 3,922,850,772 |

### Raw repetitions

| Sequence | Variant | Caller batch ms, five repetitions | Resident pipeline ms, five repetitions |
|---|---|---|---|
| 1 | baseline | 17.374615, 17.369432, 17.055122, 16.975019, 16.958845 | 16.984480, 16.984257, 16.671904, 16.578816, 16.572191 |
| 1 | path_cache | 14.398372, 14.399000, 14.395078, 14.385127, 14.373585 | 14.012992, 14.011264, 14.010496, 14.004736, 13.987680 |
| 1 | feature_cache | 20.539917, 15.854881, 15.838500, 15.879544, 15.857367 | 20.155872, 15.465216, 15.450112, 15.489536, 15.474656 |
| 2 | baseline | 29.463974, 31.306221, 19.610604, 19.645259, 19.380330 | 29.072672, 30.911039, 19.224192, 19.256512, 18.993153 |
| 2 | path_cache | 22.007001, 16.820848, 16.353256, 16.406574, 16.339791 | 21.623615, 16.431553, 15.967136, 16.023329, 15.957024 |
| 2 | feature_cache | 14.168459, 14.161256, 14.158649, 14.160719, 14.191177 | 13.775808, 13.767008, 13.770176, 13.772000, 13.797824 |

### Work and memory ablation

| Configuration | Caller QPS | Mixed recall | Bridge rows loaded/query | Regions/query | Summary tiles tested/query | Cached IDs loaded/query | Candidate distances/query | Accounted index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Established generic baseline | 615,292 | 88.394% | 1,646.8 historical profile | 0 | 0 | 0 | 463.0 historical profile | 646,382,100 |
| baseline | 544,144 | 88.3865% | 1,646.6002 | 0.0 | 0.0000 | 0.0000 | 463.6370 | 646,382,100 |
| path_cache | 650,644 | 88.4725% | 0.0000 | 0.0 | 2,497.1420 | 11,950.9325 | 465.2232 | 3,922,850,772 |
| feature_cache | 666,008 | 88.4775% | 0.0000 | 0.0 | 2,498.2844 | 9,886.8088 | 465.2210 | 3,922,850,772 |

The historical baseline work numbers are from the full-workload baseline
profile already recorded above. Current profiles are separate instrumented
runs, so their clock cycles are excluded from the throughput columns.

### Findings

Windowed feature sorting recovers the complete-list feature ordering loss.
Median one-tag recall is 96.943%, compared with the established 96.772%.
Median two-tag recall is 80.012%, a 0.004 percentage-point gap from the
established 80.016%. The hard conjunction therefore still has a small
measured recall gap. A strict matched-recall conclusion remains pending.

The windowed layout loads 9,886.8 cached IDs/query. Path order loads
11,950.9, giving a 17.27% reduction. Both replace approximately 1,646.6
actual bridge-row loads/query with flat cache access. Search iterations
and candidate-distance counts stay near their previous levels. The
observed work reduction comes from avoiding repeated adjacency reads and
rejecting candidate-ID tiles before loading them.

The pooled observed caller throughput is 666,008 QPS, 8.24% above the
established reference. The two sequence medians range from 630,622 to
706,152 QPS. Competing GPU jobs and large within-sequence timing changes
make this a provisional measurement. The data establish recall recovery
and lower logical candidate traffic. An isolated run is still needed to
attribute the throughput difference to the index with confidence.

The cache adds 3.276 GB to a baseline of approximately 0.646 GB. This
memory cost is substantial for an observed 8.24% throughput difference.
Current evidence falls short of the one-million-QPS and 2x research
targets. Cross-region traversal remains available throughout this cache
experiment. Regional termination and certificate rates are unmeasured.

All 30 timed outputs have zero filter violations, duplicate IDs, empty
results, and short results. This checks 3,000,000 returned IDs across
the three configurations. All three additional profile outputs pass
these checks. The 22-test focused CPU suite also passes.

These are development measurements on the existing full mixed categorical
workload. Performance for unseen expressions, new feature families,
held-out queries, and other datasets remains pending. The generic CUDA
evaluator currently supports its bounded DNF and inclusive FP32 ranges.
The typed, variable-length expression implementation remains a CPU
reference. This cache experiment does not extend those serving semantics.

All raw records and hashes are in `/data1/ali/navix-feature-group-study_20261208/twohop_gpu_window64_gpu2/summary.json`.
GPU monitoring is in `/data1/ali/navix-feature-group-study_20261208/twohop_gpu_window64_gpu2/gpu_monitor.csv`.
Each native run includes its exact command, five timing records, all
returned IDs, a manifest, and a console log. The runner records the
feature-window parameter and hashes both vector and query inputs.

### Changed paths for Experiments 4–8

| Path | Implementation |
|---|---|
| `scripts/build_feature_continuation_cache.cpp` and `scripts/29_study_feature_continuation_cache.py` | Offline shortlist feasibility study |
| `scripts/build_twohop_feature_tiles.cpp` and `scripts/30_study_twohop_feature_tiles.py` | Complete endpoint construction, path and feature ordering, bounded sorting windows, exact-or-hashed summaries, manifests, and traffic study |
| `kernel/device_common_jit.cuh` | Optional warp-parallel cache expansion before the bridge stage |
| `kernel/device_specializations.cuh` | Cache device pointers and enable flag |
| `kernel/host_runtime_utils.hpp` | Cache loading, provenance and checksum validation, upload, memory accounting, and runtime flags |
| `kernel/stage_profiler.cuh` and `kernel/driver_b.cu` | Cache and bridge-load counters |
| `CMakeLists.txt` | Separate cache and profile targets |
| `scripts/common_ordering.py` | Exact successful and failed commands and console logs |
| `scripts/31_benchmark_twohop_feature_cache.py` | Full-workload repeated timing, profile collection, per-repetition correctness, memory accounting, and hashes |
| `scripts/test_twohop_feature_tiles.py` | Completeness, window-order, conservative-summary, hashing, and partial-tile checks |
| `EXPERIMENTS_README.md` | Established reference, full protocols, raw repetitions, failures, and findings |

### Why the throughput gain is limited

The cache reduces adjacency lookup work, while the query still executes almost
the same traversal. The full-workload instrumented baseline averages 16.7133
iterations and 463.6370 candidate distances/query. Windowed feature grouping
averages 16.6770 iterations and 465.2210 candidate distances/query.

Each query still tests 2,498.2844 tile summaries and loads 9,886.8088 cached
candidate IDs. Of these IDs, 741.3791 pass the exact predicate before visited
checks, approximately 7.50%. A union summary can contain all required tags on
different member rows. Such a tile survives its summary check and requires
exact row evaluation. The exact bitplane accesses use the original vector IDs,
so grouping cached IDs does not make all attribute reads contiguous.

Path order tests 2,497.1420 summaries/query. Sorting within 64-candidate windows
therefore saves candidate-ID loads while performing essentially the same
number of summary tests. The warp still advances through pairs of tiles,
checks emission capacity, broadcasts summaries, evaluates rows, checks visited
state, and compacts eligible candidates with ballots and shared atomics.

The instrumented Stage D share is 85.87% for the baseline and 80.82% for the
windowed cache. Stage D contains the replacement cache and filtering work.
Instrumentation includes per-group and per-candidate counter atomics, so these
shares cannot be treated as an uninstrumented wall-time decomposition. They
show where instrumented execution accumulates cycles. An isolated hardware
profile is needed to distinguish DRAM latency, bitplane reads, summary-loop
overhead, and synchronization costs.

The windowed cache's summary plus candidate-ID payload is 59,533.5 logical
bytes/query. This excludes exact predicate bitplanes, offsets, visited state,
vector payloads, and frontier accesses. The baseline bridge-edge payload is
210,764.8 logical bytes/query. The payload reduction does not establish an
equivalent reduction in total hardware memory traffic or latency.

Complete-list feature sorting loads about 5,696 cached IDs/query in Experiment
6, but lowers one-tag recall to about 95.2%. Limiting sorting to 64-candidate
windows recovers recall while yielding less selective tiles. This measured
ordering trade-off limits how aggressively this implementation can group
features under its finite emission budget.

These observations explain why substantial work remains after bridge-row
replacement. The observed 8.24% gain over the established reference is still
provisional because the new timings were collected on a shared GPU. The
3.276 GB cache also increases resident memory. Its hardware cache-miss cost
has not been measured.

## Design investigation — grouping inside existing geometric leaves, 2026-12-08

### User's intended organization

The requested organization groups actual vectors inside each existing
geometric leaf using similarity across the available attributes. A query
would identify qualifying groups, evaluate their matching vectors, and use
that work to reduce graph expansion. The construction objective must account
for categorical fields, tags, and ordered fields. Exact eligibility must
continue to evaluate the complete query condition on each individual row.

### Existing leaves verified in the repository

The earlier region experiment already created geometric leaves. Local
k-means partitions each of the 256 coarse clusters using a target of 256
vectors per region. The saved full-data build has 4,040 regions, averaging
247.52 vectors. The smallest region has one vector and the largest has 828.
The target determines the number of centers and permits unequal populations.

The established 615,292 caller-QPS reference uses the generic-predicate
baseline with experimental region lookup disabled. Existing region artifacts
can be reused when investigating a different organization within leaves.

The earlier feature-region experiment partitions member-ID lists into
32-member tiles. Its split generator considers up to eight tags drawn from
its sampled filters at each node, plus numerical columns mentioned by those
filters when supplied. The measured SIFT experiment used tag filters and
provided no numerical columns. Its distance computations gather vector rows
through IDs in the existing centroid-ordered storage. Physical vector and
attribute co-location remains an additional construction change to evaluate.

The later two-hop cache groups per-node endpoint-ID lists. Its performance
measurements apply to that cache structure. A physical layout of the members
of geometric leaves needs its own controlled experiment.

### Literature findings

- **CAPS** first partitions by embedding geometry, then builds disjoint
  attribute subpartitions within each partition. Its Attribute Frequency
  Tree repeatedly separates the most frequent remaining attribute value
  and retains a residual partition after a bounded depth. Search probes
  nearby geometric partitions, selects compatible attribute subpartitions,
  applies exact attribute matching, and scores the resulting candidates.
  The paper also studies learned partitions trained using filtered-neighbor
  relevance. This closely supports the geometric-partition/attribute-group
  structure. Its evaluated categorical constraints and single-thread CPU
  recall@100 timings require separate validation for our GPU workload and
  broader predicate semantics. [CAPS paper](https://arxiv.org/abs/2308.15014)

- **Qd-tree** constructs a physical layout by choosing predicate splits that
  increase the records or blocks skipped for a development workload. A cut
  must leave sufficiently large children. Leaf metadata includes ranges and
  categorical masks. The paper explicitly permits query processing by
  scanning flat leaf descriptions. This supports offline split selection
  followed by flat GPU summary checks. Its block-skipping results concern
  analytical scans. Filtered nearest-neighbor coverage needs a separate
  geometric search policy. [Qd-tree paper](https://arxiv.org/abs/2004.10898)

- **K-prototypes** groups rows described by mixed numerical and categorical
  attributes through a combined dissimilarity objective. It supplies a
  candidate way for all available fields to influence within-leaf groups.
  Multi-valued tag sets, nulls, field scaling, and tile-capacity constraints
  would require explicit extensions in our implementation. Its clustering
  objective measures similarity and needs a separate scan-cost evaluation.
  [Huang's paper](https://doi.org/10.1023/A:1009769707641)

- **JAG** defines attribute-to-attribute and filter-to-attribute distances,
  then combines attribute compatibility with vector geometry for graph
  construction and traversal. This provides another formulation of joint
  geometry and metadata similarity. Adapting its distance ideas to physical
  grouping would be a new design choice.
  [JAG paper](https://arxiv.org/abs/2602.10258)

### Candidate adaptation and checks still required

Reuse the existing geometric memberships. Within each leaf, let all schema
fields participate in candidate grouping. Compare categorical values by
equality, tag sets by set similarity, and ordered fields using normalized
differences or candidate range cuts. Keep original typed values for exact
query evaluation. Field scales and weights must be explicit so a wide-range
numeric column or a large tag vocabulary cannot dominate accidentally.

Evaluate proposed groups by actual conservative tile survival and predicate
bytes read. Similarity is a candidate-generation heuristic. The measured
scan cost determines whether the resulting layout helps a filter workload.
Store each group's vector and attribute rows together, with a flat directory
and exact per-row masks. An AND uses bits for the same row across all fields.
A new conjunction can be evaluated against these field representations at
query time without a stored entry for that combination.

For example, a leaf can place red balls near one another and blue cubes near
one another. A query for red balls under a price limit first rejects
incompatible tiles, then intersects the color, shape, and original-price
checks on each surviving row. The chosen ordering can still scatter matches
for another field combination across multiple groups. All-field similarity
requires balancing these competing physical layouts.

Geometric coverage remains a separate constraint. In Experiment 1, the first
two routed regions contain 5.56% of the true top-10 IDs for two-tag AND.
Attribute ordering within those fixed memberships cannot increase that
coverage. Search must open additional promising leaves as needed to preserve
recall. A useful local scan must replace enough graph work to cover its own
directory, filtering, and distance costs.

This entry records source inspection and a proposed adaptation. GPU QPS,
recall, build cost, and memory for physical all-attribute grouping are
unmeasured. The current baseline and earlier experiment measurements above
provide the comparison points for a future implementation.

## Experiment 9 — physical attribute grouping inside existing leaves, 2026-12-08

### Question and controlled inputs

Can physical co-location of compatible rows inside a geometric leaf make
exact local lookup cheap enough to replace two-hop graph reads?

All serving runs use the full SIFT1M database and all 10,000 queries in their
original order. There are 5,000 single-tag queries and 5,000 two-tag AND
queries. Every query has independent state. The logical degree-32 graph,
neighbor order, predicate definitions, ground truth, 256 outer clusters,
and 4,040 geometric leaf memberships are shared across configurations.

The leaves come from the existing local k-means build with target size 256.
Their populations range from 1 to 828, with mean 247.52. The present
experiment changes the physical order of rows within each fixed leaf.
The physical order contains one copy of every vector. Each vector retains
one physical home. The application can recover its stable ID through the
inverse permutation.

The established reference remains 615,292 caller QPS, 88.394% mixed recall,
96.772% one-tag recall, and 80.016% two-tag recall. A fresh baseline is
measured alongside each sweep. Its timing is the denominator for that sweep.
These are exploratory full-workload experiments. Parameters are examined on
the same workload, so the measurements provide development evidence.

### Five deterministic layouts

All available categorical IDs participate in the grouping candidates or
similarity calculation. Optional supplied FP32 numerical columns also
participate. The measured SIFT layouts supply categorical memberships.

1. **Geometry control.** Keep the existing order of members within every
   geometric leaf. Store those members consecutively in the vector array.
2. **CAPS-inspired frequency partitioning.** Repeatedly separate the most
   frequent local attribute value from the residual group when both parts
   have at least 32 rows. Continue on the residual group. Resolve ties by
   candidate generation order. Numerical quartile cuts and missingness cuts
   are extensions available when numerical columns are supplied. This is an
   adaptation of the frequency-partitioning idea.
3. **Qd-tree-inspired byte-cost splits.** At each recursive group, try every
   nonconstant local tag-presence cut and the available numerical cuts.
   Remove duplicate cuts. Keep equal numerical values together. Require
   at least 32 rows in each child. Temporarily pack both children into
   32-row tiles and evaluate the same-row mask logic for 32 deterministic
   build-time filters. Choose the largest positive byte saving after charging
   a four-byte group boundary for each sampled filter. Recurse in both
   children. Stop when no split saves bytes. This is a cost-based adaptation.
4. **Capacity-constrained mixed prototypes.** Create `ceil(leaf_size / 32)`
   prototypes. Tag sets use Jaccard dissimilarity. Numerical fields use
   normalized absolute differences plus missingness mismatch. Divide their
   summed contributions by the number of participating field types. Choose
   initial representatives by deterministic farthest-first selection,
   starting with the first row. Assign rows by stable ascending
   row/prototype distance pairs, with capacity 32. Update tag prototypes
   by majority presence and numerical prototypes by the median. Repeat
   assignment and update four times. This extends mixed-data clustering to
   set-valued tags and capacity-limited tiles.
5. **Joint geometry and attributes.** Add `0.25 * squared_vector_distance /
   mean_squared_radius_of_the_leaf` to the mixed-prototype dissimilarity.
   Use the same initialization, capacity, and iteration count.

Numerical normalization uses the local fifth and ninety-fifth percentiles,
with a minimum positive scale of `1e-12`. Clamp normalized values to
`[-4, 4]`, and cap a pair's absolute difference at one. Missingness contributes
an explicit mismatch term. These rules affect grouping. Serving comparisons
continue to use the original FP32 values.

The byte-cost layout generates its filter sample from base-data frequencies
and numerical quartiles. It balances available single-tag, conjunction,
range, and tag-plus-range families. It uses a bounded sample of 32 filters.
Its sample covers a portion of the possible expressions. Query vectors,
ground-truth neighbors, and serving query order do not enter construction.

For every sampled filter, the cost model charges eight directory bytes per
tile, four bytes per categorical mask that must be inspected, and original
FP32 values for rows surviving categorical checks before a numerical test.
It intersects masks on the same row and counts surviving tiles separately.
Exact qualifying-row counts are invariant under a complete scan and provide
no split benefit. The model additionally charges group boundaries. On this
dataset the model selects zero cuts, producing the geometry-control order.
The model estimates aligned mask payloads. The separate full-layout
diagnostic also counts second-word accesses for unaligned physical tiles.

| Layout | Logical groups | Storage tiles | Build seconds |
|---|---:|---:|---:|
| Geometry | 4,040 | 33,201 | 2.278 |
| Frequency partitions | 8,941 | 35,801 | 8.316 |
| Byte-cost splits | 4,040 | 33,201 | 10.717 |
| Mixed prototypes | 33,201 | 33,201 | 17.540 |
| Joint geometry and attributes | 33,201 | 33,201 | 27.635 |

The complete five-layout build took 66.935 seconds and reached
1,351,340,032 bytes of process RSS. These timings include writing a separate
experimental vector and graph image for each layout. A serving configuration
loads one of those images.

### Physical storage and exact eligibility

Store leaf members consecutively. Within a leaf, write each feature group
consecutively. Split groups into tiles of at most 32 rows. Keep a flat array
of tile row boundaries and a flat mapping from regions to tile ranges.
Partial group tiles remain partial. Tile boundaries also respect geometric
leaf boundaries.

Apply the same permutation to graph rows, edge targets, categorical CSR
rows, numerical columns, and ID maps. Keep edge order within each graph row.
Build packed edge signatures from the remapped attributes at startup.

The controlled seed router keeps a view of attribute bitplanes in baseline
centroid order. It performs the original cluster scan and gathers the
original seed IDs, then maps them to physical IDs. This requires an extra
four-byte ID mapping per row and an additional copy of the routing
bitplanes. Vector data has one resident copy. Online routing and the final
ID mapping are included in resident and caller timing.

For contiguous tiles, extract the requested attribute's row bits from the
ordinary physical bitplane. An unaligned tile may read two words. Mask all
bits beyond its valid row count. For the scattered-member control, build
an exact attribute word per member-list tile.

For `A AND B`, compute `mask_A & mask_B`. A bit survives only when the same
row contains both values. For OR clauses, union the resulting row masks.
For range conditions, each surviving lane reads that row's original FP32
value and applies the inclusive comparisons. Union the clause results for
bounded DNF. Every new combination uses these ordinary per-field values.

The CUDA path retains the baseline's limits of four DNF clauses, eight
categorical IDs and two inclusive FP32 ranges per clause. Larger typed
expressions, exact int64 timestamps, and NOT have CPU reference coverage
from the earlier experiment. Their general CUDA evaluator remains pending.
High-cardinality fields use a sparse local vocabulary during grouping.
The serving baseline still uses dense categorical bitplanes, whose memory
scales with vocabulary size.

### Local lookup and bridge replacement

After direct-neighbor filtering, a parent with fewer than 13 qualifying
direct neighbors can request its geometric leaf. Assign one GPU warp to
each requesting parent. A per-iteration bitset lets one warp claim a leaf
when several parents refer to it.

Each query has a 128-entry sparse table holding a region ID and a packed
tile/lane cursor. Open at most four tiles per requested region in the initial
experiment. Reject zero row masks, check the visited structures, and emit
eligible unvisited rows into the ordinary candidate buffer. These emissions
consume the existing emission allowance of 76. The cursor retains the first
unprocessed eligible lane when a tile only partly fits the allowance. A
full state table sends additional regions through the ordinary graph path.

When direct matches plus newly emitted local candidates reach 13, remove
that parent's queued bridge rows before graph memory is loaded. Remaining
bridge rows use the existing traversal. Score all emitted candidates with
the existing exact vector-distance function and merge them through the
normal top-64 frontier. Local emission follows tile order under a finite
allowance, so grouping can also affect which candidates get scored.

The initial implementation compacted the bridge queue serially. A second
implementation computes each parent's keep/skip decision once in parallel.
Warp zero then uses ballot and population-count operations to compact chunks
of 32 queue entries stably. Read-before-write warp synchronization preserves
the input queue. The original serial version remains available as a
controlled comparison.

The optional `--local-bridge-threshold` changes the number of direct plus
new local candidates required to suppress a parent's bridges. Zero selects
the original threshold of 13. The sparse-parent trigger stays at 13. A lower
replacement threshold changes approximate navigation and requires a recall
measurement. It supplies no coverage certificate for a leaf.

### Measurement and correctness protocol

Use GPU 3, an RTX A6000 with compute capability 8.6. Other devices have
independent workloads. GPU 3 already holds allocations from another process.
Save per-second utilization and clock monitoring with every sweep. These
conditions permit fresh interleaved comparisons and require caution when
comparing timing to a historical run.

Each uninstrumented variant uses two warmups and five timed repetitions.
Repeat the main sweep in reverse variant order for ten timed repetitions
per variant. Save caller batch time and GPU-resident pipeline time
independently. Caller time includes the baseline request transfers and
online routing. Diagnostic seed downloads occur after timed measurements.
Profile binaries run separately and supply work counters. Their QPS is
excluded from performance comparisons.

Verify every vector, every CSR attribute entry, every leaf membership,
and all 32,000,000 graph edges for each layout. Remap graph outputs back
to baseline IDs before evaluating recall and eligibility. Compare every
routed seed ID against the current control after inverse mapping. The
router's chosen seeds are identical across the physical layouts.

The published-workload recall metric retains the existing tie-aware
reference. Validate every returned ID in every repetition against an
independent row predicate evaluator. Check duplicate IDs and short and
empty results separately. Report per-family recall as well as the mixed
average.

GPU differential tests exercise the production tile-mask helper against an
independent row evaluator. They cover 257 attributes, same-row conjunctions,
legacy OR, up to four clauses, two ranges, exact endpoints, NaN, infinity,
scattered rows, contiguous rows, and partial tiles. Another test checks all
valid contiguous offsets and lengths 1 through 32 in a 137-row allocation.
The production bridge compactor is checked for every queue length 0 through
128 and every keep/drop pattern for four parents.

### Implemented entry points

| Path | Added behavior |
|---|---|
| `scripts/32_build_leaf_attribute_layouts.py` | Builds the five physical layouts and remapped serving inputs, with hashes and build-memory records. |
| `kernel/generic_predicate.cuh` | Extracts exact contiguous row masks and carries an optional seed-view ID map. |
| `kernel/route_seeds.cuh` | Maps baseline-view seed IDs into physical storage IDs after the original routing choice. |
| `kernel/host_runtime_utils.hpp` | Validates and uploads the physical-region directories, exact masks and seed view, and records timing. |
| `kernel/device_common_jit.cuh` | Evaluates exact tile masks, resumes local scans and suppresses qualifying bridge rows before loads. |
| `kernel/device_specializations.cuh` | Carries the optional grouping context and replacement threshold. |
| `kernel/driver_b.cu` | Accepts the local-mask, seed-view, seed-dump, and bridge-replacement controls. |
| `kernel/search_single_cta_jit.cuh` | Restores physical result IDs to baseline IDs in the timed GPU output epilogue. |
| `kernel/stage_profiler.cuh` | Adds separate loaded/suppressed bridge and local-region work counters. |
| `CMakeLists.txt` | Builds separate grouped, parallel-compaction, and instrumented targets. |
| `scripts/33_benchmark_leaf_attribute_layouts.py` | Runs full-data controls, verifies permutations, saves exact commands and raw timings, and validates all outputs. |
| `scripts/34_analyze_leaf_layouts.py` | Measures full-workload tile survival, logical predicate bytes and eligible-region populations. |
| `scripts/test_leaf_attribute_layouts.py` | Checks construction invariants and production CUDA mask and compaction helpers. |
| `scripts/31_benchmark_twohop_feature_cache.py` | Its shared output validator also accepts original numerical columns. |

### Commands and measurements

The following subsections record the completed sweeps, their raw artifacts,
the full-data tile-density study, correctness results, and reproducible
commands.

#### Build and construct the layouts

Run from `/home/ali/GPU-Graph-FilteredSearch`. These experiments use Python
3.14 in the existing CUDA environment, CUDA 12.9, C++17, Release optimization,
and GPU architecture 86. Each native run records its executable hash,
effective parameters, GPU UUID, loaded libraries, and resource usage.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/data2/ali/envs/cuvs-cpp-129/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCUDAToolkit_ROOT=/data2/ali/envs/cuvs-cpp-129

cmake --build build --target \
  search_b_grouped search_b_grouped_profile \
  search_b_grouped_fast search_b_grouped_fast_profile search_b_profile -j 2

/data2/ali/envs/cuvs-cpp-129/bin/python scripts/32_build_leaf_attribute_layouts.py \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --regions /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --output /data1/ali/navix-leaf-physical-grouping_20261208/layouts \
  --methods geometry caps qdtree prototypes joint \
  --tile-size 32 --seed 20261208
```

The saved baseline command contains the complete serving parameters. The
benchmark runner copies them and replaces only the fields needed for each
controlled variant. The common configuration uses cap 24, width 4, internal
top-k 64, emission cap 76, 32 guided seeds, 32-bit edges, generic predicates,
and complete-batch timing. The degree remains 32.

#### Final benchmark commands

The first command measures layout-only controls and four-tile local lookup
for all five layouts. The second measures a smaller one-tile lookup budget.
Both perform two sweeps with reversed variant order, two warmups per native
run, and five timed repetitions per native run. Each variant therefore has
ten timed full-batch measurements. Instrumented work measurements follow in
separate processes.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/33_benchmark_leaf_attribute_layouts.py \
  --baseline-command /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/A_baseline/command.json \
  --binary build/search_b_grouped_fast \
  --profile-binary build/search_b_grouped_fast_profile \
  --baseline-profile-binary build/search_b_profile \
  --layouts /data1/ali/navix-leaf-physical-grouping_20261208/layouts \
  --regions /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --gpu 3 --pairs 2 --methods geometry caps qdtree prototypes joint \
  --tile-budget 4 --bridge-threshold 0 \
  --output /data1/ali/navix-leaf-physical-grouping_20261208/final_fast_budget4

/data2/ali/envs/cuvs-cpp-129/bin/python scripts/33_benchmark_leaf_attribute_layouts.py \
  --baseline-command /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/A_baseline/command.json \
  --binary build/search_b_grouped_fast \
  --profile-binary build/search_b_grouped_fast_profile \
  --baseline-profile-binary build/search_b_profile \
  --layouts /data1/ali/navix-leaf-physical-grouping_20261208/layouts \
  --regions /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --gpu 3 --pairs 2 --methods geometry caps prototypes joint \
  --local-only --tile-budget 1 --bridge-threshold 0 \
  --output /data1/ali/navix-leaf-physical-grouping_20261208/final_fast_budget1
```

Use a new output directory when repeating a command. The runner requires
exactly 1,000,000 base rows and 10,000 query rows. It writes the exact native
command, native repetition timings, predictions, manifest, validation
results, and routed-seed diagnostics for every variant. `summary.json`
contains all runs and their aggregates. `raw_repetitions.csv` contains one
row per timed repetition. Caller QPS is 10,000 divided by the median batch
time in seconds. Recall is averaged over all timed repetitions.

#### Timing correction and incomplete sweep

The first serial and parallel-compaction sweeps translated physical output
IDs with NumPy after native timing. Their results helped diagnose local
lookup cost. The final sweeps translate IDs in the GPU output epilogue,
including its cost in caller and resident timing. A four-byte inverse ID
map per base row adds 4,000,000 resident bytes to each physical layout.

The first `policy_cap24_budget4_threshold1` sweep stopped during independent
eligibility validation. Its Python runner expected restored IDs while the
running executable still returned physical IDs. The failed geometry result
is excluded. Its command and console log are retained. The final
replacement-threshold sweep uses the rebuilt executable and the corrected
ID contract.

#### Correctness commands

```bash
CUDA_VISIBLE_DEVICES=3 \
NVCC=/data2/ali/envs/cuvs-cpp-129/bin/nvcc \
OPENBLAS_NUM_THREADS=1 \
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_leaf_attribute_layouts.py \
  scripts/test_generic_predicates.py \
  scripts/test_feature_regions.py \
  scripts/test_typed_predicates.py
```

The final run passed 33 tests. The log is
`/data1/ali/navix-leaf-physical-grouping_20261208/final_correctness.log`.
The added aggregation regression checks that every timed repetition
contributes to recall and that QPS uses the median full-batch latency.

#### Full-data density diagnostic

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/34_analyze_leaf_layouts.py \
  --layouts /data1/ali/navix-leaf-physical-grouping_20261208/layouts \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --output /data1/ali/navix-leaf-physical-grouping_20261208/tile_density
```

This diagnostic evaluates every storage tile for every original query.
It saves per-query arrays and reports logical predicate payload bytes.
Hardware DRAM traffic requires a hardware profiler. Nsight Compute was
unavailable during this experiment.

For two-tag AND, a query has 3,958.29 eligible rows spread across 1,363.13
geometric leaves on average. That is 2.90 eligible rows per eligible leaf.
Only 1.10% of all leaves contain at least 13 eligible rows for a given
two-tag predicate. These are whole-database averages. The search may visit
a different distribution of leaves.

| Layout | Surviving tiles per two-tag query | Logical predicate bytes for a complete directory scan |
|---|---:|---:|
| Geometry | 2,765.47 | 645,619 |
| Mixed prototypes | 2,421.66 | 638,746 |
| Joint geometry and attributes | 2,559.44 | 643,708 |

Mixed prototypes reduce surviving tiles by 12.4%. The complete-directory
predicate-byte estimate falls by about 1.1%. Each tile still needs directory
and predicate checks. The total number of eligible leaves depends on the
fixed geometric memberships. Every physical layout has the same count.

The earlier full-data routing oracle measured two-tag true-top-10 coverage
of 5.56%, 16.32%, and 39.77% in the first 2, 8, and 32 routed leaves.
Within-leaf reordering preserves those unions of vectors. The graph fallback
therefore remains important for recall on this workload.

#### Early compaction optimization

The serial bridge-queue compactor added substantial overhead. The warp
compactor computes a keep decision once per parent and uses ballots to pack
the queue. The following completed sweeps used four tiles and threshold 13.
They precede the output-ID timing correction described above.

| Variant | Serial compactor caller QPS | Warp compactor caller QPS | Warp-compactor mixed recall | One-tag recall | Two-tag AND recall |
|---|---:|---:|---:|---:|---:|
| Fresh baseline | 575,541 | 573,633 | 88.3724% | 96.7396% | 80.0052% |
| Current binary, lookup disabled | 575,085 | 572,014 | 88.3766% | 96.7490% | 80.0042% |
| Scattered member-list lookup | 339,798 | 493,422 | 88.9092% | 96.7870% | 81.0314% |
| Geometry-contiguous lookup | 343,603 | 500,842 | 88.9237% | 96.8068% | 81.0406% |
| Frequency-partitioned lookup | 344,136 | 501,695 | 88.9035% | 96.7854% | 81.0216% |
| Byte-cost layout lookup | 348,774 | unmeasured in this sweep | — | — | — |
| Mixed-prototype lookup | 342,729 | 500,324 | 88.7031% | 96.6794% | 80.7268% |
| Joint-layout lookup | 341,545 | 497,429 | 88.7757% | 96.6780% | 80.8734% |

Geometry lookup improves by about 46% when the compactor changes. Its caller
throughput still falls below the fresh baseline. The byte-cost layout has
the same permutation as geometry because its split model selected zero cuts.

Raw outputs for these sweeps are stored under
`/data1/ali/navix-leaf-physical-grouping_20261208/benchmark_cap24_budget4_v2/`
and
`/data1/ali/navix-leaf-physical-grouping_20261208/benchmark_fast_cap24_budget4/`.
The serial sweep includes all five layout-only controls. Each directory
contains the full native commands, five raw repetition records per native
run, all predictions, and separate profiling counters.

#### Early replacement-threshold study

These three completed sweeps used one tile per requested leaf and cap 24.
Each variant had two warmups and five timed repetitions. Threshold 13
uses the original bridge-replacement policy. Thresholds 4 and 1 test more
aggressive bridge suppression. The sparse-parent trigger remains 13.
The physical-output conversion cost is outside native timing in these
early sweeps.

| Replacement threshold | Variant | Caller QPS | One-tag recall | Two-tag AND recall |
|---:|---|---:|---:|---:|
| 13 | Fresh baseline | 574,898 | 96.768% | 80.004% |
| 13 | Current binary, lookup disabled | 570,475 | 96.732% | 80.001% |
| 13 | Scattered lookup | 527,850 | 96.799% | 80.248% |
| 13 | Geometry lookup | 530,774 | 96.811% | 80.258% |
| 13 | Frequency lookup | 531,149 | 96.820% | 80.274% |
| 13 | Mixed-prototype lookup | 530,402 | 96.719% | 80.152% |
| 4 | Fresh baseline | 575,186 | 96.742% | 80.002% |
| 4 | Current binary, lookup disabled | 573,717 | 96.748% | 80.012% |
| 4 | Scattered lookup | 543,125 | 95.633% | 80.212% |
| 4 | Geometry lookup | 548,625 | 95.638% | 80.211% |
| 4 | Frequency lookup | 547,745 | 95.600% | 80.223% |
| 4 | Mixed-prototype lookup | 540,161 | 96.351% | 80.137% |
| 1 | Fresh baseline | 575,421 | 96.752% | 80.006% |
| 1 | Current binary, lookup disabled | 573,090 | 96.726% | 80.004% |
| 1 | Scattered lookup | 612,383 | 91.950% | 79.562% |
| 1 | Geometry lookup | 616,558 | 91.973% | 79.560% |
| 1 | Frequency lookup | 621,191 | 91.706% | 79.478% |
| 1 | Mixed-prototype lookup | 592,997 | 94.027% | 79.680% |

The threshold-1 frequency setting passes the historical QPS reference but
loses about five percentage points of one-tag recall. Its two-tag recall
also falls below the established target. It fails the matched-recall
criterion.

The command for each sweep is saved in the corresponding `_launch.json`
file at the experiment root. Start from the final one-tile benchmark command,
use `--pairs 1 --methods geometry caps prototypes`, and set
`--bridge-threshold` to `0`, `4`, or `1`. The completed output directories are
`policy_cap24_budget1_threshold13`, `policy_cap24_budget1_threshold4`, and
`policy_cap24_budget1_threshold1` beneath the experiment root.

#### Final four-tile ablation with timed output-ID restoration

The completed `final_fast_budget4` sweep includes ten timed repetitions per
variant and one separate instrumented run per variant. All 130 timed output
arrays and all 13 instrumented output arrays passed independent eligibility
and duplicate-ID validation. Every query returned ten results. All physical
layouts reproduced the control's routed seed IDs after inverse mapping.

Recall is the mean across all ten timed repetitions. Bridge rows and unique
regions come from the separate instrumented run. A region counts once when
its query-local cursor state is first inserted. All state-overflow counters
were zero. A layout-only configuration performs no local region scans, so
its region count is zero.

| Configuration | Caller QPS | Resident QPS | Mixed recall | One-tag recall | Two-tag AND recall | Loaded bridge rows/query | Unique local regions/query | Resident index MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Established reference | 615,292 | — | 88.3940% | 96.7720% | 80.0160% | — | — | — |
| Fresh baseline | 575,656 | 588,702 | 88.3755% | 96.7468% | 80.0042% | 1,646.87 | 0 | 616.44 |
| Current binary, lookup disabled | 572,756 | 585,692 | 88.3764% | 96.7502% | 80.0026% | 1,646.08 | 0 | 616.44 |
| Scattered member-list lookup | 490,543 | 499,990 | 88.9157% | 96.7992% | 81.0322% | 1,612.62 | 41.69 | 630.81 |
| Geometry layout only | 572,913 | 585,857 | 88.3774% | 96.7534% | 80.0014% | 1,645.74 | 0 | 630.03 |
| Geometry layout + lookup | 500,963 | 510,904 | 88.9064% | 96.7742% | 81.0386% | 1,613.03 | 41.70 | 638.07 |
| Frequency layout only | 572,379 | 585,192 | 88.3719% | 96.7380% | 80.0058% | 1,645.75 | 0 | 630.03 |
| Frequency layout + lookup | 502,525 | 512,497 | 88.8917% | 96.7560% | 81.0274% | 1,612.54 | 41.73 | 638.10 |
| Byte-cost layout only | 572,507 | 585,347 | 88.3757% | 96.7466% | 80.0048% | 1,645.93 | 0 | 630.03 |
| Byte-cost layout + lookup | 501,195 | 511,090 | 88.9122% | 96.7866% | 81.0378% | 1,612.45 | 41.68 | 638.07 |
| Mixed-prototype layout only | 572,838 | 585,779 | 88.3812% | 96.7522% | 80.0102% | 1,645.77 | 0 | 630.03 |
| Mixed-prototype layout + lookup | 500,136 | 510,113 | 88.7077% | 96.6854% | 80.7300% | 1,615.29 | 41.92 | 638.07 |
| Joint layout only | 572,796 | 585,790 | 88.3827% | 96.7570% | 80.0084% | 1,646.13 | 0 | 630.03 |
| Joint layout + lookup | 497,525 | 507,244 | 88.7824% | 96.6886% | 80.8762% | 1,614.20 | 41.83 | 638.07 |

The resident-index column counts logical GPU payload bytes for vectors,
graph, categorical bitplanes, and additional guidance and region arrays.
It excludes query buffers, per-query scratch, allocator reservations, and
other processes' allocations. One MiB is 1,048,576 bytes.

The fresh baseline is 6.44% below the established throughput reference.
The two-tag recall gap is 0.0118 percentage points and the one-tag gap is
0.0252 percentage points. Both reference and fresh measurements remain in
the record. The four-tile frequency lookup runs at 0.873 times the fresh
baseline throughput. Geometry lookup raises two-tag recall by 1.0344
percentage points and runs at 0.870 times baseline throughput.

| Configuration | Median caller batch ms | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---:|---:|---:|---:|
| Fresh baseline | 17.3715 | 17.2595 | 17.5726 | 0.0994 |
| Current binary, lookup disabled | 17.4594 | 17.3245 | 17.7380 | 0.1322 |
| Scattered lookup | 20.3856 | 19.9417 | 20.5618 | 0.2198 |
| Geometry layout only | 17.4547 | 17.4306 | 17.7639 | 0.1076 |
| Geometry lookup | 19.9616 | 19.9400 | 20.0955 | 0.0556 |
| Frequency layout only | 17.4709 | 17.2406 | 17.7665 | 0.1350 |
| Frequency lookup | 19.8995 | 19.5561 | 20.0624 | 0.1575 |
| Byte-cost layout only | 17.4670 | 17.4340 | 17.7809 | 0.1068 |
| Byte-cost lookup | 19.9523 | 19.8434 | 20.1846 | 0.0887 |
| Mixed-prototype layout only | 17.4570 | 17.4316 | 17.7991 | 0.1148 |
| Mixed-prototype lookup | 19.9946 | 19.9742 | 20.1008 | 0.0365 |
| Joint layout only | 17.4582 | 17.4425 | 17.6392 | 0.0658 |
| Joint lookup | 20.0995 | 20.0712 | 20.1503 | 0.0260 |

#### Final work and stage-cycle measurements

These measurements use the four-tile policy and the original replacement
threshold of 13. A tile is considered when its row mask is checked. An
opened tile has a nonzero mask and enters row and visited processing.
The emitted-candidate counter counts successful local insertions into the
candidate buffer. The cursor and visited structures control repeated work.

| Counter per query | Fresh baseline | Geometry lookup | Frequency lookup | Mixed-prototype lookup |
|---|---:|---:|---:|---:|
| Bridge rows requested | 1,757.92 | 1,767.90 | 1,767.88 | 1,765.09 |
| Queued bridge rows suppressed before loads | 0 | 73.06 | 72.99 | 56.94 |
| Bridge rows actually loaded | 1,646.87 | 1,613.03 | 1,612.54 | 1,615.29 |
| Logical bridge graph bytes loaded | 210,799.05 | 206,467.20 | 206,405.04 | 206,756.67 |
| Distinct local regions | 0 | 41.70 | 41.73 | 41.92 |
| Local region visit rounds | 0 | 53.51 | 54.02 | 53.38 |
| Local tiles considered | 0 | 203.65 | 206.21 | 204.09 |
| Local tiles opened | 0 | 85.58 | 84.18 | 70.16 |
| Rows in opened tiles | 0 | 2,717.57 | 2,636.98 | 2,205.39 |
| Local candidates emitted | 0 | 87.40 | 88.63 | 84.73 |
| Logical local directory bytes | 0 | 2,079.42 | 2,070.16 | 1,985.82 |

Suppressed queued rows and the difference in loaded rows measure different
events. The complete traversal changes after adding local candidates.
Geometry suppresses 73.06 queued rows and reduces actual loaded rows by
33.84 per query, or 2.06%. Logical bridge graph bytes count 128 bytes for
each loaded degree-32 row. Cache effects and DRAM transactions remain
unmeasured.

| Instrumented stage-cycle share | Fresh baseline | Geometry lookup | Frequency lookup | Mixed-prototype lookup |
|---|---:|---:|---:|---:|
| Initialization | 0.792% | 0.652% | 0.652% | 0.655% |
| First seed distances | 0.972% | 0.886% | 0.891% | 0.890% |
| Direct expansion and local lookup | 4.742% | 22.299% | 22.259% | 21.683% |
| Two-hop expansion | 86.386% | 68.835% | 68.852% | 69.367% |
| Candidate vector distances | 5.273% | 4.390% | 4.407% | 4.446% |
| Frontier sorting | 1.134% | 1.960% | 1.952% | 1.975% |
| Parent selection | 0.639% | 0.856% | 0.865% | 0.861% |
| Final filtering and output | 0.062% | 0.122% | 0.122% | 0.123% |

Each percentage uses the sum of eight instrumented per-CTA stage-cycle
totals for that configuration. Concurrent CTA execution and instrumentation
overhead affect these totals. Uninstrumented caller latency supplies the
throughput comparison. Direct expansion and local lookup share one timing
scope, so this measurement provides their combined cost.

The baseline kernel uses 78 registers per thread, 3,088 static shared bytes,
and 4,721 dynamic shared bytes per CTA. The grouped kernel uses 80 registers,
6,032 static shared bytes, and the same dynamic shared bytes. Runtime
occupancy inspection reports six active 128-thread CTAs per SM for both.
The additional local-memory allocation reported by the runtime rises from
8 to 40 bytes per thread. Hardware spill traffic remains unmeasured.

#### Final one-tile budget study

This sweep changes the local allowance from four tiles to one tile per
requested region per iteration. The replacement threshold stays at 13.
All other search parameters remain controlled. Each variant has ten timed
full-batch repetitions and a separate instrumented run. The byte-cost and
geometry layouts have identical physical permutations in this dataset.

| Configuration | Caller QPS | Resident QPS | Mixed recall | One-tag recall | Two-tag AND recall | Loaded bridge rows/query | Unique local regions/query | Resident index MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh baseline | 575,509 | 588,592 | 88.3721% | 96.7416% | 80.0026% | 1,646.45 | 0 | 616.44 |
| Current binary, lookup disabled | 569,680 | 582,434 | 88.3635% | 96.7242% | 80.0028% | 1,646.11 | 0 | 616.44 |
| Scattered lookup | 527,201 | 538,626 | 88.5188% | 96.7848% | 80.2528% | 1,639.11 | 42.44 | 630.81 |
| Geometry lookup | 530,793 | 542,009 | 88.5293% | 96.8046% | 80.2540% | 1,639.08 | 42.44 | 638.07 |
| Frequency lookup | 530,466 | 541,486 | 88.5544% | 96.8316% | 80.2772% | 1,637.67 | 42.43 | 638.10 |
| Mixed-prototype lookup | 530,563 | 541,592 | 88.4407% | 96.7282% | 80.1532% | 1,637.75 | 42.55 | 638.07 |
| Joint lookup | 528,431 | 539,561 | 88.5139% | 96.7884% | 80.2394% | 1,637.93 | 42.50 | 638.07 |

| Configuration | Median caller batch ms | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---:|---:|---:|---:|
| Fresh baseline | 17.3759 | 17.3311 | 17.6960 | 0.1192 |
| Current binary, lookup disabled | 17.5537 | 17.4394 | 17.7640 | 0.1032 |
| Scattered lookup | 18.9681 | 18.9363 | 19.0721 | 0.0356 |
| Geometry lookup | 18.8397 | 18.5194 | 18.9618 | 0.1212 |
| Frequency lookup | 18.8514 | 18.8133 | 19.1403 | 0.1026 |
| Mixed-prototype lookup | 18.8479 | 18.4851 | 18.8650 | 0.1089 |
| Joint lookup | 18.9240 | 18.6648 | 19.1100 | 0.1360 |

All 70 timed output arrays and seven instrumented output arrays pass the
independent filter, duplicate-ID, and full-result checks. Routed seeds match
the current control. Every local-state overflow counter is zero.

One-tile geometry lookup reaches both established per-family recall targets
and runs at 0.922 times its fresh baseline throughput. Frequency grouping
adds 0.0270 percentage points of one-tag recall and 0.0232 points of two-tag
recall over geometry at nearly the same throughput. Its net bridge-load
reduction against the fresh baseline is 0.53%. The smaller budget reduces
lookup overhead and also reduces the amount of graph work it replaces.

#### Final aggressive bridge-suppression diagnostic

This experiment retains four local tiles and lowers the replacement
threshold to one. A parent can suppress its queued bridge rows after finding
a local candidate. The sparse-parent trigger stays at 13. This policy tests
how much throughput is available when local results replace more graph
exploration. Each variant has two warmups, five timed full-batch repetitions,
and a separate instrumented run.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/33_benchmark_leaf_attribute_layouts.py \
  --baseline-command /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/A_baseline/command.json \
  --binary build/search_b_grouped_fast \
  --profile-binary build/search_b_grouped_fast_profile \
  --baseline-profile-binary build/search_b_profile \
  --layouts /data1/ali/navix-leaf-physical-grouping_20261208/layouts \
  --regions /data1/ali/navix-feature-group-study_20261207/regions_kmeans256_feature32_final4 \
  --gpu 3 --pairs 1 --methods geometry caps prototypes \
  --local-only --tile-budget 4 --bridge-threshold 1 \
  --output /data1/ali/navix-leaf-physical-grouping_20261208/final_policy_budget4_threshold1
```

| Configuration | Caller QPS | Resident QPS | Mixed recall | One-tag recall | Two-tag AND recall | Loaded bridge rows/query | Unique local regions/query | Resident index MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh baseline | 576,477 | 589,497 | 88.3784% | 96.7524% | 80.0044% | 1,646.55 | 0 | 616.44 |
| Current binary, lookup disabled | 573,465 | 586,504 | 88.3786% | 96.7572% | 80.0000% | 1,645.74 | 0 | 616.44 |
| Scattered lookup | 751,091 | 773,540 | 76.5390% | 75.1696% | 77.9084% | 890.08 | 38.78 | 630.81 |
| Geometry lookup | 768,895 | 792,303 | 76.5080% | 75.1188% | 77.8972% | 889.85 | 38.78 | 638.07 |
| Frequency lookup | 773,350 | 796,932 | 75.8176% | 73.9676% | 77.6676% | 879.70 | 38.96 | 638.10 |
| Mixed-prototype lookup | 741,144 | 762,785 | 77.3320% | 76.4064% | 78.2576% | 938.23 | 40.14 | 638.07 |

| Configuration | Median caller batch ms | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---:|---:|---:|---:|
| Fresh baseline | 17.3468 | 17.3290 | 17.3680 | 0.0128 |
| Current binary, lookup disabled | 17.4379 | 17.2307 | 17.4491 | 0.0834 |
| Scattered lookup | 13.3140 | 13.2514 | 13.5669 | 0.1153 |
| Geometry lookup | 13.0057 | 12.9940 | 13.0242 | 0.0101 |
| Frequency lookup | 12.9307 | 12.9228 | 12.9715 | 0.0175 |
| Mixed-prototype lookup | 13.4926 | 13.4812 | 13.5061 | 0.0085 |

All 30 timed output arrays and six instrumented arrays pass independent
eligibility, uniqueness, and full-result checks. Routed seeds match and
local-state overflow counts are zero. The frequency variant reduces loaded
bridge rows by 46.57% and reaches 1.342 times fresh-baseline throughput.
Its one-tag recall falls by 22.7848 percentage points and two-tag recall
falls by 2.3368 points. Those recall losses fail the matched-recall target.

#### Findings from this experiment

1. **Physical attribute grouping is implemented.** Each row has one home
   inside its existing geometric leaf. The GPU uses flat tile directories,
   exact row masks, warp-parallel scans, resumable cursors, and parallel
   bridge-queue compaction. All five layouts are runnable.
2. **The frequency and prototype layouts make different trade-offs.**
   Prototype tiles reduce two-tag tile survival by 12.4% in the complete
   directory diagnostic. Frequency grouping offers slightly higher recall
   than geometry under the one-tile policy. Their measured QPS ranges
   overlap closely.
3. **The cost-driven rule selects zero cuts.** Its measured result preserves
   the geometry layout. With cheap exact categorical words, split metadata
   and additional partial tiles consume the modeled savings. This outcome
   is specific to the supplied attributes and sampled build-time filters.
4. **The original replacement policy leaves most bridge work in place.**
   Four-tile geometry lookup reduces loaded rows by 2.06% while considering
   about 204 local tiles per query. One-tile frequency lookup reduces loaded
   rows by 0.53%. The additional directory, mask, cursor, visited, and
   candidate operations consume more caller time than these savings recover.
5. **Fixed-leaf ordering has a coverage limit.** A two-tag query has only
   2.90 eligible rows per eligible leaf on average in the whole-database
   diagnostic. Only 1.10% of leaves contain at least 13 matches. Reordering
   a leaf preserves its members and ground-truth coverage. The earlier
   routing oracle's first 32 leaves contain 39.77% of true two-tag neighbors
   on average. Cross-region graph exploration supplies further candidates.
6. **Aggressive replacement removes useful exploration.** Threshold one
   eliminates almost half of loaded bridge rows and produces substantial
   recall loss. The local results provide insufficient evidence that the
   removed paths contain no closer matches.
7. **The measured GPU optimization is queue compaction.** Replacing the
   serial compactor with warp ballots raised the early geometry-lookup
   throughput by about 46%. Final corrected runs include GPU output-ID
   restoration. Local lookup still runs below the fresh baseline.

The fastest tested new operating point whose mean recall reaches both
established family targets is one-tile geometry lookup at 530,793 caller
QPS. One-tile frequency grouping reaches 530,466 QPS with slightly higher
recall in both families. The established 615,292-QPS setting remains the
comparison reference. These experiments demonstrate no matched-recall
throughput gain and provide no evidence for the 2x stretch target.

These are development measurements on the original mixed categorical
workload and a shared A6000. Numerical predicates have differential
correctness coverage, and the builder accepts optional FP32 columns.
Grouping throughput for numerical, timestamp, string, and larger expression
workloads remains unmeasured in this experiment. The general typed CUDA
expression evaluator, sparse high-cardinality serving index, adaptive
regional policy, and certified GPU stopping remain pending. Hardware DRAM
traffic, achieved occupancy, and hardware stall breakdowns also remain
unmeasured. Runtime resource occupancy is recorded above.

#### Raw measurements and reproducibility records

All final artifacts are under
`/data1/ali/navix-leaf-physical-grouping_20261208/`.

- `final_fast_budget4/summary.json` and `final_fast_budget4/raw_repetitions.csv`
  contain all four-tile controls, timings, validation results, and work
  counters.
- `final_fast_budget1/summary.json` and `final_fast_budget1/raw_repetitions.csv`
  contain the smaller-budget study.
- `final_policy_budget4_threshold1/summary.json` and its
  `raw_repetitions.csv` contain the aggressive-replacement diagnostic.
- `final_ablation.csv` combines the 26 configuration entries across the
  three final sweeps. It includes caller and resident QPS, recall gaps,
  baseline speed ratios, timing variation, work counters, and resident
  index payload sizes.
- `final_raw_repetitions.csv` combines all 230 final timed repetitions.
  Each row identifies its sweep, variant, native run, and repetition.
- `final_correctness_summary.json` records validation across 25,600,000
  returned IDs from 230 timed batches and 26 instrumented batches. All
  filter-violation, duplicate-ID, short-result, empty-result, and region
  state-overflow counts are zero. The mixed workload has ten eligible
  neighbors per query. Short and empty result behavior needs separate
  serving-workload evaluation.
- Each native run directory contains its exact `command.json`,
  `run_manifest.json`, `timings.json`, output predictions, routed seed
  diagnostics where applicable, and console log. Each sweep contains
  per-second GPU utilization, allocation, clock, and temperature monitoring.
- Each final sweep's `input_sha256` maps executable, dataset, graph,
  predicate, reference, and layout-manifest paths to their hashes.
  `layouts/build_manifest.json` records construction parameters and layout
  hashes. `source_provenance.json` records current source hashes and software
  versions.

The recorded environment uses Python 3.14.4, NumPy 2.5.4, CUDA 12.9.86,
GCC 13.3.0 for host compilation, CMake 3.28.3, and NVIDIA driver 615.71.09.
The measured GPU UUID is `GPU-d1a29adc-8045-231c-bd87-9f2ee0518c3b`.
The final correctness suite was rerun after the benchmarks and again passed
all 33 tests. Its six warnings concern Python's deprecated dynamic-module
loader. Python syntax checks and `git diff --check` also pass.


## Experiment 10 — exact edge-position masks before bridge-row loads

### Question and decision

This experiment asks whether exact attribute masks over graph edge positions
can reduce the expensive two-hop stage while preserving the original graph's
search quality. Each mask identifies matching neighbors before their packed
edge IDs are read. The hypothesis concerns per-query graph work and GPU
memory access.

The established comparison reference is 615,292 caller QPS, 88.394% mixed
recall, 96.772% one-tag recall, and 80.016% two-tag AND recall. This entry also
reports an interleaved fresh baseline for each sweep. Every performance run
uses all 1,000,000 base vectors and all 10,000 queries in their original order.
The two measured sweeps contain 100 uninstrumented timed batches and ten
separate instrumented batches.

The fastest tested mask configuration reaches 544,944 caller QPS against
574,078 QPS in its fresh baseline. The measured speed ratio is 0.9492.
Its one-tag recall is 96.7372% and its two-tag recall is 79.9994%. The
corresponding fresh baseline recalls are 96.7600% and 80.0074%. This
experiment yields a negative throughput result. The 2x target remains open.

### Construction and inference

A graph row has 32 ordered outgoing neighbor slots. For every indexed
attribute and graph row, allocate one unsigned 32-bit word. Bit i is set
exactly when the neighbor in slot i carries that attribute. Construct these
words from the raw graph IDs and the original per-row categorical metadata
before packing Bloom signatures into the graph edges. Duplicate metadata
entries are absorbed by the bitwise OR operation. Invalid graph targets
contribute zero bits.

For example, suppose the first four neighbors of a bridge row have attributes
as follows. Bit zero refers to the first listed neighbor.

| Edge slot | Neighbor ID | Attributes |
|---|---:|---|
| 0 | 100 | red, ball |
| 1 | 200 | red |
| 2 | 300 | ball |
| 3 | 400 | red, ball |

The low four bits of the red word are `1011` and the ball word is `1101`.
Their AND is `1001`. The GPU can load edge slots 0 and 3 directly for
`red AND ball`. The same-row condition follows from matching bit positions.
The red-only neighbor and ball-only neighbor contribute different positions.

Construct a flat attribute-ID-to-slot map. A configurable memory budget
includes both this map and all mask words. If every attribute fits, index
all attributes. Otherwise select attributes by descending metadata frequency
with attribute ID as a deterministic tie breaker, then assign selected slots
in increasing attribute-ID order. The experiment uses a 256 MiB cap.
All 50 workload attributes fit. This selection uses base metadata.

The two tested address layouts are `words[row][attribute_slot]` and
`words[attribute_slot][row]`. Query initialization maps each descriptor's
categorical IDs to index slots once and stores those slots in CTA shared
memory. During bridge traversal, warp lanes load different categorical
words concurrently. The common one-condition or two-condition path uses
shuffle operations. Larger supported clauses use warp AND or OR reductions.
AND intersects words inside a conjunction. OR joins alternatives, and DNF
ORs the resulting clause masks. Apply the current edge-budget mask before
reading graph IDs.

A condition whose attribute lacks an indexed mask contributes all possible
bits. Numeric conditions also contribute a conservative all-bits mask and
are evaluated with the existing exact row evaluator after loading surviving
edge IDs. If every categorical condition is indexed and all clauses contain
zero numeric conditions, the resulting mask proves the entire predicate.
The optimized traversal then reuses that proof to skip redundant categorical
row checks for bridge candidates. Seed routing, direct expansion, and result
validation continue to use the baseline exact predicate logic.

Every emitted candidate still passes the existing visited and traversed-node
checks, candidate emission limit, distance scoring, and frontier selection.
The test uses the baseline graph topology, neighbor slot order, centroid
routing view, and search parameters. All recorded native runs have identical
routed seed IDs. Inter-warp scheduling and atomic candidate emission produce
small recall differences between repeated batches.

There are three activation settings.

| Runtime option | Behavior |
|---|---|
| `--bridge-position-masks 0` | Disables the experimental mask path |
| `--bridge-position-masks 1` | Consults masks for all generic predicates |
| `--bridge-position-masks 2` | Consults masks for multi-category conjunctions or multi-clause DNF when legacy categorical OR mode is off |
| `--bridge-mask-budget-mib 256` | Caps the map plus indexed words at 256 MiB |
| `--bridge-mask-attribute-major 0` | Uses row-major words |
| `--bridge-mask-attribute-major 1` | Uses attribute-major words |

Mode 2's measured mixed batch activates masks on its two-tag half. The
separate `search_b_masks` target compiles `NAVIX_BRIDGE_POSITION_MASKS=1`.
Its profiling companion adds `NAVIX_PROFILE_STAGES=1`. Runtime activation
is opt-in. The disabled control measures the experimental binary's overhead.

### Changed code paths

| Path | Responsibility |
|---|---|
| `kernel/build_bridge_position_masks.hpp` | CPU construction, deterministic budgeted attribute selection, and both word layouts |
| `kernel/bridge_position_masks.cuh` | Device representation, conservative mask algebra, and warp-parallel mask evaluation |
| `kernel/host_runtime_utils.hpp` | CLI validation, construction before edge annotation, device upload, context setup, build timing, and memory accounting |
| `kernel/device_specializations.cuh` | Bridge-mask fields in the existing filter context |
| `kernel/search_single_cta_jit.cuh` | Query-local attribute-slot preparation and exact-mask detection |
| `kernel/device_common_jit.cuh` | Mask checks before bridge adjacency fetches, exact categorical proof reuse, and load counters |
| `kernel/stage_profiler.cuh` and `kernel/driver_b.cu` | Export mask rows checked, mask rows rejected, and words loaded |
| `kernel/test_bridge_position_masks.cu` | Independent CPU and GPU differential checks |
| `CMakeLists.txt` | Separate timing, profiling, and correctness targets |
| `scripts/35_benchmark_bridge_position_masks.py` | Full-shape checks, reversed-order paired sweeps, validation of every output, raw timing CSV, source hashes, and seed equality checks |

### Inputs, timing, and hardware

The workload has 5,000 one-tag queries and 5,000 real two-tag conjunctions.
It uses the existing 50 categorical attributes, 128-dimensional SIFT
vectors, 256 coarse centroids, degree-32 shared graph, 32-bit packed edges,
`itopk=64`, 32 routed seeds, iteration cap 24, search width four, and emission
cap 76. Region lookup and two-hop Bloom row summaries are disabled.

Each native speed run uses two warmups and five timed repetitions. Each
configuration runs twice, with the second sweep reversing configuration
order. Caller QPS is 10,000 divided by the median complete-batch caller
latency across all ten repetitions. Resident QPS uses the resident pipeline
median. Both include online centroid routing and the applicable mask work.
Index construction and upload are setup costs. Every output is checked
independently after timing. Each configuration also has one separately
instrumented full-batch run for search-work counters.

Recall preserves the established reference and tie-aware metric. Its
mixed denominator is 100,000 neighbor slots and each family's denominator
is 50,000. Returned IDs outside the supplied top ten receive tie credit when
their FP64 squared-L2 distance is at most the reference kth distance plus
1e-9. This experiment reuses the published-reproduction reference. New
exhaustive FP64 truth for additional predicate families remains pending.

The GPU is physical device 3, an NVIDIA RTX A6000 with 84 SMs and UUID
`GPU-d1a29adc-8045-231c-bd87-9f2ee0518c3b`. Other processes retain about
34 GiB of device allocations. The optimized monitor has 196 samples,
including 0% GPU utilization between benchmark bursts. These measurements
use the shared device under the recorded conditions. Per-second monitoring
has limited resolution for concurrent activity. The approximately 574K
fresh baseline is 6.7% below the established 615,292-QPS reference. The
interleaved fresh result supplies the controlled speed ratio.

The environment is Python 3.14.4, NumPy 2.5.4, CUDA 12.9.86, host GCC 13.3,
CMake 3.28.3, and NVIDIA driver 615.71.09. Source, input, and binary hashes
are in each sweep's `summary.json` and each native run's manifest.

### Initial prototype

The first implementation used row-major words and repeated some exact
categorical checks after mask filtering. Both activation modes were tested.
Each row below aggregates ten timed full-batch repetitions. Bridge counters
come from the separate instrumented pass.

| Configuration | Caller QPS | Resident QPS | Mixed recall | One-tag recall | Two-tag AND recall | Bridge rows loaded/q | Index payload MiB |
|---|---|---|---|---|---|---|---|
| Fresh baseline | 572,286 | 585,167 | 88.3798% | 96.7550% | 80.0046% | 1646.22 | 616.44 |
| Mask binary, disabled | 571,408 | 584,289 | 88.3812% | 96.7618% | 80.0006% | 1646.70 | 616.44 |
| Initial masks, all queries | 471,234 | 480,015 | 88.3781% | 96.7482% | 80.0080% | 1510.03 | 807.17 |
| Initial masks, conjunctions | 512,586 | 522,913 | 88.3792% | 96.7558% | 80.0026% | 1551.04 | 807.17 |

| Configuration | Median caller ms | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---|---|---|---|
| Fresh baseline | 17.473772 | 17.386962 | 17.660143 | 0.101711 |
| Mask binary, disabled | 17.500641 | 17.463888 | 17.739885 | 0.080114 |
| Initial masks, all queries | 21.220885 | 20.553419 | 21.337452 | 0.282871 |
| Initial masks, conjunctions | 19.508920 | 19.472398 | 19.836708 | 0.102421 |

### Optimized mask layouts and exact proof reuse

The next version moved attribute-slot lookups into query initialization,
loaded a clause's words concurrently across warp lanes, and reused exact
categorical mask proofs. Both word layouts and both activation modes were
tested. This sweep contains 60 timed full-batch repetitions and six profiles.

| Configuration | Caller QPS | Resident QPS | Mixed recall | One-tag recall | Two-tag AND recall | Bridge rows loaded/q | Index payload MiB |
|---|---|---|---|---|---|---|---|
| Fresh baseline | 574,078 | 587,214 | 88.3837% | 96.7600% | 80.0074% | 1646.55 | 616.44 |
| Mask binary, disabled | 565,994 | 578,786 | 88.3763% | 96.7480% | 80.0046% | 1646.34 | 616.44 |
| All queries, row-major | 522,304 | 533,102 | 88.3737% | 96.7442% | 80.0032% | 1509.38 | 807.17 |
| All queries, attribute-major | 517,511 | 528,299 | 88.3781% | 96.7530% | 80.0032% | 1509.36 | 807.17 |
| Conjunctions, row-major | 544,944 | 556,784 | 88.3683% | 96.7372% | 79.9994% | 1551.18 | 807.17 |
| Conjunctions, attribute-major | 538,804 | 550,208 | 88.3801% | 96.7602% | 80.0000% | 1550.63 | 807.17 |

| Configuration | Median caller ms | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---|---|---|---|
| Fresh baseline | 17.419223 | 17.386505 | 17.708966 | 0.108672 |
| Mask binary, disabled | 17.668018 | 17.346454 | 17.744519 | 0.107350 |
| All queries, row-major | 19.145933 | 18.653661 | 19.228067 | 0.154229 |
| All queries, attribute-major | 19.323261 | 18.899904 | 19.362080 | 0.157113 |
| Conjunctions, row-major | 18.350524 | 18.302559 | 18.499892 | 0.059522 |
| Conjunctions, attribute-major | 18.559634 | 18.269187 | 18.642623 | 0.125249 |

The mask index adds exactly 200,000,200 bytes, or 190.735 MiB. The indexed
vector, graph, bitplane, and guidance payload increases from 646,382,100 to
846,382,300 bytes. These payload figures exclude per-query scratch buffers,
allocator overhead, and externally allocated GPU memory. Timed-run CPU mask
construction takes between 641.976 and 830.936 ms in the optimized sweep.
Peak construction memory remains unmeasured.

The baseline kernel uses 78 registers, 3,088 static shared bytes, eight local
bytes, and 4,721 dynamic shared bytes. The mask kernel uses 80 registers,
3,232 static shared bytes, 16 local bytes, and 4,721 dynamic shared bytes.
The runtime resource calculation gives six active CTAs per SM for both.
Achieved occupancy requires hardware profiling.

All configurations open zero additional geometric regions and scan zero
local tiles. Their navigation remains unrestricted shared-graph traversal.
The bridge-row and payload columns above provide the relevant ablation
measurements for this experiment.

### Actual bridge-load counters and interpretation

The following are per-query means across the complete mixed workload.

| Configuration | Bridge rows requested/q | Masks checked/q | Rows rejected by mask/q | Mask words loaded/q | Graph edge entries loaded/q | Logical bridge graph bytes/q | Instrumented two-hop cycles/q |
|---|---|---|---|---|---|---|---|
| Fresh baseline | 1757.72 | 0.00 | 0.00 | 0.00 | 52689.69 | 210758.76 | 2,763,057 |
| Mask binary, disabled | 1757.60 | 0.00 | 0.00 | 0.00 | 52682.97 | 210731.87 | 2,720,880 |
| All queries, row-major | 1757.74 | 1646.09 | 136.70 | 2493.59 | 2342.34 | 9369.36 | 5,074,508 |
| All queries, attribute-major | 1757.41 | 1646.05 | 136.69 | 2493.51 | 2341.77 | 9367.08 | 5,076,100 |
| Conjunctions, row-major | 1757.93 | 847.48 | 95.73 | 1694.95 | 26423.06 | 105692.23 | 3,890,512 |
| Conjunctions, attribute-major | 1757.34 | 847.33 | 95.73 | 1694.66 | 26409.66 | 105638.63 | 3,896,447 |

All-query row-major masks reject 136.70 of 1,646.09 tested bridge rows per
query, about 8.30%. The other roughly 91.70% still contain at least one
matching slot and require a graph-row access. Requested logical bridge edge
bytes fall from 210,758.76 to 9,369.36 per query, while loaded rows fall from
1,646.55 to 1,509.38. A sparse surviving slot can still fetch an entire cache
sector. The logical-byte counter counts requested edge elements. Hardware
DRAM traffic requires Nsight measurement.

The fastest conjunction-only row-major variant loads 1,551.18 bridge rows
per query, a 5.79% reduction against its fresh baseline. Its logical bridge
edge bytes are 105,692.23 per query. It also loads 1,694.95 mask words per
query. These words add another address-dependent stage before graph ID
fetches. The mask table's 190.735 MiB footprint also consumes cache capacity.
The throughput measurements show that the eliminated edge work fails to
recover the added mask-path cost in these tested configurations. Separating
cache traffic, instruction overhead, and dependency stalls requires hardware
profiling.

Instrumented two-hop cycles increase from about 2.76 million to 5.07 million
per query with all-query row-major masks and to 3.89 million with
conjunction-only masks. Instrumentation adds global atomic counters and
materially affects execution time. These stage-cycle figures describe the
instrumented runs. Published caller and resident QPS use the separate
uninstrumented repetitions. The mask-rejection counter records rows skipped
before adjacency loads. The existing region-avoidance counter measures
bridge suppression by region lookup.

Against the optimized sweep's fresh baseline, the fastest mask version loses
5.08% caller throughput, 0.0228 percentage points of one-tag recall, and
0.0080 points of two-tag recall. Its throughput is 11.43% below the established
615,292-QPS reference. The exact mask differential tests have zero false
negatives. The small ANN recall differences coexist with concurrent
budgeted candidate emission. This sweep supplies no matched-recall speedup.

### Build, test, and reproduce

Run from `/home/ali/GPU-Graph-FilteredSearch`.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/data2/ali/envs/cuvs-cpp-129/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCUDAToolkit_ROOT=/data2/ali/envs/cuvs-cpp-129

cmake --build build --target \
  test_bridge_position_masks search_b_masks search_b_masks_profile \
  search_b_corrected search_b_profile -j 2

CUDA_VISIBLE_DEVICES=3 build/test_bridge_position_masks
build/test_bridge_position_masks --cpu-only

CUDA_VISIBLE_DEVICES=3 \
NVCC=/data2/ali/envs/cuvs-cpp-129/bin/nvcc \
CUDA_PATH=/data2/ali/envs/cuvs-cpp-129 \
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_feature_regions.py scripts/test_typed_predicates.py \
  scripts/test_generic_predicates.py scripts/test_leaf_attribute_layouts.py

/data2/ali/envs/cuvs-cpp-129/bin/python -m py_compile \
  scripts/35_benchmark_bridge_position_masks.py

git diff --check
```

Reproduce the optimized full-workload ablation with a new output directory.
The command template supplies the exact data, graph, predicate, centroid,
offset, and ground-truth paths described below. The driver enforces the full
1M-by-128 base shape and 10K-by-128 query shape.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python -u \
  scripts/35_benchmark_bridge_position_masks.py \
  --baseline-command /data1/ali/navix-feature-group-study_20261207/ablation_sparse_cursor_v2/A_baseline/command.json \
  --binary build/search_b_masks \
  --profile-binary build/search_b_masks_profile \
  --baseline-profile-binary build/search_b_profile \
  --output /data1/ali/navix-bridge-position-masks_20261208/cache_layouts_reproduce \
  --gpu 3 --pairs 2 --layouts row attribute --modes 1 2
```

The original completed run used `cache_layouts_v2` as its output directory.
The original initial prototype command used `initial`, the corresponding
initial source snapshot, and the same arguments through `--pairs 2`.
Its script predates the `--layouts` and `--modes` options. Preserved source
and executable snapshots allow those historical native runs to be replayed.
A first optimized launch in `cache_layouts` exited during CLI parsing while
the rebuild was still running. Its old binary rejected the new layout flag.
That launch produced zero timed measurements. `cache_layouts_v2` began after
the rebuild completed.

A direct native invocation for the optimized conjunction-only row-major
configuration is as follows. Repeating it with the baseline executable and
mask mode zero supplies the native baseline command. The paired driver
above also reverses configuration order and validates every output.

```bash
CUDA_VISIBLE_DEVICES=3 build/search_b_masks \
  --dataset /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/dataset \
  --index /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cagra_index.bin \
  --ground-truth /data1/ali/navix-feature-group-study_20261207/baseline/truth_reordered.i64 \
  --query-dnf /data1/ali/navix-generic-version-retest_20261207/matched_mixed_generic/query.dnf \
  --centroids /data1/ali/navix-leaf-scan-experiments/artifacts/centroids.f32 \
  --cluster-offsets /data1/ali/navix-generic-version-retest_20261207/centroid_ordered_base/cluster_offsets.u32 \
  --output /data1/ali/navix-bridge-position-masks_20261208/native_reproduce \
  --run-name native_reproduce \
  --seed-mode guided --timing-mode complete-batch --arm-id B --block-id 0 \
  --protocol-sha256 beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b \
  --queries 10000 --itopk 64 --seed-pickup 32 --cap 24 \
  --search-width 4 --emit-cap 76 --warmup 2 --repetitions 5 \
  --strict-unsorted-queries 1 --filter-mode generic --edge-bits 32 \
  --hop2-bloom 0 --region-layout none --dump-routed-seeds 1 \
  --bridge-position-masks 2 --bridge-mask-budget-mib 256 \
  --bridge-mask-attribute-major 0
```

### Correctness and scope

The CPU-only and CPU/GPU mask executables each pass 3,492,000 independent
edge comparisons. They cover both layouts, all-attribute and budget-capped
indexes, 257 attributes, conjunctions, OR, bounded mixed DNF, numeric ranges,
NaN, duplicate metadata, disjoint-row conjunctions, invalid graph IDs,
zero/13/32 edge budgets, zero memory budget, and capped construction for a
million-attribute schema. Mask false negatives and GPU mismatches are zero.
The high-cardinality case checks the additional mask builder's memory cap.
High-cardinality CUDA metadata serving still needs its separate sparse-index
implementation.

All 100 timed batches and ten instrumented batches pass independent
predicate, uniqueness, and full-result checks across 11,000,000 returned IDs.
Filter violations, duplicate IDs, short-result queries, and empty-result
queries are zero. This workload has at least ten eligible vectors per query.
Serving-performance validation of zero-match and fewer-than-ten-match
workloads remains pending. Routed seeds are identical across variants.

The four existing predicate and layout test modules pass all 33 tests. Six
warnings concern Python's deprecated dynamic-module loader. The first rerun
omitted the explicit NVCC environment and failed four CuPy compilation tests
because the compiler path was unavailable. Setting the NVCC and CUDA_PATH
variables shown above completes all tests. The Python syntax check and
tracked diff whitespace check pass. All 20 optimized input, source, and
binary hashes were independently recomputed and matched their records.

Throughput in this experiment is measured for the original mixed categorical
workload. Numeric and DNF masks have differential correctness coverage.
Their full-workload throughput remains unmeasured here. The generic CUDA
serving engine supports its existing bounded descriptor with categorical
IDs and inclusive FP32 ranges. The typed CPU reference covers additional
operators and types. General typed CUDA expressions, exact 64-bit timestamp
serving, sparse high-cardinality serving, adaptive regional search, and
certified GPU stopping remain pending.

### Raw measurements and audit records

Artifacts are under `/data1/ali/navix-bridge-position-masks_20261208/`.

- `initial/summary.json` and `initial/raw_repetitions.csv` contain 40 timed
  repetitions and four separate profiles for the first prototype.
- `cache_layouts_v2/summary.json` and `cache_layouts_v2/raw_repetitions.csv`
  contain 60 timed repetitions and six profiles for the optimized layouts.
- `final_ablation.csv` combines all ten configuration entries with caller
  and resident QPS, recall by family, recall gaps, baseline speed ratios,
  bridge and mask counters, latency variation, and index payload bytes.
- `final_raw_repetitions.csv` contains all 100 raw timed repetitions.
- `final_correctness_summary.json` records batch counts and validation totals.
- `regression_tests.log` contains the successful 33-test rerun.
- Every native run directory contains `command.json`, `run_manifest.json`,
  `timings.json`, `console.log`, all per-repetition prediction IDs, and routed
  seeds. Each sweep contains `gpu_monitor.csv`. The summary's SHA-256 map
  and the native manifests record input and executable identities.
- `initial_sources/` and `cache_layout_sources/` preserve the source and
  executables used by the two development versions.

These are development measurements on the original reproduction workload.
Held-out workload claims and the 2x stretch target require further evidence.


## 2026-12-08 — Provably empty bridge rows, complete-row decisions

### Experiment definition

The established reference remains 615,292 caller QPS, approximately 16.25 ms,
96.772% one-tag recall and 80.016% two-tag AND recall. A fresh same-GPU run
supplies the experimental denominator. The target is at most 10.00 ms for the
original unsorted 10,000-query mixed batch, while meeting both family recall
floors and producing zero filter violations.

Every run uses the full SIFT1M database, the original degree-32 graph, width 4,
itopk 64, cap 24, 32 routed seeds, and emission cap 76. Seed routing, graph
neighbor order and query order follow the baseline. Local-leaf lookup and the
expanded two-hop cache are disabled. Additional generated workloads retain
all one million vectors and all 10,000 queries in their original order.

The new decision happens separately for each bridge row before its adjacency
prefetch. A categorical summary stores the exact 32-bit mask of destination
slots having an indexed attribute. AND intersects slot masks. OR unions them.
For example, masks with A only in slot 3 and B only in slot 19 have an empty
intersection. Each selected numeric column stores the minimum and maximum
non-NaN destination value for a row. Disjoint inclusive FP32 ranges reject the
row. Overlapping ranges retain all valid slots for that numeric condition.
Unknown summaries retain all valid slots. A NOT summary can be complemented
only when it represents exact truth under the operator's null semantics.

Only a zero complete-row mask skips an adjacency read. A surviving row runs
the original edge loop, Bloom checks, exact predicate checks, visited handling
and emission logic. This differs from the preceding slot-mask experiment,
which could suppress individual slots and bypass some exact checks.

Dense categorical metadata costs 4,000,000 bytes per selected attribute at one
million rows. Selection uses base-data frequency, independent of answers.
Valid-slot masks cost another 4,000,000 bytes. Each selected FP32 numeric
column costs 8,000,000 bytes for row bounds. A 256 MiB metadata budget limits
construction. Arbitrary unindexed conditions continue through the existing
exact evaluator.

A, B and C respectively run the original binary, the modified binary with
pruning disabled, and the modified binary with real metadata enabled. Two
warmups and five timed repetitions run per native invocation. Two alternating
A/B/C and C/B/A sweeps yield ten timed repetitions per configuration.
Instrumented profiles and traces run separately from speed measurements.

The trace records queue-selected row IDs, prefetch decisions, consumption
order, exact eligible slots before visited checks, observed fresh slots,
successful visited insertions, emitted slots, output positions and emission
budget clipping. It separately counts unused one-row-ahead prefetches.
Independent CPU checks evaluate the original graph destinations. The oracle
replay reads the same trace in both variants and skips only rows recorded as
empty. It uses trace eligibility and emission decisions that serving queries
do not have. Its timing is a candidate-stage diagnostic.

All artifacts for this experiment live under
`/data1/ali/navix-bridge-empty-rows_20261208/`. Results, exact commands and the
scope of deterministic replay are recorded below after validation.

### Measured original mixed workload

The GPU was an RTX A6000 with UUID
`GPU-d1a29adc-8045-231c-bd87-9f2ee0518c3b`, exposed as physical GPU 3.
Other processes held about 34 GiB of its memory. They were idle during the
observed measurements. Each sweep records GPU utilization and clocks.
These measurements use the same GPU for all three variants.

Recall values below are means across ten uninstrumented repetitions. Times
are median full-batch caller times. Bridge counters come from separate
instrumented runs and are per query. The rejected counter counts suppressed
adjacency prefetches within that run, including a possible unused lookahead.

| Configuration | Caller QPS | Batch ms | One-tag recall % | Two-tag AND recall % | Rows tested | Rows proven empty / loads avoided | Adjacency loads issued | Additional index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Established reference | 615,292 | ~16.25 | 96.772 | 80.016 | unmeasured | unmeasured | ~1,647 | 0 |
| A, original kernel, fresh | 575,147 | 17.386854 | 96.7368 | 80.0030 | 0 | 0 | 1,646.5015 | 0 |
| B, modified kernel, switch off | 568,968 | 17.575668 | 96.7702 | 80.0020 | 0 | 0 | 1,646.2375 | 0 |
| C, live empty-row pruning | 398,329 | 25.104902 | 96.7302 | 80.0076 | 1,646.0744 | 136.7112 | 1,509.3632 | 204,000,200 |

The fresh A measurement supplies the speed comparison denominator. C adds
7.7180485 ms relative to A and 7.5292345 ms relative to B. The disabled code
change adds 0.188814 ms relative to A. Live pruning finishes 15.104902 ms
above the 10.00 ms target. A finishes 7.3868535 ms above it.

Neither fresh A nor C meets both historical family recall floors. A is below
the one-tag floor by 0.0352 percentage points and the two-tag floor by 0.0130.
C is below them by 0.0418 and 0.0084 percentage points respectively.
The established reference retains its historical values.

| Configuration | Caller min–max ms | Caller standard deviation ms | GPU-resident QPS | Mixed recall % | Resident index payload bytes |
|---|---:|---:|---:|---:|---:|
| A | 17.190483–17.602316 | 0.122614 | 588,192 | 88.3699 | 646,382,100 |
| B | 17.536268–17.674959 | 0.036172 | 581,749 | 88.3861 | 646,382,100 |
| C | 24.659473–25.351793 | 0.277484 | 404,559 | 88.3689 | 850,382,300 |

Payload accounting includes vectors, graph IDs, categorical bitplanes and
the guidance/summary arrays. Request buffers, allocator overhead and CUDA
library workspaces fall outside this payload count. The additional resident
payload of C is 194.5507 MiB. Its first measured launch spent 680.248 ms
building the selected categorical masks and the empty-row summaries on CPU.
The build log's `bytes` field reports categorical storage separately from
the `[BRIDGE_EMPTY_BUILD]` valid-slot and numeric-summary storage.

### Opportunity measured on actual baseline bridge visits

The native trace records every selected lookahead row and every consumed
row. Query index and iteration are implicit in its `[10000,24,128]` layout.
Each 40-byte record contains the bridge ID, exact eligible-slot mask,
new-slot mask observed before visited insertion, attempted-slot mask,
successful insertion mask, emitted-slot mask, output offset, consumption
ticket, edge budget and claim/prefetch/consume/budget flags. Popcount gives
the requested candidate counts. Candidate buffers before and after each
bridge stage preserve the actual output order.

The following table uses baseline traces. The mixed categorical trace has
16,353,632 consumed rows, including 1,364,992 predicate-empty rows. This is
8.3467% of consumed rows, or 136.4992 empty consumed rows per query.

| Family | Queries | Consumed rows/query | Exactly empty % | Empty consumed rows/query | Removable issued prefetches/query | Nonempty rows with only visited matches % |
|---|---:|---:|---:|---:|---:|---:|
| One tag | 5,000 | 1,576.8358 | 5.1724 | 81.5598 | 81.8874 | 62.7203 |
| Two-tag AND | 5,000 | 1,693.8906 | 11.3017 | 191.4386 | 191.4570 | 83.8087 |
| Numeric only, synthetic | 10,000 | 2,028.7447 | 9.0323 | 183.2422 | 183.2422 | 77.3392 |
| Tag plus range, synthetic numeric values | 5,000 | 1,294.6184 | 12.5257 | 162.1600 | 162.1600 | 86.1228 |
| Mixed DNF, synthetic numeric values | 5,000 | 1,409.4074 | 12.3691 | 174.3308 | 174.3308 | 86.1248 |

The last column uses all consumed rows as its denominator. These nonempty
rows require query-state knowledge to identify their lack of new candidates.
A static predicate-only summary retains them.

The original mixed trace issues 1,596.8576 one-tag prefetches per query and
1,694.8218 two-tag prefetches per query. Of these, 20.0218 and 0.9312
respectively are never consumed. The original lookahead issues the next
row's load before processing the current row, so consumption and issued-load
counts differ. One one-tag consumed row was partially budget-limited. The
two-tag and synthetic baseline traces recorded zero such rows.

The complete 0–32 eligible-neighbor histograms are stored in every trace's
`opportunity.json`. The grouped baseline counts below show their shape.

| Family | 0 eligible | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| One tag | 407,799 | 3,422,255 | 2,350,544 | 1,387,206 | 283,422 | 32,918 | 35 |
| Two-tag AND | 957,193 | 6,814,879 | 574,091 | 110,502 | 11,843 | 943 | 2 |
| Numeric only | 1,832,422 | 13,828,667 | 4,003,942 | 619,029 | 3,387 | 0 | 0 |
| Tag plus range | 810,800 | 5,499,165 | 154,902 | 8,214 | 11 | 0 | 0 |
| Mixed DNF | 871,654 | 5,979,544 | 188,606 | 7,204 | 29 | 0 | 0 |

### Equal-overhead oracle replay

Both replay variants read the same full trace records, use the same recorded
visited/emission decisions and produce the same candidate-buffer writes.
The oracle variant omits an adjacency read and exact predicate evaluation
when the trace says that the row is empty. Each replay uses two warmups and
five timed repetitions, alternating execution order.

| Full 10,000-query trace | Process-all median ms | Oracle-skip median ms | Saved ms |
|---|---:|---:|---:|
| Original mixed categorical | 13.423616 | 12.795584 | 0.628033 |
| Numeric only | 27.744225 | 25.974815 | 1.769409 |
| Mixed categorical–numeric | 19.815231 | 18.045952 | 1.769279 |

The original mixed diagnostic saves about 10.05% of the historical 6.25 ms
gap to the target. Its kernel executes recorded candidate work with a
different scheduling structure from live search. It provides a diagnostic
saving in that replay. Production end-to-end savings require live timing.
An earlier mixed replay saved 0.667647 ms. Its log is retained alongside
the final replay with stable tie reconstruction.

All 240,000 per-iteration candidate buffers agree exactly between the two
replay variants, including IDs and order. FP64 top-10 reconstruction over
the recorded seeds and candidate streams also agrees exactly between them.
This reconstruction uses current dataset ID as the stable tie key.
Comparison with native final IDs changes 58 positions across 31 original
mixed queries, 35 positions across 21 numeric queries and 14 positions
across seven mixed-numeric queries. Each comparison has zero distance-
multiset mismatches. Every differing native selection is an equal-distance
tie. Reexecuting the complete production frontier kernel under a
deterministic scheduler remains pending. The replay validates recorded
candidate processing and its top-10 reconstruction.

### Synthetic numeric and mixed-predicate live results

Both extra workloads retain the same million vectors and all 10,000 queries
in original order. Two independent finite FP32 columns are generated with
seed 20261208. Numeric-only filters cycle through inclusive intervals
`[0,0.01]`, `[0.99,1]`, `[0.495,0.505]` and `[0.12345,0.13345]`, alternating
columns. Half of the mixed workload uses tags AND a range. The other half
uses an OR of that conjunction and another tag-plus-range conjunction with
interval `[0.98531,0.99531]` on the other column. Original categorical
attributes remain in use.

Index field selection uses base statistics. It uses neither numerical query
endpoints nor field combinations. The endpoint pairs 0.12345/0.13345 and
0.98531/0.99531 are held out from index selection. No parameter tuning used
these answers. Numeric-only filters match a mean 0.9974% of rows, with
9,897–10,115 eligible rows. The mixed workload matches a mean 0.07743864%,
with 125–7,070 eligible rows. New ground truth exhaustively evaluates the
entire database and uses FP64 distances with stable dataset-ID ties.
Recall follows the existing distance-tolerant evaluator and denominator
10 per query. The original categorical workload retains its published
reproduction ground truth.

| Workload | Variant | Caller QPS | Batch ms | Recall % | Tag-plus-range recall % | Mixed-DNF recall % | Rows tested/query | Loads avoided/query | Additional bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Numeric only | A | 331,828 | 30.136123 | 91.822 | — | — | 0 | 0 | 0 |
| Numeric only | B | 331,406 | 30.174496 | 91.822 | — | — | 0 | 0 | 0 |
| Numeric only | C | 236,088 | 42.357076 | 91.822 | — | — | 2,028.6793 | 93.3200 | 220,000,200 |
| Categorical–numeric mixed | A | 470,636 | 21.247828 | 84.300 | 85.694 | 82.906 | 0 | 0 | 0 |
| Categorical–numeric mixed | B | 468,414 | 21.348653 | 84.300 | 85.694 | 82.906 | 0 | 0 | 0 |
| Categorical–numeric mixed | C | 298,871 | 33.459217 | 84.300 | 85.694 | 82.906 | 1,352.0155 | 108.1918 | 220,000,200 |

Live C adds 12.2209525 ms on numeric-only filters and 12.211388 ms on
mixed categorical–numeric filters relative to their fresh A measurements.
Resident QPS for numeric A/B/C is 336,091/335,680/238,257. Resident QPS for
mixed-numeric A/B/C is 479,230/476,955/302,366.

Numeric min/max proves fewer rows empty than exhaustive slot evaluation.
In the pruned numeric trace it leaves 89.9206 genuinely empty rows per query
loaded. A row can contain values below and above a narrow interval while
containing no value inside it. Conservative overlap correctly keeps that
row. Mixed pruned traces retain 68.6256 empty tag-plus-range loads and
51.4784 empty mixed-DNF loads per query.

All 50 categorical masks are selected from base frequencies even in the
numeric-only run. They cost 200,000,200 bytes including the attribute-slot
map. Validity costs 4,000,000 bytes and two numeric bound arrays cost
16,000,000 bytes. The total additional payload is 220,000,200 bytes,
209.8085 MiB. Numeric and mixed-numeric C have 874,382,300 payload bytes.
The first launches build their summaries in 852.977 ms and 837.838 ms
respectively.

The initial synthetic workload attempt included NaNs. The existing CLI
rejects nonfinite numeric input. That attempt failed validation before any
performance measurement. It is retained under `numeric_only/` with its log.
The finite workloads above preserve that existing input validation.

### Profiling and the source of the slowdown

The separate refreshed mixed B profile measures 2,714,541 aggregate bridge-
stage cycles per query, 84.79% of the sum of measured search stages. C
measures 5,253,232 bridge-stage cycles per query, 90.32%. Other measured
stages include initialization, seed distances, direct expansion, candidate
distances, sorting, parent pickup and output. The bridge stage is the
largest measured cost, and its aggregate cycles increase by about 1.94x.

The extra summary decision happens before the dependent adjacency load.
It adds valid-mask reads, selected tag-mask reads or numeric-bound reads,
warp reductions and branches to each tested row. The mixed C profile counts
2,493.5375 categorical mask-word reads per query plus 1,646.0744 valid-mask
reads. It suppresses 136.7112 adjacency-row prefetches per query. More than
91% of tested rows still run the original edge loop after these checks.
The modified B/C kernels use 80 registers per thread and 3,264 static shared
bytes. A uses 78 registers and 3,088 static shared bytes. All retain six
active CTAs per SM and 4,721 dynamic shared bytes in runtime occupancy
inspection.

The metadata reads and the new dependency precede almost every retained
row. Their combined measured live cost exceeds the eliminated row work.
Cache-line utilization and actual DRAM traffic remain unmeasured because
Nsight Compute and Nsight Systems are unavailable in this environment.
Cycle totals describe instrumented CTA work. Logical byte counters describe
issued accesses. Both require separate interpretation from wall-clock batch
milliseconds and hardware DRAM counters.

### Correctness, variation and serving scope

Every recorded claimed row in all six traces is checked independently
against the original graph and full predicate. All eligibility-mask
mismatches, skipped-row false negatives and candidate-buffer mismatches
are zero. This includes live skipped rows and unused lookahead claims.
The CPU-only and CPU/GPU mask executables each pass 3,492,000 independent
edge comparisons with zero false negatives and zero GPU mismatches.

The five predicate/layout/trace test modules pass 38 tests. Seventeen
warnings concern the deprecated Python dynamic-module loader. Tests cover
same-row conjunctions, OR and mixed DNF, inclusive endpoints, internal NaN
handling, missing values, partial rows, unsupported summaries, attributes
above 64, duplicate tags, safe NOT mask algebra and host integer precision.
All 90 timed batches and the nine original instrumented batches have zero
filter violations, duplicate IDs and short results. Refreshed B/C profiles
and trace outputs have independent validation in `audit.json`.

Routed seed IDs agree across all A/B/C variants. Production mixed baseline
repetitions vary because warps claim bridge work and reserve candidate slots
through atomics. Baseline-versus-baseline comparisons change 413–453 query
result sets out of 10,000, with mean set overlap 99.380–99.441%. Pruned-
versus-first-baseline comparisons change 425–445 query outputs, with mean
overlap 99.397–99.424%. A one-tag recall ranges from 96.664% to 96.798%,
and its two-tag recall from 79.984% to 80.014%. C ranges from 96.678% to
96.768% and 79.996% to 80.018% respectively. These observations quantify
production variation. Exact candidate preservation is checked on the
recorded deterministic replay described above.

The CUDA serving path retains the existing bounded DNF descriptor with up
to four clauses, eight categorical IDs and two inclusive FP32 ranges per
clause. GPU measurements cover categorical and multivalued-tag conjunctions,
numeric ranges, tag-plus-range and mixed OR clauses. Unindexed conditions
retain possible slots and reach the authoritative exact evaluator.
Safe NOT mask algebra and wider integer comparisons have host tests.
General typed CUDA expression trees, exact 64-bit timestamp serving and
sparse high-cardinality serving remain pending from earlier work.

Caller timing starts with request preparation from precompiled descriptors
and includes query/descriptor H2D, online routing, metadata decisions,
search, IDs/distances D2H and synchronization. Resident CUDA events cover
routing plus search. The fixed DNF file is parsed and compiled during setup.
Returned IDs use the current reordered dataset's ID domain, matching its
ground truth. Raw-expression parsing and application-ID restoration have
separate integration costs that are unmeasured here. The caller figures
therefore use the baseline's precompiled-descriptor API boundary.

### Code paths and reproducible commands

- `kernel/bridge_empty_rows.cuh` defines conservative mask composition,
  numerical overlap, `eval_bridge_empty_row_warp` and visit-record layout.
- `kernel/build_bridge_empty_rows.hpp` implements valid-slot and numeric-
  summary construction. The existing `build_bridge_position_masks` builder
  supplies frequency-selected categorical slot masks.
- `kernel/device_common_jit.cuh` checks the whole-row mask in
  `navix_bridge_edge_slot_enabled` before prologue and lookahead adjacency
  loads. It also records row consumption and candidate emission.
- `kernel/search_single_cta_jit.cuh` initializes per-query metadata and
  traces. `kernel/host_runtime_utils.hpp` parses independent switches,
  constructs/uploads summaries, dumps traces and defines request timing.
- `kernel/stage_profiler.cuh` supplies separate requested, tested, rejected,
  prefetched and consumed counters. `kernel/driver_b.cu` binds them.
- `CMakeLists.txt` adds `search_b_empty`, `search_b_empty_profile` and
  `search_b_bridge_trace`. Runtime `--bridge-empty-pruning 0/1` controls
  complete-row pruning. `--bridge-visit-trace 1` requires the trace target.
- `scripts/35_benchmark_bridge_position_masks.py --empty-only` runs A/B/C
  and validates all timed outputs. `scripts/36_bridge_empty_row_study.py`
  builds synthetic workloads, records/analyzes traces, performs replay and
  consolidates results. `scripts/test_bridge_empty_rows.py` adds independent
  reader, predicate and stable-ground-truth regressions.

The following commands use the recorded environment. Choose new output
directories for repetitions because experiment scripts preserve existing
artifacts. `baseline_command.json` is a complete standalone native argument
list preserved in the artifact root. Every native run also saves its exact
arguments and executable/input digests.

```bash
cd /home/ali/GPU-Graph-FilteredSearch
export NAVIX_EXPERIMENT_PY=/data2/ali/envs/cuvs-cpp-129/bin/python
export CUDA_PATH=/data2/ali/envs/cuvs-cpp-129
export NVCC=/data2/ali/envs/cuvs-cpp-129/bin/nvcc
export OPENBLAS_NUM_THREADS=2
export NAVIX_BRIDGE_RESULTS=/data1/ali/navix-bridge-empty-rows_20261208

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCUDAToolkit_ROOT="$CUDA_PATH" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel 2 --target \
  search_b_corrected search_b_profile search_b_empty \
  search_b_empty_profile search_b_bridge_trace test_bridge_position_masks

"$NAVIX_EXPERIMENT_PY" -u scripts/35_benchmark_bridge_position_masks.py \
  --baseline-command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" \
  --binary build/search_b_empty --profile-binary build/search_b_empty_profile \
  --baseline-profile-binary build/search_b_profile --gpu 3 --pairs 2 \
  --empty-only --output /data1/ali/navix-empty-row-reproduction/mixed

"$NAVIX_EXPERIMENT_PY" -u scripts/36_bridge_empty_row_study.py prepare \
  --command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" \
  --output /data1/ali/navix-empty-row-reproduction/workloads

for family in numeric_only mixed_dnf
do
  "$NAVIX_EXPERIMENT_PY" -u scripts/35_benchmark_bridge_position_masks.py \
    --baseline-command "/data1/ali/navix-empty-row-reproduction/workloads/$family/command.json" \
    --binary build/search_b_empty --profile-binary build/search_b_empty_profile \
    --baseline-profile-binary build/search_b_profile --gpu 3 --pairs 2 \
    --empty-only --output "/data1/ali/navix-empty-row-reproduction/$family"
done

"$NAVIX_EXPERIMENT_PY" -u scripts/36_bridge_empty_row_study.py trace \
  --command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" --gpu 3 \
  --output /data1/ali/navix-empty-row-reproduction/trace_mixed_baseline
"$NAVIX_EXPERIMENT_PY" -u scripts/36_bridge_empty_row_study.py trace \
  --command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" --gpu 3 --prune \
  --output /data1/ali/navix-empty-row-reproduction/trace_mixed_pruned

for mode in baseline pruned
do
  "$NAVIX_EXPERIMENT_PY" -u scripts/36_bridge_empty_row_study.py analyze \
    --command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" \
    --trace "/data1/ali/navix-empty-row-reproduction/trace_mixed_$mode/native"
done

CUDA_VISIBLE_DEVICES=3 "$NAVIX_EXPERIMENT_PY" -u \
  scripts/36_bridge_empty_row_study.py replay \
  --command "$NAVIX_BRIDGE_RESULTS/baseline_command.json" --gpu 0 \
  --trace /data1/ali/navix-empty-row-reproduction/trace_mixed_baseline/native

CUDA_VISIBLE_DEVICES=3 build/test_bridge_position_masks
build/test_bridge_position_masks --cpu-only
CUDA_VISIBLE_DEVICES=3 "$NAVIX_EXPERIMENT_PY" -m pytest -q \
  scripts/test_generic_predicates.py scripts/test_typed_predicates.py \
  scripts/test_feature_regions.py scripts/test_leaf_attribute_layouts.py \
  scripts/test_bridge_empty_rows.py

"$NAVIX_EXPERIMENT_PY" scripts/36_bridge_empty_row_study.py summarize \
  --output "$NAVIX_BRIDGE_RESULTS"
```

Numeric trace/replay commands use their corresponding `command.json` files
and separate trace directories. Original mixed artifacts predate the trace
wrapper, so their baseline files are directly in `trace_mixed_baseline/`.
The five newer native traces have an additional `native/` directory.

### Raw records and decision

`final_ablation.csv` contains all nine live operating points with bridge
counters, metadata costs, recall by family and latency differences.
`final_raw_repetitions.csv` contains all 90 raw caller/resident timings and
per-family recalls. `final_summary.json` consolidates the three workload
summaries, six independent opportunity analyses and three oracle replays.
Each workload's `summary.json` retains original run-level records. Refreshed
mixed B/C counters are sourced explicitly from `profiles_refreshed/`.
The earlier `bridge_rows_avoided` field belongs to historical local lookup.
This experiment uses `bridge_mask_rows_rejected` for its actual suppressed
prefetch count.

`variation.json`, `audit.json`, correctness test logs, source/executable
snapshots and hash records preserve the remaining validation evidence.
All result paths are under the artifact root given above.

The final audit independently rechecks 800,000 returned IDs across the two
refreshed profiles and six trace outputs. All eight batches pass eligibility,
uniqueness and full-result checks. `provenance.json` records 136 source,
executable and build-configuration snapshots, SHA-256 comparisons and tool
versions. The serving source hashes agree with the recorded benchmark
hashes. The mixed benchmark helper subsequently gained numeric-family
reporting. `source_snapshot/` and `binary_snapshot/` preserve the final files.
The native manifests retain their pending completed-build-manifest status.
The final five-module regression rerun passes 38 tests with 17 deprecated-
loader warnings. Its output is `regression_tests_post_summary.log`.

Predicate-only pruning can remove about 8.35% of consumed bridge rows on
the original mixed workload. This live implementation adds 7.72 ms after
paying for its metadata checks. Its 25.10 ms batch misses the 10.00 ms
target by 15.10 ms and misses both historical recall floors. Most low-yield
rows contain matching neighbors already visited, and the bridge stage
continues to dominate measured kernel work. The experiment provides a
negative result for this complete-row summary design at these settings.

## 2026-12-08 — Double-check of repeated bridge IDs and visited-only work

### Experiment definition

This CPU audit reads all existing baseline bridge visits from three complete
10,000-query traces over SIFT1M. They cover the original mixed categorical
batch, generated numeric-only predicates, and generated mixed numeric
predicates. Serving code and query order follow the preceding experiment.
This audit adds counts of repeated bridge IDs within each query. The first
visit to a bridge ID counts once. Every subsequent consumed visit to that ID
counts as a repeat. All percentages below use consumed rows as denominator.

The audit independently recomputes the previous predicate-empty and
visited-only counts. Assertions require agreement with each trace's existing
opportunity report, including family sizes and total consumed row counts.
The assertions pass for all five families. This audit adds no GPU timing
measurement.

### Measured repeats

| Family | Queries | Consumed rows | Repeated visits | Repeats per query | Repeated visits % |
|---|---:|---:|---:|---:|---:|
| One tag | 5,000 | 7,884,179 | 336,160 | 67.2320 | 4.2637 |
| Two-tag AND | 5,000 | 8,469,453 | 101,801 | 20.3602 | 1.2020 |
| Numeric only, synthetic | 10,000 | 20,287,447 | 506,917 | 50.6917 | 2.4987 |
| Tag plus range, synthetic numeric values | 5,000 | 6,473,092 | 33,325 | 6.6650 | 0.5148 |
| Mixed DNF, synthetic numeric values | 5,000 | 7,047,037 | 43,178 | 8.6356 | 0.6127 |

The existing kernel already uses a 512-entry shared bridge-ID table. It is
initialized for every query and checked when bridges enter the queue. A
single hash slot retains one ID. Collisions replace the earlier ID and can
permit later repeats. Marking at queue insertion can precede consumption.

The two-tag trace still confirms 11.3017% predicate-empty rows and 83.8087%
nonempty rows with no observed new eligible slot. Their sum is 95.1104%.
Repeated bridge IDs account for 1.2020% of all consumed two-tag rows.
Remembering more bridge IDs therefore addresses a small measured part of
the two-tag waste. The other repeats are also bounded by the counts above.

Every repeated visit in these traces has an earlier visit without the
budget-partial flag. One repeated one-tag visit nevertheless observes a new
eligible slot. The trace records consume-entry order, and warps can overlap.
The kernel can also reset visited state. The audit does not establish the
cause of that observation. A row-completion optimization must account for
partial processing, concurrent in-flight rows and visited-state lifetime.
These repeat counts establish opportunities to investigate. They do not
prove that every repeat can be removed while preserving candidate order.

### What remains to measure

The current 40-byte visit record contains no source-parent ID. It cannot
determine whether a bridge's sole qualifying destination is the parent
that led to that bridge. It also cannot assign every visited-only match to
the earlier operation that discovered it. Source-parent attribution is the
next measurement needed before claiming that immediate returns dominate.

The proposed follow-up should record source parents, matching destination
IDs and the provenance of earlier visits. It should measure immediate
returns and overlap among different rows, then replay any proposed removal
with the same trace overhead. A matching parent alone does not justify
skipping a row when other eligible unvisited destinations remain. Different
rows sharing destinations may offer an index-layout opportunity, whose
directory cost and effect on logical neighbor order require measurement.

The earlier oracle's 0.628033 ms saving remains a candidate-stage diagnostic.
The fresh original kernel's gap to 10.00 ms remains 7.3868535 ms. This audit
establishes no additional millisecond saving or new QPS operating point.

### Reproduction and raw counts

The script and JSON output are stored under the preceding artifact root.
Run the following command to repeat the CPU audit.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python \
  /data1/ali/navix-bridge-empty-rows_20261208/repeat_visit_audit.py \
  --root /data1/ali/navix-bridge-empty-rows_20261208 \
  --repository /home/ali/GPU-Graph-FilteredSearch
```

`repeat_visit_audit.json` retains per-family counts, repeats within one
iteration, repeats after a nonpartial visit, repeats with observed new slots
and trace limitations. It identifies this work as CPU analysis of existing
instrumented searches. The serving implementation continues to expose the
previously documented feature coverage and pending typed-GPU extensions.


## 2026-12-08 — Shareable established-baseline release

The requested deliverable is a portable source ZIP of the established generic-predicate baseline, with build, preparation, serving and validation instructions. The frozen serving kernels and CMake configuration match the original supplied generic-predicate archive. Portable Python wrappers and tests were added around that snapshot. The release contains 77 files, including original input hashes, historical raw measurements, new validation records and per-file checksums.

The archive is `navix-established-baseline-20261208.zip`. Its SHA-256 is `21080102f85226750cd6aee544670f1efc76a2100ab255fe4a86c1638f0ddb7b`. The sibling `.zip.sha256` file verifies the archive. The source includes one shared degree-32 graph, 256 coarse clusters, the original centroid-ordered seed view, width 4, itopk 64, cap 24, 32 seeds and emission cap 76. Two-hop Bloom pruning is disabled. The full original-order mixed batch contains 5,000 one-tag and 5,000 two-tag AND requests.

The release README describes dependencies, exact shell commands, input formats, construction, ID remapping, predicate encoding, routing, direct expansion, bridge expansion and timing boundaries. Dataset and index artifacts are external inputs. The GPU predicate implementation supports categorical membership and bounded DNF with inclusive finite FP32 ranges. Full typed AST, GPU NOT/null handling and exact int64 timestamp comparisons remain pending. Existing copyright and license notices are included. Project-wide licensing requires the owner's choice.

### Clean-extraction verification

A new extraction built successfully on CUDA 12.9 with GCC 13. All 17 CPU tests passed. The new executable searched SIFT1M with all 10,000 queries, two warmups and five timed repetitions on an RTX A6000. Other GPUs were active during the validation. The selected GPU reported 0% utilization before the run, with unrelated idle allocations resident.

| Repetition | Caller ms | Resident ms | Mixed recall % | One-tag recall % | Two-tag recall % | Filter violations |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16.336820 | 15.956256 | 88.374 | 96.738 | 80.010 | 0 |
| 2 | 16.297481 | 15.912224 | 88.381 | 96.744 | 80.018 | 0 |
| 3 | 16.262466 | 15.875808 | 88.396 | 96.790 | 80.002 | 0 |
| 4 | 16.266503 | 15.880032 | 88.350 | 96.702 | 79.998 | 0 |
| 5 | 16.376309 | 15.996288 | 88.401 | 96.804 | 79.998 | 0 |

The median caller time is 16.297481 ms, or 613,592 QPS. The median resident time is 15.912224 ms, or 628,448 QPS. Every repetition has zero filter violations, duplicate IDs, short results and empty results. Recall fluctuates around the historical reference. These runs do not establish both historical recall floors in every repetition. The historical reference remains 615,292 caller QPS, 96.772% one-tag recall and 80.016% two-tag recall.

Caller timing retains the historical binary's request boundary, including transfers, routing, search and result download. Original-ID restoration is performed by the wrapper after this interval and its cost is recorded separately. The package documents that boundary explicitly.

### Verification commands and artifacts

```bash
unzip navix-established-baseline-20261208.zip
cd navix-established-baseline
sha256sum -c SHA256SUMS
CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++ CUDA_ARCH=86 bash build.sh build
python3 -m unittest discover -s scripts -p 'test*.py'
CUDA_VISIBLE_DEVICES=0 python3 scripts/run_baseline.py \
  --config data/prepared/baseline.json \
  --binary build/search_b_corrected --output runs/baseline-full10k
```

Local build and validation artifacts are under `/data1/ali/navix-baseline-release_20261208`. The clean build is `verified-build`, the full execution is `verified-run`, and the portable staging directory is `source/navix-established-baseline`. The release includes `results/clean_extraction_validation.json` with raw timings, per-repetition correctness and all input hashes. Serving source provenance is recorded in `SOURCE_PROVENANCE.json`. The archive passed CRC verification and every file matched its packaged SHA-256 manifest.


## 2026-12-08 — Source-parent attribution of bridge waste

This follow-up measures whether nonempty visited-only bridge rows immediately return to the source parent. The experimental recorder adds a separate 16-byte sidecar containing the source parent, visited generation and separate visited/traversed masks. The original 40-byte record remains compatible. The frozen release archive was created before this instrumentation.

Every workload uses all one million base vectors and all 10,000 original-order queries. The original degree-32 graph, routing, width 4, itopk 64, cap 24, 32 seeds, emission cap 76 and neighbor order are preserved. Local lookup, expanded two-hop caches, hop2 Bloom and real row pruning are disabled. Trace collection is heavily instrumented. Its runtime is outside the reported production QPS measurements.

| Family | Consumed bridge rows | Predicate-empty % | Nonempty visited-only % | Source parent is sole eligible destination % |
|---|---:|---:|---:|---:|
| one_tag | 7,882,451 | 5.1745 | 62.7234 | 39.6786 |
| two_tag_and | 8,470,781 | 11.3011 | 83.8039 | 79.5411 |
| numeric_only | 20,287,153 | 9.0324 | 77.3374 | 65.4470 |
| tag_plus_range | 6,472,967 | 12.5259 | 86.1221 | 84.6251 |
| mixed_dnf | 7,046,947 | 12.3692 | 86.1237 | 84.4805 |

For two-tag AND, source-parent-only rows account for 79.5411% of consumed rows, compared with 83.8039% visited-only rows. Every measured source-parent-only row has zero observed new slots. Immediate returns explain most of that visited-only work in this trace. Only 1.2020% of the earlier two-tag trace repeated a bridge ID. These observations support investigating source-parent-aware summaries. Such a summary must establish the absence of other eligible destinations before issuing the adjacency read. Its online metadata cost requires measurement.

All source-parent-to-bridge relationships validate against original graph edges. Reconstructing new masks from eligible masks and the two visited masks gives zero mismatches across the three full traces. Seven focused CPU tests pass. The independent predicate-mask and candidate-buffer checks completed across all three full traces. They report zero eligible-mask mismatches, zero skipped-row false negatives and zero candidate-buffer mismatches. Their completed reports and logs are stored with each workload. No live optimization or caller-QPS improvement is established by these counts. The serving-path typed-GPU limitations documented in the release remain applicable.

### Build and run

```bash
CUDACXX=/data2/ali/envs/cuvs-cpp-129/bin/nvcc CUDAHOSTCXX=/usr/bin/g++ \
  cmake -S . -B /data1/ali/navix-bridge-origin-study_20261208/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build /data1/ali/navix-bridge-origin-study_20261208/build \
  --target search_b_bridge_trace -j 2
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_bridge_origin_study.py scripts/test_bridge_empty_rows.py
```

The exact full-workload native commands are saved in `mixed/command.json`, `numeric/command.json` and `mixed_numeric/command.json` under `/data1/ali/navix-bridge-origin-study_20261208`. Input predicates and metadata for numeric-only, tag-plus-range and mixed DNF include previously generated synthetic numeric columns. These families retain their synthetic labels.

```bash
LD_LIBRARY_PATH=/data2/ali/envs/cuvs-cpp-129/lib:/data2/ali/envs/cuvs-cpp-129/targets/x86_64-linux/lib \
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/37_bridge_origin_study.py trace \
  --command /data1/ali/navix-bridge-empty-rows_20261208/baseline_command.json \
  --binary /data1/ali/navix-bridge-origin-study_20261208/build/search_b_bridge_trace \
  --gpu GPU-d1a29adc-8045-231c-bd87-9f2ee0518c3b --output NEW_TRACE_DIRECTORY
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/37_bridge_origin_study.py analyze \
  --command NEW_TRACE_DIRECTORY/command.json --trace NEW_TRACE_DIRECTORY/native \
  --output NEW_TRACE_DIRECTORY/origins.json
```

Use the saved numeric workload command as `--command` for each other family. Each full trace has 30,720,000 reserved visit slots and matching sidecars. `origins.json` contains all counts and validation assertions. `provenance.json` records source and binary hashes. Consume-entry snapshots can overlap across warps, and visited hashes can reset within a query. The observed masks describe their recorded instant.

The script also exposes a diagnostic `replay` mode with two warmups and five interleaved timed repetitions. It compares all recorded rows, predicate-empty skipping, additional source-parent-only skipping and all visited-only skipping. Both variants issue the same volatile trace and oracle-directory reads. Candidate buffers must match the recorded IDs and order. Oracle decisions require information collected after adjacency reads, and replay scheduling differs from production. Its times cannot be subtracted from caller batch time.

The mixed oracle replay completed with identical candidate buffers. Raw results are in `mixed/replay.json`.

| Oracle mode | Median replay ms | Saved replay ms | Skipped rows |
|---|---:|---:|---:|
| all_recorded_rows | 16.188416 | 0.000000 | 0 |
| predicate_empty_oracle | 15.365888 | 0.822528 | 1365171 |
| predicate_empty_plus_source_parent_only_oracle | 8.641536 | 7.546880 | 11230574 |
| predicate_empty_plus_all_visited_only_oracle | 7.379968 | 8.808447 | 13408155 |


## 2026-12-10 — Completed bridge-origin validation and investigation status

This entry checks the completed analysis and build artifacts from the December 8 source-parent study. Each of the three GPU traces covers SIFT1M and all 10,000 queries in its workload. The independent CPU analyzer checked 50,160,299 consumed bridge rows across 30,000 traced queries and five filter families. Its exact predicate masks and reconstructed candidate buffers have zero mismatches. The source-parent sidecars also have zero source-edge or new-mask mismatches. Seven focused CPU regression tests passed. The trace-disabled `search_b_corrected` target built successfully.

The verification cross-checks `native/opportunity.json` against `origins.json` for each workload. Consumed-row, predicate-empty and visited-only counts agree exactly. Every observed source-parent-only row has zero new eligible slots. The mixed oracle replay preserves candidate IDs and order in every mode. `completed_validation.json` under `/data1/ali/navix-bridge-origin-study_20261208` records the checks, report hashes and completed build/test status. The per-workload `independent_checks.log` files retain the CPU analyzer output.

The two-tag trace attributes 79.5411% of consumed bridge rows to a sole eligible destination equal to the source parent. Predicate-empty rows contribute another 11.3011%. A row-level static filter test recognizes the latter group. To recognize the source-parent-only group before the adjacency read, a live method must prove that no other neighbor can satisfy the full predicate. The summary lookups must cost less than the graph work they replace.

The mixed diagnostic replay takes 16.188416 ms when processing all recorded rows and 8.641536 ms when an oracle skips predicate-empty and source-parent-only rows. Its 7.546880 ms difference applies to the replay's candidate stage and requires recorded answers about the rows. A live implementation still needs predicate preparation, routing, frontier maintenance, visited handling, transfers and any summary checks.

The established caller baseline is 615,292 QPS with 96.772% one-tag and 80.016% two-tag Recall@10. Clean-extraction validation measured 613,592 caller QPS with mean recalls of 96.7556% and 80.0052%. The prior live predicate-empty summary experiment added approximately 7.72 ms. This validation adds no new GPU performance experiment. A source-parent-aware live pruning method remains unimplemented and unmeasured. The 1,000,000-QPS target at both historical recall floors remains outstanding.


## 2026-12-10 — Live source-parent return pruning

### Experiment definition

This experiment adds a byte per original graph edge recording the first reverse
slot in its destination row. The GPU checks whether each source parent is in
the current-generation visited hash once per expansion. That check authorizes
removing its reverse slot from the conservative complete-predicate mask before
adjacency prefetch. Only an empty remaining mask suppresses the whole row.
Retained rows execute the original exact evaluator and visited/emission loop.
Duplicate reverse edges retain their other slots conservatively. A traversed-
only parent does not authorize removal, because the original visited insertion
could have a side effect. Visited state cannot reset during an expansion call.

A runs the frozen original binary. B runs the modified binary with the switch
disabled. C enables real summaries and source-parent pruning. All performance
runs use SIFT1M and every original-order query in a 10,000-query batch. Width 4,
itopk 64, cap 24, 32 seeds and emission cap 76 follow the established baseline.
The original mixed workload and existing synthetic numeric-only and mixed-
numeric workloads are tested. Each configuration gets two warmups and five
timed repetitions per invocation. Separate profiles count issued and consumed
rows. The established 615,292-QPS reference retains its published recall floors.

The implementation reuses categorical slot masks and conservative FP32 numeric
bounds. Its single-clause categorical path uses two warp shuffles for up to
two conditions. Reverse metadata adds 32,000,000 bytes on SIFT1M. General typed
CUDA ASTs, int64 timestamp comparisons and sparse categorical serving retain
the previously documented implementation gaps. The optional check composes
with the existing exact predicate API and conservative unindexed summaries.

Artifacts and commands are recorded under
`/data1/ali/navix-bridge-return_20261210`. All four GPUs had active unrelated
compute at initial inspection. The completed measurements below use GPU 0 after it became idle.


### Completed full-workload comparison

The live experiment now has two timing sweeps on GPU 0, each with two
warmups and five timed repetitions per variant. Every batch contains all
1,000,000 SIFT vectors and all 10,000 queries in their original order.
The mixed batch has 5,000 one-tag and 5,000 two-tag AND requests.
Independent synthetic numeric-only and categorical–numeric batches also
use the full database and all 10,000 queries, with two warmups and five
timed repetitions per variant.

A uses the frozen original executable. B uses the new executable with
`--bridge-return-pruning 0`. C uses the new executable with
`--bridge-return-pruning 1`. Both switches for local lookup and two-hop
caching are disabled. The existing seed router, logical graph and neighbor
order are retained. Routed seed arrays agree across every variant in each
benchmark invocation. Queries retain their original order.

GPU 0 is an RTX A6000 with UUID
`GPU-2384b2e0-9313-a6d2-3385-048bb030e663` and 84 SMs. It was idle before
the timing sweeps. GPUs 1–3 had unrelated active workloads. GPU monitors
are included with the raw results. CUDA 12.9, GCC 13, SM 86 and the
`/data2/ali/envs/cuvs-cpp-129` environment were used. This is a fresh
measurement on the available GPU. The established published reference
remains 615,292 caller QPS, 96.772% one-tag Recall@10 and 80.016% two-tag
Recall@10.

The following table combines ten uninstrumented timed repetitions per
mixed configuration. Caller QPS is 10,000 divided by the median caller
batch time. Family recalls are means over repetitions. Profile counters
come from separate full-batch instrumented launches.

| Configuration | Caller QPS | Caller batch ms | Resident QPS | One-tag recall % | Two-tag AND recall % | Bridge loads/query | Metadata-proven skips/query | Additional index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Established historical reference | 615,292 | 16.2524 | — | 96.7720 | 80.0160 | — | — | 0 |
| A, fresh original kernel | 572,555 | 17.465564 | 585,533 | 96.7700 | 80.0084 | 1,646.4424 | 0 | 0 |
| B, new kernel with pruning disabled | 575,428 | 17.378362 | 588,514 | 96.7642 | 80.0066 | 1,645.9684 | 0 | 0 |
| C, source-parent return pruning | 587,223 | 17.029294 | 600,784 | 96.7270 | 80.0030 | 522.4402 | 1,124.7231 | 236.0002 |

C saves 0.436269 ms and increases caller QPS by 2.5619% against the fresh
original kernel. Against the disabled control, C saves 0.349068 ms.
Its caller QPS is 4.5618% below the historical 615,292-QPS reference.
The one-tag mean drops by 0.0430 percentage points against fresh A, and
the two-tag mean drops by 0.0054 percentage points. C's highest measured
one-tag recall is 96.766%, and its highest two-tag recall is 80.012%.
Every enabled repetition misses both historical floors. This experiment
therefore fails the matched-recall success criterion.

The resulting batch takes 7.029294 ms longer than the 10.00-ms target.
The ten-repetition mixed recalls are 88.3892% for A, 88.3854% for B and
88.3650% for C. All 60 timed batches across the three workloads have zero
filter violations, duplicate IDs, short results and empty results.

### How the source-parent check works

Suppose parent `p` has an edge to bridge `b`. A matching destination in
`b`'s row might simply point back to `p`. During construction, each
forward edge stores the first reverse slot that points to its parent.
A missing reverse edge uses the sentinel 255. This byte array contains
32,000,000 bytes for one million degree-32 rows.

At the start of each expansion call, the kernel checks the actual visited
hash for each parent. A current-generation hit authorizes removal of that
parent's reverse slot from the conservative predicate mask. There are no
hash resets or deletions during this expansion call. A traversed-only
parent does not authorize removal because its visited insertion could
still affect later processing.

For example, suppose `b` has matching destinations only at slot 3, and
slot 3 points back to the already-visited `p`. Clearing bit 3 makes the
mask zero, so the kernel suppresses the row load. If slot 19 also contains
a matching destination, bit 19 keeps the row active. The existing exact
predicate evaluation and emission logic process every retained row in its
original slot order. Duplicate reverse destinations retain their extra
slots conservatively.

The baseline masks cost 200,000,200 bytes for 50 indexed tags, including
the attribute-slot directory. Valid-slot words cost 4,000,000 bytes.
Together with reverse slots, C adds 236,000,200 bytes, or about 225.1 MiB.
The tracked resident index payload grows from 646,382,100 to 882,382,300
bytes. These figures count vectors, graph, categorical planes and tracked
index metadata. Query buffers, visited scratch, allocator overhead and
peak device allocation require separate accounting. Each synthetic
numeric batch adds two columns of numerical bounds, increasing the new
metadata to 252,000,200 bytes. Mixed metadata construction took 1.609 and
2.00133 seconds in the two timing sweeps. The build timer includes mask,
reverse-slot and valid-slot construction.

### Issued loads, consumed rows and remaining work

The clean mixed profile reports the following complete-batch counts.

| Counter | A | B | C |
|---|---:|---:|---:|
| Bridge rows requested | 17,574,443 | 17,574,166 | 17,575,790 |
| Rows checked by new metadata | 0 | 0 | 16,471,633 |
| Predicate-empty or visited-return rejections | 0 | 0 | 11,247,231 |
| Additional rejections due to the visited source parent | 0 | 0 | 9,879,894 |
| Issued adjacency-row loads, including lookahead | 16,464,424 | 16,459,684 | 5,224,402 |
| Consumed bridge queue entries | 16,360,254 | 16,355,229 | 16,367,671 |
| Consumed entries with adjacency available | 16,360,254 | 16,355,229 | 5,131,914 |
| Categorical mask words loaded | 0 | 0 | 24,945,812 |
| Logical bridge adjacency bytes loaded | 2,107,446,272 | 2,106,839,552 | 668,723,456 |

The check rejects 68.28% of its tested rows. Issued adjacency loads fall
by 68.27% against fresh A. The kernel still consumes about 1,637 queue
entries per query. Categorical masks, reverse-slot loads, parent visited
checks and warp-level mask operations precede the retained adjacency
loads. The one-row-ahead prefetch still issues some rows that are never
consumed. C's 5,224,402 issued row loads and 5,131,914 consumed loaded rows
count these separately.

The legacy `bridge_rows_avoided` field remains zero in this experiment
because its updates belong to the historical local-lookup path. Use
`bridge_mask_rows_rejected` for this experiment's actual metadata-suppressed
adjacency loads. An A-versus-C difference also contains small scheduling
and search-work differences. The C mask rejection counter measures the
decisions made in C itself.

The modified executable uses 80 registers per thread, 3,536 static shared
bytes and 16 local bytes. A uses 78 registers, 3,088 static shared bytes
and 8 local bytes. Both have six active CTAs per SM with 4,721 dynamic
shared bytes in the recorded runtime inspection. Instrumented cycle
counts include profiling atomics. Their absolute timings have separate
interpretation from uninstrumented caller latency.

Logical adjacency bytes describe issued loads. Actual DRAM traffic,
cache hit rates and individual instruction-stall costs remain unmeasured.
Nsight hardware profiling is unavailable in the current environment.
The measured 0.436269-ms saving includes the aggregate cost of the new
checks. A per-instruction wall-clock attribution has not been established.

### Numeric and mixed-predicate regressions

The numerical columns and the following predicate batches are synthetic.
They use the existing finite inclusive FP32 range semantics and full-size
workloads. Each cell reports the median of five timed repetitions.

| Workload | Configuration | Caller QPS | Caller ms | Resident QPS | Recall@10 % | Bridge loads/query | Proven skips/query |
|---|---|---:|---:|---:|---:|---:|---:|
| Numeric only | A | 332,159 | 30.106053 | 336,447 | 91.822 | 2,028.6935 | 0 |
| Numeric only | B | 329,274 | 30.369838 | 333,477 | 91.822 | 2,028.7209 | 0 |
| Numeric only | C | 229,922 | 43.492944 | 231,985 | 91.822 | 1,935.3376 | 93.3178 |
| Categorical–numeric mixed batch | A | 469,863 | 21.282794 | 478,641 | 84.300 | 1,352.0062 | 0 |
| Categorical–numeric mixed batch | B | 468,858 | 21.328431 | 477,429 | 84.300 | 1,351.9987 | 0 |
| Categorical–numeric mixed batch | C | 319,079 | 31.340229 | 323,014 | 84.300 | 916.8069 | 435.1918 |

Every mixed numeric repetition has 85.694% tag-plus-range recall and
82.906% mixed-DNF recall. Numeric-only C adds 13.386891 ms against A,
and categorical–numeric C adds 10.057435 ms. Their QPS drops are 30.78%
and 32.09%, respectively.

An overlapping numerical interval retains all valid slots conservatively.
Removing one visited-parent bit usually leaves the row possible, even
when its other destinations fail the exact range. Numeric-only C rejects
about 4.60% of tested rows and has zero additional return-only rejections.
This explains why the mask decision has little pruning power on that
workload. The exact evaluator remains responsible for retained numerical
candidates. The measured broad-predicate cost makes this configuration
unsuitable for general default activation.

### Correctness and output variation

The focused CPU tests pass all 21 cases. The GPU mask executable passes
3,492,000 independent edge comparisons with zero false negatives and
zero CPU/GPU mismatches. It includes partial rows, attributes above 64,
same-row conjunctions, inclusive ranges, unindexed attributes, duplicate
reverse destinations and visited-parent authorization.

The new full mixed trace contains 16,350,955 consumed rows. Independent
CPU evaluation checks the original destinations and complete predicate
for every consumed row. It validates 11,230,954 actual suppressed row
loads, with zero unsafe skips and zero skipped-row visited insertions.
The one-tag trace suppresses 3,536,190 consumed row loads, of which
3,128,406 require the source-parent rule. The two-tag trace suppresses
7,694,764 consumed row loads, of which 6,737,533 require that rule.

The original unpruned mixed trace also passes the new fixed-schedule
check. Applying the same source-parent exclusion to its recorded visited
snapshots removes 11,230,574 rows, and preserves every recorded emitted
candidate ID and output-buffer position. Both traces have zero exact
eligibility-mask, source-edge and candidate-order reconstruction mismatches.
These checks fix the recorded successful insertions and emission positions.
They validate candidate preservation for each recorded schedule.

Independent production launches show scheduling variation. Across the
25 baseline repetition pairs between the two clean sweeps, 95.8600% of
queries have identical top-10 ID sets and mean set overlap is 99.44108%.
Across 100 baseline-versus-C repetition pairs, identical sets occur for
95.7176% of queries and mean set overlap is 99.4123%. Set comparison is
performed independently within each query. Cross-query ID coincidences
cannot contribute to these overlap figures.

The live kernel uses atomic bridge claims and candidate reservations.
Skipping rows changes warp progress. Candidate agreement on a recorded
schedule does not establish identical top-10 IDs in separate launches.
The enabled one-tag mean is consistently lower across both sweeps, so the
observed recall change is recorded explicitly. A matched-recall throughput
gain has not been established.

GPU validation covers the existing categorical and multivalued-tag
predicates, bounded DNF, and finite inclusive FP32 ranges. Full typed CUDA
expression trees, GPU null/NOT semantics, exact int64 timestamp serving
and sparse high-cardinality serving retain the earlier implementation
gaps. CPU typed-predicate tests have separate coverage. The experiment's
results do not establish those additional GPU capabilities.

Caller timing follows the established precompiled-descriptor request API.
It includes query/descriptor H2D, routing, metadata checks, graph traversal,
result D2H and synchronization. Resident timing covers routing and search
with CUDA events. DNF parsing and compilation happen during setup.
Application-ID restoration is outside the timed native request. Results
and truth use the same reordered dataset ID domain. An API accepting raw
expressions and returning application IDs would also need those costs.

### Reproduction and changed entry points

The implementation is available through the following entry points.

- `build_bridge_return_slots` in `kernel/build_bridge_empty_rows.hpp`
  builds reverse-slot metadata before predicate signatures are packed.
- `exclude_visited_return` and `eval_bridge_empty_row_warp` in
  `kernel/bridge_empty_rows.cuh` compute the conservative exclusion.
- `navix_queue_return_slot`, `navix_bridge_edge_slot_enabled` and
  `compute_distance_to_child_nodes_navix_jit` in
  `kernel/device_common_jit.cuh` check the visited parent and make the
  load decision before the current or lookahead adjacency read.
- `kernel/host_runtime_utils.hpp` parses `--bridge-return-pruning`, builds
  metadata, uploads it and records the configuration.
- `kernel/stage_profiler.cuh` and `kernel/driver_b.cu` expose return-only,
  mask-test, adjacency-load and consumed-row counters.
- `CMakeLists.txt` provides `search_b_return`, `search_b_return_profile`,
  `search_b_return_trace` and `test_bridge_return_masks` targets.
- `scripts/35_benchmark_bridge_position_masks.py --return-only` runs the
  original, disabled and enabled configurations with full-size guards,
  identical-seed checks, per-repetition correctness and separate profiles.

Build and test with the same environment used for the measurements.

```bash
CUDACXX=/data2/ali/envs/cuvs-cpp-129/bin/nvcc CUDAHOSTCXX=/usr/bin/g++ \
  cmake -S . -B /data1/ali/navix-bridge-return_20261210/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build /data1/ali/navix-bridge-return_20261210/build \
  --target search_b_return search_b_return_profile search_b_return_trace \
  test_bridge_return_masks -j 2
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_bridge_empty_rows.py scripts/test_bridge_origin_study.py \
  scripts/test_generic_predicates.py scripts/test_typed_predicates.py
CUDA_VISIBLE_DEVICES=0 \
  /data1/ali/navix-bridge-return_20261210/build/test_bridge_return_masks
```

The frozen original and instrumented baseline binaries are preserved in
`/data1/ali/navix-bridge-return_20261210`. The command below reproduces a
new mixed comparison, with two five-repetition sweeps and reversed variant
order on the second sweep. Choose a fresh output directory for each run.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python \
  scripts/35_benchmark_bridge_position_masks.py \
  --baseline-command /data1/ali/navix-bridge-return_20261210/mixed_command.json \
  --binary /data1/ali/navix-bridge-return_20261210/build/search_b_return \
  --profile-binary /data1/ali/navix-bridge-return_20261210/build/search_b_return_profile \
  --baseline-profile-binary /data1/ali/navix-bridge-return_20261210/original_search_b_profile \
  --return-only --return-layout row --cap 24 --budget-mib 256 \
  --gpu 0 --pairs 2 \
  --output /data1/ali/navix-bridge-return_20261210/reproduction_mixed
```

The completed clean timing sweeps used `--pairs 1` with outputs
`clean_gpu0_full10k` and `clean_gpu0_full10k_repeat2`. Their exact native
commands are saved in each directory's `*.command.json` records.
`run_clean_profiles.py` reproduces the separately executed clean profiles.
`run_numeric_controls.py` reproduces both synthetic full-size comparisons
and their separate profiles.

The fixed-trace audit is reproducible with the following commands.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python \
  /data1/ali/navix-bridge-return_20261210/validate_return_trace.py \
  --trace /data1/ali/navix-bridge-return_20261210/clean_gpu0_enabled_trace/native \
  --output /data1/ali/navix-bridge-return_20261210/enabled_trace_validation.json
/data2/ali/envs/cuvs-cpp-129/bin/python \
  /data1/ali/navix-bridge-return_20261210/validate_return_trace.py \
  --trace /data1/ali/navix-bridge-origin-study_20261208/mixed/native \
  --output /data1/ali/navix-bridge-return_20261210/baseline_trace_validation.json
/data2/ali/envs/cuvs-cpp-129/bin/python \
  /data1/ali/navix-bridge-return_20261210/summarize_completed.py
```

The artifact root contains `final_comparison.json`,
`final_raw_repetitions.csv`, both trace validation reports, the final CPU
and GPU test logs and all exact native commands. Per-run manifests record
GPU details, input and executable hashes, setup times and kernel resources.
`clean_gpu0_profiles` contains the three clean instrumented mixed launches.
`clean_gpu0_numeric_only_finite` and `clean_gpu0_mixed_numeric_finite`
contain each synthetic workload's raw outputs and summaries. Earlier
`mixed` artifacts predate the clean GPU-0 sweeps and are kept separately.

### Raw uninstrumented caller times

Each row lists five complete-batch caller times in milliseconds, in
measurement order. Resident times, per-repetition recall, commands and
hashes are retained in the corresponding JSON and CSV artifacts.

| Workload and sweep | Variant | Raw caller ms |
|---|---|---|
| Mixed sweep 1 | baseline | 17.610787, 17.652359, 17.545000, 17.416088, 17.479799 |
| Mixed sweep 1 | control_disabled | 17.356597, 17.380321, 17.358336, 17.387868, 17.227847 |
| Mixed sweep 1 | return_rows | 17.012615, 17.021688, 17.026879, 17.031202, 17.028875 |
| Mixed sweep 2 | baseline | 17.482460, 17.451328, 17.410797, 17.405519, 17.388433 |
| Mixed sweep 2 | control_disabled | 17.463914, 17.447328, 17.364494, 17.376403, 17.411745 |
| Mixed sweep 2 | return_rows | 17.118103, 17.042751, 17.041467, 17.024938, 17.029714 |
| Synthetic numeric | baseline | 30.420557, 30.340424, 30.106053, 29.970294, 30.077944 |
| Synthetic numeric | control_disabled | 30.369838, 30.423007, 30.405108, 30.300142, 30.273506 |
| Synthetic numeric | return_rows | 43.525428, 43.525477, 43.492944, 43.323893, 43.174253 |
| Synthetic categorical–numeric | baseline | 21.226874, 21.331135, 21.300207, 21.282794, 20.671385 |
| Synthetic categorical–numeric | control_disabled | 21.297343, 21.328431, 21.341341, 21.360824, 20.740906 |
| Synthetic categorical–numeric | return_rows | 31.499317, 31.471696, 31.340229, 30.738117, 30.721167 |


| Workload | Variant | Minimum caller ms | Maximum caller ms | Population standard deviation ms |
|---|---|---:|---:|---:|
| original_mixed | baseline | 17.388433 | 17.652359 | 0.086308 |
| original_mixed | control_disabled | 17.227847 | 17.463914 | 0.060829 |
| original_mixed | return_rows | 17.012615 | 17.118103 | 0.028024 |
| numeric_only_synthetic | baseline | 29.970294 | 30.420557 | 0.169362 |
| numeric_only_synthetic | control_disabled | 30.273506 | 30.423007 | 0.058317 |
| numeric_only_synthetic | return_rows | 43.174253 | 43.525477 | 0.138936 |
| mixed_numeric_synthetic | baseline | 20.671385 | 21.331135 | 0.247875 |
| mixed_numeric_synthetic | control_disabled | 20.740906 | 21.360824 | 0.237331 |
| mixed_numeric_synthetic | return_rows | 30.721167 | 31.499317 | 0.350759 |


### Decision

The source-parent rule identifies most of the visited-only bridge work
seen in the earlier trace. The live metadata test eliminates about
1,125 adjacency-row loads per query on the original mixed batch, while
saving 0.436269 caller milliseconds against the fresh original binary.
This is a 2.56% throughput increase at the measured, slightly lower
recall. It adds about 236 MB of index metadata and substantially slows
both synthetic numeric workloads. The experiment remains opt-in.

The established 615,292-QPS reference retains its published recall values.
The new result falls below that historical throughput and below both
recall floors. Reaching 1,000,000 caller QPS requires at least another
7.029294 ms of reduction from this measured setting, together with recall
recovery. These measurements do not support a 2× throughput claim.


## 2026-12-10 — Parallel bridge checking and stable queue compaction

### Experiment and implementation

The previous source-parent rule saved many adjacency loads but still processed
roughly 1,637 bridge queue entries per query. This experiment moves its
conservative predicate checks into a parallel pass and removes rejected
entries from the shared queue before the warp-per-bridge loop begins.

The GPU uses one CTA per query with persistent workers. Its bridge queue has
at most 128 entries per expansion. One thread checks one entry. Each thread
computes a possible-neighbor-slot mask from the indexed attribute words and
conservative numerical bounds. An exact current-generation visited hit on
the source parent authorizes clearing its recorded reverse slot. A zero mask
allows removal of that request. A nonzero mask keeps the original row.

Warp ballots count surviving entries. Per-warp counts give each survivor its
stable output position. CTA barriers protect in-place writes and subsequent
reads. Bridge IDs and reverse-slot bytes move together. Optional source-parent
sidecars move with them. The surviving entries keep their original relative
order. The original exact predicate, visited insertion, candidate reservation,
distance evaluation and top-k logic process each retained row. The retained
row path bypasses a second evaluation of the summary mask.

For example, suppose the queue has bridge IDs `[a,b,c,d]`. Their possible
matching slots after the visited-parent check are `[0,4,0,18]`. The compacted
queue is `[b,d]`. The warp loop processes those two requests. If bridge `b`
has matching slots 2 and 4, its original neighbor-slot loop handles both.

The construction stage reuses the source-parent experiment's flat arrays.
Each indexed attribute has one 32-bit word per original graph row. Bit j
describes the destination in neighbor slot j. AND intersects words and OR
unions them according to the existing bounded DNF descriptor. A missing
attribute summary conservatively permits all slots. Every forward graph edge
also stores the first reverse slot pointing back to its source parent, with
255 for a missing reverse edge. The source parent must actually be visited
before that slot can be cleared.

All 50 attributes fit the 256-MiB mask budget in this experiment. The
attribute-major layout is `[indexed_attribute][bridge_row]`. The row-major
control is `[bridge_row][indexed_attribute]`. Both store the same words.
The row-ID access sequence is irregular in either layout. The measurements
below establish a benefit for the attribute-major implementation on this
workload. Hardware cache and DRAM attribution remains a separate measurement.

The implementation has three runtime modes.

- `--bridge-queue-compaction 0` uses the serial pruning path when return
  pruning is enabled.
- `--bridge-queue-compaction 1` compacts all supported predicate descriptors.
- `--bridge-queue-compaction 2` compacts categorical-only predicates and
  bypasses summary pruning for a query containing any numerical range.

Nonzero modes require `--bridge-return-pruning 1` and the separate compaction
build target. The source-parent visited checks and reverse-byte bookkeeping
still incur some cost on mode 2's numerical fallback.

### Workload, controls and measurement boundaries

Every timing batch uses all 1,000,000 SIFT vectors, 128 dimensions and all
10,000 queries in original order. The original mixed workload has 5,000
one-tag queries and 5,000 real two-tag AND queries. Search uses the shared
degree-32 graph, centroid routing, 32 seeds, width 4, itopk 64, emission cap
76 and the established adaptive emission budgets. Local lookup and the
expanded two-hop cache are disabled. Every variant's routed seed array is
checked for exact equality within its comparison.

`baseline` uses the frozen original executable. `control_disabled` uses the
new executable with return pruning and compaction disabled. `return_rows`
uses the previous frozen serial-pruning executable. `compact_rows` uses the
new live compaction path. The primary tests use cap 24. A secondary cap-32
test applies cap 32 to all four variants. That larger expansion budget was selected
after cap 24 missed a historical recall floor, using this same full mixed
workload. The cap-32 result is an exploratory operating point. A cap-25 attempt was
rejected by the native validation grid before search. The existing supported
caps are 16, 24 and 32. Its failed command and log are retained, with no
performance result attributed to that attempt.

Each native launch performs two warmups and five timed repetitions. Mixed
comparisons have two sweeps and reverse the variant order in the second
sweep, giving ten timed repetitions per variant. The synthetic numerical
controls have five repetitions per variant. Profiles use separate full-batch
instrumented launches. QPS is 10,000 divided by the median caller batch time.
Recall is the mean over repetitions, with ranges recorded separately.

Measurements use GPU 0, an RTX A6000 with 84 SMs and UUID
`GPU-2384b2e0-9313-a6d2-3385-048bb030e663`. CUDA 12.9, GCC 13, SM 86 and
`/data2/ali/envs/cuvs-cpp-129/bin/python` were used. GPU 0 had idle unrelated
contexts holding about 1.4 GiB. GPUs 1–3 had active unrelated workloads.
Per-comparison monitor CSVs record GPU utilization, memory, clocks and
temperature throughout the experiment.

Caller timing uses the established precompiled-descriptor API. It includes
query/descriptor H2D, routing, live metadata checks, traversal, result D2H and
synchronization. Resident timing covers routing and search with CUDA events.
Expression parsing/compilation happens during setup. Application-ID
restoration occurs outside the timed native request. An application API
accepting raw expressions and returning original IDs would need to include
those additional operations in its timing.

The established historical reference is 615,292 caller QPS, 16.252447 ms,
96.772% one-tag recall and 80.016% two-tag recall. Each new comparison below
has its own freshly measured original-binary denominator.

### Original mixed workload, cap 24

The row-major metadata control produced the following results.

| Configuration | Caller QPS | Caller ms | Resident QPS | One-tag recall % | Two-tag AND recall % | Bridge loads/query | Consumed queue rows/query | Extra index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 574,939 | 17.393150 | 587,968 | 96.7578 | 80.0062 | 1646.3741 | 1635.9709 | 0.0000 |
| control_disabled | 568,746 | 17.582527 | 581,639 | 96.7394 | 80.0042 | 1646.2836 | 1635.8443 | 0.0000 |
| return_rows | 587,583 | 17.018871 | 601,195 | 96.7260 | 80.0052 | 521.9939 | 1636.1923 | 236.0002 |
| compact_rows | 823,648 | 12.141108 | 850,536 | 96.7628 | 80.0040 | 523.0955 | 512.8851 | 236.0002 |

The attribute-major comparison produced the following results.

| Configuration | Caller QPS | Caller ms | Resident QPS | One-tag recall % | Two-tag AND recall % | Bridge loads/query | Consumed queue rows/query | Extra index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 574,116 | 17.418094 | 587,113 | 96.7602 | 80.0090 | 1646.5691 | 1636.1362 | 0.0000 |
| control_disabled | 570,499 | 17.528503 | 583,431 | 96.7446 | 80.0050 | 1646.3605 | 1635.9116 | 0.0000 |
| return_rows | 579,405 | 17.259097 | 592,584 | 96.7612 | 80.0032 | 522.5562 | 1636.8727 | 236.0002 |
| compact_rows | 861,731 | 11.604553 | 891,090 | 96.7720 | 80.0008 | 523.5517 | 513.3398 | 236.0002 |

Attribute-major compaction saves 5.813541 ms against fresh baseline and 5.923950 ms against its disabled control. Caller throughput increases 50.10% against fresh baseline and 40.05% against the established reference. The two-tag mean is 0.0152 percentage points below the historical floor. This cap-24 setting misses the accuracy requirement.

### Secondary cap-32 control

| Configuration | Caller QPS | Caller ms | Resident QPS | One-tag recall % | Two-tag AND recall % | Bridge loads/query | Consumed queue rows/query | Extra index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 574,300 | 17.412508 | 587,229 | 96.7298 | 80.0020 | 1646.6176 | 1636.1857 | 0.0000 |
| control_disabled | 570,427 | 17.530712 | 583,201 | 96.7358 | 80.0042 | 1646.5580 | 1636.1063 | 0.0000 |
| return_rows | 578,632 | 17.282142 | 591,811 | 96.7636 | 80.0070 | 522.2975 | 1636.7603 | 236.0002 |
| compact_rows | 860,769 | 11.617525 | 890,084 | 96.7538 | 80.0062 | 523.4875 | 513.2350 | 236.0002 |

Compaction's caller median is 11.617525 ms, a 5.794982-ms saving and 49.88% throughput gain against the same-cap fresh baseline. Relative to the historical 615,292-QPS setting, its QPS gain is 39.90%. Its mean recall is 96.7538% for one-tag and 80.0062% for two-tag queries. Both means fall below their historical floors. The remaining caller-time gap to 10.00 ms is 1.617525 ms.

Saved iteration counts explain the small cap effect. Most searches stop when the frontier has no new parent before reaching the iteration cap. The following counts include all ten timed repetitions.

| Cap | Variant | Mean iterations | Query-repetitions reaching cap | Total query-repetitions |
|---|---|---:|---:|---:|
| 24 | baseline | 16.713240 | 613 | 100000 |
| 24 | compact_rows | 16.706590 | 604 | 100000 |
| 32 | baseline | 16.716420 | 11 | 100000 |
| 32 | compact_rows | 16.713900 | 13 | 100000 |

### Why parallel compaction saves time

The serial-pruning and compaction variants load similar numbers of bridge
adjacency rows. Compaction also removes rejected entries from the serial
bridge-processing loop. The following counters are per query from the
separate attribute-major cap-24 profile.

| Counter | Baseline | Disabled | Serial pruning | Compaction |
|---|---:|---:|---:|---:|
| bridge_rows_requested | 1,757.7250 | 1,757.7132 | 1,757.6082 | 1,757.5625 |
| bridge_mask_rows_tested | 0.0000 | 0.0000 | 1,647.2760 | 1,757.5625 |
| bridge_mask_rows_rejected | 0.0000 | 0.0000 | 1,124.7198 | 1,133.6067 |
| bridge_return_only_rejected | 0.0000 | 0.0000 | 987.9966 | 995.6673 |
| bridge_rows_loaded | 1,646.5691 | 1,646.3605 | 522.5562 | 523.5517 |
| bridge_rows_consumed | 1,636.1362 | 1,635.9116 | 1,636.8727 | 513.3398 |
| bridge_consumed_with_adjacency | 1,636.1362 | 1,635.9116 | 513.3036 | 513.3398 |
| bridge_queue_rows_removed | 0.0000 | 0.0000 | 0.0000 | 1,133.6067 |
| bridge_mask_words_loaded | 0.0000 | 0.0000 | 2,494.7428 | 2,609.7816 |
| bridge_graph_bytes_loaded | 210,760.8448 | 210,734.1440 | 66,887.1936 | 67,014.6176 |

The compaction pass tests queued requests before emission-budget termination
of the retained-row loop, so its tested count can exceed the original
issued-load count. Some surviving rows are prefetched and never consumed.
The difference between independently launched baseline and enabled counters
also includes scheduling-dependent search-work changes. The rejection count
records actual proof decisions inside the enabled kernel.

| Configuration | Bridge-stage cycle share % | Compaction cycle share % |
|---|---:|---:|
| baseline | 86.2687 | 0.0000 |
| control_disabled | 84.5377 | 0.0000 |
| return_rows | 81.7552 | 0.0000 |
| compact_rows | 67.9456 | 7.6091 |

The compaction interval lies inside the bridge-stage interval. These shares
sum instrumented per-CTA clock intervals and include profiling overhead.
They describe the instrumented kernel. Uninstrumented wall time and actual
DRAM traffic require their respective measurements. Graph-byte counters
count logical issued adjacency bytes. The largest measured search-stage
share after compaction is still the two-hop bridge stage.

### Numerical controls and predicate-dependent fallback

The numerical columns and predicate batches are synthetic. They use finite,
inclusive FP32 range semantics and the full database/query sizes. The mixed
numerical batch contains 5,000 tag-plus-range queries and 5,000 mixed-DNF
queries. The following table reports five-repetition medians.

| Workload | Variant | Caller QPS | Caller ms | Resident QPS | Recall by family % | Bridge loads/query |
|---|---|---:|---:|---:|---|---:|
| numeric_only_finite_mode1 | baseline | 330,989 | 30.212513 | 335,259 | numeric_only 91.822 | 2028.6801 |
| numeric_only_finite_mode1 | control_disabled | 360,034 | 27.775154 | 365,184 | numeric_only 91.822 | 2028.7110 |
| numeric_only_finite_mode1 | return_rows | 229,695 | 43.535940 | 231,747 | numeric_only 91.822 | 1935.3586 |
| numeric_only_finite_mode1 | compact_rows | 308,535 | 32.411264 | 312,248 | numeric_only 91.822 | 1935.3475 |
| numeric_only_finite_mode2 | baseline | 330,944 | 30.216615 | 335,246 | numeric_only 91.822 | 2028.6906 |
| numeric_only_finite_mode2 | control_disabled | 356,926 | 28.016990 | 361,984 | numeric_only 91.822 | 2028.6995 |
| numeric_only_finite_mode2 | return_rows | 229,797 | 43.516737 | 231,858 | numeric_only 91.822 | 1935.3768 |
| numeric_only_finite_mode2 | compact_rows | 350,686 | 28.515563 | 355,551 | numeric_only 91.822 | 2028.6950 |
| mixed_numeric_finite_mode1 | baseline | 470,684 | 21.245673 | 479,479 | mixed_dnf 82.906, tag_plus_range 85.694 | 1352.0034 |
| mixed_numeric_finite_mode1 | control_disabled | 465,741 | 21.471170 | 474,200 | mixed_dnf 82.906, tag_plus_range 85.694 | 1352.0145 |
| mixed_numeric_finite_mode1 | return_rows | 313,083 | 31.940400 | 316,877 | mixed_dnf 82.906, tag_plus_range 85.694 | 916.8057 |
| mixed_numeric_finite_mode1 | compact_rows | 448,175 | 22.312725 | 456,188 | mixed_dnf 82.906, tag_plus_range 85.694 | 916.8312 |
| mixed_numeric_finite_mode2 | baseline | 470,115 | 21.271397 | 478,775 | mixed_dnf 82.906, tag_plus_range 85.694 | 1351.9984 |
| mixed_numeric_finite_mode2 | control_disabled | 464,222 | 21.541432 | 472,729 | mixed_dnf 82.906, tag_plus_range 85.694 | 1352.0210 |
| mixed_numeric_finite_mode2 | return_rows | 317,706 | 31.475653 | 321,639 | mixed_dnf 82.906, tag_plus_range 85.694 | 916.8091 |
| mixed_numeric_finite_mode2 | compact_rows | 465,836 | 21.466784 | 474,291 | mixed_dnf 82.906, tag_plus_range 85.694 | 1352.0047 |

Mode 1 regresses on both numerical batches. An overlapping numerical
summary permits every valid neighbor slot, leaving limited pruning power.
Mode 2 bypasses compaction and summary pruning on these descriptors. Its
comparison with the disabled control exposes the remaining parent-visited
and reverse-slot bookkeeping cost. The frozen original and newly compiled
disabled binary also have different numerical timings. That compiler/path
difference is visible in the controls and contributes to comparisons with
the original. Numerical gains relative to the original cannot all be
attributed to empty-row pruning.

### Correctness, determinism and feature coverage

All 21 focused CPU tests pass. The CUDA correctness executable passes
3,492,000 independent edge comparisons and 3,200 production compaction-queue
checks, with zero false negatives and zero CPU/GPU mismatches. It exercises
block sizes 32, 64, 128 and 256, queue lengths 0, 1, 31, 32, 33, 97, 127 and
128, exact retained order and sidecars, scalar/warp mask agreement, partial
rows, attributes above 64, unindexed attributes, conjunctions, OR/DNF,
numerical endpoints and source-parent visited authorization.

The fixed-input queue checks establish stable compaction for each checked
input. Full searches have atomic bridge claims and candidate reservations.
Independent launches can produce different schedules and different result
IDs. The following comparisons use saved per-repetition output IDs and
compare IDs only inside each query.

| Comparison | Repetition pairs | Identical top-10 sets % | Mean top-10 set overlap % | Identical ordered results % |
|---|---:|---:|---:|---:|
| mixed_row, baseline_across_sweeps | 25 | 95.8024 | 99.4192 | 95.7108 |
| mixed_row, baseline_vs_compaction | 100 | 95.6651 | 99.4048 | 95.5700 |
| mixed_attribute, baseline_across_sweeps | 25 | 95.8100 | 99.4275 | 95.7124 |
| mixed_attribute, baseline_vs_compaction | 100 | 95.7393 | 99.4170 | 95.6394 |
| mixed_attribute_cap32, baseline_across_sweeps | 25 | 95.7424 | 99.4158 | 95.6444 |
| mixed_attribute_cap32, baseline_vs_compaction | 100 | 95.6393 | 99.4010 | 95.5438 |

Across 200 timed full batches, there are 0 filter violations, 0 duplicate IDs, 0 short results and 0 empty results. Recall uses the established exhaustive FP64 distance-aware tie evaluation and denominator `10 * query_count`, with the same supplied ground truth for every variant.

GPU validation covers the existing categorical/multivalued-tag predicates,
bounded DNF and finite inclusive FP32 ranges. Full typed CUDA expression
trees, null/NOT serving, exact int64 timestamp serving and sparse
high-cardinality serving still need implementation. CPU typed-predicate
tests have separate coverage. A custom exact evaluator can conservatively
retain every slot at this pruning interface once integrated into serving.

### Index memory and build cost

Compaction uses the same 236,000,200 additional index bytes as serial
source-parent pruning on the original mixed workload. Categorical masks
cost 200,000,000 bytes, the attribute directory 200 bytes, reverse slots
32,000,000 bytes and valid-slot words 4,000,000 bytes. The tracked index
payload grows from 646,382,100 to 882,382,300 bytes. Two numerical columns
add 16,000,000 bytes of bounds and use the existing numerical columns,
giving 252,000,200 additional index bytes on the numerical workloads.
These payload totals exclude query buffers, visited scratch, allocator
overhead and unrelated GPU contexts.

| Mixed experiment | Variant | Metadata construction ms per launch |
|---|---|---|
| mixed_row | return_rows | 1657.070, 1796.240 |
| mixed_row | compact_rows | 1913.810, 2039.570 |
| mixed_attribute | return_rows | 2125.890, 2241.730 |
| mixed_attribute | compact_rows | 1698.900, 1701.690 |
| mixed_attribute_cap32 | return_rows | 1817.070, 2142.650 |
| mixed_attribute_cap32 | compact_rows | 1995.110, 2067.830 |

The native `BRIDGE_MASK_BUILD.build_ms` interval includes masks, reverse slots
and valid/bounds construction together. Its `bytes` field counts only
categorical masks and their attribute map. Per-launch manifests also record
host loading and total index setup time.

The original kernel records 78 registers, 3,088 static shared bytes and 8
local bytes. Serial pruning records 80 registers, 3,536 static shared bytes
and 16 local bytes. Compaction records 80 registers, 3,664 static shared
bytes and 24 local bytes. All use 4,721 dynamic shared bytes and report six
active CTAs per SM in the runtime inspection.

### Changed paths and exact commands

- `kernel/bridge_queue_compaction.cuh` implements the parallel proof pass
  and stable in-place queue compaction.
- `kernel/bridge_empty_rows.cuh` adds the scalar summary evaluator and
  runtime mode.
- `kernel/device_common_jit.cuh` invokes compaction before bridge loads and
  exposes its counters.
- `kernel/search_single_cta_jit.cuh` selects the per-query compaction path.
- `kernel/host_runtime_utils.hpp` parses and validates the switch, uploads
  its context and records it in manifests.
- `kernel/stage_profiler.cuh` and `kernel/driver_b.cu` expose removed-queue
  counts and compaction cycles.
- `kernel/test_bridge_position_masks.cu` validates masks and the actual
  production compaction function.
- `CMakeLists.txt` adds `search_b_compact`, `search_b_compact_profile` and
  `test_bridge_queue_compaction`.
- `scripts/35_benchmark_bridge_position_masks.py` adds the four-way
  comparison, predicate fallback mode and explicit baseline-cap control.

Build and test from `/home/ali/GPU-Graph-FilteredSearch`.

```bash
export LD_LIBRARY_PATH=/data2/ali/envs/cuvs-cpp-129/lib:/data2/ali/envs/cuvs-cpp-129/targets/x86_64-linux/lib
CUDACXX=/data2/ali/envs/cuvs-cpp-129/bin/nvcc CUDAHOSTCXX=/usr/bin/g++ \
  cmake -S . -B /data1/ali/navix-bridge-compaction_20261210/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build /data1/ali/navix-bridge-compaction_20261210/build \
  --target search_b_compact search_b_compact_profile test_bridge_queue_compaction -j 2
/data2/ali/envs/cuvs-cpp-129/bin/python -m pytest -q \
  scripts/test_bridge_empty_rows.py scripts/test_bridge_origin_study.py \
  scripts/test_generic_predicates.py scripts/test_typed_predicates.py
CUDA_VISIBLE_DEVICES=0 \
  /data1/ali/navix-bridge-compaction_20261210/build/test_bridge_queue_compaction
```

The following command reproduces the cap-24 attribute-major comparison.
Choose a fresh output directory. It runs separate profiles after timing.

```bash
/data2/ali/envs/cuvs-cpp-129/bin/python scripts/35_benchmark_bridge_position_masks.py \
  --baseline-command /data1/ali/navix-bridge-compaction_20261210/mixed_command.json \
  --binary /data1/ali/navix-bridge-compaction_20261210/build/search_b_compact \
  --profile-binary /data1/ali/navix-bridge-compaction_20261210/build/search_b_compact_profile \
  --previous-binary /data1/ali/navix-bridge-return_20261210/build/search_b_return \
  --previous-profile-binary /data1/ali/navix-bridge-return_20261210/build/search_b_return_profile \
  --baseline-profile-binary /data1/ali/navix-bridge-return_20261210/original_search_b_profile \
  --compaction-only --return-layout attribute --compaction-mode 1 \
  --cap 24 --baseline-cap 24 --budget-mib 256 --gpu 0 --pairs 2 \
  --output /data1/ali/navix-bridge-compaction_20261210/reproduction_attribute_cap24
```

For the secondary cap-32 control, use `--cap 32 --baseline-cap 32`
and a fresh output path. For the row-major control, use
`--return-layout row`. The completed numerical controls use
`numeric_only_finite_command.json` or `mixed_numeric_finite_command.json`
from the artifact root as `--baseline-command`, `--pairs 1`, and
`--compaction-mode 1` or `--compaction-mode 2`. Each full runner invocation
is recorded in `*_runner_command.json`. `run_remaining.py` records the
sequential numerical schedule and the rejected cap-25 attempt. The separate
cap-32 launch is recorded in `mixed_attribute_cap32_runner_command.json`.

Artifacts are under `/data1/ali/navix-bridge-compaction_20261210`.
`final_comparison.json` combines medians, variation, recall ranges, profiles,
repeatability and memory. `iteration_cap_diagnostic.json` records the early
termination counts. `final_raw_repetitions.csv` retains every timed
observation. Each native output has its command, input and executable hashes,
manifest, timings and per-repetition IDs. `before/`, `before_hashes.json`,
`changes_from_before.patch`, `source_snapshot/` and
`benchmark_runner_first_sweep.py` preserve source provenance. The archived
first-sweep runner matches the hash recorded by the first mixed comparison.
The later runner adds the explicit baseline-cap flag with default 24.

### Raw caller times and variation

Each row lists the five timed full-batch caller times in measurement order.
Resident times and per-repetition recall are in the combined CSV and native
JSON records.

| Experiment | Sweep | Variant | Caller ms |
|---|---:|---|---|
| mixed_row | 1 | baseline | 17.381835, 17.425625, 17.299336, 17.193101, 17.176163 |
| mixed_row | 1 | control_disabled | 17.720203, 17.621121, 17.507475, 17.543934, 17.490748 |
| mixed_row | 1 | return_rows | 17.110390, 17.027274, 17.026832, 17.026064, 17.002599 |
| mixed_row | 1 | compact_rows | 12.145804, 12.155843, 12.153305, 12.132170, 12.203888 |
| mixed_row | 2 | compact_rows | 12.127242, 12.136413, 12.132751, 12.181332, 12.132337 |
| mixed_row | 2 | return_rows | 17.005655, 17.020462, 17.017281, 17.012865, 17.012519 |
| mixed_row | 2 | control_disabled | 17.852200, 17.691945, 17.639690, 17.495015, 17.523106 |
| mixed_row | 2 | baseline | 17.433701, 17.381464, 17.404465, 17.406871, 17.405479 |
| mixed_attribute | 1 | baseline | 17.399184, 17.427954, 17.420285, 17.407072, 17.415903 |
| mixed_attribute | 1 | control_disabled | 17.535310, 17.501407, 17.495546, 17.480993, 17.521260 |
| mixed_attribute | 1 | return_rows | 17.365087, 17.261723, 17.273690, 17.267936, 17.255743 |
| mixed_attribute | 1 | compact_rows | 11.626473, 11.670041, 11.695734, 11.594541, 11.589156 |
| mixed_attribute | 2 | compact_rows | 11.609621, 11.595778, 11.606008, 11.603097, 11.584568 |
| mixed_attribute | 2 | return_rows | 17.283629, 17.256471, 17.248043, 17.235828, 17.104225 |
| mixed_attribute | 2 | control_disabled | 17.725429, 17.603981, 17.619579, 17.640509, 17.521695 |
| mixed_attribute | 2 | baseline | 17.459199, 17.406404, 17.424662, 17.395999, 17.426752 |
| numeric_only_finite_mode1 | 1 | baseline | 30.364970, 30.340635, 30.212513, 30.154298, 30.026327 |
| numeric_only_finite_mode1 | 1 | control_disabled | 27.782351, 27.775154, 27.765042, 27.610945, 27.826527 |
| numeric_only_finite_mode1 | 1 | return_rows | 43.543376, 43.558469, 43.535940, 43.467572, 43.200625 |
| numeric_only_finite_mode1 | 1 | compact_rows | 32.537580, 32.470028, 32.411264, 32.366696, 32.371430 |
| numeric_only_finite_mode2 | 1 | baseline | 30.386080, 30.226827, 30.166255, 30.216615, 30.174738 |
| numeric_only_finite_mode2 | 1 | control_disabled | 28.131675, 28.081609, 28.016990, 27.844982, 27.933807 |
| numeric_only_finite_mode2 | 1 | return_rows | 43.551013, 43.529576, 43.516737, 43.433909, 43.327286 |
| numeric_only_finite_mode2 | 1 | compact_rows | 28.541372, 28.595302, 28.412707, 28.515563, 28.417836 |
| mixed_numeric_finite_mode1 | 1 | baseline | 21.245673, 21.320077, 21.291322, 21.130126, 20.629677 |
| mixed_numeric_finite_mode1 | 1 | control_disabled | 21.523970, 21.513329, 21.471170, 21.451010, 21.178704 |
| mixed_numeric_finite_mode1 | 1 | return_rows | 31.984692, 31.952130, 31.921431, 31.854458, 31.940400 |
| mixed_numeric_finite_mode1 | 1 | compact_rows | 22.362621, 22.327239, 22.312725, 22.277607, 22.243668 |
| mixed_numeric_finite_mode2 | 1 | baseline | 21.320501, 21.257343, 21.299109, 21.271397, 21.263394 |
| mixed_numeric_finite_mode2 | 1 | control_disabled | 21.541432, 21.545580, 21.566637, 21.462523, 21.075996 |
| mixed_numeric_finite_mode2 | 1 | return_rows | 31.948053, 31.628757, 31.475653, 31.229385, 31.149069 |
| mixed_numeric_finite_mode2 | 1 | compact_rows | 21.889795, 21.576579, 21.466784, 21.463518, 21.358047 |
| mixed_attribute_cap32 | 1 | baseline | 17.629858, 17.507925, 17.396078, 17.385078, 17.486322 |
| mixed_attribute_cap32 | 1 | control_disabled | 17.755564, 17.613965, 17.534760, 17.515824, 17.621533 |
| mixed_attribute_cap32 | 1 | return_rows | 17.354760, 17.273240, 17.264251, 17.287079, 17.338574 |
| mixed_attribute_cap32 | 1 | compact_rows | 11.618300, 11.621693, 11.606375, 11.594079, 11.614364 |
| mixed_attribute_cap32 | 2 | compact_rows | 11.608443, 11.616751, 11.631424, 11.621987, 11.631814 |
| mixed_attribute_cap32 | 2 | return_rows | 17.313455, 17.299341, 17.274635, 17.277204, 17.249964 |
| mixed_attribute_cap32 | 2 | control_disabled | 17.509403, 17.536454, 17.526665, 17.462310, 17.313300 |
| mixed_attribute_cap32 | 2 | baseline | 17.524102, 17.416360, 17.408548, 17.408655, 17.388266 |

| Experiment | Variant | Minimum ms | Maximum ms | Population standard deviation ms |
|---|---|---:|---:|---:|
| mixed_row | baseline | 17.176163 | 17.433701 | 0.090224 |
| mixed_row | control_disabled | 17.490748 | 17.852200 | 0.113302 |
| mixed_row | return_rows | 17.002599 | 17.110390 | 0.029234 |
| mixed_row | compact_rows | 12.127242 | 12.203888 | 0.023618 |
| mixed_attribute | baseline | 17.395999 | 17.459199 | 0.017372 |
| mixed_attribute | control_disabled | 17.480993 | 17.725429 | 0.075187 |
| mixed_attribute | return_rows | 17.104225 | 17.365087 | 0.060541 |
| mixed_attribute | compact_rows | 11.584568 | 11.695734 | 0.035000 |
| numeric_only_finite_mode1 | baseline | 30.026327 | 30.364970 | 0.124459 |
| numeric_only_finite_mode1 | control_disabled | 27.610945 | 27.826527 | 0.073591 |
| numeric_only_finite_mode1 | return_rows | 43.200625 | 43.558469 | 0.133970 |
| numeric_only_finite_mode1 | compact_rows | 32.366696 | 32.537580 | 0.064738 |
| numeric_only_finite_mode2 | baseline | 30.166255 | 30.386080 | 0.079477 |
| numeric_only_finite_mode2 | control_disabled | 27.844982 | 28.131675 | 0.102648 |
| numeric_only_finite_mode2 | return_rows | 43.327286 | 43.551013 | 0.082404 |
| numeric_only_finite_mode2 | compact_rows | 28.412707 | 28.595302 | 0.071201 |
| mixed_numeric_finite_mode1 | baseline | 20.629677 | 21.320077 | 0.255201 |
| mixed_numeric_finite_mode1 | control_disabled | 21.178704 | 21.523970 | 0.127305 |
| mixed_numeric_finite_mode1 | return_rows | 31.854458 | 31.984692 | 0.043283 |
| mixed_numeric_finite_mode1 | compact_rows | 22.243668 | 22.362621 | 0.040954 |
| mixed_numeric_finite_mode2 | baseline | 21.257343 | 21.320501 | 0.023837 |
| mixed_numeric_finite_mode2 | control_disabled | 21.075996 | 21.566637 | 0.184644 |
| mixed_numeric_finite_mode2 | return_rows | 31.149069 | 31.948053 | 0.287525 |
| mixed_numeric_finite_mode2 | compact_rows | 21.358047 | 21.889795 | 0.182982 |
| mixed_attribute_cap32 | baseline | 17.385078 | 17.629858 | 0.075990 |
| mixed_attribute_cap32 | control_disabled | 17.313300 | 17.755564 | 0.108509 |
| mixed_attribute_cap32 | return_rows | 17.249964 | 17.354760 | 0.031686 |
| mixed_attribute_cap32 | compact_rows | 11.594079 | 11.631814 | 0.010919 |

| Experiment | Variant | One-tag recall range % | Two-tag AND recall range % |
|---|---|---:|---:|
| mixed_row | baseline | 96.7180–96.7920 | 79.9860–80.0200 |
| mixed_row | control_disabled | 96.6960–96.7760 | 79.9840–80.0140 |
| mixed_row | return_rows | 96.6420–96.7720 | 79.9900–80.0200 |
| mixed_row | compact_rows | 96.7180–96.8080 | 79.9860–80.0200 |
| mixed_attribute | baseline | 96.6700–96.8360 | 79.9940–80.0200 |
| mixed_attribute | control_disabled | 96.7040–96.7840 | 79.9940–80.0140 |
| mixed_attribute | return_rows | 96.7000–96.8180 | 79.9900–80.0160 |
| mixed_attribute | compact_rows | 96.7220–96.8920 | 79.9860–80.0160 |
| mixed_attribute_cap32 | baseline | 96.7020–96.7580 | 79.9900–80.0120 |
| mixed_attribute_cap32 | control_disabled | 96.6420–96.8100 | 79.9960–80.0100 |
| mixed_attribute_cap32 | return_rows | 96.6560–96.8060 | 80.0000–80.0160 |
| mixed_attribute_cap32 | compact_rows | 96.6900–96.8220 | 79.9920–80.0160 |

### Decision

Parallel checking plus stable queue compaction produces a mixed-workload throughput gain. The primary cap-24 operating point achieves 861,731 caller QPS at 96.7720% one-tag and 80.0008% two-tag recall. Its batch median exceeds the 10.00-ms target by 1.604553 ms. Its two-tag recall misses the 80.016% floor by 0.0152 percentage points. The 1,000,000-QPS target requires further measured savings and recall recovery. Matched-recall success has yet to be demonstrated.

The numerical controls demonstrate the need for predicate-dependent activation. The mask index adds about 236 MB on this 50-attribute dataset. The measured bridge stage remains the largest search-stage cost. Parallel removal of provably unproductive bridge requests saves 5.813541 ms on the measured categorical mixed batch. Broader typed GPU predicate coverage and held-out operating-point confirmation remain pending.
