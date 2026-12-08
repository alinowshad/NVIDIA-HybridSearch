# NaviX established generic-predicate baseline

This release freezes the generic-predicate source snapshot used for the established full-batch result. The serving sources and CMake configuration are byte-identical to the supplied source archive identified by `d08c39f87d332c978df53c29a8ae3a0f6ec7a139`. Portable preparation, execution, validation, and documentation were added around those sources. `SOURCE_PROVENANCE.json` records every kernel hash.

## Established measurement

| Workload | Caller QPS | Caller batch | Resident QPS | Mixed Recall@10 | One tag | Two-tag AND | Filter violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| SIFT1M, original-order 10,000-query mixed batch | 615,292 | 16.252452 ms | 630,180 | 88.394% | 96.772% | 80.016% | 0 |

The batch contains 5,000 one-tag and 5,000 two-tag AND queries over one million 128-dimensional vectors. The measurement used an RTX A6000, two warmups, and five timed repetitions. `results/established_baseline.json` contains the original raw times. These are historical measurements. Fresh validation results are supplied separately in `results/release_validation.json`.

Exact reproduction requires the same vectors, vector attributes, predicates, graph, centroids, and ground truth. The source archive contains code and small result records. Dataset and index artifacts are supplied separately by the experiment owner. Regenerating categorical labels or constructing a new graph defines a new experiment.

## Requirements and build

Use Linux, an NVIDIA CUDA GPU, CUDA Toolkit 12.x with cuBLAS, CMake 3.20 or newer, a CUDA-supported C++17 compiler, Python 3.10 or newer, and NumPy. The release was tested with CUDA 12.9, GCC 13, Python 3.14, NumPy, and an RTX A6000. The supplied compatibility headers support standalone compilation.

From the extracted release directory, run

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDAHOSTCXX=/usr/bin/g++
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
CUDA_ARCH=86 BUILD_JOBS=4 bash build.sh build
python -m unittest discover -s scripts -p 'test*.py'
```

Set `CUDACXX` and the library path to the CUDA installation on the target machine. For an environment-packaged CUDA toolkit, the libraries may be in `lib` and `targets/x86_64-linux/lib`. CUDA architecture 86 matches the RTX A6000. Choose the appropriate architecture when building for another GPU.

The build produces `build/search_b_corrected` and `build/build_cagra_index`. Additional historical targets remain available through CMake. The documented experiment runs `search_b_corrected`.

## Run an already prepared baseline

Create `data/prepared/baseline.json` with paths relative to that JSON file

```json
{
  "dataset": "dataset",
  "index": "cagra_index.bin",
  "truth": "truth.i64",
  "centroids": "centroids.f32",
  "cluster_offsets": "cluster_offsets.u32",
  "query_dnf": "query.dnf",
  "new_to_original": "new_to_original.u32"
}
```

The `new_to_original` mapping is optional when application IDs already equal physical IDs. Add `"numeric": "numeric.bin"` when predicates reference numerical columns.

Run the complete batch on the selected GPU

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py \
  --config data/prepared/baseline.json \
  --binary build/search_b_corrected \
  --output runs/baseline-full10k
```

Use a new output directory for every run. The wrapper requires all 1,000,000 base vectors and all 10,000 queries by default. The input query order passes through directly. `--expected-base` and `--expected-queries` allow an explicitly different complete workload.

The fixed serving parameters are width 4, itopk 64, iteration cap 24, 32 routed seeds, emission cap 76, 32-bit edges, and two-hop Bloom filtering disabled. The router uses the cluster-offset view. Graph traversal can reach the entire graph. The baseline operates independently for each query.

The output's `native/` subdirectory contains the binary's execution artifacts. The output includes the exact executable command, native caller and resident timings for all five repetitions, final IDs, every repetition's IDs, iteration counts, a native execution manifest, and a validated `summary.json`. Validation evaluates every returned row against the DNF predicate, checks duplicate and out-of-range IDs, and reports recall by filter family. When a mapping is available, `repetitions_original_ids.u32` contains restored application IDs.

Caller time follows the historical binary's complete-batch definition. It includes query and predicate transfers, routing, graph search, and result downloads within each timed call. Index loading, graph packing, input parsing, offline preparation, validation, and offline ID restoration occur outside that interval. Resident time measures the GPU-resident serving pipeline using CUDA events. The wrapper records ID-restoration time separately. Applications requiring restoration inside their API should add that cost to their own caller measurement.

## Prepare the baseline from original-ID inputs

Supply an original-ID vector dataset, the corresponding degree-32 graph, 256 coarse centroids, predicates, and exact filtered ground truth. Prepare the physical ordering with

```bash
python scripts/prepare_baseline.py \
  --dataset data/original \
  --index artifacts/original_cagra.bin \
  --centroids artifacts/centroids.f32 \
  --truth artifacts/original_truth.i64 \
  --query-dnf data/original/query.dnf \
  --output data/prepared
```

Add `--numeric data/original/numeric.bin` for numerical columns. The script assigns each vector to its nearest centroid, orders clusters by cluster ID, and uses stable increasing squared centroid distance inside each cluster. Equal distances preserve original row order. It then permutes vectors, CSR attributes, graph rows, graph destinations, numerical columns, and truth IDs consistently. Original graph neighbor-slot order is preserved. Query order and predicate order are preserved. Both ID mappings and 257 cluster offsets are saved. Each vector has one physical copy in the prepared serving dataset.

For a new dataset, exhaustive FP64 filtered truth can be generated before reordering

```bash
python scripts/make_truth.py \
  --dataset data/original \
  --query-dnf data/original/query.dnf \
  --output artifacts/original_truth.i64
```

Add `--numeric data/original/numeric.bin` when needed. This CPU utility evaluates each predicate over the entire base and scores every eligible vector using FP64 squared L2. It breaks exact distance ties by original ID and writes `-1` for missing results. It can take substantial time for broad filters.

The preserved SIFT preparation helper converts SIFT `.fvecs` or `.fbin`, trains coarse centroids, and constructs a graph

```bash
python scripts/00_prepare_from_sift.py \
  --raw-sift-dir data/raw-sift \
  --dataset data/original \
  --artifacts-dir artifacts \
  --build-dir build \
  --n-coarse 256 --num-tags 50 --degree 32 \
  --intermediate-degree 64 --probes 32 --seed 42
```

Place the original CSR labels in `data/original/base.spmat` and `data/original/query.spmat` before this step to preserve them. When absent, this helper generates synthetic single-label metadata. Those generated labels require an explicitly labeled synthetic benchmark. Build the intended DNF workload and its filtered truth separately using the examples below. This helper's legacy tag-only truth applies to its tag-only query inputs.

The GPU graph builder is also directly callable

```bash
CUDA_VISIBLE_DEVICES=0 build/build_cagra_index \
  --dataset data/original/base.fbin \
  --output artifacts/original_cagra.bin \
  --degree 32 --intermediate-degree 64 --probes 32
```

The graph builder and its random or numerical behavior can produce a graph differing from the archived benchmark graph. Preserve input and graph hashes for every measured experiment.

## Predicates and feature encoding

The CUDA fast path supports globally numbered categorical attribute IDs, multi-valued categorical rows, conjunctions, disjunctions through bounded DNF, and finite FP32 inclusive ranges. Each DNF query contains 1–4 OR clauses. Each clause contains up to eight categorical requirements and up to two numerical ranges, combined with AND. An empty clause evaluates true. Categorical IDs must be within the base schema.

Boolean values and dictionary-encoded strings can be represented by categorical IDs. Allocate distinct IDs to distinct field/value pairs, so a value named `red` in one field cannot collide with another field's dictionary. A multi-valued row stores each present attribute ID in its CSR list. An AND requires the same row to contain every requested ID. IN and contains-any can use OR clauses within the descriptor limits. Contains-all uses categorical requirements in one clause.

The serving capability is bounded DNF over categorical membership and finite FP32 ranges. Full variable-length expressions, GPU NOT, nullable typed columns, and precision-preserving 64-bit integer or timestamp comparisons require further implementation. The baseline loader rejects non-finite numeric values. Encode timestamps only when their chosen representation preserves the application's required precision. Dense bitplanes scale with the number of categorical IDs, so high-cardinality schemas need separate memory planning.

For example, query zero can require attributes 1 and 7. Query one can require attribute 3 with column zero in [10, 20], or attribute 9

```python
from pathlib import Path
import sys
sys.path.insert(0, 'scripts')
from test_generic_predicates import write_query_dnf

write_query_dnf(Path('data/original/query.dnf'), [
    [([1, 7], [])],
    [([3], [(0, 10.0, 20.0)]), ([9], [])],
])
```

The outer list has one entry per query vector, in identical order. Its inner list contains OR clauses. Each clause is a pair of categorical IDs and numerical range triples. The original 10,000-query reproduction requires 10,000 such entries.

## Binary formats

All numbers use little-endian encoding.

| File | Encoding |
|---|---|
| `base.fbin`, `query.fbin` | int32 row count, int32 dimension, row-major FP32 values |
| `base.spmat`, `query.spmat` | int64 rows, columns and nnz, int64 CSR offsets[rows+1], int32 categorical IDs[nnz], optional FP32 values[nnz] |
| `centroids.f32` | Raw FP32[256][128], row-major |
| `cluster_offsets.u32` | Raw uint32[257], first 0, last N, nondecreasing |
| `truth.i64` | Raw int64[queries][10], physical IDs, -1 padding |
| ID mapping files | Raw uint32[N] |
| `numeric.bin` | uint32 N, uint32 columns, FP32[columns][N] in column-major/SoA order |
| `query.dnf` | uint32 queries, then the variable-length records below |

Each DNF query starts with uint32 clause count. Each clause stores uint32 categorical count, that many uint32 attribute IDs, uint32 range count, and that many `(uint32 column, float32 low, float32 high)` records. Range endpoints are inclusive. Numerical columns and categorical attributes refer to the same physical row IDs as the vector data.

`cagra_index.bin` uses the preserved CAGRA v6 serializer. It begins with the scalar type marker and six NumPy scalar records, followed by the row-major uint32 graph. Use the included read/write and remapping helpers to preserve this header. The native loader validates the shape against the serving specialization.

Native predictions use raw uint32[queries][10] and sentinel `0xFFFFFFFF`. Repetition files prepend a repetition dimension. Squared distances use FP32. The wrapper's historical recall comparison uses a denominator of ten per query and accepts equal-distance boundary ties using FP64 distances. It reports short and empty result counts separately. For queries with fewer than ten eligible rows, a denominator based on available true neighbors is a separate reporting convention.

## Construction and serving algorithm

Offline construction uses 256 geometric coarse clusters and one shared degree-32 proximity graph. Within each coarse cluster, rows are stored closest to the coarse centroid first. The router gathers seeds from this flat ordered range. There is one level of coarse clusters in this serving path.

At loading time, the engine converts categorical CSR membership into exact attribute bitplanes. One bit position represents one vector ID. For attribute A, bit i is set precisely when vector i has A. Intersecting bitplanes for A and B selects rows possessing both. The bit positions represent rows, and arbitrary supported conjunctions reuse those same bitplanes. Numerical columns remain available for exact checks on the same row.

The engine also builds compact categorical Bloom signatures associated with graph destinations. In the 32-bit packed edge representation, 20 bits identify the destination and 12 bits store a signature. This representation supports up to 2^20 physical vector IDs. A signature can reject an impossible categorical condition cheaply. Exact bitplane and range checks decide eligibility after a signature passes. The historical mixed setting uses these 32-bit edges. The source also supports 64-bit edges for larger or denser schemas.

For each query, the GPU computes distances to the 256 coarse centroids and ranks clusters. The router examines up to 64 nearby clusters, gathers at most 16 exact eligible seeds per cluster, and stops after collecting 32 seeds. Its exact checks use the entire query predicate.

A persistent GPU worker processes one query at a time. Search maintains a candidate frontier and visited structures. It expands up to four promising parents per iteration, checks their direct graph neighbors, and scores eligible new candidates. When a parent has fewer than 13 qualifying direct neighbors, selected first-hop nodes can provide two-hop bridge rows. Existing parent-specific fanout and emission budgets limit that work. The bridge loop uses one-row-ahead prefetch, compact edge checks, exact eligibility evaluation, visited checks, and frontier merging. The iteration cap is 24 in the established setting.

The bridge queue also uses a 512-entry direct-mapped per-query bridge-ID cache to suppress repeated row requests. Hash collisions can evict earlier IDs. This cache is part of the frozen source. Graph search can leave the seed clusters, and graph bridges may pass through ineligible vectors to reach eligible destinations.

The result contains up to ten nearest candidates discovered under these budgets. Recall measures agreement with exhaustive filtered truth. The algorithm remains approximate under fixed budgets. Correct filter enforcement is evaluated separately from nearest-neighbor recall.

## Clean-extraction verification

The release was extracted into a new directory and built using its own build instructions. All 17 CPU tests passed. The extracted executable then searched all one million vectors with all 10,000 queries in original order, using two warmups and five timed repetitions.

| Measurement | Clean-extraction result |
|---|---:|
| Median caller batch time | 16.297481 ms |
| Caller QPS | 613,592 |
| Median resident batch time | 15.912224 ms |
| Resident QPS | 628,448 |
| Mean mixed Recall@10 | 88.3804% |
| Mean one-tag Recall@10 | 96.7556% |
| Mean two-tag AND Recall@10 | 80.0052% |
| Filter violations across all repetitions | 0 |
| Duplicate result IDs across all repetitions | 0 |

Recall fluctuates across repetitions. The validation does not establish both historical recall floors in every run. `results/clean_extraction_validation.json` includes every timing, per-repetition correctness result and input hash. `results/verification.json` summarizes the verification environment. The original 615,292-QPS measurement remains the established historical reference.

## Reproducibility and sharing

The important historical SHA-256 hashes are

```text
query.fbin  9b0082b67d0ac55b4c7d42216560344567ad87ce3e75a9d5214a0762f1c15d65
query.dnf   ed4d6a3ba1af0074f4c40203868d764d10dc3af7ec449100588b1403b6980e1a
graph       df790cd9a160f2e03ef64d0fe1890bd4d81018da78a7eefdae11a34b24d36189
```

The runner hashes every supplied input and the executable. Native manifests record the GPU and runtime configuration. Keep full raw timing records alongside recall results. Run on an idle GPU and preserve original query ordering. Use instrumented binaries for work analysis and the uninstrumented binary for reported throughput.

The archive contains inherited copyright and SPDX notices. `THIRD_PARTY_NOTICES.md` records source attribution and the available licensing information. Project-wide licensing terms require the repository owner's choice.
