# NVIDIA HybridSearch

GPU filtered approximate nearest-neighbor search with conservative bridge-row pruning and parallel stable queue compaction.

The root directory contains the tested compaction implementation. `baseline/` contains the complete source of the previously published generic-predicate baseline at commit `db95cac6f57915466c339e26557738d8c8362680`. Both implementations operate on the same degree-32 graph, vector order, metadata and input query order. Each query has its own traversal state.

## Measured full-workload results

These measurements use all 1,000,000 SIFT vectors, all 10,000 original-order queries and an RTX A6000. The batch contains 5,000 one-tag and 5,000 two-tag AND queries. The experimental rows use ten timed repetitions, with two warmups per launch and reversed variant order on the second sweep. Caller times are medians. Recall values are means across repetitions.

| Configuration | Caller QPS | Caller batch ms | Resident QPS | One-tag Recall@10 | Two-tag Recall@10 | Bridge adjacency loads/query | Additional index bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Established historical baseline | 615,292 | 16.252 | 630,180 | 96.772% | 80.016% | — | 0 |
| Fresh frozen unrestricted control | 574,116 | 17.418 | 587,113 | 96.7602% | 80.0090% | 1,646.57 | 0 |
| New binary, pruning disabled | 570,499 | 17.529 | 583,431 | 96.7446% | 80.0050% | 1,646.36 | 0 |
| Previous serial row pruning | 579,405 | 17.259 | 592,584 | 96.7612% | 80.0032% | 522.56 | 236,000,200 |
| Parallel stable compaction | **861,731** | **11.605** | **891,090** | **96.7720%** | **80.0008%** | **523.55** | **236,000,200** |

Compaction saved 5.814 ms against the fresh baseline and increased measured caller throughput by 50.10%. The two-tag mean falls 0.0152 percentage points below the required 80.016% recall floor. The batch exceeds the 10.00-ms target by 1.605 ms. The experimental result therefore falls short of the combined target. All 200 timed full batches across mixed and numerical controls had zero filter violations and zero duplicate IDs.

Full-kernel atomic scheduling produces run-to-run result variation. Fixed-input GPU tests verify stable compaction and the conservative pruning rules. Recorded baseline-versus-baseline output comparisons quantify the full-search variation. The experimental release preserves the baseline for controlled comparisons. Raw timings, per-family recall, profiles and limitations accompany the report. [Experiment history](EXPERIMENTS_README.md) · [Combined measurements](results/bridge_compaction/final_comparison.json) · [All 200 observations](results/bridge_compaction/final_raw_repetitions.csv)

### Timing boundary

Caller-visible timing covers the native precompiled-descriptor API, including query H2D transfer, seed routing, search, result D2H transfer and synchronization. Predicate parsing/compilation and application-ID restoration occur outside that interval. The wrapper reports application-ID restoration separately. Index construction and metadata upload are offline setup costs. Resident timing covers the GPU-resident routing/search pipeline. Instrumented profiling runs provide work counters separately from throughput runs.

## Build

Use Linux, CUDA Toolkit 12.x with cuBLAS, a CUDA-supported C++17 compiler, CMake 3.20 or newer, Python 3.10–3.14, NumPy and pytest. This snapshot was tested with CUDA 12.9, GCC 13 and compute capability 8.6. Python research scripts use an import API deprecated in Python 3.15.

From the repository root, run

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDAHOSTCXX=/usr/bin/g++
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
CUDA_ARCH=86 BUILD_JOBS=4 bash build.sh build
cmake -S baseline -B baseline/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build baseline/build --target search_b_corrected search_b_profile -j 4
```

Set the compiler and library paths for the installed CUDA toolkit. Environment-packaged CUDA libraries may live under `lib` and `targets/x86_64-linux/lib`. Use the target GPU's architecture when compiling for another device. The root build includes the compaction, serial-pruning, disabled-control, profiling, correctness and graph-construction targets.

## Supply the dataset and index

Place a prepared configuration at `data/prepared/baseline.json`. Paths are relative to that JSON file.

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

Add `"numeric": "numeric.bin"` when the predicates use numerical columns. The ID mapping is optional when application IDs equal physical vector IDs. A template is available under `examples/prepared.json`.

Exact reproduction requires the original attributes, predicates, graph, centroids and filtered truth as well as SIFT vectors. These large input artifacts must be supplied separately. Rebuilding the graph or generating attributes creates a fresh experiment. The baseline guide describes every binary format, categorical encoding, predicate descriptor and preparation command. [Data formats and construction guide](baseline/README.md)

To prepare centroid-ordered storage from an existing original-ID graph and metadata, run

```bash
python scripts/prepare_baseline.py \
  --dataset data/original \
  --index artifacts/original_cagra.bin \
  --centroids artifacts/centroids.f32 \
  --truth data/original/truth.i64 \
  --query-dnf data/original/query.dnf \
  --output data/prepared
```

Add `--numeric data/original/numeric.bin` when needed. The tool remaps vectors, graph rows, edge destinations, truth IDs, attributes and numeric columns consistently. It keeps neighbor order and original query order. The original-application-ID mappings accompany the prepared output. For raw SIFT conversion and graph construction, follow the baseline guide.

## Run and validate the complete batch

Each command uses two warmups, five timed repetitions and a fresh output directory. The wrapper validates every timed output and writes exact commands, per-family recall, filter violations, duplicate counts and input hashes. Its defaults require all 1M vectors and all 10K queries.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py \
  --config data/prepared/baseline.json \
  --variant baseline \
  --output runs/baseline

CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py \
  --config data/prepared/baseline.json \
  --variant compact \
  --output runs/compact
```

The baseline variant defaults to `baseline/build/search_b_corrected`. Other variants default to `build/search_b_compact`. `--binary` selects an explicitly built executable. The supported wrapper variants are

| Variant | Runtime path |
|---|---|
| `baseline` | Frozen original kernel |
| `disabled` | New binary with row pruning and queue compaction disabled |
| `serial` | Summary-based row pruning in the original bridge loop |
| `compact` | Parallel proof pass and stable queue compaction for supported descriptors |
| `numeric-safe` | Compaction for categorical-only queries, range-containing queries use the traversal fallback |

All variants use width 4, itopk 64, cap 24, 32 routed seeds, emission cap 76 and 32-bit packed edges. The new modes select attribute-major masks with a 256-MiB categorical-mask budget. Local lookup and the expanded two-hop cache are disabled in this comparison. Query processing remains independent.

The wrapper's serial variant runs the serial path compiled in the current compaction executable. The historical serial measurements used the preceding frozen serial executable, whose hash is recorded in the archived experiment manifests. The four-way runner below allows an explicit separate serial binary.

### Interleaved four-way experiment

The runner expects the current diagnostic CLI, including seed dumps. Build its unrestricted control from the root source and create a compatible template

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py \
  --config data/prepared/baseline.json --variant baseline \
  --binary build/search_b_corrected --output runs/current-unrestricted
```

Run the four-way comparison with that template

```bash
python scripts/35_benchmark_bridge_position_masks.py \
  --baseline-command runs/current-unrestricted/command.json \
  --binary build/search_b_compact \
  --profile-binary build/search_b_compact_profile \
  --baseline-profile-binary build/search_b_profile \
  --previous-binary build/search_b_return \
  --previous-profile-binary build/search_b_return_profile \
  --compaction-only --return-layout attribute --compaction-mode 1 \
  --cap 24 --baseline-cap 24 --budget-mib 256 \
  --gpu 0 --pairs 2 --output runs/interleaved-compact
```

The archived experiment used frozen unrestricted and serial executables captured before compaction. This command rebuilds those controls from the current root source. Each result records executable and input hashes. The published historical baseline also has its own source and runner under `baseline/`.

The runner reverses variant order for the second sweep and saves every native command, timing, seed-array comparison, correctness check and separate instrumented profile. Select an idle GPU for performance measurements. Keep complete query batches in original order. For numerical controls, use the corresponding configuration and pass `--compaction-mode 2` to test the per-query range bypass.

## Construction

1. Build one shared degree-32 geometric graph over the base vectors. Compute 256 coarse geometric clusters. Order members of each cluster by distance to its centroid. Keep a flat offset array and stable application-ID mappings.
2. Compile categorical CSR membership into exact per-attribute bitplanes. A bit position identifies a physical vector. Globally distinct field/value IDs encode categorical and dictionary-valued features. Keep original finite FP32 numerical columns for exact range checks.
3. Select categorical attributes for bridge summaries using base frequencies and the configured memory budget. For every selected attribute and graph row, build a 32-bit slot word. Bit j is set when neighbor slot j contains a destination with that attribute. Store the words attribute-major for the measured configuration. An attribute directory maps schema IDs to indexed slots.
4. Store a valid-slot word per row. For selected numerical columns, store conservative bounds over valid neighbor values. The exact evaluator decides whether an individual row satisfies a range.
5. Store one reverse-slot byte for each forward edge. If parent u points to bridge v, this byte identifies the first slot in v's adjacency pointing back to u. A missing reverse edge uses 255. Repeated returns remain conservatively retained where another slot could match.

On the original workload, all 50 attributes fit the budget. Their masks occupy 200,000,000 bytes. The attribute directory occupies 200 bytes, reverse slots 32,000,000 bytes and valid-slot words 4,000,000 bytes. Additional metadata totals 236,000,200 bytes. Tracked resident index payload grows from 646,382,100 to 882,382,300 bytes. These totals exclude query buffers, visited scratch and allocator overhead. Two numerical columns add 16,000,000 bytes of row bounds.

## Inference

1. Compute query distances to coarse centroids. Examine up to 64 nearby clusters. Collect up to 32 exact eligible seeds, at most 16 per cluster, using the existing centroid-ordered member view.
2. A persistent CTA processes each query. It maintains candidate and visited state, selects up to four parents, checks direct neighbors and queues bridge requests using the established thresholds and budgets. Graph traversal may cross cluster boundaries.
3. Before adjacency prefetch, each thread checks one queued bridge request. Intersect slot words for AND and union clause words for OR. An unindexed condition conservatively permits valid slots. A disjoint numeric bound rejects a clause. Overlapping bounds proceed to exact evaluation when the row is loaded.
4. If the source parent has an exact current-generation visited hit, clear its recorded reverse slot. A zero possible-slot mask proves this request cannot emit a new eligible candidate. Remove that request.
5. Warp ballots and prefix counts compact surviving requests into the original queue. Bridge IDs, reverse slots and optional parent sidecars move together. CTA synchronization protects in-place reads and writes. Survivors retain their original relative order.
6. Process retained adjacency rows with the existing ordered bridge loop, exact predicate checks, visited insertion, emission budget, vector distances and frontier merge. The summary proof pass supplies the zero-row decision. The retained-row loop processes its original neighbor slots.
7. Return the best ten discovered eligible candidates after the established stopping conditions or iteration cap. Restore original IDs through the supplied permutation in the application layer.

## Parallel bridge-queue compaction in detail

### What happens during a bridge expansion

Suppose the current parent is vector u. Its graph row contains an edge to v, and v has an edge to x. Reading v's adjacency can discover x through the two-hop path u -> v -> x. Vector v acts as the bridge.

When a parent has fewer than 13 eligible direct neighbors, the traversal can queue bridge requests. Each request identifies an adjacency row to examine. A row contains up to 32 destinations. The shared queue holds at most 128 requests per expansion. A GPU thread block, also called a CTA, handles one query at a time.

Processing a request involves queue claims, adjacency prefetch, predicate checks and visited checks. Eligible new destinations can then enter the candidate buffer for distance evaluation and frontier merging. Even a request that emits zero candidates can consume time in this loop.

### Build the masks and reverse-slot information

For each selected categorical attribute and graph row, construction creates one unsigned 32-bit word. Bit j describes the destination in neighbor slot j of that row. Set the bit when that destination carries the attribute. A vector with several attributes contributes its slot bit to each corresponding attribute word.

For example, the construction operation is

```text
for each graph row v
    for each valid neighbor slot j
        x = neighbor of v in slot j
        for each indexed attribute carried by x
            masks[attribute][v] |= 1 << j
```

The measured layout is attribute-major. All row words for one indexed attribute are contiguous. A directory maps application attribute IDs to their indexed positions. Construction selects attributes by descending base-data frequency, resolves frequency ties by attribute ID, and then sorts the selected IDs for storage. The memory budget controls how many attributes receive words.

A query combines these existing words at runtime. AND intersects words, and OR unions them. For bounded DNF, intersect the conditions within each clause, then union the clause results. Every bit refers to a single destination in a particular graph row. Attribute combinations share the same words.

Construction also records a reverse-slot byte for every forward edge. For an edge u -> v, scan v's row for the first destination equal to u. Store that slot number. Store 255 when the reverse edge is absent. If the reverse destination occurs several times, the additional copies remain possible.

During search, an exact hit in the current visited generation authorizes clearing the source parent's reverse slot. The queued request receives a usable reverse slot only after that check succeeds. Otherwise its reverse byte is 255, which leaves the mask intact.

For selected numerical columns, construction stores minimum and maximum values over each row's valid destinations. A requested inclusive range disjoint from these bounds proves that clause empty. Overlapping bounds leave the destinations possible until the exact evaluator checks their original values.

At one million rows, each indexed categorical attribute costs 4 MB. The measured 50-attribute configuration adds 200,000,000 bytes of categorical words, 32,000,000 bytes of reverse slots, 4,000,000 bytes of valid-slot words and a 200-byte directory. The total is 236,000,200 additional resident bytes. Two indexed FP32 numerical columns add another 16,000,000 bytes of bounds.

### Worked example for a conjunction and a visited parent

The query requests red AND ball. Consider the following first eight destinations of bridge row v. The remaining 24 slots carry neither requested attribute.

| Neighbor slot | Destination | Has red | Has ball |
|---|---|---|---|
| 0 | 41 | Yes | No |
| 1 | 57 | No | Yes |
| 2 | Source parent u | Yes | Yes |
| 3 | 93 | Yes | No |
| 4 | 108 | No | No |
| 5 | 120 | No | No |
| 6 | 135 | No | No |
| 7 | 150 | No | No |

Write the low eight bits with slot 0 on the right

```text
red mask                00001101
ball mask               00000110
red AND ball            00000100
```

Only slot 2 satisfies both attributes. The source parent u has an exact current-generation visited hit, and the reverse-slot byte identifies slot 2. Clearing this authorized bit gives

```text
possible new matches    00000000
```

The request can be removed before loading v's adjacency. Its only eligible destination has already been visited.

If destination 120 in slot 5 also carried both attributes, the intersection would be 00100100. Clearing slot 2 would leave 00100000. The request would survive, and its adjacency would be processed by the exact traversal.

An empty predicate mask gives a second reason to remove a request. If red occurs only in slot 0 and ball occurs only in slot 1, their intersection is zero immediately. The complete conjunction has zero matching destinations in that row.

### Pack surviving requests on the GPU

The GPU performs a parallel proof pass over the queued requests before the bridge prefetch loop begins.

1. Each thread loads one request and its reverse-slot byte. It evaluates the query's possible-slot mask and clears the authorized source-parent bit.
2. The thread keeps the request when at least one possible slot remains.
3. A warp ballot collects the keep decisions from 32 threads into one word. Population counts give each surviving thread its position among the survivors in its warp.
4. Counts from preceding warps give the warp's starting output position. Adding the two counts gives a stable destination in the compacted queue.
5. Threads write surviving bridge IDs and reverse-slot bytes to those positions. Optional source-parent sidecars move with their requests.
6. CTA barriers protect in-place reads and writes. Each CTA-sized input chunk is read before writes begin, and the next chunk begins after the previous writes finish.
7. The CTA publishes the surviving queue length. The bridge loop then claims requests from this shorter queue.

For example, four requests can produce the following decisions

| Original position | Bridge request | Remaining possible-slot mask | Compacted position |
|---|---|---|---|
| 0 | a | 0 | Removed |
| 1 | b | 4, meaning slot 2 | 0 |
| 2 | c | 0 | Removed |
| 3 | d | 18, meaning slots 1 and 4 | 1 |

The queue becomes [b, d]. Surviving requests retain their relative order. The retained-row path bypasses a second summary evaluation and runs the ordinary neighbor-slot loop with exact predicates, visited insertion, emission budgets, vector distances and frontier maintenance.

### Why this increased QPS

Serial pruning already removed many adjacency loads. It still claimed and handled rejected requests individually inside the bridge loop. Parallel compaction pays for the proof checks together and removes rejected requests before the bridge-consumption loop reaches them.

The following archived measurements use all 1,000,000 SIFT vectors and all 10,000 original-order mixed queries on an RTX A6000. Search uses width 4, itopk 64, cap 24, 32 routed seeds and emission cap 76. Caller times are medians from ten timed repetitions per variant. Work counters come from separate instrumented launches.

| Configuration | Caller QPS | Caller batch ms | Bridge adjacency loads/query | Consumed queue requests/query |
|---|---:|---:|---:|---:|
| Fresh unrestricted baseline | 574,116 | 17.418 | 1,646.57 | 1,636.14 |
| Serial pruning | 579,405 | 17.259 | 522.56 | 1,636.87 |
| Parallel compaction | 861,731 | 11.605 | 523.55 | 513.34 |

Serial pruning and compaction issue almost identical numbers of adjacency loads. The large timing difference accompanies the shorter bridge-consumption queue and parallel proof pass. Against the fresh baseline, compaction saves 5.814 ms and increases caller throughput by 50.10%. The established historical reference remains the separately recorded 615,292-QPS measurement.

The enabled profile tests 1,757.56 queued requests and removes 1,133.61 per query. Of those removals, 995.67 per query require the source-parent return proof. This rule captures a query-dependent source of wasted work using the parent already known to the traversal.

The proof pass checks the queued requests before the retained-row loop reaches its emission limit. Some surviving requests can therefore remain unconsumed. The one-row-ahead prefetch also causes issued adjacency loads to exceed consumed rows. Requested, tested, removed, loaded and consumed counters each describe a different stage of this pipeline.

The bridge stage accounts for 67.95% of recorded instrumented stage cycles after compaction. The compaction interval occupies 7.61% and lies inside that bridge interval. These are per-CTA clock-interval measurements. Logical adjacency-byte counters record issued graph reads. Hardware DRAM traffic requires hardware profiling.

### Correctness and measured limits

A request is removed only when the conservative mask is zero after clearing an authorized source-parent slot. Any eligible destination omitted by this decision is therefore the already-visited parent. An unindexed categorical condition contributes all possible slots, allowing another condition in the same AND to establish emptiness. Overlapping numerical bounds keep possible slots for exact evaluation. The exact row predicate remains authoritative for emitted candidates.

Fixed-input GPU tests checked 3,492,000 independent edge comparisons and 3,200 compaction queues, with zero false negatives and zero mismatches. The queues include partial lengths, several CTA sizes and sidecar checks. Full searches use atomic bridge claims and candidate reservations, so independent launches can produce different result IDs. Archived comparisons quantify the baseline's own run-to-run variation.

At the measured cap-24 operating point, one-tag recall is 96.7720% and two-tag recall is 80.0008%. The required two-tag floor is 80.016%. Batch time is 11.605 ms against a 10.00-ms goal. All 200 timed batches across the experiment's mixed and numerical controls had zero filter violations and zero duplicate IDs.

Predicate type also affects the payoff. Compaction mode 1 records 308,535 QPS for the synthetic numeric-only workload and 448,175 QPS for the synthetic categorical-numeric workload. Their fresh baselines record 330,989 and 470,684 QPS. Numerical summaries often overlap the requested range and retain many requests. Mode 2 therefore uses compaction for categorical-only queries and bypasses summary pruning for range-containing queries. The existing GPU serving interface supports categorical membership, bounded DNF and finite inclusive FP32 ranges. GPU variable-length expression evaluation, null/NOT, precision-preserving int64/timestamp evaluation and sparse high-cardinality serving remain pending.

## Predicate coverage and numerical controls

The GPU serving path implements categorical membership, multi-valued tags, bounded DNF and finite inclusive FP32 ranges. Each query supports 1–4 OR clauses, each containing up to eight categorical conditions and two numeric ranges. Boolean and string equality can use dictionary-encoded field/value IDs. IN and contains-any use OR within those descriptor limits. Contains-all uses AND on one row.

The CPU typed-expression module additionally tests null semantics, NOT, integer precision and timestamp behavior. GPU variable-length AST evaluation, GPU null/NOT, exact int64/timestamp serving and sparse high-cardinality serving remain pending. The pruning interface can conservatively retain slots when an integrated operator has no summary. End-to-end serving of a new operator also requires its exact GPU evaluator.

Mode 1 slowed the synthetic full-size numeric-only control from 330,989 to 308,535 QPS, and the mixed categorical–numeric control from 470,684 to 448,175 QPS. Mode 2 bypasses the summary pass for range-containing queries. Its corresponding results were 350,686 and 465,836 QPS. Numerical family recalls agreed across variants. The newly compiled disabled control itself has different timing from the frozen original, so the controls must accompany performance claims.

## Correctness checks

```bash
python -m pytest -q scripts/test_bridge_empty_rows.py \
  scripts/test_bridge_origin_study.py scripts/test_generic_predicates.py \
  scripts/test_typed_predicates.py scripts/test_release_tools.py \
  scripts/test_prepare_from_sift.py
CUDA_VISIBLE_DEVICES=0 build/test_bridge_queue_compaction
```

The experiment's focused CPU suite passed 21 tests. The GPU suite checked 3,492,000 independent edge comparisons and 3,200 production compaction queues, reporting zero false negatives and zero mismatches. Tests include partial rows, attributes above 64, same-row conjunctions, OR, range endpoints, unindexed attributes, source-parent authorization, retained order and sidecar alignment. Portable preparation and runner tests supplement these checks. [Experiment correctness records](results/bridge_compaction/gpu_correctness.log)

The historical recall denominator is ten per query, with FP64 boundary-tie handling. Short and empty result counts are reported separately. The native search remains approximate under fixed budgets.

## Export validation

The clean export rebuilt every documented target, including the frozen published baseline. All 32 CPU tests and five wrapper-variant subtests pass. Its GPU test passes 3,492,000 independent edge comparisons and 3,200 compaction queues with zero false negatives and zero mismatches. Packaging-time performance remains unmeasured because the GPUs had other active work. The throughput tables use the archived full-workload experiment. The validation record includes environment details, binary hashes and logs. [Export validation](results/release_validation.json)

## Source provenance and attribution

`SOURCE_PROVENANCE.json` records the export source hashes and baseline commit. `SHA256SUMS` checks the source package. `baseline/SOURCE_PROVENANCE.json` records the original supplied archive and its file hashes. Dataset and graph hashes accompany raw experiment summaries. Historical manifests contain absolute paths from the measurement machine. The portable commands above resolve inputs through the prepared JSON configuration.

Inherited NVIDIA, cuVS and RAFT notices remain in their files. The available Apache-2.0 text is retained. Project-wide licensing terms require the repository owner's decision. [Source attribution](THIRD_PARTY_NOTICES.md)
