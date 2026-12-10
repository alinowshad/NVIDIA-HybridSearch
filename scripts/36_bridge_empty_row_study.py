#!/usr/bin/env python3
"""Actual-visit opportunity measurement, equal-overhead GPU replay and full workload preparation."""
from __future__ import annotations
import argparse
import csv
import json
import os
import re
import struct
import subprocess
from pathlib import Path
from importlib.machinery import SourceFileLoader
import numpy as np
from common_ordering import read_fbin, read_spmat_csr, sha256_file, parse_cagra_graph_offset
from feature_region_study import read_dnf
from test_generic_predicates import write_base_num_attrs, write_query_dnf

HERE = Path(__file__).resolve().parent
bench = SourceFileLoader("empty_study_bench", str(HERE / "35_benchmark_bridge_position_masks.py")).load_module()
VISIT_DTYPE = np.dtype([(name, "<u4") for name in (
    "bridge_id", "eligible_slots", "new_slots", "emitted_slots", "first_position",
    "flags", "consume_order", "edge_budget", "attempted_slots", "reserved")])
POPCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)

def popcount(values):
    return POPCOUNT[np.asarray(values, dtype=np.uint32).reshape(-1, 1).view(np.uint8)].sum(axis=1)

def load_command(path):
    value = json.loads(path.read_text())
    return value if isinstance(value, list) else value["argv"]

def get_path(command, flag):
    return Path(command[command.index(flag) + 1])

def graph_from_file(path, n):
    rows, degree, offset, _ = parse_cagra_graph_offset(path)
    if rows != n or degree != 32:
        raise ValueError("The replay requires the original degree-32 CAGRA graph")
    return np.memmap(path, dtype="<u4", mode="r", offset=offset, shape=(rows, degree))

def row_match(ids, words, predicates, numeric):
    output = np.zeros(ids.shape, dtype=bool)
    n = words.shape[1]
    safe = np.minimum(ids, n - 1)
    for clause in predicates:
        clause_mask = ids < n
        for tag in clause.tags:
            clause_mask &= ((words[tag // 64, safe] >> np.uint64(tag % 64)) & np.uint64(1)) != 0
        for col, lo, hi in clause.ranges:
            value = numeric[col, safe]
            clause_mask &= (value >= np.float32(lo)) & (value <= np.float32(hi))
        output |= clause_mask
    return output

def descriptors(predicates):
    clause = np.dtype([("cats", "<u4", (8,)), ("cols", "<u4", (2,)),
        ("lo", "<f4", (2,)), ("hi", "<f4", (2,)),
        ("nc", "<u4"), ("nr", "<u4"), ("b12", "<u4"), ("b32", "<u4"), ("b64", "<u8")])
    desc = np.dtype([("clauses", clause, (4,)), ("count", "<u4"), ("or_mode", "<u4")])
    assert clause.itemsize == 80 and desc.itemsize == 328
    out = np.zeros(len(predicates), dtype=desc)
    for qi, pred in enumerate(predicates):
        out[qi]["count"] = len(pred)
        for ci, value in enumerate(pred):
            c = out[qi]["clauses"][ci]
            c["nc"] = len(value.tags)
            c["nr"] = len(value.ranges)
            c["cats"][:len(value.tags)] = value.tags
            for j, (col, lo, hi) in enumerate(value.ranges):
                c["cols"][j], c["lo"][j], c["hi"][j] = col, lo, hi
    return out

def analyze(args):
    command = load_command(args.command)
    dataset = get_path(command, "--dataset")
    n, attrs, pointers, ids, _ = read_spmat_csr(dataset / "base.spmat")
    if n != 1_000_000 or read_fbin(dataset / "query.fbin").shape != (10_000, 128):
        raise ValueError("Trace study requires all 1M rows and all 10K original-order queries")
    graph = graph_from_file(get_path(command, "--index"), n)
    predicates = read_dnf(get_path(command, "--query-dnf"))
    words = bench.metrics.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    numeric = bench.helpers.read_numeric(get_path(command, "--base-num-attrs"), n) if "--base-num-attrs" in command else None
    visits = np.memmap(args.trace / "bridge_visits.bin", dtype=VISIT_DTYPE, mode="r").reshape(10_000, 24, 128)
    before = np.memmap(args.trace / "bridge_candidates_before.u32", dtype="<u4", mode="r").reshape(10_000, 24, 128)
    after = np.memmap(args.trace / "bridge_candidates_after.u32", dtype="<u4", mode="r").reshape(before.shape)
    aggregate = {}
    replay_visits = []
    starts = [0]
    trace_checks = {"eligible_mask_mismatches": 0, "skipped_row_false_negatives": 0,
                    "candidate_buffer_mismatches": 0}
    for qi in range(10_000):
        flat = visits[qi].reshape(-1)
        claimed = flat[(flat["flags"] & 1) != 0]
        consumed = flat[(flat["flags"] & 4) != 0]
        family = bench.query_family(predicates[qi])
        a = aggregate.setdefault(family, dict(queries=0, claimed=0, adjacency_prefetches=0,
            consumed=0, consumed_with_adjacency=0, empty=0, visited_only=0,
            budget_partial=0, unused_prefetches=0, removable_prefetches=0,
            eligible_histogram=[0] * 33))
        a["queries"] += 1
        a["claimed"] += len(claimed)
        a["adjacency_prefetches"] += int(np.count_nonzero(claimed["flags"] & 2))
        a["consumed"] += len(consumed)
        a["consumed_with_adjacency"] += int(np.count_nonzero(consumed["flags"] & 2))
        a["empty"] += int(np.count_nonzero(consumed["eligible_slots"] == 0))
        a["visited_only"] += int(np.count_nonzero((consumed["eligible_slots"] != 0) & (consumed["new_slots"] == 0)))
        a["budget_partial"] += int(np.count_nonzero(consumed["flags"] & 8))
        a["unused_prefetches"] += int(np.count_nonzero(((claimed["flags"] & 2) != 0) & ((claimed["flags"] & 4) == 0)))
        counts = popcount(consumed["eligible_slots"])
        hist = np.bincount(counts.astype(np.int64), minlength=33)
        a["eligible_histogram"] = (np.array(a["eligible_histogram"]) + hist).tolist()
        # Independently evaluate every claimed row, including every production skip.
        edges = graph[claimed["bridge_id"]]
        matches = row_match(edges, words, predicates[qi], numeric)
        masks = (matches.astype(np.uint32) * (np.uint32(1) << np.arange(32, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
        budgets = claimed["edge_budget"]
        masks &= np.where(budgets == 32, np.uint32(0xffffffff),
                          (np.uint64(1) << budgets.astype(np.uint64)) - 1).astype(np.uint32)
        used = (claimed["flags"] & 4) != 0
        trace_checks["eligible_mask_mismatches"] += int(np.count_nonzero(masks[used] != claimed["eligible_slots"][used]))
        trace_checks["skipped_row_false_negatives"] += int(np.count_nonzero((masks != 0) & ((claimed["flags"] & 2) == 0)))
        a["removable_prefetches"] += int(np.count_nonzero((masks == 0) & ((claimed["flags"] & 2) != 0)))
        for iteration in range(24):
            rows = visits[qi, iteration]
            rows = rows[(rows["flags"] & 4) != 0]
            rows = rows[np.argsort(rows["consume_order"], kind="stable")]
            replay_visits.append(rows)
            starts.append(starts[-1] + len(rows))
            reconstructed = np.array(before[qi, iteration])
            for row in rows:
                successful_slots = np.flatnonzero((row["reserved"] >> np.arange(32, dtype=np.uint32)) & 1)
                for rank, slot in enumerate(successful_slots):
                    if (int(row["emitted_slots"]) >> int(slot)) & 1:
                        position = int(row["first_position"]) + rank
                        reconstructed[position] = graph[int(row["bridge_id"]), slot]
            trace_checks["candidate_buffer_mismatches"] += int(np.count_nonzero(reconstructed != after[qi, iteration]))
        if (qi + 1) % 1000 == 0:
            print(json.dumps({"analyzed_queries": qi + 1, "checks": trace_checks}), flush=True)
    if any(trace_checks.values()):
        raise AssertionError(trace_checks)
    for a in aggregate.values():
        a["empty_consumed_pct"] = 100 * a["empty"] / max(1, a["consumed"])
        for field in ("consumed", "empty", "adjacency_prefetches", "unused_prefetches", "removable_prefetches"):
            a[field + "_per_query"] = a[field] / a["queries"]
    compact = np.concatenate(replay_visits)
    args.trace.joinpath("consumed_in_order.bin").write_bytes(compact.tobytes())
    np.asarray(starts, dtype="<u4").tofile(args.trace / "consumed_offsets.u32")
    summary = {"families": aggregate, "correctness": trace_checks,
               "trace_perturbs_search": True,
               "ordering": "query, iteration, warp consume-entry ticket; output positions retain atomic emission order"}
    (args.trace / "opportunity.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.replay:
        replay(args, graph, words, numeric, predicates, compact, np.asarray(starts, dtype="<u4"), before, after)
    print(json.dumps(summary, indent=2), flush=True)

def replay(args, graph, words, numeric, predicates, visits, starts, before, after):
    import cupy as cp
    cp.cuda.Device(args.gpu).use()
    n = len(graph)
    planes = np.zeros((words.shape[0] * 64, (n + 31) // 32), dtype=np.uint32)
    for tag in range(len(planes)):
        bits = ((words[tag // 64] >> np.uint64(tag % 64)) & 1).astype(np.uint8)
        planes[tag] = np.packbits(bits, bitorder="little").view("<u4")
    source = r"""
#include "generic_predicate.cuh"
struct Visit {unsigned id, eligible, fresh, emitted, first, flags, order, budget, attempted, successful;};
extern "C" __global__ void replay_rows(const Visit* visits, const unsigned* offsets,
    const unsigned* graph, const navix_generic::QueryPredicateDesc* predicates,
    const unsigned* planes, const float* numbers, const unsigned* before,
    unsigned* output, unsigned n, unsigned words, unsigned skip) {
  unsigned task = blockIdx.x, lane = threadIdx.x;
  unsigned q = task / 24;
  for (unsigned i=lane; i<128; i+=32) output[task*128+i] = before[task*128+i];
  for (unsigned row=offsets[task]; row<offsets[task+1]; ++row) {
    Visit v = visits[row];
    // Both paths read the same complete trace record and write the same result.
    // The oracle decision alone changes whether the adjacency row is processed.
    if (skip && v.eligible == 0) continue;
    unsigned id = graph[(size_t)v.id*32+lane];
    bool match = lane < v.budget && id < n &&
      navix_generic::eval_generic_predicate(predicates[q], id, n, words, planes, numbers);
    unsigned live = __ballot_sync(0xffffffff, match);
    if (((v.emitted >> lane) & 1) && ((live >> lane) & 1)) {
      unsigned rank = __popc(v.successful & ((1u << lane)-1u));
      output[task*128+v.first+rank] = id;
    }
  }
}
"""
    kernel = cp.RawKernel(source, "replay_rows",
        options=("-std=c++17", "-ccbin=/usr/bin/g++", "-I" + str(HERE.parent / "kernel")), backend="nvcc")
    d_visits = cp.asarray(visits.view(np.uint32))
    d_starts, d_graph = cp.asarray(starts), cp.asarray(np.array(graph))
    d_pred = cp.asarray(descriptors(predicates).view(np.uint8))
    d_planes = cp.asarray(planes)
    d_num = cp.asarray(numeric if numeric is not None else np.zeros(1, dtype=np.float32))
    d_before, output = cp.asarray(np.array(before)), cp.empty(before.shape, dtype=cp.uint32)
    timings = {0: [], 1: []}
    replay_results = {}
    for repetition in range(7):
        for skip in ([0, 1] if repetition % 2 == 0 else [1, 0]):
            begin, end = cp.cuda.Event(), cp.cuda.Event()
            begin.record()
            kernel((240000,), (32,), (d_visits, d_starts, d_graph, d_pred, d_planes,
                d_num, d_before, output, np.uint32(n), np.uint32((n+31)//32), np.uint32(skip)))
            end.record(); end.synchronize()
            if repetition >= 2:
                timings[skip].append(float(cp.cuda.get_elapsed_time(begin, end)))
            if repetition == 2:
                replay_results[skip] = cp.asnumpy(output)
                np.testing.assert_array_equal(replay_results[skip], after)
    baseline, oracle = (float(np.median(timings[s])) for s in (0, 1))
    result = {"diagnostic_only": True, "uses_trace_eligibility_and_visited_decisions": True,
        "baseline_ms": timings[0], "oracle_skip_ms": timings[1],
        "median_saved_ms": baseline - oracle, "gap_to_target_ms_reference": 6.25,
        "identical_candidate_ids_and_order": True,
        "final_top10_ids": "pending seed-stream reconstruction"}
    seed_file = args.seed_file or args.trace / "routed_seeds.u32"
    if seed_file.exists():
        command = load_command(args.command)
        dataset = get_path(command, "--dataset")
        vectors = read_fbin(dataset / "base.fbin")
        queries = read_fbin(dataset / "query.fbin")
        seeds = np.fromfile(seed_file, dtype="<u4").reshape(10000, -1)
        native = np.fromfile(args.trace / "final_ids.u32", dtype="<u4").reshape(10000, 10)
        restored = []
        for skip in (0, 1):
            top = np.full((10000, 10), 0xffffffff, dtype=np.uint32)
            for qi in range(10000):
                ids = np.unique(np.concatenate((seeds[qi], replay_results[skip][qi].reshape(-1))))
                ids = ids[ids < n]
                ids = ids[row_match(ids, words, predicates[qi], numeric)]
                delta = vectors[ids].astype(np.float64) - queries[qi].astype(np.float64)
                distances = np.einsum("ij,ij->i", delta, delta)
                selected = np.lexsort((ids, distances))[:10]
                top[qi, :len(selected)] = ids[selected]
            restored.append(top)
        np.testing.assert_array_equal(restored[0], restored[1])
        mismatch = int(np.count_nonzero(restored[0] != native))
        ids_changed = np.any(restored[0] != native, axis=1)
        native_distances = np.sum((vectors[native[ids_changed]].astype(np.float64) -
            queries[ids_changed, None].astype(np.float64)) ** 2, axis=2)
        restored_distances = np.sum((vectors[restored[0][ids_changed]].astype(np.float64) -
            queries[ids_changed, None].astype(np.float64)) ** 2, axis=2)
        distance_mismatches = int(np.count_nonzero(np.sort(native_distances, axis=1) !=
                                                  np.sort(restored_distances, axis=1)))
        restored[0].tofile(args.trace / "stream_final_ids.u32")
        result["final_top10_ids"] = {
            "identical_oracle_and_full_replay": True,
            "native_id_position_mismatches": mismatch,
            "native_distance_multiset_mismatches": distance_mismatches,
            "native_changed_queries": int(np.count_nonzero(ids_changed)),
            "method": "FP64 stable-ID top-10 over recorded seed and candidate streams",
            "full_frontier_kernel_reexecution": False}
    (args.trace / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"replay": result}), flush=True)


def run_trace(args):
    command = load_command(args.command)
    command[0] = str((HERE.parent / "build/search_b_bridge_trace").resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    native = args.output / "native"
    for flag, value in (("--output", native), ("--run-name", args.output.name),
                        ("--warmup", 0), ("--repetitions", 1), ("--queries", 10000),
                        ("--dump-routed-seeds", 1), ("--bridge-visit-trace", 1),
                        ("--bridge-empty-pruning", int(args.prune)), ("--bridge-position-masks", 0)):
        bench.helpers.replace(command, flag, value)
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (args.output / "console.log").open("w") as log:
        subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({"native_trace": str(native), "pruning": args.prune}), flush=True)


def replay_existing(args):
    command = load_command(args.command)
    dataset = get_path(command, "--dataset")
    n, attrs, pointers, ids, _ = read_spmat_csr(dataset / "base.spmat")
    graph = graph_from_file(get_path(command, "--index"), n)
    words = bench.metrics.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    numeric = bench.helpers.read_numeric(get_path(command, "--base-num-attrs"), n) if "--base-num-attrs" in command else None
    predicates = read_dnf(get_path(command, "--query-dnf"))
    visits = np.fromfile(args.trace / "consumed_in_order.bin", dtype=VISIT_DTYPE)
    starts = np.fromfile(args.trace / "consumed_offsets.u32", dtype="<u4")
    before = np.memmap(args.trace / "bridge_candidates_before.u32", dtype="<u4", mode="r").reshape(10000, 24, 128)
    after = np.memmap(args.trace / "bridge_candidates_after.u32", dtype="<u4", mode="r").reshape(before.shape)
    replay(args, graph, words, numeric, predicates, visits, starts, before, after)

def prepare(args):
    command = load_command(args.command)
    dataset = get_path(command, "--dataset")
    vectors, queries = read_fbin(dataset / "base.fbin"), read_fbin(dataset / "query.fbin")
    n, attrs, pointers, ids, _ = read_spmat_csr(dataset / "base.spmat")
    if vectors.shape != (1_000_000, 128) or queries.shape != (10_000, 128):
        raise ValueError("All base rows and queries are required")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261208)
    numbers = rng.random((2, n), dtype=np.float32)
    write_base_num_attrs(args.output / "numeric.bin", numbers)
    words = bench.metrics.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    original = read_dnf(get_path(command, "--query-dnf"))
    records = {}
    for family in ("numeric_only", "mixed_dnf"):
        target = args.output / family
        target.mkdir()
        filters = []
        endpoints = [(0.0, .01), (.99, 1.0), (.495, .505), (.12345, .13345)]
        for qi in range(10_000):
            lo, hi = endpoints[qi % len(endpoints)]
            col = qi % 2
            tags = list(original[qi][0].tags)
            if family == "numeric_only":
                clauses = [([], [(col, lo, hi)])]
            elif qi % 2:
                clauses = [(tags, [(col, lo, hi)]),
                           ([((tags[0] + 17) % attrs)], [(1-col, .98531, .99531)])]
            else:
                clauses = [(tags, [(col, lo, hi)])]
            filters.append(clauses)
        write_query_dnf(target / "query.dnf", filters)
        print(json.dumps({"ground_truth_start": family, "queries": 10000}), flush=True)
        truth, counts = exact_truth(vectors, queries, words, numbers, filters)
        selectivity = 100.0 * np.mean(counts) / n
        truth.tofile(target / "truth.i64")
        if min(counts) < 10:
            raise ValueError("Generated serving comparison assumes at least ten eligible rows")
        native = command.copy()
        for flag, value in (("--query-dnf", target / "query.dnf"), ("--ground-truth", target / "truth.i64"),
                            ("--base-num-attrs", args.output / "numeric.bin")):
            bench.helpers.replace(native, flag, value)
        (target / "command.json").write_text(json.dumps(native, indent=2) + "\n")
        records[family] = {"mean_eligible_pct": selectivity, "min_eligible_rows": int(min(counts)),
            "max_eligible_rows": int(max(counts)), "metadata": "generated independent finite FP32 columns",
            "seed": 20261208, "held_out_endpoints": [.12345, .13345, .98531, .99531],
            "field_combinations_used_for_index": False,
            "truth": "exhaustive FP64 distances, stable current dataset ID on ties"}
    (args.output / "workloads.json").write_text(json.dumps(records, indent=2) + "\n")

def exact_truth(vectors, queries, words, numbers, filters):
    """Evaluate the entire database and resolve distance ties deterministically."""
    truth = np.full((len(filters), 10), -1, dtype=np.int64)
    counts = np.empty(len(filters), dtype=np.int64)
    for qi, predicate in enumerate(filters):
        eligible = bench.metrics.bench20.eval_dnf_mask_for_query(words, numbers, predicate)
        ids = np.flatnonzero(eligible)
        counts[qi] = len(ids)
        delta = vectors[ids].astype(np.float64) - queries[qi].astype(np.float64)
        distances = np.sum(delta * delta, axis=1)
        selected = np.lexsort((ids, distances))[:10]
        truth[qi, :len(selected)] = ids[selected]
    return truth, counts


def summarize_experiment(args):
    """Consolidate completed measurements without rerunning timed kernels."""
    root = args.output
    rows, raw = [], []
    result = {"workloads": {}, "traces": {}, "replays": {}}
    for workload in ("mixed", "numeric_only_finite", "mixed_numeric_finite"):
        source = json.loads((root / workload / "summary.json").read_text())
        aggregate = source["aggregate"]
        for variant, values in aggregate.items():
            if workload == "mixed" and variant != "baseline":
                refreshed = root / "profiles_refreshed" / (variant + ".console.log")
                match = re.search(r"\[NAVIX_STAGE_PROFILE\]\s+(\{.*\})", refreshed.read_text())
                counters = json.loads(match.group(1))
                values["profile_per_query"] = {
                    key: value / counters["total_queries"] for key, value in counters.items()}
                values["profile_source"] = str(refreshed)
            p = values["profile_per_query"]
            row = {"workload": workload, "variant": variant,
                "caller_qps": values["caller_qps"], "resident_qps": values["resident_qps"],
                "batch_ms": values["caller_ms_median"], "recall_pct": values["mixed_recall_pct"],
                "rows_requested_per_query": p["bridge_rows_requested"],
                "rows_tested_per_query": p["bridge_mask_rows_tested"],
                "rows_proven_empty_per_query": p["bridge_mask_rows_rejected"],
                "adjacency_prefetches_per_query": p["bridge_rows_loaded"],
                "consumed_rows_per_query": p["bridge_rows_consumed"],
                "adjacency_loads_avoided_per_query": p["bridge_mask_rows_rejected"],
                "additional_index_bytes": values["resident_index_payload_bytes"] -
                    aggregate["baseline"]["resident_index_payload_bytes"],
                "index_payload_bytes": values["resident_index_payload_bytes"],
                "latency_delta_vs_baseline_ms": values["caller_ms_median"] -
                    aggregate["baseline"]["caller_ms_median"]}
            for family, recall in values["family_recall_pct"].items():
                row[family + "_recall_pct"] = recall
            rows.append(row)
        for run in source["runs"]:
            for i, check in enumerate(run["correctness"]):
                row = {"workload": workload, "variant": run["variant"], "pair": run["pair"],
                    "repetition": i + 1, "caller_ms": run["caller_ms"][i],
                    "resident_ms": run["resident_ms"][i], "recall_pct": check["recall_at_10_pct"],
                    "filter_violations": check["filter_violations"], "duplicate_ids": check["duplicate_ids"],
                    "short_result_queries": check["short_result_queries"]}
                for family, value in check["recall_by_family"].items():
                    row[family + "_recall_pct"] = value["recall_at_10_pct"]
                raw.append(row)
        result["workloads"][workload] = aggregate
    for name in ("trace_mixed_baseline", "trace_mixed_pruned", "trace_numeric_baseline",
                 "trace_numeric_pruned", "trace_mixed_numeric_baseline", "trace_mixed_numeric_pruned"):
        trace = root / name
        if (trace / "native").exists():
            trace = trace / "native"
        result["traces"][name] = json.loads((trace / "opportunity.json").read_text())
        if (trace / "replay.json").exists():
            result["replays"][name] = json.loads((trace / "replay.json").read_text())
    result["comparison_rows"] = rows
    result["timed_repetitions"] = len(raw)
    result["filter_violations"] = sum(row["filter_violations"] for row in raw)
    result["duplicate_ids"] = sum(row["duplicate_ids"] for row in raw)
    result["short_result_queries"] = sum(row["short_result_queries"] for row in raw)
    result["timing_boundary"] = "Precompiled DNF descriptor API, request H2D, routing, search, output D2H"
    for filename, records in (("final_ablation.csv", rows), ("final_raw_repetitions.csv", raw)):
        fields = list(dict.fromkeys(key for row in records for key in row))
        with (root / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    (root / "final_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timed_repetitions": len(raw), "comparison_rows": rows}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("analyze", "prepare", "trace", "replay", "summarize"))
    p.add_argument("--command", type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--prune", action="store_true")
    p.add_argument("--seed-file", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if args.mode == "summarize":
        if args.output is None:
            p.error("summarize requires --output")
        summarize_experiment(args)
        return
    if args.command is None:
        p.error("--command is required")
    if args.mode in ("analyze", "replay") and args.trace is None:
        p.error("--trace is required")
    if args.mode in ("prepare", "trace") and args.output is None:
        p.error("--output is required")
    if args.mode == "analyze":
        analyze(args)
    elif args.mode == "prepare":
        prepare(args)
    elif args.mode == "trace":
        run_trace(args)
    else:
        replay_existing(args)
if __name__ == "__main__":
    main()
