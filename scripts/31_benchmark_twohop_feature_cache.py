#!/usr/bin/env python3
"""Full-workload A/B benchmark for feature-grouped two-hop continuation tiles."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

from common_ordering import (
    TOPK,
    evaluate_recall_at_10,
    read_fbin,
    read_spmat_csr,
    run_gpu_benchmark,
    sha256_file,
)
from feature_region_study import read_dnf


SCRIPT_DIR = Path(__file__).resolve().parent
bench17 = SourceFileLoader(
    "bench17_twohop_cache", str(SCRIPT_DIR / "17_benchmark_generic_predicates.py")
).load_module()
bench20 = SourceFileLoader(
    "bench20_twohop_cache", str(SCRIPT_DIR / "20_benchmark_edge64_and_dnf.py")
).load_module()


def normalized_dnf(predicates):
    return [
        [
            (list(clause.tags), list(clause.ranges))
            for clause in predicate
        ]
        for predicate in predicates
    ]


def query_family(predicate) -> str:
    if len(predicate) != 1 or predicate[0].ranges:
        return "other"
    count = len(set(predicate[0].tags))
    if count == 1:
        return "one_tag"
    if count == 2:
        return "two_tag_and"
    return "other"


def output_metrics(ids, truth, vectors, queries, base_words, predicates, numeric_columns=None) -> dict:
    ids = np.asarray(ids, dtype=np.uint32)
    valid = (ids != np.uint32(0xFFFFFFFF)) & (ids != np.uint32(0x7FFFFFFF))
    duplicates = sum(
        int(np.count_nonzero(valid[row])) - len(set(map(int, ids[row, valid[row]])))
        for row in range(ids.shape[0])
    )
    short = int(np.count_nonzero(np.count_nonzero(valid, axis=1) < TOPK))
    empty = int(np.count_nonzero(np.count_nonzero(valid, axis=1) == 0))
    violations, checked = bench20.verify_zero_dnf_violations(
        ids, base_words, numeric_columns, normalized_dnf(predicates)
    )

    by_family = {}
    families = [query_family(predicate) for predicate in predicates]
    for family in sorted(set(families)):
        selected = np.flatnonzero(np.asarray(families) == family)
        by_family[family] = {
            "queries": int(selected.size),
            "recall_at_10_pct": evaluate_recall_at_10(
                ids[selected], vectors, queries[selected], truth[selected]
            ),
        }

    return {
        "recall_at_10_pct": evaluate_recall_at_10(ids, vectors, queries, truth),
        "recall_by_family": by_family,
        "filter_violations": int(violations),
        "filter_checked_ids": int(checked),
        "duplicate_ids": int(duplicates),
        "short_result_queries": short,
        "empty_result_queries": empty,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--profile-binary", type=Path)
    parser.add_argument("--baseline-profile-binary", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-fbin", type=Path, required=True)
    parser.add_argument("--query-fbin", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--centroids", type=Path, required=True)
    parser.add_argument("--cluster-offsets", type=Path, required=True)
    parser.add_argument("--query-dnf", type=Path, required=True)
    parser.add_argument("--twohop-feature-cache", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cache-cap", type=int, choices=(16, 24, 32), default=24,
                        help="Iteration cap for the two cache variants. Baseline remains at cap 24.")
    args = parser.parse_args()
    if bool(args.profile_binary) != bool(args.baseline_profile_binary):
        parser.error("Provide both profiling binaries together")

    if args.work_dir.exists():
        raise FileExistsError(f"Choose a new work directory: {args.work_dir}")
    if not args.twohop_feature_cache.is_dir():
        raise FileNotFoundError(args.twohop_feature_cache)
    cache_manifest = json.loads((args.twohop_feature_cache / "cache_manifest.json").read_text())
    args.work_dir.mkdir(parents=True)

    vectors = read_fbin(args.base_fbin)
    queries = read_fbin(args.query_fbin)
    truth = np.fromfile(args.truth, dtype="<i8").reshape(-1, TOPK)
    if vectors.shape[0] != 1_000_000 or queries.shape[0] != 10_000 or truth.shape != (10_000, TOPK):
        raise ValueError("This reproduction requires all 1M base rows and the full 10K query workload")

    n_rows, n_attrs, indptr, indices, _ = read_spmat_csr(args.dataset / "base.spmat")
    predicates = read_dnf(args.query_dnf)
    if n_rows != vectors.shape[0] or len(predicates) != queries.shape[0]:
        raise ValueError("Dataset metadata and full query workload are not aligned")
    base_words = bench17.build_base_words_from_csr(n_rows, n_attrs, indptr, indices)

    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    monitor_path = args.work_dir / "gpu_monitor.csv"
    monitor = None
    try:
        monitor_file = monitor_path.open("w", encoding="utf-8")
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                "--format=csv,noheader",
                "--loop=1",
            ],
            stdout=monitor_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError:
        monitor_file = None

    outputs = []
    profiles = []
    start = time.perf_counter()
    try:
        for pair in (1, 2):
            for variant in ("baseline", "path_cache", "feature_cache"):
                output_dir = args.work_dir / f"pair_{pair}_{variant}"
                cache_path = None if variant == "baseline" else args.twohop_feature_cache
                cache_order = "path" if variant == "path_cache" else "feature"
                result = run_gpu_benchmark(
                    binary=args.baseline_binary if variant == "baseline" else args.binary,
                    build_manifest=None,
                    dataset_dir=args.dataset,
                    index_path=args.index,
                    truth_path=args.truth,
                    output_dir=output_dir,
                    run_name=f"twohop_cache_pair_{pair}_{variant}",
                    arm="B",
                    seed_mode="guided",
                    centroids_path=args.centroids,
                    cluster_offsets_path=args.cluster_offsets,
                    query_dnf_path=args.query_dnf,
                    twohop_feature_cache_path=cache_path,
                    twohop_feature_order=cache_order,
                    edge_bits=32,
                    hop2_bloom=0,
                    filter_mode="generic",
                    queries=10_000,
                    itopk=64,
                    seed_pickup=32,
                    cap=24 if variant == "baseline" else args.cache_cap,
                    search_width=4,
                    emit_cap=76,
                    warmup=2,
                    repetitions=5,
                    online_query_schedule=0,
                    strict_unsorted_queries=1,
                    env=environment,
                )
                metrics = output_metrics(
                    result["pred_ids"], truth, vectors, queries, base_words, predicates
                )
                timing = json.loads((output_dir / "timings.json").read_text())
                manifest = json.loads((output_dir / "run_manifest.json").read_text())
                extra_index_bytes = manifest["setup_timings_ms"]["extra_guidance_index_bytes"]
                index_bytes = vectors.nbytes + n_rows * 32 * 4 + n_attrs * ((n_rows + 31) // 32) * 4 + extra_index_bytes
                repetition_ids = np.fromfile(output_dir / "repetitions_ids.u32", dtype="<u4").reshape(5, 10_000, TOPK)
                repetition_metrics = [
                    output_metrics(ids, truth, vectors, queries, base_words, predicates)
                    for ids in repetition_ids
                ]
                row = {
                    "pair": pair,
                    "variant": variant,
                    "cap": 24 if variant == "baseline" else args.cache_cap,
                    "caller_qps": result["caller_qps"],
                    "resident_qps": result["resident_qps"],
                    "mean_iterations": result["mean_iters"],
                    "caller_batch_ms_by_repetition": [
                        record["caller_batch_ms"] for record in timing["repetitions_records"]
                    ],
                    "resident_batch_ms_by_repetition": [
                        record["resident_pipeline_ms"] for record in timing["repetitions_records"]
                    ],
                    "resident_index_bytes": index_bytes,
                    "index_accounting": "vector payload + packed degree-32 graph + categorical bitplanes + extra guidance/cache arrays, excludes query/workspace buffers and allocation padding",
                    "extra_guidance_index_bytes": extra_index_bytes,
                    "kernel_resources": manifest["gpu"]["runtime_occupancy_entry_64_128"],
                    "correctness_by_repetition": repetition_metrics,
                    "output_dir": str(output_dir),
                    **metrics,
                }
                outputs.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
                if any(m["filter_violations"] or m["duplicate_ids"] for m in repetition_metrics):
                    raise RuntimeError(f"Correctness failure in {variant} pair {pair}: {metrics}")

        if args.profile_binary is not None:
            for variant in ("baseline", "path_cache", "feature_cache"):
                command_record = json.loads(
                    (args.work_dir / f"pair_2_{variant}" / "command.json").read_text()
                )
                command = command_record["argv"]
                command[0] = str(args.baseline_profile_binary if variant == "baseline" else args.profile_binary)
                profile_dir = args.work_dir / f"profile_{variant}"
                for flag, value in (("--output", str(profile_dir)),
                                    ("--run-name", f"profile_{variant}"),
                                    ("--warmup", "0"), ("--repetitions", "1")):
                    command[command.index(flag) + 1] = value
                process = subprocess.run(command, capture_output=True, text=True, env=environment)
                profile_dir.mkdir(parents=True, exist_ok=True)
                (profile_dir / "command.json").write_text(json.dumps({
                    "argv": command, "environment": command_record["environment"]
                }, indent=2) + "\n")
                (profile_dir / "console.log").write_text(process.stdout + process.stderr)
                if process.returncode != 0:
                    raise RuntimeError(f"Profile failed for {variant}. See {profile_dir / 'console.log'}")
                match = re.search(r"\[NAVIX_STAGE_PROFILE\]\s+(\{.*\})", process.stdout)
                if match is None:
                    raise RuntimeError(f"Missing stage profile for {variant}")
                counters = json.loads(match.group(1))
                if counters["total_queries"] != 10_000:
                    raise RuntimeError(f"Unexpected profiled query count for {variant}")
                profile_ids = np.fromfile(profile_dir / "final_ids.u32", dtype="<u4").reshape(10_000, TOPK)
                profile_row = {"variant": variant, "counters": counters,
                               **output_metrics(profile_ids, truth, vectors, queries, base_words, predicates)}
                profiles.append(profile_row)
                (profile_dir / "profile.json").write_text(json.dumps(profile_row, indent=2) + "\n")
                print(json.dumps(profile_row, sort_keys=True), flush=True)
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait(timeout=10)
        if monitor_file is not None:
            monitor_file.close()

    serving_names = ("twohop_offsets.u64", "group_offsets_16.u64",
                     "twohop_feature_ids.u32", "feature_group_summaries_16.u64")
    cache_files = [args.twohop_feature_cache / name for name in serving_names]
    input_paths = [
        args.dataset / "base.spmat",
        args.base_fbin,
        args.query_fbin,
        args.query_dnf,
        args.index,
        args.truth,
        args.centroids,
        args.cluster_offsets,
        *cache_files,
        args.twohop_feature_cache / "cache_manifest.json",
        args.baseline_binary,
        args.binary,
    ]
    if args.profile_binary is not None:
        input_paths.extend((args.profile_binary, args.baseline_profile_binary))
    summary = {
        "schema": "twohop_feature_cache_full10k_uninstrumented_ab_v1",
        "hypothesis": "Feature-sorted conservative summaries can bypass bridge-row loads by visiting only candidate tiles that may satisfy the complete categorical predicate. Bounded feature windows retain coarse path priority.",
        "scope": "Full 1M-row SIFT1M base and all 10,000 original-order mixed queries. No query sampling or reordering.",
        "configuration": {
            "gpu_visible_index": args.gpu,
            "itopk": 64,
            "routed_seeds": 32,
            "baseline_cap": 24,
            "cache_cap": args.cache_cap,
            "search_width": 4,
            "emit_cap": 76,
            "edge_bits": 32,
            "feature_tile_size": 16,
            "feature_window_candidates": cache_manifest.get("feature_window_candidates", 0),
            "warmup": 2,
            "timed_repetitions_per_pair": 5,
            "pair_order": ["baseline", "path_cache", "feature_cache"],
        },
        "additional_feature_cache_bytes": sum(path.stat().st_size for path in cache_files),
        "elapsed_seconds": time.perf_counter() - start,
        "input_sha256": {str(path): sha256_file(path) for path in input_paths},
        "runs": outputs,
        "profiles": profiles,
        "gpu_monitor_file": str(monitor_path),
    }
    (args.work_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
