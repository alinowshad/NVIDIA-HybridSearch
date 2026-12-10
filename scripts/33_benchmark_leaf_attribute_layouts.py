#!/usr/bin/env python3
"""Full-data controlled experiments for physical grouping inside fixed leaves.

Each command and all repetition measurements are retained. Query order,
logical graph edges, leaf memberships, and routing seeds are controlled.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import struct
import subprocess
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

from common_ordering import (
    TOPK, parse_cagra_graph_offset, read_fbin, read_spmat_csr, sha256_file,
)
from feature_region_study import read_dnf


SCRIPTS = Path(__file__).resolve().parent
metrics_module = SourceFileLoader(
    "leaf_benchmark_metrics", str(SCRIPTS / "31_benchmark_twohop_feature_cache.py")
).load_module()
METHODS = ("geometry", "caps", "qdtree", "prototypes", "joint")


def graph_view(path):
    rows, degree, offset, _ = parse_cagra_graph_offset(path)
    return np.memmap(path, dtype="<u4", mode="r", offset=offset, shape=(rows, degree))


def remap_valid(ids, mapping):
    result = ids.copy()
    valid = ids < len(mapping)
    result[valid] = mapping[ids[valid]]
    return result


def verify_layout(directory, dataset, index, regions, vectors, numeric=None):
    """Exhaustively validate all rows and every graph edge, in bounded chunks."""
    order = np.fromfile(directory / "physical_to_baseline.u32", dtype="<u4")
    inverse = np.fromfile(directory / "baseline_to_physical.u32", dtype="<u4")
    n = len(vectors)
    np.testing.assert_array_equal(np.sort(order), np.arange(n))
    np.testing.assert_array_equal(inverse[order], np.arange(n))
    actual = read_fbin(directory / "dataset/base.fbin")
    original_graph = graph_view(index)
    physical_graph = graph_view(directory / "cagra_index.bin")
    offsets = np.fromfile(regions / "region_offsets.u32", dtype="<u4")
    original_members = np.fromfile(regions / "region_members_geometry.u32", dtype="<u4")
    np.testing.assert_array_equal(np.fromfile(directory / "region_offsets.u32", dtype="<u4"), offsets)
    for begin, end in zip(offsets[:-1], offsets[1:]):
        np.testing.assert_array_equal(np.sort(order[begin:end]), np.sort(original_members[begin:end]))
    for begin in range(0, n, 50_000):
        end = min(n, begin + 50_000)
        np.testing.assert_array_equal(actual[begin:end], vectors[order[begin:end]])
        np.testing.assert_array_equal(remap_valid(physical_graph[begin:end], order),
                                      original_graph[order[begin:end]])
    _, attrs, pointers, ids, values = read_spmat_csr(dataset / "base.spmat")
    _, new_attrs, new_pointers, new_ids, new_values = read_spmat_csr(directory / "dataset/base.spmat")
    assert attrs == new_attrs
    sizes = np.diff(pointers)[order]
    np.testing.assert_array_equal(np.diff(new_pointers), sizes)
    # Validate all CSR entries in physical order without Python row-by-row loops.
    starts = np.repeat(pointers[order], sizes)
    local = np.arange(len(ids)) - np.repeat(new_pointers[:-1], sizes)
    source_positions = starts + local
    np.testing.assert_array_equal(new_ids, ids[source_positions])
    if values is None:
        assert new_values is None
    else:
        np.testing.assert_array_equal(new_values, values[source_positions])
    if numeric is not None:
        physical_numeric = read_numeric(directory / "base_numeric.bin", n)
        np.testing.assert_array_equal(physical_numeric, numeric[:, order])
    return order, {
        "rows": n, "graph_edges": int(physical_graph.size),
        "same_leaf_membership": True, "same_graph_topology_and_neighbor_order": True,
        "vectors_and_all_attributes_aligned": True,
        "permutation_sha256": sha256_file(directory / "physical_to_baseline.u32"),
    }


def read_numeric(path, expected_rows):
    with path.open("rb") as stream:
        rows, columns = struct.unpack("<II", stream.read(8))
        values = np.fromfile(stream, dtype="<f4")
    if rows != expected_rows or values.size != rows * columns:
        raise ValueError("Numeric columns must have the same complete row count")
    return values.reshape(columns, rows)


def replace(command, flag, value):
    if flag in command:
        command[command.index(flag) + 1] = str(value)
    else:
        command.extend((flag, str(value)))


def aggregate_runs(runs, profiles):
    result = {}
    for variant in dict.fromkeys(row["variant"] for row in runs):
        selected = [row for row in runs if row["variant"] == variant]
        caller = [value for row in selected for value in row["caller_ms"]]
        resident = [value for row in selected for value in row["resident_ms"]]
        correctness = [measurement for row in selected
                       for measurement in row["correctness_by_repetition"]]
        record = {
            "timed_repetitions": len(caller),
            "caller_qps": 10_000_000 / float(np.median(caller)),
            "resident_qps": 10_000_000 / float(np.median(resident)),
            "caller_ms_median": float(np.median(caller)),
            "caller_ms_min": min(caller),
            "caller_ms_max": max(caller),
            "caller_ms_std": float(np.std(caller)),
            "mixed_recall_pct": float(np.mean([m["recall_at_10_pct"] for m in correctness])),
            "family_recall_pct": {
                family: float(np.mean([m["recall_by_family"][family]["recall_at_10_pct"]
                                       for m in correctness]))
                for family in correctness[0]["recall_by_family"]},
            "filter_violations": sum(m["filter_violations"] for m in correctness),
            "duplicate_ids": sum(m["duplicate_ids"] for m in correctness),
            "short_result_queries": sum(m["short_result_queries"] for m in correctness),
            "empty_result_queries": sum(m["empty_result_queries"] for m in correctness),
            "resident_index_bytes": selected[0]["resident_index_bytes"],
            "output_id_mapping_timed": selected[0]["output_id_mapping_timed"],
        }
        profile = next((row for row in profiles if row["variant"] == variant), None)
        if profile is not None:
            record["profile_counters"] = profile["counters"]
        result[variant] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-command", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--profile-binary", type=Path)
    parser.add_argument("--baseline-profile-binary", type=Path)
    parser.add_argument("--layouts", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--tile-budget", type=int, default=4)
    parser.add_argument("--bridge-threshold", type=int, default=0)
    parser.add_argument("--cap", type=int, default=24)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--exact-masks", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    record = json.loads(args.baseline_command.read_text())
    template = record if isinstance(record, list) else record["argv"]
    dataset = Path(template[template.index("--dataset") + 1])
    index = Path(template[template.index("--index") + 1])
    truth_file = Path(template[template.index("--ground-truth") + 1])
    predicates_file = Path(template[template.index("--query-dnf") + 1])
    vectors = read_fbin(dataset / "base.fbin")
    queries = read_fbin(dataset / "query.fbin")
    truth = np.fromfile(truth_file, dtype="<i8").reshape(-1, TOPK)
    if vectors.shape[0] != 1_000_000 or queries.shape[0] != 10_000 or truth.shape != (10_000, TOPK):
        raise ValueError("Performance experiments require every 1M vector and all 10K queries")
    n, attrs, pointers, ids, _ = read_spmat_csr(dataset / "base.spmat")
    predicates = read_dnf(predicates_file)
    numeric_path = Path(template[template.index("--base-num-attrs") + 1]) if "--base-num-attrs" in template else None
    numeric = read_numeric(numeric_path, n) if numeric_path is not None else None
    if numeric is None and any(clause.ranges for pred in predicates for clause in pred):
        raise ValueError("Range predicates require original numeric columns")
    base_words = metrics_module.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    if len(predicates) != 10_000:
        raise ValueError("The predicate workload must include all 10K queries")
    layouts = {}
    verification = {}
    for method in args.methods:
        directory = args.layouts / method
        order, checked = verify_layout(
            directory, dataset, index, args.regions, vectors, numeric)
        layouts[method] = (directory, order)
        verification[method] = checked
        print(json.dumps({"verified_layout": method, **checked}), flush=True)
    (args.output / "layout_verification.json").write_text(json.dumps(verification, indent=2) + "\n")

    variants = [("baseline", None, False), ("current_control", None, False)]
    if "geometry" in args.methods:
        variants.append(("scattered_lookup", "scattered", True))
    for method in args.methods:
        if not args.local_only:
            variants.append((f"{method}_layout", method, False))
        variants.append((f"{method}_lookup", method, True))

    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    monitor_file = (args.output / "gpu_monitor.csv").open("w")
    monitor = subprocess.Popen([
        "nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
        "--format=csv,noheader", "--loop=1"], stdout=monitor_file, stderr=subprocess.STDOUT, text=True)
    rows = []
    profiles = []
    reference_seeds = None
    start = time.perf_counter()
    summary = {"schema": "physical_leaf_grouping_full1m10k_v1", "arguments": vars(args).copy(),
               "established_reference": {"caller_qps": 615292, "mixed_recall_pct": 88.394,
                    "one_tag_recall_pct": 96.772, "two_tag_recall_pct": 80.016},
               "runs": rows, "profiles": profiles, "layout_verification": verification}
    summary["arguments"] = {key: str(value) if isinstance(value, Path) else value
                            for key, value in summary["arguments"].items()}

    def save():
        summary["elapsed_seconds"] = time.perf_counter() - start
        summary["aggregate"] = aggregate_runs(rows, profiles)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        fields = ["pair", "variant", "repetition", "caller_ms", "resident_ms",
                  "mixed_recall_pct", "one_tag_recall_pct", "two_tag_and_recall_pct",
                  "filter_violations", "duplicate_ids"]
        with (args.output / "raw_repetitions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                for repetition, measurement in enumerate(row["correctness_by_repetition"]):
                    families = measurement["recall_by_family"]
                    writer.writerow({
                        "pair": row["pair"], "variant": row["variant"],
                        "repetition": repetition + 1,
                        "caller_ms": row["caller_ms"][repetition],
                        "resident_ms": row["resident_ms"][repetition],
                        "mixed_recall_pct": measurement["recall_at_10_pct"],
                        "one_tag_recall_pct": families.get("one_tag", {}).get("recall_at_10_pct"),
                        "two_tag_and_recall_pct": families.get("two_tag_and", {}).get("recall_at_10_pct"),
                        "filter_violations": measurement["filter_violations"],
                        "duplicate_ids": measurement["duplicate_ids"],
                    })

    def run_variant(pair, variant, method, lookup, profile=False):
        nonlocal reference_seeds
        name = f"profile_{variant}" if profile else f"pair_{pair}_{variant}"
        output = args.output / name
        command = template.copy()
        binary = args.baseline_profile_binary if profile and variant == "baseline" else (
            args.profile_binary if profile else (Path(command[0]) if variant == "baseline" else args.binary))
        command[0] = str(binary.resolve())
        replace(command, "--output", output)
        replace(command, "--run-name", name)
        replace(command, "--warmup", 0 if profile else 2)
        replace(command, "--repetitions", 1 if profile else 5)
        replace(command, "--cap", 24 if variant == "baseline" else args.cap)
        order = None
        if method is not None and method != "scattered":
            directory, order = layouts[method]
            replace(command, "--dataset", directory / "dataset")
            replace(command, "--index", directory / "cagra_index.bin")
            # Native output restores baseline application IDs inside the timed
            # search kernel, so both native and independent validation use this truth.
            replace(command, "--ground-truth", truth_file)
            replace(command, "--seed-view-map", directory / "baseline_to_physical.u32")
            if numeric is not None:
                replace(command, "--base-num-attrs", directory / "base_numeric.bin")
        if variant != "baseline":
            replace(command, "--dump-routed-seeds", 1)
        if lookup:
            scattered = method == "scattered"
            directory = args.regions if scattered else layouts[method][0]
            replace(command, "--region-layout", "geometry" if method in ("scattered", "geometry") else "feature")
            replace(command, "--region-offsets", directory / "region_offsets.u32")
            replace(command, "--region-members", directory / (
                "region_members_geometry.u32" if scattered else "region_members.u32"))
            replace(command, "--region-tile-row-offsets", args.layouts / "geometry/tile_row_offsets.u32"
                    if scattered else directory / "tile_row_offsets.u32")
            replace(command, "--local-lookup", 1)
            replace(command, "--local-tile-budget", args.tile_budget)
            if args.bridge_threshold:
                replace(command, "--local-bridge-threshold", args.bridge_threshold)
            replace(command, "--local-exact-masks", args.exact_masks)
        process = subprocess.run(command, capture_output=True, text=True, env=environment)
        output.mkdir(exist_ok=True)
        (output / "command.json").write_text(json.dumps({"argv": command,
            "environment": {"CUDA_VISIBLE_DEVICES": str(args.gpu)}}, indent=2) + "\n")
        (output / "console.log").write_text(process.stdout + process.stderr)
        if process.returncode:
            raise RuntimeError(f"{name} failed. See {output / 'console.log'}")
        timing = json.loads((output / "timings.json").read_text())
        manifest = json.loads((output / "run_manifest.json").read_text())
        predictions = np.fromfile(output / "repetitions_ids.u32", dtype="<u4").reshape(-1, 10_000, TOPK)
        measurements = [metrics_module.output_metrics(pred, truth, vectors, queries, base_words, predicates, numeric)
                        for pred in predictions]
        if any(m["filter_violations"] or m["duplicate_ids"] for m in measurements):
            raise RuntimeError(f"{name} failed eligibility/uniqueness validation")
        if variant != "baseline":
            seeds = np.fromfile(output / "routed_seeds.u32", dtype="<u4")
            if order is not None:
                seeds = remap_valid(seeds, order)
            if reference_seeds is None:
                reference_seeds = seeds
            np.testing.assert_array_equal(seeds, reference_seeds)
        extra = manifest["setup_timings_ms"]["extra_guidance_index_bytes"]
        row = {"pair": pair, "variant": variant, "profiled": profile,
               "output_id_space": "baseline_application_ids",
               "output_id_mapping_timed": order is not None,
               "caller_qps": timing["caller_batch_qps"],
               "resident_qps": timing["resident_pipeline_qps"],
               "caller_ms": [record["caller_batch_ms"] for record in timing["repetitions_records"]],
               "resident_ms": [record["resident_pipeline_ms"] for record in timing["repetitions_records"]],
               "resident_index_bytes": vectors.nbytes + n * 32 * 4 + attrs * ((n + 31) // 32) * 4 + extra
                    + (numeric.nbytes if numeric is not None else 0),
               "additional_guidance_bytes": extra,
               "kernel_resources": manifest["gpu"]["runtime_occupancy_entry_64_128"],
               "correctness_by_repetition": measurements,
               "identical_routing_seeds": variant != "baseline",
               "output_dir": str(output), **measurements[-1]}
        if profile:
            match = re.search(r"\[NAVIX_STAGE_PROFILE\]\s+(\{.*\})", process.stdout)
            if match is None:
                raise RuntimeError(f"Missing stage counters for {name}")
            row["counters"] = json.loads(match.group(1))
            assert row["counters"]["total_queries"] == 10_000
            profiles.append(row)
        else:
            rows.append(row)
        save()
        print(json.dumps({key: value for key, value in row.items()
                          if key not in ("correctness_by_repetition", "kernel_resources")}), flush=True)

    try:
        for pair in range(1, args.pairs + 1):
            # Reverse the second sweep to expose time-dependent drift.
            ordered = variants if pair % 2 else list(reversed(variants))
            for variant, method, lookup in ordered:
                run_variant(pair, variant, method, lookup)
        if args.profile_binary:
            for variant, method, lookup in variants:
                if variant == "baseline" and args.baseline_profile_binary is None:
                    continue
                run_variant(0, variant, method, lookup, profile=True)
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()
        save()
    input_paths = [args.binary, Path(template[0]), args.baseline_command,
                   dataset / "base.fbin", dataset / "base.spmat", dataset / "query.fbin",
                   index, truth_file, predicates_file, args.layouts / "build_manifest.json"]
    if numeric_path is not None:
        input_paths.append(numeric_path)
    summary["input_sha256"] = {str(path): sha256_file(path) for path in input_paths}
    save()


if __name__ == "__main__":
    main()
