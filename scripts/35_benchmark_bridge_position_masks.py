#!/usr/bin/env python3
"""Full SIFT1M/10K controlled benchmark of exact graph-edge attribute masks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

from common_ordering import TOPK, read_fbin, read_spmat_csr, sha256_file
from feature_region_study import read_dnf

SCRIPTS = Path(__file__).resolve().parent
metrics = SourceFileLoader("bridge_position_metrics", str(SCRIPTS / "31_benchmark_twohop_feature_cache.py")).load_module()
helpers = SourceFileLoader("bridge_position_helpers", str(SCRIPTS / "33_benchmark_leaf_attribute_layouts.py")).load_module()


def query_family(predicate):
    if any(clause.ranges for clause in predicate):
        if all(not clause.tags for clause in predicate):
            return "numeric_only"
        return "tag_plus_range" if len(predicate) == 1 else "mixed_dnf"
    return metrics.query_family(predicate)


def output_metrics(predictions, truth, vectors, queries, words, predicates, numeric):
    result = metrics.output_metrics(predictions, truth, vectors, queries, words, predicates, numeric)
    families = np.asarray([query_family(predicate) for predicate in predicates])
    result["recall_by_family"] = {}
    for family in np.unique(families):
        selected = np.flatnonzero(families == family)
        result["recall_by_family"][str(family)] = {
            "queries": int(len(selected)),
            "recall_at_10_pct": metrics.evaluate_recall_at_10(
                predictions[selected], vectors, queries[selected], truth[selected])}
    return result


def summarize(runs, profiles):
    result = {}
    for variant in dict.fromkeys(run["variant"] for run in runs):
        selected = [run for run in runs if run["variant"] == variant]
        caller = [value for run in selected for value in run["caller_ms"]]
        resident = [value for run in selected for value in run["resident_ms"]]
        checks = [check for run in selected for check in run["correctness"]]
        result[variant] = {
            "timed_repetitions": len(caller),
            "caller_qps": 10_000_000 / float(np.median(caller)),
            "resident_qps": 10_000_000 / float(np.median(resident)),
            "caller_ms_median": float(np.median(caller)),
            "caller_ms_min": min(caller), "caller_ms_max": max(caller),
            "caller_ms_std": float(np.std(caller)),
            "mixed_recall_pct": float(np.mean([m["recall_at_10_pct"] for m in checks])),
            "family_recall_pct": {family: float(np.mean([
                check["recall_by_family"][family]["recall_at_10_pct"] for check in checks]))
                for family in checks[0]["recall_by_family"]},
            "filter_violations": sum(m["filter_violations"] for m in checks),
            "duplicate_ids": sum(m["duplicate_ids"] for m in checks),
            "short_result_queries": sum(m["short_result_queries"] for m in checks),
            "empty_result_queries": sum(m["empty_result_queries"] for m in checks),
            "resident_index_payload_bytes": selected[0]["resident_index_payload_bytes"],
            "mask_build": selected[0]["mask_build"],
            "kernel_resources": selected[0]["kernel_resources"],
        }
        profile = next((p for p in profiles if p["variant"] == variant), None)
        if profile:
            counters = profile["counters"]
            result[variant]["profile_per_query"] = {
                name: value / counters["total_queries"] for name, value in counters.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-command", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--profile-binary", type=Path)
    parser.add_argument("--baseline-profile-binary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--return-only", action="store_true", help="Test visited source-parent and predicate-empty row skipping")
    parser.add_argument("--compaction-only", action="store_true", help="Compare original, disabled, serial pruning, and parallel stable compaction")
    parser.add_argument("--previous-binary", type=Path)
    parser.add_argument("--previous-profile-binary", type=Path)
    parser.add_argument("--compaction-mode", type=int, choices=(1, 2), default=1)
    parser.add_argument("--return-layout", choices=("row", "attribute"), default="row")
    parser.add_argument("--empty-only", action="store_true", help="Test zero-row decisions and retain the original complete nonempty-row loop")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--cap", type=int, default=24)
    parser.add_argument("--baseline-cap", type=int, default=24)
    parser.add_argument("--budget-mib", type=int, default=256)
    parser.add_argument("--layouts", nargs="+", choices=("row", "attribute"), default=("row", "attribute"))
    parser.add_argument("--modes", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    args = parser.parse_args()
    if sum((args.empty_only, args.return_only, args.compaction_only)) > 1:
        parser.error("Select only one row-skipping experiment")
    if args.compaction_only and args.previous_binary is None:
        parser.error("Compaction comparison requires --previous-binary")
    if args.compaction_only and args.profile_binary and args.previous_profile_binary is None:
        parser.error("Compaction profiling requires --previous-profile-binary")
    if args.pairs < 1:
        parser.error("At least one complete five-repetition sweep is required")
    args.output.mkdir(parents=True, exist_ok=False)
    record = json.loads(args.baseline_command.read_text())
    template = record if isinstance(record, list) else record["argv"]
    paths = {flag: Path(template[template.index(flag) + 1]) for flag in (
        "--dataset", "--index", "--ground-truth", "--query-dnf", "--centroids", "--cluster-offsets")}
    dataset = paths["--dataset"]
    vectors = read_fbin(dataset / "base.fbin")
    queries = read_fbin(dataset / "query.fbin")
    truth = np.fromfile(paths["--ground-truth"], dtype="<i8").reshape(-1, TOPK)
    n, attrs, pointers, ids, _ = read_spmat_csr(dataset / "base.spmat")
    predicates = read_dnf(paths["--query-dnf"])
    if n != 1_000_000 or vectors.shape != (n, 128) or queries.shape != (10_000, 128) or truth.shape != (10_000, 10) or len(predicates) != 10_000:
        raise ValueError("Every performance run requires all 1M vectors and all original-order 10K queries")
    numeric_path = Path(template[template.index("--base-num-attrs") + 1]) if "--base-num-attrs" in template else None
    numeric = helpers.read_numeric(numeric_path, n) if numeric_path else None
    if numeric is None and any(clause.ranges for pred in predicates for clause in pred):
        raise ValueError("Missing original numeric attributes")
    words = metrics.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    variants = [("baseline", 0, "row"), ("control_disabled", 0, "row")] + [
        (f"masks_mode{mode}_{layout}", mode, layout) for mode in args.modes for layout in args.layouts]
    if args.empty_only:
        variants = [("baseline", 0, "row"), ("control_disabled", 0, "row"), ("empty_rows", 0, "row")]
    if args.return_only:
        variants = [("baseline", 0, "row"), ("control_disabled", 0, args.return_layout),
                    ("return_rows", 0, args.return_layout)]
    if args.compaction_only:
        variants = [("baseline", 0, "row"), ("control_disabled", 0, args.return_layout),
                    ("return_rows", 0, args.return_layout), ("compact_rows", 0, args.return_layout)]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    summary = {
        "schema": "bridge_queue_compaction_full1m10k_v1" if args.compaction_only else ("bridge_return_rows_full1m10k_v1" if args.return_only else ("bridge_empty_rows_full1m10k_v1" if args.empty_only else "bridge_position_masks_full1m10k_v1")), "data_rows": n,
        "queries": 10_000, "query_order": "original unsorted order",
        "established_reference": {"caller_qps": 615292, "mixed_recall_pct": 88.394,
            "one_tag_recall_pct": 96.772, "two_tag_and_recall_pct": 80.016},
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "runs": [], "profiles": [],
    }
    start = time.perf_counter()

    def save():
        summary["elapsed_seconds"] = time.perf_counter() - start
        summary["aggregate"] = summarize(summary["runs"], summary["profiles"])
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (args.output / "raw_repetitions.csv").open("w", newline="") as stream:
            fields = ("pair", "variant", "repetition", "caller_ms", "resident_ms", "mixed_recall_pct",
                      "one_tag_recall_pct", "two_tag_and_recall_pct", "filter_violations", "duplicate_ids")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for run in summary["runs"]:
                for i, check in enumerate(run["correctness"]):
                    families = check["recall_by_family"]
                    writer.writerow({"pair": run["pair"], "variant": run["variant"], "repetition": i + 1,
                        "caller_ms": run["caller_ms"][i], "resident_ms": run["resident_ms"][i],
                        "mixed_recall_pct": check["recall_at_10_pct"],
                        "one_tag_recall_pct": families.get("one_tag", {}).get("recall_at_10_pct"),
                        "two_tag_and_recall_pct": families.get("two_tag_and", {}).get("recall_at_10_pct"),
                        "filter_violations": check["filter_violations"], "duplicate_ids": check["duplicate_ids"]})

    reference_seeds = None

    def run(pair, variant, mode, layout, profile=False):
        nonlocal reference_seeds
        name = f"profile_{variant}" if profile else f"pair_{pair}_{variant}"
        output = args.output / name
        command = template.copy()
        binary = (args.baseline_profile_binary if variant == "baseline" else args.profile_binary) if profile else (
            Path(template[0]) if variant == "baseline" else args.binary)
        if args.compaction_only and variant == "return_rows":
            binary = args.previous_profile_binary if profile else args.previous_binary
        command[0] = str(binary.resolve())
        for flag, value in (("--output", output), ("--run-name", name),
                            ("--queries", 10_000), ("--strict-unsorted-queries", 1),
                            ("--warmup", 0 if profile else 2), ("--repetitions", 1 if profile else 5),
                            ("--cap", args.baseline_cap if variant == "baseline" else args.cap),
                            ("--dump-routed-seeds", 1), ("--bridge-position-masks", mode),
                            ("--bridge-mask-budget-mib", args.budget_mib),
                            ("--bridge-mask-attribute-major", int(layout == "attribute"))):
            helpers.replace(command, flag, value)
        if args.empty_only:
            helpers.replace(command, "--bridge-empty-pruning", int(variant == "empty_rows"))
            helpers.replace(command, "--bridge-position-masks", 0)
        if args.return_only or args.compaction_only:
            for flag, value in (("--bridge-return-pruning", int(variant in ("return_rows", "compact_rows"))),
                                ("--bridge-empty-pruning", 0), ("--bridge-position-masks", 0),
                                ("--local-lookup", 0), ("--region-layout", "none"),
                                ("--hop2-bloom", 0)):
                if flag != "--bridge-return-pruning" or variant != "baseline":
                    helpers.replace(command, flag, value)
        if args.compaction_only and variant in ("control_disabled", "compact_rows"):
            helpers.replace(command, "--bridge-queue-compaction",
                            args.compaction_mode if variant == "compact_rows" else 0)
        (args.output / f"{name}.command.json").write_text(json.dumps({"argv": command,
            "environment": {"CUDA_VISIBLE_DEVICES": str(args.gpu)}}, indent=2) + "\n")
        print(json.dumps({"starting": name, "mode": mode, "cap": args.baseline_cap if variant == "baseline" else args.cap}), flush=True)
        console_path = args.output / f"{name}.console.log"
        with console_path.open("w") as log:
            process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, text=True)
        output.mkdir(exist_ok=True)
        (output / "command.json").write_text((args.output / f"{name}.command.json").read_text())
        console_path.rename(output / "console.log")
        if process.returncode:
            raise RuntimeError(f"{name} failed, see {output / 'console.log'}")
        console = (output / "console.log").read_text()
        timing = json.loads((output / "timings.json").read_text())
        manifest = json.loads((output / "run_manifest.json").read_text())
        predictions = np.fromfile(output / "repetitions_ids.u32", dtype="<u4").reshape(-1, 10_000, TOPK)
        checks = [output_metrics(pred, truth, vectors, queries, words, predicates, numeric) for pred in predictions]
        if any(c["filter_violations"] or c["duplicate_ids"] or c["short_result_queries"] for c in checks):
            raise RuntimeError(f"{name} failed eligibility, uniqueness, or full-result validation")
        seeds = np.fromfile(output / "routed_seeds.u32", dtype="<u4")
        if reference_seeds is None:
            reference_seeds = seeds
        np.testing.assert_array_equal(seeds, reference_seeds)
        extra = manifest["setup_timings_ms"]["extra_guidance_index_bytes"]
        match = re.search(r"\[BRIDGE_MASK_BUILD\]\s+(\{.*\})", console)
        row = {"pair": pair, "variant": variant, "profiled": profile, "mask_mode": mode, "mask_layout": layout,
            "output_dir": str(output), "correctness": checks,
            "caller_ms": [r["caller_batch_ms"] for r in timing["repetitions_records"]],
            "resident_ms": [r["resident_pipeline_ms"] for r in timing["repetitions_records"]],
            "caller_qps": timing["caller_batch_qps"], "resident_qps": timing["resident_pipeline_qps"],
            "resident_index_payload_bytes": vectors.nbytes + n * 32 * 4 + attrs * ((n + 31) // 32) * 4 + extra
                + (numeric.nbytes if numeric is not None else 0),
            "extra_guidance_index_bytes": extra,
            "setup_timings_ms": manifest["setup_timings_ms"],
            "kernel_resources": manifest["gpu"]["runtime_occupancy_entry_64_128"],
            "mask_build": json.loads(match.group(1)) if match else None,
            "identical_routed_seed_ids": True}
        if profile:
            match = re.search(r"\[NAVIX_STAGE_PROFILE\]\s+(\{.*\})", console)
            if match is None:
                raise RuntimeError("Instrumented run produced no counters")
            row["counters"] = json.loads(match.group(1))
            if row["counters"]["total_queries"] != 10_000:
                raise RuntimeError("Profile counters do not cover the complete batch")
            summary["profiles"].append(row)
        else:
            summary["runs"].append(row)
        save()
        print(json.dumps({"finished": name, "caller_qps": row["caller_qps"],
            "correctness": checks[-1], "mask_build": row["mask_build"]}), flush=True)

    monitor_file = (args.output / "gpu_monitor.csv").open("w")
    monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
        "--format=csv,noheader", "--loop=1"], stdout=monitor_file, stderr=subprocess.STDOUT)
    try:
        for pair in range(1, args.pairs + 1):
            for variant, mode, layout in (variants if pair % 2 else list(reversed(variants))):
                run(pair, variant, mode, layout)
        if args.profile_binary and args.baseline_profile_binary:
            for variant, mode, layout in variants:
                run(0, variant, mode, layout, True)
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()
        save()
    source_root = SCRIPTS.parent
    provenance = [Path(template[0]), args.binary, args.baseline_command,
        dataset / "base.fbin", dataset / "base.spmat", dataset / "query.fbin"] + list(paths.values())[1:]
    if numeric_path:
        provenance.append(numeric_path)
    if args.compaction_only:
        provenance += [args.previous_binary, source_root / "kernel/bridge_queue_compaction.cuh"]
    provenance += [source_root / path for path in (
        "CMakeLists.txt", "kernel/bridge_position_masks.cuh", "kernel/build_bridge_position_masks.hpp",
        "kernel/device_common_jit.cuh", "kernel/search_single_cta_jit.cuh", "kernel/host_runtime_utils.hpp",
        "kernel/stage_profiler.cuh", "kernel/driver_b.cu", "kernel/bridge_empty_rows.cuh",
        "kernel/build_bridge_empty_rows.hpp", "scripts/35_benchmark_bridge_position_masks.py")]
    summary["sha256"] = {str(path): sha256_file(path) for path in provenance}
    save()
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
