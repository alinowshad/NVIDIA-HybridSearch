#!/usr/bin/env python3
"""
Head-to-head benchmark for:
  1. 32-bit edges (20b ID + 12b Bloom) vs 64-bit edges (32b ID + 32b Bloom)
     across W1 (1-Tag), W2_real (2-AND), W2_dense (3.5 tags/vec 2-AND @ 0.50%),
     W4 (256-Attr 4 tags/vec Cross-Word 2-AND @ 1.0%), and W6 (Arbitrary DNF).
  2. Full Arbitrary DNF: (Tag A AND Tag B) OR (Tag C AND col0 in [lo, hi])
     with exact float64 ground truth and strict 0-violation verification.
"""

from __future__ import annotations

import argparse
import json
import os
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from common_ordering import (
    TOPK,
    assign_nearest_centroids,
    evaluate_recall_at_10,
    materialize_benchmark_workspace,
    permute_spmat,
    read_fbin,
    read_spmat_csr,
    run_gpu_benchmark,
    write_fbin,
    write_spmat_csr,
)
from test_generic_predicates import write_base_num_attrs, write_query_dnf

bench17 = SourceFileLoader(
    "bench17", str(Path(__file__).resolve().parent / "17_benchmark_generic_predicates.py")
).load_module()


def make_bernoulli_spmat(n_base: int, n_tags: int, p: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    row_lists: List[np.ndarray] = []
    col_lists: List[np.ndarray] = []
    for t in range(n_tags):
        k = int(rng.binomial(n_base, p))
        rows = rng.choice(n_base, size=k, replace=False)
        row_lists.append(rows)
        col_lists.append(np.full(k, t, dtype=np.int32))
    all_rows = np.concatenate(row_lists)
    all_cols = np.concatenate(col_lists)
    order = np.lexsort((all_cols, all_rows))
    all_rows = all_rows[order]
    all_cols = all_cols[order]
    counts = np.bincount(all_rows, minlength=n_base)
    indptr = np.zeros(n_base + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, all_cols.astype(np.int32)


def eval_dnf_mask_for_query(
    base_words: np.ndarray,
    base_num_soa: np.ndarray | None,
    clauses: List[Tuple[List[int], List[Tuple[int, float, float]]]],
) -> np.ndarray:
    """Exact boolean mask over all n_base vectors for a DNF query. base_words shape: [n_words, n_base]."""
    n_base = base_words.shape[1]
    total_mask = np.zeros(n_base, dtype=bool)
    for cats, rngs in clauses:
        cm = np.ones(n_base, dtype=bool)
        for attr in cats:
            w = attr >> 6
            b = np.uint64(1 << (attr & 63))
            cm &= (base_words[w] & b) != 0
        if rngs:
            assert base_num_soa is not None
            for col_idx, lo, hi in rngs:
                col_vals = base_num_soa[col_idx]
                cm &= (col_vals >= np.float32(lo)) & (col_vals <= np.float32(hi))
        total_mask |= cm
    return total_mask


def compute_exact_dnf_truth(
    base_vecs: np.ndarray,
    query_vecs: np.ndarray,
    base_words: np.ndarray,
    base_num_soa: np.ndarray | None,
    queries_dnf: List[List[Tuple[List[int], List[Tuple[int, float, float]]]]],
    topk: int = TOPK,
) -> Tuple[np.ndarray, float]:
    """Compute exact float64 top-k ground truth and mean selectivity (%) for arbitrary DNF."""
    n_q = len(queries_dnf)
    n_base = base_vecs.shape[0]
    truth = np.full((n_q, topk), -1, dtype=np.int64)
    total_pass = 0
    for q in range(n_q):
        mask = eval_dnf_mask_for_query(base_words, base_num_soa, queries_dnf[q])
        cand = np.flatnonzero(mask)
        total_pass += len(cand)
        if len(cand) == 0:
            continue
        diffs = base_vecs[cand].astype(np.float64) - query_vecs[q].astype(np.float64)
        dists = np.sum(diffs * diffs, axis=1)
        k_eff = min(topk, len(cand))
        part = np.argpartition(dists, k_eff - 1)[:k_eff]
        order = part[np.argsort(dists[part], kind="stable")]
        truth[q, :k_eff] = cand[order]
    mean_sel_pct = 100.0 * total_pass / (n_q * n_base)
    return truth, mean_sel_pct


def verify_zero_dnf_violations(
    pred_ids: np.ndarray,
    base_words: np.ndarray,
    base_num_soa: np.ndarray | None,
    queries_dnf: List[List[Tuple[List[int], List[Tuple[int, float, float]]]]],
) -> Tuple[int, int]:
    """Strictly verify every returned non-empty ID satisfies the exact DNF predicate."""
    n_q = pred_ids.shape[0]
    violations = 0
    checked = 0
    for q in range(n_q):
        clauses = queries_dnf[q]
        for raw_id in pred_ids[q]:
            pid = int(raw_id)
            if pid < 0 or pid == 0xFFFFFFFF or pid == 0x7FFFFFFF:
                continue
            checked += 1
            ok = False
            for cats, rngs in clauses:
                c_ok = True
                for attr in cats:
                    if ((int(base_words[attr >> 6, pid]) >> (attr & 63)) & 1) == 0:
                        c_ok = False
                        break
                if c_ok and rngs:
                    assert base_num_soa is not None
                    for col_idx, lo, hi in rngs:
                        v = float(base_num_soa[col_idx, pid])
                        if not (v >= float(np.float32(lo)) and v <= float(np.float32(hi))):
                            c_ok = False
                            break
                if c_ok:
                    ok = True
                    break
            if not ok:
                violations += 1
    return violations, checked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary-b", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--sift-dir", type=Path, required=True)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--centroids", type=Path, required=True)
    ap.add_argument("--w1-truth", type=Path, required=True)
    ap.add_argument("--n-queries", type=int, default=2000)
    ap.add_argument("--prepare-w6-only", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    n_q = args.n_queries
    base_vecs = read_fbin(args.sift_dir / "base.fbin")
    query_vecs = read_fbin(args.sift_dir / "query.fbin")
    centroids = np.fromfile(args.centroids, dtype="<f4").reshape(256, base_vecs.shape[1])
    b_spmat = read_spmat_csr(args.sift_dir / "base.spmat")
    q_spmat = read_spmat_csr(args.sift_dir / "query.spmat")

    z_root = args.work_dir / "centroid_ordered_base"
    z_ds = z_root / "dataset"
    z_graph = z_root / "cagra_index.bin"
    z_offsets = z_root / "cluster_offsets.u32"

    print("[20] Building centroid-distance-ordered base + cluster_offsets...", flush=True)
    cluster_ids = assign_nearest_centroids(base_vecs, centroids)
    b_order = bench17.build_cluster_centroid_dist_perm(base_vecs, centroids, cluster_ids)
    old_to_new = np.empty_like(b_order)
    old_to_new[b_order] = np.arange(len(b_order), dtype=b_order.dtype)
    z_base_vecs = base_vecs[b_order]
    b_rows, b_cols, b_off, b_ids, b_vals = b_spmat
    zb_indptr, zb_indices, zb_vals = permute_spmat(b_rows, b_cols, b_off, b_ids, b_order, b_vals)
    materialize_benchmark_workspace(
        work_dir=z_root,
        base_vecs=z_base_vecs,
        base_spmat=(b_rows, b_cols, zb_indptr, zb_indices, zb_vals),
        query_vecs=query_vecs,
        query_spmat=q_spmat,
        src_index=args.graph,
        b_order=b_order,
        old_to_new=old_to_new,
    )
    reordered_cids = cluster_ids[b_order]
    counts = np.bincount(reordered_cids, minlength=256).astype(np.uint32)
    offsets = np.zeros(257, dtype=np.uint32)
    np.cumsum(counts, out=offsets[1:])
    offsets.tofile(z_offsets)

    z_base_words = bench17.build_base_words_from_csr(b_rows, b_cols, zb_indptr, zb_indices)

    # --- Prepare W6: Arbitrary DNF: (Tag A AND Tag B) OR (Tag C AND col0 in [lo, hi]) ---
    w6_dir = args.work_dir / "w6_dnf"
    w6_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(z_ds / "base.fbin", w6_dir / "base.fbin") if not (w6_dir / "base.fbin").exists() else None
    os.symlink(z_ds / "base.spmat", w6_dir / "base.spmat") if not (w6_dir / "base.spmat").exists() else None
    write_fbin(w6_dir / "query.fbin", query_vecs[:n_q])
    # Dummy query.spmat (required by CLI loader even when --query-dnf overrides predicates)
    write_spmat_csr(
        w6_dir / "query.spmat",
        n_q,
        b_cols,
        q_spmat[2][: n_q + 1],
        q_spmat[3][: int(q_spmat[2][n_q])],
    )

    rng_dnf = np.random.default_rng(2026)
    base_num_col0 = rng_dnf.uniform(0.0, 1.0, size=(1, b_rows)).astype(np.float32)
    w6_base_num_path = w6_dir / "base_num.bin"
    write_base_num_attrs(w6_base_num_path, base_num_col0)

    # Build 2000 DNF queries: (tA AND tB) OR (tC AND col0 in [lo, lo+0.25])
    # Pick tA, tB from top-20 frequent tags so clause 0 has ~0.5% sel, tC from tags 0..49 with 25% range (~0.5% sel)
    tag_counts = np.bincount(zb_indices, minlength=b_cols)
    top_tags = np.argsort(-tag_counts)[:20]
    w6_queries_dnf: List[List[Tuple[List[int], List[Tuple[int, float, float]]]]] = []
    for _ in range(n_q):
        pair = rng_dnf.choice(top_tags, size=2, replace=False)
        t_c = int(rng_dnf.choice(top_tags))
        lo = float(np.float32(rng_dnf.uniform(0.0, 0.75)))
        hi = float(np.float32(lo + 0.25))
        w6_queries_dnf.append([
            ([int(pair[0]), int(pair[1])], []),
            ([t_c], [(0, lo, hi)]),
        ])
    w6_dnf_path = w6_dir / "query_dnf.bin"
    write_query_dnf(w6_dnf_path, w6_queries_dnf)

    if args.prepare_w6_only:
        print(f"[20] Prepared W6 DNF dataset at {w6_dir}", flush=True)
        return

    w6_truth_path = w6_dir / "truth.i64"
    w6_sel_meta = w6_dir / "sel_pct.txt"
    if w6_truth_path.exists() and w6_sel_meta.exists():
        w6_truth = np.fromfile(w6_truth_path, dtype=np.int64).reshape(n_q, TOPK)
        w6_sel_pct = float(w6_sel_meta.read_text().strip())
        print(f"[20] Loaded cached W6 DNF ground truth (sel={w6_sel_pct:.3f}%)", flush=True)
    else:
        print("[20] Computing exact float64 ground truth for W6 Arbitrary DNF...", flush=True)
        w6_truth, w6_sel_pct = compute_exact_dnf_truth(
            z_base_vecs, query_vecs[:n_q], z_base_words, base_num_col0, w6_queries_dnf
        )
        w6_truth.tofile(w6_truth_path)
        w6_sel_meta.write_text(f"{w6_sel_pct:.6f}\n")
        print(f"[20] W6 DNF exact mean selectivity = {w6_sel_pct:.3f}%", flush=True)

    results: List[Dict[str, Any]] = []

    def run_pair(
        workload: str,
        ds_dir: Path,
        q_vecs_sub: np.ndarray,
        truth: np.ndarray,
        truth_path: Path,
        base_words: np.ndarray,
        verify_fn,
        n_queries_run: int,
        itopk: int,
        cap: int,
        sel_pct: float,
        base_num_path: Path | None = None,
        query_dnf_path: Path | None = None,
    ) -> None:
        for edge_bits in (32, 64):
            label = f"{workload}_e{edge_bits}"
            out_dir = args.work_dir / f"run_{label}"
            res = run_gpu_benchmark(
                binary=args.binary_b,
                build_manifest=None,
                dataset_dir=ds_dir,
                index_path=z_graph,
                truth_path=truth_path,
                output_dir=out_dir,
                run_name=label,
                arm="B",
                seed_mode="guided",
                centroids_path=args.centroids,
                cluster_offsets_path=z_offsets,
                filter_mode="generic",
                cat_mode="and",
                base_num_attrs_path=base_num_path,
                query_dnf_path=query_dnf_path,
                edge_bits=edge_bits,
                queries=n_queries_run,
                itopk=itopk,
                seed_pickup=32,
                cap=cap,
                search_width=4,
                emit_cap=64,
                hash_bitlen=12,
                warmup=2,
                repetitions=5,
                online_query_schedule=0,
                strict_unsorted_queries=1,
            )
            recall_pct = evaluate_recall_at_10(res["pred_ids"], z_base_vecs, q_vecs_sub, truth)
            violations, checked = verify_fn(res["pred_ids"])
            assert violations == 0, f"Filter violations in {label}: {violations}"
            run_manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            row = {
                "workload": workload,
                "edge_bits": edge_bits,
                "n_queries": n_queries_run,
                "itopk": itopk,
                "cap": cap,
                "selectivity_pct": round(sel_pct, 4),
                "resident_qps": res["resident_qps"],
                "caller_qps": res["caller_qps"],
                "recall_at_10_pct": recall_pct,
                "mean_iters": res["mean_iters"],
                "violations": violations,
                "checked_ids": checked,
                "sorted_qids_ptr_null": run_manifest.get("sorted_qids_ptr_null"),
                "manifest_edge_bits": run_manifest.get("edge_bits"),
            }
            results.append(row)
            print(
                f"[BENCH] {label:32s} | sel={sel_pct:5.2f}% | QPS={res['resident_qps']:10,.0f} | "
                f"R@10={recall_pct:6.3f}% | iters={res['mean_iters']:4.1f} | viol={violations}",
                flush=True,
            )

    # 1. W1: Real SIFT1M 1-Tag (10,000 queries, cap=16 and cap=24)
    w1_truth_raw = np.fromfile(args.w1_truth, dtype=np.int64).reshape(-1, TOPK)
    w1_truth = np.where(w1_truth_raw >= 0, old_to_new[np.maximum(w1_truth_raw, 0)], -1)
    w1_truth_path = args.work_dir / "w1_truth_z.i64"
    w1_truth.tofile(w1_truth_path)
    w1_q_tags = q_spmat[3][: query_vecs.shape[0]].astype(np.int32)
    w1_clauses = [([int(t)], []) for t in w1_q_tags]
    w1_verify = lambda preds: verify_zero_dnf_violations(preds, z_base_words, None, [[c] for c in w1_clauses])
    run_pair("W1_1tag_c16", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words, w1_verify, len(query_vecs), 32, 16, 2.84)
    run_pair("W1_1tag_c24", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words, w1_verify, len(query_vecs), 64, 24, 2.84)

    # 2. W2_real: Real SIFT1M 2-AND (~1.4 tags/vec, 2000 queries, cap=24)
    w2r_dir = args.work_dir / "w2_real_2and"
    w2r_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(z_ds / "base.fbin", w2r_dir / "base.fbin") if not (w2r_dir / "base.fbin").exists() else None
    os.symlink(z_ds / "base.spmat", w2r_dir / "base.spmat") if not (w2r_dir / "base.spmat").exists() else None
    write_fbin(w2r_dir / "query.fbin", query_vecs[:n_q])
    rng_w2r = np.random.default_rng(77)
    w2r_pairs = np.array([rng_w2r.choice(top_tags, size=2, replace=False) for _ in range(n_q)], dtype=np.int32)
    w2r_q_indptr = np.arange(0, 2 * n_q + 1, 2, dtype=np.int64)
    write_spmat_csr(w2r_dir / "query.spmat", n_q, b_cols, w2r_q_indptr, w2r_pairs.reshape(-1))
    w2r_dnf = [[([int(p[0]), int(p[1])], [])] for p in w2r_pairs]
    w2r_truth, w2r_sel = compute_exact_dnf_truth(z_base_vecs, query_vecs[:n_q], z_base_words, None, w2r_dnf)
    w2r_truth.tofile(w2r_dir / "truth.i64")
    w2r_verify = lambda preds: verify_zero_dnf_violations(preds, z_base_words, None, w2r_dnf)
    run_pair("W2_real_2AND_c24", w2r_dir, query_vecs[:n_q], w2r_truth, w2r_dir / "truth.i64", z_base_words, w2r_verify, n_q, 64, 24, w2r_sel)

    # 3. W2_dense: Dense multi-tag 2-AND @ 0.50% (50 tags, p=0.07071 -> 3.54 tags/vec, where 12b Bloom is crowded!)
    w2d_dir = args.work_dir / "w2_dense_2and"
    w2d_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(z_ds / "base.fbin", w2d_dir / "base.fbin") if not (w2d_dir / "base.fbin").exists() else None
    write_fbin(w2d_dir / "query.fbin", query_vecs[:n_q])
    w2d_indptr, w2d_indices = make_bernoulli_spmat(b_rows, 50, float(np.sqrt(0.005)), seed=314)
    write_spmat_csr(w2d_dir / "base.spmat", b_rows, 50, w2d_indptr, w2d_indices)
    w2d_words = bench17.build_base_words_from_csr(b_rows, 50, w2d_indptr, w2d_indices)
    rng_w2d = np.random.default_rng(315)
    w2d_pairs = np.array([rng_w2d.choice(50, size=2, replace=False) for _ in range(n_q)], dtype=np.int32)
    write_spmat_csr(w2d_dir / "query.spmat", n_q, 50, np.arange(0, 2 * n_q + 1, 2, dtype=np.int64), w2d_pairs.reshape(-1))
    w2d_dnf = [[([int(p[0]), int(p[1])], [])] for p in w2d_pairs]
    w2d_truth, w2d_sel = compute_exact_dnf_truth(z_base_vecs, query_vecs[:n_q], w2d_words, None, w2d_dnf)
    w2d_truth.tofile(w2d_dir / "truth.i64")
    w2d_verify = lambda preds: verify_zero_dnf_violations(preds, w2d_words, None, w2d_dnf)
    run_pair("W2_dense_3.5tag_2AND_c24", w2d_dir, query_vecs[:n_q], w2d_truth, w2d_dir / "truth.i64", w2d_words, w2d_verify, n_q, 64, 24, w2d_sel)

    # 4. W4: 256-Attr Cross-Word 2-AND (4 tags/vec -> 12b Bloom saturated, 32b Bloom crisp!)
    w4_dir = args.work_dir / "w4_256attr"
    w4_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(z_ds / "base.fbin", w4_dir / "base.fbin") if not (w4_dir / "base.fbin").exists() else None
    write_fbin(w4_dir / "query.fbin", query_vecs[:n_q])
    rng256 = np.random.default_rng(256)
    a0 = rng256.integers(0, 10, size=b_rows, dtype=np.int32)
    a1 = rng256.integers(64, 128, size=b_rows, dtype=np.int32)
    a2 = rng256.integers(128, 138, size=b_rows, dtype=np.int32)
    a3 = rng256.integers(192, 256, size=b_rows, dtype=np.int32)
    w4_b_indices = np.stack([a0, a1, a2, a3], axis=1).reshape(-1)
    w4_b_indptr = np.arange(0, 4 * b_rows + 1, 4, dtype=np.int64)
    write_spmat_csr(w4_dir / "base.spmat", b_rows, 256, w4_b_indptr, w4_b_indices)
    w4_words = bench17.build_base_words_from_csr(b_rows, 256, w4_b_indptr, w4_b_indices)
    qa0 = rng256.integers(0, 10, size=n_q, dtype=np.int32)
    qa2 = rng256.integers(128, 138, size=n_q, dtype=np.int32)
    w4_q_indices = np.stack([qa0, qa2], axis=1).reshape(-1)
    write_spmat_csr(w4_dir / "query.spmat", n_q, 256, np.arange(0, 2 * n_q + 1, 2, dtype=np.int64), w4_q_indices)
    w4_dnf = [[([int(qa0[i]), int(qa2[i])], [])] for i in range(n_q)]
    w4_truth, w4_sel = compute_exact_dnf_truth(z_base_vecs, query_vecs[:n_q], w4_words, None, w4_dnf)
    w4_truth.tofile(w4_dir / "truth.i64")
    w4_verify = lambda preds: verify_zero_dnf_violations(preds, w4_words, None, w4_dnf)
    run_pair("W4_256attr_4tag_2AND_c24", w4_dir, query_vecs[:n_q], w4_truth, w4_dir / "truth.i64", w4_words, w4_verify, n_q, 64, 24, w4_sel)

    # 5. W6: Arbitrary DNF: (Tag A AND Tag B) OR (Tag C AND col0 in [lo, hi])
    w6_verify = lambda preds: verify_zero_dnf_violations(preds, z_base_words, base_num_col0, w6_queries_dnf)
    run_pair(
        "W6_DNF_2clause_hybrid_c24",
        w6_dir,
        query_vecs[:n_q],
        w6_truth,
        w6_dir / "truth.i64",
        z_base_words,
        w6_verify,
        n_q,
        64,
        24,
        w6_sel_pct,
        base_num_path=w6_base_num_path,
        query_dnf_path=w6_dnf_path,
    )

    out_json = args.work_dir / "edge64_dnf_results.json"
    out_json.write_text(json.dumps({"results": results}, indent=2))
    print(f"[20] Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
