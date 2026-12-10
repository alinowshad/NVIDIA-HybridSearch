#!/usr/bin/env python3
"""
Benchmark & verification suite for the Generic Multi-Attribute Predicate Engine.

Evaluates 5 general workloads on the single unified unfiltered 128 MB CAGRA graph
under strict unsorted query execution (--strict-unsorted-queries 1, no query sorting):
  W1: SIFT1M 1-Tag Equality (50 attrs) - head-to-head: legacy vs generic+entry_ids vs generic+cluster_offsets
  W2: SIFT1M 2-AND (Tag A AND Tag B, 50 attrs)
  W3: SIFT1M 3-AND (Tag A AND Tag B AND Tag C, 50 attrs)
  W4: 256-Attribute Multi-Word 2-AND (4 x 64-bit planes, cross-word AND)
  W5: Mixed Categorical AND + Numeric Range (Tag A AND col0 in [lo, hi])

Asserts 0 filter violations on every single returned ID across all workloads.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common_ordering import (
    DEFAULT_CENTROIDS_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_INDEX_PATH,
    DEFAULT_TRUTH_PATH,
    TOPK,
    assign_nearest_centroids,
    compute_cluster_order_rank,
    evaluate_recall_at_10,
    materialize_benchmark_workspace,
    permute_spmat,
    read_fbin,
    read_spmat_csr,
    run_gpu_benchmark,
    write_fbin,
    write_spmat_csr,
)
from test_generic_predicates import write_base_num_attrs, write_query_ranges

K_CLUSTERS = 256


def build_cluster_centroid_dist_perm(
    base_vecs: np.ndarray, centroids: np.ndarray, cluster_ids: np.ndarray
) -> np.ndarray:
    """Order vectors contiguously by cluster ID, sorted closest-to-centroid first inside each cluster.
    100% predicate-agnostic (uses only vectors and centroids, zero tag knowledge).
    """
    n_base = base_vecs.shape[0]
    order_parts: List[np.ndarray] = []
    for c in range(K_CLUSTERS):
        members = np.flatnonzero(cluster_ids == c)
        if len(members) == 0:
            continue
        if len(members) > 1:
            diff = base_vecs[members] - centroids[c]
            dists = np.sum(diff * diff, axis=1)
            members = members[np.argsort(dists, kind="mergesort")]
        order_parts.append(members)
    perm = np.concatenate(order_parts).astype(np.int64)
    assert len(perm) == n_base
    return perm


def build_entry_ids_L16(
    base_vecs: np.ndarray,
    base_indptr: np.ndarray,
    base_indices: np.ndarray,
    centroids: np.ndarray,
    cluster_ids: np.ndarray,
    n_tags: int = 50,
    leaves: int = 16,
) -> np.ndarray:
    """Legacy 256 x 50 x 16 single-tag leaf seed table (for W1 legacy comparison only)."""
    table = np.full((K_CLUSTERS, n_tags, leaves), 0xFFFFFFFF, dtype=np.uint32)
    for c in range(K_CLUSTERS):
        members = np.flatnonzero(cluster_ids == c)
        if len(members) == 0:
            continue
        dists = np.sum((base_vecs[members] - centroids[c]) ** 2, axis=1)
        order = members[np.argsort(dists, kind="mergesort")]
        counts = np.zeros(n_tags, dtype=np.int32)
        filled = 0
        for nid in order:
            s, e = int(base_indptr[nid]), int(base_indptr[nid + 1])
            for t in base_indices[s:e]:
                ti = int(t)
                if ti < n_tags and counts[ti] < leaves:
                    table[c, ti, counts[ti]] = np.uint32(nid)
                    counts[ti] += 1
                    if counts[ti] == leaves:
                        filled += 1
            if filled == n_tags:
                break
    return table


def compute_exact_truth_chunked(
    base_vecs: np.ndarray,
    query_vecs: np.ndarray,
    base_attr_words: np.ndarray,
    query_cat_clauses: List[List[Tuple[int, int]]],
    base_num_attrs: Optional[np.ndarray] = None,
    query_ranges: Optional[List[List[Tuple[int, float, float]]]] = None,
    topk: int = TOPK,
    label: str = "",
) -> np.ndarray:
    """Compute exact L2 top-k ground truth using fast BLAS shortlist + float64 refinement."""
    n_q = query_vecs.shape[0]
    truth = np.full((n_q, topk), -1, dtype=np.int64)
    base_f32 = np.ascontiguousarray(base_vecs, dtype=np.float32)
    base_norm2 = np.sum(base_f32 * base_f32, axis=1)
    shortlist_k = max(topk * 8, 64)

    for q in range(n_q):
        mask = np.ones(base_f32.shape[0], dtype=bool)
        for w_idx, req_mask in query_cat_clauses[q]:
            mask &= (base_attr_words[w_idx] & np.uint64(req_mask)) == np.uint64(req_mask)
        if base_num_attrs is not None and query_ranges is not None:
            for col_idx, lo, hi in query_ranges[q]:
                col = base_num_attrs[col_idx]
                mask &= (col >= lo) & (col <= hi)
        elig = np.flatnonzero(mask)
        if len(elig) == 0:
            continue
        qv = query_vecs[q].astype(np.float32)
        # Fast float32 BLAS dot product: ||b - q||^2 = ||b||^2 + ||q||^2 - 2 (b . q)
        approx_d = base_norm2[elig] - 2.0 * (base_f32[elig] @ qv)
        if len(elig) > shortlist_k:
            cand_idx = np.argpartition(approx_d, shortlist_k - 1)[:shortlist_k]
            cand_ids = elig[cand_idx]
        else:
            cand_ids = elig
        # Exact float64 squared L2 refinement on shortlist
        diff = base_f32[cand_ids].astype(np.float64) - qv.astype(np.float64)
        exact_d = np.sum(diff * diff, axis=1)
        k_take = min(topk, len(cand_ids))
        sub_order = np.lexsort((cand_ids, exact_d))[:k_take]
        truth[q, :k_take] = cand_ids[sub_order]
    if label:
        print(f"[17] Computed exact ground truth for {label} ({n_q} queries)", flush=True)
    return truth


def verify_zero_filter_violations(
    pred_ids: np.ndarray,
    base_attr_words: np.ndarray,
    query_cat_clauses: List[List[Tuple[int, int]]],
    base_num_attrs: Optional[np.ndarray] = None,
    query_ranges: Optional[List[List[Tuple[int, float, float]]]] = None,
) -> Tuple[int, int]:
    """Return (n_violations, n_valid_returned) across all returned IDs."""
    n_base = base_attr_words.shape[1]
    violations = 0
    valid_returned = 0
    for q in range(pred_ids.shape[0]):
        clauses = query_cat_clauses[q]
        rngs = query_ranges[q] if query_ranges is not None else []
        for raw_id in pred_ids[q]:
            nid = int(raw_id)
            if nid in (0xFFFFFFFF, 0x7FFFFFFF):
                continue
            if nid >= n_base:
                violations += 1
                continue
            ok = True
            for w_idx, req_mask in clauses:
                if (int(base_attr_words[w_idx, nid]) & req_mask) != req_mask:
                    ok = False
                    break
            if ok and base_num_attrs is not None:
                for col_idx, lo, hi in rngs:
                    v = float(base_num_attrs[col_idx, nid])
                    if not (lo <= v <= hi):
                        ok = False
                        break
            if ok:
                valid_returned += 1
            else:
                violations += 1
    return violations, valid_returned


def build_base_words_from_csr(nrow: int, ncol: int, indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    n_words = max(1, (ncol + 63) // 64)
    words = np.zeros((n_words, nrow), dtype=np.uint64)
    rows = np.repeat(np.arange(nrow, dtype=np.int64), np.diff(indptr))
    for w in range(n_words):
        lo_a = w * 64
        hi_a = lo_a + 64
        sel = (indices >= lo_a) & (indices < hi_a)
        if np.any(sel):
            r_sel = rows[sel]
            b_sel = (indices[sel] - lo_a).astype(np.uint64)
            np.bitwise_or.at(words[w], r_sel, np.uint64(1) << b_sel)
    return words


def csr_rows_to_clauses(indptr: np.ndarray, indices: np.ndarray, n_q: int) -> List[List[Tuple[int, int]]]:
    out: List[List[Tuple[int, int]]] = []
    for q in range(n_q):
        by_w: Dict[int, int] = {}
        for a in indices[int(indptr[q]):int(indptr[q + 1])]:
            ai = int(a)
            w = ai >> 6
            by_w[w] = by_w.get(w, 0) | (1 << (ai & 63))
        out.append(sorted(by_w.items()))
    return out


def make_multi_and_queries_from_base(
    base_words_w0: np.ndarray,
    n_queries: int,
    k_and: int,
    min_support: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Sample k_and-tag conjunctions with guaranteed support >= min_support."""
    rng = np.random.default_rng(seed)
    n_base = len(base_words_w0)
    tag_masks = [(base_words_w0 & (np.uint64(1) << np.uint64(t))) != 0 for t in range(50)]
    popcounts = np.zeros(n_base, dtype=np.int32)
    for t in range(50):
        popcounts += tag_masks[t].astype(np.int32)
    rich_ids = np.flatnonzero(popcounts >= k_and)
    valid_combos: List[Tuple[Tuple[int, ...], int]] = []
    seen = set()
    for _ in range(5000):
        if len(valid_combos) >= 200:
            break
        nid = int(rng.choice(rich_ids))
        m = int(base_words_w0[nid])
        tags = [t for t in range(50) if (m >> t) & 1]
        combo = tuple(sorted(int(x) for x in rng.choice(tags, size=k_and, replace=False)))
        if combo in seen:
            continue
        seen.add(combo)
        req = np.uint64(0)
        for t in combo:
            req |= np.uint64(1) << np.uint64(t)
        sup = int(np.count_nonzero((base_words_w0 & req) == req))
        if sup >= min_support:
            valid_combos.append((combo, sup))
    if not valid_combos:
        raise RuntimeError(f"No {k_and}-AND combinations found with support >= {min_support}")

    indptr = np.zeros(n_queries + 1, dtype=np.int64)
    indices_list: List[int] = []
    sups = []
    for q in range(n_queries):
        combo, sup = valid_combos[int(rng.integers(0, len(valid_combos)))]
        indices_list.extend(combo)
        indptr[q + 1] = len(indices_list)
        sups.append(sup)
    mean_sel = float(np.mean(sups)) / float(n_base)
    return indptr, np.array(indices_list, dtype=np.int32), mean_sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary-b", type=Path, required=True)
    ap.add_argument("--build-manifest", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--sift-dir", type=Path, default=Path(DEFAULT_DATASET_DIR))
    ap.add_argument("--graph", type=Path, default=Path(DEFAULT_INDEX_PATH))
    ap.add_argument("--centroids", type=Path, default=Path(DEFAULT_CENTROIDS_PATH))
    ap.add_argument("--truth", type=Path, default=Path(DEFAULT_TRUTH_PATH))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repetitions", type=int, default=5)
    ap.add_argument("--sanitizer-smoke", action="store_true", help="Only prepare a small W5 smoke dir")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    print(f"[17] Loading SIFT1M + centroids into {args.work_dir}...", flush=True)
    base_vecs = read_fbin(args.sift_dir / "base.fbin")
    query_vecs = read_fbin(args.sift_dir / "query.fbin")
    centroids = np.fromfile(args.centroids, dtype="<f4").reshape(K_CLUSTERS, base_vecs.shape[1])
    b_spmat = read_spmat_csr(args.sift_dir / "base.spmat")
    q_spmat = read_spmat_csr(args.sift_dir / "query.spmat")
    q_nrow, q_ncol, q_indptr, q_indices, _ = q_spmat

    # Build predicate-agnostic centroid-distance-ordered base layout + cluster_offsets (1 KB, zero tags!)
    z_root = args.work_dir / "centroid_ordered_base"
    z_ds = z_root / "dataset"
    z_graph = z_root / "cagra_index.bin"
    z_offsets = z_root / "cluster_offsets.u32"
    z_entry_ids = z_root / "entry_ids_L16.u32"
    w1_truth_path = z_root / "truth_w1.i64"

    if not z_offsets.is_file():
        print("[17] Computing cluster assignments & centroid-distance base permutation...", flush=True)
        cluster_ids = assign_nearest_centroids(base_vecs, centroids)
        b_order = build_cluster_centroid_dist_perm(base_vecs, centroids, cluster_ids)
        old_to_new = np.empty_like(b_order)
        old_to_new[b_order] = np.arange(len(b_order), dtype=b_order.dtype)

        z_base_vecs = base_vecs[b_order]
        b_rows, b_cols, b_off, b_ids, b_vals = b_spmat
        zb_indptr, zb_indices, zb_vals = permute_spmat(b_rows, b_cols, b_off, b_ids, b_order, b_vals)
        z_b_spmat = (b_rows, b_cols, zb_indptr, zb_indices, zb_vals)
        materialize_benchmark_workspace(
            work_dir=z_root,
            base_vecs=z_base_vecs,
            base_spmat=z_b_spmat,
            query_vecs=query_vecs,
            query_spmat=q_spmat,
            src_index=args.graph,
            b_order=b_order,
            old_to_new=old_to_new,
        )
        reordered_cids = cluster_ids[b_order]
        counts = np.bincount(reordered_cids, minlength=K_CLUSTERS).astype(np.uint32)
        offsets = np.zeros(K_CLUSTERS + 1, dtype=np.uint32)
        np.cumsum(counts, out=offsets[1:])
        assert int(offsets[-1]) == base_vecs.shape[0]
        offsets.tofile(z_offsets)

        # Remap W1 1-tag ground truth to reordered base IDs
        truth_raw = np.fromfile(args.truth, dtype="<i8").reshape(q_nrow, TOPK)
        truth_remapped = np.where(truth_raw >= 0, old_to_new[np.clip(truth_raw, 0, len(old_to_new) - 1)], -1).astype("<i8")
        truth_remapped.tofile(w1_truth_path)

        # Legacy entry_ids_L16 for W1 head-to-head comparison
        entry_ids = build_entry_ids_L16(z_base_vecs, zb_indptr, zb_indices, centroids, reordered_cids)
        entry_ids.tofile(z_entry_ids)
    else:
        z_base_vecs = read_fbin(z_ds / "base.fbin")
        _, _, zb_indptr, zb_indices, _ = read_spmat_csr(z_ds / "base.spmat")

    z_base_words_50 = build_base_words_from_csr(z_base_vecs.shape[0], 50, zb_indptr, zb_indices)
    w1_truth = np.fromfile(w1_truth_path, dtype="<i8").reshape(q_nrow, TOPK)

    # Prepare W5 numeric attributes (also used for --sanitizer-smoke)
    w5_dir = args.work_dir / "w5_mixed_cat_range"
    w5_dir.mkdir(parents=True, exist_ok=True)
    rng_num = np.random.default_rng(2026)
    base_num_soa = np.vstack([
        rng_num.uniform(0.0, 100.0, size=z_base_vecs.shape[0]).astype(np.float32),
        rng_num.uniform(0.0, 1.0, size=z_base_vecs.shape[0]).astype(np.float32),
    ])
    w5_n_q = 256 if args.sanitizer_smoke else 2000
    w5_q_vecs = query_vecs[:w5_n_q]
    write_fbin(w5_dir / "query.fbin", w5_q_vecs)
    for fname in ("base.fbin", "base.spmat"):
        dst = w5_dir / fname
        if not dst.exists():
            os.symlink(z_ds / fname, dst)
    if args.sanitizer_smoke:
        w5_q_indptr, w5_q_indices, _ = make_multi_and_queries_from_base(z_base_words_50[0], w5_n_q, 2, 200, seed=77)
    else:
        w5_q_indptr = q_indptr[:w5_n_q + 1]
        w5_q_indices = q_indices[:int(w5_q_indptr[-1])]
    write_spmat_csr(w5_dir / "query.spmat", w5_n_q, 50, w5_q_indptr, w5_q_indices)
    write_base_num_attrs(w5_dir / "base_num.bin", base_num_soa)
    lo0 = rng_num.uniform(0.0, 75.0, size=(w5_n_q, 1)).astype(np.float32)
    hi0 = lo0 + np.float32(25.0)
    col0 = np.zeros((w5_n_q, 1), dtype=np.uint32)
    write_query_ranges(w5_dir / "query_ranges.bin", col0, lo0, hi0)

    w5_cat_clauses = csr_rows_to_clauses(w5_q_indptr, w5_q_indices, w5_n_q)
    w5_rng_clauses = [[(0, float(lo0[q, 0]), float(hi0[q, 0]))] for q in range(w5_n_q)]
    w5_truth = compute_exact_truth_chunked(
        z_base_vecs, w5_q_vecs, z_base_words_50, w5_cat_clauses, base_num_soa, w5_rng_clauses
    )
    w5_truth.tofile(w5_dir / "truth.i64")

    if args.sanitizer_smoke:
        print(f"[17] Sanitizer smoke dataset ready at {w5_dir}", flush=True)
        return

    results: List[Dict[str, Any]] = []

    def eval_and_record(
        label: str,
        dataset_dir: Path,
        q_vecs_arr: np.ndarray,
        truth_arr: np.ndarray,
        truth_path: Path,
        base_words: np.ndarray,
        q_clauses: List[List[Tuple[int, int]]],
        n_q: int,
        filter_mode: str,
        use_cluster_offsets: bool,
        base_num_arr: Optional[np.ndarray] = None,
        q_rng_clauses: Optional[List[List[Tuple[int, float, float]]]] = None,
        base_num_path: Optional[Path] = None,
        q_rng_path: Optional[Path] = None,
        itopk: int = 32,
        cap: int = 16,
        search_width: int = 4,
        emit_cap: int = 64,
        selectivity_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        out_dir = args.work_dir / f"run_{label}"
        res = run_gpu_benchmark(
            binary=args.binary_b,
            build_manifest=args.build_manifest,
            dataset_dir=dataset_dir,
            index_path=z_graph,
            truth_path=truth_path,
            output_dir=out_dir,
            run_name=label,
            arm="B",
            seed_mode="guided",
            centroids_path=args.centroids,
            entry_ids_path=None if use_cluster_offsets else z_entry_ids,
            cluster_offsets_path=z_offsets if use_cluster_offsets else None,
            base_num_attrs_path=base_num_path,
            query_ranges_path=q_rng_path,
            filter_mode=filter_mode,
            cat_mode="and",
            queries=n_q,
            itopk=itopk,
            seed_pickup=32,
            cap=cap,
            search_width=search_width,
            emit_cap=emit_cap,
            hash_bitlen=12,
            warmup=args.warmup,
            repetitions=args.repetitions,
            online_query_schedule=0,
            strict_unsorted_queries=1,
        )
        manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cfg = next(
            (v for v in manifest.values() if isinstance(v, dict) and "strict_unsorted_queries" in v),
            manifest,
        )
        assert cfg["strict_unsorted_queries"] == 1
        assert cfg["sorted_qids_ptr_null"] is True
        recall_pct = evaluate_recall_at_10(res["pred_ids"], z_base_vecs, q_vecs_arr, truth_arr)
        violations, valid_ret = verify_zero_filter_violations(
            res["pred_ids"], base_words, q_clauses, base_num_arr, q_rng_clauses
        )
        row = {
            "label": label,
            "filter_mode": filter_mode,
            "seed_gather": "cluster_offsets" if use_cluster_offsets else "entry_ids_L16",
            "queries": n_q,
            "selectivity_pct": selectivity_pct,
            "itopk": itopk,
            "cap": cap,
            "caller_qps": res["caller_qps"],
            "resident_qps": res["resident_qps"],
            "resident_ms": res["resident_ms"],
            "recall_at_10_pct": recall_pct,
            "mean_iters": res["mean_iters"],
            "filter_violations": violations,
            "valid_returned": valid_ret,
        }
        results.append(row)
        print(
            f"[RESULT] {label:32s} | QPS={res['resident_qps']:9,.0f} (caller {res['caller_qps']:9,.0f}) | "
            f"R@10={recall_pct:6.3f}% | iters={res['mean_iters']:4.1f} | violations={violations}",
            flush=True,
        )
        assert violations == 0, f"FILTER VIOLATION in {label}: {violations} invalid IDs returned!"
        return row

    # --- W1: SIFT1M 1-Tag Equality (50 attrs, 10,000 raw unsorted queries) ---
    w1_clauses = csr_rows_to_clauses(q_indptr, q_indices, q_nrow)
    eval_and_record("W1_1tag_legacy_entryids", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words_50, w1_clauses, q_nrow, "legacy", False, itopk=32, cap=16, selectivity_pct=5.0)
    eval_and_record("W1_1tag_generic_entryids", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words_50, w1_clauses, q_nrow, "generic", False, itopk=32, cap=16, selectivity_pct=5.0)
    eval_and_record("W1_1tag_generic_clusterscan", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words_50, w1_clauses, q_nrow, "generic", True, itopk=32, cap=16, selectivity_pct=5.0)
    eval_and_record("W1_1tag_generic_clusterscan_c24", z_ds, query_vecs, w1_truth, w1_truth_path, z_base_words_50, w1_clauses, q_nrow, "generic", True, itopk=64, cap=24, selectivity_pct=5.0)

    # --- W2: SIFT1M 2-AND (Tag A AND Tag B, 2,000 raw unsorted queries) ---
    w2_dir = args.work_dir / "w2_2and"
    w2_dir.mkdir(parents=True, exist_ok=True)
    w2_n_q = 2000
    for fname in ("base.fbin", "base.spmat"):
        if not (w2_dir / fname).exists():
            os.symlink(z_ds / fname, w2_dir / fname)
    write_fbin(w2_dir / "query.fbin", query_vecs[:w2_n_q])
    w2_q_indptr, w2_q_indices, w2_sel = make_multi_and_queries_from_base(z_base_words_50[0], w2_n_q, 2, 500, seed=102)
    write_spmat_csr(w2_dir / "query.spmat", w2_n_q, 50, w2_q_indptr, w2_q_indices)
    w2_clauses = csr_rows_to_clauses(w2_q_indptr, w2_q_indices, w2_n_q)
    w2_truth = compute_exact_truth_chunked(z_base_vecs, query_vecs[:w2_n_q], z_base_words_50, w2_clauses)
    w2_truth.tofile(w2_dir / "truth.i64")
    eval_and_record("W2_2AND_generic_c16", w2_dir, query_vecs[:w2_n_q], w2_truth, w2_dir / "truth.i64", z_base_words_50, w2_clauses, w2_n_q, "generic", True, itopk=32, cap=16, selectivity_pct=w2_sel * 100.0)
    eval_and_record("W2_2AND_generic_c24", w2_dir, query_vecs[:w2_n_q], w2_truth, w2_dir / "truth.i64", z_base_words_50, w2_clauses, w2_n_q, "generic", True, itopk=64, cap=24, selectivity_pct=w2_sel * 100.0)
    eval_and_record("W2_2AND_generic_c32", w2_dir, query_vecs[:w2_n_q], w2_truth, w2_dir / "truth.i64", z_base_words_50, w2_clauses, w2_n_q, "generic", True, itopk=64, cap=32, selectivity_pct=w2_sel * 100.0)

    # --- W3: SIFT1M 3-AND (Tag A AND Tag B AND Tag C, 1,000 raw unsorted queries) ---
    w3_dir = args.work_dir / "w3_3and"
    w3_dir.mkdir(parents=True, exist_ok=True)
    w3_n_q = 1000
    for fname in ("base.fbin", "base.spmat"):
        if not (w3_dir / fname).exists():
            os.symlink(z_ds / fname, w3_dir / fname)
    write_fbin(w3_dir / "query.fbin", query_vecs[:w3_n_q])
    w3_q_indptr, w3_q_indices, w3_sel = make_multi_and_queries_from_base(z_base_words_50[0], w3_n_q, 3, 100, seed=103)
    write_spmat_csr(w3_dir / "query.spmat", w3_n_q, 50, w3_q_indptr, w3_q_indices)
    w3_clauses = csr_rows_to_clauses(w3_q_indptr, w3_q_indices, w3_n_q)
    w3_truth = compute_exact_truth_chunked(z_base_vecs, query_vecs[:w3_n_q], z_base_words_50, w3_clauses)
    w3_truth.tofile(w3_dir / "truth.i64")
    eval_and_record("W3_3AND_generic_c24", w3_dir, query_vecs[:w3_n_q], w3_truth, w3_dir / "truth.i64", z_base_words_50, w3_clauses, w3_n_q, "generic", True, itopk=64, cap=24, selectivity_pct=w3_sel * 100.0)
    eval_and_record("W3_3AND_generic_c32", w3_dir, query_vecs[:w3_n_q], w3_truth, w3_dir / "truth.i64", z_base_words_50, w3_clauses, w3_n_q, "generic", True, itopk=64, cap=32, selectivity_pct=w3_sel * 100.0)

    # --- W4: 256-Attribute Multi-Word Cross-Plane 2-AND (4 x 64-bit words!) ---
    w4_dir = args.work_dir / "w4_256attr_multiword"
    w4_dir.mkdir(parents=True, exist_ok=True)
    w4_n_q = 2000
    if not (w4_dir / "base.fbin").exists():
        os.symlink(z_ds / "base.fbin", w4_dir / "base.fbin")
    write_fbin(w4_dir / "query.fbin", query_vecs[:w4_n_q])
    rng256 = np.random.default_rng(256)
    a0 = rng256.integers(0, 10, size=z_base_vecs.shape[0], dtype=np.int32)
    a2 = rng256.integers(128, 138, size=z_base_vecs.shape[0], dtype=np.int32)
    a3 = rng256.integers(192, 256, size=z_base_vecs.shape[0], dtype=np.int32)
    w4_b_indptr = np.arange(0, (z_base_vecs.shape[0] + 1) * 3, 3, dtype=np.int64)
    w4_b_indices = np.empty(z_base_vecs.shape[0] * 3, dtype=np.int32)
    w4_b_indices[0::3] = a0
    w4_b_indices[1::3] = a2
    w4_b_indices[2::3] = a3
    write_spmat_csr(w4_dir / "base.spmat", z_base_vecs.shape[0], 256, w4_b_indptr, w4_b_indices)
    w4_base_words = build_base_words_from_csr(z_base_vecs.shape[0], 256, w4_b_indptr, w4_b_indices)

    qa0 = rng256.integers(0, 10, size=w4_n_q, dtype=np.int32)
    qa2 = rng256.integers(128, 138, size=w4_n_q, dtype=np.int32)
    w4_q_indptr = np.arange(0, (w4_n_q + 1) * 2, 2, dtype=np.int64)
    w4_q_indices = np.empty(w4_n_q * 2, dtype=np.int32)
    w4_q_indices[0::2] = qa0
    w4_q_indices[1::2] = qa2
    write_spmat_csr(w4_dir / "query.spmat", w4_n_q, 256, w4_q_indptr, w4_q_indices)
    w4_clauses = csr_rows_to_clauses(w4_q_indptr, w4_q_indices, w4_n_q)
    w4_truth = compute_exact_truth_chunked(z_base_vecs, query_vecs[:w4_n_q], w4_base_words, w4_clauses)
    w4_truth.tofile(w4_dir / "truth.i64")
    eval_and_record("W4_256attr_crossword_2AND_c16", w4_dir, query_vecs[:w4_n_q], w4_truth, w4_dir / "truth.i64", w4_base_words, w4_clauses, w4_n_q, "generic", True, itopk=32, cap=16, selectivity_pct=1.0)
    eval_and_record("W4_256attr_crossword_2AND_c24", w4_dir, query_vecs[:w4_n_q], w4_truth, w4_dir / "truth.i64", w4_base_words, w4_clauses, w4_n_q, "generic", True, itopk=64, cap=24, selectivity_pct=1.0)

    # --- W5: Mixed Categorical AND + Numeric Range (Tag A AND col0 in [lo, hi]) ---
    eval_and_record(
        "W5_mixed_cat_range_c16", w5_dir, w5_q_vecs, w5_truth, w5_dir / "truth.i64",
        z_base_words_50, w5_cat_clauses, w5_n_q, "generic", True,
        base_num_arr=base_num_soa, q_rng_clauses=w5_rng_clauses,
        base_num_path=w5_dir / "base_num.bin", q_rng_path=w5_dir / "query_ranges.bin",
        itopk=32, cap=16, selectivity_pct=1.25,
    )
    eval_and_record(
        "W5_mixed_cat_range_c24", w5_dir, w5_q_vecs, w5_truth, w5_dir / "truth.i64",
        z_base_words_50, w5_cat_clauses, w5_n_q, "generic", True,
        base_num_arr=base_num_soa, q_rng_clauses=w5_rng_clauses,
        base_num_path=w5_dir / "base_num.bin", q_rng_path=w5_dir / "query_ranges.bin",
        itopk=64, cap=24, selectivity_pct=1.25,
    )

    out_json = args.work_dir / "generic_predicate_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[17] Saved all results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
