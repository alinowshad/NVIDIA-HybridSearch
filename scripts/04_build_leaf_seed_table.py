#!/usr/bin/env python3
"""Hierarchical Leaf Seed Table Builder (256 coarse x 16 leaves x 50 tags = 800 KiB).

Builds the flat GPU lookup table `entry_ids_L16.u32` offline on CPU (no tree stored
on GPU). Each of the 256 coarse clusters is split into L=16 fine leaf sub-clusters
via 8-iteration K-means; each `(cluster, tag, leaf)` slot stores the matching-tag
vector closest to that leaf's centroid (or `0xFFFFFFFF` if empty).

Then optionally runs Arm B guided search (`search_b_corrected --seed-mode guided`)
to verify `B_L16` (and optionally `B_k512_L16` if `--b-order` is supplied).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from common_ordering import (
    DEFAULT_BINARY_B,
    MISSING_ID,
    NUM_COARSE_CLUSTERS,
    NUM_TAGS,
    add_common_cli_args,
    assign_nearest_centroids,
    evaluate_recall_at_10,
    fast_subcluster,
    read_fbin,
    read_spmat_csr,
    run_gpu_benchmark,
)


def build_leaf_seed_table(
    base_vecs: np.ndarray,
    base_tags_or_csr: Union[Tuple[np.ndarray, np.ndarray], np.ndarray],
    centroids: np.ndarray,
    assignments: np.ndarray,
    leaves_per_cluster: int = 16,
    n_iters: int = 8,
) -> np.ndarray:
    """Build flat uint32 table of shape [256, 50, leaves_per_cluster].

    `base_tags_or_csr` may be either `(b_off, b_ids)` CSR arrays (indexing ALL tags
    on multi-tag base vectors) or a 1D array of single tag IDs per base vector.
    """
    n_clusters = centroids.shape[0]
    table = np.full((n_clusters, NUM_TAGS, leaves_per_cluster), MISSING_ID, dtype=np.uint32)

    is_csr = isinstance(base_tags_or_csr, tuple)
    if is_csr:
        b_off, b_ids = base_tags_or_csr
        base_tags_1d = None
    else:
        b_off, b_ids = None, None
        base_tags_1d = np.asarray(base_tags_or_csr)

    order_c = np.argsort(assignments, kind="mergesort")
    sorted_c = assignments[order_c]
    splits = np.searchsorted(sorted_c, np.arange(n_clusters + 1))

    filled = 0
    for c in range(n_clusters):
        s, e = int(splits[c]), int(splits[c + 1])
        if e <= s:
            continue
        c_idx = order_c[s:e]
        c_vecs = base_vecs[c_idx]

        leaf_labels, leaf_centroids = fast_subcluster(
            c_vecs, n_sub=leaves_per_cluster, n_iters=n_iters, seed=1000 + c
        )
        # Squared L2 distance of each member to its assigned leaf centroid
        diffs = c_vecs - leaf_centroids[leaf_labels]
        dists = np.sum(diffs * diffs, axis=1, dtype=np.float32)

        for l in range(leaves_per_cluster):
            l_mask = leaf_labels == l
            if not np.any(l_mask):
                continue
            l_pos = np.flatnonzero(l_mask)
            # Sort members in leaf l by (dist, node_id) so first occurrence per tag is closest
            l_nodes = c_idx[l_pos]
            l_dists = dists[l_pos]
            ord_l = np.lexsort((l_nodes, l_dists))
            if is_csr:
                assert b_off is not None and b_ids is not None
                for idx in ord_l:
                    node = int(l_nodes[idx])
                    for t_val in b_ids[int(b_off[node]) : int(b_off[node + 1])]:
                        t = int(t_val)
                        if 0 <= t < NUM_TAGS and table[c, t, l] == MISSING_ID:
                            table[c, t, l] = np.uint32(node)
                            filled += 1
            else:
                assert base_tags_1d is not None
                l_tags = base_tags_1d[l_nodes]
                for idx in ord_l:
                    t = int(l_tags[idx])
                    if 0 <= t < NUM_TAGS and table[c, t, l] == MISSING_ID:
                        table[c, t, l] = np.uint32(l_nodes[idx])
                        filled += 1

    total_slots = n_clusters * NUM_TAGS * leaves_per_cluster
    print(
        f"[Leaf Table L={leaves_per_cluster}] Built {table.nbytes / 1024:.1f} KiB table | "
        f"Non-empty fill rate: {100.0 * filled / total_slots:.2f}% ({filled}/{total_slots})"
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_cli_args(parser)
    parser.set_defaults(binary=Path(DEFAULT_BINARY_B))
    parser.add_argument("--leaves", type=int, default=16, choices=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--out-table", type=Path, default=None)
    parser.add_argument("--b-order", type=Path, default=None, help="Optional b_order.npy if dataset is permuted")
    parser.add_argument("--q-order", type=Path, default=None, help="Optional q_order.npy if queries are permuted")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base_vecs = read_fbin(args.dataset / "base.fbin")
    _, _, b_off, b_ids, _ = read_spmat_csr(args.dataset / "base.spmat")
    centroids = np.fromfile(args.centroids, dtype="<f4").reshape(NUM_COARSE_CLUSTERS, base_vecs.shape[1])

    if args.b_order is None and args.partitions.is_file():
        assignments = np.fromfile(args.partitions, dtype="<u4").astype(np.int32)
    else:
        assignments = assign_nearest_centroids(base_vecs, centroids)

    table = build_leaf_seed_table(
        base_vecs, (b_off, b_ids), centroids, assignments, leaves_per_cluster=args.leaves
    )
    out_path = args.out_table or (args.work_dir / f"entry_ids_L{args.leaves}.u32")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.tofile(out_path)
    print(f"[Leaf Table] Saved to {out_path} in {time.perf_counter() - t0:.2f}s")

    if args.prepare_only:
        return

    b_order: Optional[np.ndarray] = np.load(args.b_order) if args.b_order is not None else None
    q_order: Optional[np.ndarray] = np.load(args.q_order) if args.q_order is not None else None

    res = run_gpu_benchmark(
        binary=args.binary,
        build_manifest=args.build_manifest,
        dataset_dir=args.dataset,
        index_path=args.index,
        truth_path=args.truth,
        output_dir=args.work_dir / f"gpu_out_B_L{args.leaves}",
        run_name=f"guided_B_L{args.leaves}",
        arm="B",
        seed_mode="guided",
        centroids_path=args.centroids,
        entry_ids_path=out_path,
        queries=args.queries,
        cap=args.cap,
        search_width=args.search_width,
        emit_cap=args.emit_cap,
        warmup=args.warmup,
        repetitions=args.repetitions,
    )
    query_vecs = read_fbin(args.dataset / "query.fbin", max_rows=args.queries)
    truth_ids = np.fromfile(args.truth, dtype="<i8").reshape(-1, 10)
    # If dataset was permuted, reconstruct original order for recall evaluation
    base_orig = base_vecs[np.argsort(b_order)] if b_order is not None else base_vecs
    q_orig = query_vecs[np.argsort(q_order)] if q_order is not None else query_vecs
    recall = evaluate_recall_at_10(
        res["pred_ids"], base_orig, q_orig, truth_ids, b_order=b_order, q_order=q_order
    )
    print(
        f"[Guided B_L{args.leaves}] Caller QPS: {res['caller_qps']:,.0f} | "
        f"Resident QPS: {res['resident_qps']:,.0f} | "
        f"Latency: {res['caller_ms']:.2f} ms | "
        f"Recall@10: {recall:.3f}% | Mean Iters: {res['mean_iters']:.2f}"
    )


if __name__ == "__main__":
    main()
