#!/usr/bin/env python3
"""End-to-end dataset & index preparation from a raw SIFT download (.fvecs or .fbin).

Steps performed:
  1. Ensures `dataset/base.fbin` and `dataset/query.fbin` exist (converting from `.fvecs`
     in `--raw-sift-dir` if needed).
  2. Ensures `dataset/base.spmat` and `dataset/query.spmat` exist (generating deterministic
     single-tag CSR files across `--num-tags` tags if missing).
  3. Fits K-means (`K = --n-coarse`, default 256) on `base.fbin` and writes
     `artifacts/centroids.f32` and `artifacts/assignments.u32`.
  4. Computes exact float64 filtered Top-10 ground truth (`artifacts/tag_only_prefix_truth.i64`),
     padding with `-1` if a tag has `< 10` matching base vectors.
  5. Builds `artifacts/cagra_index.bin` using `build/build_cagra_index` on GPU when available
     and not `--cpu-graph`, or via a NumPy k-NN + 2-hop diversification fallback otherwise.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from common_ordering import (
    DEFAULT_BUILD_DIR,
    DEFAULT_DATASET_DIR,
    MISSING_ID,
    NUM_COARSE_CLUSTERS,
    NUM_TAGS,
    TOPK,
    build_flat_k512_clusters,
    extract_first_tags,
    read_fbin,
    read_fvecs,
    read_spmat_csr,
    write_cagra_v6_index,
    write_fbin,
    write_spmat_csr,
)


def _find_vector_file(dirs: List[Optional[Path]], candidates: Tuple[str, ...]) -> Optional[Path]:
    for d in dirs:
        if d is None:
            continue
        for name in candidates:
            p = d / name
            if p.is_file():
                return p
    return None


def ensure_fbin_pair(
    dataset_dir: Path,
    raw_sift_dir: Optional[Path] = None,
    max_base: int = 0,
    max_queries: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure `dataset_dir/base.fbin` and `dataset_dir/query.fbin` exist and return both arrays."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    base_fbin = dataset_dir / "base.fbin"
    query_fbin = dataset_dir / "query.fbin"

    if base_fbin.is_file():
        base_vecs = read_fbin(base_fbin, max_rows=max_base)
    else:
        src = _find_vector_file(
            [raw_sift_dir, dataset_dir],
            ("base.fbin", "sift_base.fvecs", "base.fvecs"),
        )
        if src is None:
            raise FileNotFoundError(
                f"Could not find base.fbin or sift_base.fvecs in {raw_sift_dir or dataset_dir}"
            )
        if src.suffix == ".fbin":
            base_vecs = read_fbin(src, max_rows=max_base)
            if max_base <= 0:
                shutil.copy2(src, base_fbin)
            else:
                write_fbin(base_fbin, base_vecs)
        else:
            base_vecs = read_fvecs(src, max_rows=max_base)
            write_fbin(base_fbin, base_vecs)

    if query_fbin.is_file():
        query_vecs = read_fbin(query_fbin, max_rows=max_queries)
    else:
        src = _find_vector_file(
            [raw_sift_dir, dataset_dir],
            ("query.fbin", "sift_query.fvecs", "query.fvecs"),
        )
        if src is None:
            raise FileNotFoundError(
                f"Could not find query.fbin or sift_query.fvecs in {raw_sift_dir or dataset_dir}"
            )
        if src.suffix == ".fbin":
            query_vecs = read_fbin(src, max_rows=max_queries)
            if max_queries <= 0:
                shutil.copy2(src, query_fbin)
            else:
                write_fbin(query_fbin, query_vecs)
        else:
            query_vecs = read_fvecs(src, max_rows=max_queries)
            write_fbin(query_fbin, query_vecs)

    return base_vecs, query_vecs


def ensure_spmat_pair(
    dataset_dir: Path,
    n_base: int,
    n_queries: int,
    num_tags: int = NUM_TAGS,
    seed: int = 42,
    raw_sift_dir: Optional[Path] = None,
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Ensure `base.spmat` and `query.spmat` exist; copy from raw_sift_dir or generate if absent.

    Returns:
      ((b_off, b_ids), query_tags)
    """
    if num_tags <= 0:
        raise ValueError(f"num_tags must be positive, got {num_tags}")
    rng = np.random.default_rng(seed)

    base_spmat = dataset_dir / "base.spmat"
    if not base_spmat.is_file():
        if raw_sift_dir is not None and (raw_sift_dir / "base.spmat").is_file():
            r_rows, r_cols, r_off, r_ids, r_vals = read_spmat_csr(raw_sift_dir / "base.spmat")
            if r_rows == n_base:
                shutil.copy2(raw_sift_dir / "base.spmat", base_spmat)
            elif r_rows > n_base:
                sub_off = r_off[: n_base + 1].copy()
                sub_ids = r_ids[: int(sub_off[-1])].copy()
                sub_vals = r_vals[: int(sub_off[-1])].copy() if r_vals is not None else None
                write_spmat_csr(base_spmat, n_base, r_cols, sub_off, sub_ids, sub_vals)
        if not base_spmat.is_file():
            b_off = np.arange(n_base + 1, dtype="<i8")
            b_ids = rng.integers(0, num_tags, size=n_base, dtype="<i4")
            write_spmat_csr(base_spmat, n_base, num_tags, b_off, b_ids)

    query_spmat = dataset_dir / "query.spmat"
    if not query_spmat.is_file():
        if raw_sift_dir is not None and (raw_sift_dir / "query.spmat").is_file():
            r_rows, r_cols, r_off, r_ids, r_vals = read_spmat_csr(raw_sift_dir / "query.spmat")
            if r_rows == n_queries:
                shutil.copy2(raw_sift_dir / "query.spmat", query_spmat)
            elif r_rows > n_queries:
                sub_off = r_off[: n_queries + 1].copy()
                sub_ids = r_ids[: int(sub_off[-1])].copy()
                sub_vals = r_vals[: int(sub_off[-1])].copy() if r_vals is not None else None
                write_spmat_csr(query_spmat, n_queries, r_cols, sub_off, sub_ids, sub_vals)
        if not query_spmat.is_file():
            q_off = np.arange(n_queries + 1, dtype="<i8")
            q_ids = rng.integers(0, num_tags, size=n_queries, dtype="<i4")
            write_spmat_csr(query_spmat, n_queries, num_tags, q_off, q_ids)

    _, _, b_off, b_ids, _ = read_spmat_csr(base_spmat)
    q_rows, _, q_off, q_ids, _ = read_spmat_csr(query_spmat)
    b_off = b_off[: n_base + 1]
    b_ids = b_ids[: int(b_off[-1])]
    query_tags = extract_first_tags(q_rows, q_off, q_ids)[:n_queries]
    return (b_off, b_ids), query_tags


def compute_filtered_top10_truth(
    base_vecs: np.ndarray,
    base_csr_or_tags: Tuple[np.ndarray, np.ndarray] | np.ndarray,
    query_vecs: np.ndarray,
    query_tags: np.ndarray,
    num_tags: int = NUM_TAGS,
    topk: int = TOPK,
    q_chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact float64 squared-L2 filtered Top-k ground truth, padding with -1.

    `base_csr_or_tags` may be either `(b_off, b_ids)` CSR arrays (supporting multi-tag
    base vectors) or a 1D array of single tag IDs per base vector.
    """
    n_queries = query_vecs.shape[0]
    n_base = base_vecs.shape[0]
    truth = np.full((n_queries, topk), -1, dtype=np.int64)
    if n_queries == 0 or n_base == 0:
        return truth

    if isinstance(base_csr_or_tags, tuple):
        b_off, b_ids = base_csr_or_tags
        row_lens = np.diff(b_off[: n_base + 1])
        row_for_entry = np.repeat(np.arange(n_base, dtype=np.int64), row_lens)
        tag_for_entry = b_ids[: int(b_off[n_base])]
    else:
        row_for_entry = np.arange(n_base, dtype=np.int64)
        tag_for_entry = np.asarray(base_csr_or_tags)

    for tag in range(num_tags):
        q_idx = np.flatnonzero(query_tags == tag)
        if q_idx.size == 0:
            continue
        b_idx = np.unique(row_for_entry[tag_for_entry == tag])
        if b_idx.size == 0:
            continue

        b_sub = base_vecs[b_idx].astype(np.float64)
        b_norm2 = np.sum(b_sub * b_sub, axis=1)[None, :]
        k_avail = min(topk, b_idx.size)
        cand_pool = min(b_idx.size, max(topk * 4, 32))

        for s in range(0, q_idx.size, q_chunk_size):
            qc = q_idx[s : s + q_chunk_size]
            q_sub = query_vecs[qc].astype(np.float64)
            q_norm2 = np.sum(q_sub * q_sub, axis=1, keepdims=True)
            approx_d2 = q_norm2 + b_norm2 - 2.0 * (q_sub @ b_sub.T)
            if cand_pool < b_idx.size:
                part_idx = np.argpartition(approx_d2, kth=cand_pool - 1, axis=1)[:, :cand_pool]
            else:
                part_idx = np.broadcast_to(np.arange(b_idx.size), (qc.size, b_idx.size))

            for r in range(qc.size):
                cands = part_idx[r]
                diffs = b_sub[cands] - q_sub[r]
                exact_d2 = np.sum(diffs * diffs, axis=1)
                g_cands = b_idx[cands]
                ord_r = np.lexsort((g_cands, exact_d2))[:k_avail]
                truth[qc[r], :k_avail] = g_cands[ord_r]

    return truth


def symmetrize_cagra_graph(graph: np.ndarray) -> np.ndarray:
    """Merge top degree//2 forward edges with rank-prioritized reverse edges (CAGRA optimize)."""
    n, degree = graph.shape
    if n <= 1 or degree <= 1:
        return graph.copy()

    rev_lists: list[list[int]] = [[] for _ in range(n)]
    # Outer loop by forward rank r so each node's reverse list is sorted by (rank, src)
    for r in range(degree):
        col = graph[:, r]
        for u in range(n):
            v = int(col[u])
            if 0 <= v < n and v != u:
                rev_lists[v].append(u)

    keep_fwd = degree // 2
    merged = np.full((n, degree), MISSING_ID, dtype=np.uint32)
    for v in range(n):
        fwd = graph[v]
        out: list[int] = []
        seen: set[int] = set()

        for r in range(degree):
            if len(out) >= keep_fwd:
                break
            nb = int(fwd[r])
            if 0 <= nb < n and nb != v and nb not in seen:
                out.append(nb)
                seen.add(nb)

        for src in rev_lists[v]:
            if len(out) >= degree:
                break
            if src != v and src not in seen:
                out.append(src)
                seen.add(src)

        for r in range(keep_fwd, degree):
            if len(out) >= degree:
                break
            nb = int(fwd[r])
            if 0 <= nb < n and nb != v and nb not in seen:
                out.append(nb)
                seen.add(nb)

        if out:
            merged[v, : len(out)] = np.asarray(out, dtype=np.uint32)

    return merged


def build_cagra_graph_cpu(
    base_vecs: np.ndarray,
    degree: int = 32,
    intermediate_degree: int = 64,
    centroids: Optional[np.ndarray] = None,
    assignments: Optional[np.ndarray] = None,
    probes: int = 32,
) -> np.ndarray:
    """Build a degree-32 CAGRA graph in NumPy via k-NN + 2-hop pruning + reverse-edge symmetrization."""
    n, dim = base_vecs.shape
    graph = np.full((n, degree), MISSING_ID, dtype=np.uint32)
    if n <= 1:
        return graph

    eff_m = min(intermediate_degree, n - 1)
    x = base_vecs.astype(np.float32, copy=False)
    x_norm2 = np.sum(x * x, axis=1)

    knn_ids = np.empty((n, eff_m), dtype=np.uint32)
    knn_dists = np.empty((n, eff_m), dtype=np.float32)

    use_routing = (
        centroids is not None
        and assignments is not None
        and n > 4096
        and centroids.shape[0] > probes
    )
    if use_routing:
        assert centroids is not None and assignments is not None
        n_c = centroids.shape[0]
        c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]
        eff_probes = min(probes, n_c)
        order_c = np.argsort(assignments, kind="mergesort")
        splits = np.searchsorted(assignments[order_c], np.arange(n_c + 1))

        for u in range(n):
            cdists = c_norm2[0] - 2.0 * (x[u] @ centroids.T)
            top_c = np.argpartition(cdists, eff_probes - 1)[:eff_probes]
            cand_list = [order_c[splits[c] : splits[c + 1]] for c in top_c if splits[c + 1] > splits[c]]
            pool = np.concatenate(cand_list) if cand_list else np.arange(n, dtype=np.int64)
            pool = pool[pool != u]
            if pool.size < eff_m:
                pool = np.delete(np.arange(n, dtype=np.int64), u)
            p_vecs = x[pool]
            d2 = np.maximum(0.0, x_norm2[u] + x_norm2[pool] - 2.0 * (p_vecs @ x[u]))
            if pool.size > eff_m:
                sub = np.argpartition(d2, eff_m - 1)[:eff_m]
                pool = pool[sub]
                d2 = d2[sub]
            ord_u = np.lexsort((pool, d2))
            knn_ids[u] = pool[ord_u].astype(np.uint32)
            knn_dists[u] = d2[ord_u]
    else:
        chunk = 512
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            xb = x[s:e]
            d2 = np.maximum(0.0, x_norm2[s:e, None] + x_norm2[None, :] - 2.0 * (xb @ x.T))
            for r in range(e - s):
                d2[r, s + r] = np.inf
            if n - 1 > eff_m:
                cand = np.argpartition(d2, eff_m - 1, axis=1)[:, :eff_m]
                cand_d = np.take_along_axis(d2, cand, axis=1)
            else:
                cand = np.broadcast_to(np.arange(n, dtype=np.int64), (e - s, n))
                cand_d = d2
            for r in range(e - s):
                row_ids = cand[r]
                row_d = cand_d[r]
                mask = np.isfinite(row_d)
                row_ids = row_ids[mask]
                row_d = row_d[mask]
                ord_r = np.lexsort((row_ids, row_d))[:eff_m]
                knn_ids[s + r] = row_ids[ord_r].astype(np.uint32)
                knn_dists[s + r] = row_d[ord_r]

    # 2-hop triangle diversification
    for u in range(n):
        cands = knn_ids[u]
        d_uv = knn_dists[u]
        c_vecs = x[cands]
        c_norm2 = x_norm2[cands]
        pw_d2 = c_norm2[:, None] + c_norm2[None, :] - 2.0 * (c_vecs @ c_vecs.T)
        # Count detours i < j where dist(cand[i], cand[j]) < dist(u, cand[j])
        tri = np.triu(pw_d2 < d_uv[None, :], k=1)
        detours = np.sum(tri, axis=0)
        ranks = np.arange(eff_m)
        sel = np.lexsort((ranks, detours))[: min(degree, eff_m)]
        graph[u, : sel.size] = cands[sel]

    return symmetrize_cagra_graph(graph)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-sift-dir", type=Path, default=None,
                        help="Optional directory containing sift_base.fvecs / sift_query.fvecs or base.fbin / query.fbin")
    parser.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATASET_DIR))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--build-dir", type=Path, default=Path(DEFAULT_BUILD_DIR))
    parser.add_argument("--n-coarse", type=int, default=NUM_COARSE_CLUSTERS)
    parser.add_argument("--num-tags", type=int, default=NUM_TAGS)
    parser.add_argument("--degree", type=int, default=32)
    parser.add_argument("--intermediate-degree", type=int, default=64)
    parser.add_argument("--probes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-base", type=int, default=0)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--cpu-graph", action="store_true",
                        help="Force Python/NumPy CAGRA v6 graph construction even if build_cagra_index binary exists")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base_vecs, query_vecs = ensure_fbin_pair(
        args.dataset, args.raw_sift_dir, max_base=args.max_base, max_queries=args.max_queries
    )
    n_base, dim = base_vecs.shape
    n_queries = query_vecs.shape[0]
    print(f"[Step 1/5] Loaded base={base_vecs.shape}, query={query_vecs.shape} in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    base_csr, query_tags = ensure_spmat_pair(
        args.dataset, n_base, n_queries, num_tags=args.num_tags, seed=args.seed, raw_sift_dir=args.raw_sift_dir
    )
    print(f"[Step 2/5] Prepared base.spmat & query.spmat ({args.num_tags} tags) in {time.perf_counter() - t1:.2f}s")

    t2 = time.perf_counter()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_cluster, _, centroids_raw, _ = build_flat_k512_clusters(
        base_vecs, n_clusters=args.n_coarse, seed=args.seed
    )
    centroids_path = args.artifacts_dir / "centroids.f32"
    assignments_path = args.artifacts_dir / "assignments.u32"
    np.ascontiguousarray(centroids_raw, dtype="<f4").tofile(centroids_path)
    np.ascontiguousarray(raw_cluster, dtype="<u4").tofile(assignments_path)
    print(f"[Step 3/5] Wrote {centroids_path} and {assignments_path} (K={args.n_coarse}) in {time.perf_counter() - t2:.2f}s")

    t3 = time.perf_counter()
    truth = compute_filtered_top10_truth(
        base_vecs, base_csr, query_vecs, query_tags, num_tags=args.num_tags, topk=TOPK
    )
    truth_path = args.artifacts_dir / "tag_only_prefix_truth.i64"
    np.ascontiguousarray(truth, dtype="<i8").tofile(truth_path)
    print(f"[Step 4/5] Wrote {truth_path} shape={truth.shape} in {time.perf_counter() - t3:.2f}s")

    t4 = time.perf_counter()
    index_path = args.artifacts_dir / "cagra_index.bin"
    gpu_builder = args.build_dir / "build_cagra_index"
    if not args.cpu_graph and gpu_builder.is_file():
        subprocess.run(
            [
                str(gpu_builder),
                "--dataset", str(args.dataset / "base.fbin"),
                "--output", str(index_path),
                "--centroids", str(centroids_path),
                "--assignments", str(assignments_path),
                "--degree", str(args.degree),
                "--intermediate-degree", str(args.intermediate_degree),
                "--probes", str(args.probes),
            ],
            check=True,
        )
    else:
        graph = build_cagra_graph_cpu(
            base_vecs,
            degree=args.degree,
            intermediate_degree=args.intermediate_degree,
            centroids=centroids_raw,
            assignments=raw_cluster,
            probes=args.probes,
        )
        write_cagra_v6_index(index_path, graph, dim)
    print(f"[Step 5/5] Built {index_path} in {time.perf_counter() - t4:.2f}s (total {time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
