"""Shared standalone utilities for K=512 hierarchical memory ordering, query scheduling,
leaf seed table construction, and GPU benchmark evaluation.

No external repository imports are required; only Python stdlib and NumPy are used.
"""
from __future__ import annotations

import argparse
from functools import cmp_to_key
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Default relative paths (overridable via CLI flags)
# ---------------------------------------------------------------------------
DEFAULT_DATASET_DIR = "data/sift1M"
DEFAULT_INDEX_PATH = "artifacts/cagra_index.bin"
DEFAULT_TRUTH_PATH = "artifacts/tag_only_prefix_truth.i64"
DEFAULT_PARTITIONS_PATH = "artifacts/assignments.u32"
DEFAULT_CENTROIDS_PATH = "artifacts/centroids.f32"
DEFAULT_BUILD_DIR = "build"
DEFAULT_BINARY_A = f"{DEFAULT_BUILD_DIR}/search_a_corrected"
DEFAULT_BINARY_B = f"{DEFAULT_BUILD_DIR}/search_b_corrected"
DEFAULT_BUILD_MANIFEST = f"{DEFAULT_BUILD_DIR}/search_build_manifest.json"
DEFAULT_PROTOCOL_SHA256 = "beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b"
DEFAULT_WORK_DIR = "/dev/shm/filtered_search_bench"

MISSING_ID = 0xFFFFFFFF
NUM_COARSE_CLUSTERS = 256
NUM_TAGS = 50
TOPK = 10


# ---------------------------------------------------------------------------
# Binary I/O helpers (.fbin, .spmat, CAGRA v6 .bin, .i64, .u32, .f32)
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_fbin(path: Path, max_rows: int = 0) -> np.ndarray:
    """Read a float32 .fbin file (<i4 rows, <i4 dim, row-major float32 payload)."""
    with path.open("rb") as f:
        rows, dims = struct.unpack("<ii", f.read(8))
        if max_rows > 0:
            rows = min(rows, max_rows)
        data = np.fromfile(f, dtype="<f4", count=rows * dims)
    return data.reshape(rows, dims)


def write_fbin(path: Path, arr: np.ndarray) -> None:
    """Write a float32 .fbin file (<i4 rows, <i4 dim, row-major float32 payload)."""
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    rows, dims = arr_f32.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<ii", rows, dims))
        arr_f32.tofile(f)


def read_fvecs(path: Path, max_rows: int = 0) -> np.ndarray:
    """Read a SIFT-format .fvecs file (<i4 dim header followed by dim float32 values per row)."""
    file_size = path.stat().st_size
    if file_size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    with path.open("rb") as f:
        first_dim = struct.unpack("<i", f.read(4))[0]
    if first_dim <= 0:
        raise ValueError(f"Invalid .fvecs dimension {first_dim} in {path}")
    record_bytes = 4 + first_dim * 4
    if file_size % record_bytes != 0:
        raise ValueError(f"File size {file_size} is not a multiple of record size {record_bytes} in {path}")
    total_rows = file_size // record_bytes
    rows = min(total_rows, max_rows) if max_rows > 0 else total_rows
    raw = np.fromfile(path, dtype="<f4", count=rows * (first_dim + 1)).reshape(rows, first_dim + 1)
    dims_col = raw[:, 0].view("<i4")
    if not np.all(dims_col == first_dim):
        raise ValueError(f"Inconsistent vector dimensions inside {path}")
    return np.ascontiguousarray(raw[:, 1:], dtype=np.float32)


def read_spmat_csr(path: Path) -> Tuple[int, int, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Read a CSR .spmat file (<q rows, <q cols, <q nnz, i64 offsets, i32 col_ids, optional f32 vals)."""
    with path.open("rb") as f:
        rows, cols, nnz = struct.unpack("<qqq", f.read(24))
        offsets = np.fromfile(f, dtype="<i8", count=rows + 1)
        col_ids = np.fromfile(f, dtype="<i4", count=nnz)
        rem = f.read()
    values: Optional[np.ndarray] = None
    if len(rem) == nnz * 4 and nnz > 0:
        values = np.fromfile(path, dtype="<f4", count=nnz, offset=24 + (rows + 1) * 8 + nnz * 4)
    elif len(rem) not in (0, nnz * 4):
        raise ValueError(f"Unexpected CSR trailing bytes ({len(rem)}) in {path}")
    return int(rows), int(cols), offsets, col_ids, values


def write_spmat_csr(
    path: Path,
    rows: int,
    cols: int,
    offsets: np.ndarray,
    col_ids: np.ndarray,
    values: Optional[np.ndarray] = None,
) -> None:
    """Write a CSR .spmat file."""
    nnz = int(col_ids.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<qqq", int(rows), int(cols), nnz))
        np.ascontiguousarray(offsets, dtype="<i8").tofile(f)
        np.ascontiguousarray(col_ids, dtype="<i4").tofile(f)
        if values is not None:
            np.ascontiguousarray(values, dtype="<f4").tofile(f)


def permute_spmat(
    rows: int,
    cols: int,
    offsets: np.ndarray,
    col_ids: np.ndarray,
    order: np.ndarray,
    values: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Permute CSR rows so new row `i` is old row `order[i]`."""
    row_starts = offsets[:-1][order]
    row_lens = (offsets[1:] - offsets[:-1])[order]
    new_offsets = np.empty(rows + 1, dtype="<i8")
    new_offsets[0] = 0
    np.cumsum(row_lens, out=new_offsets[1:])
    total_nnz = int(new_offsets[-1])

    if np.all(row_lens == 1):
        # Fast vectorized path for single-tag-per-vector workloads (SIFT1M)
        new_col_ids = col_ids[row_starts].astype("<i4", copy=False)
        new_values = values[row_starts].astype("<f4", copy=False) if values is not None else None
        return new_offsets, new_col_ids, new_values

    new_col_ids = np.empty(total_nnz, dtype="<i4")
    new_values = np.empty(total_nnz, dtype="<f4") if values is not None else None
    pos = 0
    for s, ln in zip(row_starts.tolist(), row_lens.tolist()):
        if ln > 0:
            new_col_ids[pos : pos + ln] = col_ids[s : s + ln]
            if new_values is not None and values is not None:
                new_values[pos : pos + ln] = values[s : s + ln]
            pos += ln
    return new_offsets, new_col_ids, new_values


def extract_first_tags(rows: int, offsets: np.ndarray, col_ids: np.ndarray) -> np.ndarray:
    """Return the first tag ID per row (or -1 if a row has no tags)."""
    lens = offsets[1:] - offsets[:-1]
    tags = np.full(rows, -1, dtype=np.int32)
    non_empty = lens > 0
    tags[non_empty] = col_ids[offsets[:-1][non_empty]]
    return tags


def _read_numpy_record_header(buf: bytes, pos: int) -> Tuple[Dict[str, Any], int]:
    """Parse a numpy .npy-style record header embedded inside a CAGRA v6 file."""
    magic = b"\x93NUMPY"
    if buf[pos : pos + 6] != magic:
        raise ValueError(f"Expected NUMPY magic at offset {pos}, got {buf[pos:pos+6]!r}")
    major, minor = buf[pos + 6], buf[pos + 7]
    if major == 1:
        hlen = struct.unpack("<H", buf[pos + 8 : pos + 10])[0]
        hdr_start = pos + 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", buf[pos + 8 : pos + 12])[0]
        hdr_start = pos + 12
    else:
        raise ValueError(f"Unsupported NUMPY header version {major}.{minor}")
    hdr_bytes = buf[hdr_start : hdr_start + hlen].decode("latin1").strip()
    import ast
    meta = ast.literal_eval(hdr_bytes)
    return meta, hdr_start + hlen


def parse_cagra_graph_offset(path: Path) -> Tuple[int, int, int, int]:
    """Parse CAGRA v6 index header and return (rows, degree, graph_byte_offset, file_size)."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(4)
        if prefix != b"<f4\x00":
            raise ValueError(f"Invalid CAGRA v6 prefix {prefix!r} in {path}")
        head = prefix + f.read(2044)

    pos = 4
    scalars: Dict[str, int] = {}
    for name, dtype_str in (
        ("version", "<i4"),
        ("kind", "<u4"),
        ("rows", "<u4"),
        ("dim", "<u4"),
        ("degree", "<u4"),
        ("metric", "<i4"),
    ):
        meta, data_start = _read_numpy_record_header(head, pos)
        itemsize = np.dtype(dtype_str).itemsize
        scalars[name] = int(np.frombuffer(head, dtype=dtype_str, count=1, offset=data_start)[0])
        pos = data_start + itemsize

    if scalars["version"] != 6:
        raise ValueError(f"Expected CAGRA v6, got version={scalars['version']}")
    rows, deg = scalars["rows"], scalars["degree"]
    graph_meta, graph_offset = _read_numpy_record_header(head, pos)
    if graph_meta["descr"] != "<u4" or graph_meta["shape"] != (rows, deg):
        raise ValueError(f"Unexpected CAGRA graph metadata: {graph_meta!r}")
    return rows, deg, graph_offset, file_size


def permute_cagra_index(
    src_index: Path,
    dst_index: Path,
    b_order: np.ndarray,
    old_to_new: np.ndarray,
) -> None:
    """Permute CAGRA v6 graph rows by `b_order` and remap neighbor IDs via `old_to_new`."""
    rows, deg, graph_offset, file_size = parse_cagra_graph_offset(src_index)
    graph_nbytes = rows * deg * 4
    dst_index.parent.mkdir(parents=True, exist_ok=True)

    with src_index.open("rb") as f:
        header_bytes = f.read(graph_offset)
        graph = np.fromfile(f, dtype="<u4", count=rows * deg).reshape(rows, deg)
        tail_bytes = f.read(file_size - graph_offset - graph_nbytes)

    perm_graph = graph[b_order]
    valid_mask = perm_graph != MISSING_ID
    remapped = perm_graph.copy()
    remapped[valid_mask] = old_to_new[perm_graph[valid_mask]]

    with dst_index.open("wb") as f:
        f.write(header_bytes)
        np.ascontiguousarray(remapped, dtype="<u4").tofile(f)
        if tail_bytes:
            f.write(tail_bytes)


# ---------------------------------------------------------------------------
# Hierarchical K-Means (K = 256 coarse x 2 fine = 512) & SVD ordering
# ---------------------------------------------------------------------------
def compute_svd_rank(vectors: np.ndarray) -> np.ndarray:
    """Rank rows of `vectors` along their top SVD principal axis (returns rank[row] in 0..N-1)."""
    n = vectors.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    centered = vectors.astype(np.float64) - vectors.mean(axis=0, dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[0]
    order = np.argsort(proj, kind="mergesort")
    rank = np.empty(n, dtype=np.int32)
    rank[order] = np.arange(n, dtype=np.int32)
    return rank


def msb_xor_float(a: float, b: float) -> int:
    """Most significant differing bit position of two IEEE-754 float32 values.

    Adapted from JZ-Tree (`jstuecker/jztree`, src/jztree_cuda/common/math.cuh, MIT License).
    """
    fa = float(np.float32(a))
    fb = float(np.float32(b))
    if fa == 0.0:
        fa = 0.0
    if fb == 0.0:
        fb = 0.0
    if fa == fb:
        return -150
    if (fa < 0.0) != (fb < 0.0):
        return 128
    a_bits = struct.unpack("<I", struct.pack("<f", abs(fa)))[0]
    b_bits = struct.unpack("<I", struct.pack("<f", abs(fb)))[0]
    a_exp = (a_bits >> 23) - 127
    b_exp = (b_bits >> 23) - 127
    if a_exp == b_exp:
        xor_bits = a_bits ^ b_bits
        clz = 32 - xor_bits.bit_length()
        return max(a_exp, -126) + (8 - clz)
    return max(a_exp, b_exp)


def z_pos_less(pos1: Sequence[float], pos2: Sequence[float]) -> bool:
    """Full-precision IEEE-754 Morton (Z-order) strict less-than comparator.

    Adapted from JZ-Tree (`jstuecker/jztree`, src/jztree_cuda/common/math.cuh, MIT License).
    """
    dim = len(pos1)
    if dim == 0:
        return False
    msb_dim = 0
    best_msb = msb_xor_float(pos1[0], pos2[0])
    for i in range(1, dim):
        cur_msb = msb_xor_float(pos1[i], pos2[i])
        if cur_msb > best_msb:
            best_msb = cur_msb
            msb_dim = i
    return float(np.float32(pos1[msb_dim])) < float(np.float32(pos2[msb_dim]))


def compute_zorder_pca_rank(vectors: np.ndarray, n_dims: int = 3) -> np.ndarray:
    """Rank rows of `vectors` by JZ-Tree FP32 Z-order on their top `n_dims` SVD axes."""
    n = vectors.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    if n_dims <= 1:
        return compute_svd_rank(vectors)
    centered = vectors.astype(np.float64) - vectors.mean(axis=0, dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(int(n_dims), vt.shape[0])
    proj = (centered @ vt[:k].T).astype(np.float32)
    rows_list = [tuple(float(v) for v in proj[i]) for i in range(n)]

    def _cmp(i: int, j: int) -> int:
        if i == j:
            return 0
        pi, pj = rows_list[i], rows_list[j]
        if pi == pj:
            return -1 if i < j else 1
        return -1 if z_pos_less(pi, pj) else 1

    order = sorted(range(n), key=cmp_to_key(_cmp))
    rank = np.empty(n, dtype=np.int32)
    for r, idx in enumerate(order):
        rank[idx] = r
    return rank


def compute_cluster_order_rank(vectors: np.ndarray, order_mode: str = "zorder2d") -> np.ndarray:
    """Dispatch cluster ranking by mode: svd1d, zorder2d, zorder3d, or zorder4d."""
    if order_mode == "svd1d":
        return compute_svd_rank(vectors)
    if order_mode == "zorder2d":
        return compute_zorder_pca_rank(vectors, n_dims=2)
    if order_mode == "zorder3d":
        return compute_zorder_pca_rank(vectors, n_dims=3)
    if order_mode == "zorder4d":
        return compute_zorder_pca_rank(vectors, n_dims=4)
    raise ValueError(f"Unsupported order_mode={order_mode!r}; expected svd1d/zorder2d/zorder3d/zorder4d")


def fast_subcluster(
    vecs: np.ndarray,
    n_sub: int = 2,
    n_iters: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run fast mini-K-means on `vecs` and return (labels, centroids) ordered by SVD axis.

    If `len(vecs) < n_sub`, returns sequential labels and padded centroids.
    """
    n, dim = vecs.shape
    if n == 0:
        return np.empty(0, dtype=np.int32), np.zeros((n_sub, dim), dtype=np.float32)
    if n <= n_sub:
        labels = np.arange(n, dtype=np.int32)
        centroids = np.zeros((n_sub, dim), dtype=np.float32)
        centroids[:n] = vecs
        return labels, centroids

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=n_sub, replace=False)
    centroids = vecs[init_idx].astype(np.float32, copy=True)
    x_norm2 = np.sum(vecs * vecs, axis=1, keepdims=True)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iters):
        c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]
        dists = x_norm2 + c_norm2 - 2.0 * (vecs @ centroids.T)
        labels = np.argmin(dists, axis=1).astype(np.int32)
        for k in range(n_sub):
            mask = labels == k
            if np.any(mask):
                centroids[k] = vecs[mask].mean(axis=0)
            else:
                # Re-seed empty cluster to farthest point
                centroids[k] = vecs[int(np.argmax(np.min(dists, axis=1)))]

    # Order sub-clusters spatially along their local top SVD principal axis
    sub_rank = compute_svd_rank(centroids)
    centroids_ordered = np.empty_like(centroids)
    centroids_ordered[sub_rank] = centroids
    labels_ordered = sub_rank[labels]
    return labels_ordered, centroids_ordered


def assign_nearest_centroids(vecs: np.ndarray, centroids: np.ndarray, chunk_size: int = 50000) -> np.ndarray:
    """Assign each vector in `vecs` to its nearest centroid (squared L2)."""
    n = vecs.shape[0]
    out = np.empty(n, dtype=np.int32)
    c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = vecs[s:e]
        dists = c_norm2 - 2.0 * (xb @ centroids.T)
        out[s:e] = np.argmin(dists, axis=1).astype(np.int32)
    return out


def build_k512_fine_clusters(
    base_vecs: np.ndarray,
    centroids: np.ndarray,
    assignments: Optional[np.ndarray] = None,
    n_sub: int = 2,
    n_iters: int = 8,
    order_mode: str = "zorder2d",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute hierarchical K=512 fine cluster IDs and coarse spatial ranks.

    Returns:
      fine_cluster: int32 array [N] in [0, 256 * n_sub - 1]
      cluster_rank: int32 array [256] mapping coarse_id -> spatial rank in [0, 255]
    """
    if assignments is None:
        assignments = assign_nearest_centroids(base_vecs, centroids)

    cluster_rank = compute_cluster_order_rank(centroids, order_mode=order_mode)
    fine_cluster = np.empty(base_vecs.shape[0], dtype=np.int32)

    # Group indices by coarse cluster once for O(N) slicing
    order_c = np.argsort(assignments, kind="mergesort")
    sorted_c = assignments[order_c]
    splits = np.searchsorted(sorted_c, np.arange(centroids.shape[0] + 1))

    for c in range(centroids.shape[0]):
        s, e = int(splits[c]), int(splits[c + 1])
        if e <= s:
            continue
        idx = order_c[s:e]
        sub_labels, _ = fast_subcluster(base_vecs[idx], n_sub=n_sub, n_iters=n_iters, seed=42 + c)
        fine_cluster[idx] = int(cluster_rank[c]) * n_sub + sub_labels

    return fine_cluster, cluster_rank


def build_flat_k512_clusters(
    base_vecs: np.ndarray,
    n_clusters: int = 512,
    n_iters: int = 12,
    sample_size: int = 100000,
    seed: int = 42,
    chunk_size: int = 50000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit flat K-means (default K=512) and assign all base vectors.

    Returns:
      raw_cluster: int32 array [N] in [0, n_clusters - 1] (arbitrary centroid order)
      svd_cluster: int32 array [N] in [0, n_clusters - 1] (centroids ranked along top SVD axis)
      centroids_raw: float32 array [n_clusters, dim] in raw order
      svd_rank: int32 array [n_clusters] mapping raw_cluster -> svd_cluster
    """
    if base_vecs is None:
        raise ValueError("base_vecs must not be None")
    arr = np.asarray(base_vecs)
    if arr.ndim != 2:
        raise ValueError(f"base_vecs must be a 2D array, got ndim={arr.ndim} shape={arr.shape}")
    n, dim = arr.shape
    if n == 0:
        raise ValueError("base_vecs must be non-empty (N == 0)")
    if dim == 0:
        raise ValueError("base_vecs feature dimension must be > 0")
    if n_clusters <= 0:
        raise ValueError(f"n_clusters must be positive, got {n_clusters}")
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")

    base_f32 = arr if arr.dtype == np.float32 else arr.astype(np.float32)

    if n < n_clusters:
        raw_cluster = np.arange(n, dtype=np.int32)
        centroids_raw = np.zeros((n_clusters, dim), dtype=np.float32)
        centroids_raw[:n] = base_f32
        svd_rank = compute_svd_rank(centroids_raw)
        svd_cluster = svd_rank[raw_cluster].astype(np.int32)
        return raw_cluster, svd_cluster, centroids_raw, svd_rank

    rng = np.random.default_rng(seed)
    m = min(n, int(sample_size))
    if m < n:
        sample_idx = rng.choice(n, size=m, replace=False)
        sample_vecs = base_f32[sample_idx]
    else:
        sample_vecs = base_f32

    init_idx = rng.choice(m, size=n_clusters, replace=False)
    centroids = sample_vecs[init_idx].astype(np.float32, copy=True)

    cluster_bins = np.arange(n_clusters + 1)
    for _ in range(n_iters):
        s_labels = assign_nearest_centroids(sample_vecs, centroids, chunk_size=chunk_size)
        order_s = np.argsort(s_labels, kind="mergesort")
        sorted_s = s_labels[order_s]
        splits = np.searchsorted(sorted_s, cluster_bins)

        empty_ks: List[int] = []
        for k in range(n_clusters):
            s, e = int(splits[k]), int(splits[k + 1])
            if e > s:
                centroids[k] = (
                    sample_vecs[order_s[s:e]].mean(axis=0, dtype=np.float64).astype(np.float32)
                )
            else:
                empty_ks.append(k)

        if empty_ks:
            d_sq = np.sum((sample_vecs - centroids[s_labels]) ** 2, axis=1)
            farthest_order = np.argsort(-d_sq, kind="mergesort")
            for offset, k in enumerate(empty_ks):
                centroids[k] = sample_vecs[int(farthest_order[offset % m])]

    raw_cluster = assign_nearest_centroids(base_f32, centroids, chunk_size=chunk_size)

    # One exact refinement pass over all N vectors
    centroids_raw = centroids.copy()
    order_all = np.argsort(raw_cluster, kind="mergesort")
    sorted_all = raw_cluster[order_all]
    splits_all = np.searchsorted(sorted_all, cluster_bins)
    for k in range(n_clusters):
        s, e = int(splits_all[k]), int(splits_all[k + 1])
        if e > s:
            centroids_raw[k] = (
                base_f32[order_all[s:e]].mean(axis=0, dtype=np.float64).astype(np.float32)
            )

    svd_rank = compute_svd_rank(centroids_raw)
    svd_cluster = svd_rank[raw_cluster].astype(np.int32)
    return raw_cluster, svd_cluster, centroids_raw, svd_rank


def compute_intra_cluster_l2_sq(
    base_vecs: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> float:
    """Compute exact mean squared L2 distance of each vector to its cluster's empirical mean."""
    if base_vecs is None or labels is None:
        raise ValueError("base_vecs and labels must not be None")
    arr = np.asarray(base_vecs)
    lbl = np.asarray(labels)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"base_vecs must be a non-empty 2D array, got shape {arr.shape}")
    if n_clusters <= 0:
        raise ValueError(f"n_clusters must be positive, got {n_clusters}")
    if lbl.shape != (arr.shape[0],):
        raise ValueError(f"labels shape {lbl.shape} does not match N={arr.shape[0]}")
    if np.any(lbl < 0) or np.any(lbl >= n_clusters):
        raise ValueError(f"labels must be in [0, {n_clusters - 1}]")

    order = np.argsort(lbl, kind="mergesort")
    sorted_l = lbl[order]
    splits = np.searchsorted(sorted_l, np.arange(n_clusters + 1))

    total_sq = 0.0
    for k in range(n_clusters):
        s, e = int(splits[k]), int(splits[k + 1])
        if e <= s:
            continue
        pts = arr[order[s:e]].astype(np.float64)
        mean_k = pts.mean(axis=0)
        diff = pts - mean_k
        total_sq += float(np.sum(diff * diff))

    return total_sq / float(arr.shape[0])


# ---------------------------------------------------------------------------
# Recall@10 evaluation (exact float64 squared L2 / truth ID comparison)
# ---------------------------------------------------------------------------
def evaluate_recall_at_10(
    pred_ids: np.ndarray,
    base_vecs_orig: np.ndarray,
    query_vecs_orig: np.ndarray,
    truth_ids: np.ndarray,
    b_order: Optional[np.ndarray] = None,
    q_order: Optional[np.ndarray] = None,
) -> float:
    """Compute mean Recall@10 (%) with float64 squared-L2 tie-aware exactness."""
    n_q = pred_ids.shape[0]
    mapped_pred = pred_ids.astype(np.int64, copy=True)
    if b_order is not None:
        valid = (mapped_pred >= 0) & (mapped_pred < len(b_order))
        mapped_pred[valid] = b_order[mapped_pred[valid]]

    hits = 0
    total = n_q * TOPK
    for i in range(n_q):
        q_orig = int(q_order[i]) if q_order is not None else i
        t_row = truth_ids[q_orig, :TOPK]
        p_row = mapped_pred[i, :TOPK]
        # Fast exact set intersection; if tie at 10th distance exists, verify via float64 L2
        t_set = set(int(x) for x in t_row if x >= 0)
        row_hits = sum(1 for x in set(int(x) for x in p_row if x >= 0) if x in t_set)
        if row_hits < TOPK and len(t_set) == TOPK:
            # Check for exact float64 distance tie at boundary
            qv = query_vecs_orig[q_orig].astype(np.float64)
            t10_vecs = base_vecs_orig[t_row].astype(np.float64)
            kth_dist = float(np.max(np.sum((t10_vecs - qv) ** 2, axis=1)))
            for pid in set(int(x) for x in p_row if 0 <= x < len(base_vecs_orig)):
                if pid not in t_set:
                    d = float(np.sum((base_vecs_orig[pid].astype(np.float64) - qv) ** 2))
                    if d <= kth_dist + 1e-9:
                        row_hits += 1
        hits += min(row_hits, TOPK)
    return 100.0 * hits / float(total)


# ---------------------------------------------------------------------------
# GPU benchmark runner (invokes search_a_corrected / search_b_corrected)
# ---------------------------------------------------------------------------
def materialize_benchmark_workspace(
    work_dir: Path,
    base_vecs: np.ndarray,
    base_spmat: Tuple[int, int, np.ndarray, np.ndarray, Optional[np.ndarray]],
    query_vecs: np.ndarray,
    query_spmat: Tuple[int, int, np.ndarray, np.ndarray, Optional[np.ndarray]],
    src_index: Path,
    b_order: Optional[np.ndarray] = None,
    old_to_new: Optional[np.ndarray] = None,
) -> Tuple[Path, Path]:
    """Write dataset/ and cagra_index.bin into `work_dir` (permuted if b_order is given)."""
    ds_dir = work_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    idx_path = work_dir / "cagra_index.bin"

    b_rows, b_cols, b_off, b_ids, b_vals = base_spmat
    q_rows, q_cols, q_off, q_ids, q_vals = query_spmat

    write_fbin(ds_dir / "base.fbin", base_vecs)
    write_spmat_csr(ds_dir / "base.spmat", b_rows, b_cols, b_off, b_ids, b_vals)
    write_fbin(ds_dir / "query.fbin", query_vecs)
    write_spmat_csr(ds_dir / "query.spmat", q_rows, q_cols, q_off, q_ids, q_vals)

    if b_order is not None and old_to_new is not None:
        permute_cagra_index(src_index, idx_path, b_order, old_to_new)
    else:
        shutil.copy2(src_index, idx_path)

    return ds_dir, idx_path


def write_cagra_v6_index(path: Path, graph: np.ndarray, dim: int) -> None:
    """Write a CAGRA v6 .bin file (<f4\\x00 + 6 NUMPY v1 scalar records + (rows, degree) <u4 graph)."""
    graph_u32 = np.ascontiguousarray(graph, dtype="<u4")
    if graph_u32.ndim != 2:
        raise ValueError(f"Expected 2D graph array, got shape {graph_u32.shape}")
    rows, degree = graph_u32.shape

    def _npy_record_hdr(dict_str: str) -> bytes:
        raw = dict_str.encode("latin1")
        pad = (16 - ((10 + len(raw) + 1) % 16)) % 16
        hdr_full = raw + b" " * pad + b"\n"
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_full)) + hdr_full

    def _npy_scalar(descr: str, val: int) -> bytes:
        hdr = _npy_record_hdr(f"{{'descr': '{descr}', 'fortran_order': False, 'shape': (), }}")
        return hdr + np.array(val, dtype=descr).tobytes()

    parts = [
        b"<f4\x00",
        _npy_scalar("<i4", 6),       # version
        _npy_scalar("<u4", 0),       # kind
        _npy_scalar("<u4", rows),    # rows
        _npy_scalar("<u4", dim),     # dim
        _npy_scalar("<u4", degree),  # degree
        _npy_scalar("<i4", 0),       # metric
        _npy_record_hdr(f"{{'descr': '<u4', 'fortran_order': False, 'shape': ({rows}, {degree}), }}"),
        graph_u32.tobytes(),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))


def _format_quad_flag(val: Any) -> str:
    """Format a 4-element comma-separated CLI value from string or integer sequence."""
    if isinstance(val, str):
        return val
    return ",".join(str(int(x)) for x in val)


def run_gpu_benchmark(
    *,
    binary: Path,
    build_manifest: Optional[Path],
    dataset_dir: Path,
    index_path: Path,
    truth_path: Path,
    output_dir: Path,
    run_name: str,
    arm: str = "A",
    seed_mode: str = "none",
    centroids_path: Optional[Path] = None,
    entry_ids_path: Optional[Path] = None,
    cluster_offsets_path: Optional[Path] = None,
    base_num_attrs_path: Optional[Path] = None,
    query_ranges_path: Optional[Path] = None,
    query_dnf_path: Optional[Path] = None,
    twohop_feature_cache_path: Optional[Path] = None,
    twohop_feature_order: str = "feature",
    edge_bits: Optional[int] = None,
    hop2_bloom: Optional[int] = None,
    filter_mode: Optional[str] = None,
    cat_mode: Optional[str] = None,
    queries: int = 10000,
    itopk: int = 64,
    seed_pickup: int = 64,
    seed_tag_probes: Optional[int] = None,
    cap: int = 24,
    search_width: int = 4,
    emit_cap: int = 76,
    warmup: int = 2,
    repetitions: int = 5,
    online_query_schedule: int = 0,
    strict_unsorted_queries: int = 0,
    adaptive_stop_tmin: int = 0,
    adaptive_stop_patience: int = 3,
    adaptive_stop_ratio: float = 1.15,
    dynamic_w_early: int = 0,
    dynamic_w_split: int = 0,
    bridge_caps: Optional[Any] = None,
    parent_fanout: Optional[Any] = None,
    ordered_bridge_queue: Optional[int] = None,
    emit_early: Optional[int] = None,
    emit_late: Optional[int] = None,
    hash_bitlen: Optional[int] = None,
    sig_mode: Optional[int] = None,
    protocol_sha256: str = DEFAULT_PROTOCOL_SHA256,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Execute the compiled GPU search binary and return parsed timing + prediction arrays."""
    if output_dir.exists():
        shutil.rmtree(output_dir)

    cmd: List[str] = [
        str(binary),
        "--dataset", str(dataset_dir),
        "--index", str(index_path),
        "--ground-truth", str(truth_path),
        "--output", str(output_dir),
        "--run-name", run_name,
        "--seed-mode", seed_mode,
        "--timing-mode", "complete-batch",
        "--arm-id", arm,
        "--block-id", "0",
        "--protocol-sha256", protocol_sha256,
        "--queries", str(queries),
        "--itopk", str(itopk),
        "--seed-pickup", str(seed_pickup),
        "--cap", str(cap),
        "--search-width", str(search_width),
        "--emit-cap", str(emit_cap),
        "--warmup", str(warmup),
        "--repetitions", str(repetitions),
    ]
    if online_query_schedule:
        cmd.extend(["--online-query-schedule", str(int(online_query_schedule))])
    if strict_unsorted_queries:
        cmd.extend(["--strict-unsorted-queries", str(int(strict_unsorted_queries))])
    if adaptive_stop_tmin > 0:
        cmd.extend([
            "--adaptive-stop-tmin", str(int(adaptive_stop_tmin)),
            "--adaptive-stop-patience", str(int(adaptive_stop_patience)),
            "--adaptive-stop-ratio", str(float(adaptive_stop_ratio)),
        ])
    if dynamic_w_early > 0 and dynamic_w_split > 0:
        cmd.extend([
            "--dynamic-w-early", str(int(dynamic_w_early)),
            "--dynamic-w-split", str(int(dynamic_w_split)),
        ])
    if bridge_caps is not None:
        cmd.extend(["--bridge-caps", _format_quad_flag(bridge_caps)])
    if parent_fanout is not None:
        cmd.extend(["--parent-fanout", _format_quad_flag(parent_fanout)])
    if ordered_bridge_queue is not None:
        cmd.extend(["--ordered-bridge-queue", str(int(ordered_bridge_queue))])
    if emit_early is not None:
        cmd.extend(["--emit-early", str(int(emit_early))])
    if emit_late is not None:
        cmd.extend(["--emit-late", str(int(emit_late))])
    if hash_bitlen is not None:
        cmd.extend(["--hash-bitlen", str(int(hash_bitlen))])
    if sig_mode is not None:
        cmd.extend(["--sig-mode", str(int(sig_mode))])
    if filter_mode is not None:
        cmd.extend(["--filter-mode", str(filter_mode)])
    if cat_mode is not None:
        cmd.extend(["--cat-mode", str(cat_mode)])
    if seed_tag_probes is not None:
        cmd.extend(["--seed-tag-probes", str(int(seed_tag_probes))])
    if base_num_attrs_path is not None:
        cmd.extend(["--base-num-attrs", str(base_num_attrs_path)])
    if query_ranges_path is not None:
        cmd.extend(["--query-ranges", str(query_ranges_path)])
    if query_dnf_path is not None:
        cmd.extend(["--query-dnf", str(query_dnf_path)])
    if twohop_feature_cache_path is not None:
        cmd.extend(["--twohop-feature-cache", str(twohop_feature_cache_path)])
        cmd.extend(["--twohop-feature-order", twohop_feature_order])
    if edge_bits is not None:
        cmd.extend(["--edge-bits", str(int(edge_bits))])
    if hop2_bloom is not None:
        cmd.extend(["--hop2-bloom", str(int(hop2_bloom))])
    if build_manifest is not None and Path(build_manifest).is_file():
        manifest_sha = sha256_file(Path(build_manifest))
        cmd.extend([
            "--build-manifest", str(build_manifest),
            "--expected-build-manifest-sha256", manifest_sha,
        ])
    if seed_mode == "guided":
        if centroids_path is None or (entry_ids_path is None and cluster_offsets_path is None):
            raise ValueError("seed_mode='guided' requires centroids_path and either entry_ids_path or cluster_offsets_path")
        cmd.extend(["--centroids", str(centroids_path)])
        if cluster_offsets_path is not None:
            cmd.extend(["--cluster-offsets", str(cluster_offsets_path)])
        else:
            cmd.extend(["--entry-ids", str(entry_ids_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "console.log").write_text(
        proc.stdout + proc.stderr, encoding="utf-8"
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GPU binary failed (rc={proc.returncode}):\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    (output_dir / "command.json").write_text(
        json.dumps({
            "argv": cmd,
            "environment": {
                key: value for key, value in (env or {}).items()
                if key in {"CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"}
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    timings = json.loads((output_dir / "timings.json").read_text(encoding="utf-8"))
    pred_ids = np.fromfile(output_dir / "final_ids.u32", dtype="<u4").reshape(queries, TOPK)
    iters = np.fromfile(output_dir / "iters.u32", dtype="<u4").reshape(queries)
    return {
        "caller_qps": float(timings["caller_batch_qps"]),
        "resident_qps": float(timings["resident_pipeline_qps"]),
        "caller_ms": float(timings["median_caller_batch_ms"]),
        "resident_ms": float(timings["median_resident_pipeline_ms"]),
        "mean_iters": float(np.mean(iters)),
        "pred_ids": pred_ids,
    }


def add_common_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard server path & search parameter CLI flags."""
    parser.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATASET_DIR))
    parser.add_argument("--index", type=Path, default=Path(DEFAULT_INDEX_PATH))
    parser.add_argument("--truth", type=Path, default=Path(DEFAULT_TRUTH_PATH))
    parser.add_argument("--partitions", type=Path, default=Path(DEFAULT_PARTITIONS_PATH))
    parser.add_argument("--centroids", type=Path, default=Path(DEFAULT_CENTROIDS_PATH))
    parser.add_argument("--binary", type=Path, default=Path(DEFAULT_BINARY_A))
    parser.add_argument("--build-manifest", type=Path, default=Path(DEFAULT_BUILD_MANIFEST))
    parser.add_argument("--work-dir", type=Path, default=Path(DEFAULT_WORK_DIR))
    parser.add_argument("--queries", type=int, default=10000)
    parser.add_argument("--cap", type=int, default=24)
    parser.add_argument("--search-width", type=int, default=4)
    parser.add_argument("--emit-cap", type=int, default=76)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true", help="Permute/build files without launching GPU binary")
    return parser
