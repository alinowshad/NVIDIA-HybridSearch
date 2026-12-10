#!/usr/bin/env python3
"""Build and measure coarse-cluster-local geometric/feature regions.

The script is an offline study tool. It writes region membership and tile order
without changing the serving index. Region assignment uses deterministic local
k-means. Feature grouping uses only base attributes and a bounded sample of
development predicates. Ground-truth IDs are used only by the oracle report.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_ordering import read_fbin, read_spmat_csr, sha256_file


@dataclass(frozen=True)
class Clause:
    tags: tuple[int, ...]
    ranges: tuple[tuple[int, float, float], ...]


Predicate = tuple[Clause, ...]


def read_dnf(path: Path) -> list[Predicate]:
    raw = memoryview(path.read_bytes())
    pos = 0

    def take(fmt: str):
        nonlocal pos
        size = struct.calcsize(fmt)
        if pos + size > len(raw):
            raise ValueError(f"Truncated DNF input at byte {pos}")
        value = struct.unpack_from(fmt, raw, pos)
        pos += size
        return value

    (n_queries,) = take("<I")
    result: list[Predicate] = []
    for _ in range(n_queries):
        (n_clauses,) = take("<I")
        clauses = []
        for _ in range(n_clauses):
            (n_tags,) = take("<I")
            tags = tuple(take("<I")[0] for _ in range(n_tags))
            (n_ranges,) = take("<I")
            ranges = tuple(take("<Iff") for _ in range(n_ranges))
            clauses.append(Clause(tags, ranges))
        result.append(tuple(clauses))
    if pos != len(raw):
        raise ValueError(f"Unexpected trailing DNF data at byte {pos}")
    return result


def read_offsets(path: Path, n_clusters: int) -> np.ndarray:
    offsets = np.fromfile(path, dtype="<u4")
    if offsets.size != n_clusters + 1 or offsets[0] != 0:
        raise ValueError("cluster-offsets must contain n_clusters + 1 entries")
    if np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("cluster-offsets must be nondecreasing")
    return offsets


def row_tag_masks(indptr: np.ndarray, indices: np.ndarray, n_rows: int, n_tags: int) -> np.ndarray:
    """Return one uint64 tag-presence mask per row for schemas up to 64 tags."""
    if n_tags > 64:
        raise ValueError("The initial GPU tile summary supports at most 64 tag IDs")
    out = np.zeros(n_rows, dtype=np.uint64)
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    valid = (indices >= 0) & (indices < n_tags)
    np.bitwise_or.at(out, rows[valid], np.left_shift(np.uint64(1), indices[valid].astype(np.uint64)))
    return out


def local_kmeans_regions(
    vectors: np.ndarray,
    cluster_offsets: np.ndarray,
    target_size: int,
    seed: int,
    device: int,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run fixed-seed Lloyd k-means independently within each coarse cluster."""
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("Local k-means needs CuPy. Use the repository CUDA Python environment.") from exc

    cp.cuda.Device(device).use()
    node_region = np.empty(vectors.shape[0], dtype=np.uint32)
    region_centers: list[np.ndarray] = []
    region_members: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    region_id = 0
    for cluster_id, (lo, hi) in enumerate(zip(cluster_offsets[:-1], cluster_offsets[1:])):
        lo_i, hi_i = int(lo), int(hi)
        if hi_i == lo_i:
            continue
        x = cp.asarray(vectors[lo_i:hi_i], dtype=cp.float32)
        k = max(1, (hi_i - lo_i + target_size - 1) // target_size)
        init_rows = rng.choice(hi_i - lo_i, size=k, replace=False)
        centers = x[cp.asarray(init_rows, dtype=cp.int32)].copy()
        x_norm = cp.sum(x * x, axis=1)
        for _ in range(max_iter):
            c_norm = cp.sum(centers * centers, axis=1)
            d2 = x_norm[:, None] + c_norm[None, :] - 2.0 * (x @ centers.T)
            labels = cp.argmin(d2, axis=1).astype(cp.int32)
            counts = cp.bincount(labels, minlength=k)
            sums = cp.zeros_like(centers)
            cp.add.at(sums, labels, x)
            empty = cp.flatnonzero(counts == 0)
            if int(empty.size):
                nearest = cp.min(d2, axis=1)
                farthest = cp.argsort(nearest)[-int(empty.size):]
                sums[empty] = x[farthest]
                counts[empty] = 1
                labels[farthest] = empty
            updated = sums / counts[:, None]
            if float(cp.max(cp.abs(updated - centers)).get()) < 1e-4:
                centers = updated
                break
            centers = updated

        labels_host = cp.asnumpy(labels)
        centers_host = cp.asnumpy(centers)
        for local_id in range(k):
            members = np.flatnonzero(labels_host == local_id).astype(np.uint32) + np.uint32(lo_i)
            if members.size == 0:
                continue
            node_region[members] = np.uint32(region_id)
            region_members.append(members)
            region_centers.append(centers_host[local_id])
            region_id += 1
        del x, centers, labels, d2, x_norm
        cp.get_default_memory_pool().free_all_blocks()
        if cluster_id % 32 == 0 or cluster_id == len(cluster_offsets) - 2:
            print(f"kmeans coarse_cluster={cluster_id} rows={hi_i-lo_i} regions={k}", flush=True)

    centers_arr = np.asarray(region_centers, dtype=np.float32)
    offsets = np.zeros(len(region_members) + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum([len(m) for m in region_members], dtype=np.uint64).astype(np.uint32)
    members_arr = np.concatenate(region_members).astype(np.uint32, copy=False)
    return node_region, centers_arr, offsets, members_arr


def clause_possible(tile_mask: np.uint64, clause: Clause, tile_minmax: dict[int, tuple[float, float]]) -> bool:
    req = 0
    for tag in clause.tags:
        req |= 1 << tag
    if (int(tile_mask) & req) != req:
        return False
    for col, lo, hi in clause.ranges:
        if col not in tile_minmax:
            continue
        min_v, max_v = tile_minmax[col]
        if max_v < lo or min_v > hi:
            return False
    return True


def tile_survives(
    tile_ids: np.ndarray,
    row_tags: np.ndarray,
    predicates: Iterable[Predicate],
    numeric_attrs: np.ndarray | None,
) -> bool:
    mask = np.bitwise_or.reduce(row_tags[tile_ids], initial=np.uint64(0))
    bounds: dict[int, tuple[float, float]] = {}
    if numeric_attrs is not None:
        for pred in predicates:
            for clause in pred:
                for col, _, _ in clause.ranges:
                    if col not in bounds:
                        vals = numeric_attrs[col, tile_ids]
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            bounds[col] = (float(vals.min()), float(vals.max()))
                        else:
                            bounds[col] = (float("inf"), float("-inf"))
    for pred in predicates:
        for clause in pred:
            if clause_possible(mask, clause, bounds):
                return True
    return False


def tile_work(
    ids: np.ndarray,
    row_tags: np.ndarray,
    predicate: Predicate,
    numeric_attrs: np.ndarray | None,
    tile_size: int,
    dim: int,
) -> tuple[int, int, int]:
    """Return tile count, survivors, and conservative read-byte estimate."""
    survivors = 0
    tiles = (len(ids) + tile_size - 1) // tile_size
    predicate_bytes = 8
    if predicate:
        predicate_bytes += 8 * len({col for cl in predicate for col, _, _ in cl.ranges})
    vector_rows = 0
    for start in range(0, len(ids), tile_size):
        part = ids[start:start + tile_size]
        if tile_survives(part, row_tags, (predicate,), numeric_attrs):
            survivors += 1
            vector_rows += len(part)
    directory_bytes = tiles * 8
    summary_bytes = tiles * predicate_bytes
    vector_bytes = vector_rows * dim * 4
    return tiles, survivors, directory_bytes + summary_bytes + vector_bytes


def feature_order_region(
    ids: np.ndarray,
    row_tags: np.ndarray,
    predicates: list[Predicate],
    tile_size: int,
    dim: int,
    numeric_attrs: np.ndarray | None,
    max_depth: int = 16,
) -> tuple[np.ndarray, dict[str, int]]:
    """Greedy deterministic recursive partitioning by measured tile work."""
    used_splits = 0
    saved_bytes = 0

    def recurse(group: np.ndarray, depth: int) -> list[np.ndarray]:
        nonlocal used_splits, saved_bytes
        if len(group) <= tile_size or depth >= max_depth:
            return [group]
        current = 0
        for pred in predicates:
            current += tile_work(group, row_tags, pred, numeric_attrs, tile_size, dim)[2]
        candidates: list[tuple[str, int, float, np.ndarray]] = []
        seen_cuts: set[bytes] = set()

        def add_candidate(kind: str, field: int, cut: float, side: np.ndarray) -> None:
            signature = np.packbits(side, bitorder="little").tobytes()
            if signature not in seen_cuts:
                seen_cuts.add(signature)
                candidates.append((kind, field, cut, side))

        query_tags = {tag for pred in predicates for cl in pred for tag in cl.tags}
        candidate_tag_ids = sorted(query_tags, key=lambda tag: (-int(
            np.count_nonzero((row_tags[group] >> np.uint64(tag)) & np.uint64(1))), tag))[:8]
        tag_ids = candidate_tag_ids
        for tag in tag_ids:
            values = ((row_tags[group] >> np.uint64(tag)) & np.uint64(1)).astype(bool)
            if values.any() and (~values).any():
                add_candidate("tag", tag, 0.0, values)
        if numeric_attrs is not None:
            range_cols = sorted({col for pred in predicates for cl in pred for col, _, _ in cl.ranges})
            for col in range_cols:
                vals = numeric_attrs[col, group]
                finite = vals[np.isfinite(vals)]
                present = np.isfinite(vals)
                if present.any() and (~present).any():
                    add_candidate("missing", col, 0.0, present)
                if finite.size < 2:
                    continue
                for q in (0.25, 0.50, 0.75):
                    cut = float(np.quantile(finite, q, method="linear"))
                    side = vals <= cut
                    if side.any() and (~side).any():
                        add_candidate("num", col, cut, side)

        best: tuple[float, tuple[np.ndarray, np.ndarray]] | None = None
        for kind, field, cut, left_mask in candidates:
            left = group[left_mask]
            right = group[~left_mask]
            if len(left) < tile_size or len(right) < tile_size:
                continue
            candidate_cost = 0
            for pred in predicates:
                candidate_cost += tile_work(left, row_tags, pred, numeric_attrs, tile_size, dim)[2]
                candidate_cost += tile_work(right, row_tags, pred, numeric_attrs, tile_size, dim)[2]
            metadata_charge = 16 + (8 if kind == "tag" else 16)
            reduction = current - candidate_cost - metadata_charge * max(1, len(predicates))
            if reduction > 0 and (best is None or reduction > best[0]):
                best = (reduction, (left.copy(), right.copy()))
        if best is None:
            return [group]
        reduction, (left, right) = best
        used_splits += 1
        saved_bytes += int(reduction)
        return recurse(left, depth + 1) + recurse(right, depth + 1)

    leaves = recurse(ids, 0)
    return np.concatenate(leaves), {
        "splits": used_splits,
        "estimated_bytes_saved": saved_bytes,
        "group_sizes": [len(leaf) for leaf in leaves],
    }


def balanced_filter_sample(predicates: list[Predicate], max_sample: int, seed: int) -> list[Predicate]:
    if len(predicates) <= max_sample:
        return predicates
    groups: dict[str, list[Predicate]] = {"single": [], "and": [], "range": [], "mixed": []}
    for pred in predicates:
        cats = sum(len(cl.tags) for cl in pred)
        ranges = sum(len(cl.ranges) for cl in pred)
        if len(pred) > 1:
            family = "mixed"
        elif ranges and cats:
            family = "mixed"
        elif ranges:
            family = "range"
        elif cats <= 1:
            family = "single"
        else:
            family = "and"
        groups[family].append(pred)
    rng = np.random.default_rng(seed)
    per_family = max(1, max_sample // len(groups))
    sample = []
    for family in groups:
        rows = groups[family]
        if rows:
            indices = rng.choice(len(rows), size=min(per_family, len(rows)), replace=False)
            sample.extend(rows[int(i)] for i in sorted(indices))
    return sample[:max_sample]


def generated_filter_sample(row_tags: np.ndarray, numeric_attrs: np.ndarray | None,
                            max_sample: int) -> list[Predicate]:
    """Create reproducible filter examples from base-data frequencies and quantiles."""
    n_tags = max(1, int(row_tags.max()).bit_length())
    tag_counts = np.asarray([
        np.count_nonzero((row_tags >> np.uint64(tag)) & np.uint64(1))
        for tag in range(n_tags)
    ])
    candidates: dict[str, list[Predicate]] = {"single": [], "and": [], "range": [], "mixed": []}
    ranked = np.argsort(-tag_counts, kind="stable")
    for tag in ranked[:min(16, n_tags)]:
        candidates["single"].append((Clause((int(tag),), ()),))
    pair_tags = ranked[:min(8, n_tags)]
    for i, left in enumerate(pair_tags):
        for right in pair_tags[i + 1:]:
            if tag_counts[left] and tag_counts[right]:
                candidates["and"].append((Clause((int(left), int(right)), ()),))
    if numeric_attrs is not None:
        for col in range(numeric_attrs.shape[0]):
            values = numeric_attrs[col]
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            lo, mid, hi = np.quantile(values, [0.25, 0.50, 0.75], method="linear")
            candidates["range"].append((Clause((), ((col, float(lo), float(mid)),)),))
            if len(pair_tags):
                candidates["mixed"].append((Clause((int(pair_tags[0]),), ((col, float(mid), float(hi)),)),))
    sample: list[Predicate] = []
    per_family = max(1, max_sample // len(candidates))
    for family in ("single", "and", "range", "mixed"):
        sample.extend(candidates[family][:per_family])
    return sample[:max_sample]


def route_top_regions(queries: np.ndarray, centers: np.ndarray, coarse_ids: np.ndarray,
                      coarse_centers: np.ndarray, max_coarse: int, device: int,
                      top_regions: int = 32) -> np.ndarray:
    """Match the existing coarse-cluster gate, then rank local regions by centroid L2."""
    import cupy as cp

    cp.cuda.Device(device).use()
    q = cp.asarray(queries, dtype=cp.float32)
    r = cp.asarray(centers, dtype=cp.float32)
    c = cp.asarray(coarse_centers, dtype=cp.float32)
    coarse_d2 = cp.sum(q * q, axis=1)[:, None] + cp.sum(c * c, axis=1)[None, :] - 2.0 * (q @ c.T)
    coarse_k = min(max_coarse, c.shape[0])
    nearest_coarse = cp.argpartition(coarse_d2, kth=coarse_k - 1, axis=1)[:, :coarse_k]
    allowed = cp.zeros((q.shape[0], c.shape[0]), dtype=cp.bool_)
    cp.put_along_axis(allowed, nearest_coarse, True, axis=1)
    region_d2 = cp.sum(q * q, axis=1)[:, None] + cp.sum(r * r, axis=1)[None, :] - 2.0 * (q @ r.T)
    region_d2 = cp.maximum(region_d2, 0.0)
    region_d2 = cp.where(allowed[:, cp.asarray(coarse_ids)], region_d2, cp.inf)
    k = min(top_regions, r.shape[0])
    chosen = cp.argpartition(region_d2, kth=k - 1, axis=1)[:, :k]
    chosen_d2 = cp.take_along_axis(region_d2, chosen, axis=1)
    order = cp.argsort(chosen_d2, axis=1)
    return cp.asnumpy(cp.take_along_axis(chosen, order, axis=1)).astype(np.uint32)


def exact_predicate_mask(ids: np.ndarray, row_tags: np.ndarray, pred: Predicate,
                         numeric_attrs: np.ndarray | None) -> np.ndarray:
    result = np.zeros(len(ids), dtype=bool)
    for clause in pred:
        clause_mask = np.ones(len(ids), dtype=bool)
        if clause.tags:
            req = np.uint64(0)
            for tag in clause.tags:
                req |= np.uint64(1) << np.uint64(tag)
            clause_mask &= (row_tags[ids] & req) == req
        if numeric_attrs is not None:
            for col, lo, hi in clause.ranges:
                values = numeric_attrs[col, ids]
                clause_mask &= np.isfinite(values) & (values >= lo) & (values <= hi)
        result |= clause_mask
    return result


def build_region_bounds(base: np.ndarray, offsets: np.ndarray, members: np.ndarray,
                        region_coarse: np.ndarray, coarse_centers: np.ndarray,
                        seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward-rounded Euclidean intervals to one coarse and four fixed pivots."""
    rng = np.random.default_rng(seed)
    pivot_ids = rng.choice(len(base), size=4, replace=False).astype(np.uint32)
    shared = base[pivot_ids].astype(np.float64)
    lows = np.empty((len(offsets) - 1, 5), dtype=np.float64)
    highs = np.empty_like(lows)
    for rid in range(len(offsets) - 1):
        start, end = int(offsets[rid]), int(offsets[rid + 1])
        ids = members[start:end].astype(np.int64)
        pivots = np.concatenate((coarse_centers[int(region_coarse[rid])][None, :].astype(np.float64), shared))
        delta = base[ids].astype(np.float64)[:, None, :] - pivots[None, :, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        lows[rid] = np.nextafter(distances.min(axis=0), -np.inf)
        highs[rid] = np.nextafter(distances.max(axis=0), np.inf)
    return lows, highs, pivot_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True, help="Centroid-ordered dataset directory")
    ap.add_argument("--cluster-offsets", type=Path, required=True)
    ap.add_argument("--centroids", type=Path, required=True, help="Outer 256 coarse centroids")
    ap.add_argument("--query-dnf", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True, help="Filtered ground truth in current ordered IDs")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--region-target", type=int, default=256)
    ap.add_argument("--tile-size", type=int, default=32)
    ap.add_argument("--max-coarse", type=int, default=64)
    ap.add_argument("--filter-sample", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--kmeans-iterations", type=int, default=20)
    ap.add_argument("--geometry-only", action="store_true")
    ap.add_argument("--base-num-attrs", type=Path)
    ap.add_argument("--development-queries", type=int, default=5000)
    ap.add_argument("--no-query-log", action="store_true",
                    help="Generate filter examples only from base-data frequencies and quantiles")
    args = ap.parse_args()
    if args.region_target < args.tile_size or args.tile_size not in (32, 64, 128):
        raise SystemExit("region-target must be >= tile-size and tile-size must be 32, 64, or 128")

    args.output.mkdir(parents=True, exist_ok=True)
    base = read_fbin(args.dataset / "base.fbin")
    query = read_fbin(args.dataset / "query.fbin")
    nrow, ntag, indptr, indices, _ = read_spmat_csr(args.dataset / "base.spmat")
    if nrow != len(base):
        raise ValueError("base.spmat row count does not match base vectors")
    cluster_offsets = read_offsets(args.cluster_offsets, 256)
    if int(cluster_offsets[-1]) != len(base):
        raise ValueError("cluster offsets do not cover the complete base dataset")
    outer_centers = np.fromfile(args.centroids, dtype="<f4").reshape(256, base.shape[1])
    all_predicates = read_dnf(args.query_dnf)
    n_dev = min(args.development_queries, len(all_predicates))
    if args.no_query_log:
        train_ids = np.empty(0, dtype=np.uint32)
        train_predicates = []
    elif len(all_predicates) >= 2 * n_dev and n_dev > 0:
        first_family_count = len(all_predicates) // 2
        train_ids = np.concatenate((np.arange(n_dev // 2),
                                    np.arange(first_family_count,
                                              first_family_count + n_dev - n_dev // 2)))
        train_predicates = balanced_filter_sample(
            [all_predicates[int(i)] for i in train_ids], args.filter_sample, args.seed)
    else:
        train_ids = np.arange(n_dev)
        train_predicates = balanced_filter_sample(
            [all_predicates[int(i)] for i in train_ids], args.filter_sample, args.seed)
    numeric_attrs = None
    if args.base_num_attrs:
        with args.base_num_attrs.open("rb") as f:
            n_base, n_cols = struct.unpack("<II", f.read(8))
            if n_base != len(base):
                raise ValueError("numeric attribute row count mismatch")
            numeric_attrs = np.fromfile(f, dtype="<f4").reshape(n_cols, n_base)
    row_tags = row_tag_masks(indptr, indices, len(base), ntag)
    if args.no_query_log:
        train_predicates = generated_filter_sample(row_tags, numeric_attrs, args.filter_sample)

    node_region, region_centers, region_offsets, members = local_kmeans_regions(
        base, cluster_offsets, args.region_target, args.seed, args.device, args.kmeans_iterations)
    # Find each region's coarse owner from a representative member, including gaps for empty clusters.
    coarse_region = np.asarray([np.searchsorted(cluster_offsets[1:], int(members[int(region_offsets[r])]), side="right")
                                for r in range(len(region_offsets) - 1)], dtype=np.uint16)

    geometry_parts: list[np.ndarray] = []
    existing_order_parts: list[np.ndarray] = []
    grouped_parts: list[np.ndarray] = []
    group_offsets = [0]
    feature_tile_row_offsets = [0]
    split_count = 0
    saved_bytes = 0
    for region_id in range(len(region_offsets) - 1):
        region_ids = members[int(region_offsets[region_id]):int(region_offsets[region_id + 1])]
        if len(region_ids) > 1:
            center = region_centers[region_id]
            dist = np.sum((base[region_ids] - center) ** 2, axis=1)
            region_ids = region_ids[np.argsort(dist, kind="stable")]
        geometry_parts.append(region_ids)
        # Preserve the current coarse-cluster memory order within each new
        # geometric region for the local-lookup-only control.
        existing_order_parts.append(np.sort(region_ids, kind="stable"))
        if not args.geometry_only:
            region_ids, stats = feature_order_region(
                region_ids, row_tags, train_predicates, args.tile_size, base.shape[1], numeric_attrs)
            split_count += stats["splits"]
            saved_bytes += stats["estimated_bytes_saved"]
            group_sizes = stats["group_sizes"]
        else:
            group_sizes = [len(region_ids)]
        grouped_parts.append(region_ids)
        for group_size in group_sizes:
            group_offsets.append(group_offsets[-1] + group_size)
            for start in range(0, group_size, args.tile_size):
                feature_tile_row_offsets.append(
                    feature_tile_row_offsets[-1] + min(args.tile_size, group_size - start))
    geometry_order = np.concatenate(geometry_parts).astype(np.uint32, copy=False)
    existing_order = np.concatenate(existing_order_parts).astype(np.uint32, copy=False)
    feature_members = np.concatenate(grouped_parts).astype(np.uint32, copy=False)
    geometry_tile_row_offsets = [0]
    for region_id in range(len(region_offsets) - 1):
        region_size = int(region_offsets[region_id + 1] - region_offsets[region_id])
        for start in range(0, region_size, args.tile_size):
            geometry_tile_row_offsets.append(
                geometry_tile_row_offsets[-1] + min(args.tile_size, region_size - start))

    truth = np.fromfile(args.truth, dtype="<i8").reshape(-1, 10)
    n_eval = min(len(query), len(truth))
    truth = truth[:n_eval]
    qv = query[:n_eval]
    # Match the current routing hierarchy by first selecting the 64 nearest coarse centroids.
    coarse_of_region = coarse_region.astype(np.int32)
    valid_truth = truth >= 0
    truth_regions = np.full_like(truth, -1, dtype=np.int32)
    truth_regions[valid_truth] = node_region[truth[valid_truth].astype(np.int64)]
    routed = route_top_regions(qv, region_centers, coarse_of_region, outer_centers,
                               args.max_coarse, args.device, top_regions=32)
    bounds_lo, bounds_hi, pivot_ids = build_region_bounds(
        base, region_offsets, geometry_order, coarse_of_region, outer_centers, args.seed)
    shared_pivots = base[pivot_ids].astype(np.float64)
    region_tag_union = np.zeros(len(region_centers), dtype=np.uint64)
    for rid in range(len(region_centers)):
        start, end = int(region_offsets[rid]), int(region_offsets[rid + 1])
        region_tag_union[rid] = np.bitwise_or.reduce(
            row_tags[geometry_order[start:end]], initial=np.uint64(0))

    checkpoints = (1, 2, 4, 8, 16, 32)
    coverage = {k: [] for k in checkpoints}
    all_local = {k: [] for k in checkpoints}
    cost_stats = {
        layout: {k: {name: [] for name in ("eligible_rows", "surviving_tiles", "bytes")}
                 for k in checkpoints}
        for layout in ("geometry", "feature")
    }
    family_coverage: dict[str, dict[int, list[float]]] = {}
    family_all_local: dict[str, dict[int, list[bool]]] = {}
    family_feature_bytes: dict[str, dict[int, list[int]]] = {}
    pred_reject, distance_reject, both_reject = [], [], []
    for qi in range(n_eval):
        predicate = all_predicates[qi]
        if len(predicate) > 1:
            family = "bounded_dnf"
        elif predicate[0].ranges and predicate[0].tags:
            family = "tag_plus_range"
        elif predicate[0].ranges:
            family = "numeric_range"
        elif len(predicate[0].tags) == 1:
            family = "one_tag"
        elif len(predicate[0].tags) == 2:
            family = "two_tag_and"
        else:
            family = f"{len(predicate[0].tags)}_tag_and"
        family_coverage.setdefault(family, {k: [] for k in checkpoints})
        family_all_local.setdefault(family, {k: [] for k in checkpoints})
        family_feature_bytes.setdefault(family, {k: [] for k in checkpoints})
        order = routed[qi]
        gt_row_regions = truth_regions[qi][truth_regions[qi] >= 0].tolist()
        eligible_total = 0
        cumulative = {"geometry": [0, 0], "feature": [0, 0]}
        scanned = set()
        for rank, raw_rid in enumerate(order, start=1):
            rid = int(raw_rid)
            scanned.add(rid)
            lo, hi = int(region_offsets[rid]), int(region_offsets[rid + 1])
            geom_ids = geometry_order[lo:hi]
            feat_ids = feature_members[lo:hi]
            eligible_total += int(exact_predicate_mask(geom_ids, row_tags, predicate, numeric_attrs).sum())
            for layout, ids in (("geometry", geom_ids), ("feature", feat_ids)):
                _, survivors, bytes_read = tile_work(
                    ids, row_tags, predicate, numeric_attrs, args.tile_size, base.shape[1])
                cumulative[layout][0] += survivors
                cumulative[layout][1] += bytes_read
            if rank in checkpoints:
                covered_true_ids = sum(int(rid in scanned) for rid in gt_row_regions)
                coverage[rank].append(covered_true_ids / max(1, len(gt_row_regions)))
                all_local[rank].append(covered_true_ids == len(gt_row_regions))
                family_coverage[family][rank].append(covered_true_ids / max(1, len(gt_row_regions)))
                family_all_local[family][rank].append(covered_true_ids == len(gt_row_regions))
                for layout in ("geometry", "feature"):
                    cost_stats[layout][rank]["eligible_rows"].append(eligible_total)
                    cost_stats[layout][rank]["surviving_tiles"].append(cumulative[layout][0])
                    cost_stats[layout][rank]["bytes"].append(cumulative[layout][1])
                family_feature_bytes[family][rank].append(cumulative["feature"][1])

        # Conservative lower-bound oracle diagnostic for regions outside the first two.
        query = qv[qi].astype(np.float64)
        pivots = np.concatenate((outer_centers[coarse_of_region].astype(np.float64)[:, None, :],
                                 np.broadcast_to(shared_pivots,
                                                 (len(region_centers), 4, base.shape[1]))), axis=1)
        q_to_pivot = np.sqrt(np.sum((pivots - query[None, None, :]) ** 2, axis=2))
        lower = np.maximum(0.0, np.maximum(bounds_lo - q_to_pivot, q_to_pivot - bounds_hi)).max(axis=1)
        lower = np.maximum(0.0, np.nextafter(lower, -np.inf))
        gt_ids = truth[qi][truth[qi] >= 0]
        kth = np.inf
        if len(gt_ids) == 10:
            delta = base[int(gt_ids[-1])].astype(np.float64) - query
            kth = float(np.sqrt(np.dot(delta, delta)))
        remaining = np.ones(len(region_centers), dtype=bool)
        remaining[order[:2]] = False
        possible = np.zeros(len(region_centers), dtype=bool)
        for clause in predicate:
            req = 0
            for tag in clause.tags:
                req |= 1 << tag
            clause_possible = (region_tag_union & np.uint64(req)) == np.uint64(req)
            if clause.ranges and numeric_attrs is not None:
                for col, low, high in clause.ranges:
                    for rid in range(len(region_centers)):
                        ids = geometry_order[int(region_offsets[rid]):int(region_offsets[rid + 1])]
                        vals = numeric_attrs[col, ids]
                        vals = vals[np.isfinite(vals)]
                        clause_possible[rid] &= bool(vals.size and vals.max() >= low and vals.min() <= high)
            possible |= clause_possible
        denominator = max(1, int(remaining.sum()))
        reject_p = remaining & ~possible
        reject_d = remaining & (lower > kth)
        pred_reject.append(float(reject_p.sum()) / denominator)
        distance_reject.append(float(reject_d.sum()) / denominator)
        both_reject.append(float((reject_p | reject_d).sum()) / denominator)

    oracle = {
        "region_route": "FP32 region centroid L2 within the 64 nearest coarse centroids",
        "coverage_by_prefix": {
            str(k): {"mean_true_top10_fraction": float(np.mean(coverage[k])),
                     "queries_all_true_neighbors_local": float(np.mean(all_local[k]))}
            for k in checkpoints
        },
        "local_scan_cost_by_prefix": {
            layout: {str(k): {metric: float(np.mean(cost_stats[layout][k][metric]))
                              for metric in ("eligible_rows", "surviving_tiles", "bytes")}
                     for k in checkpoints}
            for layout in ("geometry", "feature")
        },
        "by_filter_family": {
            family: {
                "coverage_by_prefix": {
                    str(k): {"mean_true_top10_fraction": float(np.mean(family_coverage[family][k])),
                             "queries_with_all_true_neighbors_local": float(np.mean(family_all_local[family][k]))}
                    for k in checkpoints
                },
                "feature_layout_mean_bytes_by_prefix": {
                    str(k): float(np.mean(family_feature_bytes[family][k])) for k in checkpoints
                },
            }
            for family in sorted(family_coverage)
        },
        "remaining_region_rejection_after_two_regions": {
            "predicate_summary_only_fraction": float(np.mean(pred_reject)),
            "distance_bounds_only_fraction": float(np.mean(distance_reject)),
            "either_bound_fraction": float(np.mean(both_reject)),
            "bounds": "outward-rounded Euclidean intervals to the coarse centroid and 4 fixed base-vector pivots",
            "shared_pivot_original_ids": pivot_ids.tolist(),
        },
    }

    (args.output / "node_region.u32").write_bytes(node_region.astype("<u4").tobytes())
    train_ids.astype("<u4").tofile(args.output / "development_query_ids.u32")
    region_offsets.astype("<u4").tofile(args.output / "region_offsets.u32")
    geometry_order.astype("<u4").tofile(args.output / "region_members_geometry.u32")
    existing_order.astype("<u4").tofile(args.output / "region_members_existing_order.u32")
    feature_members.astype("<u4").tofile(args.output / "region_members_feature.u32")
    np.asarray(geometry_tile_row_offsets, dtype="<u4").tofile(
        args.output / "region_tile_row_offsets_geometry.u32")
    np.asarray(geometry_tile_row_offsets, dtype="<u4").tofile(
        args.output / "region_tile_row_offsets_existing_order.u32")
    np.asarray(feature_tile_row_offsets, dtype="<u4").tofile(
        args.output / "region_tile_row_offsets_feature.u32")
    region_centers.astype("<f4").tofile(args.output / "region_centroids.f32")
    np.asarray(coarse_region, dtype="<u2").tofile(args.output / "region_coarse.u16")
    np.asarray(group_offsets, dtype="<u4").tofile(args.output / "feature_group_offsets.u32")
    report = {
        "schema": "feature_region_study_v1",
        "dataset_rows": int(len(base)),
        "query_count": int(n_eval),
        "query_sample_count": int(len(train_predicates)),
        "filter_sample_source": "base frequencies and quantiles" if args.no_query_log else "development query log",
        "development_query_id_count": int(len(train_ids)),
        "development_query_ids_sha256": sha256_file(args.output / "development_query_ids.u32"),
        "region_target": int(args.region_target),
        "tile_size": int(args.tile_size),
        "regions": int(len(region_centers)),
        "mean_region_size": float(len(base) / len(region_centers)),
        "region_size_min": int(np.min(np.diff(region_offsets))),
        "region_size_max": int(np.max(np.diff(region_offsets))),
        "layout": "geometry-only" if args.geometry_only else "feature-grouped",
        "feature_splits": int(split_count),
        "estimated_build_filter_bytes_saved": int(saved_bytes),
        "oracle": oracle,
        "hashes": {
            "base_fbin": sha256_file(args.dataset / "base.fbin"),
            "base_spmat": sha256_file(args.dataset / "base.spmat"),
            "query_dnf": sha256_file(args.query_dnf),
            "truth": sha256_file(args.truth),
        },
    }
    (args.output / "study.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
