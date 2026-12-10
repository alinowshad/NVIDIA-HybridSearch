#!/usr/bin/env python3
"""Create the centroid-ordered baseline from original-ID data, graph and filtered truth."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from common_ordering import (read_fbin, read_spmat_csr, assign_nearest_centroids,
                            permute_spmat, materialize_benchmark_workspace)
from baseline_predicates import read_numeric, read_dnf
from test_generic_predicates import write_base_num_attrs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'index', 'centroids', 'truth', 'query-dnf', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--numeric', type=Path)
    args = ap.parse_args()
    base = read_fbin(args.dataset / 'base.fbin')
    query = read_fbin(args.dataset / 'query.fbin')
    if base.shape[1] != 128 or query.shape[1] != 128:
        raise ValueError('This CUDA build requires dimension 128')
    centroids = np.fromfile(args.centroids, dtype='<f4').reshape(256, 128)
    assignments = assign_nearest_centroids(base, centroids)
    parts = []
    for cluster in range(256):
        members = np.flatnonzero(assignments == cluster)
        distances = np.sum((base[members] - centroids[cluster]) ** 2, axis=1)
        parts.append(members[np.argsort(distances, kind='mergesort')])
    order = np.concatenate(parts)
    inverse = np.empty(len(base), dtype=np.uint32)
    inverse[order] = np.arange(len(base), dtype=np.uint32)
    truth = np.fromfile(args.truth, dtype='<i8').reshape(len(query), 10)
    if np.any((truth < -1) | (truth >= len(base))) or len(read_dnf(args.query_dnf)) != len(query):
        raise ValueError('Invalid original-ID truth or predicate count')
    csr = read_spmat_csr(args.dataset / 'base.spmat')
    query_csr = read_spmat_csr(args.dataset / 'query.spmat')
    new_csr = permute_spmat(*csr[:4], order, csr[4])
    args.output.mkdir(parents=True, exist_ok=False)
    materialize_benchmark_workspace(args.output, base[order], (*csr[:2], *new_csr),
                                    query, query_csr, args.index, order, inverse)
    counts = np.bincount(assignments, minlength=256)
    np.r_[0, np.cumsum(counts)].astype('<u4').tofile(args.output / 'cluster_offsets.u32')
    valid = truth >= 0
    truth[valid] = inverse[truth[valid]]
    truth.tofile(args.output / 'truth.i64')
    order.astype('<u4').tofile(args.output / 'new_to_original.u32')
    inverse.astype('<u4').tofile(args.output / 'original_to_new.u32')
    shutil.copyfile(args.centroids, args.output / 'centroids.f32')
    shutil.copyfile(args.query_dnf, args.output / 'query.dnf')
    config = dict(dataset='dataset', index='cagra_index.bin', truth='truth.i64',
                  centroids='centroids.f32', cluster_offsets='cluster_offsets.u32',
                  query_dnf='query.dnf', new_to_original='new_to_original.u32')
    if args.numeric:
        write_base_num_attrs(args.output / 'numeric.bin', read_numeric(args.numeric, len(base))[:, order])
        config['numeric'] = 'numeric.bin'
    (args.output / 'baseline.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    main()
