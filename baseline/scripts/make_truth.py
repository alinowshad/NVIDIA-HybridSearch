#!/usr/bin/env python3
"""Exhaustive FP64 filtered top-10 in the input ID space, with stable ID ties."""
import argparse
from pathlib import Path
import numpy as np
from baseline_predicates import read_dnf, read_numeric
from common_ordering import read_fbin, read_spmat_csr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--query-dnf', type=Path, required=True)
    ap.add_argument('--numeric', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    base = read_fbin(args.dataset/'base.fbin')
    queries = read_fbin(args.dataset/'query.fbin')
    n, categories, pointers, values, _ = read_spmat_csr(args.dataset/'base.spmat')
    if n != len(base):
        raise ValueError('Attribute and vector row counts differ')
    predicates = read_dnf(args.query_dnf)
    if len(predicates) != len(queries):
        raise ValueError('Every query requires a predicate')
    numeric = read_numeric(args.numeric, n) if args.numeric else None
    row_ids = np.repeat(np.arange(n), np.diff(pointers))
    planes = {}
    truth = np.full((len(queries), 10), -1, dtype='<i8')
    for qi, clauses in enumerate(predicates):
        eligible = np.zeros(n, dtype=bool)
        for cats, ranges in clauses:
            mask = np.ones(n, dtype=bool)
            for cat in cats:
                if cat >= categories:
                    raise ValueError('Unknown categorical ID')
                if cat not in planes:
                    plane = np.zeros(n, dtype=bool)
                    plane[row_ids[values == cat]] = True
                    planes[cat] = plane
                mask &= planes[cat]
            for col, lo, hi in ranges:
                if numeric is None or col >= len(numeric):
                    raise ValueError('Missing numeric column')
                mask &= (numeric[col] >= lo) & (numeric[col] <= hi)
            eligible |= mask
        ids = np.flatnonzero(eligible)
        distances = np.empty(len(ids), dtype=np.float64)
        for start in range(0, len(ids), 8192):
            part = ids[start:start+8192]
            difference = base[part].astype(np.float64) - queries[qi].astype(np.float64)
            distances[start:start+len(part)] = np.sum(difference*difference, axis=1)
        best = ids[np.lexsort((ids, distances))[:10]]
        truth[qi, :len(best)] = best
        if (qi+1) % 1000 == 0:
            print(f'Completed {qi+1}/{len(queries)} queries', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    truth.tofile(args.output)


if __name__ == '__main__':
    main()
