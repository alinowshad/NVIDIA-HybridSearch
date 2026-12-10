#!/usr/bin/env python3
"""Run a full original-order batch with a selected bridge-processing variant."""
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from common_ordering import read_fbin, read_spmat_csr, evaluate_recall_at_10, sha256_file
from baseline_predicates import read_dnf, read_numeric, matches, family


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--binary', type=Path)
    ap.add_argument('--variant', choices=('baseline', 'disabled', 'serial', 'compact', 'numeric-safe'), default='baseline')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--expected-base', type=int, default=1000000)
    ap.add_argument('--expected-queries', type=int, default=10000)
    args = ap.parse_args()
    if args.binary is None:
        args.binary = Path('baseline/build/search_b_corrected' if args.variant == 'baseline' else 'build/search_b_compact')
    config = json.loads(args.config.read_text())
    paths = {k: (args.config.resolve().parent / v).resolve() for k, v in config.items()}
    dataset = paths['dataset']
    base = read_fbin(dataset / 'base.fbin')
    query = read_fbin(dataset / 'query.fbin')
    if base.shape != (args.expected_base, 128) or query.shape != (args.expected_queries, 128):
        raise ValueError('Input shapes differ from the requested complete workload')
    n, attrs, pointers, attribute_ids, _ = read_spmat_csr(dataset / 'base.spmat')
    if n != len(base):
        raise ValueError('Attribute rows and vectors differ')
    predicates = read_dnf(paths['query_dnf'])
    truth = np.fromfile(paths['truth'], dtype='<i8').reshape(len(query), 10)
    if len(predicates) != len(query) or np.any((truth < -1) | (truth >= n)):
        raise ValueError('Predicate count or truth IDs are invalid')
    numeric = read_numeric(paths['numeric'], n) if 'numeric' in paths else None
    args.output.mkdir(parents=True, exist_ok=False)
    native = args.output.resolve() / 'native'
    command = [str(args.binary.resolve()), '--dataset', str(dataset), '--index', str(paths['index']),
               '--ground-truth', str(paths['truth']), '--output', str(native),
               '--run-name', args.output.name, '--seed-mode', 'guided', '--timing-mode', 'complete-batch',
               '--arm-id', 'B', '--block-id', '0', '--protocol-sha256',
               'beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b',
               '--queries', str(len(query)), '--itopk', '64', '--seed-pickup', '32', '--cap', '24',
               '--search-width', '4', '--emit-cap', '76', '--warmup', '2', '--repetitions', '5',
               '--strict-unsorted-queries', '1', '--filter-mode', 'generic', '--query-dnf',
               str(paths['query_dnf']), '--edge-bits', '32', '--hop2-bloom', '0',
               '--centroids', str(paths['centroids']), '--cluster-offsets', str(paths['cluster_offsets'])]
    if args.variant != 'baseline':
        pruning = args.variant in ('serial', 'compact', 'numeric-safe')
        compaction = {'compact': 1, 'numeric-safe': 2}.get(args.variant, 0)
        command.extend(['--bridge-return-pruning', str(int(pruning)),
                        '--bridge-queue-compaction', str(compaction),
                        '--bridge-position-masks', '0', '--bridge-empty-pruning', '0',
                        '--bridge-mask-budget-mib', '256', '--bridge-mask-attribute-major', '1',
                        '--bridge-visit-trace', '0', '--local-lookup', '0', '--region-layout', 'none'])
    if numeric is not None:
        command.extend(['--base-num-attrs', str(paths['numeric'])])
    (args.output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (args.output / 'console.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    timings = json.loads((native / 'timings.json').read_text())
    predictions = np.fromfile(native / 'repetitions_ids.u32', dtype='<u4').reshape(5, len(query), 10)
    families = np.array([family(p) for p in predicates])
    records = []
    for repetition, pred in enumerate(predictions):
        violations = duplicates = short = empty = 0
        for qi, row in enumerate(pred):
            valid = row[row != 0xffffffff].astype(np.int64)
            if np.any(valid >= n):
                raise ValueError('Out-of-range output ID')
            duplicates += len(valid) - len(np.unique(valid))
            short += int(len(valid) < 10)
            empty += int(len(valid) == 0)
            violations += int(np.count_nonzero(~matches(valid, predicates[qi], pointers, attribute_ids, numeric)))
        recalls = {'mixed': evaluate_recall_at_10(pred, base, query, truth)}
        for name in sorted(set(families)):
            selected = families == name
            recalls[name] = evaluate_recall_at_10(pred[selected], base, query[selected], truth[selected])
        records.append(dict(repetition=repetition, recall_at_10_pct=recalls,
                            filter_violations=violations, duplicate_ids=duplicates,
                            short_queries=short, empty_queries=empty))
    input_paths = {**{k: v for k, v in paths.items() if k != 'dataset'},
                   **{f'dataset/{p.name}': p for p in dataset.iterdir() if p.is_file()}}
    summary = dict(variant=args.variant, timings=timings, correctness=records,
                   recall_denominator='10 per query; historical FP64 boundary-tie-aware comparison',
                   input_sha256={k: sha256_file(v) for k, v in input_paths.items()},
                   binary_sha256=sha256_file(args.binary),
                   id_restoration='offline reporting; excluded from binary caller timing')
    if 'new_to_original' in paths:
        mapping = np.fromfile(paths['new_to_original'], dtype='<u4')
        if mapping.size != n or np.unique(mapping).size != n or mapping.max() >= n:
            raise ValueError('Invalid original-ID permutation')
        restored = np.full(predictions.shape, 0xffffffff, dtype='<u4')
        valid = predictions < n
        begin = time.perf_counter()
        restored[valid] = mapping[predictions[valid]]
        summary['five_run_offline_id_restoration_ms'] = (time.perf_counter() - begin) * 1000
        restored.tofile(args.output / 'repetitions_original_ids.u32')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if any(r['filter_violations'] or r['duplicate_ids'] for r in records):
        raise SystemExit('Output correctness failure')


if __name__ == '__main__':
    main()
