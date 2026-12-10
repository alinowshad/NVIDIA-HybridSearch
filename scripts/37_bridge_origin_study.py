#!/usr/bin/env python3
"""Trace bridge source parents and distinguish immediate returns from other overlap."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
study = SourceFileLoader('bridge_origin_empty_study', str(HERE / '36_bridge_empty_row_study.py')).load_module()
ORIGIN_DTYPE = np.dtype([(name, '<u4') for name in (
    'source_parent', 'visited_generation', 'visited_slots', 'traversed_slots')])


def classify_rows(visits, origins, graph):
    """Count observations at consume entry. These counters do not authorize live skips."""
    eligible = visits['eligible_slots']
    visited = origins['visited_slots']
    traversed = origins['traversed_slots']
    edges = graph[visits['bridge_id']]
    parents = origins['source_parent']
    if np.any(parents >= len(graph)):
        raise AssertionError('A consumed row has an invalid source parent')
    parent_slots = np.sum((edges == parents[:, None]).astype(np.uint32) *
                         (np.uint32(1) << np.arange(32, dtype=np.uint32)), axis=1, dtype=np.uint32)
    parent_matches = parent_slots & eligible
    nonempty = eligible != 0
    visited_only = nonempty & (visits['new_slots'] == 0)
    parent_only = nonempty & ((eligible & ~parent_matches) == 0)
    return {
        'consumed': len(visits),
        'predicate_empty': int(np.count_nonzero(~nonempty)),
        'visited_only': int(np.count_nonzero(visited_only)),
        'parent_is_eligible_destination': int(np.count_nonzero(parent_matches)),
        'only_eligible_destination_is_source_parent': int(np.count_nonzero(parent_only)),
        'visited_only_source_parent_rows': int(np.count_nonzero(visited_only & parent_only)),
        'all_eligible_slots_in_visited_hash': int(np.count_nonzero(nonempty & ((eligible & ~visited) == 0))),
        'all_eligible_slots_in_traversed_hash': int(np.count_nonzero(nonempty & ((eligible & ~traversed) == 0))),
        'eligible_slots': int(study.popcount(eligible).sum()),
        'source_parent_eligible_slots': int(study.popcount(parent_matches).sum()),
        'source_parent_seen_as_new_slots': int(study.popcount(parent_matches & visits['new_slots']).sum()),
        'visited_hash_slots': int(study.popcount(visited).sum()),
        'traversed_hash_slots': int(study.popcount(traversed).sum()),
        'source_edge_mismatches': int(np.count_nonzero(~np.any(graph[parents] == visits['bridge_id'][:, None], axis=1))),
        'new_mask_mismatches': int(np.count_nonzero(visits['new_slots'] != (eligible & ~visited & ~traversed))),
        'visited_mask_outside_eligible': int(np.count_nonzero(visited & ~eligible)),
        'traversed_mask_outside_eligible': int(np.count_nonzero(traversed & ~eligible)),
    }


def run_trace(args):
    command = study.load_command(args.command)
    command[0] = str(args.binary.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    for flag, value in (
        ('--output', args.output / 'native'), ('--run-name', args.output.name),
        ('--queries', 10000), ('--warmup', 0), ('--repetitions', 1),
        ('--bridge-visit-trace', 1), ('--dump-routed-seeds', 1),
        ('--bridge-empty-pruning', 0), ('--bridge-position-masks', 0),
        ('--region-layout', 'none'), ('--hop2-bloom', 0),
    ):
        study.bench.helpers.replace(command, flag, value)
    (args.output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (args.output / 'console.log').open('w') as log:
        subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({'trace': str(args.output / 'native')}), flush=True)


def analyze(args):
    command = study.load_command(args.command)
    n, attrs, pointers, ids, _ = study.read_spmat_csr(study.get_path(command, '--dataset') / 'base.spmat')
    queries = study.read_fbin(study.get_path(command, '--dataset') / 'query.fbin')
    if n != 1000000 or queries.shape != (10000, 128):
        raise ValueError('Use all one million vectors and all 10,000 queries')
    predicates = study.read_dnf(study.get_path(command, '--query-dnf'))
    if len(predicates) != 10000:
        raise ValueError('A predicate is required for every original-order query')
    graph = study.graph_from_file(study.get_path(command, '--index'), n)
    visits = np.memmap(args.trace / 'bridge_visits.bin', mode='r', dtype=study.VISIT_DTYPE).reshape(10000, 24, 128)
    origins = np.memmap(args.trace / 'bridge_visit_origins.bin', mode='r', dtype=ORIGIN_DTYPE).reshape(visits.shape)
    aggregate = {}
    for qi in range(10000):
        family = study.bench.query_family(predicates[qi])
        selected = (visits[qi]['flags'] & 4) != 0
        counts = classify_rows(visits[qi][selected], origins[qi][selected], graph)
        totals = aggregate.setdefault(family, {'queries': 0})
        totals['queries'] += 1
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        # Source parents visible among consumed rows form a conservative subset of
        # all active parents. This observation does not identify earlier discoveries.
        for iteration in range(24):
            used = selected[iteration]
            if not np.any(used):
                continue
            records = visits[qi, iteration][used]
            source_ids = origins[qi, iteration][used]['source_parent']
            edges = graph[records['bridge_id']]
            slots = np.sum(np.isin(edges, source_ids).astype(np.uint32) *
                           (np.uint32(1) << np.arange(32, dtype=np.uint32)), axis=1, dtype=np.uint32)
            covered = (records['eligible_slots'] != 0) & ((records['eligible_slots'] & ~slots) == 0)
            totals['all_matches_in_observed_current_parents'] = totals.get('all_matches_in_observed_current_parents', 0) + int(np.count_nonzero(covered))
        if (qi + 1) % 2000 == 0:
            print(f'Analyzed {qi + 1} original-order queries', flush=True)
    for totals in aggregate.values():
        for key in ('source_edge_mismatches', 'new_mask_mismatches',
                    'visited_mask_outside_eligible', 'traversed_mask_outside_eligible'):
            if totals[key]:
                raise AssertionError(f'{key}={totals[key]}')
        totals['row_percentages'] = {key: 100.0 * totals[key] / totals['consumed'] for key in (
            'predicate_empty', 'visited_only', 'parent_is_eligible_destination',
            'only_eligible_destination_is_source_parent', 'visited_only_source_parent_rows',
            'all_eligible_slots_in_visited_hash', 'all_eligible_slots_in_traversed_hash',
            'all_matches_in_observed_current_parents')}
    hashes = {name: study.sha256_file(args.trace / name) for name in (
        'bridge_visits.bin', 'bridge_visit_origins.bin')}
    output = {'families': aggregate, 'trace_sha256': hashes,
        'measurement': 'Instrumented full-workload observation, with no live pruning',
        'limitations': ['Warp consume-entry snapshots can overlap.',
            'Visited hashes can reset within a query. Generation tags identify worker query lifetimes.',
            'Current-parent coverage uses parents represented by consumed bridge rows.',
            'Parent-only rows require predicate or destination metadata before loading to become removable.',
            'No production QPS or millisecond saving is inferred from these counts.']}
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2), flush=True)



def replay(args):
    """Equal trace-read overhead oracle study. Decisions are unavailable online."""
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import cupy as cp
    command = study.load_command(args.command)
    dataset = study.get_path(command, '--dataset')
    n, attrs, pointers, ids, _ = study.read_spmat_csr(dataset / 'base.spmat')
    if n != 1000000 or study.read_fbin(dataset / 'query.fbin').shape != (10000, 128):
        raise ValueError('Oracle replay requires the entire 1M/10K workload')
    graph = study.graph_from_file(study.get_path(command, '--index'), n)
    predicates = study.read_dnf(study.get_path(command, '--query-dnf'))
    words = study.bench.metrics.bench17.build_base_words_from_csr(n, attrs, pointers, ids)
    numeric = study.bench.helpers.read_numeric(study.get_path(command, '--base-num-attrs'), n) if '--base-num-attrs' in command else np.zeros(1, np.float32)
    visits = np.memmap(args.trace / 'bridge_visits.bin', mode='r', dtype=study.VISIT_DTYPE).reshape(10000, 24, 128)
    origins = np.memmap(args.trace / 'bridge_visit_origins.bin', mode='r', dtype=ORIGIN_DTYPE).reshape(visits.shape)
    compact, decisions, starts = [], [], [0]
    for qi in range(10000):
        for iteration in range(24):
            selected = (visits[qi, iteration]['flags'] & 4) != 0
            rows = visits[qi, iteration][selected]
            sidecar = origins[qi, iteration][selected]
            order = np.argsort(rows['consume_order'], kind='stable')
            rows, sidecar = rows[order], sidecar[order]
            edges = graph[rows['bridge_id']]
            parent_slots = np.sum((edges == sidecar['source_parent'][:, None]).astype(np.uint32) *
                (np.uint32(1) << np.arange(32, dtype=np.uint32)), axis=1, dtype=np.uint32)
            empty = rows['eligible_slots'] == 0
            parent_only = ~empty & ((rows['eligible_slots'] & ~parent_slots) == 0) & (rows['new_slots'] == 0)
            visited_only = ~empty & (rows['new_slots'] == 0)
            reasons = empty.astype(np.uint32) | (parent_only.astype(np.uint32) << 1) | (visited_only.astype(np.uint32) << 2)
            if np.any(rows['emitted_slots'][reasons != 0]) or np.any(rows['reserved'][reasons != 0]):
                raise AssertionError('An oracle-skipped row contributed a successful visited insertion')
            compact.append(rows)
            decisions.append(reasons)
            starts.append(starts[-1] + len(rows))
    compact = np.concatenate(compact)
    decisions = np.concatenate(decisions)
    planes = np.zeros((words.shape[0] * 64, (n + 31) // 32), np.uint32)
    for tag in range(len(planes)):
        bits = ((words[tag // 64] >> np.uint64(tag % 64)) & 1).astype(np.uint8)
        planes[tag] = np.packbits(bits, bitorder='little').view('<u4')
    source = r"""
#include "generic_predicate.cuh"
extern "C" __global__ void replay_origins(const volatile unsigned* trace,
    const volatile unsigned* reasons, const unsigned* offsets, const unsigned* graph,
    const navix_generic::QueryPredicateDesc* predicates, const unsigned* planes,
    const float* numbers, const unsigned* before, unsigned* output,
    unsigned n, unsigned words, unsigned skip) {
  unsigned task = blockIdx.x, lane = threadIdx.x;
  unsigned q = task / 24;
  for (unsigned i=lane; i<128; i+=32) output[task*128+i] = before[task*128+i];
  for (unsigned row=offsets[task]; row<offsets[task+1]; ++row) {
    // Volatile loads force identical trace and oracle-directory reads in every mode.
    unsigned id_row = trace[row*10];
    unsigned emitted = trace[row*10+3];
    unsigned first = trace[row*10+4];
    unsigned budget = trace[row*10+7];
    unsigned successful = trace[row*10+9];
    unsigned reason = reasons[row];
    if (skip & reason) continue;
    unsigned id = graph[(size_t)id_row*32+lane];
    bool match = lane < budget && id < n &&
      navix_generic::eval_generic_predicate(predicates[q], id, n, words, planes, numbers);
    unsigned live = __ballot_sync(0xffffffff, match);
    if (((emitted >> lane) & 1) && ((live >> lane) & 1)) {
      unsigned rank = __popc(successful & ((1u << lane)-1u));
      output[task*128+first+rank] = id;
    }
  }
}
"""
    kernel = cp.RawKernel(source, 'replay_origins', options=(
        '-std=c++17', '-ccbin=/usr/bin/g++', '-I' + str(HERE.parent / 'kernel')), backend='nvcc')
    before = np.memmap(args.trace / 'bridge_candidates_before.u32', mode='r', dtype='<u4').reshape(240000, 128)
    after = np.memmap(args.trace / 'bridge_candidates_after.u32', mode='r', dtype='<u4').reshape(before.shape)
    d_trace = cp.asarray(compact.view(np.uint32))
    d_reasons = cp.asarray(decisions)
    d_starts = cp.asarray(np.asarray(starts, dtype=np.uint32))
    d_graph = cp.asarray(np.asarray(graph))
    d_predicates = cp.asarray(study.descriptors(predicates).view(np.uint8))
    d_planes, d_numbers = cp.asarray(planes), cp.asarray(numeric)
    d_before, d_after = cp.asarray(np.asarray(before)), cp.asarray(np.asarray(after))
    output = cp.empty(before.shape, dtype=cp.uint32)
    timings = {mode: [] for mode in (0, 1, 3, 5)}
    kernel_args = (d_trace, d_reasons, d_starts, d_graph, d_predicates, d_planes,
                   d_numbers, d_before, output, np.uint32(n), np.uint32((n+31)//32))
    for repetition in range(7):
        modes = (0, 1, 3, 5) if repetition % 2 == 0 else (5, 3, 1, 0)
        for mode in modes:
            begin, end = cp.cuda.Event(), cp.cuda.Event()
            begin.record()
            kernel((240000,), (32,), kernel_args + (np.uint32(mode),))
            end.record()
            end.synchronize()
            if repetition >= 2:
                timings[mode].append(float(cp.cuda.get_elapsed_time(begin, end)))
            if repetition == 2 and not bool(cp.array_equal(output, d_after)):
                raise AssertionError(f'Candidate buffer/order mismatch in oracle mode {mode}')
    median = {mode: float(np.median(value)) for mode, value in timings.items()}
    names = {0: 'all_recorded_rows', 1: 'predicate_empty_oracle',
             3: 'predicate_empty_plus_source_parent_only_oracle',
             5: 'predicate_empty_plus_all_visited_only_oracle'}
    result = {'diagnostic_only': True, 'candidate_ids_and_order_identical': True,
        'queries': 10000, 'base_vectors': n, 'warmups': 2, 'repetitions': 5,
        'rows': len(compact), 'modes': {names[mode]: {
            'raw_ms': timings[mode], 'median_ms': median[mode],
            'saved_ms_vs_replay': median[0] - median[mode],
            'oracle_rows_skipped': int(np.count_nonzero(decisions & mode))}
            for mode in timings},
        'limitations': ['Oracle decisions are known only after reading original traces.',
            'Replay fixes recorded candidate emissions and does not reexecute routing, frontier search or visited hashing.',
            'Replay scheduling differs from production. Savings cannot be subtracted from caller batch time.',
            'Both paths issue the same volatile trace and oracle-directory reads.']}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('trace', 'analyze', 'replay'))
    parser.add_argument('--command', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    if args.mode == 'trace':
        if args.binary is None:
            parser.error('trace requires --binary')
        run_trace(args)
    else:
        if args.trace is None:
            parser.error('analyze requires --trace')
        if args.mode == 'analyze':
            analyze(args)
        else:
            replay(args)


if __name__ == '__main__':
    main()
