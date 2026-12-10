import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
import numpy as np
from common_ordering import (write_fbin, write_spmat_csr, write_cagra_v6_index,
                             parse_cagra_graph_offset, read_fbin)
from baseline_predicates import read_dnf, matches, family
from test_generic_predicates import write_query_dnf, write_base_num_attrs


class ReleaseTests(unittest.TestCase):
    def test_independent_predicate_rows_and_inclusive_endpoints(self):
        pointers = np.array([0, 1, 2, 4])
        attributes = np.array([1, 65, 1, 65])
        numeric = np.array([[0, 1, 2]], dtype=np.float32)
        ids = np.arange(3)
        np.testing.assert_array_equal(matches(ids, [([1, 65], [])], pointers, attributes), [False, False, True])
        np.testing.assert_array_equal(matches(ids, [([1], [(0, 2, 2)])], pointers, attributes, numeric), [False, False, True])
        np.testing.assert_array_equal(matches(ids, [([1], []), ([65], [(0, 1, 1)])], pointers, attributes, numeric), [True, True, True])

    def test_runner_leaves_native_output_creation_to_binary(self):
        import run_baseline
        for variant, mode in [('baseline', 0), ('disabled', 0), ('serial', 0), ('compact', 1), ('numeric-safe', 2)]:
            with self.subTest(variant=variant):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    ds = root / 'dataset'
                    ds.mkdir()
                    base = np.zeros((10, 128), dtype=np.float32)
                    write_fbin(ds / 'base.fbin', base)
                    write_fbin(ds / 'query.fbin', base[:1])
                    write_spmat_csr(ds / 'base.spmat', 10, 1, np.arange(11), np.zeros(10, dtype=np.int32))
                    write_query_dnf(root / 'query.dnf', [[([0], [])]])
                    np.arange(10, dtype='<i8').tofile(root / 'truth.i64')
                    config = {'dataset': 'dataset', 'index': 'graph.bin', 'truth': 'truth.i64',
                              'query_dnf': 'query.dnf', 'centroids': 'centroids.f32',
                              'cluster_offsets': 'cluster_offsets.u32'}
                    for name in ('graph.bin', 'centroids.f32', 'cluster_offsets.u32', 'binary'):
                        (root / name).write_bytes(b'test')
                    (root / 'config.json').write_text(json.dumps(config))
                    def fake_run(command, **kwargs):
                        if variant != 'baseline':
                            self.assertEqual(command[command.index('--bridge-return-pruning') + 1], str(int(variant != 'disabled')))
                            self.assertEqual(command[command.index('--bridge-queue-compaction') + 1], str(mode))
                            self.assertEqual(command[command.index('--bridge-mask-attribute-major') + 1], '1')
                        native = Path(command[command.index('--output') + 1])
                        self.assertFalse(native.exists())
                        native.mkdir()
                        (native / 'timings.json').write_text('{}')
                        np.tile(np.arange(10, dtype='<u4'), (5, 1, 1)).tofile(native / 'repetitions_ids.u32')
                    argv = ['run_baseline.py', '--config', str(root / 'config.json'),
                            '--binary', str(root / 'binary'), '--output', str(root / 'run'),
                            '--expected-base', '10', '--expected-queries', '1', '--variant', variant]
                    with mock.patch.object(sys, 'argv', argv), mock.patch.object(run_baseline.subprocess, 'run', side_effect=fake_run), mock.patch('builtins.print'):
                        run_baseline.main()
                    summary = json.loads((root / 'run/summary.json').read_text())
                    self.assertEqual(len(summary['correctness']), 5)
                    self.assertEqual(summary['correctness'][0]['filter_violations'], 0)

    def test_complete_preparation_preserves_identity_and_graph_neighbor_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'dataset'
            ds.mkdir()
            rng = np.random.default_rng(42)
            base = rng.normal(size=(70, 128)).astype(np.float32)
            query = base[:2].copy()
            write_fbin(ds / 'base.fbin', base)
            write_fbin(ds / 'query.fbin', query)
            write_spmat_csr(ds / 'base.spmat', 70, 100, np.arange(71), np.arange(70))
            write_spmat_csr(ds / 'query.spmat', 2, 100, np.arange(3), np.array([0, 1]))
            centers = rng.normal(size=(256, 128)).astype('<f4')
            centers.tofile(root / 'centroids.f32')
            graph = (np.arange(70)[:, None] + np.arange(32)[None, :] + 1) % 70
            write_cagra_v6_index(root / 'graph.bin', graph, 128)
            truth = np.tile(np.arange(10), (2, 1)).astype('<i8')
            truth[1, 8:] = -1
            truth.tofile(root / 'truth.i64')
            write_query_dnf(root / 'query.dnf', [[([0], [])], [([1], [(0, 0, 69)])]])
            write_base_num_attrs(root / 'numeric.bin', np.arange(70, dtype=np.float32)[None])
            script = Path(__file__).with_name('prepare_baseline.py')
            subprocess.run([sys.executable, str(script), '--dataset', str(ds), '--index', str(root/'graph.bin'),
                            '--centroids', str(root/'centroids.f32'), '--truth', str(root/'truth.i64'),
                            '--query-dnf', str(root/'query.dnf'), '--numeric', str(root/'numeric.bin'),
                            '--output', str(root/'ordered')], check=True, capture_output=True)
            out = root / 'ordered'
            order = np.fromfile(out/'new_to_original.u32', dtype='<u4')
            inverse = np.fromfile(out/'original_to_new.u32', dtype='<u4')
            np.testing.assert_array_equal(read_fbin(out/'dataset/base.fbin'), base[order])
            np.testing.assert_array_equal(read_fbin(out/'dataset/query.fbin'), query)
            rows, degree, offset, _ = parse_cagra_graph_offset(out/'cagra_index.bin')
            actual = np.fromfile(out/'cagra_index.bin', dtype='<u4', offset=offset).reshape(rows, degree)
            np.testing.assert_array_equal(actual, inverse[graph[order]])
            actual_truth = np.fromfile(out/'truth.i64', dtype='<i8').reshape(2, 10)
            np.testing.assert_array_equal(actual_truth[truth >= 0], inverse[truth[truth >= 0]])
            np.testing.assert_array_equal(actual_truth[truth < 0], -1)
            self.assertEqual((out/'query.dnf').read_bytes(), (root/'query.dnf').read_bytes())
            self.assertTrue(json.loads((out/'baseline.json').read_text())['new_to_original'])
            self.assertEqual(family(read_dnf(out/'query.dnf')[1]), 'tag_plus_range')


if __name__ == '__main__':
    unittest.main()
