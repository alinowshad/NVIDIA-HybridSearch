"""Independent trace-reader regressions, including attributes above one word."""
from importlib.machinery import SourceFileLoader
from pathlib import Path
import numpy as np
from feature_region_study import Clause

study = SourceFileLoader("bridge_empty_study_tests", str(
    Path(__file__).with_name("36_bridge_empty_row_study.py"))).load_module()


def test_row_match_same_row_conjunction_and_high_attribute():
    words = np.zeros((2, 4), dtype=np.uint64)
    words[0, [0, 2]] = np.uint64(1) << np.uint64(3)
    words[1, [1, 2]] = np.uint64(1) << np.uint64(1)
    result = study.row_match(np.array([0, 1, 2, 3, 0xffffffff], np.uint32),
                             words, [Clause((3, 65), ())], None)
    np.testing.assert_array_equal(result, [False, False, True, False, False])


def test_row_match_inclusive_nan_mixed_or():
    words = np.array([[1, 0, 1, 0]], dtype=np.uint64)
    numbers = np.array([[1, 2, np.nan, 4]], dtype=np.float32)
    pred = [Clause((0,), ((0, 1, 1),)), Clause((), ((0, 4, 4),))]
    np.testing.assert_array_equal(study.row_match(np.arange(4, dtype=np.uint32),
        words, pred, numbers), [True, False, False, True])


def test_native_descriptor_layout_and_popcount():
    native = study.descriptors([[Clause((65,), ((0, 1, 2),))]])
    assert native.dtype.itemsize == 328
    assert native[0]["clauses"][0]["cats"][0] == 65
    np.testing.assert_array_equal(study.popcount(np.array([0, 3, 0xffffffff], np.uint32)),
                                  [0, 2, 32])


def test_exhaustive_truth_uses_stable_dataset_ids_for_ties():
    vectors = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)
    queries = np.array([[0, 0]], np.float32)
    words = np.ones((1, 4), np.uint64)
    truth, counts = study.exact_truth(vectors, queries, words, None, [[([0], [])]])
    np.testing.assert_array_equal(truth[0], [0, 1, 2, 3, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(counts, [4])


def test_experiment_family_labels_distinguish_numeric_and_mixed():
    assert study.bench.query_family([Clause((), ((0, 0, 1),))]) == "numeric_only"
    assert study.bench.query_family([Clause((1,), ((0, 0, 1),))]) == "tag_plus_range"
    assert study.bench.query_family([Clause((1,), ()), Clause((), ((0, 0, 1),))]) == "mixed_dnf"
