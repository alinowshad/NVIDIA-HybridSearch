"""Regressions for source-parent attribution in compatible bridge trace sidecars."""
from importlib.machinery import SourceFileLoader
from pathlib import Path
import numpy as np

origin = SourceFileLoader('bridge_origin_tests', str(
    Path(__file__).with_name('37_bridge_origin_study.py'))).load_module()


def test_source_parent_attribution_and_visited_causes():
    graph = np.full((6, 32), 0xffffffff, dtype=np.uint32)
    graph[0, 0] = 1
    graph[0, 1] = 2
    graph[1, [3, 19]] = [0, 4]
    graph[2, [1, 2]] = [0, 5]
    visits = np.zeros(2, dtype=origin.study.VISIT_DTYPE)
    sidecar = np.zeros(2, dtype=origin.ORIGIN_DTYPE)
    visits['bridge_id'] = [1, 2]
    visits['eligible_slots'] = [1 << 3, (1 << 1) | (1 << 2)]
    visits['new_slots'] = [0, 1 << 2]
    sidecar['source_parent'] = 0
    sidecar['visited_slots'] = [1 << 3, 1 << 1]
    sidecar['traversed_slots'] = [1 << 3, 0]
    result = origin.classify_rows(visits, sidecar, graph)
    assert result['only_eligible_destination_is_source_parent'] == 1
    assert result['visited_only_source_parent_rows'] == 1
    assert result['parent_is_eligible_destination'] == 2
    assert result['all_eligible_slots_in_traversed_hash'] == 1
    assert result['source_parent_seen_as_new_slots'] == 0
    assert result['new_mask_mismatches'] == 0
    assert result['source_edge_mismatches'] == 0
    assert origin.ORIGIN_DTYPE.itemsize == 16
    assert origin.study.VISIT_DTYPE.itemsize == 40


def test_empty_row_is_not_counted_as_parent_only():
    graph = np.full((2, 32), 0xffffffff, dtype=np.uint32)
    graph[0, 0] = 1
    visits = np.zeros(1, dtype=origin.study.VISIT_DTYPE)
    visits['bridge_id'] = 1
    sidecar = np.zeros(1, dtype=origin.ORIGIN_DTYPE)
    result = origin.classify_rows(visits, sidecar, graph)
    assert result['predicate_empty'] == 1
    assert result['only_eligible_destination_is_source_parent'] == 0
    assert result['visited_only'] == 0
