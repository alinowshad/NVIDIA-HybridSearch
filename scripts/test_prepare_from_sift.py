#!/usr/bin/env python3
"""Unit and integration tests for standalone SIFT -> CAGRA v6 preparation pipeline."""
from __future__ import annotations

import importlib
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common_ordering import (  # noqa: E402
    MISSING_ID,
    parse_cagra_graph_offset,
    permute_cagra_index,
    read_fbin,
    read_fvecs,
    read_spmat_csr,
    write_cagra_v6_index,
    write_fbin,
)

prep = importlib.import_module("00_prepare_from_sift")


def _write_fvecs(path: Path, arr: np.ndarray) -> None:
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    rows, dim = arr_f32.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for i in range(rows):
            f.write(struct.pack("<i", dim))
            arr_f32[i].tofile(f)


class TestPrepareFromSift(unittest.TestCase):
    def test_case1_fvecs_conversion_and_existing_fbin_reuse(self) -> None:
        """Edge Case 1: Converts .fvecs -> .fbin accurately; reuses existing .fbin directly."""
        rng = np.random.default_rng(11)
        base = rng.normal(size=(40, 16)).astype(np.float32)
        queries = rng.normal(size=(8, 16)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw_sift"
            ds_dir = tmp_path / "dataset"
            _write_fvecs(raw_dir / "sift_base.fvecs", base)
            _write_fvecs(raw_dir / "sift_query.fvecs", queries)

            np.testing.assert_allclose(read_fvecs(raw_dir / "sift_base.fvecs"), base)
            loaded_b, loaded_q = prep.ensure_fbin_pair(ds_dir, raw_sift_dir=raw_dir)
            np.testing.assert_allclose(loaded_b, base)
            np.testing.assert_allclose(loaded_q, queries)
            np.testing.assert_allclose(read_fbin(ds_dir / "base.fbin"), base)
            np.testing.assert_allclose(read_fbin(ds_dir / "query.fbin"), queries)

            # Now overwrite raw_dir with zeros and ensure existing .fbin in ds_dir is reused directly
            _write_fvecs(raw_dir / "sift_base.fvecs", np.zeros_like(base))
            reused_b, reused_q = prep.ensure_fbin_pair(ds_dir, raw_sift_dir=raw_dir)
            np.testing.assert_allclose(reused_b, base)
            np.testing.assert_allclose(reused_q, queries)

    def test_case2_missing_spmat_deterministic_generation(self) -> None:
        """Edge Case 2: Generates deterministic single-tag CSR .spmat files when absent."""
        with tempfile.TemporaryDirectory() as tmp:
            ds1 = Path(tmp) / "ds1"
            ds2 = Path(tmp) / "ds2"
            ds1.mkdir()
            ds2.mkdir()
            (b_off1, b_ids1), qt1 = prep.ensure_spmat_pair(ds1, n_base=100, n_queries=25, num_tags=12, seed=42)
            (b_off2, b_ids2), qt2 = prep.ensure_spmat_pair(ds2, n_base=100, n_queries=25, num_tags=12, seed=42)

            np.testing.assert_array_equal(b_off1, b_off2)
            np.testing.assert_array_equal(b_ids1, b_ids2)
            np.testing.assert_array_equal(qt1, qt2)
            self.assertTrue(np.all((b_ids1 >= 0) & (b_ids1 < 12)))
            self.assertTrue(np.all((qt1 >= 0) & (qt1 < 12)))

            rows, cols, off, ids, vals = read_spmat_csr(ds1 / "base.spmat")
            self.assertEqual((rows, cols), (100, 12))
            self.assertIsNone(vals)
            np.testing.assert_array_equal(off, np.arange(101, dtype=np.int64))
            np.testing.assert_array_equal(ids, b_ids1)

    def test_case3_filtered_truth_pads_sparse_tags_with_minus_one(self) -> None:
        """Edge Case 3: Tags with < 10 matching base vectors pad remaining slots with -1."""
        rng = np.random.default_rng(22)
        base = rng.normal(size=(15, 8)).astype(np.float32)
        queries = rng.normal(size=(4, 8)).astype(np.float32)
        # Tag 0 has 12 vectors, Tag 1 has 3 vectors, Tag 2 has 0 vectors
        base_tags = np.array([0] * 12 + [1] * 3, dtype=np.int32)
        query_tags = np.array([0, 1, 2, 1], dtype=np.int32)

        truth = prep.compute_filtered_top10_truth(
            base, base_tags, queries, query_tags, num_tags=5, topk=10
        )
        self.assertEqual(truth.shape, (4, 10))
        self.assertEqual(truth.dtype, np.int64)
        # Query 0 (tag 0): 10 valid IDs in [0, 11]
        self.assertTrue(np.all((truth[0] >= 0) & (truth[0] < 12)))
        self.assertEqual(len(set(truth[0].tolist())), 10)
        # Query 1 & 3 (tag 1): 3 valid IDs in [12, 14], 7 padded with -1
        for qi in (1, 3):
            self.assertEqual(set(truth[qi, :3].tolist()), {12, 13, 14})
            self.assertTrue(np.all(truth[qi, 3:] == -1))
        # Query 2 (tag 2): 0 valid IDs, all -1
        self.assertTrue(np.all(truth[2] == -1))

    def test_case4_portable_host_runtime_fallbacks(self) -> None:
        """Edge Case 4: Host runtime falls back to GPU 0 and allows standalone/omitted manifest."""
        hpp = (REPO_ROOT / "kernel" / "host_runtime_utils.hpp").read_text(encoding="utf-8")
        self.assertNotIn("abdel" + "rhman", hpp)
        self.assertNotIn("my" + "server", hpp)
        self.assertNotIn("is not visible", hpp)
        self.assertIn("target_dev = 0;", hpp)
        self.assertIn("if (requested_manifest.empty())", hpp)
        self.assertIn('bm.find("standalone")', hpp)

        build_sh = (REPO_ROOT / "build.sh").read_text(encoding="utf-8")
        self.assertIn('"standalone": true', build_sh)

    def test_case5_end_to_end_prepare_and_cagra_v6_roundtrip(self) -> None:
        """Edge Case 5: Full 00_prepare_from_sift.py --cpu-graph + parse_cagra_graph_offset + permute."""
        rng = np.random.default_rng(77)
        n_base, n_q, dim = 64, 12, 16
        base = rng.normal(size=(n_base, dim)).astype(np.float32)
        queries = rng.normal(size=(n_q, dim)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            ds_dir = tmp_path / "data"
            art_dir = tmp_path / "artifacts"
            _write_fvecs(raw_dir / "sift_base.fvecs", base)
            _write_fvecs(raw_dir / "sift_query.fvecs", queries)

            script = SCRIPTS_DIR / "00_prepare_from_sift.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--raw-sift-dir", str(raw_dir),
                    "--dataset", str(ds_dir),
                    "--artifacts-dir", str(art_dir),
                    "--n-coarse", "8",
                    "--num-tags", "6",
                    "--degree", "32",
                    "--intermediate-degree", "48",
                    "--seed", "42",
                    "--cpu-graph",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            idx_path = art_dir / "cagra_index.bin"
            self.assertTrue(idx_path.is_file())
            self.assertTrue((art_dir / "centroids.f32").is_file())
            self.assertTrue((art_dir / "assignments.u32").is_file())
            self.assertTrue((art_dir / "tag_only_prefix_truth.i64").is_file())

            rows, deg, graph_off, _ = parse_cagra_graph_offset(idx_path)
            self.assertEqual((rows, deg), (n_base, 32))
            with idx_path.open("rb") as f:
                f.seek(graph_off)
                graph = np.fromfile(f, dtype="<u4", count=rows * deg).reshape(rows, deg)
            self.assertTrue(np.all(graph < n_base))
            for u in range(n_base):
                self.assertNotIn(u, graph[u].tolist())

            # Verify permute_cagra_index works cleanly on the generated index
            b_order = rng.permutation(n_base).astype(np.int64)
            old_to_new = np.empty(n_base, dtype=np.uint32)
            old_to_new[b_order] = np.arange(n_base, dtype=np.uint32)
            perm_path = art_dir / "cagra_perm.bin"
            permute_cagra_index(idx_path, perm_path, b_order, old_to_new)
            p_rows, p_deg, p_off, _ = parse_cagra_graph_offset(perm_path)
            self.assertEqual((p_rows, p_deg), (n_base, 32))
            with perm_path.open("rb") as f:
                f.seek(p_off)
                p_graph = np.fromfile(f, dtype="<u4", count=p_rows * p_deg).reshape(p_rows, p_deg)
            np.testing.assert_array_equal(p_graph, old_to_new[graph[b_order]])

            # Also verify write_cagra_v6_index directly with MISSING_ID sentinel
            g2 = graph.copy()
            g2[0, -1] = MISSING_ID
            g2_path = art_dir / "g2.bin"
            write_cagra_v6_index(g2_path, g2, dim)
            r2, d2, _, _ = parse_cagra_graph_offset(g2_path)
            self.assertEqual((r2, d2), (n_base, 32))

    def test_case6_privacy_zero_personal_references(self) -> None:
        """Edge Case 6: Repo contains zero personal or server-specific strings outside docs/."""
        terms = [
            "A" + "li",
            "W" + "u",
            "Prof" + "essor",
            "ad" + "visor",
            "Ad" + "visor",
            "abdel" + "rhman",
            "my" + "server",
        ]
        pattern = re.compile("|".join(terms))
        excluded_dirs = {"docs", ".git", "__pycache__", "build"}
        matches = []
        for p in REPO_ROOT.rglob("*"):
            if any(part in excluded_dirs for part in p.parts):
                continue
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line}")
        self.assertEqual(matches, [], msg="Found personal/server strings:\n" + "\n".join(matches))

    def test_case7_cagra_reverse_edge_symmetrization(self) -> None:
        """Edge Case 7: Reverse-edge symmetrization injects rank-prioritized reverse edges without duplicates/self-loops."""
        # 8 nodes, degree 4 -> keep_fwd = 2, up to 2 reverse slots
        # Node 0 has forward edges [1, 2, 3, 4], and nodes 5, 6, 7 all point to 0 at different ranks:
        #   node 7 points to 0 at rank 0 (highest priority)
        #   node 5 points to 0 at rank 1
        #   node 6 points to 0 at rank 2
        fwd = np.array(
            [
                [1, 2, 3, 4],
                [2, 3, 4, 5],
                [3, 4, 5, 6],
                [4, 5, 6, 7],
                [5, 6, 7, 1],
                [6, 0, 1, 2],  # rank 1 -> 0
                [7, 1, 0, 2],  # rank 2 -> 0
                [0, 1, 2, 3],  # rank 0 -> 0
            ],
            dtype=np.uint32,
        )
        sym = prep.symmetrize_cagra_graph(fwd)
        self.assertEqual(sym.shape, fwd.shape)
        # Node 0 keeps top 2 forward edges [1, 2], then gets top 2 reverse edges [7 (rank 0), 5 (rank 1)]
        self.assertEqual(sym[0].tolist(), [1, 2, 7, 5])
        # Verify invariants across all nodes: no self-loops, no duplicates, valid IDs
        for u in range(fwd.shape[0]):
            row = sym[u].tolist()
            self.assertNotIn(u, row)
            self.assertEqual(len(set(row)), len(row))
            self.assertTrue(all(0 <= nb < fwd.shape[0] for nb in row))

    def test_case8_multitag_leaf_seed_table_fills_all_tags(self) -> None:
        """Edge Case 8: Multi-tag CSR fills leaf seed slots for secondary tags, not just tag 0."""
        leaf_mod = importlib.import_module("04_build_leaf_seed_table")
        base = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        centroids = np.array([[0.0, 0.0]], dtype=np.float32)
        assignments = np.array([0, 0], dtype=np.int32)
        # Vector 0 has tags [3, 17, 41]; Vector 1 has tag [5]
        b_off = np.array([0, 3, 4], dtype=np.int64)
        b_ids = np.array([3, 17, 41, 5], dtype=np.int32)
        table = leaf_mod.build_leaf_seed_table(
            base, (b_off, b_ids), centroids, assignments, leaves_per_cluster=1, n_iters=2
        )
        self.assertEqual(int(table[0, 3, 0]), 0)
        self.assertEqual(int(table[0, 17, 0]), 0)
        self.assertEqual(int(table[0, 41, 0]), 0)
        self.assertEqual(int(table[0, 5, 0]), 1)
        self.assertEqual(int(table[0, 0, 0]), int(MISSING_ID))


if __name__ == "__main__":
    unittest.main()
