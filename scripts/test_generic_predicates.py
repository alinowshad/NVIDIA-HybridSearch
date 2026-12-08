#!/usr/bin/env python3
"""Unit tests for the generic multi-attribute predicate engine utilities and invariants."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from common_ordering import write_spmat_csr, read_spmat_csr


def generic_attr_bloom12(attr_id: int, bloom_k: int = 2) -> int:
    """Exact Python mirror of navix_generic::generic_attr_bloom12."""
    x = (attr_id ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ (x >> 13)) & 0xFFFFFFFF
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    b1 = x % 12
    if bloom_k <= 1:
        return 1 << b1
    b2 = (b1 + 1 + ((x >> 8) % 11)) % 12
    return (1 << b1) | (1 << b2)


def generic_attr_bloom32(attr_id: int, bloom_k: int = 3) -> int:
    """Exact Python mirror of navix_generic::generic_attr_bloom32."""
    x = (attr_id ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ (x >> 13)) & 0xFFFFFFFF
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    b1 = x & 31
    if bloom_k <= 1:
        return 1 << b1
    b2 = (b1 + 1 + ((x >> 5) % 31)) & 31
    m = (1 << b1) | (1 << b2)
    if bloom_k >= 3:
        b3 = (b2 + 1 + ((x >> 13) % 31)) & 31
        m |= 1 << b3
    return m


def write_query_dnf(
    path: Path,
    queries_dnf: list[list[tuple[list[int], list[tuple[int, float, float]]]]],
) -> None:
    """
    Write binary DNF query file read by read_query_dnf_strict():
      <I n_queries
      for each query:
        <I num_clauses (1..4)
        for each clause:
          <I n_cat, n_cat * <I attr_id
          <I n_rng, n_rng * <Iff (col_idx, lo, hi)
    """
    chunks: list[bytes] = [struct.pack("<I", len(queries_dnf))]
    for clauses in queries_dnf:
        if not (1 <= len(clauses) <= 4):
            raise ValueError(f"DNF num_clauses must be in [1, 4], got {len(clauses)}")
        chunks.append(struct.pack("<I", len(clauses)))
        for cats, rngs in clauses:
            if len(cats) > 8 or len(rngs) > 2:
                raise ValueError(f"Clause exceeds limits: n_cat={len(cats)}, n_rng={len(rngs)}")
            chunks.append(struct.pack("<I", len(cats)))
            if cats:
                chunks.append(struct.pack(f"<{len(cats)}I", *[int(c) for c in cats]))
            chunks.append(struct.pack("<I", len(rngs)))
            for col_idx, lo, hi in rngs:
                chunks.append(struct.pack("<Iff", int(col_idx), float(lo), float(hi)))
    Path(path).write_bytes(b"".join(chunks))


def write_base_num_attrs(path: Path, data_soa: np.ndarray) -> None:
    """Write [uint32 n_base, uint32 n_cols, float32 data[n_cols, n_base]]."""
    arr = np.ascontiguousarray(data_soa, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError("data_soa must be 2D [n_cols, n_base]")
    n_cols, n_base = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", int(n_base), int(n_cols)))
        arr.tofile(f)


def write_query_ranges(path: Path, col_idx: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    """Write [uint32 n_queries, uint32 n_clauses, (uint32 col, float32 lo, float32 hi)...]."""
    c = np.ascontiguousarray(col_idx, dtype="<u4")
    l = np.ascontiguousarray(lo, dtype="<f4")
    h = np.ascontiguousarray(hi, dtype="<f4")
    if c.ndim != 2 or l.shape != c.shape or h.shape != c.shape:
        raise ValueError("col_idx, lo, hi must be matching 2D [n_queries, n_clauses]")
    n_q, n_c = c.shape
    dt = np.dtype([("col", "<u4"), ("lo", "<f4"), ("hi", "<f4")])
    rec = np.empty((n_q, n_c), dtype=dt)
    rec["col"] = c
    rec["lo"] = l
    rec["hi"] = h
    with open(path, "wb") as f:
        f.write(struct.pack("<II", int(n_q), int(n_c)))
        rec.tofile(f)


class TestGenericPredicates(unittest.TestCase):
    def test_bloom12_zero_false_negatives_multiword_and(self) -> None:
        rng = np.random.default_rng(42)
        for bloom_k in (1, 2):
            for _ in range(500):
                base_attrs = rng.choice(256, size=int(rng.integers(1, 6)), replace=False)
                q_k = int(rng.integers(1, min(4, len(base_attrs)) + 1))
                q_attrs = rng.choice(base_attrs, size=q_k, replace=False)
                base_sig = 0
                for a in base_attrs:
                    base_sig |= generic_attr_bloom12(int(a), bloom_k)
                q_sig = 0
                for a in q_attrs:
                    q_sig |= generic_attr_bloom12(int(a), bloom_k)
                self.assertEqual(base_sig & q_sig, q_sig)

    def test_multiword_spmat_roundtrip_256_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi256.spmat"
            indptr = np.array([0, 2, 5], dtype=np.int64)
            indices = np.array([3, 199, 0, 64, 255], dtype=np.int32)
            write_spmat_csr(p, 2, 256, indptr, indices)
            nrow, ncol, r_indptr, r_indices, _ = read_spmat_csr(p)
            self.assertEqual(nrow, 2)
            self.assertEqual(ncol, 256)
            np.testing.assert_array_equal(r_indptr, indptr)
            np.testing.assert_array_equal(r_indices, indices)

    def test_numeric_binary_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base_num.bin"
            p_rng = Path(td) / "query_ranges.bin"
            data = np.array([[0.1, 0.5, 0.9], [10.0, 20.0, 30.0]], dtype=np.float32)
            write_base_num_attrs(p_base, data)
            raw = p_base.read_bytes()
            n_base, n_cols = struct.unpack("<II", raw[:8])
            self.assertEqual((n_base, n_cols), (3, 2))
            loaded = np.frombuffer(raw[8:], dtype="<f4").reshape(n_cols, n_base)
            np.testing.assert_allclose(loaded, data)

            cols = np.array([[0, 0xFFFFFFFF], [1, 0]], dtype=np.uint32)
            los = np.array([[0.2, 0.0], [15.0, 0.0]], dtype=np.float32)
            his = np.array([[0.8, 0.0], [25.0, 1.0]], dtype=np.float32)
            write_query_ranges(p_rng, cols, los, his)
            raw_r = p_rng.read_bytes()
            n_q, n_c = struct.unpack("<II", raw_r[:8])
            self.assertEqual((n_q, n_c), (2, 2))
            self.assertEqual(len(raw_r), 8 + 2 * 2 * 12)

    def test_bloom32_zero_false_negatives_and_dnf(self) -> None:
        rng = np.random.default_rng(123)
        for bloom_k in (1, 2, 3):
            for _ in range(500):
                base_attrs = rng.choice(512, size=int(rng.integers(1, 8)), replace=False)
                base_sig = 0
                for a in base_attrs:
                    base_sig |= generic_attr_bloom32(int(a), bloom_k)
                # Build a 2-clause DNF where clause 1 is guaranteed satisfied by base_attrs
                c0_attrs = rng.choice(512, size=2, replace=False)
                c1_attrs = rng.choice(base_attrs, size=min(2, len(base_attrs)), replace=False)
                q0 = 0
                for a in c0_attrs:
                    q0 |= generic_attr_bloom32(int(a), bloom_k)
                q1 = 0
                for a in c1_attrs:
                    q1 |= generic_attr_bloom32(int(a), bloom_k)
                self.assertTrue(((base_sig & q0) == q0) or ((base_sig & q1) == q1))

    def test_query_dnf_binary_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "query_dnf.bin"
            q_dnf = [
                [([1, 7], []), ([3], [(0, 0.25, 0.75)])],
                [([12], [(0, 0.0, 0.5), (1, 10.0, 20.0)])],
            ]
            write_query_dnf(p, q_dnf)
            raw = p.read_bytes()
            off = 0
            (n_q,) = struct.unpack_from("<I", raw, off)
            off += 4
            self.assertEqual(n_q, 2)
            # Query 0
            (nc0,) = struct.unpack_from("<I", raw, off)
            off += 4
            self.assertEqual(nc0, 2)
            (k0,) = struct.unpack_from("<I", raw, off)
            off += 4
            cats0 = list(struct.unpack_from(f"<{k0}I", raw, off))
            off += 4 * k0
            (r0,) = struct.unpack_from("<I", raw, off)
            off += 4
            self.assertEqual((cats0, r0), ([1, 7], 0))
            (k1,) = struct.unpack_from("<I", raw, off)
            off += 4
            cats1 = list(struct.unpack_from(f"<{k1}I", raw, off))
            off += 4 * k1
            (r1,) = struct.unpack_from("<I", raw, off)
            off += 4
            col, lo, hi = struct.unpack_from("<Iff", raw, off)
            off += 12
            self.assertEqual((cats1, r1, col), ([3], 1, 0))
            self.assertAlmostEqual(lo, 0.25)
            self.assertAlmostEqual(hi, 0.75)

    def test_hop2_bloom64_zero_false_negatives(self) -> None:
        rng = np.random.default_rng(999)
        for num_attrs in (50, 256):
            def bit64(a: int) -> int:
                if num_attrs <= 64:
                    return 1 << (a & 63)
                x = (a ^ 0x9E3779B9) & 0xFFFFFFFF
                x = (x ^ (x >> 16)) & 0xFFFFFFFF
                x = (x * 0x85EBCA6B) & 0xFFFFFFFF
                x = (x ^ (x >> 13)) & 0xFFFFFFFF
                x = (x * 0xC2B2AE35) & 0xFFFFFFFF
                x = (x ^ (x >> 16)) & 0xFFFFFFFF
                return 1 << (x & 63)

            for _ in range(200):
                # 32 neighbors of bridge b
                h2 = 0
                chosen_nb = int(rng.integers(0, 32))
                chosen_attrs = []
                for nb in range(32):
                    nb_attrs = rng.choice(num_attrs, size=int(rng.integers(1, 5)), replace=False)
                    for a in nb_attrs:
                        h2 |= bit64(int(a))
                    if nb == chosen_nb:
                        chosen_attrs = [int(a) for a in nb_attrs]
                q_attrs = rng.choice(chosen_attrs, size=min(2, len(chosen_attrs)), replace=False)
                qm = 0
                for a in q_attrs:
                    qm |= bit64(int(a))
                self.assertEqual(h2 & qm, qm)


if __name__ == "__main__":
    unittest.main()
