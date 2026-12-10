#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typed_predicates import Field, Truth, block_may_match, evaluate, summarize


class TestTypedPredicates(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = {
            "active": Field("bool"),
            "category": Field("category"),
            "tags": Field("category", multi_valued=True),
            "score": Field("float"),
            "timestamp": Field("timestamp"),
        }
        self.rows = [
            {"active": True, "category": "red", "tags": ["red", "ball"],
             "score": 4.5, "timestamp": 2**60 + 3},
            {"active": False, "category": "blue", "tags": ["red"],
             "score": float("nan"), "timestamp": 2**60 + 4},
            {"active": None, "category": None, "tags": None,
             "score": None, "timestamp": None},
            {"active": True, "category": "green", "tags": ["ball"],
             "score": 3.5, "timestamp": 2**60 + 5},
        ]

    def test_conjunction_requires_same_row(self) -> None:
        expr = {"and": [
            {"field": "tags", "op": "contains-any", "values": ["red"]},
            {"field": "tags", "op": "contains-any", "values": ["ball"]},
        ]}
        self.assertEqual(evaluate(expr, self.rows[0], self.schema), Truth.TRUE)
        self.assertEqual(evaluate(expr, self.rows[1], self.schema), Truth.FALSE)
        self.assertEqual(evaluate(expr, self.rows[3], self.schema), Truth.FALSE)

    def test_three_valued_null_logic_and_explicit_null_operators(self) -> None:
        comparison = {"field": "category", "op": "eq", "value": "red"}
        self.assertEqual(evaluate(comparison, self.rows[2], self.schema), Truth.UNKNOWN)
        self.assertEqual(evaluate({"not": comparison}, self.rows[2], self.schema), Truth.UNKNOWN)
        self.assertEqual(evaluate({"field": "category", "op": "is-null"}, self.rows[2], self.schema), Truth.TRUE)
        self.assertEqual(evaluate({"field": "category", "op": "is-not-null"}, self.rows[2], self.schema), Truth.FALSE)
        self.assertEqual(evaluate({"field": "score", "op": "is-null"}, self.rows[1], self.schema), Truth.TRUE)

    def test_set_and_range_endpoints_and_timestamp_precision(self) -> None:
        self.assertEqual(evaluate({"field": "category", "op": "in", "values": []}, self.rows[0], self.schema), Truth.FALSE)
        self.assertEqual(evaluate({"field": "tags", "op": "contains-all", "values": []}, self.rows[0], self.schema), Truth.TRUE)
        ts = 2**60 + 3
        self.assertEqual(evaluate({"field": "timestamp", "op": "eq", "value": ts}, self.rows[0], self.schema), Truth.TRUE)
        self.assertEqual(evaluate({"field": "timestamp", "op": "range", "lo": ts, "hi": ts,
                                   "closed_lo": True, "closed_hi": True}, self.rows[0], self.schema), Truth.TRUE)
        self.assertEqual(evaluate({"field": "score", "op": "range", "lo": 4.5, "hi": 4.5}, self.rows[0], self.schema), Truth.TRUE)

    def test_unknown_category_and_mixed_boolean_expression(self) -> None:
        unknown = {"field": "category", "op": "eq", "value": "not-in-dictionary"}
        self.assertEqual(evaluate(unknown, self.rows[0], self.schema), Truth.FALSE)
        expr = {"or": [
            {"and": [{"field": "active", "op": "eq", "value": True}, unknown]},
            {"not": {"field": "category", "op": "eq", "value": "blue"}},
        ]}
        for row in self.rows:
            self.assertIsInstance(evaluate(expr, row, self.schema), Truth)

    def test_conservative_block_summary_has_no_false_negative(self) -> None:
        expressions = [
            {"and": [
                {"field": "category", "op": "in", "values": ["red", "blue"]},
                {"field": "score", "op": "range", "lo": 4.0, "hi": 5.0},
            ]},
            {"not": {"field": "category", "op": "eq", "value": "missing"}},
            {"field": "timestamp", "op": "ge", "value": 2**60 + 4},
            {"field": "tags", "op": "contains-all", "values": ["red", "ball"]},
        ]
        summary = summarize(self.rows, self.schema)
        for expr in expressions:
            matches = [row for row in self.rows if evaluate(expr, row, self.schema) == Truth.TRUE]
            if matches:
                self.assertTrue(block_may_match(expr, summary), expr)

    def test_boolean_null_comparison_is_unknown(self) -> None:
        self.assertEqual(evaluate({"field": "active", "op": "eq", "value": True}, self.rows[2], self.schema), Truth.UNKNOWN)
        self.assertEqual(evaluate({"field": "active", "op": "eq", "value": 1}, self.rows[0], self.schema), Truth.FALSE)

    def test_null_literal_and_dictionary_value_type_semantics(self) -> None:
        self.assertEqual(evaluate({"field": "category", "op": "eq", "value": None}, self.rows[0], self.schema), Truth.UNKNOWN)
        self.assertEqual(evaluate({"field": "category", "op": "in", "values": ["red", None]}, self.rows[0], self.schema), Truth.TRUE)
        self.assertEqual(evaluate({"field": "category", "op": "in", "values": [None]}, self.rows[1], self.schema), Truth.UNKNOWN)
        self.assertEqual(evaluate({"field": "category", "op": "eq", "value": 1}, self.rows[0], self.schema), Truth.FALSE)

    def test_custom_exact_operator_has_conservative_default_block_test(self) -> None:
        expr = {"field": "score", "op": "custom-bucket", "bucket": 4}
        exact = lambda value, atom: value is not None and not math.isnan(value) and int(value) == atom["bucket"]
        evaluator = {"custom-bucket": exact}
        self.assertEqual(evaluate(expr, self.rows[0], self.schema, evaluator), Truth.TRUE)
        summary = summarize(self.rows, self.schema)
        self.assertTrue(block_may_match(expr, summary))


if __name__ == "__main__":
    unittest.main()
