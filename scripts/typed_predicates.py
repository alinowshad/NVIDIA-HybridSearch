"""Typed predicate semantics and conservative block summaries.

Missing values and floating NaNs use SQL three-valued logic. A row is returned
by a filter only when its expression evaluates to TRUE. Scalar comparisons on
missing values produce UNKNOWN. NOT preserves UNKNOWN. Equality to an unknown
category is FALSE for present values. Empty IN and contains-any sets are FALSE,
while contains-all with an empty set is TRUE.

The evaluator is an independent CPU reference. It is not yet wired to the
current CUDA descriptor, whose serving fast path remains bounded DNF over
categorical bitplanes and FP32 ranges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Iterable, Mapping


class Truth(IntEnum):
    FALSE = 0
    TRUE = 1
    UNKNOWN = 2


@dataclass(frozen=True)
class Field:
    kind: str
    multi_valued: bool = False


def _is_missing(value: Any, field: Field) -> bool:
    if value is None:
        return True
    return field.kind == "float" and isinstance(value, float) and math.isnan(value)


def _as_truth(value: bool) -> Truth:
    return Truth.TRUE if value else Truth.FALSE


def _not(value: Truth) -> Truth:
    if value == Truth.UNKNOWN:
        return Truth.UNKNOWN
    return Truth.FALSE if value == Truth.TRUE else Truth.TRUE


def _and(values: Iterable[Truth]) -> Truth:
    saw_unknown = False
    for value in values:
        if value == Truth.FALSE:
            return Truth.FALSE
        saw_unknown |= value == Truth.UNKNOWN
    return Truth.UNKNOWN if saw_unknown else Truth.TRUE


def _or(values: Iterable[Truth]) -> Truth:
    saw_unknown = False
    for value in values:
        if value == Truth.TRUE:
            return Truth.TRUE
        saw_unknown |= value == Truth.UNKNOWN
    return Truth.UNKNOWN if saw_unknown else Truth.FALSE


def _validate_field(schema: Mapping[str, Field], name: str, op: str) -> Field:
    try:
        field = schema[name]
    except KeyError as exc:
        raise ValueError(f"Unknown field {name!r}") from exc
    if op in {"contains-any", "contains-all"} and not field.multi_valued:
        raise ValueError(f"Operator {op} requires a multi-valued field: {name}")
    scalar_ops = {"eq", "in", "range", "lt", "le", "gt", "ge", "is-null", "is-not-null"}
    if op in scalar_ops and field.multi_valued:
        raise ValueError(f"Scalar operator {op} cannot be used on multi-valued field {name}")
    return field


def _numeric(value: Any, field: Field) -> int | float:
    if field.kind in {"int", "uint", "timestamp"}:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field.kind} values must be Python integers")
        if field.kind == "uint" and value < 0:
            raise ValueError("unsigned integer values cannot be negative")
        return value
    if field.kind == "float":
        return float(value)
    raise TypeError(f"Ordered comparison is not supported for {field.kind}")


def _typed_equal(left: Any, right: Any, field: Field) -> bool:
    if field.kind == "bool":
        return type(left) is bool and type(right) is bool and left is right
    if field.kind in {"int", "uint", "timestamp"}:
        if isinstance(left, bool) or isinstance(right, bool):
            return False
        if not isinstance(left, int) or not isinstance(right, int):
            return False
        return left == right
    if field.kind == "float":
        if isinstance(left, bool) or isinstance(right, bool):
            return False
        try:
            lhs = float(left)
            rhs = float(right)
        except (TypeError, ValueError):
            return False
        return not math.isnan(lhs) and not math.isnan(rhs) and lhs == rhs
    # Keep dictionary codes, strings, and booleans distinct. Python otherwise
    # considers values such as True and 1 equal.
    return type(left) is type(right) and left == right


def _eval_atom(row: Mapping[str, Any], atom: Mapping[str, Any], schema: Mapping[str, Field],
               custom_operators: Mapping[str, Any]) -> Truth:
    op = str(atom["op"]).lower()
    name = str(atom["field"])
    field = _validate_field(schema, name, op)
    value = row.get(name)
    if op == "is-null":
        return _as_truth(_is_missing(value, field))
    if op == "is-not-null":
        return _as_truth(not _is_missing(value, field))
    custom = custom_operators.get(op)
    if custom is not None:
        result = custom(value, atom)
        return result if isinstance(result, Truth) else _as_truth(bool(result))
    if _is_missing(value, field):
        return Truth.UNKNOWN

    if op in {"eq", "in"}:
        choices = [atom["value"]] if op == "eq" else list(atom.get("values", ()))
        if not choices:
            return Truth.FALSE
        if any(choice is None for choice in choices):
            non_null_choices = [choice for choice in choices if choice is not None]
        else:
            non_null_choices = choices
        if any(_typed_equal(value, choice, field) for choice in non_null_choices):
            return Truth.TRUE
        if any(choice is None or (field.kind == "float" and isinstance(choice, float) and math.isnan(choice))
               for choice in choices):
            return Truth.UNKNOWN
        return Truth.FALSE
    if op in {"contains-any", "contains-all"}:
        choices = list(atom.get("values", ()))
        values = list(value)
        if op == "contains-any":
            return _as_truth(any(_typed_equal(item, choice, field)
                                 for item in values for choice in choices))
        return _as_truth(all(any(_typed_equal(item, choice, field) for item in values)
                             for choice in choices))

    v = _numeric(value, field)
    if op == "range":
        lo = _numeric(atom["lo"], field)
        hi = _numeric(atom["hi"], field)
        if lo > hi:
            return Truth.FALSE
        lower_ok = v >= lo if atom.get("closed_lo", True) else v > lo
        upper_ok = v <= hi if atom.get("closed_hi", True) else v < hi
        return _as_truth(lower_ok and upper_ok)
    if op in {"lt", "le", "gt", "ge"}:
        bound = _numeric(atom["value"], field)
        result = {"lt": v < bound, "le": v <= bound, "gt": v > bound, "ge": v >= bound}[op]
        return _as_truth(result)
    raise ValueError(f"Unsupported predicate operator {op!r}")


def evaluate(expr: Mapping[str, Any], row: Mapping[str, Any], schema: Mapping[str, Field],
             custom_operators: Mapping[str, Any] | None = None) -> Truth:
    custom = custom_operators or {}
    if "and" in expr:
        return _and(evaluate(child, row, schema, custom) for child in expr["and"])
    if "or" in expr:
        return _or(evaluate(child, row, schema, custom) for child in expr["or"])
    if "not" in expr:
        return _not(evaluate(expr["not"], row, schema, custom))
    return _eval_atom(row, expr, schema, custom)


@dataclass(frozen=True)
class ColumnSummary:
    field: Field
    has_null: bool
    has_non_null: bool
    minimum: int | float | None = None
    maximum: int | float | None = None
    values: frozenset[Any] | None = None


def summarize(rows: list[Mapping[str, Any]], schema: Mapping[str, Field], distinct_limit: int = 256) -> dict[str, ColumnSummary]:
    result: dict[str, ColumnSummary] = {}
    for name, field in schema.items():
        raw = [row.get(name) for row in rows]
        non_null = [value for value in raw if not _is_missing(value, field)]
        has_null = len(non_null) != len(raw)
        if field.multi_valued:
            # A union is useful for contains-any. It cannot prove contains-all,
            # so the latter's block test deliberately remains conservative.
            flattened = set().union(*(set(value) for value in non_null)) if non_null else set()
            values = frozenset(flattened) if len(flattened) <= distinct_limit else None
            result[name] = ColumnSummary(field, has_null, bool(non_null), values=values)
        elif field.kind in {"int", "uint", "float", "timestamp"} and non_null:
            vals = [_numeric(value, field) for value in non_null]
            result[name] = ColumnSummary(field, has_null, True, min(vals), max(vals))
        else:
            values_set = set(non_null)
            values = frozenset(values_set) if len(values_set) <= distinct_limit else None
            result[name] = ColumnSummary(field, has_null, bool(non_null), values=values)
    return result


def _atom_possible_values(summary: ColumnSummary, atom: Mapping[str, Any]) -> set[Truth]:
    op = str(atom["op"]).lower()
    field = summary.field
    if op == "is-null":
        possible = {Truth.TRUE} if summary.has_null else set()
        if summary.has_non_null:
            possible.add(Truth.FALSE)
        return possible
    if op == "is-not-null":
        possible = {Truth.FALSE} if summary.has_null else set()
        if summary.has_non_null:
            possible.add(Truth.TRUE)
        return possible

    possible: set[Truth] = set()
    if summary.has_null:
        possible.add(Truth.UNKNOWN)
    if not summary.has_non_null:
        return possible

    if op in {"eq", "in"}:
        choices = {atom["value"]} if op == "eq" else set(atom.get("values", ()))
        if not choices:
            possible.add(Truth.FALSE)
        elif summary.values is None or not summary.values.isdisjoint(choices):
            possible.add(Truth.TRUE)
            possible.add(Truth.FALSE)
        else:
            possible.add(Truth.FALSE)
        return possible
    if op == "contains-any":
        choices = set(atom.get("values", ()))
        if summary.values is None or not summary.values.isdisjoint(choices):
            possible.add(Truth.TRUE)
        possible.add(Truth.FALSE)
        return possible
    if op == "contains-all":
        choices = set(atom.get("values", ()))
        if not choices:
            possible.add(Truth.TRUE)
        else:
            # Union membership cannot prove that values coexist on one row.
            possible.update((Truth.TRUE, Truth.FALSE))
        return possible

    if op in {"lt", "le", "gt", "ge", "range"}:
        lo = summary.minimum
        hi = summary.maximum
        if lo is None or hi is None:
            return {Truth.TRUE, Truth.FALSE, Truth.UNKNOWN}
        if op == "range":
            query_lo = _numeric(atom["lo"], field)
            query_hi = _numeric(atom["hi"], field)
            closed_lo = atom.get("closed_lo", True)
            closed_hi = atom.get("closed_hi", True)
            if query_lo > query_hi:
                possible.add(Truth.FALSE)
            elif hi > query_lo or (closed_lo and hi == query_lo):
                if lo < query_hi or (closed_hi and lo == query_hi):
                    possible.add(Truth.TRUE)
            if lo < query_lo or hi > query_hi:
                possible.add(Truth.FALSE)
            return possible
        bound = _numeric(atom["value"], field)
        if op in {"lt", "le"}:
            can_true = lo < bound if op == "lt" else lo <= bound
            can_false = hi >= bound if op == "lt" else hi > bound
        else:
            can_true = hi > bound if op == "gt" else hi >= bound
            can_false = lo <= bound if op == "gt" else lo < bound
        if can_true:
            possible.add(Truth.TRUE)
        if can_false:
            possible.add(Truth.FALSE)
        return possible
    # Unknown/custom operators may match. Keeping all truth values is safe.
    return {Truth.TRUE, Truth.FALSE, Truth.UNKNOWN}


def _possible(expr: Mapping[str, Any], summaries: Mapping[str, ColumnSummary]) -> set[Truth]:
    if "and" in expr:
        current = {Truth.TRUE}
        for child in expr["and"]:
            right = _possible(child, summaries)
            current = {_and((left, r)) for left in current for r in right}
        return current
    if "or" in expr:
        current = {Truth.FALSE}
        for child in expr["or"]:
            right = _possible(child, summaries)
            current = {_or((left, r)) for left in current for r in right}
        return current
    if "not" in expr:
        return {_not(value) for value in _possible(expr["not"], summaries)}
    name = str(expr.get("field", ""))
    summary = summaries.get(name)
    if summary is None:
        return {Truth.TRUE, Truth.FALSE, Truth.UNKNOWN}
    return _atom_possible_values(summary, expr)


def block_may_match(expr: Mapping[str, Any], summaries: Mapping[str, ColumnSummary]) -> bool:
    """Return True whenever the block may contain a row that evaluates TRUE."""
    return Truth.TRUE in _possible(expr, summaries)
