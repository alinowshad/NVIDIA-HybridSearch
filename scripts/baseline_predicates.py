"""Independent CPU validation of the released bounded-DNF input format."""
import struct
import numpy as np


def read_dnf(path):
    data = path.read_bytes()
    offset = 0
    def take(fmt):
        nonlocal offset
        size = struct.calcsize(fmt)
        value = struct.unpack_from(fmt, data, offset)
        offset += size
        return value
    (count,) = take('<I')
    result = []
    for _ in range(count):
        (clause_count,) = take('<I')
        if not 1 <= clause_count <= 4:
            raise ValueError('DNF requires 1..4 clauses')
        clauses = []
        for _ in range(clause_count):
            (nc,) = take('<I')
            if nc > 8:
                raise ValueError('At most eight categorical conditions per clause')
            cats = take('<' + 'I' * nc)
            (nr,) = take('<I')
            if nr > 2:
                raise ValueError('At most two numeric ranges per clause')
            ranges = [take('<Iff') for _ in range(nr)]
            if any(not np.isfinite(lo) or not np.isfinite(hi) or lo > hi for _, lo, hi in ranges):
                raise ValueError('Ranges require finite ordered FP32 endpoints')
            clauses.append((cats, ranges))
        result.append(clauses)
    if offset != len(data):
        raise ValueError('Trailing bytes in DNF')
    return result


def read_numeric(path, n):
    with path.open('rb') as f:
        rows, columns = struct.unpack('<II', f.read(8))
        data = np.fromfile(f, dtype='<f4')
    if rows != n or data.size != rows * columns or not np.all(np.isfinite(data)):
        raise ValueError('Invalid numeric column file')
    return data.reshape(columns, rows)


def matches(ids, clauses, pointers, attributes, numeric=None):
    result = np.zeros(len(ids), dtype=bool)
    for cats, ranges in clauses:
        current = np.array([set(cats).issubset(set(attributes[pointers[i]:pointers[i+1]]))
                            for i in ids], dtype=bool)
        for col, lo, hi in ranges:
            if numeric is None or col >= len(numeric):
                raise ValueError('Missing numeric column')
            current &= (numeric[col, ids] >= lo) & (numeric[col, ids] <= hi)
        result |= current
    return result


def family(clauses):
    if len(clauses) > 1:
        return 'mixed_dnf'
    cats, ranges = clauses[0]
    if ranges:
        return 'tag_plus_range' if cats else 'numeric_only'
    if len(cats) == 1:
        return 'one_tag'
    if len(cats) == 2:
        return 'two_tag_and'
    return 'categorical_and'
