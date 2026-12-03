"""Lexicographic groups for aligned numeric columns."""

import numpy as np


def unique_numeric_rows(*columns):
    """Return sorted rows, zero-based row group IDs, and group counts."""
    columns = tuple(np.asarray(column) for column in columns)
    if not columns[0].size:
        return np.column_stack(columns), np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    order = np.lexsort(columns[::-1])
    boundary = np.zeros(len(order), dtype=bool)
    boundary[0] = True
    for column in columns:
        values = column[order]
        boundary[1:] |= values[1:] != values[:-1]
    starts = np.flatnonzero(boundary)
    first = order[starts]
    inverse = np.empty(len(order), dtype=np.intp)
    inverse[order] = np.cumsum(boundary) - 1
    return np.column_stack([column[first] for column in columns]), inverse, np.diff(starts, append=len(order))
