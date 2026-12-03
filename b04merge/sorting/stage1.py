"""Weighted, deterministic ellipsoid DBSCAN for distinct A parameter triples."""

from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from .grouping import unique_numeric_rows


RADIUS_SQUARED = 1.0 + 1e-12
NEAR_CELLS = sorted(product(range(-2, 3), repeat=3),
                    key=lambda delta: (sum(value ** 2 for value in delta), delta))
CLUSTER_COLUMNS = ['scenario_id', 'coarse_id', 'pulse_count', 'param1_min', 'param1_max',
                   'param2_min', 'param2_max', 'param3_min', 'param3_max']


def stage1(a, options=None):
    options = options or {}
    axes = np.array(options.get('dbscanEps', (60.0, 0.45, 45.0)), dtype=np.float64)
    min_pulses = options.get('dbscanMinPulses', 20)
    if axes.shape != (3,) or not np.isfinite(axes).all() or np.any(axes <= 0):
        raise ValueError('dbscanEps must contain three finite positive axes')
    if min_pulses < 2 or int(min_pulses) != min_pulses:
        raise ValueError('dbscanMinPulses must be an integer of at least two')
    coarse_id = np.zeros(a['numPulses'], dtype=np.uint16)
    params = [a[name] for name in ('param1', 'param2', 'param3')]
    valid = np.logical_and.reduce([np.isfinite(column) for column in params])
    unique_counts = np.zeros(len(a['scenarios']), dtype=np.int64)
    cluster_rows = []
    for code, scene in enumerate(a['scenarios'], start=1):
        in_scene = valid & (a['scenarioCode'] == code)
        if not in_scene.any():
            continue
        points, membership, weights = unique_numeric_rows(*(column[in_scene] for column in params))
        unique_counts[code - 1] = len(points)
        xyz = (points.astype(np.float64) - points[0].astype(np.float64)) / axes
        labels = _cluster_unique(xyz, weights, min_pulses)
        positive = labels > 0
        if not positive.any():
            continue
        mass = np.bincount(labels, weights)
        total_first_param = np.bincount(labels, weights * points[:, 0])
        order = np.argsort(total_first_param[1:] / mass[1:], kind='stable') + 1
        start = len(cluster_rows) + 1
        if start + len(order) - 1 > np.iinfo(np.uint16).max:
            raise ValueError('Too many coarse clusters')
        remap = np.zeros(len(order) + 1, dtype=np.uint16)
        remap[order] = np.arange(start, start + len(order))
        coarse_id[in_scene] = remap[labels[membership]]
        for tag in order:
            cluster = points[labels == tag]
            bounds = np.column_stack([cluster.min(axis=0), cluster.max(axis=0)]).ravel().astype(float)
            cluster_rows.append((scene, remap[tag], int(mass[tag]), *bounds))
    return {
        'coarse_id': coarse_id,
        'is_noise': coarse_id == 0,
        'clusters': pd.DataFrame(cluster_rows, columns=CLUSTER_COLUMNS),
        'uniqueGridRule': {'eps': axes, 'minPulses': min_pulses},
        'uniqueTripleCount': unique_counts,
    }


def _cluster_unique(xyz, weights, min_pulses):
    # All points in a half-radius cell are mutual neighbors.
    coords = np.floor(2 * xyz / np.sqrt(RADIUS_SQUARED)).astype(np.int64)
    keys, cell, cell_sizes = unique_numeric_rows(*coords.T)
    cell_count = len(keys)
    splits = np.cumsum(cell_sizes)[:-1]
    bins = np.split(np.argsort(cell, kind='stable'), splits)
    cell_mass = np.bincount(cell, weights)
    by_key = {tuple(key): i for i, key in enumerate(keys)}

    @lru_cache(maxsize=None)
    def neighbors(index):
        x, y, z = map(int, keys[index])
        return [other for dx, dy, dz in NEAR_CELLS
                if (other := by_key.get((x + dx, y + dy, z + dz))) is not None]

    core = cell_mass[cell] >= min_pulses
    for index in np.flatnonzero(cell_mass < min_pulses):
        others = [other for other in neighbors(index) if other != index]
        for point in bins[index]:
            mass = cell_mass[index]
            for other in others:
                hits = _within_radius(xyz[bins[other]], xyz[point])
                mass += weights[bins[other][hits]].sum()
                if mass >= min_pulses:
                    core[point] = True
                    break

    labels = np.zeros(len(xyz), dtype=np.int32)
    if not core.any():
        return labels
    core_bins = [indices[core[indices]] for indices in bins]
    occupied = [index for index, indices in enumerate(core_bins) if indices.size]
    core_xyz = {index: xyz[core_bins[index]] for index in occupied}
    parent = list(range(cell_count))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index in occupied:
        for other in neighbors(index):
            if other <= index or other not in core_xyz:
                continue
            left, right = root(index), root(other)
            if left != right and _any_contact(core_xyz[index], core_xyz[other]):
                parent[right] = left

    label_for_root = {}
    for index in sorted(occupied, key=lambda i: core_bins[i][0]):
        tag = label_for_root.setdefault(root(index), len(label_for_root) + 1)
        labels[core_bins[index]] = tag

    for point in np.flatnonzero(~core):
        best = len(label_for_root) + 1
        for other in neighbors(cell[point]):
            if other not in core_xyz:
                continue
            tag = labels[core_bins[other][0]]
            if tag < best and _within_radius(core_xyz[other], xyz[point]).any():
                best = tag
        if best <= len(label_for_root):
            labels[point] = best
    return labels


def _within_radius(points, point):
    return np.sum((points - point) ** 2, axis=1) <= RADIUS_SQUARED


def _any_contact(left, right):
    lo_left, hi_left = left.min(axis=0), left.max(axis=0)
    lo_right, hi_right = right.min(axis=0), right.max(axis=0)
    min_gap = np.maximum(0, np.maximum(lo_left - hi_right, lo_right - hi_left))
    if np.sum(min_gap ** 2) > RADIUS_SQUARED:
        return False
    max_gap = np.maximum(abs(hi_left - lo_right), abs(lo_left - hi_right))
    if np.sum(max_gap ** 2) <= RADIUS_SQUARED:
        return True
    if len(left) < len(right):
        left, right = right, left
        lo_left, hi_left = lo_right, hi_right
    if len(left) <= 32:
        return any(_within_radius(left, point).any() for point in right)
    axis = int(np.argmax(hi_left - lo_left))
    lower = left[:, axis] <= (hi_left[axis] + lo_left[axis]) / 2
    if lower.all() or not lower.any():
        mid = len(left) // 2
        return _any_contact(left[:mid], right) or _any_contact(left[mid:], right)
    return _any_contact(left[lower], right) or _any_contact(left[~lower], right)
