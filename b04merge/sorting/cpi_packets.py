"""Extract indivisible discrete-PRI and jitter CPIs from sorted station pulses."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .cpi_models import ang_diff, circ_pivot, circ_trim_mean, mid_edges, nearest, percentile, round_matlab
from .stage3 import _sincosd


@dataclass
class Cpi:
    ix: np.ndarray
    n: int
    t_start: float
    t_end: float
    t_mid: float
    med_p1: float
    med_p2: float
    med_p3: float
    trim_doa: float
    mode: str
    t0: float
    p_min: float
    edges: np.ndarray
    first: np.ndarray


@dataclass
class StationPulses:
    rows: np.ndarray
    scene_positions: np.ndarray
    ts: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray
    doa: np.ndarray
    half_span: float
    cpis: list[Cpi]


def station_pris(ts):
    if ts.size < 12:
        return np.empty(0)
    dt = np.diff(ts)
    grid = round_matlab(dt * 2) / 2
    good = (dt >= 25) & (dt <= 2500) & (np.abs(dt - grid) <= 0.022)
    if np.count_nonzero(good) < 12:
        return np.empty(0)
    pri, counts = np.unique(grid[good], return_counts=True)
    return pri[counts >= max(12, round_matlab(0.002 * ts.size))]


def make_cpi(ix, ts, p1, p2, p3, doa, mode, pri, p_min):
    times = ts[ix]
    unique, first = np.unique(times, return_index=True)
    return Cpi(ix, ix.size, times[0], times[-1], 0.5 * (times[0] + times[-1]), np.median(p1[ix]),
               np.median(p2[ix]), np.median(p3[ix]), circ_trim_mean(doa[ix]), mode, pri, p_min,
               mid_edges(unique), first)


def _make_cpis(specs, ts, p1, p2, p3, doa):
    by_length = defaultdict(list)
    for pos, (ix, _, _, _) in enumerate(specs):
        by_length[ix.size].append(pos)
    cpis = [None] * len(specs)
    for size, positions in by_length.items():
        batch_size = max(1, 250_000 // size)
        for start in range(0, len(positions), batch_size):
            batch = positions[start:start + batch_size]
            indices = np.stack([specs[pos][0] for pos in batch])
            times = ts[indices]
            gap = np.diff(times, axis=1)
            distinct = np.all(gap > 0, axis=1)
            edges = np.empty((len(batch), size + 1))
            edges[:, 0], edges[:, -1] = -np.inf, np.inf
            edges[:, 1:-1] = times[:, :-1] + 0.5 * gap
            median_p1 = np.median(p1[indices], axis=1)
            median_p2 = np.median(p2[indices], axis=1)
            median_p3 = np.median(p3[indices], axis=1)
            angles = doa[indices]
            sine, cosine = _sincosd(angles)
            pivot = np.rad2deg(np.arctan2(sine.sum(axis=1), cosine.sum(axis=1)))
            offset = ang_diff(angles, pivot[:, None])
            if size >= 8:
                trim = max(1, int(0.08 * size))
                sub = np.sort(offset, axis=1)[:, trim:-trim]
                estimate = 0.5 * sub.mean(axis=1) + 0.25 * (sub[:, 0] + sub[:, -1])
            else:
                estimate = np.median(offset, axis=1)
            bearings = (pivot + estimate) % 360.0
            for row, pos in enumerate(batch):
                ix, mode, pri, p_min = specs[pos]
                if distinct[row]:
                    begin, end = times[row, 0], times[row, -1]
                    cpis[pos] = Cpi(ix, size, begin, end, 0.5 * (begin + end), median_p1[row], median_p2[row],
                                    median_p3[row], bearings[row], mode, pri, p_min, edges[row], np.arange(size))
                else:
                    cpis[pos] = make_cpi(ix, ts, p1, p2, p3, doa, mode, pri, p_min)
    return cpis


def extract_atomic_cpis(ts, p1, p2, p3, doa, pris, p_min_jitter, p_max_jitter, half_span):
    claimed = np.zeros(ts.size, dtype=bool)
    specs = []
    if len(pris) and ts.size >= 5:
        unique, first, count = np.unique(ts, return_index=True, return_counts=True)
        if unique.size >= 4:
            edges, last = mid_edges(unique), first + count - 1
            for pri in pris:
                for indices in _discrete_chains(ts, p1, p2, p3, doa, pri, half_span, edges, first, last):
                    ix = indices[~claimed[indices]]
                    if ix.size < 5:
                        continue
                    chains = (ix,)
                    if np.any(np.diff(ts[ix]) < pri - 0.06):
                        chains = split_refractory(ix, ts, p1, p3, doa, pri - 0.06, 3.05 * pri)
                    for chain in chains:
                        if chain.size >= 5 and not np.any(np.diff(ts[chain]) < pri - 0.06):
                            claimed[chain] = True
                            specs.append((chain, "ds", pri, pri - 0.5))

    if np.isfinite(p_min_jitter) and np.isfinite(p_max_jitter):
        rem = np.flatnonzero(~claimed)
        if rem.size >= 4:
            for local in _jitter_chains(ts[rem], p1[rem], p2[rem], p3[rem], doa[rem], p_min_jitter, p_max_jitter, half_span):
                ix = rem[local]
                if ix.size < 4:
                    continue
                chains = (ix,)
                if np.any(np.diff(ts[ix]) < p_min_jitter):
                    chains = split_refractory(ix, ts, p1, p3, doa, p_min_jitter, 2.05 * p_max_jitter)
                for chain in chains:
                    if chain.size >= 4 and not np.any(np.diff(ts[chain]) < p_min_jitter):
                        specs.append((chain, "jitter", np.nan, p_min_jitter))
    cpis = _make_cpis(specs, ts, p1, p2, p3, doa)
    return sorted(cpis, key=lambda packet: packet.t_start)


def _components(n, left, right):
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        # Union by size keeps the fallback bounded without a sparse graph dependency.
        parent = np.arange(n)
        size = np.ones(n, dtype=np.intp)

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for i, j in zip(left.tolist(), right.tolist()):
            a, b = find(i), find(j)
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
        raw = np.fromiter((find(i) for i in range(n)), dtype=np.intp, count=n)
        _, first, indices = np.unique(raw, return_index=True, return_inverse=True)
        order = np.argsort(first)
        lookup = np.empty(order.size, dtype=np.intp)
        lookup[order] = np.arange(order.size)
        return lookup[indices]

    graph = csr_matrix((np.ones(left.size, dtype=bool), (left, right)), shape=(n, n))
    return connected_components(graph, directed=False, return_labels=True)[1]


def _group_components(comp, minimum, fundamental_edges=None):
    counts = np.bincount(comp)
    keep = counts >= minimum
    if fundamental_edges is not None:
        fundamental_counts = np.bincount(comp[fundamental_edges], minlength=counts.size)
        keep &= fundamental_counts >= 0.65 * (counts - 1)
    members = np.flatnonzero(keep[comp])
    if not members.size:
        return []
    order = members[np.argsort(comp[members], kind="stable")]
    boundaries = np.flatnonzero(np.diff(comp[order])) + 1
    return np.split(order, boundaries)


def _coherent(p1, p2, p3, doa, source, target, half_span, param3_tol):
    return ((np.abs(p1[target] - p1[source]) <= 3.2) & (np.abs(p2[target] - p2[source]) <= 0.25)
            & (np.abs(p3[target] - p3[source]) <= param3_tol)
            & (np.abs(ang_diff(doa[target], doa[source])) <= 3.15 * half_span))


def _discrete_chains(ts, p1, p2, p3, doa, pri, half_span, edges, first, last):
    left = []
    right = []
    one_forward = np.zeros(ts.size, dtype=bool)
    one_backward = np.zeros_like(one_forward)
    for harmonic in (1, 2, 3):
        target = ts + harmonic * pri
        tol = 0.024 + 0.006 * (harmonic - 1)
        bins = nearest(edges, target)
        first_hit, last_hit = first[bins], last[bins]
        first_good = np.flatnonzero(np.abs(ts[first_hit] - target) <= tol)
        dup = np.flatnonzero((last_hit > first_hit) & (np.abs(ts[last_hit] - target) <= tol))
        i, j = np.r_[first_good, dup], np.r_[first_hit[first_good], last_hit[dup]]
        good = _coherent(p1, p2, p3, doa, i, j, half_span, 3.5)
        i, j = i[good], j[good]
        if harmonic == 1:
            if not i.size:
                return []
            one_forward[i] = True
            one_backward[j] = True
        else:
            need = ~one_forward[i] & ~one_backward[j]
            i, j = i[need], j[need]
            clean = np.ones(i.size, dtype=bool)
            for pair, mid in edge_batches(i + 1, j):
                source = i[pair]
                inside = ((np.abs(p1[mid] - p1[source]) <= 3.2) & (np.abs(p2[mid] - p2[source]) <= 0.25)
                          & (np.abs(p3[mid] - p3[source]) <= 3.5))
                clean[pair[inside]] = False
            i, j = i[clean], j[clean]
        left.append(i)
        right.append(j)
    comp = _components(ts.size, np.concatenate(left), np.concatenate(right))
    return _group_components(comp, 5, left[0])


def edge_batches(lower, upper, batch_size=250_000):
    """Yield source and target row arrays for ragged, half-open candidate spans."""
    offsets = np.r_[0, np.cumsum(np.maximum(0, upper - lower))]
    for start in range(0, int(offsets[-1]), batch_size):
        edges = np.arange(start, min(start + batch_size, offsets[-1]))
        source = np.searchsorted(offsets, edges, side="right") - 1
        yield source, lower[source] + edges - offsets[source]


def _jitter_chains(ts, p1, p2, p3, doa, p_min, p_max, half_span):
    has_forward = np.zeros(ts.size, dtype=bool)
    has_backward = np.zeros_like(has_forward)
    left, right = [], []
    for harmonic in (1, 2):
        low = np.searchsorted(ts, ts + harmonic * p_min, side="left")
        high = np.searchsorted(ts, ts + harmonic * p_max, side="right")
        high[-1] = low[-1]
        if harmonic == 2:
            high[has_forward] = low[has_forward]
        for i, j in edge_batches(low, high):
            good = _coherent(p1, p2, p3, doa, i, j, half_span, 3.8)
            if harmonic == 2:
                good &= ~has_backward[j]
            i, j = i[good], j[good]
            if harmonic == 1:
                has_forward[i], has_backward[j] = True, True
            left.append(i)
            right.append(j)
    if not any(indices.size for indices in left):
        return []
    comp = _components(ts.size, np.concatenate(left), np.concatenate(right))
    result = []
    for raw in _group_components(comp, 4):
        if np.ptp(p1[raw]) > 3.2 or np.ptp(p2[raw]) > 0.25:
            keys = round_matlab(p1[raw] / 3) * 1000 + round_matlab(p2[raw] / 0.25)
            for key in np.unique(keys):
                _append_jitter_chunks(result, raw[keys == key], ts, p_max)
        else:
            _append_jitter_chunks(result, raw, ts, p_max)
    return result


def _append_jitter_chunks(result, raw, ts, p_max):
    if raw.size < 4:
        return
    if raw.size <= 80:
        result.append(raw)
        return
    for seg in np.split(raw, np.flatnonzero(np.diff(ts[raw]) > 1.5 * p_max) + 1):
        if seg.size < 4:
            continue
        pos = 0
        while pos < seg.size:
            end = min(seg.size, pos + 80)
            if seg.size - end < 4:
                end = seg.size
            result.append(seg[pos:end])
            pos = end


def split_refractory(ix, ts_all, p1_all, p3_all, doa_all, p_min, p_max):
    ts, p1, p3, doa = ts_all[ix], p1_all[ix], p3_all[ix], doa_all[ix]
    pivot = circ_pivot(doa)
    offset = ang_diff(doa, pivot)
    conflict = np.flatnonzero(np.diff(ts) < p_min)
    if conflict.size:
        centers = np.array([np.median(np.minimum(offset[conflict], offset[conflict + 1])),
                            np.median(np.maximum(offset[conflict], offset[conflict + 1]))])
    else:
        centers = percentile(offset, [25, 75])
    centers = (pivot + centers) % 360
    last_t = np.full(2, -np.inf)
    last_p1 = np.full(2, np.nan)
    last_p3 = np.full(2, np.nan)
    track = np.full(ix.size, -1)
    for i, time in enumerate(ts):
        delta = time - last_t
        valid = delta >= p_min
        if not valid.any():
            continue
        if valid.all():
            cost = np.abs(ang_diff(doa[i], centers))
            cost += 1.5 * (np.abs(p1[i] - last_p1) > 3.2)
            cost += np.where(np.isfinite(last_p3), 0.35 * np.abs(p3[i] - last_p3), 0)
            cost += 1.2 * (np.isfinite(last_t) & (delta > p_max))
            chosen = 0 if cost[0] <= cost[1] else 1
        else:
            chosen = 0 if valid[0] else 1
        track[i] = chosen
        last_t[chosen], last_p1[chosen], last_p3[chosen] = time, p1[i], p3[i]
        centers[chosen] = (centers[chosen] + 0.25 * ang_diff(doa[i], centers[chosen])) % 360
    return ix[track == 0], ix[track == 1]
