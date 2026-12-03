"""Refine A labels using station-local pulse trains and trajectories."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .refine_param12_main_bands import _compact_width_bins
from .split_dtoa_streams import _angular_offsets, calibrate_station_doa_halfspan
from .stage2 import _circular_delta
from .stage3 import _sincosd
from .stage4 import hungarian_assign


_LEDGER_TYPES = {
    "scenario_id": "str", "coarse_id": "uint16", "micro_id": "uint32", "platform_id": "int32",
    "start_sec": "int32", "end_sec": "int32", "pulse_count": "int32", "param1_median": "float64",
    "param2_median": "float64", "dtoa_regime": "uint8", "pri_median_us": "float64", "before_a": "uint16",
    "after_a": "uint16", "temp_scaffold_b_discarded": "int32", "action_reason": "str", "family_trigger": "str",
}


@dataclass
class _Nodes:
    time: np.ndarray
    bearing: np.ndarray
    param3: np.ndarray
    rows: list
    local: list
    halfspan: float

    def select(self, indices):
        return _Nodes(self.time[indices], self.bearing[indices], self.param3[indices],
                      [self.rows[i] for i in indices], [self.local[i] for i in indices], self.halfspan)


@dataclass
class _Tube:
    nodes: np.ndarray
    rows: np.ndarray
    local: np.ndarray
    first: float
    last: float
    param3: float


def _round(values):
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def _circular_median(bearings):
    pivot, offsets = _angular_offsets(bearings)
    return (pivot + np.median(offsets)) % 360.0


def _mode(labels):
    unique, counts = np.unique(labels, return_counts=True)
    return unique[np.argmax(counts)]


def _components(n, left, right):
    # The smallest vertex fixes component order, including isolated vertices.
    parent = np.arange(n, dtype=np.int32)
    while left.size:
        u, v = parent[left], parent[right]
        separate = u != v
        if not separate.any():
            break
        left, right = left[separate], right[separate]
        u, v = u[separate], v[separate]
        np.minimum.at(parent, np.maximum(u, v), np.minimum(u, v))
        while True:
            compressed = parent[parent]
            if np.array_equal(parent, compressed):
                break
            parent = compressed
    return parent


def _group_components(component):
    order = np.argsort(component, kind="stable")
    breaks = np.flatnonzero(np.diff(component[order])) + 1
    return order, np.r_[0, breaks, order.size]


def _clean_gaps(times):
    if len(times) < 10:
        return np.empty(0)
    intervals = np.diff(times)
    rounded = _round(intervals * 2.0) * 0.5
    rounded[np.abs(intervals - rounded) > 0.015] = -1
    bounds = np.r_[0, np.flatnonzero(np.diff(rounded)) + 1, len(rounded)]
    lengths = np.diff(bounds)
    value = rounded[bounds[:-1]]
    use = (lengths >= 4) & (value >= 20) & (value <= 5000)
    gaps, inverse = np.unique(value[use], return_inverse=True)
    threshold = min(80, max(20, _round(0.002 * len(times))))
    return gaps[np.bincount(inverse, weights=lengths[use]) >= threshold]


def _train_components(time, param3, bearing, gaps, doa_tol):
    unique, first = np.unique(time, return_index=True)
    if len(unique) < 2:
        return np.arange(len(time), dtype=np.int32)
    midpoint = unique[:-1] + 0.5 * np.diff(unique)
    last = len(time) - 1
    left, right = [], []
    for gap in gaps:
        target = time + gap
        candidate = first[np.searchsorted(midpoint, target, side="right")]
        i = np.flatnonzero(np.abs(time[candidate] - target) <= 0.012)
        j = candidate[i]
        coherent = (np.abs(param3[j] - param3[i]) <= 2.0) & (np.abs(_circular_delta(bearing[j] - bearing[i])) <= doa_tol)
        i, j = i[coherent], j[coherent]
        forward, backward = time[i] + gap, time[j] - gap
        single = (((j == 0) | (np.abs(time[np.maximum(0, j - 1)] - forward) > 0.012))
                  & ((j == last) | (np.abs(time[np.minimum(last, j + 1)] - forward) > 0.012))
                  & ((i == 0) | (np.abs(time[np.maximum(0, i - 1)] - backward) > 0.012))
                  & ((i == last) | (np.abs(time[np.minimum(last, i + 1)] - backward) > 0.012)))
        left.append(i[single].astype(np.int32))
        right.append(j[single].astype(np.int32))
    return _components(len(time), np.concatenate(left), np.concatenate(right))


def _node_statistics(time, bearing, param3, order, starts, lengths):
    midpoint, center, strength = (np.empty(len(starts)) for _ in range(3))
    for length in np.unique(lengths):
        groups = np.flatnonzero(lengths == length)
        # Equal-length rows preserve each component's original reduction order.
        pulses = order[starts[groups, None] + np.arange(length)]
        angles = bearing[pulses]
        sine, cosine = _sincosd(angles)
        pivot = np.rad2deg(np.arctan2(sine.sum(axis=1), cosine.sum(axis=1)))
        offset = _circular_delta(angles - pivot[:, None])
        midpoint[groups] = np.median(time[pulses], axis=1) / 1e6
        center[groups] = (pivot + np.median(offset, axis=1)) % 360.0
        strength[groups] = np.median(param3[pulses], axis=1)
    return midpoint, center, strength


def _station_nodes(a, rows, local_rows, gaps, halfspan):
    if len(rows) < 500:
        return None
    time = a["toa_us"][rows]
    bearing = a["doa_deg"][rows].astype(float)
    param3 = a["param3"][rows].astype(float)
    component = _train_components(time, param3, bearing, gaps, 1.8 * halfspan)
    sizes = np.bincount(component)
    long_rows = rows[sizes[component] >= 8]
    keep = np.flatnonzero(sizes >= 16)
    if len(keep) < 4 or len(long_rows) < 500:
        return None
    order = np.argsort(component, kind="stable")
    lengths = sizes[keep]
    starts = np.cumsum(sizes)[keep] - lengths
    members = [order[start:start + length] for start, length in zip(starts, lengths)]
    nodes = _Nodes(*_node_statistics(time, bearing, param3, order, starts, lengths),
                   [rows[p] for p in members], [local_rows[p] for p in members], halfspan)
    return long_rows, nodes.select(np.argsort(nodes.time, kind="stable"))


def _build_tubes(pack, max_gap, max_param3, angle_factor, angle_slope, min_duration, min_pulses):
    time, bearing, param3, halfspan = pack.time, pack.bearing, pack.param3, pack.halfspan
    if len(time) < 4:
        return []
    bounds = np.searchsorted(time, time + max_gap, side="right")
    left, right = [], []
    # Compare nodes at each relative offset as one vector, stopping at the time gate.
    for offset in range(1, int(np.max(bounds - np.arange(len(time))))):
        i = np.arange(len(time) - offset)
        j = i + offset
        elapsed = time[j] - time[i]
        valid = ((j < bounds[i]) & (np.abs(param3[j] - param3[i]) <= max_param3)
                 & (np.abs(_circular_delta(bearing[j] - bearing[i])) <= angle_factor * halfspan + angle_slope * elapsed))
        if valid.any():
            left.append(i[valid].astype(np.int32))
            right.append(j[valid].astype(np.int32))
    if not left:
        return []
    comp = _components(len(time), np.concatenate(left), np.concatenate(right))
    order, bounds = _group_components(comp)
    tubes = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        indices = order[start:end]
        times = time[indices]
        if times[-1] - times[0] < min_duration:
            continue
        seconds = np.floor(times)
        cuts = np.r_[0, np.flatnonzero(np.diff(seconds)) + 1, len(times)]
        multi = [(start, end) for start, end in zip(cuts[:-1], cuts[1:]) if end - start >= 2]
        if any(np.ptp(_angular_offsets(bearing[indices[i:j]])[1]) > 2.05 * halfspan for i, j in multi):
            continue
        if max_param3 > 2.2 and sum(np.ptp(param3[indices[i:j]]) > 4.2 for i, j in multi) >= 4:
            subtubes = _build_tubes(pack.select(indices), max_gap, 2.0, angle_factor, angle_slope, min_duration, min_pulses)
            for tube in subtubes:
                tube.nodes = indices[tube.nodes]
                tubes.append(tube)
            continue
        if sum(len(pack.rows[k]) for k in indices) >= min_pulses:
            tubes.append(_Tube(indices, np.concatenate([pack.rows[k] for k in indices]),
                               np.concatenate([pack.local[k] for k in indices]),
                               times[0], times[-1], np.median(param3[indices])))
    return tubes


def _band_membership(a, rows, labels, bands):
    param1 = a["param1"][rows].astype(float)
    param2_tenths = _compact_width_bins(_round(a["param2"][rows].astype(float) * 10.0))
    scene_labels = labels[rows]
    membership = np.empty((len(rows), len(bands)), dtype=bool, order="F")
    for column, band in enumerate(bands.itertuples(index=False)):
        mode_text = str(band.param2_modes_us).strip("[]").replace(",", " ").replace(";", " ")
        p2_modes = _compact_width_bins(_round(np.fromstring(mode_text, sep=" ") * 10.0))
        in_param1 = (param1 >= band.param1_min_99) & (param1 <= band.param1_max_99)
        if band.param1_mode == "discrete_channels":
            current = param1[in_param1 & (scene_labels == band.cluster_a)]
            if current.size >= 50:
                grid = np.arange(np.floor(band.param1_min_99) - 1, np.ceil(band.param1_max_99) + 1.25, 0.5)
                occupancy = np.histogram(current, grid)[0] >= max(3, 0.0005 * current.size)
                occupancy[1:-1] |= occupancy[:-2] & occupancy[2:]
                starts = np.flatnonzero(np.diff(np.r_[False, occupancy, False].astype(np.int8)) == 1)
                ends = np.flatnonzero(np.diff(np.r_[False, occupancy, False].astype(np.int8)) == -1)
                in_param1 = np.zeros(len(rows), dtype=bool)
                for start, end in zip(starts, ends):
                    in_param1 |= (param1 >= grid[start] - 0.55) & (param1 <= grid[end] + 0.55)
        membership[:, column] = in_param1 & np.isin(param2_tenths, p2_modes)
    return membership


def _dense_scaffolds(scaffold, grid, scene, stations, last_second):
    if not isinstance(scaffold, pd.DataFrame) or scaffold.empty or not isinstance(grid, pd.DataFrame) or grid.empty:
        return None, np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8)
    accepted = scaffold.loc[(scaffold["scenario_id"] == scene) & scaffold["accepted_scaffold"].astype(bool)]
    bearings = grid.loc[grid["scenario_id"] == scene]
    if accepted.empty or bearings.empty:
        return None, np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8)
    max_sec = int(last_second)
    cube = np.full((len(stations), max_sec + 1, len(accepted)), np.nan)
    for k, track in enumerate(accepted["b_track_id"]):
        for i, station in enumerate(stations):
            data = bearings.loc[(bearings["platform_id"] == station) & (bearings["b_track_id"] == track)
                                & (bearings["second"] >= 0) & (bearings["second"] <= max_sec)]
            cube[i, data["second"].to_numpy(dtype=np.intp), k] = data["theo_doa_deg"].to_numpy()
    return cube, accepted["coarse_id"].to_numpy(), accepted["core_dtoa_regime"].to_numpy()


def _per_second(seconds, bearings):
    order = np.argsort(seconds, kind="stable")
    sorted_sec = seconds[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(sorted_sec)) + 1, len(sorted_sec)]
    centers = np.array([_circular_median(bearings[order[start:end]]) for start, end in zip(bounds[:-1], bounds[1:])])
    return sorted_sec[bounds[:-1]], np.diff(bounds), centers


def _nearest_small_gaps(values):
    observed = np.flatnonzero(~np.isnan(values))
    if not observed.size:
        return values
    if observed[0] <= 2:
        values[:observed[0]] = values[observed[0]]
    if len(values) - 1 - observed[-1] <= 2:
        values[observed[-1] + 1:] = values[observed[-1]]
    # MaxGap measures the distance between the samples bounding an interior gap.
    one_missing = observed[:-1][np.diff(observed) == 2]
    values[one_missing + 1] = values[one_missing + 2]
    return values


def _move(labels, rows, destination, history):
    prior = labels[rows]
    changed = prior != destination
    if changed.any():
        history.append((rows[changed], prior[changed], np.full(np.count_nonzero(changed), destination, dtype=np.uint16)))
        labels[rows] = destination


def _exclusive_tubes(a, pack, long_rows, seconds, last_second, labels, group_columns, membership, history):
    tubes = _build_tubes(pack, 2.2, 2.2, 0.75, 0.65, 4.0, 2000)
    if not tubes:
        return
    time = a["toa_us"][long_rows] / 1e6
    bearing = a["doa_deg"][long_rows].astype(float)
    param3 = a["param3"][long_rows].astype(float)
    sec = seconds[long_rows]
    for tube in tubes:
        tube_labels, counts = np.unique(labels[tube.rows], return_counts=True)
        order = np.argsort(-counts, kind="stable")
        if len(order) < 2 or counts[order[1]] < 50:
            continue
        first_label, second_label = tube_labels[order[:2]]
        first_col, second_col = group_columns.get(first_label), group_columns.get(second_label)
        if first_col is None or second_col is None:
            continue

        tube_sec, _, tube_angle = _per_second(seconds[tube.rows], a["doa_deg"][tube.rows].astype(float))
        nearest = np.full(last_second + 2, np.nan)
        valid = (tube_sec >= 0) & (tube_sec <= last_second)
        nearest[tube_sec[valid]] = tube_angle[valid]
        _nearest_small_gaps(nearest)
        other = ((time >= tube.first) & (time <= tube.last) & (np.abs(param3 - tube.param3) >= 5.0))
        # All tube nodes are composed of pulses present in the time-sorted station rows.
        if other.any():
            other &= ~np.isin(long_rows, tube.rows)
        indices = np.flatnonzero(other)
        if len(indices) < 1000:
            continue
        other_sec, other_count, other_angles = _per_second(sec[indices], bearing[indices])
        predicted = nearest[np.clip(other_sec, 0, last_second + 1)]
        disjoint = ((other_count >= 25) & np.isfinite(predicted)
                    & (np.abs(_circular_delta(other_angles - predicted)) >= 2.20 * pack.halfspan))
        if np.count_nonzero(disjoint) < 4:
            continue
        other_rows = long_rows[indices[np.isin(sec[indices], other_sec[disjoint])]]
        if len(other_rows) < 800:
            continue
        counts_first = np.count_nonzero(labels[other_rows] == first_label)
        counts_second = np.count_nonzero(labels[other_rows] == second_label)
        if counts_second >= 5 * max(50, counts_first) and membership[tube.local, first_col].mean() >= 0.95:
            _move(labels, tube.rows, first_label, history)
        elif counts_first >= 5 * max(50, counts_second) and membership[tube.local, second_col].mean() >= 0.95:
            _move(labels, tube.rows, second_label, history)


def _scaffold_mapping(a, rows, station_local, seconds, labels, groups, family_cols, family_scaffolds,
                      halfspans, memberships, theory):
    overlap = np.zeros((len(family_scaffolds), len(family_cols)))
    for station, local in enumerate(station_local):
        if not len(local):
            continue
        sample = local[::max(1, len(local) // 25000)]
        sample_rows = rows[sample]
        predicted = theory[station, seconds[sample_rows, None], family_scaffolds]
        errors = np.abs(_circular_delta(a["doa_deg"][sample_rows, None].astype(float) - predicted))
        fits = np.isfinite(predicted) & (errors <= 0.80 * halfspans[station])
        sample_groups = labels[sample_rows, None] == groups[family_cols]
        for i, fit in enumerate(fits.T):
            overlap[i] += np.count_nonzero(sample_groups[fit] & memberships[np.ix_(sample[fit], family_cols)], axis=0)

    valid = overlap >= 50
    affinity = overlap / np.maximum(1, overlap.sum(axis=0)) + 0.35 * overlap / np.maximum(1, overlap.sum(axis=1, keepdims=True))
    affinity[~valid] = 0
    max_affinity = affinity.max(initial=1.0)
    dim = max(affinity.shape)
    costs = np.zeros((dim, dim))
    costs[:affinity.shape[0], :affinity.shape[1]] = max_affinity - affinity
    assigned, _ = hungarian_assign(costs, max_affinity + 1.0)
    pairs = [(scaffold, family_cols[column - 1]) for row, (scaffold, column) in
             enumerate(zip(family_scaffolds, assigned)) if 1 <= column <= len(family_cols) and valid[row, column - 1]]
    return np.asarray(pairs, dtype=np.intp).reshape(-1, 2)


def _node_bearing_errors(pack, tube, theory):
    units = np.clip(_round(pack.time[tube.nodes]), 0, theory.shape[0] - 1).astype(np.intp)
    observations = pack.bearing[tube.nodes, None]
    predicted = theory[units]
    result = np.full(theory.shape[1], np.inf)
    for k in range(theory.shape[1]):
        valid = np.isfinite(predicted[:, k])
        if np.count_nonzero(valid) >= 3:
            result[k] = np.median(np.abs(_circular_delta(observations[valid, 0] - predicted[valid, k])))
    return result


def _paired_tube_labels(pack, first, second, theory, compatible, group_labels):
    t1 = _node_bearing_errors(pack, first, theory[:, compatible])
    t2 = _node_bearing_errors(pack, second, theory[:, compatible])
    if not np.isfinite(t1).all() or not np.isfinite(t2).all():
        return None
    if t1[0] + t2[1] + 0.30 < t1[1] + t2[0] and max(t1[0], t2[1]) <= pack.halfspan:
        return group_labels[compatible]
    if t1[1] + t2[0] + 0.30 < t1[0] + t2[1] and max(t1[1], t2[0]) <= pack.halfspan:
        return group_labels[compatible[::-1]]
    return None


def _trajectory_tubes(a, pack, seconds, labels, group_labels, columns, membership, theory, history):
    tubes = _build_tubes(pack, 6.5, 3.5, 0.65, 0.45, 4.0, 1500)
    used = np.zeros(len(tubes), dtype=bool)
    fits = [membership[np.ix_(tube.local, columns)].mean(axis=0) >= 0.95 for tube in tubes]
    for i, first in enumerate(tubes[:-1]):
        if used[i] or _mode(labels[first.rows]) not in group_labels:
            continue
        for j in range(i + 1, len(tubes)):
            second = tubes[j]
            if used[j] or _mode(labels[second.rows]) not in group_labels:
                continue
            overlap = min(first.last, second.last) - max(first.first, second.first)
            if overlap < 5.0 or abs(first.param3 - second.param3) < 4.5:
                continue
            compatible = np.flatnonzero(fits[i] & fits[j])
            if len(compatible) != 2:
                continue
            assignment = _paired_tube_labels(pack, first, second, theory, compatible, group_labels)
            if assignment is not None:
                _move(labels, first.rows, assignment[0], history)
                _move(labels, second.rows, assignment[1], history)
                used[i] = used[j] = True
                break

    for i, tube in enumerate(tubes):
        if used[i]:
            continue
        current_labels = labels[tube.rows]
        current = _mode(current_labels)
        compatible = np.flatnonzero(fits[i])
        own = np.flatnonzero(group_labels[compatible] == current)
        if not own.size or len(compatible) < 2:
            continue
        units, _, observed = _per_second(seconds[tube.rows], a["doa_deg"][tube.rows].astype(float))
        if len(units) < 5:
            continue

        change = _circular_delta(observed[-1] - observed[0])
        scores = np.full(len(compatible), np.inf)
        for j, k in enumerate(compatible):
            predicted = theory[units, k]
            valid = np.isfinite(predicted)
            if np.count_nonzero(valid) >= 0.75 * len(units):
                predicted = predicted[valid]
                bearing_error = np.median(np.abs(_circular_delta(observed[valid] - predicted)))
                change_error = abs(change - _circular_delta(predicted[-1] - predicted[0]))
                scores[j] = bearing_error + 0.35 * change_error
        feasible = np.flatnonzero(np.isfinite(scores))
        if not np.isfinite(scores[own[0]]) or len(feasible) < 2:
            continue
        winner, runner_up = feasible[np.argsort(scores[feasible], kind="stable")[:2]]
        winner_label = group_labels[compatible[winner]]
        score, next_score = scores[winner], scores[runner_up]
        if ((winner_label != current or np.any(current_labels != current)) and score <= 0.75 * pack.halfspan
                and next_score - score >= 0.45 and next_score >= 1.45 * score):
            _move(labels, tube.rows, winner_label, history)


def _refinement_ledger(a, coarse, seconds, scene, history):
    rows, prior, after = [np.concatenate(values) for values in zip(*history)]
    moves = pd.DataFrame(dict(coarse_id=coarse[rows], platform_id=a["platform_id"][rows], before_a=prior, after_a=after,
                              second=seconds[rows], param1=a["param1"][rows].astype(float), param2=a["param2"][rows].astype(float)))
    ledger = moves.groupby(["coarse_id", "platform_id", "before_a", "after_a"], as_index=False, sort=True).agg(
        start_sec=("second", "min"), end_sec=("second", "max"), pulse_count=("second", "size"),
        param1_median=("param1", "median"), param2_median=("param2", "median"),
    )
    ledger = ledger.assign(scenario_id=scene, micro_id=0, dtoa_regime=0, pri_median_us=np.nan,
                           temp_scaffold_b_discarded=0, action_reason="coherent_tube_exclusivity_and_trajectory",
                           family_trigger="coherent_tube_refinement")
    return ledger[list(_LEDGER_TYPES)].astype(_LEDGER_TYPES)


def refine_pulse_trains_and_tubes(a, coarse, labels_in, param12_bands, scaffold_audit, doa_grid, options=None):
    """Return updated uint16 labels and the MATLAB-format refinement ledger."""
    labels = np.asarray(labels_in, dtype=np.uint16).copy()
    if not np.any(labels > 0) or param12_bands is None or param12_bands.empty:
        return labels, pd.DataFrame()

    seconds = np.floor(a["toa_us"] / 1e6).astype(np.int64)
    ledgers = []
    for code in np.unique(a["scenarioCode"][labels > 0]):
        scene = a["scenarios"][code - 1]
        rows = np.flatnonzero((a["scenarioCode"] == code) & (labels > 0) & (coarse > 0)).astype(np.int32)
        bands = param12_bands.loc[param12_bands["scenario_id"] == scene]
        if not len(rows) or len(bands) < 2:
            continue
        coarse_id = coarse[rows]
        platforms = a["platform_id"][rows]
        stations = np.unique(platforms)
        last_second = int(seconds[rows].max(initial=0))
        halfspans = calibrate_station_doa_halfspan(a, rows, labels, stations, options)
        groups = bands["cluster_a"].to_numpy(dtype=np.uint16)
        band_coarse = bands["coarse_id"].to_numpy(dtype=np.uint16)
        group_columns = {}
        for column, group in enumerate(groups):
            group_columns.setdefault(group, column)
        membership = _band_membership(a, rows, labels, bands)
        theory, scaffold_coarse, scaffold_regime = _dense_scaffolds(scaffold_audit, doa_grid, scene, stations, last_second)
        history = []
        for family in np.unique(coarse_id):
            family_columns = np.flatnonzero(band_coarse == family)
            if len(family_columns) < 2:
                continue
            local = np.flatnonzero(coarse_id == family)
            if len(local) < 200:
                continue
            station_local = [local[platforms[local] == station] for station in stations]
            order = [part[np.argsort(a["toa_us"][rows[part]], kind="stable")] for part in station_local]
            gaps = np.unique(np.concatenate([_clean_gaps(a["toa_us"][rows[part]]) for part in order]))
            if not gaps.size:
                continue
            packs = [_station_nodes(a, rows[part], part, gaps, span) for part, span in zip(order, halfspans)]
            for pack in packs:
                if pack is not None:
                    long_rows, nodes = pack
                    _exclusive_tubes(a, nodes, long_rows, seconds, last_second, labels, group_columns, membership, history)

            scaffold_indices = np.flatnonzero(scaffold_coarse == family)
            if theory is None or len(scaffold_indices) < 2:
                continue
            mapping = _scaffold_mapping(a, rows, station_local, seconds, labels, groups, family_columns,
                                        scaffold_indices, halfspans, membership, theory)
            scaffold_indices, columns = mapping[scaffold_regime[mapping[:, 0]] == 1].T
            if len(scaffold_indices) >= 2:
                for station, pack in enumerate(packs):
                    if pack is not None:
                        _trajectory_tubes(a, pack[1], seconds, labels, groups[columns], columns, membership,
                                          theory[station][:, scaffold_indices], history)
        if history:
            ledgers.append(_refinement_ledger(a, coarse, seconds, scene, history))
    return labels, pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
