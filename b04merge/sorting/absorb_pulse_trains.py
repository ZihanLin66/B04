"""Strict PRI and subsecond TDOA refinement of multi-scaffold families."""

import numpy as np
import pandas as pd

from .absorb_scaffolds import LEDGER_COLUMNS, angle_delta, track_grid
from .refine_pulse_trains_and_tubes import _clean_gaps, _components
from .stage4 import hungarian_assign


def _nearest_axis(times):
    unique, first = np.unique(times, return_index=True)
    return unique[:-1] + 0.5 * np.diff(unique), first


def _strict_pri_components(times, gaps, tolerance):
    n_pulses = len(times)
    if not n_pulses:
        empty = np.empty(0, dtype=np.int32)
        return empty, 0, [(empty, empty) for _ in gaps]
    axis, first = _nearest_axis(times)
    left, right = [], []
    for gap in gaps:
        target = times + gap
        nearest = first[np.searchsorted(axis, target, side="right")]
        from_rows = np.flatnonzero(np.abs(times[nearest] - target) <= tolerance)
        to_rows = nearest[from_rows]
        forward = target[from_rows]
        backward = times[to_rows] - gap
        unique = (
            ((to_rows == 0) | (np.abs(times[np.maximum(0, to_rows - 1)] - forward) > tolerance))
            & ((to_rows + 1 == n_pulses) | (np.abs(times[np.minimum(n_pulses - 1, to_rows + 1)] - forward) > tolerance))
            & ((from_rows == 0) | (np.abs(times[np.maximum(0, from_rows - 1)] - backward) > tolerance))
            & ((from_rows + 1 == n_pulses) | (np.abs(times[np.minimum(n_pulses - 1, from_rows + 1)] - backward) > tolerance))
        )
        left.append(from_rows[unique].astype(np.int32))
        right.append(to_rows[unique].astype(np.int32))
    parent = _components(n_pulses, np.concatenate(left), np.concatenate(right))
    roots, membership = np.unique(parent, return_inverse=True)
    membership = membership.astype(np.int32)
    counts = [np.unique(membership[indices], return_counts=True) for indices in left]
    return membership, len(roots), counts


def _time_offset_cube(grid, sites, max_second, tracks):
    offsets = np.full((len(sites), len(sites), max_second + 2, len(tracks)), np.nan)
    index = pd.Index(sites)
    for pos, track in enumerate(tracks):
        rows = track_grid(grid, track)
        if rows.empty:
            continue
        first = index.get_indexer(rows["station_a"])
        last = index.get_indexer(rows["station_b"])
        second = rows["second"].to_numpy(dtype=np.int32)
        valid = (first >= 0) & (last >= 0) & (second >= 0) & (second <= max_second + 1)
        predicted = rows["theo_tdoa_us"].to_numpy()[valid]
        offsets[first[valid], last[valid], second[valid], pos] = predicted
        offsets[last[valid], first[valid], second[valid], pos] = -predicted
    return offsets


def _score_copulse(a, seq, sites, site_half_span, component, n_components, track_ids, track_positions, doa, grid, options):
    shape = n_components, len(track_ids)
    hits3, score3, hits2, score2, total_residual = (np.zeros(shape) for _ in range(5))
    max_second = doa.shape[1] - 1
    offsets = _time_offset_cube(grid, sites, max_second, track_ids)
    station_values = []
    for rows in seq:
        times = a["toa_us"][rows]
        first_second = np.floor(times / 1e6)
        seconds = np.clip(first_second, 0, max_second).astype(np.int32)
        fractions = np.clip((times / 1e6) - first_second, 0, 1)
        axes, first = _nearest_axis(times)
        station_values.append((
            times, seconds, fractions, axes, first,
            a["param1"][rows].astype(float), a["param2"][rows].astype(float), a["doa_deg"][rows].astype(float), component[rows],
        ))
    p1_tol = options.get("tdoaPairParam1Tol", 1.5)
    p2_tol = options.get("tdoaPairParam2Tol", 0.25)

    for first, (time1, seconds1, fractions, _, _, p1a, p2a, angles1, comp1) in enumerate(station_values):
        if len(time1) < 2:
            continue
        for track, b_pos in enumerate(track_positions):
            bearings1 = doa[first, seconds1, b_pos]
            angular = np.abs(angle_delta(angles1, bearings1)) <= 1.15 * site_half_span[first]
            if not angular.any():
                continue
            for last, (time2, seconds2, _, axes2, indices2, p1b, p2b, angles2, _) in enumerate(station_values):
                if last == first or not len(time2):
                    continue
                tau0 = offsets[first, last, seconds1, track]
                tau1 = offsets[first, last, seconds1 + 1, track]
                tau = np.where(np.isfinite(tau0) & ~np.isfinite(tau1), tau0, (1.0 - fractions) * tau0 + fractions * tau1)
                first_rows = np.flatnonzero(angular & np.isfinite(tau))
                if len(first_rows) < 2:
                    continue
                target = time1[first_rows] + tau[first_rows]
                nearest = indices2[np.searchsorted(axes2, target, side="right")]
                residual = np.abs(time2[nearest] - target)
                bearings2 = doa[last, seconds2[nearest], b_pos]
                valid = (
                    (residual <= 0.35) & (np.abs(angle_delta(angles2[nearest], bearings2)) <= 1.15 * site_half_span[last])
                    & (np.abs(p1b[nearest] - p1a[first_rows]) <= p1_tol) & (np.abs(p2b[nearest] - p2a[first_rows]) <= p2_tol)
                )
                if np.count_nonzero(valid) < 2:
                    continue
                first_rows = first_rows[valid]
                nearest = nearest[valid]
                residual = residual[valid]
                comp_hit = comp1[first_rows]
                order = np.argsort(comp_hit, kind="stable")
                comp_hit, residual = comp_hit[order], residual[order]
                dt_a, dt_b = np.diff(time1[first_rows[order]]), np.diff(time2[nearest[order]])
                linked = (comp_hit[1:] == comp_hit[:-1]) & (dt_a > 0) & (dt_b > 0) & (dt_a <= 5000.0) & (np.abs(dt_a - dt_b) <= 0.015)
                run = np.cumsum(np.r_[False, ~linked])
                run_length = np.bincount(run)[run]
                weight = 1.0 / (1.0 + residual**2 * (1.0 / 0.10**2))
                chain2 = run_length >= 2
                chain3 = run_length >= 3
                hits2[:, track] += np.bincount(comp_hit[chain2], minlength=n_components)
                score2[:, track] += np.bincount(comp_hit[chain2], weights=weight[chain2], minlength=n_components)
                total_residual[:, track] += np.bincount(comp_hit[chain2], weights=residual[chain2], minlength=n_components)
                hits3[:, track] += np.bincount(comp_hit[chain3], minlength=n_components)
                score3[:, track] += np.bincount(comp_hit[chain3], weights=weight[chain3], minlength=n_components)
    mean_residual = np.full(shape, np.inf)
    np.divide(total_residual, hits2, out=mean_residual, where=(hits2 > 0))
    return hits3, score3, mean_residual, hits2, score2


def _scaffold_mapping(scaffolds, labels, family_labels, components, original_ids, hits, scores, next_cluster):
    tracks = len(scaffolds)
    order = np.argsort(-scores, axis=1, kind="stable")
    best_idx = order[:, 0]
    candidates = np.arange(len(order))
    best = scores[candidates, best_idx]
    winner = (best >= 1.20) & (best >= 1.35 * scores[candidates, order[:, 1]]) & (hits[candidates, best_idx] >= 3)
    positive = family_labels > 0
    overlap = np.zeros((tracks, len(original_ids)), dtype=np.int64)
    for pos in range(tracks):
        eligible = winner[components] & (best_idx[components] == pos) & positive
        original = np.searchsorted(original_ids, family_labels[eligible])
        overlap[pos] = np.bincount(original, minlength=len(original_ids))
    col_fraction = overlap / np.maximum(1, overlap.sum(axis=0))
    row_fraction = overlap / np.maximum(1, overlap.sum(axis=1, keepdims=True))
    normalized = np.where(overlap >= 2500, col_fraction + 0.35 * row_fraction, 0.0)
    n_dim = max(normalized.shape)
    cost = np.zeros((n_dim, n_dim))
    maximum = max(1.0, normalized.max())
    cost[:tracks, :len(original_ids)] = maximum - normalized
    assignment, _ = hungarian_assign(cost, maximum + 1.0)
    scaffold_ids = np.zeros(tracks, dtype=np.uint16)
    used = np.zeros(len(original_ids), dtype=bool)
    for track, col in enumerate(assignment[:tracks] - 1):
        if 0 <= col < len(original_ids) and overlap[track, col] >= 2500:
            scaffold_ids[track] = original_ids[col]
            used[col] = True
    for track in np.flatnonzero(scaffold_ids == 0):
        scaffold_labels = labels[scaffolds[track]["matchedPulses"]]
        possible = np.flatnonzero(~used)
        support = np.array([np.count_nonzero(scaffold_labels == original_ids[col]) for col in possible])
        candidate = possible[(overlap[track, possible] >= 500) | (support >= 5000)]
        if candidate.size:
            weighted = overlap[track, possible] + 0.1 * support
            selected = candidate[np.argmax(weighted[np.searchsorted(possible, candidate)])]
            scaffold_ids[track] = original_ids[selected]
            used[selected] = True
        else:
            next_cluster += 1
            scaffold_ids[track] = next_cluster
    return scaffold_ids, original_ids[~used], best_idx, winner, next_cluster


def _component_mode(components, labels, n_components):
    originals = np.unique(labels)
    if len(originals) == 1:
        return np.full(n_components, originals[0], dtype=labels.dtype)
    width = len(originals)
    pair = components.astype(np.int64) * width + np.searchsorted(originals, labels)
    track, counts = np.unique(pair, return_counts=True)
    comp, label = np.divmod(track, width)
    order = np.lexsort((label, -counts, comp))
    group = comp[order]
    first = np.r_[True, group[1:] != group[:-1]]
    result = np.zeros(n_components, dtype=labels.dtype)
    result[group[first]] = originals[label[order[first]]]
    return result


def _component_median(values, components, n_components):
    result = np.full(n_components, np.inf)
    good = np.isfinite(values)
    values, components = values[good], components[good]
    if not len(values):
        return result
    order = np.lexsort((values, components))
    sorted_components, sorted_values = components[order], values[order]
    starts = np.r_[0, np.flatnonzero(sorted_components[1:] != sorted_components[:-1]) + 1]
    end = np.r_[starts[1:] - 1, len(values) - 1]
    total = starts + end
    result[sorted_components[starts]] = (sorted_values[total // 2] + sorted_values[(total + 1) // 2]) * 0.5
    return result


def _gap_owners(gap_counts, original, scaffold_ids, unmatched, winner, best_track):
    n_tracks = len(scaffold_ids)
    all_ids = np.r_[scaffold_ids, unmatched]
    tdoa_votes = np.zeros((len(gap_counts), n_tracks), dtype=np.int32)
    owners = np.full(len(gap_counts), -1, dtype=np.intp)
    for gap, (components, counts) in enumerate(gap_counts):
        significant = components[counts >= 3]
        vote = np.array([np.count_nonzero(original[significant] == label) for label in all_ids])
        tdoa_votes[gap] = np.bincount(best_track[significant[winner[significant]]], minlength=n_tracks)
        owner = np.argmax(vote)
        total_vote, total_tdoa = vote.sum(), tdoa_votes[gap].sum()
        if owner < n_tracks and total_vote >= 20 and vote[owner] >= 0.90 * total_vote:
            if total_tdoa < 15 or tdoa_votes[gap, owner] >= 0.90 * total_tdoa:
                owners[gap] = owner
    return owners, tdoa_votes


def _assign_locked_components(original, unmatched, gap_counts, owners, hit3, score3, mean_res, hit2, score2):
    n_components, n_tracks = hit3.shape
    choice = np.full(n_components, -1, dtype=np.intp)
    exclusivity = np.zeros((n_components, n_tracks), dtype=np.int64)
    for (components, counts), owner in zip(gap_counts, owners):
        if owner >= 0:
            exclusivity[components, owner] += counts
    protected = np.isin(original, unmatched)
    ex = ~protected & ((exclusivity > 0).sum(axis=1) == 1) & (exclusivity.max(axis=1) >= 2)
    choice[ex] = exclusivity[ex].argmax(axis=1)

    eligible = np.flatnonzero(~protected & (choice < 0))
    order = np.argsort(-score3[eligible], axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    left, right = score3[eligible, first], score3[eligible, second]
    confirmed = (
        (hit3[eligible, first] >= 3) & (left >= 1.10)
        & ((left >= 1.30 * right) | ((left >= 1.12 * right) & (mean_res[eligible, first] + 0.035 < mean_res[eligible, second])))
    )
    choice[eligible[confirmed]] = first[confirmed]

    eligible = eligible[~confirmed]
    order = np.argsort(-score2[eligible], axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    left, right = score2[eligible, first], score2[eligible, second]
    confirmed = (hit2[eligible, first] >= 2) & (left >= 0.85) & (left >= 1.60 * right) & (mean_res[eligible, first] <= 0.28)
    choice[eligible[confirmed]] = first[confirmed]
    return choice, protected


def _assign_physically_compatible(a, rows, labels, component, original, sites, half_span, seconds,
                                  doa, b_positions, scaffold_ids, gap_counts, tdoa_votes, choice, protected):
    n_components, n_tracks = len(choice), len(scaffold_ids)
    station = np.searchsorted(sites, a["platform_id"][rows])
    pulse_choice = choice[component]
    locked = pulse_choice >= 0
    retention = np.ones((n_tracks, len(sites)))
    locked_count = np.zeros(retention.shape, dtype=np.int32)
    p1_bounds = np.full((n_tracks, 2), np.nan)
    p2_bounds = np.full((n_tracks, 2), np.nan)
    param1, param2 = a["param1"][rows].astype(float), a["param2"][rows].astype(float)
    for track in range(n_tracks):
        assigned = pulse_choice == track
        if np.count_nonzero(assigned) >= 1000:
            p1_bounds[track] = np.percentile(param1[assigned], [0.3, 99.7], method="hazen")
            p2_bounds[track] = np.percentile(param2[assigned], [0.3, 99.7], method="hazen")
        locked_count[track] = np.bincount(station[assigned], minlength=len(sites))
        for place in range(len(sites)):
            originally_here = locked & (labels == scaffold_ids[track]) & (station == place)
            if np.count_nonzero(originally_here) >= 500:
                retention[track, place] = (pulse_choice[originally_here] == track).mean()

    comp_station = _component_mode(component, station, n_components)
    usable = np.flatnonzero(~protected & (choice < 0))
    if not len(usable):
        return
    compact = np.full(n_components, -1, dtype=np.int32)
    compact[usable] = np.arange(len(usable), dtype=np.int32)
    c = compact[component]
    has_component = c >= 0
    comp = c[has_component]
    loc = station[has_component]
    sec = np.clip(seconds[rows[has_component]], 0, doa.shape[1] - 1)
    bearing = a["doa_deg"][rows[has_component]].astype(float)
    min_p1, min_p2 = (np.full(len(usable), np.inf) for _ in range(2))
    max_p1, max_p2 = (np.full(len(usable), -np.inf) for _ in range(2))
    np.minimum.at(min_p1, comp, param1[has_component])
    np.maximum.at(max_p1, comp, param1[has_component])
    np.minimum.at(min_p2, comp, param2[has_component])
    np.maximum.at(max_p2, comp, param2[has_component])
    error = np.empty((len(usable), n_tracks))
    for track, position in enumerate(b_positions):
        error[:, track] = _component_median(np.abs(angle_delta(bearing, doa[loc, sec, position])), comp, len(usable))

    st = comp_station[usable]
    compatible = error <= 1.16 * half_span[st, None]
    for track in np.flatnonzero(np.isfinite(p1_bounds[:, 0])):
        compatible[:, track] &= (
            (min_p1 >= p1_bounds[track, 0] - 1.5) & (max_p1 <= p1_bounds[track, 1] + 1.5)
            & (min_p2 >= p2_bounds[track, 0] - 0.04) & (max_p2 <= p2_bounds[track, 1] + 0.04)
        )
    for (components, counts), votes in zip(gap_counts, tdoa_votes):
        total = votes.sum()
        if total >= 20:
            eligible = compact[components[counts >= 2]]
            compatible[np.ix_(eligible[eligible >= 0], votes < 0.02 * total)] = False
    num_compatible = compatible.sum(axis=1)
    single = np.flatnonzero(num_compatible == 1)
    choice[usable[single]] = compatible[single].argmax(axis=1)
    multiple = np.flatnonzero(num_compatible > 1)
    if not multiple.size:
        return

    ordered = np.argsort(np.where(compatible[multiple], error[multiple], np.inf), axis=1, kind="stable")
    unique_doa = error[multiple, ordered[:, 1]] - error[multiple, ordered[:, 0]] >= 2.80
    choice[usable[multiple[unique_doa]]] = ordered[unique_doa, 0]
    pending = multiple[~unique_doa]
    original_map = {value: track for track, value in enumerate(scaffold_ids)}
    orig_tracks = np.array([original_map.get(value, -1) for value in original[usable[pending]]], dtype=np.intp)
    retain = (orig_tracks >= 0) & compatible[pending, orig_tracks] & (retention[orig_tracks, st[pending]] >= 0.55)
    choice[usable[pending[retain]]] = orig_tracks[retain]
    remaining = pending[~retain]
    votes = locked_count[:, st[remaining]].T
    choice[usable[remaining]] = np.argmax(np.where(compatible[remaining], votes, -1), axis=1)


def _refine_ledger(a, family, scenario, seconds, rows, old, new, decision, track_ids):
    changed = old != new
    if not changed.any():
        return pd.DataFrame()
    rows = rows[changed]
    old, new, decision = old[changed], new[changed], decision[changed]
    platforms = a["platform_id"][rows]
    order = np.lexsort((decision, new, old, platforms))
    keys = np.column_stack((platforms, old, new, decision))[order]
    cuts = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    ledger = []
    for start, stop in zip(np.r_[0, cuts], np.r_[cuts, len(rows)]):
        orig_rows = rows[order[start:stop]]
        station, before, after, track = keys[start]
        ledger.append((
            scenario, np.uint16(family), np.uint32(0), np.int32(station),
            np.int32(seconds[orig_rows].min()), np.int32(seconds[orig_rows].max()), np.int32(len(orig_rows)),
            np.median(a["param1"][orig_rows].astype(float)), np.median(a["param2"][orig_rows].astype(float)),
            np.uint8(2), np.nan, np.uint16(before), np.uint16(after), np.int32(track_ids[track]),
            "strict_pulse_train_dtoa_tdoa", "multi_scaffold_close_formation_dtoa",
        ))
    return pd.DataFrame.from_records(ledger, columns=LEDGER_COLUMNS)


def refine_multi_scaffold_pulse_trains(a, family, scenario, rows, labels, scaffolds, sites, half_span,
                                        seconds, doa, grid, next_cluster, options):
    """Refine only components backed by distinct recurrent PRI intervals."""
    family_labels = labels[rows]
    seq = []
    for station in sites:
        in_station = rows[a["platform_id"][rows] == station]
        seq.append(in_station[np.argsort(a["toa_us"][in_station], kind="stable")])
    gaps = np.unique(np.concatenate([_clean_gaps(a["toa_us"][station_rows]) for station_rows in seq]))
    if len(gaps) < 4 or np.median(gaps) < 220.0:
        return family_labels.copy(), next_cluster, pd.DataFrame()
    component = np.empty(len(labels), dtype=np.int32)
    n_components = 0
    all_counts = [[] for _ in gaps]
    for station_rows in seq:
        membership, count, gap_counts = _strict_pri_components(a["toa_us"][station_rows], gaps, 0.012)
        component[station_rows] = membership + n_components
        for rows_for_gap, (indices, frequency) in zip(all_counts, gap_counts):
            rows_for_gap.append((indices + n_components, frequency))
        n_components += count
    gap_counts = [(np.concatenate([part[0] for part in parts]), np.concatenate([part[1] for part in parts])) for parts in all_counts]
    original_ids = np.unique(family_labels[family_labels > 0])
    if not len(original_ids):
        return family_labels.copy(), next_cluster, pd.DataFrame()

    track_ids = np.array([scaffold["bTrackId"] for scaffold in scaffolds], dtype=np.int32)
    b_positions = [scaffold["bPos"] for scaffold in scaffolds]
    scores = _score_copulse(a, seq, sites, half_span, component, n_components, track_ids, b_positions, doa, grid, options)
    component = component[rows]
    scaffold_ids, unmatched, best_track, winner, next_cluster = _scaffold_mapping(
        scaffolds, labels, family_labels, component, original_ids, scores[0], scores[1], next_cluster,
    )
    original = _component_mode(component, family_labels, n_components)
    owners, tdoa_votes = _gap_owners(gap_counts, original, scaffold_ids, unmatched, winner, best_track)
    decision, protected = _assign_locked_components(original, unmatched, gap_counts, owners, *scores)
    _assign_physically_compatible(a, rows, family_labels, component, original, sites, half_span, seconds,
                                  doa, b_positions, scaffold_ids, gap_counts, tdoa_votes, decision, protected)
    decision = decision[component]
    new_labels = family_labels.copy()
    known = decision >= 0
    new_labels[known] = scaffold_ids[decision[known]]
    ledger = _refine_ledger(a, family, scenario, seconds, rows, family_labels, new_labels, decision, track_ids)
    return new_labels, next_cluster, ledger
