"""Associate frozen A clusters with B tracks and record pulse-level evidence."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .absorb_scaffolds import (
    angle_delta, circular_median, enu_frame, finite_median,
    groups_by_second, mode, station_enu, tracks_enu, triangulate_bearings,
)
from .rhythm_review import extract_intra_cluster_pairs


_DEFAULTS = {
    "surfaceDoaGateDeg": 5.2, "airborneDoaGateDeg": 3.0, "airborneHeightM": 100.0,
    "fixedBMinCoverage": 0.50, "fixedBMinAgreement": 2 / 3, "fixedBMinSupportingStations": 2,
    "tdoaMatchGateUs": 1.8,
}
_MAP_TYPES = {"scenario_id": "str", "final_a": "uint16", "group_b": "int32", "status": "str", "pulse_count": "float64"}
_AUDIT_TYPES = {
    "scenario_id": "str", "final_a": "uint16", "candidate_b": "int32", "common_tdoa_windows": "int32",
    "pass_1p8us_windows": "int32", "pass_0p5us_windows": "int32", "median_tdoa_res_us": "float64",
    "h1_median_tdoa_us": "float64", "h2_median_tdoa_us": "float64", "comparable_tri_secs": "int32",
    "median_tri_dist_m": "float64", "median_surface_doa_deg": "float64", "accepted": "bool", "cluster_status": "str",
}
_RHYTHM_COLUMNS = ("scene_code", "final_a", "candidate_b", "tested_windows", "passing_windows", "distinct_seconds", "accepted")
_DOA_KEYS = ("platform_id", "second")
_TDOA_KEYS = ("station_a", "station_b", "second")


def _track_grids(grid, columns, value):
    if grid is None or grid.empty:
        return {}
    return {(scene, track): frame.drop_duplicates(list(columns)).set_index(list(columns))[value]
            for (scene, track), frame in grid.groupby(["scenario_id", "b_track_id"], sort=True)}


def _theory(grid, scene, track, keys):
    data = grid.get((scene, track))
    if data is None:
        return np.full(len(keys), np.nan), np.zeros(len(keys), dtype=bool)
    locations = data.index.get_indexer(pd.MultiIndex.from_arrays(keys.T))
    result = np.full(len(keys), np.nan)
    covered = locations >= 0
    result[covered] = data.to_numpy()[locations[covered]]
    return result, covered


def _group_windows(keys):
    order = np.lexsort(keys.T[::-1])
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)) + 1]
    ends = np.r_[starts[1:], len(keys)]
    return sorted_keys[starts], order, starts, ends


def _bearing_candidates(a, labels, seconds, previous, doa, options):
    final = np.zeros_like(previous)
    mapping, accepted, pulse_rows = [], [], []
    for code, scene in enumerate(a["scenarios"], start=1):
        scene_rows = np.flatnonzero((a["scenarioCode"] == code) & (labels > 0))
        tracks = sorted(track for key, track in doa if key == scene)
        single_claims = {}
        for group in np.unique(labels[scene_rows]):
            rows = scene_rows[labels[scene_rows] == group]
            keys, order, starts, ends = _group_windows(np.column_stack((a["platform_id"][rows], seconds[rows])))
            sorted_rows = rows[order]
            counts = ends - starts
            stations, station_pos = np.unique(keys[:, 0], return_inverse=True)
            sorted_angles = a["doa_deg"][sorted_rows].astype(float)
            gates = np.full(len(stations), options["surfaceDoaGateDeg"])
            for pos, station in enumerate(stations):
                mask = a["platform_id"][rows] == station
                if np.median(a["sensor_height_m"][rows[mask]]) >= options["airborneHeightM"]:
                    gates[pos] = options["airborneDoaGateDeg"]
            repeated_windows = np.repeat(np.arange(len(keys)), counts)
            group_candidates, baseline = [], []
            for track in tracks:
                bearings, present = _theory(doa, scene, track, keys)
                covered = np.isfinite(bearings)
                fit = np.abs(angle_delta(sorted_angles, bearings[repeated_windows])) <= gates[station_pos[repeated_windows]]
                per_window = np.add.reduceat(fit.astype(np.int32), starts) / counts
                wins = covered & (per_window >= options["fixedBMinAgreement"])
                covered_count = counts[covered].sum()
                coverage = covered_count / len(rows)
                pulse_agreement = fit.sum() / max(1, covered_count)
                window_agreement = wins.sum() / max(1, covered.sum())
                by_station = np.bincount(station_pos, weights=wins) / np.maximum(1, np.bincount(station_pos, weights=covered))
                support = np.count_nonzero(by_station >= options["fixedBMinAgreement"])
                if coverage < options["fixedBMinCoverage"]:
                    passes = coverage >= 0.15 and pulse_agreement >= 0.85 and window_agreement >= 0.85 and support >= 2 and present.sum() >= 15
                else:
                    passes = (min(pulse_agreement, window_agreement) >= options["fixedBMinAgreement"]
                              and support >= min(options["fixedBMinSupportingStations"], len(stations)))
                    if passes:
                        baseline.append(track)
                if passes:
                    group_candidates.append((track, support, window_agreement, pulse_agreement))
            index = len(mapping)
            claim = baseline[0] if len(baseline) == 1 else 0
            status = "matched" if claim else ("multiple_candidates_passed" if group_candidates else "no_candidate_passed")
            mapping.append([scene, group, claim, status, len(rows)])
            accepted.append(group_candidates)
            pulse_rows.append(rows)
            if claim:
                single_claims.setdefault(claim, []).append(index)
        for track, indices in single_claims.items():
            if len(indices) > 1:
                for index in indices:
                    mapping[index][2:4] = [0, "multiple_candidates_passed"]
            else:
                rows = pulse_rows[indices[0]]
                final[rows[previous[rows] == track]] = track
    frame = pd.DataFrame(mapping, columns=list(_MAP_TYPES)).astype(_MAP_TYPES) if mapping else pd.DataFrame()
    return final, frame, accepted, pulse_rows


@dataclass
class _PairWindows:
    keys: np.ndarray
    pairs: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    delay: np.ndarray
    median: np.ndarray
    spread: np.ndarray
    fraction: np.ndarray

    def select(self, code, group, gate):
        return np.flatnonzero((self.keys[:, 0] == code) & (self.keys[:, 1] == group)
                              & ((self.ends - self.starts) >= 5) & (self.spread <= gate))


def _pair_windows(a, labels, pairs, seconds):
    left, right = pairs.T
    keys = np.column_stack((a["scenarioCode"][left], labels[left], a["platform_id"][left], a["platform_id"][right], seconds[left]))
    unique, order, starts, ends = _group_windows(keys)
    delay = (a["toa_us"][right] - a["toa_us"][left])[order]
    fraction = np.clip(a["toa_us"][left] / 1e6 - seconds[left], 0.0, 1.0)[order]
    median = np.empty(len(starts))
    spread = np.empty(len(starts))
    median_fraction = np.empty(len(starts))
    for i, (start, end) in enumerate(zip(starts, ends)):
        median[i] = np.median(delay[start:end])
        spread[i] = np.median(np.abs(delay[start:end] - median[i]))
        median_fraction[i] = np.median(fraction[start:end])
    return _PairWindows(unique, pairs, order, starts, ends, delay, median, spread, median_fraction)


def associate_rhythm_pairs(a, labels, pairs, grid, candidates, final_b, mapping, options=None, *, windows=None, tdoa=None):
    """Promote legacy unique-window rhythm associations and passing pair endpoints."""
    audit = []
    if not len(pairs) or grid is None or grid.empty or mapping.empty:
        return final_b, mapping, pd.DataFrame(columns=_RHYTHM_COLUMNS, dtype=float)
    options = _DEFAULTS | (options or {})
    gate = options["tdoaMatchGateUs"]
    if windows is None:
        windows = _pair_windows(a, labels, pairs, np.floor(a["toa_us"] / 1e6).astype(np.int64))
    if tdoa is None:
        tdoa = _track_grids(grid, _TDOA_KEYS, "theo_tdoa_us")
    if isinstance(candidates, pd.DataFrame):
        accepted = candidates[candidates["reason"] == "accepted"] if not candidates.empty else candidates
        candidates = [accepted.loc[(accepted["scenario_id"] == row.scenario_id) & (accepted["final_a"] == row.final_a),
                                   ["candidate_b", "supporting_stations", "window_agreement", "pulse_agreement"]]
                      .to_numpy().tolist() if not accepted.empty else [] for row in mapping.itertuples()]
    mapping = mapping.copy()
    final_b = final_b.copy()
    claims = mapping["group_b"].to_numpy(copy=True)
    promotions = {}
    codes = {scene: code for code, scene in enumerate(a["scenarios"], start=1)}
    for row in mapping.itertuples():
        code = codes[row.scenario_id]
        pool = [record[0] for record in candidates[row.Index]]
        indices = windows.select(code, row.final_a, gate)
        if not len(indices) or not pool:
            continue
        keys = windows.keys[indices, 2:]
        theory = np.column_stack([_theory(tdoa, row.scenario_id, track, keys)[0] for track in pool])
        residual = np.abs(windows.median[indices, None] - theory)
        common = np.all(np.isfinite(residual), axis=1)
        match = residual <= gate
        total = int(common.sum())
        votes = match[common].sum(axis=0)
        winner = np.flatnonzero((votes >= 0.9 * total) & (total >= 5))
        selected = -1
        if len(winner) == 1:
            best = winner[0]
            rivals = np.arange(len(pool)) != best
            unique_fit = common & match[:, best] & ~match[:, rivals].any(axis=1)
            if len(np.unique(keys[unique_fit, 2])) >= 3 and np.all(votes[rivals] <= 0.5 * total):
                selected = best
        distinct_seconds = len(np.unique(keys[common, 2]))
        audit.extend((code, row.final_a, track, total, votes[c], distinct_seconds, c == selected) for c, track in enumerate(pool))
        if selected < 0 or row.status == "competing_clusters" or claims[row.Index] not in (0, pool[selected]):
            continue
        claims[row.Index] = pool[selected]
        passing_rows = []
        for local in np.flatnonzero(unique_fit):
            k = indices[local]
            lo, hi = windows.starts[k], windows.ends[k]
            observed = windows.delay[lo:hi, None]
            errors = np.abs(observed - theory[local])
            passing = (errors[:, selected] <= gate) & (errors[:, rivals] > gate).all(axis=1)
            passing_rows.append(windows.order[lo:hi][passing])
        promotions[row.Index] = pairs[np.concatenate(passing_rows)].ravel()
    counts = Counter(zip(mapping["scenario_id"], claims))
    for row in mapping.itertuples():
        claim = claims[row.Index]
        if claim == 0 or counts[row.scenario_id, claim] != 1:
            continue
        if row.group_b == 0:
            mapping.loc[row.Index, ["group_b", "status"]] = [claim, "rhythm_and_tdoa"]
        if row.Index in promotions:
            final_b[promotions[row.Index]] = claim
    return final_b, mapping, pd.DataFrame(audit, columns=_RHYTHM_COLUMNS, dtype=float)


@dataclass
class _Residuals:
    tracks: np.ndarray
    support: np.ndarray
    window_fit: np.ndarray
    pulse_fit: np.ndarray
    coarse: int
    pairs: np.ndarray
    common: int
    pass_gate: np.ndarray
    pass_half: np.ndarray
    delay: np.ndarray
    delay_h1: np.ndarray
    delay_h2: np.ndarray
    tri_count: np.ndarray
    distance: np.ndarray
    dist_h1: np.ndarray
    dist_h2: np.ndarray
    tri_gate: np.ndarray
    surface: np.ndarray


def _second_bearings(a, rows, seconds, stations):
    result = []
    bearings = a["doa_deg"]
    station_ids = a["platform_id"][rows]
    for station in stations:
        local = rows[station_ids == station]
        observed = [(second, len(group), circular_median(bearings[group])) for second, group in groups_by_second(seconds, local)]
        if observed:
            seconds_here, count, center = zip(*observed)
            result.append((np.asarray(seconds_here), np.asarray(count), np.asarray(center)))
        else:
            result.append((np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)))
    return result


def _triangulated_track(observations, station_enu_rows, max_second):
    station_doa = np.full((max_second + 1, len(observations)), np.nan)
    for i, (seconds, count, center) in enumerate(observations):
        keep = (count >= 5) & (seconds >= 0) & (seconds <= max_second)
        station_doa[seconds[keep], i] = center[keep]
    valid = np.isfinite(station_doa)
    result = []
    for second in np.flatnonzero(valid.sum(axis=1) >= 2):
        known = np.flatnonzero(valid[second])
        xy, usable = triangulate_bearings(known, station_doa[second, known], station_enu_rows, second)
        if usable:
            result.append((second, xy))
    if not result:
        return np.empty(0, dtype=np.intp), np.empty((0, 2))
    sec, xy = zip(*result)
    return np.asarray(sec), np.asarray(xy)


def _half_medians(values, seconds, midpoint, min_samples):
    left = seconds <= midpoint
    right = ~left
    first = np.median(values[left]) if left.sum() >= min_samples else np.nan
    second = np.median(values[right]) if right.sum() >= min_samples else np.nan
    return first, second


def _delay_residuals(scene, tracks, windows, code, group, tdoa, gate):
    indices = windows.select(code, group, gate)
    if not indices.size:
        return np.empty(0, dtype=np.int64), np.empty((0, len(tracks)))
    keys = windows.keys[indices, 2:]
    keys_next = keys.copy()
    keys_next[:, 2] += 1
    fraction = windows.fraction[indices]
    residuals = np.full((len(keys), len(tracks)), np.nan)
    for col, track in enumerate(tracks):
        delay, start = _theory(tdoa, scene, track, keys)
        following, end = _theory(tdoa, scene, track, keys_next)
        both = start & end
        delay[both] = (1 - fraction[both]) * delay[both] + fraction[both] * following[both]
        residuals[:, col] = np.abs(windows.median[indices] - delay)
    common = np.all(np.isfinite(residuals), axis=1)
    return keys[common, 2], residuals[common]


def _residuals(a, scene, code, group, pulses, coarse, seconds, pool, windows, pairs, tdoa,
               stations, station_positions, b_positions, b_enu, airborne, network_center, doa, options):
    tracks, support, window_fit, pulse_fit = np.asarray(pool).T
    tracks = tracks.astype(np.int32)
    gate = options["tdoaMatchGateUs"]
    midpoint = 0.5 * (seconds[pulses].min() + seconds[pulses].max())
    observed = _second_bearings(a, pulses, seconds, stations)
    tri_seconds, tri_xy = _triangulated_track(observed, station_positions, b_enu.shape[0] - 1)
    delay_sec, delays = _delay_residuals(scene, tracks, windows, code, group, tdoa, gate) if windows is not None and len(pairs) >= 25 else (np.empty(0), np.empty((0, len(tracks))))
    n = len(tracks)
    result = _Residuals(tracks, support, window_fit, pulse_fit, mode(coarse[pulses]), pairs, len(delay_sec),
                        (delays <= gate).sum(axis=0), (delays <= 0.50).sum(axis=0),
                        np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int32),
                        np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, 220.0), np.full(n, np.nan))
    for c, track in enumerate(tracks):
        if result.common:
            result.delay[c] = np.median(delays[:, c])
            result.delay_h1[c], result.delay_h2[c] = _half_medians(delays[:, c], delay_sec, midpoint, 4)
        track_position = b_positions[track]
        target = b_enu[tri_seconds, :, track_position]
        valid = np.isfinite(target).all(axis=1)
        if valid.any():
            xy = target[valid]
            distance = np.hypot(*(tri_xy[valid] - xy).T)
            median_range = np.median(np.hypot(*(xy - network_center).T))
            result.tri_gate[c] = max(220.0, median_range * np.tan(np.deg2rad(0.42)))
            result.tri_count[c] = len(distance)
            result.distance[c] = np.median(distance)
            result.dist_h1[c], result.dist_h2[c] = _half_medians(distance, tri_seconds[valid], midpoint, 3)
        errors = []
        for s, (units, count, center) in enumerate(observed):
            if airborne[s] or count.sum() < 200:
                continue
            keys = np.column_stack((np.full(len(units), stations[s]), units))
            predicted, _ = _theory(doa, scene, track, keys)
            valid = np.isfinite(predicted)
            if valid.any():
                errors.append(np.abs(angle_delta(center[valid], predicted[valid])))
        if errors:
            result.surface[c] = np.median(np.concatenate(errors))
    return result


def _veto_claim(stats, claim, windows_required):
    col = np.flatnonzero(stats.tracks == claim)
    if not col.size:
        return False
    c = col[0]
    adequate_tri = stats.tri_count[c] >= windows_required
    distance, gate = stats.distance[c], stats.tri_gate[c]
    surface = stats.surface[c]
    confirmed_tri = adequate_tri and distance <= 1.18 * gate and (not np.isfinite(surface) or surface <= 0.50)
    bad_tdoa = (not confirmed_tri and stats.common >= windows_required
                and (stats.pass_gate[c] < 0.70 * stats.common or stats.delay[c] > 0.85))
    return bad_tdoa or (adequate_tri and distance > 4.2 * gate)


def _threshold(span, fraction, lower, upper):
    return min(upper, max(lower, int(np.floor(fraction * span + 0.5))))


def _formation_pairs(stats_by_row, claims, mapping, b_positions, b_enu, span):
    active = list(stats_by_row.items())
    required = _threshold(span, 0.12, 8, 25)
    for i, (left_idx, left) in enumerate(active[:-1]):
        if claims[left_idx] != 0 or len(left.tracks) != 2:
            continue
        for right_idx, right in active[i + 1:]:
            if claims[right_idx] != 0 or left.coarse != right.coarse or set(left.tracks) != set(right.tracks):
                continue
            cols = np.array([np.flatnonzero(right.tracks == track)[0] for track in left.tracks])
            if min(left.tri_count.min(), right.tri_count[cols].min()) < required:
                continue
            position1, position2 = [b_positions[track] for track in left.tracks]
            separation = finite_median(np.hypot(*(b_enu[:, :, position1] - b_enu[:, :, position2]).T))
            margin = np.clip(0.22 * (separation if np.isfinite(separation) else 240.0), 35.0, 60.0)
            gate = 1.05 * max(left.tri_gate.max(), right.tri_gate.max())
            costs = left.distance + right.distance[cols[::-1]]
            if not np.isfinite(costs).all():
                continue
            best = int(np.argmin(costs))
            other = 1 - best
            if costs[best] + margin > costs[other] or max(left.distance[best], right.distance[cols[other]]) > gate:
                continue
            stable = True
            for left_half, right_half in ((left.dist_h1, right.dist_h1), (left.dist_h2, right.dist_h2)):
                split_cost = left_half + right_half[cols[::-1]]
                stable &= split_cost[best] < split_cost[other]
            if stable:
                claims[left_idx], claims[right_idx] = left.tracks[best], left.tracks[other]
                mapping.loc[[left_idx, right_idx], "status"] = "formation_pair_triangulation"


def _choose_candidate(stats, span, pulse_count, airborne):
    n = len(stats.tracks)
    required_delay = _threshold(span, 0.10, 8, 20)
    required_tri = _threshold(span, 0.05, 5, 10)
    indices = np.arange(n)
    if stats.common >= required_delay and np.isfinite(stats.delay).any():
        c = int(np.nanargmin(stats.delay))
        rivals = indices != c
        stable = all(not np.isfinite(halves).all() or halves[c] <= halves.min() + 1e-6
                     for halves in (stats.delay_h1, stats.delay_h2))
        residual = stats.delay[c]
        if stats.pass_gate[c] >= 0.90 * stats.common and residual <= 0.42 and stable:
            if n == 1 and (not np.isfinite(stats.distance[c]) or stats.distance[c] <= 1.60 * stats.tri_gate[c]):
                return c, "continuous_tdoa_single"
            if n > 1:
                diff = np.min(stats.delay[rivals] - residual)
                ratio = np.min(stats.delay[rivals] / max(0.06, residual))
                gap = (stats.pass_half[c] - stats.pass_half[rivals].max()) / stats.common
                if ((diff >= 0.12 and ratio >= 1.55) or (diff >= 0.09 and ratio >= 2.10 and residual <= 0.12)
                        or (gap >= 0.22 and diff >= 0.08)):
                    return c, "continuous_tdoa_dominance"

    feasible = np.flatnonzero((stats.tri_count >= required_tri) & (stats.distance <= 1.10 * stats.tri_gate))
    if len(feasible):
        c = feasible[np.argmin(stats.distance[feasible])]
        rivals = indices != c
        distance, gate, surface = stats.distance[c], stats.tri_gate[c], stats.surface[c]
        surf_ok = not np.isfinite(surface) or surface <= 1.15
        tdoa_ok = stats.common < 15 or (stats.delay[c] <= 0.50 and stats.pass_gate[c] >= 0.85 * stats.common)
        stable = all(not np.isfinite(halves[c]) or np.all(~np.isfinite(halves[rivals]) | (halves[c] <= halves[rivals] + 0.08 * gate))
                     for halves in (stats.dist_h1, stats.dist_h2))
        if surf_ok and tdoa_ok and stable:
            if n == 1 and stats.tri_count[c] >= max(6, required_tri + 2) and distance <= gate:
                return c, "triangulation_and_bearing_single"
            if n > 1:
                other = stats.distance[rivals]
                dist_margin = np.all(~np.isfinite(other) | (((other - distance) >= 0.20 * gate) & ((other / max(30.0, distance)) >= 1.32)))
                surf_margin = np.isfinite(surface) and np.all(np.isfinite(stats.surface[rivals]) & (stats.surface[rivals] - surface >= 0.35)) and distance <= 0.92 * gate
                if dist_margin or surf_margin:
                    return c, "triangulation_and_surface_dominance"

    min_pulses = min(25000, max(3000, 90.0 * span))
    surface_ok = np.all(airborne) or stats.surface[0] <= 0.65
    delay_ok = stats.common < 10 or (stats.delay[0] <= 0.50 and stats.pass_gate[0] >= 0.85 * stats.common)
    tri_ok = stats.tri_count[0] < 5 or stats.distance[0] <= 1.18 * stats.tri_gate[0]
    if (n == 1 and stats.support[0] >= 3 and min(stats.window_fit[0], stats.pulse_fit[0]) >= 0.88
            and pulse_count >= min_pulses and surface_ok and delay_ok and tri_ok):
        return 0, "multi_station_bearing_unique"
    return None, None


def _enforce_unique_claims(indices, claims, mapping):
    for track in np.unique(claims[indices]):
        if track <= 0:
            continue
        contenders = indices[claims[indices] == track]
        if len(contenders) < 2:
            continue
        counts = mapping.loc[contenders, "pulse_count"].to_numpy()
        winner = np.argmax(counts)
        others = np.arange(len(counts)) != winner
        losers = contenders[others] if counts[winner] >= 5 * counts[others].max() else contenders
        claims[losers] = 0
        mapping.loc[losers, "group_b"] = 0
        mapping.loc[losers, "status"] = "competing_clusters"


def _project_evidence(a, scene, track, pulses, seconds, stats, stations, airborne,
                      doa, tdoa, direct, source, inherited, options):
    if stats is not None and len(stats.pairs):
        left, right = stats.pairs.T
        keys = np.column_stack((a["platform_id"][left], a["platform_id"][right], seconds[left]))
        distinct, inverse = np.unique(keys, axis=0, return_inverse=True)
        predicted, _ = _theory(tdoa, scene, track, distinct)
        residual = np.abs(a["toa_us"][right] - a["toa_us"][left] - predicted[inverse])
        accepted = stats.pairs[residual <= options["tdoaMatchGateUs"]].ravel()
        direct[accepted] = track
    source[pulses[direct[pulses] == track]] = 1

    keys = np.column_stack((a["platform_id"][pulses], seconds[pulses]))
    distinct, inverse = np.unique(keys, axis=0, return_inverse=True)
    thetas, _ = _theory(doa, scene, track, distinct)
    del keys
    gate = np.where(airborne[np.searchsorted(stations, distinct[:, 0])], options["airborneDoaGateDeg"], options["surfaceDoaGateDeg"])
    in_gate = np.abs(angle_delta(a["doa_deg"][pulses].astype(float), thetas[inverse])) <= gate[inverse]
    verified = pulses[in_gate & (source[pulses] == 0)]
    source[verified] = 2
    inherited[verified] = track


def associate_b_continuous_residual(a, b, coarse, labels, doa_grid, tdoa_grid, previous_b, options=None):
    """Return B labels, direct evidence, provenance, mapping, audit, and pulse pairs."""
    options = _DEFAULTS | (options or {})
    seconds = np.floor(a["toa_us"] / 1e6).astype(np.int64)
    doa = _track_grids(doa_grid, _DOA_KEYS, "theo_doa_deg")
    tdoa = _track_grids(tdoa_grid, _TDOA_KEYS, "theo_tdoa_us")
    base_b, mapping, candidates, pulses_by_row = _bearing_candidates(a, labels, seconds, previous_b, doa, options)
    pairs = extract_intra_cluster_pairs(a, labels, options)
    windows = _pair_windows(a, labels, pairs, seconds) if len(pairs) else None
    direct, mapping, _ = associate_rhythm_pairs(a, labels, pairs, tdoa_grid, candidates, base_b, mapping, options,
                                               windows=windows, tdoa=tdoa)
    source = np.zeros(a["numPulses"], dtype=np.uint8)
    inherited = np.zeros_like(direct)
    audit = []
    if mapping.empty:
        return direct.copy(), direct, source, mapping, pd.DataFrame(), pairs
    claims = mapping["group_b"].to_numpy(copy=True)
    max_second = int(seconds.max(initial=0))
    pair_keys = np.column_stack((a["scenarioCode"][pairs[:, 0]], labels[pairs[:, 0]]))
    for code, scene in enumerate(a["scenarios"], start=1):
        tracks = sorted(track for name, track in doa if name == scene)
        scene_rows = np.flatnonzero((a["scenarioCode"] == code) & (labels > 0))
        if not tracks or not len(scene_rows):
            continue
        map_indices = np.flatnonzero(mapping["scenario_id"].to_numpy() == scene)
        span = max(10.0, seconds[scene_rows].max() - seconds[scene_rows].min() + 1)
        stations = np.unique(a["platform_id"][scene_rows])
        sample = scene_rows[::max(1, len(scene_rows) // 5000)]
        origin, rotation = enu_frame(np.median(a["sensor_lat_deg"][sample]), np.median(a["sensor_lon_deg"][sample]))
        station_positions = []
        airborne = np.empty(len(stations), dtype=bool)
        for s, station in enumerate(stations):
            rows = scene_rows[a["platform_id"][scene_rows] == station]
            airborne[s] = np.median(a["sensor_height_m"][rows]) >= options["airborneHeightM"]
            station_positions.append(station_enu(a, rows, seconds, max_second, origin, rotation))
        network_center = np.nanmean(np.nanmedian(station_positions, axis=1), axis=0)
        b_enu = tracks_enu(b, scene, np.asarray(a.get("epochPosixSec", [0.0] * len(a["scenarios"])))[code - 1],
                           tracks, max_second, origin, rotation)
        b_positions = {track: i for i, track in enumerate(tracks)}
        by_row = {}
        min_veto = _threshold(span, 0.08, 6, 15)
        for index in map_indices:
            if not candidates[index]:
                continue
            group = mapping.at[index, "final_a"]
            pulses = pulses_by_row[index]
            group_pairs = pairs[(pair_keys[:, 0] == code) & (pair_keys[:, 1] == group)]
            stats = _residuals(a, scene, code, group, pulses, coarse, seconds, candidates[index], windows, group_pairs,
                               tdoa, stations, station_positions, b_positions, b_enu, airborne, network_center, doa, options)
            by_row[index] = stats
            if claims[index] > 0 and _veto_claim(stats, claims[index], min_veto):
                claims[index] = 0
                mapping.loc[index, ["group_b", "status"]] = [0, "revoked_by_tdoa_or_tri_conflict"]
                direct[pulses] = 0

        _formation_pairs(by_row, claims, mapping, b_positions, b_enu, span)
        for index, stats in by_row.items():
            if claims[index] or mapping.at[index, "status"] == "competing_clusters":
                continue
            chosen, method = _choose_candidate(stats, span, mapping.at[index, "pulse_count"], airborne)
            if chosen is not None:
                claims[index] = stats.tracks[chosen]
                mapping.at[index, "status"] = method

        _enforce_unique_claims(map_indices, claims, mapping)
        for index in map_indices:
            track = claims[index]
            stats = by_row.get(index)
            if stats is not None:
                group, status = mapping.loc[index, ["final_a", "status"]]
                audit.extend((scene, group, candidate, stats.common, stats.pass_gate[c], stats.pass_half[c],
                              stats.delay[c], stats.delay_h1[c], stats.delay_h2[c], stats.tri_count[c], stats.distance[c],
                              stats.surface[c], candidate == track, status) for c, candidate in enumerate(stats.tracks))
            if track > 0:
                mapping.at[index, "group_b"] = track
                _project_evidence(a, scene, track, pulses_by_row[index], seconds, stats, stations, airborne,
                                  doa, tdoa, direct, source, inherited, options)

    result = direct.copy()
    keep = source == 2
    result[keep] = inherited[keep]
    residual = pd.DataFrame(audit, columns=list(_AUDIT_TYPES)).astype(_AUDIT_TYPES) if audit else pd.DataFrame()
    return result, direct, source, mapping, residual, pairs
