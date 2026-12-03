"""DTOA, bearing, and kinematic grouping of segments outside scaffold cores."""

from itertools import combinations

import numpy as np
import pandas as pd

from .absorb_scaffolds import angle_delta, circular_median, groups_by_second, mode, pair_ray_valid_ratio
from .stage3 import _sincosd


def _stable_unique(values):
    unique, first = np.unique(values, return_index=True)
    return unique[np.argsort(first)]


def _quantiles(values, percentiles):
    if not len(values):
        return np.full(len(percentiles), np.nan)
    return np.percentile(values.astype(float), percentiles, method="hazen")


def _columns(frame):
    return {column: frame[column].to_numpy() for column in frame}


def _find_tight_originals(meta, sites, owned, used):
    regroup = np.ones(len(meta["orig_a"]), dtype=bool)
    kept = {}
    for label in np.unique(meta["orig_a"]):
        if label in owned or label in used:
            continue
        rows = np.flatnonzero(meta["orig_a"] == label)
        medians = []
        for site in sites:
            station_rows = rows[meta["platform_id"][rows] == site]
            count = meta["pulse_count"][station_rows]
            if count.sum() >= 5000:
                values = meta["param1_median"][station_rows]
                order = np.argsort(values, kind="stable")
                median_index = np.searchsorted(np.cumsum(count[order]), 0.5 * count.sum())
                medians.append(values[order[median_index]])
        if len(medians) < 2 or np.ptp(medians) <= 65.0:
            used.add(int(label))
            regroup[rows] = False
            kept[label] = (rows, np.median(meta["param1_median"][rows]))
    return regroup, kept


def _combine_time_neighbors(a, raw_meta, raw_pulses):
    group_fields = ("platform_id", "s2_band_id", "orig_a", "dtoa_regime")
    keys = np.column_stack([raw_meta[field] for field in group_fields])
    order = np.lexsort((raw_meta["start_sec"], *keys.T[::-1]))
    groups = np.empty(len(order), dtype=np.intp)
    current_group = 0
    groups[order[0]] = current_group
    for previous, current in zip(order[:-1], order[1:]):
        merge = (
            np.array_equal(keys[previous], keys[current]) and raw_meta["start_sec"][current] - raw_meta["end_sec"][previous] <= 15
            and abs(raw_meta["param1_median"][current] - raw_meta["param1_median"][previous]) <= 28.0
            and abs(angle_delta(raw_meta["doa_center_deg"][current], raw_meta["doa_center_deg"][previous])) <= 4.0
        )
        if not merge:
            current_group += 1
        groups[current] = current_group
    meta_rows, pulse_rows = [], []
    for group in range(current_group + 1):
        rows = np.flatnonzero(groups == group)
        pulses = np.concatenate([raw_pulses[row] for row in rows])
        template = {field: raw_meta[field][rows[0]] for field in raw_meta}
        if len(pulses):
            template.update({
                "param1_median": np.median(a["param1"][pulses].astype(float)),
                "param2_median": np.median(a["param2"][pulses].astype(float)),
                "doa_center_deg": circular_median(a["doa_deg"][pulses]),
            })
        template.update({
            "micro_id": group + 1, "pulse_count": len(pulses),
            "start_sec": raw_meta["start_sec"][rows].min(), "end_sec": raw_meta["end_sec"][rows].max(),
        })
        meta_rows.append(template)
        pulse_rows.append(pulses)
    return _columns(pd.DataFrame.from_records(meta_rows)), pulse_rows, groups


def _boundary_rate(seconds, angles, head):
    if len(seconds) < 4:
        return 0.0
    count = min(8, len(seconds))
    times, doa = (seconds[:count], angles[:count]) if head else (seconds[-count:], angles[-count:])
    if times[-1] - times[0] < 3 or times[-1] - times[0] > 25:
        return 0.0
    unwrapped = np.r_[0.0, np.cumsum(angle_delta(doa[1:], doa[:-1]))]
    centered = times - times.mean()
    denom = np.sum(centered**2)
    return np.clip(np.sum(centered * (unwrapped - unwrapped.mean())) / denom, -2.5, 2.5) if denom > np.finfo(float).eps else 0.0


def _segment_observations(a, pulses, seconds):
    sec_sets, bearings = [], []
    boundaries = np.full((len(pulses), 4), np.nan)
    bands = np.full((len(pulses), 2), np.nan)
    param3 = np.full(len(pulses), np.nan)
    for row, indices in enumerate(pulses):
        observations = list(groups_by_second(seconds, indices))
        times = np.array([second for second, _ in observations], dtype=np.int32)
        angles = np.array([circular_median(a["doa_deg"][rows]) for _, rows in observations])
        sec_sets.append(times)
        bearings.append(angles)
        if len(indices):
            boundaries[row] = (
                circular_median(angles[:3]), circular_median(angles[-3:]),
                _boundary_rate(times, angles, True), _boundary_rate(times, angles, False),
            )
            bands[row] = _quantiles(a["param1"][indices], [5, 95])
            param3[row] = np.median(a["param3"][indices].astype(float))
    return sec_sets, bearings, boundaries, bands, param3


def _rhythm_links(raw_meta, groups, segment_ids, pairs, n_groups):
    links = np.zeros((n_groups, n_groups), dtype=np.int64)
    index = pd.Index(raw_meta["micro_id"])
    first = index.get_indexer(segment_ids[pairs[:, 0]])
    second = index.get_indexer(segment_ids[pairs[:, 1]])
    valid = (first >= 0) & (second >= 0)
    left, right = groups[first[valid]], groups[second[valid]]
    distinct = left != right
    np.add.at(links, (left[distinct], right[distinct]), 1)
    return links + links.T


def _same_agile_band(regs, bands, first, second):
    return (
        regs[first] == regs[second] == 1 and np.ptp(bands[first]) >= 65.0 and np.ptp(bands[second]) >= 65.0
        and abs(bands[first, 0] - bands[second, 0]) <= 14.0 and abs(bands[first, 1] - bands[second, 1]) <= 18.0
    )


def _boundary_errors(meta, boundaries, first, second):
    if meta["end_sec"][first] < meta["start_sec"][second]:
        early, late = first, second
    else:
        early, late = second, first
    gap = max(0.0, float(meta["start_sec"][late] - meta["end_sec"][early]))
    last_angle, last_rate = boundaries[early, (1, 3)]
    first_angle, first_rate = boundaries[late, (0, 2)]
    difference = abs(angle_delta(last_angle, first_angle))
    forward = (last_angle + last_rate * gap) % 360.0
    backward = (first_angle - first_rate * gap) % 360.0
    error = min(difference, abs(angle_delta(first_angle, forward)), abs(angle_delta(last_angle, backward)))
    return gap, difference, error


def _candidate_edges(meta, seconds, bearings, boundaries, bands, p3_median, station, airborne, enu, links, max_range):
    pairs = []
    regs, p1, p2 = meta["dtoa_regime"], meta["param1_median"], meta["param2_median"]
    for first, last in combinations(range(len(station)), 2):
        if not len(seconds[first]) or not len(seconds[last]):
            continue
        same_station = station[first] == station[last]
        air = airborne[station[first]]
        dp1, dp2, dp3 = abs(p1[first] - p1[last]), abs(p2[first] - p2[last]), abs(p3_median[first] - p3_median[last])
        if dp1 > 98.0 or dp2 > 0.55 + 0.15:
            continue
        lock_count = links[first, last]
        strong_lock = not same_station and lock_count >= 30
        same_band = _same_agile_band(regs, bands, first, last)
        shared, ix, iy = np.intersect1d(seconds[first], seconds[last], assume_unique=True, return_indices=True)
        left_doa, right_doa = bearings[first][ix], bearings[last][iy]
        ray = pair_ray_valid_ratio(station[first], station[last], shared, left_doa, right_doa, enu, max_range) if not same_station and len(shared) >= 4 else 0.0
        wide_ray = not same_station and len(shared) >= 4 and ray >= 0.78 and dp2 <= 0.35 and dp3 <= 16.0
        same_slice = False
        if same_station and len(shared) >= 2 and (regs[first] == 1 or regs[last] == 1):
            same_slice = np.median(np.abs(angle_delta(left_doa, right_doa))) <= 1.35 + 1.00 * (not air)
        if regs[first] > 0 and regs[last] > 0 and regs[first] != regs[last] and lock_count < 15 and not wide_ray and not same_slice and dp1 > 26.0:
            continue
        if same_slice:
            p1_max, p2_max = 98.0, 0.65
        elif wide_ray:
            p1_max, p2_max = 88.0, 0.55
        elif same_band:
            p1_max, p2_max = 55.0, 0.65
        else:
            p1_max = 38.0 + 18.0 * strong_lock
            p2_max = 0.55 + 0.15 * strong_lock
        if dp1 > p1_max or dp2 > p2_max:
            continue
        param_cost = 0.65 * (dp1 / p1_max) + 0.35 * (dp2 / p2_max)

        if same_station and len(shared) >= 2:
            distance = np.median(np.abs(angle_delta(left_doa, right_doa)))
            left_rate = meta["pulse_count"][first] / max(1, len(seconds[first]))
            right_rate = meta["pulse_count"][last] / max(1, len(seconds[last]))
            same_limit, skirt_limit = 2.2 - 0.55 * air, 4.3 - 1.90 * air
            minor_skirt = (meta["s2_band_id"][first] == meta["s2_band_id"][last] and min(left_rate, right_rate) < 0.45 * max(left_rate, right_rate) and distance <= skirt_limit)
            if distance > same_limit and not minor_skirt:
                continue
            edge_cost = 0.08 + 0.25 * param_cost if same_slice else 0.5 * param_cost + 0.1 * (distance / same_limit)
        elif same_station:
            gap, distance, kinematic = _boundary_errors(meta, boundaries, first, last)
            max_jump = min(16.0 - 5.0 * air, (3.8 - 1.5 * air) + (0.14 - 0.05 * air) * max(1.0, gap))
            verified = same_band and gap <= 25.0 and kinematic <= 2.8
            if not verified and (distance > max_jump or (dp3 > 18.0 and distance > 2.5)):
                continue
            edge_cost = (0.25 * param_cost + 0.20 * (kinematic / 2.8) if verified else
                         param_cost + 0.15 * min(1.0, gap / 60.0) + 0.15 * (distance / max_jump))
        else:
            if (regs[first] == 1 or regs[last] == 1) and abs(bands[first, 0] - bands[last, 0]) > 35.0 and not strong_lock and ray < 0.75:
                continue
            if strong_lock:
                edge_cost = 0.04 + 0.20 * param_cost
            elif lock_count >= 15:
                edge_cost = 0.35 * param_cost
            elif len(shared) >= 4:
                if ray < 0.70:
                    continue
                edge_cost = 0.65 * param_cost + 0.30 * (1.0 - ray)
            elif same_band and dp1 <= 22.0 and dp2 <= 0.45:
                edge_cost = param_cost + 0.30
            else:
                continue
        if edge_cost <= 0.95:
            pairs.append((edge_cost, first, last))
    return sorted(pairs, key=lambda pair: pair[0])


def _component_conflict(meta, left, right, seconds, bearings, boundaries, bands, p3, station, airborne, enu, locks, max_range):
    counts = meta["pulse_count"]
    for first in left[counts[left] >= 250]:
        for last in right[counts[right] >= 250]:
            same_station = station[first] == station[last]
            if not same_station and (locks >= 80 or counts[first] < 800 or counts[last] < 800):
                continue
            shared, ix, iy = np.intersect1d(seconds[first], seconds[last], assume_unique=True, return_indices=True)
            left_doa, right_doa = bearings[first][ix], bearings[last][iy]
            if same_station:
                air = airborne[station[first]]
                if len(shared) >= 3:
                    median = np.median(np.abs(angle_delta(left_doa, right_doa)))
                    left_rate = counts[first] / max(1, len(seconds[first]))
                    right_rate = counts[last] / max(1, len(seconds[last]))
                    same_band = meta["s2_band_id"][first] == meta["s2_band_id"][last]
                    adjacent = (
                        (same_band or locks >= 150) and (min(left_rate, right_rate) < 0.45 * max(left_rate, right_rate) or locks >= 150)
                        and median <= 4.6 - 2.0 * air
                    )
                    if median > 3.0 - 1.1 * air and not adjacent:
                        return True
                elif locks < 150:
                    gap, distance, kinematic = _boundary_errors(meta, boundaries, first, last)
                    verified = _same_agile_band(meta["dtoa_regime"], bands, first, last) and gap <= 25.0 and kinematic <= 2.8
                    max_jump = min(16.0 - 5.0 * air, (4.0 - 1.5 * air) + (0.12 - 0.04 * air) * max(1.0, gap))
                    if not verified and (distance > max_jump or (abs(p3[first] - p3[last]) > 20.0 and distance > 3.0)):
                        return True
            elif len(shared) >= 4 and pair_ray_valid_ratio(station[first], station[last], shared, left_doa, right_doa, enu, max_range) < 0.35:
                return True
    return False


def _component_station_doa(a, pulse_rows, sites, max_second):
    raw = np.full((max_second + 1, len(sites)), np.nan)
    observed_times = np.floor(a["toa_us"][pulse_rows] / 1e6).astype(np.int32)
    pulse_stations = a["platform_id"][pulse_rows]
    for pos, site in enumerate(sites):
        eligible = np.flatnonzero(pulse_stations == site)
        for second, rows in groups_by_second(observed_times, eligible):
            if 0 <= second <= max_second and len(rows) >= 20:
                raw[second, pos] = circular_median(a["doa_deg"][pulse_rows[rows]])
    return raw


def _station_kinematic_bridge(left, right, airborne):
    bridge = False
    for station, air in enumerate(airborne):
        left_seen, right_seen = np.isfinite(left[:, station]), np.isfinite(right[:, station])
        shared = left_seen & right_seen
        if np.count_nonzero(shared) >= 2:
            errors = np.abs(angle_delta(left[shared, station], right[shared, station]))
            if np.median(errors) > 2.4 - 0.7 * air:
                return False
            bridge = True

        only_left, only_right = left_seen & ~shared, right_seen & ~shared
        if not (only_left.any() and only_right.any()):
            continue
        seconds = np.flatnonzero(only_left | only_right)
        owners = only_left[seconds]
        angles = np.where(owners, left[seconds, station], right[seconds, station])
        for idx in np.flatnonzero(owners[1:] != owners[:-1]):
            gap = seconds[idx + 1] - seconds[idx]
            difference = abs(angle_delta(angles[idx], angles[idx + 1]))
            before = np.flatnonzero(owners[:idx + 1] == owners[idx])
            after = idx + 1 + np.flatnonzero(owners[idx + 1:] == owners[idx + 1])
            left_rate = _boundary_rate(seconds[before], angles[before], False)
            right_rate = _boundary_rate(seconds[after], angles[after], True)
            predicted_left = (angles[idx] + left_rate * gap) % 360.0
            predicted_right = (angles[idx + 1] - right_rate * gap) % 360.0
            error = min(difference, abs(angle_delta(angles[idx + 1], predicted_left)), abs(angle_delta(angles[idx], predicted_right)))
            if (gap <= 30.0 and error <= 2.8) or difference <= (6.0 - 2.5 * air) + 0.25 * max(1.0, gap):
                bridge = True
            else:
                return False
    return bridge


def _cross_station_track_conflict(left, right, enu, max_range):
    for first in range(left.shape[1]):
        for last in range(right.shape[1]):
            if first == last:
                continue
            shared = np.flatnonzero(np.isfinite(left[:, first]) & np.isfinite(right[:, last]))
            if len(shared) >= 4 and pair_ray_valid_ratio(first, last, shared, left[shared, first], right[shared, last], enu, max_range) < 0.35:
                return True
    return False


def _localize_component(members, stations, seconds, bearings, enu, max_range):
    max_second = len(enu[0]) - 1
    raw = np.full((max_second + 1, len(enu)), np.nan)
    for row in members:
        valid = (seconds[row] >= 0) & (seconds[row] <= max_second)
        raw[seconds[row][valid], stations[row]] = bearings[row][valid]
    points = []
    observations = [np.flatnonzero(np.isfinite(values)) for values in raw.T]
    for second in range(0, max_second + 1, 4):
        directions, stations_xy = [], []
        for station, observed in enumerate(observations):
            lower, upper = np.searchsorted(observed, [second - 3, second + 4])
            nearby = observed[lower:upper]
            if nearby.size:
                directions.append(circular_median(raw[nearby, station]))
                stations_xy.append(enu[station][second])
        if len(directions) < 2:
            continue
        east, north = _sincosd(directions)
        directions = np.column_stack((east, north))
        matrix = np.column_stack((-north, east))
        stations_xy = np.array(stations_xy)
        if not np.isfinite(stations_xy).all() or np.linalg.cond(matrix) >= 28.0:
            continue
        destination = np.sum(matrix * stations_xy, axis=1)
        position = np.linalg.lstsq(matrix, destination, rcond=None)[0]
        delta = position - stations_xy
        if np.all(np.sum(delta * directions, axis=1) > 500.0) and np.all(np.linalg.norm(delta, axis=1) < max_range):
            points.append((second, *position))
    return np.array(points).reshape(-1, 3)


def _speeds(points, min_duration):
    elapsed = np.diff(points[:, 0])
    valid_time = elapsed >= min_duration
    d_xy = np.diff(points[:, 1:], axis=0)[valid_time]
    return np.hypot(*d_xy.T) / elapsed[valid_time]


def _coalesce_by_kinematics(a, meta, pulses, component, seconds, bearings, stations, sites, airborne, enu, max_range):
    max_second = len(enu[0]) - 1
    while True:
        candidates = []
        for label in _stable_unique(component):
            members = np.flatnonzero(component == label)
            if meta["pulse_count"][members].sum() < 8000:
                continue
            rows = np.concatenate([pulses[member] for member in members])
            band = _quantiles(a["param1"][rows], [5, 95])
            if np.ptp(band) >= 65.0:
                candidates.append((label, members, rows, band))
        changed = False
        for left, right in combinations(candidates, 2):
            label, members, rows, band = left
            _, members_other, rows_other, band_other = right
            if abs(band[0] - band_other[0]) > 16.0 or abs(band[1] - band_other[1]) > 22.0:
                continue
            first = _component_station_doa(a, rows, sites, max_second)
            last = _component_station_doa(a, rows_other, sites, max_second)
            if not _station_kinematic_bridge(first, last, airborne) or _cross_station_track_conflict(first, last, enu, max_range):
                continue
            left_points = _localize_component(members, stations, seconds, bearings, enu, max_range)
            right_points = _localize_component(members_other, stations, seconds, bearings, enu, max_range)
            internal_speeds = np.r_[_speeds(left_points, 8.0), _speeds(right_points, 8.0)]
            max_speed = min(480.0, max(265.0, 1.30 * np.median(internal_speeds))) if internal_speeds.size >= 2 else 265.0
            joined = _localize_component(np.r_[members, members_other], stations, seconds, bearings, enu, max_range)
            if np.all(_speeds(joined, 5.0) <= max_speed):
                component[members_other] = label
                changed = True
                break
        if not changed:
            return component


def _minimum_boundary_error(seconds, angles, refs, start, end, target_angle):
    best = (np.inf, np.inf)
    for row in refs:
        t, d = seconds[row], angles[row]
        if not len(t):
            continue
        in_window = (t >= start) & (t <= end)
        if in_window.any():
            gap, median = 0.0, circular_median(d[in_window])
        elif t[-1] < start:
            gap, median = float(start - t[-1]), circular_median(d[-3:])
        else:
            gap, median = float(t[0] - end), circular_median(d[:3])
        candidate = (gap, abs(angle_delta(median, target_angle)))
        best = min(best, candidate)
    return best


def _station_attachment_limit(gap, airborne):
    return min(7.5 - 3.0 * airborne, (3.2 - 1.2 * airborne) + (0.07 - 0.025 * airborne) * gap)


def _closest_metadata_row(tiny, row, peer, candidates):
    gaps = np.maximum(0, np.maximum(peer["start_sec"][candidates] - tiny["end_sec"][row], tiny["start_sec"][row] - peer["end_sec"][candidates]))
    closest = int(np.argmin(gaps))
    angle = abs(angle_delta(peer["doa_center_deg"][candidates[closest]], tiny["doa_center_deg"][row]))
    return gaps[closest], angle


def _best_major(a, meta, pulses, tiny, tiny_quantiles, tiny_p2, component, major_labels, seconds, angles, stations, airborne):
    best_label, best_score, best_observed = -1, np.inf, False
    tiny_regimes = meta["dtoa_regime"][tiny]
    for label in major_labels:
        members = np.flatnonzero(component == label)
        pulse_rows = np.concatenate([pulses[member] for member in members])
        band = _quantiles(a["param1"][pulse_rows], [2, 10, 50, 90, 98])
        regimes = meta["dtoa_regime"][members]
        cross_regime = (tiny_regimes > 0).any() and (regimes > 0).any() and not np.isin(tiny_regimes[tiny_regimes > 0], regimes[regimes > 0]).any()
        span = band[3] - band[1]
        lower_diff, upper_diff = abs(tiny_quantiles[0] - band[1]), abs(tiny_quantiles[2] - band[3])
        if cross_regime:
            if span < 45.0 or tiny_quantiles[0] < band[0] - 5.0 or tiny_quantiles[2] > band[4] + 5.0:
                continue
        elif (span >= 65.0 or (tiny_regimes == 1).any() or mode(regimes) == 1) and lower_diff > 42.0 and upper_diff > 42.0:
            continue
        observed, all_covered, conflict = False, True, False
        max_angle = 0.0
        for row in tiny:
            same_site = members[stations[members] == stations[row]]
            if not same_site.size:
                all_covered = False
                continue
            gap, angle = _minimum_boundary_error(seconds, angles, same_site, meta["start_sec"][row], meta["end_sec"][row], meta["doa_center_deg"][row])
            if angle > _station_attachment_limit(gap, airborne[stations[row]]) or (cross_regime and gap > 120.0):
                conflict = True
                break
            observed |= gap <= 35.0 or cross_regime
            max_angle = max(max_angle, angle)
        if conflict or (cross_regime and not all_covered):
            continue
        overall_gap = np.maximum(0, np.maximum(
            meta["start_sec"][members, None] - meta["end_sec"][tiny], meta["start_sec"][tiny] - meta["end_sec"][members, None],
        )).min()
        if not observed and overall_gap > 120.0:
            continue
        median_diff = abs(tiny_quantiles[1] - band[2])
        dp2 = abs(tiny_p2 - np.median(meta["param2_median"][members]))
        max_param1 = 65.0 + 25.0 * ((dp2 <= 0.45 and (observed or lower_diff <= 35.0)) or cross_regime)
        if median_diff <= max_param1:
            score = median_diff / 45.0 + max_angle / 3.0 + 0.45 * min(2.0, overall_gap / 45.0) + 0.25 * cross_regime
            if (observed and not best_observed) or (observed == best_observed and score < best_score):
                best_label, best_score, best_observed = label, score, observed
    return best_label, best_score, best_observed


def _best_kept(meta, tiny, tiny_p1, original, kept, stations, airborne):
    best_label, best_score, best_observed = 0, np.inf, False
    tiny_regime = mode(meta["dtoa_regime"][tiny])
    for label, (rows, p1) in kept.items():
        regime = mode(original["dtoa_regime"][rows])
        if tiny_regime > 0 and regime > 0 and not (meta["dtoa_regime"][tiny] == regime).any():
            continue
        observed, conflict = False, False
        max_angle = 0.0
        for row in tiny:
            same_site = rows[original["platform_id"][rows] == meta["platform_id"][row]]
            if same_site.size:
                gap, angle = _closest_metadata_row(meta, row, original, same_site)
                if angle > _station_attachment_limit(gap, airborne[stations[row]]):
                    conflict = True
                    break
                observed |= gap <= 35.0
                max_angle = max(max_angle, angle)
        if not conflict and abs(tiny_p1 - p1) <= 45.0:
            score = abs(tiny_p1 - p1) / 40.0 + max_angle / 3.0
            if (observed and not best_observed) or (observed == best_observed and score < best_score):
                best_label, best_score, best_observed = label, score, observed
    return best_label, best_score, best_observed


def _best_anchored(meta, tiny, tiny_quantiles, tiny_p2, anchored, anchored_bounds, stations, airborne):
    best_label, best_score = 0, np.inf
    for label, (members, p1, p2) in anchored_bounds.items():
        if tiny_quantiles[0] < p1[0] - 3.0 or tiny_quantiles[2] > p1[2] + 3.0 or tiny_p2 < p2[0] - 0.15 or tiny_p2 > p2[1] + 0.15:
            continue
        max_angle, valid = 0.0, True
        for row in tiny:
            same_site = members[anchored["platform_id"][members] == meta["platform_id"][row]]
            if not same_site.size:
                valid = False
                break
            gap, angle = _closest_metadata_row(meta, row, anchored, same_site)
            bonus = 1.2 * (meta["orig_a"][row] == label)
            limit = (3.3 - 1.0 * airborne[stations[row]]) + bonus + 0.05 * gap
            if gap > 20.0 or angle > limit:
                valid = False
                break
            max_angle = max(max_angle, angle)
        if valid:
            score = abs(tiny_quantiles[1] - p1[1]) / 40.0 + max_angle / 3.0
            if score < best_score:
                best_label, best_score = label, score
    return best_label, best_score


def _attach_orphans(a, meta, pulses, original, kept, anchors, anchor_ids, anchor_pulses,
                    component, seconds, angles, station, airborne):
    components = _stable_unique(component)
    counts = np.array([meta["pulse_count"][component == label].sum() for label in components])
    min_major = min(20000, max(1500, 0.02 * counts.sum()))
    major = components[counts >= min_major]
    if not major.size and not kept:
        major = components[[counts.argmax()]]

    anchor_bounds = {}
    for label in np.unique(anchor_ids[anchor_ids > 0]):
        members = np.flatnonzero(anchor_ids == label)
        rows = np.concatenate([anchor_pulses[row] for row in members])
        anchor_bounds[label] = (members, _quantiles(a["param1"][rows], [1, 50, 99]), _quantiles(a["param2"][rows], [1, 99]))
    direct = np.zeros(len(component), dtype=np.uint16)
    for label in components:
        if label in major:
            continue
        tiny = np.flatnonzero(component == label)
        tiny_pulses = np.concatenate([pulses[row] for row in tiny])
        quantiles = _quantiles(a["param1"][tiny_pulses], [10, 50, 90])
        param2 = np.median(meta["param2_median"][tiny])
        big, big_score, big_observed = _best_major(
            a, meta, pulses, tiny, quantiles, param2, component, major, seconds, angles, station, airborne,
        )
        kept_id, kept_score, kept_observed = _best_kept(meta, tiny, quantiles[1], original, kept, station, airborne)
        anchor_id, anchor_score = _best_anchored(meta, tiny, quantiles, param2, anchors, anchor_bounds, station, airborne)
        if big_observed or kept_observed or anchor_id:
            scores = (kept_score if kept_observed else np.inf, big_score if big_observed else np.inf, anchor_score if anchor_id else np.inf)
            winner = np.argmin(scores)
            if winner == 1:
                component[tiny] = big
            else:
                direct[tiny] = kept_id if winner == 0 else anchor_id
        elif kept_id and (kept_score <= big_score or big < 0):
            direct[tiny] = kept_id
        elif big >= 0:
            component[tiny] = big
    return direct


def _map_components(meta, original, kept, component, direct, active, owned, used, next_cluster):
    components = _stable_unique(component[active])
    sizes = [meta["pulse_count"][active & (component == label)].sum() for label in components]
    ordered = components[np.argsort(-np.array(sizes), kind="stable")]
    for label in ordered:
        members = np.flatnonzero(active & (component == label))
        reuse = 0
        if kept:
            median = np.median(meta["param1_median"][members])
            best_kept = min(kept, key=lambda group: abs(kept[group][1] - median))
            if abs(kept[best_kept][1] - median) <= 26.0:
                original_rows = kept[best_kept][0]
                conflict = False
                for row in members:
                    same = original_rows[
                        (original["platform_id"][original_rows] == meta["platform_id"][row])
                        & (original["start_sec"][original_rows] <= meta["end_sec"][row])
                        & (original["end_sec"][original_rows] >= meta["start_sec"][row])
                    ]
                    if same.size and np.median(np.abs(angle_delta(original["doa_center_deg"][same], meta["doa_center_deg"][row]))) > 3.0:
                        conflict = True
                        break
                if not conflict:
                    reuse = best_kept
        if reuse:
            direct[members] = reuse
            continue
        best_weight = 0
        original_candidates = meta["orig_a"][members]
        for candidate in np.unique(original_candidates):
            if candidate in used or candidate in owned:
                continue
            weight = meta["pulse_count"][members[original_candidates == candidate]].sum()
            if weight > best_weight:
                reuse, best_weight = candidate, weight
        if not reuse:
            next_cluster += 1
            reuse = next_cluster
        used.add(int(reuse))
        direct[members] = reuse
    return direct, next_cluster


def cluster_unanchored(a, unanchored, un_pulses, anchored, anchor_ids, anchor_pulses,
                       seconds, sites, airborne, enu, pairs, segment_ids, owned, used, next_cluster, options):
    """Retain consistent original groups and regroup the remaining segments."""
    original = _columns(unanchored)
    output = original["orig_a"].copy()
    regroup, kept = _find_tight_originals(original, sites, owned, used)
    pool = np.flatnonzero(regroup)
    if not pool.size:
        return output, next_cluster
    raw = {field: original[field][pool] for field in original}
    meta, pulses, groups = _combine_time_neighbors(a, raw, [un_pulses[row] for row in pool])
    station = np.searchsorted(sites, meta["platform_id"])
    times, angles, boundaries, bands, param3 = _segment_observations(a, pulses, seconds)
    links = _rhythm_links(raw, groups, segment_ids, pairs, len(pulses))
    max_range = options.get("maxTargetRangeM", 500000.0)
    edges = _candidate_edges(meta, times, angles, boundaries, bands, param3, station, airborne, enu, links, max_range)
    component = np.arange(len(pulses))
    for _, first, last in edges:
        if component[first] == component[last]:
            continue
        left, right = np.flatnonzero(component == component[first]), np.flatnonzero(component == component[last])
        locks = links[np.ix_(left, right)].sum()
        if not _component_conflict(meta, left, right, times, angles, boundaries, bands, param3, station, airborne, enu, locks, max_range):
            component[right] = component[first]
    component = _coalesce_by_kinematics(a, meta, pulses, component, times, angles, station, sites, airborne, enu, max_range)
    direct = _attach_orphans(a, meta, pulses, original, kept, _columns(anchored), anchor_ids, anchor_pulses,
                             component, times, angles, station, airborne)
    active = direct == 0
    if np.count_nonzero(active) >= 2:
        component[active] = _coalesce_by_kinematics(
            a, {field: values[active] for field, values in meta.items()}, [pulses[row] for row in np.flatnonzero(active)],
            component[active], [times[row] for row in np.flatnonzero(active)], [angles[row] for row in np.flatnonzero(active)],
            station[active], sites, airborne, enu, max_range,
        )
    if active.any():
        direct, next_cluster = _map_components(meta, original, kept, component, direct, active, owned, used, next_cluster)
    output[pool] = direct[groups]
    return output, next_cluster
