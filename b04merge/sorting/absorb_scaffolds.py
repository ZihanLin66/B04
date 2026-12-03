"""Discover local B scaffolds and decide when a coarse family needs review."""

from itertools import combinations

import numpy as np
import pandas as pd

from .split_dtoa_streams import _angular_offsets, _angular_summary
from .stage2 import _circular_delta
from .stage3 import _sincosd, wgs84_ecef


AUDIT_COLUMNS = (
    "scenario_id", "coarse_id", "b_track_id", "supporting_stations", "compat_2st_secs",
    "close_tri_secs", "median_tri_dist_m", "tight_tdoa_pairs", "median_tdoa_us", "core_param1",
    "core_param2", "core_dtoa_regime", "accepted_scaffold",
)
LEDGER_COLUMNS = (
    "scenario_id", "coarse_id", "micro_id", "platform_id", "start_sec", "end_sec", "pulse_count",
    "param1_median", "param2_median", "dtoa_regime", "pri_median_us", "before_a", "after_a",
    "temp_scaffold_b_discarded", "action_reason", "family_trigger",
)


def round_positive(number):
    return int(np.floor(number + 0.5))


def mode(values):
    if not values.size:
        return 0
    distinct, counts = np.unique(values, return_counts=True)
    return distinct[counts.argmax()]


def angle_delta(angle, theory):
    return np.remainder(angle - theory + 180.0, 360.0) - 180.0


def circular_median(angles):
    pivot, offsets = _angular_offsets(np.asarray(angles, dtype=float))
    return (pivot + np.median(offsets)) % 360.0


def finite_median(values):
    values = np.asarray(values)
    use = values[np.isfinite(values)]
    return np.median(use) if use.size else np.nan


def groups_by_second(seconds, rows):
    """Yield each observed second and its pulse rows in original row order."""
    if not len(rows):
        return
    keys = seconds[rows]
    if np.any(keys[1:] < keys[:-1]):
        order = np.argsort(keys, kind="stable")
        keys, rows = keys[order], rows[order]
    boundaries = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(rows)]):
        yield keys[start], rows[start:stop]


def enu_frame(latitude, longitude):
    origin, _, _ = wgs84_ecef(latitude, longitude, 0.0)
    lat, lon = np.deg2rad([latitude, longitude])
    east = (-np.sin(lon), np.cos(lon), 0.0)
    north = (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat))
    return origin[0], np.array([east, north])


def _nearest_indices(known, values):
    next_pos = np.searchsorted(known, values).clip(max=len(known) - 1)
    previous_pos = (next_pos - 1).clip(min=0)
    right_nearer = np.abs(known[next_pos] - values) <= np.abs(known[previous_pos] - values)
    return np.where(right_nearer, next_pos, previous_pos)


def station_enu(a, rows, seconds, max_second, origin, rotation):
    distinct, membership, counts = np.unique(seconds[rows], return_inverse=True, return_counts=True)
    fields = ("sensor_lat_deg", "sensor_lon_deg", "sensor_height_m")
    positions = [np.bincount(membership, weights=a[field][rows]) / counts for field in fields]
    xyz, _, _ = wgs84_ecef(*positions)
    xy = (xyz - origin) @ rotation.T
    result = np.full((max_second + 1, 2), np.nan)
    observed = (distinct >= 0) & (distinct <= max_second)
    for dim in range(2):
        keep = observed & np.isfinite(xy[:, dim])
        if keep.any():
            nearest = _nearest_indices(distinct[keep], np.arange(max_second + 1))
            result[:, dim] = xy[keep, dim][nearest]
    return result


def tracks_enu(b, scene, epoch, track_ids, max_second, origin, rotation):
    result = np.full((max_second + 1, 2, len(track_ids)), np.nan)
    points = b.get("points", pd.DataFrame())
    if points.empty:
        return result
    if "scenario_id" in points:
        points = points[points["scenario_id"] == scene]
    query = np.arange(max_second + 1) + 0.5
    for track_position, track in enumerate(track_ids):
        if "track_id" in points:
            rows = points[points["track_id"] == track]
        else:
            matching_tracks = b["tracks"].loc[b["tracks"]["track_id"] == track, "b_index"]
            if matching_tracks.empty:
                continue
            rows = points[points["b_index"] == matching_tracks.iloc[0]]
        if rows.empty:
            continue
        if "time_sec" in rows:
            times = rows["time_sec"].to_numpy(dtype=float)
            if np.median(times) > 1e7:
                times = times - epoch
        elif "posix_sec" in rows:
            times = rows["posix_sec"].to_numpy(dtype=float) - epoch
        else:
            times = rows["second"].to_numpy(dtype=float)
        times, first = np.unique(times, return_index=True)
        if times.size < 2:
            continue
        xyz, _, _ = wgs84_ecef(*(rows[field].to_numpy(dtype=float)[first] for field in ("lat_deg", "lon_deg", "height_m")))
        xy = (xyz - origin) @ rotation.T
        supported = np.abs(query - times[_nearest_indices(times, query)]) <= 4.5
        for dim in range(2):
            result[supported, dim, track_position] = np.interp(
                query[supported], times, xy[:, dim], left=np.nan, right=np.nan,
            )
    return result


def triangulate_bearings(stations, bearings, enu, second):
    missing = np.full(2, np.nan)
    if len(stations) < 2:
        return missing, False
    angles = np.deg2rad(bearings)
    east, north = np.sin(angles), np.cos(angles)
    cross = max(abs(east[i] * north[j] - north[i] * east[j]) for i, j in combinations(range(len(stations)), 2))
    if cross < np.sin(np.deg2rad(10.0)):
        return missing, False
    station_xy = np.array([enu[station][second] for station in stations])
    if not np.isfinite(station_xy).all():
        return missing, False
    matrix = np.column_stack((north, -east))
    target = np.sum(matrix * station_xy, axis=1)
    xy = np.linalg.solve(matrix.T @ matrix, matrix.T @ target)
    difference = xy - station_xy
    forward = difference[:, 0] * east + difference[:, 1] * north
    distance = np.hypot(*difference.T)
    return xy, np.isfinite(xy).all() and np.all((forward > 300.0) & (distance < 250000.0))


def pair_ray_valid_ratio(first, last, seconds, doa_first, doa_last, enu, max_range):
    accepted = 0
    for second, left, right in zip(seconds, doa_first, doa_last):
        xy, valid = triangulate_bearings((first, last), (left, right), enu, second)
        if valid and np.hypot(*(xy - enu[first][second])) <= max_range:
            accepted += 1
    return accepted / max(1, len(seconds))


def theoretical_tdoa(grid, stations_first, stations_last, time_seconds, interpolate=True):
    if grid.empty:
        return np.full(len(time_seconds), np.nan)
    indexed = grid.drop_duplicates(subset=["station_a", "station_b", "second"], keep="first")
    keys = pd.MultiIndex.from_frame(indexed[["station_a", "station_b", "second"]])
    values = indexed["theo_tdoa_us"].to_numpy()
    seconds = np.floor(time_seconds).astype(np.int32)
    current = keys.get_indexer(pd.MultiIndex.from_arrays([stations_first, stations_last, seconds]))
    theoretical = np.full(len(seconds), np.nan)
    has_current = current >= 0
    theoretical[has_current] = values[current[has_current]]
    if interpolate and has_current.any():
        following = keys.get_indexer(pd.MultiIndex.from_arrays([stations_first, stations_last, seconds + 1]))
        both = has_current & (following >= 0)
        fraction = time_seconds[both] - seconds[both]
        theoretical[both] = (1.0 - fraction) * theoretical[both] + fraction * values[following[both]]
    return theoretical


def track_grid(grid, track):
    return grid if grid.empty else grid[grid["b_track_id"] == track]


def coarse_lock_strength(a, coarse, pairs, seconds, sites, doa, tdoa_grid, track_ids, airborne, scenario):
    strength = np.zeros((int(coarse.max(initial=1)) + 1, len(track_ids)), dtype=np.int64)
    pairs = pairs[a["scenarioCode"][pairs[:, 0]] == scenario]
    if not len(pairs):
        return strength
    first, last = pairs.T
    station_idx = pd.Index(sites)
    st_first = station_idx.get_indexer(a["platform_id"][first])
    st_last = station_idx.get_indexer(a["platform_id"][last])
    usable = (st_first >= 0) & (st_last >= 0)
    first, last, st_first, st_last = first[usable], last[usable], st_first[usable], st_last[usable]
    time = seconds[first]
    observed = a["toa_us"][last] - a["toa_us"][first]
    gate = 1.5 + 2.5 * airborne
    for pos, track in enumerate(track_ids):
        theory = theoretical_tdoa(track_grid(tdoa_grid, track), sites[st_first], sites[st_last], time, False)
        d_first = np.abs(angle_delta(a["doa_deg"][first].astype(float), doa[st_first, time, pos]))
        d_last = np.abs(angle_delta(a["doa_deg"][last].astype(float), doa[st_last, time, pos]))
        hits = (np.abs(observed - theory) <= 0.55) & (d_first <= gate[st_first]) & (d_last <= gate[st_last])
        strength[:, pos] = np.bincount(coarse[first[hits]], minlength=strength.shape[0])
    return strength


def _doa_by_regime(a, seconds, airborne, theory, bearing_hits, pulse_regime, regime):
    station_doa = np.full(theory.shape, np.nan)
    station_p1 = np.full(theory.shape, np.nan)
    active = np.zeros(theory.shape[1], dtype=np.int32)
    accepted = []
    for pos, hits in enumerate(bearing_hits):
        if regime in (1, 2):
            hits = hits[pulse_regime[hits] == regime]
        elif regime == 3:
            hits = hits[pulse_regime[hits] != 2]
        accepted_seconds = []
        if len(hits) >= 200:
            # Compute trigonometry once for the station and keep the same per-second reduction order.
            windows = [(second, rows) for second, rows in groups_by_second(seconds, hits) if len(rows) >= 10]
            if len(windows) >= 5:
                boundaries = np.r_[0, np.cumsum([len(rows) for _, rows in windows])]
                bearings = a["doa_deg"][np.concatenate([rows for _, rows in windows])].astype(float)
                sine, cosine = _sincosd(bearings)
                gate = 0.95 + 0.55 * airborne[pos]
                for (second, rows), start, stop in zip(windows, boundaries[:-1], boundaries[1:]):
                    span = slice(start, stop)
                    pivot = np.rad2deg(np.arctan2(sine[span].sum(), cosine[span].sum()))
                    median = (pivot + np.median(_circular_delta(bearings[span] - pivot))) % 360.0
                    if abs(angle_delta(median, theory[second, pos])) <= gate:
                        accepted_seconds.append((second, rows, median))
        if len(accepted_seconds) >= 5:
            for second, rows, median in accepted_seconds:
                station_doa[second, pos] = median
                station_p1[second, pos] = np.median(a["param1"][rows].astype(float))
            active[pos] = len(accepted_seconds)
            hits = hits[np.isin(seconds[hits], [row[0] for row in accepted_seconds])]
            accepted.append(hits)
        else:
            accepted.append(np.empty(0, dtype=np.int32))
    return station_doa, station_p1, active, accepted


def _triangulation_pack(station_doa, station_p1, b_xy, site_enu, net_center):
    has_angles = np.isfinite(station_doa).sum(axis=1) >= 2
    possible = np.flatnonzero(has_angles)
    p1_here = station_p1[possible]
    candidate_seconds = possible[(np.nanmax(p1_here, axis=1) - np.nanmin(p1_here, axis=1)) <= 36.0]
    if len(candidate_seconds) < 8:
        return None
    distances = np.full(len(candidate_seconds), np.nan)
    ranges = np.full(len(candidate_seconds), np.nan)
    for pos, second in enumerate(candidate_seconds):
        estimate_b = b_xy[second]
        if not np.isfinite(estimate_b).all():
            continue
        ranges[pos] = np.hypot(*(estimate_b - net_center))
        stations = np.flatnonzero(np.isfinite(station_doa[second]))
        estimated, valid = triangulate_bearings(stations, station_doa[second, stations], site_enu, second)
        if valid:
            distances[pos] = np.hypot(*(estimated - estimate_b))
    if np.isfinite(distances).sum() < 6:
        return None
    typical_range = finite_median(ranges)
    if not np.isfinite(typical_range):
        typical_range = 25000.0
    tight = max(225.0, typical_range * np.tan(np.deg2rad(0.42)))
    median = max(240.0, typical_range * np.tan(np.deg2rad(0.45)))
    close = max(320.0, typical_range * np.tan(np.deg2rad(0.60)))
    close_seconds = candidate_seconds[np.isfinite(distances) & (distances <= close)]
    return candidate_seconds, close_seconds, finite_median(distances), tight, median


def _scaffold_tdoa(a, pairs, sites, airborne, theory, tdoa_grid, labels, family_rows):
    if not len(pairs) or tdoa_grid.empty:
        return 0, np.nan, np.inf
    first, last = pairs.T
    stations_a = a["platform_id"][first]
    stations_b = a["platform_id"][last]
    time = a["toa_us"][first] / 1e6
    predicted = theoretical_tdoa(tdoa_grid, stations_a, stations_b, time)
    keep = np.isfinite(predicted)
    if not keep.any():
        return 0, np.nan, np.inf
    first, last = first[keep], last[keep]
    elapsed = np.floor(time[keep]).astype(np.int32)
    st_first = np.searchsorted(sites, stations_a[keep])
    st_last = np.searchsorted(sites, stations_b[keep])
    gate = 1.4 + 1.8 * airborne
    err_first = np.abs(angle_delta(a["doa_deg"][first].astype(float), theory[st_first, elapsed]))
    err_last = np.abs(angle_delta(a["doa_deg"][last].astype(float), theory[st_last, elapsed]))
    near = (err_first <= gate[st_first]) & (err_last <= gate[st_last])
    first, last = first[near], last[near]
    offsets = np.abs((a["toa_us"][last] - a["toa_us"][first]) - predicted[keep][near])
    median = np.median(offsets) if len(offsets) >= 10 else np.nan
    min_cluster_median = np.inf
    for label in np.unique(labels[family_rows]):
        same = (labels[first] == label) & (labels[last] == label)
        if label > 0 and np.count_nonzero(same) >= 5000:
            min_cluster_median = min(min_cluster_median, np.median(offsets[same]))
    return np.count_nonzero(offsets <= 0.60), median, min_cluster_median


def _deduplicate_formation(a, labels, seconds, sites, airborne, b_enu, candidates):
    dropped = np.zeros(len(candidates), dtype=bool)
    if len(candidates) <= 1:
        return candidates, np.empty(0, dtype=np.int32)
    dominant = []
    for candidate in candidates:
        overlap = labels[candidate["matchedPulses"]]
        dominant.append(mode(overlap[overlap > 0]))
    for first, last in combinations(range(len(candidates)), 2):
        if dropped[first] or dropped[last]:
            continue
        if dominant[first] > 0 and dominant[last] > 0 and dominant[first] != dominant[last]:
            continue
        left, right = candidates[first], candidates[last]
        distance = np.hypot(*(b_enu[:, :, left["bPos"]] - b_enu[:, :, right["bPos"]]).T)
        separation = finite_median(distance)
        if not np.isfinite(separation) or separation > 650.0:
            continue
        p_left, p_right = left["matchedPulses"], right["matchedPulses"]
        overlap = len(np.intersect1d(p_left, p_right)) / max(1, min(len(p_left), len(p_right)))
        p1_difference = abs(left["coreP1"] - right["coreP1"])
        if overlap < 0.25 or p1_difference > 25.0:
            continue
        surface = np.union1d(p_left, p_right)
        surface = surface[~np.isin(a["platform_id"][surface], sites[airborne])]
        dual_seconds = 0
        for station in np.unique(a["platform_id"][surface]):
            station_rows = surface[a["platform_id"][surface] == station]
            for _, rows in groups_by_second(seconds, station_rows):
                if len(rows) >= 40 and _angular_summary(a["doa_deg"][rows])[1] >= 1.8:
                    dual_seconds += 1
        if dual_seconds < 12 or (left["nTdoaPairs"] == 0 and right["nTdoaPairs"] == 0):
            left_score = left["nTdoaPairs"] * 10 + left["closeSecs"] * 50 - left["medTriDist"]
            right_score = right["nTdoaPairs"] * 10 + right["closeSecs"] * 50 - right["medTriDist"]
            dropped[last if left_score >= right_score else first] = True
    return (
        [candidate for candidate, drop in zip(candidates, dropped) if not drop],
        [candidate["bTrackId"] for candidate, drop in zip(candidates, dropped) if drop],
    )


def discover_scaffolds(a, family, scene, rows, labels, seconds, sites, airborne, half_span, net_center,
                       doa, b_enu, site_enu, tdoa_grid, pairs, coarse, track_ids, locks, pulse_regime):
    family_pairs = pairs[coarse[pairs[:, 0]] == family]
    station_rows = [rows[a["platform_id"][rows] == station] for station in sites]
    candidates, audit = [], []
    for b_pos, track in enumerate(track_ids):
        other_locks = locks[:, b_pos].copy()
        other_locks[family] = 0
        if other_locks.max() >= 5000 and locks[family, b_pos] < 0.50 * other_locks.max():
            continue
        theory = doa[:, :, b_pos]
        hit_rows = []
        for station_idx, rows_here in enumerate(station_rows):
            d = np.abs(angle_delta(a["doa_deg"][rows_here].astype(float), theory[station_idx, seconds[rows_here]]))
            gate = max(0.40 * half_span[station_idx], 1.25 + 1.15 * airborne[station_idx])
            hit_rows.append(rows_here[d <= gate])

        best_close = -1
        best_dist = np.inf
        reg0_close_pulses = np.empty(0, dtype=np.int32)
        regime_data = {}
        for regime in (0, 1, 2, 3):
            station_doa, station_p1, active, pulse_sets = _doa_by_regime(a, seconds, airborne, theory.T, hit_rows, pulse_regime, regime)
            if np.count_nonzero(active >= 6) < 2:
                continue
            geometry = _triangulation_pack(station_doa, station_p1, b_enu[:, :, b_pos], site_enu, net_center)
            if geometry is None:
                continue
            candidate_seconds, close_seconds, distance, tight_limit, median_limit = geometry
            n_close = len(close_seconds)
            if regime == 0 and n_close >= 8 and distance <= median_limit:
                matched = np.concatenate(pulse_sets)
                reg0_close_pulses = matched[np.isin(seconds[matched], close_seconds)]
            elif regime in (1, 2) and n_close >= 10 and distance <= 0.93 * tight_limit and (active[~airborne] >= 8).any():
                matched = np.concatenate(pulse_sets)
                regime_data[regime] = (np.median(a["param1"][matched].astype(float)), pulse_sets)
            if n_close > best_close or (n_close == best_close and distance < best_dist):
                best_close, best_dist = n_close, distance
                best = (station_doa, active, pulse_sets, candidate_seconds, close_seconds, tight_limit, median_limit)
        if best_close < 0:
            continue
        station_doa, active, pulse_sets, candidate_seconds, close_seconds, tight_limit, median_limit = best
        multi_prf = len(regime_data) == 2 and abs(regime_data[1][0] - regime_data[2][0]) <= 30.0
        if multi_prf:
            pulse_sets = [np.unique(np.concatenate(parts)) for parts in zip(pulse_sets, regime_data[1][1], regime_data[2][1])]
        matched = np.concatenate(pulse_sets)
        core_p1 = np.median(a["param1"][matched].astype(float))
        core_p2 = np.median(a["param2"][matched].astype(float))
        close_pulses = matched[np.isin(seconds[matched], close_seconds)]
        if reg0_close_pulses.size:
            close_pulses = np.union1d(close_pulses, reg0_close_pulses)
        quantile_rows, percentiles = (close_pulses, [3, 97]) if len(close_pulses) >= 200 else (matched, [5, 95])
        p1_lo, p1_hi = np.percentile(a["param1"][quantile_rows].astype(float), percentiles, method="hazen")
        p2_lo, p2_hi = np.percentile(a["param2"][quantile_rows].astype(float), percentiles, method="hazen")
        regimes = pulse_regime[matched]
        n_reg1, n_reg2 = np.count_nonzero(regimes == 1), np.count_nonzero(regimes == 2)
        core_reg = 0
        if not multi_prf:
            if n_reg1 > n_reg2 and n_reg1 >= 200:
                core_reg = 1
            elif n_reg2 >= 200:
                core_reg = 2

        n_pairs, median_tdoa, min_label_median = _scaffold_tdoa(
            a, family_pairs, sites, airborne, theory, track_grid(tdoa_grid, track), labels, rows,
        )
        observed_b = max(12, np.count_nonzero(np.isfinite(b_enu[:, :, b_pos]).all(axis=1)))
        close_mate = (
            best_close >= max(10, round_positive(0.35 * observed_b))
            and n_pairs >= max(400, 45 * best_close) and np.isfinite(median_tdoa)
            and median_tdoa <= 0.58 and min_label_median <= 0.40 and best_dist <= tight_limit
        )
        shadow = core_reg != 1 and np.isfinite(median_tdoa) and median_tdoa > 0.45 and not close_mate
        reference_sites = ~airborne if (~airborne).any() else np.ones(len(sites), dtype=bool)
        tight_support = (active[reference_sites] >= min(8, max(4, round_positive(0.03 * observed_b)))).any()
        min_seconds = min(10, max(5, round_positive(0.035 * observed_b)))
        if core_reg == 1:
            accepted = best_dist <= tight_limit and best_close >= min_seconds and tight_support
        else:
            accepted = not shadow and (
                (n_pairs >= max(300, 10 * best_close) and np.isfinite(median_tdoa) and (median_tdoa <= 0.38 or close_mate) and best_close >= min_seconds)
                or (best_dist <= median_limit and best_close >= max(5, min_seconds - 2) and tight_support)
            )
        audit.append((
            scene, np.uint16(family), np.int32(track), np.int32(np.count_nonzero(active >= 6)),
            np.int32(len(candidate_seconds)), np.int32(best_close), best_dist, np.int32(n_pairs), median_tdoa,
            core_p1, core_p2, np.uint8(core_reg), bool(accepted),
        ))
        if accepted:
            candidates.append({
                "bPos": b_pos, "bTrackId": track, "coreP1": core_p1, "coreP2": core_p2,
                "p1Lo": min(core_p1 - 22.0, p1_lo), "p1Hi": max(core_p1 + 22.0, p1_hi),
                "p2Lo": min(core_p2 - 0.30, p2_lo), "p2Hi": max(core_p2 + 0.30, p2_hi),
                "coreReg": core_reg, "medTriDist": best_dist, "closeSecs": best_close,
                "nTdoaPairs": n_pairs, "medTdoaUs": median_tdoa, "stActiveSecs": active,
                "stSecDoa": station_doa, "matchedPulses": matched,
            })

    candidates, dropped = _deduplicate_formation(a, labels, seconds, sites, airborne, b_enu, candidates)
    if not audit:
        return candidates, pd.DataFrame()
    table = pd.DataFrame.from_records(audit, columns=AUDIT_COLUMNS)
    table.loc[table["b_track_id"].isin(dropped), "accepted_scaffold"] = False
    return candidates, table


def family_reorganization_reason(a, rows, labels, pairs, coarse, scaffolds, sites, airborne, half_span, seconds, doa):
    min_station_p1 = min(5000, max(400, round_positive(0.005 * len(rows))))
    min_station_bias = min(50000, max(2000, round_positive(0.04 * len(rows))))
    orig_labels = labels[rows]
    platform = a["platform_id"][rows]
    for label in np.unique(orig_labels):
        station_medians = []
        base_rows = rows[orig_labels == label]
        base_platform = platform[orig_labels == label]
        for station in sites:
            station_rows = base_rows[base_platform == station]
            if len(station_rows) >= min_station_p1:
                station_medians.append(np.median(a["param1"][station_rows].astype(float)))
        if len(station_medians) >= 2 and np.ptp(station_medians) > 65.0:
            return f"cross_station_param1_mismatch_A{label}"

    if len(pairs) and scaffolds:
        local_pairs = pairs[coarse[pairs[:, 0]] == coarse[rows[0]]]
        if len(local_pairs):
            scaffold_pulses = np.unique(np.concatenate([s["matchedPulses"] for s in scaffolds]))
            first, last = local_pairs.T
            first_a, last_a = labels[first], labels[last]
            touches = np.isin(first, scaffold_pulses) | np.isin(last, scaffold_pulses)
            count = np.count_nonzero(touches & (first_a > 0) & (last_a > 0) & (first_a != last_a))
            floor = min(1500, max(150, round_positive(0.005 * len(rows))))
            if count >= max(floor, round_positive(0.03 * len(local_pairs))):
                return f"cross_cluster_rhythm_pairs_{count}"

    dominant = []
    for scaffold in scaffolds:
        overlap = labels[scaffold["matchedPulses"]]
        label = mode(overlap[overlap > 0])
        dominant.append(label)
        if not label:
            continue
        for station_idx, station in enumerate(sites):
            station_rows = rows[(orig_labels == label) & (platform == station)]
            if len(station_rows) < min_station_bias:
                continue
            theory = doa[station_idx, seconds[station_rows], scaffold["bPos"]]
            error = angle_delta(a["doa_deg"][station_rows].astype(float), theory)
            limit = max(1.45, 0.50 * half_span[station_idx] + 1.10 * airborne[station_idx])
            if abs(finite_median(error)) >= limit:
                return f"station_bias_on_A{label}_vs_B{scaffold['bTrackId']}"
    if len(set(dominant)) < len(dominant):
        return "collapsed_scaffolds_in_same_cluster"
    return "clean"
