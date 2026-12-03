"""Final pulse-level review of Stage 6 groups."""

from typing import NamedTuple

import numpy as np
import pandas as pd


_DEFAULTS = {
    "mainBandQuantileLow": 0.005,
    "mainBandQuantileHigh": 0.995,
    "mainBandPad": (2.0, 0.10, 2.5),
    "corrDoaJumpDeg": 6.0,
    "corrBDoaRejectDeg": 5.6,
    "corrReassignImproveDeg": 3.0,
    "corrReassignMarginDeg": 1.5,
    "corrMinIsolatedPulses": 5,
    "airborneDoaGateDeg": 3.0,
}
_REASONS = (
    "kept", "reassigned_b_doa_conflict", "reassigned_doa_jump", "reassigned_param_band",
    "rescued_from_pending", "pending_b_doa_gate", "pending_doa_jump", "pending_param_outlier",
    "pending_isolated_burst",
)
_PROFILE_COLUMNS = (
    "scenario_id", "a_group_id", "coarse_id", "b_index", "b_track_id", "pulse_count_s6",
    "param1_low", "param1_high", "param2_low", "param2_high",
)


class _Profiles(NamedTuple):
    coarse: np.ndarray
    b_index: np.ndarray
    p1_p2: np.ndarray
    p3: np.ndarray
    table: pd.DataFrame


def _angle_error(angle, reference):
    return np.abs(np.remainder(angle - reference + 180.0, 360.0) - 180.0)


def _bounds(values, pad, options):
    sorted_values = np.sort(np.asarray(values, dtype=float), axis=0)
    size = len(sorted_values)
    low = max(1, int(np.floor(options["mainBandQuantileLow"] * size))) - 1
    high = min(size, int(np.ceil(options["mainBandQuantileHigh"] * size))) - 1
    return np.stack((sorted_values[low] - pad, sorted_values[high] + pad), axis=-1)


def _group_profiles(a, coarse, a_before, b_before, track_ids, options):
    n_groups = int(a_before.max()) + 1
    stations = np.asarray(a["stations"]).reshape(-1)
    group_coarse = np.zeros(n_groups, dtype=np.uint16)
    group_track = np.zeros(n_groups, dtype=np.int32)
    p1_p2_bounds = np.full((n_groups, 2, 2), np.nan)
    p3_bounds = np.full((n_groups, stations.size, 2), np.nan)
    p1, p2, p3 = (np.asarray(a[f"param{index}"]).reshape(-1) for index in (1, 2, 3))
    scenario_codes = np.asarray(a["scenarioCode"]).reshape(-1)
    scenarios = np.asarray(a["scenarios"]).reshape(-1)
    platforms = np.asarray(a["platform_id"]).reshape(-1)
    padding = np.asarray(options["mainBandPad"], dtype=float)

    positive = np.flatnonzero(a_before > 0).astype(np.int32)
    order = np.argsort(a_before[positive], kind="stable")
    rows_by_group = positive[order]
    del positive, order
    groups = a_before[rows_by_group]
    cuts = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    profiles = []
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, groups.size]):
        rows = rows_by_group[start:end]
        group = groups[start]
        group_coarse[group] = coarse[rows[0]]
        b_values = b_before[rows]
        b_values = b_values[b_values > 0]
        if b_values.size:
            track_indices, counts = np.unique(b_values, return_counts=True)
            group_track[group] = track_indices[np.argmax(counts)]

        sampled = rows[::max(1, len(rows) // 10_000)]
        bounds = _bounds(np.column_stack((p1[sampled], p2[sampled])), padding[:2], options)
        p1_p2_bounds[group] = bounds
        row_stations = platforms[rows]
        for station_index, station in enumerate(stations):
            station_rows = rows[row_stations == station]
            if station_rows.size:
                sampled = station_rows[::max(1, len(station_rows) // 5_000)]
                p3_bounds[group, station_index] = _bounds(p3[sampled], padding[2], options)
            else:
                p3_bounds[group, station_index] = (-np.inf, np.inf)

        linked_index = group_track[group]
        track_id = track_ids[linked_index - 1] if linked_index else np.int32(0)
        profiles.append((
            scenarios[scenario_codes[rows[0]] - 1], np.uint32(group), group_coarse[group],
            linked_index, track_id, np.int32(len(rows)), *bounds.ravel(),
        ))

    table = pd.DataFrame.from_records(profiles, columns=_PROFILE_COLUMNS)
    return _Profiles(group_coarse, group_track, p1_p2_bounds, p3_bounds, table)


def _station_reference(a_before, doa, sorted_rows, starts, ends, positions, n_seconds, n_groups):
    counts = np.zeros((n_seconds, n_groups), dtype=np.int32)
    sine = np.zeros((n_seconds, n_groups))
    cosine = np.zeros((n_seconds, n_groups))
    for start, end, position in zip(starts, ends, positions):
        if not 0 <= position < n_seconds:
            continue
        rows = sorted_rows[start:end]
        groups = a_before[rows]
        positive = groups > 0
        if not positive.any():
            continue
        groups = groups[positive]
        radians = np.deg2rad(doa[rows[positive]].astype(float))
        counts[position] = np.bincount(groups, minlength=n_groups)
        sine[position] = np.bincount(groups, weights=np.sin(radians), minlength=n_groups)
        cosine[position] = np.bincount(groups, weights=np.cos(radians), minlength=n_groups)

    # Sum the current second and its two neighbors with zero padding.
    smooth = []
    for values in (counts, sine, cosine):
        summed = values.copy()
        summed[1:] += values[:-1]
        summed[:-1] += values[1:]
        smooth.append(summed)
    support, sine, cosine = smooth
    reference = np.full((n_seconds, n_groups), np.nan)
    enough_pulses = support >= 8
    reference[enough_pulses] = np.mod(np.rad2deg(np.arctan2(sine[enough_pulses], cosine[enough_pulses])), 360.0)
    return support, reference


def _theoretical_bearings(scene, sec_pos, station_pos, dt_fraction, needed_b, n_tracks):
    bearings = np.full((dt_fraction.size, n_tracks + 1), np.nan)
    has_bearing = np.zeros(n_tracks + 1, dtype=bool)
    track_indices = scene["bIndices"]
    available = np.isin(track_indices, needed_b)
    cube = scene["doaCube"]
    current = cube[sec_pos, station_pos, :track_indices.size]
    visible = np.flatnonzero(available & np.isfinite(current))
    for position in visible:
        track = track_indices[position]
        base = current[position]
        has_bearing[track] = True
        if sec_pos + 1 < scene["nSec"] and np.isfinite(cube[sec_pos + 1, station_pos, position]):
            following = cube[sec_pos + 1, station_pos, position]
            slope = np.mod(following - base + 180.0, 360.0) - 180.0
            bearings[:, track] = np.mod(base + slope * dt_fraction, 360.0)
        else:
            bearings[:, track] = base
    return bearings, has_bearing


def _find_alternative(rows, orig_group, coarse, doa, params, profile_coarse, bounds,
                      group_tracks, active_groups, reference, bearings, has_bearing, rescue):
    best_group = np.zeros(len(rows), dtype=np.uint32)
    best_track = np.zeros(len(rows), dtype=np.int32)
    best_error = np.full(len(rows), np.inf)
    second_error = np.full(len(rows), np.inf)
    for group in active_groups:
        eligible = np.flatnonzero((coarse[rows] == profile_coarse[group]) & (orig_group[rows] != group))
        pulses = rows[eligible]
        if not pulses.size:
            continue
        values = params[pulses]
        low, high = bounds[group, :, 0], bounds[group, :, 1]
        if rescue:
            in_band = np.all((values >= low) & (values <= high), axis=1)
        else:
            # The reassignment loop uses rejection comparisons. NaN bounds
            # therefore differ from the positive containment test for rescue.
            compatible = ~np.any((values < low) | (values > high), axis=1)
            eligible = eligible[compatible]
            pulses = pulses[compatible]

        error = _angle_error(doa[pulses], reference[group])
        track = group_tracks[group]
        if has_bearing[track]:
            error = np.fmax(error, _angle_error(doa[pulses], bearings[pulses, track]))
        else:
            track = 0
        improves = error < best_error[eligible]
        if rescue:
            improves &= in_band
        replacing = eligible[improves]
        competing = eligible[~improves]
        # Preserve the ordered update of second-best, including an earlier
        # incompatible competitor being displaced when a new best is set.
        second_error[replacing] = best_error[replacing]
        second_error[competing] = np.fmin(second_error[competing], error[~improves])
        best_error[replacing] = error[improves]
        best_group[replacing] = group
        best_track[replacing] = track
    return best_group, best_track, best_error, second_error


def _review_window(orig_group, orig_track, doa, params, coarse, support, reference,
                   profiles, bounds, bearings, has_bearing, gate, options):
    new_group = orig_group.copy()
    new_track = orig_track.copy()
    reasons = np.zeros(len(orig_group), dtype=np.uint8)

    assigned = np.flatnonzero(orig_group > 0)
    isolated = support[orig_group[assigned]] < options["corrMinIsolatedPulses"]
    dropped = assigned[isolated]
    new_group[dropped] = 0
    new_track[dropped] = 0
    reasons[dropped] = 8

    assigned = assigned[~isolated]
    groups = orig_group[assigned]
    group_ref = reference[groups]
    jump = _angle_error(doa[assigned], group_ref)
    local_bounds = bounds[groups]
    params_here = params[assigned]
    in_band = np.all((params_here >= local_bounds[:, :, 0]) & (params_here <= local_bounds[:, :, 1]), axis=1)

    needs_review = np.zeros(len(orig_group), dtype=np.uint8)
    original_error = np.zeros(len(orig_group))
    outliers = ~in_band
    needs_review[assigned[outliers]] = 3
    original_error[assigned[outliers]] = 4.0
    with_ref = outliers & np.isfinite(group_ref)
    original_error[assigned[with_ref]] = np.maximum(3.5, jump[with_ref])

    jumped = np.isfinite(group_ref) & (jump >= options["corrDoaJumpDeg"])
    needs_review[assigned[jumped]] = 2
    original_error[assigned[jumped]] = jump[jumped]

    rejection = options["corrBDoaRejectDeg"]
    if gate <= options["airborneDoaGateDeg"] + 0.1:
        rejection = min(rejection, 3.8)
    linked = assigned[orig_track[assigned] > 0]
    linked = linked[has_bearing[orig_track[linked]]]
    error = _angle_error(doa[linked], bearings[linked, orig_track[linked]])
    rejected = error >= rejection
    needs_review[linked[rejected]] = 1
    original_error[linked[rejected]] = error[rejected]

    active = np.flatnonzero(np.isfinite(reference))
    review_rows = np.flatnonzero(needs_review)
    if review_rows.size:
        group, track, best, second = _find_alternative(
            review_rows, orig_group, coarse, doa, params, profiles.coarse, bounds,
            profiles.b_index, active, reference, bearings, has_bearing, rescue=False,
        )
        review_reason = needs_review[review_rows]
        required_improvement = np.where(review_reason == 3, 0.0, options["corrReassignImproveDeg"])
        within_gate = np.flatnonzero((group > 0) & (best <= gate))
        approved = np.zeros(len(review_rows), dtype=bool)
        approved[within_gate] = (
            (original_error[review_rows[within_gate]] - best[within_gate] >= required_improvement[within_gate])
            & (second[within_gate] - best[within_gate] >= options["corrReassignMarginDeg"])
        )
        new_group[review_rows] = np.where(approved, group, 0)
        new_track[review_rows] = np.where(approved, track, 0)
        reasons[review_rows] = review_reason + np.where(approved, 0, 4)

    pending = np.flatnonzero(orig_group == 0)
    if active.size and pending.size:
        group, track, best, second = _find_alternative(
            pending, orig_group, coarse, doa, params, profiles.coarse, bounds,
            profiles.b_index, active, reference, bearings, has_bearing, rescue=True,
        )
        within_gate = np.flatnonzero((group > 0) & (best <= 0.75 * gate))
        margin = max(2.2, options["corrReassignMarginDeg"] + 0.7)
        approved = within_gate[second[within_gate] - best[within_gate] >= margin]
        new_group[pending[approved]] = group[approved]
        new_track[pending[approved]] = track[approved]
        reasons[pending[approved]] = 4
    return new_group, new_track, reasons


def stage7(a, b, s1, s3, s4, s6, options=None):
    """Apply final correction using the fixed Stage 6 labels and Stage 4 cubes."""
    options = _DEFAULTS | (options or {})
    a_before = np.asarray(s6["a_fine_id"]).reshape(-1)
    b_before = np.asarray(s6["b_fine_index"]).reshape(-1)
    final_groups = a_before.copy()
    final_indices = b_before.copy()
    final_tracks = np.zeros(a_before.size, dtype=np.int32)
    reasons = np.zeros(a_before.size, dtype=np.uint8)
    output = {
        "a_final_id": final_groups, "b_final_index": final_indices, "b_final_track_id": final_tracks,
        "reason_code": reasons, "reasonNames": np.array(_REASONS), "groupProfiles": pd.DataFrame(),
        "changeSummary": pd.DataFrame(),
    }
    if not a_before.size or a_before.max() == 0:
        return output

    coarse = np.asarray(s1["coarse_id"]).reshape(-1)
    track_ids = b["tracks"]["track_id"].to_numpy(dtype=np.int32)
    profiles = _group_profiles(a, coarse, a_before, b_before, track_ids, options)
    valid = np.flatnonzero((coarse > 0) & ~np.asarray(s1["is_noise"]).reshape(-1)).astype(np.int32)
    if valid.size:
        lookup = s4["lookup"]
        scenarios = np.asarray(a["scenarios"]).reshape(-1)
        codes = np.asarray(a["scenarioCode"]).reshape(-1)
        platforms = np.asarray(a["platform_id"]).reshape(-1)
        seconds = np.asarray(a["second"]).reshape(-1)
        stations = np.asarray(a["stations"]).reshape(-1)
        doa = np.asarray(a["doa_deg"]).reshape(-1)
        toa = np.asarray(a["toa_us"]).reshape(-1)
        params = tuple(np.asarray(a[f"param{index}"]).reshape(-1) for index in (1, 2, 3))

        order = np.lexsort((seconds[valid], platforms[valid], codes[valid]))
        sorted_rows = valid[order]
        del valid, order
        sorted_codes = codes[sorted_rows]
        sorted_platforms = platforms[sorted_rows]
        sorted_seconds = seconds[sorted_rows]
        cuts = np.flatnonzero(
            (sorted_codes[1:] != sorted_codes[:-1])
            | (sorted_platforms[1:] != sorted_platforms[:-1])
            | (sorted_seconds[1:] != sorted_seconds[:-1])
        ) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, sorted_rows.size]
        window_codes = sorted_codes[starts]
        window_platforms = sorted_platforms[starts]
        window_seconds = sorted_seconds[starts]
        del sorted_codes, sorted_platforms, sorted_seconds
        block_cuts = np.flatnonzero(
            (window_codes[1:] != window_codes[:-1]) | (window_platforms[1:] != window_platforms[:-1])
        ) + 1

        for start, end in zip(np.r_[0, block_cuts], np.r_[block_cuts, len(starts)]):
            scene = lookup.get(scenarios[window_codes[start] - 1])
            if scene is None:
                continue
            station = window_platforms[start]
            matching_stations = np.flatnonzero(scene["stations"] == station)
            if not matching_stations.size:
                continue
            station_pos = matching_stations[0]
            global_station_pos = np.flatnonzero(stations == station)[0]
            gate = scene["stationGateDeg"][station_pos]
            n_seconds = scene["nSec"]
            positions = window_seconds[start:end] - scene["secMin"]
            support, reference = _station_reference(
                a_before, doa, sorted_rows, starts[start:end], ends[start:end], positions,
                n_seconds, profiles.coarse.size,
            )
            bounds = np.concatenate((profiles.p1_p2, profiles.p3[:, global_station_pos:global_station_pos + 1]), axis=1)
            for win, position in zip(range(start, end), positions):
                if not 0 <= position < n_seconds:
                    continue
                rows = sorted_rows[starts[win]:ends[win]]
                orig_group, orig_track = a_before[rows], b_before[rows]
                reference_here = reference[position]
                b_indices = np.r_[orig_track[orig_track > 0], profiles.b_index[np.isfinite(reference_here)]]
                dt_fraction = toa[rows] / 1e6 - (float(window_seconds[win]) + 0.5)
                bearings, available = _theoretical_bearings(scene, position, station_pos, dt_fraction, b_indices, len(track_ids))
                window_params = np.column_stack([values[rows] for values in params]).astype(float, copy=False)
                final_groups[rows], final_indices[rows], reasons[rows] = _review_window(
                    orig_group, orig_track, doa[rows].astype(float), window_params, coarse[rows],
                    support[position], reference_here, profiles, bounds, bearings, available, gate, options,
                )

    linked = final_indices > 0
    final_tracks[linked] = track_ids[final_indices[linked] - 1]
    counts = np.bincount(reasons, minlength=len(_REASONS)).astype(np.int32)
    output["groupProfiles"] = profiles.table
    output["changeSummary"] = pd.DataFrame({
        "reason_code": np.arange(len(_REASONS)), "reason_name": _REASONS,
        "pulse_count": counts, "percent_of_all": 100.0 * counts / a_before.size,
    })
    return output
