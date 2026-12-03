"""Coarse DOA matching and TOA/TDOA evidence planning."""

from itertools import combinations

import numpy as np
import pandas as pd


DEFAULT_OPTIONS = {
    "airborneDoaGateDeg": 3.0,
    "surfaceDoaGateDeg": 5.2,
    "coarseCandidateWindowHitRatio": 0.45,
    "coarseCandidateMinWindows": 6,
    "coarseCandidateMinStations": 1,
    "coarseUniqueMarginDeg": 2.0,
    "minPulsesForSingleStationPri": 48,
    "minTdoaDiscrimUs": 1.2,
}
WINDOW_KEY = ("scenario_id", "coarse_id", "platform_id", "second")
COARSE_COLUMNS = (
    "scenario_id", "coarse_id", "b_index", "b_track_id", "supporting_windows",
    "conflicting_windows", "supporting_stations", "simul_two_station_secs", "hit_ratio", "approved",
)
BAND_COLUMNS = (
    "scenario_id", "coarse_id", "platform_id", "band_id", "b_index", "b_track_id",
    "hit_windows", "valid_b_windows", "hit_ratio", "median_doa_diff_deg", "retained",
)
PLAN_COLUMNS = (
    *WINDOW_KEY, "band_id", "pulse_count", "is_doa_mixed", "candidate_b_count", "candidate_b_tracks",
    "candidate_b_indices", "use_single_station_pri", "use_cross_station_tdoa", "discrim_partner_stations",
    "partner_station_list", "max_tdoa_sep_us", "planned_basis",
)


def hungarian_assign(cost_matrix, unmatched_cost=1.0):
    """Return 1-based assigned columns (0 if unmatched) and total cost."""
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    n_rows, n_cols = cost_matrix.shape
    assignment = np.zeros(n_rows, dtype=np.intp)
    if not n_rows or not n_cols:
        return assignment, n_rows * unmatched_cost

    n_columns = n_rows + n_cols
    forbidden_cost = max(1e6, 10 * unmatched_cost * n_columns)
    cost = np.full((n_rows, n_columns), forbidden_cost, dtype=float)
    cost[:, :n_cols] = np.where(np.isfinite(cost_matrix), cost_matrix, forbidden_cost)
    diagonal = np.arange(n_rows)
    cost[diagonal, n_cols + diagonal] = unmatched_cost
    cost = cost.tolist()

    # Column 0 is the sentinel that seeds each shortest augmenting path.
    row_potential = [0.0] * (n_rows + 1)
    col_potential = [0.0] * (n_columns + 1)
    row_at_col = [0] * (n_columns + 1)
    predecessor = [0] * (n_columns + 1)
    for row in range(1, n_rows + 1):
        row_at_col[0] = row
        current_col = 0
        minimum = [float("inf")] * (n_columns + 1)
        used = [False] * (n_columns + 1)
        while True:
            used[current_col] = True
            current_row = row_at_col[current_col]
            row_cost = cost[current_row - 1]
            delta = float("inf")
            next_col = 0
            for col in range(1, n_columns + 1):
                if not used[col]:
                    reduced = row_cost[col - 1] - row_potential[current_row] - col_potential[col]
                    if reduced < minimum[col]:
                        minimum[col] = reduced
                        predecessor[col] = current_col
                    if minimum[col] < delta:
                        delta = minimum[col]
                        next_col = col
            for col in range(n_columns + 1):
                if used[col]:
                    row_potential[row_at_col[col]] += delta
                    col_potential[col] -= delta
                else:
                    minimum[col] -= delta
            current_col = next_col
            if not row_at_col[current_col]:
                break
        while current_col:
            previous_col = predecessor[current_col]
            row_at_col[current_col] = row_at_col[previous_col]
            current_col = previous_col

    for col in range(1, n_cols + 1):
        row = row_at_col[col]
        if row:
            pair_cost = cost_matrix[row - 1, col - 1]
            if np.isfinite(pair_cost) and pair_cost < unmatched_cost - 1e-12:
                assignment[row - 1] = col
    total_cost = 0.0
    for row, col in enumerate(assignment):
        total_cost += float(cost_matrix[row, col - 1]) if col else unmatched_cost
    return assignment, total_cost


def _angle_error(center, theory):
    return np.abs(np.remainder(center - theory + 180.0, 360.0) - 180.0)


def _dense_observables(a, tracks, windows, s3, options):
    lookup = {}
    scenarios = np.asarray(a["scenarios"]).ravel(order="F")
    scenario_codes = np.asarray(a["scenarioCode"]).ravel(order="F")
    a_seconds = np.asarray(a["second"]).ravel(order="F")
    a_stations = np.asarray(a["platform_id"]).ravel(order="F")
    track_scenarios = tracks["scenario_id"].to_numpy()
    doa_grid, tdoa_grid = s3["doaGrid"], s3["tdoaPairsGrid"]
    station_models = s3["stationModels"]

    for code, scenario in enumerate(scenarios, start=1):
        rows = scenario_codes == code
        if not rows.any():
            continue
        seconds = a_seconds[rows]
        sec_min, sec_max = int(seconds.min()), int(seconds.max())
        n_seconds = sec_max - sec_min + 1
        stations = np.unique(a_stations[rows])
        station_index = pd.Index(stations)
        station_count = stations.size
        b_indices = (np.flatnonzero(track_scenarios == scenario) + 1).astype(np.int32)
        b_index = pd.Index(b_indices)
        n_b = b_indices.size
        doa_cube = np.full((n_seconds, station_count, max(1, n_b)), np.nan)
        station_observed = np.zeros((n_seconds, station_count), dtype=bool)
        station_gates = np.array([
            options["airborneDoaGateDeg"] if station_models.get(f"{scenario}_{station}", {}).get("isAirborne")
            else options["surfaceDoaGateDeg"]
            for station in stations
        ], dtype=float)

        if n_b:
            doa = doa_grid.loc[doa_grid["scenario_id"] == scenario]
            second = doa["second"].to_numpy(dtype=np.intp) - sec_min
            station = station_index.get_indexer(doa["platform_id"])
            b_pos = b_index.get_indexer(doa["b_index"])
            valid = (station >= 0) & (b_pos >= 0) & (second >= 0) & (second < n_seconds)
            doa_cube[second[valid], station[valid], b_pos[valid]] = doa["theo_doa_deg"].to_numpy()[valid]
            observed = valid & doa["station_has_pulses"].to_numpy(dtype=bool)
            station_observed[second[observed], station[observed]] = True

        station_pairs = list(combinations(range(station_count), 2))
        n_pairs = len(station_pairs)
        pair_index = np.zeros((station_count, station_count), dtype=np.int32)
        pair_stations = np.empty((n_pairs, 2), dtype=np.int32)
        for index, (first, last) in enumerate(station_pairs):
            pair_index[first, last] = index + 1
            pair_stations[index] = (stations[first], stations[last])

        tdoa_cube = np.full((n_seconds, max(1, n_pairs), max(1, n_b)), np.nan)
        bound_cube = np.full((n_seconds, max(1, n_pairs)), np.nan)
        if n_pairs and n_b and not tdoa_grid.empty:
            tdoa = tdoa_grid.loc[tdoa_grid["scenario_id"] == scenario]
            first = station_index.get_indexer(tdoa["station_a"])
            last = station_index.get_indexer(tdoa["station_b"])
            b_pos = b_index.get_indexer(tdoa["b_index"])
            second = tdoa["second"].to_numpy(dtype=np.intp) - sec_min
            valid = (first >= 0) & (last >= 0) & (b_pos >= 0) & (second >= 0) & (second < n_seconds)
            second = second[valid]
            pair = pair_index[first[valid], last[valid]] - 1
            if (pair < 0).any():
                raise ValueError("TDOA station pairs must be ordered by ascending station ID")
            tdoa_cube[second, pair, b_pos[valid]] = tdoa["theo_tdoa_us"].to_numpy()[valid]
            bound_cube[second, pair] = tdoa["baseline_bound_us"].to_numpy()[valid]

        local_windows = windows.loc[windows["scenario_id"] == scenario]
        coarse = local_windows["coarse_id"].to_numpy(dtype=np.intp)
        coarse_observed = np.zeros((n_seconds, station_count, coarse.max(initial=1)), dtype=bool)
        second = local_windows["second"].to_numpy(dtype=np.intp) - sec_min
        station = station_index.get_indexer(local_windows["platform_id"])
        valid = (station >= 0) & (second >= 0) & (second < n_seconds) & (coarse >= 1)
        coarse_observed[second[valid], station[valid], coarse[valid] - 1] = True

        lookup[scenario] = {
            "secMin": sec_min, "secMax": sec_max, "nSec": n_seconds, "stations": stations,
            "stationGateDeg": station_gates, "bIndices": b_indices, "doaCube": doa_cube,
            "stationObsMask": station_observed, "pairIndexMat": pair_index, "pairStations": pair_stations,
            "tdoaCube": tdoa_cube, "boundCube": bound_cube, "coarseStationObsMask": coarse_observed,
        }
    return lookup


def _in_range_windows(windows, scene):
    seconds = windows["second"].to_numpy(dtype=np.intp) - scene["secMin"]
    mask = (seconds >= 0) & (seconds < scene["nSec"])
    return windows.loc[mask], seconds[mask]


def _coarse_candidates(windows, lookup, track_ids, options):
    approved = {}
    rows = []
    for scenario, scene in lookup.items():
        local_windows = windows.loc[windows["scenario_id"] == scenario]
        for coarse, group in local_windows.groupby("coarse_id", sort=True):
            station_windows = {
                station: _in_range_windows(subset, scene)
                for station, subset in group.groupby("platform_id", sort=False)
            }
            kept = []
            for b_pos, b_index in enumerate(scene["bIndices"]):
                supporting = conflicting = supporting_stations = 0
                hits_per_second = np.zeros(scene["nSec"], dtype=np.int32)
                active_per_second = np.zeros(scene["nSec"], dtype=np.int32)
                for station_pos, station in enumerate(scene["stations"]):
                    theory = scene["doaCube"][:, station_pos, b_pos]
                    active = scene["stationObsMask"][:, station_pos] & np.isfinite(theory)
                    active_per_second += active
                    if station not in station_windows:
                        continue
                    subset, seconds = station_windows[station]
                    predicted = theory[seconds]
                    visible = np.isfinite(predicted)
                    if not visible.any():
                        continue
                    distance = _angle_error(subset["center_deg"].to_numpy()[visible], predicted[visible])
                    width = subset["width90_deg"].to_numpy()[visible]
                    inside_gate = np.fmax(0.0, distance - 0.65 * width) <= scene["stationGateDeg"][station_pos]
                    hit_seconds = np.unique(seconds[visible][inside_gate])
                    supporting += hit_seconds.size
                    supporting_stations += hit_seconds.size > 0
                    hits_per_second[hit_seconds] += 1
                    conflicting += np.count_nonzero(active) - np.count_nonzero(active[hit_seconds])

                simultaneous = np.count_nonzero(hits_per_second >= 2)
                multi_active = np.count_nonzero(active_per_second >= 2)
                hit_ratio = supporting / max(1, supporting + conflicting)
                admitted = (
                    supporting >= options["coarseCandidateMinWindows"]
                    and supporting_stations >= options["coarseCandidateMinStations"]
                    and (
                        simultaneous >= 8
                        or (multi_active < 12 and hit_ratio >= options["coarseCandidateWindowHitRatio"])
                        or simultaneous / max(1, multi_active) >= 0.15
                    )
                )
                if admitted:
                    kept.append(b_index)
                rows.append((
                    scenario, coarse, b_index, track_ids[b_index - 1], np.int32(supporting), np.int32(conflicting),
                    np.int32(supporting_stations), np.int32(simultaneous), hit_ratio, admitted,
                ))
            approved[f"{scenario}_{coarse}"] = np.array(kept, dtype=np.int32)
    return approved, pd.DataFrame.from_records(rows, columns=COARSE_COLUMNS) if rows else pd.DataFrame()


def _band_candidates(windows, metadata, lookup, approved, track_ids):
    max_band = metadata["band_id"].to_numpy().max(initial=1) if not metadata.empty else 1
    band_map = [np.empty(0, dtype=np.int32) for _ in range(max_band)]
    windows_by_band = windows.groupby("band_id", sort=False)
    rows = []
    for band in metadata.itertuples(index=False):
        pool = approved.get(f"{band.scenario_id}_{band.coarse_id}")
        if pool is None or not pool.size:
            continue
        scene = lookup[band.scenario_id]
        subset, seconds = _in_range_windows(windows_by_band.get_group(band.band_id), scene)
        station_pos = np.searchsorted(scene["stations"], band.platform_id)
        gate = scene["stationGateDeg"][station_pos]
        kept = []
        for b_index in pool:
            b_pos = np.searchsorted(scene["bIndices"], b_index)
            prediction = scene["doaCube"][seconds, station_pos, b_pos]
            visible = np.isfinite(prediction)
            n_visible = np.count_nonzero(visible)
            if not n_visible:
                continue
            angle = _angle_error(subset["center_deg"].to_numpy()[visible], prediction[visible])
            width = subset["width90_deg"].to_numpy()[visible]
            hits = np.count_nonzero(np.fmax(0.0, angle - 0.70 * width) <= gate + 0.8)
            hit_fraction = hits / n_visible
            keep = (hits >= min(4, n_visible) and hit_fraction >= 0.25) or hits >= 8
            if keep:
                kept.append(b_index)
            rows.append((
                band.scenario_id, band.coarse_id, band.platform_id, band.band_id, b_index, track_ids[b_index - 1],
                np.int32(hits), np.int32(n_visible), hit_fraction, np.median(angle), keep,
            ))
        band_map[band.band_id - 1] = np.array(kept, dtype=np.int32)
    return band_map, pd.DataFrame.from_records(rows, columns=BAND_COLUMNS) if rows else pd.DataFrame()


def _plan_evidence(window, scene, sec_pos, station_pos, candidates, band_candidates, track_ids, options):
    gate = scene["stationGateDeg"][station_pos]
    if candidates.size < 2 and band_candidates.size >= 2:
        candidate_pos = np.searchsorted(scene["bIndices"], band_candidates)
        theory = scene["doaCube"][sec_pos, station_pos, candidate_pos]
        close = np.isfinite(theory) & (_angle_error(window.center_deg, theory) <= gate + 3.5)
        if np.count_nonzero(close) >= 2:
            candidates = band_candidates[close]
    if candidates.size < 2 and not window.is_mixed:
        return None

    use_pri = window.pulse_count >= options["minPulsesForSingleStationPri"]
    partners = []
    max_separation = 0.0
    if candidates.size >= 2:
        candidate_pos = np.searchsorted(scene["bIndices"], candidates)
        for other_pos, station in enumerate(scene["stations"]):
            if other_pos == station_pos or not scene["coarseStationObsMask"][sec_pos, other_pos, window.coarse_id - 1]:
                continue
            first, last = sorted((station_pos, other_pos))
            pair = scene["pairIndexMat"][first, last] - 1
            if pair < 0:
                continue
            values = scene["tdoaCube"][sec_pos, pair, candidate_pos]
            if np.isfinite(values).all():
                separation = np.ptp(values)
                if separation >= options["minTdoaDiscrimUs"]:
                    partners.append(station)
                    max_separation = max(max_separation, separation)

    use_tdoa = bool(partners)
    if use_tdoa:
        basis = "tdoa_and_pri" if use_pri else "tdoa_only"
    else:
        basis = "pri_only" if use_pri else "insufficient_evidence"
    return (
        window.scenario_id, window.coarse_id, window.platform_id, window.second, window.band_id,
        window.pulse_count, window.is_mixed, np.int32(candidates.size),
        ",".join(map(str, track_ids[candidates - 1])), candidates, use_pri, use_tdoa,
        ",".join(map(str, partners)), np.array(partners, dtype=np.int32), max_separation, basis,
    )


def _window_matches(a, s2, windows, lookup, approved, band_map, track_ids, options, pulse_b, pulse_track):
    codes = pd.Index(np.asarray(a["scenarios"]).ravel(order="F")).get_indexer(windows["scenario_id"]) + 1
    window_keys = np.column_stack((codes, windows[list(WINDOW_KEY[1:])].to_numpy(dtype=np.intp)))
    order = np.lexsort(window_keys.T[::-1])
    windows = windows.iloc[order].reset_index(drop=True)
    window_keys = window_keys[order]
    boundaries = np.flatnonzero(np.any(window_keys[1:] != window_keys[:-1], axis=1)) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(windows)]
    slices = s2["windowSlices"]
    if not np.array_equal(window_keys[starts], slices["sliceKeys"]):
        raise ValueError("Window slice alignment mismatch")
    slice_starts, slice_ends = slices["sliceStarts"], slices["sliceEnds"]
    sorted_pulses = np.asarray(slices["sortedPulses"]).ravel(order="F")
    pulse_bands = np.asarray(s2["band_id"]).ravel(order="F")

    n_windows = len(windows)
    assigned = np.zeros(n_windows, dtype=np.int32)
    assigned_tracks = np.zeros(n_windows, dtype=np.int32)
    candidate_counts = np.zeros(n_windows, dtype=np.int32)
    candidate_tracks = [""] * n_windows
    best_error = np.full(n_windows, np.nan)
    status = ["unmatched"] * n_windows
    plan = []

    for slice_pos, (start, end) in enumerate(zip(starts, ends)):
        group = windows.iloc[start:end]
        first = group.iloc[0]
        scene = lookup.get(first.scenario_id)
        pool = approved.get(f"{first.scenario_id}_{first.coarse_id}")
        if scene is None or pool is None:
            continue
        sec_pos = first.second - scene["secMin"]
        stations = scene["stations"]
        station_pos = np.searchsorted(stations, first.platform_id)
        if not (0 <= sec_pos < scene["nSec"] and station_pos < stations.size and stations[station_pos] == first.platform_id):
            continue

        n_bands = len(group)
        band_indices = group["band_id"].to_numpy()
        kept_per_band = [band_map[band_id - 1] for band_id in band_indices]
        pool_positions = np.searchsorted(scene["bIndices"], pool)
        theory = scene["doaCube"][sec_pos, station_pos, pool_positions]
        gate = scene["stationGateDeg"][station_pos]
        raw_error = _angle_error(group["center_deg"].to_numpy()[:, None], theory)
        allowed = np.array([np.isin(pool, kept) if kept.size else np.ones(pool.size, dtype=bool) for kept in kept_per_band])
        raw_error = np.where(allowed & np.isfinite(theory), raw_error, np.inf)
        width = group["width90_deg"].to_numpy()[:, None]
        inside_gate = allowed & np.isfinite(theory) & (np.fmax(0.0, raw_error - 0.65 * width) <= gate)
        with np.errstate(divide="ignore", invalid="ignore"):
            cost = np.where(inside_gate, raw_error / gate, np.inf)
        window_candidates = [pool[visible] for visible in inside_gate]
        for local, candidates in enumerate(window_candidates):
            row = start + local
            candidate_counts[row] = candidates.size
            if candidates.size:
                candidate_tracks[row] = ",".join(map(str, track_ids[candidates - 1]))
                best_error[row] = np.fmin.reduce(raw_error[local])

        if pool.size:
            margin = options["coarseUniqueMarginDeg"]
            mixed = group["is_mixed"].to_numpy(dtype=bool)
            valid = np.isfinite(cost)
            ambiguous = np.zeros(n_bands, dtype=bool)
            clean_cost = cost.copy()
            for local in range(n_bands):
                errors = np.sort(raw_error[local, valid[local]])
                close_errors = errors.size >= 2 and errors[1] - errors[0] < margin
                if close_errors or (mixed[local] and window_candidates[local].size >= 2):
                    ambiguous[local] = True
                    clean_cost[local] = np.inf
            for column in range(pool.size):
                competing = valid[:, column]
                errors = np.sort(raw_error[competing, column])
                if errors.size >= 2 and errors[1] - errors[0] < margin:
                    ambiguous[competing] = True
                    clean_cost[competing, column] = np.inf

            assigned_cols, _ = hungarian_assign(clean_cost)
            pulse_rows = sorted_pulses[slice_starts[slice_pos]:slice_ends[slice_pos]]
            slice_bands = pulse_bands[pulse_rows]
            for local, column in enumerate(assigned_cols):
                row = start + local
                if ambiguous[local]:
                    status[row] = "ambiguous_candidates"
                elif column:
                    b_index = pool[column - 1]
                    track = track_ids[b_index - 1]
                    assigned[row], assigned_tracks[row] = b_index, track
                    status[row] = "coarse_matched"
                    rows = pulse_rows[slice_bands == band_indices[local]]
                    pulse_b[rows] = b_index
                    pulse_track[rows] = track
                elif window_candidates[local].size:
                    status[row] = "outcompeted_pending"

        for window, candidates, retained in zip(group.itertuples(index=False), window_candidates, kept_per_band):
            evidence = _plan_evidence(window, scene, sec_pos, station_pos, candidates, retained, track_ids, options)
            if evidence is not None:
                plan.append(evidence)

    matches = windows[[*WINDOW_KEY, "band_id"]].assign(
        candidate_count=candidate_counts, candidate_b_tracks=candidate_tracks, assigned_b_index=assigned,
        assigned_b_track_id=assigned_tracks, best_doa_diff_deg=best_error, coarse_status=status,
    )
    return matches, pd.DataFrame.from_records(plan, columns=PLAN_COLUMNS) if plan else pd.DataFrame()


def stage4(a, b, s1, s2, s3, options=None):
    """Return Stage 4 tables, per-pulse assignments, and scenario cube lookups.

    B track indices and nonzero pair IDs are one-based as in MATLAB. Pulse
    row slices are zero-based and half-open, and bandCandMap is a Python list.
    """
    options = DEFAULT_OPTIONS if options is None else DEFAULT_OPTIONS | options
    pulse_b = np.zeros(a["numPulses"], dtype=np.int32)
    pulse_track = np.zeros(a["numPulses"], dtype=np.int32)
    windows = s2["bandWindows"]
    result = {
        "b_coarse_index": pulse_b, "b_coarse_track_id": pulse_track,
        "coarseCandidates": pd.DataFrame(), "bandCandidates": pd.DataFrame(),
        "windowMatches": pd.DataFrame(), "evidencePlan": pd.DataFrame(), "lookup": {},
    }
    if windows.empty or s3["doaGrid"].empty:
        return result

    tracks = b["tracks"]
    track_ids = tracks["track_id"].to_numpy(dtype=np.int32)
    lookup = _dense_observables(a, tracks, windows, s3, options)
    approved, coarse = _coarse_candidates(windows, lookup, track_ids, options)
    band_map, bands = _band_candidates(windows, s2["bandMeta"], lookup, approved, track_ids)
    matches, plan = _window_matches(a, s2, windows, lookup, approved, band_map, track_ids, options, pulse_b, pulse_track)
    result.update(
        coarseCandidates=coarse, bandCandidates=bands, windowMatches=matches, evidencePlan=plan,
        approvedByCoarse=approved, bandCandMap=band_map, lookup=lookup,
    )
    return result
