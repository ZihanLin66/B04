"""Split Stage 4 mixed bands using cross-station TDOA and single-station PRI."""

from collections import Counter

import numpy as np
import pandas as pd


_DEFAULTS = {
    "priLookaheadPulses": 6,
    "priMinUs": 120.0,
    "priMaxUs": 5000.0,
    "priBinUs": 20.0,
    "tdoaMatchGateUs": 1.8,
    "tdoaPairParam1Tol": 1.5,
    "tdoaPairParam2Tol": 0.25,
    "tdoaExtraGuardUs": 8.0,
    "minTdoaDiscrimUs": 1.2,
    "splitMinSidePulses": 24,
    "splitMinSideShare": 0.08,
    "toaBlockSize": 16,
}
_EVIDENCE_NAMES = (
    "unsplit_band", "tdoa_and_pri", "tdoa_only", "pri_chain", "pri_block", "split_pending",
)
_SUMMARY_COLUMNS = (
    "scenario_id", "coarse_id", "platform_id", "source_band_id", "split_mode",
    "child_a_id_1", "child_a_id_2", "anchor_b_track_1", "anchor_b_track_2", "total_pulses",
    "child1_pulses", "child2_pulses", "pending_pulses", "tdoa_anchored_pulses", "pri_propagated_pulses",
)


def stage5(a, b, s1, s2, s3, s4, options=None):
    """Use Stage 4's evidence plan to split station subgroups while preserving pulse row order."""
    o = _DEFAULTS | (options or {})
    subgroup_ids = np.asarray(s2["band_id"], dtype=np.uint32).copy()
    evidence = np.zeros(a["numPulses"], dtype=np.uint8)
    plan = s4["evidencePlan"]
    summary = []

    if not plan.empty:
        toa = a["toa_us"]
        slices = s2["windowSlices"]
        sorted_pulses = np.asarray(slices["sortedPulses"]).copy()
        pulse_slices = {}
        for key, start, end in zip(slices["sliceKeys"], slices["sliceStarts"], slices["sliceEnds"]):
            pulses = sorted_pulses[start:end]
            pulses[:] = pulses[np.argsort(toa[pulses], kind="stable")]
            pulse_slices[tuple(key)] = pulses

        scenario_codes = {scene: code for code, scene in enumerate(a["scenarios"], start=1)}
        windows_by_band = s2["bandWindows"].groupby("band_id", sort=False).indices
        window_seconds = s2["bandWindows"]["second"].to_numpy()
        band_ids = np.asarray(s2["band_id"])
        next_subgroup = int(subgroup_ids.max(initial=0))
        empty_pulses = np.empty(0, dtype=np.intp)

        for band_id, band_plan in plan.groupby("band_id", sort=False):
            first = band_plan.iloc[0]
            scene = first["scenario_id"]
            scenario_code = scenario_codes[scene]
            coarse_id = int(first["coarse_id"])
            station = int(first["platform_id"])
            seconds = window_seconds[windows_by_band[band_id]]
            windows = []
            for second in seconds:
                rows = pulse_slices.get((scenario_code, coarse_id, station, second), empty_pulses)
                windows.append(rows[band_ids[rows] == band_id])
            all_pulses = np.concatenate(windows)
            if all_pulses.size < 2 * o["splitMinSidePulses"]:
                continue

            counts = Counter(index for candidates in band_plan["candidate_b_indices"] for index in candidates)
            split = None
            if len(counts) >= 2 and band_plan["use_cross_station_tdoa"].any():
                # MATLAB containers.Map enumerates numeric keys in ascending order.
                tracks = sorted(sorted(counts, key=lambda index: (-counts[index], index))[:2])
                split = _split_by_tdoa_and_pri(
                    a, s3, s4["lookup"][scene], scene, scenario_code, coarse_id, station,
                    seconds, windows, all_pulses, band_plan, tracks, pulse_slices, o,
                )

            if split is not None:
                assignment, codes, anchored, propagated = split
                split_mode = "tdoa_and_pri"
                anchors = b["tracks"]["track_id"].iloc[np.asarray(tracks) - 1].to_numpy(dtype=np.int32)
            elif band_plan["use_single_station_pri"].any():
                assignment = _split_by_toa_blocks(toa, windows, o)
                if assignment is None:
                    continue
                codes = np.where(assignment > 0, np.uint8(4), np.uint8(0))
                anchored = 0
                propagated = np.count_nonzero(codes)
                assignment[assignment < 0] = 1
                split_mode = "single_station_pri"
                anchors = (0, 0)
            else:
                continue

            child1, child2 = next_subgroup + 1, next_subgroup + 2
            next_subgroup += 2
            subgroup_ids[all_pulses] = np.array([0, child1, child2], dtype=np.uint32)[assignment]
            evidence[all_pulses] = codes
            population = np.bincount(assignment, minlength=3)
            summary.append((
                scene, np.uint16(coarse_id), np.int32(station), np.uint32(band_id), split_mode,
                np.uint32(child1), np.uint32(child2), np.int32(anchors[0]), np.int32(anchors[1]),
                np.int32(all_pulses.size), np.int32(population[1]), np.int32(population[2]),
                np.int32(population[0]), np.int32(anchored), np.int32(propagated),
            ))

    return {
        "a_subgroup_id": subgroup_ids,
        "evidence_code": evidence,
        "evidenceNames": _EVIDENCE_NAMES,
        "splitSummary": pd.DataFrame(summary, columns=_SUMMARY_COLUMNS) if summary else pd.DataFrame(),
        "subgroupMeta": _subgroup_meta(a, s1, subgroup_ids),
    }


def _subgroup_meta(a, s1, subgroup_ids):
    rows = np.flatnonzero(subgroup_ids)
    if not rows.size:
        return pd.DataFrame()

    rows = rows[np.argsort(subgroup_ids[rows], kind="stable")]
    labels = subgroup_ids[rows]
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    first_rows = rows[starts]
    seconds = a["second"][rows]
    groups = np.split(rows, starts[1:])
    return pd.DataFrame({
        "subgroup_id": labels[starts],
        "scenario_id": np.asarray(a["scenarios"])[a["scenarioCode"][first_rows].astype(np.intp) - 1],
        "coarse_id": s1["coarse_id"][first_rows],
        "platform_id": a["platform_id"][first_rows],
        "first_sec": np.minimum.reduceat(seconds, starts),
        "last_sec": np.maximum.reduceat(seconds, starts),
        "pulse_count": np.diff(np.r_[starts, rows.size]).astype(np.int32),
        "param1_median": [np.median(a["param1"][group].astype(float)) for group in groups],
        "param2_median": [np.median(a["param2"][group].astype(float)) for group in groups],
    })


def _split_by_toa_blocks(toa, windows, o):
    block_size = int(o["toaBlockSize"])
    window_gaps = []
    for pulses in windows:
        if pulses.size < 8 * block_size:
            window_gaps.append(np.empty(0))
            continue
        times = toa[pulses]
        last_block_start = (pulses.size // block_size - 1) * block_size
        blocks = times[:last_block_start].reshape(-1, block_size)
        block_gaps = np.median(np.diff(blocks, axis=1), axis=1)
        last_gap = np.median(np.diff(times[last_block_start:]))
        window_gaps.append(np.log1p(np.fmax(0, np.r_[block_gaps, last_gap])))

    threshold = _two_mean_threshold(np.concatenate(window_gaps))
    if threshold is None:
        return None

    any_split = False
    assignments = []
    for pulses, gaps in zip(windows, window_gaps):
        choices = gaps > threshold
        longer = np.count_nonzero(choices)
        support = min(longer, choices.size - longer)
        alternations = np.count_nonzero(choices[1:] != choices[:-1])
        if support >= max(3, np.ceil(0.10 * choices.size)) and alternations >= 3:
            block_ids = np.minimum(choices.size - 1, np.arange(pulses.size) // block_size)
            assignments.append(choices[block_ids].astype(np.int8) + 1)
            any_split = True
        else:
            assignments.append(np.full(pulses.size, -1, dtype=np.int8))

    assignment = np.concatenate(assignments)
    if any_split and np.count_nonzero(assignment == 2) >= o["splitMinSidePulses"]:
        return assignment
    return None


def _two_mean_threshold(values):
    n = values.size
    if n < 80:
        return None
    sorted_values = np.sort(values)
    sums = np.cumsum(sorted_values)
    cuts = np.flatnonzero(np.diff(sorted_values) > 1e-9) + 1
    # MATLAB cands names the first element of the right side, with one-based indexing.
    cuts = cuts[((cuts + 1) >= np.ceil(0.10 * n)) & ((cuts + 1) <= np.floor(0.90 * n))]
    if not cuts.size:
        return None
    left_sum = sums[cuts - 1]
    right_sum = sums[-1] - left_sum
    cut = cuts[np.argmax(left_sum**2 / cuts + right_sum**2 / (n - cuts))]
    left = sorted_values[:cut]
    right = sorted_values[cut:]
    left_mean, right_mean = np.mean(left), np.mean(right)
    spread = max(np.std(left, ddof=1), np.std(right, ddof=1), 0.05)
    if right_mean - left_mean < max(0.5, 2.5 * spread):
        return None
    return 0.5 * (left_mean + right_mean)


def _split_by_tdoa_and_pri(a, s3, lookup, scene, scenario_code, coarse_id, station,
                           seconds, windows, all_pulses, plan, tracks, pulse_slices, o):
    station_positions = {value: index for index, value in enumerate(lookup["stations"])}
    track_positions = {value: index for index, value in enumerate(lookup["bIndices"])}
    if station not in station_positions or any(track not in track_positions for track in tracks):
        return None
    station_position = station_positions[station]
    track_locations = [track_positions[track] for track in tracks]
    planned_partners = {
        row.second: row.partner_station_list for row in plan.itertuples(index=False) if row.use_cross_station_tdoa
    }

    offsets = np.r_[0, np.cumsum([pulses.size for pulses in windows])]
    ranges = [slice(start, end) for start, end in zip(offsets[:-1], offsets[1:])]
    toa = a["toa_us"]
    tdoa_score = np.zeros((all_pulses.size, 2))
    tdoa_hits = np.zeros((all_pulses.size, 2), dtype=np.int32)
    ramps = {}

    for window, (second, pulses, local_rows) in enumerate(zip(seconds, windows, ranges)):
        second_position = int(second) - int(lookup["secMin"])
        if not pulses.size or not 0 <= second_position < lookup["nSec"]:
            continue
        if second in planned_partners:
            partners = planned_partners[second]
        else:
            partners = _active_partners(lookup, second_position, station_position, coarse_id, track_locations, o)

        t_a = toa[pulses]
        p1_a = a["param1"][pulses].astype(float)
        p2_a = a["param2"][pulses].astype(float)
        for partner in partners:
            other_pulses = pulse_slices.get((scenario_code, coarse_id, partner, second))
            if other_pulses is None or not other_pulses.size:
                continue
            other_position = station_positions[partner]
            low, high = sorted((station_position, other_position))
            pair = int(lookup["pairIndexMat"][low, high]) - 1
            bound = lookup["boundCube"][second_position, pair]
            if not np.isfinite(bound):
                bound = 1200.0
            if partner not in ramps:
                ramps[partner] = np.stack([
                    _tdoa_ramp(s3, scene, min(station, partner), max(station, partner), track, seconds)
                    for track in tracks
                ], axis=1)
            intercept = ramps[partner][window, :, 0]
            slope = ramps[partner][window, :, 1]
            if not np.isfinite(intercept).all():
                continue
            prediction = intercept + (t_a[:, None] - float(second) * 1e6) * slope
            score, hits = _scan_co_pulse_tdoa(
                t_a, p1_a, p2_a, toa[other_pulses], a["param1"][other_pulses].astype(float),
                a["param2"][other_pulses].astype(float), 1.0 if station < partner else -1.0,
                bound + o["tdoaExtraGuardUs"], prediction, o,
            )
            tdoa_score[local_rows] += score
            tdoa_hits[local_rows] += hits

    seed = np.zeros(all_pulses.size, dtype=np.int8)
    seed[(tdoa_hits[:, 0] >= 1) & (tdoa_score[:, 0] >= tdoa_score[:, 1] + 0.65)] = 1
    seed[(tdoa_hits[:, 1] >= 1) & (tdoa_score[:, 1] >= tdoa_score[:, 0] + 0.65)] = 2
    min_pulses = o["splitMinSidePulses"]
    if min(np.count_nonzero(seed == 1), np.count_nonzero(seed == 2)) < min_pulses:
        return None

    times = toa[all_pulses]
    doa = a["doa_deg"][all_pulses].astype(float)
    log_pri_ratio = _learn_pri_ratios(times, seed, ranges, o)
    feature_diff = _feature_ratios(a["param1"][all_pulses].astype(float), a["param2"][all_pulses].astype(float), seed)
    tdoa_diff = 1.8 * (tdoa_score[:, 0] - tdoa_score[:, 1])
    doa_diff = np.zeros(all_pulses.size)
    pri_diff = np.zeros(all_pulses.size)

    for local_rows in ranges:
        local_times = times[local_rows]
        if local_times.size < 2:
            continue
        local_seed = seed[local_rows]
        doa_diff[local_rows] = _local_doa_difference(doa[local_rows], local_seed)
        base_prior = tdoa_diff[local_rows] + feature_diff[local_rows]
        pri_diff[local_rows] = _pri_messages(local_times, base_prior, doa_diff[local_rows], log_pri_ratio, o)

    log_odds = tdoa_diff + 0.85 * pri_diff + feature_diff + doa_diff
    assignment = np.zeros(all_pulses.size, dtype=np.int8)
    assignment[log_odds >= 0.18] = 1
    assignment[log_odds <= -0.18] = 2
    smaller_child = min(np.count_nonzero(assignment == 1), np.count_nonzero(assignment == 2))
    if smaller_child < min_pulses or smaller_child / all_pulses.size < o["splitMinSideShare"]:
        return None

    anchored = (tdoa_hits.sum(axis=1) > 0) & (np.abs(tdoa_diff) >= 0.4)
    has_pri = np.abs(pri_diff) >= 0.25
    assigned = assignment > 0
    evidence = np.full(all_pulses.size, 5, dtype=np.uint8)
    evidence[assigned & anchored & has_pri] = 1
    evidence[assigned & anchored & ~has_pri] = 2
    evidence[assigned & ~anchored] = 3
    return assignment, evidence, np.count_nonzero(assigned & anchored), np.count_nonzero(assigned & ~anchored)


def _active_partners(lookup, second, station, coarse_id, track_locations, o):
    partners = []
    for other, platform_id in enumerate(lookup["stations"]):
        if other == station or not lookup["coarseStationObsMask"][second, other, coarse_id - 1]:
            continue
        low, high = sorted((station, other))
        pair = lookup["pairIndexMat"][low, high]
        if pair > 0:
            values = lookup["tdoaCube"][second, pair - 1, track_locations]
            if np.isfinite(values).all() and abs(values[0] - values[1]) >= o["minTdoaDiscrimUs"]:
                partners.append(platform_id)
    return partners


def _tdoa_ramp(s3, scene, station_a, station_b, track, seconds):
    seconds = np.asarray(seconds, dtype=float)
    query, edges = np.unique(np.r_[seconds, seconds + 1], return_inverse=True)
    target, valid = s3["evalBTrackEcef"](s3["bKnots"][track - 1], query)
    result = np.zeros((seconds.size, 2))
    result[:, 0] = np.nan
    if not valid.any():
        return result

    stations = (s3["stationModels"][f"{scene}_{station_a}"], s3["stationModels"][f"{scene}_{station_b}"])
    active_query = query[valid]
    ranges = []
    for model in stations:
        times, xyz = model["tCenter"], model["ecef"]
        if times.size == 1:
            interpolated = xyz[0]
        else:
            left = np.clip(np.searchsorted(times, active_query, side="right") - 1, 0, times.size - 2)
            fraction = ((active_query - times[left]) / (times[left + 1] - times[left]))[:, None]
            interpolated = xyz[left] + fraction * (xyz[left + 1] - xyz[left])
        delta = target[valid] - interpolated
        ranges.append(np.sqrt(np.sum(delta**2, axis=1)))
    tau = np.full(query.size, np.nan)
    tau[valid] = (ranges[1] - ranges[0]) / s3["lightSpeedMPerUs"]
    start, end = edges[:seconds.size], edges[seconds.size:]
    within_track = valid[start] & valid[end]
    result[within_track, 0] = tau[start[within_track]]
    result[within_track, 1] = (tau[end[within_track]] - tau[start[within_track]]) / 1e6
    return result


def _scan_co_pulse_tdoa(t_a, p1_a, p2_a, t_q, p1_q, p2_q, sign_factor, max_lag, prediction, o):
    lower = np.searchsorted(t_q, t_a - max_lag, side="left")
    upper = np.searchsorted(t_q, t_a + max_lag, side="right")
    offsets = np.r_[0, np.cumsum(np.maximum(0, upper - lower))]
    best = np.full(prediction.shape, np.inf)
    # Bound temporary edge-array memory in dense pulse windows.
    batch_size = 250_000
    for offset in range(0, offsets[-1], batch_size):
        edges = np.arange(offset, min(offset + batch_size, offsets[-1]))
        i = np.searchsorted(offsets, edges, side="right") - 1
        j = lower[i] + edges - offsets[i]
        close = ((np.abs(p1_q[j] - p1_a[i]) <= o["tdoaPairParam1Tol"]) &
                 (np.abs(p2_q[j] - p2_a[i]) <= o["tdoaPairParam2Tol"]))
        i, j = i[close], j[close]
        observed = sign_factor * (t_q[j] - t_a[i])
        np.minimum.at(best, i, np.abs(observed[:, None] - prediction[i]))

    gate = o["tdoaMatchGateUs"]
    hits = best <= gate
    score = np.zeros_like(best)
    inverse_gate_squared = 1.0 / max(0.5, 0.55 * gate)**2
    score[hits] = 1.0 / (1.0 + best[hits]**2 * inverse_gate_squared)
    return score, hits


def _round_matlab(values):
    fractional, integer = np.modf(values)
    return (integer + np.sign(fractional) * (np.abs(fractional) >= 0.5)).astype(np.intp)


def _pri_bins(dt, size, o):
    return np.clip(_round_matlab(dt / o["priBinUs"]), 0, size - 1)


def _learn_pri_ratios(times, seed, windows, o):
    bins = int(np.ceil(o["priMaxUs"] / o["priBinUs"])) + 1
    counts = np.ones((bins, 2))
    for window in windows:
        local_times, local_seed = times[window], seed[window]
        already_counted = np.zeros(local_times.size, dtype=bool)
        for offset in range(1, min(local_times.size - 1, int(o["priLookaheadPulses"])) + 1):
            dt = local_times[offset:] - local_times[:-offset]
            accepted = (~already_counted[:-offset] & (local_seed[:-offset] > 0) &
                        (local_seed[:-offset] == local_seed[offset:]) &
                        (dt >= o["priMinUs"]) & (dt <= o["priMaxUs"]))
            rows = np.flatnonzero(accepted)
            np.add.at(counts, (_pri_bins(dt[rows], bins, o), local_seed[rows] - 1), 1.0)
            already_counted[rows] = True
    probabilities = counts / counts.sum(axis=0)
    return np.log(probabilities[:, 0] / probabilities[:, 1])


def _feature_ratios(param1, param2, seed):
    p2_min = int(np.floor(np.min(param2) * 10))
    p2_bins = max(2, int(np.ceil(np.max(param2) * 10)) - p2_min + 1)
    p2_labels = np.clip(_round_matlab(param2 * 10) - p2_min, 0, p2_bins - 1)

    p1_min = 5 * np.floor(np.min(param1) / 5)
    p1_bins = max(2, int(np.ceil((np.max(param1) - p1_min) / 5)) + 1)
    p1_labels = np.clip(np.floor((param1 - p1_min) / 5).astype(np.intp), 0, p1_bins - 1)

    def log_ratios(labels, bins):
        first = np.bincount(labels[seed == 1], minlength=bins) + 2.0
        second = np.bincount(labels[seed == 2], minlength=bins) + 2.0
        return np.log((first / first.sum()) / (second / second.sum()))[labels]

    return 0.75 * log_ratios(p2_labels, p2_bins) + 0.50 * log_ratios(p1_labels, p1_bins)


def _local_doa_difference(doa, seed):
    first, second = seed == 1, seed == 2
    if min(np.count_nonzero(first), np.count_nonzero(second)) < 8:
        return 0.0
    center = []
    for mask in (first, second):
        radians = np.deg2rad(doa[mask])
        center.append(np.rad2deg(np.arctan2(np.sin(radians).sum(), np.cos(radians).sum())) % 360.0)
    if abs((center[0] - center[1] + 180.0) % 360.0 - 180.0) < 0.6:
        return 0.0
    error1 = np.abs((doa - center[0] + 180.0) % 360.0 - 180.0)
    error2 = np.abs((doa - center[1] + 180.0) % 360.0 - 180.0)
    return np.clip(0.5 * (error2 - error1), -1.5, 1.5)


def _pri_messages(times, base_prior, doa_diff, log_pri_ratio, o):
    reach = min(times.size - 1, int(o["priLookaheadPulses"]))
    counts = np.zeros(times.size)
    links = []
    for offset in (*range(-reach, 0), *range(1, reach + 1)):
        rows = np.arange(max(0, -offset), min(times.size, times.size - offset))
        dt = np.abs(times[rows + offset] - times[rows])
        accepted = (dt >= o["priMinUs"]) & (dt <= o["priMaxUs"])
        rows = rows[accepted]
        weights = log_pri_ratio[_pri_bins(dt[accepted], log_pri_ratio.size, o)]
        links.append((offset, rows, weights))
        counts[rows] += 1

    normalizer = np.sqrt(np.maximum(1, counts))
    message = np.zeros(times.size)
    for _ in range(2):
        belief = np.tanh(0.6 * (base_prior + doa_diff + message))
        updated = np.zeros(times.size)
        for offset, rows, weights in links:
            updated[rows] = updated[rows] + weights + 0.55 * belief[rows + offset]
        message = updated / normalizer
    return message
