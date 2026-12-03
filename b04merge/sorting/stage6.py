"""Fine association and cross-station merging of Stage 5 subgroups."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stage2 import _circular_delta, _summarize_arc
from .stage3 import _sincosd


_DEFAULTS = {
    "fineDoaWeight": 0.55,
    "fineTdoaWeight": 0.30,
    "fineContWeight": 0.15,
    "fineAssignMargin": 0.12,
    "fineUnmatchedCost": 1.0,
    "sampleStage6Angles": False,
    "rankStage6BySample": False,
    "confirmStage6Merges": False,
    "unassocParam1Scale": 25.0,
    "unassocParam2Scale": 0.25,
    "unassocMergeMaxCost": 0.85,
    "unassocMinRayValidRatio": 0.55,
    "maxTargetRangeM": 500000.0,
    "tdoaMatchGateUs": 1.8,
    "tdoaPairParam1Tol": 1.5,
    "tdoaPairParam2Tol": 0.25,
    "tdoaExtraGuardUs": 8.0,
    "coarseUniqueMarginDeg": 2.0,
}

_ACTION_NAMES = (
    "kept_unassociated", "newly_associated", "kept_matched", "reassigned_b", "revoked_to_pending",
)

_LEDGER_TYPES = {
    "scenario_id": "str",
    "a_group_id": "uint32",
    "b_index": "int32",
    "b_track_id": "int32",
    "merge_basis": "str",
    "merged_subgroup_count": "int32",
    "station_count": "int32",
    "source_subgroup_ids": "str",
    "pulse_count": "int32",
}


@dataclass
class _SubgroupWindows:
    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    subgroup: np.ndarray
    seconds: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    ranges: dict

    def pulses(self, window):
        return self.order[self.starts[window]:self.ends[window]]


def _subgroup_windows(a, labels):
    positive = np.flatnonzero(labels > 0).astype(np.int32)
    subgroup, seconds = labels[positive], a["second"][positive]
    permutation = np.lexsort((seconds, subgroup))
    order = positive[permutation]
    subgroup, seconds = subgroup[permutation], seconds[permutation]
    cuts = np.flatnonzero((subgroup[1:] != subgroup[:-1]) | (seconds[1:] != seconds[:-1])) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, order.size]
    subgroup, seconds = subgroup[starts], seconds[starts]
    centers = np.empty(starts.size)
    widths = np.empty(starts.size)
    for row, (start, end) in enumerate(zip(starts, ends)):
        centers[row], widths[row] = _summarize_arc(a["doa_deg"][order[start:end]].astype(float))
    sub_cuts = np.flatnonzero(subgroup[1:] != subgroup[:-1]) + 1
    ranges = {sid: np.arange(start, end) for sid, start, end in
              zip(subgroup[np.r_[0, sub_cuts]], np.r_[0, sub_cuts], np.r_[sub_cuts, starts.size])}
    return _SubgroupWindows(order, starts, ends, subgroup, seconds, centers, widths, ranges)


def _sorted_partner_pulses(times, window_slices):
    if not window_slices:
        return {}
    ordered = window_slices["sortedPulses"].copy()
    partners = {}
    for key, start, end in zip(window_slices["sliceKeys"], window_slices["sliceStarts"], window_slices["sliceEnds"]):
        pulses = ordered[start:end]
        pulses[:] = pulses[np.argsort(times[pulses], kind="stable")]
        partners[tuple(key)] = pulses
    return partners


def _linear_extrapolate(x, y, query):
    left = np.searchsorted(x, query, side="right") - 1
    left = np.clip(left, 0, len(x) - 2)
    fraction = (query - x[left]) / (x[left + 1] - x[left])
    return y[left] + fraction[:, None] * (y[left + 1] - y[left])


def _linear_tdoa(s3, scene, station, other_station, b_index, second):
    times = np.array([second, second + 1.0])
    track, valid = s3["evalBTrackEcef"](s3["bKnots"][b_index - 1], times)
    if not np.all(valid):
        return np.nan, 0.0
    models = s3["stationModels"]
    left = models[f"{scene}_{min(station, other_station)}"]
    right = models[f"{scene}_{max(station, other_station)}"]
    if len(left["tCenter"]) >= 2:
        xyz_left = _linear_extrapolate(left["tCenter"], left["ecef"], times)
        xyz_right = _linear_extrapolate(right["tCenter"], right["ecef"], times)
    else:
        xyz_left = left["ecef"][0]
        xyz_right = right["ecef"][0]
    delay = (np.linalg.norm(track - xyz_right, axis=1) - np.linalg.norm(track - xyz_left, axis=1)) / s3["lightSpeedMPerUs"]
    return delay[0], (delay[1] - delay[0]) / 1e6


def _audit_pair(a, source, partner, max_lag, origin_us, prediction, sign, options):
    source_toa = a["toa_us"][source]
    partner_toa = a["toa_us"][partner]
    lo = np.searchsorted(partner_toa, source_toa - max_lag, side="left")
    hi = np.searchsorted(partner_toa, source_toa + max_lag, side="right")
    lengths = hi - lo
    # Enumerate only neighbors inside each pulse's lag interval.
    source_position = np.repeat(np.arange(len(source)), lengths)
    segment_starts = np.cumsum(lengths) - lengths
    partner_position = np.arange(len(source_position)) + np.repeat(lo - segment_starts, lengths)
    source_rows = source[source_position]
    partner_rows = partner[partner_position]
    compatible = (
        (np.abs(a["param1"][source_rows].astype(float) - a["param1"][partner_rows]) <= options["tdoaPairParam1Tol"])
        & (np.abs(a["param2"][source_rows].astype(float) - a["param2"][partner_rows]) <= options["tdoaPairParam2Tol"])
    )
    source_position = source_position[compatible]
    partner_position = partner_position[compatible]
    start_delay, slope = prediction
    expected = start_delay + slope * (source_toa[source_position] - origin_us)
    error = np.abs(sign * (partner_toa[partner_position] - source_toa[source_position]) - expected)
    best_error = np.full(len(source), np.inf)
    np.minimum.at(best_error, source_position, error)
    return best_error[np.isfinite(best_error)]


def _audit_tdoa(a, s3, model, item, scenario_code, station_pos, b_index,
                audit_windows, partners, options):
    residuals = []
    for second, source in audit_windows:
        second_pos = second - model["secMin"]
        if not 0 <= second_pos < model["nSec"]:
            continue
        for other_pos, other_station in enumerate(model["stations"]):
            if other_pos == station_pos or not model["coarseStationObsMask"][second_pos, other_pos, item.coarse_id - 1]:
                continue
            partner = partners.get((scenario_code, item.coarse_id, other_station, second))
            if partner is None:
                continue
            pair = model["pairIndexMat"][min(station_pos, other_pos), max(station_pos, other_pos)] - 1
            bound = model["boundCube"][second_pos, pair]
            max_lag = (bound if np.isfinite(bound) else 1200.0) + options["tdoaExtraGuardUs"]
            prediction = _linear_tdoa(s3, item.scenario_id, item.platform_id, other_station, b_index, second)
            if not np.isfinite(prediction[0]):
                continue
            sign = -1.0 if item.platform_id > other_station else 1.0
            residuals.append(_audit_pair(a, source, partner, max_lag, 1e6 * second, prediction, sign, options))

    if residuals:
        residuals = np.concatenate(residuals)
        if residuals.size:
            return (np.mean(residuals <= options["tdoaMatchGateUs"]),
                    np.median(residuals), len(residuals))
    return np.nan, np.nan, 0


def _even_sample(length, count):
    return np.floor(np.linspace(0, length - 1, count) + 0.5).astype(np.intp)


def _sample_windows(a, windows, indices):
    chosen = _even_sample(len(indices), min(len(indices), 32))
    sampled = np.empty((len(chosen), 24), dtype=float)
    audits = []
    audit_indices = set(np.arange(0, len(indices), max(1, len(indices) // 16)))
    sample_rows = dict(zip(chosen, range(len(chosen))))
    for pos in sorted(audit_indices | set(chosen)):
        window = indices[pos]
        pulses = windows.pulses(window)
        pulses = pulses[np.argsort(a["toa_us"][pulses], kind="stable")]
        if pos in sample_rows:
            sampled[sample_rows[pos]] = a["doa_deg"][pulses[_even_sample(len(pulses), 24)]]
        if pos in audit_indices:
            audits.append((windows.seconds[window], pulses[::max(1, len(pulses) // 200)]))
    return chosen, sampled, audits


def _evaluate_candidates(a, s3, model, item, scenario_code, candidates,
                         windows, indices, partners, options):
    rank_by_sample = options["sampleStage6Angles"] and options["rankStage6BySample"]
    chosen, sampled, audits = _sample_windows(a, windows, indices)
    station_pos = np.flatnonzero(model["stations"] == item.platform_id)[0]
    gate = model["stationGateDeg"][station_pos]
    seconds = windows.seconds[indices]
    centers = windows.centers[indices]
    widths = windows.widths[indices]
    n_windows = len(indices)
    continuity = min(1.0, n_windows / max(1.0, float(seconds[-1]) - seconds[0] + 1))
    continuity_penalty = 1.0 - 0.5 * continuity
    positions = seconds - model["secMin"]
    inside = (positions >= 0) & (positions < model["nSec"])
    scores = []

    for b_index in candidates:
        b_pos = np.flatnonzero(model["bIndices"] == b_index)[0]
        theory = np.full(n_windows, np.nan)
        theory[inside] = model["doaCube"][positions[inside], station_pos, b_pos]
        covered = np.isfinite(theory)
        if covered.sum() < min(3, n_windows):
            continue
        angle_error = np.abs(_circular_delta(centers[covered] - theory[covered]))
        effective_error = np.maximum(0.0, angle_error - 0.5 * widths[covered])
        if np.mean(effective_error <= gate) < 0.5:
            continue
        median_doa = np.median(angle_error)
        doa_norm = min(1.5, median_doa / gate)
        predicted = theory[chosen]
        valid = np.isfinite(predicted)
        sample_fit = np.nan
        consistent = False
        if valid.sum() >= min(3, len(chosen)):
            errors = np.abs(_circular_delta(sampled[valid] - predicted[valid, None]))
            window_fit = np.mean(errors <= gate, axis=1)
            # MATLAB accumulates this short column in observation order.
            sample_fit = np.cumsum(window_fit)[-1] / len(window_fit)
            consistent = np.mean(window_fit >= 2 / 3) >= 2 / 3 and sample_fit >= 2 / 3
            if rank_by_sample:
                window_tail = np.sort(errors, axis=1)[:, int(np.ceil(0.75 * errors.shape[1])) - 1]
                tail = np.sort(window_tail)[int(np.ceil(0.75 * len(window_tail))) - 1]
                doa_norm = 0.5 * doa_norm + 0.5 * min(1.5, tail / gate)
        if rank_by_sample and not consistent:
            continue

        hit_ratio, median_tdoa, checked = _audit_tdoa(
            a, s3, model, item, scenario_code, station_pos, b_index, audits, partners, options,
        )
        if checked >= 25 and np.isfinite(median_tdoa):
            tdoa_gate = options["tdoaMatchGateUs"]
            if hit_ratio < 0.25 and median_tdoa > tdoa_gate * 1.5:
                continue
            tdoa_norm = min(1.5, 0.5 * median_tdoa / tdoa_gate + 0.5 * (1.0 - hit_ratio))
            cost = (options["fineDoaWeight"] * doa_norm + options["fineTdoaWeight"] * tdoa_norm
                    + options["fineContWeight"] * continuity_penalty)
        else:
            cost = ((options["fineDoaWeight"] + 0.7 * options["fineTdoaWeight"]) * doa_norm
                    + (options["fineContWeight"] + 0.3 * options["fineTdoaWeight"]) * continuity_penalty)
        if np.isfinite(cost) and cost < options["fineUnmatchedCost"]:
            scores.append((cost, b_index, median_doa, median_tdoa, hit_ratio, covered.mean(), sample_fit, consistent))

    scores.sort(key=lambda score: score[0])
    return scores, len(chosen)


def _match_subgroups(a, track_ids, s3, s4, metadata, windows, partners, options):
    n = len(metadata)
    matches = pd.DataFrame({
        "fine_b_index": np.zeros(n, dtype=np.int32),
        "fine_b_track_id": np.zeros(n, dtype=np.int32),
        "fine_cost": np.full(n, np.inf),
        "runner_up_cost": np.full(n, np.inf),
        "median_doa_diff_deg": np.full(n, np.nan),
        "median_tdoa_res_us": np.full(n, np.nan),
        "tdoa_hit_ratio": np.full(n, np.nan),
        "b_coverage_ratio": np.zeros(n),
        "candidate_count": np.zeros(n),
        "candidate_b_track_ids": np.full(n, "", dtype=object),
        "candidate_costs": np.full(n, "", dtype=object),
        "candidate_sampled_doa_in_gate": np.full(n, "", dtype=object),
        "sampled_seconds": np.zeros(n),
        "sampled_doa_in_gate": np.full(n, np.nan),
    })
    claimants = defaultdict(list)
    scenario_codes = {name: code for code, name in enumerate(a["scenarios"], start=1)}
    for row, item in enumerate(metadata.itertuples(index=False)):
        model = s4["lookup"].get(item.scenario_id)
        pool = s4["approvedByCoarse"].get(f"{item.scenario_id}_{item.coarse_id}", ())
        indices = windows.ranges.get(item.subgroup_id)
        if model is None or not len(pool) or indices is None:
            continue
        scores, sample_count = _evaluate_candidates(a, s3, model, item, scenario_codes[item.scenario_id],
                                                    pool, windows, indices, partners, options)
        matches.at[row, "sampled_seconds"] = sample_count
        if not scores:
            continue
        matches.at[row, "candidate_count"] = len(scores)
        matches.at[row, "candidate_b_track_ids"] = "|".join(str(track_ids[s[1] - 1]) for s in scores)
        matches.at[row, "candidate_costs"] = "|".join(f"{s[0]:.6f}" for s in scores)
        matches.at[row, "candidate_sampled_doa_in_gate"] = "|".join(
            f"{s[6]:.6f}" if np.isfinite(s[6]) else "NaN" for s in scores
        )
        cost, bid, doa, tdoa, hit, coverage, fit, consistent = scores[0]
        runner_up = scores[1][0] if len(scores) >= 2 else options["fineUnmatchedCost"]
        if runner_up - cost < options["fineAssignMargin"] or (options["sampleStage6Angles"] and not consistent):
            continue
        matches.loc[row, ["fine_cost", "runner_up_cost", "median_doa_diff_deg", "median_tdoa_res_us",
                          "tdoa_hit_ratio", "b_coverage_ratio", "sampled_doa_in_gate"]] = (
            cost, runner_up, doa, tdoa, hit, coverage, fit,
        )
        matches.at[row, "fine_b_index"] = bid
        matches.at[row, "fine_b_track_id"] = track_ids[bid - 1]
        claimants[item.scenario_id, item.platform_id, bid].append(row)

    for rows in claimants.values():
        if len(rows) <= 1:
            continue
        occupied = set()
        for row in sorted(rows, key=lambda row: matches.at[row, "fine_cost"]):
            observed = set(windows.seconds[windows.ranges[metadata.at[row, "subgroup_id"]]])
            if len(occupied & observed) >= 3:
                matches.loc[row, ["fine_b_index", "fine_b_track_id"]] = 0
            else:
                occupied.update(observed)
    return matches


def _intersect(a, b):
    return np.intersect1d(a, b, assume_unique=True, return_indices=True)


def _forward_ray_ratio(s3, scene, left_station, right_station, seconds, left_angle, right_angle, max_range):
    left = s3["stationModels"][f"{scene}_{left_station}"]
    right = s3["stationModels"][f"{scene}_{right_station}"]
    left_pos = np.clip(seconds - left["secGrid"][0], 0, len(left["secGrid"]) - 1).astype(np.intp)
    right_pos = np.clip(seconds - right["secGrid"][0], 0, len(right["secGrid"]) - 1).astype(np.intp)
    origin = left["ecef"][0]
    bases = np.vstack((left["east"][0], left["north"][0]))
    left_xy = (left["ecef"][left_pos] - origin) @ bases.T
    right_xy = (right["ecef"][right_pos] - origin) @ bases.T
    left_x, left_y = _sincosd(left_angle)
    right_x, right_y = _sincosd(right_angle)
    determinant = left_x * -right_y - left_y * -right_x
    parallel = np.abs(determinant) < _sincosd(2.5)[0]
    stable = ~parallel
    x, y = (right_xy - left_xy).T
    left_range = (x[stable] * -right_y[stable] - y[stable] * -right_x[stable]) / determinant[stable]
    right_range = (left_x[stable] * y[stable] - left_y[stable] * x[stable]) / determinant[stable]
    valid = (left_range >= 500) & (left_range <= max_range) & (right_range >= 500) & (right_range <= max_range)
    return (0.5 * np.count_nonzero(parallel) + np.count_nonzero(valid)) / len(seconds)


def _unassociated_components(a, s3, items, windows, options):
    seconds, angles, quantiles = [], [], []
    for item in items:
        indices = windows.ranges[item.subgroup_id]
        seconds.append(windows.seconds[indices])
        angles.append(windows.centers[indices])
        start, end = windows.starts[indices[0]], windows.ends[indices[-1]]
        pulse_sample = windows.order[start:end:max(1, (end - start) // 5000)]
        count = len(pulse_sample)
        ranks = np.clip(np.floor(np.array([0.10, 0.50, 0.90]) * count + 0.5).astype(np.intp), 1, count) - 1
        quantiles.append(np.stack([np.sort(a[p][pulse_sample].astype(float))[ranks] for p in ("param1", "param2")]))

    edges = []
    forbid_geometry = options["sampleStage6Angles"]
    bad_geometry = set()
    for left_index, left in enumerate(items):
        if left.pulse_count < 30:
            continue
        for right_index in range(left_index + 1, len(items)):
            right = items[right_index]
            if (right.pulse_count < 30 or left.scenario_id != right.scenario_id or left.coarse_id != right.coarse_id):
                continue
            errors = np.mean(np.abs(quantiles[left_index] - quantiles[right_index]), axis=1)
            param_cost = (0.55 * (errors[0] / options["unassocParam1Scale"])
                          + 0.45 * (errors[1] / options["unassocParam2Scale"]))
            if param_cost > options["unassocMergeMaxCost"]:
                continue
            left_seconds, right_seconds = seconds[left_index], seconds[right_index]
            shared, left_shared, right_shared = _intersect(left_seconds, right_seconds)
            if left.platform_id == right.platform_id:
                gap = max(int(left_seconds[0]) - right_seconds[-1], int(right_seconds[0]) - left_seconds[-1])
                if shared.size or gap > 60 or param_cost > 0.45:
                    continue
                edge_cost = param_cost + 0.25
            elif len(shared) >= 3:
                valid_ratio = _forward_ray_ratio(
                    s3, left.scenario_id, left.platform_id, right.platform_id, shared,
                    angles[left_index][left_shared], angles[right_index][right_shared], options["maxTargetRangeM"],
                )
                if valid_ratio < options["unassocMinRayValidRatio"]:
                    if forbid_geometry:
                        bad_geometry.add((left_index, right_index))
                        bad_geometry.add((right_index, left_index))
                    continue
                edge_cost = 0.75 * param_cost + 0.25 * (1.0 - valid_ratio)
            elif shared.size:
                edge_cost = param_cost + 0.20
            else:
                if param_cost > 0.40:
                    continue
                edge_cost = param_cost + 0.30
            if edge_cost <= options["unassocMergeMaxCost"]:
                edges.append((edge_cost, left_index, right_index))

    component = np.arange(len(items))
    for _, left, right in sorted(edges, key=lambda edge: edge[0]):
        left_id, right_id = component[left], component[right]
        if left_id == right_id:
            continue
        left_members = np.flatnonzero(component == left_id)
        right_members = np.flatnonzero(component == right_id)
        conflict = any(
            (u, v) in bad_geometry or (
                items[u].platform_id == items[v].platform_id and len(_intersect(seconds[u], seconds[v])[0]) >= 2
            )
            for u in left_members for v in right_members
        )
        if not conflict:
            component[right_members] = left_id
    return [np.flatnonzero(component == key) for key in dict.fromkeys(component)]


def _ledger_row(metadata, members, group_id, b_index, track_id, basis):
    selected = metadata.iloc[members]
    return (selected.iloc[0]["scenario_id"], group_id, b_index, track_id, basis, len(members),
            selected["platform_id"].nunique(), ",".join(str(sid) for sid in selected["subgroup_id"]),
            selected["pulse_count"].sum())


def _merge_subgroups(a, track_ids, s3, metadata, matches, windows, options):
    fine_index = matches["fine_b_index"].to_numpy()
    group_ids = np.zeros(len(metadata), dtype=np.uint32)
    rows = []
    for b_index in dict.fromkeys(fine_index[fine_index > 0]):
        members = np.flatnonzero(fine_index == b_index)
        main = members[np.argmax(metadata["pulse_count"].to_numpy()[members])]
        p1, p2 = metadata["param1_median"].to_numpy(), metadata["param2_median"].to_numpy()
        compatible = (np.abs(p1[members] - p1[main]) <= 85.0) & (np.abs(p2[members] - p2[main]) <= 0.65)
        merged = members[compatible]
        group_ids[merged] = len(rows) + 1
        rows.append(_ledger_row(metadata, merged, len(rows) + 1, b_index, track_ids[b_index - 1], "shared_b_track"))
        matches.loc[members[~compatible], ["fine_b_index", "fine_b_track_id"]] = 0

    unassociated = np.flatnonzero(group_ids == 0)
    items = list(metadata.iloc[unassociated].itertuples(index=False))
    for component in _unassociated_components(a, s3, items, windows, options):
        members = unassociated[component]
        basis = "greedy_param12_ray_merge" if len(members) > 1 else "single_unassociated_subgroup"
        group_ids[members] = len(rows) + 1
        rows.append(_ledger_row(metadata, members, len(rows) + 1, 0, 0, basis))
    return group_ids, rows


def _time_profiles(times, windows):
    window_count = len(windows.starts)
    counts = windows.ends - windows.starts
    activity = np.zeros((window_count, 50), np.float32)
    intervals = np.zeros((window_count, 129), np.float32)
    for window in range(window_count):
        observed = np.sort(times[windows.pulses(window)])
        bins = np.minimum(49, np.floor((observed % 1e6) / 20000).astype(np.intp))
        activity[window] = np.bincount(bins, minlength=50) / counts[window]
        if counts[window] > 1:
            gaps = np.minimum(128, np.floor(np.log1p(np.diff(observed)) / np.log(1.065)).astype(np.intp))
            intervals[window] = np.bincount(gaps, minlength=129) / (counts[window] - 1)
    return counts, activity, intervals


def _decisive_track(model, windows, indices, item, b_pos, counts, margin):
    station_pos = np.flatnonzero(model["stations"] == item.platform_id)[0]
    second_positions = windows.seconds[indices] - model["secMin"]
    theory = model["doaCube"][second_positions, station_pos, :]
    error = np.abs(_circular_delta(theory - windows.centers[indices, None]))
    selected = error[:, b_pos].copy()
    error[:, b_pos] = np.inf
    error[~np.isfinite(error)] = np.inf
    decisive = (selected <= model["stationGateDeg"][station_pos]) & (selected + margin <= np.min(error, axis=1))
    return (np.count_nonzero(decisive) >= 3 and np.mean(decisive) >= 2 / 3
            and counts[indices[decisive]].sum() >= 2 / 3 * counts[indices].sum())


def _confirm_merges(a, metadata, proposed, rows, windows, lookup, options):
    groups = np.zeros_like(proposed)
    ledger = []
    counts, activity, intervals = _time_profiles(a["toa_us"], windows)
    for scene, group_id, b_index, track_id, basis, *_ in rows:
        members = np.flatnonzero(proposed == group_id)
        items = list(metadata.iloc[members].itertuples(index=False))
        indices = [windows.ranges[item.subgroup_id] for item in items]
        n = len(items)
        scores = np.zeros((n, n))
        if n > 1 and b_index > 0:
            model = lookup[scene]
            b_pos = np.flatnonzero(model["bIndices"] == b_index)[0]
            margin = options["coarseUniqueMarginDeg"]
            support = [i for i, item in enumerate(items)
                       if _decisive_track(model, windows, indices[i], item, b_pos, counts, margin)]
            if len({items[i].platform_id for i in support}) >= 2:
                scores[np.ix_(support, support)] = 1.0

        for i, left in enumerate(items):
            for j in range(i + 1, n):
                right = items[j]
                i_windows, j_windows = indices[i], indices[j]
                _, left_pos, right_pos = _intersect(windows.seconds[i_windows], windows.seconds[j_windows])
                if left.platform_id == right.platform_id:
                    if left_pos.size:
                        scores[i, j] = scores[j, i] = 0.0
                    continue
                w_left, w_right = i_windows[left_pos], j_windows[right_pos]
                usable = np.minimum(counts[w_left], counts[w_right]) >= 20
                if np.count_nonzero(usable) < 3:
                    continue
                w_left, w_right = w_left[usable], w_right[usable]
                balance = np.minimum(counts[w_left], counts[w_right]) / np.maximum(counts[w_left], counts[w_right])
                timing = np.minimum(activity[w_left], activity[w_right]).sum(axis=1)
                gaps = np.minimum(intervals[w_left], intervals[w_right]).sum(axis=1)
                agreement = np.mean((balance >= 0.8) & (timing >= 0.9) & (gaps >= 0.85))
                if agreement >= 0.9:
                    scores[i, j] = scores[j, i] = agreement

        edges = sorted((-scores[i, j], i, j) for i, j in zip(*np.nonzero(np.triu(scores > 0, 1))))
        component = np.arange(n)
        for _, left, right in edges:
            left_id, right_id = component[left], component[right]
            same_left, same_right = component == left_id, component == right_id
            if left_id != right_id and np.all(scores[np.ix_(same_left, same_right)] > 0):
                component[same_right] = left_id
        for key in dict.fromkeys(component):
            merged = members[component == key]
            group_basis = basis
            if len(merged) > 1:
                group_basis += "_confirmed"
            elif n > 1:
                group_basis = "separate_unconfirmed"
            groups[merged] = len(ledger) + 1
            ledger.append(_ledger_row(metadata, merged, len(ledger) + 1, b_index, track_id, group_basis))
    return groups, ledger


def _project(a, track_ids, s4, metadata, windows, matches, groups, options, output):
    label_rows = {item.subgroup_id: row for row, item in enumerate(metadata.itertuples(index=False))}
    items = list(metadata.itertuples(index=False))
    fine_index = matches["fine_b_index"].to_numpy()
    for w, subgroup in enumerate(windows.subgroup):
        row = label_rows.get(subgroup)
        if row is None:
            continue
        pulses = windows.pulses(w)
        output["a_fine_id"][pulses] = groups[row]
        b_index = fine_index[row]
        if b_index == 0:
            continue
        item = items[row]
        model = s4["lookup"][item.scenario_id]
        second = windows.seconds[w] - model["secMin"]
        st_pos = np.flatnonzero(model["stations"] == item.platform_id)
        b_pos = np.flatnonzero(model["bIndices"] == b_index)
        if not (0 <= second < model["nSec"] and st_pos.size and b_pos.size):
            continue
        theory = model["doaCube"][second, st_pos[0], b_pos[0]]
        gate = model["stationGateDeg"][st_pos[0]]
        if not np.isfinite(theory) or abs(_circular_delta(windows.centers[w] - theory)) > max(gate * 1.8, gate + windows.widths[w]):
            continue
        if options["sampleStage6Angles"]:
            pulse_error = np.abs(_circular_delta(a["doa_deg"][pulses].astype(float) - theory))
            pulses = pulses[pulse_error <= gate]
        output["b_fine_index"][pulses] = b_index
        output["b_fine_track_id"][pulses] = track_ids[b_index - 1]

    prior = s4["b_coarse_index"]
    current = output["b_fine_index"]
    action = output["action_code"]
    action[(prior == 0) & (current > 0)] = 1
    action[(prior > 0) & (prior == current)] = 2
    action[(prior > 0) & (current > 0) & (prior != current)] = 3
    action[(prior > 0) & (current == 0)] = 4


def stage6(a, b, s1, s2, s3, s4, s5, options=None):
    """Score and merge Stage 5 subgroups, with 1-based IDs and zero for pending pulses."""
    options = _DEFAULTS | (options or {})
    n = a["numPulses"]
    output = {
        "a_fine_id": np.zeros(n, dtype=np.uint32),
        "b_fine_index": np.zeros(n, dtype=np.int32),
        "b_fine_track_id": np.zeros(n, dtype=np.int32),
        "action_code": np.zeros(n, dtype=np.uint8),
        "actionNames": _ACTION_NAMES,
    }
    metadata = s5["subgroupMeta"].reset_index(drop=True)
    if metadata.empty:
        return output | {"subgroupMatches": pd.DataFrame(), "mergeLedger": pd.DataFrame(), "groupSummary": pd.DataFrame()}

    track_ids = b["tracks"]["track_id"].to_numpy(dtype=np.int32)
    windows = _subgroup_windows(a, s5["a_subgroup_id"])
    partners = _sorted_partner_pulses(a["toa_us"], s2["windowSlices"])
    matches = _match_subgroups(a, track_ids, s3, s4, metadata, windows, partners, options)
    groups, rows = _merge_subgroups(a, track_ids, s3, metadata, matches, windows, options)
    if options["confirmStage6Merges"]:
        groups, rows = _confirm_merges(a, metadata, groups, rows, windows, s4["lookup"], options)
    _project(a, track_ids, s4, metadata, windows, matches, groups, options, output)
    output["subgroupMatches"] = pd.concat([metadata, matches], axis=1)
    output["mergeLedger"] = pd.DataFrame.from_records(rows, columns=list(_LEDGER_TYPES)).astype(_LEDGER_TYPES)
    output["subToGlobalA"] = groups
    return output
