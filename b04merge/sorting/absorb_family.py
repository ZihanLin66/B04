"""Peel, assign, and re-cluster micro-segments within one coarse family."""

import numpy as np
import pandas as pd

from .absorb_scaffolds import (
    LEDGER_COLUMNS, angle_delta, circular_median, finite_median, groups_by_second, mode,
    pair_ray_valid_ratio, round_positive, theoretical_tdoa, track_grid,
)
from .absorb_unanchored import cluster_unanchored
from .split_dtoa_streams import _angular_summary


def _update_segment(a, family, labels, template, regime, pri, seconds, rows, segment_id):
    center, span = _angular_summary(a["doa_deg"][rows])
    regimes = regime[rows]
    first, second = np.count_nonzero(regimes == 1), np.count_nonzero(regimes == 2)
    dominant = 1 if first >= second else 2
    if max(first, second) < max(20, 0.05 * len(rows)):
        dominant = 0
    return {
        **template, "micro_id": np.uint32(segment_id), "coarse_id": family, "orig_a": mode(labels[rows]),
        "pulse_count": np.int32(len(rows)), "start_sec": np.int32(seconds[rows].min()),
        "end_sec": np.int32(seconds[rows].max()), "active_secs": np.int32(len(np.unique(seconds[rows]))),
        "param1_median": np.median(a["param1"][rows].astype(float)),
        "param2_median": np.median(a["param2"][rows].astype(float)),
        "doa_center_deg": center, "doa_width90_deg": span, "dtoa_regime": np.uint8(dominant),
        "pri_median_us": finite_median(pri[rows[regimes == dominant]]) if dominant else np.nan,
    }


def _peel_segments(a, family, labels, segments, indexed, meta, regime, pri, seconds, sites, half_span, doa, scaffolds):
    if not scaffolds:
        return segments, meta
    segments, meta = segments.copy(), meta.copy().reset_index(drop=True)
    max_micro = int(segments.max(initial=0))
    extra = []
    for scaffold in scaffolds:
        origins = labels[scaffold["matchedPulses"]]
        original = mode(origins[origins > 0])
        if not original:
            continue
        candidate = meta[(meta["coarse_id"] == family) & (meta["orig_a"] == original) & (meta["pulse_count"] >= 180)]
        for row in candidate.itertuples():
            pulses = indexed.get(row.micro_id)
            if pulses is None or len(pulses) < 180:
                continue
            station = np.searchsorted(sites, row.platform_id)
            half = half_span[station]
            theory = doa[station, seconds[pulses], scaffold["bPos"]]
            valid = np.isfinite(theory)
            if np.count_nonzero(valid) < 0.5 * len(pulses):
                continue
            signed = angle_delta(a["doa_deg"][pulses].astype(float), theory)
            param1 = a["param1"][pulses].astype(float)
            peel_gate = 0.50 * half + 0.85
            bound = half + 0.30
            min_beyond = max(45, round_positive(50.0 * (half / 1.5) ** 1.8))
            min_core = max(80, round_positive(90.0 * (half / 1.5) ** 1.7))
            tails = []
            keep = np.ones(len(pulses), dtype=bool)
            for direction in (-1, 1):
                projection = direction * signed
                tail = valid & (projection > peel_gate)
                if (np.count_nonzero(valid & (projection > bound)) >= min_beyond
                    and np.count_nonzero(tail) >= min_beyond
                    and (abs(finite_median(signed[tail])) >= peel_gate + 0.30 or abs(np.median(param1[tail]) - scaffold["coreP1"]) >= 20.0)):
                    tails.append(pulses[tail])
                    keep[tail] = False
            if not tails or np.count_nonzero(keep) < min_core:
                continue
            template = meta.loc[row.Index].to_dict()
            core = pulses[keep]
            indexed[row.micro_id] = core
            new_core = _update_segment(a, family, labels, template, regime, pri, seconds, core, row.micro_id)
            meta.loc[row.Index, :] = [new_core[column] for column in meta.columns]
            for tail in tails:
                max_micro += 1
                segments[tail] = max_micro
                indexed[max_micro] = tail
                extra.append(_update_segment(a, family, labels, template, regime, pri, seconds, tail, max_micro))
    if extra:
        meta = pd.concat([meta, pd.DataFrame.from_records(extra).astype(meta.dtypes.to_dict())], ignore_index=True)
    return segments, meta


def _index_segment_pulses(rows, segment_ids):
    if not len(rows):
        return {}
    ids = segment_ids[rows]
    order = np.argsort(ids, kind="stable")
    sorted_rows = rows[order]
    sorted_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1]
    stops = np.r_[starts[1:], len(sorted_rows)]
    return {segment: sorted_rows[start:stop] for segment, start, stop in zip(sorted_ids[starts], starts, stops)}


def _scaffold_cluster_ids(scaffolds, labels, next_cluster):
    assigned = []
    used = set()
    for scaffold in scaffolds:
        overlap = labels[scaffold["matchedPulses"]]
        origins, count = np.unique(overlap[overlap > 0], return_counts=True)
        available = ~np.isin(origins, list(used))
        choices = np.flatnonzero(available & (count >= 0.15 * count.sum()))
        if choices.size:
            cluster = int(origins[choices[np.argmax(count[choices])]])
        else:
            next_cluster += 1
            cluster = next_cluster
        used.add(cluster)
        assigned.append(cluster)
    return np.array(assigned, dtype=np.uint16), used, next_cluster


def _outside_envelope(scaffold, p1, p2):
    return (
        max(0.0, scaffold["p1Lo"] - p1, p1 - scaffold["p1Hi"]),
        max(0.0, scaffold["p2Lo"] - p2, p2 - scaffold["p2Hi"]),
    )


def _score_segments(a, meta, pulses, seconds, station_pos, half_span, doa, scaffolds, scaffold_ids):
    assignments = np.full(len(pulses), -1, dtype=np.intp)
    reasons = np.full(len(pulses), "kept_orig", dtype=object)
    biases = np.full(len(pulses), np.nan)
    med_error = np.full((len(pulses), len(scaffolds)), np.inf)
    for row, ix in enumerate(pulses):
        if not len(ix):
            continue
        station = station_pos[row]
        p1, p2, reg = meta["param1_median"][row], meta["param2_median"][row], meta["dtoa_regime"][row]
        grouped = list(groups_by_second(seconds, ix))
        pulse_secs = np.array([group[0] for group in grouped])
        angles = np.array([circular_median(a["doa_deg"][group[1]]) for group in grouped])
        best_cost = np.inf
        for pos, scaffold in enumerate(scaffolds):
            theory = doa[station, pulse_secs, scaffold["bPos"]]
            valid = np.isfinite(theory)
            errors = angle_delta(angles[valid], theory[valid])
            if errors.size:
                med_error[row, pos] = np.median(np.abs(errors))
            own = meta["orig_a"][row] == scaffold_ids[pos]
            d1, d2 = _outside_envelope(scaffold, p1, p2)
            p1_limit, p2_limit = (24.0, 0.50) if own else (16.0, 0.35)
            if d1 > p1_limit or d2 > p2_limit:
                continue
            if len(errors) < max(1, min(3, len(pulse_secs))):
                if own:
                    assignments[row], best_cost, biases[row] = pos, 0.95, 0.0
                continue
            median_abs = med_error[row, pos]
            signed = abs(np.median(errors))
            half = half_span[station]
            raw_errors = np.abs(angle_delta(a["doa_deg"][ix].astype(float), doa[station, seconds[ix], scaffold["bPos"]]))
            box_fraction = np.mean(raw_errors[np.isfinite(raw_errors)] <= 1.08 * half)
            tiny_box = len(ix) <= 120 and box_fraction >= 0.92 and d1 <= 8.0
            if own:
                relax = len(ix) <= 120 and box_fraction >= 0.85
                gate = (0.70 * half + 0.30) + 0.16 * half * relax
                bias_gate = (0.66 * half + 0.16) + 0.28 * half * relax
            else:
                gate = (0.40 * half + 0.35) + 0.12 * half * tiny_box
                bias_gate = (0.37 * half + 0.25) + 0.18 * half * tiny_box
            if median_abs > gate or signed > bias_gate:
                continue
            penalty = 0.06 * (reg > 0 and scaffold["coreReg"] > 0 and reg != scaffold["coreReg"])
            scale = max(38.0, 0.5 * (scaffold["p1Hi"] - scaffold["p1Lo"]) + p1_limit)
            cost = median_abs / gate + 0.35 * (abs(p1 - scaffold["coreP1"]) / scale) + penalty - 0.10 * own
            if cost < best_cost:
                assignments[row], best_cost, biases[row] = pos, cost, signed
        if assignments[row] >= 0:
            reasons[row] = "local_b_scaffold_doa_dtoa"
    return assignments, reasons, biases, med_error


def _overlap(meta, left, right):
    return np.minimum(meta["end_sec"][left], meta["end_sec"][right]) - np.maximum(meta["start_sec"][left], meta["start_sec"][right]) + 1


def _defer_companions(meta, assignments, reasons, biases, med_error, half, rates):
    veto = np.zeros(med_error.shape, dtype=bool)
    platform, count = meta["platform_id"], meta["pulse_count"]
    companion_limit = 0.75 * half + 0.60
    defer_limit = 0.38 * half + 0.48
    for pos in range(med_error.shape[1]):
        assigned = np.flatnonzero((assignments == pos) & (count >= 400))
        for first in assigned:
            if biases[first] > 0.70:
                continue
            eligible = assigned[(assigned != first) & (platform[assigned] == platform[first])]
            overlap = _overlap(meta, first, eligible)
            defer = (overlap >= 3) & (biases[eligible] >= defer_limit[eligible]) & (med_error[eligible, pos] >= defer_limit[eligible])
            assignments[eligible[defer]] = -1
            reasons[eligible[defer]] = "kept_orig"
            prevent = defer & (overlap >= 5) & (rates[eligible] >= 0.50 * rates[first]) & (med_error[eligible, pos] >= companion_limit[eligible])
            veto[eligible[prevent], pos] = True
    for pos in range(med_error.shape[1]):
        core = np.flatnonzero((assignments == pos) & (count >= 800) & (biases <= 0.85))
        if not core.size:
            continue
        unassigned = np.flatnonzero((assignments < 0) & ~veto[:, pos] & (count >= 600) & (med_error[:, pos] >= companion_limit))
        for row in unassigned:
            nearby = core[(platform[core] == platform[row]) & (_overlap(meta, core, row) >= 5)]
            if (rates[row] >= 0.50 * rates[nearby]).any():
                veto[row, pos] = True
    return veto


def _propagate_pair_locks(a, meta, pairs, segment_ids, seconds, tdoa_grid, scaffolds, assignments, reasons, veto, errors, half):
    n_scaffolds = len(scaffolds)
    segment_index = pd.Index(meta["micro_id"])
    first = segment_index.get_indexer(segment_ids[pairs[:, 0]])
    last = segment_index.get_indexer(segment_ids[pairs[:, 1]])
    valid = (first >= 0) & (last >= 0)
    first, last = first[valid], last[valid]
    left_pulses, right_pulses = pairs[valid].T
    observed = a["toa_us"][right_pulses] - a["toa_us"][left_pulses]
    positions_left = a["platform_id"][left_pulses]
    positions_right = a["platform_id"][right_pulses]
    pair_second = seconds[left_pulses]
    residuals = np.full((len(first), n_scaffolds), np.inf)
    for pos, scaffold in enumerate(scaffolds):
        theory = theoretical_tdoa(track_grid(tdoa_grid, scaffold["bTrackId"]), positions_left, positions_right, pair_second, False)
        finite = np.isfinite(theory)
        residuals[finite, pos] = np.abs(observed[finite] - theory[finite])
    if not len(first) or not n_scaffolds:
        return first, last, residuals

    compatible = ~veto & (errors <= 1.05 * half[:, None])
    minimum_residual = residuals.min(axis=1)
    for _ in range(5):
        changed = False
        for row in np.flatnonzero(assignments < 0):
            touching_left = np.flatnonzero(first == row)
            touching_right = np.flatnonzero(last == row)
            n_touching = len(touching_left) + len(touching_right)
            if n_touching < 6:
                continue
            positional = np.union1d(touching_left, touching_right)
            any_residual = minimum_residual[positional]
            external = np.count_nonzero(np.isfinite(any_residual) & (any_residual > 0.85))
            min_pairs = max(6, min(15, int(np.ceil(0.18 * n_touching))))
            best, best_score = -1, np.inf
            p1, p2 = meta["param1_median"][row], meta["param2_median"][row]
            for sc_idx, scaffold in enumerate(scaffolds):
                if not compatible[row, sc_idx]:
                    continue
                d1, d2 = _outside_envelope(scaffold, p1, p2)
                if d1 > 30.0 or d2 > 0.55:
                    continue
                partner_right = last[touching_left]
                partner_left = first[touching_right]
                left_error = residuals[touching_left, sc_idx]
                right_error = residuals[touching_right, sc_idx]
                fit_left = ((assignments[partner_right] == sc_idx) | compatible[partner_right, sc_idx]) & (left_error <= 0.55)
                fit_right = ((assignments[partner_left] == sc_idx) | compatible[partner_left, sc_idx]) & (right_error <= 0.55)
                n_fit = np.count_nonzero(fit_left) + np.count_nonzero(fit_right)
                if n_fit < min_pairs or (external >= 40 and n_fit < 0.65 * (n_fit + external)):
                    continue
                residual = np.median(np.r_[left_error[fit_left], right_error[fit_right]])
                if residual > 0.45:
                    continue
                score = residual + 0.12 * errors[row, sc_idx] - 0.02 * min(5.0, n_fit / 100.0)
                if score < best_score:
                    best, best_score = sc_idx, score
            if best >= 0:
                assignments[row] = best
                reasons[row] = "cross_station_rhythm_lock_to_scaffold"
                changed = True
        if not changed:
            break
    return first, last, residuals


def _complete_continuity(meta, scaffolds, scaffold_ids, assignments, reasons, veto, errors, half,
                         airborne, rates, first, last, residuals):
    station, band, count = meta["platform_id"], meta["s2_band_id"], meta["pulse_count"]
    for row in np.flatnonzero(assignments < 0):
        if band[row] == 0:
            continue
        near = (station == station[row]) & (band == band[row]) & (_overlap(meta, np.arange(len(station)), row) >= -29)
        total_near = count[near].sum()
        if total_near < 1500:
            continue
        gate = max(0.88 * half[row], 1.12 * half[row] - 0.36 * airborne[row])
        best, best_error = -1, np.inf
        for pos, scaffold in enumerate(scaffolds):
            if veto[row, pos] or errors[row, pos] > gate:
                continue
            if count[near & (assignments == pos)].sum() < max(1500, 0.20 * total_near):
                continue
            own = meta["orig_a"][row] == scaffold_ids[pos]
            d1, d2 = _outside_envelope(scaffold, meta["param1_median"][row], meta["param2_median"][row])
            if d1 > 16.0 + 10.0 * own or d2 > 0.28 + 0.22 * own:
                continue
            related = ((first == row) | (last == row)) & np.isfinite(residuals[:, pos]) & (residuals[:, pos] > 0.85)
            if np.count_nonzero(related) >= 20:
                continue
            core = np.flatnonzero((assignments == pos) & (station == station[row]) & (errors[:, pos] <= 1.30))
            pairs = core[_overlap(meta, core, row) >= 4]
            if (rates[row] >= 0.42 * rates[pairs]).any():
                continue
            if errors[row, pos] < best_error:
                best, best_error = pos, errors[row, pos]
        if best >= 0:
            assignments[row] = best
            reasons[row] = "band_continuity_to_scaffold"


def _partition_crossings(a, meta, pulses, seconds, doa, station_pos, half, rates, scaffolds,
                         scaffold_ids, assignments, reasons, veto, first, last, residuals):
    overrides = {}
    for row in np.flatnonzero(assignments < 0):
        indices = pulses[row]
        if len(indices) < 150:
            continue
        box = 1.08 * half[row]
        p1, p2 = meta["param1_median"][row], meta["param2_median"][row]
        candidates = []
        for pos, scaffold in enumerate(scaffolds):
            if veto[row, pos]:
                continue
            offset1, offset2 = _outside_envelope(scaffold, p1, p2)
            if offset1 <= 28.0 and offset2 <= 0.55:
                candidates.append(pos)
        if not candidates:
            continue
        angles = a["doa_deg"][indices].astype(float)
        param2 = a["param2"][indices].astype(float)
        error = np.full((len(indices), len(candidates)), np.inf)
        cost = error.copy()
        for pos, sc_idx in enumerate(candidates):
            scaffold = scaffolds[sc_idx]
            theory = doa[station_pos[row], seconds[indices], scaffold["bPos"]]
            valid = np.isfinite(theory)
            error[valid, pos] = np.abs(angle_delta(angles[valid], theory[valid]))
            cost[:, pos] = error[:, pos] / box + 0.30 * np.abs(param2 - scaffold["coreP2"])
        in_box = error <= box
        accepted = in_box.any(axis=1)
        if accepted.mean() < 0.72:
            continue
        selected = np.array(candidates)[np.argmin(np.where(in_box, cost, np.inf), axis=1)]

        verified = False
        evidence = (first == row) | (last == row)
        if np.count_nonzero(evidence) >= 12:
            minimum = residuals[evidence][:, candidates].min(axis=1)
            finite = minimum[np.isfinite(minimum)]
            if len(finite) >= 10 and (finite <= 0.55).mean() >= 0.70:
                verified = True
            elif len(finite) >= 20 and (finite > 0.85).mean() >= 0.35:
                continue
        if not verified:
            core_rate = 0.0
            same_site = meta["platform_id"] == meta["platform_id"][row]
            overlaps = _overlap(meta, np.arange(len(pulses)), row) >= 1
            for sc_idx in candidates:
                matching = (assignments == sc_idx) & same_site & overlaps
                if matching.any():
                    core_rate += (meta["pulse_count"][matching] / np.maximum(1, meta["active_secs"][matching])).max()
            if core_rate <= 0 or rates[row] >= 0.45 * core_rate:
                continue

        outside = indices[~accepted]
        if len(outside) < 150:
            overrides[row] = (indices, scaffold_ids[selected])
            assignments[row] = mode(selected)
            reasons[row] = "crossing_boxcar_partition"
        else:
            overrides[row] = (indices[accepted], scaffold_ids[selected[accepted]])
            pulses[row] = outside
            meta["pulse_count"][row] = len(outside)
    return overrides


def _has_independent_rays(a, meta, pulses, seconds, sites, enu, max_range, remaining):
    sufficiently_observed = sum(
        meta["pulse_count"][remaining[meta["platform_id"][remaining] == station]].sum() >= 1500
        for station in np.unique(meta["platform_id"][remaining])
    )
    if sufficiently_observed < 2:
        return False
    observations = []
    for row in remaining:
        if len(pulses[row]) < 400:
            continue
        angular = [(second, circular_median(a["doa_deg"][rows])) for second, rows in groups_by_second(seconds, pulses[row]) if len(rows) >= 20]
        if angular:
            obs_seconds, angles = np.array(angular).T
            observations.append((row, obs_seconds.astype(np.int32), angles))
    for i, (row, t, d) in enumerate(observations):
        for other, t2, d2 in observations[i + 1:]:
            station, station2 = meta["platform_id"][row], meta["platform_id"][other]
            p1, p2 = meta["param1_median"], meta["param2_median"]
            if station == station2 or abs(p1[row] - p1[other]) > 25.0 or abs(p2[row] - p2[other]) > 0.35:
                continue
            shared, first, last = np.intersect1d(t, t2, return_indices=True)
            if len(shared) >= 5 and pair_ray_valid_ratio(
                np.searchsorted(sites, station), np.searchsorted(sites, station2), shared, d[first], d2[last], enu, min(250000.0, max_range),
            ) >= 0.75:
                return True
    return False


def _cleanup_skirts(a, meta, pulses, seconds, doa, sites, enu, station_pos, half, scaffolds,
                    assignments, reasons, n_family_pulses, max_range):
    remaining = np.flatnonzero(assignments < 0)
    if not scaffolds or not remaining.size or meta["pulse_count"][remaining].sum() >= 0.015 * n_family_pulses:
        return
    if _has_independent_rays(a, meta, pulses, seconds, sites, enu, max_range, remaining):
        return
    max_slice = max(500, round_positive(0.004 * n_family_pulses))
    for row in remaining:
        ix = pulses[row]
        if not len(ix) or len(ix) >= max_slice:
            continue
        best, best_error = -1, np.inf
        for pos, scaffold in enumerate(scaffolds):
            regime = meta["dtoa_regime"][row]
            if scaffold["coreReg"] > 0 and regime > 0 and scaffold["coreReg"] != regime:
                continue
            p1 = meta["param1_median"][row]
            if max(0.0, scaffold["p1Lo"] - p1, p1 - scaffold["p1Hi"]) > 35.0:
                continue
            theory = doa[station_pos[row], seconds[ix], scaffold["bPos"]]
            valid = np.isfinite(theory)
            if np.count_nonzero(valid) < 0.5 * len(ix):
                continue
            error = np.median(np.abs(angle_delta(a["doa_deg"][ix[valid]].astype(float), theory[valid])))
            if error <= 1.85 * half[row] and error < best_error:
                best, best_error = pos, error
        if best >= 0:
            assignments[row] = best
            reasons[row] = "minor_boxcar_tail_cleanup"


def reorganize_family(a, family, scenario, rows, labels, segment_ids, metadata, regime, pri, pairs,
                      seconds, sites, airborne, half_span, doa, enu, tdoa_grid, scaffolds, next_cluster, trigger, options):
    indexed = _index_segment_pulses(rows, segment_ids)
    segment_ids, metadata = _peel_segments(
        a, family, labels, segment_ids, indexed, metadata, regime, pri, seconds, sites, half_span, doa, scaffolds,
    )
    frame = metadata[metadata["coarse_id"] == family].reset_index(drop=True)
    result = labels[rows].copy()
    if frame.empty:
        return result, next_cluster, pd.DataFrame()
    pulses = [indexed.get(segment, rows[:0]) for segment in frame["micro_id"]]
    meta = {column: frame[column].to_numpy(copy=True) for column in frame}
    scaffolds = sorted(scaffolds, key=lambda scaffold: -len(scaffold["matchedPulses"]))
    scaffold_ids, used_orig, next_cluster = _scaffold_cluster_ids(scaffolds, labels, next_cluster)
    family_pairs = pairs[np.isin(pairs[:, 0], rows)]
    station_pos = pd.Index(sites).get_indexer(meta["platform_id"])
    station_half = np.where(station_pos >= 0, half_span[station_pos], np.median(half_span))
    station_air = (station_pos >= 0) & airborne[station_pos]
    rates = meta["pulse_count"] / np.maximum(1, meta["active_secs"])
    assignments, reasons, biases, errors = _score_segments(a, meta, pulses, seconds, station_pos, half_span, doa, scaffolds, scaffold_ids)
    veto = _defer_companions(meta, assignments, reasons, biases, errors, station_half, rates)
    first, last, residuals = _propagate_pair_locks(
        a, meta, family_pairs, segment_ids, seconds, tdoa_grid, scaffolds, assignments, reasons, veto, errors, station_half,
    )
    _complete_continuity(meta, scaffolds, scaffold_ids, assignments, reasons, veto, errors, station_half, station_air, rates, first, last, residuals)
    overrides = _partition_crossings(a, meta, pulses, seconds, doa, station_pos, station_half, rates,
                                     scaffolds, scaffold_ids, assignments, reasons, veto, first, last, residuals)
    max_range = options.get("maxTargetRangeM", 500000.0)
    _cleanup_skirts(a, meta, pulses, seconds, doa, sites, enu, station_pos, station_half, scaffolds,
                    assignments, reasons, len(rows), max_range)

    new_labels = meta["orig_a"].copy()
    anchored, unanchored = np.flatnonzero(assignments >= 0), np.flatnonzero(assignments < 0)
    new_labels[anchored] = scaffold_ids[assignments[anchored]]
    if unanchored.size:
        frame["pulse_count"] = meta["pulse_count"]
        new_labels[unanchored], next_cluster = cluster_unanchored(
            a, frame.iloc[unanchored].reset_index(drop=True), [pulses[row] for row in unanchored],
            frame.iloc[anchored].reset_index(drop=True), new_labels[anchored], [pulses[row] for row in anchored],
            seconds, sites, airborne, enu, family_pairs, segment_ids, scaffold_ids, used_orig, next_cluster, options,
        )
        ejected = np.isin(meta["orig_a"][unanchored], scaffold_ids)
        reasons[unanchored] = np.where(ejected, "ejected_foreign_stream_reclustered", "unanchored_dtoa_param_ray_cluster")
    for row, indices in enumerate(pulses):
        result[np.searchsorted(rows, indices)] = new_labels[row]
        if row in overrides:
            override_rows, override_labels = overrides[row]
            result[np.searchsorted(rows, override_rows)] = override_labels

    scaffold_track = np.zeros(len(frame), dtype=np.int32)
    scaffold_track[anchored] = np.array([s["bTrackId"] for s in scaffolds], dtype=np.int32)[assignments[anchored]]
    changed = (new_labels != meta["orig_a"]) | (scaffold_track > 0)
    ledger = pd.DataFrame()
    if changed.any():
        ledger = pd.DataFrame({
            "scenario_id": scenario,
            **{column: meta[column][changed] for column in LEDGER_COLUMNS[1:11]},
            "before_a": meta["orig_a"][changed], "after_a": new_labels[changed],
            "temp_scaffold_b_discarded": scaffold_track[changed], "action_reason": reasons[changed], "family_trigger": trigger,
        })
    return result, next_cluster, ledger
