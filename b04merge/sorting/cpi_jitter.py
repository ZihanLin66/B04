"""Pulse-level TDOA locking and sparse jitter DBSCAN refinement."""

from dataclasses import dataclass

import numpy as np

from .cpi_local import changes
from .cpi_models import ang_diff, circ_pivot, circ_trim_mean, interpolate, percentile
from .cpi_packets import edge_batches


@dataclass
class _Pulses:
    rows: np.ndarray
    local: np.ndarray
    ts: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    doa: np.ndarray
    sec: np.ndarray
    half_span: float


def _stations(a, rows, coarse, family, sites, half_spans, seconds, pool=None):
    station = a["platform_id"][rows]
    eligible = coarse[rows] == family
    if pool is not None:
        eligible &= pool
    result = []
    for site, half_span in zip(sites, half_spans):
        local = np.flatnonzero(eligible & (station == site))
        local = local[np.argsort(a["toa_us"][rows[local]], kind="stable")]
        ix = rows[local]
        p1, p2, doa = [a[name][ix].astype(float) for name in ("param1", "param2", "doa_deg")]
        result.append(_Pulses(ix, local, a["toa_us"][ix], p1, p2, doa, seconds[ix], half_span))
    return result


def _records(parts):
    if parts:
        return tuple(np.concatenate(items) for items in zip(*parts))
    return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint16)


def _guard(centers, radii, src, dst, options):
    span = np.linalg.norm(centers[src] - centers[dst]) + radii[src] + radii[dst]
    return span * 1e6 / options["lightSpeedMps"] + options["tdoaExtraGuardUs"]


def _paired_rows(source_times, target_times, guard, nondecreasing_upper=False):
    lo = np.searchsorted(target_times, source_times - guard, side="left")
    hi = np.searchsorted(target_times, source_times + guard, side="right")
    if nondecreasing_upper:
        hi = np.maximum.accumulate(hi)
    return edge_batches(lo, hi)


def _lag_candidates(src, dst, indices, guard, dst_ok, rf_tolerance, pw_tolerance, reference=None):
    source, target = [], []
    for i, j in _paired_rows(src.ts[indices], dst.ts, guard):
        i = indices[i]
        keep = (dst_ok[j] & (np.abs(src.p1[i] - dst.p1[j]) <= rf_tolerance)
                & (np.abs(src.p2[i] - dst.p2[j]) <= pw_tolerance))
        if reference is not None:
            keep &= np.abs(ang_diff(dst.doa[j], reference)) <= 2.4 * dst.half_span
        source.append(i[keep])
        target.append(j[keep])
    if not source:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0)
    i, j = np.concatenate(source), np.concatenate(target)
    return i, j, dst.ts[j] - src.ts[i]


def _sliding_end(values):
    # Find inclusive 0.30-us windows with the same subtraction test as MATLAB.
    right = 0
    result = np.empty(values.size, dtype=np.intp)
    for left, value in enumerate(values):
        while right + 1 < values.size and values[right + 1] - value <= 0.30:
            right += 1
        result[left] = right + 1
    return result


def _lag_peak(source, target, deltas):
    if deltas.size < 6:
        return None
    order = np.argsort(deltas, kind="stable")
    sorted_d = deltas[order]
    end = _sliding_end(sorted_d)
    length = end - np.arange(end.size)
    left = np.argmax(length)
    if length[left] < 6:
        return None
    group = slice(left, end[left])
    distinct = np.unique(source[order[group]]).size
    if distinct < 6:
        return None
    middle = np.median(sorted_d[group])
    residual = np.abs(deltas - middle)
    outside = order[residual[order] > 0.60]
    if outside.size >= 6:
        second_best = 0
        end = _sliding_end(deltas[outside])
        for i, j in enumerate(end):
            if j - i > second_best:
                second_best = np.unique(source[outside[i:j]]).size
        if second_best >= 0.55 * distinct:
            return None
    hit = residual <= 0.25
    return middle, np.unique(target[hit]), deltas[hit]


def _motion_seeds(src, dst, core, guard, band, rf_tol, pw_tol, destination_reference=None):
    sec_bins = src.sec[core]
    values, start, size = np.unique(sec_bins, return_index=True, return_counts=True)
    for second, lo, count in zip(values, start, size):
        if count < 6:
            continue
        reference = None
        if destination_reference is not None:
            reference = destination_reference[second // 5]
            if not np.isfinite(reference):
                continue
        pairs = _lag_candidates(src, dst, core[lo:lo + count], guard, band, rf_tol, pw_tol, reference)
        peak = _lag_peak(*pairs)
        if peak is None:
            continue
        tau, hit, deltas = peak
        if destination_reference is None:
            angles = dst.doa[hit]
            if percentile(np.abs(ang_diff(angles, circ_pivot(angles))), 90) > 2.5 * dst.half_span:
                continue
        yield second, tau, hit, deltas


def _source_masks(src, indices, group, rivals, s_src, ref, totals, minimum):
    bins = src.sec[indices] // 5
    own_ref = ref[bins, group, s_src]
    own_error = np.abs(ang_diff(src.doa[indices], own_ref))
    self_ok = np.isfinite(own_ref) & (own_error <= 1.25 * src.half_span)
    pure = self_ok.copy()
    clean_blocks = np.ones(ref.shape[0], dtype=bool)
    for rival in rivals:
        if rival == group or totals[rival, s_src] < minimum:
            continue
        rival_ref = ref[:, rival, s_src]
        nearby = rival_ref[bins]
        pure &= ~np.isfinite(nearby) | (np.abs(ang_diff(src.doa[indices], nearby)) >= 1.15 * src.half_span)
        own = ref[:, group, s_src]
        both = np.isfinite(own) & np.isfinite(rival_ref)
        clean_blocks[both] &= np.abs(ang_diff(own[both], rival_ref[both])) >= 1.75 * src.half_span
    return self_ok, pure, clean_blocks[bins], np.isfinite(own_ref) & (own_error <= 1.35 * src.half_span)


def _verified_seeds(seeds, minimum):
    if len(seeds) < 6:
        return None
    second, lag, hits, deltas = zip(*seeds)
    second, lag = np.asarray(second), np.asarray(lag)
    consecutive = np.abs(np.diff(lag)) <= np.maximum(1.5, 0.25 * np.diff(second))
    good = np.r_[False, consecutive] | np.r_[consecutive, False]
    if good.mean() < 0.75 or np.count_nonzero(good) < 6:
        return None
    success = np.flatnonzero(good)
    hit = np.unique(np.concatenate([hits[i] for i in success]))
    if hit.size < minimum:
        return None
    return second[good], lag[good], hit, [deltas[i] for i in success]


def _nearest_distance(x, query):
    pos = np.searchsorted(x, query)
    return np.minimum(np.abs(query - x[np.maximum(0, pos - 1)]), np.abs(query - x[np.minimum(x.size - 1, pos)]))


def _seed_curves(dst, verified, sec_grid, tau_distance, doa_distance):
    seed_secs, seed_lags, hit, _ = verified
    tau = np.full(sec_grid.size, np.nan)
    ok = _nearest_distance(seed_secs, sec_grid) <= tau_distance
    tau[ok] = interpolate(seed_secs, seed_lags, sec_grid[ok], True)
    doa = np.full(sec_grid.size, np.nan)
    secs, start, count = np.unique(dst.sec[hit], return_index=True, return_counts=True)
    for sec, lo, num in zip(secs, start, count):
        if num >= 5:
            doa[sec] = circ_trim_mean(dst.doa[hit[lo:lo + num]])
    defined = np.flatnonzero(np.isfinite(doa))
    if defined.size:
        use = ~np.isfinite(doa) & (_nearest_distance(defined, sec_grid) <= doa_distance)
        doa[use] = np.rad2deg(interpolate(defined, np.unwrap(np.deg2rad(doa[defined])), sec_grid[use], True)) % 360
    return tau, doa


def lock_jitter_copulses(a, rows, coarse, family, labels, groups, labels_by_group, sites, half_spans,
                        centers, radii, totals, minimum, in_band, ref, seconds, options):
    station = _stations(a, rows, coarse, family, sites, half_spans, seconds)
    totals = totals.copy()
    jitter_labels = labels_by_group[groups]
    records = []
    for s_dst, dst in enumerate(station):
        if dst.rows.size < 200:
            continue
        original = labels[dst.rows]
        current = original.copy()
        for s_src, src in enumerate(station):
            if s_src == s_dst or src.rows.size < 80:
                continue
            source_labels = labels[src.rows]
            guard = _guard(centers, radii, s_src, s_dst, options)
            for group, label in zip(groups, jitter_labels):
                if totals[group, s_src] < minimum:
                    continue
                indices = np.flatnonzero(source_labels == label)
                if indices.size < 20:
                    continue
                missing = totals[group, s_dst] < minimum
                self_ok, pure, clean, _ = _source_masks(src, indices, group, groups, s_src, ref, totals, minimum)
                core = indices[pure if missing else clean]
                if core.size < 10:
                    continue
                band = in_band[dst.local, group]
                if not missing:
                    active_band = band & np.isin(current, jitter_labels)
                    for _, _, hit, _ in _motion_seeds(src, dst, core, guard, active_band, 3.2, 0.25, ref[:, group, s_dst]):
                        current[hit] = label
                    continue

                seeds = list(_motion_seeds(src, dst, core, guard, band & np.isin(current, jitter_labels), 5.2, 0.30))
                verified = _verified_seeds(seeds, max(minimum, 120))
                if verified is None:
                    continue
                sec_grid = np.arange(max(src.sec[indices].max(), dst.sec.max()) + 1)
                tau, direction = _seed_curves(dst, verified, sec_grid, 15, 20)
                take = indices[self_ok & np.isfinite(tau[src.sec[indices]])]
                hit_mask = np.zeros(dst.rows.size, dtype=bool)
                for i, j in _paired_rows(src.ts[take] + tau[src.sec[take]], dst.ts, 0.25, True):
                    src_idx = take[i]
                    angle = direction[src.sec[src_idx]]
                    keep = (band[j] & np.isin(current[j], jitter_labels)
                            & (np.abs(dst.p1[j] - src.p1[src_idx]) <= 5.2)
                            & (np.abs(dst.p2[j] - src.p2[src_idx]) <= 0.30)
                            & (~np.isfinite(angle) | (np.abs(ang_diff(dst.doa[j], angle)) <= 2.2 * dst.half_span)))
                    hit_mask[j[keep]] = True
                hit_mask[verified[2]] = True
                current[hit_mask] = label
                totals[group, s_dst] = np.count_nonzero(current == label)
        labels[dst.rows] = current
        records.append(changes(dst.rows, original, current))
    return _records(records)


def refine_sparse_jitter(a, rows, coarse, family, labels, groups, labels_by_group, models, sites,
                         half_spans, centers, radii, totals, minimum, in_band, ref, seconds, p_max, options):
    jitter_labels = labels_by_group[groups]
    positions = {label: pos for pos, label in enumerate(jitter_labels)}
    scene_labels = labels[rows]
    station = _stations(a, rows, coarse, family, sites, half_spans, seconds, np.isin(scene_labels, jitter_labels))
    overlap = np.zeros((groups.size, groups.size), dtype=bool)
    for pos, label in enumerate(jitter_labels):
        indices = np.flatnonzero((coarse[rows] == family) & (scene_labels == label))
        if indices.size:
            take = indices[::max(1, indices.size // 8000)]
            overlap[pos] = np.mean(in_band[np.ix_(take, groups)], axis=0) >= 0.08
    overlap |= overlap.T
    np.fill_diagonal(overlap, False)

    changes_by_site = []
    for s_dst, dst in enumerate(station):
        active = totals[groups, s_dst] >= minimum
        if dst.rows.size < 20 or np.count_nonzero(active) < 2:
            continue
        t_ms = dst.ts * 1e-3
        if dst.rows.size > 250000 and np.count_nonzero(np.diff(dst.ts) * 1e-3 > 15) < 3:
            continue

        e_t, e_d, e_f, e_w = _radii(dst, t_ms, p_max)
        clusters = sliding_dbscan(t_ms, dst.doa, dst.p1, dst.p2, e_t, e_d, e_f, e_w, 4)
        max_cluster = clusters.max(initial=0)
        if max_cluster == 0:
            continue

        original = labels[dst.rows]
        current = original.copy()
        votes = np.zeros((dst.rows.size, groups.size), dtype=np.int32)
        for s_src, src in enumerate(station):
            if s_src == s_dst or src.rows.size < 80:
                continue
            votes += _partner_votes(src, dst, labels[src.rows], groups, jitter_labels, s_src,
                                    active, overlap, totals, minimum, in_band, ref,
                                    _guard(centers, radii, s_src, s_dst, options))

        good = np.flatnonzero(clusters > 0)
        ordered = good[np.argsort(clusters[good], kind="stable")]
        _, starts = np.unique(clusters[ordered], return_index=True)
        for indices in np.split(ordered, starts[1:]):
            count = indices.size
            if count < 4:
                continue
            angles = dst.doa[indices]
            pivot = circ_trim_mean(angles)
            if percentile(np.abs(ang_diff(angles, pivot)), 90) > 2.2 * dst.half_span:
                continue

            vote = votes[indices].sum(axis=0)
            top = np.argmax(vote)
            unique_labels = np.unique(current[indices])
            second = np.max(np.delete(vote, top))
            count_vote = vote.sum()
            winner = -1
            if (vote[top] >= max(4, np.ceil(0.35 * count)) and vote[top] / max(1, count_vote) >= 0.90
                    and second <= max(1, np.floor(0.05 * vote[top]))):
                if active[top] and in_band[dst.local[indices], groups[top]].mean() >= 0.85:
                    winner = top
            elif count_vote < 4 and unique_labels.size >= 2:
                support = np.array([np.count_nonzero(current[indices] == label) for label in jitter_labels])
                strongest = np.argmax(support)
                bin5 = min(ref.shape[0] - 1, int(np.median(dst.sec[indices]) // 5))
                reference = ref[bin5, groups[strongest], s_dst]
                if (active[strongest] and support[strongest] / count >= 0.60
                        and np.mean(in_band[dst.local[indices], groups[strongest]]) >= 0.90
                        and (not np.isfinite(reference) or abs(ang_diff(pivot, reference)) <= 2.2 * dst.half_span)):
                    winner = strongest
            if winner < 0:
                continue
            label = jitter_labels[winner]
            p_min = models[groups[winner]].p_min
            if np.all(current[indices] == label) or (np.isfinite(p_min) and np.any(np.diff(dst.ts[indices]) < p_min)):
                continue
            lo = min(indices[0], np.searchsorted(dst.ts, dst.ts[indices[0]] - 5000, side="left"))
            hi = max(indices[-1] + 1, np.searchsorted(dst.ts, dst.ts[indices[-1]] + 5000 + 1e-6, side="left"))
            before, after = current[lo:hi], current[lo:hi].copy()
            after[indices - lo] = label
            ts = dst.ts[lo:hi]
            count_before, count_after = 0, 0
            for affected in np.unique(np.r_[unique_labels, label]):
                pos = positions.get(affected)
                if pos is None or not np.isfinite(models[groups[pos]].p_min):
                    continue
                minimum_gap = models[groups[pos]].p_min
                count_before += np.count_nonzero(np.diff(ts[before == affected]) < minimum_gap)
                count_after += np.count_nonzero(np.diff(ts[after == affected]) < minimum_gap)
            if count_after <= count_before:
                current[indices] = label

        labels[dst.rows] = current
        changes_by_site.append(changes(dst.rows, original, current))
    return _records(changes_by_site)


def _radii(dst, ts, p_max):
    indices = np.arange(ts.size)
    count = np.minimum(ts.size, indices + 5) - np.maximum(0, indices - 4)
    neighbors = np.full((ts.size, 9), np.inf)
    for col, offset in enumerate(range(-4, 5)):
        use = (indices + offset >= 0) & (indices + offset < ts.size)
        neighbors[use, col] = np.abs(ts[indices[use] + offset] - ts[use])
    kth = np.sort(neighbors, axis=1)[indices, np.minimum(4, count - 1)]
    e_t = min(15, max(5, 12 * p_max * 1e-3, 8 * percentile(kth, 95)))
    e_d = 2 * dst.half_span
    p2_diff = np.abs(np.diff(dst.p2))
    nearby = ((np.diff(dst.ts) <= 2.5 * p_max) & (p2_diff <= 0.30)
              & (np.abs(ang_diff(dst.doa[1:], dst.doa[:-1])) <= 2 * dst.half_span))
    if np.count_nonzero(nearby) >= 20:
        e_f = min(18, max(8, 3 * percentile(np.abs(np.diff(dst.p1))[nearby], 95)))
        e_w = min(0.32, max(0.22, 1.4 * percentile(p2_diff[nearby], 95)))
    else:
        e_f, e_w = 12.0, 0.28
    return e_t, e_d, e_f, e_w


def sliding_dbscan(times, doa, p1, p2, e_t, e_d, e_f, e_w, minimum):
    counts = np.zeros(times.size, dtype=np.intp)
    target_parts = []
    inv_t, inv_d, inv_f, inv_w = (1 / e_t, 1 / e_d, 1 / e_f, 1 / e_w)
    for i, j in _paired_rows(times, times, e_t):
        dt = (times[j] - times[i]) * inv_t
        dd = ang_diff(doa[j], doa[i]) * inv_d
        df = (p1[j] - p1[i]) * inv_f
        dw = (p2[j] - p2[i]) * inv_w
        good = dt * dt + dd * dd + df * df + dw * dw <= 1
        if good.any():
            source = i[good]
            counts[source[0]:source[-1] + 1] += np.bincount(source - source[0], minlength=source[-1] - source[0] + 1)
            target_parts.append(j[good].astype(np.int32))
    core = counts >= minimum
    labels = np.zeros(times.size, dtype=np.int32)
    if not core.any():
        return labels
    ends = np.r_[0, np.cumsum(counts)]
    neighbors = np.concatenate(target_parts)
    cluster = 0
    for initial in np.flatnonzero(core):
        if labels[initial]:
            continue
        cluster += 1
        labels[initial] = cluster
        queue = [initial]
        for current in queue:
            adjacent = neighbors[ends[current]:ends[current + 1]]
            unseen = adjacent[labels[adjacent] == 0]
            labels[unseen] = cluster
            queue.extend(unseen[core[unseen]])
    return labels


def _partner_votes(src, dst, source_labels, groups, jitter_labels, src_pos, active, overlap,
                   totals, minimum, in_band, ref, guard):
    sec_grid = np.arange(max(src.sec.max(), dst.sec.max()) + 1)
    n_groups = groups.size
    tau = np.full((sec_grid.size, n_groups), np.nan)
    angles = np.full_like(tau, np.nan)
    tolerance = np.full_like(tau, np.nan)
    use_source = {}
    band = in_band[np.ix_(dst.local, groups)]
    for pos, (group, label) in enumerate(zip(groups, jitter_labels)):
        if not active[pos] or totals[group, src_pos] < minimum:
            continue
        indices = np.flatnonzero(source_labels == label)
        if indices.size < 20:
            continue
        _, pure, _, self_loose = _source_masks(src, indices, group, groups[overlap[pos]], src_pos, ref, totals, minimum)
        if np.count_nonzero(pure) < 10 or np.count_nonzero(self_loose) < 10:
            continue
        seeds = list(_motion_seeds(src, dst, indices[pure], guard, band[:, pos], 5.2, 0.30))
        verified = _verified_seeds(seeds, min(120, max(30, minimum)))
        if verified is None:
            continue
        tau[:, pos], angles[:, pos] = _seed_curves(dst, verified, sec_grid, 25, 25)
        widths = [np.diff(percentile(deltas, [25, 75]))[0] for deltas in verified[3]]
        iqr = max(0.012, np.nanmedian(widths))
        tolerance[:, pos] = min(0.16, max(0.08, 6 * iqr))
        use_source[pos] = indices[self_loose]

    votes = np.zeros((dst.rows.size, n_groups), dtype=np.int32)
    if not use_source:
        return votes
    for i, pos in enumerate(use_source):
        for rival in list(use_source)[i + 1:]:
            both = np.isfinite(tau[:, pos]) & np.isfinite(tau[:, rival])
            ceiling = np.maximum(0.04, 0.42 * np.abs(tau[both, pos] - tau[both, rival]))
            tolerance[both, pos] = np.minimum(tolerance[both, pos], ceiling)
            tolerance[both, rival] = np.minimum(tolerance[both, rival], ceiling)

    error = np.full_like(votes, np.inf, dtype=float)
    for pos, indices in use_source.items():
        tau_at = tau[dst.sec, pos]
        angle_at = angles[dst.sec, pos]
        target = np.flatnonzero(np.isfinite(tau_at) & band[:, pos]
                               & (~np.isfinite(angle_at) | (np.abs(ang_diff(dst.doa, angle_at)) <= 2.4 * dst.half_span)))
        expected = dst.ts[target] - tau_at[target]
        for i, j in _paired_rows(expected, src.ts[indices], 0.50, True):
            local, source = target[i], indices[j]
            good = (np.abs(dst.p1[local] - src.p1[source]) <= 5.2) & (np.abs(dst.p2[local] - src.p2[source]) <= 0.30)
            local, source = local[good], source[good]
            residual = np.abs((dst.ts[local] - src.ts[source]) - tau_at[local])
            np.minimum.at(error[:, pos], local, residual)

    best = np.argmin(error, axis=1)
    idx = np.arange(dst.rows.size)
    best_error = error[idx, best].copy()
    first_tol = tolerance[dst.sec, best]
    keep = np.isfinite(best_error) & np.isfinite(first_tol) & (best_error <= first_tol)
    error[idx, best] = np.inf
    next_best = np.argmin(error, axis=1)
    second_error = error[idx, next_best]
    second_tol = tolerance[dst.sec, next_best]
    second_tol = np.where(np.isfinite(second_tol), second_tol, first_tol)
    keep &= ~np.isfinite(second_error) | (second_error >= np.maximum(1.5 * second_tol, 2.5 * best_error))
    votes[idx[keep], best[keep]] = 1
    return votes
