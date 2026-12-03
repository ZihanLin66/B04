"""Match atomic CPI packets and resolve cross-station TDOA anchors."""

import numpy as np

from .cpi_models import ang_diff, interpolate, mode, nearest


def match_cpis(left, right, guard):
    right_cpis = right.cpis
    links = []
    pointer = 0
    for i, a in enumerate(left.cpis):
        while pointer < len(right_cpis) and right_cpis[pointer].t_end < a.t_start - guard - 100:
            pointer += 1
        best_j, best_lag, best_hits, second_hits = -1, np.nan, 0, 0
        for j in range(pointer, len(right_cpis)):
            b = right_cpis[j]
            if b.t_start > a.t_end + guard + 100:
                break
            if (abs(b.med_p1 - a.med_p1) <= 2.6 and abs(b.med_p2 - a.med_p2) <= 0.22 and a.mode == b.mode
                    and (a.mode == "jitter" or abs(a.t0 - b.t0) <= 0.05) and b.first.size >= 2):
                lag, hits = _copulse_peak(left.ts[a.ix], right.ts[b.ix], b.edges, b.first, guard)
                if hits > best_hits:
                    best_j, best_lag, best_hits, second_hits = j, lag, hits, best_hits
                elif hits > second_hits:
                    second_hits = hits
        if best_j >= 0:
            minimum = max(4, min(8, int(0.45 * min(a.n, right_cpis[best_j].n))))
            if best_hits >= minimum and best_hits >= second_hits + 2:
                links.append((i, best_j, best_lag, best_hits))
    chosen = {}
    for link in sorted(links, key=lambda row: -row[3]):
        chosen.setdefault(link[1], link)
    return sorted(chosen.values(), key=lambda row: row[0])


def _copulse_peak(a, b, edges, first, guard):
    n = a.size
    # These integer expressions round positive quarter fractions as MATLAB does.
    probes = sorted({0, (n + 1) // 2 - 1, n - 1, (n + 2) // 4 - 1, (3 * n + 2) // 4 - 1})
    differences = b - a[probes, None]
    lags = np.sort(differences[np.abs(differences) <= guard])
    if lags.size < 3:
        return np.nan, 0
    boundaries = np.flatnonzero(np.diff(lags) > 0.045) + 1
    edges_lag = np.empty(boundaries.size + 2, dtype=np.intp)
    edges_lag[0], edges_lag[-1] = 0, lags.size
    edges_lag[1:-1] = boundaries
    population = np.diff(edges_lag)
    best_lag, best_hits = np.nan, 0
    for rank in np.argsort(-population, kind="stable")[:3]:
        if population[rank] < 2:
            break
        start, stop = edges_lag[rank], edges_lag[rank + 1]
        middle, remainder = divmod(stop - start, 2)
        middle += start
        lag = lags[middle] if remainder else 0.5 * (lags[middle - 1] + lags[middle])
        query = a + lag
        residual = b[first[nearest(edges, query)]] - query
        hit = np.abs(residual) <= 0.032
        count = np.count_nonzero(hit)
        if count > best_hits:
            hit_residual = residual[hit]
            middle, remainder = divmod(count, 2)
            if remainder:
                peak = np.partition(hit_residual, middle)[middle]
            else:
                peak_pair = np.partition(hit_residual, (middle - 1, middle))[middle - 1:middle + 1]
                peak = 0.5 * (peak_pair[0] + peak_pair[1])
            best_hits, best_lag = count, lag + peak
    return best_lag, best_hits


def dominant_lag(values):
    if len(values) <= 2:
        return np.median(values)
    values = np.sort(values)
    end = 0
    best_count, best = 0, np.median(values)
    for start, value in enumerate(values):
        while end + 1 < values.size and values[end + 1] - value <= 0.14:
            end += 1
        count = end - start + 1
        if count > best_count:
            best_count, best = count, np.median(values[start:end + 1])
    return best


def _linked_cpi_statistics(station, cpi_ids, labels, family_positions, in_band, seconds=None):
    labels_by_cpi = np.empty(len(cpi_ids), dtype=np.uint16)
    shares = np.empty((len(cpi_ids), len(family_positions)))
    medians = np.empty(len(cpi_ids)) if seconds is not None else None
    local_labels = labels[station.rows]
    if seconds is not None:
        station_seconds = seconds[station.rows]
        sorted_seconds = not np.any(station_seconds[1:] < station_seconds[:-1])
    for start in range(0, len(cpi_ids), 8192):
        batch = [station.cpis[index].ix for index in cpi_ids[start:start + 8192]]
        end = start + len(batch)
        lengths = np.array([len(ix) for ix in batch], dtype=np.intp)
        offsets = np.r_[0, np.cumsum(lengths[:-1])]
        indices = np.concatenate(batch)
        packet_labels = local_labels[indices]
        selected = labels_by_cpi[start:end]
        selected[:] = np.minimum.reduceat(packet_labels, offsets)
        for i in np.flatnonzero(selected != np.maximum.reduceat(packet_labels, offsets)):
            selected[i] = mode(packet_labels[offsets[i]:offsets[i] + lengths[i]])
        scene_positions = station.scene_positions[indices]
        for column, group in enumerate(family_positions):
            shares[start:end, column] = np.add.reduceat(in_band[scene_positions, group], offsets) / lengths
        if medians is not None:
            if sorted_seconds:
                middle_left = station_seconds[indices[offsets + (lengths - 1) // 2]].astype(float)
                middle_right = station_seconds[indices[offsets + lengths // 2]].astype(float)
                medians[start:end] = (middle_left + middle_right) / 2
            else:
                medians[start:end] = [np.median(station_seconds[ix]) for ix in batch]
    return labels_by_cpi, shares, medians


def resolve_pair_anchors(links, left, right, labels, family_positions, family_labels, totals_left, totals_right,
                         minimum, in_band, ref_left, ref_right, seconds):
    left_anchor = np.zeros(len(left.cpis), dtype=np.uint16)
    right_anchor = np.zeros(len(right.cpis), dtype=np.uint16)
    if len(links) < 3:
        return left_anchor, right_anchor
    n_family = family_labels.size
    family_index = {label: i for i, label in enumerate(family_labels)}
    lag = np.array([info[2] for info in links])
    left_labs, left_share, t_mid = _linked_cpi_statistics(
        left, [link[0] for link in links], labels, family_positions, in_band, seconds)
    right_labs, right_share, _ = _linked_cpi_statistics(
        right, [link[1] for link in links], labels, family_positions, in_band)
    enough = (totals_left[family_positions] >= minimum) & (totals_right[family_positions] >= minimum)
    good = enough & (left_share >= 0.90) & (right_share >= 0.90)

    grid_len = max(1, int(t_mid.max()) + 1)
    tau = np.full((grid_len, n_family), np.nan)
    for f, label in enumerate(family_labels):
        seeds = (left_labs == label) & (right_labs == label) & good[:, f]
        if np.count_nonzero(seeds) < 6:
            seeds = ((left_labs == label) | (right_labs == label)) & good[:, f]
        if np.count_nonzero(seeds) < 5:
            continue
        seed_second, seed_lag = t_mid[seeds].astype(np.intp), lag[seeds]
        for b in np.unique(seed_second // 2) * 2:
            inside = seed_lag[(seed_second >= b) & (seed_second <= b + 1)]
            if inside.size >= 2:
                tau[b:b + 2, f] = dominant_lag(inside)
        column = tau[:, f]
        if np.count_nonzero(np.isfinite(column)) >= 3:
            smoothed = np.full(grid_len, np.nan)
            for idx in range(grid_len):
                win = column[max(0, idx - 2):idx + 3]
                win = win[np.isfinite(win)]
                if win.size:
                    smoothed[idx] = np.median(win)
            column[:] = smoothed
            active = np.flatnonzero(np.isfinite(column))
            if active.size >= 2:
                missing = np.flatnonzero(~np.isfinite(column))
                at = np.searchsorted(active, missing)
                distance = np.minimum(np.abs(missing - active[np.maximum(0, at - 1)]),
                                      np.abs(missing - active[np.minimum(active.size - 1, at)]))
                interp = interpolate(active, column[active], missing)
                fill = np.isfinite(interp) & (distance <= 8)
                column[missing[fill]] = interp[fill]

    for k, (i, j, _, _) in enumerate(links):
        a, b = left.cpis[i], right.cpis[j]
        sec, bin5 = int(t_mid[k]), min(ref_left.shape[0] - 1, int(t_mid[k] // 5))
        l1, l2 = left_labs[k], right_labs[k]
        f1, f2 = family_index.get(l1), family_index.get(l2)
        if l1 != l2 and f1 is not None and f2 is not None:
            g1, g2 = family_positions[f1], family_positions[f2]
            sep1 = abs(ang_diff(ref_left[bin5, g1], ref_left[bin5, g2])) / left.half_span
            sep2 = abs(ang_diff(ref_right[bin5, g1], ref_right[bin5, g2])) / right.half_span
            if totals_left[g2] < minimum <= totals_left[g1]:
                sep1 = np.inf
            if totals_right[g1] < minimum <= totals_right[g2]:
                sep2 = np.inf
            if sep1 >= 1.75 and (not np.isfinite(sep2) or sep2 < 1.75):
                value = ref_right[bin5, g1]
                if (totals_right[g1] >= minimum and right_share[k, f1] >= 0.90
                        and (not np.isfinite(value) or abs(ang_diff(b.trim_doa, value)) <= 2.4 * right.half_span)):
                    left_anchor[i], right_anchor[j] = l1, l1
                    continue
            elif sep2 >= 1.75 and (not np.isfinite(sep1) or sep1 < 1.75):
                value = ref_left[bin5, g2]
                if (totals_left[g2] >= minimum and left_share[k, f2] >= 0.90
                        and (not np.isfinite(value) or abs(ang_diff(a.trim_doa, value)) <= 2.4 * left.half_span)):
                    left_anchor[i], right_anchor[j] = l2, l2
                    continue

        errors_left = np.abs(ang_diff(a.trim_doa, ref_left[bin5, family_positions]))
        errors_right = np.abs(ang_diff(b.trim_doa, ref_right[bin5, family_positions]))
        available = good[k] & np.isfinite(tau[sec])
        available &= (~np.isfinite(errors_left) | (errors_left <= 2.6 * left.half_span))
        available &= (~np.isfinite(errors_right) | (errors_right <= 2.6 * right.half_span))
        errors = np.where(available, np.abs(lag[k] - tau[sec]), np.inf)
        candidates = np.argsort(errors, kind="stable")
        best = errors[candidates[0]]
        if best <= 0.30 and (n_family == 1 or errors[candidates[1]] >= max(0.35, 3 * best)):
            chosen = family_labels[candidates[0]]
            if l1 != l2 or chosen == l1 or (f1 is not None and np.isfinite(errors[f1]) and errors[f1] >= max(0.45, 3.5 * best)):
                left_anchor[i], right_anchor[j] = chosen, chosen
    return left_anchor, right_anchor
