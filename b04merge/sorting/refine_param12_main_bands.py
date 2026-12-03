"""99 percent parameter-band and bearing correction."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import convolve

from .param12_geometry import smooth_and_triangulated, station_geometry
from .rhythm_review import _round_matlab
from .split_dtoa_streams import calibrate_station_doa_halfspan
from .stage2 import _circular_delta


SUMMARY = ('scenario_id coarse_id cluster_a param1_mode param1_channel_count param1_min_99 param1_max_99 '
           'param2_min_99 param2_max_99 param2_modes_us pulses_before core_fit_pulses outside_99_band '
           'reassigned_out reassigned_in pulses_after').split()
LEDGER = ('scenario_id coarse_id micro_id platform_id start_sec end_sec pulse_count param1_median '
          'param2_median dtoa_regime pri_median_us before_a after_a temp_scaffold_b_discarded '
          'action_reason family_trigger').split()


@dataclass
class Band:
    low: float
    high: float
    continuous: bool
    channels: np.ndarray
    width_modes: np.ndarray


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def learn_main_band(p1, p2):
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    n = len(p1)
    sorted_rf = np.sort(p1)
    k = max(1, int(np.ceil(0.99 * n)))
    start = np.argmin(sorted_rf[k - 1:] - sorted_rf[:n - k + 1])
    raw_lo, raw_hi = sorted_rf[[start, start + k - 1]]
    edges = np.arange(np.floor(raw_lo), np.ceil(raw_hi) + 2)
    hist = np.histogram(p1, edges)[0]
    large = len(hist)
    continuous = (large >= 15 and (np.count_nonzero(hist >= max(2, 0.0005 * n)) > 0.75 * large
                  or (large >= 80 and np.count_nonzero(hist >= max(1, 0.0003 * n)) > 0.55 * large)))
    if continuous:
        high = hist[hist >= max(2, 0.001 * n)]
        density = np.median(high) if high.size else max(1, np.median(hist))
        core = hist >= 0.20 * density
        runs = _runs(convolve(core.astype(int), np.ones(3, dtype=int), mode='same') > 0)
        lo, hi = edges[0], edges[-1]
        if len(runs):
            mass = np.array([hist[a:b].sum() / n for a, b in runs])
            keep = np.flatnonzero(mass >= 0.05)
            if not keep.size:
                keep = np.asarray([mass.argmax()])
            a, b = runs[keep[0]]
            lo = edges[a + np.flatnonzero(core[a:b])[0]]
            a, b = runs[keep[-1]]
            hi = edges[a + np.flatnonzero(core[a:b])[-1] + 1]
        outer_lo, outer_hi = lo, hi
        for step in range(1, 4):
            if np.count_nonzero((p1 >= lo - step) & (p1 < lo - step + 1)) < 0.015 * density:
                break
            outer_lo = lo - step
        for step in range(1, 4):
            if np.count_nonzero((p1 >= hi + step - 1) & (p1 <= hi + step)) < 0.015 * density:
                break
            outer_hi = hi + step
        fit = p1[(p1 >= outer_lo - 0.1) & (p1 <= outer_hi + 0.1)]
        lo, hi = (fit.min() - 0.05, fit.max() + 0.05) if fit.size >= 0.96 * n else (raw_lo - 0.55, raw_hi + 0.55)
        channels = np.empty((0, 2))
    else:
        grid = np.arange(np.floor(p1.min()) - 1, np.ceil(p1.max()) + 1.5, 0.5)
        occupied = np.histogram(p1, grid)[0] >= max(3, 0.0005 * n)
        closed = occupied.copy()
        closed[1:-1] |= occupied[:-2] & occupied[2:]
        bounds = _runs(closed)
        if not len(bounds):
            channels = np.array([[raw_lo - 0.55, raw_hi + 0.55]])
        else:
            channels = grid[bounds] + [-0.55, 0.55]
            mass = np.array([np.count_nonzero((p1 >= a) & (p1 <= b)) for a, b in channels])
            order = np.argsort(-mass, kind='stable')
            sorted_mass = mass[order]
            keep = order[(np.cumsum(sorted_mass) - sorted_mass < 0.99 * n)
                         & (sorted_mass >= 0.15 * np.median(sorted_mass[:3]))]
            channels = channels[np.sort(keep) if keep.size else order[:1]]
        lo, hi = channels[:, 0].min(), channels[:, 1].max()

    width = _round_matlab(p2 * 10).astype(int)
    grid = np.arange(width.min(), width.max() + 1)
    mass = np.bincount(width - grid[0], minlength=len(grid))
    order = np.argsort(-mass, kind='stable')
    sorted_mass = mass[order]
    keep = np.zeros(len(mass), dtype=bool)
    keep[order[(np.cumsum(sorted_mass) - sorted_mass < 0.99 * n) & (sorted_mass >= 0.005 * n)]] = True
    if not keep.any():
        keep[order[0]] = True
    for i, count in enumerate(mass):
        peak = count >= 0.015 * n and (i == 0 or count >= mass[i - 1]) and (i == len(mass) - 1 or count >= mass[i + 1])
        if peak and keep[i]:
            if i and mass[i - 1] >= 0.20 * count:
                keep[i - 1] = True
            if i + 1 < len(mass) and mass[i + 1] >= 0.20 * count:
                keep[i + 1] = True
    kept = grid[keep]
    while np.ptp(kept) > 12 and len(kept) > 3:
        low_side, high_side = grid <= kept[0] + 2, grid >= kept[-1] - 2
        left, right = mass[keep & low_side].sum() / n, mass[keep & high_side].sum() / n
        if min(left, right) >= 0.035:
            break
        keep[low_side if left < right else high_side] = False
        kept = grid[keep]
    return Band(lo, hi, continuous, channels, kept)


def _error(left, right):
    return abs(_circular_delta(left - right))


def _fit(a, rows, labels, ids, sites, sec, halfspan, reference, coarse):
    counts, core_counts, families, bands = [], [], [], []
    scene_labels = labels[rows]
    for g, target in enumerate(ids):
        rr = rows[scene_labels == target]
        st = np.searchsorted(sites, a['platform_id'][rr])
        err = _error(a['doa_deg'][rr].astype(float), reference[sec[rr], g, st])
        good = err <= 1.15 * halfspan[st]
        fit = rr[good] if good.sum() >= 0.45 * len(rr) else rr
        bands.append(learn_main_band(a['param1'][fit], a['param2'][fit]))
        counts.append(len(rr))
        core_counts.append(len(fit))
        families.append(np.bincount(coarse[rr]).argmax() if coarse is not None else 0)
    return bands, counts, core_counts, families


def _membership(p1, p2, bands):
    result = np.empty((len(p1), len(bands)), dtype=bool, order='F')
    for g, band in enumerate(bands):
        rf = np.zeros(len(p1), dtype=bool)
        for lo, hi in ([(band.low, band.high)] if band.continuous else band.channels):
            rf |= (p1 >= lo) & (p1 <= hi)
        result[:, g] = rf & np.isin(p2, band.width_modes)
    return result


def _compact_width_bins(rounded):
    """Store integral pulse-width bins compactly when representable."""
    bounds = np.iinfo(np.int32)
    if rounded.min(initial=0) >= bounds.min and rounded.max(initial=0) <= bounds.max:
        return rounded.astype(np.int32)
    return rounded


def _tie(a, pulse, station, order, position, in_band, labels, ids, candidates, default):
    rows = order[station]
    at = position[pulse]
    if at < 0 or len(rows) < 3:
        return default
    neighbors = rows[max(0, at - 25):at + 26]
    neighbors = neighbors[(neighbors != pulse) & in_band[neighbors]]
    time = a['toa_us'][neighbors] - a['toa_us'][pulse]
    keep = abs(time) <= 15000
    time, neighbors = time[keep], neighbors[keep]
    best = -1
    for g in candidates:
        dt = time[labels[neighbors] == ids[g]]
        if not dt.size:
            continue
        score = np.sum(1 / (1 + (np.sort(abs(dt)) / 500) ** 2))
        neg, pos = -dt[dt < 0], dt[dt > 0]
        if neg.size and pos.size and np.min(abs(neg[:, None] - pos)) <= 0.025:
            score += 10
        if score > best:
            best, default = score, g
    return default


def _add_ledger(ledger, a, scene, coarse, regime, moved, before, after, reason):
    if not len(moved):
        return
    names = ['coarse_id', 'platform_id', 'before_a', 'after_a']
    groups = pd.DataFrame(dict(coarse_id=coarse[moved] if coarse is not None else 1,
                               platform_id=a['platform_id'][moved], before_a=before, after_a=after))
    for (family, platform, fr, to), local in groups.groupby(names).indices.items():
        ix = moved[local]
        sec = np.floor(a['toa_us'][ix] / 1e6)
        reg = np.bincount(regime[ix]).argmax() if regime is not None and len(regime) else 0
        ledger.append((scene, family, 0, platform, int(sec.min()), int(sec.max()), len(ix),
                       np.median(a['param1'][ix].astype(float)), np.median(a['param2'][ix].astype(float)),
                       reg, np.nan, fr, to, 0, reason, 'param12_and_station_doa_post_correction'))


def _out_of_band(a, rows, labels, ids, st, sec, h, reference, smooth, triangulated, counts,
                 bands, in_band, p1, order, position):
    n = len(ids)
    own = np.searchsorted(ids, labels[rows])
    own_in = in_band[np.arange(len(rows)), own]
    local = np.flatnonzero(~own_in)
    global_in = np.zeros(len(labels), dtype=bool)
    global_in[rows[own_in]] = True
    outliers = np.bincount(own[local], minlength=n)
    if not local.size:
        return outliers, local, own[local], own[local]
    g = own[local]
    pulse, s, t = rows[local], st[local], sec[rows[local]]
    rf_dist = np.maximum(0, np.maximum(np.array([x.low for x in bands])[g] - p1[local],
                                      p1[local] - np.array([x.high for x in bands])[g]))
    total = counts.sum(axis=0)
    neighbor = convolve(counts, np.ones((51, 1, 1), dtype=int), mode='same')
    errors = _error(a['doa_deg'][pulse].astype(float)[:, None], reference[t, :, s])
    active = (neighbor[t, :, s] >= 5) | ((total.T[s] >= 50) & np.isfinite(smooth[t, :, s]))
    cands = in_band[local].copy()
    cands[np.arange(len(local)), g] = False
    chosen = g.copy()
    for k in np.flatnonzero(cands.any(axis=1)):
        options = np.flatnonzero(cands[k])
        nearby = options[active[k, options]]
        gate = h[s[k]] * (1.32 + 0.40 * (rf_dist[k] > 12))
        cost = errors[k]
        best_cost = np.inf
        if nearby.size:
            finite = np.where(np.isfinite(cost[nearby]), cost[nearby], np.inf)
            best_at = finite.argmin()
            best, best_cost = nearby[best_at], finite[best_at]
            if best_cost <= gate:
                close = nearby[finite <= min(gate, best_cost + 0.35 * h[s[k]])]
                chosen[k] = _tie(a, pulse[k], s[k], order, position, global_in, labels, ids, close, best) if close.size >= 2 else best
                continue
            if nearby.size == 1 and not np.isfinite(best_cost) and total[best, s[k]] >= 20:
                other = cost[np.arange(n) != best]
                if np.all(~np.isfinite(other) | (other > 2.5 * h[s[k]])):
                    chosen[k] = best
                    continue
        if rf_dist[k] > 8 and (not nearby.size or best_cost > gate + 0.6 * h[s[k]]):
            tri = options[triangulated[t[k], options, s[k]]]
            if tri.size:
                best = tri[np.where(np.isfinite(cost[tri]), cost[tri], np.inf).argmin()]
                if cost[best] <= 0.98 * h[s[k]]:
                    chosen[k] = best
            elif options.size == 1 and not np.isfinite(cost[options[0]]) and total[options[0], s[k]] >= 20:
                chosen[k] = options[0]
    moved = chosen != g
    return outliers, pulse[moved], g[moved], chosen[moved]


def _fragment_track(active, smooth, raw):
    valid = np.flatnonzero(active & np.isfinite(smooth))
    if valid.size:
        return valid, smooth[valid]
    valid = np.flatnonzero(active & np.isfinite(raw))
    if valid.size > 2:
        segment = np.r_[0, np.cumsum(np.diff(valid) > 12)]
        valid = valid[segment == np.bincount(segment).argmax()]
    return valid, raw[valid]


def _coalesce(rows, labels, ids, bands, raw, smooth, counts, halfspan):
    target = ids.copy()
    moved, old, new = [], [], []
    active = np.bincount(labels[rows], minlength=int(ids[-1]) + 1)[ids] > 0
    for i, j in combinations([g for g, band in enumerate(bands) if band.continuous], 2):
        if not (active[i] and active[j]):
            continue
        left, right = bands[i], bands[j]
        overlap = max(0, min(left.high, right.high) - max(left.low, right.low))
        extent = max(left.high, right.high) - min(left.low, right.low)
        if overlap / max(extent, 1e-6) < 0.78:
            continue
        if not (np.isin(left.width_modes, right.width_modes).all() or np.isin(right.width_modes, left.width_modes).all()):
            continue
        a, b = counts[:, i] >= 15, counts[:, j] >= 15
        shortest = min(a.sum(), b.sum())
        if shortest == 0 or (a & b).sum() >= 0.25 * shortest:
            continue
        conflict = False
        for s, h in enumerate(halfspan):
            ts, az = _fragment_track(a[:, s], smooth[:, i, s], raw[:, i, s])
            tp, bz = _fragment_track(b[:, s], smooth[:, j, s], raw[:, j, s])
            if not ts.size or not tp.size:
                continue
            shared, li, ri = np.intersect1d(ts, tp, return_indices=True)
            if shared.size:
                conflict = np.median(_error(az[li], bz[ri])) > 1.15 * h
            else:
                times = np.r_[ts, tp]
                order = np.argsort(times, kind='stable')
                switch = np.diff(order < len(ts))
                dt = np.diff(times[order])[switch]
                da = abs(_circular_delta(np.diff(np.r_[az, bz][order])[switch]))
                conflict = np.any(da > np.minimum(3.8 * h, 1.35 * h + 0.08 * np.maximum(1, dt)))
            if conflict:
                break
        if not conflict:
            ix = rows[labels[rows] == ids[j]]
            labels[ix] = ids[i]
            target[target == ids[j]] = ids[i]
            active[j] = False
            moved.append(ix)
            old.append(np.full(len(ix), ids[j]))
            new.append(np.full(len(ix), ids[i]))
    if not moved:
        return None
    active = np.unique(labels[rows])
    labels[rows] = np.searchsorted(active, labels[rows]) + 1
    return np.searchsorted(active, target), np.concatenate(moved), np.concatenate(old), np.searchsorted(active, np.concatenate(new)) + 1


def _inband_doa(a, rows, labels, ids, st, sec, halfspan, reference, raw, counts, presence,
                empirical, in_band, p1, p2, bands, order, position):
    own = np.searchsorted(ids, labels[rows])
    time = sec[rows]
    site_h = halfspan[st]
    ref, observed, nobs = reference[time, own, st], raw[time, own, st], counts[time, own, st]
    use_raw = (nobs >= 160) & (_error(observed, ref) <= 0.40 * site_h)
    ref[use_raw] = observed[use_raw]
    own_h = empirical[own, st]
    err = _error(a['doa_deg'][rows].astype(float), ref)
    local = np.flatnonzero(err > own_h + 0.14 * site_h)
    zero = np.empty(0, dtype=np.intp)
    if not local.size:
        return zero, zero, zero
    t, g, s = time[local], own[local], st[local]
    x, hs, ho = err[local], site_h[local], own_h[local]
    ang = a['doa_deg'][rows[local]].astype(float)
    low, hi = np.maximum(0, t - 2), np.minimum(len(reference) - 1, t + 2)
    rate = _error(reference[hi, g, s], reference[low, g, s]) / np.maximum(1, hi-low)
    ref_c, raw_c, cnt_c = reference[t, :, s], raw[t, :, s], counts[t, :, s]
    use_raw = (cnt_c >= 160) & (_error(raw_c, ref_c) <= 0.40 * hs[:, None])
    ref_c[use_raw] = raw_c[use_raw]
    cost = _error(ang[:, None], ref_c)
    wide = np.column_stack([(p1[local] >= band.low - 6.5) & (p1[local] <= band.high + 6.5)
                            & (p2[local] >= band.width_modes[0] - 1) & (p2[local] <= band.width_modes[-1] + 1)
                            for band in bands])
    gross, far = x >= 4 * hs, x >= 3.5 * ho
    cand = ((in_band[local] | (wide & (gross | far)[:, None])) & (presence[t, :, s] | gross[:, None]))
    cand[np.arange(len(local)), g] = False
    cost[~cand | ~np.isfinite(cost)] = np.inf
    sorted_idx = np.argsort(cost, axis=1, kind='stable')
    best = sorted_idx[:, 0]
    idx = np.arange(len(local))
    best_err = cost[idx, best].copy()
    runner = cost[idx, sorted_idx[:, 1]] if len(ids) > 1 else np.full(len(local), np.inf)
    hd = empirical[best, s].copy()
    gate = hd + (0.14 + 0.35 * gross) * hs
    ties = (best_err <= gate) & (runner < best_err + 0.50 * hs) & (x >= 1.65 * ho)
    if ties.any():
        global_in = np.zeros(len(labels), dtype=bool)
        global_in[rows] = in_band[np.arange(len(rows)), own]
        for k in np.flatnonzero(ties):
            close = np.flatnonzero(cost[k] <= min(gate[k], best_err[k] + 0.40 * hs[k]))
            if close.size >= 2:
                best[k] = _tie(a, rows[local[k]], s[k], order, position, global_in, labels, ids, close, best[k])
                best_err[k], hd[k] = cost[k, best[k]], empirical[best[k], s[k]]
                gate[k] = hd[k] + (0.14 + 0.35 * gross[k]) * hs[k]
    sep = _error(ref[local], ref_c[idx, best])
    disjoint = ((rate <= 0.25 * hs) & (sep >= ho + hd + 0.20 * hs)
                & (best_err <= gate) & (x >= best_err + 0.32 * hs))
    separated = ((sep >= 2.25 * hs) & (best_err <= gate) & (x >= best_err + 0.85 * hs + 0.60)
                 & ((runner >= best_err + 0.50 * hs) | (x >= 1.85 * ho) | gross))
    proposed = np.flatnonzero(disjoint | separated)
    if not proposed.size:
        return zero, zero, zero
    counts_max = np.zeros(len(proposed))
    median_max = counts_max.copy()
    for shift in (1, 4):
        key = np.column_stack((s[proposed], g[proposed], best[proposed], (t[proposed] + shift) // 6))
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        med = pd.Series(x[proposed]).groupby(inv).median().to_numpy()
        counts_max = np.maximum(counts_max, cnt[inv])
        median_max = np.maximum(median_max, med[inv])
    yp = x[proposed]
    hp = hs[proposed]
    keep = disjoint[proposed] & ((yp >= ho[proposed] + 0.28 * hp) | (counts_max >= 2))
    keep |= ((counts_max >= 6) & (median_max >= 1.45 * hp)) | ((counts_max >= 3) & (yp >= 2.2 * hp)) | (yp >= 4 * hp)
    accepted = proposed[keep]
    return rows[local[accepted]], g[accepted], best[accepted]


def refine_param12_main_bands(a, coarse, labels_in, pulse_regime, options=None):
    labels = np.asarray(labels_in, dtype=np.uint16).copy()
    seconds = np.floor(a['toa_us'] / 1e6).astype(np.int32)
    scenes, platforms = a['scenarioCode'], a.get('platform_id')
    ledger, summary = [], []
    if coarse is not None and not len(coarse):
        coarse = None
    for scene in np.unique(scenes[labels > 0]):
        rows = np.flatnonzero((scenes == scene) & (labels > 0))
        ids = np.unique(labels[rows])
        if len(ids) < 2:
            continue
        name = a['scenarios'][scene - 1]
        max_sec = max(0, seconds[rows].max())
        sites, st = np.unique(platforms[rows], return_inverse=True)
        xy, order, position = station_geometry(a, rows, seconds, sites, max_sec)
        h = calibrate_station_doa_halfspan(a, rows, labels, sites, options)
        reference, smooth, tri, raw, counts, presence, empirical = smooth_and_triangulated(
            a, rows, labels, ids, sites, h, xy, seconds, max_sec)
        bands, before, core, families = _fit(a, rows, labels, ids, sites, seconds, h, reference, coarse)
        p1 = a['param1'][rows].astype(float)
        p2 = _compact_width_bins(_round_matlab(a['param2'][rows].astype(float) * 10))
        in_band = _membership(p1, p2, bands)
        outside, moved, fr, to = _out_of_band(a, rows, labels, ids, st, seconds, h, reference, smooth, tri,
                                               counts, bands, in_band, p1, order, position)
        labels[moved] = ids[to]
        _add_ledger(ledger, a, name, coarse, pulse_regime, moved, ids[fr], ids[to], 'param12_99pct_band_reassignment')
        out, into = np.bincount(fr, minlength=len(ids)), np.bincount(to, minlength=len(ids))
        merge = _coalesce(rows, labels, ids, bands, raw, smooth, counts, h)
        if merge is not None:
            mapping, moved, fr, to = merge
            _add_ledger(ledger, a, name, coarse, pulse_regime, moved, fr, to, 'coalesced_interleaved_agile_fragment')
            ids = np.unique(labels[rows])
            outside, out, into = (np.bincount(mapping, weights=vals, minlength=len(ids)).astype(int)
                                  for vals in (outside, out, into))
            reference, smooth, tri, raw, counts, presence, empirical = smooth_and_triangulated(
                a, rows, labels, ids, sites, h, xy, seconds, max_sec)
            bands, before, core, families = _fit(a, rows, labels, ids, sites, seconds, h, reference, coarse)
            in_band = _membership(p1, p2, bands)
        moved, fr, to = _inband_doa(a, rows, labels, ids, st, seconds, h, reference, raw, counts, presence,
                                   empirical, in_band, p1, p2, bands, order, position)
        labels[moved] = ids[to]
        _add_ledger(ledger, a, name, coarse, pulse_regime, moved, ids[fr], ids[to], 'single_station_doa_outlier_reassignment')
        out += np.bincount(fr, minlength=len(ids))
        into += np.bincount(to, minlength=len(ids))
        after = np.bincount(np.searchsorted(ids, labels[rows]), minlength=len(ids))
        for g, band in enumerate(bands):
            modes = [f'{m / 10:.2g}' for m in band.width_modes]
            mode_text = modes[0] if len(modes) == 1 else '[' + ' '.join(modes) + ']'
            summary.append((name, families[g], ids[g], 'continuous_box' if band.continuous else 'discrete_channels',
                            1 if band.continuous else len(band.channels), band.low, band.high,
                            (band.width_modes[0] - 0.5) / 10, (band.width_modes[-1] + 0.5) / 10, mode_text,
                            before[g], core[g], outside[g], out[g], into[g], after[g]))
    return labels, pd.DataFrame(summary, columns=SUMMARY), pd.DataFrame(ledger, columns=LEDGER)
