"""Per-cluster frequency, pulse-width, bearing, and PRI profiles."""

from dataclasses import dataclass, field

import numpy as np

from .adaptive import _round_matlab as round_matlab
from .stage3 import _sincosd


def ang_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def circ_pivot(angles):
    sine, cosine = _sincosd(angles)
    return np.rad2deg(np.arctan2(sine.sum(), cosine.sum()))


def circ_trim_mean(angles):
    if not len(angles):
        return np.nan
    pivot = circ_pivot(angles)
    offset = np.sort(ang_diff(angles, pivot))
    if offset.size >= 8:
        trim = max(1, int(0.08 * offset.size))
        sub = offset[trim:-trim]
        estimate = 0.5 * np.mean(sub) + 0.25 * (sub[0] + sub[-1])
    else:
        estimate = np.median(offset)
    return (pivot + estimate) % 360.0


def percentile(values, perc):
    return np.nanpercentile(values, perc, method="hazen")


def mode(values):
    unique, counts = np.unique(values, return_counts=True)
    return unique[np.argmax(counts)]


def mid_edges(unique_times):
    return np.r_[-np.inf, unique_times[:-1] + 0.5 * np.diff(unique_times), np.inf]


def nearest(edges, values):
    return np.searchsorted(edges, values, side="right") - 1


def interpolate(x, values, query, extrapolate=False):
    if len(x) < 2:
        return np.full_like(query, values[0], dtype=float)
    left = np.clip(np.searchsorted(x, query, side="right") - 1, 0, len(x) - 2)
    slope = (values[left + 1] - values[left]) / (x[left + 1] - x[left])
    result = values[left] + (query - x[left]) * slope
    if not extrapolate:
        result[(query < x[0]) | (query > x[-1])] = np.nan
    return result


@dataclass
class PriModel:
    mode: str = "unknown"
    learned: bool = False
    fund_pris: np.ndarray = field(default_factory=lambda: np.empty(0))
    pri_shares: np.ndarray = field(default_factory=lambda: np.empty(0))
    p_min: float = np.nan
    p_max: float = np.nan


def ds_share(model, fundamental):
    ix = np.flatnonzero(np.abs(model.fund_pris - fundamental) <= 0.035)
    return model.pri_shares[ix[0]] if ix.size else 0.0


def step_harmonic(model, dt, max_harmonic, tolerance=0.04):
    if model.learned and dt > 0:
        for harmonic in range(1, max_harmonic + 1):
            if model.mode == "ds":
                if np.any(np.abs(dt - harmonic * model.fund_pris) <= tolerance * harmonic):
                    return harmonic
            elif harmonic * model.p_min <= dt <= harmonic * model.p_max:
                return harmonic
    return 0


def learn_cluster_bands(a, scene_rows, coarse, labels, groups):
    scene_labels = labels[scene_rows]
    p1 = a["param1"][scene_rows].astype(float)
    p2 = a["param2"][scene_rows].astype(float)
    families = np.empty(groups.size, dtype=np.uint16)
    in_band = np.zeros((scene_rows.size, groups.size), dtype=bool)
    for pos, group in enumerate(groups):
        take = scene_labels == group
        families[pos] = mode(coarse[scene_rows[take]])
        p1_low, p1_high = percentile(p1[take], [0.5, 99.5])
        p2_low, p2_high = percentile(p2[take], [0.5, 99.5])
        p2_modes, counts = np.unique(round_matlab(p2[take] * 10) / 10, return_counts=True)
        supported = p2_modes[counts >= 0.015 * np.count_nonzero(take)]
        ok2 = (p2 >= p2_low - 0.12) & (p2 <= p2_high + 0.12)
        if supported.size:
            ok_mode = np.zeros_like(ok2)
            for value in supported:
                ok_mode |= np.abs(p2 - value) <= 0.125
            ok2 &= ok_mode
        in_band[:, pos] = (p1 >= p1_low - 0.8) & (p1 <= p1_high + 0.8) & ok2
    return families, in_band


def learn_pri_models(a, scene_rows, labels, groups, sites, *, station_time_order=None):
    if station_time_order is None:
        station = a["platform_id"][scene_rows]
        station_time_order = []
        for site in sites:
            raw = scene_rows[station == site]
            order = np.argsort(a["toa_us"][raw], kind="stable")
            station_time_order.append(raw[order])
    labels_by_station = [labels[raw] for raw in station_time_order]
    out = []
    for group in groups:
        same_parts, equal_parts, all_parts = [], [], []
        for station_rows, station_labels in zip(station_time_order, labels_by_station):
            rows = station_rows[station_labels == group]
            if rows.size < 10:
                continue
            dt = np.diff(a["toa_us"][rows])
            within = (dt > 12) & (dt <= 5000)
            all_parts.append(dt[within])
            same = (within & (np.abs(np.diff(a["param1"][rows].astype(float))) <= 5.2)
                    & (np.abs(np.diff(a["param2"][rows].astype(float))) <= 0.30))
            same_parts.append(dt[same])
            adjacent = same[:-1] & same[1:] & (np.abs(np.diff(dt)) <= 0.035)
            equal_parts.append(dt[np.r_[adjacent, False] | np.r_[False, adjacent]])
        same_dt = np.concatenate(same_parts) if same_parts else np.empty(0)
        dt = same_dt if same_dt.size >= 40 else (np.concatenate(all_parts) if all_parts else np.empty(0))
        if dt.size < 20:
            out.append(PriModel())
            continue
        half_grid = round_matlab(dt * 2) / 2
        if np.mean(np.abs(dt - half_grid) <= 0.022) >= 0.45:
            consecutive = np.concatenate(equal_parts)
            out.append(_discrete_model(consecutive if consecutive.size >= 20 else dt))
        else:
            out.append(_jitter_model(dt))
    return out


def _discrete_model(dt):
    half_grid = round_matlab(dt * 2) / 2
    candidate, count = np.unique(half_grid[np.abs(dt - half_grid) <= 0.022], return_counts=True)
    keep = (candidate >= 25) & (candidate <= 2500) & (count >= max(8, round_matlab(0.005 * dt.size)))
    candidate, count = candidate[keep], count[keep]
    harmonic = np.zeros(candidate.size, dtype=bool)
    for i, pri in enumerate(candidate):
        for factor in (2, 3):
            favored = np.flatnonzero(np.abs(candidate - pri / factor) <= 0.025)
            if favored.size and count[favored[0]] >= 2.8 * count[i]:
                count[favored[0]] += count[i]
                harmonic[i] = True
                break
    pri, weights = candidate[~harmonic], count[~harmonic]
    shares = weights / dt.size
    major = shares >= 0.015
    if not major.any() and weights.size:
        major[np.argmax(weights)] = True
    pri, shares = pri[major], shares[major]
    if pri.size:
        return PriModel("ds", True, pri, shares, pri.min() - 0.5, pri.max() + 0.5)
    return PriModel(mode="ds")


def _jitter_model(dt):
    edges = np.arange(20.0, 5001, 10.0)
    counts = np.histogram(dt, edges)[0]
    peak = np.argmax(counts)
    if counts[peak] >= 10:
        lo = hi = peak
        while lo > 0 and counts[lo - 1] >= 0.15 * counts[peak]:
            lo -= 1
        while hi + 1 < counts.size and counts[hi + 1] >= 0.15 * counts[peak]:
            hi += 1
        inside = dt[(dt >= edges[lo] - 12) & (dt <= edges[hi + 1] + 12)]
        if inside.size >= 20:
            low, high = percentile(inside, [1.5, 98.5])
            minimum = max(20, low - 1.2)
            return PriModel("jitter", True, p_min=minimum, p_max=max(minimum + 5, high + 1.2))
    low, high = percentile(dt, [10, 85])
    minimum = max(20, low - 2)
    return PriModel("jitter", True, p_min=minimum, p_max=max(minimum + 5, high + 2))


def reference_bearings(a, scene_rows, local_labels, groups, sites, seconds, max_second):
    bins = max_second // 5 + 1
    ref = np.full((bins, len(groups), len(sites)), np.nan)
    counts = np.zeros(ref.shape, dtype=np.intp)
    rows_station = a["platform_id"][scene_rows]
    bins_at = seconds[scene_rows] // 5
    for s, site in enumerate(sites):
        at_site = rows_station == site
        for g, group in enumerate(groups):
            selected = np.flatnonzero(at_site & (local_labels == group))
            if not selected.size:
                continue
            selected = selected[np.argsort(bins_at[selected], kind="stable")]
            bin_ids, starts, mass = np.unique(bins_at[selected], return_index=True, return_counts=True)
            counts[bin_ids, g, s] = mass
            for idx in np.flatnonzero(mass >= 5):
                raw = scene_rows[selected[starts[idx]:starts[idx] + mass[idx]]]
                ref[bin_ids[idx], g, s] = circ_trim_mean(a["doa_deg"][raw].astype(float))
            series = ref[:, g, s]
            valid = np.flatnonzero(np.isfinite(series))
            if valid.size == 1:
                series[:] = series[valid[0]]
            elif valid.size >= 2:
                missing = np.flatnonzero(~np.isfinite(series))
                right = np.searchsorted(valid, missing)
                near = np.minimum(np.abs(missing - valid[np.maximum(0, right - 1)]),
                                  np.abs(missing - valid[np.minimum(valid.size - 1, right)]))
                fill = missing[near <= 8]
                series[fill] = np.rad2deg(interpolate(valid, np.unwrap(np.deg2rad(series[valid])), fill, True)) % 360
    return ref, counts
