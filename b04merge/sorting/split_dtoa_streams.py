"""DTOA regime classification and micro-segment splitting for Step 4."""

import numpy as np
import pandas as pd

from .stage2 import _circular_delta, _circular_kde_split
from .stage3 import _sincosd, wgs84_ecef


_DEFAULTS = {
    "airborneHeightM": 100.0,
    "lightSpeedMps": 299792458.0,
    "tdoaExtraGuardUs": 8.0,
    "tdoaPairParam1Tol": 1.5,
    "tdoaPairParam2Tol": 0.25,
}

_META_TYPES = {
    "micro_id": "uint32",
    "scenario_code": "uint8",
    "coarse_id": "uint16",
    "platform_id": "int32",
    "orig_a": "uint32",
    "s2_band_id": "uint32",
    "s5_sub_id": "uint32",
    "pulse_count": "int32",
    "start_sec": "int32",
    "end_sec": "int32",
    "active_secs": "int32",
    "param1_median": "float64",
    "param2_median": "float64",
    "doa_center_deg": "float64",
    "doa_width90_deg": "float64",
    "dtoa_regime": "uint8",
    "pri_median_us": "float64",
}


def _angular_offsets(angles):
    sines, cosines = _sincosd(angles)
    pivot = np.rad2deg(np.arctan2(sines.sum(), cosines.sum()))
    return pivot, _circular_delta(angles - pivot)


def _angular_summary(angles):
    pivot, offsets = _angular_offsets(angles)
    low, middle, high = np.percentile(offsets, (5, 50, 95), method="hazen")
    return (pivot + middle) % 360.0, high - low


def _group_edges(keys):
    return np.r_[0, np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1, len(keys)]


def calibrate_station_doa_halfspan(a, rows, group_labels, sites, options=None):
    """Estimate the angular half-span from group windows on each station."""
    height = (options or {}).get("airborneHeightM", 100.0)
    if height is None:
        height = 100.0
    estimates = np.full(len(sites), 2.0)
    if not len(rows):
        return estimates

    seconds = np.floor(a["toa_us"][rows] / 1e6)
    groups = (np.ones(len(rows), dtype=np.uint32) if group_labels is None or not len(group_labels)
              else group_labels[rows])
    stations = a["platform_id"][rows]
    bearings = a["doa_deg"][rows]
    valid = (groups > 0) & np.isfinite(bearings)
    for pos, site in enumerate(sites):
        mask = valid & (stations == site)
        sub_rows = rows[mask]
        airborne = len(sub_rows) > 0 and np.median(a["sensor_height_m"][sub_rows]) >= height
        estimates[pos] = 1.5 if airborne else 3.0
        if len(sub_rows) < 120:
            continue

        keys = np.column_stack((seconds[mask], groups[mask]))
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        angles = bearings[mask][order].astype(float)
        edges = _group_edges(keys[order])
        counts = np.diff(edges)
        dense = np.flatnonzero(counts >= 30)
        if len(dense) < 6:
            dense = np.flatnonzero(counts >= 15)
        if len(dense) < 4:
            continue
        windows = dense[::max(1, len(dense) // 800)]
        widths = np.array([_angular_summary(angles[edges[w]:edges[w + 1]])[1] for w in windows])
        calibrated = np.percentile(widths / 1.8, 45, method="hazen")
        if np.isfinite(calibrated) and calibrated > 0:
            estimates[pos] = np.clip(calibrated, 0.25, 10.0)
    return estimates


def _incident_sums(source, target, values, n):
    count = np.bincount(source, minlength=n) + np.bincount(target, minlength=n)
    total = np.bincount(source, weights=values, minlength=n) + np.bincount(target, weights=values, minlength=n)
    return count, total


def _classify_station(a, rows, halfspan, options):
    n = len(rows)
    regime = np.zeros(n, dtype=np.uint8)
    pri = np.full(n, np.nan, dtype=np.float32)
    if n < 8:
        return regime, pri

    toa = a["toa_us"][rows]
    p1, p2, doa = [a[name][rows].astype(float) for name in ("param1", "param2", "doa_deg")]
    angle_limit = min(4.5, max(1.8, 2.25 * halfspan))
    p1_limit = options["tdoaPairParam1Tol"] * 1.5
    p2_limit = max(0.65, options["tdoaPairParam2Tol"] * 1.5)
    time_blocks = np.floor((toa - toa[0]) / 5e6).astype(np.int32)
    discrete_counts = np.zeros((int(time_blocks[-1]) + 1) * 355, dtype=np.intp)
    sharp_links, mid_links = [], []
    forward, backward = np.full(n, np.inf), np.full(n, np.inf)
    for hop in range(1, min(n, 9)):
        interval = toa[hop:] - toa[:-hop]
        error_p1 = np.abs(p1[hop:] - p1[:-hop])
        consistent = ((np.abs(p2[hop:] - p2[:-hop]) <= p2_limit)
                      & (np.abs(_circular_delta(doa[hop:] - doa[:-hop])) <= angle_limit))
        bin_half = np.floor(interval * 2.0 + 0.5)
        sharp = (consistent & (interval >= 45.0) & (interval < 219.5)
                 & (np.abs(interval - bin_half * 0.5) <= 0.35)
                 & ((error_p1 <= 185.0) | (error_p1 <= p1_limit)))
        src = np.flatnonzero(sharp).astype(np.int32)
        if src.size:
            half = bin_half[src].astype(np.int32)
            bins = time_blocks[src] * 355 + half - 90
            discrete_counts += np.bincount(bins, minlength=len(discrete_counts))
            sharp_links.append((hop, src, half, bins))

        middle = consistent & (interval >= 220) & (interval <= 1200) & (error_p1 <= p1_limit)
        src = np.flatnonzero(middle).astype(np.int32)
        if src.size:
            value = interval[src]
            forward[src] = np.minimum(forward[src], value)
            backward[src + hop] = np.minimum(backward[src + hop], value)
            mid_links.append((hop, src, value))

    high_count = np.zeros(n, dtype=np.intp)
    high_sum = np.zeros(n)
    for hop, source, half, bins in sharp_links:
        recurrent = discrete_counts[bins] >= 12
        source = source[recurrent]
        count, total = _incident_sums(source, source + hop, half[recurrent] * 0.5, n)
        high_count += count
        high_sum += total
    high = high_count >= 3
    regime[high] = 1
    pri[high] = high_sum[high] / high_count[high]

    finite = np.isfinite(forward) & np.isfinite(backward)
    both = np.zeros(n, dtype=bool)
    both[finite] = np.abs(forward[finite] - backward[finite]) <= 0.08 * 0.5 * (forward[finite] + backward[finite])
    if both.any():
        mid_count = np.zeros(n, dtype=np.intp)
        mid_sum = np.zeros(n)
        for hop, source, interval in mid_links:
            accepted = both[source] | both[source + hop]
            source = source[accepted]
            count, total = _incident_sums(source, source + hop, interval[accepted], n)
            mid_count += count
            mid_sum += total
        ends = mid_count >= 2
        only_both = both & ~ends
        mid_count[only_both] = 2
        mid_sum[only_both] = forward[only_both] + backward[only_both]
        mid = (both | ends) & ~high
        regime[mid] = 2
        pri[mid] = mid_sum[mid] / mid_count[mid]
    return regime, pri


def _locked_chains(a, first, second, limit, options):
    if min(len(first), len(second)) < 5:
        return None

    left_toa = a["toa_us"][first]
    right_toa = a["toa_us"][second]
    lower = left_toa - limit
    lo = np.searchsorted(right_toa, lower - np.spacing(np.abs(lower)), side="right")
    hi = np.searchsorted(right_toa, left_toa + limit, side="right")
    counts = hi - lo
    max_count = counts.max(initial=0)
    if max_count == 0 or max_count > 64:
        return None

    compatible_left, compatible_right = [], []
    for offset in range(max_count):
        i = np.flatnonzero(counts > offset)
        j = lo[i] + offset
        match = ((np.abs(a["param1"][first[i]] - a["param1"][second[j]]) <= options["tdoaPairParam1Tol"])
                 & (np.abs(a["param2"][first[i]] - a["param2"][second[j]]) <= options["tdoaPairParam2Tol"]))
        compatible_left.append(i[match])
        compatible_right.append(j[match])
    i, j = np.concatenate(compatible_left), np.concatenate(compatible_right)
    single = (np.bincount(i)[i] == 1) & (np.bincount(j)[j] == 1)
    if np.count_nonzero(single) < 5:
        return None

    i, j = i[single], j[single]
    order = np.argsort(i, kind="stable")
    i, j = i[order], j[order]
    da = np.diff(left_toa[i])
    db = np.diff(right_toa[j])
    boundaries = (da <= 0) | (db <= 0) | (da > 5000) | (np.abs(da - db) > 0.01)
    edges = np.r_[0, np.flatnonzero(boundaries) + 1, len(i)]
    good = np.flatnonzero(np.diff(edges) >= 5)
    if not good.size:
        return None

    gaps = np.r_[da, da[-1]]
    positions = np.concatenate([np.arange(edges[k], edges[k + 1]) for k in good])
    typical = np.concatenate([np.full(edges[k + 1] - edges[k], np.median(gaps[edges[k]:edges[k + 1]])) for k in good])
    return first[i[positions]], second[j[positions]], typical


def _partition_regimes(a, rows, regimes, halfspan):
    masks = [regimes == 1, regimes == 2]
    unknown = np.flatnonzero(regimes == 0)
    if unknown.size:
        p1, p2, doa = [a[name][rows].astype(float) for name in ("param1", "param2", "doa_deg")]
        distances = []
        for mask in masks:
            center = _angular_summary(doa[mask])[0]
            distances.append(np.abs(p1[unknown] - np.median(p1[mask])) / 25.0
                             + np.abs(p2[unknown] - np.median(p2[mask])) / 0.35
                             + np.abs(_circular_delta(doa[unknown] - center)) / max(1.0, halfspan))
        masks[0][unknown[distances[0] <= distances[1]]] = True
        masks[1][unknown[distances[0] > distances[1]]] = True
    return [rows[mask] for mask in masks]


def _matlab_range(start, stop, step):
    count = int(np.floor((stop - start) / step + 1e-12))
    return start + np.arange(count + 1) * step


def _two_boxcars(angles, halfspan):
    if len(angles) < 160:
        return None
    _, off = _angular_offsets(angles)
    low, high = np.percentile(off, (5, 95), method="hazen")
    if high - low <= 2.02 * halfspan:
        return None
    step = 0.1 * halfspan
    edges = _matlab_range(off.min() - 0.5 * halfspan, off.max() + 0.5 * halfspan, step)
    if len(edges) < 12:
        return None
    centers = edges[:-1] + 0.5 * step
    histogram = np.histogram(off, edges)[0] / (len(off) * step)
    median = np.median(off)
    unit_height = 1.0 / (2.0 * halfspan)
    base_trials = np.linspace(median - 0.6 * halfspan, median + 0.6 * halfspan, 13)
    base_profiles = (np.abs(centers - base_trials[:, None]) <= halfspan) * unit_height
    best_single = np.min(np.sum((histogram - base_profiles) ** 2, axis=1))

    q4, q96 = np.percentile(off, (4, 96), method="hazen")
    initial_left, initial_right = q4 + 0.9 * halfspan, q96 - 0.9 * halfspan
    if initial_right - initial_left < 1.25 * halfspan:
        return None
    left_grid = np.linspace(initial_left - 0.5 * halfspan, initial_left + 0.5 * halfspan, 11)
    right_grid = np.linspace(initial_right - 0.5 * halfspan, initial_right + 0.5 * halfspan, 11)
    best_mixture = np.inf
    best_share, split = 0.5, 0.5 * (initial_left + initial_right)
    for left in left_grid:
        profile_left = (np.abs(centers - left) <= halfspan) * unit_height
        for right in right_grid:
            if right - left < 1.30 * halfspan:
                continue
            profile_right = (np.abs(centers - right) <= halfspan) * unit_height
            diff = profile_left - profile_right
            energy = np.sum(diff**2)
            if energy < np.finfo(float).eps:
                continue
            share = np.clip(np.sum((histogram - profile_right) * diff) / energy, 0.15, 0.85)
            error = np.sum((histogram - (share * profile_left + (1.0 - share) * profile_right)) ** 2)
            if error < best_mixture:
                best_mixture, best_share, split = error, share, 0.5 * (left + right)

    if best_mixture <= 0.52 * best_single and 0.16 <= best_share <= 0.84:
        lower = off <= split
        if min(np.count_nonzero(lower), np.count_nonzero(~lower)) >= 40:
            return lower
    return None


def _merge_close_basins(angles, basin, minimum_separation):
    while True:
        unique = np.unique(basin)
        if len(unique) <= 1:
            return basin
        centers = np.array([_angular_summary(angles[basin == k])[0] for k in unique])
        left, right = np.triu_indices(len(unique), 1)
        distances = np.abs(_circular_delta(centers[left] - centers[right]))
        closest = int(np.argmin(distances))
        if distances[closest] >= minimum_separation:
            return basin
        basin[basin == unique[right[closest]]] = unique[left[closest]]


def _split_param1(rows, param1):
    if len(rows) < 800:
        return [rows]
    low, high = np.percentile(param1, (10, 90), method="hazen")
    if high - low < 24:
        return [rows]
    edges = _matlab_range(np.floor(param1.min()) - 2, np.ceil(param1.max()) + 2, 4)
    if len(edges) < 7:
        return [rows]
    counts = np.histogram(param1, edges)[0]
    smooth = np.convolve(counts, [0.25, 0.5, 0.25], mode="same")
    peak = np.flatnonzero((smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])
                          & (smooth[1:-1] >= 0.08 * len(rows))) + 1
    if len(peak) < 2:
        return [rows]
    left, right = np.sort(peak[np.argsort(-smooth[peak], kind="stable")[:2]])
    centers = edges[:-1] + 2.0
    if centers[right] - centers[left] < 22:
        return [rows]
    valley = left + np.argmin(smooth[left:right + 1])
    if smooth[valley] > 0.18 * min(smooth[left], smooth[right]):
        return [rows]
    lower = param1 <= centers[valley]
    if min(np.count_nonzero(lower), np.count_nonzero(~lower)) < 250:
        return [rows]
    return [rows[lower], rows[~lower]]


def _split_wide_band(a, rows, halfspan):
    if len(rows) < 240:
        return [rows]
    p1 = a["param1"][rows].astype(float)
    angles = a["doa_deg"][rows].astype(float)
    width = _angular_summary(angles)[1]
    q25, q75 = np.percentile(p1, (25, 75), method="hazen")
    if width <= 1.88 * halfspan and q75 - q25 <= 22.0:
        return [rows]

    n_bins = max(360, int(np.floor(360 / np.clip(0.125 * halfspan, 0.05, 0.50) + 0.5)))
    indices = np.arange(n_bins)
    distance = np.minimum(indices, n_bins - indices) * (360.0 / n_bins)
    kernel = np.fft.fft(np.exp(-0.5 * (distance / (0.18 * halfspan)) ** 2))
    min_sub = max(80, min(320, int(np.floor(80 * (halfspan / 1.5) ** 2 + 0.5))))
    min_peak = max(28, int(np.floor(0.35 * min_sub + 0.5)))
    blocks = np.floor(a["toa_us"][rows] / 5e6)
    block_order = np.argsort(blocks, kind="stable")
    block_edges = _group_edges(blocks[block_order, None])
    parts = []
    for start, end in zip(block_edges[:-1], block_edges[1:]):
        block = rows[block_order[start:end]]
        if len(block) < min_sub:
            parts.append(block)
            continue
        block_angles = a["doa_deg"][block].astype(float)
        groups = [block]
        if _angular_summary(block_angles)[1] >= 1.94 * halfspan:
            dynamic_min = max(min_peak, int(np.floor(0.06 * len(block) + 0.5)))
            basin, peaks = _circular_kde_split(block_angles, kernel, 0.64, dynamic_min)
            if len(peaks) >= 2:
                basin = _merge_close_basins(block_angles, basin, 1.36 * halfspan)
            unique = dict.fromkeys(basin)
            if len(unique) >= 2:
                groups = [block[basin == k] for k in unique]
            else:
                lower = _two_boxcars(block_angles, halfspan)
                if lower is not None:
                    groups = [block[lower], block[~lower]]
        for group in groups:
            parts.extend(_split_param1(group, a["param1"][group].astype(float)))
    return parts


def _summarize_segment(a, rows, key, regime, pri, micro_id):
    seconds = np.floor(a["toa_us"][rows] / 1e6)
    angles = a["doa_deg"][rows].astype(float)
    center, width = _angular_summary(angles)
    here = regime[rows]
    counts = np.bincount(here, minlength=3)
    mode = np.argmax(counts[1:]) + 1
    if counts[mode] >= max(20, 0.05 * len(rows)):
        median_pri = np.nanmedian(pri[rows[here == mode]])
    else:
        mode, median_pri = 0, np.nan
    scenario, coarse, station, stage2_band, stage5_subgroup, original = key
    return (micro_id, scenario, coarse, station, original, stage2_band, stage5_subgroup, len(rows),
            seconds.min(), seconds.max(), len(np.unique(seconds)), np.median(a["param1"][rows].astype(float)),
            np.median(a["param2"][rows].astype(float)), center, width, mode, median_pri)


def _classify_scenarios(a, coarse, base_labels, observed, regime, pri, options):
    station_halfspans = {}
    raw_pairs = []
    for scenario in np.unique(a["scenarioCode"]):
        scenario_rows = np.flatnonzero(observed & (a["scenarioCode"] == scenario))
        stations = np.unique(a["platform_id"][scenario_rows])
        halfspans = calibrate_station_doa_halfspan(a, scenario_rows, base_labels, stations, options)
        station_halfspans.update({(scenario, station): h for station, h in zip(stations, halfspans)})
        family_ids = coarse[scenario_rows]
        for family in np.unique(family_ids):
            family_rows = scenario_rows[family_ids == family]
            station_ids = a["platform_id"][family_rows]
            streams, positions, radii = [], [], []
            for station in np.unique(station_ids):
                rows = family_rows[station_ids == station]
                rows = rows[np.argsort(a["toa_us"][rows], kind="stable")]
                streams.append(rows)
                xyz = wgs84_ecef(a["sensor_lat_deg"][rows], a["sensor_lon_deg"][rows], a["sensor_height_m"][rows])[0]
                position = xyz.mean(axis=0)
                positions.append(position)
                radii.append(np.max(np.linalg.norm(xyz - position, axis=1)))
                regime[rows], pri[rows] = _classify_station(a, rows, station_halfspans[scenario, station], options)
            for left, first in enumerate(streams):
                for right in range(left + 1, len(streams)):
                    span = np.linalg.norm(positions[left] - positions[right]) + radii[left] + radii[right]
                    limit = span * 1e6 / options["lightSpeedMps"] + options["tdoaExtraGuardUs"]
                    if not np.isfinite(limit):
                        continue
                    chains = _locked_chains(a, first, streams[right], limit, options)
                    if chains is None:
                        continue
                    left_rows, right_rows, gaps = chains
                    raw_pairs.append(np.column_stack((left_rows, right_rows)).astype(np.uint32))
                    for rows in (left_rows, right_rows):
                        unknown = regime[rows] == 0
                        regime[rows[unknown]] = np.where(gaps[unknown] < 220.0, 1, 2)
                        pri[rows[unknown]] = gaps[unknown]
    return station_halfspans, np.concatenate(raw_pairs, axis=0) if raw_pairs else np.empty((0, 2), dtype=np.uint32)


def split_dtoa_streams(a, coarse, s2_band_id, s5_sub_id, base_labels, options=None):
    """Return micro-segment IDs, metadata, per-pulse regime and PRI, and zero-based pulse pairs."""
    options = _DEFAULTS | (options or {})
    n = a["numPulses"]
    regime = np.zeros(n, dtype=np.uint8)
    pri = np.full(n, np.nan, dtype=np.float32)
    micro_id = np.zeros(n, dtype=np.uint32)
    if s2_band_id is None or not len(s2_band_id):
        s2_band_id = np.zeros(n, dtype=np.uint32)
    if s5_sub_id is None or not len(s5_sub_id):
        s5_sub_id = np.zeros(n, dtype=np.uint32)

    observed = (coarse > 0) & np.isfinite(a["toa_us"]) & np.isfinite(a["doa_deg"])
    halfspans, raw_pairs = _classify_scenarios(a, coarse, base_labels, observed, regime, pri, options)
    valid = np.flatnonzero(observed & (base_labels > 0)).astype(np.int32)
    if not valid.size:
        return micro_id, pd.DataFrame(), regime, pri, raw_pairs

    keys = np.column_stack((a["scenarioCode"][valid], coarse[valid], a["platform_id"][valid],
                            s2_band_id[valid], s5_sub_id[valid], base_labels[valid]))
    order = np.lexsort(keys.T[::-1])
    keys = keys[order]
    valid = valid[order]
    edges = _group_edges(keys)
    records = []
    for start, end in zip(edges[:-1], edges[1:]):
        rows = valid[start:end]
        scenario, _, station, *_ = keys[start]
        halfspan = halfspans[scenario, station]
        local_regimes = regime[rows]
        n_high, n_mid = np.bincount(local_regimes, minlength=3)[1:]
        threshold = min(400, max(40, int(np.floor(0.04 * len(rows) + 0.5))))
        parts = [rows]
        if min(n_high, n_mid) >= max(threshold, 0.04 * len(rows)):
            parts = _partition_regimes(a, rows, local_regimes, halfspan)
        for part in parts:
            for segment in _split_wide_band(a, part, halfspan):
                index = len(records) + 1
                micro_id[segment] = index
                records.append(_summarize_segment(a, segment, keys[start], regime, pri, index))

    metadata = pd.DataFrame.from_records(records, columns=list(_META_TYPES)).astype(_META_TYPES)
    return micro_id, metadata, regime, pri, raw_pairs
