"""Per-station circular DOA band detection and tracking."""

from typing import NamedTuple

import numpy as np
import pandas as pd


_DEFAULTS = {
    "doaWindowSec": 1.0,
    "doaBinDeg": 0.25,
    "doaBandwidthDeg": 0.85,
    "doaNarrowBandwidthDeg": 0.42,
    "doaValleyRatio": 0.62,
    "doaMinBandPulses": 12,
    "doaRawGapSplitDeg": 1.0,
    "doaMinSubBandPulses": 24,
    "doaMixedWidth90Deg": 2.2,
    "doaLinkMaxGapSec": 2.0,
    "doaLinkBaseGateDeg": 4.0,
    "doaLinkMaxGateDeg": 12.0,
    "doaLinkMarginDeg": 1.0,
}

_WINDOW_DTYPES = {
    "scenario_id": "str",
    "coarse_id": "uint16",
    "platform_id": "int32",
    "second": "int32",
    "band_id": "uint32",
    "peak_deg": "float64",
    "center_deg": "float64",
    "width90_deg": "float64",
    "pulse_count": "int32",
    "is_mixed": "bool",
    "link_reason": "str",
}


class _Tracks(NamedTuple):
    ids: np.ndarray
    seconds: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    velocities: np.ndarray


def stage2(a, coarse_id, options=None):
    """Return pulse labels, window tables and indexing for the following stages.

    Pulse and slice offsets are zero-based, with exclusive slice ends. The
    scenario codes in sliceKeys and the band IDs retain their MATLAB values.
    """
    options = _DEFAULTS | (options or {})
    band_id = np.zeros(a["numPulses"], dtype=np.uint32)
    coarse_id = np.asarray(coarse_id).reshape(-1)
    valid_pulses = np.flatnonzero(coarse_id > 0).astype(np.int32)
    if not valid_pulses.size:
        return {
            "band_id": band_id,
            "bandWindows": pd.DataFrame(),
            "mixedWindows": pd.DataFrame(),
            "bandMeta": pd.DataFrame(),
            "windowSlices": {},
        }

    times = np.asarray(a["toa_us"]).reshape(-1)[valid_pulses]
    seconds = np.floor((times / 1e6) / options["doaWindowSec"])
    limits = np.iinfo(np.int32)
    seconds = seconds.clip(limits.min, limits.max).astype(np.int32)
    keys = np.column_stack((
        np.asarray(a["scenarioCode"], dtype=np.int32).reshape(-1)[valid_pulses],
        coarse_id[valid_pulses].astype(np.int32),
        np.asarray(a["platform_id"], dtype=np.int32).reshape(-1)[valid_pulses],
        seconds,
    ))
    order = np.lexsort(keys.T[::-1])
    sorted_keys = keys[order]
    sorted_pulses = valid_pulses[order]
    cuts = np.flatnonzero(np.any(sorted_keys[:-1] != sorted_keys[1:], axis=1)) + 1
    slice_starts = np.r_[0, cuts].astype(np.int32)
    slice_ends = np.r_[cuts, len(sorted_pulses)].astype(np.int32)
    slice_keys = sorted_keys[slice_starts]

    bin_size = options["doaBinDeg"]
    n_bins = int(np.floor(360.0 / bin_size + 0.5))
    bins = np.arange(n_bins)
    distance = np.minimum(bins, n_bins - bins)
    main_fft = np.fft.fft(np.exp(-0.5 * (distance / (options["doaBandwidthDeg"] / bin_size)) ** 2))
    narrow_fft = np.fft.fft(np.exp(-0.5 * (distance / (options["doaNarrowBandwidthDeg"] / bin_size)) ** 2))
    doa = np.asarray(a["doa_deg"], dtype=float).reshape(-1)
    scenarios = np.asarray(a["scenarios"]).reshape(-1)

    rows = []
    previous_group = None
    active = None
    next_id = 0
    for (scenario, coarse, platform, second), start, end in zip(slice_keys, slice_starts, slice_ends):
        group = (scenario, coarse, platform)
        if group != previous_group:
            previous_group = group
            active = None
        pulses = sorted_pulses[start:end]
        labels, stats = _detect_window_bands(doa[pulses], main_fft, narrow_fft, options)
        ids, reasons, active, next_id = _link_window_bands(stats, active, second, next_id, options)
        band_id[pulses] = ids[labels]

        scenario_name = scenarios[scenario - 1]
        for assigned, reason, (peak, center, width, count, mixed) in zip(ids, reasons, stats):
            rows.append((scenario_name, coarse, platform, second, assigned, peak, center,
                         width, int(count), bool(mixed), reason))

    windows = pd.DataFrame.from_records(rows, columns=list(_WINDOW_DTYPES)).astype(_WINDOW_DTYPES)
    meta = windows.groupby("band_id", sort=True).agg(
        scenario_id=("scenario_id", "first"),
        coarse_id=("coarse_id", "first"),
        platform_id=("platform_id", "first"),
        first_sec=("second", "min"),
        last_sec=("second", "max"),
        window_count=("second", "size"),
        pulse_count=("pulse_count", "sum"),
        mixed_window_count=("is_mixed", "sum"),
        median_width90_deg=("width90_deg", "median"),
    ).reset_index()
    for column in ("window_count", "pulse_count", "mixed_window_count"):
        meta[column] = meta[column].clip(upper=limits.max).astype(np.int32)

    return {
        "band_id": band_id,
        "bandWindows": windows,
        "mixedWindows": windows[windows["is_mixed"]].reset_index(drop=True),
        "bandMeta": meta,
        "windowSlices": {
            "sortedPulses": sorted_pulses,
            "sliceKeys": slice_keys,
            "sliceStarts": slice_starts,
            "sliceEnds": slice_ends,
        },
    }


def _circular_basins(density, arcs):
    boundaries = []
    for arc in arcs:
        values = density[arc]
        lows = np.flatnonzero(values <= values.min() + 1e-12)
        boundaries.append(arc[lows[(len(lows) - 1) // 2]])
    boundaries.sort()
    lookup = np.zeros(len(density), dtype=np.int32)
    for basin in range(1, len(boundaries)):
        lookup[boundaries[basin - 1] + 1:boundaries[basin] + 1] = basin
    return lookup


def _circular_kde_split(angles, kernel_fft, valley_ratio, min_count):
    n_bins = len(kernel_fft)
    bins = (np.floor((angles % 360.0) / (360.0 / n_bins)).astype(np.intp) % n_bins)
    hist = np.bincount(bins, minlength=n_bins)
    density = np.maximum(0.0, np.fft.ifft(np.fft.fft(hist) * kernel_fft).real)

    # Place the global minimum at the seam before finding plateau centers.
    min_position = int(np.argmin(density))
    rotated = np.roll(density, -min_position)
    slopes = np.diff(np.r_[rotated[0] - 1, rotated, rotated[-1] - 1])
    edges = np.flatnonzero(slopes)
    tops = (slopes[edges[:-1]] > 0) & (slopes[edges[1:]] < 0)
    peaks = (edges[:-1][tops] + edges[1:][tops] - 1) // 2
    if not peaks.size:
        peaks = np.array([np.argmax(rotated)])
    peaks = np.sort((peaks + min_position) % n_bins)
    peaks = peaks[density[peaks] >= max(0.5, 0.01 * density.max())]
    if not peaks.size:
        peaks = np.array([np.argmax(density)])

    while peaks.size > 1:
        next_peaks = np.roll(peaks, -1)
        arcs = [np.arange(left, left + (right - left) % n_bins + 1) % n_bins
                for left, right in zip(peaks, next_peaks)]
        lookup = _circular_basins(density, arcs)
        mass = np.bincount(lookup, weights=hist, minlength=len(peaks))[lookup[peaks]]
        weakest = int(np.argmin(mass))
        if mass[weakest] < min_count:
            peaks = np.delete(peaks, weakest)
            continue

        minima = np.array([density[arc].min() for arc in arcs])
        peak_heights = density[peaks]
        denominator = np.maximum(np.finfo(float).eps, np.minimum(peak_heights, density[next_peaks]))
        ratios = minima / denominator
        worst = int(np.argmax(ratios))
        if ratios[worst] <= valley_ratio:
            return lookup[bins], peaks
        neighbor = (worst + 1) % len(peaks)
        weaker = worst if peak_heights[worst] <= peak_heights[neighbor] else neighbor
        peaks = np.delete(peaks, weaker)

    return np.zeros(len(angles), dtype=np.int32), peaks


def _raw_gap_labels(angles, narrow_labels, min_gap, min_side):
    wrapped = angles % 360.0
    order = np.argsort(wrapped, kind="stable")
    sorted_angles = wrapped[order]
    gaps = np.r_[np.diff(sorted_angles), sorted_angles[0] + 360.0 - sorted_angles[-1]]
    sorted_labels = narrow_labels[order]
    cuts = (gaps >= min_gap - 1e-8) & (sorted_labels != np.roll(sorted_labels, -1))
    positions = np.flatnonzero(cuts)
    if len(positions) < 2:
        return None

    # Start on the far side of the first accepted gap, as in MATLAB.
    shift = -int(positions[0]) - 1
    ordered_groups = np.r_[0, np.cumsum(np.roll(cuts, shift)[:-1])].astype(np.int32)
    if np.bincount(ordered_groups).min() < min_side:
        return None
    labels = np.empty_like(ordered_groups)
    labels[np.roll(order, shift)] = ordered_groups
    return labels


def _circular_delta(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def _summarize_arc(angles):
    radians = np.deg2rad(angles)
    mean = np.rad2deg(np.arctan2(np.sin(radians).sum(), np.cos(radians).sum())) % 360.0
    center = (mean + np.median(_circular_delta(angles - mean))) % 360.0
    residuals = np.abs(_circular_delta(angles - center))
    rank = int(np.ceil(0.90 * len(residuals))) - 1
    return center, np.partition(residuals, rank)[rank]


def _detect_window_bands(angles, main_fft, narrow_fft, options):
    base_labels, peaks = _circular_kde_split(
        angles, main_fft, options["doaValleyRatio"], options["doaMinBandPulses"],
    )
    labels = np.empty_like(base_labels)
    stats = []
    min_side = options["doaMinSubBandPulses"]
    mixed_width = options["doaMixedWidth90Deg"]
    for base, peak in enumerate(peaks):
        indices = np.flatnonzero(base_labels == base)
        band_angles = angles[indices]
        center, width = _summarize_arc(band_angles)
        mixed = width >= mixed_width
        if len(indices) >= 2 * min_side and width >= 1.5:
            narrow_labels, narrow_peaks = _circular_kde_split(
                band_angles, narrow_fft, min(0.80, options["doaValleyRatio"] + 0.12), min_side,
            )
            if len(narrow_peaks) >= 2:
                children = _raw_gap_labels(band_angles, narrow_labels, options["doaRawGapSplitDeg"], min_side)
                if children is not None:
                    for child in range(int(children.max()) + 1):
                        child_mask = children == child
                        child_angles = band_angles[child_mask]
                        child_center, child_width = _summarize_arc(child_angles)
                        labels[indices[child_mask]] = len(stats)
                        stats.append((child_center, child_center, child_width, len(child_angles),
                                      child_width >= mixed_width))
                    continue
                mixed = True

        labels[indices] = len(stats)
        peak_deg = ((peak + 0.5) * options["doaBinDeg"]) % 360.0
        stats.append((peak_deg, center, width, len(indices), mixed))
    return labels, np.asarray(stats)


def _hungarian_assign(cost, unmatched_cost):
    """Shortest augmenting paths over real columns and one dummy per row."""
    n_rows, n_cols = cost.shape
    if n_rows == 1:
        col = int(np.argmin(cost[0]))
        return np.array([col if cost[0, col] < unmatched_cost - 1e-12 else -1], dtype=np.intp)

    n_augmented = n_rows + n_cols
    large_cost = max(1e6, 10 * unmatched_cost * n_augmented)
    augmented = np.full((n_rows, n_augmented), large_cost)
    augmented[:, :n_cols] = np.where(np.isfinite(cost), cost, large_cost)
    rows = np.arange(n_rows)
    augmented[rows, n_cols + rows] = unmatched_cost

    # Index zero is the algorithm's dummy slot. Strict updates preserve the
    # original column-order tie-breaking.
    row_potential = np.zeros(n_rows + 1)
    col_potential = np.zeros(n_augmented + 1)
    row_for_col = np.zeros(n_augmented + 1, dtype=np.intp)
    predecessor = np.zeros_like(row_for_col)
    for row in range(1, n_rows + 1):
        row_for_col[0] = row
        col = 0
        best_cost = np.full(n_augmented + 1, np.inf)
        used = np.zeros(n_augmented + 1, dtype=bool)
        while True:
            used[col] = True
            current_row = row_for_col[col]
            remaining = np.flatnonzero(~used)
            adjusted = augmented[current_row - 1, remaining - 1] - row_potential[current_row] - col_potential[remaining]
            improved_mask = adjusted < best_cost[remaining]
            improved = remaining[improved_mask]
            best_cost[improved] = adjusted[improved_mask]
            predecessor[improved] = col

            next_col = remaining[np.argmin(best_cost[remaining])]
            delta = best_cost[next_col]
            row_potential[row_for_col[used]] += delta
            col_potential[used] -= delta
            best_cost[remaining] -= delta
            col = next_col
            if row_for_col[col] == 0:
                break

        while col != 0:
            previous_col = predecessor[col]
            row_for_col[col] = row_for_col[previous_col]
            col = previous_col

    assigned = np.full(n_rows, -1, dtype=np.intp)
    for col, row in enumerate(row_for_col[1:n_cols + 1] - 1):
        if row >= 0 and cost[row, col] < unmatched_cost - 1e-12:
            assigned[row] = col
    return assigned


def _link_window_bands(stats, active, second, next_id, options):
    centers, widths = stats[:, 1], stats[:, 2]
    n_bands = len(centers)
    assigned = np.zeros(n_bands, dtype=np.uint32)
    reasons = np.full(n_bands, "new", dtype="<U13")
    velocities = np.zeros(n_bands)
    kept = None

    if active is not None:
        elapsed = float(second) - active.seconds
        keep = (elapsed > 0) & (elapsed <= options["doaLinkMaxGapSec"])
        old = _Tracks(*(values[keep] for values in active))
        elapsed = elapsed[keep]
        if old.ids.size:
            prediction = (old.centers + old.velocities * elapsed) % 360.0
            distance = np.abs(_circular_delta(prediction[:, None] - centers))
            gate = np.clip(3.0 * elapsed[:, None] + 0.5 * (old.widths[:, None] + widths),
                           options["doaLinkBaseGateDeg"], options["doaLinkMaxGateDeg"])
            raw_valid = distance <= gate
            cost = np.where(raw_valid, distance + 0.15 * np.abs(old.widths[:, None] - widths), np.inf)
            valid = raw_valid.copy()
            margin = options["doaLinkMarginDeg"]
            for row, row_cost in enumerate(cost):
                finite = np.sort(row_cost[np.isfinite(row_cost)])
                if len(finite) >= 2 and finite[1] - finite[0] < margin:
                    valid[row, :] = False
            for col, col_cost in enumerate(cost.T):
                finite = np.sort(col_cost[np.isfinite(col_cost)])
                if len(finite) >= 2 and finite[1] - finite[0] < margin:
                    valid[:, col] = False

            reasons[np.any(raw_valid & ~valid, axis=0)] = "ambiguous_new"
            if valid.any():
                cols = _hungarian_assign(np.where(valid, cost, np.inf), options["doaLinkMaxGateDeg"] + 5.0)
                rows = np.flatnonzero(cols >= 0)
                linked = cols[rows]
                assigned[linked] = old.ids[rows]
                reasons[linked] = "linked"
                delta = _circular_delta(centers[linked] - old.centers[rows])
                speed = np.clip(delta / elapsed[rows], -4.0, 4.0)
                velocities[linked] = 0.5 * old.velocities[rows] + 0.5 * speed

            # Only tracks without a gated candidate are allowed to coast.
            stale = ~raw_valid.any(axis=1)
            kept = _Tracks(*(values[stale] for values in old))

    is_new = assigned == 0
    n_new = int(is_new.sum())
    assigned[is_new] = np.arange(next_id + 1, next_id + n_new + 1, dtype=np.uint32)
    updated = _Tracks(assigned, np.full(n_bands, second, dtype=np.int32), centers, widths, velocities)
    if kept is not None:
        updated = _Tracks(*(np.concatenate((older, current)) for older, current in zip(kept, updated)))
    return assigned, reasons, updated, next_id + n_new
