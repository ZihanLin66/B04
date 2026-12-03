"""Station-local bearing profiles used by the param1/param2 correction."""

import numpy as np
from scipy.signal import convolve

from .rhythm_review import _round_matlab
from .split_dtoa_streams import _angular_offsets
from .stage2 import _circular_delta
from .stage3 import wgs84_ecef


def _filled_nearest(values, max_gap=None):
    result = values.copy()
    have = np.flatnonzero(np.isfinite(values))
    missing = np.flatnonzero(~np.isfinite(values))
    if not have.size or not missing.size:
        return result
    at = np.searchsorted(have, missing)
    before = have[np.maximum(at - 1, 0)]
    after = have[np.minimum(at, have.size - 1)]
    nearest = np.where(missing - before < after - missing, before, after)
    nearest[at == 0] = after[at == 0]
    nearest[at == have.size] = before[at == have.size]
    if max_gap is not None:
        gap = np.where(at == 0, after, np.where(at == have.size, len(values) - 1 - before, after - before))
        keep = gap <= max_gap
        missing, nearest = missing[keep], nearest[keep]
    result[missing] = values[nearest]
    return result


def station_geometry(a, rows, seconds, sites, max_sec):
    sample = rows[::max(1, len(rows) // 5000)]
    origin, east, north = wgs84_ecef(np.median(a['sensor_lat_deg'][sample]),
                                   np.median(a['sensor_lon_deg'][sample]), 0.0)
    xy = np.full((max_sec + 1, len(sites), 2), np.nan)
    time_order = []
    position = np.full(a['numPulses'], -1, dtype=np.int32)
    for site, platform in enumerate(sites):
        selected = rows[a['platform_id'][rows] == platform]
        order = np.argsort(a['toa_us'][selected], kind='stable')
        selected = selected[order]
        time_order.append(selected)
        position[selected] = np.arange(len(selected), dtype=np.int32)
        unique_secs, start = np.unique(seconds[selected], return_index=True)
        end = np.r_[start[1:], len(selected)]
        means = []
        for field in ('sensor_lat_deg', 'sensor_lon_deg', 'sensor_height_m'):
            data = a[field][selected]
            means.append(np.array([data[l:r].mean() for l, r in zip(start, end)]))
        xyz, _, _ = wgs84_ecef(*means)
        xy[unique_secs, site] = (xyz - origin) @ np.vstack((east, north)).T
        for dim in range(2):
            xy[:, site, dim] = _filled_nearest(xy[:, site, dim])
    return xy, time_order, position


def _dominant_band(angles, halfspan):
    pivot, offset = _angular_offsets(angles)
    pivot %= 360.0
    box = 1.02 * halfspan
    if np.ptp(offset) <= 2 * box + 0.15:
        core = offset
    elif len(angles) >= 5:
        n_bins = max(360, int(_round_matlab(360.0 / max(0.05, min(0.50, 0.13 * halfspan)))))
        step = 360.0 / n_bins
        half_bins = max(1, int(_round_matlab(box / step)))
        labels = np.floor(angles / step).astype(int) % n_bins
        hist = np.bincount(labels, minlength=n_bins)
        occupied = np.flatnonzero(hist)
        kernel = np.ones(2 * half_bins + 1, dtype=int)
        sums = np.convolve(np.pad(hist, half_bins, mode='wrap'), kernel, mode='valid')
        best = occupied[sums[occupied].argmax()]
        if sums[best] < max(4, 0.45 * len(angles)):
            return np.nan, np.nan
        inside = abs(_circular_delta(angles - (best + 0.5) * step)) <= box
        pivot, core = _angular_offsets(angles[inside])
        pivot %= 360.0
    else:
        return np.nan, np.nan
    half_width = 0.5 * np.diff(np.percentile(core, [2, 98], method='hazen'))[0] if core.size >= 25 else np.nan
    return pivot, half_width


def _moving_median(values, width, omit_nan=False):
    # MATLAB even windows are centred over the current and previous sample.
    left = width // 2
    right = (width - 1) // 2
    padded = np.pad(values, (left, right), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    if omit_nan:
        present = np.isfinite(windows).any(axis=1)
        out = np.full(len(values), np.nan)
        out[present] = np.nanmedian(windows[present], axis=1)
        return out
    out = np.empty(len(values))
    complete = slice(left, len(values) - right)
    out[complete] = np.median(windows[complete], axis=1)
    for t in np.r_[0:min(left, len(values)), max(left, len(values) - right):len(values)]:
        out[t] = np.median(values[max(0, t - left):t + right + 1])
    return out


def _smooth_columns(raw, counts, half_width, halfspan):
    narrow, wide = np.full(len(raw), np.nan), np.full(len(raw), np.nan)
    valid = np.flatnonzero(np.isfinite(raw))
    keep = np.isfinite(raw)
    if valid.size >= 5:
        sine, cosine = np.sin(np.deg2rad(raw)), np.cos(np.deg2rad(raw))
        basis = np.column_stack((sine, cosine))
        for _ in range(2):
            accepted = np.flatnonzero(keep)
            if accepted.size < 5:
                break
            prediction = np.full(len(raw), np.nan)
            for time in valid:
                gap = abs(accepted - time)
                near = accepted[(gap <= 22) & (gap >= 2)]
                if near.size < 4:
                    near = accepted[gap <= 35]
                if near.size < 4:
                    continue
                weight = np.sqrt(counts[near])
                dt = near - time
                total = weight.sum()
                wx = np.sum(weight * dt)
                wxx = np.sum(weight * dt ** 2)
                denominator = total * wxx - wx ** 2
                mu = np.sum(weight[:, None] * basis[near], axis=0)
                if denominator > 1e-6 * total ** 2:
                    slope = np.sum((weight * dt)[:, None] * basis[near], axis=0)
                    est = (wxx * mu - wx * slope) / denominator
                else:
                    est = mu / total
                if np.hypot(*est) > 0.4:
                    prediction[time] = np.rad2deg(np.arctan2(*est)) % 360.0
            dev = abs(_circular_delta(raw - prediction))
            keep = np.isfinite(raw) & (~np.isfinite(dev) | (dev <= 1.25 * halfspan))
        clean = np.flatnonzero(keep)
        if clean.size >= 4:
            grid = np.arange(len(raw))
            window = min(5, clean.size)
            pred_s = np.interp(grid, clean, _moving_median(sine[clean], window), left=np.nan, right=np.nan)
            pred_c = np.interp(grid, clean, _moving_median(cosine[clean], window), left=np.nan, right=np.nan)
            dist = abs(grid[:, None] - clean).min(axis=1)
            reliable = np.hypot(pred_s, pred_c) > 0.5
            angles = np.rad2deg(np.arctan2(pred_s, pred_c)) % 360.0
            narrow[reliable & (dist <= 15)] = angles[reliable & (dist <= 15)]
            wide[reliable & (dist <= 45)] = angles[reliable & (dist <= 45)]
    widths = half_width[keep & np.isfinite(half_width)] if valid.size >= 5 else half_width[np.isfinite(half_width)]
    empirical = np.clip(np.median(widths), 0.75 * halfspan, 1.35 * halfspan) if widths.size >= 3 else halfspan
    return narrow, wide, empirical


def _triangulated(wide, station_xy):
    count, groups, sites = wide.shape
    bearings = np.full_like(wide, np.nan)
    near = np.zeros_like(wide, dtype=bool)
    grid = np.arange(count)
    for g in range(groups):
        position = np.full((count, 2), np.nan)
        for sec, all_angles in enumerate(wide[:, g, :]):
            valid = np.isfinite(all_angles)
            if valid.sum() < 2:
                continue
            angles = all_angles[valid]
            direction = np.column_stack((np.sin(np.deg2rad(angles)), np.cos(np.deg2rad(angles))))
            normals = direction[:, ::-1] * [1, -1]
            xy = station_xy[sec, valid]
            normal_matrix = normals.T @ normals
            if not np.isfinite(xy).all() or np.linalg.cond(normal_matrix, 1) >= 1000:
                continue
            target = np.linalg.solve(normal_matrix, normals.T @ np.sum(normals * xy, axis=1))
            delta = target - xy
            residual = abs(_circular_delta(np.rad2deg(np.arctan2(*delta.T)) - angles))
            if np.all(np.sum(delta * direction, axis=1) > 500) and np.hypot(*target) < 400_000 and residual.max() <= 3.5:
                position[sec] = target
        if np.count_nonzero(np.isfinite(position[:, 0])) < 5:
            continue
        smooth = np.column_stack([_moving_median(position[:, axis], 7, True) for axis in range(2)])
        times = np.flatnonzero(np.isfinite(smooth[:, 0]))
        interp = np.column_stack([np.interp(grid, times, smooth[times, axis], left=np.nan, right=np.nan)
                                  for axis in range(2)])
        if times[-1] - times[0] >= 15:
            pre = grid[(grid < times[0]) & (grid >= times[0] - 20)]
            post = grid[(grid > times[-1]) & (grid <= times[-1] + 20)]
            for sample, extrapolate in ((times[times <= times[0] + 25], pre),
                                        (times[times >= times[-1] - 25], post)):
                if sample.size < 5:
                    continue
                coeff = np.polyfit(sample, smooth[sample], 1)
                if np.hypot(*coeff[0]) <= 600:
                    interp[extrapolate] = extrapolate[:, None] * coeff[0] + coeff[1]
        delta = interp[:, None, :] - station_xy
        bearings[:, g] = np.rad2deg(np.arctan2(delta[:, :, 0], delta[:, :, 1])) % 360
        near[:, g] = ((grid >= times[0] - 15) & (grid <= times[-1] + 15) & np.isfinite(interp[:, 0]))[:, None]
    return bearings, near


def smooth_and_triangulated(a, rows, labels, groups, sites, halfspan, station_xy, seconds, max_sec):
    shape = (max_sec + 1, len(groups), len(sites))
    raw, half_width = np.full(shape, np.nan), np.full(shape, np.nan)
    counts = np.zeros(shape, dtype=np.int32)
    smooth, wide = np.full(shape, np.nan), np.full(shape, np.nan)
    empirical = np.empty(shape[1:])
    group_position = np.empty(int(groups[-1]) + 1, dtype=np.int32)
    group_position[groups] = np.arange(len(groups), dtype=np.int32)
    platforms = a['platform_id'][rows]
    for s, site in enumerate(sites):
        local = rows[platforms == site]
        keys = seconds[local].astype(np.int64) * len(groups) + group_position[labels[local]]
        order = np.argsort(keys, kind='stable')
        keys = keys[order]
        angles = a['doa_deg'][local[order]].astype(float)
        edges = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
        slots = np.divmod(keys[edges[:-1]], len(groups))
        # MATLAB's window endpoint calculation leaves out the final pulse.
        lengths = np.diff(edges) - 1
        counts[slots[0], slots[1], s] = lengths
        valid = lengths >= 3
        for t, g, start, stop in zip(slots[0][valid], slots[1][valid], edges[:-1][valid], edges[1:][valid] - 1):
            raw[t, g, s], half_width[t, g, s] = _dominant_band(angles[start:stop], halfspan[s])
        for g in range(len(groups)):
            smooth[:, g, s], wide[:, g, s], empirical[g, s] = _smooth_columns(
                raw[:, g, s], counts[:, g, s], half_width[:, g, s], halfspan[s])

    tri, valid = _triangulated(wide, station_xy)
    reference = smooth.copy()
    override = np.isfinite(tri) & (~np.isfinite(reference) | (abs(_circular_delta(reference - tri)) > 5))
    reference[override] = tri[override]
    presence = np.zeros(shape, dtype=bool)
    for g in range(len(groups)):
        for s in range(len(sites)):
            nearest = _filled_nearest(raw[:, g, s], max_gap=5)
            fill = ~np.isfinite(reference[:, g, s]) & np.isfinite(nearest)
            reference[fill, g, s] = nearest[fill]
            nearby = convolve(counts[:, g, s], np.ones(11, dtype=int), mode='same')
            presence[:, g, s] = ((nearby >= 10) & (np.isfinite(smooth[:, g, s])
                                                  | ((nearby >= 50) & np.isfinite(reference[:, g, s]))))
    return reference, smooth, valid, raw, counts, presence, empirical
