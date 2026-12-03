"""Frozen-label bearing review for the adaptive grouping workflow."""

import numpy as np
import pandas as pd

from .stage2 import _circular_delta, _circular_kde_split


DEFAULTS = dict(doaBinDeg=0.25, doaNarrowBandwidthDeg=0.42, doaBandwidthDeg=0.85,
                doaValleyRatio=0.62, doaMixedWidth90Deg=2.2, doaMinBandPulses=12,
                doaMinSubBandPulses=24, doaLinkMaxGapSec=2.0, doaLinkMarginDeg=1.0,
                doaLinkBaseGateDeg=4.0)
AUDIT_COLUMNS = ['scenario_code', 'coarse_id', 'platform_id', 'second', 'source_a',
                 'destination_a', 'pulse_count', 'width_before', 'reference_width',
                 'width_after', 'destination_width_after', 'destination_reference_width']


def _windows(a, coarse, labels):
    rows = np.flatnonzero((labels > 0) & (coarse > 0) & np.isfinite(a['doa_deg'])
                          & np.isfinite(a['toa_us']))
    if not rows.size:
        return rows, np.empty((0, 5), dtype=np.int64), np.array([0]), np.array([0])
    keys = np.column_stack((a['scenarioCode'][rows], coarse[rows], a['platform_id'][rows],
                            np.floor(a['toa_us'][rows] / 1e6), labels[rows])).astype(np.int64)
    order = np.lexsort(keys.T[::-1])
    keys = keys[order]
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0), axis=1)) + 1, len(rows)]
    windows = keys[edges[:-1]]
    families = np.r_[0, np.flatnonzero(np.any(np.diff(windows[:, :3], axis=0), axis=1)) + 1,
                     len(windows)]
    return rows[order], windows, edges, families


def _offsets(angles):
    angle = np.asarray(angles, dtype=float)
    rad = np.deg2rad(angle)
    pivot = np.rad2deg(np.arctan2(np.sin(rad).sum(), np.cos(rad).sum()))
    return pivot, _circular_delta(angle - pivot)


def _profile(angles):
    pivot, offsets = _offsets(angles)
    low, middle, high = np.quantile(offsets, [0.05, 0.5, 0.95], method='hazen')
    return (pivot + middle) % 360, high - low


def reconcile_doa_windows(a, coarse, labels, options=None):
    o = DEFAULTS | (options or {})
    result = labels.copy()
    reason = np.zeros_like(labels, dtype=np.uint8)
    rows, wins, edges, families = _windows(a, coarse, labels)
    if not rows.size:
        return result, reason
    counts_by_scene = {}
    for scene in np.unique(wins[:, 0]):
        take = wins[:, 0] == scene
        counts = np.zeros((wins[take, 4].max() + 1, wins[take, 1].max() + 1), dtype=np.int64)
        np.add.at(counts, (wins[take, 4], wins[take, 1]), np.diff(edges)[take])
        dominant = counts.argmax(axis=1)
        dominant[counts.max(axis=1) * 2 <= counts.sum(axis=1)] = 0
        counts_by_scene[scene] = dominant

    bins = round(360 / o['doaBinDeg'])
    dist = np.minimum(np.arange(bins), bins - np.arange(bins)) * o['doaBinDeg']
    kernel = np.fft.fft(np.exp(-0.5 * (dist / o['doaNarrowBandwidthDeg']) ** 2))
    radius = 3 * o['doaLinkMaxGapSec']
    bandwidth = o['doaBandwidthDeg']
    for begin, end in zip(families[:-1], families[1:]):
        seconds, ids = wins[begin:end, 3:5].T
        scene, family = wins[begin, :2]
        dominant = counts_by_scene[scene]
        anchor = np.full(end - begin, np.nan)
        centers = [np.empty(0)] * len(anchor)
        parts = [None] * len(anchor)
        for j, w in enumerate(range(begin, end)):
            ix = rows[edges[w]:edges[w + 1]]
            if ix.size < o['doaMinBandPulses']:
                continue
            angle = a['doa_deg'][ix].astype(float)
            pivot, offset = _offsets(angle)
            center = (pivot + np.median(offset)) % 360
            span = np.diff(np.quantile(offset, [0.05, 0.95], method='hazen'))[0]
            centers[j] = np.asarray([center])
            if span <= 1.5 * o['doaMixedWidth90Deg']:
                anchor[j] = center
            elif ix.size >= 2 * o['doaMinSubBandPulses']:
                part, peaks = _circular_kde_split(angle, kernel, o['doaValleyRatio'], o['doaMinSubBandPulses'])
                if len(peaks) > 1:
                    parts[j] = part
                    centers[j] = np.array([(pivot + np.median(offset[part == p])) % 360
                                           for p in range(len(peaks))])

        for second in np.unique(seconds):
            here = np.flatnonzero(seconds == second)
            near = ((seconds != second) & (abs(seconds - second) <= radius) & np.isfinite(anchor)
                    & (dominant[ids] == family))
            groups = np.unique(ids[near])
            ref = np.full(len(groups), np.nan)
            for idx, group in enumerate(groups):
                angle = anchor[near & (ids == group)]
                if angle.size < 2:
                    continue
                delta = _circular_delta(angle[:, None] - angle)
                close = abs(delta) <= 2 * bandwidth
                counts = close.sum(axis=0)
                best = counts.argmax()
                if counts[best] >= 2 and counts[best] > angle.size / 2:
                    ref[idx] = (angle[best] + np.median(delta[close[:, best], best])) % 360
            if not np.isfinite(ref).any():
                continue
            for j in here:
                ix = rows[edges[begin + j]:edges[begin + j + 1]]
                for p, center in enumerate(centers[j]):
                    cost = abs(_circular_delta(ref - center))
                    idx = int(np.nanargmin(cost))
                    best = cost[idx]
                    if best > 2 * bandwidth or groups[idx] == ids[j]:
                        continue
                    cost[idx] = np.inf
                    if (cost < best + o['doaLinkMarginDeg']).any():
                        continue
                    split = len(centers[j]) > 1
                    if not split:
                        current = np.flatnonzero((groups == ids[j]) & np.isfinite(ref))
                        displaced = here[ids[here] == groups[idx]]
                        has_displaced = displaced.size and np.any(
                            abs(_circular_delta(centers[displaced[0]] - ref[idx])) > o['doaLinkBaseGateDeg'])
                        if not has_displaced and (not current.size or cost[current[0]] < 3 * bandwidth):
                            continue
                    subset = ix[parts[j] == p] if split else ix
                    result[subset] = groups[idx]
                    reason[subset] = 1 + split
            block = rows[edges[begin + here[0]]:edges[begin + here[-1] + 1]]
            changed = block[reason[block] > 0]
            for target in np.unique(result[changed]):
                kept = block[(labels[block] == target) & (result[block] == target)]
                if kept.size < o['doaMinSubBandPulses']:
                    continue
                idx = np.searchsorted(groups, target)
                far = (abs(_circular_delta(a['doa_deg'][kept].astype(float) - ref[idx]))
                       > o['doaLinkBaseGateDeg'])
                if far.sum() >= o['doaMinSubBandPulses'] and far.mean() > 0.1:
                    incoming = changed[result[changed] == target]
                    result[incoming] = labels[incoming]
                    reason[incoming] = 0
    return result, reason


def review_doa_width(a, coarse, labels, options=None):
    o = DEFAULTS | (options or {})
    result = labels.copy()
    reason = np.zeros_like(labels, dtype=np.uint8)
    rows, wins, edges, families = _windows(a, coarse, labels)
    angles = a['doa_deg']
    centers = np.full(len(wins), np.nan)
    widths = centers.copy()
    for w in np.flatnonzero(np.diff(edges) >= o['doaMinSubBandPulses']):
        centers[w], widths[w] = _profile(angles[rows[edges[w]:edges[w + 1]]])
    changes = []
    for begin, end in zip(families[:-1], families[1:]):
        sec, groups = wins[begin:end, 3:5].T
        ids = np.unique(groups)
        for second in np.unique(sec):
            refs = np.full(len(ids), np.nan)
            ref_width = refs.copy()
            tolerance = refs.copy()
            for idx, group in enumerate(ids):
                near = np.flatnonzero((groups == group) & (sec != second)
                                      & (abs(sec - second) <= 3 * o['doaLinkMaxGapSec'])
                                      & np.isfinite(widths[begin:end])) + begin
                if near.size < 4:
                    continue
                width = widths[near]
                med = np.median(width)
                tol = max(2 * o['doaBinDeg'], 3 * 1.4826 * np.median(abs(width - med)))
                if tol > 0.5 * max(med, o['doaBinDeg']):
                    continue
                near = near[abs(width - med) <= tol]
                dt = wins[near, 3] - second
                if near.size < 4 or not (np.any(dt < 0) and np.any(dt > 0)):
                    continue
                pivot = centers[near[0]]
                angle = _circular_delta(centers[near] - pivot)
                i, j = np.triu_indices(near.size, 1)
                slope = np.median((angle[i] - angle[j]) / (dt[i] - dt[j]))
                residual = angle - slope * dt
                mid = np.median(residual)
                if np.median(abs(residual - mid)) <= o['doaBandwidthDeg']:
                    refs[idx], ref_width[idx], tolerance[idx] = (pivot + mid) % 360, med, tol
            here = np.flatnonzero(sec == second) + begin
            block = rows[edges[here[0]]:edges[here[-1] + 1]]
            for w in here:
                idx = np.searchsorted(ids, wins[w, 4])
                if not np.isfinite(refs[idx]) or not (widths[w] > ref_width[idx] + tolerance[idx]):
                    continue
                ix = rows[edges[w]:edges[w + 1]]
                angle = angles[ix].astype(float)
                distance = abs(_circular_delta(angle - refs[idx]))
                others = np.flatnonzero(np.isfinite(refs) & (ids != ids[idx]))
                errors = abs(_circular_delta(angle[:, None] - refs[others]))
                inside = errors <= ref_width[others] / 2 + o['doaBinDeg']
                for col, dest in enumerate(others):
                    move = ((result[ix] == ids[idx]) & (inside.sum(axis=1) == 1) & inside[:, col]
                            & (distance > (ref_width[idx] + tolerance[idx]) / 2 + o['doaBinDeg'])
                            & (distance - errors[:, col] > o['doaLinkMarginDeg']))
                    moving = ix[move]
                    if moving.size < o['doaMinSubBandPulses']:
                        continue
                    stay = block[(result[block] == ids[idx]) & ~np.isin(block, moving)]
                    if stay.size < o['doaMinSubBandPulses']:
                        continue
                    c1, w1 = _profile(angles[stay])
                    c2, w2 = _profile(angles[np.r_[block[result[block] == ids[dest]], moving]])
                    if (abs(w1 - ref_width[idx]) > tolerance[idx] or abs(w2 - ref_width[dest]) > tolerance[dest]
                            or abs(_circular_delta(c1 - refs[idx])) > o['doaBandwidthDeg']
                            or abs(_circular_delta(c2 - refs[dest])) > o['doaBandwidthDeg']):
                        continue
                    result[moving] = ids[dest]
                    reason[moving] = 3
                    scene, family, station, when, source = wins[w]
                    changes.append((scene, family, station, when, source, ids[dest], moving.size,
                                    widths[w], ref_width[idx], w1, w2, ref_width[dest]))
    return result, reason, pd.DataFrame(changes, columns=AUDIT_COLUMNS)
