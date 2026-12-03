"""Confirm candidate merges using waveform, DOA and measured delay evidence."""

from itertools import combinations

import numpy as np
import pandas as pd

from .rhythm_review import extract_intra_cluster_pairs
from .split_dtoa_streams import _angular_offsets
from .stage2 import _circular_delta


DEFAULTS = dict(unassocMinOverlapSec=5.0, tdoaMarginUs=0.8, doaMinBandPulses=12,
                doaMinSubBandPulses=24, priLookaheadPulses=6, unassocParam1Scale=25.0,
                unassocParam2Scale=0.25, doaBandwidthDeg=0.85, doaLinkBaseGateDeg=4.0)
COLUMNS = ('scenario_id coarse_id left_a right_a upstream_a bearing_stations bearing_windows '
           'tdoa_windows tdoa_close_fraction tdoa_close_seconds tdoa_split_blocks '
           'persistent_tdoa_split accepted reason').split()


def _bearing_profile(a, rows, minimum):
    angles = a['doa_deg'][rows].astype(float)
    seconds = np.floor(a['toa_us'][rows] / 1e6)
    valid = np.isfinite(angles) & np.isfinite(seconds)
    data = pd.DataFrame(dict(station=a['platform_id'][rows[valid]], sec=seconds[valid], angle=angles[valid]))
    result = {}
    for key, group in data.groupby(['station', 'sec']):
        if len(group) >= minimum:
            pivot, offset = _angular_offsets(group['angle'].to_numpy())
            result[key] = pivot + np.median(offset)
    return result


def _compare_bearings(a, b, o, minimum, block):
    stations = {}
    for s, t in a.keys() & b.keys():
        stations.setdefault(s, []).append((t, abs(_circular_delta(a[s, t] - b[s, t]))))
    supporting = windows = 0
    conflict = False
    for sequence in stations.values():
        t, err = np.asarray(sequence).T
        windows += len(err)
        if len(err) < minimum:
            continue
        close = err <= o['doaBandwidthDeg']
        if close.sum() >= minimum and np.median(err) <= o['doaBandwidthDeg'] and len(np.unique(t[close] // block)) >= 2:
            supporting += 1
        apart = err > o['doaLinkBaseGateDeg']
        conflict |= apart.sum() >= minimum and apart.mean() >= 0.25
    return supporting, windows, conflict


def _delay_profiles(a, labels, pairs, minimum):
    first, second = pairs.T
    platform = a['platform_id']
    time = a['toa_us']
    valid = ((labels[first] > 0) & (labels[first] == labels[second])
             & (a['scenarioCode'][first] == a['scenarioCode'][second])
             & (platform[first] != platform[second]) & np.isfinite(time[first]) & np.isfinite(time[second]))
    first, second = first[valid], second[valid]
    swap = platform[first] > platform[second]
    first[swap], second[swap] = second[swap], first[swap]
    data = pd.DataFrame(dict(target=labels[first], sa=platform[first], sb=platform[second],
                             sec=np.floor(time[first] / 1e6), delay=time[second] - time[first]))
    result = {}
    for (target, sa, sb, sec), group in data.groupby(['target', 'sa', 'sb', 'sec']):
        if len(group) >= minimum:
            delay = group['delay'].to_numpy()
            width = np.diff(np.percentile(delay, [10, 90], method='hazen'))[0]
            result.setdefault(target, {})[sa, sb, sec] = (np.median(delay), width)
    return result


def _compare_delays(a, b, close_us, split_us, block):
    times = set()
    close = 0
    splits = {}
    shared = a.keys() & b.keys()
    for key in shared:
        left, right = a[key], b[key]
        gap = abs(left[0] - right[0])
        sec = key[2]
        if gap <= close_us:
            close += 1
            times.add(sec)
        if gap > max(split_us, 2 * max(left[1], right[1])):
            k = key[:2] + (sec // block,)
            splits[k] = splits.get(k, 0) + 1
    return (len(shared), close / max(1, len(shared)), len(times), len({t // block for t in times}),
            len({k[2] for k, count in splits.items() if count >= 3}))


def consolidate_candidate_splits(a, coarse, upstream, labels, options=None, pairs=None):
    o = DEFAULTS | (options or {})
    result = labels.copy()
    audit = []
    minimum = int(np.ceil(o['unassocMinOverlapSec']))
    block = max(2 * minimum, 1)
    close_us = 0.25 * o['tdoaMarginUs']
    split_us = min(close_us, 0.08)
    for scene in np.unique(a['scenarioCode'][labels > 0]):
        mask = (a['scenarioCode'] == scene) & (result > 0)
        ids = np.unique(result[mask])
        pulse_rows = [np.flatnonzero(mask & (result == target)) for target in ids]
        family, source = np.zeros(len(ids), dtype=int), np.zeros(len(ids), dtype=int)
        for i, rows in enumerate(pulse_rows):
            counts = np.bincount(upstream[rows])
            major = counts.argmax()
            c = coarse[rows[0]]
            if c > 0 and np.all(coarse[rows] == c) and major > 0 and counts[major] > len(rows)/2:
                family[i], source[i] = c, major
        # The column is the outer loop, matching MATLAB's column-major find(triu(...)).
        candidates = [(i, j) for j in range(len(ids)) for i in range(j)
                      if source[i] > 0 and source[i] == source[j] and family[i] == family[j]]
        if not candidates:
            continue
        eligible = np.unique(candidates)
        profiles = {}
        for i in eligible:
            rows = pulse_rows[i]
            param = [np.percentile(a[key][rows].astype(float), [10, 50, 90], method='hazen')
                     for key in ('param1', 'param2')]
            profiles[i] = (*param, _bearing_profile(a, rows, max(o['doaMinBandPulses'], o['doaMinSubBandPulses'])))
        labels_for_pairs = np.where(mask & np.isin(result, ids[eligible]), result, 0)
        scene_pairs = extract_intra_cluster_pairs(a, labels_for_pairs, o) if pairs is None else pairs
        delays = _delay_profiles(a, labels_for_pairs, scene_pairs, max(5, o['priLookaheadPulses'] + 2))
        compatible = np.zeros((len(ids), len(ids)), dtype=bool)
        scores = []
        for i, j in candidates:
            rf_a, pw_a, bearing_a = profiles[i]
            rf_b, pw_b, bearing_b = profiles[j]
            same_wave = (np.isfinite(np.r_[rf_a, rf_b, pw_a, pw_b]).all()
                         and abs(rf_a[1] - rf_b[1]) <= o['unassocParam1Scale']
                         and max(pw_a[0], pw_b[0]) <= min(pw_a[-1], pw_b[-1])
                         and abs(pw_a[1] - pw_b[1]) <= 2 * o['unassocParam2Scale'])
            supporting, windows, conflict = _compare_bearings(bearing_a, bearing_b, o, minimum, block)
            count, fraction, seconds, time_blocks, splits = _compare_delays(delays.get(ids[i], {}), delays.get(ids[j], {}),
                                                                           close_us, split_us, block)
            persistent = splits >= 2
            accept = (same_wave and supporting >= 2 and not conflict and seconds >= minimum
                      and time_blocks >= 2 and fraction >= 0.75 and not persistent)
            if persistent:
                reason = 'repeated_measured_tdoa_split'
            elif not same_wave:
                reason = 'waveform_incompatible'
            elif conflict:
                reason = 'bearing_conflict'
            elif accept:
                reason = 'common_upstream_and_compatible_measurements'
            else:
                reason = 'insufficient_compatible_measurements'
            compatible[i, j] = compatible[j, i] = accept
            scores.append(1 - fraction)
            audit.append((a['scenarios'][scene - 1], family[i], ids[i], ids[j], source[i], supporting, windows,
                          count, fraction, seconds, splits, persistent, accept, reason))
        parent = np.arange(len(ids))
        for k in np.argsort(scores, kind='stable'):
            i, j = parent[list(candidates[k])]
            if i != j and compatible[np.ix_(parent == i, parent == j)].all():
                parent[parent == max(i, j)] = min(i, j)
        if len(np.unique(parent)) < len(ids):
            new_ids = np.unique(parent, return_inverse=True)[1] + 1
            for rows, target in zip(pulse_rows, new_ids):
                result[rows] = target
    return result, pd.DataFrame(audit, columns=COLUMNS)
