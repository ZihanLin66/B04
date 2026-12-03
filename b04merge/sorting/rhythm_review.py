"""Observation-only single-station and cross-station TOA review."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .stage3 import wgs84_ecef


DEFAULTS = dict(lightSpeedMps=299792458.0, tdoaExtraGuardUs=8.0,
                tdoaPairParam1Tol=1.5, tdoaPairParam2Tol=0.25)
AUDIT_COLUMNS = ['scenario_code', 'coarse_id', 'interval_us', 'reference_components',
                 'owner_a', 'owner_fraction']


def _round_matlab(values):
    # Splitting integral and fractional parts avoids rounding just-below-half upward.
    whole, magnitude = np.modf(np.abs(values))
    return np.copysign(magnitude + (whole >= 0.5), values)


def _recurring_intervals(times):
    delta = _round_matlab(np.diff(times))
    if not delta.size:
        return delta
    ends = np.r_[0, np.flatnonzero(np.diff(delta)) + 1, len(delta)]
    values, lengths = delta[ends[:-1]], np.diff(ends)
    keep = (lengths >= 4) & (values >= 5) & (values <= 5000)
    distinct, groups = np.unique(values[keep], return_inverse=True)
    return distinct[np.bincount(groups, lengths[keep]) >= 100]


def _components(times, gaps):
    distinct, first = np.unique(times, return_index=True)
    midpoints = distinct[:-1] + np.diff(distinct) / 2
    total = len(times)
    left = []
    right = []
    for gap in gaps:
        expected = times + gap
        neighbor = first[np.searchsorted(midpoints, expected, side='right')]
        matched = np.flatnonzero(abs(times[neighbor] - expected) <= 0.01)
        mate = neighbor[matched]
        forward = times[matched] + gap
        backward = times[mate] - gap
        unique = ((mate == 0) | (abs(times[np.maximum(mate - 1, 0)] - forward) > 0.01))
        unique &= ((mate == total - 1) | (abs(times[np.minimum(mate + 1, total - 1)] - forward) > 0.01))
        unique &= ((matched == 0) | (abs(times[np.maximum(matched - 1, 0)] - backward) > 0.01))
        unique &= ((matched == total - 1)
                   | (abs(times[np.minimum(matched + 1, total - 1)] - backward) > 0.01))
        left.append(matched[unique])
        right.append(mate[unique])
    sources = np.concatenate(left)
    destinations = np.concatenate(right)
    graph = csr_matrix((np.ones(len(sources), dtype=np.int8), (sources, destinations)),
                       shape=(total, total))
    n_components, component = connected_components(graph, directed=False)
    gap_index = np.repeat(np.arange(len(gaps)), [len(part) for part in left])
    counts = csr_matrix((np.ones(len(sources), dtype=np.int32), (component[sources], gap_index)),
                        shape=(n_components, len(gaps)))
    return component, counts


def review_station_toa(a, coarse, before):
    labels = before.copy()
    evidence = np.zeros_like(before)
    audit = []
    times, platform, scenes = (a[field] for field in ('toa_us', 'platform_id', 'scenarioCode'))
    for scene in np.unique(scenes):
        usable = (scenes == scene) & (coarse > 0) & np.isfinite(times)
        if not usable.any():
            continue
        lo, hi = times[usable].min(), times[usable].max()
        split = lo + (hi - lo) / 2
        whole_second = _round_matlab(split / 1e6) * 1e6
        if lo < whole_second < hi:
            split = whole_second
        for family in np.unique(coarse[usable]):
            rows = np.flatnonzero(usable & (coarse == family))
            ids = np.unique(before[rows])
            ids = ids[ids > 0]
            if len(ids) < 2:
                continue
            blocks = []
            candidates = []
            for site in np.unique(platform[rows]):
                local = rows[platform[rows] == site]
                local = local[np.argsort(times[local], kind='stable')]
                cut = np.searchsorted(times[local], split)
                blocks.append((local[:cut], local[cut:]))
                candidates.append(_recurring_intervals(times[local[:cut]]))
            gaps, sources = np.unique(np.concatenate(candidates), return_counts=True)
            gaps = gaps[sources >= min(2, len(blocks))]
            if not gaps.size:
                continue

            votes = np.zeros((len(blocks), len(gaps), len(ids)), dtype=np.int64)
            for index, (ref, _) in enumerate(blocks):
                if not ref.size:
                    continue
                component, counts = _components(times[ref], gaps)
                valid = before[ref] > 0
                group = np.searchsorted(ids, before[ref][valid])
                freq = csr_matrix((np.ones(len(group)), (component[valid], group)),
                                  shape=(counts.shape[0], len(ids)))
                owner = np.asarray(freq.argmax(axis=1)).ravel()
                trusted = (freq.max(axis=1).toarray().ravel() >= 0.85 * np.bincount(component))
                trusted &= np.asarray(counts.sum(axis=1)).ravel() >= 20
                for g in range(len(gaps)):
                    use = trusted & (counts[:, [g]].toarray().ravel() >= 4)
                    votes[index, g] = np.bincount(owner[use], minlength=len(ids))
            combined = votes.sum(axis=0)
            support = combined.sum(axis=1)
            winner = combined.argmax(axis=1)
            fraction = combined.max(axis=1) / np.maximum(support, 1)
            reliable = (support >= 20) & (fraction >= 0.90)
            site_support = votes.sum(axis=2)
            agree = votes[:, np.arange(len(gaps)), winner]
            reliable &= ((site_support < 20) | (agree >= 0.75 * site_support)).all(axis=0)
            owner = np.where(reliable, ids[winner], 0)
            audit.extend(zip(np.repeat(scene, len(gaps)), np.repeat(family, len(gaps)),
                             gaps, support, owner, fraction))
            if not reliable.any():
                continue
            gaps, owner = gaps[support >= 20], owner[support >= 20]
            valid_owners = np.unique(owner[owner > 0])
            for station_blocks in blocks:
                for ix in station_blocks:
                    if not ix.size:
                        continue
                    component, counts = _components(times[ix], gaps)
                    choice = np.zeros(counts.shape[0], dtype=before.dtype)
                    competing = np.zeros_like(choice, dtype=np.int32)
                    for target in valid_owners:
                        strength = np.asarray(counts[:, owner == target].sum(axis=1)).ravel()
                        choice[strength >= 4] = target
                        competing += strength > 0
                    choice[competing != 1] = 0
                    proposed = choice[component]
                    movable = (before[ix] == 0) | (before[ix] == proposed) | np.isin(before[ix], valid_owners)
                    evidence[ix[movable]] = proposed[movable]
    use = evidence > 0
    labels[use] = evidence[use]
    return labels, evidence, pd.DataFrame(audit, columns=AUDIT_COLUMNS)


def _match_runs(a, first, second, limit, o, max_candidates=None):
    times = a['toa_us']
    ta, tb = times[first], times[second]
    lo_target = ta - limit
    lo = np.searchsorted(tb, lo_target - np.spacing(abs(lo_target)), side='right')
    hi = np.searchsorted(tb, ta + limit, side='right')
    counts = hi - lo
    maximum = counts.max(initial=0)
    empty = (np.empty(0, dtype=np.intp),) * 3
    if maximum == 0 or (max_candidates is not None and maximum > max_candidates):
        return empty
    left, right = [], []
    p1, p2 = a['param1'], a['param2']
    for offset in range(maximum):
        i = np.flatnonzero(counts > offset)
        j = lo[i] + offset
        xi, xj = first[i], second[j]
        good = ((abs(p1[xi] - p1[xj]) <= o['tdoaPairParam1Tol'])
                & (abs(p2[xi] - p2[xj]) <= o['tdoaPairParam2Tol']))
        left.append(i[good])
        right.append(j[good])
    i, j = np.concatenate(left), np.concatenate(right)
    if not i.size:
        return empty
    good = (np.bincount(i, minlength=len(ta))[i] == 1) & (np.bincount(j, minlength=len(tb))[j] == 1)
    positions = np.flatnonzero(good)
    if len(positions) < 5:
        return empty
    positions = positions[np.argsort(i[positions], kind='stable')]
    i, j = i[positions], j[positions]
    da, db = np.diff(ta[i]), np.diff(tb[j])
    chain = np.r_[0, np.cumsum((da <= 0) | (db <= 0) | (da > 5000) | (abs(da - db) > 0.01))]
    keep = np.bincount(chain)[chain] >= 5
    return first[i[keep]], second[j[keep]], np.unique(chain[keep], return_inverse=True)[1]


def _station_pair_runs(a, rows, o, max_candidates=None):
    platform = a['platform_id']
    blocks, centers, radii = [], [], []
    for site in np.unique(platform[rows]):
        local = rows[platform[rows] == site]
        blocks.append(local[np.argsort(a['toa_us'][local], kind='stable')])
        xyz, _, _ = wgs84_ecef(a['sensor_lat_deg'][local], a['sensor_lon_deg'][local],
                               a['sensor_height_m'][local])
        centers.append(xyz.mean(axis=0))
        radii.append(np.linalg.norm(xyz - centers[-1], axis=1).max())
    for left, right in combinations(range(len(blocks)), 2):
        span = np.linalg.norm(centers[left] - centers[right]) + radii[left] + radii[right]
        guard = span * 1e6 / o['lightSpeedMps'] + o['tdoaExtraGuardUs']
        if np.isfinite(guard):
            first, second, run = _match_runs(a, blocks[left], blocks[right], guard, o, max_candidates)
            if run.size:
                yield first, second, run


def cross_station_rhythm(a, coarse, prior, anchors, options=None):
    o = DEFAULTS | (options or {})
    labels = prior.copy()
    proposal = np.zeros_like(prior)
    conflict = np.zeros(len(prior), dtype=bool)
    support = np.zeros(len(prior), dtype=np.uint8)
    anchored_partner = conflict.copy()
    raw_pairs = []
    for scene in np.unique(a['scenarioCode']):
        valid = (a['scenarioCode'] == scene) & (coarse > 0) & np.isfinite(a['toa_us'])
        for family in np.unique(coarse[valid]):
            rows = np.flatnonzero(valid & (coarse == family))
            known = np.unique(anchors[rows])
            known = known[known > 0]
            for left, right, run in _station_pair_runs(a, rows, o):
                count = np.bincount(run)
                decision = np.zeros(len(count), dtype=prior.dtype)
                any_anchor = np.bincount(run, (anchors[left] > 0).astype(int) + (anchors[right] > 0))
                for target in np.union1d(prior[left], prior[right]):
                    if target == 0:
                        continue
                    na = np.bincount(run, prior[left] == target)
                    nb = np.bincount(run, prior[right] == target)
                    n = np.bincount(run, (anchors[left] == target).astype(int) + (anchors[right] == target))
                    agree = (np.minimum(na, nb) >= 0.8 * count) & (np.maximum(na, nb) == count)
                    decision[(n == any_anchor) & ((n >= 4) | agree)] = target
                wanted = decision[run]
                use = wanted > 0
                left, right, wanted = left[use], right[use], wanted[use]
                anchored_partner[left] |= anchors[right] == wanted
                anchored_partner[right] |= anchors[left] == wanted
                for side in (left, right):
                    support[side] += 1
                    conflict[side] |= (proposal[side] > 0) & (proposal[side] != wanted)
                    proposal[side] = wanted
                if left.size:
                    raw_pairs.append(np.column_stack((left, right)).astype(np.uint32))
            one_sided = np.isin(prior[rows], known) ^ np.isin(proposal[rows], known)
            proposal[rows[one_sided & (prior[rows] > 0)]] = 0
    proposal[conflict | ((anchors > 0) & (anchors != proposal))] = 0
    proposal[(prior != proposal) & ~anchored_partner & (support < 2)] = 0
    use = proposal > 0
    labels[use] = proposal[use]
    pairs = np.concatenate(raw_pairs, axis=0) if raw_pairs else np.empty((0, 2), dtype=np.uint32)
    first, second = proposal[pairs].T
    return labels, proposal, pairs[(first > 0) & (first == second)]


def extract_intra_cluster_pairs(a, labels, options=None):
    o = DEFAULTS | (options or {})
    pieces = []
    for scene in np.unique(a['scenarioCode'][labels > 0]):
        valid = (a['scenarioCode'] == scene) & (labels > 0) & np.isfinite(a['toa_us'])
        for target in np.unique(labels[valid]):
            rows = np.flatnonzero(valid & (labels == target))
            for left, right, _ in _station_pair_runs(a, rows, o, max_candidates=64):
                pieces.append(np.column_stack((left, right)).astype(np.uint32))
    return np.concatenate(pieces, axis=0) if pieces else np.empty((0, 2), dtype=np.uint32)
