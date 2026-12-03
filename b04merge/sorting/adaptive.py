"""Fit adaptive A-component counts with observable parameter and bearing profiles."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from .stage2 import _circular_kde_split
from .stage4 import hungarian_assign


_DEFAULTS = {
    "airborneHeightM": 100.0, "airborneDoaGateDeg": 3.0, "surfaceDoaGateDeg": 5.2,
    "doaBinDeg": 0.25, "doaBandwidthDeg": 0.85, "doaNarrowBandwidthDeg": 0.42,
    "doaValleyRatio": 0.62, "doaMinSubBandPulses": 24, "coarseCandidateMinWindows": 6,
    "coarseUniqueMarginDeg": 2.0, "fixedBMinCoverage": 0.50,
    "fixedBMinAgreement": 2 / 3, "fixedBMinSupportingStations": 2,
}
_COUNT_COLUMNS = ("scenario_id", "coarse_id", "seed_tracks", "simultaneous_bands", "unexplained_bands", "proposed_count")


def fixed_count_sorting(a, old_a, k, previous_b=None, grid=None, prioritize_fit=False,
                        coarse=None, bands=None, options=None):
    """Return (labels, unconstrained, peak audit, track map, count audit)."""
    n = a["numPulses"]
    old_a = np.asarray(old_a).ravel()
    if not np.isscalar(k) or not np.isfinite(k) or not 0 <= k <= 65535 or int(k) != k:
        raise ValueError("k must be an integer between 0 and 65535")
    k = int(k)
    if old_a.size != n:
        raise ValueError("Old labels must align with input rows.")
    previous_b = np.zeros(n, dtype=np.int32) if previous_b is None else np.asarray(previous_b).ravel()
    grid = pd.DataFrame() if grid is None else grid
    coarse = None if coarse is None or not np.size(coarse) else np.asarray(coarse).ravel()
    bands = pd.DataFrame() if bands is None else bands
    count_options = _DEFAULTS | (options or {})
    labels = np.zeros(n, dtype=np.uint16)
    initial = np.zeros_like(labels)
    audit = []
    track_map = []
    count_rows = []

    for code, scene in enumerate(a["scenarios"], start=1):
        in_scene = a["scenarioCode"] == code
        if coarse is not None:
            in_scene &= coarse > 0
        rows = np.flatnonzero(in_scene)
        if not rows.size and k == 0:
            continue
        if rows.size < k:
            raise ValueError("Fewer observations than requested clusters in a scene.")
        scene_grid = grid if grid.empty else grid[grid["scenario_id"] == scene]
        local_coarse = None if coarse is None else coarse[rows]

        count = k
        counts = []
        if k == 0:
            if local_coarse is None:
                raise ValueError("Adaptive counts require coarse IDs.")
            for family in np.unique(local_coarse):
                subset = rows[local_coarse == family]
                family_bands = bands
                if not bands.empty:
                    family_bands = bands[(bands["scenario_id"] == scene) & (bands["coarse_id"] == family)]
                proposed, evidence = _estimate_count(
                    a, subset, old_a[subset], previous_b[subset], scene_grid, prioritize_fit, family_bands, count_options
                )
                counts.append((family, proposed))
                count_rows.append((scene, family, *evidence, proposed))
                count += proposed
            if count == 0:
                continue
            if count > np.iinfo(np.uint16).max:
                raise ValueError("Too many fitted groups.")

        fit, unconstrained, detail, track = _fit_scene(
            a, rows, old_a[rows], count, previous_b[rows], scene_grid, prioritize_fit, k == 0, local_coarse
        )
        labels[rows], initial[rows] = fit, unconstrained
        detail["refit_coarse_id"] = np.uint16(0)
        detail_parts = [detail]

        for family, proposed in counts:
            family_rows = rows[local_coarse == family]
            old = labels[family_rows]
            ids = np.unique(old[old > 0])
            if ids.size >= proposed:
                continue
            fit, unconstrained, refit, seeds = _fit_scene(
                a, family_rows, old_a[family_rows], proposed, previous_b[family_rows], scene_grid,
                prioritize_fit, True, coarse[family_rows], narrow_check=True,
            )
            if seeds.size <= ids.size:
                continue

            remap = np.zeros(seeds.size, dtype=np.intp)
            shared = (old > 0) & (fit > 0)
            if shared.any():
                overlap = np.zeros((ids.size, seeds.size))
                np.add.at(overlap, (np.searchsorted(ids, old[shared]), fit[shared] - 1), 1)
                match, _ = hungarian_assign(1 - overlap / overlap.sum(), 1)
                matched = match > 0
                remap[match[matched] - 1] = ids[matched]
            fresh = remap == 0
            new_length = track.size + np.count_nonzero(fresh)
            if new_length > np.iinfo(np.uint16).max:
                raise ValueError("Too many final A groups.")
            remap[fresh] = np.arange(track.size + 1, new_length + 1)
            lut = np.r_[0, remap].astype(np.uint16)
            labels[family_rows], initial[family_rows] = lut[fit], lut[unconstrained]
            track = np.pad(track, (0, new_length - track.size))
            track[ids - 1] = 0
            track[remap - 1] = seeds
            refit["refit_coarse_id"] = np.uint16(family)
            detail_parts.append(refit)

        track_map.append(pd.DataFrame({
            "scenario_id": scene, "final_a": np.arange(1, track.size + 1, dtype=float), "seed_b": track,
        }))
        detail = pd.concat(detail_parts, ignore_index=True)
        detail["scenario_id"] = scene
        audit.append(detail)

    return (
        labels, initial,
        pd.concat(audit, ignore_index=True) if audit else pd.DataFrame(),
        pd.concat(track_map, ignore_index=True) if track_map else pd.DataFrame(),
        pd.DataFrame(count_rows, columns=_COUNT_COLUMNS) if count_rows else pd.DataFrame(),
    )


def _sample_rows(n):
    """Reproduce sort(randperm(RandStream('mt19937ar','Seed',132), n, min(400000,n)))."""
    size = 400_000
    if n <= size:
        return np.arange(n, dtype=np.intp)

    rng = np.random.RandomState(132)
    selected = np.empty(size, dtype=np.intp)
    if 4 * size >= n:
        # Dense sampling selects an increasing sequence with an inverse CDF.
        # The intervening uniform draws permute it and disappear after sort.
        draws = rng.random_sample(2 * size)[::2]
        remaining = n
        for index, probability in enumerate(draws):
            wanted = size - index
            cumulative = wanted / remaining
            while probability > cumulative:
                remaining -= 1
                cumulative += (1 - cumulative) * (wanted / remaining)
            selected[index] = n - remaining
            remaining -= 1
        return selected

    # Sparse selection swaps the drawn slot out with the last eligible slot.
    # Store only positions whose contents differ from the implicit identity.
    tail = n - 1
    swaps = {}
    draws = (rng.random_sample(size) * np.arange(n, n - size, -1)).astype(np.intp)
    for index, location in enumerate(draws.tolist()):
        selected[index] = swaps.get(location, location)
        swaps[location] = swaps.pop(tail, tail)
        tail -= 1
    selected.sort()
    return selected


def _windows(platform, toa):
    seconds = np.floor(toa / 1e6)
    order = np.lexsort((seconds, platform))
    sites, ticks = platform[order], seconds[order]
    starts = np.r_[True, (sites[1:] != sites[:-1]) | (ticks[1:] != ticks[:-1])]
    groups = np.empty(order.size, dtype=np.intp)
    groups[order] = np.cumsum(starts) - 1
    return groups, sites[starts], ticks[starts], order, np.r_[np.flatnonzero(starts), order.size]


def _window_lookup(stations, seconds):
    return {(station, second): index for index, (station, second) in enumerate(zip(stations, seconds))}


def _signed_error(angle, theory):
    return (angle - theory + 180) % 360 - 180


def _group_track_fit(angle, windows, theory, stations, gate, o):
    active, group = np.unique(windows, return_inverse=True)
    theory = theory[active]
    window_gate = gate[active]
    sites, site = np.unique(stations[active], return_inverse=True)
    count = np.bincount(group)
    order = np.argsort(group, kind="stable")
    starts = np.cumsum(count)[:-1]
    minimum_agreement = o["fixedBMinAgreement"]
    passed = []
    for j in range(theory.shape[1]):
        valid = np.isfinite(theory[:, j])
        covered = count[valid].sum()
        if not covered or covered / angle.size < o["fixedBMinCoverage"]:
            continue
        error = np.abs(_signed_error(angle, theory[group, j]))
        hit = error <= window_gate[group]
        wins = valid & (np.bincount(group, weights=hit) / count >= minimum_agreement)
        if np.count_nonzero(hit) / covered < minimum_agreement or wins.sum() / valid.sum() < minimum_agreement:
            continue
        site_coverage = np.bincount(site, weights=valid, minlength=sites.size)
        site_wins = np.bincount(site, weights=wins, minlength=sites.size)
        supported = (site_wins >= minimum_agreement * np.maximum(site_coverage, 1)) & (site_coverage >= 3)
        if np.count_nonzero(supported) >= o["fixedBMinSupportingStations"]:
            window_errors = np.split(error[order], starts)
            residual = np.median([np.median(window_errors[i]) for i in np.flatnonzero(valid)])
            passed.append((residual, j + 1))
    passed.sort()
    if passed and (len(passed) == 1 or passed[1][0] - passed[0][0] >= o["coarseUniqueMarginDeg"]):
        return passed[0][1]
    return 0


def _track_evidence(a, rows, sample, windows, stations, seconds, previous_b, grid, k, old_a, prioritize_fit):
    tracks = np.zeros(k, dtype=np.int32)
    anchors = np.zeros(sample.size, dtype=np.intp)
    gate = np.zeros(seconds.size)
    group_track = np.zeros(int(old_a.max()) + 1, dtype=np.intp)
    if grid.empty:
        return tracks, np.empty((seconds.size, 0)), gate, anchors, group_track
    o = _DEFAULTS
    sample_windows = windows[sample]
    prior = previous_b[sample]
    angle = a["doa_deg"][rows[sample]].astype(float)
    airborne = a["sensor_height_m"][rows[sample]] >= o["airborneHeightM"]
    sample_stations = stations[sample_windows]
    for site in np.unique(stations):
        at_site = sample_stations == site
        is_airborne = at_site.any() and np.median(airborne[at_site]) >= 0.5
        gate[stations == site] = o["airborneDoaGateDeg" if is_airborne else "surfaceDoaGateDeg"]

    track_ids = np.unique(grid["b_track_id"])
    theta = np.full((seconds.size, track_ids.size), np.nan)
    support = np.zeros(track_ids.size, dtype=np.intp)
    lookup = _window_lookup(stations, seconds)
    for j, track_id in enumerate(track_ids):
        track_rows = grid[grid["b_track_id"] == track_id].drop_duplicates(["platform_id", "second"])
        for row in track_rows.itertuples(index=False):
            window = lookup.get((row.platform_id, row.second))
            if window is not None:
                theta[window, j] = row.theo_doa_deg
        error = _signed_error(angle, theta[sample_windows, j])
        hit = (prior == track_id) & (np.abs(error) <= gate[sample_windows])
        if not hit.any():
            continue
        hit_windows = sample_windows[hit]
        group_order = np.argsort(hit_windows, kind="stable")
        hit_ids, counts = np.unique(hit_windows, return_counts=True)
        splits = np.split(error[hit][group_order], np.cumsum(counts)[:-1])
        sampled = counts >= 3
        sampled_windows = hit_ids[sampled]
        bias = np.array([np.median(splits[i]) for i in np.flatnonzero(sampled)])
        sampled_sites = stations[sampled_windows]
        supported_sites = 0
        for site in np.unique(sampled_sites):
            at_site = sampled_sites == site
            if at_site.sum() >= 3 and np.median(np.abs(bias[at_site])) <= np.median(gate[sampled_windows[at_site]]) / 4:
                supported_sites += 1
        if supported_sites >= 2:
            support[j] = hit.sum()

    groups, group_inverse = np.unique(old_a[sample], return_inverse=True)
    group_fit = np.zeros(groups.size, dtype=np.intp)
    if prioritize_fit:
        ordered = np.argsort(group_inverse, kind="stable")
        members = np.split(ordered, np.cumsum(np.bincount(group_inverse))[:-1])
        for group, indices in enumerate(members):
            if groups[group] > 0 and indices.size >= o["doaMinSubBandPulses"]:
                fitted = _group_track_fit(angle[indices], sample_windows[indices], theta, stations, gate, o)
                group_fit[group] = fitted
                if fitted:
                    support[fitted - 1] += indices.size

    ranked = np.argsort(-support, kind="stable")
    chosen = np.sort(ranked[support[ranked] > 0][:k])
    tracks[:chosen.size] = track_ids[chosen]
    theory = theta[:, chosen]
    for position, source in enumerate(chosen):
        error = np.abs(_signed_error(angle, theory[sample_windows, position]))
        anchors[(prior == tracks[position]) & (error <= gate[sample_windows])] = position + 1
        group_track[groups[group_fit == source + 1].astype(np.intp)] = position + 1
    return tracks, theory, gate, anchors, group_track


def _estimate_count(a, rows, old_a, previous_b, grid, prioritize_fit, bands, o):
    sample = _sample_rows(rows.size)
    windows, stations, seconds, _, _ = _windows(a["platform_id"][rows], a["toa_us"][rows])
    capacity = grid["b_track_id"].nunique() if not grid.empty else 0
    track, theory, gate, _, _ = _track_evidence(
        a, rows, sample, windows, stations, seconds, previous_b, grid, capacity, old_a, prioritize_fit
    )
    tracked = np.count_nonzero(track)
    observed, unexplained = 0, 0
    if not bands.empty:
        lookup = _window_lookup(stations, seconds)
        multiplicity = np.zeros(seconds.size)
        free = np.zeros(seconds.size)
        for band in bands[bands["pulse_count"] >= o["doaMinSubBandPulses"]].itertuples(index=False):
            window = lookup.get((band.platform_id, band.second))
            if window is None:
                continue
            multiplicity[window] += 1
            errors = np.abs(_signed_error(band.center_deg, theory[window, :tracked]))
            if not np.any(errors <= gate[window]):
                free[window] += 1
        for station in np.unique(stations):
            here = stations == station
            rank = min(int(o["coarseCandidateMinWindows"]), np.count_nonzero(here))
            observed = max(observed, np.sort(multiplicity[here])[-rank])
            unexplained = max(unexplained, np.sort(free[here])[-rank])
    return min(sample.size, max(1, int(observed), tracked + int(unexplained))), (tracked, observed, unexplained)


class _Features(NamedTuple):
    freq: np.ndarray
    width: np.ndarray
    group: np.ndarray
    angle: np.ndarray
    context: np.ndarray
    fraction: np.ndarray

    def take(self, rows):
        return _Features(*(values[rows] for values in self))


def _round_matlab(values):
    fraction, integer = np.modf(values)
    return integer + np.sign(fraction) * (np.abs(fraction) >= 0.5)


def _fit_scene(a, rows, old_a, k, previous_b, grid, prioritize_fit, adaptive, coarse, narrow_check=False):
    n = rows.size
    sample = _sample_rows(n)
    p1 = a["param1"][rows].astype(float)
    p2 = a["param2"][rows].astype(float)
    angle = a["doa_deg"][rows].astype(float)
    toa = a["toa_us"][rows]
    for values in (p1, p2, angle, toa):
        if not np.isfinite(values).all():
            raise ValueError("Fixed-count refinement requires finite param1, param2, DOA and TOA.")
    freq = np.unique(_round_matlab(p1 / 2), return_inverse=True)[1].astype(np.uint32)
    width = np.unique(_round_matlab(p2 * 10), return_inverse=True)[1].astype(np.uint32)
    group = np.unique(old_a, return_inverse=True)[1].astype(np.uint32)
    platform = a["platform_id"][rows]
    site = np.unique(platform, return_inverse=True)[1]
    time = (toa - toa.min()) / 1e7
    time_bins = np.floor(time)
    context_count = int(time_bins.max()) + 2
    features = _Features(
        freq, width, group, (_round_matlab(angle) % 360).astype(np.uint16),
        (site * context_count + time_bins).astype(np.uint32), (time - time_bins).astype(np.float32),
    )
    dims = (int(freq.max()) + 1, int(width.max()) + 1, int(group.max()) + 1, (int(site.max()) + 1) * context_count)
    windows, stations, seconds, order, edges = _windows(platform, toa)
    track, theory, gate, anchors, group_track = _track_evidence(
        a, rows, sample, windows, stations, seconds, previous_b, grid, k, old_a, prioritize_fit
    )
    tracked = np.count_nonzero(track)
    train = features.take(sample)
    if tracked:
        geometry = _track_scores(angle[sample], windows[sample], theory, gate, k)
        priority = _preferred_track(old_a[sample], angle[sample], windows[sample], group_track, theory, gate)
        anchors[priority > 0] = priority[priority > 0]
        seed = _anchored_seeds(train.freq, train.width, train.group, anchors, geometry, tracked, k)
    else:
        geometry = None
        seed = _seed_groups(train.freq, train.width, train.group, k)

    identifiers = np.arange(1, k + 1)
    posterior = 0.05 / k + 0.95 * (seed[:, None] == identifiers)
    fixed = anchors > 0
    fixed_posterior = anchors[fixed, None] == identifiers
    for _ in range(30):
        model = _estimate(train, posterior, dims)
        scores = _log_scores(train, model)
        if geometry is not None:
            scores += geometry
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        scores[fixed] = fixed_posterior
        delta = np.abs(scores - posterior).sum() / sample.size
        posterior = scores
        if delta < 0.002:
            break
    model = _estimate(train, posterior, dims)

    if coarse is not None:
        home = np.zeros(k, dtype=np.uint16)
        family = coarse[sample].astype(np.intp)
        for component in range(k):
            mass = np.bincount(family, weights=posterior[:, component])
            owner = np.argmax(mass)
            if mass[owner] > 0:
                home[component] = owner
    o = _DEFAULTS
    bins = int(_round_matlab(360 / o["doaBinDeg"]))
    offset = np.arange(bins)
    distance = np.minimum(offset, bins - offset)
    bandwidth = o["doaNarrowBandwidthDeg" if narrow_check else "doaBandwidthDeg"]
    kernel = np.fft.fft(np.exp(-0.5 * (distance * o["doaBinDeg"] / bandwidth)**2))
    labels = np.zeros(n, dtype=np.uint16)
    initial = np.zeros_like(labels)
    before = np.zeros(seconds.size)
    moved = np.zeros(seconds.size)
    pending = np.zeros(seconds.size)
    for window, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        indices = order[left:right]
        scores = _log_scores(features.take(indices), model)
        if tracked:
            wins = windows[indices]
            scores += _track_scores(angle[indices], wins, theory, gate, k)
            preferred = _preferred_track(old_a[indices], angle[indices], wins, group_track, theory, gate)
            keep = np.flatnonzero(preferred)
            scores[keep, preferred[keep] - 1] = scores[keep].max(axis=1) + 1
        if coarse is not None:
            scores[coarse[indices, None] != home] = -np.inf
        start = _best_component(scores)
        initial[indices] = start
        finish, before[window] = _resolve_peaks(angle[indices], scores, start, kernel, o)
        labels[indices] = finish
        moved[window] = np.count_nonzero(start != finish)
        pending[window] = np.count_nonzero(finish == 0)

    audit = pd.DataFrame({
        "platform_id": stations, "second": seconds, "multipeak_before": before,
        "multipeak_after": np.zeros(seconds.size), "changed_pulses": moved, "pending_pulses": pending,
    })
    active = np.unique(labels[labels > 0])
    if adaptive:
        lut = np.zeros(k + 1, dtype=np.uint16)
        lut[active] = np.arange(1, active.size + 1, dtype=np.uint16)
        labels, initial, track = lut[labels], lut[initial], track[active - 1]
    elif active.size != k:
        raise ValueError(f"The data supported fewer than {k} occupied components after DOA constraints.")
    return labels, initial, audit, track


def _preferred_track(group, angle, windows, group_track, theory, gate):
    preference = group_track[group.astype(np.intp)]
    rows = np.flatnonzero(preference)
    error = np.abs(_signed_error(angle[rows], theory[windows[rows], preference[rows] - 1]))
    preference[rows[~np.isfinite(error) | (error > gate[windows[rows]])]] = 0
    return preference


def _track_scores(angle, windows, theory, gate, k):
    scores = np.zeros((angle.size, k))
    error = np.abs(_signed_error(angle[:, None], theory[windows]))
    scores[:, :theory.shape[1]] = np.where(
        np.isfinite(error), 3 - np.minimum(20, 0.5 * (error / (gate[windows, None] / 2))**2), 0,
    )
    return scores


def _anchored_seeds(freq, width, group, anchors, geometry, tracked, k):
    scores = geometry[:, :tracked].copy()
    for j in range(tracked):
        fixed = anchors == j + 1
        a = np.bincount(freq[fixed], minlength=int(freq.max()) + 1) + 0.1
        b = np.bincount(width[fixed], minlength=int(width.max()) + 1) + 0.1
        scores[:, j] = scores[:, j] + np.log(a[freq] / a.sum()) + np.log(b[width] / b.sum())
    seed = scores.argmax(axis=1) + 1
    available = anchors == 0
    best = scores.max(axis=1)
    if np.any(~available):
        penalty = np.fmax(0, np.median(best[~available]) - best)
    else:
        penalty = np.zeros_like(best)
    for j in range(tracked + 1, k + 1):
        mass = np.bincount(group[available], minlength=int(group.max()) + 1)
        if not mass.any():
            break
        loss = np.bincount(group[available], weights=penalty[available], minlength=mass.size)
        pick = np.argmax(loss + np.finfo(float).eps * mass)
        selected = available & (group == pick)
        seed[selected] = j
        available[selected] = False
    seed[anchors > 0] = anchors[anchors > 0]
    return seed


def _seed_groups(freq, width, old_group, k):
    group = np.unique(old_group, return_inverse=True)[1]
    n = int(group.max()) + 1
    if n < k:
        order = np.lexsort((width, freq, group))
        seed = np.empty(group.size, dtype=np.intp)
        seed[order] = (np.arange(1, group.size + 1) * k + group.size - 1) // group.size
        return seed

    count = np.bincount(group)
    freq_hist = np.zeros((n, int(freq.max()) + 1))
    width_hist = np.zeros((n, int(width.max()) + 1))
    np.add.at(freq_hist, (group, freq), 1)
    np.add.at(width_hist, (group, width), 1)
    profile = np.sqrt(np.column_stack((freq_hist, width_hist)) / count[:, None])
    members = np.arange(n)
    mass = np.sqrt(count)
    while np.count_nonzero(mass) > k:
        active = np.flatnonzero(mass)
        costs = np.full((active.size, active.size), np.inf, order="F")
        for col, first in enumerate(active[:-1]):
            rest = active[col + 1:]
            dist = ((profile[rest] - profile[first])**2).sum(axis=1)
            costs[col + 1:, col] = dist * mass[rest] * mass[first] / (mass[rest] + mass[first])
        best_row, best_col = np.unravel_index(costs.ravel(order="F").argmin(), costs.shape, order="F")
        first, second = active[best_col], active[best_row]
        profile[first] = (mass[first] * profile[first] + mass[second] * profile[second]) / (mass[first] + mass[second])
        mass[first] += mass[second]
        mass[second] = 0
        members[members == second] = first
    return np.unique(members[group], return_inverse=True)[1] + 1


def _estimate(features, posterior, dims):
    k = posterior.shape[1]
    freq = np.empty((dims[0], k))
    width = np.empty((dims[1], k))
    group = np.empty((dims[2], k))
    bearing = np.empty((360 * dims[3], k), dtype=np.float32)
    base = features.angle.astype(np.intp) + 360 * features.context.astype(np.intp)
    locations = np.r_[base, base + 360]
    fraction = features.fraction.astype(float)
    for j in range(k):
        weights = posterior[:, j]
        histogram = np.bincount(features.freq, weights=weights, minlength=dims[0]) + 0.1
        freq[:, j] = np.log(histogram / histogram.sum())
        histogram = np.bincount(features.width, weights=weights, minlength=dims[1]) + 0.1
        width[:, j] = np.log(histogram / histogram.sum())
        group[:, j] = np.bincount(features.group, weights=weights, minlength=dims[2]) + 1
        h = np.bincount(locations, weights=np.r_[weights * (1 - fraction), weights * fraction], minlength=360 * dims[3])
        h = h.reshape(-1, 360)
        smooth = h.copy()
        for shift in range(1, 6):
            smooth += np.exp(-0.5 * (shift / 2)**2) * (np.roll(h, shift, axis=1) + np.roll(h, -shift, axis=1))
        smooth += 0.2
        bearing[:, j] = (smooth / smooth.sum(axis=1, keepdims=True)).ravel()
    return freq, width, np.log(group / group.sum(axis=1, keepdims=True)), bearing


def _log_scores(features, model):
    freq, width, group, bearing = model
    i = features.angle.astype(np.intp) + 360 * features.context.astype(np.intp)
    fraction = features.fraction[:, None]
    p = (1 - fraction) * bearing[i] + fraction * bearing[i + 360]
    return freq[features.freq] + width[features.width] + np.log(p).astype(float) + 0.5 * group[features.group]


def _best_component(scores):
    best = scores.argmax(axis=1)
    best[~np.isfinite(scores[np.arange(scores.shape[0]), best])] = -1
    return best + 1


def _resolve_peaks(angles, scores, labels, kernel, o):
    before = 0
    first_pass = True
    while True:
        changed = False
        for group in range(scores.shape[1]):
            rows = np.flatnonzero(labels == group + 1)
            if rows.size < 2 * o["doaMinSubBandPulses"]:
                continue
            basin, peaks = _circular_kde_split(angles[rows], kernel, o["doaValleyRatio"], o["doaMinSubBandPulses"])
            if peaks.size < 2:
                continue
            before += first_pass
            other = scores[rows].copy()
            other[:, group] = -np.inf
            loss = scores[rows, group] - other.max(axis=1)
            loss[~np.isfinite(loss)] = 1e6
            keep = np.argmax(np.bincount(basin, weights=loss))
            scores[rows[basin != keep], group] = -np.inf
            changed = True
        if not changed:
            return labels, before
        labels = _best_component(scores)
        first_pass = False
