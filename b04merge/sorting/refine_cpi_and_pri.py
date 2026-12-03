"""Refine consolidated emitters using atomic CPI structure and observable PRI/TDOA evidence."""

from itertools import combinations

import numpy as np
import pandas as pd

from .cpi_local import assign_station_cpis, reclassify_episodes, sweep_residual
from .cpi_models import ang_diff, learn_cluster_bands, learn_pri_models, mode, percentile, reference_bearings, round_matlab
from .cpi_packets import StationPulses, extract_atomic_cpis, station_pris
from .cpi_pairing import match_cpis, resolve_pair_anchors
from .split_dtoa_streams import calibrate_station_doa_halfspan
from .stage3 import wgs84_ecef


_LEDGER_TYPES = {
    "scenario_id": "str", "coarse_id": "uint16", "micro_id": "uint32", "platform_id": "int32",
    "start_sec": "int32", "end_sec": "int32", "pulse_count": "int32", "param1_median": "float64",
    "param2_median": "float64", "dtoa_regime": "uint8", "pri_median_us": "float64", "before_a": "uint16",
    "after_a": "uint16", "temp_scaffold_b_discarded": "int32", "action_reason": "str", "family_trigger": "str",
}
_BAND_TYPES = {
    "scenario_id": "str", "coarse_id": "uint16", "cluster_a": "uint16", "param1_mode": "str",
    "param1_channel_count": "int32", "param1_min_99": "float64", "param1_max_99": "float64",
    "param2_min_99": "float64", "param2_max_99": "float64", "param2_modes_us": "str", "pulses_before": "int32",
    "core_fit_pulses": "int32", "outside_99_band": "int32", "reassigned_out": "int32", "reassigned_in": "int32",
    "pulses_after": "int32",
}
_REASONS = (
    "cross_station_cpi_tdoa_anchor", "rule51_concurrent_cpi_exclusion", "short_burst_bridge_ejection",
    "sub_pri_2x_gap_repair", "abnormal_pri_episode_beam_reclassify", "sparse_dbscan_tdoa_cluster_unify",
)


def refine_cpi_and_pri(a, coarse, labels_in, param12_bands, options=None):
    """Return the refined labels, CPI move ledger, and recalculated main-band table."""
    o = {"lightSpeedMps": 299792458.0, "tdoaExtraGuardUs": 8.0, "airborneHeightM": 100.0} | (options or {})
    labels = np.asarray(labels_in, dtype=np.uint16).copy()
    ledger = []
    bands = []
    if not labels.size or not a["numPulses"] or not np.any(labels > 0):
        return labels, _typed_table(ledger, _LEDGER_TYPES), _typed_table(bands, _BAND_TYPES)
    coarse = np.asarray(coarse, dtype=np.uint16)
    coded = np.asarray(a["scenarioCode"])
    active = (coarse > 0) & (labels > 0)
    finite = np.isfinite(a["toa_us"]) & np.isfinite(a["doa_deg"])
    for scene in np.unique(coded[active]):
        rows = np.flatnonzero(active & finite & (coded == scene))
        if not rows.size:
            continue
        name = a["scenarios"][int(scene) - 1]
        original = labels[rows]
        seconds = np.zeros(a["numPulses"], dtype=np.int32)
        times = a["toa_us"][rows]
        seconds[rows] = np.floor((times - times.min()) / 1e6).astype(np.int32)
        max_second = int(seconds[rows].max())
        sites = np.unique(a["platform_id"][rows])
        half_spans = calibrate_station_doa_halfspan(a, rows, labels, sites, o)
        minimum = min(80, max(20, int(round_matlab(0.005 * rows.size))))
        groups = np.unique(original)
        if groups.size >= 2:
            stage_moves = _refine_scene(a, rows, coarse, labels, groups, sites, half_spans,
                                        seconds, max_second, minimum, o)
            for reason, changes in zip(_REASONS, stage_moves):
                ledger.extend(_ledger_rows(a, name, coarse, changes, reason))
        bands.extend(_band_rows(a, name, rows, coarse, original, labels[rows], groups, sites, half_spans, seconds, max_second))
    return labels, _typed_table(ledger, _LEDGER_TYPES), _typed_table(bands, _BAND_TYPES)


def _typed_table(rows, schema):
    return pd.DataFrame(rows, columns=list(schema)).astype(schema)


def _refine_scene(a, rows, coarse, labels, groups, sites, half_spans, seconds, max_second, minimum, o):
    family_by_group, in_band = learn_cluster_bands(a, rows, coarse, labels, groups)
    centers = np.zeros((sites.size, 3))
    radii = np.zeros(sites.size)
    station_ids = a["platform_id"][rows]
    station_time_order = []
    station_local_order = []
    for s, site in enumerate(sites):
        local = np.flatnonzero(station_ids == site)
        at_site = rows[local]
        chronological = np.argsort(a["toa_us"][at_site], kind="stable")
        station_time_order.append(at_site[chronological])
        station_local_order.append(local[chronological])
        sample = at_site[::max(1, at_site.size // 4000)]
        xyz, _, _ = wgs84_ecef(a["sensor_lat_deg"][sample], a["sensor_lon_deg"][sample], a["sensor_height_m"][sample])
        centers[s] = xyz.mean(axis=0)
        radii[s] = np.linalg.norm(xyz - centers[s], axis=1).max()

    model_labels = labels[rows]
    models = learn_pri_models(a, rows, labels, groups, sites, station_time_order=station_time_order)
    ref, counts = reference_bearings(a, rows, model_labels, groups, sites, seconds, max_second)
    site_count = counts.sum(axis=0)

    def relearn_changed_groups():
        current = labels[rows]
        changed = current != model_labels
        if not changed.any():
            return
        affected = np.union1d(current[changed], model_labels[changed])
        positions = np.flatnonzero(np.isin(groups, affected))
        updated_groups = groups[positions]
        updated_models = learn_pri_models(a, rows, labels, updated_groups, sites,
                                         station_time_order=station_time_order)
        for pos, model in zip(positions, updated_models):
            models[pos] = model
        bearings, counts = reference_bearings(a, rows, current, updated_groups, sites, seconds, max_second)
        ref[:, positions] = bearings
        site_count[positions] = counts.sum(axis=0)
        model_labels[changed] = current[changed]

    moves = [[] for _ in _REASONS]
    coarse_at_scene = coarse[rows]
    for family in np.unique(family_by_group):
        positions = np.flatnonzero(family_by_group == family)
        if positions.size < 2:
            continue
        family_labels = groups[positions]
        discrete = [models[pos].fund_pris for pos in positions if models[pos].mode == "ds" and models[pos].learned]
        jitter = np.array([pos for pos in positions if models[pos].mode == "jitter" and models[pos].learned], dtype=np.intp)
        discrete = np.concatenate(discrete) if discrete else np.empty(0)
        p_min, p_max = _jitter_limits(models, jitter)

        if jitter.size >= 2 and sites.size >= 2:
            from .cpi_jitter import lock_jitter_copulses
            locked = lock_jitter_copulses(a, rows, coarse, family, labels, jitter, groups, sites, half_spans,
                                          centers, radii, site_count, minimum, in_band, ref, seconds, o)
            if locked[0].size:
                moves[0].append(locked)
                relearn_changed_groups()
                p_min, p_max = _jitter_limits(models, jitter)

        stations = []
        for s, station_rows in enumerate(station_local_order):
            local = station_rows[coarse_at_scene[station_rows] == family]
            if not local.size:
                stations.append(None)
                continue
            raw = rows[local]
            times = a["toa_us"][raw]
            p1, p2, p3, doa = [a[name][raw].astype(float) for name in ("param1", "param2", "param3", "doa_deg")]
            pris = np.unique(np.r_[discrete, station_pris(times)])
            pris = pris[(pris >= 25) & (pris <= 2500)]
            cpis = extract_atomic_cpis(times, p1, p2, p3, doa, pris, p_min, p_max, half_spans[s])
            stations.append(StationPulses(raw, local, times, p1, p2, p3, doa, half_spans[s], cpis))

        cpi_sites = [s for s, station in enumerate(stations) if station is not None and station.cpis]
        anchors = {s: np.zeros(len(stations[s].cpis), dtype=np.uint16) for s in cpi_sites}
        for i, j in combinations(cpi_sites, 2):
            span = np.linalg.norm(centers[i] - centers[j]) + radii[i] + radii[j]
            guard = span * 1e6 / o["lightSpeedMps"] + o["tdoaExtraGuardUs"]
            links = match_cpis(stations[i], stations[j], guard)
            if links:
                a1, a2 = resolve_pair_anchors(links, stations[i], stations[j], labels, positions, family_labels,
                                               site_count[:, i], site_count[:, j], minimum, in_band, ref[:, :, i], ref[:, :, j], seconds)
                use1, use2 = (a1 > 0) & (anchors[i] == 0), (a2 > 0) & (anchors[j] == 0)
                anchors[i][use1], anchors[j][use2] = a1[use1], a2[use2]

        for s in cpi_sites:
            tdoa, exclusion = assign_station_cpis(stations[s], anchors[s], labels, positions, family_labels, models,
                                                  site_count[:, s], minimum, in_band, ref[:, :, s], seconds)
            moves[0].append(tdoa)
            moves[1].append(exclusion)

        relearn_changed_groups()
        for s, station in enumerate(stations):
            if station is not None:
                bridge, gap = sweep_residual(station, labels, positions, family_labels, models, site_count[:, s],
                                               minimum, in_band, ref[:, :, s], seconds)
                moves[2].append(bridge)
                moves[3].append(gap)

        relearn_changed_groups()
        for s, station in enumerate(stations):
            if station is not None:
                episode = reclassify_episodes(station, labels, positions, family_labels, models, site_count[:, s],
                                               minimum, in_band, ref[:, :, s], seconds)
                moves[4].append(episode)

        if jitter.size >= 2:
            relearn_changed_groups()
            p_min, p_max = _jitter_limits(models, jitter, omit_nan=True)
            if np.isfinite(p_min) and np.isfinite(p_max):
                from .cpi_jitter import refine_sparse_jitter
                refined = refine_sparse_jitter(a, rows, coarse, family, labels, jitter, groups, models, sites,
                                                half_spans, centers, radii, site_count, minimum, in_band, ref, seconds, p_max, o)
                moves[5].append(refined)
    return moves


def _jitter_limits(models, jitter, omit_nan=False):
    if not jitter.size:
        return np.nan, np.nan
    low, high = (np.array([getattr(models[pos], field) for pos in jitter]) for field in ("p_min", "p_max"))
    if omit_nan:
        low, high = low[~np.isnan(low)], high[~np.isnan(high)]
    return (np.median(low) if low.size else np.nan, np.median(high) if high.size else np.nan)


def _ledger_rows(a, scene, coarse, changes, reason):
    nonempty = [change for change in changes if change[0].size]
    if not nonempty:
        return []
    pulses, before, after = [np.concatenate(parts) for parts in zip(*nonempty)]
    stations = a["platform_id"][pulses]
    keys, labels = np.unique(np.column_stack((coarse[pulses], stations, before, after)), axis=0, return_inverse=True)
    secs = np.floor(a["toa_us"][pulses] / 1e6).astype(np.int32)
    rows = []
    for index, (family, station, old, new) in enumerate(keys):
        mask = labels == index
        physical = pulses[mask]
        rows.append((scene, family, 0, station, secs[mask].min(), secs[mask].max(), physical.size,
                     np.median(a["param1"][physical].astype(float)), np.median(a["param2"][physical].astype(float)),
                     0, np.nan, old, new, 0, reason, "true_pri_and_tdoa_purity_engine"))
    return rows


def _band_rows(a, scene, rows, coarse, original, current, groups, sites, half_spans, seconds, max_second):
    ref, _ = reference_bearings(a, rows, current, groups, sites, seconds, max_second)
    records = []
    for pos, group in enumerate(groups):
        before, after = original == group, current == group
        physical = rows[after] if after.any() else rows[before]
        family = mode(coarse[physical])
        site_position = np.searchsorted(sites, a["platform_id"][physical])
        bins = seconds[physical] // 5
        delta = np.abs(ang_diff(a["doa_deg"][physical].astype(float), ref[bins, pos, site_position]))
        core = np.isfinite(delta) & (delta <= 1.25 * half_spans[site_position])
        fit = physical[core] if np.count_nonzero(core) >= 0.45 * physical.size else physical
        p1_low, p1_high, num_channels, modes, p2_low, p2_high, p2_tenths = _profile(
            a["param1"][fit].astype(float), a["param2"][fit].astype(float)
        )
        p1 = a["param1"][physical].astype(float)
        p2 = round_matlab(a["param2"][physical].astype(float) * 10)
        inside = (p1 >= p1_low) & (p1 <= p1_high) & np.isin(p2, p2_tenths)
        parts = [format(value / 10, ".2g") for value in p2_tenths]
        mode_string = parts[0] if len(parts) == 1 else f"[{' '.join(parts)}]"
        records.append((scene, family, group, modes, num_channels, p1_low, p1_high, p2_low, p2_high,
                        mode_string, before.sum(), fit.size, np.count_nonzero(~inside),
                        np.count_nonzero(before & ~after), np.count_nonzero(~before & after), after.sum()))
    return records


def _profile(p1, p2):
    lower, upper = percentile(p1, [0.5, 99.5])
    p1_low, p1_high = lower - 0.55, upper + 0.55
    edges = np.arange(np.floor(p1_low) - 1, np.ceil(p1_high) + 1.5, 0.5)
    histogram = np.histogram(p1, edges)[0]
    occupied = histogram >= max(3, 0.0005 * p1.size)
    occupied[1:-1] |= occupied[:-2] & occupied[2:]
    starts = np.count_nonzero(~np.r_[False, occupied[:-1]] & occupied)
    continuous = starts <= 1 or occupied.sum() / max(1, histogram.size) >= 0.72
    width, count = np.unique(round_matlab(p2 * 10), return_counts=True)
    keep = count >= max(2, 0.003 * p2.size)
    width = width[keep] if keep.any() else width
    return (p1_low, p1_high, 1 if continuous else starts, "continuous_box" if continuous else "discrete_channels",
            width.min() / 10 - 0.05, width.max() / 10 + 0.05, width)
