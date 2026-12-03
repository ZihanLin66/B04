"""Reorganize coarse pulse families using local B geometry and DTOA evidence."""

import numpy as np
import pandas as pd

from .absorb_family import reorganize_family
from .absorb_pulse_trains import refine_multi_scaffold_pulse_trains
from .absorb_scaffolds import (
    coarse_lock_strength, discover_scaffolds, enu_frame, family_reorganization_reason,
    station_enu, tracks_enu,
)
from .split_dtoa_streams import calibrate_station_doa_halfspan


def _dense_doa(grid, sites, track_ids, max_second):
    theory = np.full((len(sites), max_second + 1, len(track_ids)), np.nan)
    station_pos = pd.Index(sites).get_indexer(grid["platform_id"])
    track_pos = pd.Index(track_ids).get_indexer(grid["b_track_id"])
    seconds = grid["second"].to_numpy(dtype=np.int32)
    valid = (station_pos >= 0) & (track_pos >= 0) & (seconds >= 0) & (seconds <= max_second)
    theory[station_pos[valid], seconds[valid], track_pos[valid]] = grid["theo_doa_deg"].to_numpy()[valid]
    return theory


def _filter_cross_family_scaffolds(families, audits):
    best_by_track = {}
    for audit in audits.values():
        for row in audit.itertuples(index=False):
            track = row.b_track_id
            best_by_track[track] = max(best_by_track.get(track, 0), row.close_tri_secs)
    for family, audit in audits.items():
        dropped = set()
        for row in audit.itertuples(index=False):
            longest = best_by_track[row.b_track_id]
            if row.accepted_scaffold and longest >= 25 and row.close_tri_secs < 0.45 * longest and row.tight_tdoa_pairs < 500:
                dropped.add(row.b_track_id)
        audit.loc[audit["b_track_id"].isin(dropped), "accepted_scaffold"] = False
        families[family] = [scaffold for scaffold in families[family] if scaffold["bTrackId"] not in dropped]


def absorb_by_local_b_and_dtoa(a, b, coarse, base_labels, micro_seg_id, micro_meta, pulse_regime,
                               pulse_pri_us, raw_pairs, doa_grid, tdoa_grid, options=None):
    """Return updated labels, the absorption ledger, and the scaffold audit."""
    options = {"airborneHeightM": 100.0} | (options or {})
    labels = base_labels.copy()
    if micro_meta.empty or doa_grid.empty:
        return labels, pd.DataFrame(), pd.DataFrame()

    pairs = np.asarray(raw_pairs).reshape(-1, 2).astype(np.int32, copy=False)
    seconds = np.floor(a["toa_us"] / 1e6).astype(np.int32)
    max_second = int(seconds.max(initial=0))
    codes = a["scenarioCode"]
    ledgers, all_audits = [], []
    for code in np.unique(codes[(coarse > 0) & (base_labels > 0)]):
        scenario = a["scenarios"][int(code) - 1]
        doa_here = doa_grid[doa_grid["scenario_id"] == scenario]
        if doa_here.empty:
            continue
        tdoa_here = tdoa_grid if tdoa_grid.empty else tdoa_grid[tdoa_grid["scenario_id"] == scenario]
        in_scenario = codes == code
        scenario_rows = np.flatnonzero(in_scenario & (coarse > 0)).astype(np.int32)
        sites = np.unique(a["platform_id"][scenario_rows])
        half_span = calibrate_station_doa_halfspan(a, scenario_rows, base_labels, sites, options)
        sample = scenario_rows[::max(1, len(scenario_rows) // 5000)]
        origin, rotation = enu_frame(np.median(a["sensor_lat_deg"][sample]), np.median(a["sensor_lon_deg"][sample]))
        enu, airborne = [], []
        for site in sites:
            site_rows = scenario_rows[a["platform_id"][scenario_rows] == site]
            airborne.append(np.median(a["sensor_height_m"][site_rows]) >= options["airborneHeightM"])
            enu.append(station_enu(a, site_rows, seconds, max_second, origin, rotation))
        airborne = np.array(airborne, dtype=bool)
        center = np.nanmean([np.nanmedian(pos, axis=0) for pos in enu], axis=0)
        tracks = np.unique(doa_here["b_track_id"].to_numpy(dtype=np.int32))
        doa = _dense_doa(doa_here, sites, tracks, max_second)
        epoch = np.asarray(a["epochPosixSec"]).reshape(-1)
        b_enu = tracks_enu(b, scenario, epoch[0 if epoch.size == 1 else int(code) - 1], tracks, max_second, origin, rotation)
        locks = coarse_lock_strength(a, coarse, pairs, seconds, sites, doa, tdoa_here, tracks, airborne, code)
        next_cluster = int(base_labels[in_scenario].max())
        family_rows, scaffolds, audits = {}, {}, {}

        for family in np.unique(coarse[scenario_rows]):
            rows = np.flatnonzero(in_scenario & (coarse == family) & (base_labels > 0)).astype(np.int32)
            if not rows.size:
                continue
            family_rows[family] = rows
            scaffolds[family], audit = discover_scaffolds(
                a, family, scenario, rows, base_labels, seconds, sites, airborne, half_span, center,
                doa, b_enu, enu, tdoa_here, pairs, coarse, tracks, locks, pulse_regime,
            )
            if not audit.empty:
                audits[family] = audit

        _filter_cross_family_scaffolds(scaffolds, audits)
        all_audits.extend(audits.values())
        for family, rows in family_rows.items():
            trigger = family_reorganization_reason(a, rows, base_labels, pairs, coarse, scaffolds[family], sites, airborne, half_span, seconds, doa)
            if trigger == "clean":
                continue
            labels[rows], next_cluster, ledger = reorganize_family(
                a, family, scenario, rows, base_labels, micro_seg_id, micro_meta, pulse_regime, pulse_pri_us,
                pairs, seconds, sites, airborne, half_span, doa, enu, tdoa_here, scaffolds[family], next_cluster, trigger, options,
            )
            if not ledger.empty:
                ledgers.append(ledger)

        for family, rows in family_rows.items():
            if len(scaffolds[family]) < 2:
                continue
            labels[rows], next_cluster, ledger = refine_multi_scaffold_pulse_trains(
                a, family, scenario, rows, labels, scaffolds[family], sites, half_span,
                seconds, doa, tdoa_here, next_cluster, options,
            )
            if not ledger.empty:
                ledgers.append(ledger)

        positive = in_scenario & (labels > 0)
        active = np.unique(labels[positive])
        max_original = base_labels[positive].max(initial=0)
        if (~np.isin(np.arange(1, max_original + 1), active)).any():
            labels[positive] = np.searchsorted(active, labels[positive]) + 1

    ledger = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    audit = pd.concat(all_audits, ignore_index=True) if all_audits else pd.DataFrame()
    return labels, ledger, audit
