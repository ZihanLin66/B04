"""Native Python stages from raw observations through cross-station review."""

from time import perf_counter

from .adaptive import fixed_count_sorting
from .bearing_review import reconcile_doa_windows, review_doa_width
from .observations import load_observations
from .rhythm_review import cross_station_rhythm, review_station_toa
from .stage1 import stage1
from .stage2 import stage2
from .stage3 import stage3
from .stage4 import stage4
from .stage5 import stage5
from .stage6 import stage6
from .stage7 import stage7


def _timed(name, fn, *args):
    start = perf_counter()
    result = fn(*args)
    print(f'{name} finished in {perf_counter() - start:.1f} s', flush=True)
    return result


def through_step3(a_path, b_path, options=None, snapshot=None):
    a, b = _timed('Observation load', load_observations, a_path, b_path)
    s1 = _timed('Stage 1', stage1, a, options)
    coarse = s1['coarse_id']
    s2 = _timed('Stage 2', stage2, a, coarse, options)
    s3 = _timed('Stage 3', stage3, a, b, options)
    s4 = _timed('Stage 4', stage4, a, b, s1, s2, s3, options)
    s5 = _timed('Stage 5', stage5, a, b, s1, s2, s3, s4, options)
    s6 = _timed('Stage 6', stage6, a, b, s1, s2, s3, s4, s5, options)
    s7 = _timed('Stage 7', stage7, a, b, s1, s3, s4, s6, options)
    if snapshot is not None:
        snapshot('a', a, ('pulse_id', 'platform_id', 'scenarioCode'))
        snapshot('s4', s4, ('b_coarse_index',))
        snapshot('s5', s5, ('a_subgroup_id', 'evidence_code'))
        snapshot('s6', s6, ('a_fine_id', 'b_fine_index'))
        snapshot('s7', s7, ('a_final_id', 'b_final_track_id', 'reason_code'))

    band, subgroup = s2['band_id'], s5['a_subgroup_id']
    s7_a, s7_b = s7['a_final_id'], s7['b_final_track_id']
    doa_grid, tdoa_grid = s3['doaGrid'], s3['tdoaPairsGrid']
    band_windows = s2['bandWindows']
    del s1, s2, s3, s4, s5, s6, s7

    labels, *_ = _timed('Adaptive grouping', fixed_count_sorting, a, s7_a, 0, s7_b,
                        doa_grid, True, coarse, band_windows, options)
    labels, _ = _timed('DOA reconciliation', reconcile_doa_windows, a, coarse, labels, options)
    labels, _, _ = _timed('DOA width review', review_doa_width, a, coarse, labels, options)
    labels, anchors, _ = _timed('Station TOA review', review_station_toa, a, coarse, labels)
    labels, _, _ = _timed('Cross-station rhythm', cross_station_rhythm, a, coarse, labels, anchors, options)
    if snapshot is not None:
        snapshot('step3', {'labels': labels}, ('labels',))
    return a, b, coarse, band, subgroup, s7_a, s7_b, doa_grid, tdoa_grid, labels
