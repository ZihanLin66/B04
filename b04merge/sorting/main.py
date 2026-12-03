"""Run the B04 pulse sorting and A/B association pipeline from raw CSVs."""

import argparse
from pathlib import Path

from .absorb_by_local_b_and_dtoa import absorb_by_local_b_and_dtoa
from .consolidate import consolidate_candidate_splits
from .pipeline import _timed, through_step3
from .refine_cpi_and_pri import refine_cpi_and_pri
from .refine_param12_main_bands import refine_param12_main_bands
from .refine_pulse_trains_and_tubes import refine_pulse_trains_and_tubes
from .split_dtoa_streams import split_dtoa_streams
from .submission_io import scene_versions, write_submission


def run(a_path, b_path, output):
    from .associate_b_continuous_residual import associate_b_continuous_residual

    versions = scene_versions(a_path, b_path)
    a, b, coarse, band, subgroup, stage7_a, stage7_b, doa, tdoa, labels = through_step3(a_path, b_path)
    micro, meta, regime, pri, pairs = _timed('DTOA stream split', split_dtoa_streams,
                                             a, coarse, band, subgroup, labels)
    del band, subgroup
    labels, _, scaffolds = _timed('Local B/DTOA absorption', absorb_by_local_b_and_dtoa,
                                  a, b, coarse, labels, micro, meta, regime, pri, pairs, doa, tdoa)
    del micro, meta, pri, pairs
    labels, bands, _ = _timed('Parameter main bands', refine_param12_main_bands, a, coarse, labels, regime)
    del regime
    labels, _ = _timed('Pulse trains and tubes', refine_pulse_trains_and_tubes,
                      a, coarse, labels, bands, scaffolds, doa)
    del scaffolds
    labels, _ = _timed('Candidate split consolidation', consolidate_candidate_splits, a, coarse, stage7_a, labels)
    del stage7_a
    labels, _, _ = _timed('CPI and PRI refinement', refine_cpi_and_pri, a, coarse, labels, bands)
    _, _, _, mapping, _, _ = _timed('Final B association', associate_b_continuous_residual,
                                    a, b, coarse, labels, doa, tdoa, stage7_b)
    return _timed('Submission export', write_submission, output, a, b, labels, mapping, versions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True, help='raw A CSV')
    parser.add_argument('--b', type=Path, required=True, help='raw B CSV')
    parser.add_argument('--output', type=Path, default=Path('output'), help='submission output directory')
    args = parser.parse_args()
    for path in run(args.a, args.b, args.output):
        print(path)


if __name__ == '__main__':
    main()
