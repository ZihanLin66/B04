"""Run the Python port of B04 Stages 1–3 and save the comparison outputs."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'src'

from .observations import load_observations
from .stage1 import stage1
from .stage2 import stage2
from .stage3 import stage3


def run_upstream(a_path, b_path, output):
    start = perf_counter()
    a, b = load_observations(a_path, b_path)
    print(f'Loaded {a["numPulses"]:,} A pulses and {len(b["tracks"]):,} B tracks in '
          f'{perf_counter() - start:.1f} s', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    s1 = stage1(a)
    s1['coarse_id'].astype('<u2', copy=False).tofile(output / 'coarse_id.bin')
    s1['clusters'].to_csv(output / 'coarse_clusters.csv', index=False)
    print(f'Stage 1: {s1["uniqueTripleCount"].sum():,} distinct triples and '
          f'{len(s1["clusters"])} clusters in {perf_counter() - start:.1f} s', flush=True)
    start = perf_counter()
    s2 = stage2(a, s1['coarse_id'])
    s2['band_id'].astype('<u4', copy=False).tofile(output / 'band_id.bin')
    s2['bandWindows'].to_csv(output / 'band_windows.csv', index=False)
    s2['bandMeta'].to_csv(output / 'band_meta.csv', index=False)
    print(f'Stage 2: {len(s2["bandMeta"])} bands and {len(s2["bandWindows"]):,} '
          f'window bands in {perf_counter() - start:.1f} s', flush=True)
    start = perf_counter()
    s3 = stage3(a, b)
    s3['doaGrid'].to_csv(output / 'b_doa.csv', index=False)
    s3['tdoaPairsGrid'].to_csv(output / 'b_tdoa.csv', index=False)
    print(f'Stage 3: {len(s3["doaGrid"]):,} DOA rows and {len(s3["tdoaPairsGrid"]):,} '
          f'TDOA rows in {perf_counter() - start:.1f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True, help='raw A CSV')
    parser.add_argument('--b', type=Path, required=True, help='raw B CSV')
    parser.add_argument('--output', type=Path, default=Path('output'))
    args = parser.parse_args()
    run_upstream(args.a, args.b, args.output)


if __name__ == '__main__':
    main()
