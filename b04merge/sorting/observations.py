"""Read the observable A and B fields used by the MATLAB sorting pipeline."""

import csv

import numpy as np
import pandas as pd


A_DTYPES = {
    'scenario_id': 'str', 'datetime': 'str', 'pulse_id': 'int32',
    'platform_id': 'int32', 'toa': 'float64', 'param1': 'float64',
    'param2': 'float64', 'param3': 'float64', 'doa': 'float64',
    'sensor_lontitude': 'float64', 'sensor_latitude': 'float64',
    'sensor_height': 'float64',
}
A_FIELDS = {
    'pulse_id': 'pulse_id', 'platform_id': 'platform_id', 'toa': 'toa_us',
    'param1': 'param1', 'param2': 'param2', 'param3': 'param3',
    'sensor_lontitude': 'sensor_lon_deg', 'sensor_latitude': 'sensor_lat_deg',
    'sensor_height': 'sensor_height_m',
}
B_DTYPES = {
    'scenario_id': 'str', 'track_id': 'int32', 'datetime': 'str',
    'target_lontitude': 'float64', 'target_latitude': 'float64',
    'target_height': 'float64',
}


def _read_csv(path, dtypes, **options):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        columns = [column.strip() for column in next(csv.reader(stream), [])]
    if len(columns) != len(set(columns)):
        raise ValueError(f'Duplicate column names in {path}')
    missing = set(dtypes) - set(columns)
    if missing:
        raise ValueError(f'Missing columns in {path}: {", ".join(sorted(missing))}')
    return pd.read_csv(path, header=0, names=columns, usecols=list(dtypes), dtype=dtypes,
                       float_precision='round_trip', keep_default_na=False,
                       na_values={name: ['', 'NaN', 'nan'] if dtype != 'str' else ['']
                                  for name, dtype in dtypes.items()}, **options)


def load_observations(a_path, b_path, chunk_rows=500_000):
    columns = {name: [] for name in (*A_FIELDS.values(), 'doa_deg', 'scenarioCode')}
    scenario_codes = {}
    scene_epochs = {}
    with _read_csv(a_path, A_DTYPES, chunksize=chunk_rows) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            if chunk['scenario_id'].isna().any():
                raise ValueError('A CSV contains a missing scenario_id')
            toa = chunk['toa'].to_numpy()
            if not np.isfinite(toa).all():
                raise ValueError('A CSV contains a non-finite TOA')
            codes, scenes = pd.factorize(chunk['scenario_id'])
            chunk_codes = []
            for index, scene in enumerate(scenes):
                if scene not in scenario_codes:
                    code = len(scenario_codes) + 1
                    if code > np.iinfo(np.uint8).max:
                        raise ValueError('A CSV exceeds the supported 255 scenes')
                    scenario_codes[scene] = code
                    first = np.flatnonzero(codes == index)[0]
                    when = pd.Timestamp(chunk['datetime'].iat[first], tz='UTC').timestamp()
                    anchor = when - toa[first] / 1e6
                    scene_epochs[scene] = np.copysign(np.floor(abs(anchor) + 0.5), anchor)
                chunk_codes.append(scenario_codes[scene])
            columns['scenarioCode'].append(np.asarray(chunk_codes, dtype=np.uint8)[codes])
            for csv_name, field in A_FIELDS.items():
                values = chunk[csv_name].to_numpy()
                if field in ('param1', 'param2', 'param3'):
                    values = values.astype(np.float32)
                columns[field].append(values)
            columns['doa_deg'].append(np.mod(chunk['doa'].to_numpy(), 360).astype(np.float32))

    if not scenario_codes:
        raise ValueError('No pulse records in A CSV')
    a = {name: np.concatenate(parts) for name, parts in columns.items()}
    a['scenarios'] = tuple(scenario_codes)
    a['epochPosixSec'] = np.array(list(scene_epochs.values()), dtype=np.float64)
    a['numPulses'] = len(a['pulse_id'])
    a['second'] = np.floor(a['toa_us'] / 1e6).astype(np.int32)
    a['stations'] = np.unique(a['platform_id'])

    points = _read_csv(b_path, B_DTYPES).rename(columns={
        'target_lontitude': 'lon_deg', 'target_latitude': 'lat_deg', 'target_height': 'height_m',
    })
    if points[['scenario_id', 'datetime']].isna().any().any():
        raise ValueError('B CSV contains a missing scenario_id or datetime')
    stamp = pd.to_datetime(points.pop('datetime'), format='mixed', utc=True)
    seconds = (stamp - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    epochs = points['scenario_id'].map(scene_epochs)
    for scene in points.loc[epochs.isna(), 'scenario_id'].unique():
        in_scene = points['scenario_id'] == scene
        epochs.loc[in_scene] = stamp[in_scene].min().normalize().timestamp()
    points['time_sec'] = seconds - epochs
    keys = ['scenario_id', 'track_id']
    points = points.sort_values([*keys, 'time_sec'], ignore_index=True)
    points['b_index'] = (points.groupby(keys, sort=False).ngroup() + 1).astype('int32')
    tracks = points[['b_index', *keys]].drop_duplicates(ignore_index=True)
    points = points[[*keys, 'time_sec', 'lon_deg', 'lat_deg', 'height_m', 'b_index']]
    return a, {'points': points, 'tracks': tracks}
