"""Write the two competition submission CSVs in raw A order."""

import csv

import numpy as np
import pandas as pd

from .grouping import unique_numeric_rows


PULSE_COLUMNS = ['scenario_id', 'data_version', 'pulse_id', 'local_cluster_id',
                 'object_id', 'target_class', 'target_state']
LINK_COLUMNS = ['scenario_id', 'data_version', 'object_id', 'track_id', 'link_status']


def scene_versions(a_path, b_path):
    with a_path.open(encoding='utf-8-sig', newline='') as stream:
        a = csv.DictReader(stream)
        if not {'scenario_id', 'data_version'}.issubset(a.fieldnames or []):
            raise ValueError('A CSV requires scenario_id and data_version')
        first = next(a, None)
    if first is None:
        raise ValueError('A CSV has no pulses')
    default = first['data_version'].strip()
    versions = {first['scenario_id'].strip(): default}
    b = pd.read_csv(b_path, usecols=['scenario_id', 'data_version'], dtype='str', keep_default_na=False)
    for scene, rows in b.groupby('scenario_id', sort=False):
        version = rows['data_version'].iat[0].strip()
        if version:
            versions[scene] = version
        else:
            versions.setdefault(scene, default)
    return versions


def _link_rows(a, b, unique_local, mapping, versions):
    valid_tracks = set(b['tracks'][['scenario_id', 'track_id']].itertuples(index=False, name=None))
    lookup = {}
    for scene, object_id, track in mapping[['scenario_id', 'final_a', 'group_b']].itertuples(index=False, name=None):
        key = scene, int(object_id)
        if key in lookup:
            raise ValueError(f'Duplicate object in B mapping: {key}')
        lookup[key] = int(track)
    for code, scene in enumerate(a['scenarios'], start=1):
        used = set()
        for target in np.unique(unique_local[unique_local[:, 0] == code, 2]):
            key = scene, int(target)
            if key not in lookup:
                raise ValueError(f'Missing {key} in B mapping')
            track = lookup[key]
            if track > 0:
                if (scene, track) not in valid_tracks:
                    raise ValueError(f'Unknown B track {track} in {scene}')
                if track in used:
                    raise ValueError(f'Scenario {scene} has repeated track {track}')
                used.add(track)
            yield (scene, versions.get(scene, 'test'), int(target), track if track > 0 else '',
                   'matched' if track > 0 else 'no_match')


def write_submission(output, a, b, object_ids, mapping, versions):
    object_ids = np.asarray(object_ids)
    if len(object_ids) != a['numPulses'] or len(object_ids) == 0 or np.any(object_ids <= 0):
        raise ValueError('Every input pulse needs a positive object ID')
    codes = a['scenarioCode']
    unique_local, clusters, _ = unique_numeric_rows(codes, a['platform_id'], object_ids)
    clusters = clusters.astype(np.int32) + 1
    link_rows = list(_link_rows(a, b, unique_local, mapping, versions))
    scene_index = np.array(['', *a['scenarios']])
    data_version = np.array(['', *(versions.get(scene, 'test') for scene in a['scenarios'])])
    output.mkdir(parents=True, exist_ok=True)
    pulse_path, link_path = output / 'pulse_predictions.csv', output / 'object_track_links.csv'
    with pulse_path.open('w', encoding='utf-8', newline='') as stream:
        for start in range(0, a['numPulses'], 500_000):
            take = slice(start, start + 500_000)
            params = dict(zip(PULSE_COLUMNS, (scene_index[codes[take]], data_version[codes[take]],
                a['pulse_id'][take], clusters[take], object_ids[take], '', '')))
            pd.DataFrame(params).to_csv(stream, index=False, header=start == 0, lineterminator='\n')
    with link_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(LINK_COLUMNS)
        writer.writerows(link_rows)
    return pulse_path, link_path
