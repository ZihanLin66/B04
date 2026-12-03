"""Prepare one dataset, run the shared state pipeline, and fill target_state."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CANONICAL = ['toa_s', 'rf_mhz', 'pw_us', 'pa_dbm']
RAW = ['toa', 'param1', 'param2', 'param3']


def read_inputs(pulse_file, assignment_file):
    with assignment_file.open(encoding='utf-8-sig', newline='') as stream:
        assignments = pd.read_csv(stream, dtype={'target_class': str})
    required = {'pulse_id', 'object_id', 'target_class'}
    if not required.issubset(assignments):
        raise ValueError('Assignments require pulse_id, object_id and target_class')
    with pulse_file.open(encoding='utf-8-sig', newline='') as stream:
        header = pd.read_csv(stream, nrows=0).columns
    features = CANONICAL if set(CANONICAL).issubset(header) else RAW
    with pulse_file.open(encoding='utf-8-sig', newline='') as stream:
        pulses = pd.read_csv(stream, usecols=['pulse_id', 'platform_id'] + features,
                             dtype={'pulse_id': np.int64, 'platform_id': np.int32})
    if (pulses.empty or not pulses.pulse_id.is_unique or not assignments.pulse_id.is_unique
            or len(assignments) != len(pulses)):
        raise ValueError('Inputs must contain the same unique pulse IDs from one dataset')
    offsets = pd.Index(assignments.pulse_id).get_indexer(pulses.pulse_id)
    if (offsets < 0).any():
        raise ValueError('Pulse IDs differ between inputs')
    objects = pd.to_numeric(assignments.object_id, errors='raise')
    if objects.isna().any() or not ((objects > 0) & (objects % 1 == 0)).all():
        raise ValueError('object_id must contain positive integers')
    pulses['object_id'] = objects.values[offsets].astype(np.int64)
    if features == RAW:
        pulses = pulses.rename(columns=dict(zip(RAW, CANONICAL)))
        pulses['toa_s'] /= 1e6
    if not np.isfinite(pulses[CANONICAL].values).all():
        raise ValueError('Non-finite signal feature')
    return pulses, assignments, objects


def choose_classes(assignments, objects, profiles, policy):
    names = assignments.target_class.fillna('').str.strip().str.upper()
    choices = {}
    for obj, values in names.groupby(objects):
        counts = values[values != ''].value_counts()
        if counts.empty or not set(counts.index).issubset(profiles):
            raise ValueError('Missing or invalid target_class for object %s' % obj)
        if policy == 'strict' and len(counts) != 1:
            raise ValueError('Conflicting target_class for object %s' % obj)
        choices[int(obj)] = min(counts.index, key=lambda value: (-counts[value], value))
    return choices


def run(pulse_file, assignment_file, output, class_policy):
    profiles = json.loads((ROOT / 'profiles.json').read_text(encoding='utf-8'))
    pulses, assignments, objects = read_inputs(pulse_file, assignment_file)
    classes = choose_classes(assignments, objects, profiles, class_policy)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / 'inputs'
    inputs.mkdir()
    predictions = np.full(len(assignments), -1, np.int8)
    submission_index = pd.Index(assignments.pulse_id)
    worker = ROOT / 'engine' / 'worker.py'
    for obj, group in pulses.groupby('object_id', sort=True):
        radar = classes[int(obj)]
        streams = []
        for platform, rows in group.groupby('platform_id', sort=True):
            rows = rows.sort_values(['toa_s', 'pulse_id'])
            path = inputs / ('object_%d_platform_%d.npz' % (obj, platform))
            np.savez(str(path), ids=rows.pulse_id.values, t=rows.toa_s.values,
                     rf=np.round(rows.rf_mhz.values, 1), pw=np.round(rows.pw_us.values, 1),
                     pa=np.round(rows.pa_dbm.values, 1))
            streams.append({'platform_id': int(platform), 'path': str(path)})
        task = inputs / ('object_%d.json' % obj)
        task.write_text(json.dumps({'object_id': int(obj), 'target_class': radar,
                                    'streams': streams, 'config': profiles[radar]},
                                   ensure_ascii=False, indent=2), encoding='utf-8')
        log = output / ('object_%d.log' % obj)
        with log.open('w', encoding='utf-8') as stream:
            subprocess.check_call([sys.executable, '-u', str(worker), str(task), str(output)],
                                  stdout=stream, stderr=subprocess.STDOUT)
        path = output / ('object_%02d_%s' % (obj, radar)) / 'predictions.npz'
        with np.load(str(path)) as data:
            emitted = data['pred_state']
            positions = submission_index.get_indexer(data['pulse_id'])
            if ((positions < 0).any() or np.unique(positions).size != len(positions)
                    or (predictions[positions] >= 0).any() or not np.isin(emitted, [0, 1, 2]).all()
                    or not np.isin(data['strict_pred_state'], [0, 1, 2]).all()):
                raise ValueError('Invalid object prediction or pulse mapping')
            predictions[positions] = emitted
        print('Completed object %d (%s), %d pulses' % (obj, radar, len(group)), flush=True)
    if not np.isin(predictions, [0, 1, 2]).all():
        raise ValueError('Missing or invalid final state')
    assignments['target_state'] = predictions
    with (output / 'pulse_predictions_with_states.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        assignments.to_csv(stream, index=False)
    (output / 'object_classes.json').write_text(json.dumps(classes, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pulses', type=Path, required=True)
    parser.add_argument('--assignments', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--class-policy', choices=['strict', 'majority'], default='strict')
    args = parser.parse_args()
    run(args.pulses, args.assignments, args.output, args.class_policy)
