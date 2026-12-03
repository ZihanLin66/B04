from collections import defaultdict
from statistics import mean

from run_R08_merge_platform_chains import assign_gray_positions
from run_R08_platform_cpi_trim import read_rows


def score_rotation(left, right, complete_platforms):
    return mean(abs(values[a][0] - values[b][0]) / (0.1 * values[a][0])
                + abs(values[a][1] - values[b][1]) / 10
                for values in complete_platforms for a, b in zip(left, right))


def review_final_rotations(source, results, rows, unit_states):
    gray = assign_gray_positions(read_rows(source / 'candidate_starts.csv'))
    positions = {}
    observed_equal = defaultdict(list)
    features = []
    for file in sorted(results.glob('platform_*_chains.csv')):
        platform = file.stem.split('_')[1]
        windows = defaultdict(list)
        for row in read_rows(file):
            position = gray[int(row['scheduling_group_id']), float(row['start_s'])]
            ids = tuple(map(int, filter(None, row['kept_unit_start_ids'].split('|'))))
            for event in ids:
                assert positions.setdefault(event, position) == position
            windows[int(row['chain_id'])].append(
                (int(row['position']), position, ids, int(row['before_units_32'])))
        for window in windows.values():
            window.sort()
            for (_, start, left, before_left), (_, end, right, before_right) in zip(window, window[1:]):
                if left and len(left) == len(right) == before_left == before_right:
                    observed_equal[start, end].append((platform, len(left), set(zip(left, right))))
        features.append({int(row['event_id']): (float(row['pri_s']), float(row['pa_dbm']))
                         for row in read_rows(results / ('platform_%s_unit_features.csv' % platform))})

    by_window = defaultdict(list)
    by_event = {}
    arrival = {}
    for row in rows:
        left, right = int(row['from_event_id']), int(row['to_event_id'])
        by_event[left] = row
        arrival[left], arrival[right] = float(row['from_start_s']), float(row['to_start_s'])
        by_window[positions[left], positions[right]].append((left, right))
    units = defaultdict(set)
    for event in arrival:
        units[positions[event]].add(event)

    audit = []
    for window, pairs in sorted(by_window.items()):
        left = sorted(units[window[0]], key=arrival.get)
        right = sorted(units[window[1]], key=arrival.get)
        count = len(left)
        if count < 2 or len(right) != count or set(pairs) != set(zip(left, right)):
            continue
        # Every nonzero cyclic shift would change every existing pair.
        if any(n < count and edges.intersection(pairs)
               for _, n, edges in observed_equal[window]):
            audit.append([window[0][1], window[1][1], count, 'protected', '', '', '', ''])
            continue
        complete = [values for values in features
                    if all(event in values and values[event][0] > 0 for event in left + right)]
        if not complete:
            continue
        scores = [score_rotation(left, right[shift:] + right[:shift], complete)
                  for shift in range(count)]
        best, runner_up = sorted(range(count), key=scores.__getitem__)[:2]
        original, improved = scores[0], scores[best]
        if best == 0 or original - improved < 0.5 or improved > 0.5 * original:
            continue
        if scores[runner_up] - improved < 0.5:
            continue
        rotated = right[best:] + right[:best]
        for a, b in zip(left, rotated):
            by_event[a].update(to_event_id=b, to_start_s=arrival[b], reference_platform_id='',
                               reference_units='', supporting_platform_ids='', is_join=0,
                               to_state_override=1 if b == right[-1] else '')
        unit_states[right[-1]] = 1
        audit.append([window[0][1], window[1][1], count, 'rotated', best,
                      original, improved, right[-1]])

    if any(row[3] == 'rotated' for row in audit):
        incoming = {int(row['to_event_id']) for row in rows}
        visited = 0
        for head in sorted(set(by_event) - incoming, key=arrival.get):
            chain_id = by_event[head]['chain_id']
            event = head
            while event in by_event:
                row = by_event[event]
                row['chain_id'] = chain_id
                event = int(row['to_event_id'])
                visited += 1
        assert visited == len(rows) == len(incoming), 'Invalid final matching'
    return audit
