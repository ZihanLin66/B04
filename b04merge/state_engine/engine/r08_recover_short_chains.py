import csv
from collections import defaultdict
from statistics import mean, median

from run_R08_platform_cpi_trim import read_rows, row_units


def confirmed_platform(baseline, first, second, features):
    for platform, values in features.items():
        if not all(event in values for event in (baseline[-1], first, second)):
            continue
        pri = values[baseline[-1]][0]
        if pri > 0 and abs(values[first][0] - pri) > 0.1 * pri >= abs(values[second][0] - pri):
            return platform, 'PRI'
        if len(baseline) == 3 and all(event in values for event in baseline):
            amplitudes = [values[event][1] for event in baseline]
            average = mean(amplitudes)
            if (max(abs(value - average) for value in amplitudes) < 10
                    and abs(values[first][1] - average) >= 40
                    and abs(values[second][1] - average) < 10):
                return platform, 'amplitude'
    return None


def exit_preserves_match(values, first, second, next_first, next_second):
    for old, replacement, target in ((first, second, next_first), (second, first, next_second)):
        if target is None or not all(event in values for event in (old, replacement, target)):
            continue
        pri, amplitude = values[target]
        old_pri, old_amplitude = values[old]
        new_pri, new_amplitude = values[replacement]
        old_score = int(abs(pri - old_pri) <= 0.1 * old_pri) + int(abs(amplitude - old_amplitude) < 10)
        new_score = int(abs(pri - new_pri) <= 0.1 * new_pri) + int(abs(amplitude - new_amplitude) < 10)
        if old_score > new_score:
            return False
    return True


def read_features(source, results, wanted):
    features = {}
    for file in sorted(source.glob('*_comparison.csv')):
        platform = file.stem.split('_')[-2]
        units = {}
        for row in read_rows(results / ('platform_%s_chains.csv' % platform)):
            units.update((unit[0], unit) for unit in row_units(row) if unit[0] in wanted)
        if not units:
            continue
        events = defaultdict(list)
        needed = {event for unit in units.values() for event in unit}
        for row in read_rows(file):
            event = int(row['event_id'])
            if event in needed:
                events[event].append((float(row['toa_s']), float(row['pa_dbm'])))
        found = {}
        for first, unit in units.items():
            pulses = [pulse for event in unit for pulse in events[event]]
            intervals = []
            for event in unit:
                times = sorted(time for time, _ in events[event])
                intervals.extend(b - a for a, b in zip(times, times[1:]) if b > a)
            if intervals:
                found[first] = median(intervals), mean(pa for _, pa in pulses)
        for row in read_rows(results / ('platform_%s_unit_features.csv' % platform)):
            event = int(row['event_id'])
            if event in units:
                found[event] = float(row['pri_s']), float(row['pa_dbm'])
        features[platform] = found
    return features


def review_multi_member_growth(source, results, ranked, positions, times, rows):
    forward = {a: b for a, b in rows}
    back = {b: a for a, b in rows}
    windows = {}
    for a, b in rows:
        left, right = ranked[positions[a]], ranked[positions[b]]
        if len(right) > 1:
            windows[positions[a], positions[b]] = left, right
    protected = defaultdict(set)
    if windows:
        for file in sorted(results.glob('platform_*_chains.csv')):
            tracks = defaultdict(list)
            for row in read_rows(file):
                ids = tuple(unit[0] for unit in row_units(row))
                tracks[row['chain_id']].append(
                    (int(row['position']), ids, int(row['before_units_32'])))
            for track in tracks.values():
                track.sort()
                for (_, left, left_count), (_, right, right_count) in zip(track, track[1:]):
                    if left and len(left) == len(right) == left_count == right_count:
                        window = positions[left[0]], positions[right[0]]
                        if window in windows and len(left) < len(windows[window][0]):
                            protected[window].update(zip(left, right))
    wanted = {event for left, right in windows.values() for event in left + right}
    for left, _ in windows.values():
        for event in left:
            for _ in range(2):
                if event not in back:
                    break
                event = back[event]
                wanted.add(event)
    features = read_features(source, results, wanted) if wanted else {}
    audit = []
    for window, (raw_left, raw_right) in sorted(windows.items(), key=lambda item: times[item[1][1][0]]):
        left = []
        for event in raw_left:
            if event not in forward and event not in back:
                continue
            # A leading CPI can start a valid suffix after nonleading heads are removed.
            previous = event
            while previous != ranked[positions[previous]][0] and previous in back:
                previous = back[previous]
            if previous == ranked[positions[previous]][0]:
                left.append(event)
        unconfirmed = set(raw_left) - set(left)
        right = raw_right
        if unconfirmed and len(right) > len(left):
            # Keep established continuations outside the leading replacement slots.
            anchors = {(a, forward[a]) for a in left if a in forward
                       and forward[a] in right[len(left):]}
            anchored_left = {a for a, _ in anchors}
            anchored_right = {b for _, b in anchors}
            left = [a for a in left if a not in anchored_left]
            right = [b for b in right if b not in anchored_right]
        size = len(left)
        if not 0 < size < len(right):
            continue
        extras = right[size:]
        if any(event in back and back[event] not in unconfirmed for event in extras):
            continue
        if any(event in back and back[event] not in raw_left for event in right):
            continue
        if any(event in forward and forward[event] not in right for event in left):
            continue
        complete = {platform: values for platform, values in features.items()
                    if all(event in values and values[event][0] > 0 for event in left + right)}
        if not complete:
            continue
        plans = []
        meta = []
        for start in range(len(extras) + 1):
            block = right[start:start + size]
            for rot in range(size):
                plans.append(block[rot:] + block[:rot])
                meta.append((start, rot))

        def score(plan):
            return mean(abs(values[a][0] - values[b][0]) / (0.1 * values[a][0])
                        + abs(values[a][1] - values[b][1]) / 10
                        for values in complete.values() for a, b in zip(left, plan))

        scores = [score(plan) for plan in plans]
        no_head = [(scores[i], meta[i]) for i in range(len(plans))
                   if meta[i][0] == 0 and scores[i] is not None]
        head = [(scores[i], meta[i]) for i in range(len(plans))
                if meta[i][0] >= 1 and scores[i] is not None]
        if not no_head or not head:
            continue
        best_no = min(no_head)
        best_head = min(head)
        if best_no[0] - best_head[0] <= 0.5:
            continue
        best = meta.index(best_head[1])
        decision = 'new_head'
        replacement = plans[best]
        window_pairs = {(back[event], event) for event in right if event in back}
        if (protected[window] & window_pairs) - set(zip(left, replacement)):
            continue
        coarse = max(replacement, key=times.get) if meta[best][1] != 0 else None
        for key in list(window_pairs):
            a, b = key
            rows.pop(key, None)
            forward.pop(a, None)
            back.pop(b, None)
        for a, b in zip(left, replacement):
            rows[a, b] = dict(from_event_id=a, to_event_id=b, from_start_s=times[a],
                              to_start_s=times[b], is_join=0,
                              to_state_override='1' if b == coarse else '')
            forward[a], back[b] = b, a
        audit.append((right[0], replacement[0], times[right[0]], decision,
                      scores[0], scores[-1], (min(scores[1:-1]) if len(scores) > 2 else float('nan'))))
    with (results / 'multi_member_growth_review.csv').open(
            'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['first_event_id', 'first_chain_successor', 'start_s', 'decision',
                         'ordered_score', 'insertion_score', 'best_rotation_score'])
        writer.writerows(audit)
    return audit


def recover_short_chains(source, results, positions, times):
    path = results / 'merged_stitched_chains.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = {(int(r['from_event_id']), int(r['to_event_id'])): r for r in reader}
    retained = {event for edge in rows for event in edge}
    rejected = defaultdict(list)
    for row in read_rows(results / 'merged_density_members.csv'):
        if row['retained'] == '0' and int(row['event_id']) not in retained:
            rejected[int(row['original_chain_id'])].append(int(row['event_id']))
    ranked = defaultdict(list)
    for event, position in positions.items():
        ranked[position].append(event)
    for events in ranked.values():
        events.sort(key=lambda event: (times[event], event))
    growth_audit = review_multi_member_growth(source, results, ranked, positions, times, rows)
    retained = {event for edge in rows for event in edge}

    forward = {a: b for a, b in rows}
    back = {b: a for a, b in rows}
    review_chains = list(rejected.values())
    for head in sorted(set(forward) - set(back), key=times.get):
        order = ranked[positions[head]]
        if len(order) < 2 or head != order[1]:
            continue
        chain = [head]
        while chain[-1] in forward:
            chain.append(forward[chain[-1]])
        review_chains.append(chain)

    candidates = []
    for chain in review_chains:
        block = []
        for event in chain:
            order = ranked[positions[event]]
            if len(order) > 1 and event == order[1] and order[0] in retained:
                first = order[0]
                if block and forward.get(block[-1][0]) != first:
                    candidates.append(block)
                    block = []
                block.append((first, event))
            elif block:
                candidates.append(block)
                block = []
        if block:
            candidates.append(block)

    with (results / 'short_chain_candidates.csv').open(
            'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chain_id', 'from_event_id', 'to_event_id', 'from_start_s', 'to_start_s'])
        for chain_id, block in enumerate(candidates, 1):
            for (_, first), (_, second) in zip(block, block[1:]):
                writer.writerow([chain_id, first, second, times[first], times[second]])

    wanted = set()
    for block in candidates:
        for event in block[-1]:
            if event in forward:
                wanted.add(forward[event])
        for first, second in block:
            wanted.update((first, second))
            previous = back.get(first)
            for _ in range(3):
                if previous is None:
                    break
                wanted.add(previous)
                previous = back.get(previous)
    features = read_features(source, results, wanted) if wanted else {}
    audit = [(head, resumed, start, '', 'multi_member_growth', 1)
             for head, resumed, start, decision, *_ in growth_audit if decision == 'new_head']

    def unlink(a, b):
        rows.pop((a, b))
        del forward[a]
        del back[b]

    def link(a, b):
        assert a not in forward and b not in back and times[a] < times[b]
        forward[a] = b
        back[b] = a
        rows[a, b] = dict(from_event_id=a, to_event_id=b, from_start_s=times[a],
                          to_start_s=times[b], is_join=0)

    tested = []
    used = set()
    for block in sorted(candidates, key=lambda block: times[block[0][0]]):
        for index, (first, second) in enumerate(block):
            previous = back.get(first)
            if previous is None:
                continue
            baseline = [previous]
            while len(baseline) < 3 and baseline[-1] in back:
                baseline.append(back[baseline[-1]])
            evidence = confirmed_platform(baseline[::-1], first, second, features)
            tested.append((second, times[second], first, evidence[0] if evidence else '',
                           evidence[1] if evidence else 'no_match'))
            if evidence is None:
                continue
            remaining = block[index:]
            if any(a in used or b in used for a, b in remaining):
                continue
            if any(forward.get(a) != c or forward.get(b) not in (None, d) or back.get(d) not in (None, b)
                   for (a, b), (c, d) in zip(remaining, remaining[1:])):
                continue
            last_first, last_second = remaining[-1]
            nxt = forward.get(last_first)
            other_next = forward.get(last_second)
            # A head swap must not override a better measured match at either exit.
            values = features[evidence[0]]
            swap_exit = exit_preserves_match(values, last_first, last_second, nxt, other_next)
            if not swap_exit:
                tested[-1] = (second, times[second], first, evidence[0], 'original_exit_kept')
            other_previous = back.get(second)
            unlink(previous, first)
            if other_previous is not None:
                unlink(other_previous, second)
            if swap_exit and nxt is not None:
                unlink(last_first, nxt)
            if swap_exit and other_next is not None:
                unlink(last_second, other_next)
            link(previous, second)
            for (_, a), (_, b) in zip(remaining, remaining[1:]):
                if a not in forward:
                    link(a, b)
            if swap_exit and nxt is not None:
                link(last_second, nxt)
            if swap_exit and other_next is not None:
                link(last_first, other_next)
            used.update(event for pair in remaining for event in pair)
            audit.append((first, second, times[first], evidence[0], evidence[1], len(remaining)))
            break
    with (results / 'chain_review_checks.csv').open(
            'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['reviewed_event_id', 'start_s', 'first_event_id', 'platform_id', 'evidence'])
        writer.writerows(tested)

    if audit or growth_audit:
        starts = sorted(set(forward) - set(back), key=lambda event: (times[event], event))
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for chain, event in enumerate(starts, 1):
                while event in forward:
                    nxt = forward[event]
                    writer.writerow(dict(rows[event, nxt], chain_id=chain))
                    event = nxt
    with (results / 'short_chain_recovery.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['new_head', 'resumed_old_chain', 'head_s', 'evidence_platform',
                         'evidence_type', 'recovered_rounds'])
        writer.writerows(audit)
    print('short-chain recoveries', len(audit))
