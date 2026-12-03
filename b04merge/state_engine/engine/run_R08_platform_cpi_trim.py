import argparse
import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from pri_waveform_templates import template_pri

GRAY_COALESCE_S = 0.030


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def row_units(row):
    starts = [int(value) for value in row['kept_unit_start_ids'].split('|') if value]
    events = [int(value) for value in row['kept_event_ids'].split('|') if value]
    if not starts:
        assert not events
        return []
    width, remainder = divmod(len(events), len(starts))
    assert not remainder and width and events[::width] == starts
    return [tuple(events[i:i+width]) for i in range(0, len(events), width)]


def stabilize(counts):
    rounds = 0
    while True:
        updated = [min(count, left + right)
                   for count, left, right in zip(counts, [0] + counts[:-1], counts[1:] + [0])]
        if updated == counts:
            return counts, rounds
        counts = updated
        rounds += 1


def ordered_pairs(left, right, features, allow_new_prefix=True, admitted=None):
    """Match in order, using measured features to choose ending chains."""
    if not left or not right:
        return []
    if len(right) >= len(left):
        # 保序：左边第 i 个接右边第 i 个，多出来的挂到末尾当候选，
        # 不再"新增占队首"（新增链由 r08_recover_short_chains 的证据复查确认）。
        return list(zip(left, right))

    # Before the chain-head review, use a provisional order-only pairing.
    if admitted is None or not any(event in admitted for event in left):
        return list(zip(left, right))

    def evidence(a, b):
        if a not in features or b not in features:
            return 0
        pri_a, amp_a = features[a]
        pri_b, amp_b = features[b]
        return ((1 if abs(pri_b - pri_a) <= 0.1 * pri_a else -1)
                + (1 if abs(amp_b - amp_a) < 10 else -1))

    # Preserve admitted members first, then rank the equally continuous options by features.
    best = [((0, 0), (), 1)] + [None] * len(right)
    for a in left:
        for count in range(len(right), 0, -1):
            previous = best[count - 1]
            if previous is None:
                continue
            score = (previous[0][0] + int(a in admitted),
                     previous[0][1] + evidence(a, right[count - 1]))
            current = best[count]
            if current is None or score > current[0]:
                best[count] = (score, previous[1] + (a,), previous[2])
            elif score == current[0]:
                best[count] = (score, current[1], min(2, current[2] + previous[2]))
    (known_count, feature_score), selected, alternatives = best[-1]
    if feature_score <= 0 or alternatives > 1:
        known = [event for event in left if event in admitted]
        candidates = [event for event in left if event not in admitted]
        slots = len(right) - known_count
        keep = set(known[-known_count:]) if known_count else set()
        if slots:
            keep.update(candidates[-slots:])
        selected = [event for event in left if event in keep]
    return list(zip(selected, right))


def supplement_cpis(observations, events_by_id, native_cpi_pulses, config=None):
    supplemental = defaultdict(dict)
    supplemented_pri = defaultdict(dict)
    maximum_missing = max(native_cpi_pulses // 10, 10)
    for event, by_platform in observations.items():
        if all(len(pulses) == native_cpi_pulses for pulses in by_platform.values()):
            continue
        pri = float(events_by_id[event]['PRI_median_us']) * 1e-6
        reference = sorted(time for time, _, _ in max(by_platform.values(), key=len))
        template = template_pri(reference, config or {})
        if template is not None:
            positions = [(time - reference[0]) / template for time in reference]
            slots = [round(position) for position in positions]
            if (slots[-1] < native_cpi_pulses and len(set(slots)) == len(slots)
                    and all(abs(position - slot) <= 0.2 + 1e-9
                            for position, slot in zip(positions, slots))):
                pri = template
        if not pri > 0:
            continue
        origin = min(t for pulses in by_platform.values() for t, _, _ in pulses)
        slots = defaultdict(dict)
        for platform, pulses in by_platform.items():
            for elapsed, pulse_id, _ in pulses:
                position = (elapsed - origin) / pri
                slot = round(position)
                if 0 <= slot < native_cpi_pulses and abs(position - slot) <= 0.2:
                    slots[platform].setdefault(slot, (platform, pulse_id))
        references = {}
        for platform, pulses in by_platform.items():
            local = slots[platform]
            if len(pulses) != len(local) or len(local) < max(2, native_cpi_pulses - maximum_missing):
                continue
            ordered = sorted(local)
            arrival = {pulse_id: time for time, pulse_id, _ in pulses}
            local_pri = median((arrival[local[b][1]] - arrival[local[a][1]]) / (b - a)
                               for a, b in zip(ordered, ordered[1:]))
            if len(local) < native_cpi_pulses:
                missing = sorted(set(range(native_cpi_pulses)) - local.keys())
                supplemental[platform][event] = {slot: (platform, '') for slot in missing}
                supplemented_pri[platform][event] = local_pri
            references[platform] = local_pri
        for platform, pulses in by_platform.items():
            local = slots[platform]
            if platform in references or not 0 < len(pulses) < native_cpi_pulses or len(local) != len(pulses):
                continue
            missing = sorted(set(range(native_cpi_pulses)) - local.keys())
            if references:
                donor = min(references, key=lambda other: (-len(slots[other]), other))
                supplemental[platform][event] = {
                    slot: slots[donor].get(slot, (donor, '')) for slot in missing}
                supplemented_pri[platform][event] = references[donor]
    return supplemental, supplemented_pri


def run(source, output, native_cpi_pulses=16, cpis_per_unit=2):
    nominal_unit_pulses = native_cpi_pulses * cpis_per_unit
    minimum_unit_pulses = (nominal_unit_pulses * 45 + 99) // 100
    output.mkdir(exist_ok=False)
    starts = defaultdict(set)
    windows = defaultdict(list)
    for row in read_rows(source / 'candidate_starts.csv'):
        group = int(row['scheduling_group_id'])
        time = float(row['candidate_start_s'])
        starts[group].add(time)
        windows[row['supporting_groups'], row['shared_start_s'], row['shared_end_s']].append((time, group))

    tolerance = 0.0001
    subgroups = {}
    position_index = {}
    for group, times in starts.items():
        cuts = []
        for time in sorted(times):
            if not cuts or time - cuts[-1] > GRAY_COALESCE_S + 1e-12:
                cuts.append(time)
            position_index[group, time] = len(cuts) - 1
        subgroups[group] = cuts

    events_by_id = {int(row['event_id']): row for row in read_rows(source / 'events.csv')}
    event_times = {event: float(row['start_s']) for event, row in events_by_id.items()}
    members = defaultdict(list)
    for row in read_rows(source / 'scheduling_groups.csv'):
        group = int(row['scheduling_group_id'])
        if row['accepted'] != 'True' or group not in subgroups:
            continue
        event = int(row['event_id'])
        index = bisect_right(subgroups[group], event_times[event] + tolerance + 1e-12) - 1
        if index >= 0:
            members[group, index].append(event)
    for events in members.values():
        events.sort(key=lambda event: (event_times[event], event))

    chains = []
    for positions in windows.values():
        positions.sort()
        assert len(positions) == 4
        chains.append([(time, group, position_index[group, time])
                       for time, group in positions])
    chains.sort()

    eligible_events = {event for events in members.values() for event in events}
    platform_labels = {}
    truth_available = {}
    observations = defaultdict(lambda: defaultdict(list))
    for path in sorted(source.glob('*_comparison.csv')):
        platform = path.stem.split('_')[-2]
        labels = defaultdict(Counter)
        for row in read_rows(path):
            event = int(row['event_id'])
            if event not in eligible_events:
                continue
            truth = row.get('true_state')
            labels[event][int(float(truth)) if truth else None] += 1
            observations[event][platform].append((float(row['toa_s']), row['pulse_id'], float(row['pa_dbm'])))
        platform_labels[platform] = labels
        truth_available[platform] = any(None not in counts for counts in labels.values())

    config_path = source / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
    supplemental, supplemented_pri = supplement_cpis(observations, events_by_id, native_cpi_pulses, config)

    summary = []
    for platform, labels in platform_labels.items():
        filled = supplemental[platform]
        kept, rejected, incomplete = set(), set(), set()
        pairs = {}
        partial_pairs = {}
        for key, events in members.items():
            observed = [event for event in events if event in labels]
            pairs[key] = []
            for i in range(0, len(observed) - cpis_per_unit + 1, cpis_per_unit):
                pair = tuple(observed[i:i + cpis_per_unit])
                observed_count = sum(sum(labels[event].values()) for event in pair)
                available_count = observed_count + sum(len(filled.get(event, {})) for event in pair)
                if available_count >= minimum_unit_pulses:
                    pairs[key].append(pair)
                    if available_count < nominal_unit_pulses:
                        partial_pairs[pair] = (observed_count, available_count)
            incomplete.update(set(observed) - {event for pair in pairs[key] for event in pair})
        changed = max_rounds = 0
        links = defaultdict(set)
        features = {}
        for units in pairs.values():
            for unit in units:
                amplitudes = []
                intervals = []
                for event in unit:
                    pulses = sorted(observations[event][platform])
                    amplitudes.extend(amplitude for _, _, amplitude in pulses)
                    if event in supplemented_pri[platform]:
                        intervals.extend([supplemented_pri[platform][event]] * (native_cpi_pulses - 1))
                    else:
                        intervals.extend(b[0] - a[0] for a, b in zip(pulses, pulses[1:]) if b[0] > a[0])
                if intervals:
                    features[unit[0]] = median(intervals), mean(amplitudes)
        with (output / ('platform_' + platform + '_unit_features.csv')).open(
                'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['event_id', 'pri_s', 'pa_dbm'])
            writer.writerows((event, pri, pa) for event, (pri, pa) in sorted(features.items()))
        with (output / ('platform_' + platform + '_chains.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['chain_id', 'position', 'start_s', 'scheduling_group_id', 'before_units_32',
                             'after_units_32', 'rounds', 'kept_unit_start_ids',
                             'kept_event_ids', 'removed_event_ids'])
            for chain, positions in enumerate(chains, 1):
                observed = [pairs.get((group, index), []) for _, group, index in positions]
                before = list(map(len, observed))
                after, rounds = stabilize(before)
                changed += rounds > 0
                max_rounds = max(max_rounds, rounds)
                survivors = [events[:count] for events, count in zip(observed, after)]
                for left, right in zip(survivors, survivors[1:]):
                    matches = ordered_pairs([pair[0] for pair in left], [pair[0] for pair in right], features)
                    for previous, current in matches:
                        links[previous, current].add(chain)
                for i, ((time, group, _), events, count) in enumerate(zip(positions, observed, after)):
                    keep, drop = events[:count], events[count:]
                    kept.update(event for pair in keep for event in pair)
                    rejected.update(event for pair in drop for event in pair)
                    writer.writerow([chain, i + 1, time, group, len(events), count, rounds,
                                     '|'.join(str(pair[0]) for pair in keep),
                                     '|'.join(str(event) for pair in keep for event in pair),
                                     '|'.join(str(event) for pair in drop for event in pair)])
        predecessors = defaultdict(set)
        successors = defaultdict(set)
        for previous, current in links:
            predecessors[current].add(previous)
            successors[previous].add(current)
        with (output / ('platform_' + platform + '_ordered_links.csv')).open(
                'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['from_event_id', 'to_event_id', 'from_start_s', 'to_start_s',
                             'supporting_gray_line_chains', 'conflict'])
            for (previous, current), support in sorted(links.items(), key=lambda kv: (
                    event_times[kv[0][0]], event_times[kv[0][1]])):
                conflict = len(successors[previous]) > 1 or len(predecessors[current]) > 1
                writer.writerow([previous, current, event_times[previous], event_times[current],
                                 '|'.join(map(str, sorted(support))), int(conflict)])
        with (output / ('platform_' + platform + '_supplements.csv')).open(
                'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['event_id', 'slot', 'source_platform_id', 'source_pulse_id'])
            for event in sorted(kept & filled.keys()):
                for slot, (donor_platform, pulse_id) in filled[event].items():
                    writer.writerow([event, slot + 1, donor_platform, pulse_id])
        with (output / ('platform_' + platform + '_partial_units.csv')).open(
                'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['first_event_id', 'second_event_id', 'start_s', 'observed_pulses',
                             'available_pulses', 'missing_pulses', 'retained'])
            for pair, (observed_count, available_count) in sorted(partial_pairs.items()):
                first = pair[0]
                second = pair[1] if len(pair) > 1 else ''
                writer.writerow([first, second, event_times[first], observed_count,
                                 available_count, nominal_unit_pulses - available_count, int(set(pair) <= kept)])
        # An event supported by another gray-line chain stays available.
        removed = (rejected | incomplete) - kept
        counts = Counter()
        for event in removed:
            counts.update(labels[event])
        summary.append([platform, len(chains), changed, max_rounds, len(rejected | kept | incomplete), len(kept),
                        len(removed), len(incomplete), len(rejected & kept),
                        *([counts[0], counts[1], counts[2]] if truth_available[platform] else [None]*3)])
    with (output / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['platform_id', 'chains', 'changed_chains', 'max_rounds', 'before_cpi',
                         'after_cpi', 'removed_cpi', 'incomplete_32_cpi', 'retained_by_other_chain_cpi', 'removed_search',
                         'removed_coarse', 'removed_fine'])
        writer.writerows(summary)
    for row in summary:
        print(*row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
