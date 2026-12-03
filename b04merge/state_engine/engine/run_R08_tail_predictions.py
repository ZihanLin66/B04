import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from run_R08_platform_cpi_trim import read_rows, row_units
from run_R08_merge_platform_chains import assign_gray_positions
from r08_review_final_rotations import review_final_rotations
from discarded_cpi_gap import DiscardedCPIGaps


def endpoint_pri_matches(left, right, features, fused_pri):
    measured = [(values[left], values[right]) for values in features
                if left in values and right in values]
    if not measured:
        measured = [(fused_pri[left], fused_pri[right])]
    # Use the earlier CPI as the reference, as in the other PRI matches.
    return all(a > 0 and b > 0 and abs(a - b) <= 0.03 * a + 1e-9 for a, b in measured)


def join_trimmed_endpoints(source, results, segments, edge_rows, events, discarded):
    config_path = source / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
    native_pulses = int(config.get('max_pulses_per_CPI', 16))
    period = float(config.get('period_s', 0.4))
    times = {event: float(row['start_s']) for event, row in events.items()}
    candidates = {}
    for chain, (members, _) in segments.items():
        if len(members) < 2:
            continue
        tail = members[-1]
        row = events[tail]
        pri = float(row['PRI_median_us'])
        nominal = float(row.get('nominal_CPI_duration_us') or 'nan')
        if not nominal > 0:
            nominal = pri * native_pulses
        tolerance = nominal / 1e6
        if not tolerance > 0:
            continue
        for other, (next_members, _) in segments.items():
            if chain == other or len(next_members) < 2:
                continue
            head = next_members[0]
            gap = times[head] - times[tail]
            periods = round(gap / period)
            residual = abs(gap - periods * period)
            if not 1 <= periods <= 5 or residual > tolerance + 1e-12:
                continue
            if periods <= 3 or discarded.has_required_discarded_rounds(
                    discarded.evidence(tail, head, times[tail], periods, tolerance, period), periods):
                candidates[chain, other] = periods, residual, other, tolerance

    joined = {}
    if candidates:
        tails = sorted({tail for tail, _ in candidates})
        heads = sorted({head for _, head in candidates})
        tail_index = {tail: index for index, tail in enumerate(tails)}
        head_index = {head: index for index, head in enumerate(heads)}
        # An unmatched tail costs more than all valid timing errors combined.
        unmatched = 4 * (len(tails) + 1)
        costs = np.full((len(tails), len(heads) + len(tails)), float(unmatched * 2))
        costs[:, len(heads):] = unmatched
        for (tail, head), (periods, residual, _, _) in candidates.items():
            costs[tail_index[tail], head_index[head]] = residual / period + periods * 1e-9
        for row, col in zip(*linear_sum_assignment(costs)):
            if col < len(heads):
                pair = tails[row], heads[col]
                joined[pair[0]] = candidates[pair]
    joined_heads = {entry[2] for entry in joined.values()}
    with (results / 'post_pri_chain_join_candidates.csv').open(
            'w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['tail_event_id', 'head_event_id', 'periods', 'residual_s',
                         'one_cpi_tolerance_s', 'selected'])
        for (tail, head), (periods, residual, _, tolerance) in sorted(candidates.items()):
            writer.writerow([segments[tail][0][-1], segments[head][0][0], periods,
                             residual, tolerance, int(tail in joined and joined[tail][2] == head)])
    merged = {}
    audit = []
    for chain in sorted(set(segments) - joined_heads):
        members, trimmed = segments[chain]
        current = chain
        while current in joined:
            periods, residual, other, tolerance = joined[current]
            following, trimmed = segments[other]
            a, b = members[-1], following[0]
            edge_rows[a,b] = dict(from_event_id=a, to_event_id=b, from_start_s=times[a],
                                 to_start_s=times[b], is_join=1, to_state_override='')
            audit.append([chain, a, b, times[a], times[b], periods, residual, tolerance])
            members += following
            current = other
        merged[chain] = members, trimmed
    with (results / 'post_pri_chain_joins.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id','tail_event_id','head_event_id','tail_start_s','head_start_s',
                         'periods','residual_s','one_cpi_tolerance_s'])
        writer.writerows(audit)
    print('Post-PRI endpoint joins', len(audit))
    return merged


def apply_final_density_threshold(results, rows, unit_states):
    minimum = {int(row['event_id']): int(row['minimum_groups'])
               for row in read_rows(results / 'merged_density_members.csv')}
    forward = {int(row['from_event_id']): row for row in rows}
    incoming = {int(row['to_event_id']) for row in rows}
    heads = set(unit_states) - incoming
    retained = []
    removed = []
    next_chain_id = max([0] + [int(row['chain_id']) for row in rows])
    for head in sorted(heads):
        chain = [head]
        while chain[-1] in forward:
            chain.append(int(forward[chain[-1]]['to_event_id']))
        original_id = forward[head]['chain_id'] if head in forward else ''
        pending = [chain]
        kept_segments = 0
        while pending:
            segment = pending.pop()
            valid = [len(segment) >= minimum[event] for event in segment]
            if all(valid):
                kept_segments += 1
                chain_id = original_id
                if kept_segments > 1:
                    next_chain_id += 1
                    chain_id = next_chain_id
                retained.extend(dict(forward[event], chain_id=chain_id) for event in segment[:-1])
                continue
            start = 0
            for i, event in enumerate(segment):
                if not valid[i]:
                    removed.append([original_id, event, len(segment), minimum[event]])
                    unit_states.pop(event)
                    if i > start:
                        pending.append(segment[start:i])
                    start = i + 1
            if start < len(segment):
                pending.append(segment[start:])
    with (results / 'final_density_rejections.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id', 'unit_id', 'segment_groups', 'minimum_groups'])
        writer.writerows(removed)
    print('Final density removals', len(removed))
    return retained


def reject_nearby_short_chains(results, rows, unit_states, unit_gray):
    members = defaultdict(set)
    for row in rows:
        members[int(row['chain_id'])].update(
            (int(row['from_event_id']), int(row['to_event_id'])))
    gray_times = {chain: {unit_gray[event][1] for event in events}
                  for chain, events in members.items()}
    integer_chains = {chain for chain, times in gray_times.items()
                      if any(abs(time - round(time)) <= 0.0001 + 1e-12 for time in times)}
    positions = sorted((time, chain) for chain, times in gray_times.items() for time in times)
    times = [time for time, _ in positions]
    rejected = {}
    for time, chain in positions:
        if len(members[chain]) >= 10 or chain in rejected:
            continue
        start = bisect_left(times, time - 0.18 - 1e-12)
        stop = bisect_right(times, time + 0.18 + 1e-12)
        for other_time, other in positions[start:stop]:
            if other == chain or abs(time - other_time) <= 1e-12:
                continue
            if len(members[other]) >= 10 or (other in integer_chains and chain not in integer_chains):
                rejected[chain] = (other, time, other_time)
                break
    for chain in rejected:
        for event in members[chain]:
            unit_states.pop(event)
    with (results / 'final_nearby_short_chain_rejections.csv').open(
            'w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id', 'members', 'other_chain_id', 'gray_s', 'other_gray_s', 'gap_s'])
        for chain, (other, time, other_time) in sorted(rejected.items()):
            writer.writerow([chain, len(members[chain]), other, time, other_time, abs(time - other_time)])
    print('Final nearby short-chain removals', len(rejected))
    return [row for row in rows if int(row['chain_id']) not in rejected]


def reject_short_chains_without_lattice_anchor(results, rows, unit_states, unit_gray, events,
                                               member_limit=15, lattice_s=0.2, tolerance_s=0.05):
    """少于 15 个成员的链，至少要有一个成员的 CPI 起点或灰线落在 0.2s 整数倍附近 0.05s 内。"""
    members = defaultdict(set)
    for row in rows:
        members[int(row['chain_id'])].update(
            (int(row['from_event_id']), int(row['to_event_id'])))

    def near_lattice(value):
        if value is None or value != value:
            return False
        return abs(value - round(value / lattice_s) * lattice_s) < tolerance_s

    kept, removed = [], []
    for row in rows:
        chain = int(row['chain_id'])
        chain_members = members[chain]
        if len(chain_members) >= member_limit:
            kept.append(row)
            continue
        anchored = any(near_lattice(float(events[event]['start_s']))
                       or near_lattice(unit_gray[event][1])
                       for event in chain_members)
        if anchored:
            kept.append(row)
        elif chain not in {entry[0] for entry in removed}:
            removed.append([chain, len(chain_members)])
    dropped = {row[0] for row in removed}
    for chain in dropped:
        for event in members[chain]:
            unit_states.pop(event, None)
    with (results / 'final_short_chain_lattice_rejections.csv').open(
            'w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id', 'members'])
        writer.writerows(removed)
    print('Short chains without lattice anchor removed', len(dropped))
    return kept


def run(source, results, trim_endpoints=True):
    edges = defaultdict(dict)
    edge_rows = {}
    with (results / 'merged_stitched_chains.csv').open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        edge_columns = reader.fieldnames
        for row in reader:
            a, b = int(row['from_event_id']), int(row['to_event_id'])
            edges[int(row['chain_id'])][a] = b
            edge_rows[a, b] = row

    features = [{int(row['event_id']): float(row['pri_s']) * 1e6 for row in read_rows(file)}
                for file in sorted(results.glob('platform_*_unit_features.csv'))]
    events = {int(row['event_id']): row for row in read_rows(source / 'events.csv')}
    fused_pri = {event: float(row['PRI_median_us']) for event, row in events.items()}
    trim_audit = []
    retained_edges = []

    candidate_successors = defaultdict(set)
    for file in sorted(results.glob('platform_*_ordered_links.csv')):
        platform = file.stem.split('_')[1]
        for row in read_rows(file):
            candidate_successors[platform, int(row['from_event_id'])].add(int(row['to_event_id']))

    platform_units = {}
    platform_files = {}
    raw_times = {}
    terminal_times = {}
    config_path = source / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
    native_pulses = int(config.get('max_pulses_per_CPI', 16))
    gray_positions = assign_gray_positions(read_rows(source / 'candidate_starts.csv'))
    unit_gray = {}
    rejected_gray = {int(row['event_id']) for row in read_rows(source / 'scheduling_groups.csv')
                     if row['accepted'] == 'False'}
    rejected_gray_rows = defaultdict(list)
    for file in sorted(source.glob('*_comparison.csv')):
        platform = file.stem.split('_')[-2]
        platform_files[platform] = file
        units = {}
        for row in read_rows(results / ('platform_%s_chains.csv' % platform)):
            gray = gray_positions[int(row['scheduling_group_id']), float(row['start_s'])]
            for unit in row_units(row):
                assert units.setdefault(unit[0], unit) == unit
                assert unit_gray.setdefault(unit[0], gray) == gray
        platform_units[platform] = units
        times = []
        ends = {}
        rejected_starts = {}
        for row in read_rows(file):
            time = float(row['toa_s'])
            event = int(row['event_id'])
            if event < 0:
                continue
            times.append(time)
            ends[event] = max(time, ends.get(event, time))
            if event in rejected_gray:
                rejected_starts[event] = min(time, rejected_starts.get(event, time))
        rejected_gray_rows[platform] = [(start, ends[event], event)
                                        for event, start in rejected_starts.items()]
        times.sort()
        raw_times[platform] = times
        terminal_times[platform] = {first: max(ends[event] for event in unit)
                                    for first, unit in units.items()}

    segments = {}
    for chain, following in sorted(edges.items()):
        head, = set(following) - set(following.values())
        members = [head]
        while members[-1] in following:
            members.append(following[members[-1]])
        start, stop = 0, len(members)
        if trim_endpoints:
            while stop - start > 1 and not endpoint_pri_matches(
                    members[start], members[start + 1], features, fused_pri):
                trim_audit.append([chain, 'head', members[start], members[start + 1]])
                start += 1
            while stop - start > 1 and not endpoint_pri_matches(
                    members[stop - 2], members[stop - 1], features, fused_pri):
                trim_audit.append([chain, 'tail', members[stop - 1], members[stop - 2]])
                stop -= 1
        segments[chain] = members[start:stop], stop < len(members)

    observed_platforms = defaultdict(set)
    for platform, units in platform_units.items():
        for event in units:
            observed_platforms[event].add(platform)
    discarded = DiscardedCPIGaps(source, observed_platforms)
    segments = join_trimmed_endpoints(source, results, segments, edge_rows, events, discarded)
    linked_predecessors = {current: previous
                           for members, _ in segments.values()
                           for previous, current in zip(members, members[1:])}
    gap_periods = {}
    for name in ('final_gap_joins.csv', 'post_pri_chain_joins.csv'):
        path = results / name
        if path.exists():
            for row in read_rows(path):
                gap_periods[int(row['tail_event_id']), int(row['head_event_id'])] = int(row['periods'])
    period = float(config.get('period_s', 0.4))
    restored_between = {}
    unit_states = {}
    audit = []
    for chain, (members, tail_was_trimmed) in sorted(segments.items()):
        final_rows = [dict(edge_rows[a, b], chain_id=chain) for a, b in zip(members, members[1:])]
        retained_edges.extend(final_rows)
        coarse_overrides = {int(row['to_event_id']) for row in final_rows
                            if row.get('to_state_override') == '1'}
        tail = members[-1]
        checks = {}
        for platform, ends in terminal_times.items():
            if tail not in ends:
                continue
            end = ends[tail]
            times = raw_times[platform]
            checks[platform] = bisect_right(times, end + 1.2) - bisect_left(times, end + 0.4)
        assert checks
        truncated = all(count == 0 for count in checks.values())
        continuation = {
            platform: {event for event in candidate_successors[platform, tail]
                       if linked_predecessors.get(event, tail) == tail}
            for platform in checks
        }
        unresolved = tail_was_trimmed or any(continuation.values())
        apply_suffix = len(members) >= 14 and not truncated
        position = 0
        for index, event in enumerate(members):
            if index:
                previous = members[index - 1]
                periods = gap_periods.get((previous, event), 1)
                duration = fused_pri[previous] * native_pulses / 1e6
                evidence = discarded.evidence(previous, event, float(events[previous]['start_s']),
                                               periods, duration, period, rejected_gray_rows)
                if evidence:
                    restored_between[previous, event] = [
                        (platform, fragment, 1 if position + step <= 10 else 2)
                        for (platform, step), fragments in evidence.items() for fragment in fragments]
                position += periods if evidence else 1
            state = 0 if position == 0 else 1 if position <= 10 else 2
            if event in coarse_overrides or (apply_suffix and index >= len(members) - 2):
                state = 1
            assert event not in unit_states
            unit_states[event] = state
        for platform, points in sorted(checks.items()):
            audit.append([chain, tail, platform, terminal_times[platform][tail],
                          points, int(truncated), int(unresolved), int(apply_suffix),
                          '|'.join(map(str, sorted(continuation[platform])))])
    rotation_audit = review_final_rotations(source, results, retained_edges, unit_states)
    with (results / 'final_rotation_checks.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['left_gray_s', 'right_gray_s', 'units', 'decision', 'shift',
                         'original_score', 'rotated_score', 'coarse_unit_id'])
        writer.writerows(rotation_audit)
    print('Final rotations', dict(Counter(row[3] for row in rotation_audit)))
    retained_edges = apply_final_density_threshold(results, retained_edges, unit_states)
    retained_edges = reject_nearby_short_chains(results, retained_edges, unit_states, unit_gray)
    retained_edges = reject_short_chains_without_lattice_anchor(
        results, retained_edges, unit_states, unit_gray, events)
    restored = defaultdict(dict)
    conflicts = set()
    for row in retained_edges:
        pair = int(row['from_event_id']), int(row['to_event_id'])
        for platform, event, state in restored_between.get(pair, ()):
            if restored[platform].setdefault(event, state) != state:
                conflicts.add((platform, event))
    for platform, event in conflicts:
        del restored[platform][event]
    with (results / 'restored_gap_cpi_states.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['platform_id', 'event_id', 'target_state'])
        for platform, states in sorted(restored.items()):
            writer.writerows((platform, event, state) for event, state in sorted(states.items()))
    retained_edges.sort(key=lambda row: (int(row['chain_id']), float(row['from_start_s'])))
    with (results / 'endpoint_pri_trimmed_chains.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=edge_columns)
        writer.writeheader()
        writer.writerows(retained_edges)
    with (results / 'endpoint_pri_trim_audit.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id', 'side', 'removed_unit_id', 'neighbor_unit_id'])
        writer.writerows(trim_audit)
    print('PRI endpoint trims', dict(Counter(row[1] for row in trim_audit)))
    with (results / 'tail_observation_checks.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['chain_id', 'tail_unit_id', 'platform_id', 'tail_end_s',
                         'points_0_4_to_1_2s', 'truncated', 'unresolved_break', 'applied_coarse_tail',
                         'candidate_successor_ids'])
        writer.writerows(audit)

    scores = Counter()
    for platform, file in platform_files.items():
        states = dict(restored[platform])
        for first, unit in platform_units[platform].items():
            if first not in unit_states:
                continue
            for event in unit:
                state = unit_states[first]
                assert states.setdefault(event, state) == state
        assert set(states.values()) <= {0, 1, 2}, 'Invalid predicted state'
        with (results / ('platform_%s_predictions.csv' % platform)).open(
                'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['event_id', 'target_state'])
            writer.writerows(sorted(states.items()))
        count = correct = 0
        for row in read_rows(file):
            truth = row.get('true_state')
            if truth:
                count += 1
                correct += states.get(int(row['event_id']), 0) == int(truth)
        if count:
            scores[platform] = (count, correct)
    with (results / 'tail_prediction_metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['platform_id', 'records', 'correct', 'accuracy'])
        writer.writerows((platform, count, correct, correct / count)
                         for platform, (count, correct) in scores.items())
    print('chains',len(segments),'truncated',len({row[0] for row in audit if row[5]}), 'unresolved', len({row[0] for row in audit if row[6]}))
    print('scores', dict(scores))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--skip-endpoint-pri', action='store_true')
    args = parser.parse_args()
    run(args.source, args.results, not args.skip_endpoint_pri)
