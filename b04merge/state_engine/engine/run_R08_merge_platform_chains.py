import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from run_R08_platform_cpi_trim import GRAY_COALESCE_S, ordered_pairs, read_rows, row_units
from r08_recover_short_chains import recover_short_chains
from discarded_cpi_gap import DiscardedCPIGaps


def assign_gray_positions(candidate_rows):
    starts = defaultdict(set)
    for row in candidate_rows:
        starts[int(row['scheduling_group_id'])].add(float(row['candidate_start_s']))
    position = {}
    for group, times in starts.items():
        first = float('-inf')
        for time in sorted(times):
            if time - first > GRAY_COALESCE_S + 1e-12:
                first = time
            position[group, time] = group, first
    return position


def read_proposals(results, gray_position):
    proposals = defaultdict(set)
    observed_equal = defaultdict(set)
    trimmed_equal = defaultdict(set)
    unit_positions = {}
    for file in sorted(results.glob('platform_*_chains.csv')):
        platform = int(file.stem.split('_')[1])
        chain = defaultdict(list)
        for row in read_rows(file):
            location = gray_position[int(row['scheduling_group_id']), float(row['start_s'])]
            ids = tuple(map(int, filter(None, row['kept_unit_start_ids'].split('|'))))
            for event in ids:
                assert unit_positions.setdefault(event, location) == location
            original_count = int(row['before_units_32'])
            chain[int(row['chain_id'])].append((int(row['position']), location, ids, original_count))
        for rows in chain.values():
            rows.sort()
            for (_, a, left, before_left), (_, b, right, before_right) in zip(rows, rows[1:]):
                if left and right:
                    window = a, b
                    unequal = len(left) != len(right)
                    vote = (unequal, min(len(left), len(right)), platform, left, right)
                    proposals[window].add(vote)
                    if not unequal:
                        source = observed_equal if before_left == before_right else trimmed_equal
                        source[window].add(vote)

    for window, truncated_votes in trimmed_equal.items():
        votes = proposals[window]
        genuine = observed_equal[window]
        for vote in truncated_votes - genuine:
            _, _, platform, left, right = vote
            fuller = any(other[2] == platform
                         and len(other[3]) + len(other[4]) > len(left) + len(right)
                         and left == other[3][:len(left)] and right == other[4][:len(right)]
                         for other in votes)
            conflict = any(other[2] != platform and any(
                (a == c and b != d) or (b == d and a != c)
                for a, b in zip(left, right)
                for c, d in zip(other[3], other[4])) for other in genuine)
            if fuller or conflict:
                votes.discard(vote)
                if not fuller:
                    votes.add((True, vote[1], platform, left, right))
    return proposals, unit_positions


def supported_rotation(votes, times, features_by_platform, successors, predecessors, admitted=None):
    left = sorted({event for vote in votes for event in vote[3]}, key=lambda e: (times[e], e))
    right = sorted({event for vote in votes for event in vote[4]}, key=lambda e: (times[e], e))
    size = len(left)
    if size < 2 or size != len(right):
        return {}

    support = defaultdict(list)
    for unequal, count, platform, a, b in sorted(votes):
        for pair in ordered_pairs(a, b, features_by_platform.get(platform, {}), admitted=admitted):
            support[pair].append((unequal, count, platform))
    if all(pair in support for pair in zip(left, right)):
        return {}

    preferred = min(votes)
    protected = set()
    if not preferred[0] and preferred[1] < size:
        protected.update(zip(preferred[3], preferred[4]))
    plans = []
    for shift in range(1, size):
        pairs = set(zip(left, right[shift:] + right[:shift]))
        if not protected <= pairs or not pairs <= support.keys():
            continue
        if any(successors.get(a, b) != b or predecessors.get(b, a) != a for a, b in pairs):
            continue
        plans.append(pairs)
    return {pair: support[pair] for pair in plans[0]} if len(plans) == 1 else {}


def merge_links(proposals, times, features_by_platform, admitted=None):
    links = {}
    predecessors = {}
    successors = {}
    stats = Counter()
    rotation_overrides = set()
    ordered = sorted(proposals.items(), key=lambda item: (min(item[1])[:2], item[0]))
    for window, votes in ordered:
        rotation = supported_rotation(votes, times, features_by_platform, successors, predecessors, admitted)
        if rotation:
            for (a, b), evidence in sorted(rotation.items()):
                successors[a], predecessors[b] = b, a
                _, size, platform = min(evidence)
                if (a, b) not in links:
                    links[a, b] = (platform, size, set())
                links[a, b][2].update(pf for _, _, pf in evidence)
            # The last arriving unit of the destination group is the coarse-transition member.
            rotation_overrides.add(max(rotation, key=lambda pair: (times[pair[1]], pair[1])))
            stats['supported_rotations'] += 1
            continue
        for _, size, platform, left, right in sorted(votes):
            features = features_by_platform.get(platform, {})
            former = set(ordered_pairs(left, right, features, admitted=admitted))
            anchors = [(a, successors[a]) for a in left if a in successors and successors[a] in right]
            free_left = [a for a in left if a not in successors]
            free_right = [b for b in right if b not in predecessors]
            selected = list(anchors)
            selected.extend(ordered_pairs(free_left, free_right, features,
                                          allow_new_prefix=not anchors, admitted=admitted))
            # Other overlapping windows can already have established the same pair.
            selected.extend((a, b) for a, b in former if successors.get(a) == b)
            stats['proposals_reordered'] += bool(set(selected) - former)
            for a, b in sorted(set(selected), key=lambda edge: times[edge[0]]):
                if (a in successors and successors[a] != b) or (b in predecessors and predecessors[b] != a):
                    continue
                successors[a], predecessors[b] = b, a
                if (a, b) not in links:
                    links[a, b] = (platform, size, set())
                links[a, b][2].add(platform)
    return links, stats, rotation_overrides


def reconnect_rotated_chains(proposals, links):
    successors = {a: b for a, b in links}
    predecessors = {b: a for a, b in links}
    repairs = set()
    for _, votes in sorted(proposals.items()):
        plans = defaultdict(set)
        for unequal, size, platform, left, right in votes:
            if unequal or size < 2:
                continue
            right_index = {event: i for i, event in enumerate(right)}
            anchors = [(i, right_index[successors[a]]) for i, a in enumerate(left)
                       if a in successors and successors[a] in right_index]
            if not any(j != i for i, j in anchors):
                continue
            shifts = {(j - i) % size for i, j in anchors}
            if len(shifts) != 1:
                continue
            shift = shifts.pop()
            rotation = tuple(zip(left, right[shift:] + right[:shift]))
            if any((a in successors and successors[a] != b)
                   or (b in predecessors and predecessors[b] != a) for a, b in rotation):
                continue
            missing = tuple((a, b) for a, b in rotation if (a, b) not in links)
            if missing and all(a in predecessors and b in successors for a, b in missing):
                plans[missing, size].add(platform)
        if len(plans) == 1:
            (missing, size), platforms = next(iter(plans.items()))
            for a, b in missing:
                links[a, b] = (min(platforms), size, set(platforms))
                successors[a], predecessors[b] = b, a
                repairs.add((a, b))
    return repairs


def filter_chain_density(source, results, position, times, links, following, heads):
    group_starts = {}
    event_groups = {}
    for row in read_rows(source / 'scheduling_groups.csv'):
        group = int(row['scheduling_group_id'])
        group_starts[group] = float(row['start_s'])
        event_groups[int(row['event_id'])] = group
    density_times = sorted(group_starts.values())
    gray_times = defaultdict(set)
    for group, start in position.values():
        gray_times[group].add(start)
    gray_times = {group: sorted(starts) for group, starts in gray_times.items()}

    stats = Counter()
    with (results / 'merged_density_members.csv').open(
            'w', encoding='utf-8-sig', newline='') as members, (
            results / 'merged_density_chains.csv').open(
                'w', encoding='utf-8-sig', newline='') as connections:
        member_writer = csv.writer(members)
        edge_writer = csv.writer(connections)
        member_writer.writerow(['original_chain_id', 'chain_id', 'event_id', 'scheduling_group_id',
                                'gray_start_s', 'groups_in_2s', 'groups_per_second',
                                'minimum_groups', 'original_chain_groups', 'retained'])
        edge_writer.writerow(['chain_id', 'original_chain_id', 'from_event_id', 'to_event_id',
                              'from_start_s', 'to_start_s', 'reference_platform_id',
                              'reference_units', 'supporting_platform_ids'])
        for original_chain, head in heads:
            chain = [head]
            while chain[-1] in following:
                chain.append(following[chain[-1]])
            chain_id = 0
            previous = None
            for event in chain:
                group = event_groups[event]
                starts = gray_times[group]
                index = bisect_right(starts, times[event] + 0.0001 + 1e-12) - 1
                assert index >= 0
                gray = starts[index]
                count = bisect_right(density_times, gray + 1) - bisect_left(density_times, gray - 1)
                minimum = 3 if count <= 10 else 5 if count <= 30 else 8
                retained = len(chain) >= minimum
                stats['minimum_%d' % minimum] += 1
                if retained:
                    stats['retained_members'] += 1
                    if previous is None:
                        stats['retained_chains'] += 1
                        chain_id = stats['retained_chains']
                    else:
                        platform, units, supporting = links[previous, event]
                        edge_writer.writerow([chain_id, original_chain, previous, event,
                                              times[previous], times[event], platform, units,
                                              '|'.join(map(str, sorted(supporting)))])
                        stats['retained_links'] += 1
                else:
                    stats['removed_members'] += 1
                member_writer.writerow([original_chain, chain_id if retained else '', event, group,
                                        gray, count, count / 2, minimum, len(chain), int(retained)])
                previous = event if retained else None
    print('density:', dict(stats))


GRAY_JOIN_TOLERANCE_S = 0.0001


def find_chain_joins(chains, gray, times, tail_ids=None, head_ids=None):
    heads = sorted((gray[chains[chain][0]], times[chains[chain][0]], chain)
                   for chain in (chains if head_ids is None else head_ids))
    head_times = [start for start, _, _ in heads]
    by_tail = defaultdict(list)
    by_head = defaultdict(list)
    for chain in (chains if tail_ids is None else tail_ids):
        events = chains[chain]
        for periods in (1, 2, 3):
            expected = gray[events[-1]] + periods * 0.4
            for _, _, other in heads[bisect_left(head_times, expected - GRAY_JOIN_TOLERANCE_S):
                                    bisect_right(head_times, expected + GRAY_JOIN_TOLERANCE_S)]:
                if chain != other and times[events[-1]] < times[chains[other][0]]:
                    by_tail[chain].append((periods, other))
                    by_head[other].append((periods, chain))

    def closest(options):
        first = min(options)
        return first if sum(periods == first[0] for periods, _ in options) == 1 else None

    joined = {}
    for chain, options in by_tail.items():
        best = closest(options)
        if best is None:
            continue
        periods, other = best
        if closest(by_head[other]) == (periods, chain):
            joined[chain] = other, periods
    return joined, len(by_tail) - len(joined)


def joined_chain_ids(chains, joined):
    incoming = {other for other, _ in joined.values()}
    chain_id = {}
    for start in sorted(set(chains) - incoming):
        current = start
        while current is not None:
            chain_id[current] = start
            current = joined[current][0] if current in joined else None
    assert len(chain_id) == len(chains)
    return chain_id


def write_gap_join_audit(results, name, chains, joined, times):
    with (results / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['tail_event_id', 'head_event_id', 'tail_start_s', 'head_start_s', 'periods'])
        for left, (right, periods) in sorted(joined.items()):
            a, b = chains[left][-1], chains[right][0]
            writer.writerow([a, b, times[a], times[b], periods])


def initialize_stitched_chains(results, repairs, rotation_overrides):
    path = results / 'merged_density_chains.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    with (results / 'merged_stitched_chains.csv').open(
            'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns + ['is_join', 'to_state_override'])
        writer.writeheader()
        for row in rows:
            edge = int(row['from_event_id']), int(row['to_event_id'])
            restored = edge in repairs
            coarse = restored or edge in rotation_overrides
            writer.writerow(dict(row, is_join=int(restored), to_state_override=1 if coarse else ''))


def first_units_at_gray(positions, times):
    first = {}
    for event, position in positions.items():
        key = (times[event], event)
        first[position] = min(first.get(position, key), key)
    return {position: pair[1] for position, pair in first.items()}


def reconnect_before_final_head_check(source, results, positions, times):
    config_path = source / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
    native = int(config.get('max_pulses_per_CPI', 16))
    durations = {}
    for row in read_rows(source / 'events.csv'):
        duration = float(row.get('nominal_CPI_duration_us') or 'nan')
        if not duration > 0:
            duration = native * float(row['PRI_median_us'])
        durations[int(row['event_id'])] = duration / 1e6
    platform_units = defaultdict(set)
    for file in results.glob('platform_*_unit_features.csv'):
        platform = file.stem.split('_')[1]
        for row in read_rows(file):
            platform_units[int(row['event_id'])].add(platform)
    discarded = DiscardedCPIGaps(source, platform_units)
    path = results / 'merged_stitched_chains.csv'
    by_chain = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for row in reader:
            by_chain[int(row['chain_id'])][int(row['from_event_id'])] = row
    chains = {}
    gray = {}
    for chain, edges in by_chain.items():
        incoming = {int(row['to_event_id']) for row in edges.values()}
        head, = set(edges) - incoming
        members = [head]
        while members[-1] in edges:
            members.append(int(edges[members[-1]]['to_event_id']))
        chains[chain] = members
        gray[head] = positions[head][1]
        tail = members[-1]
        gray[tail] = positions[tail][1]
    first = first_units_at_gray(positions, times)
    thresholds = {int(row['event_id']): int(row['minimum_groups'])
                  for row in read_rows(results / 'merged_density_members.csv')}
    confirmed = {int(row['new_head']) for row in read_rows(results / 'short_chain_recovery.csv')}
    known = {chain for chain, members in chains.items()
             if members[0] == first[positions[members[0]]]
             and (members[0] in confirmed or len(members) >= thresholds[members[0]])}
    failed = set(chains) - known

    assigned = {event for members in chains.values() for event in members}
    rejected = {int(row['event_id']) for row in read_rows(results / 'merged_density_members.csv')
                if row['retained'] == '0'} - assigned
    raw = defaultdict(dict)
    for row in read_rows(results / 'merged_platform_chains.csv'):
        a, b = int(row['from_event_id']), int(row['to_event_id'])
        if a in rejected and b in rejected:
            raw[int(row['chain_id'])][a] = row
    candidate_ids = set()
    next_id = max(chains, default=0)
    for cid, edges in sorted(raw.items()):
        incoming = {int(row['to_event_id']) for row in edges.values()}
        for head in sorted(set(edges) - incoming):
            next_id += 1
            candidate_ids.add(next_id)
            members = [head]
            while members[-1] in edges:
                members.append(int(edges[members[-1]]['to_event_id']))
            chains[next_id] = members
            gray[head] = positions[head][1]
            gray[members[-1]] = positions[members[-1]][1]
            by_chain[next_id] = {event: dict(edges[event], original_chain_id=cid, is_join=0)
                                 for event in members[:-1]}

    joined = {}
    ambiguous = 0
    available = set(known)
    for right in sorted(failed | candidate_ids, key=lambda cid: (times[chains[cid][0]], cid)):
        head = chains[right][0]
        options = []
        for left in available:
            tail = chains[left][-1]
            if times[tail] >= times[head]:
                continue
            gray_gap = gray[head] - gray[tail]
            cpi_gap = times[head] - times[tail]
            matches = []
            for periods in range(1, 6):
                target = periods * 0.4
                gray_error = abs(gray_gap - target)
                cpi_error = abs(cpi_gap - target)
                if min(gray_error, cpi_error) > max(GRAY_JOIN_TOLERANCE_S, durations[tail]) + 1e-12:
                    continue
                if periods > 3 and not discarded.has_required_discarded_rounds(
                        discarded.evidence(tail, head, times[tail], periods, durations[tail]), periods):
                    continue
                if gray_error <= GRAY_JOIN_TOLERANCE_S + 1e-12:
                    matches.append((gray_error, periods, left))
                if (platform_units[tail] & platform_units[head]
                        and cpi_error <= durations[tail] + 1e-12):
                    matches.append((cpi_error, periods, left))
            if matches:
                options.append(min(matches))
        if not options:
            continue
        options.sort()
        residual, periods, left = options[0]
        if len(options) > 1 and options[1][1] == periods and abs(options[1][0] - residual) <= 1e-9:
            ambiguous += 1
            continue
        joined[left] = right, periods
        available.remove(left)
        available.add(right)
    attached = {right for right, _ in joined.values()}
    for cid in candidate_ids - attached:
        del chains[cid]
        del by_chain[cid]
    write_gap_join_audit(results, 'final_gap_joins.csv', chains, joined, times)
    if joined:
        chain_id = joined_chain_ids(chains, joined)
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for chain, edges in by_chain.items():
                writer.writerows(dict(row, chain_id=chain_id[chain]) for row in edges.values())
            for left, (right, periods) in sorted(joined.items()):
                a, b = chains[left][-1], chains[right][0]
                writer.writerow(dict(chain_id=chain_id[left], from_event_id=a, to_event_id=b,
                                     from_start_s=times[a], to_start_s=times[b], is_join=int(periods == 1),
                                     to_state_override=1 if periods == 1 else ''))
    print('final endpoint joins', len(joined), 'ambiguous tails', ambiguous)


def remove_remaining_nonleading_heads(results, positions, times):
    first_at_gray = first_units_at_gray(positions, times)
    minimum = {int(row['event_id']): int(row['minimum_groups'])
               for row in read_rows(results / 'merged_density_members.csv')}
    path = results / 'merged_stitched_chains.csv'
    by_chain = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for row in reader:
            by_chain[int(row['chain_id'])][int(row['from_event_id'])] = row
    retained = []
    audit = []
    for chain, edges in by_chain.items():
        incoming = {int(row['to_event_id']) for row in edges.values()}
        event, = set(edges) - incoming
        ordered = [event]
        while ordered[-1] in edges:
            ordered.append(int(edges[ordered[-1]]['to_event_id']))
        start = 0
        while start < len(ordered):
            event = ordered[start]
            first = first_at_gray[positions[event]]
            if event == first:
                break
            audit.append([chain, event, times[event], first, 'nonleading_head'])
            start += 1
        remaining = ordered[start:]
        if start and remaining and len(remaining) < max(minimum.get(event, 3) for event in remaining):
            audit.extend([chain, event, times[event], '', 'short_after_head_trim'] for event in remaining)
            continue
        retained.extend(edges[event] for event in remaining[:-1])
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(retained)
    with (results / 'final_head_rejections.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chain_id', 'event_id', 'start_s', 'first_unit_id', 'reason'])
        writer.writerows(audit)
    print('final head rejection records', len(audit))


def run(source, results):
    position = assign_gray_positions(read_rows(source / 'candidate_starts.csv'))
    times = {int(r['event_id']): float(r['start_s']) for r in read_rows(source / 'events.csv')}
    proposals, unit_positions = read_proposals(results, position)
    features = {int(file.stem.split('_')[1]):
                {int(row['event_id']): (float(row['pri_s']), float(row['pa_dbm']))
                 for row in read_rows(file)}
                for file in results.glob('platform_*_unit_features.csv')}
    merge_and_review(source, results, position, times, proposals, unit_positions, features)
    admitted = {int(row['to_event_id']) for row in read_rows(results / 'merged_stitched_chains.csv')}
    print('Post-head-check admitted units', len(admitted))
    merge_and_review(source, results, position, times, proposals, unit_positions, features, admitted)


def merge_and_review(source, results, position, times, proposals, unit_positions, features, admitted=None):
    links, stats, rotation_overrides = merge_links(proposals, times, features, admitted)
    repairs = reconnect_rotated_chains(proposals, links)
    print("rotated links repaired", len(repairs))
    following = {a: b for a, b in links}
    incoming = set(following.values())
    assert len(incoming) == len(following) == len(links)
    heads = sorted(set(unit_positions) - incoming, key=lambda e: (times[e], e))
    output = results / 'merged_platform_chains.csv'
    visited = 0
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['chain_id', 'from_event_id', 'to_event_id', 'from_start_s', 'to_start_s',
                         'reference_platform_id', 'reference_units', 'supporting_platform_ids'])
        for chain, event in enumerate(heads, 1):
            while event in following:
                successor = following[event]
                assert times[event] < times[successor]
                platform, units, supporting = links[event, successor]
                writer.writerow([chain, event, successor, times[event], times[successor],
                                 platform, units, '|'.join(map(str, sorted(supporting)))])
                event = successor
                visited += 1
    assert visited == len(links)
    filter_chain_density(source, results, position, times, links, following, enumerate(heads, 1))
    initialize_stitched_chains(results, repairs, rotation_overrides)
    recover_short_chains(source, results, unit_positions, times)
    reconnect_before_final_head_check(source, results, unit_positions, times)
    remove_remaining_nonleading_heads(results, unit_positions, times)
    print('supported rotations', stats['supported_rotations'])
    print('windows=%d links=%d chains=%d reordered_proposals=%d' %
          (len(proposals), len(links), len(heads), stats['proposals_reordered']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    run(args.source, args.results)
