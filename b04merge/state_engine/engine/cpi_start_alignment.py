"""Infer leading CPI slots from fully observed neighboring rounds."""
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np


def align_cpi_starts(events, groups, mapping, streams, config):
    native = int(config['max_pulses_per_CPI'])
    period = float(config['period_s'])
    pw_step = float(config['pw_band_step_us'])
    anchors = defaultdict(list)
    members = defaultdict(list)
    for group, event_id in zip(groups, mapping):
        if event_id < 0:
            continue
        platform = group['platform_id']
        members[event_id].append(group)
        if group['n'] == native and group['candidate']:
            anchors[platform].append(group)
    for rows in anchors.values():
        rows.sort(key=lambda group: group['start_s'])
    starts = {platform: [group['start_s'] for group in rows]
              for platform, rows in anchors.items()}
    audit = []
    for event_id, event in enumerate(events):
        if not event['candidate'] or not event['partial_only']:
            continue
        inferred = []
        for group in members[event_id]:
            platform = group['platform_id']
            pri = group['PRI_median_us'] / 1e6
            missing = native - group['n']
            if not pri > 0 or missing <= 0:
                continue
            first = group['start_s']
            arrivals = streams[platform]['t'][group['a']:group['b']]
            positions = (arrivals - first) / pri
            slots = np.rint(positions)
            if not (np.all(np.diff(slots) > 0) and np.all(abs(positions - slots) <= 0.2 + 1e-9)):
                continue
            candidates = set()
            platform_starts = starts.get(platform, ())
            for step in (-2, -1, 1, 2):
                center = first + step * period
                left = bisect_left(platform_starts, center - missing * pri - 0.2 * pri)
                right = bisect_right(platform_starts, center + 0.2 * pri)
                for anchor in anchors[platform][left:right]:
                    if abs(anchor['PRI_median_us'] / 1e6 - pri) > 0.03 * pri:
                        continue
                    if round(anchor['pw_median_us'] / pw_step) != round(group['pw_median_us'] / pw_step):
                        continue
                    delay = (first - (anchor['start_s'] - step * period)) / pri
                    offset = round(delay)
                    if (0 <= offset <= missing and abs(delay - offset) <= 0.2 + 1e-9
                            and slots[-1] + offset < native):
                        candidates.add(offset)
            if len(candidates) == 1:
                offset, = candidates
                inferred.append((first - offset * pri, platform, offset, pri))
        if not inferred:
            continue
        start, platform, offset, pri = min(inferred)
        observed = event['start_s']
        if start >= observed or any(abs(other - start) > 0.2 * min(pri, other_pri)
                                    for other, _, _, other_pri in inferred):
            continue
        event['observed_start_s'] = observed
        event['start_s'] = start
        audit.append((event_id, platform, observed, start, offset))
    return audit
