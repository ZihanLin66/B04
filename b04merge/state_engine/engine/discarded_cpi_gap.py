from bisect import bisect_left, bisect_right
from collections import defaultdict

from run_R08_platform_cpi_trim import read_rows


class DiscardedCPIGaps:
    def __init__(self, source, unit_platforms):
        self.unit_platforms = unit_platforms
        self.rows = defaultdict(list)
        path = source / 'discarded_cpis.csv'
        if path.exists():
            for row in read_rows(path):
                if row['tracking_candidate'] == '1':
                    self.rows[row['platform_id']].append(
                        (float(row['start_s']), float(row['end_s']), int(row['event_id'])))
        for rows in self.rows.values():
            rows.sort()

    def evidence(self, tail, head, start, periods, duration, period=0.4, extra_rows=None):
        if periods < 2 or not duration > 0:
            return {}
        matches = defaultdict(list)
        for platform in sorted(self.unit_platforms[tail] & self.unit_platforms[head]):
            rows = self.rows[platform] if extra_rows is None else sorted(
                self.rows[platform] + extra_rows.get(platform, []))
            for step in range(1, periods):
                expected = start + step * period
                first = bisect_left(rows, (expected - duration,))
                stop = bisect_right(rows, (expected + duration, float('inf')))
                for begin, end, event in rows[first:stop]:
                    if end <= expected + duration + 1e-9:
                        matches[platform, step].append(event)
        return matches

    @staticmethod
    def has_required_discarded_rounds(evidence, periods):
        rounds_by_platform = defaultdict(set)
        for (platform, step), fragments in evidence.items():
            if fragments:
                rounds_by_platform[platform].add(step)
        return any(len(steps) >= periods - 2 for steps in rounds_by_platform.values())
