"""Nominal within-CPI PRI templates in microseconds."""
import numpy as np


PRI_LEVELS_US = {
    'R01': (64, 72, 80, 90, 100, 112),
    'R02': (80, 90, 100, 120, 136, 152),
    'R03': (240, 270, 300, 330, 360, 400),
    'R04': (270, 300, 330, 360, 420, 450),
    'R07': (460, 520, 580, 640, 700, 780),
    'R08': (520, 580, 640, 700, 820, 860),
}
PRI_RANGES_US = {'R05': (380, 420), 'R06': (380, 420)}


def configure_pri_template(config, radar):
    if radar in PRI_LEVELS_US:
        config.setdefault('pri_template_levels_us', PRI_LEVELS_US[radar])
    if radar in PRI_RANGES_US:
        config.setdefault('pri_template_range_us', PRI_RANGES_US[radar])


def compare_measured_pri(pri_us, config):
    if not np.isfinite(pri_us):
        return '', 'insufficient'
    levels = config.get('pri_template_levels_us', ())
    if levels:
        nearest = min(levels, key=lambda value: abs(pri_us - value))
        return nearest, 'matched' if abs(pri_us - nearest) <= 0.03 * nearest else 'outside'
    limits = config.get('pri_template_range_us')
    if limits:
        return '', 'matched' if limits[0] - 1e-6 <= pri_us <= limits[1] + 1e-6 else 'outside'
    return '', 'no_template'


def template_pri(arrivals, config):
    """Use direct PRI evidence first, with unique time slots as a tiebreaker."""
    choices = config.get('pri_template_levels_us', PRI_LEVELS_US.get(config.get('class'), ()))
    if not choices or len(arrivals) < 2:
        return None
    times = np.asarray(arrivals)
    intervals = np.diff(times)
    scores = []
    for value in choices:
        pri = value / 1e6
        direct = np.count_nonzero(abs(intervals - pri) <= 0.03 * pri + 1e-12)
        if not direct:
            continue
        positions = (times - times[0]) / pri
        slots = np.rint(positions)
        aligned = abs(positions - slots) <= 0.2 + 1e-9
        scores.append((direct, np.unique(slots[aligned]).size, pri))
    if not scores:
        return None
    scores.sort(reverse=True)
    if len(scores) > 1 and scores[0][:2] == scores[1][:2]:
        return None
    return scores[0][2]
