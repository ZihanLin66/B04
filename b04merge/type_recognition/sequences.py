"""Shared chronological grouping for training and independent type inference."""
import numpy as np

GLOBAL_DATA_DIR = 'A_type_fullpulse_bigru_global_dtoa_seq512_h128'
GLOBAL_TEST_DIR = 'A_test_type_bigru_global_dtoa_seq512_h128'
DTOA_POLICY = 'adjacent observed pulses within the actual input sequence; first pulse zero; units us; no true source grouping'


def sequence_dtoa(toa_values, valid):
    """Differences of actual sequence neighbors, never of padded/held-out inputs."""
    values = np.asarray(toa_values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if values.ndim != 2 or values.shape != valid.shape:
        raise ValueError('DTOA requires equally shaped timestamp/mask matrices')
    result = np.zeros_like(values)
    pairs = valid[:, 1:] & valid[:, :-1]
    differences = np.diff(values, axis=1)
    if np.any(differences[pairs] < 0):
        raise ValueError('DTOA sequence timestamps must be ascending')
    result[:, 1:] = np.where(pairs, differences, 0.)
    return result


def assign_sequence_dtoa(toa, blocks, output, mean=0., scale=1.):
    for first in range(0, len(blocks), 2048):
        block = np.asarray(blocks[first:first+2048])
        valid = block >= 0
        dt = sequence_dtoa(np.asarray(toa)[np.maximum(block, 0)], valid)
        output[block[valid]] = ((dt[valid]-mean)/scale).astype(output.dtype)


def chronological_groups(toa, platform, window_us=200000, grouping='global'):
    if grouping not in {'global', 'receiver'}:
        raise ValueError(f'Unsupported sequence grouping: {grouping}')
    if window_us <= 0 or len(toa) != len(platform) or not np.isfinite(toa).all():
        raise ValueError('Invalid timestamps, platform array, or window width')
    windows = np.floor(np.asarray(toa) / window_us).astype(np.int32)
    if not len(windows):
        return windows, np.empty(0, dtype=np.int32), np.array([0])
    # TOA is sorted explicitly, independent of input CSV row order. Ties retain row order.
    keys = (toa, windows) if grouping == 'global' else (toa, windows, platform)
    order = np.lexsort(keys).astype(np.int32)
    changed = np.diff(windows[order]) != 0
    if grouping == 'receiver':
        changed |= np.diff(np.asarray(platform)[order]) != 0
    boundaries = np.r_[0, np.flatnonzero(changed) + 1, len(order)]
    return windows, order, boundaries


def pack_sequences(indices, sequence_length):
    if sequence_length <= 0:
        raise ValueError('sequence_length must be positive')
    for first in range(0, len(indices), sequence_length):
        block = np.full(sequence_length, -1, dtype=np.int32)
        part = indices[first:first + sequence_length]
        block[:len(part)] = part
        yield block


def grouping_from_metadata(meta):
    # Old checkpoints were trained with sequences separated by receiving platform.
    return meta.get('sequence_grouping', 'receiver')
