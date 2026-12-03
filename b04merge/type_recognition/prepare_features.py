"""Chapter 2 input adapter: raw A PDW CSV -> normalized feature cache.

Runs in the analysis environment (pandas + numpy, no torch).  The cache is the
exact input expected by ``infer.py`` and by the v7 station BiGRU:

  pulse_id.npy      int64   (n,)   original pulse ids, input-file order
  toa.npy           float64 (n,)   TOA in microseconds
  platform.npy      uint8   (n,)   index into PLATFORMS
  type_features.npy float32 (n,4)  [DTOA placeholder 0, RF, PW, PA] normalized
  metadata.json

Unlike the original v7 helper this does not require pulse_id to be 1..n and it
accepts both the raw competition columns (toa/param1/param2/param3) and the
canonical columns (toa_s/rf_mhz/pw_us/pa_dbm).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from b04merge.type_recognition.norm import (  # noqa: E402
        FEATURE_VERSION, NORM_MEAN, NORM_SCALE, PLATFORMS, SEQUENCE_LENGTH)
else:
    from .norm import FEATURE_VERSION, NORM_MEAN, NORM_SCALE, PLATFORMS, SEQUENCE_LENGTH

RAW = ["toa", "param1", "param2", "param3"]
CANONICAL = ["toa_s", "rf_mhz", "pw_us", "pa_dbm"]


def feature_columns(header):
    header = set(header)
    if set(CANONICAL).issubset(header):
        return CANONICAL, "canonical"
    if set(RAW).issubset(header):
        return RAW, "raw"
    raise ValueError(
        "A CSV needs either %s (seconds/MHz/us/dBm) or %s (us/MHz/us/raw)"
        % (CANONICAL, RAW))


def build(a_path, output, chunksize=1_000_000):
    a_path = Path(a_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("feature cache already exists: %s" % output)
    output.mkdir(parents=True, exist_ok=True)

    header = list(pd.read_csv(a_path, nrows=0).columns)
    features, layout = feature_columns(header)
    mean = np.asarray(NORM_MEAN, dtype=np.float64)
    scale = np.asarray(NORM_SCALE, dtype=np.float64)
    platform_index = {int(p): i for i, p in enumerate(PLATFORMS)}

    ids, toas, platforms, blocks = [], [], [], []
    started = time.time()
    offset = 0
    reader = pd.read_csv(a_path, usecols=["pulse_id", "platform_id", *features],
                         chunksize=chunksize)
    for frame in reader:
        if frame.isna().any().any():
            raise ValueError("A CSV contains missing pulse_id/platform/feature values")
        values = frame[features].to_numpy(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("A CSV contains a non-finite signal feature")
        if layout == "canonical":
            values[:, 0] *= 1e6  # seconds -> microseconds
        unknown = sorted(set(frame["platform_id"].unique()) - set(platform_index))
        if unknown:
            raise ValueError("unknown receiving platform(s): %s" % unknown)
        normalized = (values - mean) / scale
        normalized[:, 0] = 0.0  # DTOA is filled per sequence at inference
        ids.append(frame["pulse_id"].to_numpy(np.int64))
        toas.append(values[:, 0])
        platforms.append(frame["platform_id"].map(platform_index).to_numpy(np.uint8))
        blocks.append(normalized.astype(np.float32))
        offset += len(frame)
        print("read %d rows, %.1fs" % (offset, time.time() - started), flush=True)

    if not ids:
        raise ValueError("A CSV has no pulses")
    pulse_id = np.concatenate(ids)
    toa = np.concatenate(toas)
    platform = np.concatenate(platforms)
    matrix = np.concatenate(blocks)
    n = len(pulse_id)
    if n != len(np.unique(pulse_id)):
        raise ValueError("pulse_id is not unique in the A CSV")
    if not np.isfinite(toa).all():
        raise ValueError("non-finite TOA")

    np.save(output / "pulse_id.npy", pulse_id)
    np.save(output / "toa.npy", toa)
    np.save(output / "platform.npy", platform)
    np.save(output / "type_features.npy", matrix)
    metadata = dict(source=str(a_path.resolve()), full_rows=int(n),
                    platforms=[int(p) for p in PLATFORMS], source_layout=layout,
                    source_features=features,
                    input_features=["dtoa", "param1", "param2", "param3"],
                    time_input="dtoa", classes=["R%02d" % i for i in range(1, 9)],
                    normalization_mean=mean.tolist(),
                    normalization_scale=scale.tolist(),
                    sequence_length=SEQUENCE_LENGTH, feature_version=FEATURE_VERSION,
                    elapsed_seconds=round(time.time() - started, 1))
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("DONE rows", n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="raw A PDW CSV")
    parser.add_argument("--output", required=True, help="new feature cache directory")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    build(args.a, args.output, args.chunksize)


if __name__ == "__main__":
    main()
