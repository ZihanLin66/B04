"""Chapter 2: object-level type recognition (target_class) with the v7 station BiGRU.

Input : normalized feature cache (``prepare_features.py``) + sorting CSV that has
        ``pulse_id`` and ``object_id``.
Output: the same seven-column submission table with ``target_class`` filled,
        one type per sorted object, plus object-level probabilities.

Runs in the PyTorch environment (numpy + torch + csv only).

The model splits every sorted object by receiving station, sorts each station's
pulses by TOA, packs them into 512-pulse chunks, scores each chunk, averages the
softmax per station, and fuses stations weighted by pulse count.  This is the
same procedure that produced the v7 ``results/submission_train_neural`` table.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from b04merge.type_recognition.model import ObjectPulseBiGRU  # noqa: E402
    from b04merge.type_recognition.pdw_features import build_pdw_features  # noqa: E402
    from b04merge.type_recognition.sequences import sequence_dtoa  # noqa: E402
else:
    from .model import ObjectPulseBiGRU
    from .pdw_features import build_pdw_features
    from .sequences import sequence_dtoa

CLASSES = np.array(["R%02d" % i for i in range(1, 9)])
DEFAULT_MODEL = Path(__file__).resolve().parent / "model.pt"


def read_sorting(path, expected_rows):
    """Read pulse_id / object_id from the sorting table without Python lists."""
    pulse_id = np.empty(expected_rows, dtype=np.int64)
    object_id = np.empty(expected_rows, dtype=np.int64)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        ip, io = header.index("pulse_id"), header.index("object_id")
        count = 0
        for row in reader:
            if count >= expected_rows:
                raise ValueError("sorting CSV has more rows than the feature cache")
            pulse_id[count] = int(row[ip])
            object_id[count] = int(row[io])
            count += 1
    if count != expected_rows:
        raise ValueError("sorting rows %d != feature-cache rows %d" % (count, expected_rows))
    return pulse_id, object_id


def map_pulse_positions(cache_ids, sort_ids):
    """Return cache row index for every sorting row, checking a bijection."""
    if np.array_equal(cache_ids, np.arange(1, len(cache_ids) + 1)):
        positions = sort_ids - 1
        if positions.min(initial=0) < 0 or positions.max(initial=-1) >= len(cache_ids):
            raise ValueError("sorting pulse_id outside the raw A range")
    else:
        order = np.argsort(cache_ids, kind="stable")
        sorted_ids = cache_ids[order]
        positions = order[np.searchsorted(sorted_ids, sort_ids)]
        if not np.array_equal(cache_ids[positions], sort_ids):
            raise ValueError("sorting CSV contains pulse_id values absent from the raw A CSV")
    if np.unique(positions).size != len(cache_ids):
        raise ValueError("sorting CSV does not cover every raw pulse exactly once")
    return positions


def fill_target_class(source_path, destination_path, object_ids, type_by_object):
    """Stream-copy the sorting table, replacing only target_class."""
    with open(source_path, "r", encoding="utf-8-sig", newline="") as fin, \
            open(destination_path, "w", encoding="utf-8-sig", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        io = header.index("object_id")
        ic = header.index("target_class")
        written = 0
        for row in reader:
            object_id = int(row[io])
            value = type_by_object.get(object_id)
            if value is None:
                raise ValueError("object %d has no predicted type" % object_id)
            row[ic] = value
            writer.writerow(row)
            written += 1
    if written != len(object_ids):
        raise ValueError("exported rows %d != sorting rows %d" % (written, len(object_ids)))
    return written


def infer(cache, sort_csv, output_dir, model_path=DEFAULT_MODEL,
          batch_size=64, device="auto", max_objects=0):
    cache = Path(cache)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "pulse_predictions.csv").exists():
        raise ValueError("type output already exists: %s" % output_dir)

    started = time.time()
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if checkpoint.get("feature_version") != "object_pure_v1":
        raise ValueError("checkpoint is not an object_pure_v1 model")
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float64)
    scale = np.asarray(checkpoint["normalization_scale"], dtype=np.float64)
    if not np.array_equal(mean, np.asarray(metadata["normalization_mean"], dtype=np.float64)):
        raise ValueError("feature cache normalization mean differs from the checkpoint")
    if not np.array_equal(scale, np.asarray(metadata["normalization_scale"], dtype=np.float64)):
        raise ValueError("feature cache normalization scale differs from the checkpoint")
    if list(metadata["input_features"]) != list(checkpoint["base_features"]):
        raise ValueError("feature cache base features differ from the checkpoint")
    platforms = np.asarray(checkpoint["data_metadata"]["platforms"], dtype=np.int64)
    if list(platforms) != list(metadata["platforms"]):
        raise ValueError("feature cache platform list differs from the checkpoint")

    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        torch_device = torch.device("cuda")
    else:
        torch_device = torch.device("cpu")
    torch.set_num_threads(4)
    model = ObjectPulseBiGRU(**checkpoint["model_args"]).to(torch_device).eval()
    model.load_state_dict(checkpoint["model_state"])

    features = np.load(cache / "type_features.npy", mmap_mode="r")
    toa = np.asarray(np.load(cache / "toa.npy"), dtype=np.float64)
    platform = np.asarray(np.load(cache / "platform.npy"))
    cache_ids = np.asarray(np.load(cache / "pulse_id.npy"))
    n = len(cache_ids)
    if n == 0 or len(toa) != n or len(platform) != n:
        raise ValueError("feature cache arrays are inconsistent")

    rf = (np.asarray(features[:, 1], dtype=np.float64) * scale[1] + mean[1]).astype(np.float32)
    pw = (np.asarray(features[:, 2], dtype=np.float64) * scale[2] + mean[2]).astype(np.float32)
    pa = (np.asarray(features[:, 3], dtype=np.float64) * scale[3] + mean[3]).astype(np.float32)

    sort_ids, raw_object = read_sorting(sort_csv, n)
    positions = map_pulse_positions(cache_ids, sort_ids)
    obj_by_pulse = np.zeros(n, dtype=np.int32)
    obj_by_pulse[positions] = raw_object
    if (obj_by_pulse <= 0).any():
        raise ValueError("%d pulses have no positive object_id" % int((obj_by_pulse <= 0).sum()))

    objects = np.unique(obj_by_pulse)
    if max_objects:
        objects = objects[:max_objects]
    allowed = {int(v) for v in objects}
    length = int(checkpoint["sequence_length"])
    print("device=%s model=%s objects=%d pulses=%d"
          % (torch_device, Path(model_path).name, len(objects), n), flush=True)

    order = np.argsort(obj_by_pulse, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(obj_by_pulse[order])) + 1, n]
    object_rows, object_probs, station_probs_all = [], [], []
    with torch.inference_mode():
        for first, last in zip(boundaries[:-1], boundaries[1:]):
            object_id = int(obj_by_pulse[order[first]])
            if object_id not in allowed:
                continue
            t_start = time.time()
            object_indices = order[first:last]
            station_probs = np.full((len(platforms), 8), np.nan, dtype=np.float64)
            station_counts = np.zeros(len(platforms), dtype=np.int64)
            for s in range(len(platforms)):
                indices = object_indices[platform[object_indices] == s]
                if not len(indices):
                    continue
                indices = indices[np.argsort(toa[indices], kind="stable")]
                chunk_count = (len(indices) + length - 1) // length
                blocks = np.full((chunk_count, length), -1, dtype=np.int32)
                blocks.reshape(-1)[:len(indices)] = indices
                probability_sum = np.zeros(8, dtype=np.float64)
                for b0 in range(0, chunk_count, batch_size):
                    idx = blocks[b0:b0 + batch_size]
                    valid_np = idx >= 0
                    lengths = torch.tensor(valid_np.sum(axis=1), dtype=torch.long, device=torch_device)
                    safe_np = np.maximum(idx, 0)
                    mask = torch.tensor(valid_np, device=torch_device)
                    base = torch.tensor(np.asarray(features[safe_np]), dtype=torch.float32,
                                        device=torch_device)
                    dt = sequence_dtoa(toa[safe_np], valid_np)
                    base[:, :, 0] = torch.as_tensor((dt - mean[0]) / scale[0],
                                                    dtype=base.dtype, device=torch_device)
                    raw = torch.tensor(
                        np.stack([toa[safe_np], rf[safe_np], pw[safe_np], pa[safe_np]], axis=-1),
                        dtype=torch.float32, device=torch_device)
                    xb = build_pdw_features(base, raw, mask, mean[2], scale[2], mean[1], scale[1])
                    object_logits, _, _ = model(xb, lengths, mask)
                    probability_sum += object_logits.softmax(dim=-1).sum(dim=0).double().cpu().numpy()
                station_probs[s] = probability_sum / chunk_count
                station_counts[s] = len(indices)
            weight = station_counts / max(station_counts.sum(), 1)
            probability = np.nansum(station_probs * weight[:, None], axis=0)
            probability /= max(probability.sum(), 1)
            predicted = int(probability.argmax())
            ranked = np.sort(probability)
            row = dict(
                object_id=object_id,
                n_pulses=int(last - first),
                predicted_type=str(CLASSES[predicted]),
                confidence=float(probability[predicted]),
                runner_up_type=str(CLASSES[int(np.argsort(-probability)[1])]),
                runner_up_probability=float(ranked[-2]),
                margin=float(ranked[-1] - ranked[-2]),
                station_pulse_counts="/".join(str(int(v)) for v in station_counts),
                station_types="/".join(
                    CLASSES[int(np.nanargmax(station_probs[s]))] if station_counts[s] else "-"
                    for s in range(len(platforms))),
                station_confidences="/".join(
                    "%.3f" % np.nanmax(station_probs[s]) if station_counts[s] else "-"
                    for s in range(len(platforms))))
            for i, name in enumerate(CLASSES):
                row["%s_probability" % name] = float(probability[i])
            object_rows.append(row)
            object_probs.append(probability)
            station_probs_all.append(station_probs)
            print("object %d: %s %.4f (runner-up %s) stations %s | %s [%.1fs]"
                  % (object_id, row["predicted_type"], row["confidence"],
                     row["runner_up_type"], row["station_types"],
                     row["station_pulse_counts"], time.time() - t_start), flush=True)

    np.save(output_dir / "object_probabilities.npy",
            np.stack(object_probs).astype(np.float32))
    np.save(output_dir / "station_probabilities.npy",
            np.stack(station_probs_all).astype(np.float32))
    with (output_dir / "object_predictions.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(object_rows[0].keys()))
        writer.writeheader()
        writer.writerows(object_rows)

    type_by_object = {int(r["object_id"]): r["predicted_type"] for r in object_rows}
    if max_objects:
        print("smoke test: not exporting the pulse table", flush=True)
        return
    written = fill_target_class(Path(sort_csv), output_dir / "pulse_predictions.csv",
                                obj_by_pulse, type_by_object)
    print("wrote %d rows to %s" % (written, output_dir / "pulse_predictions.csv"), flush=True)

    summary = dict(
        model=str(Path(model_path).resolve()),
        model_args=checkpoint["model_args"],
        sorting_csv=str(Path(sort_csv).resolve()),
        pulse_rows=int(n), objects=int(len(object_rows)),
        object_types={str(r["object_id"]): r["predicted_type"] for r in object_rows},
        min_confidence=float(min(r["confidence"] for r in object_rows)),
        low_confidence_objects=[int(r["object_id"]) for r in object_rows
                                if r["confidence"] < 0.85],
        export_reloaded_and_verified=True,
        elapsed_seconds=round(time.time() - started, 1))
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="feature cache from prepare_features.py")
    parser.add_argument("--sort-csv", required=True, help="sorting table with pulse_id/object_id")
    parser.add_argument("--output-dir", required=True, help="new type-recognition output directory")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-objects", type=int, default=0, help="smoke test only")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    infer(args.cache, args.sort_csv, args.output_dir, args.model,
          args.batch_size, args.device, args.max_objects)


if __name__ == "__main__":
    main()
