"""End-to-end orchestration of the three B04 chapters.

    1. 信号分选   sorting/     raw A + B  -> pulse_predictions.csv (object_id, local_cluster_id)
    2. 型号识别   type_recognition/        -> target_class per object
    3. 工作模式识别 state_engine/          -> target_state per pulse (0/1/2)

Each stage keeps its own output directory for audit.  The three stages have
different dependencies (pandas for 1 and 3, torch for 2), so stage 2 is run with
a configurable PyTorch interpreter while the other stages use the interpreter
that started this program.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from b04merge import __version__

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"R%02d" % i for i in range(1, 9)}
STATES = {0, 1, 2}
REQUIRED_COLUMNS = ["scenario_id", "data_version", "pulse_id", "local_cluster_id",
                    "object_id", "target_class", "target_state"]


def log(message, stream=sys.stdout):
    print("[B04] " + message, flush=True, file=stream)


def _tee(command, cwd, log_path, title):
    """Run a subprocess, tee its output to console and a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log("=" * 70)
    log("%s" % title)
    log(">> " + " ".join(str(c) for c in command))
    started = time.time()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        handle.write(" ".join(str(c) for c in command) + "\n\n")
        handle.flush()
        process = subprocess.Popen([str(c) for c in command], cwd=str(cwd),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace",
                                   bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        code = process.wait()
    elapsed = time.time() - started
    if code != 0:
        raise RuntimeError("%s failed with exit code %d (log: %s)" % (title, code, log_path))
    log("%s finished in %.1f s" % (title, elapsed))
    return elapsed


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _count_csv(path):
    """Return header, row count and quick column index map."""
    import csv
    rows = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for _ in reader:
            rows += 1
    return header, rows


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_submission(path, expected_rows=None):
    """Validate the final seven-column table in one streaming pass."""
    import csv
    from array import array

    import numpy as np

    header, rows = _count_csv(path)
    _require(header == REQUIRED_COLUMNS,
             "final columns must be %s, got %s" % (REQUIRED_COLUMNS, header))
    pulse_ids = array("q")
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        ip = REQUIRED_COLUMNS.index("pulse_id")
        for row in reader:
            if len(row) != 7:
                raise ValueError("final table has a row with %d fields" % len(row))
            if row[5] not in CLASSES:
                raise ValueError("invalid target_class %r" % row[5])
            if row[6] not in ("0", "1", "2"):
                raise ValueError("invalid target_state %r" % row[6])
            pulse_ids.append(int(row[ip]))
    values = np.frombuffer(pulse_ids, dtype=np.int64)
    unique = int(np.unique(values).size)
    _require(unique == len(values), "final table has duplicate pulse_id values")
    if expected_rows is not None:
        _require(rows == expected_rows,
                 "final rows %d != raw A rows %d" % (rows, expected_rows))
    return rows, unique


def find_torch_python(explicit=None):
    """Find an interpreter that can import torch (stage 2 only)."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("B04_TORCH_PYTHON")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(sys.executable))
    candidates.append(Path(r"D:\software\anaconda\envs\pytorch\python.exe"))
    candidates.append(Path("python"))
    seen = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            result = subprocess.run([str(candidate), "-c", "import torch"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=120)
        except Exception:
            continue
        if result.returncode == 0:
            return str(candidate)
    raise RuntimeError(
        "no Python interpreter with PyTorch found. Install torch in the current "
        "environment, or pass --torch-python <python.exe>.")


def count_a_rows(a_path):
    import csv
    with open(a_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        return sum(1 for _ in reader)


def run(a_path, b_path, output, work_dir=None, torch_python=None, sorting_csv=None,
        resume=False, device="auto", batch_size=64):
    a_path, b_path, output = Path(a_path).resolve(), Path(b_path).resolve(), Path(output).resolve()
    _require(a_path.is_file(), "A CSV not found: %s" % a_path)
    _require(b_path.is_file(), "B CSV not found: %s" % b_path)
    if work_dir is None:
        work_dir = output / "_stages"
    work_dir = Path(work_dir).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise RuntimeError("output directory is not empty; choose a new --output or pass --resume")
    output.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    timings = {}
    summary = {"pipeline_version": __version__, "a": str(a_path), "b": str(b_path),
               "output": str(output), "work_dir": str(work_dir), "stages": {}}

    # ---------- Chapter 1: signal sorting ----------
    sorting_dir = work_dir / "01_sorting"
    sorting_out = sorting_dir / "pulse_predictions.csv"
    if sorting_csv is not None:
        sorting_out = Path(sorting_csv).resolve()
        _require(sorting_out.is_file(), "provided sorting CSV not found: %s" % sorting_out)
        log("Chapter 1: using external sorting CSV %s" % sorting_out)
        timings["sorting"] = 0.0
    elif resume and sorting_out.is_file():
        log("Chapter 1: reusing %s" % sorting_out)
        timings["sorting"] = 0.0
    else:
        log("Chapter 1: signal sorting (raw A + B -> object/cluster assignment)")
        from b04merge.sorting.main import run as sorting_run
        t0 = time.time()
        paths = sorting_run(a_path, b_path, sorting_dir)
        timings["sorting"] = time.time() - t0
        sorting_out = Path(paths[0])
        _require(sorting_out.is_file(), "sorting did not produce pulse_predictions.csv")
    header, sort_rows = _count_csv(sorting_out)
    _require(header == REQUIRED_COLUMNS,
             "sorting columns must be %s, got %s" % (REQUIRED_COLUMNS, header))
    log("Chapter 1 output: %d rows, %s" % (sort_rows, sorting_out))
    summary["stages"]["sorting"] = {"csv": str(sorting_out), "rows": sort_rows,
                                    "seconds": round(timings["sorting"], 1)}

    # ---------- Chapter 2: type recognition ----------
    type_dir = work_dir / "02_type"
    cache_dir = type_dir / "cache"
    type_out_dir = type_dir / "out"
    type_csv = type_out_dir / "pulse_predictions.csv"
    if resume and type_csv.is_file():
        previous = _load_json(type_out_dir / "summary.json")
        _require(Path(previous["sorting_csv"]).resolve() == sorting_out.resolve(),
                 "resume: type output was built from another sorting CSV")
        _require(int(previous["pulse_rows"]) == sort_rows,
                 "resume: type output row count differs from the current sorting result")
        log("Chapter 2: reusing %s" % type_csv)
        timings["type"] = 0.0
    else:
        t0 = time.time()
        if cache_dir.exists() and any(cache_dir.iterdir()):
            cached = _load_json(cache_dir / "metadata.json")
            _require(Path(cached["source"]).resolve() == a_path,
                     "feature cache was built from another A CSV: %s" % cached["source"])
            _require(int(cached["full_rows"]) == sort_rows,
                     "feature cache rows %d != sorting rows %d"
                     % (cached["full_rows"], sort_rows))
            log("Chapter 2: reusing feature cache %s" % cache_dir)
        else:
            _tee([sys.executable, "-m", "b04merge.type_recognition.prepare_features",
                  "--a", a_path, "--output", cache_dir],
                 PACKAGE_ROOT, type_dir / "prepare_features.log",
                 "Chapter 2a: normalized type-feature cache")
        torch_python = find_torch_python(torch_python)
        if type_out_dir.exists():
            shutil.rmtree(type_out_dir)
        _tee([torch_python, "-m", "b04merge.type_recognition.infer",
              "--cache", cache_dir, "--sort-csv", sorting_out,
              "--output-dir", type_out_dir, "--device", device,
              "--batch-size", str(batch_size)],
             PACKAGE_ROOT, type_dir / "infer.log",
             "Chapter 2b: station BiGRU object type recognition")
        type_csv = type_out_dir / "pulse_predictions.csv"
        _require(type_csv.is_file(), "type recognition did not produce pulse_predictions.csv")
        timings["type"] = time.time() - t0
    _require(type_csv.is_file(), "type recognition output missing: %s" % type_csv)
    type_summary = _load_json(type_out_dir / "summary.json")
    log("Chapter 2 output: %s objects, min confidence %.4f, %s"
        % (len(type_summary["object_types"]), type_summary["min_confidence"],
           type_summary["object_types"]))
    summary["stages"]["type"] = {"csv": str(type_csv),
                                 "objects": type_summary["object_types"],
                                 "min_confidence": type_summary["min_confidence"],
                                 "seconds": round(timings.get("type", 0.0), 1)}

    # ---------- Chapter 3: working-mode (state) recognition ----------
    state_dir = work_dir / "03_state"
    state_out = state_dir / "out"
    final_csv = state_out / "pulse_predictions_with_states.csv"
    if resume and final_csv.is_file():
        log("Chapter 3: reusing %s" % final_csv)
        timings["state"] = 0.0
    else:
        t0 = time.time()
        if state_out.exists():
            shutil.rmtree(state_out)
        _tee([sys.executable, str(Path(__file__).resolve().parent / "state_engine" / "run.py"),
              "--pulses", a_path, "--assignments", type_csv, "--output", state_out],
             PACKAGE_ROOT, state_dir / "state.log",
             "Chapter 3: working-mode recognition (0=search, 1=coarse, 2=fine)")
        timings["state"] = time.time() - t0
    _require(final_csv.is_file(), "state recognition output missing: %s" % final_csv)
    log("Chapter 3 output: %s" % final_csv)
    summary["stages"]["state"] = {"csv": str(final_csv),
                                  "seconds": round(timings.get("state", 0.0), 1)}

    # ---------- Final assembly and validation ----------
    a_rows = count_a_rows(a_path)
    _require(sort_rows == a_rows,
             "sorting rows %d != raw A rows %d" % (sort_rows, a_rows))
    rows, unique = validate_submission(final_csv, expected_rows=a_rows)
    _require(unique == a_rows, "final table does not cover every pulse")
    final_target = output / "pulse_predictions.csv"
    shutil.copyfile(final_csv, final_target)
    link_src = sorting_out.parent / "object_track_links.csv"
    if link_src.is_file():
        shutil.copyfile(link_src, output / "object_track_links.csv")
    summary["final"] = {"csv": str(final_target), "rows": int(rows),
                        "unique_pulse_ids": int(unique),
                        "columns": REQUIRED_COLUMNS,
                        "classes": type_summary["object_types"],
                        "seconds": round(time.time() - started, 1)}
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("DONE in %.1f s -> %s" % (time.time() - started, final_target))
    return summary
