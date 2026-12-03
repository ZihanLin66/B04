"""Compare the two CSV tables emitted by the MATLAB and Python submission pipelines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator, Sequence
from itertools import zip_longest
from pathlib import Path


PULSE_FILE = "pulse_predictions.csv"
LINK_FILE = "object_track_links.csv"
PULSE_FIELDS = ("local_cluster_id", "object_id", "target_class", "target_state")
LINK_FIELDS = ("track_id", "link_status")
PULSE_HEADER = ("scenario_id", "data_version", "pulse_id", *PULSE_FIELDS)
LINK_HEADER = ("scenario_id", "data_version", "object_id", *LINK_FIELDS)

Key = tuple[str, str, int]
Pulse = tuple[Key, tuple[int, int, str, str]]
Link = tuple[int | None, str]


def _rows(path: Path, header: tuple[str, ...]) -> Iterator[tuple[int, list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            actual_header = tuple(next(reader, ()))
            if actual_header != header:
                raise ValueError(f"{path}: expected header {','.join(header)}, found {actual_header!r}")
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{path}:{reader.line_num}: expected {len(header)} fields, found {len(row)}")
                if not row[0].strip() or not row[1].strip():
                    raise ValueError(f"{path}:{reader.line_num}: scenario_id and data_version are required")
                yield reader.line_num, row
        except csv.Error as error:
            raise ValueError(f"{path}:{reader.line_num}: {error}") from error


def _integer(value: str, column: str, path: Path, line: int, minimum: int = 1) -> int:
    if value.isascii() and value.isdecimal():
        number = int(value)
        if number >= minimum:
            return number
    raise ValueError(f"{path}:{line}: {column} must be an integer >= {minimum}, found {value!r}")


def _pulses(path: Path, objects: set[Key]) -> Iterator[Pulse]:
    # One integer bitmap per block of 256 pulse IDs. Dense IDs stay compact,
    # and widely spaced IDs do not require allocating the gaps between blocks.
    seen: dict[tuple[str, str, int], int] = {}
    for line, row in _rows(path, PULSE_HEADER):
        scenario, version, pulse, cluster, object_id, target_class, target_state = row
        pulse_id = _integer(pulse, "pulse_id", path, line, minimum=0)
        local_id = _integer(cluster, "local_cluster_id", path, line)
        label = _integer(object_id, "object_id", path, line)
        block, offset = divmod(pulse_id, 256)
        page = (scenario, version, block)
        bitmap = seen.get(page, 0)
        flag = 1 << offset
        key = (scenario, version, pulse_id)
        if bitmap & flag:
            raise ValueError(f"{path}:{line}: duplicate pulse key {key!r}")
        seen[page] = bitmap | flag
        objects.add((scenario, version, label))
        yield key, (local_id, label, target_class, target_state)


def _links(path: Path, objects: set[Key]) -> dict[Key, Link]:
    links: dict[Key, Link] = {}
    matched: set[Key] = set()
    for line, row in _rows(path, LINK_HEADER):
        scenario, version, object_id, track, status = row
        key = (scenario, version, _integer(object_id, "object_id", path, line))
        if key in links:
            raise ValueError(f"{path}:{line}: duplicate object link {key!r}")
        if key not in objects:
            raise ValueError(f"{path}:{line}: object link without pulses {key!r}")
        if status == "matched":
            track_id = _integer(track, "track_id", path, line)
            track_key = (scenario, version, track_id)
            if track_key in matched:
                raise ValueError(f"{path}:{line}: duplicate matched track {track_key!r}")
            matched.add(track_key)
        elif status == "no_match":
            if track:
                raise ValueError(f"{path}:{line}: no_match requires an empty track_id")
            track_id = None
        else:
            raise ValueError(f"{path}:{line}: unknown link_status {status!r}")
        links[key] = (track_id, status)
    missing = objects - links.keys()
    if missing:
        raise ValueError(f"{path}: missing object link for {min(missing)!r} ({len(missing)} missing)")
    return links


class _Relabeling:
    def __init__(self) -> None:
        self.forward: dict[Key, int] = {}
        self.reverse: dict[Key, int] = {}
        self.first_conflict: dict[str, object] | None = None

    def observe(self, pulse_key: Key, reference: int, candidate: int) -> None:
        if self.first_conflict is not None:
            return
        scenario, version, _ = pulse_key
        known_candidate = self.forward.setdefault((scenario, version, reference), candidate)
        known_reference = self.reverse.setdefault((scenario, version, candidate), reference)
        if known_candidate != candidate or known_reference != reference:
            self.first_conflict = {
                "pulse_key": list(pulse_key),
                "reference_id": reference,
                "candidate_id": candidate,
                "candidate_id_previously_observed": known_candidate,
                "reference_id_previously_observed": known_reference,
            }


def compare_results(reference_dir: str | Path, candidate_dir: str | Path) -> dict[str, object]:
    """Return field and grouping differences between two submission directories.

    Pulse keys must appear in the same order. Link row order can vary. Numeric
    identifiers compare as integers and class/state values compare as CSV text.
    """
    reference_dir = Path(reference_dir)
    candidate_dir = Path(candidate_dir)
    reference_objects: set[Key] = set()
    candidate_objects: set[Key] = set()
    reference_pulses = _pulses(reference_dir / PULSE_FILE, reference_objects)
    candidate_pulses = _pulses(candidate_dir / PULSE_FILE, candidate_objects)
    reference_count = candidate_count = 0
    first_key_mismatch = None
    pulse_fields = dict.fromkeys(PULSE_FIELDS, 0)
    clusters = _Relabeling()
    objects = _Relabeling()
    try:
        for row, (reference, candidate) in enumerate(zip_longest(reference_pulses, candidate_pulses), 1):
            reference_count += reference is not None
            candidate_count += candidate is not None
            if first_key_mismatch is not None:
                continue
            if reference is None or candidate is None or reference[0] != candidate[0]:
                first_key_mismatch = {
                    "row": row,
                    "reference": None if reference is None else list(reference[0]),
                    "candidate": None if candidate is None else list(candidate[0]),
                }
                continue
            key, reference_values = reference
            _, candidate_values = candidate
            if reference_values != candidate_values:
                for field, left, right in zip(PULSE_FIELDS, reference_values, candidate_values):
                    pulse_fields[field] += left != right
            clusters.observe(key, reference_values[0], candidate_values[0])
            objects.observe(key, reference_values[1], candidate_values[1])
    finally:
        reference_pulses.close()
        candidate_pulses.close()

    reference_links = _links(reference_dir / LINK_FILE, reference_objects)
    candidate_links = _links(candidate_dir / LINK_FILE, candidate_objects)
    link_keys = {
        "reference_only": len(reference_links.keys() - candidate_links.keys()),
        "candidate_only": len(candidate_links.keys() - reference_links.keys()),
    }
    link_fields = dict.fromkeys(LINK_FIELDS, 0)
    for key in reference_links.keys() & candidate_links.keys():
        for field, left, right in zip(LINK_FIELDS, reference_links[key], candidate_links[key]):
            link_fields[field] += left != right

    aligned = first_key_mismatch is None
    object_equivalent = aligned and objects.first_conflict is None
    cluster_equivalent = aligned and clusters.first_conflict is None
    relabeled_link_differences = None
    if object_equivalent:
        relabeled_link_differences = sum(
            link != candidate_links[(key[0], key[1], objects.forward[key])]
            for key, link in reference_links.items()
        )

    return {
        "pulse_rows": {"reference": reference_count, "candidate": candidate_count},
        "link_rows": {"reference": len(reference_links), "candidate": len(candidate_links)},
        "pulse_key_order_matches": aligned,
        "first_pulse_key_mismatch": first_key_mismatch,
        "pulse_field_differences": pulse_fields if aligned else None,
        "link_key_differences": link_keys,
        "link_field_differences": link_fields,
        "object_grouping_equivalent": object_equivalent if aligned else None,
        "local_cluster_grouping_equivalent": cluster_equivalent if aligned else None,
        "first_object_relabeling_conflict": objects.first_conflict if aligned else None,
        "first_local_cluster_relabeling_conflict": clusters.first_conflict if aligned else None,
        "link_differences_after_relabeling": relabeled_link_differences,
        "exact_match": aligned and not any((*pulse_fields.values(), *link_keys.values(), *link_fields.values())),
        "equivalent_after_relabeling": (
            object_equivalent and cluster_equivalent and relabeled_link_differences == 0
            and pulse_fields["target_class"] == 0 and pulse_fields["target_state"] == 0
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Pulse keys must have the same order. The JSON report records the first key mismatch "
            "and marks pulse field and grouping comparisons as null when keys are unaligned. "
            "Exit codes are 0 for equivalent outputs, 1 for differences, and 2 for invalid input."
        ),
    )
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare_results(args.reference_dir, args.candidate_dir)
    except (OSError, ValueError) as error:
        print(f"Cannot compare submissions: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["equivalent_after_relabeling"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
