#!/usr/bin/env python3
"""Build the canonical Multi-Hop EgoQA segment manifest and run A1/A2 checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


from .audit import (
    parse_segment_id,
    prepare_qas,
)


EXPECTED_SEGMENT_DURATION_SEC = 180.0
METADATA_TOLERANCE_SEC = 0.2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return value


def load_video_durations(path: Path) -> tuple[dict[str, float], str]:
    document = json.loads(path.read_text())
    videos = document.get("videos")
    if not isinstance(videos, list):
        raise ValueError(f"{path} does not contain a videos array")
    durations: dict[str, float] = {}
    for index, video in enumerate(videos):
        try:
            video_uid = canonical_video_uid(video["video_uid"])
            duration = float(video["duration_sec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid video metadata row {index} in {path}") from exc
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"invalid duration for {video_uid}: {duration}")
        if video_uid in durations:
            raise ValueError(f"duplicate video_uid in metadata: {video_uid}")
        durations[video_uid] = duration
    return durations, str(document.get("version", "unknown"))


def canonical_video_uid(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"video_uid must be a string, got {type(value).__name__}")
    parsed = uuid.UUID(value)
    canonical = str(parsed)
    if value.lower() != canonical:
        raise ValueError(f"non-canonical video_uid: {value!r}")
    return canonical


def finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def canonical_segment_id(video_uid: str, start: float, end: float) -> str:
    def render(value: float) -> str:
        return str(int(value)) if value.is_integer() else format(value, ".15g")

    return f"{video_uid}_{render(start)}_{render(end)}"


def validate_segment_identity(
    segment_id: Any,
    expected_video_uid: Any | None = None,
    expected_start: Any | None = None,
    expected_end: Any | None = None,
) -> tuple[str, float, float, list[str]]:
    issues: list[str] = []
    if not isinstance(segment_id, str):
        raise ValueError("segment_id must be a string")
    parsed_uid, parsed_start, parsed_end = parse_segment_id(segment_id)
    parsed_uid = canonical_video_uid(parsed_uid)
    if expected_video_uid is not None and canonical_video_uid(expected_video_uid) != parsed_uid:
        issues.append("segment_id_video_uid_mismatch")
    if expected_start is not None and finite_number(expected_start, "segment_start") != parsed_start:
        issues.append("segment_id_start_mismatch")
    if expected_end is not None and finite_number(expected_end, "segment_end") != parsed_end:
        issues.append("segment_id_end_mismatch")
    if canonical_segment_id(parsed_uid, parsed_start, parsed_end) != segment_id:
        issues.append("non_canonical_segment_id")
    return parsed_uid, parsed_start, parsed_end, issues


def build_segment_rows(
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    video_durations: dict[str, float],
    invalid_sample_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    diagnostics: dict[str, Any] = {
        "source_identity_issues": [],
        "duplicate_segment_ids": [],
        "duplicate_sample_ids": [],
        "sample_id_segment_mismatches": [],
        "qa_reference_failures": [],
    }
    sample_ids: set[str] = set()

    def register_sample(sample_id: Any, segment_id: str) -> None:
        if not isinstance(sample_id, str) or not sample_id:
            diagnostics["qa_reference_failures"].append({
                "segment_id": segment_id,
                "sample_id": sample_id,
                "reason": "missing_or_invalid_sample_id",
            })
            return
        if sample_id in sample_ids:
            diagnostics["duplicate_sample_ids"].append(sample_id)
        sample_ids.add(sample_id)
        if not sample_id.startswith(segment_id + "_"):
            diagnostics["sample_id_segment_mismatches"].append({
                "segment_id": segment_id,
                "sample_id": sample_id,
            })

    for index, segment in enumerate(train):
        try:
            video_uid, start, end, identity_issues = validate_segment_identity(
                segment.get("segment_id"),
                segment.get("video_uid"),
                segment.get("segment_in_video_start"),
                segment.get("segment_in_video_end"),
            )
        except (TypeError, ValueError) as exc:
            diagnostics["source_identity_issues"].append({
                "split": "official_train", "source_index": index, "reason": str(exc)
            })
            continue
        for reason in identity_issues:
            diagnostics["source_identity_issues"].append({
                "split": "official_train",
                "source_index": index,
                "segment_id": segment.get("segment_id"),
                "reason": reason,
            })
        segment_id = str(segment["segment_id"])
        key = ("official_train", segment_id)
        if key in records:
            diagnostics["duplicate_segment_ids"].append({
                "split": key[0], "segment_id": key[1]
            })
            continue
        qas = segment.get("annotated_QA")
        if not isinstance(qas, list):
            diagnostics["qa_reference_failures"].append({
                "segment_id": segment_id,
                "sample_id": None,
                "reason": "annotated_QA_is_not_a_list",
            })
            qas = []
        for qa in qas:
            register_sample(qa.get("sample_id") if isinstance(qa, dict) else None, segment_id)
        records[key] = make_segment_row(
            "official_train", video_uid, segment_id, start, end, qas, video_durations
        )

    validation_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    validation_identities: dict[str, tuple[str, float, float]] = {}
    for index, qa in enumerate(validation):
        segment_id = qa.get("segment_id")
        try:
            video_uid, start, end, identity_issues = validate_segment_identity(segment_id)
        except (TypeError, ValueError) as exc:
            diagnostics["source_identity_issues"].append({
                "split": "official_validation", "source_index": index, "reason": str(exc)
            })
            continue
        for reason in identity_issues:
            diagnostics["source_identity_issues"].append({
                "split": "official_validation",
                "source_index": index,
                "segment_id": segment_id,
                "reason": reason,
            })
        validation_groups[str(segment_id)].append(qa)
        validation_identities[str(segment_id)] = (video_uid, start, end)
        register_sample(qa.get("sample_id"), str(segment_id))

    for segment_id, qas in validation_groups.items():
        video_uid, start, end = validation_identities[segment_id]
        records[("official_validation", segment_id)] = make_segment_row(
            "official_validation", video_uid, segment_id, start, end, qas, video_durations
        )

    for row in records.values():
        row["invalid_qa_count"] = sum(
            isinstance(qa, dict) and qa.get("sample_id") in invalid_sample_ids
            for qa in row.pop("_qas")
        )
        row["valid_qa_count"] = row["qa_count"] - row["invalid_qa_count"]

    rows = sorted(records.values(), key=lambda row: (row["dataset_split"], row["segment_id"]))
    diagnostics["sample_id_count"] = len(sample_ids)
    return rows, diagnostics


def make_segment_row(
    split: str,
    video_uid: str,
    segment_id: str,
    start: float,
    end: float,
    qas: list[Any],
    video_durations: dict[str, float],
) -> dict[str, Any]:
    duration = end - start
    metadata_duration = video_durations.get(video_uid)
    return {
        "dataset_split": split,
        "video_uid": video_uid,
        "segment_id": segment_id,
        "segment_start_sec": start,
        "segment_end_sec": end,
        "expected_duration_sec": EXPECTED_SEGMENT_DURATION_SEC,
        "actual_duration_sec": duration,
        "qa_count": len(qas),
        "valid_qa_count": 0,
        "invalid_qa_count": 0,
        "metadata_duration_sec": metadata_duration,
        "metadata_status": "present" if metadata_duration is not None else "missing",
        "within_metadata_duration": (
            metadata_duration is not None
            and start >= 0
            and end <= metadata_duration + METADATA_TOLERANCE_SEC
        ),
        "_qas": qas,
    }


def audit_integrity(
    rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    qa_stats: dict[str, Any],
    normalization_issues: list[dict[str, Any]],
    normalization_repairs: list[dict[str, Any]],
    train_source_records: int,
    validation_source_records: int,
) -> dict[str, Any]:
    by_split = Counter(row["dataset_split"] for row in rows)
    videos_by_split = {
        split: {row["video_uid"] for row in rows if row["dataset_split"] == split}
        for split in ("official_train", "official_validation")
    }
    overlap = sorted(videos_by_split["official_train"] & videos_by_split["official_validation"])
    invalid_bounds = [
        row["segment_id"]
        for row in rows
        if row["segment_start_sec"] < 0 or row["segment_end_sec"] <= row["segment_start_sec"]
    ]
    unexpected_duration = [
        row["segment_id"]
        for row in rows
        if not math.isclose(
            row["actual_duration_sec"], EXPECTED_SEGMENT_DURATION_SEC, abs_tol=1e-9
        )
    ]
    missing_metadata = [
        row["segment_id"] for row in rows if row["metadata_status"] == "missing"
    ]
    beyond_metadata = [
        row["segment_id"]
        for row in rows
        if row["metadata_status"] == "present" and not row["within_metadata_duration"]
    ]
    critical_counts = {
        "source_identity_issue_count": len(diagnostics["source_identity_issues"]),
        "duplicate_segment_id_count": len(diagnostics["duplicate_segment_ids"]),
        "duplicate_sample_id_count": len(diagnostics["duplicate_sample_ids"]),
        "sample_id_segment_mismatch_count": len(diagnostics["sample_id_segment_mismatches"]),
        "qa_reference_failure_count": len(diagnostics["qa_reference_failures"]),
        "invalid_segment_bounds_count": len(invalid_bounds),
        "unexpected_segment_duration_count": len(unexpected_duration),
        "missing_metadata_count": len(missing_metadata),
        "beyond_metadata_duration_count": len(beyond_metadata),
        "official_video_overlap_count": len(overlap),
    }
    return {
        "status": "passed" if all(value == 0 for value in critical_counts.values()) else "failed",
        "constants": {
            "expected_segment_duration_sec": EXPECTED_SEGMENT_DURATION_SEC,
            "metadata_tolerance_sec": METADATA_TOLERANCE_SEC,
        },
        "source": {
            "train_segment_records": train_source_records,
            "validation_qa_records": validation_source_records,
        },
        "manifest": {
            "segment_count": len(rows),
            "segments_by_split": dict(sorted(by_split.items())),
            "videos_by_split": {
                split: len(values) for split, values in videos_by_split.items()
            },
            "qa_count": sum(row["qa_count"] for row in rows),
            "valid_qa_count": sum(row["valid_qa_count"] for row in rows),
            "invalid_qa_count": sum(row["invalid_qa_count"] for row in rows),
        },
        "qa_normalization": {
            "stats": qa_stats,
            "issue_count": len(normalization_issues),
            "repair_count": len(normalization_repairs),
        },
        "checks": critical_counts,
        "details": {
            **diagnostics,
            "official_video_overlap": overlap,
            "invalid_segment_bounds": invalid_bounds,
            "unexpected_segment_duration": unexpected_duration,
            "missing_metadata": missing_metadata,
            "beyond_metadata_duration": beyond_metadata,
        },
    }


def segment_schema() -> pa.Schema:
    return pa.schema([
        ("dataset_split", pa.string()),
        ("video_uid", pa.string()),
        ("segment_id", pa.string()),
        ("segment_start_sec", pa.float64()),
        ("segment_end_sec", pa.float64()),
        ("expected_duration_sec", pa.float64()),
        ("actual_duration_sec", pa.float64()),
        ("qa_count", pa.int64()),
        ("valid_qa_count", pa.int64()),
        ("invalid_qa_count", pa.int64()),
        ("metadata_duration_sec", pa.float64()),
        ("metadata_status", pa.string()),
        ("within_metadata_duration", pa.bool_()),
    ])


def write_issue_table(path: Path, rows: list[dict[str, Any]]) -> None:
    normalized = [{
        "source_split": row.get("source_split"),
        "sample_id": row.get("sample_id"),
        "reason": row.get("reason") or row.get("reason_code"),
        "field": row.get("field"),
        "old_value_json": json.dumps(row.get("old_value"), ensure_ascii=False),
        "new_value_json": json.dumps(row.get("new_value"), ensure_ascii=False),
        "T_json": json.dumps(row.get("T"), ensure_ascii=False),
        "Evidence_json": json.dumps(row.get("Evidence"), ensure_ascii=False),
    } for row in rows]
    schema = pa.schema([
        ("source_split", pa.string()),
        ("sample_id", pa.string()),
        ("reason", pa.string()),
        ("field", pa.string()),
        ("old_value_json", pa.string()),
        ("new_value_json", pa.string()),
        ("T_json", pa.string()),
        ("Evidence_json", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(normalized, schema=schema), path, compression="zstd")


def markdown_report(report: dict[str, Any], source_hashes: dict[str, str], dataset_hash: str) -> str:
    manifest = report["manifest"]
    checks = report["checks"]
    qa = report["qa_normalization"]
    return f"""# Multi-Hop segment manifest — этапы A1 и A2

Статус: **{report['status']}**.

## A1. Canonical manifest

| Split | Segments | Videos |
|---|---:|---:|
| official_train | {manifest['segments_by_split'].get('official_train', 0)} | {manifest['videos_by_split']['official_train']} |
| official_validation | {manifest['segments_by_split'].get('official_validation', 0)} | {manifest['videos_by_split']['official_validation']} |
| Всего | {manifest['segment_count']} | {sum(manifest['videos_by_split'].values())} |

- QA: {manifest['qa_count']};
- valid QA после строгой нормализации evidence: {manifest['valid_qa_count']};
- сохранено malformed QA: {manifest['invalid_qa_count']};
- явных normalization repairs: {qa['repair_count']}.

## A2. Split integrity

| Проверка | Нарушений |
|---|---:|
""" + "\n".join(f"| `{name}` | {count} |" for name, count in checks.items()) + f"""

Metadata bounds проверены с допуском {report['constants']['metadata_tolerance_sec']:.1f} с
(один sampled frame при 5 FPS). Malformed QA не исправлялись и сохранены в отдельной
таблице с исходными `T`/`Evidence`.

## Provenance

- dataset hash: `{dataset_hash}`;
""" + "\n".join(f"- `{path}`: `{digest}`;" for path, digest in source_hashes.items()) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-json",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--validation-json",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--ego4d-metadata",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_json_array(args.train_json)
    validation = load_json_array(args.validation_json)
    video_durations, metadata_version = load_video_durations(args.ego4d_metadata)

    qa_paths = {
        "official_train": args.train_json,
        "official_validation": args.validation_json,
    }
    _, normalization_issues, normalization_repairs, qa_stats = prepare_qas(qa_paths)
    invalid_sample_ids = {str(row.get("sample_id")) for row in normalization_issues}
    rows, diagnostics = build_segment_rows(
        train, validation, video_durations, invalid_sample_ids
    )
    report = audit_integrity(
        rows,
        diagnostics,
        qa_stats,
        normalization_issues,
        normalization_repairs,
        len(train),
        len(validation),
    )
    report["ego4d_metadata_version"] = metadata_version

    pq.write_table(
        pa.Table.from_pylist(rows, schema=segment_schema()),
        args.output_dir / "segments.parquet",
        compression="zstd",
    )
    write_issue_table(args.output_dir / "qa_normalization_issues.parquet", normalization_issues)
    write_issue_table(args.output_dir / "qa_normalization_repairs.parquet", normalization_repairs)
    (args.output_dir / "qa_normalization_issues.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in normalization_issues)
    )
    (args.output_dir / "qa_normalization_repairs.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in normalization_repairs)
    )

    source_hashes = {
        name: sha256(path)
        for name, path in (("datasets/MultiHop-EgoQA/train_annotations.json", args.train_json),
                           ("datasets/MultiHop-EgoQA/MultiHop-EgoQA.json", args.validation_json),
                           ("datasets/ego4d-official/ego4d.json", args.ego4d_metadata))
    }
    dataset_hash = hashlib.sha256(
        json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report["source_hashes"] = source_hashes
    report["dataset_hash"] = dataset_hash
    (args.output_dir / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n"
    )
    (args.output_dir / "dataset_hash.txt").write_text(dataset_hash + "\n")
    (args.output_dir / "split_integrity_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    (args.output_dir / "a1_a2_report.md").write_text(
        markdown_report(report, source_hashes, dataset_hash)
    )
    print(json.dumps({
        "status": report["status"],
        "manifest": report["manifest"],
        "checks": report["checks"],
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
