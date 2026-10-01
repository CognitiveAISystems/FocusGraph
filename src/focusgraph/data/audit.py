#!/usr/bin/env python3
"""Reproducible Stage 0 audit for Multi-Hop EgoQA x SG-Ego video_graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


FPS = 5.0


class IntervalError(ValueError):
    """Raised when an interval representation is invalid or ambiguous."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalize_intervals(value: Any) -> list[tuple[float, float]]:
    """Normalize [s,e], flat pairs, or nested combinations without guessing odd lists."""
    if value is None or value == []:
        return []
    if not isinstance(value, list):
        raise IntervalError(f"expected list, got {type(value).__name__}")

    pairs: list[tuple[float, float]] = []
    if all(_is_number(item) for item in value):
        if len(value) % 2:
            raise IntervalError(f"odd flat sequence of length {len(value)}")
        pairs.extend((float(value[i]), float(value[i + 1])) for i in range(0, len(value), 2))
    else:
        for item in value:
            if not isinstance(item, list):
                raise IntervalError("mixed scalar and nested interval representation")
            pairs.extend(normalize_intervals(item))

    for start, end in pairs:
        if start > end:
            raise IntervalError(f"negative interval length: [{start}, {end}]")
    return sorted(set(pairs))


def normalize_evidence(evidence: Any) -> dict[str, list[tuple[float, float]]]:
    if not isinstance(evidence, dict):
        raise IntervalError(f"Evidence must be dict, got {type(evidence).__name__}")
    result: dict[str, list[tuple[float, float]]] = {}
    for tag, raw in evidence.items():
        if not isinstance(tag, str) or not tag.startswith("<T"):
            raise IntervalError(f"invalid Evidence key: {tag!r}")
        result[tag] = normalize_intervals(raw)
    return result


def repair_evidence_keys(evidence: Any) -> tuple[Any, list[dict[str, str]]]:
    """Apply only unambiguous, logged syntax repairs such as T3 -> <T3>."""
    if not isinstance(evidence, dict):
        return evidence, []
    repaired: dict[str, Any] = {}
    repairs: list[dict[str, str]] = []
    for key, value in evidence.items():
        canonical = f"<{key}>" if isinstance(key, str) and re.fullmatch(r"T\d+", key) else key
        if canonical in repaired:
            raise IntervalError(f"Evidence key repair collision: {key!r} -> {canonical!r}")
        repaired[canonical] = value
        if canonical != key:
            repairs.append({
                "field": "Evidence.key",
                "old_value": key,
                "new_value": canonical,
                "reason_code": "missing_angle_brackets",
            })
    return repaired, repairs


def parse_segment_id(segment_id: str) -> tuple[str, float, float]:
    try:
        video_uid, start, end = segment_id.rsplit("_", 2)
        return video_uid, float(start), float(end)
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"invalid segment_id: {segment_id!r}") from exc


def iter_qas(path: Path, source_split: str) -> Iterable[dict[str, Any]]:
    data = json.loads(path.read_text())
    if source_split == "official_train":
        for segment in data:
            for qa in segment["annotated_QA"]:
                yield {
                    **qa,
                    "video_uid": segment["video_uid"],
                    "segment_start_sec": float(segment["segment_in_video_start"]),
                    "segment_end_sec": float(segment["segment_in_video_end"]),
                    "segment_id": segment["segment_id"],
                    "source_split": source_split,
                }
    else:
        for qa in data:
            video_uid, start, end = parse_segment_id(qa["segment_id"])
            yield {
                **qa,
                "video_uid": video_uid,
                "segment_start_sec": start,
                "segment_end_sec": end,
                "source_split": source_split,
            }


def prepare_qas(
    paths: dict[str, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    for split, path in paths.items():
        split_stats = Counter()
        videos: set[str] = set()
        for qa in iter_qas(path, split):
            split_stats["qa_total"] += 1
            videos.add(qa["video_uid"])
            try:
                normalized_t = normalize_intervals(qa.get("T"))
                repaired_evidence, key_repairs = repair_evidence_keys(qa.get("Evidence"))
                by_tag = normalize_evidence(repaired_evidence)
                flattened = sorted(set(interval for values in by_tag.values() for interval in values))
                if not flattened:
                    raise IntervalError("Evidence contains no intervals")
                qa["normalized_t"] = normalized_t
                qa["evidence_by_tag"] = by_tag
                qa["evidence_intervals"] = flattened
                if normalized_t != flattened:
                    split_stats["t_evidence_nonidentical"] += 1
                valid.append(qa)
                split_stats["qa_valid"] += 1
                if key_repairs:
                    split_stats["qa_repaired"] += 1
                    for repair in key_repairs:
                        repairs.append({
                            "source_split": split,
                            "sample_id": qa.get("sample_id"),
                            **repair,
                        })
            except IntervalError as exc:
                split_stats["qa_invalid"] += 1
                issues.append({
                    "source_split": split,
                    "sample_id": qa.get("sample_id"),
                    "reason": str(exc),
                    "T": qa.get("T"),
                    "Evidence": qa.get("Evidence"),
                })
        split_stats["videos"] = len(videos)
        stats[split] = dict(split_stats)
    return valid, issues, repairs, stats


def _graph_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards in {directory}")
    return files


@dataclass
class WindowAudit:
    row_count: int = 0
    empty_obj: int = 0
    empty_rel: int = 0
    relevant_empty_graph: int = 0
    invalid_bounds: int = 0


def load_boundaries_and_relevant_windows(
    graph_dir: Path, relevant_videos: set[str]
) -> tuple[pa.Table, dict[str, list[tuple[int, int, bool]]], WindowAudit]:
    boundary_tables: list[pa.Table] = []
    relevant: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)
    audit = WindowAudit()

    for path in _graph_files(graph_dir):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=65536,
            columns=["video_id", "start_frame", "end_frame", "obj", "rel"],
        ):
            audit.row_count += batch.num_rows
            starts = batch.column("start_frame")
            ends = batch.column("end_frame")
            audit.invalid_bounds += pc.sum(pc.greater(starts, ends)).as_py() or 0
            audit.empty_obj += pc.sum(pc.equal(pc.list_value_length(batch.column("obj")), 0)).as_py() or 0
            audit.empty_rel += pc.sum(pc.equal(pc.list_value_length(batch.column("rel")), 0)).as_py() or 0

            small = pa.Table.from_batches([batch]).select(["video_id", "start_frame", "end_frame"])
            boundary_tables.append(small)
            vids = batch.column("video_id").to_pylist()
            ss = starts.to_pylist()
            es = ends.to_pylist()
            empty_obj = pc.equal(pc.list_value_length(batch.column("obj")), 0).to_pylist()
            empty_rel = pc.equal(pc.list_value_length(batch.column("rel")), 0).to_pylist()
            for video_id, start, end, no_obj, no_rel in zip(vids, ss, es, empty_obj, empty_rel):
                if video_id in relevant_videos:
                    empty_graph = no_obj or no_rel
                    relevant[video_id].append((start, end, empty_graph))
                    audit.relevant_empty_graph += int(empty_graph)

    boundaries = pa.concat_tables(boundary_tables).sort_by(
        [("video_id", "ascending"), ("start_frame", "ascending"), ("end_frame", "ascending")]
    )
    for video_id in relevant:
        relevant[video_id] = sorted(set(relevant[video_id]))
    return boundaries, relevant, audit


def audit_sorted_boundaries(boundaries: pa.Table) -> tuple[dict[str, Any], set[tuple[str, int, int]]]:
    videos = boundaries.column("video_id").to_pylist()
    starts = boundaries.column("start_frame").to_pylist()
    ends = boundaries.column("end_frame").to_pylist()
    duplicate_rows = duplicate_groups = overlap_rows = gap_count = 0
    gap_frames: list[int] = []
    duplicate_keys: set[tuple[str, int, int]] = set()
    unique_videos = 0
    previous_key = None
    previous_video = None
    max_end = None

    for video_id, start, end in zip(videos, starts, ends):
        key = (video_id, start, end)
        if video_id != previous_video:
            unique_videos += 1
            previous_video = video_id
            max_end = None
        if key == previous_key:
            duplicate_rows += 1
            duplicate_keys.add(key)
            if duplicate_rows == 1 or previous_key not in duplicate_keys:
                duplicate_groups += 1
        if max_end is not None:
            if start <= max_end:
                overlap_rows += 1
            elif start > max_end + 1:
                gap_count += 1
                gap_frames.append(start - max_end - 1)
        max_end = end if max_end is None else max(max_end, end)
        previous_key = key

    # A robust duplicate group count independent of the streaming shortcut above.
    duplicate_groups = len(duplicate_keys)
    gap_frames.sort()
    median_gap = gap_frames[len(gap_frames) // 2] if gap_frames else None
    summary = {
        "videos": unique_videos,
        "exact_duplicate_extra_rows": duplicate_rows,
        "exact_duplicate_groups": duplicate_groups,
        "overlap_rows": overlap_rows,
        "overlap_row_fraction": overlap_rows / len(videos) if videos else 0.0,
        "gap_count": gap_count,
        "median_gap_frames": median_gap,
        "max_gap_frames": max(gap_frames) if gap_frames else None,
    }
    return summary, duplicate_keys


def graph_conflicts(graph_dir: Path, duplicate_keys: set[tuple[str, int, int]]) -> dict[str, int]:
    if not duplicate_keys:
        return {"duplicate_groups_checked": 0, "conflicting_graph_groups": 0}
    fingerprints: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for path in _graph_files(graph_dir):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=32768,
            columns=["video_id", "start_frame", "end_frame", "obj", "rel", "pair"],
        ):
            vids = batch.column("video_id").to_pylist()
            starts = batch.column("start_frame").to_pylist()
            ends = batch.column("end_frame").to_pylist()
            for i, key in enumerate(zip(vids, starts, ends)):
                if key not in duplicate_keys:
                    continue
                payload = {
                    "obj": batch.column("obj")[i].as_py(),
                    "rel": batch.column("rel")[i].as_py(),
                    "pair": batch.column("pair")[i].as_py(),
                }
                digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                fingerprints[key].add(digest)
    return {
        "duplicate_groups_checked": len(fingerprints),
        "conflicting_graph_groups": sum(len(values) > 1 for values in fingerprints.values()),
    }


def intersects(start: float, end: float, evidence_start: float, evidence_end: float) -> bool:
    """Closed-interval provisional alignment; also handles zero-duration evidence."""
    return max(start, evidence_start) <= min(end, evidence_end)


def build_manifest(
    qas: list[dict[str, Any]], windows: dict[str, list[tuple[int, int, bool]]]
) -> tuple[pa.Table, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    coverage_by_source: dict[str, Counter] = defaultdict(Counter)
    dataset_split_counts = Counter()
    for qa in qas:
        segment_start = qa["segment_start_sec"]
        segment_end = qa["segment_end_sec"]
        candidates = [
            (start, end, empty_graph)
            for start, end, empty_graph in windows.get(qa["video_uid"], [])
            if intersects(start / FPS, end / FPS, segment_start, segment_end)
        ]
        primary_candidates = [
            (start, end) for start, end, empty_graph in candidates if not empty_graph
        ]
        evidence_rows = []
        for tag, intervals in qa["evidence_by_tag"].items():
            evidence_rows.extend(
                {"tag": tag, "start_sec": start, "end_sec": end}
                for start, end in intervals
            )
        absolute_evidence = [
            (segment_start + item["start_sec"], segment_start + item["end_sec"])
            for item in evidence_rows
        ]
        mask = [
            any(intersects(start / FPS, end / FPS, ev_start, ev_end) for start, end in primary_candidates)
            for ev_start, ev_end in absolute_evidence
        ]
        status = "all" if mask and all(mask) else "partial" if any(mask) else "none"
        coverage_by_source[qa["source_split"]][status] += 1
        dataset_split_counts[qa["source_split"]] += 1
        rows.append({
            "video_uid": qa["video_uid"],
            "sample_id": qa["sample_id"],
            "dataset_split": qa["source_split"],
            "segment_start_sec": segment_start,
            "segment_end_sec": segment_end,
            "evidence_intervals": evidence_rows,
            "available_graph_windows": [
                {
                    "start_frame": start,
                    "end_frame": end,
                    "start_sec": start / FPS,
                    "end_sec": end / FPS,
                    "end_inclusive": True,
                    "clipped_start_sec": max(start / FPS, segment_start),
                    "clipped_end_sec": min(end / FPS, segment_end),
                    "local_start_sec": max(start / FPS, segment_start) - segment_start,
                    "local_end_sec": min(end / FPS, segment_end) - segment_start,
                    "empty_graph": empty_graph,
                    "primary_candidate": not empty_graph,
                }
                for start, end, empty_graph in candidates
            ],
            "covered_evidence_mask": mask,
            "coverage_status": status,
        })
    stats = {
        split: {**counts, "qa_total": sum(counts.values())}
        for split, counts in coverage_by_source.items()
    }
    stats["dataset_split_qa"] = dict(dataset_split_counts)
    return pa.Table.from_pylist(rows), stats


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): sha256(path) for path in paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multihop-dir", type=Path, default=Path("datasets/MultiHop-EgoQA"))
    parser.add_argument("--sg-ego-dir", type=Path, default=Path("datasets/sg-ego/video_graphs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data_audit"))
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qa_paths = {
        "official_train": args.multihop_dir / "train_annotations.json",
        "official_validation": args.multihop_dir / "MultiHop-EgoQA.json",
    }
    qas, issues, repairs, qa_stats = prepare_qas(qa_paths)
    videos_by_split = {
        split: {qa["video_uid"] for qa in qas if qa["source_split"] == split}
        for split in qa_paths
    }
    official_video_overlap = videos_by_split["official_train"] & videos_by_split["official_validation"]
    if official_video_overlap:
        raise RuntimeError(
            f"official train/validation video leakage: {len(official_video_overlap)} video_uid values"
        )
    relevant_videos = {qa["video_uid"] for qa in qas}
    boundaries, relevant_windows, raw_window_audit = load_boundaries_and_relevant_windows(
        args.sg_ego_dir, relevant_videos
    )
    boundary_stats, duplicate_keys = audit_sorted_boundaries(boundaries)
    conflict_stats = graph_conflicts(args.sg_ego_dir, duplicate_keys)
    manifest, coverage_stats = build_manifest(qas, relevant_windows)
    pq.write_table(manifest, args.output_dir / "dataset_manifest.parquet", compression="zstd")

    (args.output_dir / "normalization_issues.jsonl").write_text(
        "".join(json.dumps(issue, ensure_ascii=False) + "\n" for issue in issues)
    )
    (args.output_dir / "normalization_repairs.jsonl").write_text(
        "".join(json.dumps(repair, ensure_ascii=False) + "\n" for repair in repairs)
    )
    hashes = {}
    if not args.skip_hashes:
        hashes = dataset_hashes(list(qa_paths.values()) + _graph_files(args.sg_ego_dir))
        combined = hashlib.sha256(
            json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        (args.output_dir / "dataset_hash.txt").write_text(combined + "\n")
        (args.output_dir / "file_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

    alignment_path = args.output_dir / "temporal_alignment_results.json"
    alignment_results = json.loads(alignment_path.read_text()) if alignment_path.exists() else None

    summary = {
        "assumptions": {
            "sg_ego_fps": FPS,
            "frame_time": (
                "frame_id / 5 seconds from the source-video origin (confirmed by Gate D1)"
                if alignment_results and alignment_results.get("status") == "passed"
                else "frame_id / 5 seconds from the source-video origin (provisional; Gate D1 pending)"
            ),
            "interval_semantics": "closed intervals; end_frame is inclusive",
            "cross_segment_windows": "preserve raw bounds; clip effective/local bounds to segment",
            "evidence_source": "Evidence values; T retained as a consistency check",
            "primary_evidence_unit": "each normalized temporal interval",
            "semantic_grouping": "original Evidence <Tn> tag; tag-level recall is secondary",
            "empty_graph_policy": "preserve with empty_graph=true; exclude from primary candidates and coverage",
            "deduplication_rule": "one row per (video_id,start_frame,end_frame); conflicts must be resolved before training",
            "split_rule": "official-only: train_annotations.json -> official_train; MultiHop-EgoQA.json -> official_validation",
        },
        "qa": qa_stats,
        "normalization_issue_count": len(issues),
        "normalization_repair_count": len(repairs),
        "sg_ego": {
            **raw_window_audit.__dict__,
            **boundary_stats,
            **conflict_stats,
            "relevant_videos_present": len(relevant_windows),
        },
        "coverage": coverage_stats,
        "official_split_audit": {
            "official_train_videos_with_valid_qa": len(videos_by_split["official_train"]),
            "official_validation_videos": len(videos_by_split["official_validation"]),
            "video_overlap_count": len(official_video_overlap),
        },
        "temporal_alignment": alignment_results,
        "file_hashes_computed": bool(hashes),
    }
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
