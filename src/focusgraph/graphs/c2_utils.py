"""Validation and audit helpers for SG-Ego C2 frame grounding."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .c1_utils import EXPECTED_FPS


PIPELINE_VERSION = "focusgraph.sgego-c2.v2"
DEFAULT_DETECTOR = "IDEA-Research/grounding-dino-base"
DEFAULT_DETECTOR_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
DEFAULT_MAPPER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MAPPER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
GRAPH_FIELDS = ("obj", "confidence", "bbox", "pair", "rel", "grounded_from")


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def load_vocabulary(path: Path) -> list[str]:
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Vocabulary must be a non-empty JSON string list: {path}")
    if len(value) != len(set(value)):
        raise ValueError(f"Vocabulary contains duplicate labels: {path}")
    return value


def validate_caption_data(data: Any, frame_count: int, source: Path) -> dict[str, dict]:
    if not isinstance(data, dict):
        raise ValueError(f"Caption root must be an object: {source}")
    expected = {str(index) for index in range(frame_count)}
    actual = set(data)
    if actual != expected:
        raise ValueError(
            f"Caption/frame mismatch in {source}: missing={len(expected - actual)}, "
            f"unexpected={len(actual - expected)}"
        )
    for frame_id, frame in data.items():
        if not isinstance(frame, dict) or not isinstance(frame.get("parsed"), list):
            raise ValueError(f"Caption frame {frame_id} must contain a parsed list: {source}")
        for triplet in frame["parsed"]:
            if not isinstance(triplet, (list, tuple)) or len(triplet) != 3 or not all(isinstance(item, str) for item in triplet):
                raise ValueError(f"Invalid caption triplet at frame {frame_id}: {triplet!r}")
    return data


def add_frame_metadata(
    graphs: dict[str, dict],
    *,
    segment_id: str,
    segment_start_sec: float,
    processing_range_id: str,
    fps: float = EXPECTED_FPS,
    source_frame_start: int = 0,
) -> dict[str, dict]:
    enriched: dict[str, dict] = {}
    for frame_id in sorted(graphs, key=int):
        graph = dict(graphs[frame_id])
        local_index = int(frame_id)
        segment_time = local_index / fps
        graph.update(
            {
                "segment_id": segment_id,
                "processing_range_id": processing_range_id,
                "local_frame_idx": local_index,
                "source_frame_idx": source_frame_start + local_index,
                "fps": fps,
                "segment_time_sec": segment_time,
                "global_time_sec": segment_start_sec + segment_time,
                "pipeline_version": PIPELINE_VERSION,
            }
        )
        # Preserve the released 5 FPS schema for existing consumers while not
        # mislabelling HourVideo's 0.5 FPS frame indices.
        if math.isclose(fps, EXPECTED_FPS):
            graph["local_frame_idx_5fps"] = local_index
        enriched[frame_id] = graph
    return enriched


def validate_graphs(
    graphs: Any,
    *,
    frame_count: int,
    object_vocabulary: set[str] | None = None,
    relation_vocabulary: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(graphs, dict):
        raise ValueError("Frame graph root must be an object")
    expected = {str(index) for index in range(frame_count)}
    if set(graphs) != expected:
        raise ValueError(f"Graph coverage mismatch: missing={len(expected - set(graphs))}, unexpected={len(set(graphs) - expected)}")

    confidences: list[float] = []
    empty_frames = 0
    last_segment_time = -math.inf
    for frame_id in sorted(graphs, key=int):
        graph = graphs[frame_id]
        if not isinstance(graph, dict) or any(field not in graph for field in GRAPH_FIELDS):
            raise ValueError(f"Frame {frame_id} has an invalid graph object")
        objects, confidence, bboxes = graph["obj"], graph["confidence"], graph["bbox"]
        pairs, relations, grounded_from = graph["pair"], graph["rel"], graph["grounded_from"]
        if not all(isinstance(value, list) for value in (objects, confidence, bboxes, pairs, relations, grounded_from)):
            raise ValueError(f"Frame {frame_id}: graph arrays must be lists")
        if len(objects) != len(confidence) or len(objects) != len(bboxes):
            raise ValueError(f"Frame {frame_id}: obj/confidence/bbox lengths differ")
        if len(pairs) != len(relations) or len(pairs) != len(grounded_from):
            raise ValueError(f"Frame {frame_id}: pair/rel/grounded_from lengths differ")
        if not objects:
            empty_frames += 1
        for value in confidence:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Frame {frame_id}: invalid confidence {value!r}")
            confidences.append(float(value))
        for bbox in bboxes:
            if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in bbox):
                raise ValueError(f"Frame {frame_id}: invalid bbox {bbox!r}")
            x1, y1, x2, y2 = map(float, bbox)
            if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0) or x1 == x2 or y1 == y2:
                raise ValueError(f"Frame {frame_id}: out-of-range or zero-area bbox {bbox!r}")
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(isinstance(index, bool) or not isinstance(index, int) for index in pair):
                raise ValueError(f"Frame {frame_id}: invalid pair {pair!r}")
            if any(index < 0 or index >= len(objects) for index in pair):
                raise ValueError(f"Frame {frame_id}: pair endpoint outside obj: {pair!r}")
        if object_vocabulary is not None and any(label not in object_vocabulary for label in objects):
            raise ValueError(f"Frame {frame_id}: mapped object outside configured vocabulary")
        if relation_vocabulary is not None and any(label not in relation_vocabulary for label in relations):
            raise ValueError(f"Frame {frame_id}: mapped relation outside configured vocabulary")
        if "local_frame_idx" in graph and graph["local_frame_idx"] != int(frame_id):
            raise ValueError(f"Frame {frame_id}: local_frame_idx mismatch")
        if "local_frame_idx_5fps" in graph and graph["local_frame_idx_5fps"] != int(frame_id):
            raise ValueError(f"Frame {frame_id}: local_frame_idx_5fps mismatch")
        if "segment_time_sec" in graph:
            segment_time = graph["segment_time_sec"]
            if not isinstance(segment_time, (int, float)) or not math.isfinite(segment_time) or segment_time <= last_segment_time:
                raise ValueError(f"Frame {frame_id}: non-monotonic segment_time_sec")
            last_segment_time = float(segment_time)

    return {
        "frames": frame_count,
        "empty_frames": empty_frames,
        "empty_frame_rate": empty_frames / frame_count,
        "nodes": sum(len(graph["obj"]) for graph in graphs.values()),
        "edges": sum(len(graph["rel"]) for graph in graphs.values()),
        "confidence": {
            "count": len(confidences),
            "min": min(confidences) if confidences else None,
            "p50": percentile(confidences, 0.50),
            "p90": percentile(confidences, 0.90),
            "p95": percentile(confidences, 0.95),
            "max": max(confidences) if confidences else None,
        },
    }


def vocabulary_audit(graphs: dict[str, dict], vocabulary: Iterable[str], field: str) -> dict[str, Any]:
    allowed = set(vocabulary)
    counts = Counter(label for graph in graphs.values() for label in graph[field])
    oov = Counter({label: count for label, count in counts.items() if label not in allowed})
    total = sum(counts.values())
    return {
        "total": total,
        "unique": len(counts),
        "oov_count": sum(oov.values()),
        "oov_rate": sum(oov.values()) / total if total else 0.0,
        "oov_unique": len(oov),
        "top_oov": dict(oov.most_common(25)),
    }
