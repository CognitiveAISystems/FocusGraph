#!/usr/bin/env python3
"""Shared invariants for the FocusGraph C3 window-policy pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


FPS = 5
POLICIES = {
    "W1": {"window_sec": 1, "stride_sec": 1},
    "W2": {"window_sec": 2, "stride_sec": 2},
    "W4": {"window_sec": 4, "stride_sec": 4},
}
EMPTY_GRAPH = {
    "obj": [], "pair": [], "rel": [], "bbox": [], "confidence": [],
    "frame_idx": [], "history": [],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_ranges(frame_count: int, policy: str) -> list[tuple[int, int]]:
    """Return an exact half-open, non-overlapping grid covering all frames."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {sorted(POLICIES)}")
    spec = POLICIES[policy]
    width = spec["window_sec"] * FPS
    stride = spec["stride_sec"] * FPS
    if width != stride:
        raise ValueError("C3 pilot policies must be non-overlapping")
    if frame_count <= 0 or frame_count % width:
        raise ValueError(f"frame_count={frame_count} is not divisible by {width} for {policy}")
    return [(start, start + width) for start in range(0, frame_count, stride)]


def exact_count_window_ranges(frame_count: int, window_count: int) -> list[tuple[int, int]]:
    """Partition all frames into exactly ``window_count`` balanced windows."""
    if frame_count <= 0 or window_count <= 0 or frame_count < window_count:
        raise ValueError(
            f"require frame_count >= window_count > 0, got "
            f"frame_count={frame_count}, window_count={window_count}"
        )
    width, remainder = divmod(frame_count, window_count)
    ranges = []
    cursor = 0
    for index in range(window_count):
        end = cursor + width + (1 if index < remainder else 0)
        ranges.append((cursor, end))
        cursor = end
    assert cursor == frame_count
    return ranges


def completed_exact_count(
    marker_path: Path,
    output_path: Path,
    policy: str,
    frame_count: int,
    window_count: int,
) -> bool:
    if not marker_path.is_file() or not output_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        data = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        marker.get("policy") == policy
        and marker.get("frame_count") == frame_count
        and marker.get("window_count") == window_count
        and marker.get("output_sha256") == sha256_file(output_path)
        and len(data.get("windows", [])) == window_count
    )


def validate_frame_graphs(graphs: dict, frame_count: int) -> None:
    expected = {str(index) for index in range(frame_count)}
    if set(graphs) != expected:
        missing = sorted(expected - set(graphs), key=int)
        extra = sorted(set(graphs) - expected)
        raise ValueError(f"frame graph coverage mismatch: missing={missing[:3]} extra={extra[:3]}")
    for frame_id, graph in graphs.items():
        required = {"obj", "pair", "rel", "bbox", "confidence"}
        if not required.issubset(graph):
            raise ValueError(f"frame {frame_id}: missing keys {sorted(required - set(graph))}")
        if len(graph["pair"]) != len(graph["rel"]):
            raise ValueError(f"frame {frame_id}: len(pair) != len(rel)")
        if len(graph["obj"]) != len(graph["bbox"]) or len(graph["obj"]) != len(graph["confidence"]):
            raise ValueError(f"frame {frame_id}: node feature lengths disagree")
        for pair in graph["pair"]:
            if len(pair) != 2 or any(not 0 <= int(endpoint) < len(graph["obj"]) for endpoint in pair):
                raise ValueError(f"frame {frame_id}: invalid pair {pair}")


def validate_window_graph(graph: dict) -> None:
    required = {"obj", "pair", "rel", "bbox", "confidence", "frame_idx", "history"}
    if not required.issubset(graph):
        raise ValueError(f"window graph missing keys {sorted(required - set(graph))}")
    node_count = len(graph["obj"])
    if len(graph["pair"]) != len(graph["rel"]):
        raise ValueError("len(pair) != len(rel)")
    if any(len(graph[key]) != node_count for key in ("bbox", "confidence", "frame_idx", "history")):
        raise ValueError("window node feature lengths disagree")
    for pair in graph["pair"]:
        if len(pair) != 2 or any(not 0 <= int(endpoint) < node_count for endpoint in pair):
            raise ValueError(f"invalid window pair {pair}")


def completed(marker_path: Path, output_path: Path, policy: str, frame_count: int) -> bool:
    if not marker_path.is_file() or not output_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        data = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        marker.get("policy") == policy
        and marker.get("output_sha256") == sha256_file(output_path)
        and len(data.get("windows", [])) == len(window_ranges(frame_count, policy))
    )
