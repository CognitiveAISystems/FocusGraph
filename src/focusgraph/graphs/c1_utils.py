"""Shared helpers for FocusGraph SG-Ego Stage C1."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


SGEGO_COMMIT = "ecf24c3776b63ad1d9e49272ea090df1d596afdd"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
EXPECTED_FPS = 5.0
EXPECTED_FULL_SEGMENT_FRAMES = 900


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, value: Any, *, indent: int = 2) -> None:
    """Write JSON through a sibling temporary file and atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=indent, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def parse_segment_id(segment_id: str) -> tuple[str, int, int]:
    match = re.fullmatch(r"(.+)_([0-9]+)_([0-9]+)", segment_id)
    if match is None:
        raise ValueError(f"Invalid segment_id: {segment_id}")
    return match.group(1), int(match.group(2)), int(match.group(3))


def percentile(values: list[int], probability: float) -> float | None:
    """Linear percentile without a NumPy dependency."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

