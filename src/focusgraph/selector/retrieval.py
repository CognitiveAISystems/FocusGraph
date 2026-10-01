"""Paper's strict relative clip threshold and source-frame interval mapping."""

from __future__ import annotations

import numpy as np


def selected_clips(scores: list[float], factor: float = 0.3) -> list[int]:
    """Select clips strictly above ``factor * max(scores)``.

    An absent tag pair is represented by an empty list and selects nothing.
    Zero-valued scores select nothing because the comparison is strict.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return []
    if values.shape != (90,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("clip scores must contain 90 finite nonnegative values")
    if not 0 <= factor <= 1:
        raise ValueError("relative threshold must be between zero and one")
    return np.flatnonzero(values > factor * float(values.max())).astype(int).tolist()


def candidate_frames(clips: list[int], frame_count: int, clip_count: int = 90) -> list[int]:
    """Map each clip onto half-open source-frame ranges using integer boundaries."""
    if frame_count < 0 or clip_count <= 0:
        raise ValueError("invalid frame or clip count")
    if clips != sorted(set(clips)) or any(i < 0 or i >= clip_count for i in clips):
        raise ValueError("clip indices must be unique, sorted and in range")
    return [frame for clip in clips
            for frame in range(clip * frame_count // clip_count,
                               (clip + 1) * frame_count // clip_count)]


def frame_times(indices: list[int], fps: float) -> list[float]:
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    return [index / fps for index in indices]
