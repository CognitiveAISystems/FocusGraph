"""Run PSFR on one continuous video without writing a feature cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from focusgraph.selector.retrieval import candidate_frames, frame_times, selected_clips
from .pipeline import compute_scores_from_video
from .selection_psfr import select


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(video: Path, scores_90: list[float], *, factor: float = 0.3,
        budget: int = 8, fps: float | None = None) -> dict:
    clips = selected_clips(scores_90, factor)
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    if not clips or budget == 0:
        return {"selected_clip_ids": clips, "candidate_frame_indices": [],
                "selected_frame_indices": [], "timestamps_seconds": [],
                "video_sha256": sha256(video)}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    detected_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    source_fps = fps if fps is not None else detected_fps
    features = compute_scores_from_video(video)
    raw = np.asarray(features["scores"], dtype=np.float32)
    hist = np.asarray(features["hsv_hists"], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 6 or hist.shape != (len(raw), 432):
        raise ValueError("PSFR extractor returned an unexpected feature schema")
    if not np.isfinite(raw).all() or not np.isfinite(hist).all():
        raise ValueError("PSFR extractor returned nonfinite features")
    candidates = candidate_frames(clips, len(raw))
    # Use first-frame low retention as the fifth selector input.
    frames = select(raw[:, :5], hist, candidates, max_frames=budget) if candidates else []
    if frames != sorted(set(frames)) or len(frames) > budget or not set(frames) <= set(candidates):
        raise ValueError("PSFR selector violated its candidate or budget constraints")
    return {"selected_clip_ids": clips, "candidate_frame_indices": candidates,
            "selected_frame_indices": frames, "timestamps_seconds": frame_times(frames, source_fps),
            "fps": source_fps, "frame_count": len(raw), "video_sha256": sha256(video),
            "feature_order": ["corner", "center_corner", "edge", "entropy",
                              "low_retention_first", "low_retention_previous"],
            "selector_input_columns": [0, 1, 2, 3, 4], "factor": factor, "budget": budget}


def run_hourvideo(video: Path, graph: Path, scores_90: list[float], *,
                  factor: float = 0.3, budget: int = 8,
                  predictive_cutoff_sec: float | None = None) -> dict:
    """Reproduce HourVideo's 0.5 FPS window mapping and empty-retrieval fallback."""
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    description = json.loads(graph.read_text(encoding="utf-8"))
    windows = description["windows"]
    if len(windows) != 90 or float(description["fps"]) != 0.5:
        raise ValueError("HourVideo graph must contain 90 windows at 0.5 FPS")
    clips = selected_clips(scores_90, factor)
    features = compute_scores_from_video(video)
    raw = np.asarray(features["scores"], dtype=np.float32)
    hist = np.asarray(features["hsv_hists"], dtype=np.float32)
    if len(raw) != description["frame_count"] or raw.shape[1:] != (6,) or hist.shape != (len(raw), 432):
        raise ValueError("video and graph frame counts or PSFR feature schema disagree")
    if not np.isfinite(raw).all() or not np.isfinite(hist).all():
        raise ValueError("nonfinite PSFR features")
    candidates = sorted({i for clip in clips for i in range(
        int(windows[clip]["original_source_start_frame"]),
        int(windows[clip]["original_source_end_frame"]))})
    fallback = not candidates
    if fallback:
        candidates = list(range(len(raw)))
    if candidates and (candidates[0] < 0 or candidates[-1] >= len(raw)):
        raise ValueError("graph window frame range escapes source video")
    selected = []
    if candidates and budget:
        local = select(raw[candidates][:, [0, 1, 2, 3, 4]], hist[candidates],
                       list(range(len(candidates))), max_frames=budget)
        selected = [candidates[i] for i in local]
    if selected != sorted(set(selected)) or len(selected) > budget or not set(selected) <= set(candidates):
        raise ValueError("PSFR selector violated candidate or budget constraints")
    if predictive_cutoff_sec is None:
        qa_frames = selected
    else:
        if not np.isfinite(predictive_cutoff_sec) or predictive_cutoff_sec < 0:
            raise ValueError("invalid predictive cutoff")
        qa_frames = [i for i in selected if i / 0.5 <= predictive_cutoff_sec]
    return {"selected_clip_ids": clips, "candidate_frame_indices": candidates,
            "fallback_full_video": fallback, "selected_frame_indices": selected,
            "qa_frame_indices": qa_frames,
            "timestamps_seconds": frame_times(selected, 0.5),
            "frame_count": len(raw), "fps": 0.5, "video_sha256": sha256(video),
            "graph_sha256": sha256(graph), "selector_input_columns": [0, 1, 2, 3, 4],
            "factor": factor, "budget": budget}
