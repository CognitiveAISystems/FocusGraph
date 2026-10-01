"""Deterministic 90-window source-video manifest and split checks."""

from __future__ import annotations

from pathlib import Path

import cv2

from focusgraph.psfr.run import sha256


def video_manifest(video: Path, *, video_id: str, split: str,
                   clip_count: int = 90, expected_fps: float | None = None,
                   window_policy: str = "floor") -> dict:
    if not video.is_file():
        raise FileNotFoundError(video)
    if not video_id or not split or clip_count <= 0:
        raise ValueError("video_id, split and positive clip_count are required")
    if window_policy not in {"floor", "balanced_front"}:
        raise ValueError("window_policy must be floor or balanced_front")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot decode {video}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"invalid FPS or frame count in {video}")
        if expected_fps is not None and abs(fps - expected_fps) > 1e-4:
            raise ValueError(f"FPS mismatch: expected {expected_fps}, found {fps}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(f"last frame failed to decode in {video}")
    finally:
        capture.release()
    windows = []
    width, remainder = divmod(frame_count, clip_count)
    cursor = 0
    for index in range(clip_count):
        if window_policy == "floor":
            start = index * frame_count // clip_count
            end = (index + 1) * frame_count // clip_count
        else:
            start = cursor
            end = start + width + (1 if index < remainder else 0)
            cursor = end
        windows.append({"clip_id": index, "source_start_frame": start,
                        "source_end_frame": end, "start_sec": start / fps,
                        "end_sec": end / fps, "empty": start == end})
    return {"schema_version": "focusgraph.video-manifest.v1", "video_id": video_id,
            "split": split, "source_video": str(video.resolve()), "source_sha256": sha256(video),
            "fps": fps, "frame_count": frame_count, "duration_sec": frame_count / fps,
            "clip_count": clip_count, "window_policy": window_policy, "windows": windows}


def check_split_integrity(manifests: list[dict]) -> dict:
    by_id: dict[str, str] = {}
    duplicate = []
    leakage = []
    for item in manifests:
        video_id = item["video_id"]
        split = item["split"]
        if video_id in by_id:
            (duplicate if by_id[video_id] == split else leakage).append(video_id)
        by_id[video_id] = split
    return {"videos": len(by_id), "duplicate_ids": sorted(set(duplicate)),
            "cross_split_ids": sorted(set(leakage)),
            "valid": not duplicate and not leakage}
