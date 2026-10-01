"""Turn a checked source-video manifest into SG-Ego stage input records."""

from __future__ import annotations

import csv
import json
from pathlib import Path


FIELDS = ("segment_id", "video_path", "frame_count", "fps", "segment_start_sec",
          "source_frame_start", "source_frame_end", "source_frame_count",
          "media_sha256", "clip_map_path", "c2_segments_json")


def prepare(manifest_path: Path, output_dir: Path) -> dict:
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    windows = source.get("windows")
    if source.get("clip_count") != 90 or not isinstance(windows, list) or len(windows) != 90:
        raise ValueError("expected a verified 90-window video manifest")
    frame_count = source["frame_count"]
    if frame_count < 90:
        raise ValueError("every clip must contain at least one source frame")
    cursor = 0
    clips = []
    for index, window in enumerate(windows):
        start, end = window["source_start_frame"], window["source_end_frame"]
        if window["clip_id"] != index or start != cursor or end <= start:
            raise ValueError(f"invalid clip boundary at {index}")
        clips.append({"clip_index": index, "local_start_frame": start,
                      "local_end_frame": end, "source_start_sec": start / source["fps"],
                      "source_end_sec": end / source["fps"]})
        cursor = end
    if cursor != frame_count:
        raise ValueError("clip boundaries do not cover the video")
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_map_path = output_dir / "clip_map.json"
    clip_map = {"clip_count": 90, "frame_count": frame_count, "clips": clips}
    clip_map_path.write_text(json.dumps(clip_map, indent=2) + "\n", encoding="utf-8")
    row = {"segment_id": source["video_id"], "video_path": source["source_video"],
           "frame_count": frame_count, "fps": source["fps"], "segment_start_sec": "0",
           "source_frame_start": 0, "source_frame_end": frame_count,
           "source_frame_count": frame_count, "media_sha256": source["source_sha256"],
           "clip_map_path": str(clip_map_path.resolve()),
           "c2_segments_json": json.dumps([{"segment_id": source["video_id"],
                                              "source_frame_start": 0,
                                              "source_frame_end": frame_count,
                                              "frame_count": frame_count}])}
    tsv_path = output_dir / "segments.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    return {"manifest": str(tsv_path), "clip_map": str(clip_map_path),
            "video_id": source["video_id"], "frames": frame_count}
