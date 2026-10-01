"""Graph-stage contracts independent of model weights."""

import csv
import json

import numpy as np
import pytest

from focusgraph.graphs.c3_utils import exact_count_window_ranges
from focusgraph.graphs.embeddings import build_index, load_windows, prepare, window_triplets
from focusgraph.graphs.inputs import prepare as prepare_inputs


def test_graph_inputs_and_clip_map(tmp_path):
    windows = [{"clip_id": i, "source_start_frame": i * 2,
                "source_end_frame": (i + 1) * 2} for i in range(90)]
    source = {"video_id": "sample", "source_video": "/tmp/sample.mp4",
              "source_sha256": "a" * 64, "fps": 1.0, "frame_count": 180,
              "clip_count": 90, "windows": windows}
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps(source))
    result = prepare_inputs(manifest, tmp_path / "out")
    with open(result["manifest"], newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert row["segment_start_sec"] == "0"
    assert json.loads(row["c2_segments_json"])[0]["frame_count"] == 180
    assert len(json.loads((tmp_path / "out/clip_map.json").read_text())["clips"]) == 90
    windows[4]["source_start_frame"] += 1
    manifest.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="boundary"):
        prepare_inputs(manifest, tmp_path / "bad")


def test_triplet_index_empty_windows_and_stable_order(tmp_path):
    rows = [{"window_id": f"sample:w{i:03d}", "window_index": i,
             "obj": [], "pair": [], "rel": []} for i in range(90)]
    rows[0].update(obj=["person", "cup"], pair=[[0, 1], [0, 1], [1, 0]],
                   rel=["holds", "holds", "near"])
    rows[1].update(obj=["person", "cup"], pair=[[0, 1]], rel=["holds"])
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"segment_id": "sample", "windows": rows}))
    windows, _ = load_windows([path])
    assert window_triplets(windows[0]) == ["person holds cup", "cup near person"]
    texts, indices, offsets = build_index(windows)
    assert texts == ["person holds cup", "cup near person"]
    assert indices.tolist() == [0, 1, 0]
    assert offsets[:4].tolist() == [0, 2, 3, 3]
    metadata = prepare([path], tmp_path / "cache", model_revision=None, index_only=True)
    assert metadata["windows"] == 90
    assert np.load(tmp_path / "cache/window_triplet_offsets.npy").tolist()[-1] == 3


def test_hourvideo_balanced_front_coverage():
    ranges = exact_count_window_ranges(182, 90)
    assert len(ranges) == 90
    assert ranges[0] == (0, 3)
    assert ranges[-1] == (180, 182)
    assert all(ranges[i][1] == ranges[i + 1][0] for i in range(89))
