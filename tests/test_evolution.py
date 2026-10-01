"""Exercise the ported evaluators through their public CLI and original schemas."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openevolve")

from focusgraph.psfr.evolution import latest_checkpoint, paths


def run_cli(*args):
    env = os.environ.copy()
    env.pop("DEEPSEEK_API_KEY", None)
    return subprocess.run([sys.executable, "-m", "focusgraph.psfr.evolution", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=30)


@pytest.fixture
def inputs(tmp_path):
    scores = np.zeros((20, 6), dtype=np.float32)
    hists = np.zeros((20, 432), dtype=np.float32)
    fd_old = tmp_path / "scores_old.npz"
    np.savez(fd_old, scores=scores[None], hsv_hists=hists[None],
             lengths=np.array([20]), schema=np.array("synthetic-six-channel"))
    fd = tmp_path / "fd.npz"
    np.savez(fd, scores={"ep_1": scores}, hsv_hists={"ep_1": hists})
    gens = tmp_path / "gens.npz"
    np.savez(gens, scores={"v1": scores}, hsv_hists={"v1": hists})
    segments = tmp_path / "model_outputs.json"
    segments.write_text(json.dumps([[0, list(range(20))], [0, [-1]]]))
    fd_gt = tmp_path / "fd_gt.json"
    fd_gt.write_text(json.dumps([[[0], [19]], [[-1]]]))
    gens_gt = tmp_path / "gens_gt.json"
    gens_gt.write_text(json.dumps([{"video_id": "v1", "frames_indices": [0, 19],
                                    "gpt_scores": [5, 3]}]))
    return {"fd_old": fd_old, "fd": fd, "gens": gens,
            "segments": segments, "fd_gt": fd_gt, "gens_gt": gens_gt}


@pytest.mark.parametrize("variant", ["findingdory", "gens", "combined"])
def test_original_evaluators_and_preflight(tmp_path, inputs, variant):
    flags = []
    if variant in ("findingdory", "combined"):
        flags += ["--fd-scores", inputs["fd_old" if variant == "findingdory" else "fd"],
                  "--fd-segments", inputs["segments"], "--fd-gt", inputs["fd_gt"]]
    if variant in ("gens", "combined"):
        flags += ["--gens-scores", inputs["gens"], "--gens-gt", inputs["gens_gt"]]
    output = tmp_path / "result.json"
    result = run_cli("evaluate", "--variant", variant, *flags, "--output", output)
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads(output.read_text())["metrics"]
    assert "error" not in metrics
    if variant == "findingdory":
        assert metrics["average_gt_fbeta_score"] == 1 / 20
        assert 0.95 / 20 <= metrics["combined_score"] <= 1 / 20
    elif variant == "gens":
        assert metrics["average_gt_weighted_intersection_score_single"] == 0.4
        assert 0.38 <= metrics["combined_score"] <= 0.4
    else:
        assert metrics["findingdory-average_inclusion_score"] == 1
        assert metrics["gens-average_inclusion_score"] == 1
    result = run_cli("search", "--variant", variant, *flags, "--output-dir",
                     tmp_path / "search", "--check-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "search").exists()


def test_original_runner_rejects_invalid_indices(tmp_path, inputs):
    program = tmp_path / "invalid.py"
    program.write_text("def select(scores, hsv_hists, allowed_indices, max_frames=16):\n    return [999]\n")
    output = tmp_path / "error.json"
    result = run_cli("evaluate", "--variant", "findingdory", "--program", program,
                     "--fd-scores", inputs["fd_old"], "--fd-segments", inputs["segments"],
                     "--fd-gt", inputs["fd_gt"], "--output", output)
    assert result.returncode != 0
    metrics = json.loads(output.read_text())["metrics"]
    assert "error" in metrics
    assert metrics["combined_score"] == 0


def test_resume_selects_largest_checkpoint_number(tmp_path):
    assert latest_checkpoint(tmp_path) is None
    for name in ("checkpoint_2", "checkpoint_10", "checkpoint_bad"):
        (tmp_path / name).mkdir()
    assert Path(latest_checkpoint(tmp_path)).name == "checkpoint_10"
    for variant in ("findingdory", "gens", "combined"):
        assert all(Path(path).is_file() for path in paths(variant).values())
