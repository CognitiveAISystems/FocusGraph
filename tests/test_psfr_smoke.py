from pathlib import Path

import cv2
import numpy as np

from focusgraph.psfr.run import run


def test_psfr_video_candidate_budget(tmp_path: Path):
    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    assert writer.isOpened()
    for index in range(12):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.rectangle(image, (index, 10), (index + 16, 32), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    scores = [0.0] * 90
    scores[40] = 1.0
    scores[41] = 0.8
    result = run(video, scores, budget=2)
    assert result["frame_count"] == 12
    assert len(result["selected_frame_indices"]) <= 2
    assert set(result["selected_frame_indices"]) <= set(result["candidate_frame_indices"])
    assert result["selected_frame_indices"] == sorted(set(result["selected_frame_indices"]))
