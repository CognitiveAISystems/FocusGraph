import numpy as np


def select(scores: np.array, hsv_hists: np.ndarray, allowed_indices: list[int], max_frames: int = 16) -> list[int]:
    frames_count = int(scores.shape[0])
    if frames_count <= 0 or max_frames <= 0:
        return []

    if len(allowed_indices) <= max_frames:
        return allowed_indices

    uniform_idx = np.linspace(0, len(allowed_indices) - 1, max_frames, dtype=int)
    uniform_frame_indices = [allowed_indices[i] for i in uniform_idx]

    return uniform_frame_indices