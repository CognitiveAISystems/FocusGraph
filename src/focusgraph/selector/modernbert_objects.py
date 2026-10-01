"""Per-object ModernBERT cache and caption checkpoint provenance for QA."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .train_triplet_sequence_selector import EMBED_DIM, TEXT_MODEL, MODEL_ID, MODEL_REVISION
else:
    from train_triplet_sequence_selector import EMBED_DIM, TEXT_MODEL, MODEL_ID, MODEL_REVISION

FILES = {
    "vectors": "object_embeddings.npy",
    "indices": "window_object_indices.npy",
    "offsets": "window_object_offsets.npy",
    "window_ids": "window_ids.txt",
    "texts": "object_texts.json",
    "metadata": "metadata.json",
}


def object_names(window: dict[str, Any]) -> list[str]:
    """Exact name deduplication in first-occurrence order, including isolated nodes."""
    return list(dict.fromkeys(window.get("obj") or []))


def build_object_index(windows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts, indices, offsets = [], [], [0]
    lookup = {}
    for window in windows:
        for name in object_names(window):
            if name not in lookup:
                lookup[name] = len(texts)
                texts.append(name)
            indices.append(lookup[name])
        offsets.append(len(indices))
    return texts, np.asarray(indices, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def cache_metadata(dataset_hash: str, max_tokens: int) -> dict[str, Any]:
    return {
        "schema": "focusgraph.modernbert-objects-cache.v1",
        "representation": "objects",
        "dataset_hash": dataset_hash,
        "text_model": TEXT_MODEL,
        "modernbert_max_tokens": max_tokens,
        "embedding_dim": EMBED_DIM,
        "dtype": "float16",
        "normalized": True,
        "pooling": "attention-mask mean, L2 normalized",
        "input_text": "each stable-deduplicated name from window obj encoded separately",
        "empty_window": "zero object tokens; QA window markers remain",
    }


class FrozenObjectCache:
    def __init__(self, root: Path, expected_dataset_hash: str,
                 modernbert_max_tokens: int = 256) -> None:
        paths = {key: root / value for key, value in FILES.items()}
        for path in paths.values():
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"missing object cache file: {path}")
        metadata = json.loads(paths["metadata"].read_text())
        expected = cache_metadata(expected_dataset_hash, modernbert_max_tokens)
        mismatches = {k: (metadata.get(k), v) for k, v in expected.items() if metadata.get(k) != v}
        if mismatches:
            raise ValueError(f"ModernBERT object cache provenance mismatch: {mismatches}")
        self.vectors = np.load(paths["vectors"], mmap_mode="r")
        self.indices = np.load(paths["indices"], mmap_mode="r")
        self.offsets = np.load(paths["offsets"], mmap_mode="r")
        self.texts = json.loads(paths["texts"].read_text())
        ids = paths["window_ids"].read_text().splitlines()
        self.window_index = {window_id: i for i, window_id in enumerate(ids)}
        if len(self.window_index) != len(ids) or metadata.get("windows") != len(ids):
            raise ValueError("object cache window IDs/count mismatch")
        if (self.vectors.shape != (len(self.texts), EMBED_DIM) or self.vectors.dtype != np.float16
                or len(set(self.texts)) != len(self.texts)
                or metadata.get("unique_objects") != len(self.texts)):
            raise ValueError("object cache vectors/texts mismatch")
        if (self.indices.ndim != 1 or self.indices.dtype != np.int64
                or self.offsets.dtype != np.int64 or self.offsets.shape != (len(ids) + 1,)
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.indices)
                or np.any(np.diff(self.offsets) < 0)
                or np.any(self.indices < 0) or np.any(self.indices >= len(self.texts))):
            raise ValueError("invalid object cache indices/offsets")

    def window(self, window_id: str) -> np.ndarray:
        i = self.window_index[window_id]
        return np.asarray(self.vectors[self.indices[self.offsets[i]:self.offsets[i + 1]]], dtype=np.float16)

    def window_count(self, window_id: str) -> int:
        i = self.window_index[window_id]
        return int(self.offsets[i + 1] - self.offsets[i])


def validate_object_projector(checkpoint: Path, dataset_hash: str, max_tokens: int) -> dict[str, Any]:
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(f"object caption projector missing: {checkpoint}")
    config = json.loads((checkpoint.parent / "projector_config.json").read_text())
    metrics = json.loads((checkpoint.parent / "train_metrics.json").read_text())
    expected_config = {
        "representation": "objects", "input_model": TEXT_MODEL,
        "input_pooling": "attention-mask mean, L2 normalized",
        "input_text": "each stable-deduplicated name from window obj encoded separately",
        "output": "one Qwen soft token per unique object, in first-occurrence order",
    }
    expected_metrics = {
        "representation": "objects", "dataset_hash": dataset_hash,
        "modernbert_max_tokens": max_tokens, "model": MODEL_ID,
        "revision": MODEL_REVISION, "text_model": TEXT_MODEL,
        "qwen_frozen": True, "text_model_frozen": True,
    }
    for name, actual, expected in (("config", config, expected_config), ("metrics", metrics, expected_metrics)):
        mismatches = {k: (actual.get(k), v) for k, v in expected.items() if actual.get(k) != v}
        if mismatches:
            raise ValueError(f"object caption checkpoint {name} mismatch: {mismatches}")
    if metrics.get("optimizer_steps", 0) <= 0:
        raise ValueError("object caption checkpoint has no completed optimizer steps")
    return metrics
