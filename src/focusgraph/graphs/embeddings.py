"""Deterministic per-triplet index and frozen ModernBERT embedding cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


MODEL_ID = "answerdotai/ModernBERT-large"
EMBED_DIM = 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def window_triplets(window: dict) -> list[str]:
    """Match the training source's first-occurrence stable deduplication."""
    objects = window.get("obj") or []
    values = []
    for pair, relation in zip(window.get("pair") or [], window.get("rel") or []):
        if (isinstance(pair, list) and len(pair) == 2 and
                all(type(index) is int and 0 <= index < len(objects) for index in pair)):
            values.append(f"{objects[pair[0]]} {relation} {objects[pair[1]]}")
    return list(dict.fromkeys(values))


def load_windows(graph_paths: list[Path]) -> tuple[list[dict], list[dict]]:
    if not graph_paths:
        raise ValueError("at least one graph file is required")
    windows: list[dict] = []
    sources = []
    video_ids = set()
    window_ids = set()
    for path in sorted(graph_paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        video_id = payload.get("segment_id") or payload.get("sequence_id")
        rows = payload.get("windows")
        if not video_id or video_id in video_ids:
            raise ValueError(f"duplicate or missing video ID: {path}")
        if not isinstance(rows, list) or len(rows) != 90:
            raise ValueError(f"expected 90 windows: {path}")
        for index, row in enumerate(rows):
            if row.get("window_index") != index or not row.get("window_id"):
                raise ValueError(f"window index/ID mismatch: {path}, {index}")
            if row["window_id"] in window_ids:
                raise ValueError(f"duplicate window ID: {row['window_id']}")
            window_ids.add(row["window_id"])
            windows.append(row)
        video_ids.add(video_id)
        sources.append({"video_id": video_id, "graph_file": str(path.resolve()),
                        "sha256": sha256(path), "windows": 90})
    return windows, sources


def build_index(windows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    lookup: dict[str, int] = {}
    texts: list[str] = []
    indices: list[int] = []
    offsets = [0]
    for window in windows:
        for triplet in window_triplets(window):
            if triplet not in lookup:
                lookup[triplet] = len(texts)
                texts.append(triplet)
            indices.append(lookup[triplet])
        offsets.append(len(indices))
    return texts, np.asarray(indices, dtype=np.int32), np.asarray(offsets, dtype=np.int64)


def load_canonical_windows(path: Path) -> tuple[list[dict], list[dict]]:
    """Preserve the frozen corpus row order used by the original embedding builder.

    Reordering otherwise identical triplets changes batch composition and can
    change float16 embeddings. Do not sort these rows or the resulting texts.
    """
    import pyarrow.parquet as pq

    windows = pq.read_table(path, columns=["window_id", "segment_id", "window_index",
                                          "obj", "rel", "pair"]).to_pylist()
    if not windows:
        raise ValueError("canonical window table is empty")
    seen = set()
    segments: dict[str, list[int]] = {}
    for window in windows:
        if not window["window_id"] or window["window_id"] in seen:
            raise ValueError("duplicate or missing canonical window ID")
        seen.add(window["window_id"])
        segments.setdefault(window["segment_id"], []).append(window["window_index"])
    if any(indices != list(range(90)) for indices in segments.values()):
        raise ValueError("each canonical segment must contain windows 0 through 89 in order")
    return windows, [{"canonical_windows_file": str(path.resolve()),
                      "sha256": sha256(path), "windows": len(windows)}]


def prepare(graph_paths: list[Path], output_dir: Path, *, model_revision: str | None,
            device: str = "cpu", batch_size: int = 512, index_only: bool = False,
            dataset_hash: str | None = None,
            canonical_windows: Path | None = None) -> dict:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if not index_only and (not model_revision or not dataset_hash):
        raise ValueError("--model-revision and --dataset-hash are required for training embeddings")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing cache: {output_dir}")
    if canonical_windows is not None:
        if graph_paths:
            raise ValueError("provide graph files or canonical windows, not both")
        windows, sources = load_canonical_windows(canonical_windows)
    else:
        windows, sources = load_windows(graph_paths)
    texts, indices, offsets = build_index(windows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "triplet_texts.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in texts), encoding="utf-8")
    np.save(output_dir / "window_triplet_indices.npy", indices)
    np.save(output_dir / "window_triplet_offsets.npy", offsets)
    (output_dir / "window_ids.txt").write_text(
        "\n".join(row["window_id"] for row in windows) + "\n", encoding="utf-8")
    metadata = {"schema_version": "focusgraph.triplet-embeddings.v1",
                "sources": sources, "text_model": MODEL_ID, "model_revision": model_revision,
                "dataset_hash": dataset_hash,
                "max_tokens_per_triplet": 64, "normalized": True,
                "deduplication": "stable exact string deduplication within each window",
                "windows": len(windows), "triplet_instances": len(indices),
                "unique_triplet_texts": len(texts), "embedding_shape": [len(texts), EMBED_DIM],
                "embedding_dtype": "float16", "index_only": index_only,
                "batch_size": batch_size,
                "window_order": "canonical parquet row order" if canonical_windows is not None
                                else "sorted graph paths, then stored window order",
                "window_ids_sha256": sha256(output_dir / "window_ids.txt"),
                "triplet_texts_sha256": sha256(output_dir / "triplet_texts.jsonl")}
    if not index_only:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_ID, revision=model_revision, device=device)
        model.max_seq_length = 64
        if device.startswith("cuda"):
            model.half()
        import platform
        import torch
        import transformers
        import sentence_transformers

        metadata["environment"] = {
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "device": device, "compute_dtype": str(next(model.parameters()).dtype),
            "attention_implementation": getattr(model[0].auto_model.config, "_attn_implementation", None),
        }
        vectors = np.lib.format.open_memmap(output_dir / "triplet_embeddings.npy",
                                             mode="w+", dtype=np.float16,
                                             shape=(len(texts), EMBED_DIM))
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch = model.encode(texts[start:end], batch_size=batch_size,
                                 convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float16)
            if batch.shape != (end - start, EMBED_DIM) or not np.isfinite(batch).all():
                raise ValueError("ModernBERT returned an invalid embedding batch")
            vectors[start:end] = batch
        del vectors
        metadata["embedding_sha256"] = sha256(output_dir / "triplet_embeddings.npy")
    (output_dir / "embedding_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata
