#!/usr/bin/env python3
"""Zero-shot FindingDory retrieval evaluation for a FocusGraph GeLM checkpoint.

Each FindingDory episode is represented by the 90 chronological FD90 SG-Ego
windows. The checkpoint generates a tagged response, its GroundingHEAD produces
saliency and query/window-similarity scores, and thresholded windows are mapped
back to the original 1 FPS frame indices before comparison with FindingDory's
``answer`` field.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from .evaluate_focusgraph_gelm_combined import (
    generated_grounding, generate_answer, load_checkpoint, strip_time_tags, to_device,
)
from .train_focusgraph_gelm import EMBED_DIM, MODEL_MAX_LENGTH, TEXT_MODEL, WINDOWS
from .modernbert_objects import object_names
from .train_triplet_sequence_selector import window_triplets


EXPECTED_VALIDATION_ROWS = 5_870
EXPECTED_EPISODES = 100
ANNOTATION_SHA256 = "5ba6ea653fecf33131b1f5f06b352356b38eff5a5780ab2dce02c8dba27a499e"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_annotations(path: Path, split: str = "validation") -> list[dict[str, Any]]:
    if split == "validation" and sha256_file(path) != ANNOTATION_SHA256:
        raise ValueError(f"unexpected FindingDory validation parquet hash: {path}")
    rows = pq.read_table(path).to_pylist()
    if split == "validation" and len(rows) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"expected {EXPECTED_VALIDATION_ROWS} validation rows, got {len(rows)}")
    if not rows:
        raise ValueError("FindingDory annotations are empty")
    episodes = {row["ep_id"] for row in rows}
    if split == "validation" and len(episodes) != EXPECTED_EPISODES:
        raise ValueError(f"expected {EXPECTED_EPISODES} validation episodes, got {len(episodes)}")
    valid_rows = []
    for ordinal, row in enumerate(rows):
        try:
            answer = ast.literal_eval(row["answer"])
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"row {ordinal} has invalid answer: {row['answer']!r}") from error
        if not (isinstance(answer, list) and answer
                and all(isinstance(group, list) and group for group in answer)
                and all(isinstance(index, int) and index >= -1 for group in answer for index in group)):
            raise ValueError(f"row {ordinal} has unsupported answer structure")
        flat = [index for group in answer for index in group]
        if split == "train" and -1 in flat and flat != [-1]:
            # The public training split contains mixed-sentinel rows with no
            # unambiguous grounding target. Preserve original ordinals.
            continue
        if -1 in flat and flat != [-1]:
            raise ValueError(f"row {ordinal} mixes the -1 sentinel with frame indices")
        row["answer_groups"] = [sorted(set(group)) for group in answer]
        row["ordinal"] = ordinal
        row["sample_id"] = f"{row['ep_id']}:{ordinal:05d}:{row['task_id']}"
        valid_rows.append(row)
    return valid_rows


def load_episode_graph(path: Path) -> tuple[list[dict[str, Any]], list[list[str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    windows = payload.get("windows")
    if not isinstance(windows, list) or len(windows) != WINDOWS:
        raise ValueError(f"{path}: expected {WINDOWS} windows")
    if [window.get("window_index") for window in windows] != list(range(WINDOWS)):
        raise ValueError(f"{path}: non-contiguous window indices")
    texts = [window_triplets(window) for window in windows]
    return windows, texts


def window_feature_texts(window: dict[str, Any], graph_input: str) -> list[str]:
    """Match the exact token unit used to train each ICRA ablation row."""
    if graph_input in {"modernbert", "modernbert_random"}:
        return window_triplets(window)
    if graph_input == "modernbert_full_graph":
        return ["; ".join(window_triplets(window)) or "<empty>"]
    if graph_input == "modernbert_objects":
        return object_names(window)
    raise ValueError(f"unsupported graph input: {graph_input}")


def prepare_embedding_cache(graph_dir: Path, cache_dir: Path, episode_ids: list[str],
                            device: str, batch_size: int, graph_input: str,
                            modernbert_max_tokens: int,
                            model_revision: str) -> dict[str, Any]:
    """Encode FindingDory graph units and persist per-episode float16 arrays."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    graphs: dict[str, tuple[list[dict[str, Any]], list[list[str]]]] = {}
    graph_hashes: dict[str, str] = {}
    unique: dict[str, int] = {}
    for episode_id in episode_ids:
        path = graph_dir / f"{episode_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing FD90 graph: {path}")
        windows, _ = load_episode_graph(path)
        text_windows = [window_feature_texts(window, graph_input) for window in windows]
        graphs[episode_id] = (windows, text_windows)
        graph_hashes[episode_id] = sha256_file(path)
        for texts in graphs[episode_id][1]:
            for value in texts:
                unique.setdefault(value, len(unique))

    metadata_path = cache_dir / "metadata.json"
    max_tokens = (
        64 if graph_input in {"modernbert", "modernbert_random"}
        else modernbert_max_tokens
    )
    expected = {
        "schema_version": "focusgraph.findingdory-modernbert-cache.v2",
        "graph_input": graph_input,
        "text_model": TEXT_MODEL,
        "model_revision": model_revision,
        "normalized": True,
        "dtype": "float16",
        "embedding_dim": EMBED_DIM,
        "modernbert_max_tokens": max_tokens,
        "graph_hashes": graph_hashes,
    }
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        files_exist = all((cache_dir / f"{episode_id}.npz").is_file()
                          for episode_id in episode_ids)
        if all(existing.get(key) == value for key, value in expected.items()) and files_exist:
            return existing

    values = list(unique)
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=model_revision, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        TEXT_MODEL, revision=model_revision, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()
    encoder.requires_grad_(False)
    chunks: list[np.ndarray] = []
    for start in range(0, len(values), batch_size):
        batch_values = values[start:start + batch_size]
        tokens = tokenizer(
            batch_values,
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = encoder(**tokens, return_dict=True).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
        chunks.append(pooled.cpu().numpy().astype(np.float16))
        print(f"embedded={min(start + batch_size, len(values))}/{len(values)}", flush=True)
    encoded = np.concatenate(chunks, axis=0)
    del encoder, tokenizer, chunks
    torch.cuda.empty_cache()
    if encoded.shape != (len(values), EMBED_DIM):
        raise ValueError(f"unexpected ModernBERT output shape: {encoded.shape}")

    for episode_id in episode_ids:
        _, text_windows = graphs[episode_id]
        counts = np.asarray([len(items) for items in text_windows], dtype=np.int64)
        indices = [unique[value] for items in text_windows for value in items]
        features = (encoded[np.asarray(indices, dtype=np.int64)] if indices
                    else np.empty((0, EMBED_DIM), dtype=np.float16))
        temporary = cache_dir / f"{episode_id}.tmp.npz"
        np.savez(temporary, features=features, counts=counts)
        temporary.replace(cache_dir / f"{episode_id}.npz")

    metadata = {
        **expected,
        "unique_feature_texts": len(values),
        "feature_instances": sum(sum(map(len, item[1])) for item in graphs.values()),
    }
    atomic_json(metadata_path, metadata)
    return metadata


def make_batch(tokenizer: Any, question: str, graph_cache: Path,
               model_max_length: int = MODEL_MAX_LENGTH,
               trim_to_fit: bool = False, reserve_tokens: int = 0) -> dict[str, Any]:
    cached = np.load(graph_cache)
    features = cached["features"]
    counts = cached["counts"]
    if features.dtype != np.float16 or features.ndim != 2 or features.shape[1] != EMBED_DIM:
        raise ValueError(f"invalid feature cache: {graph_cache}")
    if counts.shape != (WINDOWS,) or int(counts.sum()) != len(features):
        raise ValueError(f"invalid window counts: {graph_cache}")

    prefix_text = (
        "Answer the question using the chronological FocusGraph window graphs. "
        "The 90 windows partition the complete episode in chronological order.\n"
        "Question: " + question + "\nGraphs:\n"
    )
    suffix_text = (
        "\nIdentify the relevant past event or events and wrap every grounded phrase "
        "in matching <T1>...</T1> through <T5>...</T5> tags.\nAnswer:"
    )
    prefix = tokenizer(prefix_text, add_special_tokens=True)["input_ids"]
    suffix = tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    original_counts = counts.copy()
    cap = None
    overhead = len(prefix) + len(suffix) + 1 + 2 * WINDOWS
    if trim_to_fit:
        from .hourvideo_triplet_budget import capped_counts
        retained, cap = capped_counts(counts.tolist(), model_max_length - overhead - reserve_tokens)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        features = np.concatenate([features[offsets[i]:offsets[i] + count]
                                   for i, count in enumerate(retained)], axis=0)
        counts = np.asarray(retained, dtype=np.int64)
    full_length = overhead + len(features) + reserve_tokens
    if full_length > model_max_length:
        raise ValueError(
            f"question requires {full_length} tokens, exceeding model_max_length={model_max_length}"
        )
    return {
        "triplet_budget": {"original_counts": original_counts.tolist(),
                           "retained_counts": counts.tolist(), "per_window_cap": cap,
                           "dropped_triplets": int(original_counts.sum() - counts.sum()),
                           "tokens_including_reserve": full_length, "reserve_tokens": reserve_tokens},
        "prefix_ids": torch.tensor([prefix], dtype=torch.long),
        "prefix_lengths": torch.tensor([len(prefix)], dtype=torch.long),
        "suffix_ids": torch.tensor([suffix], dtype=torch.long),
        "suffix_lengths": torch.tensor([len(suffix)], dtype=torch.long),
        "answer_ids": torch.tensor([[eos]], dtype=torch.long),
        "answer_lengths": torch.tensor([1], dtype=torch.long),
        "graph_features": torch.from_numpy(features.copy()).unsqueeze(0),
        "graph_lengths": torch.tensor([len(features)], dtype=torch.long),
        "window_triplet_counts": torch.from_numpy(counts.copy()).unsqueeze(0),
    }


def scores_to_window_indices(scores: list[float], factor: float) -> list[int]:
    """Apply the checkpoint's score threshold without a two-second gap heuristic."""
    values = np.asarray(scores, dtype=np.float32)
    if values.size == 0:
        return []
    if values.shape != (WINDOWS,) or not np.isfinite(values).all():
        raise ValueError(f"expected {WINDOWS} finite window scores")
    return np.flatnonzero(values > factor * float(values.max())).astype(int).tolist()


def windows_to_original_frames(windows: list[dict[str, Any]], indices: list[int]) -> list[int]:
    result: set[int] = set()
    for index in indices:
        window = windows[index]
        start = window.get("original_source_start_frame")
        end = window.get("original_source_end_frame")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end):
            raise ValueError(f"window {index} lacks a valid original source frame range")
        result.update(range(start, end))
    return sorted(result)


def retrieval_metrics(prediction: list[int], groups: list[list[int]]) -> dict[str, float | int]:
    predicted = set(prediction)
    target = {index for group in groups for index in group}
    intersection = len(predicted & target)
    union = len(predicted | target)
    per_group = []
    for group in groups:
        group_set = set(group)
        overlap = len(predicted & group_set)
        precision = overlap / max(1, len(predicted))
        recall = overlap / len(group_set) if group_set else 0.0
        denominator = 2.0 * precision + recall
        per_group.append({
            "intersection": precision,
            "inclusion": float(overlap > 0),
            "f_sqrt2": (3.0 * precision * recall / denominator) if denominator else 0.0,
        })
    return {
        "overlap": int(intersection > 0),
        "intersection_frames": intersection,
        "iou": intersection / union if union else 0.0,
        "precision": intersection / len(predicted) if predicted else 0.0,
        "recall": intersection / len(target) if target else 0.0,
        "group_recall": (
            sum(bool(predicted & set(group)) for group in groups) / len(groups) if groups else 0.0
        ),
        "oracle_intersection": min((item["intersection"] for item in per_group), default=0.0),
        "oracle_inclusion": min((item["inclusion"] for item in per_group), default=0.0),
        "oracle_f_sqrt2": min((item["f_sqrt2"] for item in per_group), default=0.0),
    }


def aggregate(rows: list[dict[str, Any]], method: str) -> dict[str, float | int]:
    metrics = [row[method + "_metrics"] for row in rows]
    keys = (
        "overlap", "iou", "precision", "recall", "group_recall",
        "oracle_intersection", "oracle_inclusion", "oracle_f_sqrt2",
    )
    return {"examples": len(rows), **{
        key: float(np.mean([item[key] for item in metrics])) if metrics else 0.0
        for key in keys
    }}


def category_breakdown(rows: list[dict[str, Any]], method: str, key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return {name: aggregate(values, method) for name, values in sorted(grouped.items())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--embedding-cache", type=Path, required=True)
    parser.add_argument("--modernbert-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument(
        "--graph-input",
        choices=("modernbert", "modernbert_random", "modernbert_full_graph", "modernbert_objects"),
        default="modernbert",
    )
    parser.add_argument("--similarity-factor", type=float, default=0.3)
    parser.add_argument("--modernbert-max-tokens", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--episode-ids",
        nargs="*",
        default=[],
        help="Optional exact episode subset, for example ep_2 ep_5 ep_6 ep_9.",
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if not 0.0 <= args.similarity_factor <= 1.0:
        parser.error("--similarity-factor must be in [0, 1]")
    if args.modernbert_max_tokens <= 0:
        parser.error("--modernbert-max-tokens must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rows = load_annotations(args.annotations, args.split)
    if args.episode_ids:
        requested = set(args.episode_ids)
        available = {row["ep_id"] for row in rows}
        missing = sorted(requested - available)
        if missing:
            raise ValueError(f"unknown episode ids: {missing}")
        rows = [row for row in rows if row["ep_id"] in requested]
    if args.max_samples:
        if args.max_samples < 0 or args.max_samples > len(rows):
            raise ValueError("invalid max-samples")
        rows = rows[:args.max_samples]
    episode_ids = sorted({row["ep_id"] for row in rows}, key=lambda value: int(value[3:]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache_metadata = prepare_embedding_cache(
        args.graph_dir, args.embedding_cache, episode_ids, "cuda:0", args.embedding_batch_size,
        args.graph_input, args.modernbert_max_tokens, args.modernbert_revision,
    )
    torch.cuda.empty_cache()
    model, tokenizer = load_checkpoint(args.checkpoint, torch.device("cuda:0"))
    tokenizer.model_max_length = MODEL_MAX_LENGTH
    graph_windows = {
        episode_id: load_episode_graph(args.graph_dir / f"{episode_id}.json")[0]
        for episode_id in episode_ids
    }

    predictions_path = args.output_dir / "predictions.jsonl"
    predictions_path.write_text("", encoding="utf-8")
    results: list[dict[str, Any]] = []
    result_dir = args.output_dir / "results"
    if args.resume:
        result_dir.mkdir(exist_ok=True)
    started = time.time()
    for ordinal, annotation in enumerate(rows, 1):
        episode_id = annotation["ep_id"]
        result_path = result_dir / f"{annotation['ordinal']:05d}.json"
        if args.resume and result_path.is_file():
            result = json.loads(result_path.read_text())
            if (result["sample_id"] != annotation["sample_id"]
                    or result["question"] != annotation["question"]
                    or result["reference_frame_groups"] != annotation["answer_groups"]):
                raise ValueError(f"resume row identity mismatch: {result_path}")
            results.append(result)
            with predictions_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            continue
        batch = make_batch(
            tokenizer, annotation["question"], args.embedding_cache / f"{episode_id}.npz"
        )
        batch = to_device(batch, torch.device("cuda:0"))
        generated_ids, generated_text = generate_answer(
            model, tokenizer, batch, args.max_new_tokens
        )
        grounding = generated_grounding(model, batch, generated_ids, generated_text)
        result: dict[str, Any] = {
            "ordinal": annotation["ordinal"],
            "sample_id": annotation["sample_id"],
            "ep_id": episode_id,
            "task_id": annotation["task_id"],
            "high_level_category": annotation["high_level_category"],
            "low_level_category": annotation["low_level_category"],
            "num_interactions": annotation["num_interactions"],
            "question": annotation["question"],
            "reference_frame_groups": annotation["answer_groups"],
            "target_has_frames": annotation["answer_groups"] != [[-1]],
            "generated_answer": generated_text,
            "generated_answer_without_tags": strip_time_tags(generated_text),
            "generated_tokens": len(generated_ids),
            "generated_tags_valid": bool(grounding["valid_tags"]),
            "generated_query_count": grounding["query_count"],
        }
        for method, threshold_factor in (
            ("saliency", 0.7), ("similarity", args.similarity_factor)
        ):
            window_indices = scores_to_window_indices(
                grounding[method + "_scores"], threshold_factor
            )
            frame_indices = windows_to_original_frames(graph_windows[episode_id], window_indices)
            result[method + "_window_indices"] = window_indices
            result[method + "_frame_indices"] = frame_indices
            result[method + "_scores_90"] = grounding[method + "_scores"]
            result[method + "_metrics"] = retrieval_metrics(
                frame_indices, annotation["answer_groups"]
            )
        results.append(result)
        if args.resume:
            atomic_json(result_path, result)
        with predictions_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        if ordinal == 1 or ordinal % 25 == 0 or ordinal == len(rows):
            print(
                f"validated={ordinal}/{len(rows)} id={result['sample_id']} "
                f"tags={result['generated_tags_valid']} "
                f"sal_iou={result['saliency_metrics']['iou']:.3f} "
                f"sim_iou={result['similarity_metrics']['iou']:.3f}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "complete": len(results) == len(rows),
        "schema_version": "focusgraph.findingdory-zero-shot-retrieval.v1",
        "protocol": {
            "split": args.split,
            "rows": len(rows),
            "episodes": len(episode_ids),
            "episode_ids": episode_ids,
            "episode_representation": "90 chronological FD90 SG-Ego windows",
            "target": "FindingDory answer frame-index groups",
            "window_to_frame_mapping": "half-open original_source_start_frame:original_source_end_frame",
            "saliency_threshold": "score > 0.7 * max(score)",
            "similarity_threshold": (
                f"score > {args.similarity_factor:g} * max(score)"
            ),
            "missing_or_invalid_generated_tags": "empty prediction; zero retrieval score",
            "checkpoint": str(args.checkpoint),
            "annotations": str(args.annotations),
            "annotations_sha256": sha256_file(args.annotations),
            "graph_dir": str(args.graph_dir),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "embedding_cache": cache_metadata,
            "graph_input": args.graph_input,
            "similarity_factor": args.similarity_factor,
        },
        "generation": {
            "valid_time_tags_rate": float(np.mean([row["generated_tags_valid"] for row in results])),
            "mean_generated_tokens": float(np.mean([row["generated_tokens"] for row in results])),
        },
        "targets": {
            "with_frames": sum(row["target_has_frames"] for row in results),
            "negative_sentinel_minus_one": sum(not row["target_has_frames"] for row in results),
        },
        "saliency": {
            "all": aggregate(results, "saliency"),
            "targets_with_frames": aggregate(
                [row for row in results if row["target_has_frames"]], "saliency"
            ),
        },
        "similarity": {
            "all": aggregate(results, "similarity"),
            "targets_with_frames": aggregate(
                [row for row in results if row["target_has_frames"]], "similarity"
            ),
        },
        "by_high_level_category": {
            method: category_breakdown(results, method, "high_level_category")
            for method in ("saliency", "similarity")
        },
        "by_low_level_category": {
            method: category_breakdown(results, method, "low_level_category")
            for method in ("saliency", "similarity")
        },
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
