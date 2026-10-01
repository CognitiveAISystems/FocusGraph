#!/usr/bin/env python3
"""Full-parameter GeLM training on FocusGraph window-graph sequences.

The implementation deliberately keeps the objective from the released GeLM baseline:

    language-model CE + temporal contrastive NCE + 10 * weighted saliency BCE.

The ``modernbert`` input uses historical compressed triplet embeddings and initializes
from caption alignment. ``modernbert_random`` uses the identical frozen per-triplet
ModernBERT cache and layout, but starts Qwen and the graph projector from scratch for
the no-alignment ablation. ``modernbert_full_graph`` uses one mean-pooled ModernBERT
vector per complete window graph and initializes its projector from the matching
caption-pretraining run. ``modernbert_objects`` uses one frozen ModernBERT vector
per unique object and the per-object caption-pretrained projector. The ``textual`` baseline instead tokenizes every
``subject --relation--> object`` triplet with Qwen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


from .modernbert_objects import FrozenObjectCache, validate_object_projector
from focusgraph.data.canonical_dataset import FrozenCorpus
from . import train_triplet_sequence_selector as triplet_source
from .train_triplet_sequence_selector import (
    EMBED_DIM, HIDDEN_DIM, MODEL_ID, MODEL_REVISION, TEXT_MODEL, cache_paths,
)

TRAIN_ANN: Path | None = None
VAL_ANN: Path | None = None
CORPUS_DIR: Path | None = None


WINDOWS = 90
MAX_QUERIES = 5
TIME_TOKENS = [token for index in range(1, MAX_QUERIES + 1)
               for token in (f"<T{index}>", f"</T{index}>")]
TAG_PATTERN = re.compile(r"</?T([1-5])>")
EXPECTED_DATASET_HASH = "66ec02bdc923be4f60cbb0924cf319023bf988bb2b7b1bc4499b82120d5141d3"
MODEL_MAX_LENGTH = 8192
FULL_GRAPH_CACHE_FILES = {
    "vectors": "window_embeddings.npy",
    "window_ids": "window_ids.txt",
    "metadata": "metadata.json",
}


def interval_list(value: Any) -> list[list[float]]:
    """Normalize a released inclusive interval or a list of inclusive intervals."""
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(item, (int, float)) for item in value)):
        return [[float(value[0]), float(value[1])]]
    if (isinstance(value, (list, tuple)) and len(value) >= 4 and len(value) % 2 == 0
            and all(isinstance(item, (int, float)) for item in value)):
        return [[float(value[index]), float(value[index + 1])]
                for index in range(0, len(value), 2)]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"invalid interval container: {value!r}")
    result = []
    for interval in value:
        result.extend(interval_list(interval))
    return result


def intervals_to_window_mask(value: Any) -> np.ndarray:
    """Downsample GeLM's inclusive 180-position mask to 90 two-second windows."""
    seconds = np.zeros(180, dtype=np.float32)
    for start, end in interval_list(value):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= 180):
            raise ValueError(f"interval outside the 180-second segment: {[start, end]}")
        first = min(179, max(0, int(math.floor(start))))
        last = min(179, max(0, int(math.floor(end))))
        seconds[first:last + 1] = 1
    return seconds.reshape(WINDOWS, 2).max(axis=1)


def normalized_evidence_key(value: str) -> str:
    match = re.fullmatch(r"<?T([1-5])>?", value.strip())
    if not match:
        raise ValueError(f"unsupported evidence key: {value!r}")
    return f"<T{match.group(1)}>"


def evidence_to_masks(value: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, dict):
        raise ValueError("Evidence must be an object keyed by <T1>...<T5>")
    by_tag: dict[str, list[list[float]]] = defaultdict(list)
    for raw_key, raw_intervals in value.items():
        by_tag[normalized_evidence_key(str(raw_key))].extend(interval_list(raw_intervals))
    evidence = np.zeros((MAX_QUERIES, WINDOWS), dtype=np.float32)
    query_mask = np.zeros(MAX_QUERIES, dtype=np.bool_)
    for query_index in range(MAX_QUERIES):
        tag = f"<T{query_index + 1}>"
        if tag in by_tag:
            evidence[query_index] = intervals_to_window_mask(by_tag[tag])
            query_mask[query_index] = True
    return evidence, query_mask


def textual_window_triplets(window: dict[str, Any]) -> list[str]:
    """Stable-deduplicated scene-graph lines without assuming labels are one word."""
    values = []
    objects = window.get("obj") or []
    for pair, relation in zip(window.get("pair") or [], window.get("rel") or []):
        if (len(pair) == 2 and all(isinstance(index, int) for index in pair)
                and 0 <= pair[0] < len(objects) and 0 <= pair[1] < len(objects)):
            values.append(f"{objects[pair[0]]} --{relation}--> {objects[pair[1]]}")
    return list(dict.fromkeys(values))


def select_textual_window_triplets(window: dict[str, Any], limit: int) -> list[str]:
    """Prioritize relation triplets that introduce uncovered endpoint objects."""
    if limit <= 0:
        raise ValueError("textual max_triplets_per_window must be positive")
    objects = window.get("obj") or []
    triples: list[tuple[int, int, str]] = []
    seen_text = set()
    for pair, relation in zip(window.get("pair") or [], window.get("rel") or []):
        if (len(pair) != 2 or not all(isinstance(index, int) for index in pair)
                or not (0 <= pair[0] < len(objects) and 0 <= pair[1] < len(objects))):
            continue
        text = f"{objects[pair[0]]} --{relation}--> {objects[pair[1]]}"
        if text not in seen_text:
            triples.append((pair[0], pair[1], text))
            seen_text.add(text)
    selected: list[tuple[int, int, str]] = []
    covered: set[int] = set()
    for triple in triples:
        if triple[0] not in covered or triple[1] not in covered:
            selected.append(triple)
            covered.update(triple[:2])
            if len(selected) == limit:
                return [value[2] for value in selected]
    for triple in triples:
        if triple not in selected:
            selected.append(triple)
            if len(selected) == limit:
                break
    return [value[2] for value in selected]


def load_released_targets() -> dict[str, dict[str, Any]]:
    train_path = TRAIN_ANN
    validation_path = VAL_ANN
    result: dict[str, dict[str, Any]] = {}
    for segment in json.loads(train_path.read_text()):
        for qa in segment.get("annotated_QA", []):
            result[qa["sample_id"]] = qa
    for qa in json.loads(validation_path.read_text()):
        result[qa["sample_id"]] = qa
    return result


def gelm_time_tags_are_supported(answer: str, evidence: Any) -> bool:
    """Match the released GeLM limit of five unique, properly paired time tags."""
    if not isinstance(evidence, dict) or not evidence:
        return False
    expected = []
    for key in evidence:
        try:
            expected.append(normalized_evidence_key(str(key)))
        except ValueError:
            return False
    if len(expected) != len(set(expected)):
        return False
    for index in range(1, MAX_QUERIES + 1):
        opening, closing = f"<T{index}>", f"</T{index}>"
        present = opening in expected
        if (answer.count(opening), answer.count(closing)) != ((1, 1) if present else (0, 0)):
            return False
        if present and answer.index(opening) >= answer.index(closing):
            return False
    # Reject any time tag outside T1...T5 rather than silently dropping its loss.
    return not re.search(r"</?T(?:[6-9]|[1-9][0-9]+)>", answer)


class FrozenTripletCache:
    """Memory-mapped frozen ModernBERT embeddings with cache-provenance checks."""

    def __init__(self, expected_dataset_hash: str) -> None:
        paths = cache_paths()
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing frozen triplet cache: " + ", ".join(missing))
        metadata = json.loads(paths["metadata"].read_text())
        expected = {
            "text_model": TEXT_MODEL,
            "dataset_hash": expected_dataset_hash,
            "normalized": True,
            "deduplication": "stable exact string deduplication within each window",
        }
        mismatches = {key: (metadata.get(key), wanted)
                      for key, wanted in expected.items() if metadata.get(key) != wanted}
        if mismatches:
            raise ValueError(f"ModernBERT triplet-cache provenance mismatch: {mismatches}")
        self.vectors = np.load(paths["vectors"], mmap_mode="r")
        self.indices = np.load(paths["indices"], mmap_mode="r")
        self.offsets = np.load(paths["offsets"], mmap_mode="r")
        ids = paths["window_ids"].read_text().splitlines()
        self.window_index = {window_id: index for index, window_id in enumerate(ids)}
        if self.vectors.dtype != np.float16 or self.vectors.shape[1] != EMBED_DIM:
            raise ValueError(f"unexpected ModernBERT cache shape/dtype: "
                             f"{self.vectors.shape}/{self.vectors.dtype}")

    def window(self, window_id: str) -> np.ndarray:
        ordinal = self.window_index[window_id]
        start, end = int(self.offsets[ordinal]), int(self.offsets[ordinal + 1])
        ids = self.indices[start:end]
        return np.asarray(self.vectors[ids], dtype=np.float16)

    def window_count(self, window_id: str) -> int:
        ordinal = self.window_index[window_id]
        return int(self.offsets[ordinal + 1] - self.offsets[ordinal])


class FrozenFullGraphCache:
    """One frozen, normalized ModernBERT vector for each complete window graph."""

    def __init__(self, root: Path, expected_dataset_hash: str,
                 modernbert_max_tokens: int = 256) -> None:
        paths = {key: root / value for key, value in FULL_GRAPH_CACHE_FILES.items()}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing frozen full-graph cache: " + ", ".join(missing))
        metadata = json.loads(paths["metadata"].read_text())
        expected = {
            "schema": "focusgraph.modernbert-full-graph-cache.v1",
            "dataset_hash": expected_dataset_hash,
            "text_model": TEXT_MODEL,
            "modernbert_max_tokens": modernbert_max_tokens,
            "embedding_dim": EMBED_DIM,
            "dtype": "float16",
            "normalized": True,
            "serialization": "stable-deduplicated canonical triplets joined by '; '",
        }
        mismatches = {key: (metadata.get(key), wanted)
                      for key, wanted in expected.items() if metadata.get(key) != wanted}
        if mismatches:
            raise ValueError(f"ModernBERT full-graph cache provenance mismatch: {mismatches}")
        self.vectors = np.load(paths["vectors"], mmap_mode="r")
        ids = paths["window_ids"].read_text().splitlines()
        self.window_index = {window_id: index for index, window_id in enumerate(ids)}
        if len(self.window_index) != len(ids):
            raise ValueError("duplicate window IDs in ModernBERT full-graph cache")
        if (self.vectors.dtype != np.float16
                or self.vectors.shape != (len(ids), EMBED_DIM)):
            raise ValueError(
                f"unexpected ModernBERT full-graph cache shape/dtype: "
                f"{self.vectors.shape}/{self.vectors.dtype}")
        if metadata.get("windows") != len(ids):
            raise ValueError("ModernBERT full-graph cache window count mismatch")

    def window(self, window_id: str) -> np.ndarray:
        ordinal = self.window_index[window_id]
        return np.asarray(self.vectors[ordinal:ordinal + 1], dtype=np.float16)

    def window_count(self, window_id: str) -> int:
        if window_id not in self.window_index:
            raise KeyError(window_id)
        return 1


class FocusGraphGelmDataset:
    def __init__(self, corpus: FrozenCorpus, splits: tuple[str, ...],
                 released: dict[str, dict[str, Any]],
                 excluded_video_uids: set[str] | None = None) -> None:
        self.corpus = corpus
        self.released = released
        candidates = [qa for split in splits for qa in corpus.qas_for_split(split)]
        excluded_video_uids = excluded_video_uids or set()
        self.excluded_video_uids = {qa["video_uid"] for qa in candidates
                                   if qa["video_uid"] in excluded_video_uids}
        self.excluded_video_uid_examples = sum(
            qa["video_uid"] in excluded_video_uids for qa in candidates)
        candidates = [qa for qa in candidates if qa["video_uid"] not in excluded_video_uids]
        self.qas = []
        self.excluded_time_tag_examples = 0
        for qa in candidates:
            target = released.get(qa["sample_id"])
            if target is None:
                raise KeyError(f"released temporal target missing for {qa['sample_id']}")
            if not gelm_time_tags_are_supported(qa["answer"], target.get("Evidence")):
                self.excluded_time_tag_examples += 1
                continue
            self.qas.append(qa)
        if not self.qas:
            raise ValueError(f"no QA examples for splits {splits}")
        print(f"GeLM dataset: retained={len(self.qas)} "
              f"excluded_video_uids={len(self.excluded_video_uids)} "
              f"excluded_video_uid_examples={self.excluded_video_uid_examples} "
              f"excluded_time_tags={self.excluded_time_tag_examples}", flush=True)

    def __len__(self) -> int:
        return len(self.qas)

    def __getitem__(self, index: int) -> dict[str, Any]:
        qa = self.qas[index]
        released = self.released.get(qa["sample_id"])
        if released is None:
            raise KeyError(f"released temporal target missing for {qa['sample_id']}")
        return {"qa": qa, "released": released}


def pad_1d(rows: list[list[int]], padding: int) -> tuple[Any, Any]:
    import torch
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    output = torch.full((len(rows), int(lengths.max())), padding, dtype=torch.long)
    for index, row in enumerate(rows):
        output[index, :len(row)] = torch.tensor(row, dtype=torch.long)
    return output, lengths


@dataclass
class FocusGraphGelmCollator:
    tokenizer: Any
    corpus: FrozenCorpus
    cache: FrozenTripletCache | FrozenFullGraphCache | FrozenObjectCache
    model_max_length: int

    def _ids(self, text: str, special: bool = False) -> list[int]:
        return self.tokenizer(text, add_special_tokens=special)["input_ids"]

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        prefix_rows: list[list[int]] = []
        suffix_rows: list[list[int]] = []
        answer_rows: list[list[int]] = []
        graphs: list[np.ndarray] = []
        counts_rows: list[list[int]] = []
        saliency_rows: list[np.ndarray] = []
        evidence_rows: list[np.ndarray] = []
        query_mask_rows: list[np.ndarray] = []
        sample_ids: list[str] = []

        for row in rows:
            qa, released = row["qa"], row["released"]
            prefix = self._ids(
                "Answer the question using the chronological FocusGraph window graphs. "
                "Every window spans two seconds.\nQuestion: " + qa["question"] + "\nGraphs:\n",
                special=True,
            )
            suffix = self._ids(
                "\nAnswer the question and wrap every grounded phrase in matching "
                "<T1>...</T1> through <T5>...</T5> tags.\nAnswer:",
            )
            answer = self._ids(qa["answer"])
            if self.tokenizer.eos_token_id is not None:
                answer.append(self.tokenizer.eos_token_id)

            vectors = []
            counts = []
            windows = self.corpus.windows_by_segment[qa["segment_id"]]
            if len(windows) != WINDOWS:
                raise ValueError(f"{qa['segment_id']} has {len(windows)} windows, expected {WINDOWS}")
            for window in windows:
                current = self.cache.window(window["window_id"])
                vectors.append(current)
                counts.append(len(current))
            graph = (np.concatenate(vectors, axis=0) if sum(counts)
                     else np.empty((0, EMBED_DIM), dtype=np.float16))
            # One learned window-id token and one window-end token are inserted per
            # window. No graph token may be dropped to satisfy the context limit.
            full_length = len(prefix) + len(suffix) + len(answer) + 2 * WINDOWS + len(graph)
            if full_length > self.model_max_length:
                raise ValueError(
                    f"{qa['sample_id']} requires {full_length} tokens, exceeding "
                    f"model_max_length={self.model_max_length}; refusing to truncate graph tokens")

            raw_tags = TAG_PATTERN.findall(qa["answer"])
            evidence, query_mask = evidence_to_masks(released["Evidence"])
            for query_index, present in enumerate(query_mask, 1):
                occurrences = raw_tags.count(str(query_index))
                if present and occurrences != 2:
                    raise ValueError(
                        f"{qa['sample_id']} must contain one opening and closing T{query_index} tag")
                if not present and occurrences:
                    raise ValueError(f"{qa['sample_id']} has answer tag T{query_index} without evidence")

            prefix_rows.append(prefix)
            suffix_rows.append(suffix)
            answer_rows.append(answer)
            graphs.append(graph)
            counts_rows.append(counts)
            saliency_rows.append(intervals_to_window_mask(released["T"]))
            evidence_rows.append(evidence)
            query_mask_rows.append(query_mask)
            sample_ids.append(qa["sample_id"])

        max_graph = max(len(graph) for graph in graphs)
        graph_features = torch.zeros((len(rows), max_graph, EMBED_DIM), dtype=torch.float16)
        graph_lengths = torch.tensor([len(graph) for graph in graphs], dtype=torch.long)
        for index, graph in enumerate(graphs):
            if len(graph):
                graph_features[index, :len(graph)].copy_(torch.from_numpy(graph))

        prefix_ids, prefix_lengths = pad_1d(prefix_rows, self.tokenizer.pad_token_id)
        suffix_ids, suffix_lengths = pad_1d(suffix_rows, self.tokenizer.pad_token_id)
        answer_ids, answer_lengths = pad_1d(answer_rows, self.tokenizer.pad_token_id)
        return {
            "prefix_ids": prefix_ids,
            "prefix_lengths": prefix_lengths,
            "suffix_ids": suffix_ids,
            "suffix_lengths": suffix_lengths,
            "answer_ids": answer_ids,
            "answer_lengths": answer_lengths,
            "graph_features": graph_features,
            "graph_lengths": graph_lengths,
            "window_triplet_counts": torch.tensor(counts_rows, dtype=torch.long),
            "saliency": torch.from_numpy(np.stack(saliency_rows)),
            "evidence": torch.from_numpy(np.stack(evidence_rows)),
            "query_mask": torch.from_numpy(np.stack(query_mask_rows)),
            # Trainer leaves this metadata on CPU; the model ignores it.
            "sample_ids": sample_ids,
        }


@dataclass
class TextualFocusGraphGelmCollator:
    """Qwen-tokenized triplets plus learned, non-tokenizer window delimiters."""

    tokenizer: Any
    corpus: FrozenCorpus
    model_max_length: int
    max_triplets_per_window: int

    def _ids(self, text: str, special: bool = False) -> list[int]:
        return self.tokenizer(text, add_special_tokens=special)["input_ids"]

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        prefix_rows, suffix_rows, answer_rows = [], [], []
        graph_rows, counts_rows = [], []
        saliency_rows, evidence_rows, query_mask_rows, sample_ids = [], [], [], []
        for row in rows:
            qa, released = row["qa"], row["released"]
            prefix = self._ids(
                "Answer the question using the chronological FocusGraph window graphs. "
                "Every window spans two seconds. Each graph line is "
                "subject --relation--> object.\nQuestion: " + qa["question"] + "\nGraphs:\n",
                special=True)
            suffix = self._ids(
                "\nAnswer the question and wrap every grounded phrase in matching "
                "<T1>...</T1> through <T5>...</T5> tags.\nAnswer:")
            answer = self._ids(qa["answer"])
            if self.tokenizer.eos_token_id is not None:
                answer.append(self.tokenizer.eos_token_id)
            windows = self.corpus.windows_by_segment[qa["segment_id"]]
            if len(windows) != WINDOWS:
                raise ValueError(f"{qa['segment_id']} has {len(windows)} windows, expected {WINDOWS}")
            graph_ids, counts = [], []
            for window in windows:
                text = "".join(f"{triplet}\\n" for triplet in select_textual_window_triplets(
                    window, self.max_triplets_per_window))
                ids = self._ids(text) if text else []
                graph_ids.extend(ids)
                counts.append(len(ids))
            full_length = len(prefix) + len(suffix) + len(answer) + 2 * WINDOWS + len(graph_ids)
            if full_length > self.model_max_length:
                raise ValueError(f"{qa['sample_id']} requires {full_length} tokens, exceeding "
                                 f"model_max_length={self.model_max_length}; refusing to truncate graph text")
            evidence, query_mask = evidence_to_masks(released["Evidence"])
            prefix_rows.append(prefix); suffix_rows.append(suffix); answer_rows.append(answer)
            graph_rows.append(graph_ids); counts_rows.append(counts)
            saliency_rows.append(intervals_to_window_mask(released["T"]))
            evidence_rows.append(evidence); query_mask_rows.append(query_mask); sample_ids.append(qa["sample_id"])
        graph_ids, graph_lengths = pad_1d(graph_rows, self.tokenizer.pad_token_id)
        prefix_ids, prefix_lengths = pad_1d(prefix_rows, self.tokenizer.pad_token_id)
        suffix_ids, suffix_lengths = pad_1d(suffix_rows, self.tokenizer.pad_token_id)
        answer_ids, answer_lengths = pad_1d(answer_rows, self.tokenizer.pad_token_id)
        return {"prefix_ids": prefix_ids, "prefix_lengths": prefix_lengths,
                "suffix_ids": suffix_ids, "suffix_lengths": suffix_lengths,
                "answer_ids": answer_ids, "answer_lengths": answer_lengths,
                "graph_ids": graph_ids, "graph_lengths": graph_lengths,
                "window_triplet_counts": torch.tensor(counts_rows, dtype=torch.long),
                "saliency": torch.from_numpy(np.stack(saliency_rows)),
                "evidence": torch.from_numpy(np.stack(evidence_rows)),
                "query_mask": torch.from_numpy(np.stack(query_mask_rows)), "sample_ids": sample_ids}


class LinearLayer(__import__("torch").nn.Module):
    def __init__(self, input_size: int, output_size: int, layer_norm: bool = True,
                 dropout: float = 0.0, relu: bool = True) -> None:
        import torch.nn as nn
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_size) if layer_norm else None
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_size, output_size))
        self.relu = relu

    def forward(self, value: Any) -> Any:
        import torch.nn.functional as F
        if self.layer_norm is not None:
            value = self.layer_norm(value)
        value = self.net(value)
        return F.relu(value, inplace=True) if self.relu else value


class Conv(__import__("torch").nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int, kernel_size: int) -> None:
        import torch.nn as nn
        super().__init__()
        hidden = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Conv1d(source, target, kernel_size=kernel_size, padding="same")
                                    for source, target in zip([input_dim] + hidden,
                                                              hidden + [output_dim]))

    def forward(self, value: Any) -> Any:
        import torch.nn.functional as F
        value = value.permute(0, 2, 1)
        for index, layer in enumerate(self.layers):
            value = F.relu(layer(value)) if index < len(self.layers) - 1 else layer(value)
        return value.permute(0, 2, 1)


class GroundingModule(__import__("torch").nn.Module):
    """The released GeLM GroundingHEAD, with its effective d_proj=1024."""

    def __init__(self, lm_hidden_size: int, d_model: int = 1024,
                 d_proj: int = 1024, n_layers: int = 3) -> None:
        import torch.nn as nn
        super().__init__()
        self.image_mlp = nn.Sequential(
            nn.ReLU(), LinearLayer(lm_hidden_size, d_model, layer_norm=True, relu=False))
        self.query_mlp = nn.Sequential(
            LinearLayer(lm_hidden_size * 2, d_model, layer_norm=True, relu=True))
        self.pos_encoder = nn.Embedding(500, d_model)
        self.token_type_embeddings = nn.Embedding(2, d_model)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=16, batch_first=True)
            for _ in range(n_layers)
        ])
        self.v_sim_proj = LinearLayer(d_model, d_proj, layer_norm=True, relu=True)
        self.q_sim_proj = LinearLayer(d_model, d_proj, layer_norm=True, relu=True)
        self.saliency_mlp = Conv(d_model, 128, 1, num_layers=2, kernel_size=3)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: Any) -> None:
        import torch.nn as nn
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.weight, 1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, image_embed: Any, batched_queries: Any,
                queries_padding_mask: Any) -> tuple[Any, Any, Any]:
        import torch
        image_embed = self.image_mlp(image_embed) + self.token_type_embeddings.weight[0]
        query_embed = self.query_mlp(batched_queries) + self.token_type_embeddings.weight[1]
        image_proj = self.v_sim_proj(image_embed)
        query_proj = self.q_sim_proj(query_embed)
        tokens = torch.cat([image_embed, query_embed], dim=1)
        tokens = tokens + self.pos_encoder.weight[None, :tokens.shape[1]]
        padding_mask = torch.cat([
            torch.zeros(image_embed.shape[:2], device=queries_padding_mask.device),
            queries_padding_mask,
        ], dim=1).bool()
        for layer in self.encoder:
            tokens = layer(tokens, src_key_padding_mask=padding_mask)
        image_tokens = tokens[:, :image_embed.shape[1]]
        return self.saliency_mlp(image_tokens).sigmoid(), image_proj, query_proj


def contrastive_loss(image_proj: Any, query_proj: Any,
                     queries_padding_mask: Any, evidence: Any) -> Any:
    """Exact released GeLM temporal contrastive objective."""
    import torch
    import torch.nn.functional as F
    normalized_image = F.normalize(image_proj, dim=-1)
    normalized_query = F.normalize(query_proj, dim=-1)
    logits = torch.einsum("BTD,BSD->BST", normalized_image, normalized_query) / 0.07
    pos_logits = logits.masked_fill(~evidence, -6e4)
    all_logits = logits.masked_fill(
        queries_padding_mask.unsqueeze(-1).repeat(1, 1, logits.shape[-1]), -6e4)
    loss = -pos_logits.logsumexp(2) + all_logits.logsumexp(2)
    return loss.masked_fill(queries_padding_mask, 0).mean()


class GraphInputModule(__import__("torch").nn.Module):
    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(EMBED_DIM, HIDDEN_DIM), nn.GELU(), nn.LayerNorm(HIDDEN_DIM))
        self.window_id = nn.Embedding(WINDOWS, HIDDEN_DIM)
        self.window_end = nn.Parameter(torch.empty(1, HIDDEN_DIM))
        nn.init.trunc_normal_(self.window_end, mean=0.0, std=0.02)

    def load_caption_checkpoint(self, checkpoint: Path) -> None:
        import torch
        state = torch.load(checkpoint / "focusgraph_modules.pt", map_location="cpu", weights_only=True)
        expected = set(self.adapter.state_dict())
        adapter = {key.removeprefix("adapter."): value for key, value in state.items()
                   if key.startswith("adapter.")}
        if set(adapter) != expected:
            raise ValueError(f"caption MLP keys mismatch: got={sorted(adapter)}, expected={sorted(expected)}")
        self.adapter.load_state_dict(adapter, strict=True)
        if "window_id.weight" in state:
            self.window_id.load_state_dict({"weight": state["window_id.weight"]}, strict=True)

    def load_full_graph_projector(self, checkpoint: Path) -> None:
        import torch
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected = set(self.adapter.state_dict())
        if set(state) != expected:
            raise ValueError(
                f"full-graph projector keys mismatch: got={sorted(state)}, expected={sorted(expected)}")
        self.adapter.load_state_dict(state, strict=True)


class TextualGraphInputModule(__import__("torch").nn.Module):
    """Only GeLM's learned window markers; graph content is ordinary Qwen text."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        super().__init__()
        self.window_id = nn.Embedding(WINDOWS, HIDDEN_DIM)
        self.window_end = nn.Parameter(torch.empty(1, HIDDEN_DIM))
        nn.init.trunc_normal_(self.window_id.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.window_end, mean=0.0, std=0.02)


class FocusGraphGelmForTraining(__import__("torch").nn.Module):
    accepts_loss_kwargs = False

    def __init__(self, language_model: Any, graph_input: GraphInputModule,
                 time_token_ids: list[int], d_gnd: int = 1024,
                 d_proj: int = 1024, gnd_enc_layers: int = 3) -> None:
        import torch
        super().__init__()
        self.language_model = language_model
        self.graph_input = graph_input
        text_config = getattr(language_model.config, "text_config", language_model.config)
        self.grounding_module = GroundingModule(
            text_config.hidden_size, d_gnd, d_proj, gnd_enc_layers)
        self.time_token_ids = time_token_ids
        self.config = language_model.config
        self.last_losses = {"lm_loss": 0.0, "nce_loss": 0.0, "bce_loss": 0.0}
        self.to(dtype=torch.bfloat16)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: Any = None, **kwargs: Any
    ) -> None:
        checkpoint_kwargs = gradient_checkpointing_kwargs or {"use_reentrant": False}
        self.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=checkpoint_kwargs, **kwargs
        )

    def _assemble(self, prefix_ids: Any, prefix_lengths: Any, suffix_ids: Any,
                  suffix_lengths: Any, answer_ids: Any, answer_lengths: Any,
                  graph_features: Any, graph_lengths: Any,
                  window_triplet_counts: Any, graph_ids: Any = None) -> tuple[Any, Any, list[list[int]], list[int]]:
        import torch
        embedding = self.language_model.get_input_embeddings()
        sequences = []
        marker_positions: list[list[int]] = []
        answer_starts = []
        for batch_index in range(prefix_ids.shape[0]):
            prefix_length = int(prefix_lengths[batch_index])
            suffix_length = int(suffix_lengths[batch_index])
            answer_length = int(answer_lengths[batch_index])
            prefix = embedding(prefix_ids[batch_index, :prefix_length])
            suffix = embedding(suffix_ids[batch_index, :suffix_length])
            answer = embedding(answer_ids[batch_index, :answer_length])
            graph_count = int(graph_lengths[batch_index])
            if graph_ids is None:
                projected = self.graph_input.adapter(
                    graph_features[batch_index, :graph_count].to(dtype=self.graph_input.window_end.dtype))
            else:
                projected = embedding(graph_ids[batch_index, :graph_count])
            pieces = [prefix]
            cursor = len(prefix)
            offset = 0
            markers = []
            counts = window_triplet_counts[batch_index].tolist()
            for window_index, count in enumerate(counts):
                pieces.append(self.graph_input.window_id.weight[window_index:window_index + 1])
                cursor += 1
                if count:
                    pieces.append(projected[offset:offset + count])
                    cursor += count
                    offset += count
                pieces.append(self.graph_input.window_end)
                markers.append(cursor)
                cursor += 1
            if offset != graph_count:
                raise RuntimeError(f"triplet-count sum {offset} != graph length {graph_count}")
            pieces.append(suffix)
            cursor += len(suffix)
            answer_starts.append(cursor)
            pieces.append(answer)
            sequence = torch.cat(pieces, dim=0)
            sequences.append(sequence)
            marker_positions.append(markers)
        width = max(len(sequence) for sequence in sequences)
        inputs = sequences[0].new_zeros((len(sequences), width, sequences[0].shape[-1]))
        attention = torch.zeros((len(sequences), width), dtype=torch.long, device=inputs.device)
        for index, sequence in enumerate(sequences):
            inputs[index, :len(sequence)] = sequence
            attention[index, :len(sequence)] = 1
        return inputs, attention, marker_positions, answer_starts

    def forward(self, prefix_ids: Any, prefix_lengths: Any, suffix_ids: Any,
                suffix_lengths: Any, answer_ids: Any, answer_lengths: Any,
                graph_features: Any = None, graph_lengths: Any = None,
                window_triplet_counts: Any = None, saliency: Any = None,
                evidence: Any = None, query_mask: Any = None, sample_ids: Any = None,
                graph_ids: Any = None, **_: Any) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        inputs, attention, marker_positions, answer_starts = self._assemble(
            prefix_ids, prefix_lengths, suffix_ids, suffix_lengths, answer_ids,
            answer_lengths, graph_features, graph_lengths, window_triplet_counts, graph_ids)
        outputs = self.language_model.model.language_model(
            inputs_embeds=inputs, attention_mask=attention,
            use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state

        causal_states = []
        lm_targets = []
        queries = hidden.new_zeros((hidden.shape[0], MAX_QUERIES, hidden.shape[-1] * 2))
        for batch_index in range(hidden.shape[0]):
            answer_start = answer_starts[batch_index]
            answer_length = int(answer_lengths[batch_index])
            causal_states.append(hidden[batch_index, answer_start - 1:answer_start + answer_length - 1])
            current_answer = answer_ids[batch_index, :answer_length]
            lm_targets.append(current_answer)
            for query_index in range(MAX_QUERIES):
                if not bool(query_mask[batch_index, query_index]):
                    continue
                start_id = self.time_token_ids[2 * query_index]
                end_id = self.time_token_ids[2 * query_index + 1]
                starts = torch.where(current_answer == start_id)[0]
                ends = torch.where(current_answer == end_id)[0]
                if len(starts) != 1 or len(ends) != 1:
                    raise RuntimeError(
                        f"expected one T{query_index + 1} pair in {sample_ids[batch_index]}")
                start_hidden = hidden[batch_index, answer_start + int(starts[0]) - 1]
                end_hidden = hidden[batch_index, answer_start + int(ends[0]) - 1]
                queries[batch_index, query_index] = torch.cat([start_hidden, end_hidden])

        lm_states = torch.cat(causal_states, dim=0)
        lm_labels = torch.cat(lm_targets, dim=0)
        lm_logits = self.language_model.lm_head(lm_states).float()
        lm_loss = F.cross_entropy(lm_logits, lm_labels)

        windows = torch.stack([
            hidden[batch_index, torch.tensor(positions, device=hidden.device)]
            for batch_index, positions in enumerate(marker_positions)
        ])
        query_padding = ~query_mask.bool()
        pred_saliency, image_proj, query_proj = self.grounding_module(
            windows, queries, query_padding)
        nce_loss = contrastive_loss(image_proj, query_proj, query_padding, evidence.bool())
        weights = torch.ones_like(saliency, dtype=pred_saliency.dtype)
        weights[~saliency.bool()] = 0.1
        bce_loss = F.binary_cross_entropy(
            pred_saliency.squeeze(-1), saliency.to(pred_saliency.dtype),
            weight=weights, reduction="mean") * 10.0
        loss = lm_loss + nce_loss + bce_loss
        self.last_losses = {
            "lm_loss": float(lm_loss.detach()),
            "nce_loss": float(nce_loss.detach()),
            "bce_loss": float(bce_loss.detach()),
        }
        return {"loss": loss}


def split_wrapper_state(state_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    language = {}
    focusgraph = {}
    for key, value in state_dict.items():
        if key.startswith("language_model."):
            language[key.removeprefix("language_model.")] = value
        elif key.startswith("graph_input.") or key.startswith("grounding_module."):
            focusgraph[key] = value
        else:
            raise ValueError(f"unexpected wrapper state key: {key}")
    if not language or not focusgraph:
        raise ValueError("cannot split an incomplete FocusGraph GeLM state dict")
    return language, focusgraph


def make_trainer_class() -> Any:
    """Create a Trainer that exports a reloadable Qwen model plus FocusGraph modules.

    The default Trainer fallback treats this composite nn.Module as an opaque state
    dict. Safetensors then rejects Qwen's tied embedding/lm_head tensors. Delegating
    the language portion to Qwen's save_pretrained preserves its tying and sharding.
    """
    import torch
    from transformers import Trainer

    class FocusGraphGelmTrainer(Trainer):
        def _save(self, output_dir: str | None = None,
                  state_dict: dict[str, Any] | None = None) -> None:
            destination = Path(output_dir or self.args.output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            if state_dict is None:
                state_dict = self.model.state_dict()
            language, focusgraph = split_wrapper_state(state_dict)
            unwrapped = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
            unwrapped.language_model.save_pretrained(
                destination / "language_model", state_dict=language,
                safe_serialization=True, max_shard_size="5GB")
            torch.save(focusgraph, destination / "focusgraph_modules.pt")
            if self.processing_class is not None:
                self.processing_class.save_pretrained(destination)
            torch.save(self.args, destination / "training_args.bin")

    return FocusGraphGelmTrainer


def stop_after_optimizer_steps(steps: int) -> list[Any]:
    """Stop without changing Trainer's epoch-derived LR schedule horizon."""
    if steps <= 0:
        return []

    from transformers import TrainerCallback

    class StopAfterOptimizerSteps(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if state.global_step >= steps:
                control.should_training_stop = True
            return control

    return [StopAfterOptimizerSteps()]


def parse_splits(value: str) -> tuple[str, ...]:
    result = tuple(part.strip() for part in value.split(",") if part.strip())
    allowed = {"train", "internal_dev", "official_validation"}
    if not result or len(result) != len(set(result)) or not set(result) <= allowed:
        raise ValueError(f"invalid train splits: {value!r}")
    return result


def validate_checkpoint(checkpoint: Path) -> bool:
    """Validate a caption checkpoint and return whether it contains a Qwen LoRA."""
    modules = checkpoint / "focusgraph_modules.pt"
    if not modules.is_file() or modules.stat().st_size == 0:
        raise FileNotFoundError(f"caption checkpoint is incomplete: {modules}")
    adapter_files = [checkpoint / "lora_adapter/adapter_config.json",
                     checkpoint / "lora_adapter/adapter_model.safetensors"]
    present = [path.is_file() and path.stat().st_size > 0 for path in adapter_files]
    if any(present) and not all(present):
        raise FileNotFoundError("caption LoRA checkpoint is incomplete: " + ", ".join(
            str(path) for path, exists in zip(adapter_files, present) if not exists))
    if all(present):
        return True
    state_path = checkpoint / "state.json"
    if not state_path.is_file() or state_path.stat().st_size == 0:
        raise FileNotFoundError(f"caption-only checkpoint state is missing: {state_path}")
    state = json.loads(state_path.read_text())
    if state.get("lora") is not False or state.get("qwen_frozen") is not True:
        raise ValueError("caption checkpoint has neither a complete LoRA nor frozen-Qwen provenance")
    return False


def load_excluded_video_uids(path: Path | None) -> tuple[set[str], str | None]:
    if path is None:
        return set(), None
    raw = path.read_bytes()
    values = [line.strip() for line in raw.decode().splitlines() if line.strip()]
    pattern = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    invalid = [value for value in values if pattern.fullmatch(value) is None]
    if invalid:
        raise ValueError(f"invalid video UID(s) in {path}: {invalid[:3]}")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate video UIDs in {path}")
    if not values:
        raise ValueError(f"empty video UID denylist: {path}")
    return set(values), hashlib.sha256(raw).hexdigest()


def load_caption_initialized_model(checkpoint: Path, local_files_only: bool) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    adapter_path = checkpoint / "lora_adapter"
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only,
        dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
    model = peft_model.merge_and_unload(safe_merge=True)
    added = tokenizer.add_special_tokens({"additional_special_tokens": TIME_TOKENS})
    if added != len(TIME_TOKENS):
        raise ValueError(f"expected to add {len(TIME_TOKENS)} time tokens, added {added}")
    model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    model.config.use_cache = False
    text_config = getattr(model.config, "text_config", model.config)
    text_config.max_position_embeddings = max(
        int(getattr(text_config, "max_position_embeddings", 0)), MODEL_MAX_LENGTH)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    # Qwen3.5-9B is packaged with a vision tower. FocusGraph replaces visual pixels
    # with ModernBERT graph tokens, so only the Qwen language model and lm_head are
    # the Vicuna-equivalent backbone; leaving the unused tower trainable would create
    # ZeRO parameters that can never receive gradients.
    for parameter in model.model.visual.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def load_base_model(local_files_only: bool) -> tuple[Any, Any]:
    """Load Qwen without the caption-stage LoRA or ModernBERT-dependent modules."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only,
        dtype=torch.bfloat16, attn_implementation="sdpa")
    added = tokenizer.add_special_tokens({"additional_special_tokens": TIME_TOKENS})
    if added != len(TIME_TOKENS):
        raise ValueError(f"expected to add {len(TIME_TOKENS)} time tokens, added {added}")
    model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    model.config.use_cache = False
    text_config = getattr(model.config, "text_config", model.config)
    text_config.max_position_embeddings = max(
        int(getattr(text_config, "max_position_embeddings", 0)), MODEL_MAX_LENGTH)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in model.model.visual.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def write_run_metadata(path: Path, args: argparse.Namespace, examples: int,
                       max_triplets: int) -> None:
    if int(os.environ.get("RANK", "0")) != 0:
        return
    path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "architecture": (
            "FocusGraph textual triplet sequence + base Qwen3.5-9B + GeLM GroundingHEAD"
            if args.graph_input == "textual" else
            "FocusGraph per-object ModernBERT sequence + caption-aligned projector + base Qwen3.5-9B + GeLM GroundingHEAD"
            if args.graph_input == "modernbert_objects" else
            "FocusGraph one-token full-graph ModernBERT sequence + base Qwen3.5-9B + GeLM GroundingHEAD"
            if args.graph_input == "modernbert_full_graph" else
            "FocusGraph per-triplet ModernBERT sequence + base Qwen3.5-9B + GeLM GroundingHEAD"
            if args.graph_input == "modernbert_random" else
            "FocusGraph per-triplet ModernBERT sequence + caption-aligned projector + base Qwen3.5-9B + GeLM GroundingHEAD"),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "graph_input": args.graph_input,
        "text_model": None if args.graph_input == "textual" else TEXT_MODEL,
        "modernbert": (
            "not used; Qwen tokenizes stable-deduplicated subject --relation--> object lines"
            if args.graph_input == "textual" else
            "frozen precomputed mean-pooled embeddings, one vector per unique object"
            if args.graph_input == "modernbert_objects" else
            "frozen precomputed mean-pooled embeddings, one vector per complete window graph"
            if args.graph_input == "modernbert_full_graph" else
            "frozen precomputed embeddings, one vector per stably deduplicated triplet"),
        "qwen_vision_tower": "frozen and unused; full fine-tuning applies to the language backbone and lm_head",
        "caption_checkpoint": (None if args.caption_checkpoint is None
                               else str(args.caption_checkpoint.resolve())),
        "caption_checkpoint_has_lora": getattr(args, "caption_checkpoint_has_lora", None),
        "full_graph_projector": (None if args.full_graph_projector is None
                                 else str(args.full_graph_projector.resolve())),
        "full_graph_cache": (None if args.full_graph_cache is None
                             else str(args.full_graph_cache.resolve())),
        "object_projector": str(args.object_projector.resolve()) if args.object_projector else None,
        "object_cache": str(args.object_cache.resolve()) if args.object_cache else None,
        "modernbert_max_tokens": args.modernbert_max_tokens,
        "max_graph_tokens_in_segment": max_triplets,
        "train_splits": list(parse_splits(args.train_splits)),
        "examples": examples,
        "excluded_unsupported_time_tags": getattr(args, "excluded_time_tag_examples", None),
        "excluded_video_uids_file": (str(args.exclude_video_uids_file.resolve())
                                     if args.exclude_video_uids_file else None),
        "excluded_video_uids_sha256": getattr(args, "excluded_video_uids_sha256", None),
        "exclusion_list_video_uids": getattr(args, "exclusion_list_video_uids", 0),
        "excluded_train_video_uids": getattr(args, "excluded_train_video_uids", 0),
        "excluded_train_examples": getattr(args, "excluded_train_examples", 0),
        "post_filter_overlap": getattr(args, "post_filter_overlap", None),
        "max_triplets_in_segment": max_triplets,
        "max_triplets_per_window": (args.max_triplets_per_window
                                    if args.graph_input == "textual" else None),
        "model_max_length": args.model_max_length,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "stop_after_optimizer_steps": args.stop_after_optimizer_steps or None,
        "lr_schedule_horizon": "full num_train_epochs; early-stop callback does not alter it",
        "global_batch_size": int(os.environ.get("WORLD_SIZE", "1"))
                             * args.per_device_train_batch_size
                             * args.gradient_accumulation_steps,
        "loss": "lm_ce + contrastive_nce + 10 * weighted_saliency_bce",
        "interval_repair": "repeated flattened inclusive ranges are split into pairs",
        "grounding": {"gnd_enc_layers": 3, "d_gnd": 1024, "d_proj": 1024},
        "dataset_hash": args.expected_dataset_hash,
    }
    (path / "focusgraph_gelm_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caption-checkpoint", type=Path)
    parser.add_argument("--object-projector", type=Path)
    parser.add_argument("--object-cache", type=Path)
    parser.add_argument("--full-graph-projector", type=Path)
    parser.add_argument("--full-graph-cache", type=Path)
    parser.add_argument("--modernbert-max-tokens", type=int, default=256)
    parser.add_argument("--graph-input", choices=(
        "modernbert", "modernbert_random", "modernbert_full_graph", "modernbert_objects", "textual"),
        default="modernbert")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--triplet-cache-dir", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--deepspeed", type=Path, required=True)
    parser.add_argument("--train-splits", default="train,internal_dev")
    parser.add_argument("--expected-dataset-hash", default=EXPECTED_DATASET_HASH)
    parser.add_argument("--exclude-video-uids-file", type=Path)
    parser.add_argument("--expected-exclusion-list-size", type=int, default=0)
    parser.add_argument("--expected-excluded-train-video-uids", type=int, default=0)
    parser.add_argument("--expected-excluded-train-examples", type=int, default=0)
    parser.add_argument("--expected-exclusion-sha256")
    parser.add_argument("--model-max-length", type=int, default=MODEL_MAX_LENGTH)
    parser.add_argument("--max-triplets-per-window", type=int, default=0)
    parser.add_argument("--num-train-epochs", type=float, default=10)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--stop-after-optimizer-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="FocusGraph-GeLM-Qwen3.5-9B")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    global TRAIN_ANN, VAL_ANN, CORPUS_DIR
    TRAIN_ANN, VAL_ANN, CORPUS_DIR = args.train_json, args.validation_json, args.corpus_dir
    from focusgraph.data import canonical_dataset
    canonical_dataset.OUT = args.corpus_dir
    triplet_source.OUT = args.triplet_cache_dir
    triplet_source.DATASET = args.corpus_dir

    if args.model_max_length != MODEL_MAX_LENGTH:
        raise ValueError(f"this recipe is pinned to model_max_length={MODEL_MAX_LENGTH}")
    if args.graph_input == "modernbert":
        if args.caption_checkpoint is None:
            raise ValueError("--caption-checkpoint is required with --graph-input=modernbert")
        args.caption_checkpoint_has_lora = validate_checkpoint(args.caption_checkpoint)
    elif args.caption_checkpoint is not None:
        raise ValueError("base-Qwen graph inputs must omit --caption-checkpoint")
    if args.graph_input == "modernbert_full_graph":
        if args.full_graph_projector is None or args.full_graph_cache is None:
            raise ValueError(
                "--full-graph-projector and --full-graph-cache are required with "
                "--graph-input=modernbert_full_graph")
        if not args.full_graph_projector.is_file() or args.full_graph_projector.stat().st_size == 0:
            raise FileNotFoundError(
                f"full-graph projector missing or empty: {args.full_graph_projector}")
    elif args.full_graph_projector is not None or args.full_graph_cache is not None:
        raise ValueError("full-graph paths require --graph-input=modernbert_full_graph")
    if args.graph_input == "modernbert_objects":
        if args.object_projector is None or args.object_cache is None:
            raise ValueError("--object-projector and --object-cache are required for modernbert_objects")
        validate_object_projector(args.object_projector, args.expected_dataset_hash, args.modernbert_max_tokens)
    elif args.object_projector is not None or args.object_cache is not None:
        raise ValueError("object paths require --graph-input=modernbert_objects")
    if args.graph_input == "textual" and args.max_triplets_per_window <= 0:
        raise ValueError("textual baseline requires --max-triplets-per-window > 0")
    dataset_hash_path = args.corpus_dir / "dataset_hash.txt"
    actual_hash = dataset_hash_path.read_text().strip()
    if actual_hash != args.expected_dataset_hash:
        raise ValueError(f"dataset hash mismatch: expected={args.expected_dataset_hash}, actual={actual_hash}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    # Cached graph embeddings need window identities, not millions of Python
    # objects for raw relations, boxes and captions on every distributed rank.
    # GeLM targets come from the released annotations, not canonical alignments.
    corpus = FrozenCorpus(load_alignments=False, window_columns=(
        ["window_id", "segment_id", "video_uid", "split", "window_index",
         "window_start_sec", "window_end_sec"]
        if args.graph_input != "textual" else None))
    released = load_released_targets()
    excluded_video_uids, exclusion_sha256 = load_excluded_video_uids(
        args.exclude_video_uids_file)
    if (args.expected_exclusion_list_size
            and len(excluded_video_uids) != args.expected_exclusion_list_size):
        raise ValueError("video UID denylist size mismatch: "
                         f"expected={args.expected_exclusion_list_size}, "
                         f"actual={len(excluded_video_uids)}")
    if (args.expected_exclusion_sha256
            and exclusion_sha256 != args.expected_exclusion_sha256):
        raise ValueError("video UID denylist hash mismatch: "
                         f"expected={args.expected_exclusion_sha256}, actual={exclusion_sha256}")
    cache = (
        FrozenObjectCache(args.object_cache, args.expected_dataset_hash, args.modernbert_max_tokens)
        if args.graph_input == "modernbert_objects" else
        FrozenTripletCache(args.expected_dataset_hash)
        if args.graph_input in {"modernbert", "modernbert_random"} else
        FrozenFullGraphCache(args.full_graph_cache, args.expected_dataset_hash,
                             args.modernbert_max_tokens)
        if args.graph_input == "modernbert_full_graph" else None)
    dataset = FocusGraphGelmDataset(
        corpus, parse_splits(args.train_splits), released, excluded_video_uids)
    if (args.expected_excluded_train_video_uids
            and len(dataset.excluded_video_uids) != args.expected_excluded_train_video_uids):
        raise ValueError("excluded train video UID count mismatch: "
                         f"expected={args.expected_excluded_train_video_uids}, "
                         f"actual={len(dataset.excluded_video_uids)}")
    if (args.expected_excluded_train_examples
            and dataset.excluded_video_uid_examples != args.expected_excluded_train_examples):
        raise ValueError("excluded train example count mismatch: "
                         f"expected={args.expected_excluded_train_examples}, "
                         f"actual={dataset.excluded_video_uid_examples}")
    args.excluded_time_tag_examples = dataset.excluded_time_tag_examples
    args.excluded_video_uids_sha256 = exclusion_sha256
    args.exclusion_list_video_uids = len(excluded_video_uids)
    args.excluded_train_video_uids = len(dataset.excluded_video_uids)
    args.excluded_train_examples = dataset.excluded_video_uid_examples
    args.post_filter_overlap = any(
        qa["video_uid"] in excluded_video_uids for qa in dataset.qas)
    max_triplets = (max(sum(cache.window_count(window["window_id"]) for window in windows)
                        for windows in corpus.windows_by_segment.values())
                    if cache is not None else 0)

    language_model, tokenizer = (
        load_caption_initialized_model(args.caption_checkpoint, args.local_files_only)
        if args.graph_input == "modernbert" and args.caption_checkpoint_has_lora
        else load_base_model(args.local_files_only))
    tokenizer.model_max_length = args.model_max_length
    time_token_ids = tokenizer.convert_tokens_to_ids(TIME_TOKENS)
    if len(set(time_token_ids)) != len(TIME_TOKENS):
        raise ValueError("time tags are not unique atomic tokenizer tokens")
    graph_input = (GraphInputModule()
                   if args.graph_input in {
                       "modernbert", "modernbert_random", "modernbert_full_graph", "modernbert_objects"}
                   else TextualGraphInputModule())
    if args.graph_input == "modernbert":
        graph_input.load_caption_checkpoint(args.caption_checkpoint)
    elif args.graph_input == "modernbert_full_graph":
        graph_input.load_full_graph_projector(args.full_graph_projector)
    elif args.graph_input == "modernbert_objects":
        graph_input.load_full_graph_projector(args.object_projector)
    model = FocusGraphGelmForTraining(
        language_model, graph_input, time_token_ids,
        d_gnd=1024, d_proj=1024, gnd_enc_layers=3)
    model.gradient_checkpointing_enable({"use_reentrant": False})

    from transformers import TrainingArguments
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        do_train=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.0,
        # Transformers 5 accepts a fractional warmup via warmup_steps.
        warmup_steps=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no",
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to=[] if args.report_to == "none" else [args.report_to],
        run_name=args.run_name,
        seed=args.seed,
        data_seed=args.seed,
        deepspeed=str(args.deepspeed),
        ddp_find_unused_parameters=False,
    )
    collator = (FocusGraphGelmCollator(tokenizer, corpus, cache, args.model_max_length)
                if args.graph_input in {
                    "modernbert", "modernbert_random", "modernbert_full_graph", "modernbert_objects"} else
                TextualFocusGraphGelmCollator(
                    tokenizer, corpus, args.model_max_length, args.max_triplets_per_window))
    trainer_class = make_trainer_class()
    trainer = trainer_class(model=model, args=training_args, train_dataset=dataset,
                            data_collator=collator, processing_class=tokenizer,
                            callbacks=stop_after_optimizer_steps(
                                args.stop_after_optimizer_steps))
    write_run_metadata(args.output_dir, args, len(dataset), max_triplets)
    resume = any(args.output_dir.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()
    trainer.save_model(str(args.output_dir / "final"))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir / "final")
        metrics = dict(result.metrics)
        metrics.update(model.last_losses)
        metrics["dataset_hash"] = args.expected_dataset_hash
        (args.output_dir / "train_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
