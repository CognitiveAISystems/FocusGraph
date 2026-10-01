#!/usr/bin/env python3
"""Autoregressive Qwen3.5-9B LoRA selector over per-window triplet sequences.

The input layout is

    question, [WINDOW_ID, MLP(ModernBERT(triplet)), ...] * 90, ANSWER, previous ids

Triplets are stably deduplicated inside every window.  The eight output window ids are
teacher-forced during training and optimized with ordinary 90-way cross entropy only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from focusgraph.data.canonical_dataset import FrozenCorpus, dump_json, evaluate_selection


HERE = Path(__file__).resolve().parent
OUT: Path | None = None
DATASET: Path | None = None
MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TEXT_MODEL = "answerdotai/ModernBERT-large"
TOP_K = 8
WINDOWS = 90
EMBED_DIM = 1024
HIDDEN_DIM = 4096


def stable_unique(values: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


def window_triplets(window: dict[str, Any]) -> list[str]:
    """Return valid triplets, preserving first occurrence and removing duplicates."""
    values = []
    objects = window.get("obj") or []
    for pair, relation in zip(window.get("pair") or [], window.get("rel") or []):
        if (len(pair) == 2 and all(isinstance(i, int) for i in pair)
                and 0 <= pair[0] < len(objects) and 0 <= pair[1] < len(objects)):
            values.append(f"{objects[pair[0]]} {relation} {objects[pair[1]]}")
    return stable_unique(values)


def target_window_indices(corpus: FrozenCorpus, qa: dict[str, Any], top_k: int = TOP_K) -> list[int]:
    """Build a deterministic fixed-budget target while prioritizing hop coverage."""
    groups = corpus.positive_by_sample[qa["sample_id"]]
    window_index = corpus.window_by_id
    selected: set[int] = set()
    score: dict[int, tuple[float, float]] = {}
    for rows in groups.values():
        best = max(rows, key=lambda row: (row["tiou"], row["evidence_coverage"],
                                          -window_index[row["window_id"]]["window_index"]))
        selected.add(window_index[best["window_id"]]["window_index"])
        for row in rows:
            index = window_index[row["window_id"]]["window_index"]
            previous = score.get(index, (0.0, 0.0))
            score[index] = (previous[0] + float(row["evidence_coverage"]),
                            max(previous[1], float(row["tiou"])))
    if len(selected) > top_k:
        selected = set(sorted(selected, key=lambda i: (score.get(i, (0, 0)), -i), reverse=True)[:top_k])
    positives = sorted(score, key=lambda i: (score[i][0], score[i][1], -i), reverse=True)
    for index in positives:
        if len(selected) == top_k:
            break
        selected.add(index)
    anchors = set(selected) or set(positives)
    remaining = [i for i in range(WINDOWS) if i not in selected]
    remaining.sort(key=lambda i: (min((abs(i - anchor) for anchor in anchors), default=WINDOWS), i))
    selected.update(remaining[:top_k - len(selected)])
    result = sorted(selected)
    if len(result) != top_k:
        raise RuntimeError(f"could not construct {top_k} targets for {qa['sample_id']}")
    return result


def cache_paths() -> dict[str, Path]:
    return {name: OUT / filename for name, filename in {
        "texts": "triplet_texts.jsonl", "vectors": "triplet_embeddings.npy",
        "indices": "window_triplet_indices.npy", "offsets": "window_triplet_offsets.npy",
        "window_ids": "window_ids.txt", "metadata": "embedding_metadata.json",
    }.items()}


def build_triplet_index(corpus: FrozenCorpus) -> tuple[list[str], np.ndarray, np.ndarray]:
    lookup: dict[str, int] = {}
    texts: list[str] = []
    indices: list[int] = []
    offsets = [0]
    for window in corpus.windows:
        for text in window_triplets(window):
            if text not in lookup:
                lookup[text] = len(texts)
                texts.append(text)
            indices.append(lookup[text])
        offsets.append(len(indices))
    return texts, np.asarray(indices, dtype=np.int32), np.asarray(offsets, dtype=np.int64)


def prepare_embeddings(batch_size: int, device: str) -> None:
    from sentence_transformers import SentenceTransformer

    OUT.mkdir(parents=True, exist_ok=True)
    paths = cache_paths()
    corpus = FrozenCorpus(load_alignments=False)
    texts, indices, offsets = build_triplet_index(corpus)
    paths["texts"].write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in texts))
    np.save(paths["indices"], indices)
    np.save(paths["offsets"], offsets)
    paths["window_ids"].write_text("\n".join(x["window_id"] for x in corpus.windows) + "\n")
    model = SentenceTransformer(TEXT_MODEL, device=device)
    model.max_seq_length = 64
    if device.startswith("cuda"):
        model.half()
    vectors = np.lib.format.open_memmap(paths["vectors"], mode="w+", dtype=np.float16,
                                         shape=(len(texts), EMBED_DIM))
    started = time.time()
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        vectors[start:end] = model.encode(texts[start:end], batch_size=batch_size,
            convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
        if end % 10000 < batch_size:
            print(f"embedded {end:,}/{len(texts):,}", flush=True)
    del vectors
    digest = hashlib.sha256()
    with paths["vectors"].open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    dump_json(paths["metadata"], {
        "text_model": TEXT_MODEL, "max_tokens_per_triplet": 64, "normalized": True,
        "deduplication": "stable exact string deduplication within each window",
        "unique_triplet_texts": len(texts), "triplet_instances": int(len(indices)),
        "windows": len(corpus.windows), "embedding_shape": [len(texts), EMBED_DIM],
        "embedding_dtype": "float16", "embedding_sha256": digest.hexdigest(),
        "dataset_hash": (DATASET / "dataset_hash.txt").read_text().strip(),
        "elapsed_sec": time.time() - started, "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })


class TripletCache:
    def __init__(self) -> None:
        paths = cache_paths()
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise RuntimeError("missing triplet cache; run prepare-embeddings first: " + ", ".join(missing))
        self.vectors = np.load(paths["vectors"], mmap_mode="r")
        self.indices = np.load(paths["indices"], mmap_mode="r")
        self.offsets = np.load(paths["offsets"], mmap_mode="r")
        self.window_index = {value: i for i, value in enumerate(paths["window_ids"].read_text().splitlines())}

    def window(self, window_id: str, limit: int = 0) -> np.ndarray:
        ordinal = self.window_index[window_id]
        ids = self.indices[self.offsets[ordinal]:self.offsets[ordinal + 1]]
        if limit > 0:
            ids = ids[:limit]
        return np.asarray(self.vectors[ids], dtype=np.float32)


def load_model(trainable: bool = True, adapter: Path | None = None, device: int = 0) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
        local_files_only=True, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    else:
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj",
                            "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, config)
    model.config.use_cache = False
    if trainable:
        model.gradient_checkpointing_enable()
    return model, tokenizer


def build_modules(device: int = 0) -> Any:
    from torch import nn
    # This is the same soft-token adapter used by the existing FocusGraph phase-3 runner.
    return nn.ModuleDict({
        "adapter": nn.Sequential(nn.Linear(EMBED_DIM, HIDDEN_DIM), nn.GELU(), nn.LayerNorm(HIDDEN_DIM)),
        "window_id": nn.Embedding(WINDOWS, HIDDEN_DIM),
        "answer_start": nn.Embedding(1, HIDDEN_DIM),
        "output": nn.Linear(HIDDEN_DIM, WINDOWS),
    }).to(f"cuda:{device}").float()


def forward_example(model: Any, modules: Any, tokenizer: Any, cache: TripletCache,
                    corpus: FrozenCorpus, qa: dict[str, Any], max_triplets_per_window: int = 0,
                    target_indices: list[int] | None = None) -> tuple[Any, Any, int]:
    import torch

    prompt = "Select exactly 8 relevant two-second windows for the question. Question: " + qa["question"]
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids.cuda()
    embedding_layer = model.get_base_model().model.get_input_embeddings()
    pieces = [embedding_layer(prompt_ids)[0]]
    windows = corpus.windows_by_segment[qa["segment_id"]]
    for ordinal, window in enumerate(windows):
        # A learned window-id token is the separator at the start of every window subsequence.
        pieces.append(modules["window_id"].weight[ordinal:ordinal + 1])
        vectors = cache.window(window["window_id"], max_triplets_per_window)
        if len(vectors):
            pieces.append(modules["adapter"](torch.from_numpy(vectors).cuda()))
    targets = torch.tensor(target_indices if target_indices is not None else target_window_indices(corpus, qa),
                           dtype=torch.long, device="cuda")
    answer_inputs = torch.cat([modules["answer_start"].weight, modules["window_id"](targets[:-1])], dim=0)
    answer_start = sum(piece.shape[0] for piece in pieces)
    pieces.append(answer_inputs)
    inputs = torch.cat(pieces, dim=0).to(torch.bfloat16).unsqueeze(0)
    attention = torch.ones(inputs.shape[:2], dtype=torch.long, device="cuda")
    outputs = model.get_base_model().model(inputs_embeds=inputs, attention_mask=attention,
        use_cache=False, return_dict=True)
    states = outputs.last_hidden_state[:, answer_start:answer_start + TOP_K].float()
    logits = modules["output"](states)[0]
    return logits, targets, int(inputs.shape[1])


def context_embeddings(model: Any, modules: Any, tokenizer: Any, cache: TripletCache,
                       corpus: FrozenCorpus, qa: dict[str, Any],
                       max_triplets_per_window: int = 0) -> Any:
    """Build the question and 90 window subsequences, ending in ANSWER_START."""
    import torch

    prompt = "Select exactly 8 relevant two-second windows for the question. Question: " + qa["question"]
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids.cuda()
    embedding_layer = model.get_base_model().model.get_input_embeddings()
    pieces = [embedding_layer(prompt_ids)[0]]
    for ordinal, window in enumerate(corpus.windows_by_segment[qa["segment_id"]]):
        pieces.append(modules["window_id"].weight[ordinal:ordinal + 1])
        vectors = cache.window(window["window_id"], max_triplets_per_window)
        if len(vectors):
            pieces.append(modules["adapter"](torch.from_numpy(vectors).cuda()))
    pieces.append(modules["answer_start"].weight)
    return torch.cat(pieces, dim=0).to(torch.bfloat16).unsqueeze(0)


def generate_window_indices(model: Any, modules: Any, context: Any) -> list[int]:
    """Greedy constrained decoding of eight unique window ids."""
    import torch

    selected: list[int] = []
    total_length = context.shape[1]
    attention = torch.ones((1, total_length), dtype=torch.long, device="cuda")
    outputs = model.get_base_model().model(inputs_embeds=context, attention_mask=attention,
        use_cache=True, return_dict=True)
    for step in range(TOP_K):
        logits = modules["output"](outputs.last_hidden_state[:, -1].float())[0]
        if selected:
            logits[torch.tensor(selected, device="cuda")] = -torch.inf
        choice = int(logits.argmax().item()); selected.append(choice)
        if step + 1 < TOP_K:
            token = modules["window_id"].weight[choice:choice + 1].to(torch.bfloat16).unsqueeze(0)
            total_length += 1
            attention = torch.ones((1, total_length), dtype=torch.long, device="cuda")
            outputs = model.get_base_model().model(inputs_embeds=token, attention_mask=attention,
                past_key_values=outputs.past_key_values, use_cache=True, return_dict=True)
    return selected


def run_dir(examples: int, seed: int) -> Path:
    return OUT / f"qwen3_5_9b_lora_triplet_sequences_n{examples}_s{seed}"


def train(examples: int, epochs: int, seed: int, accumulation: int, learning_rate: float,
          max_triplets_per_window: int, checkpoint_every: int) -> None:
    import torch
    import torch.nn.functional as F

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    corpus = FrozenCorpus(); cache = TripletCache()
    qas = list(corpus.qas_for_split("train")); random.Random(seed).shuffle(qas)
    if examples > 0:
        qas = qas[:examples]
    destination = run_dir(len(qas), seed); destination.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(); modules = build_modules(); model.train(); modules.train()
    parameters = [p for p in model.parameters() if p.requires_grad] + list(modules.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=.01)
    history_path = destination / "loss_history.csv"
    losses: list[float] = []; lengths: list[int] = []; optimizer_step = 0; started = time.time()
    optimizer.zero_grad(set_to_none=True)
    with history_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "micro_step", "optimizer_step", "sample_id",
                                                      "ce_loss", "tokens", "elapsed_sec"])
        writer.writeheader(); stream.flush()
        micro_step = 0
        for epoch in range(epochs):
            for qa in qas:
                micro_step += 1
                logits, targets, length = forward_example(model, modules, tokenizer, cache, corpus, qa,
                                                            max_triplets_per_window)
                loss = F.cross_entropy(logits, targets)
                (loss / accumulation).backward()
                value = float(loss.detach()); losses.append(value); lengths.append(length)
                update = micro_step % accumulation == 0 or micro_step == epochs * len(qas)
                if update:
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); optimizer_step += 1
                writer.writerow({"epoch": epoch + 1, "micro_step": micro_step,
                    "optimizer_step": optimizer_step, "sample_id": qa["sample_id"], "ce_loss": value,
                    "tokens": length, "elapsed_sec": time.time() - started})
                stream.flush()
                if micro_step % 10 == 0:
                    print(f"epoch={epoch+1}/{epochs} example={micro_step}/{epochs*len(qas)} "
                          f"ce={np.mean(losses[-50:]):.4f} tokens={length}", flush=True)
                if checkpoint_every and update and optimizer_step % checkpoint_every == 0:
                    checkpoint = destination / "checkpoint_last"; checkpoint.mkdir(exist_ok=True)
                    model.save_pretrained(checkpoint / "lora_adapter")
                    torch.save(modules.state_dict(), checkpoint / "soft_token_modules.pt")
                    dump_json(checkpoint / "state.json", {"micro_step": micro_step,
                        "optimizer_step": optimizer_step, "mean_ce_50": float(np.mean(losses[-50:]))})
    model.save_pretrained(destination / "lora_adapter"); tokenizer.save_pretrained(destination / "lora_adapter")
    torch.save(modules.state_dict(), destination / "soft_token_modules.pt")
    dump_json(destination / "train_metrics.json", {
        "model": MODEL_ID, "revision": MODEL_REVISION, "text_model": TEXT_MODEL,
        "train_examples": len(qas), "epochs": epochs, "seed": seed, "top_k": TOP_K,
        "input": "question + 90 x (learned window-id separator + deduplicated ModernBERT triplet tokens)",
        "adapter": "Linear(1024,4096) + GELU + LayerNorm(4096)",
        "objective": "ordinary autoregressive cross entropy over 90 window ids",
        "gradient_accumulation": accumulation, "learning_rate": learning_rate,
        "max_triplets_per_window": max_triplets_per_window or None,
        "final_ce_50": float(np.mean(losses[-50:])), "minimum_ce": float(min(losses)),
        "tokens": {"min": min(lengths), "median": float(np.median(lengths)), "max": max(lengths)},
        "optimizer_steps": optimizer_step, "elapsed_sec": time.time() - started,
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dataset_hash": (DATASET / "dataset_hash.txt").read_text().strip(),
        "loss_history": str(history_path),
    })
    print(destination, flush=True)


def evaluate_checkpoint(checkpoint: Path, split: str, limit: int | None,
                        max_triplets_per_window: int) -> None:
    import torch
    import torch.nn.functional as F

    corpus = FrozenCorpus(); cache = TripletCache()
    model, tokenizer = load_model(False, checkpoint / "lora_adapter")
    modules = build_modules()
    modules.load_state_dict(torch.load(checkpoint / "soft_token_modules.pt", weights_only=True))
    model.eval(); modules.eval()
    qas = corpus.qas_for_split(split)
    if limit is not None:
        qas = qas[:limit]
    partial_path = checkpoint / f"evaluation_{split}.predictions.jsonl"
    progress_path = checkpoint / f"evaluation_{split}.progress.json"
    rows: list[dict[str, Any]] = []
    if partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    completed = {row["sample_id"] for row in rows}
    pending = [qa for qa in qas if qa["sample_id"] not in completed]
    losses = [float(row["ce_loss"]) for row in rows]; started = time.time()
    stream = partial_path.open("a")
    with torch.inference_mode(), stream:
        for qa in pending:
            teacher_logits, targets, tokens = forward_example(model, modules, tokenizer, cache, corpus, qa,
                                                                max_triplets_per_window)
            ce = float(F.cross_entropy(teacher_logits, targets)); losses.append(ce)
            context = context_embeddings(model, modules, tokenizer, cache, corpus, qa,
                                         max_triplets_per_window)
            generated = generate_window_indices(model, modules, context)
            chronological = sorted(generated)
            short_ids = [f"w{index:03d}" for index in chronological]
            target = target_window_indices(corpus, qa)
            metric = evaluate_selection(corpus, qa, short_ids)
            rows.append({"sample_id": qa["sample_id"], "generated_order": generated,
                "selected": chronological, "target": target, "exact_match": generated == target,
                "set_exact_match": set(generated) == set(target), "ce_loss": ce, "tokens": tokens, **metric})
            stream.write(json.dumps(rows[-1], ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            processed = len(rows)
            progress = {"status": "running", "split": split, "checkpoint": str(checkpoint),
                "processed": processed, "total": len(qas), "progress": processed / len(qas),
                "validation_ce_running": float(np.mean(losses)),
                "validation_ce_last_50": float(np.mean(losses[-50:])),
                "evidence_component_recall_running": float(np.mean(
                    [x["evidence_component_recall"] for x in rows])),
                "elapsed_sec_this_process": time.time() - started}
            dump_json(progress_path, progress)
            if processed % 10 == 0:
                print(f"{split} {processed}/{len(qas)} ce={np.mean(losses[-50:]):.4f} "
                      f"component_recall={np.mean([x['evidence_component_recall'] for x in rows[-50:]]):.4f}",
                      flush=True)
    keys = ("precision", "recall", "f1", "canonical_recall", "evidence_component_recall", "selected_seconds")
    aggregate = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    aggregate.update({"split": split, "qas": len(rows), "top_k": TOP_K,
        "validation_ce": float(np.mean(losses)),
        "exact_match": float(np.mean([row["exact_match"] for row in rows])),
        "set_exact_match": float(np.mean([row["set_exact_match"] for row in rows])),
        "unique_valid_id_rate": 1.0,
        "elapsed_sec": time.time() - started,
        "checkpoint": str(checkpoint),
        "dataset_hash": (DATASET / "dataset_hash.txt").read_text().strip()})
    cosine_path = HERE / "output/phase3_modernbert_soft_tokens/cosine_triplets_official_validation.json"
    comparison = None
    if split == "official_validation" and cosine_path.exists():
        cosine = json.loads(cosine_path.read_text())["aggregate"]
        comparison = {"baseline": str(cosine_path), "baseline_aggregate": cosine,
            "delta": {key: aggregate[key] - float(cosine[key])
                      for key in ("recall", "canonical_recall", "evidence_component_recall")}}
    destination = checkpoint / f"evaluation_{split}.json"
    dump_json(destination, {"aggregate": aggregate, "cosine_comparison": comparison, "predictions": rows})
    dump_json(progress_path, {"status": "complete", "processed": len(rows), "total": len(qas),
        "progress": 1.0, "result": str(destination), "aggregate": aggregate})
    print(json.dumps({"aggregate": aggregate, "cosine_comparison": comparison}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-embeddings"); prep.add_argument("--batch-size", type=int, default=512)
    prep.add_argument("--device", default="cuda:0")
    train_p = sub.add_parser("train"); train_p.add_argument("--examples", type=int, default=0)
    train_p.add_argument("--epochs", type=int, default=1); train_p.add_argument("--seed", type=int, default=17)
    train_p.add_argument("--accumulation", type=int, default=8)
    train_p.add_argument("--learning-rate", type=float, default=2e-5)
    train_p.add_argument("--max-triplets-per-window", type=int, default=0)
    train_p.add_argument("--checkpoint-every", type=int, default=250)
    eval_p = sub.add_parser("evaluate"); eval_p.add_argument("--checkpoint", type=Path, required=True)
    eval_p.add_argument("--split", choices=("internal_dev", "official_validation"),
                        default="official_validation")
    eval_p.add_argument("--limit", type=int)
    eval_p.add_argument("--max-triplets-per-window", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare-embeddings":
        prepare_embeddings(args.batch_size, args.device)
    elif args.command == "train":
        train(args.examples, args.epochs, args.seed, args.accumulation, args.learning_rate,
              args.max_triplets_per_window, args.checkpoint_every)
    else:
        evaluate_checkpoint(args.checkpoint, args.split, args.limit, args.max_triplets_per_window)


if __name__ == "__main__":
    main()
