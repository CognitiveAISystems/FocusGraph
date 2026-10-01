#!/usr/bin/env python3
"""FocusGraph-style caption alignment followed by variable-cardinality selector SFT.

Stage 1 freezes Qwen and aligns the MLP by decoding deduplicated graph captions.
Stage 2 unfreezes LoRA and autoregressively decodes JSON with the real number of
canonical evidence windows through Qwen's standard vocabulary/lm_head.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from focusgraph.data.canonical_dataset import FrozenCorpus, dump_json
from . import train_triplet_sequence_selector as triplet_source
from .train_triplet_sequence_selector import (EMBED_DIM, HIDDEN_DIM, MODEL_ID, MODEL_REVISION,
    TEXT_MODEL, TripletCache, load_model, window_triplets)


DATASET: Path | None = None
VIDEO_UID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def build_modules(device: int) -> Any:
    from torch import nn

    return nn.ModuleDict({
        "adapter": nn.Sequential(nn.Linear(EMBED_DIM, HIDDEN_DIM), nn.GELU(), nn.LayerNorm(HIDDEN_DIM)),
        "window_id": nn.Embedding(90, HIDDEN_DIM),
    }).to(f"cuda:{device}").float()


def qwen_core(model: Any) -> Any:
    """Return the Qwen model beneath PEFT, or the already-unwrapped base model."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def text_embeddings(model: Any, tokenizer: Any, text: str) -> Any:
    ids = tokenizer(text, add_special_tokens=True, return_tensors="pt").input_ids.cuda()
    return qwen_core(model).model.get_input_embeddings()(ids)[0]


def target_text_embeddings(model: Any, tokenizer: Any, text: str) -> tuple[Any, list[int]]:
    ids = tokenizer(text, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    import torch
    tensor = torch.tensor(ids, dtype=torch.long, device="cuda")
    return qwen_core(model).model.get_input_embeddings()(tensor), ids


def lm_loss(model: Any, context: Any, target_embeddings: Any, target_ids: list[int]) -> tuple[Any, int]:
    import torch
    import torch.nn.functional as F

    inputs = torch.cat([context, target_embeddings], dim=0).to(torch.bfloat16).unsqueeze(0)
    attention = torch.ones(inputs.shape[:2], dtype=torch.long, device="cuda")
    # Running the conditional-generation wrapper would materialize [sequence, 248k]
    # logits for thousands of context positions. Apply the unchanged Qwen lm_head only
    # to the T causal states that predict the T target tokens.
    base = qwen_core(model)
    output = base.model(inputs_embeds=inputs, attention_mask=attention,
                        use_cache=False, return_dict=True)
    target_count = len(target_ids)
    causal_states = output.last_hidden_state[:, -(target_count + 1):-1]
    logits = base.lm_head(causal_states).float()
    labels = torch.tensor(target_ids, dtype=torch.long, device="cuda").unsqueeze(0)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)), int(inputs.shape[1])


def caption_text(window: dict[str, Any]) -> str:
    return "; ".join(window_triplets(window)) or "<empty>"


def caption_example(model: Any, modules: Any, tokenizer: Any, cache: TripletCache,
                    window: dict[str, Any], max_target_tokens: int) -> tuple[Any, int]:
    import torch

    prompt = text_embeddings(model, tokenizer, "Decode the graph caption from the following FocusGraph tokens.")
    vectors = cache.window(window["window_id"])
    soft = modules["adapter"](torch.from_numpy(vectors).cuda())
    suffix = text_embeddings(model, tokenizer, "\nCaption:")
    target = tokenizer(caption_text(window), add_special_tokens=False).input_ids[:max_target_tokens]
    target.append(tokenizer.eos_token_id)
    target_tensor = torch.tensor(target, dtype=torch.long, device="cuda")
    target_embeddings = qwen_core(model).model.get_input_embeddings()(target_tensor)
    return lm_loss(model, torch.cat([prompt, soft, suffix]), target_embeddings, target)


def evidence_indices(corpus: FrozenCorpus, qa: dict[str, Any]) -> list[int]:
    values = corpus.canonical_target(qa["sample_id"])
    return sorted({corpus.window_by_id[window_id]["window_index"] for window_id in values})


def selection_target(corpus: FrozenCorpus, qa: dict[str, Any]) -> str:
    ids = [f"w{index:03d}" for index in evidence_indices(corpus, qa)]
    return json.dumps({"evidence": ids}, separators=(",", ":"))


def selector_example(model: Any, modules: Any, tokenizer: Any, cache: TripletCache,
                     corpus: FrozenCorpus, qa: dict[str, Any]) -> tuple[Any, int]:
    import torch

    question = qa["question"]
    pieces = [text_embeddings(model, tokenizer,
        "Select every evidence window required to answer the question. "
        "Return one JSON object with key evidence. Question: " + question + "\nWindows:")]
    for ordinal, window in enumerate(corpus.windows_by_segment[qa["segment_id"]]):
        pieces.append(modules["window_id"].weight[ordinal:ordinal + 1])
        vectors = cache.window(window["window_id"])
        if len(vectors):
            pieces.append(modules["adapter"](torch.from_numpy(vectors).cuda()))
    # Repeat the query after the long graph sequence so it remains local to decoding.
    pieces.append(text_embeddings(model, tokenizer,
        "\nQuestion: " + question + "\nOutput only JSON; include the real number of evidence windows:\n"))
    target_embeddings, target_ids = target_text_embeddings(model, tokenizer, selection_target(corpus, qa))
    return lm_loss(model, torch.cat(pieces), target_embeddings, target_ids)


def allreduce_gradients(parameters: list[Any], world_size: int) -> None:
    import torch.distributed as dist

    for parameter in parameters:
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad)
            parameter.grad.div_(world_size)


def save_checkpoint(model: Any, modules: Any, tokenizer: Any, destination: Path,
                    metadata: dict[str, Any]) -> None:
    import torch

    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination / "lora_adapter")
    tokenizer.save_pretrained(destination / "lora_adapter")
    torch.save(modules.state_dict(), destination / "focusgraph_modules.pt")
    dump_json(destination / "state.json", metadata)


def save_caption_only_checkpoint(modules: Any, destination: Path,
                                 metadata: dict[str, Any]) -> None:
    """Save the Combined-compatible graph modules without creating a LoRA artifact."""
    import torch

    destination.mkdir(parents=True, exist_ok=True)
    torch.save(modules.state_dict(), destination / "focusgraph_modules.pt")
    dump_json(destination / "state.json", {**metadata, "lora": False})


def load_frozen_qwen(device: int) -> tuple[Any, Any]:
    """Load plain Qwen for caption-only projector alignment, without PEFT/LoRA."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa")
    model.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    return model, tokenizer


def load_excluded_video_uids(path: Path | None) -> tuple[set[str], str | None]:
    """Load a canonical, duplicate-free UID denylist and return its SHA256."""
    if path is None:
        return set(), None
    raw = path.read_bytes()
    values = [line.strip() for line in raw.decode().splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    invalid = [value for value in values if VIDEO_UID_PATTERN.fullmatch(value) is None]
    if invalid:
        raise ValueError(f"invalid video UID(s) in {path}: {invalid[:3]}")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate video UIDs in {path}")
    if not values:
        raise ValueError(f"empty video UID denylist: {path}")
    return set(values), hashlib.sha256(raw).hexdigest()


def train_stage(name: str, examples: list[dict[str, Any]], example_fn: Any, parameters: list[Any],
                optimizer: Any, per_device_batch_size: int, accumulation: int,
                rank: int, world_size: int,
                history_path: Path, checkpoint_callback: Any | None = None) -> tuple[int, list[float]]:
    import torch

    losses: list[float] = []; optimizer_step = 0; started = time.time()
    optimizer.zero_grad(set_to_none=True)
    with history_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["stage", "rank", "micro_step", "optimizer_step",
            "global_examples_seen", "example_id", "ce_loss", "tokens", "elapsed_sec"])
        writer.writeheader(); stream.flush()
        batches = [examples[start:start + per_device_batch_size]
                   for start in range(0, len(examples), per_device_batch_size)]
        processed = 0
        for micro_step, batch in enumerate(batches, 1):
            batch_losses = []
            batch_tokens = 0
            for example in batch:
                loss, tokens = example_fn(example)
                batch_losses.append(loss)
                batch_tokens += tokens
                losses.append(float(loss.detach()))
            loss = sum(batch_losses) / len(batch_losses)
            (loss / accumulation).backward()
            processed += len(batch)
            update = micro_step % accumulation == 0 or micro_step == len(batches)
            if update:
                allreduce_gradients(parameters, world_size)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); optimizer_step += 1
                if checkpoint_callback is not None:
                    checkpoint_callback(optimizer_step, micro_step, losses)
            example_id = ",".join(example.get("sample_id", example.get("window_id", str(micro_step)))
                                  for example in batch)
            writer.writerow({"stage": name, "rank": rank, "micro_step": micro_step,
                "optimizer_step": optimizer_step, "global_examples_seen": processed * world_size,
                "example_id": example_id, "ce_loss": float(loss.detach()), "tokens": batch_tokens,
                "elapsed_sec": time.time() - started}); stream.flush()
            if micro_step % 10 == 0:
                print(f"rank={rank} stage={name} local={processed}/{len(examples)} "
                      f"step={optimizer_step} ce50={np.mean(losses[-50:]):.4f}", flush=True)
    return optimizer_step, losses


def train(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"]); local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size not in {2, 4}:
        raise RuntimeError(f"training supports two or four GPUs, got {world_size}")
    torch.cuda.set_device(local_rank); dist.init_process_group("nccl")
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed)
    corpus = FrozenCorpus(); cache = TripletCache()
    model, tokenizer = (load_frozen_qwen(local_rank) if args.caption_only
                        else load_model(device=local_rank))
    modules = build_modules(local_rank)
    model.train(); modules.train()
    run = args.output_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)

    excluded_video_uids, exclusion_sha256 = load_excluded_video_uids(args.exclude_video_uids_file)
    if (args.expected_exclusion_list_size
            and len(excluded_video_uids) != args.expected_exclusion_list_size):
        raise ValueError("video UID denylist size mismatch: "
                         f"expected={args.expected_exclusion_list_size}, "
                         f"actual={len(excluded_video_uids)}")
    candidate_caption_windows = [window for window in corpus.windows
                                 if window["split"] == "train" and window_triplets(window)]
    excluded_caption_windows = [window for window in candidate_caption_windows
                                if window["video_uid"] in excluded_video_uids]
    excluded_train_video_uids = {window["video_uid"] for window in excluded_caption_windows}
    if (args.expected_excluded_train_video_uids
            and len(excluded_train_video_uids) != args.expected_excluded_train_video_uids):
        raise ValueError("excluded train video UID count mismatch: "
                         f"expected={args.expected_excluded_train_video_uids}, "
                         f"actual={len(excluded_train_video_uids)}")
    if (args.expected_excluded_train_windows
            and len(excluded_caption_windows) != args.expected_excluded_train_windows):
        raise ValueError("excluded train window count mismatch: "
                         f"expected={args.expected_excluded_train_windows}, "
                         f"actual={len(excluded_caption_windows)}")
    caption_windows = [window for window in candidate_caption_windows
                       if window["video_uid"] not in excluded_video_uids]
    if any(window["video_uid"] in excluded_video_uids for window in caption_windows):
        raise AssertionError("excluded video UID survived caption-window filtering")
    random.Random(args.seed).shuffle(caption_windows)
    if args.caption_examples > 0:
        caption_windows = caption_windows[:args.caption_examples]
    caption_windows = caption_windows[:len(caption_windows) - len(caption_windows) % world_size]
    caption_shard = caption_windows[rank::world_size]

    # Stage 1: standard projector alignment. Qwen and LoRA stay frozen.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    caption_parameters = list(modules["adapter"].parameters())
    caption_optimizer = torch.optim.AdamW(caption_parameters, lr=args.caption_lr, weight_decay=.01)
    caption_fn = lambda window: caption_example(model, modules, tokenizer, cache, window,
                                                 args.max_caption_tokens)
    caption_steps, caption_losses = train_stage("caption", caption_shard, caption_fn,
        caption_parameters, caption_optimizer, args.per_device_batch_size, args.accumulation,
        rank, world_size,
        run / f"caption_loss.rank_{rank}.csv")
    dist.barrier()
    if rank == 0:
        caption_state = {
            "stage": "caption_alignment", "examples": len(caption_windows), "optimizer_steps": caption_steps,
            "mean_ce_50_rank0": float(np.mean(caption_losses[-50:])), "qwen_frozen": True,
            "caption_target": "deduplicated caption_serialization", "max_caption_tokens": args.max_caption_tokens,
            "graph_representation": "one frozen ModernBERT vector per stable-deduplicated triplet",
            "excluded_video_uids_file": (str(args.exclude_video_uids_file.resolve())
                                         if args.exclude_video_uids_file else None),
            "excluded_video_uids_sha256": exclusion_sha256,
            "exclusion_list_video_uids": len(excluded_video_uids),
            "excluded_train_video_uids": len(excluded_train_video_uids),
            "excluded_train_windows": len(excluded_caption_windows),
            "post_filter_overlap": False,
        }
        if args.caption_only:
            save_caption_only_checkpoint(modules, run / "caption_aligned", caption_state)
        else:
            save_checkpoint(model, modules, tokenizer, run / "caption_aligned", caption_state)
    dist.barrier()

    if args.caption_only:
        if rank == 0:
            dump_json(run / "train_metrics.json", {
                **caption_state, "model": MODEL_ID, "revision": MODEL_REVISION,
                "text_model": TEXT_MODEL, "world_size": world_size,
                "per_device_batch_size": args.per_device_batch_size,
                "global_batch_size": world_size * args.per_device_batch_size * args.accumulation,
                "caption_lr": args.caption_lr,
                "dataset_hash": (DATASET / "dataset_hash.txt").read_text().strip(),
                "trainable_module": "adapter only", "lora": False,
            })
        dist.barrier(); dist.destroy_process_group()
        return

    # Stage 2: LoRA + aligned MLP autoregressive vocabulary decoding.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
    selector_qas = list(corpus.qas_for_split("train")); random.Random(args.seed).shuffle(selector_qas)
    if args.selector_examples > 0:
        selector_qas = selector_qas[:args.selector_examples]
    selector_qas = selector_qas[:len(selector_qas) - len(selector_qas) % world_size]
    selector_shard = selector_qas[rank::world_size]
    lora_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    selector_parameters = lora_parameters + list(modules.parameters())
    selector_optimizer = torch.optim.AdamW([
        {"params": lora_parameters, "lr": args.lora_lr},
        {"params": list(modules.parameters()), "lr": args.module_lr}], weight_decay=.01)
    selector_fn = lambda qa: selector_example(model, modules, tokenizer, cache, corpus, qa)
    def checkpoint(step: int, micro: int, losses: list[float]) -> None:
        if step in set(args.checkpoint_steps):
            dist.barrier()
            if rank == 0:
                save_checkpoint(model, modules, tokenizer, run / f"selector_step_{step}", {
                    "stage": "selector", "optimizer_step": step, "global_examples_seen": micro * world_size,
                    "mean_ce_50_rank0": float(np.mean(losses[-50:])),
                    "target": "variable-cardinality canonical evidence JSON"})
            dist.barrier()
    selector_steps, selector_losses = train_stage("selector", selector_shard, selector_fn,
        selector_parameters, selector_optimizer, args.per_device_batch_size, args.accumulation,
        rank, world_size,
        run / f"selector_loss.rank_{rank}.csv", checkpoint)
    dist.barrier()
    if rank == 0:
        save_checkpoint(model, modules, tokenizer, run / "final", {
            "stage": "selector_final", "optimizer_steps": selector_steps,
            "global_examples_seen": len(selector_qas), "mean_ce_50_rank0": float(np.mean(selector_losses[-50:])),
            "target": "variable-cardinality canonical evidence JSON"})
        dump_json(run / "train_metrics.json", {"model": MODEL_ID, "revision": MODEL_REVISION,
            "text_model": TEXT_MODEL, "world_size": world_size, "caption_examples": len(caption_windows),
            "caption_optimizer_steps": caption_steps, "selector_examples": len(selector_qas),
            "selector_optimizer_steps": selector_steps, "caption_lr": args.caption_lr,
            "lora_lr": args.lora_lr, "module_lr": args.module_lr,
            "dataset_hash": (DATASET / "dataset_hash.txt").read_text().strip()})
    dist.barrier(); dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caption-examples", type=int, default=20000)
    parser.add_argument("--selector-examples", type=int, default=0)
    parser.add_argument("--max-caption-tokens", type=int, default=256)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--caption-lr", type=float, default=2e-4)
    parser.add_argument("--lora-lr", type=float, default=2e-5)
    parser.add_argument("--module-lr", type=float, default=2e-5)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=[250])
    parser.add_argument("--caption-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--triplet-cache-dir", type=Path, required=True)
    parser.add_argument("--exclude-video-uids-file", type=Path)
    parser.add_argument("--expected-exclusion-list-size", type=int, default=0)
    parser.add_argument("--expected-excluded-train-video-uids", type=int, default=0)
    parser.add_argument("--expected-excluded-train-windows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    global DATASET
    DATASET = args.corpus_dir
    from focusgraph.data import canonical_dataset
    canonical_dataset.OUT = args.corpus_dir
    triplet_source.OUT = args.triplet_cache_dir
    triplet_source.DATASET = args.corpus_dir
    train(args)


if __name__ == "__main__":
    main()
