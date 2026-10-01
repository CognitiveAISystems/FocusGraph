#!/usr/bin/env python3
"""Combined convergence validation for a FocusGraph GeLM checkpoint.

The evaluator intentionally reports two complementary views on the same fixed
official-validation subset:

* teacher-forced GeLM loss (LM CE + NCE + 10 * weighted saliency BCE);
* greedy answer generation followed by GroundingHEAD inference from the generated
  time-tag hidden states.

The subset is selected by a stable SHA-256 ordering of ``seed:sample_id`` so that
different checkpoints are compared on exactly the same 64 examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from focusgraph.data.canonical_dataset import FrozenCorpus
from . import train_focusgraph_gelm as gelm_source
from . import train_triplet_sequence_selector as triplet_source
from .train_focusgraph_gelm import (
        EXPECTED_DATASET_HASH,
        MAX_QUERIES,
        MODEL_MAX_LENGTH,
        TAG_PATTERN,
        TIME_TOKENS,
        WINDOWS,
        FocusGraphGelmCollator,
        FocusGraphGelmDataset,
        FocusGraphGelmForTraining,
        FrozenFullGraphCache,
        FrozenObjectCache,
        FrozenTripletCache,
        GraphInputModule,
        intervals_to_window_mask,
        load_released_targets,
    )


def fixed_subset(rows: Iterable[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    rows = list(rows)
    if size == 0:
        size = len(rows)
    if size < 0 or size > len(rows):
        raise ValueError(f"subset size {size} is invalid for {len(rows)} available examples")
    return sorted(
        rows,
        key=lambda row: (
            hashlib.sha256(f"{seed}:{row['qa']['sample_id']}".encode()).hexdigest(),
            row["qa"]["sample_id"],
        ),
    )[:size]


def strip_time_tags(text: str) -> str:
    text = re.sub(r"</?T\d+>", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_answer(text: str) -> str:
    text = strip_time_tags(text).lower()
    text = "".join(" " if char in string.punctuation else char for char in text)
    tokens = [token for token in text.split() if token not in {"a", "an", "the"}]
    return " ".join(tokens)


def answer_scores(prediction: str, reference: str) -> tuple[float, float]:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    exact = float(pred_tokens == ref_tokens)
    if not pred_tokens or not ref_tokens:
        return exact, float(pred_tokens == ref_tokens)
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if not common:
        return exact, 0.0
    precision, recall = common / len(pred_tokens), common / len(ref_tokens)
    return exact, 2 * precision * recall / (precision + recall)


def generated_query_positions(token_ids: torch.Tensor,
                              time_token_ids: list[int]) -> tuple[list[tuple[int, int, int]], bool]:
    """Return (query index, open position, close position) and strict tag validity."""
    pairs = []
    any_tag = False
    valid = True
    for query_index in range(MAX_QUERIES):
        starts = torch.where(token_ids == time_token_ids[2 * query_index])[0].tolist()
        ends = torch.where(token_ids == time_token_ids[2 * query_index + 1])[0].tolist()
        any_tag |= bool(starts or ends)
        if not starts and not ends:
            continue
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            valid = False
            continue
        pairs.append((query_index, starts[0], ends[0]))
    return pairs, bool(any_tag and valid and pairs)


def threshold_spans(probabilities: torch.Tensor, factor: float) -> list[list[int]]:
    values = probabilities.detach().float().cpu().flatten()
    if values.numel() != WINDOWS or not torch.isfinite(values).all():
        raise ValueError(f"expected {WINDOWS} finite window probabilities")
    threshold = factor * float(values.max())
    selected = values > threshold
    spans: list[list[int]] = []
    start: int | None = None
    for index, present in enumerate(selected.tolist()):
        if present and start is None:
            start = index
        elif not present and start is not None:
            spans.append([start, index - 1]); start = None
    if start is not None:
        spans.append([start, WINDOWS - 1])
    return spans


def merge_window_spans(spans: list[list[int]], max_gap_seconds: float = 8.0) -> list[list[int]]:
    if not spans:
        return []
    merged = [list(spans[0])]
    for start, end in spans[1:]:
        gap_seconds = max(0, start - merged[-1][1] - 1) * 2.0
        if start <= merged[-1][1] + 1 or gap_seconds < max_gap_seconds:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def spans_to_seconds(spans: list[list[int]]) -> list[list[float]]:
    return [[2.0 * start, min(180.0, 2.0 * (end + 1))] for start, end in spans]


def span_mask(spans: list[list[int]]) -> np.ndarray:
    mask = np.zeros(WINDOWS, dtype=np.bool_)
    for start, end in spans:
        mask[start:end + 1] = True
    return mask


def mask_overlap(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction, target = prediction.astype(bool), target.astype(bool)
    intersection = int(np.logical_and(prediction, target).sum())
    pred_count, target_count = int(prediction.sum()), int(target.sum())
    union = pred_count + target_count - intersection
    return {
        "iou": intersection / union if union else 0.0,
        "iop": intersection / pred_count if pred_count else 0.0,
        "iog": intersection / target_count if target_count else 0.0,
    }


def load_checkpoint(checkpoint: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    required = [checkpoint / "language_model/config.json", checkpoint / "focusgraph_modules.pt"]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("incomplete inference checkpoint: " + ", ".join(missing))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    language_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint / "language_model", local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    time_token_ids = tokenizer.convert_tokens_to_ids(TIME_TOKENS)
    if len(set(time_token_ids)) != len(TIME_TOKENS):
        raise ValueError("checkpoint tokenizer does not contain unique atomic GeLM time tokens")
    model = FocusGraphGelmForTraining(language_model, GraphInputModule(), time_token_ids)
    state = torch.load(checkpoint / "focusgraph_modules.pt", map_location="cpu", weights_only=True)
    graph = {key.removeprefix("graph_input."): value for key, value in state.items()
             if key.startswith("graph_input.")}
    grounding = {key.removeprefix("grounding_module."): value for key, value in state.items()
                 if key.startswith("grounding_module.")}
    model.graph_input.load_state_dict(graph, strict=True)
    model.grounding_module.load_state_dict(grounding, strict=True)
    model.to(device=device, dtype=torch.bfloat16).eval()
    model.language_model.config.use_cache = True
    return model, tokenizer


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


@torch.inference_mode()
def generate_answer(model: Any, tokenizer: Any, batch: dict[str, Any],
                    max_new_tokens: int) -> tuple[list[int], str]:
    inputs, attention, _, answer_starts = model._assemble(
        batch["prefix_ids"], batch["prefix_lengths"], batch["suffix_ids"],
        batch["suffix_lengths"], batch["answer_ids"], batch["answer_lengths"],
        batch["graph_features"], batch["graph_lengths"], batch["window_triplet_counts"])
    prompt_length = answer_starts[0]
    prompt = inputs[:, :prompt_length]
    attention = attention[:, :prompt_length]
    sequences = model.language_model.generate(
        inputs_embeds=prompt,
        attention_mask=attention,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    ids = sequences[0].tolist()
    while ids and ids[0] in {tokenizer.pad_token_id, tokenizer.bos_token_id}:
        ids.pop(0)
    if tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.eos_token_id)]
    return ids, tokenizer.decode(ids, skip_special_tokens=False).strip()


@torch.inference_mode()
def generated_grounding(model: Any, batch: dict[str, Any], generated_ids: list[int],
                        decoded: str) -> dict[str, Any]:
    device = batch["prefix_ids"].device
    token_ids = torch.tensor(generated_ids, dtype=torch.long, device=device)
    pairs, valid = generated_query_positions(token_ids, model.time_token_ids)
    valid = valid and not bool(re.search(r"</?T(?:[6-9]|[1-9]\d+)>", decoded))
    if not valid:
        return {"valid_tags": False, "query_count": len(pairs), "saliency_spans": [],
                "similarity_spans": [], "saliency_scores": [], "similarity_scores": []}

    answer = list(generated_ids)
    eos_id = model.language_model.config.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0]
    if eos_id is not None:
        answer.append(int(eos_id))
    answer_ids = torch.tensor([answer], dtype=torch.long, device=device)
    answer_lengths = torch.tensor([len(answer)], dtype=torch.long, device=device)
    inputs, attention, marker_positions, answer_starts = model._assemble(
        batch["prefix_ids"], batch["prefix_lengths"], batch["suffix_ids"],
        batch["suffix_lengths"], answer_ids, answer_lengths,
        batch["graph_features"], batch["graph_lengths"], batch["window_triplet_counts"])
    hidden = model.language_model.model.language_model(
        inputs_embeds=inputs, attention_mask=attention, use_cache=False,
        return_dict=True).last_hidden_state
    queries = hidden.new_zeros((1, MAX_QUERIES, hidden.shape[-1] * 2))
    query_mask = torch.zeros((1, MAX_QUERIES), dtype=torch.bool, device=device)
    answer_start = answer_starts[0]
    for query_index, start, end in pairs:
        queries[0, query_index] = torch.cat([
            hidden[0, answer_start + start - 1], hidden[0, answer_start + end - 1]])
        query_mask[0, query_index] = True
    windows = hidden[0, torch.tensor(marker_positions[0], device=device)].unsqueeze(0)
    pred_saliency, image_proj, query_proj = model.grounding_module(
        windows, queries, ~query_mask)
    saliency_scores = pred_saliency[0, :, 0].float()
    image_proj = F.normalize(image_proj.float(), dim=-1)
    query_proj = F.normalize(query_proj.float(), dim=-1)
    similarity = torch.einsum("btd,bsd->bst", image_proj, query_proj) / 0.07
    similarity = similarity[0, query_mask[0]].softmax(-1).mean(0)
    similarity = F.avg_pool1d(similarity[None, None], 3, stride=1, padding=1)[0, 0]
    saliency_spans = merge_window_spans(threshold_spans(saliency_scores, 0.7))
    similarity_spans = merge_window_spans(threshold_spans(similarity, 0.1))
    return {
        "valid_tags": True,
        "query_count": len(pairs),
        "saliency_spans": saliency_spans,
        "similarity_spans": similarity_spans,
        "saliency_scores": saliency_scores.cpu().tolist(),
        "similarity_scores": similarity.cpu().tolist(),
    }


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def summarize(rows: list[dict[str, Any]], checkpoint: Path, seed: int) -> dict[str, Any]:
    valid = [row for row in rows if row["generated_tags_valid"]]
    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_name": checkpoint.name,
        "split": "official_validation",
        "subset_size": len(rows),
        "subset_seed": seed,
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(row["sample_id"] for row in rows).encode()).hexdigest(),
        "teacher_forced": {
            "loss": mean(rows, "teacher_loss"),
            "lm_loss": mean(rows, "teacher_lm_loss"),
            "nce_loss": mean(rows, "teacher_nce_loss"),
            "bce_loss_weighted_x10": mean(rows, "teacher_bce_loss"),
        },
        "generation": {
            "normalized_exact_match": mean(rows, "answer_exact_match"),
            "token_f1": mean(rows, "answer_token_f1"),
            "valid_time_tags_rate": mean(rows, "generated_tags_valid"),
            "mean_generated_tokens": mean(rows, "generated_tokens"),
        },
        "grounding_all_64_missing_tags_score_zero": {
            "saliency_window_miou": mean(rows, "saliency_iou"),
            "saliency_window_miop": mean(rows, "saliency_iop"),
            "saliency_window_miog": mean(rows, "saliency_iog"),
            "saliency_iou_at_0_3": float(np.mean([row["saliency_iou"] >= 0.3 for row in rows])),
            "similarity_window_miou": mean(rows, "similarity_iou"),
            "similarity_window_miop": mean(rows, "similarity_iop"),
            "similarity_window_miog": mean(rows, "similarity_iog"),
            "similarity_iou_at_0_3": float(np.mean([row["similarity_iou"] >= 0.3 for row in rows])),
        },
        "grounding_valid_generated_tags_only": {
            "examples": len(valid),
            "saliency_window_miou": mean(valid, "saliency_iou"),
            "similarity_window_miou": mean(valid, "similarity_iou"),
        },
    }
    return summary


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--triplet-cache-dir", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--subset-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--model-max-length", type=int, default=MODEL_MAX_LENGTH)
    parser.add_argument("--expected-dataset-hash", default=EXPECTED_DATASET_HASH)
    parser.add_argument("--graph-input", choices=("modernbert", "modernbert_full_graph", "modernbert_objects"),
                        default="modernbert")
    parser.add_argument("--object-cache", type=Path)
    parser.add_argument("--full-graph-cache", type=Path)
    parser.add_argument("--modernbert-max-tokens", type=int, default=256)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--wandb-project", default="FocusGraph-GeLM-validation")
    args = parser.parse_args()
    from focusgraph.data import canonical_dataset
    canonical_dataset.OUT = args.corpus_dir
    triplet_source.OUT = args.triplet_cache_dir
    triplet_source.DATASET = args.corpus_dir
    gelm_source.TRAIN_ANN = args.train_json
    gelm_source.VAL_ANN = args.validation_json
    gelm_source.CORPUS_DIR = args.corpus_dir
    if args.model_max_length != MODEL_MAX_LENGTH:
        raise ValueError(f"validator is pinned to model_max_length={MODEL_MAX_LENGTH}")
    if args.graph_input == "modernbert_full_graph" and args.full_graph_cache is None:
        raise ValueError("--full-graph-cache is required for modernbert_full_graph validation")
    if args.graph_input != "modernbert_full_graph" and args.full_graph_cache is not None:
        raise ValueError("--full-graph-cache requires --graph-input=modernbert_full_graph")
    if args.graph_input == "modernbert_objects" and args.object_cache is None:
        raise ValueError("--object-cache is required for modernbert_objects validation")
    if args.graph_input != "modernbert_objects" and args.object_cache is not None:
        raise ValueError("--object-cache requires --graph-input=modernbert_objects")
    dataset_hash = args.corpus_dir / "dataset_hash.txt"
    if dataset_hash.read_text().strip() != args.expected_dataset_hash:
        raise ValueError("canonical dataset hash mismatch")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3.5-9B validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus = FrozenCorpus()
    released = load_released_targets()
    cache = (
        FrozenObjectCache(args.object_cache, args.expected_dataset_hash, args.modernbert_max_tokens)
        if args.graph_input == "modernbert_objects" else
        FrozenFullGraphCache(args.full_graph_cache, args.expected_dataset_hash,
                             args.modernbert_max_tokens)
        if args.graph_input == "modernbert_full_graph" else
        FrozenTripletCache(args.expected_dataset_hash))
    dataset = FocusGraphGelmDataset(corpus, ("official_validation",), released)
    selected = fixed_subset([dataset[index] for index in range(len(dataset))],
                            args.subset_size, args.seed)
    model, tokenizer = load_checkpoint(args.checkpoint, device)
    tokenizer.model_max_length = args.model_max_length
    collator = FocusGraphGelmCollator(tokenizer, corpus, cache, args.model_max_length)

    sample_manifest = [{"ordinal": index, "sample_id": row["qa"]["sample_id"]}
                       for index, row in enumerate(selected)]
    atomic_json(args.output_dir / "fixed_subset.json", sample_manifest)
    predictions_path = args.output_dir / "predictions.jsonl"
    predictions_path.write_text("")
    rows: list[dict[str, Any]] = []
    started = time.time()
    for ordinal, item in enumerate(selected, 1):
        qa, target = item["qa"], item["released"]
        batch = to_device(collator([item]), device)
        with torch.inference_mode():
            teacher = model(**batch)
        generated_ids, generated_text = generate_answer(
            model, tokenizer, batch, args.max_new_tokens)
        grounding = generated_grounding(model, batch, generated_ids, generated_text)
        exact, token_f1 = answer_scores(generated_text, qa["answer"])
        target_mask = intervals_to_window_mask(target["T"]).astype(bool)
        saliency = mask_overlap(span_mask(grounding["saliency_spans"]), target_mask)
        similarity = mask_overlap(span_mask(grounding["similarity_spans"]), target_mask)
        row = {
            "ordinal": ordinal - 1,
            "sample_id": qa["sample_id"],
            "segment_id": qa["segment_id"],
            "category": qa.get("category"),
            "question": qa["question"],
            "reference_answer": qa["answer"],
            "generated_answer": generated_text,
            "generated_answer_without_tags": strip_time_tags(generated_text),
            "generated_tokens": len(generated_ids),
            "answer_exact_match": exact,
            "answer_token_f1": token_f1,
            "generated_tags_valid": float(grounding["valid_tags"]),
            "generated_query_count": grounding["query_count"],
            "reference_intervals": target["T"],
            "reference_evidence_by_tag": target["Evidence"],
            "saliency_intervals": spans_to_seconds(grounding["saliency_spans"]),
            "similarity_intervals": spans_to_seconds(grounding["similarity_spans"]),
            "saliency_scores_90": grounding["saliency_scores"],
            "similarity_scores_90": grounding["similarity_scores"],
            "saliency_iou": saliency["iou"], "saliency_iop": saliency["iop"],
            "saliency_iog": saliency["iog"],
            "similarity_iou": similarity["iou"], "similarity_iop": similarity["iop"],
            "similarity_iog": similarity["iog"],
            "teacher_loss": float(teacher["loss"]),
            "teacher_lm_loss": model.last_losses["lm_loss"],
            "teacher_nce_loss": model.last_losses["nce_loss"],
            "teacher_bce_loss": model.last_losses["bce_loss"],
        }
        rows.append(row)
        with predictions_path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"validated={ordinal}/{len(selected)} id={qa['sample_id']} "
              f"tf={row['teacher_loss']:.4f} f1={token_f1:.3f} "
              f"tags={bool(row['generated_tags_valid'])} sim_iou={similarity['iou']:.3f}",
              flush=True)

    source_checkpoint = args.checkpoint
    source_marker = args.checkpoint / "source_checkpoint.txt"
    if source_marker.is_file():
        source_checkpoint = Path(source_marker.read_text().strip())
    summary = summarize(rows, source_checkpoint, args.seed)
    summary["graph_input"] = args.graph_input
    summary["inference_snapshot"] = str(args.checkpoint)
    summary["elapsed_seconds"] = time.time() - started
    ranked = sorted(rows, key=lambda row: (row["answer_token_f1"] + row["similarity_iou"],
                                           row["sample_id"]))
    review = {
        "worst": ranked[:8],
        "best": list(reversed(ranked[-8:])),
        "ranking": "answer_token_f1 + similarity_window_iou",
    }
    atomic_json(args.output_dir / "summary.json", summary)
    atomic_json(args.output_dir / "best_worst.json", review)
    if args.wandb_offline:
        os.environ["WANDB_MODE"] = "offline"
        import wandb
        run = wandb.init(project=args.wandb_project,
                         name=f"combined-val-{args.checkpoint.name}-n{len(rows)}-s{args.seed}",
                         dir=str(args.output_dir / "wandb"), config={
                             "checkpoint": str(args.checkpoint), "subset_size": len(rows),
                             "seed": args.seed, "split": "official_validation",
                             "graph_input": args.graph_input})
        flat = {
            "val/teacher_loss": summary["teacher_forced"]["loss"],
            "val/lm_loss": summary["teacher_forced"]["lm_loss"],
            "val/nce_loss": summary["teacher_forced"]["nce_loss"],
            "val/bce_loss_weighted_x10": summary["teacher_forced"]["bce_loss_weighted_x10"],
            "val/answer_exact_match": summary["generation"]["normalized_exact_match"],
            "val/answer_token_f1": summary["generation"]["token_f1"],
            "val/valid_time_tags_rate": summary["generation"]["valid_time_tags_rate"],
            "val/similarity_window_miou": summary["grounding_all_64_missing_tags_score_zero"]["similarity_window_miou"],
            "val/saliency_window_miou": summary["grounding_all_64_missing_tags_score_zero"]["saliency_window_miou"],
        }
        run.log(flat); run.finish()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
