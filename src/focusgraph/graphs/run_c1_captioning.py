#!/usr/bin/env python3
"""Resumable SG-Ego C1 captioning with raw Qwen output preservation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .c1_utils import DEFAULT_MODEL, SGEGO_COMMIT, atomic_write_json, sha256_file

LOGGER = logging.getLogger("focusgraph.c1")


def verify_sgego_checkout(root: Path, expected_commit: str, allow_commit_mismatch: bool) -> None:
    required = [root / "captioning/utils.py", root / "captioning/prompt.txt"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete SG-Ego checkout; missing: {missing}")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != expected_commit and not allow_commit_mismatch:
        raise RuntimeError(f"SG-Ego commit mismatch: expected {expected_commit}, got {commit}")


def load_parse_output(sgego_root: Path):
    sys.path.insert(0, str(sgego_root))
    from captioning.utils import parse_output

    return parse_output


def read_manifest(path: Path, input_dir: Path | None, shard_index: int, shard_count: int) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or "segment_id" not in rows[0] or "video_path" not in rows[0]:
        raise ValueError("Manifest must contain segment_id and video_path columns")
    rows.sort(key=lambda row: row["segment_id"])
    result = []
    for row_index, row in enumerate(rows):
        if row_index % shard_count != shard_index:
            continue
        video_path = Path(row["video_path"])
        if input_dir is not None:
            video_path = input_dir / video_path.name
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing input media: {video_path}")
        result.append({**row, "video_path": str(video_path.resolve())})
    return result


class FramesDataset:
    """Create the official Qwen conversation for a chosen set of video frames."""

    def __init__(
        self,
        video_path: Path,
        prompt: str,
        frame_ids: list[int],
        resolution: int,
        output_frame_ids: list[int] | None = None,
    ):
        import torch

        self.video_path = video_path
        self.prompt = prompt
        self.frame_ids = frame_ids
        self.output_frame_ids = output_frame_ids if output_frame_ids is not None else frame_ids
        if len(self.output_frame_ids) != len(self.frame_ids):
            raise ValueError("output_frame_ids must match frame_ids")
        self.resolution = resolution
        self.reader = None
        self._dataset_base = torch.utils.data.Dataset

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, item: int):
        from torchvision.transforms.functional import resize

        source_frame_id = self.frame_ids[item]
        output_frame_id = self.output_frame_ids[item]
        import decord
        from decord import VideoReader, cpu

        decord.bridge.set_bridge("torch")
        if self.reader is None:
            self.reader = VideoReader(str(self.video_path), ctx=cpu(0))
        image = self.reader[source_frame_id].permute(2, 0, 1)
        image = resize(image, self.resolution)
        return str(output_frame_id), [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]


def collate_fn(batch):
    return [item_id for item_id, _ in batch], [conversation for _, conversation in batch]


def generated_token_count(token_ids, eos_token_id) -> int:
    eos_ids = set(eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]) if eos_token_id is not None else set()
    for index, token_id in enumerate(token_ids.tolist()):
        if token_id in eos_ids:
            return index
    return len(token_ids)


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def segment_seed(base_seed: int, segment_id: str) -> int:
    digest = hashlib.sha256(segment_id.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "big")) % (2**31)


def load_existing(final_path: Path, partial_path: Path) -> dict:
    source = final_path if final_path.is_file() else partial_path
    if not source.is_file():
        return {}
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(not isinstance(value, dict) for value in data.values()):
        raise ValueError(f"Invalid caption checkpoint schema: {source}")
    return data


def model_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


def process_segment(args, row, processor, model, parse_output, prompt: str, device: str) -> dict:
    import torch
    segment_id = row["segment_id"]
    video_path = Path(row["video_path"])
    final_path = args.output_dir / f"{segment_id}.json"
    partial_path = args.output_dir / ".partial" / f"{segment_id}.json"
    provenance_path = args.output_dir / "provenance" / f"{segment_id}.json"
    success_path = args.output_dir / "success" / f"{segment_id}.success.json"

    import decord
    from decord import VideoReader, cpu

    decord.bridge.set_bridge("torch")
    reader = VideoReader(str(video_path), ctx=cpu(0))
    source_frame_count = len(reader)
    del reader
    expected_source_frames = int(row.get("source_frame_count") or source_frame_count)
    if source_frame_count != expected_source_frames:
        raise RuntimeError(
            f"{segment_id}: manifest expects {expected_source_frames} source frames, "
            f"decoded {source_frame_count}"
        )

    source_frame_start = int(row.get("source_frame_start") or 0)
    source_frame_end = int(row.get("source_frame_end") or source_frame_count)
    if not 0 <= source_frame_start < source_frame_end <= source_frame_count:
        raise RuntimeError(
            f"{segment_id}: invalid source frame range "
            f"[{source_frame_start}, {source_frame_end}) for {source_frame_count} frames"
        )
    chunk_frame_count = source_frame_end - source_frame_start
    expected_frames = int(row.get("frame_count") or chunk_frame_count)
    if chunk_frame_count != expected_frames:
        raise RuntimeError(
            f"{segment_id}: manifest expects {expected_frames} chunk frames, "
            f"range contains {chunk_frame_count}"
        )

    existing = load_existing(final_path, partial_path)
    target_frame_ids = list(range(chunk_frame_count))
    if args.frame_limit is not None:
        target_frame_ids = target_frame_ids[: args.frame_limit]
    missing_frame_ids = [index for index in target_frame_ids if str(index) not in existing]
    if success_path.is_file() and not missing_frame_ids:
        LOGGER.info("SKIP completed %s", segment_id)
        return {"segment_id": segment_id, "status": "skipped", "frames": len(target_frame_ids), "seconds": 0.0}

    current_seed = segment_seed(args.seed, segment_id)
    seed_everything(current_seed)
    started = time.monotonic()
    LOGGER.info("START %s: total=%d existing=%d missing=%d seed=%d", segment_id, len(target_frame_ids), len(existing), len(missing_frame_ids), current_seed)

    if missing_frame_ids:
        source_frame_ids = [source_frame_start + frame_id for frame_id in missing_frame_ids]
        dataset = FramesDataset(
            video_path,
            prompt,
            source_frame_ids,
            args.resolution,
            output_frame_ids=missing_frame_ids,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            drop_last=False,
        )
        for batch_index, (frame_ids, conversations) in enumerate(loader, start=1):
            inputs = processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"padding": True, "padding_side": "left"},
                enable_thinking=False,
            ).to(device)
            autocast_context = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
            with autocast_context, torch.inference_mode():
                if hasattr(model, "model") and hasattr(model.model, "rope_deltas"):
                    model.model.rope_deltas = None
                generation_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "repetition_penalty": args.repetition_penalty,
                    "pad_token_id": processor.tokenizer.eos_token_id,
                    "do_sample": args.do_sample,
                }
                if args.do_sample:
                    generation_kwargs.update(temperature=args.temperature, top_p=args.top_p)
                generated_ids = model.generate(**inputs, **generation_kwargs)
            trimmed = [output[len(input_ids) :] for input_ids, output in zip(inputs["input_ids"], generated_ids)]
            raw_outputs = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for frame_id, raw, token_ids in zip(frame_ids, raw_outputs, trimmed):
                existing[str(frame_id)] = {
                    "raw": raw,
                    "parsed": parse_output(raw),
                    "output_tokens": generated_token_count(token_ids, processor.tokenizer.eos_token_id),
                }
            if batch_index % args.checkpoint_every_batches == 0:
                atomic_write_json(partial_path, existing)
            elapsed = time.monotonic() - started
            LOGGER.info("PROGRESS %s: %d/%d frames %.2f frames/s", segment_id, len(existing), len(target_frame_ids), len(existing) / max(elapsed, 1e-6))

    expected_keys = {str(index) for index in target_frame_ids}
    missing = sorted(expected_keys - existing.keys(), key=int)
    if missing:
        atomic_write_json(partial_path, existing)
        raise RuntimeError(f"{segment_id}: missing {len(missing)} captioned frames")
    final_data = {key: existing[key] for key in sorted(expected_keys, key=int)}
    atomic_write_json(final_path, final_data)
    partial_path.unlink(missing_ok=True)
    elapsed = time.monotonic() - started
    provenance = {
        "schema_version": "focusgraph.c1-caption-provenance.v1",
        "segment_id": segment_id,
        "video_path": str(video_path),
        "video_sha256": row.get("media_sha256") or sha256_file(video_path),
        "frame_count": len(target_frame_ids),
        "source_frame_count": source_frame_count,
        "source_frame_start": source_frame_start,
        "source_frame_end": source_frame_end,
        "model_id": args.model_name,
        "model_revision": model_revision(model),
        "sgego_commit": args.sgego_commit,
        "prompt_path": str(args.prompt_file.resolve()),
        "prompt_sha256": sha256_file(args.prompt_file),
        "generation": {
            "do_sample": args.do_sample,
            "seed": current_seed,
            "base_seed": args.seed,
            "temperature": args.temperature if args.do_sample else None,
            "top_p": args.top_p if args.do_sample else None,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "resolution": args.resolution,
            "thinking": False,
        },
        "runtime": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": torch.version.cuda,
            "device": device,
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "wall_seconds": elapsed,
            "frames_per_second": len(target_frame_ids) / max(elapsed, 1e-6),
        },
    }
    atomic_write_json(provenance_path, provenance)
    marker = {
        "schema_version": "focusgraph.c1-success.v1",
        "segment_id": segment_id,
        "frame_count": len(final_data),
        "captions_sha256": sha256_file(final_path),
        "provenance_sha256": sha256_file(provenance_path),
    }
    atomic_write_json(success_path, marker)
    LOGGER.info("DONE %s: %d frames in %.1fs (%.2f frames/s)", segment_id, len(final_data), elapsed, len(final_data) / max(elapsed, 1e-6))
    return {"segment_id": segment_id, "status": "completed", "frames": len(final_data), "seconds": elapsed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sgego-root", type=Path, required=True,
                        help="Separate SG-Ego checkout at the pinned commit")
    parser.add_argument("--sgego-commit", default=SGEGO_COMMIT)
    parser.add_argument("--allow-sgego-commit-mismatch", action="store_true")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-every-batches", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--frame-limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Require 0 <= shard-index < shard-count")
    verify_sgego_checkout(args.sgego_root, args.sgego_commit, args.allow_sgego_commit_mismatch)
    if args.prompt_file is None:
        args.prompt_file = args.sgego_root / "captioning/prompt.txt"
    prompt = args.prompt_file.read_text(encoding="utf-8")
    parse_output = load_parse_output(args.sgego_root)
    rows = read_manifest(args.manifest, args.input_dir, args.shard_index, args.shard_count)
    if not rows:
        LOGGER.info("No manifest rows assigned to shard %d/%d", args.shard_index, args.shard_count)
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    LOGGER.info("Loading %s revision=%s on %s", args.model_name, args.model_revision, args.device)
    model_load_started = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_name, revision=args.model_revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name,
        revision=args.model_revision,
        dtype=torch.bfloat16,
        device_map={"": args.device},
    )
    model.eval()
    LOGGER.info(
        "Loaded %s revision=%s on %s in %.1fs",
        args.model_name,
        args.model_revision,
        args.device,
        time.monotonic() - model_load_started,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        results.append(process_segment(args, row, processor, model, parse_output, prompt, args.device))
    LOGGER.info("Shard complete: %s", json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
