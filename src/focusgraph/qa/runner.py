"""Resumable, path-explicit final QA over preselected source frames."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .findingdory import messages as fd_messages, parse_response, relaxed_match
from .hourvideo import content as hv_content, letterbox_images, parse_option
from .runtime import OpenRouterQA, Qwen25VL, read_frames


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_selections(path: Path, key: str) -> dict[str, dict]:
    if path.suffix == ".jsonl":
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    else:
        values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError("selections must be a JSON array or JSONL")
    result = {}
    for item in values:
        identity = str(item[key])
        frames = item.get("selected_frame_indices", item.get("psfr_selected_frame_indices"))
        if frames is None:
            raise ValueError(f"missing selected frame indices for {identity}")
        if identity in result or frames != sorted(set(frames)) or len(frames) > 8:
            raise ValueError(f"duplicate ID or invalid selected frames: {identity}")
        result[identity] = {**item, "selected_frame_indices": frames}
    return result


def findingdory(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    annotations = pq.read_table(args.annotations).to_pylist()
    for ordinal, row in enumerate(annotations):
        row["ordinal"] = ordinal
        row["answer_groups"] = ast.literal_eval(row["answer"])
    selections = load_selections(args.selections, "ordinal")
    if len(annotations) != args.expected_questions:
        raise ValueError("FindingDory annotation count differs from configured protocol")
    if args.video_id:
        annotations = [row for row in annotations if row["ep_id"] == args.video_id]
        if not annotations:
            raise ValueError("requested FindingDory episode is absent from annotations")
    if set(selections) != {str(row["ordinal"]) for row in annotations}:
        raise ValueError("FindingDory selection ordinals do not align with annotations")
    rows = annotations[:args.limit or None]
    for row in rows:
        selection = selections[str(row["ordinal"])]
        if selection["ep_id"] != row["ep_id"] or selection["question"] != row["question"]:
            raise ValueError(f"annotation/selection mismatch at {row['ordinal']}")
        if not (args.video_dir / f"{row['ep_id']}.mp4").is_file():
            raise FileNotFoundError(row["ep_id"])
    protocol = {"benchmark": "findingdory", "annotations_sha256": digest(args.annotations),
                "selections_sha256": digest(args.selections), "model": args.model,
                "revision": args.model_revision, "backend": args.backend,
                "generation_budget": args.max_new_tokens,
                "reasoning": args.reasoning if args.backend == "openrouter" else None,
                "endpoint": args.endpoint if args.backend == "openrouter" else None,
                "questions": len(rows), "metric": "relaxed_group_match"}
    if args.dry_run:
        print(json.dumps({"preflight": "ok", **protocol}, sort_keys=True))
        return
    output = args.output_dir
    existing_protocol = output / "protocol.json"
    if existing_protocol.exists() and json.loads(existing_protocol.read_text()) != protocol:
        raise ValueError("resume protocol mismatch")
    write_json(existing_protocol, protocol)
    backend = (Qwen25VL(args.model, args.model_revision) if args.backend == "local"
               else OpenRouterQA(args.model, endpoint=args.endpoint,
                                 api_key_env=args.api_key_env, reasoning=args.reasoning))
    results = []
    for row in rows:
        ordinal = row["ordinal"]
        path = output / "results" / f"{ordinal:05d}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["ordinal"] != ordinal or result["question"] != row["question"]:
                raise ValueError("saved prediction identity mismatch")
        else:
            selection = selections[str(ordinal)]
            indices = selection["selected_frame_indices"]
            video = args.video_dir / f"{row['ep_id']}.mp4"
            images = read_frames(video, indices, findingdory_size=True)
            parts = fd_messages(row["question"], indices, images)[0]["content"]
            if args.backend == "local":
                raw = backend.generate(parts, max_new_tokens=args.max_new_tokens)
                metadata = {}
            else:
                raw, metadata = backend.generate(parts, max_tokens=args.max_new_tokens)
            parsed_groups, parsed = parse_response(raw)
            result = {"ordinal": ordinal, "ep_id": row["ep_id"],
                      "question": row["question"], "selected_frame_indices": indices,
                      "raw_response": raw, "parsed_response": parsed,
                      "predicted_frame_indices": parsed_groups,
                      "parse_success": parsed is not None,
                      "relaxed_match": relaxed_match(parsed_groups, row["answer_groups"]),
                      "high_level_category": row["high_level_category"], **metadata}
            write_json(path, result)
        results.append(result)
    summary = {"complete": len(results) == len(annotations), "processed": len(results),
               "expected": len(annotations), "relaxed_accuracy": (
                   sum(row["relaxed_match"] for row in results) / len(results) if results else 0.0)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


def hourvideo(args: argparse.Namespace) -> None:
    import yaml

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    rows = [question for video in annotations.values() for question in video["benchmark_dataset"]]
    selections = load_selections(args.selections, "qid")
    if len(rows) != args.expected_questions:
        raise ValueError("HourVideo dev annotation count differs")
    if args.video_id:
        rows = [row for row in rows if row["video_uid"] == args.video_id]
        if not rows:
            raise ValueError("requested HourVideo video is absent from annotations")
    if set(selections) != {row["qid"] for row in rows}:
        raise ValueError("HourVideo dev question count or selection IDs differ")
    rows = rows[:args.limit or None]
    prompt = yaml.safe_load(args.prompt_file.read_text(encoding="utf-8"))["prompt"]
    for row in rows:
        selected = selections[row["qid"]]
        if selected["video_uid"] != row["video_uid"]:
            raise ValueError("HourVideo video UID mismatch")
        if not (args.video_dir / f"{row['video_uid']}.mp4").is_file():
            raise FileNotFoundError(row["video_uid"])
        if args.frames_dir:
            for index in selected.get("qa_frame_indices", selected["selected_frame_indices"]):
                frame = args.frames_dir / row["video_uid"] / f"frame_{index:06d}.jpg"
                if not frame.is_file():
                    raise FileNotFoundError(frame)
        if row["task"] in {"navigation/room_to_room_image", "navigation/object_retrieval_image",
                           "reasoning/spatial/layout"}:
            for index in range(1, 6):
                if not (args.option_images_dir / row[f"answer_{index}"]).is_file():
                    raise FileNotFoundError(row[f"answer_{index}"])
    protocol = {"benchmark": "hourvideo", "annotations_sha256": digest(args.annotations),
                "selections_sha256": digest(args.selections),
                "prompt_sha256": digest(args.prompt_file), "model": args.model,
                "revision": args.model_revision, "max_new_tokens": args.max_new_tokens,
                "questions": len(rows), "image_size": [512, 384], "fps": 0.5,
                "seed": args.seed, "frames_mode": "indexed_jpeg" if args.frames_dir else "source_video_decode"}
    if args.dry_run:
        print(json.dumps({"preflight": "ok", **protocol}, sort_keys=True))
        return
    output = args.output_dir
    existing_protocol = output / "protocol.json"
    if existing_protocol.exists() and json.loads(existing_protocol.read_text()) != protocol:
        raise ValueError("resume protocol mismatch")
    write_json(existing_protocol, protocol)
    backend = Qwen25VL(args.model, args.model_revision)
    results = []
    for row in rows:
        qid = row["qid"]
        path = output / "results" / f"{qid}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["qid"] != qid or result["question"] != row["question"]:
                raise ValueError("saved prediction identity mismatch")
        else:
            selection = selections[qid]
            selected = selection["selected_frame_indices"]
            qa_frames = selection.get("qa_frame_indices", selected)
            seed = (args.seed + int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)) % (2**32)
            import numpy as np
            random.seed(seed)
            np.random.seed(seed)
            backend.torch.manual_seed(seed)
            backend.torch.cuda.manual_seed_all(seed)
            if row["task"] == "reasoning/predictive":
                h, m, s = map(int, row["relevant_timestamps"].split("-")[0].strip().split(":"))
                cutoff = h * 3600 + m * 60 + s
                qa_frames = [index for index in selected if index / 0.5 <= cutoff]
            if qa_frames:
                video = args.video_dir / f"{row['video_uid']}.mp4"
                if args.frames_dir:
                    parts = hv_content(row, qa_frames, args.frames_dir / row["video_uid"],
                                       args.option_images_dir, prompt)
                else:
                    decoded = dict(zip(qa_frames, read_frames(video, qa_frames)))
                    parts = hv_content(row, qa_frames, args.video_dir,
                                       args.option_images_dir, prompt, decoded_frames=decoded)
                parts = letterbox_images(parts)
                raw = backend.generate(parts, max_new_tokens=args.max_new_tokens,
                                       temperature=0.1)
            else:
                raw = ""
            predicted = parse_option(raw)
            result = {"qid": qid, "video_uid": row["video_uid"],
                      "question": row["question"], "task": row["task"],
                      "selected_frame_indices": selected, "qa_frame_indices": qa_frames,
                      "qa_timestamps_sec": [index * 2 for index in qa_frames],
                      "raw_response": raw, "answer": predicted, "seed": seed,
                      "correct": predicted == row["correct_answer_label"]}
            write_json(path, result)
        results.append(result)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_task[row["task"]].append(row)
    summary = {"complete": len(results) == len(selections),
               "processed": len(results), "expected": len(selections),
               "accuracy": sum(r["correct"] for r in results) / len(results) if results else 0.0,
               "by_task": {task: sum(r["correct"] for r in entries) / len(entries)
                           for task, entries in sorted(by_task.items())}}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


def add_arguments(parser: argparse.ArgumentParser, benchmark: str) -> None:
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--model-revision", default=(
        "cc594898137f460bfe9f0759e9844b3ce807cfb5" if benchmark == "hourvideo" else None))
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--expected-questions", type=int, default=5870 if benchmark == "findingdory" else 1182)
    parser.add_argument("--limit", type=int, help="Process the first N questions for a smoke run")
    parser.add_argument("--video-id", help="Restrict a smoke run to one episode or video UID")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without loading a model")
    if benchmark == "hourvideo":
        parser.add_argument("--option-images-dir", type=Path, required=True)
        parser.add_argument("--frames-dir", type=Path, help="Optional indexed JPEG frames for exact reference-image reproduction")
        parser.add_argument("--prompt-file", type=Path, required=True)
        parser.add_argument("--seed", type=int, default=2027)
    else:
        parser.add_argument("--backend", choices=("local", "openrouter"), default="local")
        parser.add_argument("--endpoint", default="https://openrouter.ai/api/v1/chat/completions")
        parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
        parser.add_argument("--reasoning", choices=("minimal", "low", "medium", "high"), default="medium")
