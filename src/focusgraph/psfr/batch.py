"""Resumable benchmark PSFR selection, one in-memory feature extraction per video."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

from focusgraph.qa.runner import digest, write_json
from focusgraph.selector.retrieval import candidate_frames, selected_clips
from .selection_psfr import select


def load_predictions(path: Path, benchmark: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        video_id = row["ep_id"] if benchmark == "findingdory" else row["video_uid"]
        question_id = str(row["ordinal"] if benchmark == "findingdory" else row["qid"])
        if question_id in seen:
            raise ValueError(f"duplicate prediction ID {question_id}")
        seen.add(question_id)
        grouped[video_id].append(row)
    return grouped


def main(args: argparse.Namespace) -> None:
    from .pipeline import compute_scores_from_video

    if args.budget <= 0 or not 0.0 <= args.factor <= 1.0:
        raise ValueError("budget must be positive and factor must be in [0, 1]")

    grouped = load_predictions(args.predictions, args.benchmark)
    if args.video_id:
        grouped = {video_id: rows for video_id, rows in grouped.items()
                   if video_id == args.video_id}
        if not grouped:
            raise ValueError("requested video ID is absent from predictions")
    annotations = None
    if args.benchmark == "hourvideo":
        if args.graphs_dir is None or args.annotations is None:
            raise ValueError("HourVideo needs --graphs-dir and --annotations")
        document = json.loads(args.annotations.read_text(encoding="utf-8"))
        annotations = {question["qid"]: question for video in document.values()
                       for question in video["benchmark_dataset"]}
    protocol = {"benchmark": args.benchmark, "predictions_sha256": digest(args.predictions),
                "factor": args.factor, "budget": args.budget,
                "selector_input_columns": [0, 1, 2, 3, 4],
                "annotations_sha256": digest(args.annotations) if args.annotations else None}
    protocol_path = args.output_dir / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("resume protocol mismatch")
    write_json(protocol_path, protocol)
    all_results = []
    for video_id, rows in sorted(grouped.items()):
        video = args.video_dir / f"{video_id}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        video_sha256 = digest(video)
        graph_sha256 = None
        if args.benchmark == "hourvideo":
            graph_path = args.graphs_dir / f"{video_id}.json"
            graph_sha256 = digest(graph_path)
        result_paths = [args.output_dir / "results" / (
            f"{row['ordinal']:05d}.json" if args.benchmark == "findingdory"
            else f"{row['qid']}.json") for row in rows]
        if all(path.is_file() for path in result_paths):
            for path in result_paths:
                saved = json.loads(path.read_text())
                if (saved.get("source_video_sha256") != video_sha256 or
                        saved.get("graph_sha256") != graph_sha256):
                    raise ValueError(f"source media or graph changed since selection: {path}")
                all_results.append(saved)
            continue
        capture = cv2.VideoCapture(str(video))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        expected_fps = 1.0 if args.benchmark == "findingdory" else 0.5
        if abs(fps - expected_fps) > 1e-4:
            raise ValueError(f"FPS mismatch for {video_id}: {fps} != {expected_fps}")
        payload = compute_scores_from_video(video)
        raw = np.asarray(payload["scores"], dtype=np.float32)
        hist = np.asarray(payload["hsv_hists"], dtype=np.float32)
        if raw.shape != (payload["num_frames"], 6) or hist.shape != (len(raw), 432):
            raise ValueError(f"invalid PSFR feature shape for {video_id}")
        if not np.isfinite(raw).all() or not np.isfinite(hist).all():
            raise ValueError(f"nonfinite PSFR features for {video_id}")
        windows = None
        if args.benchmark == "hourvideo":
            graph = json.loads(graph_path.read_text())
            if graph["frame_count"] != len(raw) or graph["fps"] != 0.5 or len(graph["windows"]) != 90:
                raise ValueError(f"HourVideo graph and video disagree for {video_id}")
            windows = graph["windows"]
        for row, result_path in zip(rows, result_paths):
            if result_path.is_file():
                saved = json.loads(result_path.read_text())
                if (saved.get("source_video_sha256") != video_sha256 or
                        saved.get("graph_sha256") != graph_sha256):
                    raise ValueError(f"source media or graph changed since selection: {result_path}")
                all_results.append(saved)
                continue
            scores = (row["similarity_scores_90"] if args.benchmark == "findingdory"
                      else row["similarity"]["scores_90"])
            clips = selected_clips(scores, args.factor)
            if args.benchmark == "findingdory":
                candidates = candidate_frames(clips, len(raw))
                fallback = False
                columns = [0, 1, 2, 3, 4]
            else:
                candidates = sorted({frame for clip in clips for frame in range(
                    windows[clip]["original_source_start_frame"],
                    windows[clip]["original_source_end_frame"])})
                fallback = not candidates
                if fallback:
                    candidates = list(range(len(raw)))
                columns = [0, 1, 2, 3, 4]
            if args.benchmark == "findingdory":
                selected = select(raw[:, columns], hist, candidates,
                                  max_frames=args.budget) if candidates else []
            else:
                local = select(raw[candidates][:, columns], hist[candidates],
                               list(range(len(candidates))), max_frames=args.budget) if candidates else []
                selected = [candidates[index] for index in local]
            if selected != sorted(set(selected)) or len(selected) > args.budget:
                raise ValueError("PSFR output violates budget or order")
            if args.benchmark == "findingdory":
                qa_frames = selected
                result = {"ordinal": row["ordinal"], "ep_id": video_id,
                          "question": row["question"]}
            else:
                question_id = row["qid"]
                annotation = annotations[question_id]
                if annotation["video_uid"] != video_id or annotation["question"] != row["question"]:
                    raise ValueError("HourVideo prediction/annotation identity mismatch")
                qa_frames = selected
                if annotation["task"] == "reasoning/predictive":
                    h, m, s = map(int, annotation["relevant_timestamps"].split("-")[0].strip().split(":"))
                    cutoff = h * 3600 + m * 60 + s
                    qa_frames = [index for index in selected if index / 0.5 <= cutoff]
                result = {"qid": question_id, "video_uid": video_id,
                          "question": row["question"]}
            result.update({"selected_clip_ids": clips, "candidate_frame_count": len(candidates),
                           "fallback_full_video": fallback,
                           "selected_frame_indices": selected, "qa_frame_indices": qa_frames,
                           "timestamps_seconds": [index / (1.0 if args.benchmark == "findingdory" else 0.5)
                                                  for index in selected],
                           "factor": args.factor, "budget": args.budget,
                           "selector_input_columns": columns,
                           "source_video_sha256": video_sha256, "graph_sha256": graph_sha256})
            write_json(result_path, result)
            all_results.append(result)
    key = (lambda row: row["ordinal"] if args.benchmark == "findingdory" else row["qid"])
    all_results.sort(key=key)
    selection_path = args.output_dir / "selections.jsonl"
    temporary = selection_path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                 for row in all_results), encoding="utf-8")
    temporary.replace(selection_path)
    summary = {"benchmark": args.benchmark, "questions": len(all_results),
               "videos": len(grouped), "factor": args.factor,
               "selection_path": str(selection_path)}
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", choices=("findingdory", "hourvideo"), required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Selector predictions in JSONL, including 90 similarity scores")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--graphs-dir", type=Path, help="Generated HourVideo 90-window graphs")
    parser.add_argument("--annotations", type=Path, help="HourVideo dev_v1.0_annotations.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=float, default=0.3)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--video-id", help="Restrict a smoke run to one video ID")
