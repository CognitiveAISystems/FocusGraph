#!/usr/bin/env python3
"""Run SG-Ego Stage 3 with exact half-open FocusGraph windows."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .c1_utils import SGEGO_COMMIT, atomic_write_json
from .c3_utils import (
    EMPTY_GRAPH,
    FPS,
    POLICIES,
    completed,
    completed_exact_count,
    exact_count_window_ranges,
    sha256_file,
    validate_frame_graphs,
    validate_window_graph,
    window_ranges,
)


LOGGER = logging.getLogger("focusgraph.c3")
PIPELINE_VERSION = "focusgraph.sgego-c3-window-graphs.v2"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
DINO_REPOSITORY_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
IOU_TEMPORARY_BUDGET_BYTES = 256 * 1024 * 1024


def memory_bounded_iou(grounding_masks, tracking_masks):
    """Exact pairwise mask IoU without materializing G*T*H*W at once."""
    import torch

    grounding_masks = grounding_masks.bool()
    tracking_masks = tracking_masks.bool()
    grounding_count = grounding_masks.shape[0]
    tracking_count = tracking_masks.shape[0]
    pixels = grounding_masks.shape[1] * grounding_masks.shape[2]
    tracking_chunk = max(1, IOU_TEMPORARY_BUDGET_BYTES // max(1, pixels))
    grounding_areas = grounding_masks.reshape(grounding_count, -1).sum(dim=1, dtype=torch.float32)
    tracking_areas = tracking_masks.reshape(tracking_count, -1).sum(dim=1, dtype=torch.float32)
    result = torch.empty((grounding_count, tracking_count), dtype=torch.float32, device=grounding_masks.device)
    for grounding_index in range(grounding_count):
        for tracking_start in range(0, tracking_count, tracking_chunk):
            tracking_end = min(tracking_count, tracking_start + tracking_chunk)
            intersections = (
                grounding_masks[grounding_index].unsqueeze(0)
                & tracking_masks[tracking_start:tracking_end]
            ).reshape(tracking_end - tracking_start, -1).sum(dim=1, dtype=torch.float32)
            unions = grounding_areas[grounding_index] + tracking_areas[tracking_start:tracking_end] - intersections
            result[grounding_index, tracking_start:tracking_end] = intersections / (unions + 1e-6)
    return result


def read_manifest(path: Path, shard_index: int, shard_count: int, selected_only: bool = False) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"segment_id", "video_path", "frame_count"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must be non-empty and contain {sorted(required)}")
    if selected_only:
        if "selected" not in rows[0]:
            raise ValueError("--selected-only requires a selected column in the manifest")
        rows = [row for row in rows if row["selected"] == "1"]
    rows.sort(key=lambda row: row["segment_id"])
    return [row for index, row in enumerate(rows) if index % shard_count == shard_index]


def verify_c2_success(graph_path: Path, marker_path: Path, segment_id: str, frame_count: int) -> None:
    if not marker_path.is_file():
        raise FileNotFoundError(f"missing C2 success marker: {marker_path}")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"invalid C2 success marker for {segment_id}: {error}") from error
    if marker.get("segment_id") != segment_id or int(marker.get("frame_count", -1)) != frame_count:
        raise ValueError(f"C2 success marker identity mismatch for {segment_id}")
    if marker.get("mapped_graphs_sha256") != sha256_file(graph_path):
        raise ValueError(f"C2 mapped graph hash mismatch for {segment_id}")


def findingdory_ranges(row: dict[str, str], frame_count: int) -> list[dict]:
    """Load the exact 90 logical clip ranges prepared for FindingDory."""
    clip_map_path = Path(row.get("clip_map_path", ""))
    if not clip_map_path.is_file():
        raise FileNotFoundError(f"missing FindingDory clip map: {clip_map_path}")
    payload = json.loads(clip_map_path.read_text(encoding="utf-8"))
    clips = payload.get("clips", [])
    if payload.get("clip_count") != 90 or len(clips) != 90:
        raise ValueError(f"{row['segment_id']}: expected exactly 90 clips, got {len(clips)}")
    cursor = 0
    for expected_index, clip in enumerate(clips):
        start, end = int(clip["local_start_frame"]), int(clip["local_end_frame"])
        if int(clip["clip_index"]) != expected_index or start != cursor or not start < end:
            raise ValueError(f"{row['segment_id']}: invalid clip range at index {expected_index}")
        cursor = end
    if cursor != frame_count:
        raise ValueError(f"{row['segment_id']}: clip map covers {cursor}/{frame_count} frames")
    return clips


def completed_fd90(marker_path: Path, output_path: Path, frame_count: int) -> bool:
    return completed_exact_count(marker_path, output_path, "FD90", frame_count, 90)


def load_composed_frame_graphs(args, row: dict[str, str], frame_count: int) -> tuple[dict[str, dict], list[dict]]:
    """Join chunk-local C2 graphs into one full-video frame graph."""
    try:
        segments = json.loads(row["c2_segments_json"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{row.get('segment_id')}: invalid c2_segments_json") from error
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"{row.get('segment_id')}: c2_segments_json must be a non-empty list")
    graphs: dict[str, dict] = {}
    sources = []
    cursor = 0
    for spec in segments:
        segment_id = spec["segment_id"]
        start, end = int(spec["source_frame_start"]), int(spec["source_frame_end"])
        chunk_frames = int(spec["frame_count"])
        if start != cursor or end - start != chunk_frames or not start < end:
            raise ValueError(f"{row.get('segment_id')}: non-contiguous C2 chunk {segment_id}")
        graph_path = args.frame_graphs_dir / f"{segment_id}.json"
        if not graph_path.is_file():
            raise FileNotFoundError(f"missing C2 graph: {graph_path}")
        if args.c2_success_dir is not None:
            verify_c2_success(
                graph_path,
                args.c2_success_dir / f"{segment_id}.success.json",
                segment_id,
                chunk_frames,
            )
        chunk = json.loads(graph_path.read_text(encoding="utf-8"))
        validate_frame_graphs(chunk, chunk_frames)
        for local_index in range(chunk_frames):
            graphs[str(start + local_index)] = chunk[str(local_index)]
        sources.append({
            "segment_id": segment_id,
            "source_frame_start": start,
            "source_frame_end": end,
            "frame_count": chunk_frames,
            "mapped_graphs_sha256": sha256_file(graph_path),
        })
        cursor = end
    if cursor != frame_count:
        raise ValueError(f"{row.get('segment_id')}: C2 chunks cover {cursor}/{frame_count} frames")
    validate_frame_graphs(graphs, frame_count)
    return graphs, sources


def consolidate_actor_only(graphs: list[dict]) -> dict:
    """Represent an all-main-actor window without entering SG-Ego's tracker breakpoint."""
    observations = []
    for frame_index, graph in enumerate(graphs):
        for object_index, name in enumerate(graph["obj"]):
            if name == "main actor":
                observations.append((frame_index, object_index, float(graph["confidence"][object_index]), graph["bbox"][object_index]))
    if not observations:
        raise ValueError("actor-only fallback requires at least one main actor observation")
    best = max(observations, key=lambda item: item[2])
    return {
        "obj": ["main actor"],
        "pair": [],
        "rel": [],
        "bbox": [best[3]],
        "confidence": [best[2]],
        "frame_idx": [best[0]],
        "history": [[[frame_index, object_index, "main actor"] for frame_index, object_index, _, _ in observations]],
    }


def load_pinned_dinov2_hub(original_hub_load, repository, *hub_args, **hub_kwargs):
    """Load the official DINOv2 repository at a commit without GitHub branch/tag validation."""
    if repository == "facebookresearch/dinov2":
        repository = f"{repository}:{DINO_REPOSITORY_REVISION}"
        # torch.hub validates refs by enumerating GitHub branches and tags. A
        # pinned commit does not need that API call, which is also prone to
        # anonymous rate limits in cloud jobs. The archive is still fetched by
        # the exact commit SHA below.
        hub_kwargs.setdefault("skip_validation", True)
        hub_kwargs.setdefault("trust_repo", True)
    return original_hub_load(repository, *hub_args, **hub_kwargs)


def load_models(args):
    import torch
    from transformers import Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor

    sys.path.insert(0, str(args.sgego_root))
    from consolidation.dinov2_fe import DinoV2FE

    model_id = f"facebook/{args.sam2_variant}"
    LOGGER.info("Loading SAM2 tracking and grounding models: %s", model_id)
    tracking_model = Sam2VideoModel.from_pretrained(model_id, revision=args.sam2_revision).to(args.device, dtype=torch.bfloat16).eval()
    tracking_processor = Sam2VideoProcessor.from_pretrained(model_id, revision=args.sam2_revision)
    grounding_model = Sam2Model.from_pretrained(model_id, revision=args.sam2_revision).to(args.device, dtype=torch.bfloat16).eval()
    grounding_processor = Sam2Processor.from_pretrained(model_id, revision=args.sam2_revision)
    LOGGER.info("Loading DINOv2: %s", args.dino_variant)
    # SG-Ego calls torch.hub with an unpinned repository name. Intercept only
    # that call so the upstream checkout itself remains unchanged and pinned.
    original_hub_load = torch.hub.load
    def pinned_hub_load(repository, *hub_args, **hub_kwargs):
        return load_pinned_dinov2_hub(original_hub_load, repository, *hub_args, **hub_kwargs)
    torch.hub.load = pinned_hub_load
    try:
        dino_model = DinoV2FE(variant=args.dino_variant).to(args.device).eval()
    finally:
        torch.hub.load = original_hub_load
    return tracking_model, tracking_processor, grounding_model, grounding_processor, dino_model


def process_segment(args, row, models, consolidate):
    import torch

    segment_id = row["segment_id"]
    frame_count = int(row["frame_count"])
    video_path = args.input_dir / Path(row["video_path"]).name
    graph_path = args.frame_graphs_dir / f"{segment_id}.json"
    output_path = args.output_dir / args.policy / "segments" / f"{segment_id}.json"
    marker_path = args.output_dir / args.policy / "success" / f"{segment_id}.success.json"
    if args.policy in {"FD90", "HV90"}:
        is_completed = completed_exact_count(marker_path, output_path, args.policy, frame_count, 90)
    else:
        is_completed = completed(marker_path, output_path, args.policy, frame_count)
    if is_completed:
        LOGGER.info("SKIP completed %s %s", args.policy, segment_id)
        return
    if not video_path.is_file():
        raise FileNotFoundError(f"missing input media: {video_path}")
    if args.policy == "HV90":
        graphs, graph_sources = load_composed_frame_graphs(args, row, frame_count)
        frame_graphs_sha256 = None
    else:
        if not graph_path.is_file():
            raise FileNotFoundError(f"missing input graph: {graph_path}")
        if args.c2_success_dir is not None:
            verify_c2_success(graph_path, args.c2_success_dir / f"{segment_id}.success.json", segment_id, frame_count)
        graphs = json.loads(graph_path.read_text(encoding="utf-8"))
        validate_frame_graphs(graphs, frame_count)
        graph_sources = None
        frame_graphs_sha256 = sha256_file(graph_path)
    from decord import VideoReader, cpu

    reader = VideoReader(str(video_path), ctx=cpu(0))
    if len(reader) != frame_count:
        raise ValueError(f"{segment_id}: decoded {len(reader)} frames, expected {frame_count}")

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    windows = []
    fps = float(row.get("fps") or (1 if args.policy == "FD90" else FPS))
    if args.policy == "FD90":
        range_specs = findingdory_ranges(row, frame_count)
    elif args.policy == "HV90":
        range_specs = [
            {"clip_index": index, "local_start_frame": start, "local_end_frame": end,
             "source_start_sec": start / fps, "source_end_sec": end / fps}
            for index, (start, end) in enumerate(exact_count_window_ranges(frame_count, 90))
        ]
    else:
        range_specs = [
            {"clip_index": index, "local_start_frame": start, "local_end_frame": end,
             "source_start_sec": start / FPS, "source_end_sec": end / FPS}
            for index, (start, end) in enumerate(window_ranges(frame_count, args.policy))
        ]
    for window_index, range_spec in enumerate(range_specs):
        start, end = int(range_spec["local_start_frame"]), int(range_spec["local_end_frame"])
        frame_graphs = [graphs[str(index)] for index in range(start, end)]
        if all(not graph["obj"] for graph in frame_graphs):
            consolidated = {key: list(value) for key, value in EMPTY_GRAPH.items()}
            status = "empty"
        elif all(all(name == "main actor" for name in graph["obj"]) for graph in frame_graphs):
            consolidated = consolidate_actor_only(frame_graphs)
            status = "actor_only"
        else:
            frames = reader.get_batch(list(range(start, end))).permute(0, 3, 1, 2).to(args.device)
            consolidated = consolidate(
                frames, frame_graphs, *models,
                semantic_similarity_threshold=args.semantic_similarity_threshold,
                enforce_label_consistency=args.enforce_label_consistency,
            )
            status = "ok"
            del frames
        validate_window_graph(consolidated)
        windows.append({
            "window_id": f"{segment_id}:w{range_spec['clip_index']:03d}",
            "window_index": range_spec["clip_index"],
            "window_start_sec": float(range_spec["source_start_sec"]),
            "window_end_sec": float(range_spec["source_end_sec"]),
            "source_start_frame": start,
            "source_end_frame": end,
            "original_source_start_frame": range_spec.get("source_start_frame", start),
            "original_source_end_frame": range_spec.get("source_end_frame", end),
            "original_source_frame_indices": range_spec.get("source_frame_indices", list(range(start, end))),
            "status": status,
            **consolidated,
        })
        if (window_index + 1) % 10 == 0:
            LOGGER.info("%s %s: %d/%d windows", args.policy, segment_id, window_index + 1, len(range_specs))

    elapsed = time.monotonic() - started
    runtime = {
        "wall_seconds": elapsed,
        "windows_per_second": len(windows) / max(elapsed, 1e-9),
        "frames_per_second": sum(spec["local_end_frame"] - spec["local_start_frame"] for spec in range_specs) / max(elapsed, 1e-9),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    }
    payload = {
        "schema_version": "focusgraph.c3-window-graphs.v1",
        "pipeline_version": PIPELINE_VERSION,
        "policy": args.policy,
        "segment_id": segment_id,
        "frame_count": frame_count,
        "fps": fps,
        "models": {
            "sam2": {"model_id": f"facebook/{args.sam2_variant}", "revision": args.sam2_revision},
            "dinov2": {"variant": args.dino_variant, "repository_revision": DINO_REPOSITORY_REVISION},
        },
        "parameters": {
            "semantic_similarity_threshold": args.semantic_similarity_threshold,
            "enforce_label_consistency": args.enforce_label_consistency,
            "iou_implementation": "exact_chunked",
            "iou_temporary_budget_bytes": IOU_TEMPORARY_BUDGET_BYTES,
        },
        "frame_graphs_sha256": frame_graphs_sha256,
        "frame_graph_sources": graph_sources,
        "runtime": runtime,
        "windows": windows,
    }
    atomic_write_json(output_path, payload)
    atomic_write_json(marker_path, {
        "schema_version": "focusgraph.c3-success.v1",
        "policy": args.policy,
        "segment_id": segment_id,
        "window_count": len(windows),
        "frame_count": frame_count,
        "output_sha256": sha256_file(output_path),
    })
    LOGGER.info("DONE %s %s: %.1fs %.3f windows/s", args.policy, segment_id, elapsed, runtime["windows_per_second"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--frame-graphs-dir", type=Path, required=True)
    parser.add_argument("--c2-success-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=sorted(POLICIES) + ["FD90", "HV90"], required=True)
    parser.add_argument("--sgego-root", type=Path, required=True,
                        help="Separate SG-Ego checkout at the pinned commit")
    parser.add_argument("--sam2-variant", default="sam2.1-hiera-tiny")
    parser.add_argument("--sam2-revision", default=SAM2_REVISION)
    parser.add_argument("--dino-variant", default="dinov2_vits14_reg")
    parser.add_argument("--semantic-similarity-threshold", type=float, default=0.8)
    parser.add_argument("--enforce-label-consistency", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--selected-only", action="store_true", help="Use only manifest rows whose selected column equals 1")
    parser.add_argument("--prepare-models-only", action="store_true", help="Populate pinned model caches, then exit")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("require 0 <= shard-index < shard-count")
    commit = subprocess.run(["git", "-C", str(args.sgego_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if commit != SGEGO_COMMIT:
        raise RuntimeError(f"SG-Ego commit mismatch: expected {SGEGO_COMMIT}, got {commit}")
    sys.path.insert(0, str(args.sgego_root))
    import consolidation.consolidate as consolidation_module
    consolidation_module.compute_iou_batch = memory_bounded_iou
    consolidate = consolidation_module.consolidate
    rows = read_manifest(args.manifest, args.shard_index, args.shard_count, args.selected_only)
    models = load_models(args)
    if args.prepare_models_only:
        LOGGER.info("Pinned SAM2 and DINOv2 caches are ready")
        return
    failures = []
    for row in rows:
        try:
            process_segment(args, row, models, consolidate)
        except Exception as error:
            LOGGER.exception("FAILED %s %s", args.policy, row.get("segment_id"))
            failure = {"policy": args.policy, "segment_id": row.get("segment_id"), "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
            failures.append(failure)
            atomic_write_json(args.output_dir / args.policy / "errors" / f"{row.get('segment_id')}.json", failure)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
