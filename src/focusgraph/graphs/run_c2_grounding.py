#!/usr/bin/env python3
"""Resumable SG-Ego C2 GroundingDINO frame-graph generation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from .c1_utils import SGEGO_COMMIT, atomic_write_json, sha256_file
from .c2_utils import (
    DEFAULT_DETECTOR,
    DEFAULT_DETECTOR_REVISION,
    DEFAULT_MAPPER,
    DEFAULT_MAPPER_REVISION,
    PIPELINE_VERSION,
    add_frame_metadata,
    load_vocabulary,
    validate_caption_data,
    validate_graphs,
    vocabulary_audit,
)

LOGGER = logging.getLogger("focusgraph.c2")


def verify_sgego_checkout(root: Path, expected_commit: str, allow_mismatch: bool) -> str:
    required = [root / "grounding/build.py", root / "grounding/dataset.py", root / "grounding/detector.py"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete SG-Ego checkout; missing: {missing}")
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if commit != expected_commit and not allow_mismatch:
        raise RuntimeError(f"SG-Ego commit mismatch: expected {expected_commit}, got {commit}")
    return commit


def read_manifest(path: Path, shard_index: int, shard_count: int) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"segment_id", "video_path", "frame_count"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain {sorted(required)}")
    for row in rows:
        if not row.get("segment_start_sec"):
            raise ValueError("Video manifest must contain segment_start_sec")
    rows.sort(key=lambda row: row["segment_id"])
    return [row for index, row in enumerate(rows) if index % shard_count == shard_index]


def snapshot(repo_id: str, revision: str, cache_dir: Path | None) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_id, revision=revision, cache_dir=str(cache_dir) if cache_dir else None))


def checkpoint_hashes(snapshot_path: Path) -> dict[str, str]:
    candidates = sorted(
        path for path in snapshot_path.rglob("*")
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".pt", ".pth"}
    )
    return {str(path.relative_to(snapshot_path)): sha256_file(path.resolve()) for path in candidates}


def load_pipeline(args):
    sys.path.insert(0, str(args.sgego_root))
    from grounding.build import build_video_scene_graphs
    from grounding.dataset import CaptioningDataset, collate_fn
    from grounding.detector import GroundingDINO
    from grounding.utils.mapping import build_mapper
    from sentence_transformers import SentenceTransformer

    detector_snapshot = snapshot(args.detector_model, args.detector_revision, args.hf_cache_dir)
    mapper_snapshot = snapshot(args.mapper_model, args.mapper_revision, args.hf_cache_dir)
    detector = GroundingDINO(
        variant=str(detector_snapshot),
        box_threshold=args.det_threshold,
        resolution=args.det_resolution,
        autocast=args.autocast,
    )
    mapper_model = SentenceTransformer(str(mapper_snapshot)).eval()
    object_mapper, object_count = build_mapper(mapper_model, str(args.objects_path))
    relation_mapper, relation_count = build_mapper(mapper_model, str(args.relations_path))
    model_info = {
        "detector_snapshot": str(detector_snapshot),
        "detector_checkpoint_sha256": checkpoint_hashes(detector_snapshot),
        "detector_resolved_revision": getattr(detector.model.config, "_commit_hash", None) or args.detector_revision,
        "mapper_snapshot": str(mapper_snapshot),
        "mapper_checkpoint_sha256": checkpoint_hashes(mapper_snapshot),
        "object_vocabulary_size": object_count,
        "relation_vocabulary_size": relation_count,
    }
    return build_video_scene_graphs, CaptioningDataset, collate_fn, detector, object_mapper, relation_mapper, model_info


def completed(args, segment_id: str) -> bool:
    marker_path = args.output_dir / "success" / f"{segment_id}.success.json"
    raw_path = args.output_dir / "open" / f"{segment_id}.json"
    mapped_path = args.output_dir / "mapped" / f"{segment_id}.json"
    if not (marker_path.is_file() and raw_path.is_file() and mapped_path.is_file()):
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    return marker.get("open_graphs_sha256") == sha256_file(raw_path) and marker.get("mapped_graphs_sha256") == sha256_file(mapped_path)


def normalize_source_range_graphs(graphs: dict, source_frame_start: int, source_frame_end: int) -> dict[str, dict]:
    """Convert SG-Ego's source-video frame keys to chunk-local frame keys."""
    expected = set(range(source_frame_start, source_frame_end))
    actual = {int(frame_id) for frame_id in graphs}
    if actual != expected:
        raise ValueError(
            f"Grounding output/source-range mismatch: missing={len(expected - actual)}, "
            f"unexpected={len(actual - expected)}"
        )
    return {
        str(int(frame_id) - source_frame_start): graphs[frame_id]
        for frame_id in sorted(graphs, key=int)
    }


def process_segment(args, row, pipeline, object_vocabulary: list[str], relation_vocabulary: list[str]) -> dict:
    import torch
    from torch.utils.data import DataLoader

    build_video_scene_graphs, Dataset, collate_fn, detector, object_mapper, relation_mapper, model_info = pipeline
    segment_id = row["segment_id"]
    source_path = Path(row["video_path"])
    video_path = args.input_dir / source_path.name if args.input_dir else source_path
    caption_path = args.captions_dir / f"{segment_id}.json"
    expected_frames = int(row["frame_count"])
    source_frame_start = int(row.get("source_frame_start") or 0)
    source_frame_end = int(row.get("source_frame_end") or (source_frame_start + expected_frames))
    source_frame_count = int(row.get("source_frame_count") or source_frame_end)
    fps = float(row.get("fps") or 5.0)
    if source_frame_start < 0 or source_frame_end <= source_frame_start:
        raise ValueError(f"{segment_id}: invalid source frame range [{source_frame_start}, {source_frame_end})")
    if source_frame_end - source_frame_start != expected_frames:
        raise ValueError(
            f"{segment_id}: range contains {source_frame_end - source_frame_start} frames, "
            f"manifest frame_count is {expected_frames}"
        )
    if source_frame_end > source_frame_count:
        raise ValueError(f"{segment_id}: source range ends after source frame count {source_frame_count}")
    if fps <= 0:
        raise ValueError(f"{segment_id}: fps must be positive, got {fps}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing input media: {video_path}")
    if not caption_path.is_file():
        raise FileNotFoundError(f"Missing C1 captions: {caption_path}")
    c1_success_path = args.captions_dir / "success" / f"{segment_id}.success.json"
    if args.require_c1_success:
        if not c1_success_path.is_file():
            raise FileNotFoundError(f"Missing C1 success marker: {c1_success_path}")
        c1_marker = json.loads(c1_success_path.read_text(encoding="utf-8"))
        if c1_marker.get("captions_sha256") != sha256_file(caption_path):
            raise RuntimeError(f"C1 success marker hash does not match captions: {segment_id}")
    if completed(args, segment_id):
        LOGGER.info("SKIP completed %s", segment_id)
        return {"segment_id": segment_id, "status": "skipped"}

    import decord
    from decord import VideoReader, cpu

    decord.bridge.set_bridge("torch")
    reader = VideoReader(str(video_path), ctx=cpu(0))
    decoded_source_frame_count = len(reader)
    del reader
    if decoded_source_frame_count != source_frame_count:
        raise RuntimeError(
            f"{segment_id}: manifest expects {source_frame_count} source frames, "
            f"decoded {decoded_source_frame_count}"
        )
    captions = validate_caption_data(json.loads(caption_path.read_text(encoding="utf-8")), expected_frames, caption_path)
    input_triplets = sum(len(frame["parsed"]) for frame in captions.values())

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    LOGGER.info("START %s: frames=%d triplets=%d", segment_id, expected_frames, input_triplets)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{segment_id}.", dir=args.output_dir) as temporary:
        temporary_dir = Path(temporary)
        prefix = temporary_dir / segment_id
        # SG-Ego indexes captions with absolute source-video frame indices.
        # C1 outputs are chunk-local, so provide a temporary re-keyed view and
        # select only this virtual chunk from the full HourVideo video.
        source_captions_path = temporary_dir / f"{segment_id}.captions.json"
        source_captions = {
            str(source_frame_start + int(frame_id)): value
            for frame_id, value in captions.items()
        }
        source_captions_path.write_text(json.dumps(source_captions), encoding="utf-8")
        dataset = Dataset(
            str(video_path),
            str(source_captions_path),
            keep_frames=list(range(source_frame_start, source_frame_end)),
        )
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        build_video_scene_graphs(
            dataloader,
            detector,
            output_path=str(prefix),
            objects_mapper=object_mapper,
            relations_mapper=relation_mapper,
            det_batch_size=args.det_batch_size,
            overlap_iou_threshold=args.overlap_iou_threshold,
            use_spatial_heuristics=args.use_spatial_heuristics,
            double_detection_threshold=args.double_detection_threshold,
        )
        open_graphs = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        mapped_graphs = json.loads((prefix.parent / f"{segment_id}_mapped.json").read_text(encoding="utf-8"))

    open_graphs = normalize_source_range_graphs(open_graphs, source_frame_start, source_frame_end)
    mapped_graphs = normalize_source_range_graphs(mapped_graphs, source_frame_start, source_frame_end)

    metadata = dict(
        segment_id=segment_id,
        processing_range_id=row.get("processing_range_id") or segment_id,
        source_frame_start=source_frame_start,
    )
    metadata.update(segment_start_sec=float(row["segment_start_sec"]), fps=fps)
    open_graphs = add_frame_metadata(open_graphs, **metadata)
    mapped_graphs = add_frame_metadata(mapped_graphs, **metadata)
    open_metrics = validate_graphs(open_graphs, frame_count=expected_frames)
    mapped_metrics = validate_graphs(
        mapped_graphs,
        frame_count=expected_frames,
        object_vocabulary=set(object_vocabulary) | {"main actor"},
        relation_vocabulary=set(relation_vocabulary),
    )
    grounded_edges = sum(len(graph["grounded_from"]) for graph in open_graphs.values())
    grounded_input_triplets = 0
    for frame_id, caption_frame in captions.items():
        input_frame_triplets = {tuple(triplet) for triplet in caption_frame["parsed"]}
        grounded_frame_triplets = {tuple(triplet) for triplet in open_graphs[frame_id]["grounded_from"]}
        grounded_input_triplets += len(input_frame_triplets & grounded_frame_triplets)
    open_objects = [label for graph in open_graphs.values() for label in graph["obj"]]
    mapped_objects = [label for graph in mapped_graphs.values() for label in graph["obj"]]
    open_relations = [label for graph in open_graphs.values() for label in graph["rel"]]
    mapped_relations = [label for graph in mapped_graphs.values() for label in graph["rel"]]
    audit = {
        "schema_version": "focusgraph.c2-grounding-audit.v1",
        "segment_id": segment_id,
        "input_triplets": input_triplets,
        "grounded_input_triplets": grounded_input_triplets,
        "grounded_input_triplet_rate": grounded_input_triplets / input_triplets if input_triplets else 1.0,
        "grounded_subject_mentions": grounded_input_triplets,
        "grounded_object_mentions": grounded_input_triplets,
        "grounded_edges": grounded_edges,
        "open_graphs": open_metrics,
        "mapped_graphs": mapped_metrics,
        "open_object_vocabulary": vocabulary_audit(open_graphs, set(object_vocabulary) | {"main actor"}, "obj"),
        "open_relation_vocabulary": vocabulary_audit(open_graphs, relation_vocabulary, "rel"),
        "mapping": {
            "object_labels_changed": sum(open_label != mapped_label for open_label, mapped_label in zip(open_objects, mapped_objects)),
            "object_labels_total": len(open_objects),
            "relation_labels_changed": sum(open_label != mapped_label for open_label, mapped_label in zip(open_relations, mapped_relations)),
            "relation_labels_total": len(open_relations),
        },
    }
    elapsed = time.monotonic() - started
    open_path = args.output_dir / "open" / f"{segment_id}.json"
    mapped_path = args.output_dir / "mapped" / f"{segment_id}.json"
    audit_path = args.output_dir / "audit" / f"{segment_id}.json"
    provenance_path = args.output_dir / "provenance" / f"{segment_id}.json"
    atomic_write_json(open_path, open_graphs)
    atomic_write_json(mapped_path, mapped_graphs)
    atomic_write_json(audit_path, audit)
    provenance = {
        "schema_version": "focusgraph.c2-grounding-provenance.v1",
        "pipeline_version": PIPELINE_VERSION,
        "segment_id": segment_id,
        "video_path": str(video_path.resolve()),
        "video_sha256": row.get("media_sha256") or sha256_file(video_path),
        "source_frame_start": source_frame_start,
        "source_frame_end": source_frame_end,
        "source_frame_count": source_frame_count,
        "fps": fps,
        "captions_path": str(caption_path.resolve()),
        "captions_sha256": sha256_file(caption_path),
        "sgego_commit": args.actual_sgego_commit,
        "detector": {
            "model_id": args.detector_model,
            "requested_revision": args.detector_revision,
            "resolved_revision": model_info["detector_resolved_revision"],
            "snapshot": model_info["detector_snapshot"],
            "checkpoint_sha256": model_info["detector_checkpoint_sha256"],
        },
        "mapper": {
            "model_id": args.mapper_model,
            "requested_revision": args.mapper_revision,
            "snapshot": model_info["mapper_snapshot"],
            "checkpoint_sha256": model_info["mapper_checkpoint_sha256"],
        },
        "vocabulary": {
            "objects_path": str(args.objects_path.resolve()),
            "objects_sha256": sha256_file(args.objects_path),
            "relations_path": str(args.relations_path.resolve()),
            "relations_sha256": sha256_file(args.relations_path),
        },
        "parameters": {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "det_batch_size": args.det_batch_size,
            "det_resolution": args.det_resolution,
            "det_threshold": args.det_threshold,
            "overlap_iou_threshold": args.overlap_iou_threshold,
            "double_detection_threshold": args.double_detection_threshold,
            "use_spatial_heuristics": args.use_spatial_heuristics,
            "autocast": args.autocast,
        },
        "runtime": {
            "wall_seconds": elapsed,
            "frames_per_second": expected_frames / max(elapsed, 1e-9),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "output_bytes": {
                "open_graphs": open_path.stat().st_size,
                "mapped_graphs": mapped_path.stat().st_size,
                "audit": audit_path.stat().st_size,
            },
        },
    }
    atomic_write_json(provenance_path, provenance)
    marker = {
        "schema_version": "focusgraph.c2-success.v1",
        "segment_id": segment_id,
        "frame_count": expected_frames,
        "open_graphs_sha256": sha256_file(open_path),
        "mapped_graphs_sha256": sha256_file(mapped_path),
        "audit_sha256": sha256_file(audit_path),
        "provenance_sha256": sha256_file(provenance_path),
    }
    atomic_write_json(args.output_dir / "success" / f"{segment_id}.success.json", marker)
    LOGGER.info(
        "DONE %s: %.1fs %.2f frames/s grounded_inputs=%d/%d edges=%d",
        segment_id,
        elapsed,
        expected_frames / max(elapsed, 1e-9),
        grounded_input_triplets,
        input_triplets,
        grounded_edges,
    )
    return {"segment_id": segment_id, "status": "completed"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--captions-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sgego-root", type=Path, required=True,
                        help="Separate SG-Ego checkout at the pinned commit")
    parser.add_argument("--sgego-commit", default=SGEGO_COMMIT)
    parser.add_argument("--allow-sgego-commit-mismatch", action="store_true")
    parser.add_argument("--objects-path", type=Path)
    parser.add_argument("--relations-path", type=Path)
    parser.add_argument("--detector-model", default=DEFAULT_DETECTOR)
    parser.add_argument("--detector-revision", default=DEFAULT_DETECTOR_REVISION)
    parser.add_argument("--mapper-model", default=DEFAULT_MAPPER)
    parser.add_argument("--mapper-revision", default=DEFAULT_MAPPER_REVISION)
    parser.add_argument("--hf-cache-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--det-batch-size", type=int, default=8)
    parser.add_argument("--det-resolution", type=int, default=320)
    parser.add_argument("--det-threshold", type=float, default=0.1)
    parser.add_argument("--overlap-iou-threshold", type=float, default=0.3)
    parser.add_argument("--double-detection-threshold", type=float, default=0.8)
    parser.add_argument("--use-spatial-heuristics", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--autocast", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-c1-success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Require 0 <= shard-index < shard-count")
    args.objects_path = args.objects_path or args.sgego_root / "annotations/objects.json"
    args.relations_path = args.relations_path or args.sgego_root / "annotations/relations.json"
    args.actual_sgego_commit = verify_sgego_checkout(args.sgego_root, args.sgego_commit, args.allow_sgego_commit_mismatch)
    object_vocabulary = load_vocabulary(args.objects_path)
    relation_vocabulary = load_vocabulary(args.relations_path)
    rows = read_manifest(args.manifest, args.shard_index, args.shard_count)
    if not rows:
        LOGGER.info("No rows assigned to shard %d/%d", args.shard_index, args.shard_count)
        return
    pipeline = load_pipeline(args)
    failures = []
    for row in rows:
        try:
            process_segment(args, row, pipeline, object_vocabulary, relation_vocabulary)
        except Exception as error:
            LOGGER.exception("FAILED %s", row.get("segment_id"))
            failure = {"segment_id": row.get("segment_id"), "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
            failures.append(failure)
            atomic_write_json(args.output_dir / "errors" / f"{row.get('segment_id', 'unknown')}.json", failure)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
