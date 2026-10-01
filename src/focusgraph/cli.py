"""Public, path-explicit commands for the portable release subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path



def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="focusgraph")
    commands = parser.add_subparsers(dest="command", required=True)

    config_path = commands.add_parser("config-path", help="Print an installed release config path")
    config_path.add_argument("name", choices=("zero3_gelm", "zero3_gelm_cpu_offload", "protocol_manifest", "openevolve_findingdory", "openevolve_gens", "openevolve_combined"))

    retrieve = commands.add_parser("retrieve", help="Apply the strict relative clip threshold")
    retrieve.add_argument("--scores", type=Path, required=True,
                          help="JSON array of 90 clip scores (empty array means no valid tags)")
    retrieve.add_argument("--factor", type=float, default=0.3)
    retrieve.add_argument("--output", type=Path, required=True)

    psfr = commands.add_parser("psfr", help="Extract features and select source frames")
    psfr.add_argument("--video", type=Path, required=True)
    psfr.add_argument("--scores", type=Path, required=True,
                      help="JSON array of 90 nonnegative clip scores")
    psfr.add_argument("--factor", type=float, default=0.3)
    psfr.add_argument("--budget", type=int, default=8)
    psfr.add_argument("--fps", type=float, help="Override video metadata FPS")
    psfr.add_argument("--output", type=Path, required=True)

    hourvideo = commands.add_parser("hourvideo-psfr", help="Run HourVideo PSFR on a 0.5 FPS source video")
    hourvideo.add_argument("--video", type=Path, required=True)
    hourvideo.add_argument("--graph", type=Path, required=True,
                           help="Generated 90-window scene graph with source-frame boundaries")
    hourvideo.add_argument("--scores", type=Path, required=True)
    hourvideo.add_argument("--factor", type=float, default=0.3)
    hourvideo.add_argument("--budget", type=int, default=8)
    hourvideo.add_argument("--predictive-cutoff-sec", type=float)
    hourvideo.add_argument("--output", type=Path, required=True)

    manifest = commands.add_parser("video-manifest", help="Inspect a real source video and build 90 clip records")
    manifest.add_argument("--video", type=Path, required=True)
    manifest.add_argument("--video-id", required=True)
    manifest.add_argument("--split", required=True)
    manifest.add_argument("--expected-fps", type=float)
    manifest.add_argument("--window-policy", choices=("floor", "balanced_front"), default="floor")
    manifest.add_argument("--output", type=Path, required=True)

    split_check = commands.add_parser("verify-splits", help="Check manifests for video-level split leakage")
    split_check.add_argument("--manifests", nargs="+", type=Path, required=True)
    split_check.add_argument("--output", type=Path, required=True)

    graph_inputs = commands.add_parser("graph-inputs", help="Create C1/C2/C3 input TSV and clip map")
    graph_inputs.add_argument("--manifest", type=Path, required=True,
                              help="Output of video-manifest for a full source video")
    graph_inputs.add_argument("--output-dir", type=Path, required=True)

    embeddings = commands.add_parser("graph-embeddings", help="Build a frozen per-triplet ModernBERT cache")
    embedding_inputs = embeddings.add_mutually_exclusive_group(required=True)
    embedding_inputs.add_argument("--graphs", nargs="+", type=Path,
                                  help="90-window C3 graph JSON files")
    embedding_inputs.add_argument("--canonical-windows", type=Path,
                                  help="Frozen window_graphs.parquet; preserves original training batch order")
    embeddings.add_argument("--output-dir", type=Path, required=True)
    embeddings.add_argument("--model-revision", help="Immutable ModernBERT revision")
    embeddings.add_argument("--dataset-hash", help="Hash in canonical dataset_hash.txt")
    embeddings.add_argument("--device", default="cpu")
    embeddings.add_argument("--batch-size", type=int, default=512)
    embeddings.add_argument("--index-only", action="store_true",
                            help="Validate indexing without loading the model")

    from .qa.runner import add_arguments
    fd_qa = commands.add_parser("findingdory-qa", help="Resumable FindingDory selected-frame QA")
    add_arguments(fd_qa, "findingdory")
    hv_qa = commands.add_parser("hourvideo-qa", help="Resumable HourVideo selected-frame MCQ QA")
    add_arguments(hv_qa, "hourvideo")
    from .psfr.batch import add_arguments as add_psfr_batch_arguments
    psfr_batch = commands.add_parser("psfr-batch", help="Resumable PSFR selection for benchmark predictions")
    add_psfr_batch_arguments(psfr_batch)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "config-path":
        from importlib.resources import files
        suffix = ".yaml" if args.name.startswith("openevolve_") else ".json"
        print(files("focusgraph.configs").joinpath(args.name + suffix))
        return
    if args.command in {"findingdory-qa", "hourvideo-qa"}:
        from .qa.runner import findingdory, hourvideo
        (findingdory if args.command == "findingdory-qa" else hourvideo)(args)
        return
    if args.command == "psfr-batch":
        from .psfr.batch import main as run_psfr_batch
        run_psfr_batch(args)
        return
    if args.command == "video-manifest":
        from .data.manifest import video_manifest
        result = video_manifest(args.video, video_id=args.video_id, split=args.split,
                                expected_fps=args.expected_fps, window_policy=args.window_policy)
        _write(args.output, result)
        print(json.dumps({"output": str(args.output), "frames": result["frame_count"]}))
        return
    if args.command == "graph-inputs":
        from .graphs.inputs import prepare
        print(json.dumps(prepare(args.manifest, args.output_dir), sort_keys=True))
        return
    if args.command == "graph-embeddings":
        from .graphs.embeddings import prepare
        result = prepare(args.graphs or [], args.output_dir, model_revision=args.model_revision,
                         device=args.device, batch_size=args.batch_size, index_only=args.index_only,
                         dataset_hash=args.dataset_hash, canonical_windows=args.canonical_windows)
        print(json.dumps({"output": str(args.output_dir), "windows": result["windows"],
                          "triplets": result["triplet_instances"]}, sort_keys=True))
        return
    if args.command == "verify-splits":
        from .data.manifest import check_split_integrity
        manifests = [json.loads(path.read_text(encoding="utf-8")) for path in args.manifests]
        result = check_split_integrity(manifests)
        _write(args.output, result)
        print(json.dumps(result, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(2)
        return
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    if not isinstance(scores, list):
        raise ValueError("scores file must be a JSON array")
    if args.command == "retrieve":
        from .selector.retrieval import selected_clips
        result = {"selected_clip_ids": selected_clips(scores, args.factor),
                  "factor": args.factor, "comparison": "strict_greater_than"}
    elif args.command == "psfr":
        from .psfr.run import run as run_psfr
        result = run_psfr(args.video, scores, factor=args.factor, budget=args.budget, fps=args.fps)
    else:
        from .psfr.run import run_hourvideo
        result = run_hourvideo(args.video, args.graph, scores, factor=args.factor,
                               budget=args.budget, predictive_cutoff_sec=args.predictive_cutoff_sec)
    _write(args.output, result)
    print(json.dumps({"output": str(args.output),
                      "selected_clips": len(result["selected_clip_ids"]),
                      "selected_frames": len(result.get("selected_frame_indices", []))},
                     sort_keys=True))


if __name__ == "__main__":
    main()
