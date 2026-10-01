"""CLI for the PSFR examples ported from the local OpenEvolve project.

Scoring and subprocess execution live in search/ and retain the source behavior.
The search/resume flow follows the original start_evolution.py scripts.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import re
from pathlib import Path

SEARCH_ROOT = Path(__file__).parent / "search"
VARIANTS = ("findingdory", "gens", "combined")


def latest_checkpoint(dir_path: Path) -> str | None:
    """Ported from the examples' start_evolution.py."""
    if not dir_path.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in dir_path.glob("checkpoint_*"):
        if not path.is_dir():
            continue
        match = re.fullmatch(r"checkpoint_(\d+)", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    _, newest_path = max(candidates, key=lambda t: (t[0], t[1].stat().st_mtime))
    return str(newest_path)


def paths(variant: str) -> dict[str, str]:
    return {
        "evaluator": str(SEARCH_ROOT / variant / "evaluator.py"),
        "initial_program": str(SEARCH_ROOT / variant / "initial_program.py"),
        "config": str(Path(__file__).parents[1] / "configs" / f"openevolve_{variant}.yaml"),
    }


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    required = []
    if args.variant in ("findingdory", "combined"):
        required.extend(("fd_scores", "fd_segments", "fd_gt"))
    if args.variant in ("gens", "combined"):
        required.extend(("gens_scores", "gens_gt"))
    records = {}
    for name in required:
        path = getattr(args, name)
        if path is None or not path.is_file():
            parser.error(f"--{name.replace('_', '-')} must name an existing input file")
        dataset, kind = name.split("_", 1)
        dataset = "findingdory" if dataset == "fd" else dataset
        os.environ[f"FOCUSGRAPH_EVOLUTION_{dataset.upper()}_{kind.upper()}"] = str(path.resolve())
        records[name] = {"path": str(path.resolve()), "sha256": _digest(path)}
    return records


def _json_safe(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_safe(value), indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    location = sub.add_parser("paths", help="Show packaged evaluator, initial program and config")
    location.add_argument("--variant", choices=VARIANTS, required=True)
    for name in ("evaluate", "search"):
        command = sub.add_parser(name, help="Evaluate locally" if name == "evaluate" else "Run OpenEvolve with the original example configuration")
        command.add_argument("--variant", choices=VARIANTS, required=True)
        for flag in ("fd-scores", "fd-segments", "fd-gt", "gens-scores", "gens-gt"):
            command.add_argument("--" + flag, type=Path)
        command.add_argument("--program", type=Path, help="Defaults to the original uniform initial program")
        if name == "evaluate":
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--config", type=Path, help="Defaults to the original example config with an environment-based API key")
            command.add_argument("--output-dir", type=Path, required=True)
            command.add_argument("--iterations", type=int)
            command.add_argument("--checkpoint", type=Path, help="Defaults to the latest checkpoint under output-dir/checkpoints")
            command.add_argument("--check-only", action="store_true", help="Check input paths and config without contacting an LLM or creating a search")
    args = parser.parse_args()
    locations = paths(args.variant)
    if args.command == "paths":
        print(json.dumps(locations, indent=2))
        return
    inputs = _inputs(args, parser)
    program = (args.program or Path(locations["initial_program"])).resolve()
    if not program.is_file():
        parser.error(f"program does not exist: {program}")
    provenance = {"variant": args.variant, "inputs": inputs,
                  "program_sha256": _digest(program),
                  "evaluator_sha256": _digest(Path(locations["evaluator"])),
                  "source_manifest_sha256": _digest(SEARCH_ROOT / "provenance.json")}
    if args.command == "evaluate":
        module = importlib.import_module(f"focusgraph.psfr.search.{args.variant}.evaluator")
        result = module.evaluate(str(program))
        _write(args.output, {"metrics": result.metrics, "artifacts": result.artifacts,
                            "provenance": provenance})
        if "error" in result.metrics:
            raise SystemExit("Candidate evaluation failed; see the output JSON.")
        print(json.dumps(result.metrics, indent=2))
        return
    config_path = (args.config or Path(locations["config"])).resolve()
    if not config_path.is_file():
        parser.error(f"config does not exist: {config_path}")
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.checkpoint is not None and not args.checkpoint.is_dir():
        parser.error("--checkpoint must name an existing checkpoint directory")
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else latest_checkpoint(args.output_dir / "checkpoints")
    provenance.update(config_sha256=_digest(config_path), checkpoint=checkpoint)
    if args.check_only:
        import yaml
        with config_path.open() as stream:
            config_data = yaml.safe_load(stream)
        if not isinstance(config_data, dict) or "llm" not in config_data:
            parser.error("invalid OpenEvolve configuration")
        print(json.dumps({"input_files_checked": len(inputs), "config_checked": True,
                          "checkpoint": checkpoint, "variant": args.variant}, indent=2))
        return
    from openevolve.config import Config
    from openevolve.controller import OpenEvolve
    config = Config.from_yaml(str(config_path))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write(args.output_dir / "release_input_manifest.json", provenance)
    evolve = OpenEvolve(initial_program_path=str(program),
                        evaluation_file=locations["evaluator"], config=config,
                        output_dir=str(args.output_dir.resolve()))
    best_program = asyncio.run(evolve.run(iterations=args.iterations, checkpoint_path=checkpoint))
    print(json.dumps(best_program.metrics, indent=2))


if __name__ == "__main__":
    main()
