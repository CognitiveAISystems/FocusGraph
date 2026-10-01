#!/usr/bin/env python3
"""Build, validate, freeze, and load the full W2 Multi-Hop SG-Ego corpus.

The command is deliberately self contained: the same parsing and temporal semantics are
used by the gates, all model loaders, the LLM sequence builder, and the evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .audit import IntervalError, normalize_evidence, repair_evidence_keys


MANIFEST: Path | None = None
TRAIN_ANN: Path | None = None
VAL_ANN: Path | None = None
GRAPH_ROOT: Path | None = None
OUT: Path | None = None
WINDOW_SEC = 2.0
EXPECTED_WINDOWS = 90
INTERNAL_DEV_MODULUS = 10
SNAPSHOT_SCHEMA = "focusgraph.multihop-sgego-w2.snapshot.v1"


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def stable_dev(video_uid: str) -> bool:
    return int(hashlib.sha256(video_uid.encode()).hexdigest()[:8], 16) % INTERNAL_DEV_MODULUS == 0


def serialize_graph(window: dict[str, Any], max_triplets: int | None = None) -> str:
    objects = window.get("obj") or []
    pairs = window.get("pair") or []
    relations = window.get("rel") or []
    triplets = []
    for pair, relation in zip(pairs, relations):
        if len(pair) == 2 and all(isinstance(i, int) and 0 <= i < len(objects) for i in pair):
            triplets.append(f"{objects[pair[0]]} {relation} {objects[pair[1]]}")
    if max_triplets is not None:
        triplets = triplets[:max_triplets]
    return "; ".join(triplets) if triplets else ("; ".join(objects[:max_triplets]) or "<empty>")


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def normalize_interval(raw: Any) -> tuple[float, float, str] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2 or not all(_finite_number(x) for x in raw):
        return None
    start, end = map(float, raw)
    if start < 0 or end < start or start > 180 or end > 180:
        return None
    if end == start:
        return start, min(180.0, start + 0.2), "point_expanded_to_sample"
    return start, end, "valid"


def evidence_ranges(values: Any) -> list[Any]:
    """Accept both canonical [start,end] and repeated [[start,end], ...] forms."""
    if isinstance(values, (list, tuple)) and len(values) == 2 and all(_finite_number(x) for x in values):
        return [values]
    if (isinstance(values, (list, tuple)) and len(values) >= 4 and len(values) % 2 == 0
            and all(_finite_number(x) for x in values)):
        return [values[index:index + 2] for index in range(0, len(values), 2)]
    return list(values) if isinstance(values, (list, tuple)) else []


def normalized_evidence(value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    repaired, _ = repair_evidence_keys(value)
    by_tag = normalize_evidence(repaired)
    if not any(by_tag.values()):
        raise IntervalError("Evidence contains no intervals")
    intervals, statuses = [], []
    for tag, values in by_tag.items():
        for index, (start, end) in enumerate(values):
            if start < 0 or end > 180:
                raise IntervalError(f"evidence outside 180-second segment: [{start}, {end}]")
            status = "valid"
            if end == start:
                if start >= 180.0: start = 179.8
                else: end = min(180.0, start + 0.2)
                status = "point_expanded_to_sample"
            intervals.append({"evidence_interval_id": f"{tag}:{index}", "tag": tag,
                              "start_sec": start, "end_sec": end})
            statuses.append(status)
    return intervals, statuses


def load_qas() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid, invalid = [], []
    train = json.loads(TRAIN_ANN.read_text())
    for segment in train:
        segment_id = segment["segment_id"]
        split = "internal_dev" if stable_dev(segment["video_uid"]) else "train"
        for qa in segment.get("annotated_QA", []):
            try:
                intervals, statuses = normalized_evidence(qa.get("Evidence")); malformed = False; reason = None
            except (IntervalError, ValueError, TypeError) as error:
                intervals, statuses, malformed, reason = [], [], True, str(error)
            row = {"sample_id": qa.get("sample_id", ""), "segment_id": segment_id,
                   "video_uid": segment["video_uid"], "split": split,
                   "question": qa.get("Q", ""), "answer": qa.get("A", ""),
                   "category": qa.get("category"), "evidence": intervals,
                   "normalization_reason": reason,
                   "normalization_status": "invalid" if malformed or not intervals else
                       ("point_expanded_to_sample" if "point_expanded_to_sample" in statuses else "valid")}
            (invalid if row["normalization_status"] == "invalid" else valid).append(row)
    for qa in json.loads(VAL_ANN.read_text()):
        try:
            intervals, statuses = normalized_evidence(qa.get("Evidence")); malformed = False; reason = None
        except (IntervalError, ValueError, TypeError) as error:
            intervals, statuses, malformed, reason = [], [], True, str(error)
        segment_id = qa["segment_id"]
        row = {"sample_id": qa.get("sample_id", ""), "segment_id": segment_id,
               "video_uid": segment_id.rsplit("_", 2)[0], "split": "official_validation",
               "question": qa.get("Q", ""), "answer": qa.get("A", ""),
               "category": qa.get("category"), "evidence": intervals,
               "normalization_reason": reason,
               "normalization_status": "invalid" if malformed or not intervals else
                   ("point_expanded_to_sample" if "point_expanded_to_sample" in statuses else "valid")}
        (invalid if row["normalization_status"] == "invalid" else valid).append(row)
    return valid, invalid


def graph_path(dataset_split: str, segment_id: str) -> Path:
    return GRAPH_ROOT / dataset_split / "W2/segments" / f"{segment_id}.json"


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pq.read_table(MANIFEST).to_pylist()
    qas, invalid_qas = load_qas()
    qa_by_segment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qa in qas: qa_by_segment[qa["segment_id"]].append(qa)
    windows, segments, failures = [], [], []
    gate_errors: dict[str, list[str]] = defaultdict(list)
    distribution: dict[str, Counter] = defaultdict(Counter)

    for ordinal, row in enumerate(manifest):
        source_split = row["dataset_split"]
        split = ("internal_dev" if source_split == "official_train" and stable_dev(row["video_uid"])
                 else "train" if source_split == "official_train" else "official_validation")
        path = graph_path(source_split, row["segment_id"])
        if not path.exists():
            reason = "missing_window_graph_output"
            failures.append({"segment_id": row["segment_id"], "split": split, "reason": reason})
            segments.append({**row, "split": split, "processing_status": "excluded", "exclusion_reason": reason})
            continue
        try:
            document = json.loads(path.read_text())
        except Exception as error:
            reason = f"unreadable_json:{type(error).__name__}"
            failures.append({"segment_id": row["segment_id"], "split": split, "reason": reason})
            segments.append({**row, "split": split, "processing_status": "excluded", "exclusion_reason": reason})
            continue
        graph_windows = document.get("windows", [])
        if len(graph_windows) != EXPECTED_WINDOWS:
            gate_errors["G2"].append(f"{row['segment_id']}: {len(graph_windows)} windows")
        previous_end = 0.0
        for expected_index, window in enumerate(graph_windows):
            start, end = window.get("window_start_sec"), window.get("window_end_sec")
            if not (_finite_number(start) and _finite_number(end)):
                gate_errors["G1"].append(f"{row['segment_id']}:{expected_index}: non-finite time")
                start, end = expected_index * WINDOW_SEC, (expected_index + 1) * WINDOW_SEC
            start, end = float(start), float(end)
            if (window.get("window_index") != expected_index or abs(start - expected_index * 2) > 1e-6 or
                    abs(end - (expected_index + 1) * 2) > 1e-6 or abs(start - previous_end) > 1e-6):
                gate_errors["G2"].append(f"{row['segment_id']}:{expected_index}: grid mismatch")
            previous_end = end
            objects, pairs, relations = window.get("obj") or [], window.get("pair") or [], window.get("rel") or []
            if len(pairs) != len(relations):
                gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: pair/rel lengths")
            for pair in pairs:
                if len(pair) != 2 or not all(isinstance(i, int) and 0 <= i < len(objects) for i in pair):
                    gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: invalid endpoint"); break
            bboxes, confidence = window.get("bbox") or [], window.get("confidence") or []
            frame_idx, history = window.get("frame_idx") or [], window.get("history") or []
            if not (len(bboxes) == len(confidence) == len(frame_idx) == len(history) == len(objects)):
                gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: object feature lengths")
            if any(len(box) != 4 or not all(_finite_number(x) and 0 <= float(x) <= 1 for x in box) for box in bboxes):
                gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: invalid bbox")
            if any(not _finite_number(x) or not 0 <= float(x) <= 1 for x in confidence):
                gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: invalid confidence")
            if any(not isinstance(x, int) or not 0 <= x < 10 for x in frame_idx):
                gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: invalid frame_idx")
            canonical_history = []
            for track in history:
                if isinstance(track, list) and len(track) == 3 and isinstance(track[0], int): track = [track]
                if not isinstance(track, list) or any(not isinstance(item, list) or len(item) != 3 or
                        not isinstance(item[0], int) or not 0 <= item[0] < 10 or
                        not isinstance(item[1], int) or item[1] < 0 or not isinstance(item[2], str) for item in track):
                    gate_errors["G3"].append(f"{row['segment_id']}:{expected_index}: invalid history"); canonical_history.append([])
                else:
                    canonical_history.append([{"frame_index": item[0], "object_index": item[1], "label": item[2]}
                                              for item in track])
            text = serialize_graph(window)
            windows.append({"window_id": window.get("window_id", f"{row['segment_id']}:w{expected_index:03d}"),
                            "segment_id": row["segment_id"], "video_uid": row["video_uid"], "split": split,
                            "window_index": expected_index, "window_start_sec": start, "window_end_sec": end,
                            "global_start_sec": float(row["segment_start_sec"]) + start,
                            "global_end_sec": float(row["segment_start_sec"]) + end,
                            "status": window.get("status", "empty" if not objects else "ok"),
                            "source_start_frame": window.get("source_start_frame"),
                            "source_end_frame": window.get("source_end_frame"),
                            "obj": objects, "rel": relations, "pair": pairs,
                            "bbox": bboxes, "confidence": confidence, "frame_idx": frame_idx, "history": canonical_history,
                            "caption_serialization": text, "caption_token_proxy": len(text.split()),
                            "node_count": len(objects), "relation_count": len(relations)})
            distribution[split]["windows"] += 1
            distribution[split]["empty"] += int(not objects or window.get("status") == "empty")
            distribution[split]["nodes"] += len(objects)
            distribution[split]["relations"] += len(relations)
            distribution[split]["over_256_proxy_tokens"] += int(len(text.split()) > 256)
        segments.append({**row, "split": split, "processing_status": "complete", "exclusion_reason": None,
                         "graph_sha256": sha256_file(path), "window_count": len(graph_windows),
                         "pipeline_version": document.get("pipeline_version"),
                         "frame_graphs_sha256": document.get("frame_graphs_sha256")})
        if (ordinal + 1) % 250 == 0: print(f"validated {ordinal + 1}/{len(manifest)} segments", flush=True)

    window_by_segment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window in windows: window_by_segment[window["segment_id"]].append(window)
    qa_rows, alignment_rows, coarse_rows = [], [], []
    for qa in qas:
        candidate_windows = window_by_segment.get(qa["segment_id"], [])
        if not candidate_windows:
            continue
        qa_rows.append({key: value for key, value in qa.items() if key != "evidence"} |
                       {"evidence_count": len(qa["evidence"])})
        for evidence in qa["evidence"]:
            positive = 0
            for window in candidate_windows:
                intersection = max(0.0, min(evidence["end_sec"], window["window_end_sec"]) -
                                   max(evidence["start_sec"], window["window_start_sec"]))
                e_len = evidence["end_sec"] - evidence["start_sec"]
                w_len = window["window_end_sec"] - window["window_start_sec"]
                union = e_len + w_len - intersection
                positive += intersection > 0
                alignment_rows.append({"sample_id": qa["sample_id"], "evidence_interval_id": evidence["evidence_interval_id"],
                    "window_id": window["window_id"], "intersection_sec": intersection,
                    "evidence_coverage": intersection / e_len if e_len else 0.0,
                    "window_coverage": intersection / w_len if w_len else 0.0,
                    "tiou": intersection / union if union else 0.0,
                    "contains_evidence_center": window["window_start_sec"] <= (evidence["start_sec"] + evidence["end_sec"])/2 < window["window_end_sec"],
                    "boundary_distance_sec": min(abs(evidence["start_sec"]-window["window_start_sec"]), abs(evidence["end_sec"]-window["window_end_sec"]))})
            if not positive: gate_errors["G5"].append(f"{qa['sample_id']}:{evidence['evidence_interval_id']}: no candidate")
        for i in range(0, EXPECTED_WINDOWS, 2):
            children = [w["window_id"] for w in candidate_windows if w["window_index"] in (i, i + 1)]
            coarse_rows.append({"coarse_window_id": f"{qa['segment_id']}:c{i//2:03d}", "segment_id": qa["segment_id"],
                                "coarse_start_sec": float(i * 2), "coarse_end_sec": float((i + 2) * 2),
                                "ordered_child_window_ids": children})
        # Coarse groups are segment-level, not QA-level.
    unique_coarse = {r["coarse_window_id"]: r for r in coarse_rows}

    for name, rows in (("segments", segments), ("window_graphs", windows), ("qa_evidence", qa_rows),
                       ("candidate_evidence", alignment_rows), ("coarse_groups_w4", list(unique_coarse.values())),
                       ("failures", failures), ("invalid_qas", invalid_qas)):
        path = OUT / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd", row_group_size=32768)
        print(f"wrote {path}: {len(rows)} rows", flush=True)
    dump_json(OUT / "reports/distribution.json", {split: dict(values) for split, values in distribution.items()})
    dump_json(OUT / "reports/build_gate_errors.json", gate_errors)
    dump_json(OUT / "reports/build_summary.json", {"segments": len(segments), "complete_segments": sum(r["processing_status"] == "complete" for r in segments),
        "windows": len(windows), "valid_qas": len(qa_rows), "invalid_qas": len(invalid_qas),
        "alignment_rows": len(alignment_rows), "failures": failures})


class FrozenCorpus:
    """Single source of truth for Caption, A5, gated, LLM, and evaluator loaders."""
    def __init__(self, root: Path | None = None, load_alignments: bool = True,
                 window_columns: list[str] | None = None) -> None:
        self.root = Path(root or OUT)
        columns = window_columns if window_columns is not None else [
            "window_id", "segment_id", "video_uid", "split", "window_index", "window_start_sec", "window_end_sec",
            "status", "obj", "rel", "pair", "bbox", "confidence", "caption_serialization", "caption_token_proxy",
            "node_count", "relation_count"]
        self.windows = pq.read_table(self.root / "window_graphs.parquet", columns=columns).to_pylist()
        self.qas = pq.read_table(self.root / "qa_evidence.parquet").to_pylist()
        self.alignments = (pq.read_table(self.root / "candidate_evidence.parquet",
            columns=["sample_id", "evidence_interval_id", "window_id", "intersection_sec", "evidence_coverage", "tiou"],
            filters=[("intersection_sec", ">", 0.0)]).to_pylist() if load_alignments else [])
        self.window_by_id = {x["window_id"]: x for x in self.windows}
        self.windows_by_segment: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.windows: self.windows_by_segment[row["segment_id"]].append(row)
        for values in self.windows_by_segment.values(): values.sort(key=lambda x: x["window_index"])
        self.positive_by_sample: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for row in self.alignments:
            self.positive_by_sample[row["sample_id"]][row["evidence_interval_id"]].append(row)

    def qas_for_split(self, split: str) -> list[dict[str, Any]]:
        return [qa for qa in self.qas if qa["split"] == split]

    def caption_item(self, window_id: str) -> tuple[str, str]:
        row = self.window_by_id[window_id]; return row["window_id"], row["caption_serialization"]

    def a5_item(self, window_id: str) -> dict[str, Any]:
        row = self.window_by_id[window_id]
        return {key: row[key] for key in ("window_id", "obj", "rel", "pair", "bbox", "confidence")}

    def gated_item(self, window_id: str) -> dict[str, Any]:
        return {"caption": self.caption_item(window_id), "graph": self.a5_item(window_id)}

    def canonical_target(self, sample_id: str) -> list[str]:
        selected = []
        for values in self.positive_by_sample[sample_id].values():
            selected.append(max(values, key=lambda x: (x["tiou"], x["evidence_coverage"], -self.window_by_id[x["window_id"]]["window_index"]))["window_id"])
        return sorted(set(selected), key=lambda wid: self.window_by_id[wid]["window_index"])


def build_llm_sequence(corpus: FrozenCorpus, qa: dict[str, Any], max_triplets: int = 3) -> dict[str, Any]:
    windows = corpus.windows_by_segment[qa["segment_id"]]
    lines = ["Select all evidence windows needed to answer the question.",
             "Return exactly one JSON object: {\"evidence\":[\"wNNN\", ...]}. IDs must be from the list.",
             f"Segment duration: 180 seconds. Question: {qa['question']}", "Windows:"]
    ids = []
    for window in windows:
        short_id = f"w{window['window_index']:03d}"; ids.append(short_id)
        graph = {"obj": window["obj"], "pair": window["pair"], "rel": window["rel"]}
        lines.append(f"{short_id} [{window['window_start_sec']:.0f},{window['window_end_sec']:.0f}): {serialize_graph(graph, max_triplets)}")
    full_target = corpus.canonical_target(qa["sample_id"])
    short_target = [f"w{corpus.window_by_id[wid]['window_index']:03d}" for wid in full_target]
    return {"sample_id": qa["sample_id"], "segment_id": qa["segment_id"], "prompt": "\n".join(lines),
            "target": json.dumps({"evidence": short_target}, separators=(",", ":")), "allowed_ids": ids}


class ConstrainedEvidenceParser:
    def __init__(self, allowed_ids: Iterable[str], max_items: int = 16) -> None:
        self.allowed = set(allowed_ids); self.max_items = max_items

    def parse(self, text: str) -> list[str]:
        if not isinstance(text, str) or len(text) > 4096: raise ValueError("invalid output length")
        decoder = json.JSONDecoder()
        stripped = text.strip()
        value, end = decoder.raw_decode(stripped)
        if stripped[end:].strip(): raise ValueError("trailing output is forbidden")
        if not isinstance(value, dict) or set(value) != {"evidence"}: raise ValueError("exact evidence schema required")
        ids = value["evidence"]
        if not isinstance(ids, list) or len(ids) > self.max_items or not all(isinstance(x, str) for x in ids):
            raise ValueError("evidence must be a bounded string list")
        if len(ids) != len(set(ids)): raise ValueError("duplicate IDs")
        unknown = set(ids) - self.allowed
        if unknown: raise ValueError(f"unknown IDs: {sorted(unknown)}")
        if ids != sorted(ids, key=lambda x: int(x[1:])): raise ValueError("IDs must be in temporal order")
        return ids


def evaluate_selection(corpus: FrozenCorpus, qa: dict[str, Any], selected_short_ids: list[str]) -> dict[str, float]:
    windows = corpus.windows_by_segment[qa["segment_id"]]
    selected = {int(x[1:]) for x in selected_short_ids}
    positives = {w["window_index"] for group in corpus.positive_by_sample[qa["sample_id"]].values()
                 for row in group for w in [corpus.window_by_id[row["window_id"]]]}
    hit = len(selected & positives)
    canonical = {corpus.window_by_id[x]["window_index"] for x in corpus.canonical_target(qa["sample_id"])}
    component_hits = [any(corpus.window_by_id[row["window_id"]]["window_index"] in selected for row in candidates)
                      for candidates in corpus.positive_by_sample[qa["sample_id"]].values()]
    return {"precision": hit / len(selected) if selected else 0.0, "recall": hit / len(positives) if positives else 0.0,
            "f1": 2 * hit / (len(selected) + len(positives)) if selected or positives else 0.0,
            "canonical_recall": len(selected & canonical) / len(canonical) if canonical else 0.0,
            "evidence_component_recall": float(np.mean(component_hits)) if component_hits else 0.0,
            "selected_seconds": len(selected) * WINDOW_SEC}


def smoke() -> None:
    corpus = FrozenCorpus()
    qa = corpus.qas_for_split("train")[0]
    target = corpus.canonical_target(qa["sample_id"])
    assert target
    caption = corpus.caption_item(target[0]); assert caption[0] == target[0] and isinstance(caption[1], str)
    graph = corpus.a5_item(target[0]); assert len(graph["pair"]) == len(graph["rel"])
    gated = corpus.gated_item(target[0]); assert gated["caption"][0] == gated["graph"]["window_id"]
    sequence = build_llm_sequence(corpus, qa); assert len(sequence["allowed_ids"]) == 90
    parsed = ConstrainedEvidenceParser(sequence["allowed_ids"]).parse(sequence["target"])
    metrics = evaluate_selection(corpus, qa, parsed); assert metrics["recall"] > 0
    dump_json(OUT / "reports/g7_loader_smoke.json", {"status": "pass", "sample_id": qa["sample_id"],
        "loaders": ["caption", "a5", "gated_residual", "llm_sequence_target", "temporal_evaluator"],
        "target": parsed, "metrics": metrics})
    print(json.dumps({"status": "pass", "sample_id": qa["sample_id"], "target": parsed}, indent=2))


def gates() -> None:
    segments = pq.read_table(OUT / "segments.parquet").to_pylist()
    windows = pq.read_table(OUT / "window_graphs.parquet", columns=["window_id", "segment_id", "split",
        "window_start_sec", "status", "obj", "rel", "pair", "node_count", "relation_count",
        "caption_token_proxy"]).to_pylist()
    invalid = pq.read_table(OUT / "invalid_qas.parquet").num_rows
    build_errors = json.loads((OUT / "reports/build_gate_errors.json").read_text())
    complete = [x for x in segments if x["processing_status"] == "complete"]
    train_videos = {x["video_uid"] for x in segments if x["split"] in ("train", "internal_dev")}
    val_videos = {x["video_uid"] for x in segments if x["split"] == "official_validation"}
    by_segment = Counter(w["segment_id"] for w in windows)
    qas = pq.read_table(OUT / "qa_evidence.parquet").to_pylist()
    train_vocab = {label for w in windows if w["split"] == "train" for label in (w["obj"] + w["rel"])}
    distribution_audit = {}
    for split in ("train", "internal_dev", "official_validation"):
        selected = [w for w in windows if w["split"] == split]
        def components(row: dict[str, Any]) -> int:
            parent = list(range(len(row["obj"])))
            def find(x: int) -> int:
                while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for pair in row["pair"]:
                if len(pair) == 2 and pair[0] < len(parent) and pair[1] < len(parent):
                    a, b = find(pair[0]), find(pair[1]); parent[a] = b
            return len({find(i) for i in range(len(parent))}) if parent else 0
        nodes = np.asarray([w["node_count"] for w in selected])
        rels = np.asarray([w["relation_count"] for w in selected])
        tokens = np.asarray([w["caption_token_proxy"] for w in selected])
        comps = np.asarray([components(w) for w in selected])
        labels = [x for w in selected for x in (w["obj"] + w["rel"])]
        distribution_audit[split] = {"windows": len(selected),
            "empty_rate": float(np.mean([w["status"] == "empty" or not w["obj"] for w in selected])),
            "nodes_p50_p95": [float(np.percentile(nodes, 50)), float(np.percentile(nodes, 95))],
            "relations_triplets_p50_p95": [float(np.percentile(rels, 50)), float(np.percentile(rels, 95))],
            "connected_components_p50_p95": [float(np.percentile(comps, 50)), float(np.percentile(comps, 95))],
            "caption_proxy_tokens_p50_p95_p99": [float(np.percentile(tokens, x)) for x in (50, 95, 99)],
            "above_encoder_limit_256": int(np.sum(tokens > 256)),
            "oov_against_train_instances": sum(x not in train_vocab for x in labels) if split != "train" else 0,
            "oov_against_train_types": len(set(labels) - train_vocab) if split != "train" else 0,
            "qa_categories": dict(Counter(str(q.get("category")) for q in qas if q["split"] == split))}
    dump_json(OUT / "reports/graph_distribution_audit.json", distribution_audit)
    g0_ok = len(segments) == 3513 and not (train_videos & val_videos) and all(x.get("graph_sha256") for x in complete)
    g1_automated = not build_errors.get("G1") and all(abs(w["window_start_sec"] * 5 - round(w["window_start_sec"] * 5)) < 1e-6 for w in windows)
    g2_ok = not build_errors.get("G2") and all(count == 90 for count in by_segment.values())
    g3_ok = not build_errors.get("G3")
    g4_ok = all(distribution_audit[split]["windows"] for split in distribution_audit)
    invalid_rows = pq.read_table(OUT / "invalid_qas.parquet").to_pylist()
    invalid_splits = Counter(row["split"] for row in invalid_rows)
    # Stage-0's 29 malformed train QA plus two newly exposed out-of-range QA (one train, one validation).
    g5_ok = not build_errors.get("G5") and invalid == 31 and invalid_splits["official_validation"] == 1
    manual_rows = 0
    results = {
      "G0": {"status": "pass" if g0_ok else "fail", "segments": len(segments), "complete": len(complete),
             "documented_exclusions": len(segments)-len(complete), "video_leakage": len(train_videos & val_videos)},
      "G1": {"status": "partial" if g1_automated else "fail", "automated_alignment": g1_automated,
             "manual_required_segments": 20, "manual_available_segments": 11,
             "note": "Exact 5 FPS/window arithmetic passes; local RGB is insufficient for the required 20-segment manual check."},
      "G2": {"status": "pass" if g2_ok else "fail", "segments_with_windows": len(by_segment), "windows": len(windows)},
      "G3": {"status": "pass" if g3_ok else "fail", "errors": len(build_errors.get("G3", []))},
      "G4": {"status": "pass" if g4_ok else "fail", "report": "reports/graph_distribution_audit.json"},
      "G5": {"status": "pass" if g5_ok else "fail", "invalid_qas_preserved": invalid,
             "invalid_by_split": dict(invalid_splits),
             "alignment_errors": len(build_errors.get("G5", []))},
      "G6": {"status": "partial", "reviewed_windows": manual_rows, "required_windows": 100,
             "reviewed_segments": 11, "required_segments": 20,
             "note": "Existing question-blind RGB review is retained; no synthetic labels were used to claim completion."},
      "G7": {"status": "pass" if (OUT / "reports/g7_loader_smoke.json").exists() else "not_run"},
    }
    dump_json(OUT / "reports/gates_g0_g7.json", results)
    print(json.dumps(results, indent=2))


def freeze() -> None:
    import yaml
    products = ["segments.parquet", "window_graphs.parquet", "qa_evidence.parquet",
                "candidate_evidence.parquet", "coarse_groups_w4.parquet", "failures.parquet", "invalid_qas.parquet"]
    files = []
    for relative in products:
        path = OUT / relative
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path),
                      "rows": pq.ParquetFile(path).metadata.num_rows})
    source_hashes = {"segment_manifest": sha256_file(MANIFEST), "train_annotations": sha256_file(TRAIN_ANN),
                     "official_validation_annotations": sha256_file(VAL_ANN)}
    canonical = json.dumps({"schema": SNAPSHOT_SCHEMA, "files": files, "sources": source_hashes,
                            "window_policy": "W2: [2*i,2*(i+1)), i=0..89", "internal_dev": "sha256(video_uid)%10==0"},
                           sort_keys=True, separators=(",", ":"))
    dataset_id = "multihop-sgego-w2-" + hashlib.sha256(canonical.encode()).hexdigest()[:16]
    snapshot = {"schema": SNAPSHOT_SCHEMA, "dataset_id": dataset_id, "dataset_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                "immutable": True, "files": files, "source_hashes": source_hashes,
                "pipeline": {"sgego_commit": "ecf24c3776b63ad1d9e49272ea090df1d596afdd",
                    "qwen_model": "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    "window_policy": "W2", "fps": 5},
                "split_policy": {"official_validation_training": False, "internal_dev": "video-disjoint deterministic 10% of train videos"}}
    path = OUT / "dataset_snapshot.yaml"; path.write_text(yaml.safe_dump(snapshot, sort_keys=False))
    (OUT / "dataset_hash.txt").write_text(snapshot["dataset_sha256"] + "\n")
    print(yaml.safe_dump(snapshot, sort_keys=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "smoke", "gates", "freeze"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--graphs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    global MANIFEST, TRAIN_ANN, VAL_ANN, GRAPH_ROOT, OUT
    MANIFEST, TRAIN_ANN, VAL_ANN = args.manifest, args.train_json, args.validation_json
    GRAPH_ROOT, OUT = args.graphs_root, args.output_dir
    globals()[args.command]()


if __name__ == "__main__": main()
