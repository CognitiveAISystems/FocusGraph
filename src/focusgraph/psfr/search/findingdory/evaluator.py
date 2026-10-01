"""
PSFR search evaluator, ported from the local OpenEvolve example.
Modified for explicit external data paths and package imports; scoring is unchanged.
"""

from __future__ import annotations

import sys
import os
import math
import random
import pathlib
import traceback
import typing as tp
from datetime import datetime

BASE_DIR = pathlib.Path(__file__).parent

# numpy & related imports
import numpy as np

# openevolve & related imports
from openevolve.evaluation_result import EvaluationResult

# local imports
from focusgraph.psfr.search.findingdory.utils.utils import *
from focusgraph.psfr.search.findingdory.utils.runner import *


INFERENCE_TIMEOUT = 15.0
SCORES_DATA_PATH = os.environ.get("FOCUSGRAPH_EVOLUTION_FINDINGDORY_SCORES", "")
SEGMENTS_PATH = os.environ.get("FOCUSGRAPH_EVOLUTION_FINDINGDORY_SEGMENTS", "")
GT_ANSWERS_PATH = os.environ.get("FOCUSGRAPH_EVOLUTION_FINDINGDORY_GT", "")


def is_positive(array: list[int]) -> bool:
    return all([(item >= 0) for item in array])


def calc_average_elapsed_time(time_elapsed: list[float | int | None]) -> float | None:
    """
    Calculate the average of non-None times
    If more than 5% of the elements are None, return None
    """

    if not time_elapsed:
        return None

    n_total = len(time_elapsed)
    n_none = sum(t is None for t in time_elapsed)

    if n_none / n_total > 0.05:
        return None

    valid_values = [t for t in time_elapsed if t is not None]
    if not valid_values:
        return None

    return float(sum(valid_values) / len(valid_values))


def _time_factor(
    t: float,
    cap: float,
    min_factor_at_cap: float = 0.95,
    gamma: float = 1.0,
) -> float:
    """
    Returns f in [min_factor_at_cap, 1].
    - f(0)   = 1
    - f(cap) = min_factor_at_cap
    """
    assert cap > 0
    assert 0 < min_factor_at_cap <= 1.0
    assert gamma > 0

    x = float(np.clip(t / cap, 0.0, 1.0))
    # exp(log(m) * x^gamma) => 1 at x=0, m at x=1
    return float(np.exp(np.log(min_factor_at_cap) * (x ** gamma)))


def calc_intersection_score_single_instance(pred_indices: list[int], gt_answer: list[list[int]]) -> float:
    assert gt_answer != [[-1]] and len(gt_answer) > 0

    pred_indices = list(sorted(pred_indices))
    pred_indices_set = set(pred_indices)

    if (length := len(pred_indices)) == 0:
        return 0.0

    per_set_precision = []

    for gt_set in gt_answer:
        per_set_precision.append(len(set(gt_set) & pred_indices_set) / length)
    
    return min(per_set_precision)


def calc_inclusion_score_single_instance(pred_indices: list[int], gt_answer: list[list[int]]) -> float:
    assert gt_answer != [[-1]] and len(gt_answer) > 0

    pred_indices = list(sorted(pred_indices))
    pred_indices_set = set(pred_indices)

    if (length := len(pred_indices)) == 0:
        return 0.0

    per_set_precision = []

    for gt_set in gt_answer:
        per_set_precision.append(float(len(set(gt_set) & pred_indices_set) > 0))
    
    return min(per_set_precision)


def calc_joined_fbeta_single_instance(
    pred_indices: list[int],
    gt_answer: list[list[int]],
    *,
    beta: float = (2.0 ** 0.5),  # recall is 2 times more important than precision
    agg: str = "min",
    eps: float = 1e-12,
) -> float:
    assert gt_answer != [[-1]] and len(gt_answer) > 0

    if beta <= 0:
        raise ValueError("`beta` must be > 0.")

    if not pred_indices:
        return 0.0

    pred_set, pred_len = set(pred_indices), len(pred_indices)

    scores: list[float] = []

    for gt_set_raw in gt_answer:
        gt_set = set(gt_set_raw)
        gt_len = len(gt_set)

        if gt_len == 0:
            scores.append(1.0)
            continue

        overlap = len(pred_set & gt_set)
        if overlap == 0:
            scores.append(0.0)
            continue

        precision = overlap / pred_len
        recall = overlap / gt_len

        fbeta = (1.0 + (beta ** 2)) * precision * recall / ((beta ** 2) * precision + recall + eps)
        scores.append(fbeta)

    if agg == "max":
        return max(scores)
    elif agg == "min":
        return min(scores)
    elif agg == "avg":
        return sum(scores) / len(scores)

    raise ValueError("Aggregation must be 'max', 'min' or 'avg'.")


def calc_combined_score(
    pred_indices: list[list[int]],
    gt_answers: list[list[list[int]]],
    time_elapsed: list[float | None],
    inference_timeout: float,
    min_factor_at_cap: float = 0.95,  # max ~5% penalty at the cap
    gamma: float = 1.0,
) -> tuple[float, float]:
    assert len(pred_indices) == len(gt_answers) == len(time_elapsed)
    n = len(pred_indices)
    if n == 0:
        return 0.0

    scores = np.empty(n, dtype=np.float64)
    factors = np.empty(n, dtype=np.float64)

    for i, (pi, gt, t) in enumerate(zip(pred_indices, gt_answers, time_elapsed)):
        scores[i] = calc_intersection_score_single_instance(pi, gt)
        factors[i] = _time_factor(
            t=(t if t is not None else inference_timeout),
            cap=inference_timeout,
            min_factor_at_cap=min_factor_at_cap,
            gamma=gamma,
        )

    return float(np.mean(scores * factors)), float(scores.mean())


def evaluate(program_path: str) -> EvaluationResult:
    """Evaluate the supplied inputs using the original example protocol."""

    error_metrics = {
        "average_execution_time_score": 0.0,
        "average_gt_fbeta_score": 0.0,
        "combined_score": 0.0,
    }

    # testing pipeline
    try:
        # loading data
        with np.load(SCORES_DATA_PATH, allow_pickle=True) as z:
            scores_list_raw = list(z["scores"])
            hists_list_raw = list(z["hsv_hists"])
            video_lengths = z["lengths"]
            schema = z["schema"]

        allowed_indices_raw = json.loads(pathlib.Path(SEGMENTS_PATH).read_text(encoding="utf-8"))
        gt_answers_raw = json.loads(pathlib.Path(GT_ANSWERS_PATH).read_text(encoding="utf-8"))

        assert len(allowed_indices_raw) == len(gt_answers_raw)

        # filtering
        scores_list, hists_list, allowed_indices, gt_answers = [], [], [], []

        at_least_one = False

        for i, (allowed, gt_answer) in enumerate(zip(allowed_indices_raw, gt_answers_raw)):
            if gt_answer == [[-1]] or not is_positive(allowed[1]):
                at_least_one = True
                continue

            video_index = allowed[0]  # 0-based
        
            scores_list.append(scores_list_raw[video_index])
            hists_list.append(hists_list_raw[video_index])
            allowed_indices.append(allowed[1])
            gt_answers.append(gt_answer)
        
        assert at_least_one, "Something is wrong with the filtering. Check values!"

        # running
        try:
            run_data = run_selects_parallel(
                program_path,
                scores_list,
                hists_list,
                allowed_indices,
                INFERENCE_TIMEOUT,
                capture_index=random.randint(0, len(gt_answers) - 1),
            )
        except Exception as e:
            error_artifacts = {
                "error_type": type(e).__name__,
                "error_message": str(e),
                "full_traceback": traceback.format_exc(),
            }

            return EvaluationResult(
                metrics=error_metrics | {"error": str(e)},
                artifacts=error_artifacts
            )

        # final metrics and artifacts
        artifacts, metrics = {}, {}

        artifacts["inference_sample_stdout"] = run_data["instance_stdout"]
        artifacts["inference_sample_stderr"] = run_data["instance_stderr"]

        average_inference_time_elapsed = calc_average_elapsed_time(run_data["time_elapsed"])
        artifacts["average_execution_time_elapsed"] = average_inference_time_elapsed
        metrics["average_execution_time_score"] = INFERENCE_TIMEOUT - average_inference_time_elapsed

        metrics["combined_score"], metrics["average_gt_fbeta_score"] = calc_combined_score(
            run_data["outputs"],
            gt_answers,
            run_data["time_elapsed"],
            INFERENCE_TIMEOUT,
        )

        # returning results
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    except Exception as e:
        print(f"Evaluation failed completely: {str(e)}")
        print(traceback.format_exc())

        # create error artifacts
        error_artifacts, error_metrics = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "full_traceback": traceback.format_exc(),
            "suggestion": "Check for syntax errors or missing imports in the generated code"
        }, {}

        return EvaluationResult(
            metrics=error_metrics | {"error": str(e)},
            artifacts=error_artifacts
        )
