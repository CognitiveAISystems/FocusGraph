"""
PSFR search evaluator, ported from the local OpenEvolve example.
Modified for explicit external data paths and package imports; scoring is unchanged.
"""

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
from focusgraph.psfr.search.combined.evaluators.gens.utils.utils import *
from focusgraph.psfr.search.combined.evaluators.gens.utils.runner import *


INFERENCE_TIMEOUT = 15.0
SCORES_DATA_PATH = os.environ.get("FOCUSGRAPH_EVOLUTION_GENS_SCORES", "")
GT_ANSWERS_PATH = os.environ.get("FOCUSGRAPH_EVOLUTION_GENS_GT", "")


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


def calc_weighted_intersection_score_single_instance(pred_indices: list[int], gt_answer: dict) -> float:
    assert len(gt_answer["frames_indices"]) > 0 and all(map(lambda x: isinstance(x, int), gt_answer["frames_indices"]))

    pred_indices = list(sorted(pred_indices))
    pred_indices_set = set(pred_indices)
    
    if (length := len(pred_indices)) == 0:
        return 0.0
    
    gt_frames_indices_set = set(gt_answer["frames_indices"])
    per_index_precision = []
    
    for pred_index in pred_indices_set:
        if pred_index not in gt_frames_indices_set:
            per_index_precision.append(0.0)
        else:
            index_in_gt = gt_answer["frames_indices"].index(pred_index)
            per_index_precision.append(gt_answer["gpt_scores"][index_in_gt])  # in {1, 2, 3, 4, 5}
        
    return sum(per_index_precision) / length


def calc_inclusion_score_single_instance(pred_indices: list[int], gt_answer: dict) -> float:
    assert len(gt_answer["frames_indices"]) > 0 and all(map(lambda x: isinstance(x, int), gt_answer["frames_indices"]))

    pred_indices = list(sorted(pred_indices))
    pred_indices_set = set(pred_indices)
    
    if (length := len(pred_indices)) == 0:
        return 0.0
    
    gt_frames_indices_set = set(gt_answer["frames_indices"])

    return float(len(gt_frames_indices_set & pred_indices_set) > 0)


def calc_joined_fbeta_single_instance(
    pred_indices: list[int],
    gt_answer: dict,
    *,
    beta: float = (2.0 ** 0.5),  # recall is 2 times more important than precision
    eps: float = 1e-12,
) -> float:
    assert len(gt_answer["frames_indices"]) > 0 and all(map(lambda x: isinstance(x, int), gt_answer["frames_indices"]))

    if beta <= 0:
        raise ValueError("`beta` must be > 0.")

    if not pred_indices:
        return 0.0

    pred_set, pred_len = set(pred_indices), len(pred_indices)

    gt_set = set(gt_answer["frames_indices"])
    gt_len = len(gt_set)

    if gt_len == 0:
        return 1.0

    overlap = len(pred_set & gt_set)
    if overlap == 0:
        return 0.0

    precision = overlap / pred_len
    recall = overlap / gt_len

    score = (1.0 + (beta ** 2)) * precision * recall / ((beta ** 2) * precision + recall + eps)
    return score


def calc_scores(
    pred_indices: list[list[int]],
    gt_answers: list[dict],
    time_elapsed: list[float | None],
    inference_timeout: float,
    min_factor_at_cap: float = 0.95,  # max ~5% penalty at the cap
    gamma: float = 1.0,
) -> dict:
    assert len(pred_indices) == len(gt_answers) == len(time_elapsed)
    n = len(pred_indices)
    if n == 0:
        return 0.0, 0.0

    weighted_intersection_scores = np.empty(n, dtype=np.float64)
    inclusion_scores = np.empty(n, dtype=np.float64)
    fbeta_scores = np.empty(n, dtype=np.float64)

    factors = np.empty(n, dtype=np.float64)

    for i, (pi, gt, t) in enumerate(zip(pred_indices, gt_answers, time_elapsed)):
        weighted_intersection_scores[i] = calc_weighted_intersection_score_single_instance(pi, gt)
        inclusion_scores[i] = calc_inclusion_score_single_instance(pi, gt)
        fbeta_scores[i] = calc_joined_fbeta_single_instance(pi, gt)

        factors[i] = _time_factor(
            t=(t if t is not None else inference_timeout),
            cap=inference_timeout,
            min_factor_at_cap=min_factor_at_cap,
            gamma=gamma,
        )

    return {
        "average_weighted_intersection_score": float(weighted_intersection_scores.mean()),
        "average_weighted_intersection_timed_score": float(np.mean(weighted_intersection_scores * factors)),

        "average_inclusion_score": float(inclusion_scores.mean()),
        "average_inclusion_timed_score": float(np.mean(inclusion_scores * factors)),

        "average_fbeta_score": float(fbeta_scores.mean()),
        "average_fbeta_timed_score": float(np.mean(fbeta_scores * factors)),
    }


def calc_combined_score(average_intersection_score: float, average_inclusion_score: float, average_fbeta_score: float) -> float:
    m1_low, m1_high = 0.426, 0.521
    m2_low, m2_high = 0.770, 0.890
    m3_low, m3_high = 0.1300, 0.1400

    n1 = max(0.0, (average_intersection_score - m1_low) / (m1_high - m1_low))
    n2 = max(0.0, (average_inclusion_score - m2_low) / (m2_high - m2_low))
    n3 = max(0.0, (average_fbeta_score - m3_low) / (m3_high - m3_low))

    eps = 1e-12
    return ((n1 + eps) * (n2 + eps) * (n3 + eps)) ** (1.0 / 3.0)


def evaluate(program_path: str, max_frames: int = 16) -> EvaluationResult:
    """Evaluate the supplied inputs using the original example protocol."""

    assert max_frames == 16, "You need to change the combined score for custom `max_frames`."

    error_metrics = {
        "average_execution_time_score": 0.0,

        "average_weighted_intersection_score": 0.0,
        "average_weighted_intersection_timed_score": 0.0,

        "average_inclusion_score": 0.0,
        "average_inclusion_timed_score": 0.0,

        "average_fbeta_score": 0.0,
        "average_fbeta_timed_score": 0.0,

        "combined_score": 0.0,
    }

    # testing pipeline
    try:
        # loading data
        with np.load(SCORES_DATA_PATH, allow_pickle=True) as z:
            scores_dict_raw = z["scores"].item()
            hists_dict_raw = z["hsv_hists"].item()

        gt_answers_list_raw = json.loads(pathlib.Path(GT_ANSWERS_PATH).read_text(encoding="utf-8"))

        # sorting and forming runner's input
        scores_list, hists_list, allowed_indices = [], [], []

        video_ids_in_order = list(scores_dict_raw.keys())
        video_ids_to_indices_mapping = {
            video_id: i
            for i, video_id in enumerate(video_ids_in_order)
        }

        for video_id in video_ids_in_order:
            scores, hsv_hists = scores_dict_raw[video_id], hists_dict_raw[video_id]
            assert scores.shape[0] == hsv_hists.shape[0]

            scores_list.append(scores)
            hists_list.append(hsv_hists)
            allowed_indices.append(list(range(scores.shape[0])))
        
        assert len(scores_list) == len(hists_list) == len(allowed_indices)

        # running
        try:
            run_data = run_selects_parallel(
                program_path,
                scores_list,
                hists_list,
                allowed_indices,
                INFERENCE_TIMEOUT,
                capture_index=random.randint(0, len(scores_list) - 1),
                max_frames=max_frames,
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

        # multiplying results back to questions
        results_multiplied, time_elapsed_multiplied, gt_answers = [], [], []

        for question_data in gt_answers_list_raw:
            if len(question_data["frames_indices"]) == 0: continue

            video_id = question_data["video_id"]
            video_index_in_run_data = video_ids_to_indices_mapping[video_id]

            results_multiplied.append(run_data["outputs"][video_index_in_run_data])
            time_elapsed_multiplied.append(run_data["time_elapsed"][video_index_in_run_data])
            gt_answers.append({
                "frames_indices": question_data["frames_indices"],
                "gpt_scores": question_data["gpt_scores"],
            })

        # calculation of scores
        scores_stats = calc_scores(
            results_multiplied,
            gt_answers,
            time_elapsed_multiplied,
            INFERENCE_TIMEOUT,
        )
        for key, value in scores_stats.items():
            metrics[key] = value

        # calculation of the final score
        metrics["combined_score"] = calc_combined_score(metrics["average_weighted_intersection_timed_score"], metrics["average_inclusion_timed_score"], metrics["average_fbeta_timed_score"])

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
