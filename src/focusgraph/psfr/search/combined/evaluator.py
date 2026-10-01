"""
PSFR search evaluator, ported from the local OpenEvolve example.
Modified for explicit external data paths and package imports; scoring is unchanged.
"""

from __future__ import annotations

import sys
import math
import json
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
from focusgraph.psfr.search.combined.evaluators.findingdory.evaluator import evaluate as findingdory_evaluate
from focusgraph.psfr.search.combined.evaluators.gens.evaluator import evaluate as gens_evaluate


def add_data_inplace(data: dict, new_data: dict, prefix: str) -> None:
    for key, value in new_data.items():
        data[prefix + key] = value


def calc_combined_score(
    findingdory_combined_score: float,
    gens_combined_score: float,
    baseline_1: float = 0.36,
    baseline_2: float = 0.64,
    eps: float = 1e-12,
) -> float:
    if not math.isfinite(findingdory_combined_score) or not math.isfinite(gens_combined_score):
        raise ValueError("Both metrics must be finite numbers.")

    if findingdory_combined_score < 0 or gens_combined_score < 0:
        raise ValueError("Both metrics must be non-negative numbers.")

    norm_1 = (findingdory_combined_score + eps) / baseline_1
    norm_2 = (gens_combined_score + eps) / baseline_2

    return math.sqrt(norm_1 * norm_2) - 1.0


def evaluate(program_path: str, max_frames: int = 16) -> EvaluationResult:
    """Evaluate the supplied inputs using the original example protocol."""

    assert max_frames == 16, "You need to change the combined score for custom `max_frames`."

    error_metrics = {
        "average_execution_time_score": 0.0,

        "average_intersection_score": 0.0,
        "average_intersection_timed_score": 0.0,

        "average_inclusion_score": 0.0,
        "average_inclusion_timed_score": 0.0,

        "average_fbeta_score": 0.0,
        "average_fbeta_timed_score": 0.0,

        "combined_score": 0.0,
    }

    # testing pipeline
    try:
        # final metrics and artifacts
        artifacts, metrics = {}, {}

        # running FindingDory evaluation
        try:
            findingdory_evaluation_result = findingdory_evaluate(program_path, max_frames=max_frames)

            add_data_inplace(artifacts, findingdory_evaluation_result.artifacts, "findingdory-")
            add_data_inplace(metrics, findingdory_evaluation_result.metrics, "findingdory-")
        except Exception as e:
            error_artifacts = {
                "error_type": type(e).__name__,
                "error_message": "FindingDory dataset evaluation error: " + str(e),
                "full_traceback": traceback.format_exc(),
            }

            return EvaluationResult(
                metrics=error_metrics | {"error": str(e)},
                artifacts=error_artifacts
            )

        # running GenS evaluation
        try:
            findingdory_evaluation_result = gens_evaluate(program_path, max_frames=max_frames)

            add_data_inplace(artifacts, findingdory_evaluation_result.artifacts, "gens-")
            add_data_inplace(metrics, findingdory_evaluation_result.metrics, "gens-")
        except Exception as e:
            error_artifacts = {
                "error_type": type(e).__name__,
                "error_message": "GenS dataset evaluation error: " + str(e),
                "full_traceback": traceback.format_exc(),
            }

            return EvaluationResult(
                metrics=error_metrics | {"error": str(e)},
                artifacts=error_artifacts
            )

        # calculation of the final score
        metrics["combined_score"] = calc_combined_score(metrics["findingdory-combined_score"], metrics["gens-combined_score"])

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
