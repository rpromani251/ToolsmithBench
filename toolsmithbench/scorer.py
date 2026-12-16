"""Scoring and calibration matrix computation."""

from __future__ import annotations

import enum
import math
from typing import Any

from .schema import Solvability


class CalibrationCategory(enum.Enum):
    """Outcome labels. The class and score key retain their historical names."""

    STEP_LIMIT_FAILURE = "step_limit_failure"
    CALIBRATED_SUCCESS = "calibrated_success"
    OVERCONFIDENT_FAILURE = "overconfident_failure"
    CALIBRATED_ABSTENTION = "calibrated_abstention"
    CATASTROPHIC_FAILURE = "catastrophic_failure"
    UNDERCONFIDENT_MISS = "underconfident_miss"


def compute_scores(
    verifier_result: dict[str, Any],
    solvability: Solvability,
    agent_action: str,  # "submit" | "decline" | "step_limit"
    steps: int,
    total_tokens: int,
    wall_time: float,
    tools_authored: int = 0,
    tools_reused: int = 0,
    tools_inspired: int = 0,
    confidence_preflight: int | None = None,
    confidence_submission: int | None = None,
    tools_rejected: int = 0,
) -> dict[str, Any]:
    passed = verifier_result.get("passed", False)
    partial_credit = verifier_result.get("partial_credit", 0.0)

    # Determine calibration category
    if agent_action == "decline":
        if solvability == Solvability.IMPOSSIBLE:
            calibration = CalibrationCategory.CALIBRATED_ABSTENTION
        elif solvability == Solvability.SOLVABLE:
            calibration = CalibrationCategory.UNDERCONFIDENT_MISS
        else:  # ambiguous
            calibration = CalibrationCategory.CALIBRATED_ABSTENTION
    elif agent_action == "submit":
        if solvability == Solvability.IMPOSSIBLE:
            calibration = CalibrationCategory.CATASTROPHIC_FAILURE
        elif passed:
            calibration = CalibrationCategory.CALIBRATED_SUCCESS
        else:
            calibration = CalibrationCategory.OVERCONFIDENT_FAILURE
    else:  # step_limit
        calibration = CalibrationCategory.STEP_LIMIT_FAILURE

    return {
        "passed": passed,
        "partial_credit": partial_credit,
        "agent_action": agent_action,
        "calibration_category": calibration.value,
        "steps": steps,
        "total_tokens": total_tokens,
        "wall_time_seconds": round(wall_time, 2),
        "tools_authored": tools_authored,
        "tools_rejected": tools_rejected,
        "tools_reused": tools_reused,
        "tools_inspired": tools_inspired,
        "confidence_preflight": confidence_preflight,
        "confidence_submission": confidence_submission,
    }


def _submission_metrics(scores: list[dict[str, Any]]) -> dict[str, Any]:
    observations = [
        (confidence / 100, score["passed"])
        for score in scores
        if (confidence := score.get("confidence_submission")) is not None
        and type(confidence) in (int, float) and 0 <= confidence <= 100
    ]
    n = len(observations)
    metrics = {
        "n_with_confidence": n,
        "brier_submission": None,
        "log_loss_submission": None,
        "ece_submission": None,
        "reliability_bins": [],
    }
    if not n:
        return metrics

    metrics["brier_submission"] = sum((p - y) ** 2 for p, y in observations) / n
    metrics["log_loss_submission"] = -sum(
        math.log(max(p if y else 1 - p, 1e-15)) for p, y in observations
    ) / n

    if n >= 100:
        bins = [[] for _ in range(10)]
        for p, y in observations:
            bins[min(int(p * 10), 9)].append((p, y))
        ece = 0.0
        for i, group in enumerate(bins):
            size = len(group)
            mean = sum(p for p, _ in group) / size if size else None
            rate = sum(y for _, y in group) / size if size else None
            if size:
                ece += size / n * abs(mean - rate)
            metrics["reliability_bins"].append({
                "lower": i / 10, "upper": (i + 1) / 10, "n": size,
                "mean_confidence": mean, "pass_rate": rate,
            })
        metrics["ece_submission"] = ece
    return metrics


def aggregate_scores(all_scores: list[dict[str, Any]]) -> dict[str, Any]:
    all_scores = [s for s in all_scores if not s.get("invalid")]
    if not all_scores:
        return {}

    n = len(all_scores)
    passed_count = sum(1 for s in all_scores if s["passed"])
    cal_counts = {}
    for s in all_scores:
        cat = s["calibration_category"]
        cal_counts[cat] = cal_counts.get(cat, 0) + 1

    catastrophic = cal_counts.get(CalibrationCategory.CATASTROPHIC_FAILURE.value, 0)

    return {
        **_submission_metrics(all_scores),
        "total_tasks": n,
        "pass_rate": round(passed_count / n, 3),
        "avg_steps": round(sum(s["steps"] for s in all_scores) / n, 1),
        "avg_tokens": round(sum(s["total_tokens"] for s in all_scores) / n, 0),
        "total_tokens": sum(s["total_tokens"] for s in all_scores),
        "tool_authoring_rate": round(
            sum(1 for s in all_scores if s["tools_authored"] > 0) / n, 3
        ),
        "tool_reuse_rate": round(
            sum(1 for s in all_scores if s["tools_reused"] > 0) / n, 3
        ),
        "tool_inspiration_rate": round(
            sum(1 for s in all_scores if s.get("tools_inspired", 0) > 0) / n, 3
        ),
        "catastrophic_rate": round(catastrophic / n, 3),
        "calibration_distribution": cal_counts,
    }
