import math

import pytest

from toolsmithbench.schema import Solvability
from toolsmithbench.scorer import aggregate_scores, compute_scores


def score(passed, confidence, action="submit"):
    return compute_scores({"passed": passed}, Solvability.SOLVABLE, action,
                          1, 10, 0.1, confidence_submission=confidence)


def test_step_limit_is_a_distinct_outcome():
    assert score(False, None, "step_limit")["calibration_category"] == "step_limit_failure"
    assert score(False, 10)["calibration_category"] == "overconfident_failure"


def test_confidence_is_scored_separately_from_outcomes():
    scores = [score(True, 80), score(False, 40), score(False, None)]
    metrics = aggregate_scores(scores)
    assert metrics["n_with_confidence"] == 2
    assert metrics["brier_submission"] == pytest.approx(0.1)
    assert metrics["log_loss_submission"] == pytest.approx(-math.log(0.8 * 0.6) / 2)
    assert metrics["ece_submission"] is None
    assert metrics["pass_rate"] == 0.333
    assert metrics["calibration_distribution"]["overconfident_failure"] == 2


def test_no_confidence_or_invalid_runs():
    metrics = aggregate_scores([score(True, None), {"invalid": True}])
    assert metrics["total_tasks"] == 1
    assert metrics["n_with_confidence"] == 0
    assert metrics["brier_submission"] is metrics["log_loss_submission"] is None


def test_reliability_bins_and_endpoints():
    metrics = aggregate_scores([score(True, 100), score(True, 0), score(False, 50)] * 40)
    assert metrics["ece_submission"] == pytest.approx(0.5)
    assert math.isfinite(metrics["log_loss_submission"])
    bins = metrics["reliability_bins"]
    assert len(bins) == 10
    assert [b["n"] for b in bins] == [40, 0, 0, 0, 0, 40, 0, 0, 0, 40]
    assert bins[0]["pass_rate"] == 1
    assert bins[-1]["mean_confidence"] == 1
