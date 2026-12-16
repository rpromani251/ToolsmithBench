"""Reference counts and closed-form checks, using synthetic observations."""

import json

import pytest
from click.testing import CliRunner

from toolsmithbench import reporting
from toolsmithbench.cli import cli


def row(seed, passed, condition="lib_on", model="agent"):
    return {
        "model": model,
        "task_id": "t05_seq_connected_region",
        "difficulty": "standard",
        "instance_id": f"standard-{seed}",
        "condition": condition,
        "passed": passed,
        "tools_authored": 1,
        "tools_reused": 2,
        "tools_rejected": 0,
    }


def test_wilson_intervals_and_missing_pairs():
    stats = reporting.instance_statistics([row(i, i < 5) for i in range(10)])
    (group,) = stats["groups"]
    assert group["passed"] == 5
    assert group["wilson_95"] == pytest.approx([0.236593, 0.763407], abs=1e-6)
    assert group["mean_tools_reused"] == 2
    assert not stats["pairs"]
    assert reporting.instance_statistics([])["groups"] == []


def test_exact_mcnemar_and_unmatched_instances():
    rows = [row(i, True) for i in range(8)]
    rows += [row(i, i == 6, "lib_off") for i in range(7)]
    rows += [row(100, False, "lib_off"), row(1, True, model="agent-2")]
    rows += [dict(row(101, True), invalid=True)]
    stats = reporting.instance_statistics(rows)
    assert len(stats["groups"]) == 3
    (pair,) = stats["pairs"]
    assert pair["n"] == 7 and pair["on_only"] == 6 and pair["off_only"] == 0
    assert pair["unmatched_on"] == pair["unmatched_off"] == 1
    assert pair["delta"] == pytest.approx(6 / 7)
    assert pair["p_exact"] == pytest.approx(2 / 64)


def test_no_false_pairing_or_duplicate_counting():
    rows = [row(1, True), row(2, True, "lib_off")]
    (pair,) = reporting.instance_statistics(rows)["pairs"]
    assert pair["n"] == 0 and pair["p_exact"] is pair["delta"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        reporting.instance_statistics(rows + [row(1, False)])
    (pair,) = reporting.instance_statistics([row(1, True), row(1, True, "lib_off")])["pairs"]
    assert pair["p_exact"] == 1.0


def test_report_writes_machine_and_human_readable_results(tmp_path):
    source = tmp_path / "scores.json"
    source.write_text(json.dumps([row(1, True), row(1, False, "lib_off")]))
    result = CliRunner().invoke(cli, ["report", "--results-dir", str(tmp_path), "--scores", str(source)])
    assert result.exit_code == 0, result.output
    markdown = (tmp_path / "reports/comparison.md").read_text()
    assert "Wilson" in markdown and "McNemar" in markdown and "standard" in markdown
    data = json.loads((tmp_path / "reports/statistics.json").read_text())
    assert data["pairs"][0]["delta"] == 1
    assert data["groups"][0]["n"] == 1


def test_invalid_scores_are_counted_as_exclusions(tmp_path):
    source = tmp_path / "scores.json"
    source.write_text(json.dumps([row(1, True), {"invalid": True, "error": "harness stopped"}]))
    result = CliRunner().invoke(cli, ["report", "--results-dir", str(tmp_path), "--scores", str(source)])
    assert result.exit_code == 0, result.output
    data = json.loads((tmp_path / "reports/statistics.json").read_text())
    assert data["excluded"] == 1
    assert "FAIL" not in (tmp_path / "reports/comparison.md").read_text()


def test_ablation_preserves_each_instance():
    on = [row(1, True), row(2, False)]
    off = [row(1, False, "lib_off"), row(2, False, "lib_off")]
    table = reporting.ablation_table(on, off)
    assert "1/2" in table and "+50.0 pp" in table
