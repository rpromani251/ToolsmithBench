"""Solver and generation tests. No models or credentials are needed."""

import pytest
from click.testing import CliRunner

from toolsmithbench.cli import cli

TASKS = ["t05_seq_connected_region", "t06_seq_inspection_path", "t07_seq_warehouse_layout"]


@pytest.mark.parametrize("task", TASKS)
def test_pysat_solves_generated_problem_and_oracle_accepts(task):
    from toolsmithbench.instances import make_problem, solve, validate_solution

    for profile in ("standard", "constrained"):
        problem = make_problem(task, 42, profile)
        assert make_problem(task, 42, profile) == problem
        assert make_problem(task, 43, profile) != problem
        answer = solve(task, problem)
        assert answer
        validate_solution(task, problem, answer)
        with pytest.raises(ValueError, match="oracle"):
            validate_solution(task, problem, {})


def test_grid_connectivity_is_required():
    from toolsmithbench.instances import solve

    problem = {
        "grid_rows": 1,
        "grid_cols": 4,
        "target_size": 2,
        "required_cells": [0, 3],
        "blocked_cells": [],
    }
    assert solve(TASKS[0], problem) is None


def test_inspection_path_cannot_hide_checkpoints_on_a_disconnected_cycle():
    from toolsmithbench.instances import solve

    # The graph is connected, but reaching the triangle requires revisiting node 1.
    problem = {
        "num_nodes": 6,
        "source": 0,
        "target": 2,
        "checkpoints": [4],
        "edges": [[0, 1], [1, 2], [1, 3], [3, 4], [4, 5], [3, 5]],
    }
    assert solve(TASKS[1], problem) is None


def test_corridor_checks_all_induced_edges():
    from toolsmithbench.instances import solve

    # All four remaining cells form a 2x2 square. Dropping one edge is illegal.
    problem = {
        "grid_rows": 3,
        "grid_cols": 4,
        "dock_cell": 1,
        "station_cell": 2,
        "corridor_size": 4,
        "fridge_size": 8,
        "blocked_cells": [],
        "required_fridge_cells": [0, 3, 4, 7, 8, 9, 10, 11],
    }
    assert solve(TASKS[2], problem) is None


def test_generate_and_recheck_batches(tmp_path):
    runner = CliRunner()
    output = tmp_path / "batch"
    args = [
        "generate-instances",
        "--output-dir",
        str(output),
        "--seed",
        "17",
        "--n-instances",
        "2",
        "--difficulty",
        "both",
    ]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(list(output.glob("*/*/workspace/data/problem.json"))) == 12
    assert not list(output.rglob("output.json"))
    assert runner.invoke(cli, args).exit_code != 0
    folder = output / "constrained-18" / TASKS[1]
    assert "12 checkpoint" in (folder / "workspace/instructions.md").read_text()
    verify = ["verify-instances", "--input-dir", str(output)]
    result = runner.invoke(cli, verify)
    assert result.exit_code == 0, result.output
    assert "12" in result.output
    (folder / "oracle/ground_truth.json").write_text("{}")
    assert runner.invoke(cli, verify).exit_code != 0


def test_failed_verification_publishes_nothing(monkeypatch, tmp_path):
    from toolsmithbench import instances

    monkeypatch.setattr(instances, "solve", lambda *a: None)
    result = CliRunner().invoke(cli, ["generate-instances", "--output-dir", str(tmp_path / "batch")])
    assert result.exit_code != 0
    assert "UNSAT" in result.output
    assert not list(tmp_path.iterdir())


def test_generated_task_runs_offline_with_identity(tmp_path, monkeypatch):
    from toolsmithbench import runner
    from toolsmithbench.llm import LLMResponse
    from toolsmithbench.reporting import load_results

    client = CliRunner()
    root = tmp_path / "instances"
    result = client.invoke(
        cli,
        [
            "generate-instances",
            "--output-dir",
            str(root),
            "--n-instances",
            "1",
            "--seed",
            "5",
            "--difficulty",
            "standard",
        ],
    )
    assert result.exit_code == 0, result.output
    monkeypatch.setattr("toolsmithbench.cli._approve", lambda *a: None)
    response = LLMResponse([{"id": "0", "name": "submit", "arguments": {}}], "", 0, 0)
    monkeypatch.setattr(runner.LLMAdapter, "chat", lambda *a, **kw: response)
    out = tmp_path / "offline"
    result = client.invoke(
        cli,
        [
            "run-sequence",
            "--instance-dir",
            str(root / "standard-5"),
            "--tasks",
            ",".join(TASKS),
            "--output-dir",
            str(out),
            "--no-library",
            "--no-confidence",
            "--model",
            "offline",
        ],
    )
    assert result.exit_code == 0, result.output
    rows = load_results(out)
    assert len(rows) == 3
    assert all(
        r["instance_id"] == "standard-5"
        and r["difficulty"] == "standard"
        and r["condition"] == "lib_off"
        for r in rows
    )
    assert len(list((out / "traces").glob("*standard-5*"))) == 3


def test_generated_runs_exclude_verifier_errors_and_refuse_contamination(tmp_path, monkeypatch):
    from toolsmithbench import runner
    from toolsmithbench.instances import generate_batch
    from toolsmithbench.llm import LLMResponse
    from toolsmithbench.reporting import instance_statistics, load_results

    root = tmp_path / "batch"
    generate_batch(root, 12, 1, "standard")
    monkeypatch.setattr("toolsmithbench.cli._approve", lambda *a: None)
    response = LLMResponse([{"id": "0", "name": "submit", "arguments": {}}], "", 0, 0)
    monkeypatch.setattr(runner.LLMAdapter, "chat", lambda *a, **kw: response)
    monkeypatch.setattr(
        runner.ScriptVerifier, "verify", lambda *a: {"passed": False, "error": "timeout"}
    )
    out = tmp_path / "results"
    args = [
        "run-sequence",
        "--instance-dir",
        str(root / "standard-12"),
        "--tasks",
        TASKS[0],
        "--output-dir",
        str(out),
        "--no-library",
        "--no-confidence",
        "--model",
        "offline",
    ]
    client = CliRunner()
    result = client.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert instance_statistics(load_results(out))["excluded"] == 1
    again = client.invoke(cli, args)
    assert again.exit_code != 0 and "fresh" in again.output
    assert len(load_results(out)) == 1
