"""The pilot scores fixed actions, never an inferred model reward."""

import json
import socket

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench import drex, pilot
from toolsmithbench.cli import cli
from toolsmithbench.instances import TASKS


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("pilot attempted a network connection")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setenv("NACE_API_KEY", "fake")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")


@pytest.mark.parametrize("profile", ["standard", "constrained"])
def test_action_outcomes_and_best_schedule(profile):
    cases = pilot.prepare(2026, profile, 3)
    assert [c.task for c in cases] == list(TASKS)
    for case in cases:
        assert case.positive > 0 and case.negative > 0
        assert case.passes["generic"] and case.passes["inline"]
    assert cases[0].passes["grid8"]
    assert not cases[1].passes["grid8"]
    assert not cases[2].passes["grid8"]
    report = pilot.run(cases, "grid8")
    assert report["source"] == "scripted"
    assert 2 * pilot.BYTES["inline"] < pilot.BYTES["write_new"] < 3 * pilot.BYTES["inline"]
    assert report["best_schedule"]["actions"] == ["reuse", "inline", "inline"]
    assert report["best_schedule"]["passed"] == 3
    assert report["baselines"]["reuse_else_inline"]["passed"] == 1
    assert report["baselines"]["inline"]["passed"] == 3
    assert report["baselines"]["inline"]["source_bytes"] > report["best_schedule"]["source_bytes"]
    assert report["selected"]["actions"] == ["reuse", "inline", "inline"]
    assert report["estimated_usd"] == "0"
    assert all(step["probabilities"] is None for step in report["decisions"])


def test_horizon_and_branch_isolation():
    cases = pilot.prepare(13, "standard", 3)
    short = pilot.run(cases[:1], "empty")
    assert short["best_schedule"]["actions"] == ["inline"]
    assert "reuse" not in short["decisions"][0]["options"]
    full = pilot.run(cases, "empty")
    assert full["best_schedule"]["actions"] == ["write_new", "reuse", "reuse"]
    branches = full["decisions"][0]["counterfactuals"]
    assert branches["inline"]["actions"] == ["inline"] * 3
    assert branches["write_new"]["actions"] == ["write_new", "reuse", "reuse"]
    assert "reuse" in full["decisions"][1]["options"]
    assert pilot.run(cases, "generic")["best_schedule"]["actions"] == ["reuse"] * 3


def test_model_choice_is_independent_of_return_and_hidden_checks():
    cases = pilot.prepare(77, "constrained", 3)
    calls = []

    class Fake:
        def decide(self, state, options):
            calls.append(state)
            assert "passed" not in json.dumps(state)
            assert "oracle" not in json.dumps(state)
            assert "counterfactuals" not in json.dumps(state)
            return {
                "choice": "reuse",
                "probabilities": {"reuse": 0.9, "inline": 0.05, "write_new": 0.05},
                "estimated_usd": "0.000001",
                "input_tokens": 25,
                "output_tokens": 5,
                "decision_ms": 11,
            }

    report = pilot.run(cases, "grid8", Fake())
    assert len(calls) == 3
    assert report["selected"]["passed"] == 1
    assert report["decisions"][1]["probabilities"]["reuse"] == 0.9
    assert report["decisions"][1]["counterfactuals"]["write_new"]["passed"] == 2
    assert report["decisions"][1]["counterfactuals"]["reuse"]["passed"] == 0
    assert report["decision_ms"] == 33
    assert report["input_tokens"] == 75
    assert report["estimated_usd"] == "0.000003"


def test_default_cli_needs_no_sdk_or_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(drex, "_load_sdk", lambda: pytest.fail("loaded SDK"))
    path = tmp_path / "report.json"
    args = ["drex-pilot", "--output", str(path)]
    cli_runner = CliRunner()
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    raw = path.read_text()
    assert json.loads(raw)["source"] == "scripted"
    assert "fake" not in raw
    assert cli_runner.invoke(cli, args).exit_code != 0
    assert path.read_text() == raw


@pytest.mark.parametrize(
    "extra",
    [
        ["--allow-nace"],
        ["--max-cost", "1"],
        ["--allow-nace", "--max-cost", ".05", "--max-requests", "1"],
        ["--allow-nace", "--max-cost", ".05", "--max-requests", "3"],
    ],
)
def test_no_implicit_or_piped_live_approval(tmp_path, extra, monkeypatch):
    monkeypatch.setattr(drex, "_interactive", lambda: False)
    path = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli, ["drex-pilot", "--output", str(path), *extra], input="APPROVE NACE\n"
    )
    assert result.exit_code != 0
    assert not path.exists()


def test_fixed_continuation_and_best_completion_can_disagree():
    report = pilot.run(pilot.prepare(2026, "standard", 3), "grid8")
    second = report["decisions"][1]
    # Blind reuse of the grid helper on t07 would lose that episode.
    assert second["counterfactuals"]["inline"]["passed"] == 1
    assert second["best_completions"]["inline"]["passed"] == 2
    assert second["best_completions"]["inline"]["actions"] == ["inline", "inline"]
    assert second["optimal_actions"] == ["inline"]
    assert report["optimal_decisions"] == 3


def test_cli_preserves_completed_decisions_if_next_request_fails(tmp_path, monkeypatch):
    attempts = []

    def mock(**kwargs):
        attempts.append(1)
        if len(attempts) > 1:
            raise TimeoutError("private value")
        return {
            "model": drex.MODEL,
            "usage": {"input_tokens": 100, "output_tokens": 4},
            "answers": [
                {
                    "name": "action",
                    "type": "choice",
                    "choice": "inline",
                    "probabilities": [
                        {"value": "inline", "probability": 0.6},
                        {"value": "write_new", "probability": 0.4},
                    ],
                }
            ],
        }

    monkeypatch.setattr(drex, "_load_sdk", lambda: mock)
    monkeypatch.setattr(drex, "_interactive", lambda: True)
    monkeypatch.setattr(drex.click, "prompt", lambda *a, **kw: "APPROVE NACE")
    output = tmp_path / "partial.json"
    result = CliRunner().invoke(
        cli,
        [
            "drex-pilot",
            "--library",
            "empty",
            "--allow-nace",
            "--max-requests",
            "3",
            "--max-cost",
            "0.04",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code != 0
    assert len(attempts) == 2
    report = json.loads(output.read_text())
    assert report["invalid"] and report["attempts"] == 2
    assert report["decisions"][0]["choice"] == "inline"
    assert "private value" not in result.output + output.read_text()
