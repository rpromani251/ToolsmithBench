"""Submission calibration. All predictions are fixtures and network calls are forbidden."""

import json
import math
import socket

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench import calibration as cal
from toolsmithbench.cli import cli
from toolsmithbench.instances import TASKS, solve
from toolsmithbench.strategy import LocalGenerator


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected provider or network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr("toolsmithbench.drex._load_sdk", forbidden)
    monkeypatch.setattr("toolsmithbench.runner.LLMAdapter", forbidden)


def test_budget_and_local_phases(monkeypatch):
    limits = []

    def respond(transport, request):
        data = json.loads(request.content)
        assert request.url.host == "127.0.0.1" and "authorization" not in request.headers
        assert "tools" not in data
        n = data["max_tokens"]
        limits.append(n)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": "partial"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": n},
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    model = LocalGenerator("fixture", 8080, coding_budget=8192)
    for _ in range(2):
        assert model.generate([], 4096).generation_error == "length"
    assert model.remaining == 0
    with pytest.raises(cal.DecisionError):
        model.generate([], 4096)
    assert limits == [4096, 4096]


def test_collection_requires_docker(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOLSMITH_UNSAFE_LOCAL", "1")
    monkeypatch.delenv("TOOLSMITH_DOCKER_IMAGE", raising=False)
    result = CliRunner().invoke(
        cli, ["calibration-collect", "--local-model", "test", "--output-dir", str(tmp_path / "run")]
    )
    assert result.exit_code != 0 and "Docker" in result.output


def test_metrics_and_mix():
    pairs = [(0.8, True), (0.2, False)]
    m = cal.metrics(pairs)
    assert m["brier"] == pytest.approx(0.04)
    assert m["log_loss"] == pytest.approx(-math.log(0.8))
    assert m["ece"] == pytest.approx(0.2)
    assert sum(b["n"] for b in m["bins"]) == 2
    assert cal.metrics([(1, False)])["bins"][-1]["n"] == 1
    assert cal.metrics([])["brier"] is None
    assert cal.mix_ok(5, 20, 24) and cal.mix_ok(15, 20, 24)
    assert not any(
        cal.mix_ok(*args) for args in [(4, 20, 24), (16, 20, 24), (10, 20, 30), (9, 18, 18), (0, 0, 0)]
    )


@pytest.mark.parametrize("bad", ["0.7 because", "true", "NaN", "-0.01", "1.1", '{"p":0.7}', ""])
def test_forecast_never_guesses(bad):
    assert cal.parse_probability(bad) is None


def test_do_not_call_missing_output_a_failure():
    assert not cal.complete(TASKS[0], {})
    assert not cal.complete(TASKS[0], {"selected_cells": []})
    assert not cal.complete(TASKS[0], {"selected_cells": [True]})
    assert not cal.complete(TASKS[1], {"path_nodes": [2], "path_edges": [[1]]})
    assert not cal.complete(TASKS[2], {"fridge_cells": [1], "corridor_cells": [3], "secret": "x"})
    assert cal.complete(TASKS[0], {"selected_cells": [2, 3]})


def test_blind_collection(monkeypatch, tmp_path):
    # In ordinary CI only the trusted fixture code below may run on the host.
    from toolsmithbench.environment import DirectoryEnvironment, docker_image

    if not docker_image():
        monkeypatch.setattr(cal, "docker_image", lambda: "fixture")
        monkeypatch.setattr(DirectoryEnvironment, "preflight", lambda self: None, raising=False)
        monkeypatch.setattr(cal, "DockerEnvironment", DirectoryEnvironment)
    out = tmp_path / "cal"
    expected = []

    def respond(transport, request):
        payload = json.loads(request.content)
        state = json.loads(payload["messages"][-1]["content"])
        assert "oracle" not in str(state) and "passed" not in state
        if "candidate" not in state:
            task = state["task"]
            answer = solve(task, state["problem"])
            if task == TASKS[0]:
                answer["selected_cells"].pop()
            expected.append(answer)
            text = f"def solve(p):\n    return {answer!r}"
        else:
            assert state["candidate"] == expected[-1]
            assert set(state) == {"task", "problem", "instructions", "candidate"}
            assert not (out / "attempts" / str(len(expected)) / "verifier.json").exists()
            text = "0.6"
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10},
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    result = cal.collect(out, LocalGenerator("fixture", 8080, coding_budget=8192), 4200, 1, "standard")
    assert result["complete"] and [r["passed"] for r in result["rows"]] == [False, True, True]
    assert result["summary"]["forecasts"]["n"] == 3
    assert result["summary"]["held_out_base_rate"]["n"] == 0
    assert len(expected) == 3
    with pytest.raises(FileExistsError):
        cal.collect(out, LocalGenerator("fixture", 8080, coding_budget=8192), 4200, 1, "standard")


@pytest.fixture
def dataset(tmp_path):
    from toolsmithbench.instances import generate_batch
    from toolsmithbench.registry import load_task

    root = tmp_path / "data"
    generate_batch(root / "inputs", 4201, 1, "both")
    plan = []
    rows = []
    for p in ("standard", "constrained"):
        for t in TASKS:
            spec = load_task(root / "inputs" / f"{p}-4201" / t)
            state = cal.public_input(spec)
            state["candidate"] = solve(t, state["problem"])
            plan.append([4201, p, t])
            folder = root / "attempts" / str(len(plan))
            folder.mkdir(parents=True)
            cal.dump(folder / "state.json", state)
            sha = cal.digest(state)
            cal.dump(folder / "forecast.json", {"probability": 0.6, "sha256": sha})
            cal.dump(folder / "verifier.json", {"passed": True})
            rows.append(
                {
                    "seed": 4201,
                    "profile": p,
                    "task": t,
                    "mode": "program",
                    "sha256": sha,
                    "passed": True,
                    "probability": 0.6,
                }
            )
    cal.dump(root / "report.json", {"complete": True, "plan": plan, "rows": rows, "model": "fixture"})
    return root


def replay(dataset, output, *args):
    return CliRunner().invoke(
        cli, ["calibration-replay", "--dataset", str(dataset), "--output", str(output), *args]
    )


def test_default_replay_is_simulated(dataset, tmp_path):
    out = tmp_path / "result"
    run = replay(dataset, out)
    assert run.exit_code == 0, run.exception
    data = json.loads(out.read_text())
    assert data["complete"] and data["model"] == "simulated" and data["attempts"] == 0
    assert data["metrics"]["brier"] == 0.25
    assert data["matched_local"]["brier"] == pytest.approx(0.16)
    assert replay(dataset, out).exit_code != 0


def test_no_implicit_nace(dataset, tmp_path):
    for args in (
        ["--allow-nace"],
        ["--max-cost", "1"],
        ["--allow-nace", "--max-cost", "1", "--max-requests", "4"],
        ["--allow-nace", "--max-cost", "1", "--max-requests", "3"],
    ):
        result = replay(dataset, tmp_path / "unused", *args)
        assert result.exit_code != 0


def test_batched_selector_only_sees_frozen_states(dataset, tmp_path, monkeypatch):
    batches = []

    class Session:
        def __init__(self, n, limit):
            assert n == 3
            batches.append([])

        def decide(self, state, options, *, instructions):
            assert instructions == cal.QUESTION and options == cal.OPTIONS
            assert set(state) == {"instructions", "problem", "task", "candidate"}
            batches[-1].append(state)
            return {
                "probabilities": {"pass": 0.3, "fail": 0.7},
                "choice": "fail",
                "estimated_usd": "0.0001",
                "decision_ms": 1,
            }

    monkeypatch.setattr("toolsmithbench.calibration_replay.NaceSession", Session)
    out = tmp_path / "replay.json"
    args = ["--allow-nace", "--max-cost", "1", "--max-requests", "3"]
    for i in range(2):
        result = replay(dataset, out, *args)
        assert result.exit_code == 0, result.exception
        data = json.loads(out.read_text())
        assert data["attempts"] == 3 * (i + 1)
        assert data["complete"] == bool(i)
    assert data["metrics"]["brier"] == pytest.approx(0.49)
    assert len({cal.digest(state) for batch in batches for state in batch}) == 6
    assert replay(dataset, out, *args).exit_code != 0


def test_reject_changed_or_extra_fields(dataset, tmp_path):
    file = dataset / "attempts/1/state.json"
    state = json.loads(file.read_text())
    state["passed"] = True
    cal.dump(file, state)
    out = tmp_path / "result"
    assert replay(dataset, out).exit_code != 0 and not out.exists()


def test_failed_decision_cannot_be_silently_retried(dataset, tmp_path, monkeypatch):
    attempts = []

    class Interrupted:
        def __init__(self, n, limit):
            pass

        def decide(self, *args, **kwargs):
            attempts.append(1)
            raise cal.DecisionError("interrupted")

    monkeypatch.setattr("toolsmithbench.calibration_replay.NaceSession", Interrupted)
    out = tmp_path / "out.json"
    for _ in range(2):
        run = replay(dataset, out, "--allow-nace", "--max-requests", "2", "--max-cost", "1")
        assert run.exit_code != 0
    assert len(attempts) == 1
    assert json.loads(out.read_text())["attempts"] == 1


def test_summary_keeps_missing_unscored_and_held_out_seeds_separate():
    rows = [
        {"task": TASKS[0], "seed": 1, "mode": "program", "passed": True, "probability": 0.8},
        {"task": TASKS[1], "seed": 1, "mode": "direct", "passed": False, "probability": None},
        {"task": TASKS[2], "seed": 2, "mode": "program", "passed": False, "probability": 0.1},
        {"task": TASKS[1], "seed": 2, "mode": "missing", "passed": None, "probability": None},
    ]
    result = cal.summarize(rows)
    assert result["attempts"] == 4 and result["missing"] == result["unscored"] == 1
    assert result["failed"] == 2 and result["forecasts"]["n"] == 2
    assert result["held_out_base_rate"]["brier"] == pytest.approx(0.625)
    assert result["by_mode"]["program"] == {"n": 2, "passed": 1}
    assert result["by_task"][TASKS[1]] == {"n": 1, "passed": 0}


def test_repair_with_no_candidate_keeps_direct_answer_without_feedback(tmp_path, monkeypatch):
    from toolsmithbench.instances import TEMPLATES
    from toolsmithbench.llm import LLMResponse
    from toolsmithbench.registry import load_task

    calls = []

    class Model:
        remaining = 8192

        def generate(self, messages, limit):
            calls.append((messages[-1]["content"], limit))
            self.remaining -= limit
            text = "bad code" if len(calls) < 3 else '{"selected_cells":[0,1]}'
            return LLMResponse([], text, 5, limit)

    monkeypatch.setattr(cal, "execute", lambda spec, source: ("", "runtime failure"))
    candidate, mode = cal.propose(Model(), load_task(TEMPLATES / TASKS[0]), {"task": TASKS[0]}, tmp_path)
    assert mode == "direct" and candidate == {"selected_cells": [0, 1]}
    assert [limit for _, limit in calls] == [4096, 3072, 1024]
    assert "runtime failure" in calls[1][0] and "runtime failure" not in calls[2][0]


def test_task_only_baseline_uses_other_seeds_in_same_family():
    from toolsmithbench.calibration_replay import task_baseline

    rows = [
        {"seed": 1, "task": TASKS[0], "passed": True},
        {"seed": 1, "task": TASKS[0], "passed": True},
        {"seed": 2, "task": TASKS[0], "passed": False},
        {"seed": 2, "task": TASKS[1], "passed": True},
        {"seed": 2, "task": TASKS[1], "passed": True},
    ]
    assert task_baseline(rows)["n"] == 3
    assert task_baseline(rows)["brier"] == 1
