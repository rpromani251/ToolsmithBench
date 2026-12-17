"""Matched experiments use real tools and validators with simulated providers."""

import json
import socket
import sys
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench.cli import cli
from toolsmithbench.instances import TASKS
from toolsmithbench.strategy import ARMS
from toolsmithbench.tracer import TraceLog


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network or OpenRouter adapter")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr("toolsmithbench.runner.LLMAdapter", forbidden)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=forbidden)
    )
    monkeypatch.setattr("toolsmithbench.drex._load_sdk", forbidden)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-router-key")
    monkeypatch.setenv("NACE_API_KEY", "fake-nace-key")


def test_offline_comparison(tmp_path):
    out = tmp_path / "paired"
    args = ["compare-strategies", "--output-dir", str(out), "--seed", "41", "--profile", "constrained"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    raw = (out / "comparison.json").read_text()
    report = json.loads(raw)
    assert "fake-" not in raw
    assert report["generator"] == "scripted" and report["drex"] == "simulated"
    assert not report["invalid"] and report["instance_id"] == "constrained-41"
    assert set(report["order"]) == set(ARMS)
    hashes = set()
    for arm in ARMS:
        episodes = report["episodes"][arm]
        assert [row["task_id"] for row in episodes] == list(TASKS)
        assert all(row["condition"] == "lib_on" and row["strategy_followed"] for row in episodes)
        assert all(
            row["model"] == "scripted" and row["instance_id"] == "constrained-41" for row in episodes
        )
        assert all(row["decision"]["arm"] == arm and row["passed"] for row in episodes)
        hashes.add(episodes[0]["decision"]["state_sha256"])
        assert "reuse" not in episodes[0]["decision"]["options"]
        totals = report["totals"][arm]
        assert totals["passed"] == 3 and totals["estimated_api_usd"] == "0"
        assert totals["coding_requests"] == 6 and totals["decision_requests"] == (
            0 if arm == "heuristic" else 3
        )
        assert totals["wall_seconds"] > 0 and totals["tokens"] is None
        traces = list((out / arm / "traces").glob("*.jsonl"))
        assert len(traces) == 3
        for path in traces:
            events = TraceLog.read_trace(path)
            choices = [e["data"] for e in events if e["event_type"] == "strategy_decision"]
            assert len(choices) == 1 and choices[0]["arm"] == arm
            assert not any(e["event_type"] == "confidence_checkpoint" for e in events)
    assert len(hashes) == 1
    assert report["totals"]["generator"]["tools_authored"] == 0
    assert report["totals"]["heuristic"]["tools_reused"] == 2
    assert report["totals"]["drex"]["tools_reused"] == 1
    assert report["deltas_vs_generator"]["drex"]["tools_reused"] == 1
    assert report["deltas_vs_generator"]["heuristic"]["decision_requests"] == -3
    assert "simulated" in (out / "comparison.md").read_text().lower()
    assert CliRunner().invoke(cli, args).exit_code != 0
    assert (out / "comparison.json").read_text() == raw


@pytest.mark.parametrize(
    "args",
    [
        ["--allow-nace"],
        ["--max-cost", "0.04"],
        ["--local-port", "8080"],
        ["--coding-budget", "1000"],
        ["--local-model", "test", "--coding-budget", "0"],
        ["--allow-nace", "--max-requests", "3", "--max-cost", "0.04"],
        ["--local-model", "test", "--allow-nace", "--max-cost", "0.04", "--max-requests", "2"],
    ],
)
def test_no_implicit_live_comparison(tmp_path, args):
    out = tmp_path / "out"
    result = CliRunner().invoke(
        cli, ["compare-strategies", "--output-dir", str(out), *args], input="APPROVE NACE\n"
    )
    assert result.exit_code != 0 and not out.exists()


def test_report_flags_clock_gap_without_discarding_task_outcomes(tmp_path, monkeypatch):
    from toolsmithbench import comparison

    run_task = comparison.run_task

    def interrupted(*args, **kwargs):
        row = run_task(*args, **kwargs)
        if row["decision"]["arm"] == "heuristic" and row["task_id"] == TASKS[1]:
            row["trace_summary"]["wall_time_seconds"] += 471
        return row

    monkeypatch.setattr(comparison, "run_task", interrupted)
    out = tmp_path / "timing"
    result = CliRunner().invoke(cli, ["compare-strategies", "--output-dir", str(out)])
    assert result.exit_code == 0, result.exception
    report = json.loads((out / "comparison.json").read_text())
    assert not report["invalid"] and report["totals"]["heuristic"]["passed"] == 3
    assert report["timing_warnings"] == [{"arm": "heuristic", "task_id": TASKS[1]}]
    assert "Do not compare timings" in (out / "comparison.md").read_text()


def test_model_execution_requires_docker(monkeypatch, tmp_path):
    monkeypatch.setenv("TOOLSMITH_UNSAFE_LOCAL", "1")
    monkeypatch.delenv("TOOLSMITH_DOCKER_IMAGE", raising=False)
    result = CliRunner().invoke(
        cli, ["compare-strategies", "--output-dir", str(tmp_path / "out"), "--local-model", "test"]
    )
    assert result.exit_code != 0 and "Docker" in result.output


def test_budget_resets_per_episode_and_never_executes_truncated_submit(tmp_path, monkeypatch):
    monkeypatch.setattr("toolsmithbench.comparison.docker_image", lambda: "mock-image")

    def respond(transport, request):
        data = json.loads(request.content)
        coding = "tools" in data
        assert data["max_tokens"] == (50 if coding else 32)
        message = {"content": "inline"}
        if coding:
            message = {"tool_calls": [{"id": "a", "function": {"name": "submit", "arguments": "{}"}}]}
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"finish_reason": "length" if coding else "stop", "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 50 if coding else 1},
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    out = tmp_path / "limited"
    result = CliRunner().invoke(
        cli,
        [
            "compare-strategies",
            "--output-dir",
            str(out),
            "--local-model",
            "test",
            "--coding-budget",
            "50",
        ],
    )
    assert result.exit_code == 0, result.exception
    report = json.loads((out / "comparison.json").read_text())
    assert report["coding_budget"] == 50 and not report["invalid"]
    assert "50 coding output tokens" in (out / "comparison.md").read_text()
    for arm in ARMS:
        assert len(report["episodes"][arm]) == 3
        for row in report["episodes"][arm]:
            assert row["coding_budget_exhausted"] and row["agent_action"] == "step_limit"
            assert row["steps"] == 1 and row["total_tokens"] == 60
            assert row["local_calls"][-1]["generation_error"] == "length"
    assert report["totals"]["generator"]["local_completion_tokens"] == 153
    assert report["totals"]["drex"]["local_completion_tokens"] == 150


def test_simulated_local_and_nace_accounting(tmp_path, monkeypatch):
    from toolsmithbench import drex
    from toolsmithbench.strategy import OBJECTIVE

    # All responses are controlled fixtures. Production local runs require Docker.
    monkeypatch.setattr("toolsmithbench.comparison.docker_image", lambda: "mock-image")
    monkeypatch.setattr(drex, "_interactive", lambda: True)
    monkeypatch.setattr(drex.click, "prompt", lambda *a, **kw: "APPROVE NACE")
    local, remote = [], []

    def respond(transport, request):
        payload = json.loads(request.content)
        assert request.url.host == "127.0.0.1" and payload["model"] == "local-coder"
        local.append(payload)
        if payload.get("tools"):
            msg = {
                "content": None,
                "tool_calls": [{"id": "a", "function": {"name": "submit", "arguments": "{}"}}],
            }
        else:
            msg = {"content": "inline"}
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "timings": {"prompt_ms": 20.5, "predicted_ms": 40.75},
            },
        )

    def decide(**kwargs):
        remote.append(kwargs)
        assert kwargs["model"] == "nace/drex-max-v2"
        assert kwargs["questions"][0]["instructions"] == OBJECTIVE
        state = json.loads(kwargs["input"])
        assert set(state) == {"instructions", "task", "problem", "tools", "remaining"}
        assert not state["tools"]
        return {
            "model": drex.MODEL,
            "answers": [
                {
                    "name": "action",
                    "type": "choice",
                    "choice": "write_new",
                    "probabilities": [
                        {"value": "inline", "probability": 0.1},
                        {"value": "write_new", "probability": 0.9},
                    ],
                }
            ],
            "usage": {"input_tokens": 100, "output_tokens": 5},
        }

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    monkeypatch.setattr(drex, "_load_sdk", lambda: decide)
    out = tmp_path / "mock"
    result = CliRunner().invoke(
        cli,
        [
            "compare-strategies",
            "--output-dir",
            str(out),
            "--local-model",
            "local-coder",
            "--allow-nace",
            "--max-cost",
            "0.04",
            "--max-requests",
            "3",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(remote) == 3 and len(local) == 12
    report = json.loads((out / "comparison.json").read_text())
    totals = report["totals"]
    assert totals["generator"]["tokens"] == 72
    assert totals["generator"]["local_prompt_tokens"] == 60
    assert totals["generator"]["local_completion_tokens"] == 12
    assert totals["generator"]["local_prefill_ms"] == 123
    assert totals["generator"]["local_decode_ms"] == 244.5
    assert totals["generator"]["local_reasoning_tokens"] is None
    assert totals["drex"]["local_completion_tokens"] == 6
    assert totals["drex"]["local_decode_ms"] == 122.25
    assert totals["heuristic"]["local_prompt_tokens"] == 30
    assert report["deltas_vs_generator"]["drex"]["local_tokens"] == -36
    assert totals["drex"]["tokens"] == 351 and totals["heuristic"]["tokens"] == 36
    assert totals["drex"]["estimated_api_usd"] == "0.00001200"
    assert not report["invalid"] and totals["generator"]["passed"] == 0
    assert totals["drex"]["strategy_followed"] == 0
    assert totals["generator"]["strategy_followed"] == 3
    assert all("oracle" not in request["input"] for request in remote)


def test_failed_selection_aborts_without_scoring_or_fallback(tmp_path, monkeypatch):
    from toolsmithbench.drex import DecisionError

    def fail(*args, **kwargs):
        raise DecisionError("failed decision")

    monkeypatch.setattr("toolsmithbench.simulation.SimulatedDrex.decide", fail)
    out = tmp_path / "invalid"
    result = CliRunner().invoke(cli, ["compare-strategies", "--output-dir", str(out), "--seed", "1"])
    assert result.exit_code != 0
    report = json.loads((out / "comparison.json").read_text())
    assert report["invalid"] and not report["totals"]
    assert "deltas_vs_generator" not in report
    assert not (out / "comparison.md").exists()


def test_unverified_helper_does_not_satisfy_write_new(tmp_path, monkeypatch):
    from toolsmithbench.simulation import ScriptedGenerator

    original = ScriptedGenerator.chat

    def untested(self, *a, **kwargs):
        resp = original(self, *a, **kwargs)
        for action in resp.tool_calls:
            if action["name"] == "register_tool":
                action["arguments"].pop("test_code")
        return resp

    monkeypatch.setattr(ScriptedGenerator, "chat", untested)
    out = tmp_path / "untested"
    result = CliRunner().invoke(cli, ["compare-strategies", "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    first = json.loads((out / "comparison.json").read_text())["episodes"]["drex"][0]
    assert first["tools_authored"] == 1 and not first["strategy_followed"]
