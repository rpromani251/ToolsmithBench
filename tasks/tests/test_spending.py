"""Exercise the spending boundary with synthetic credentials and no network."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench import llm
from toolsmithbench.cli import cli

MODEL = "openrouter/example/model"
TASK = "t05_seq_connected_region"
RUN = ["run", "--task", TASK]
LIMITS = ["--allow-paid", "--max-cost", "1.00", "--max-requests", "3"]


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "invalid-test-key")
    monkeypatch.setenv("TOOLSMITH_ALLOW_PAID", "1")
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("unexpected HTTP"))
    monkeypatch.setattr("toolsmithbench.spending.docker_image", lambda: "test-image")
    return CliRunner()


def test_direct_adapter_cannot_spend_by_default(offline):
    with pytest.raises(RuntimeError, match="approval"):
        llm.LLMAdapter(MODEL).chat([])


@pytest.mark.parametrize("args", [
    RUN, ["run-all", "--tasks", TASK], ["run-sequence", "--tasks", TASK],
])
def test_key_and_environment_never_authorize(offline, tmp_path, args):
    result = offline.invoke(cli, [*args, "--model", MODEL, "--output-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "--allow-paid" in result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("flags", [
    ["--allow-paid"], LIMITS[1:], LIMITS[:-2], LIMITS[:2] + ["0"] + LIMITS[3:],
    LIMITS[:2] + ["NaN"] + LIMITS[3:], LIMITS[:2] + ["inf"] + LIMITS[3:],
    LIMITS[:-1] + ["0"], LIMITS[:-1] + ["-1"],
])
def test_limits_required_before_approval(offline, tmp_path, flags):
    result = offline.invoke(cli, [*RUN, "--model", MODEL, "--output-dir", str(tmp_path), *flags])
    assert result.exit_code != 0
    assert "Type APPROVE" not in result.output
    assert not list(tmp_path.iterdir())


def test_piped_approval_is_denied(offline):
    result = offline.invoke(cli, [*RUN, "--model", MODEL, *LIMITS], input="APPROVE\n")
    assert result.exit_code != 0
    assert "terminal" in result.output


def test_declining_approval_sends_nothing(offline, monkeypatch):
    monkeypatch.setattr("toolsmithbench.spending._interactive", lambda: True)
    result = offline.invoke(cli, [*RUN, "--model", MODEL, *LIMITS], input="no\n")
    assert result.exit_code != 0
    assert "Type APPROVE" in result.output
    assert MODEL in result.output
    assert "$1.00" in result.output


KEY = {"limit": 1, "limit_remaining": 1, "limit_reset": None, "include_byok_in_limit": True}


def response(cost=0.05, action="submit"):
    calls = [{"id": "call", "type": "function", "function": {"name": action, "arguments": "{}"}}]
    return {"usage": {"cost": cost, "prompt_tokens": 2, "completion_tokens": 3},
            "choices": [{"message": {"content": "CONFIDENCE: 75", "tool_calls": calls}}]}


@pytest.fixture
def provider(offline, monkeypatch):
    calls = []

    def install(*responses, key=KEY):
        queue = iter([{"data": key}, *responses])

        def send(self, request, **kwargs):
            assert request.headers["Authorization"] == "Bearer invalid-test-key"
            assert request.url.host == "openrouter.ai"
            calls.append(request)
            value = next(queue)
            if isinstance(value, Exception):
                raise value
            return httpx.Response(200, json=value, request=request)

        monkeypatch.setattr(httpx.Client, "send", send)
        monkeypatch.setattr("toolsmithbench.spending._interactive", lambda: True)
        return calls

    return install


def execute(offline, tmp_path, args=RUN, flags=LIMITS):
    return offline.invoke(cli, [*args, "--model", MODEL, "--no-library",
                                "--output-dir", str(tmp_path), *flags], input="APPROVE\n")


@pytest.mark.parametrize("patch", [
    {"limit": None}, {"limit": 1.01}, {"limit_remaining": 0},
    {"limit_remaining": None}, {"limit_reset": "daily"}, {"include_byok_in_limit": False},
])
def test_reject_unbounded_keys(offline, provider, tmp_path, patch):
    calls = provider(key={**KEY, **patch})
    result = execute(offline, tmp_path)
    assert result.exit_code != 0
    assert [r.method for r in calls] == ["GET"]
    assert "invalid-test-key" not in result.output


def test_approved_request_and_checkpoints(offline, provider, tmp_path):
    calls = provider(response(), response(), response())
    result = execute(offline, tmp_path)
    assert result.exit_code == 0, (result.output, result.exception)
    assert [r.method for r in calls] == ["GET", "POST", "POST", "POST"]
    assert calls[0].url.path == "/api/v1/key"
    for request in calls[1:]:
        payload = json.loads(request.content)
        assert request.url.path == "/api/v1/chat/completions"
        assert payload["model"] == "example/model"
        assert 0 < payload["max_tokens"] <= 4096
        assert not payload["provider"]["allow_fallbacks"]
    trace = next((tmp_path / "traces").glob("*.jsonl")).read_text()
    assert "invalid-test-key" not in trace
    assert "0.15" in result.output


@pytest.mark.parametrize("args", [
    ["run-all", "--tasks", TASK + ",t06_seq_inspection_path"],
    ["run-sequence", "--tasks", TASK + ",t06_seq_inspection_path"],
])
def test_request_cap_is_shared_across_tasks(offline, provider, tmp_path, args):
    calls = provider(response(), response())
    result = execute(offline, tmp_path, [*args, "--no-confidence"], [*LIMITS[:-1], "1"])
    assert result.exit_code != 0
    assert "request limit" in result.output
    assert len(calls) == 2


@pytest.mark.parametrize("bad", [
    response(None), response(-1), response("unknown"), response(2), {},
    httpx.ReadTimeout("unknown billing state"),
])
def test_uncertain_cost_stops_even_at_preflight(offline, provider, tmp_path, bad):
    calls = provider(bad, response(), response())
    result = execute(offline, tmp_path)
    assert result.exit_code != 0
    assert len(calls) == 2
    assert "scores" not in next((tmp_path / "traces").glob("*.jsonl")).read_text()


def test_key_remaining_stops_before_next_request(offline, provider, tmp_path):
    calls = provider(response(0.10), response(), key={**KEY, "limit_remaining": 0.10})
    result = execute(offline, tmp_path)
    assert result.exit_code != 0
    assert len(calls) == 2


def test_submission_checkpoint_obeys_request_limit(offline, provider, tmp_path):
    calls = provider(response(), response(), response())
    result = execute(offline, tmp_path, flags=[*LIMITS[:-1], "2"])
    assert result.exit_code != 0
    assert "request limit" in result.output
    assert len(calls) == 3


def test_legacy_batch_script_defaults_to_preview(tmp_path):

    script = Path(__file__).parents[2] / "run_full_eval.sh"
    shutil.copy(script, tmp_path)
    stub = tmp_path / "python3"
    stub.write_text("#!/bin/sh\ntouch attempted\n")
    stub.chmod(0o700)
    result = subprocess.run(
        ["bash", "run_full_eval.sh"], cwd=tmp_path, check=False, capture_output=True,
        text=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )
    assert not (tmp_path / "attempted").exists()
    assert not (tmp_path / "results").exists()
    assert "[DRY]" in result.stdout


def test_programmatic_boolean_cannot_grant_approval(offline):
    from decimal import Decimal

    from toolsmithbench.spending import ApprovedRun

    with pytest.raises(RuntimeError, match="terminal"):
        ApprovedRun(MODEL, Decimal(1), 1)
    with pytest.raises(TypeError):
        ApprovedRun(MODEL, Decimal(1), 1, approved=True)


def test_local_sandbox_denies_live_approval(offline, monkeypatch):
    monkeypatch.setattr("toolsmithbench.spending._interactive", lambda: True)
    monkeypatch.setattr("toolsmithbench.spending.docker_image", lambda: None)
    result = offline.invoke(cli, [*RUN, "--model", MODEL, *LIMITS], input="APPROVE\n")
    assert result.exit_code != 0
    assert "Docker" in result.output


def test_demo_cannot_use_an_older_installed_cli(tmp_path):

    root = Path(__file__).parents[2]
    (tmp_path / "scripts").mkdir()
    shutil.copy(root / "scripts/demo1.sh", tmp_path / "scripts")
    (tmp_path / "tasks").symlink_to(root / "tasks", target_is_directory=True)
    (tmp_path / "toolsmithbench").symlink_to(root / "toolsmithbench", target_is_directory=True)
    stub = tmp_path / "toolsmith"
    stub.write_text("#!/bin/sh\ntouch unsafe-cli\nexit 1\n")
    stub.chmod(0o700)
    result = subprocess.run(
        ["bash", "scripts/demo1.sh"], cwd=tmp_path, check=False, capture_output=True,
        text=True, input="\n" * 5,
        env={"PATH": f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin"},
    )
    assert not (tmp_path / "unsafe-cli").exists()
    assert "--allow-paid" in result.stderr


def test_authorship_checkpoint_exhaustion_stops_run(offline, provider, tmp_path):
    registration = response(action="register_tool")
    registration["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"name": "demo", "code": "x = 1", "description": "example"}
    )
    calls = provider(response(), registration, response())
    result = offline.invoke(cli, [*RUN, "--model", MODEL, "--output-dir", str(tmp_path),
                                  *LIMITS[:-1], "2"], input="APPROVE\n")
    assert result.exit_code != 0
    assert "request limit" in result.output
    assert len(calls) == 3


def test_no_billing_retries_in_action_loop(offline, provider, tmp_path):
    calls = provider(httpx.ReadTimeout("uncertain"), response())
    result = execute(offline, tmp_path, [*RUN, "--no-confidence"])
    assert result.exit_code != 0
    assert "unknown cost" in result.output
    assert len(calls) == 2


def test_nace_model_never_routes_through_openrouter(offline):
    result = offline.invoke(cli, [*RUN, "--model", "nace/drex-max-v2", *LIMITS])
    assert result.exit_code != 0
    assert "Only openrouter/vendor/model" in result.output
