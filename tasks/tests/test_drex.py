"""Exercise the SDK through its HTTP boundary without contacting any service."""

import importlib.metadata
import json
import socket
from decimal import Decimal

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench import drex
from toolsmithbench.cli import cli

OPTIONS = {"inline": "one-off", "write_new": "save a helper"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("network access in offline test")

    for key in ("OPENROUTER_API_KEY", "NACE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)


@pytest.mark.parametrize("mode", ["single", "pilot", "redirect", "timeout"])
def test_real_litellm_to_mock_nace(monkeypatch, tmp_path, mode):
    try:
        version = importlib.metadata.version("litellm")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != "1.113.5":
        pytest.skip("Install .[drex] for the SDK transport test")

    requests = []

    def send(client, request, **kwargs):
        requests.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://console.nace.ai/v1/systemone"
        assert request.headers["authorization"] == "Bearer fake-nace-key"
        payload = json.loads(request.content)
        assert payload["model"] == "drex-max-v2"
        assert "inline" in str(payload["questions"]) and "write_new" in str(payload["questions"])
        (name,) = payload["questions"]
        if mode == "redirect":
            return httpx.Response(307, request=request, headers={"location": "https://wrong.invalid"})
        if mode == "timeout":
            raise httpx.ReadTimeout("test", request=request)
        probabilities = {"write_new": 0.75, "inline": 0.25}
        if mode == "pilot" and len(requests) > 1:
            assert "reuse" in str(payload["questions"])
            probabilities = {"write_new": 0.15, "inline": 0.1, "reuse": 0.75}
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "drex-max-v2",
                "answers": {
                    name: {
                        "type": "choice",
                        "choice": max(probabilities, key=probabilities.get),
                        "confidence": 0.75,
                        "probabilities": probabilities,
                    }
                },
                "usage": {"input_tokens": 375, "output_tokens": 16},
                "evaluation_time_ms": 5.0,
                "request_id": "fake",
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setenv("NACE_BASE_URL", "https://wrong.invalid")
    monkeypatch.setenv("NACE_API_BASE", "https://wrong.invalid")
    monkeypatch.setenv("NACE_API_KEY", "fake-nace-key")
    monkeypatch.setattr(drex, "_interactive", lambda: True)
    monkeypatch.setattr(drex.click, "prompt", lambda *a, **kw: "APPROVE NACE")
    if mode == "pilot":
        path = tmp_path / "mocked.json"
        result = CliRunner().invoke(
            cli,
            [
                "drex-pilot",
                "--library",
                "empty",
                "--output",
                str(path),
                "--allow-nace",
                "--max-cost",
                "0.04",
                "--max-requests",
                "3",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        assert len(requests) == 3
        report = json.loads(path.read_text())
        assert report["selected"]["actions"] == ["write_new", "reuse", "reuse"]
        assert report["estimated_usd"] == "0.00004500"
        assert "fake-nace-key" not in path.read_text()
        return
    session = drex.NaceSession(1, Decimal("0.02"))
    if mode != "single":
        with pytest.raises(drex.DecisionError):
            session.decide({"task": "test"}, OPTIONS)
        assert len(requests) == 1
        return
    result = session.decide({"task": "test"}, OPTIONS)
    assert result["choice"] == "write_new"
    assert result["probabilities"] == {"inline": 0.25, "write_new": 0.75}
    assert result["input_tokens"] == 375 and result["estimated_usd"] == "0.00001500"
    assert "fake-nace-key" not in json.dumps(result)
    with pytest.raises(drex.DecisionError):
        session.decide({}, OPTIONS)
    assert len(requests) == 1


def test_no_approval_by_environment_or_piped_input(monkeypatch):
    monkeypatch.setenv("NACE_API_KEY", "dummy")
    monkeypatch.setattr(drex, "_interactive", lambda: False)
    with pytest.raises(drex.DecisionError):
        drex.NaceSession(1, Decimal("0.02"))
    monkeypatch.setattr(drex, "_interactive", lambda: True)
    monkeypatch.setattr(drex.click, "prompt", lambda *a, **kw: "APPROVE")
    with pytest.raises(drex.DecisionError):
        drex.NaceSession(1, Decimal("0.02"))


@pytest.mark.parametrize("n,limit", [(0, "1"), (4, "1"), (1, "0.01"), (3, "0.03"), (1, "NaN")])
def test_limits_before_dispatch(n, limit):
    with pytest.raises(drex.DecisionError, match="limit"):
        drex.NaceSession(n, Decimal(limit))


def response():
    return {
        "model": "nace/drex-max-v2",
        "usage": {"input_tokens": 200, "output_tokens": 5},
        "answers": [
            {
                "name": "action",
                "type": "choice",
                "choice": "inline",
                "probabilities": [
                    {"value": "inline", "probability": 0.8},
                    {"value": "write_new", "probability": 0.2},
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "bad", ["nan", "negative", "missing", "duplicate", "sum", "choice", "usage", "model"]
)
def test_bad_response_rejected(bad):
    data = response()
    answer = data["answers"][0]
    values = answer["probabilities"]
    if bad == "nan":
        values[0]["probability"] = float("nan")
    elif bad == "negative":
        values[0]["probability"], values[1]["probability"] = -0.1, 1.1
    elif bad == "missing":
        values.pop()
    elif bad == "duplicate":
        values[1]["value"] = "inline"
    elif bad == "sum":
        values[1]["probability"] = 0.5
    elif bad == "choice":
        answer["choice"] = "unknown"
    elif bad == "usage":
        del data["usage"]
    else:
        data["model"] = "wrong"
    with pytest.raises(drex.DecisionError):
        drex.parse_response(data, OPTIONS)


def test_failure_aborts_without_retry_or_fallback(monkeypatch):
    attempts = []

    def fail(**kwargs):
        attempts.append(kwargs["model"])
        raise TimeoutError("secret")

    monkeypatch.setattr(drex, "_load_sdk", lambda: fail)
    monkeypatch.setenv("NACE_API_KEY", "dummy")
    monkeypatch.setattr(drex, "_interactive", lambda: True)
    monkeypatch.setattr(drex.click, "prompt", lambda *a, **kw: "APPROVE NACE")
    session = drex.NaceSession(2, Decimal("0.03"))
    for _ in range(2):
        with pytest.raises(drex.DecisionError) as exc:
            session.decide({}, OPTIONS)
        assert "secret" not in str(exc.value)
    assert attempts == ["nace/drex-max-v2"]
