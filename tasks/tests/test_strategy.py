"""No model servers, credentials or network required."""

import json
import socket
from decimal import Decimal

import httpx
import pytest

from toolsmithbench.drex import DecisionError
from toolsmithbench.llm import LLMResponse
from toolsmithbench.strategy import OBJECTIVE, LocalGenerator, Strategy


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-or")
    monkeypatch.setenv("NACE_API_KEY", "fake-nace")


def test_local_generation_and_strategy_use_same_model_and_no_credentials(monkeypatch):
    requests = []

    def respond(transport, request):
        assert str(request.url) == "http://127.0.0.1:8080/v1/chat/completions"
        assert "authorization" not in request.headers
        assert b"fake-" not in request.content
        data = json.loads(request.content)
        requests.append(data)
        assert data["model"] == "test-model" and data["temperature"] == 0
        message = {"content": "inline"}
        if data.get("tools"):
            message = {
                "content": None,
                "tool_calls": [{"id": "done", "function": {"name": "submit", "arguments": "{}"}}],
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 43, "completion_tokens": 5},
            },
            request=request,
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    generator = LocalGenerator("test-model", 8080)
    selected = Strategy("generator", generator).choose({"task": "t05", "tools": [], "remaining": 3})
    assert selected["choice"] == "inline" and selected["input_tokens"] == 43
    assert selected["output_tokens"] == 5 and selected["decision_ms"] >= 0
    assert "reuse" not in selected["options"]
    assert OBJECTIVE in requests[0]["messages"][0]["content"]
    answer = generator.chat([{"role": "user", "content": "begin"}], tools=[{"type": "function"}])
    assert answer.tool_calls == [{"id": "done", "name": "submit", "arguments": {}}]
    assert len(requests) == 2


@pytest.mark.parametrize("status", [302, 500, 200])
def test_local_errors_never_retry_or_redirect(monkeypatch, status):
    attempts = []

    def fail(transport, request):
        attempts.append(request.url)
        return httpx.Response(
            status, headers={"location": "https://wrong.invalid"}, json={}, request=request
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail)
    with pytest.raises(DecisionError):
        LocalGenerator("test-model", 8080).chat([])
    assert len(attempts) == 1


def test_same_state_and_options_do_not_expose_arm_or_verifier():
    state = {
        "task": "t06",
        "remaining": 2,
        "tools": [{"name": "connected", "verified": True, "tags": ["connectivity"]}],
    }

    class Agent:
        def chat(self, messages, tools=None):
            assert not tools
            assert json.loads(messages[-1]["content"])["state"] == state
            return LLMResponse([], "reuse", 10, 2)

    class Nace:
        def decide(self, context, options, *, instructions):
            assert context == state and instructions == OBJECTIVE
            return {
                "choice": "write_new",
                "probabilities": {"reuse": 0.3, "inline": 0.1, "write_new": 0.6},
                "input_tokens": 18,
                "output_tokens": 3,
                "decision_ms": 60,
                "estimated_usd": "0.00000072",
            }

    a = Strategy("generator", Agent()).choose(state)
    b = Strategy("drex", Agent(), Nace()).choose(state)
    c = Strategy("heuristic", Agent()).choose(state)
    assert a["state_sha256"] == b["state_sha256"] == c["state_sha256"]
    assert a["options"] == b["options"] == c["options"]
    assert [a["choice"], b["choice"], c["choice"]] == ["reuse", "write_new", "reuse"]
    assert Decimal(b["estimated_usd"]) > 0
    assert c["requests"] == 0 and a["requests"] == b["requests"] == 1


def test_invalid_selection_does_not_silently_substitute_an_action():
    class Agent:
        def chat(self, messages, tools=None):
            return LLMResponse([], "reuse", 10, 2)

    with pytest.raises(DecisionError):
        Strategy("generator", Agent()).choose({"task": "t05", "tools": [], "remaining": 3})
    with pytest.raises(DecisionError):
        Strategy("drex", Agent()).choose({"task": "t05", "tools": [], "remaining": 3})


def test_local_metrics_preserve_unknown_timing_and_reported_reasoning(monkeypatch):
    def respond(transport, request):
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": "inline"}}],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 10,
                    "completion_tokens_details": {"reasoning_tokens": 8},
                },
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    generator = LocalGenerator("test", 8080)
    generator.chat([])
    assert generator.calls[0]["reasoning_tokens"] == 8
    assert generator.calls[0]["prefill_ms"] is None
    assert generator.calls[0]["decode_ms"] is None


@pytest.mark.parametrize("text", ['"write_new"', '  "inline"\n'])
def test_qwen_returns_an_option_as_a_json_string(text):
    class Agent:
        def chat(self, messages):
            return LLMResponse([], text, 12, 5)

    decision = Strategy("generator", Agent()).choose({"tools": [], "remaining": 3})
    assert decision["choice"] == json.loads(text)


@pytest.mark.parametrize(
    "text", ['"reuse"', '"inline" or "write_new"', '{"choice":"inline"}', '["inline"]']
)
def test_quoted_strategy_still_requires_one_available_key(text):
    class Agent:
        def chat(self, messages):
            return LLMResponse([], text, 12, 5)

    with pytest.raises(DecisionError):
        Strategy("generator", Agent()).choose({"tools": [], "remaining": 3})


@pytest.mark.parametrize(
    "reason,arguments", [("length", '{"path":'), ("length", "{}"), ("tool_calls", '{"cmd":')]
)
def test_local_malformed_generation_counts_usage_but_executes_no_calls(monkeypatch, reason, arguments):
    def respond(transport, request):
        calls = [
            {"id": str(i), "function": {"name": "write_file", "arguments": args}}
            for i, args in enumerate(['{"path":"first","content":"do not write"}', arguments])
        ]
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {"finish_reason": reason, "message": {"content": None, "tool_calls": calls}}
                ],
                "usage": {"prompt_tokens": 7000, "completion_tokens": 4096},
                "timings": {"predicted_ms": 203246.42},
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    generator = LocalGenerator("test", 8080)
    result = generator.chat([], tools=[{"type": "function"}])
    assert not result.tool_calls and result.generation_error
    assert result.completion_tokens == 4096
    assert generator.calls[0]["decode_ms"] == 203246.42


def test_local_coding_limits_exclude_selection_and_include_failed_calls(monkeypatch):
    limits = []

    def respond(transport, request):
        data = json.loads(request.content)
        limits.append(data["max_tokens"])
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "length" if "tools" in data else "stop",
                        "message": {"content": "inline"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": data["max_tokens"]},
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    model = LocalGenerator("test", 8080, coding_budget=3072)
    model.chat([])
    for _ in range(2):
        model.chat([], tools=[{"type": "function"}])
    assert limits == [32, 2048, 1024]
    assert model.remaining == 0
    with pytest.raises(DecisionError):
        model.chat([], tools=[{"type": "function"}])
    assert len(limits) == 3
