"""Strategy selection for a matched coding-agent comparison."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from .drex import DecisionError
from .llm import LLMResponse, parse_chat_response

ARMS = ("generator", "drex", "heuristic")
OBJECTIVE = (
    "Choose a tool strategy for this episode. Maximize the number of tasks solved "
    "across the remaining sequence, breaking ties by minimizing total time and cost."
)
OPTIONS = {
    "inline": "Solve locally without registering or importing persistent tools.",
    "write_new": "Write, test and register a reusable helper. Save a local copy and use it now.",
    "reuse": "Import and use a suitable existing library tool without registering a new one.",
}


class Generator(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse: ...


class Selector(Protocol):
    def decide(self, state: dict, options: dict, *, instructions: str) -> dict: ...


def _timing_ms(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


class LocalGenerator:
    """Host-side chat completions via a user-operated loopback inference server."""

    def __init__(self, model: str, port: int, *, coding_budget: int | None = None):
        if type(port) is not int or not 1 <= port <= 65535 or not model.strip():
            raise DecisionError("Expected a local model name and valid port.")
        if coding_budget is not None and (type(coding_budget) is not int or coding_budget < 1):
            raise DecisionError("Expected a positive coding budget.")
        self.coding_budget = coding_budget
        self.model = model
        self.calls: list[dict] = []
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"

    @property
    def remaining(self) -> int | None:
        if self.coding_budget is None:
            return None
        used = sum(c["completion_tokens"] for c in self.calls if c["phase"] == "coding")
        return max(0, self.coding_budget - used)

    def chat(self, messages, tools=None):
        limit = 4096 if tools else 32
        if tools and self.remaining is not None:
            limit = min(2048, self.remaining)
            if not limit:
                raise DecisionError("Coding budget exhausted.")
        return self._request(messages, tools, limit, "coding" if tools else "selection")

    def generate(self, messages, limit):
        """Bounded plain-text coding, without the tool-call JSON wrapper."""
        if self.remaining is None or not self.remaining or limit < 1:
            raise DecisionError("A positive remaining coding budget is required.")
        return self._request(messages, None, min(limit, self.remaining), "coding")

    def forecast(self, messages):
        return self._request(messages, None, 32, "forecast")

    def _request(self, messages, tools, limit, phase):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": limit,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        start = time.monotonic()
        try:
            response = httpx.post(
                self.url,
                json=payload,
                timeout=httpx.Timeout(600, connect=5),
                follow_redirects=False,
                trust_env=False,
            )
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            error = (
                "length" if phase != "selection" and choice.get("finish_reason") == "length" else None
            )
            if not error:
                try:
                    result = parse_chat_response(data, start)
                except json.JSONDecodeError:
                    if not tools:
                        raise
                    error = "invalid_tool_json"
            if error:
                # Drop the entire batch, including any well-formed prefix.
                result = parse_chat_response({**data, "choices": [{"message": {}}]}, start)
                result.generation_error = error
            if (
                any(
                    type(n) is not int or n < 0 for n in (result.prompt_tokens, result.completion_tokens)
                )
                or (phase != "selection" and result.completion_tokens > limit)
                or not isinstance(result.text, str)
                or any(not isinstance(call["arguments"], dict) for call in result.tool_calls)
            ):
                raise ValueError
            # Keep timing counters only. Decoding includes tool arguments and
            # ordinary responses, so it cannot be used as reasoning time.
            timings = data.get("timings") or {}
            usage = data["usage"]
            details = usage.get("completion_tokens_details") or {}
            reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
            self.calls.append(
                {
                    "phase": phase,
                    "generation_error": error,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "reasoning_tokens": reasoning if type(reasoning) is int and reasoning >= 0 else None,
                    "prefill_ms": _timing_ms(timings.get("prompt_ms")),
                    "decode_ms": _timing_ms(timings.get("predicted_ms")),
                    "request_ms": round((time.monotonic() - start) * 1000, 3),
                }
            )
            return result
        except (httpx.HTTPError, KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
            raise DecisionError(
                f"Local chat failed ({type(exc).__name__}). No retry or fallback."
            ) from None


def heuristic(state):
    # Prefer a tested helper tagged for the recurring graph subproblem.
    for tool in state["tools"]:
        if tool["verified"] and {"connectivity", "graph", "connected"} & set(tool["tags"]):
            return "reuse"
    return "write_new" if state["remaining"] > 1 else "inline"


@dataclass
class Strategy:
    arm: str
    generator: Generator
    selector: Selector | None = None

    def choose(self, state: dict) -> dict:
        options = {k: v for k, v in OPTIONS.items() if k != "reuse" or state["tools"]}
        prompt = json.dumps({"state": state, "options": options}, sort_keys=True)
        start = time.monotonic()
        decision = {
            "arm": self.arm,
            "options": options,
            "state_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "requests": int(self.arm != "heuristic"),
            "input_tokens": 0,
            "output_tokens": 0,
            "probabilities": None,
            "estimated_usd": "0",
        }
        if self.arm == "generator":
            result = self.generator.chat(
                [
                    {
                        "role": "system",
                        "content": OBJECTIVE + " Return exactly one option key and nothing else.",
                    },
                    {"role": "user", "content": prompt},
                ]
            )
            if result.tool_calls:
                raise DecisionError("Strategy selection must be a single option key.")
            # Qwen can echo a key exactly as quoted in the JSON option map.
            text = result.text.strip()
            quoted = {json.dumps(key): key for key in options}
            decision.update(
                choice=quoted.get(text, text),
                input_tokens=result.prompt_tokens,
                output_tokens=result.completion_tokens,
            )
        elif self.arm == "drex" and self.selector is not None:
            decision.update(self.selector.decide(state, options, instructions=OBJECTIVE))
        elif self.arm == "heuristic":
            decision["choice"] = heuristic(state)
        else:
            raise DecisionError("Missing or unsupported strategy selector.")
        if decision["choice"] not in options:
            raise DecisionError("Unavailable tool strategy selected.")
        decision.setdefault("decision_ms", round((time.monotonic() - start) * 1000, 3))
        return decision
