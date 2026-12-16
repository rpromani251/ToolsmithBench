"""Strategy selection for a matched coding-agent comparison."""

from __future__ import annotations

import hashlib
import json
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


class LocalGenerator:
    """Host-side chat completions via a user-operated loopback inference server."""

    def __init__(self, model: str, port: int):
        if type(port) is not int or not 1 <= port <= 65535 or not model.strip():
            raise DecisionError("Expected a local model name and valid port.")
        self.model = model
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def chat(self, messages, tools=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 4096 if tools else 32,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        start = time.monotonic()
        try:
            response = httpx.post(
                self.url, json=payload, timeout=120, follow_redirects=False, trust_env=False
            )
            response.raise_for_status()
            result = parse_chat_response(response.json(), start)
            if (
                any(
                    type(n) is not int or n < 0 for n in (result.prompt_tokens, result.completion_tokens)
                )
                or not isinstance(result.text, str)
                or any(not isinstance(call["arguments"], dict) for call in result.tool_calls)
            ):
                raise ValueError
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
            decision.update(
                choice=result.text.strip(),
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
