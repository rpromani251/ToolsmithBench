"""One small, explicitly approved Nace-only session for the tooling pilot."""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import sys
import time
from decimal import Decimal

import click

MODEL = "nace/drex-max-v2"
ORIGIN = "https://console.nace.ai"
MAX_INPUT = 262_144
INPUT_PRICE = Decimal("0.00000004")  # USD per input token, Nace model reference


PILOT_OBJECTIVE = (
    "Maximize tasks passing every connectivity check across this sequence. "
    "Break ties by minimizing total new Python source bytes. Choose the next action."
)


class DecisionError(RuntimeError):
    """Stop this pilot without another request."""


def _interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def _load_sdk():
    try:
        if importlib.metadata.version("litellm") != "1.113.5":
            raise DecisionError("Install the pinned .[drex] extra.")
        # Disable fetching remote catalogs. Only the approved inference needs network.
        os.environ["LITELLM_OFFLINE_MODE"] = "true"
        import litellm
        from litellm.llms.custom_httpx.http_handler import get_httpx_client
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise DecisionError("Install the .[drex] extra.") from exc

    def send(**kwargs):
        # This pinned SDK caches its synchronous client and follows redirects by
        # default. Guard the actual outgoing request, including retry/redirect hops.
        client = get_httpx_client().client
        sent = False

        def guard(request):
            nonlocal sent
            if sent or request.method != "POST" or str(request.url) != ORIGIN + "/v1/systemone":
                raise DecisionError("Unexpected SDK destination or second attempt.")
            sent = True

        hooks = client.event_hooks["request"]
        hooks.append(guard)
        try:
            response = litellm.decisions(**kwargs)
            if not sent:
                raise DecisionError("Unexpected LiteLLM transport.")
            return response.model_dump()
        finally:
            hooks.remove(guard)

    return send


def parse_response(data, options):
    try:
        (answer,) = data["answers"]
        values = answer["probabilities"]
        probs = {row["value"]: row["probability"] for row in values}
        usage = data["usage"]
        tokens, output = usage["input_tokens"], usage["output_tokens"]
        if (
            data["model"] not in (MODEL, MODEL.removeprefix("nace/"))
            or answer["type"] != "choice"
            or answer["name"] != "action"
            or answer["choice"] not in options
            or len(values) != len(options)
            or probs.keys() != options.keys()
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in probs.values())
            or not math.isclose(sum(probs.values()), 1, abs_tol=0.001)
            or type(tokens) is not int
            or not 0 < tokens <= MAX_INPUT
            or type(output) is not int
            or output < 0
        ):
            raise ValueError
    except (KeyError, ValueError, TypeError) as exc:
        raise DecisionError("Invalid Nace choice, probabilities or usage.") from exc
    return {
        "choice": answer["choice"],
        "probabilities": probs,
        "input_tokens": tokens,
        "output_tokens": output,
        "estimated_usd": format(tokens * INPUT_PRICE, "f"),
    }


class NaceSession:
    """Serial only. Budget estimates assume the published rate and token limit."""

    def __init__(self, requests: int, limit: Decimal):
        if type(requests) is not int or not 1 <= requests <= 3 or not limit.is_finite():
            raise DecisionError("Invalid request or dollar limit.")
        estimate = requests * MAX_INPUT * INPUT_PRICE
        if estimate > limit:
            raise DecisionError(f"Estimated maximum ${estimate} exceeds the dollar limit.")
        if not _interactive():
            raise DecisionError("Nace approval requires an interactive terminal.")
        self._key = os.environ.get("NACE_API_KEY")
        if not self._key:
            raise DecisionError("Missing NACE_API_KEY.")
        click.echo(
            f"{MODEL} via Nace, up to {requests} requests. Estimated maximum ${estimate} "
            "at $0.04 per million input tokens. No provider-enforced cap."
        )
        if click.prompt("Type APPROVE NACE", default="", show_default=False) != "APPROVE NACE":
            raise DecisionError("Nace spending declined.")
        self._send = _load_sdk()
        self._remaining = requests

    def decide(self, state, options, *, instructions: str = PILOT_OBJECTIVE):
        if self._remaining < 1:
            raise DecisionError("No approved Nace requests remaining.")
        remaining, self._remaining = self._remaining - 1, 0
        start = time.monotonic()
        try:
            data = self._send(
                model=MODEL,
                api_key=self._key,
                api_base=ORIGIN,
                timeout=30,
                num_retries=0,
                input=state if isinstance(state, str) else json.dumps(state, sort_keys=True),
                questions=[
                    {
                        "type": "choice",
                        "name": "action",
                        "instructions": instructions,
                        "choices": [
                            {"value": key, "description": desc} for key, desc in options.items()
                        ],
                    }
                ],
            )
            result = parse_response(data, options)
        except Exception as exc:  # noqa: BLE001 - omit all SDK error bodies, which can include credentials
            raise DecisionError(
                f"Nace decision failed ({type(exc).__name__}). Check usage before retrying."
            ) from None
        self._remaining = remaining
        return {**result, "decision_ms": round((time.monotonic() - start) * 1000, 3)}
