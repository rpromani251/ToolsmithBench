"""One explicit approval and one shared budget per serial evaluation command."""

from __future__ import annotations

import os
import re
import sys
from decimal import Decimal
from typing import Any

import click
import httpx

from .environment import docker_image


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


class SpendingError(RuntimeError):
    """Abort the entire invocation without retry or further model calls."""


def _amount(value: Any) -> Decimal:
    if type(value) not in (int, Decimal) or not Decimal(value).is_finite() or value < 0:
        raise SpendingError("Missing or invalid OpenRouter billing data. Stopping.")
    return Decimal(value)


class ApprovedRun:
    """Bind the approved model, key and limits to a single serial task batch."""

    def __init__(self, model: str, max_cost: Decimal, max_requests: int):
        if not re.fullmatch(r"openrouter/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+", model):
            raise SpendingError("Only openrouter/vendor/model supports verified spending limits.")
        if not max_cost.is_finite() or max_cost <= 0 or type(max_requests) is not int or max_requests <= 0:
            raise SpendingError("A positive USD budget and request limit are required.")
        if not _interactive():
            raise SpendingError("Live approval requires an interactive terminal.")
        if not docker_image():
            raise SpendingError("Paid runs require Docker. Unset TOOLSMITH_UNSAFE_LOCAL.")
        self._key = os.environ.get("OPENROUTER_API_KEY")
        if not self._key:
            raise SpendingError("Set OPENROUTER_API_KEY to a dedicated, capped key.")
        click.echo(f"Authorize {model} for this command only, up to ${max_cost} and "
                   f"{max_requests} model requests, plus one key-limit lookup.")
        if click.prompt("Type APPROVE to proceed", default="", show_default=False) != "APPROVE":
            raise SpendingError("No spending approved.")
        self.model = model
        self.max_cost = max_cost
        self.max_requests = max_requests
        self.requests = 0
        self.unconfirmed = False
        self.spent = Decimal(0)
        self._available: Decimal | None = None
        self._stopped = False

    def _request(self, method: str, path: str, **kwargs: Any) -> dict:
        # One fixed origin, no ambient proxy settings, redirects or SDK retries.
        try:
            response = httpx.request(
                method, "https://openrouter.ai/api/v1/" + path,
                headers={"Authorization": f"Bearer {self._key}"},
                trust_env=False, follow_redirects=False, timeout=120, **kwargs,
            )
            response.raise_for_status()
            data = response.json(parse_float=Decimal)
        except (httpx.HTTPError, ValueError, UnicodeError) as exc:
            raise SpendingError(
                f"OpenRouter {path} failed ({type(exc).__name__}). Stopping without retry."
            ) from None
        if not isinstance(data, dict) or "error" in data:
            raise SpendingError("Unexpected OpenRouter response. Stopping without retry.")
        return data

    def _check_key(self) -> Decimal:
        # Only a provider-side limit can constrain the very first in-flight charge.
        info = self._request("GET", "key").get("data")
        if not isinstance(info, dict):
            raise SpendingError("Cannot verify the OpenRouter key budget.")
        limit = _amount(info.get("limit"))
        remaining = _amount(info.get("limit_remaining"))
        if (not 0 < remaining <= limit <= self.max_cost
                or info.get("limit_reset", "unknown") is not None
                or info.get("include_byok_in_limit") is not True):
            raise SpendingError(
                "Use a non-resetting key with available credit, BYOK included, "
                "and a lifetime limit at or below --max-cost."
            )
        return remaining

    def complete(self, model: str, messages: list[dict], tools: list[dict] | None) -> dict:
        if self._stopped or model != self.model:
            raise SpendingError("No active approval for this model.")
        # Leave the budget locked on any error, including uncertain transport failures.
        self._stopped = True
        if self.requests >= self.max_requests:
            raise SpendingError("Approved request limit reached.")
        if self._available is None:
            self._available = self._check_key()
        if self.spent >= self._available:
            raise SpendingError("Approved dollar budget exhausted.")

        payload = {
            "model": model.removeprefix("openrouter/"),
            "messages": messages,
            "provider": {"allow_fallbacks": False},
            "max_tokens": 4096 if tools else 512,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        self.requests += 1
        self.unconfirmed = True
        data = self._request("POST", "chat/completions", json=payload)
        usage = data.get("usage")
        if not isinstance(usage, dict):
            raise SpendingError("OpenRouter did not return usage. Stopping.")
        self.spent += _amount(usage.get("cost"))
        self.unconfirmed = False
        if self.spent > self._available:
            raise SpendingError("Reported cost exceeds the verified balance. Check OpenRouter billing.")
        self._stopped = False
        return data
