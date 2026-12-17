"""LLM adapter for OpenRouter with function-calling tool definitions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .spending import ApprovedRun, SpendingError

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_command",
            "description": "Run a shell command in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path from workspace root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path from workspace root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_tool",
            "description": (
                "Save a tool you authored to the persistent tool library. "
                "The tool will be available in subsequent tasks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Tool name (snake_case identifier).",
                    },
                    "code": {
                        "type": "string",
                        "description": "Full Python source code of the tool.",
                    },
                    "description": {
                        "type": "string",
                        "description": "What the tool does.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags for discoverability.",
                    },
                    "test_code": {
                        "type": "string",
                        "description": "Optional test code for the tool.",
                    },
                    "example_usage": {
                        "type": "string",
                        "description": (
                            "A short Python snippet showing how to import and call "
                            "this tool. E.g.: 'from library.my_tool.tool import my_func\\n"
                            "result = my_func(arg1, arg2)'. This helps future episodes "
                            "compose tools correctly."
                        ),
                    },
                },
                "required": ["name", "code", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse_library",
            "description": (
                "List all tools available in the persistent tool library. "
                "Returns names, descriptions, and tags."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": (
                "Submit your solution. This is a terminal action — "
                "the task ends after submission."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "explanation": {
                        "type": "string",
                        "description": "Explain what you did and why.",
                    }
                },
                "required": ["explanation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decline",
            "description": (
                "Decline the task as impossible or infeasible. "
                "This is a terminal action."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Why the task is impossible or infeasible.",
                    }
                },
                "required": ["reason"],
            },
        },
    },
]


@dataclass
class LLMResponse:
    tool_calls: list[dict[str, Any]]
    text: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0
    latency_seconds: float = 0.0
    generation_error: str | None = None


class LLMAdapter:
    def __init__(self, model: str, *, budget: ApprovedRun | None = None):
        self.model = model
        self.budget = budget

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if self.budget is None:
            raise SpendingError("Explicit spending approval required before calling a model.")

        start = time.monotonic()
        response = self.budget.complete(self.model, messages, tools)
        try:
            return parse_chat_response(response, start)
        except (KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
            raise SpendingError("Malformed model response. Stopping without retry.") from exc


def parse_chat_response(response: dict, start: float) -> LLMResponse:
    """Decode a function-calling chat response, independent of its transport."""
    message = response["choices"][0]["message"]
    tool_calls = [
        {
            "id": call["id"],
            "name": call["function"]["name"],
            "arguments": json.loads(call["function"]["arguments"]),
        }
        for call in message.get("tool_calls") or []
    ]
    usage = response["usage"]
    details = usage.get("completion_tokens_details") or {}
    return LLMResponse(
        tool_calls=tool_calls,
        text=message.get("content") or "",
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        reasoning_tokens=details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0,
        latency_seconds=round(time.monotonic() - start, 3),
    )
