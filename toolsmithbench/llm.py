"""LLM adapter via litellm with function-calling tool definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import litellm

# Suppress litellm info logs
litellm.suppress_debug_info = True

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


class LLMAdapter:
    def __init__(self, model: str):
        self.model = model

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        import time as _time
        t0 = _time.time()
        response = litellm.completion(**kwargs)
        latency = _time.time() - t0

        choice = response.choices[0]
        message = choice.message

        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments),
                })

        usage = response.usage
        # Extract reasoning tokens if available (OpenRouter/OpenAI extended usage)
        reasoning_tokens = 0
        if usage:
            reasoning_tokens = getattr(usage, "reasoning_tokens", 0) or 0
            if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
                reasoning_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or reasoning_tokens

        return LLMResponse(
            tool_calls=tool_calls,
            text=message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=reasoning_tokens,
            latency_seconds=round(latency, 3),
        )
