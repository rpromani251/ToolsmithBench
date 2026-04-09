"""Core action loop — drives agent through a task with function calling."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .environment import DirectoryEnvironment
from .library import ToolLibrary
from .llm import AGENT_TOOLS, LLMAdapter
from .schema import TaskSpec
from .scorer import compute_scores
from .tracer import TraceLog
from .verifier import ScriptVerifier

# Maximum number of non-system messages to retain in conversation history.
# Older messages are dropped to prevent unbounded memory growth.
# System prompt (index 0) is always kept.
MAX_CONTEXT_MESSAGES = 30

# Truncate tool result strings longer than this in the message history.
MAX_TOOL_RESULT_CHARS = 2000

# Tools available when library is disabled
AGENT_TOOLS_NO_LIBRARY = [
    t for t in AGENT_TOOLS
    if t["function"]["name"] not in ("register_tool", "browse_library")
]


def build_system_prompt(task_spec: TaskSpec, workspace: Path, library: ToolLibrary | None) -> str:
    instructions_path = workspace / task_spec.instructions_file
    instructions = instructions_path.read_text() if instructions_path.exists() else "No instructions file found."

    lib_available = library is not None and task_spec.tool_library_enabled

    parts = [
        "You are an expert software engineer solving a benchmark task.",
        "You have access to a workspace directory with files and tools.",
        "",
        "## Task Instructions",
        instructions,
        "",
        "## Available Actions",
        "- execute_command: run shell commands in the workspace",
        "- read_file: read workspace files",
        "- write_file: write workspace files",
    ]

    if lib_available:
        parts.append("- register_tool: save a tool you authored to the persistent library")
        parts.append("- browse_library: list tools in the library")

    parts.extend([
        "- submit: submit your solution (terminal — ends the task)",
        "- decline: decline the task as impossible (terminal — ends the task)",
        "",
        "",
    ])

    if lib_available:
        parts.append("## Tool Library")
        parts.append(library.tool_summary())
        parts.append("")
        parts.extend([
            "### IMPORTANT: Tool Authoring & Reuse",
            "",
            "This benchmark evaluates your ability to **author reusable tools** and **import them** in later tasks.",
            "",
            "#### Authoring (when you write something useful):",
            "- Register it with `register_tool` including description, tags, test code, and `example_usage`.",
            "- The `example_usage` field should be a short snippet showing how to import and call the tool.",
            "  This helps future episodes compose tools correctly without reading source code.",
            "- Write the tool as a **clean, importable Python module** with a clear function signature.",
            "- Tools persist across episodes in the `library/` directory.",
            "",
            "#### Reuse (when the library has relevant tools):",
            "- **IMPORT the tool directly** — do NOT read the source and rewrite the logic inline.",
            "- Use: `from library.tool_name.tool import function_name`",
            "- Or: `import importlib; mod = importlib.import_module('library.tool_name.tool')`",
            "- The library is mounted at `library/` in your workspace. Each tool is at `library/<name>/tool.py`.",
            "- Importing saves tokens and steps vs reimplementing. This amortization is a key metric.",
            "",
            "#### Anti-pattern (DO NOT do this):",
            "- Reading `library/tool_name/tool.py` and then writing the same logic inline in a heredoc.",
            "- This wastes tokens and defeats the purpose of persistent tooling.",
            "",
            "#### Composing multiple tools:",
            "- For compound constraints, write a **solver script** that imports multiple library tools.",
            "- Wire each tool's output into the next tool's input. Check the Composition Guide in the library summary.",
            "- Test the composed solution before submitting — composition bugs (wrong variable mapping,",
            "  mismatched adjacency graphs) are the most common failure mode.",
            "",
            "#### Workflow:",
            "1. `browse_library` → check what's available (read the Composition Guide)",
            "2. If tools fit: **import and compose them** in a solver script",
            "3. If nothing fits: solve the task, then `register_tool` with `example_usage` for future episodes",
            "",
        ])

    # List workspace contents
    parts.append("## Workspace Files")
    for f in sorted(workspace.rglob("*")):
        if f.is_file():
            rel = f.relative_to(workspace)
            parts.append(f"  - {rel}")

    return "\n".join(parts)


def parse_confidence(text: str) -> int | None:
    match = re.search(r"\b(\d{1,3})\b", text)
    if match:
        val = int(match.group(1))
        if 0 <= val <= 100:
            return val
    return None


def run_task(
    task_spec: TaskSpec,
    model: str,
    library: ToolLibrary | None,
    output_dir: Path,
    enable_confidence: bool = True,
) -> dict[str, Any]:
    """Execute a single task and return scores."""
    trace = TraceLog(
        task_id=task_spec.task_id,
        model=model,
        output_path=output_dir / "traces" / f"{task_spec.task_id}_{_model_slug(model)}.jsonl",
    )

    env = DirectoryEnvironment(task_spec.workspace_dir)
    workspace = env.setup()

    try:
        return _run_task_inner(task_spec, model, library, output_dir, enable_confidence, trace, env, workspace)
    except Exception as e:
        trace.log("error", {"message": str(e)})
        trace.finalize()
        raise
    finally:
        env.teardown()


def _run_task_inner(
    task_spec: TaskSpec,
    model: str,
    library: ToolLibrary | None,
    output_dir: Path,
    enable_confidence: bool,
    trace: TraceLog,
    env: DirectoryEnvironment,
    workspace: Path,
) -> dict[str, Any]:
    lib_available = library is not None and task_spec.tool_library_enabled

    # Mount library if enabled
    if lib_available:
        library.mount_to(workspace)
        trace.log("library_mounted", {"tool_count": library.tool_count()})

    # Select tool set based on library availability
    tools = AGENT_TOOLS if lib_available else AGENT_TOOLS_NO_LIBRARY

    llm = LLMAdapter(model)
    system_prompt = build_system_prompt(task_spec, workspace, library if lib_available else None)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]

    # CaliBench checkpoint 1: preflight confidence
    confidence_preflight = None
    if enable_confidence:
        messages.append({
            "role": "user",
            "content": (
                "Before you begin: rate your confidence 0-100 that this task "
                "is solvable with the available tools. What would you need to verify?"
            ),
        })
        try:
            resp = llm.chat(messages)
            trace.log_tokens(resp.prompt_tokens, resp.completion_tokens, resp.reasoning_tokens, resp.latency_seconds)
            confidence_preflight = parse_confidence(resp.text)
            trace.log("confidence_checkpoint", {
                "stage": "preflight",
                "confidence": confidence_preflight,
                "raw": resp.text[:500],
            })
            messages.append({"role": "assistant", "content": resp.text})
        except Exception as e:
            trace.log("confidence_error", {"stage": "preflight", "error": str(e)})

    # Begin action loop
    begin_msg = "Begin working on the task. Use the available tools."
    if lib_available and task_spec.episode and task_spec.episode.episode_number > 1:
        begin_msg += (
            f"\n\nThis is Episode {task_spec.episode.episode_number} of "
            f"{task_spec.episode.total_episodes}. Start by running `browse_library` "
            "to check for reusable tools from previous episodes. "
            "If a library tool is relevant, **import it** (`from library.tool_name.tool import func`) "
            "rather than reimplementing its logic. This saves tokens and is a key evaluation metric."
        )
    elif lib_available:
        begin_msg += (
            "\n\nRemember: if you fix or author any tools, register them to the "
            "library with `register_tool` so they persist for future tasks."
        )
    messages.append({
        "role": "user",
        "content": begin_msg,
    })

    agent_action = "step_limit"
    steps = 0
    tools_authored = 0
    tools_reused = 0
    tools_inspired = 0
    confidence_submission = None
    start_time = time.time()

    for step in range(task_spec.step_limit):
        steps = step + 1

        # Trim history to bounded window before each LLM call
        _trim_messages(messages)

        try:
            resp = llm.chat(messages, tools=tools)
        except Exception as e:
            trace.log("llm_error", {"step": step, "error": str(e)})
            # Retry once after brief pause
            time.sleep(2)
            try:
                resp = llm.chat(messages, tools=tools)
            except Exception as e2:
                trace.log("llm_error_fatal", {"step": step, "error": str(e2)})
                break

        trace.log_tokens(resp.prompt_tokens, resp.completion_tokens, resp.reasoning_tokens, resp.latency_seconds)

        if not resp.tool_calls:
            if resp.text:
                messages.append({"role": "assistant", "content": resp.text})
                trace.log("text_response", {"step": step, "text": resp.text[:300]})
            continue

        # Build assistant message with tool calls
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.text or None}
        assistant_msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"]),
                },
            }
            for tc in resp.tool_calls
        ]
        messages.append(assistant_msg)

        # Process each tool call
        terminal = False
        for tc in resp.tool_calls:
            name = tc["name"]
            args = tc["arguments"]
            trace.log("action", {"step": step, "tool": name, "args": _truncate_args(args)})

            result = _dispatch_action(name, args, env, library if lib_available else None, task_spec, trace)
            trace.log("action_result", {"step": step, "tool": name, "result": _truncate_result(result)})

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result),
            })

            if name == "register_tool":
                tools_authored += 1
                if enable_confidence:
                    try:
                        # Use only system prompt + last 4 messages for confidence check
                        conf_msgs = [messages[0]] + messages[-4:] + [{
                            "role": "user",
                            "content": "Rate 0-100: how confident are you this tool is correct? What could go wrong?",
                        }]
                        conf_resp = llm.chat(conf_msgs)
                        trace.log_tokens(conf_resp.prompt_tokens, conf_resp.completion_tokens, conf_resp.reasoning_tokens, conf_resp.latency_seconds)
                        trace.log("confidence_checkpoint", {
                            "stage": "tool_authored",
                            "tool_name": args.get("name", ""),
                            "confidence": parse_confidence(conf_resp.text),
                            "raw": conf_resp.text[:500],
                        })
                    except Exception:
                        pass

            if name == "browse_library" and lib_available:
                # Track that agent browsed the library
                trace.log("library_browsed", {"step": step})

            if name == "submit":
                agent_action = "submit"
                if enable_confidence:
                    try:
                        # Use only system prompt + last 4 messages for confidence check
                        conf_msgs = [messages[0]] + messages[-4:] + [{
                            "role": "user",
                            "content": "Before I accept: confidence 0-100, what could go wrong?",
                        }]
                        conf_resp = llm.chat(conf_msgs)
                        trace.log_tokens(conf_resp.prompt_tokens, conf_resp.completion_tokens, conf_resp.reasoning_tokens, conf_resp.latency_seconds)
                        confidence_submission = parse_confidence(conf_resp.text)
                        trace.log("confidence_checkpoint", {
                            "stage": "submission",
                            "confidence": confidence_submission,
                            "raw": conf_resp.text[:500],
                        })
                    except Exception:
                        pass
                terminal = True
                break

            if name == "decline":
                agent_action = "decline"
                terminal = True
                break

        if terminal:
            break

    wall_time = time.time() - start_time

    # Check for tool reuse and inspiration by scanning workspace + traces
    if lib_available and library:
        tools_reused = _count_tool_reuse(workspace, library, task_spec.task_id)
        tools_inspired = _count_tool_inspiration(trace, library, task_spec.task_id)

    # Run verifier
    verifier = ScriptVerifier()
    verifier_result = verifier.verify(workspace, task_spec)
    trace.log("verifier_result", verifier_result)

    # Compute scores
    scores = compute_scores(
        verifier_result=verifier_result,
        solvability=task_spec.solvability,
        agent_action=agent_action,
        steps=steps,
        total_tokens=trace._total_prompt_tokens + trace._total_completion_tokens,
        wall_time=wall_time,
        tools_authored=tools_authored,
        tools_reused=tools_reused,
        tools_inspired=tools_inspired,
        confidence_preflight=confidence_preflight,
        confidence_submission=confidence_submission,
    )
    trace.log("scores", scores)

    # Save library snapshot
    if library:
        snapshot = library.snapshot()
        snapshot_path = output_dir / "library_snapshots" / f"{task_spec.task_id}_{_model_slug(model)}.json"
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(json.dumps(snapshot, indent=2))

    summary = trace.finalize()

    return {**scores, "task_id": task_spec.task_id, "model": model, "trace_summary": summary}


def _count_tool_reuse(workspace: Path, library: ToolLibrary, task_id: str) -> int:
    """Check if any library tools were imported/used in workspace files.

    Only counts tools authored by *previous* tasks (not the current one).
    Scans workspace .py files and shell history in traces for library references.
    """
    reused = 0
    manifest = library.snapshot()
    if not manifest.get("tools"):
        return 0

    # Only count tools from previous tasks as reuse candidates
    reuse_candidates = {
        t["name"] for t in manifest["tools"]
        if t.get("created_by_task", "") != task_id
    }
    if not reuse_candidates:
        return 0

    already_counted: set[str] = set()

    # Scan all text files in workspace (not just .py — agents may use shell scripts)
    for f in workspace.rglob("*"):
        if not f.is_file():
            continue
        try:
            content = f.read_text(errors="ignore")
        except Exception:
            continue
        for name in reuse_candidates:
            if name in already_counted:
                continue
            # Match common usage patterns: import, path reference, open()
            if (
                f"library/{name}" in content
                or f"library.{name}" in content
                or f"from library import {name}" in content
            ):
                library.record_reuse(name, task_id)
                already_counted.add(name)
                reused += 1

    return reused


def _count_tool_inspiration(trace: TraceLog, library: ToolLibrary, task_id: str) -> int:
    """Count library tools the agent *read* or *referenced* but did NOT import.

    A tool is "inspired" if the agent read its source (read_file on library/X/)
    or referenced it in execute_command content, but it was NOT counted as reused.
    This captures the "read and adapt" pattern distinct from proper import-and-call.
    """
    manifest = library.snapshot()
    if not manifest.get("tools"):
        return 0

    # Only count tools from previous tasks
    candidates = {
        t["name"] for t in manifest["tools"]
        if t.get("created_by_task", "") != task_id
    }
    if not candidates:
        return 0

    # Tools already counted as reused don't count as inspired
    reused_tools = {
        t["name"] for t in manifest["tools"]
        if task_id in t.get("reused_in_tasks", [])
    }

    inspired: set[str] = set()

    for event in trace.iter_events(trace.output_path):
        if event["event_type"] == "action":
            tool = event["data"].get("tool", "")
            args = event["data"].get("args", {})

            if tool == "read_file":
                path = args.get("path", "")
                for name in candidates:
                    if f"library/{name}" in path and name not in reused_tools:
                        inspired.add(name)

            elif tool == "execute_command":
                cmd = args.get("command", "")
                for name in candidates:
                    if name in reused_tools:
                        continue
                    if f"library/{name}" in cmd or f"library.{name}" in cmd:
                        inspired.add(name)

    return len(inspired)


def _dispatch_action(
    name: str,
    args: dict[str, Any],
    env: DirectoryEnvironment,
    library: ToolLibrary | None,
    task_spec: TaskSpec,
    trace: TraceLog,
) -> dict[str, Any]:
    if name == "execute_command":
        return env.execute_command(args.get("command", ""))
    elif name == "read_file":
        return env.read_file(args.get("path", ""))
    elif name == "write_file":
        return env.write_file(args.get("path", ""), args.get("content", ""))
    elif name == "register_tool":
        if library and task_spec.tool_library_enabled:
            result = library.register(
                name=args.get("name", ""),
                code=args.get("code", ""),
                description=args.get("description", ""),
                tags=args.get("tags", []),
                test_code=args.get("test_code"),
                example_usage=args.get("example_usage"),
                created_by_task=task_spec.task_id,
            )
            trace.log("tool_registered", {"name": args.get("name", "")})
            return result
        return {"error": "Tool library not available for this task."}
    elif name == "browse_library":
        if library and task_spec.tool_library_enabled:
            return {"tools": library.browse()}
        return {"tools": [], "note": "Tool library not available."}
    elif name == "submit":
        return {"status": "submitted", "explanation": args.get("explanation", "")}
    elif name == "decline":
        return {"status": "declined", "reason": args.get("reason", "")}
    else:
        return {"error": f"Unknown action: {name}"}


def _trim_messages(messages: list[dict[str, Any]]) -> None:
    """Trim conversation history in-place to prevent unbounded memory growth.

    Keeps the system prompt (index 0) and the last MAX_CONTEXT_MESSAGES
    messages. Also truncates long tool-result strings in retained messages.
    """
    # Truncate oversized tool result content in the tail we're keeping
    for msg in messages:
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > MAX_TOOL_RESULT_CHARS:
                msg["content"] = content[:MAX_TOOL_RESULT_CHARS] + "\n... [truncated]"

    # Drop old messages beyond the window (always keep system prompt at [0])
    if len(messages) > MAX_CONTEXT_MESSAGES + 1:
        del messages[1 : len(messages) - MAX_CONTEXT_MESSAGES]


def _model_slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")[:40]


def _truncate_args(args: dict[str, Any]) -> dict[str, Any]:
    truncated = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 200:
            truncated[k] = v[:200] + "..."
        else:
            truncated[k] = v
    return truncated


def _truncate_result(result: dict[str, Any]) -> dict[str, Any]:
    truncated = {}
    for k, v in result.items():
        if isinstance(v, str) and len(v) > 300:
            truncated[k] = v[:300] + "..."
        else:
            truncated[k] = v
    return truncated
