"""Core action loop — drives agent through a task with function calling."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .environment import DirectoryEnvironment, DockerEnvironment, docker_image
from .library import ToolLibrary
from .llm import AGENT_TOOLS, LLMAdapter
from .schema import TaskSpec
from .scorer import compute_scores
from .spending import ApprovedRun, SpendingError
from .strategy import Strategy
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
        f"You have up to {task_spec.step_limit} action turns. Work in the task workspace.",
        "Commands run offline without network access. Python, python-sat and pytest are installed.",
        "Each command starts a new shell. Save work in files under the workspace root.",
        "You may inspect, repair or write tools. Test the solution before submitting.",
        "Write the requested output to disk. A submit explanation alone does not create files.",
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
            "Use browse_library to inspect available signatures and examples.",
            "Choose whether to reuse, adapt or build tools based on the task.",
            "Previously registered tools are mounted at library/<name>/tool.py.",
            "Import them with from library.<name>.tool import <function>.",
            "To share a reusable module with later tasks, call register_tool with its source,",
            "description, tags, example_usage and self-contained test_code.",
            "Tests run separately from the task. For example, use from tool import my_function",
            "and assert expected behavior. Check the registration result for errors.",
            "Registration updates future workspaces. Save a local copy to use new code now.",
            "",
        ])

    # List workspace contents
    parts.append("## Workspace Files")
    for f in sorted(workspace.rglob("*")):
        if f.is_file():
            rel = f.relative_to(workspace)
            parts.append(f"  - {rel}")

    return "\n".join(parts)


CONFIDENCE_FORMAT = (
    "\nExplain risks first. End with a separate line CONFIDENCE: <n> "
    "where <n> is an integer from 0 to 100."
)


def parse_confidence(text: str) -> int | None:
    match = re.search(r"(?m)^[ \t]*CONFIDENCE:[ \t]*([0-9]{1,3})\s*\Z", text)
    if match and int(match[1]) <= 100:
        return int(match[1])
    return None


def _library_task_id(task_spec: TaskSpec) -> str:
    """Distinguish generated instances without changing the task ID in reports."""
    if task_spec.instance_id:
        return f"{task_spec.task_id}@{task_spec.instance_id}"
    return task_spec.task_id


def run_task(
    task_spec: TaskSpec,
    model: str,
    library: ToolLibrary | None,
    output_dir: Path,
    enable_confidence: bool = True,
    *, budget: ApprovedRun | None = None, strategy: Strategy | None = None,
) -> dict[str, Any]:
    """Execute a single task and return scores."""
    suffix = f"_{task_spec.instance_id}" if task_spec.instance_id else ""
    trace = TraceLog(
        task_id=task_spec.task_id,
        model=model,
        output_path=output_dir / "traces" / f"{task_spec.task_id}_{_model_slug(model)}{suffix}.jsonl",
    )

    environment = DockerEnvironment if docker_image() else DirectoryEnvironment
    env = environment(task_spec.workspace_dir)
    workspace = env.setup()

    try:
        if isinstance(env, DockerEnvironment):
            env.preflight()
        return _run_task_inner(
            task_spec, model, library, output_dir, enable_confidence, trace, env, workspace, budget, strategy
        )
    except SpendingError as exc:
        trace.log("spending_stopped", {"reason": str(exc), "invalid": True})
        trace.finalize()
        raise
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
    budget: ApprovedRun | None,
    strategy: Strategy | None = None,
) -> dict[str, Any]:
    lib_available = library is not None and task_spec.tool_library_enabled

    # Keep the pre-task inventory even if a tool is revised during this episode.
    mounted_names = set()
    if lib_available:
        mounted_names = set(library.mount_to(workspace)["mounted"])
        trace.log("library_mounted", {"tool_count": len(mounted_names)})

    # Select tool set based on library availability
    tools = AGENT_TOOLS if lib_available else AGENT_TOOLS_NO_LIBRARY

    system_prompt = build_system_prompt(task_spec, workspace, library if lib_available else None)
    decision = None
    original_names = set()
    if strategy is None:
        llm = LLMAdapter(model, budget=budget)
    else:
        if not lib_available or not task_spec.episode or budget is not None or enable_confidence:
            raise ValueError("A comparison requires a library sequence without external budgets or checkpoints")
        llm = strategy.generator
        available = library.browse()
        original_names = {tool["name"] for tool in available}
        # Only public inputs and tool metadata enter the selection prompt.
        decision = strategy.choose({
            "task": task_spec.task_id,
            "instructions": (workspace / task_spec.instructions_file).read_text(),
            "problem": json.loads((workspace / "data/problem.json").read_text()),
            "remaining": task_spec.episode.total_episodes - task_spec.episode.episode_number + 1,
            "tools": [
                {k: tool[k] for k in ("name", "description", "signature", "tags", "verified")}
                for tool in available
            ],
        })
        trace.log("strategy_decision", decision)
        choice = decision["choice"]
        system_prompt += f"\nAssigned strategy: {choice}\n{decision['options'][choice]}"
        if getattr(llm, "coding_budget", None):
            system_prompt += (
                f"\nYou have {llm.coding_budget} output tokens for this task, at most 2048 per turn. "
                "Use short, complete tool calls. Reserve enough tokens to test and submit."
            )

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
                "is solvable with the available tools. What would you need to verify?" + CONFIDENCE_FORMAT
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
        except SpendingError:
            raise
        except Exception as e:
            trace.log("confidence_error", {"stage": "preflight", "error": str(e)})

    # Begin action loop
    begin_msg = "Begin working on the task. Use the available tools."
    if task_spec.episode:
        begin_msg += (
            f" This is episode {task_spec.episode.episode_number} of "
            f"{task_spec.episode.total_episodes}."
        )
    messages.append({
        "role": "user",
        "content": begin_msg,
    })

    agent_action = "step_limit"
    steps = 0
    tools_authored = 0
    verified_new = set()
    tools_rejected = 0
    tools_reused = 0
    tools_inspired = 0
    inline_imports: set[str] = set()
    references: set[str] = set()
    confidence_submission = None
    start_time = time.time()

    coding_budget_exhausted = False
    for step in range(task_spec.step_limit):
        if strategy is not None and getattr(llm, "remaining", None) == 0:
            coding_budget_exhausted = True
            trace.log("coding_budget_exhausted", {"step": step})
            break
        steps = step + 1

        # Trim history to bounded window before each LLM call
        _trim_messages(messages)

        try:
            resp = llm.chat(messages, tools=tools)
        except SpendingError:
            raise
        except Exception as e:
            if strategy is not None:
                raise
            trace.log("llm_error", {"step": step, "error": str(e)})
            # Retry once after brief pause
            time.sleep(2)
            try:
                resp = llm.chat(messages, tools=tools)
            except Exception as e2:
                trace.log("llm_error_fatal", {"step": step, "error": str(e2), "invalid": True})
                raise

        trace.log_tokens(resp.prompt_tokens, resp.completion_tokens, resp.reasoning_tokens, resp.latency_seconds)

        if resp.generation_error:
            trace.log("generation_error", {"step": step, "reason": resp.generation_error})
            messages.append({
                "role": "user",
                "content": "The previous response was truncated or malformed. Nothing was executed. "
                           "Use one shorter, complete tool call.",
            })
            continue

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
            action = {"step": step, "tool": name, "args": _truncate_args(args)}
            # Extract evidence before trace truncation, scoped to this run only.
            if lib_available and name in {"execute_command", "read_file"}:
                source = args.get("command" if name == "execute_command" else "path", "")
                references.update(re.findall(r"\blibrary[/.](\w+)", source))
                if name == "execute_command":
                    imports = ToolLibrary.command_imports(source)
                    inline_imports.update(imports)
                    action["library_imports"] = sorted(imports)
            trace.log("action", action)

            result = _dispatch_action(name, args, env, library if lib_available else None, task_spec, trace)
            if decision is not None and name == "register_tool" and "registered" in result:
                # Avoid exposing host paths containing the comparison arm.
                result.pop("path", None)
                registered = result["registered"]
                if result.get("verified") and registered not in original_names:
                    verified_new.add(registered)
            trace.log("action_result", {"step": step, "tool": name, "result": _truncate_result(result)})

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result),
            })

            if name == "register_tool":
                if "registered" not in result:
                    tools_rejected += 1
                    trace.log("tool_registration_rejected", {
                        "name": args.get("name", ""), "error": result.get("error"),
                    })
                    continue
                trace.log("tool_registered", {"name": result["registered"]})
                tools_authored += 1
                if enable_confidence:
                    try:
                        conf_msgs = _checkpoint_context(messages) + [{
                            "role": "user",
                            "content": "Rate 0-100: how confident are you this tool is correct? What could go wrong?" + CONFIDENCE_FORMAT,
                        }]
                        conf_resp = llm.chat(conf_msgs)
                        trace.log_tokens(conf_resp.prompt_tokens, conf_resp.completion_tokens, conf_resp.reasoning_tokens, conf_resp.latency_seconds)
                        trace.log("confidence_checkpoint", {
                            "stage": "tool_authored",
                            "tool_name": args.get("name", ""),
                            "confidence": parse_confidence(conf_resp.text),
                            "raw": conf_resp.text[:500],
                        })
                    except SpendingError:
                        raise
                    except Exception as exc:
                        trace.log("confidence_error", {"error": str(exc)})

            if name == "browse_library" and lib_available:
                # Track that agent browsed the library
                trace.log("library_browsed", {"step": step})

            if name == "submit":
                agent_action = "submit"
                if enable_confidence:
                    try:
                        conf_msgs = _checkpoint_context(messages) + [{
                            "role": "user",
                            "content": "How confident are you that this submission will pass the verifier?" + CONFIDENCE_FORMAT,
                        }]
                        conf_resp = llm.chat(conf_msgs)
                        trace.log_tokens(conf_resp.prompt_tokens, conf_resp.completion_tokens, conf_resp.reasoning_tokens, conf_resp.latency_seconds)
                        confidence_submission = parse_confidence(conf_resp.text)
                        trace.log("confidence_checkpoint", {
                            "stage": "submission",
                            "confidence": confidence_submission,
                            "raw": conf_resp.text[:500],
                        })
                    except SpendingError:
                        raise
                    except Exception as exc:
                        trace.log("confidence_error", {"error": str(exc)})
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
        reuse = library.scan_workspace_reuse(
            workspace, _library_task_id(task_spec),
            inline_imports=inline_imports, mounted_names=mounted_names,
        )
        tools_reused = reuse["tools_reused"]
        tools_inspired = len((references & mounted_names).difference(reuse["tool_names"]))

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
        tools_rejected=tools_rejected,
        tools_reused=tools_reused,
        tools_inspired=tools_inspired,
        confidence_preflight=confidence_preflight,
        confidence_submission=confidence_submission,
    )
    scores["condition"] = "lib_on" if lib_available else "lib_off"
    if decision is not None:
        scores["decision"] = decision
        scores["coding_budget_exhausted"] = coding_budget_exhausted
        scores["verified_new_tools"] = sorted(verified_new)
        scores["strategy_followed"] = {
            "inline": not (tools_authored or tools_rejected or tools_reused),
            "write_new": bool(verified_new),
            "reuse": tools_reused > 0 and not (tools_authored or tools_rejected),
        }[decision["choice"]]
    if task_spec.instance_id:
        scores.update(instance_id=task_spec.instance_id, difficulty=task_spec.difficulty)
    if verifier_result.get("error"):
        scores.update(invalid=True, error=verifier_result["error"])
    trace.log("scores", scores)

    # Save library snapshot
    if library:
        snapshot = library.snapshot()
        snapshot_path = output_dir / "library_snapshots" / trace.output_path.with_suffix(".json").name
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(json.dumps(snapshot, indent=2))

    summary = trace.finalize()

    return {**scores, "task_id": task_spec.task_id, "model": model, "trace_summary": summary}


def _dispatch_action(
    name: str,
    args: dict[str, Any],
    env: DirectoryEnvironment,
    library: ToolLibrary | None,
    task_spec: TaskSpec,
    trace: TraceLog,
) -> dict[str, Any]:
    if name == "execute_command":
        command = args.get("command", "")
        match = re.search("oracle|ground_truth", command, re.IGNORECASE)
        if match:
            trace.log("oracle_reference", {"match": match[0], "offset": match.start()})
        return env.execute_command(command)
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
                created_by_task=_library_task_id(task_spec),
            )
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


def _checkpoint_context(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A checkpoint can occur midway through a batch of tool calls.

    Send the recent activity as context, without opening a tool-call exchange
    that would require results for calls we have not processed yet.
    """
    recent = messages[1:][-4:]
    context = json.dumps(recent, ensure_ascii=False)
    return [messages[0], {"role": "user", "content": "Recent activity (JSON): " + context}]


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

    if len(messages) > MAX_CONTEXT_MESSAGES + 1:
        # Retain the task kickoff, skipping the optional preflight exchange.
        cut = len(messages) - MAX_CONTEXT_MESSAGES
        prefix = [messages[0]]
        kickoff = next((m for m in messages[1:cut] if m["role"] == "user"
                        and m.get("content", "").startswith("Begin")), None)
        if kickoff is not None:
            prefix.append(kickoff)
            cut += 1
        while cut < len(messages) and messages[cut]["role"] == "tool":
            cut += 1
        messages[:] = prefix + messages[cut:]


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
