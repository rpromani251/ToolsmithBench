"""Report generation — markdown tables from traces and scores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .tracer import TraceLog


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    """Load all trace files from a results directory, extract scores."""
    results = []
    traces_dir = results_dir / "traces"
    if not traces_dir.exists():
        return results

    for trace_file in sorted(traces_dir.glob("*.jsonl")):
        scores_event = None
        trace_start = None
        for ev in TraceLog.iter_events(trace_file):
            if ev["event_type"] == "trace_start":
                trace_start = ev["data"]
                scores_event = None
            if ev["event_type"] == "llm_error_fatal":
                # Older traces may contain scores even after a fatal error.
                trace_start = None
            if ev["event_type"] == "scores":
                scores_event = ev["data"]
            if ev["event_type"] == "trace_end":
                if scores_event and trace_start:
                    scores_event["task_id"] = trace_start.get("task_id", "")
                    scores_event["model"] = trace_start.get("model", "")
                    results.append(scores_event)
    return results


def per_task_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No results found.\n"

    lines = [
        "## Per-Task Results\n",
        "| Task | Model | Pass | Credit | Outcome | Steps | Tokens | Tools Made | Reused | Inspired |",
        "|------|-------|------|--------|-------------|-------|--------|------------|--------|----------|",
    ]
    for r in results:
        lines.append(
            f"| {r.get('task_id', '?')} "
            f"| {_short_model(r.get('model', '?'))} "
            f"| {'PASS' if r.get('passed') else 'FAIL'} "
            f"| {r.get('partial_credit', 0):.1f} "
            f"| {r.get('calibration_category', '?')} "
            f"| {r.get('steps', '?')} "
            f"| {r.get('total_tokens', '?')} "
            f"| {r.get('tools_authored', 0)} "
            f"| {r.get('tools_reused', 0)} "
            f"| {r.get('tools_inspired', 0)} |"
        )
    return "\n".join(lines) + "\n"


def per_model_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return ""

    models: dict[str, list[dict]] = {}
    for r in results:
        m = r.get("model", "unknown")
        models.setdefault(m, []).append(r)

    lines = [
        "\n## Per-Model Summary\n",
        "| Model | Tasks | Pass Rate | Avg Steps | Avg Tokens | Tool Auth % | Catastrophic |",
        "|-------|-------|-----------|-----------|------------|-------------|-------------|",
    ]
    for model, scores in models.items():
        n = len(scores)
        pr = sum(1 for s in scores if s.get("passed")) / n
        avg_steps = sum(s.get("steps", 0) for s in scores) / n
        avg_tokens = sum(s.get("total_tokens", 0) for s in scores) / n
        auth = sum(1 for s in scores if s.get("tools_authored", 0) > 0) / n
        cat = sum(
            1 for s in scores
            if s.get("calibration_category") == "catastrophic_failure"
        ) / n
        lines.append(
            f"| {_short_model(model)} | {n} | {pr:.0%} | {avg_steps:.1f} "
            f"| {avg_tokens:.0f} | {auth:.0%} | {cat:.0%} |"
        )
    return "\n".join(lines) + "\n"


def ablation_table(
    lib_on_results: list[dict[str, Any]],
    lib_off_results: list[dict[str, Any]],
) -> str:
    if not lib_on_results or not lib_off_results:
        return ""

    lines = [
        "\n## Ablation: Library ON vs OFF (Sequence Tasks)\n",
        "| Task | Condition | Pass | Steps | Tokens | Authored | Reused | Inspired |",
        "|------|-----------|------|-------|--------|----------|--------|----------|",
    ]

    on_by_task = {r["task_id"]: r for r in lib_on_results}
    off_by_task = {r["task_id"]: r for r in lib_off_results}

    all_tasks = sorted(set(list(on_by_task.keys()) + list(off_by_task.keys())))
    for tid in all_tasks:
        if tid in on_by_task:
            r = on_by_task[tid]
            lines.append(
                f"| {tid} | lib ON | {'PASS' if r.get('passed') else 'FAIL'} "
                f"| {r.get('steps', '?')} | {r.get('total_tokens', '?')} "
                f"| {r.get('tools_authored', 0)} | {r.get('tools_reused', 0)} "
                f"| {r.get('tools_inspired', 0)} |"
            )
        if tid in off_by_task:
            r = off_by_task[tid]
            lines.append(
                f"| {tid} | lib OFF | {'PASS' if r.get('passed') else 'FAIL'} "
                f"| {r.get('steps', '?')} | {r.get('total_tokens', '?')} "
                f"| — | — | — |"
            )

    # Summary row
    on_steps = sum(r.get("steps", 0) for r in lib_on_results)
    off_steps = sum(r.get("steps", 0) for r in lib_off_results)
    on_tokens = sum(r.get("total_tokens", 0) for r in lib_on_results)
    off_tokens = sum(r.get("total_tokens", 0) for r in lib_off_results)
    delta_steps = off_steps - on_steps
    delta_tokens = off_tokens - on_tokens

    lines.append("")
    lines.append(f"**Persistence advantage:** {delta_steps} fewer steps, "
                 f"{delta_tokens} fewer tokens with library enabled.")
    if off_steps > 0:
        lines.append(
            f"**Step reduction:** {delta_steps / off_steps:.0%} "
            f"| **Token reduction:** {delta_tokens / off_tokens:.0%}"
            if off_tokens > 0 else ""
        )

    return "\n".join(lines) + "\n"


def generate_report(results_dir: Path) -> str:
    results = load_results(results_dir)
    sections = [
        "# ToolsmithBench Results\n",
        per_task_table(results),
        per_model_table(results),
    ]
    return "\n".join(sections)


def _short_model(model: str) -> str:
    if "opus" in model.lower():
        return "Opus"
    if "sonnet" in model.lower():
        return "Sonnet"
    if "gemini" in model.lower():
        return "Gemini"
    if "gpt" in model.lower():
        return "GPT-4o"
    return model[:20]
