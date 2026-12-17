"""One matched three-arm sequence with independent persistent libraries."""

from __future__ import annotations

import json
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import click

from .drex import MODEL, DecisionError, NaceSession
from .environment import SandboxError, docker_image
from .instances import PROFILES, TASKS, generate_batch
from .library import ToolLibrary
from .registry import load_all_tasks
from .runner import run_task
from .simulation import ScriptedGenerator, SimulatedDrex
from .strategy import ARMS, LocalGenerator, Strategy


def _local_totals(rows):
    calls = [call for row in rows for call in row.get("local_calls", [])]
    totals = {}
    for metric in (
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "prefill_ms",
        "decode_ms",
        "request_ms",
    ):
        values = [call[metric] for call in calls]
        totals[f"local_{metric}"] = round(sum(values), 3) if values and None not in values else None
    totals["local_tokens"] = (
        totals["local_prompt_tokens"] + totals["local_completion_tokens"] if calls else None
    )
    return totals


def _totals(rows, wall_seconds, scripted, simulated_drex):
    decisions = [row["decision"] for row in rows]
    tokens = sum(row["total_tokens"] for row in rows)
    has_mock = scripted or (simulated_drex and decisions[0]["arm"] == "drex")
    selection_tokens = sum(d["input_tokens"] + d["output_tokens"] for d in decisions)
    return {
        **_local_totals(rows),
        "passed": sum(row["passed"] for row in rows),
        "strategy_followed": sum(row["strategy_followed"] for row in rows),
        "coding_requests": sum(row["steps"] for row in rows),
        "decision_requests": sum(d["requests"] for d in decisions),
        "coding_tokens": None if scripted else tokens,
        "decision_tokens": None if has_mock else selection_tokens,
        "tokens": None if has_mock else tokens + selection_tokens,
        "wall_seconds": round(wall_seconds, 6),
        "requests": sum(row["steps"] for row in rows) + sum(d["requests"] for d in decisions),
        "decision_ms": round(sum(d["decision_ms"] for d in decisions), 3),
        "estimated_api_usd": format(sum(Decimal(d["estimated_usd"]) for d in decisions), "f"),
        **{
            metric: sum(r[metric] for r in rows)
            for metric in ("tools_authored", "tools_rejected", "tools_reused", "tools_inspired")
        },
    }


def _delta(values, baseline):
    result = {}
    for metric, value in values.items():
        other = baseline[metric]
        if value is None or other is None:
            result[metric] = None
        elif metric == "estimated_api_usd":
            result[metric] = format(Decimal(value) - Decimal(other), "f")
        else:
            result[metric] = round(value - other, 6)
    return result


def _markdown(report):
    lines = [
        "# Tool strategy comparison",
        "",
        f"Instance `{report['instance_id']}` · Generator `{report['generator']}` · Drex `{report['drex']}`",
        "",
    ]
    if report["drex"] == "simulated":
        lines.extend(["Simulated decisions. Use these results to check the harness only.", ""])
    if report.get("coding_budget"):
        lines.extend([f"Limit per task of {report['coding_budget']} coding output tokens.", ""])
    if report.get("timing_warnings"):
        affected = ", ".join(f"{w['arm']}/{w['task_id']}" for w in report["timing_warnings"])
        lines.extend(
            [
                f"**Do not compare timings.** Trace duration exceeded the enclosing timer for {affected}.",
                "",
            ]
        )
    lines.extend(
        [
            "| Strategy selected by | Passed | Followed | Authored | Reused | Coding calls | Decision calls | Tokens | Wall s | Est. API USD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        t = report["totals"][arm]
        tokens = t["tokens"] if t["tokens"] is not None else "—"
        lines.append(
            f"| {arm} | {t['passed']}/3 | {t['strategy_followed']}/3 | {t['tools_authored']} | "
            f"{t['tools_reused']} | {t['coding_requests']} | {t['decision_requests']} | "
            f"{tokens} | {t['wall_seconds']:.3f} | {t['estimated_api_usd']} |"
        )
    lines.extend(
        [
            "",
            "Counts include simulated calls. A dash means token usage is unavailable.",
            "Wall time covers the sequence including decisions and verification. API estimates exclude local compute.",
            "",
            "## Selected strategies",
            "",
        ]
    )
    for arm in ARMS:
        choices = " → ".join(r["decision"]["choice"] for r in report["episodes"][arm])
        lines.append(f"- **{arm}** — {choices}")
    if report["generator_mode"] == "local":
        lines.extend(
            [
                "",
                "## Local coding model including its strategy calls",
                "",
                "| Selector | Input tokens | Output tokens | Reasoning tokens | Prefill s | Decode s | Request s |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ARMS:
            totals = report["totals"][arm]
            cells = []
            for field in (
                "prompt_tokens",
                "completion_tokens",
                "reasoning_tokens",
                "prefill_ms",
                "decode_ms",
                "request_ms",
            ):
                value = totals[f"local_{field}"]
                cells.append(
                    "—"
                    if value is None
                    else f"{value / 1000:.2f}"
                    if field.endswith("_ms")
                    else str(value)
                )
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.extend(
            [
                "",
                "Decode time covers all generated tokens. Separate thinking time is unavailable.",
                "Reasoning tokens, when reported, are included in output tokens.",
            ]
        )
    return "\n".join(lines) + "\n"


def compare(output: Path, seed: int, profile: str, generator: LocalGenerator | None, selector):
    """Refuse overwrites and only compare complete matched sequences."""
    if generator is not None and not docker_image():
        raise SandboxError("A local coding model requires Docker.")
    output.mkdir(parents=True, exist_ok=False)
    name = f"{profile}-{seed}"
    generate_batch(output / "inputs", seed, 1, profile)
    tasks = load_all_tasks(output / "inputs" / name)
    if tuple(t.task_id for t in tasks) != TASKS:
        raise ValueError("Incomplete task sequence")
    rotation = seed % len(ARMS)
    order = ARMS[rotation:] + ARMS[:rotation]
    simulated = isinstance(selector, SimulatedDrex)
    model = generator.model if generator else "scripted"
    report = {
        "invalid": True,
        "generator": model,
        "generator_mode": "local" if generator else "scripted",
        "library_initially_empty": True,
        "sandbox": "docker" if docker_image() else "trusted-fixtures",
        "action_limits": {task.task_id: task.step_limit for task in tasks},
        "coding_budget": generator.coding_budget if generator else None,
        "drex": "simulated" if simulated else MODEL,
        "instance_id": name,
        "order": order,
        "timing_warnings": [],
        "episodes": {},
        "totals": {},
    }
    path = output / "comparison.json"
    try:
        for arm in order:
            rows = report["episodes"][arm] = []
            dest = output / arm
            start = time.monotonic()
            library = ToolLibrary(dest / "library", enable_embeddings=False)
            for task in tasks:
                strategy = Strategy(
                    arm, generator or ScriptedGenerator(task), selector if arm == "drex" else None
                )
                if generator:
                    generator.calls.clear()
                started = time.monotonic()
                row = run_task(task, model, library, dest, enable_confidence=False, strategy=strategy)
                row["elapsed_seconds"] = round(time.monotonic() - started, 6)
                # The trace uses the system clock and spans less than the enclosing
                # monotonic interval, unless one clock jumps or pauses during sleep.
                if row["trace_summary"]["wall_time_seconds"] > row["elapsed_seconds"] + 1:
                    report["timing_warnings"].append({"arm": arm, "task_id": task.task_id})
                if generator:
                    row["local_calls"] = list(generator.calls)
                rows.append(row)
                path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                if row.get("invalid"):
                    raise ValueError(f"Invalid {arm} episode {task.task_id}. See trace.")
            report["totals"][arm] = _totals(rows, time.monotonic() - start, generator is None, simulated)
        baseline = report["totals"]["generator"]
        report["deltas_vs_generator"] = {
            arm: _delta(report["totals"][arm], baseline) for arm in ARMS[1:]
        }
        (output / "comparison.md").write_text(_markdown(report))
        report["invalid"] = False
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


@click.command("compare-strategies")
@click.option("--output-dir", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--seed", type=click.IntRange(min=0), default=2026, show_default=True)
@click.option("--profile", type=click.Choice(PROFILES), default="standard", show_default=True)
@click.option("--local-model", help="Opt into a locally hosted tool-calling model. Requires Docker.")
@click.option(
    "--local-port", type=click.IntRange(1, 65535), help="Loopback chat server port (default 8080)."
)
@click.option(
    "--coding-budget",
    type=click.IntRange(min=1),
    help="Local coding output tokens per task (2048 max per turn when set).",
)
@click.option("--allow-nace", is_flag=True, help="Request live Nace approval with a local generator.")
@click.option("--max-requests", type=click.IntRange(1, 3), help="Nace only. Must equal 3.")
@click.option("--max-cost", help="Estimated Nace USD limit.")
def compare_strategies(
    output_dir, seed, profile, local_model, local_port, coding_budget, allow_nace, max_requests, max_cost
):
    """Run t05–t07 with generator, Drex and heuristic selection. Default to fully simulated."""
    if output_dir.exists():
        raise click.UsageError("Choose a fresh output directory.")
    if allow_nace:
        if not local_model or max_cost is None or max_requests != len(TASKS):
            raise click.UsageError("Nace requires --local-model, --max-requests 3 and --max-cost.")
        try:
            limit = Decimal(max_cost)
        except InvalidOperation as exc:
            raise click.UsageError("Invalid Nace limit.") from exc
    elif max_cost is not None or max_requests is not None:
        raise click.UsageError("Nace limits require --allow-nace.")
    if local_port is not None and not local_model:
        raise click.UsageError("A local port requires --local-model.")
    if coding_budget is not None and not local_model:
        raise click.UsageError("A coding budget requires --local-model.")
    if local_model and not docker_image():
        raise click.UsageError("A local coding model requires Docker.")
    try:
        generator = (
            LocalGenerator(local_model, local_port or 8080, coding_budget=coding_budget)
            if local_model
            else None
        )
        selector = NaceSession(max_requests, limit) if allow_nace else SimulatedDrex()
        compare(output_dir, seed, profile, generator, selector)
    except (DecisionError, SandboxError, ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo((output_dir / "comparison.md").read_text())
    click.echo(f"Saved {output_dir / 'comparison.json'}")
