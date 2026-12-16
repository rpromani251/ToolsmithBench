"""Report generation — markdown tables from traces and scores."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist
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
            if ev["event_type"] == "trace_end" and scores_event and trace_start:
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
    combined = lib_on_results + lib_off_results
    if any(r.get("instance_id") for r in combined):
        return statistics_table(instance_statistics(combined))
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


def _wilson(passed: int, n: int) -> list[float]:
    z = NormalDist().inv_cdf(0.975)
    rate = passed / n
    center = rate + z**2 / (2 * n)
    radius = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * n)) / n)
    scale = 1 + z**2 / n
    return [max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)]


def _paired(on: dict, off: dict) -> dict:
    common = on.keys() & off.keys()
    n = len(common)
    wins = sum(on[i]["passed"] and not off[i]["passed"] for i in common)
    losses = sum(off[i]["passed"] and not on[i]["passed"] for i in common)
    discordant = wins + losses
    # Under the paired null, the number of wins given discordance is Binomial(d, 1/2).
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return {
        "n": n, "unmatched_on": len(on) - n, "unmatched_off": len(off) - n,
        "on_only": wins, "off_only": losses,
        "delta": (wins - losses) / n if n else None,
        "p_exact": min(1.0, 2 * tail / (2**discordant)) if n else None,
    }


def instance_statistics(rows: list[dict]) -> dict:
    """One binary observation per model, task, profile, condition and instance."""
    strata = {}
    excluded = 0
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Expected score records")
        if row.get("invalid") or row.get("error") or not row.get("instance_id"):
            excluded += 1
            continue
        key = tuple(row.get(k) for k in ("model", "task_id", "difficulty"))
        condition = row.get("condition")
        instance = row["instance_id"]
        if (not all(isinstance(v, str) and v for v in (*key, instance))
                or condition not in ("lib_on", "lib_off") or type(row.get("passed")) is not bool):
            raise ValueError(f"Incomplete instance score for {instance}")
        group = strata.setdefault(key, {}).setdefault(condition, {})
        if instance in group:
            raise ValueError(f"Duplicate score for {key}, {condition}, {instance}. Use one run per instance.")
        group[instance] = row

    groups, pairs = [], []
    for (model, task, profile), conditions in sorted(strata.items()):
        label = {"model": model, "task_id": task, "difficulty": profile}
        for condition, samples in sorted(conditions.items()):
            n = len(samples)
            passed = sum(s["passed"] for s in samples.values())
            summary = {**label, "condition": condition, "n": n, "passed": passed,
                       "pass_rate": passed / n, "wilson_95": _wilson(passed, n)}
            for metric in ("tools_authored", "tools_rejected", "tools_reused", "tools_inspired"):
                values = [s.get(metric) for s in samples.values()]
                summary[f"mean_{metric}"] = sum(values) / n if None not in values else None
            groups.append(summary)
        if len(conditions) == 2:
            pairs.append({**label, **_paired(conditions["lib_on"], conditions["lib_off"])})
    return {"groups": groups, "pairs": pairs, "excluded": excluded}


def statistics_table(stats: dict) -> str:
    if not stats["groups"]:
        return f"No eligible instance scores. Excluded {stats['excluded']} records.\n"
    lines = [
        "## Pass rates across instances", "",
        "| Model | Task | Profile | Library | Passes | Rate | Wilson 95% CI | Authored | Rejected | Reused | Inspired |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in stats["groups"]:
        lo, hi = row["wilson_95"]
        means = [row[f"mean_tools_{k}"] for k in ("authored", "rejected", "reused", "inspired")]
        tools = " | ".join("—" if value is None else f"{value:.2f}" for value in means)
        lines.append(
            f"| {row['model']} | {row['task_id']} | {row['difficulty']} | {row['condition']} "
            f"| {row['passed']}/{row['n']} | {row['pass_rate']:.1%} | {lo:.1%}–{hi:.1%} | {tools} |"
        )
    lines.extend(["", "Tool counts are means per instance. A dash indicates missing data.",
                  f"Excluded records without instance IDs or with errors: {stats['excluded']}."])
    if stats["pairs"]:
        lines.extend([
            "", "## Library effect on matched instances", "",
            "| Model | Task | Profile | Pairs | ON wins | OFF wins | ON − OFF | Exact McNemar p | Unmatched ON / OFF |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for pair in stats["pairs"]:
            delta = f"{100 * pair['delta']:+.1f} pp" if pair["n"] else "—"
            p = f"{pair['p_exact']:.4g}" if pair["n"] else "—"
            lines.append(
                f"| {pair['model']} | {pair['task_id']} | {pair['difficulty']} | {pair['n']} "
                f"| {pair['on_only']} | {pair['off_only']} | {delta} | {p} "
                f"| {pair['unmatched_on']} / {pair['unmatched_off']} |"
            )
        lines.extend(["", "Differences are in percentage points. Tests are two-sided and unadjusted."])
    return "\n".join(lines) + "\n"


def generate_report(results_dir: Path, *, results: list[dict] | None = None) -> str:
    if results is None:
        results = load_results(results_dir)
    sections = ["# ToolsmithBench Results\n"]
    if any(r.get("instance_id") or r.get("invalid") for r in results):
        sections.append(statistics_table(instance_statistics(results)))
    legacy = [r for r in results if not r.get("instance_id") and not r.get("invalid") and not r.get("error")]
    if legacy or not results:
        sections.extend([per_task_table(legacy), per_model_table(legacy)])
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
