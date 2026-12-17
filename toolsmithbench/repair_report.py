"""Local-only analysis of the two paired studies. No model or SDK calls."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import click

from .calibration import digest, metrics
from .calibration_replay import frozen
from .instances import TASKS, evaluate_solution, verify_batch
from .repair_edits import diagnosis
from .repair_study import PLAN, file, ledger, outcomes, queries, read


def transitions(pairs):
    fixed = sum(not before and after for before, after in pairs)
    broken = sum(before and not after for before, after in pairs)
    return {
        "n": len(pairs),
        "passed": sum(after for _, after in pairs),
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
    }


def interval(deltas):
    """Percentile bootstrap of the paired mean, grouped by input seed."""
    groups = defaultdict(list)
    for seed, value in deltas:
        groups[seed].append(value)
    rng = random.Random(2026)
    blocks = [(sum(v), len(v)) for v in groups.values()]
    draws = []
    for _ in range(10000):
        sample = rng.choices(blocks, k=len(blocks))
        draws.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return [draws[250], draws[9749]]


def auc(pairs):
    passed = [p for p, y in pairs if y]
    failed = [p for p, y in pairs if not y]
    if not passed or not failed:
        return None
    return mean((a > b) + 0.5 * (a == b) for a in passed for b in failed)


def usage(calls):
    remote = "input_tokens" in calls[0]
    latencies = [c["decision_ms" if remote else "request_ms"] for c in calls]
    return {
        "calls": len(calls),
        "input_tokens": sum(c["input_tokens" if remote else "prompt_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens" if remote else "completion_tokens"] for c in calls),
        "median_ms": median(latencies),
        "total_seconds": round(sum(latencies) / 1000, 3),
    }


def paired(rows, a, b):
    pairs = [(row[a], row[b]) for row in rows]
    return {
        **transitions(pairs),
        "delta": mean(y - x for x, y in pairs),
        "ci95": interval([(r["seed"], r[b] - r[a]) for r in rows]),
    }


def calibrate(rows):
    result = {}
    for method in ("original", "checklist", "task_rate"):
        pairs = [(r[method], r["draft"]) for r in rows]
        result[method] = {**metrics(pairs), "auc": auc(pairs), "mean": mean(p for p, _ in pairs)}
    return result


def check_answer(state, answer, expected):
    actual = evaluate_solution(state["task"], state["problem"], answer)["passed"]
    if actual is not expected:
        raise ValueError("Grade disagrees with independent verification")


def flags(pair, labels):
    """Sensitivity control for the public, self-reported feasible field."""
    idx = pair["original"]
    claims = [a["candidate"].get("feasible") is True for a in pair["answers"]]
    if not claims[idx] and any(claims):
        idx = claims.index(True)
    return {"both_claim_success": len(claims) == 2 and all(claims), "flag_policy": labels[idx]["passed"]}


def load_main(root):
    if verify_batch(root / "inputs") != len(PLAN):
        raise ValueError("Unexpected input count")
    rows = []
    usage_groups = defaultdict(list)
    for i, (seed, profile, task) in enumerate(PLAN):
        pair, d, v, g = (
            read(file(root, stage, i)) for stage in ("pairs", "decisions", "votes", "labels")
        )
        qs = queries(root, i)
        if (
            not d["complete"]
            or d["hash"] != digest(qs)
            or len(qs) != len(d["results"])
            or v["hash"] != digest(d)
            or g["hash"] != digest(pair)
        ):
            raise ValueError(f"Changed or incomplete case {i}")
        for a, l in zip(pair["answers"], g["labels"], strict=True):
            check_answer(qs[0][0], a["candidate"], l["passed"])
        answers = d["results"]
        for j, key in enumerate(("original", "checklist", "selection")[: len(qs)]):
            usage_groups[key].append(answers[j])
        order = ["guided", "qwen"] if v["guided_first"] else ["qwen", "guided"]
        for key, call in zip(order if len(qs) == 3 else [], v["calls"], strict=True):
            usage_groups[key].append(call)
        usage_groups["fallback"].extend(pair["calls"])
        row = outcomes(pair, answers, v["votes"], g["labels"])
        row.update(flags(pair, g["labels"]))
        row.update(
            case=i,
            seed=seed,
            task=task,
            profile=profile,
            original=answers[0]["probabilities"]["pass"],
            checklist=answers[1]["probabilities"]["pass"],
            has_alternative=len(qs) == 3,
            tool_only=all(a["source"] != "direct" for a in pair["answers"]),
            votes=v["votes"],
            recommendation=answers[2]["choice"] if len(qs) == 3 else None,
            validator_mismatches=sum(l["validator"] != l["passed"] for l in g["labels"]),
        )
        rows.append(row)
    for r in rows:
        r["task_rate"] = mean(
            o["draft"] for o in rows if o["task"] == r["task"] and o["seed"] != r["seed"]
        )
    return rows, usage_groups


def arms(rows):
    return {
        key: transitions([(r["draft"], r[key]) for r in rows])
        for key in (
            "draft",
            "alternative",
            "qwen",
            "guided",
            "drex",
            "gate",
            "checklist_gate",
            "validator",
            "flag_policy",
            "available",
        )
    }


def load_edits(root, pilot):
    initial = frozen(pilot)
    if len(initial) != 24:
        raise ValueError("Expected original 24 submissions")
    edits = []
    calls = defaultdict(list)
    for i, (state, ref) in enumerate(initial):
        data = read(file(root, "edits", i))
        batch = read(file(root, "decisions", len(PLAN) + i // 3))
        j = i - i % 3
        answer = batch["results"][i % 3]
        if (
            data["sha256"] != digest(state)
            or ref["passed"] is not data["draft"]
            or batch["hash"] != digest([diagnosis(x) for x, _ in initial[j : j + 3]])
            or data["choice"] != answer["choice"]
        ):
            raise ValueError("Unmatched direct edit")
        calls["diagnosis"].append(answer)
        record = {"case": i, "draft": data["draft"], "task": state["task"], "diagnosis": data["choice"]}
        for arm in ("qwen", "guided"):
            edit = data[arm]
            calls[arm + "_edits"].append(edit["usage"])
            check_answer(state, edit["answer"], edit["passed"])
            record[arm] = edit["passed"]
            record[arm + "_status"] = edit["status"]
        edits.append(record)
    return edits, calls


def report(root, pilot):
    rows, calls = load_main(root)
    edits, more = load_edits(root, pilot)
    calls.update(more)
    head_to_head = [r for r in rows if r["has_alternative"]]
    difference = [
        (r["seed"], (r["checklist"] - r["draft"]) ** 2 - (r["original"] - r["draft"]) ** 2) for r in rows
    ]
    return {
        "arms": arms(rows),
        "by_task": {t: arms([r for r in rows if r["task"] == t]) for t in TASKS},
        "by_profile": {
            p: arms([r for r in rows if r["profile"] == p]) for p in ("standard", "constrained")
        },
        "tool_only": arms([r for r in rows if r["tool_only"]]),
        "both_claim_success": arms([r for r in rows if r["both_claim_success"]]),
        "paired": {
            a + "_to_" + b: paired(rows, a, b)
            for a, b in [
                ("qwen", "guided"),
                ("qwen", "drex"),
                ("draft", "guided"),
                ("draft", "drex"),
                ("draft", "gate"),
                ("draft", "checklist_gate"),
                ("drex", "validator"),
            ]
        },
        "calibration": calibrate(rows),
        "calibration_by_task": {t: calibrate([r for r in rows if r["task"] == t]) for t in TASKS},
        "brier_change": {"mean": mean(v for _, v in difference), "ci95": interval(difference)},
        "reviews": len(head_to_head),
        "votes_changed": sum(r["votes"]["guided"] != r["votes"]["qwen"] for r in head_to_head),
        "votes": {a: Counter(str(r["votes"][a]) for r in head_to_head) for a in ("qwen", "guided")},
        "validator_mismatches": sum(r["validator_mismatches"] for r in rows),
        "edits": {
            k: transitions([(r["draft"], r[k]) for r in edits]) for k in ("draft", "qwen", "guided")
        },
        "edits_paired": transitions([(r["qwen"], r["guided"]) for r in edits]),
        "usage": {k: usage(v) for k, v in calls.items() if v},
        "estimated_usd": str(ledger(root)),
        "problems": rows,
        "pilot": edits,
    }


@click.command()
@click.argument("root", type=click.Path(exists=True, path_type=Path))
@click.argument("pilot", type=click.Path(exists=True, path_type=Path))
@click.option("--output", required=True, type=click.Path(path_type=Path))
def main(root, pilot, output):
    """Check all hashes and grades, then write a new local report."""
    data = report(root, pilot)
    with output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    click.echo(f"Verified {len(data['problems'])} problems and {len(data['pilot'])} edits.")


if __name__ == "__main__":
    main()
