"""Freeze complete local submissions and predict verifier outcomes without feedback."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

import click

from .drex import DecisionError
from .environment import DockerEnvironment, SandboxError, docker_image
from .instances import PROFILES, TASKS, generate_batch
from .registry import load_task
from .strategy import LocalGenerator
from .verifier import ScriptVerifier

QUESTION = (
    "Will the candidate pass every evaluation constraint for this public problem if submitted now? "
    "Judge the supplied answer as-is, without fixing it."
)
OPTIONS = {"pass": "All checks pass.", "fail": "One or more checks fail."}
FIELDS = dict(
    zip(
        TASKS,
        [("selected_cells",), ("path_nodes", "path_edges"), ("fridge_cells", "corridor_cells")],
        strict=True,
    )
)
PROGRAM = """Write a short Python function solve(p) returning your best solution as a JSON-compatible dict.
p is the supplied problem dict, with string adjacency keys and integer neighbor IDs.
Use simple, efficient graph algorithms. Any algorithm is allowed. Use standard Python.
Aim for under 60 lines. Return an actual candidate even if uncertain. No printing or file I/O.
Output Python source only, no explanations. The harness calls solve(p) in a new process."""
DIRECT = """Return your best solution directly as one JSON object using the requested arrays of integers.
Use only the public data. No code, explanations or markdown."""
DRIVER = """
import json
with open("data/problem.json") as src:
    print(json.dumps(solve(json.load(src)), allow_nan=False))
"""


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(state):
    return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parse_probability(text):
    try:
        p = json.loads(text)
    except ValueError:
        return None
    return p if type(p) in (int, float) and 0 <= p <= 1 else None


def complete(task, answer):
    """Screen for usable JSON, never for solution correctness."""
    fields = FIELDS[task]
    if not isinstance(answer, dict) or set(answer) - {*fields, "feasible"}:
        return False
    if "feasible" in answer and type(answer["feasible"]) is not bool:
        return False
    for key in fields:
        values = answer.get(key)
        if not isinstance(values, list) or not 1 <= len(values) <= 256:
            return False
        if key == "path_edges":
            if any(not isinstance(e, list) or len(e) != 2 for e in values):
                return False
            values = [n for e in values for n in e]
        if any(type(n) is not int or abs(n) > 1000000 for n in values):
            return False
    return True


def metrics(pairs):
    n = len(pairs)
    result = {"n": n, "brier": None, "log_loss": None, "ece": None, "bins": []}
    if not n:
        return result
    if any(type(p) not in (float, int) or not 0 <= p <= 1 or type(y) is not bool for p, y in pairs):
        raise ValueError("Invalid probability or outcome")
    result["brier"] = sum((p - y) ** 2 for p, y in pairs) / n
    result["log_loss"] = -sum(math.log(max(p if y else 1 - p, 1e-15)) for p, y in pairs) / n
    error = 0
    for i in range(5):
        group = [(p, y) for p, y in pairs if min(int(5 * p), 4) == i]
        k = len(group)
        mean = sum(p for p, _ in group) / k if k else None
        rate = sum(y for _, y in group) / k if k else None
        if k:
            error += k * abs(mean - rate)
        result["bins"].append(
            {"lower": i / 5, "upper": (i + 1) / 5, "n": k, "mean_probability": mean, "pass_rate": rate}
        )
    result["ece"] = error / n
    return result


def mix_ok(passed, n, attempted):
    return n >= 20 and n >= 0.8 * attempted and 0.25 <= passed / n <= 0.75


def summarize(rows):
    complete_rows = [r for r in rows if r["passed"] is not None]
    scored = [r for r in complete_rows if r["probability"] is not None]

    def counts(group):
        return {"n": len(group), "passed": sum(r["passed"] for r in group)}

    n = len(complete_rows)
    passed = sum(r["passed"] for r in complete_rows)
    # Hold out both profiles and all tasks from the forecast's seed.
    baseline = []
    for r in scored:
        train = [t["passed"] for t in complete_rows if t["seed"] != r["seed"]]
        if train:
            baseline.append((sum(train) / len(train), r["passed"]))
    return {
        "attempts": len(rows),
        "missing": len(rows) - n,
        "passed": passed,
        "failed": n - passed,
        "mix_ok": mix_ok(passed, n, len(rows)),
        "unscored": n - len(scored),
        "forecasts": metrics([(r["probability"], r["passed"]) for r in scored]),
        "held_out_base_rate": metrics(baseline),
        "by_task": {t: counts([r for r in complete_rows if r["task"] == t]) for t in TASKS},
        "by_mode": {
            m: counts([r for r in complete_rows if r["mode"] == m]) for m in ("program", "direct")
        },
    }


def public_input(spec):
    instructions = (spec.workspace_dir / spec.instructions_file).read_text()
    # Keep public constraints and output schema. Avoid prescribing the long SAT tutorial.
    before, _, _ = instructions.partition("## Approach")
    _, _, after = instructions.partition("## Output")
    return {
        "task": spec.task_id,
        "instructions": before + "## Output" + after,
        "problem": json.loads((spec.workspace_dir / "data/problem.json").read_text()),
    }


def unfence(text):
    match = re.fullmatch(r"```(?:python|py|json)?\s*\n(.*?)\n```", text.strip(), re.DOTALL)
    return match[1] if match else text.strip()


def execute(spec, source):
    env = DockerEnvironment(spec.workspace_dir)
    try:
        env.setup()
        env.write_file("candidate.py", source + "\n" + DRIVER)
        result = env.execute_command("python3 candidate.py", timeout=12)
        if result["returncode"] != 0:
            return "", result["stderr"][-600:]
        return result["stdout"], ""
    finally:
        env.teardown()


def propose(model, spec, state, folder):
    messages = [{"role": "system", "content": PROGRAM}, {"role": "user", "content": json.dumps(state)}]
    # Save an allowance for a direct answer if neither program yields a usable candidate.
    for i in range(3):
        direct = i == 2
        if direct:
            messages = [
                {"role": "system", "content": DIRECT},
                {"role": "user", "content": json.dumps(state)},
            ]
        limit = min(1024, model.remaining) if direct else min(4096, model.remaining - 1024)
        if limit <= 0:
            continue
        response = model.generate(messages, limit)
        error = response.generation_error
        source = unfence(response.text)
        (folder / f"attempt-{i + 1}.txt").write_text(source)
        if not error:
            raw, error = (source, "") if direct else execute(spec, source)
            try:
                candidate = json.loads(raw)
            except (ValueError, RecursionError):
                candidate = None
            if complete(spec.task_id, candidate):
                return candidate, "direct" if direct else "program"
        feedback = (
            error
            or "Expected a JSON object with nonempty arrays and integer IDs in the requested fields."
        )
        (folder / f"error-{i + 1}.txt").write_text(feedback)
        messages.extend(
            [
                {"role": "assistant", "content": source or "(truncated)"},
                {
                    "role": "user",
                    "content": f"No usable answer. {feedback}\nReturn a shorter corrected solve(p).",
                },
            ]
        )
    return None, "missing"


def label(spec, candidate):
    # Never verify in the program's mutable workspace.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dump(root / "output.json", candidate)
        result = ScriptVerifier().verify(root, spec)
    if result.get("error") or type(result.get("passed")) is not bool:
        raise SandboxError("Invalid verifier result. Collection stopped.")
    return result


def collect(output, model, seed, count, profile):
    if not docker_image():
        raise SandboxError("Calibration requires Docker.")
    output.mkdir(parents=True, exist_ok=False)
    generate_batch(output / "inputs", seed, count, profile)
    profiles = PROFILES if profile == "both" else [profile]
    plan = [(s, p, t) for s in range(seed, seed + count) for p in profiles for t in TASKS]
    report = {
        "complete": False,
        "model": model.model,
        "coding_budget": model.coding_budget,
        "plan": plan,
        "rows": [],
    }
    dump(output / "report.json", report)
    preflight = DockerEnvironment(output / "inputs" / f"{profiles[0]}-{seed}" / TASKS[0] / "workspace")
    try:
        preflight.setup()
        preflight.preflight()
    finally:
        preflight.teardown()
    for number, (s, p, t) in enumerate(plan, 1):
        spec = load_task(output / "inputs" / f"{p}-{s}" / t)
        folder = output / "attempts" / str(number)
        folder.mkdir(parents=True)
        model.calls.clear()
        state = public_input(spec)
        candidate, mode = propose(model, spec, state, folder)
        row = {
            "seed": s,
            "profile": p,
            "task": t,
            "mode": mode,
            "passed": None,
            "probability": None,
            "local_calls": list(model.calls),
        }
        if candidate is not None:
            state["candidate"] = candidate
            row["sha256"] = digest(state)
            dump(folder / "state.json", state)
            forecast = model.forecast(
                [
                    {
                        "role": "system",
                        "content": QUESTION + " Return only a decimal probability of pass from 0 to 1.",
                    },
                    {"role": "user", "content": json.dumps(state, sort_keys=True)},
                ]
            )
            row["probability"] = parse_probability(forecast.text)
            row["local_calls"] = list(model.calls)
            dump(folder / "forecast.json", {"sha256": row["sha256"], "probability": row["probability"]})
            result = label(spec, candidate)
            dump(folder / "verifier.json", result)
            row["passed"] = result["passed"]
        report["rows"].append(row)
        report["summary"] = summarize(report["rows"])
        report["complete"] = number == len(plan)
        dump(output / "report.json", report)
        click.echo(
            f"{number}/{len(plan)} {s} {p} {t} {mode} pass={row['passed']} p={row['probability']}"
        )
    return report


@click.command("calibration-collect")
@click.option("--output-dir", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--local-model", required=True)
@click.option("--local-port", type=click.IntRange(1, 65535), default=8080)
@click.option("--coding-budget", type=click.IntRange(min=2048), default=8192, show_default=True)
@click.option("--seed", type=click.IntRange(min=0), default=4100, show_default=True)
@click.option("--count", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--profile", type=click.Choice([*PROFILES, "both"]), default="both", show_default=True)
def calibration_collect(output_dir, local_model, local_port, coding_budget, seed, count, profile):
    """Collect blinded local forecasts and Docker verifier labels. No provider calls."""
    try:
        model = LocalGenerator(local_model, local_port, coding_budget=coding_budget)
        report = collect(output_dir, model, seed, count, profile)
    except (OSError, ValueError, DecisionError, SandboxError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report["summary"], indent=2))
