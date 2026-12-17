"""Replay a frozen public state with the existing guarded binary decision adapter."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import click

from .calibration import (
    OPTIONS,
    QUESTION,
    complete,
    digest,
    dump,
    metrics,
    public_input,
)
from .drex import MODEL, DecisionError, NaceSession
from .instances import PROFILES, TASKS, evaluate_solution, verify_batch
from .registry import load_task


def read(path):
    return json.loads(path.read_text())


def frozen(dataset):
    report = read(dataset / "report.json")
    if not report["complete"] or not report["rows"]:
        raise ValueError("Incomplete collection")
    total = verify_batch(dataset / "inputs")
    sequences = set(read(dataset / "inputs/manifest.json")["sequences"])
    if total != len(report["rows"]):
        raise ValueError("Expected one observation per generated problem")
    seen = set()
    records = []
    for n, (key, row) in enumerate(zip(report["plan"], report["rows"], strict=True), 1):
        s, p, t = key
        if (
            type(s) is not int
            or p not in PROFILES
            or f"{p}-{s}" not in sequences
            or t not in TASKS
            or key != [row["seed"], row["profile"], row["task"]]
            or tuple(key) in seen
        ):
            raise ValueError("Invalid or duplicate observation")
        seen.add(tuple(key))
        folder = dataset / "attempts" / str(n)
        if row["passed"] is None:
            if row["mode"] != "missing" or (folder / "state.json").exists():
                raise ValueError("Unexpected missing observation")
            continue
        spec = load_task(dataset / "inputs" / f"{p}-{s}" / t)
        state = read(folder / "state.json")
        candidate = state["candidate"]
        # Reconstruct the allowed payload from verified templates, never send a report row.
        public = {**public_input(spec), "candidate": candidate}
        sha = digest(public)
        if (
            not complete(t, candidate)
            or digest(state) != sha
            or row["sha256"] != sha
            or read(folder / "forecast.json") != {"sha256": sha, "probability": row["probability"]}
            or read(folder / "verifier.json")["passed"] is not row["passed"]
            or evaluate_solution(t, public["problem"], candidate)["passed"] is not row["passed"]
        ):
            raise ValueError("Frozen submission or label mismatch")
        if row["probability"] is not None:
            metrics([(row["probability"], row["passed"])])
        records.append((public, row))
    if not records or len({row["sha256"] for _, row in records}) != len(records):
        raise ValueError("Empty or duplicate calibration data")
    return records


def task_baseline(rows):
    """How well can a forecaster do without even looking at the candidate?"""
    pairs = []
    for row in rows:
        train = [
            other["passed"]
            for other in rows
            if other["task"] == row["task"] and other["seed"] != row["seed"]
        ]
        if train:
            pairs.append((sum(train) / len(train), row["passed"]))
    return metrics(pairs)


def replay(records, path, live, requests, limit):
    signature = digest(
        [QUESTION, OPTIONS, [[r["sha256"], r["passed"], r["probability"]] for _, r in records]]
    )
    model = MODEL if live else "simulated"
    report = {"model": model, "dataset": signature, "complete": False, "attempts": 0, "predictions": []}
    if path.exists():
        report = read(path)
        if (
            not live
            or report["model"] != model
            or report["dataset"] != signature
            or report["complete"]
            or report["attempts"] != len(report["predictions"])
        ):
            raise ValueError(
                "Wrong, finished or interrupted replay. Check usage before any further calls."
            )
        if len(report["predictions"]) >= len(records):
            raise ValueError("Incomplete replay checkpoint. Check usage before restarting.")
        for i, entry in enumerate(report["predictions"]):
            metrics([(entry["probabilities"]["pass"], records[i][1]["passed"])])
            if entry["sha256"] != records[i][1]["sha256"]:
                raise ValueError("Out-of-order predictions")
    predictions = report["predictions"]
    start = len(predictions)
    if start >= len(records) or (live and requests > len(records) - start):
        raise ValueError("Request count exceeds remaining candidates")
    session = NaceSession(requests, limit) if live else None
    if not path.exists():
        path.touch(exist_ok=False)
    for state, row in records[start : start + requests if live else None]:
        if session is not None:
            # A failed call might still be billable. Persist the attempt before sending.
            report["attempts"] += 1
            dump(path, report)
            result = session.decide(state, OPTIONS, instructions=QUESTION)
        else:
            result = {"probabilities": {"pass": 0.5, "fail": 0.5}, "estimated_usd": "0"}
        predictions.append({"sha256": row["sha256"], **result})
        dump(path, report)
    report["complete"] = len(predictions) == len(records)
    report["estimated_usd"] = str(sum(Decimal(x["estimated_usd"]) for x in predictions))
    if report["complete"]:
        pairs = [
            (entry["probabilities"]["pass"], row["passed"], row["probability"])
            for entry, (_, row) in zip(predictions, records, strict=True)
        ]
        report["metrics"] = metrics([(p, y) for p, y, _ in pairs])
        report["held_out_task_rate"] = task_baseline([row for _, row in records])
        report["by_task"] = {
            task: metrics(
                [
                    (p, y)
                    for (p, y, _), (_, row) in zip(pairs, records, strict=True)
                    if row["task"] == task
                ]
            )
            for task in TASKS
        }
        report["matched_local"] = metrics([(q, y) for _, y, q in pairs if q is not None])
        report["matched_selector"] = metrics([(p, y) for p, y, q in pairs if q is not None])
    dump(path, report)
    return report


@click.command("calibration-replay")
@click.option("--dataset", type=click.Path(path_type=Path, file_okay=False, exists=True), required=True)
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--allow-nace", is_flag=True, help="Request interactive approval for one batch only.")
@click.option("--max-requests", type=click.IntRange(1, 3))
@click.option("--max-cost", help="Estimated USD cap on this batch.")
def calibration_replay(dataset, output, allow_nace, max_requests, max_cost):
    """Check the frozen dataset and score a simulated 50% forecast by default."""
    if allow_nace and (max_requests is None or max_cost is None):
        raise click.UsageError("Nace requires explicit request and dollar limits.")
    if not allow_nace and (max_requests is not None or max_cost is not None):
        raise click.UsageError("Limits require --allow-nace.")
    try:
        limit = Decimal(max_cost) if allow_nace else None
        records = frozen(dataset)
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = output.with_name(output.name + ".lock")
        lock.mkdir()
        try:
            result = replay(records, output, allow_nace, max_requests, limit)
        finally:
            lock.rmdir()
    except (InvalidOperation, KeyError, ValueError, TypeError, OSError, DecisionError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"{result['model']} · {len(result['predictions'])}/{len(records)} forecasts · estimated USD {result['estimated_usd']}"
    )
