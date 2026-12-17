"""CLI entry point for ToolsmithBench."""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal, InvalidOperation
from functools import wraps
from pathlib import Path

import click
from rich.console import Console

from .calibration import calibration_collect
from .calibration_replay import calibration_replay
from .comparison import compare_strategies
from .environment import SandboxError
from .instances import PROFILES, TASKS, generate_batch, verify_batch, verify_sequence
from .library import ToolLibrary
from .registry import load_all_tasks, load_task
from .reporting import ablation_table, generate_report, instance_statistics, load_results
from .runner import run_task
from .spending import ApprovedRun, SpendingError

console = Console()

TASKS_DIR = Path(__file__).parent.parent / "tasks"
RESULTS_DIR = Path(__file__).parent.parent / "results"
SEED_LIBRARY_DIR = Path(__file__).parent.parent / "seed_library"


def _approve(model: str, allow_paid: bool, max_cost: str | None, max_requests: int | None) -> ApprovedRun:
    if not allow_paid or not max_requests or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,6})?", max_cost or ""):
        raise click.UsageError("Live calls require --allow-paid, --max-cost USD and --max-requests N.")
    amount = Decimal(max_cost)
    if amount <= 0:
        raise click.UsageError("--max-cost must be positive.")
    return ApprovedRun(model, amount, max_requests)


def spending_options(command):
    """All tasks and checkpoints in one CLI invocation share a single approval."""
    @click.option("--instance-dir", type=click.Path(path_type=Path, exists=True, file_okay=False),
                  help="One generated sequence directory, e.g. instances/standard-2026.")
    @click.option("--allow-paid", is_flag=True, help="Request interactive permission to spend.")
    @click.option("--max-cost", help="Total USD limit for this command. Requires a capped key.")
    @click.option("--max-requests", type=click.IntRange(min=1), help="Total model request limit.")
    @wraps(command)
    def guarded(*args, instance_dir, allow_paid, max_cost, max_requests, **kwargs):
        budget = None
        try:
            if instance_dir:
                try:
                    verify_sequence(instance_dir)
                except (OSError, ValueError) as exc:
                    raise click.ClickException(str(exc)) from exc
                ids = kwargs.get("task") or kwargs.get("tasks")
                requested = [t.strip() for t in ids.split(",")] if ids else TASKS
                if len(requested) != len(set(requested)):
                    raise click.UsageError("Use each generated task only once per sequence.")
                if any(t not in TASKS for t in requested):
                    raise click.UsageError("Generated sequences contain only t05, t06 and t07.")
            budget = _approve(kwargs["model"], allow_paid, max_cost, max_requests)
            return command(*args, **kwargs, budget=budget, tasks_dir=instance_dir or TASKS_DIR)
        except (SpendingError, SandboxError) as exc:
            raise click.ClickException(str(exc)) from exc
        finally:
            if budget is not None:
                click.echo(f"Model attempts: {budget.requests}. Confirmed spend: ${budget.spent}.")
                if budget.unconfirmed:
                    click.echo("An attempt has unknown cost. Check OpenRouter billing before retrying.")

    return guarded


@click.group()
def cli():
    """ToolsmithBench: Evaluate LLM agents as tool authors."""


cli.add_command(compare_strategies)
cli.add_command(calibration_collect)
cli.add_command(calibration_replay)


@cli.command("drex-pilot")
@click.option("--seed", type=click.IntRange(min=0), default=2026, show_default=True)
@click.option("--profile", type=click.Choice(PROFILES), default="standard", show_default=True)
@click.option("--horizon", type=click.IntRange(1, 3), default=3, show_default=True)
@click.option("--library", type=click.Choice(["empty", "grid8", "generic"]), default="grid8", show_default=True)
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--allow-nace", is_flag=True, help="Request interactive approval for direct Nace decisions.")
@click.option("--max-requests", type=click.IntRange(1, 3), help="Must equal the horizon.")
@click.option("--max-cost", help="USD limit checked against estimated maximum at published rates.")
def drex_pilot(seed, profile, horizon, library, output, allow_nace, max_requests, max_cost):
    """Compare tool strategies on connectivity checks. Scripted and offline by default."""
    from . import pilot
    from .drex import DecisionError, NaceSession

    if allow_nace:
        if max_requests != horizon or max_cost is None:
            raise click.UsageError("Supply --max-requests equal to --horizon and --max-cost USD.")
        try:
            limit = Decimal(max_cost)
        except InvalidOperation as exc:
            raise click.UsageError("Invalid --max-cost.") from exc
    elif max_requests is not None or max_cost is not None:
        raise click.UsageError("Nace limits require --allow-nace.")
    if output.exists():
        raise click.UsageError("Choose a new output file.")
    try:
        cases = pilot.prepare(seed, profile, horizon)
        output.parent.mkdir(parents=True, exist_ok=True)
        session = NaceSession(max_requests, limit) if allow_nace else None
        with output.open("x") as f:
            report = pilot.run(cases, library, session)
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError, DecisionError) as exc:
        raise click.ClickException(str(exc)) from exc
    if report.get("invalid"):
        raise click.ClickException(
            f"Nace decision failed on attempt {report['attempts']}. Saved incomplete report to {output}. "
            "Check Nace usage before retrying."
        )
    click.echo(f"{report['source']} | {report['selected']['passed']}/{horizon} connectivity tasks "
               f"| {report['selected']['source_bytes']} source bytes | estimated ${report['estimated_usd']}")
    click.echo(f"Saved {output}")


@cli.command("generate-instances")
@click.option("--seed", type=click.IntRange(min=0), default=2026, show_default=True)
@click.option("--n-instances", type=click.IntRange(min=1), default=15, show_default=True,
              help="Number of three-task sequences per profile.")
@click.option("--difficulty", type=click.Choice([*PROFILES, "both"]), default="both", show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default="instances", show_default=True)
def generate_instances(seed, n_instances, difficulty, output_dir):
    """Generate and verify offline. Refuse to overwrite an existing directory."""
    try:
        count = generate_batch(output_dir, seed, n_instances, difficulty)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Generated and verified {count} task instances in {output_dir}.")


@cli.command("verify-instances")
@click.option("--input-dir", type=click.Path(path_type=Path, exists=True), default="instances")
def verify_instances(input_dir):
    """Reproduce the batch and check solvability with PySAT and the original oracles."""
    try:
        count = verify_batch(input_dir)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Verified {count} task instances.")


def _output_paths(output_dir: str | None, tasks_dir: Path) -> tuple[Path, Path]:
    """Reserve a fresh library and scores directory per generated sequence."""
    out = Path(output_dir) if output_dir else RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    if tasks_dir == TASKS_DIR:
        return out, out
    state = out / tasks_dir.name
    try:
        state.mkdir()
    except FileExistsError as exc:
        raise click.UsageError(f"{state} already exists. Use a fresh --output-dir.") from exc
    return out, state


@cli.command()
@click.option("--task", required=True, help="Task ID (e.g. t01_dimacs_parser)")
@click.option("--model", required=True, help="OpenRouter model (openrouter/vendor/model)")
@click.option("--no-library", is_flag=True, help="Disable persistent tool library")
@click.option("--output-dir", type=click.Path(), default=None, help="Output directory")
@click.option("--no-confidence", is_flag=True, help="Skip CaliBench confidence checkpoints")
@spending_options
def run(
    task: str, model: str, no_library: bool, output_dir: str | None,
    no_confidence: bool, budget: ApprovedRun, tasks_dir: Path,
):
    """Run a single task."""
    out, state = _output_paths(output_dir, tasks_dir)

    task_dir = tasks_dir / task
    if not task_dir.exists():
        console.print(f"[red]Task not found: {task}[/red]")
        sys.exit(1)

    task_spec = load_task(task_dir)
    library = _make_library(state, no_library)

    console.print(f"[bold]Running {task_spec.task_id}[/bold] on {model}")
    scores = run_task(task_spec, model, library, out, enable_confidence=not no_confidence, budget=budget)
    _print_scores(scores)


@cli.command("run-all")
@click.option("--model", required=True, help="OpenRouter model (openrouter/vendor/model)")
@click.option("--no-library", is_flag=True, help="Disable persistent tool library")
@click.option("--output-dir", type=click.Path(), default=None)
@click.option("--tasks", default=None, help="Comma-separated task IDs to run (default: all)")
@click.option("--no-confidence", is_flag=True, help="Skip CaliBench confidence checkpoints")
@spending_options
def run_all(
    model: str, no_library: bool, output_dir: str | None, tasks: str | None,
    no_confidence: bool, budget: ApprovedRun, tasks_dir: Path,
):
    """Run all tasks (or a subset)."""
    out, state = _output_paths(output_dir, tasks_dir)

    all_tasks = load_all_tasks(tasks_dir)
    if tasks:
        task_ids = [t.strip() for t in tasks.split(",")]
        all_tasks = [t for t in all_tasks if t.task_id in task_ids]

    if not all_tasks:
        console.print("[red]No tasks found.[/red]")
        sys.exit(1)

    library = _make_library(state, no_library)
    all_scores = []

    for i, task_spec in enumerate(all_tasks, 1):
        console.print(f"\n[bold]({i}/{len(all_tasks)}) {task_spec.task_id}[/bold] on {model}")
        try:
            scores = run_task(task_spec, model, library, out, enable_confidence=not no_confidence, budget=budget)
            all_scores.append(scores)
            _print_scores(scores)
        except (SpendingError, SandboxError):
            raise
        except Exception as e:
            console.print(f"[red]Error on {task_spec.task_id}: {e}[/red]")
            all_scores.append({
                "instance_id": task_spec.instance_id,
                "difficulty": task_spec.difficulty,
                "task_id": task_spec.task_id,
                "model": model,
                "invalid": True,
                "error": str(e),
            })

    # Save aggregate
    agg_path = state / "aggregate_scores.json"
    agg_path.write_text(json.dumps(all_scores, indent=2))
    console.print(f"\n[green]Results saved to {out}[/green]")


@cli.command("run-sequence")
@click.option("--tasks", required=True, help="Comma-separated task IDs in order")
@click.option("--model", required=True, help="OpenRouter model (openrouter/vendor/model)")
@click.option("--no-library", is_flag=True, help="Disable persistent tool library (ablation)")
@click.option("--output-dir", type=click.Path(), default=None)
@click.option("--no-confidence", is_flag=True, help="Skip CaliBench confidence checkpoints")
@spending_options
def run_sequence(
    tasks: str, model: str, no_library: bool, output_dir: str | None,
    no_confidence: bool, budget: ApprovedRun, tasks_dir: Path,
):
    """Run tasks serially with an optional persistent library."""
    out, state = _output_paths(output_dir, tasks_dir)

    task_ids = [t.strip() for t in tasks.split(",")]
    library = _make_library(state, no_library)

    all_scores = _run_sequence_serial(task_ids, model, library, out, no_confidence, budget, tasks_dir)

    # Save sequence results
    seq_path = state / "sequence_scores.json"
    seq_path.write_text(json.dumps(all_scores, indent=2))
    console.print(f"\n[green]Sequence results saved to {out}[/green]")


def _run_sequence_serial(
    task_ids: list[str], model: str, library: ToolLibrary | None, out: Path, no_confidence: bool,
    budget: ApprovedRun, tasks_dir: Path,
) -> list[dict]:
    """Run tasks sequentially — library persists across episodes."""
    all_scores = []
    for i, tid in enumerate(task_ids, 1):
        task_dir = tasks_dir / tid
        if not task_dir.exists():
            console.print(f"[red]Task not found: {tid}[/red]")
            continue

        task_spec = load_task(task_dir)

        console.print(f"\n[bold]Sequence ({i}/{len(task_ids)}) {task_spec.task_id}[/bold] on {model}")
        console.print(f"  Library tools: {library.tool_count() if library else 0}")

        try:
            scores = run_task(task_spec, model, library, out, enable_confidence=not no_confidence, budget=budget)
            all_scores.append(scores)
            _print_scores(scores)
        except (SpendingError, SandboxError):
            raise
        except Exception as e:
            console.print(f"[red]Error on {task_spec.task_id}: {e}[/red]")
            all_scores.append({
                "instance_id": task_spec.instance_id, "difficulty": task_spec.difficulty,
                "task_id": tid, "model": model, "invalid": True, "error": str(e),
            })
    return all_scores


@cli.command()
@click.option("--results-dir", type=click.Path(), default=None)
@click.option("--lib-on-dir", type=click.Path(), default=None, help="Results dir for library ON")
@click.option("--lib-off-dir", type=click.Path(), default=None, help="Results dir for library OFF")
@click.option("--scores", type=click.Path(path_type=Path, exists=True, dir_okay=False),
              multiple=True, help="Read one or more JSON arrays of instance scores instead of traces.")
def report(results_dir, lib_on_dir, lib_off_dir, scores):
    """Write offline Markdown and per-instance summary statistics."""
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    if bool(lib_on_dir) != bool(lib_off_dir) or (scores and lib_on_dir):
        raise click.UsageError("Choose score files or provide both library condition directories.")
    legacy_comparison = ""
    try:
        if scores:
            rows = []
            for source in scores:
                data = json.loads(source.read_text())
                if not isinstance(data, list):
                    raise ValueError(f"Expected a JSON array in {source}")
                rows.extend(data)
            if any(not isinstance(r, dict) or (not r.get("instance_id") and not r.get("invalid"))
                   for r in rows):
                raise ValueError("Score files require instance IDs")
        elif lib_on_dir:
            on, off = load_results(Path(lib_on_dir)), load_results(Path(lib_off_dir))
            rows = [r for r in on + off if r.get("instance_id")]
            legacy_comparison = ablation_table(
                [r for r in on if r["task_id"] in TASKS and not r.get("instance_id")],
                [r for r in off if r["task_id"] in TASKS and not r.get("instance_id")],
            )
            if not rows:
                rows = load_results(rdir)
        else:
            rows = load_results(rdir)
        stats = instance_statistics(rows)
        text = generate_report(rdir, results=rows) + legacy_comparison
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    report_path = rdir / "reports" / "comparison.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    report_path.with_name("statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    console.print(text, markup=False)
    console.print(f"[green]Report saved to {report_path}[/green]")


def _make_library(output_dir: Path, disabled: bool) -> ToolLibrary | None:
    if disabled:
        return None
    lib_dir = output_dir / "library"
    library = ToolLibrary(lib_dir)
    if SEED_LIBRARY_DIR.exists():
        _load_seed_library(library)
    return library


def _load_seed_library(library: ToolLibrary) -> None:
    """Load pre-seeded tools if library is empty."""
    if library.tool_count() > 0:
        return
    for tool_dir in sorted(SEED_LIBRARY_DIR.iterdir()):
        if not tool_dir.is_dir():
            continue
        meta_path = tool_dir / "metadata.json"
        tool_path = tool_dir / "tool.py"
        if meta_path.exists() and tool_path.exists():
            meta = json.loads(meta_path.read_text())
            code = tool_path.read_text()
            test_path = tool_dir / "test_tool.py"
            test_code = test_path.read_text() if test_path.exists() else None
            library.register(
                name=meta["name"],
                code=code,
                description=meta["description"],
                tags=meta.get("tags", []),
                test_code=test_code,
                created_by_task="seed",
            )


def _print_scores(scores: dict) -> None:
    if scores.get("invalid"):
        console.print("  Result: INVALID (see trace)")
        return
    passed = scores.get("passed", False)
    status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
    console.print(f"  Result: {status}")
    console.print(f"  Outcome: {scores.get('calibration_category', '?')}")
    console.print(f"  Steps: {scores.get('steps', '?')} | Tokens: {scores.get('total_tokens', '?')}")
    console.print(f"  Tools authored: {scores.get('tools_authored', 0)} | reused: {scores.get('tools_reused', 0)} | inspired: {scores.get('tools_inspired', 0)}")



if __name__ == "__main__":
    cli()
