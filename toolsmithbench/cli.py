"""CLI entry point for ToolsmithBench."""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal
from functools import wraps
from pathlib import Path

import click
from rich.console import Console

from .environment import SandboxError
from .library import ToolLibrary
from .registry import load_all_tasks, load_task
from .reporting import ablation_table, generate_report, load_results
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
    @click.option("--allow-paid", is_flag=True, help="Request interactive permission to spend.")
    @click.option("--max-cost", help="Total USD limit for this command. Requires a capped key.")
    @click.option("--max-requests", type=click.IntRange(min=1), help="Total model request limit.")
    @wraps(command)
    def guarded(*args, allow_paid, max_cost, max_requests, **kwargs):
        budget = None
        try:
            budget = _approve(kwargs["model"], allow_paid, max_cost, max_requests)
            return command(*args, **kwargs, budget=budget)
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


@cli.command()
@click.option("--task", required=True, help="Task ID (e.g. t01_dimacs_parser)")
@click.option("--model", required=True, help="OpenRouter model (openrouter/vendor/model)")
@click.option("--no-library", is_flag=True, help="Disable persistent tool library")
@click.option("--output-dir", type=click.Path(), default=None, help="Output directory")
@click.option("--no-confidence", is_flag=True, help="Skip CaliBench confidence checkpoints")
@spending_options
def run(task: str, model: str, no_library: bool, output_dir: str | None, no_confidence: bool, budget: ApprovedRun):
    """Run a single task."""
    out = Path(output_dir) if output_dir else RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    task_dir = TASKS_DIR / task
    if not task_dir.exists():
        console.print(f"[red]Task not found: {task}[/red]")
        sys.exit(1)

    task_spec = load_task(task_dir)
    library = _make_library(out, no_library)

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
def run_all(model: str, no_library: bool, output_dir: str | None, tasks: str | None, no_confidence: bool, budget: ApprovedRun):
    """Run all tasks (or a subset)."""
    out = Path(output_dir) if output_dir else RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    all_tasks = load_all_tasks(TASKS_DIR)
    if tasks:
        task_ids = [t.strip() for t in tasks.split(",")]
        all_tasks = [t for t in all_tasks if t.task_id in task_ids]

    if not all_tasks:
        console.print("[red]No tasks found.[/red]")
        sys.exit(1)

    library = _make_library(out, no_library)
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
                "task_id": task_spec.task_id,
                "model": model,
                "invalid": True,
                "error": str(e),
            })

    # Save aggregate
    agg_path = out / "aggregate_scores.json"
    agg_path.write_text(json.dumps(all_scores, indent=2))
    console.print(f"\n[green]Results saved to {out}[/green]")


@cli.command("run-sequence")
@click.option("--tasks", required=True, help="Comma-separated task IDs in order")
@click.option("--model", required=True, help="OpenRouter model (openrouter/vendor/model)")
@click.option("--no-library", is_flag=True, help="Disable persistent tool library (ablation)")
@click.option("--output-dir", type=click.Path(), default=None)
@click.option("--no-confidence", is_flag=True, help="Skip CaliBench confidence checkpoints")
@spending_options
def run_sequence(tasks: str, model: str, no_library: bool, output_dir: str | None, no_confidence: bool, budget: ApprovedRun):
    """Run tasks serially with an optional persistent library."""
    out = Path(output_dir) if output_dir else RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    task_ids = [t.strip() for t in tasks.split(",")]
    library = _make_library(out, no_library)

    all_scores = _run_sequence_serial(task_ids, model, library, out, no_confidence, budget)

    # Save sequence results
    seq_path = out / "sequence_scores.json"
    seq_path.write_text(json.dumps(all_scores, indent=2))
    console.print(f"\n[green]Sequence results saved to {out}[/green]")


def _run_sequence_serial(
    task_ids: list[str], model: str, library: ToolLibrary | None, out: Path, no_confidence: bool,
    budget: ApprovedRun,
) -> list[dict]:
    """Run tasks sequentially — library persists across episodes."""
    all_scores = []
    for i, tid in enumerate(task_ids, 1):
        task_dir = TASKS_DIR / tid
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
    return all_scores


@cli.command()
@click.option("--results-dir", type=click.Path(), default=None)
@click.option("--lib-on-dir", type=click.Path(), default=None, help="Results dir for library ON")
@click.option("--lib-off-dir", type=click.Path(), default=None, help="Results dir for library OFF")
def report(results_dir: str | None, lib_on_dir: str | None, lib_off_dir: str | None):
    """Generate markdown report from results."""
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    report_text = generate_report(rdir)

    if lib_on_dir and lib_off_dir:
        on_results = load_results(Path(lib_on_dir))
        off_results = load_results(Path(lib_off_dir))
        # Filter to sequence tasks only
        seq_ids = {"t05_seq_connected_region", "t06_seq_inspection_path", "t07_seq_warehouse_layout"}
        on_seq = [r for r in on_results if r.get("task_id") in seq_ids]
        off_seq = [r for r in off_results if r.get("task_id") in seq_ids]
        report_text += ablation_table(on_seq, off_seq)

    report_path = rdir / "reports" / "comparison.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text)
    console.print(report_text)
    console.print(f"\n[green]Report saved to {report_path}[/green]")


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
    passed = scores.get("passed", False)
    status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
    console.print(f"  Result: {status}")
    console.print(f"  Outcome: {scores.get('calibration_category', '?')}")
    console.print(f"  Steps: {scores.get('steps', '?')} | Tokens: {scores.get('total_tokens', '?')}")
    console.print(f"  Tools authored: {scores.get('tools_authored', 0)} | reused: {scores.get('tools_reused', 0)} | inspired: {scores.get('tools_inspired', 0)}")



if __name__ == "__main__":
    cli()
