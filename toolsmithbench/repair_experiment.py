"""Explicit stages for the paired Qwen/Drex study. Use a different root per study."""

from pathlib import Path

import click

from . import repair_study as study
from .environment import SandboxError, docker_image
from .repair_edits import run_diagnostics, run_edits
from .strategy import LocalGenerator


@click.command()
@click.argument(
    "step",
    type=click.Choice(
        ["prepare", "pairs", "predict", "reviews", "grade", "diagnose", "edits", "reverse"]
    ),
)
@click.option("--root", required=True, type=click.Path(path_type=Path, file_okay=False))
@click.option("--pilot", type=click.Path(path_type=Path, file_okay=False, exists=True))
@click.option("--local-model")
@click.option("--local-port", type=click.IntRange(1, 65535), default=8080)
@click.option(
    "--allow-nace",
    is_flag=True,
    help="Request interactive Nace batches. $1 cumulative estimate per root.",
)
def main(step, root, pilot, local_model, local_port, allow_nace):
    """Run one stage. Predict and diagnose have separate interactive billing approval."""
    if (step in ("predict", "diagnose")) != allow_nace:
        raise click.UsageError("Use --allow-nace only for predict or diagnose. Each requires it.")
    if step in ("prepare", "diagnose", "edits") and not pilot:
        raise click.UsageError(
            "This step requires --pilot pointing to the original calibration collection."
        )
    if step in ("reviews", "pairs", "edits", "reverse") and not local_model:
        raise click.UsageError("Supply --local-model with a local loopback server.")
    try:
        if step in ("prepare", "grade", "edits") and not docker_image():
            raise SandboxError("This step requires Docker.")
        if step == "prepare":
            study.prepare(pilot, root)
        elif step == "pairs":
            study.make_pairs(root, LocalGenerator(local_model, local_port, coding_budget=2304))
        elif step == "predict":
            study.run_predictions(root)
        elif step == "reviews":
            study.run_reviews(root, LocalGenerator(local_model, local_port))
        elif step == "grade":
            study.grade_all(root)
        elif step == "diagnose":
            run_diagnostics(root, pilot)
        elif step == "edits":
            run_edits(root, pilot, LocalGenerator(local_model, local_port, coding_budget=768))
        elif step == "reverse":
            study.check_position(root, LocalGenerator(local_model, local_port))
    except (study.DecisionError, SandboxError, ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
