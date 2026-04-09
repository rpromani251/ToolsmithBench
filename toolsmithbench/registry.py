"""Task registry — loads and filters task specs from the tasks/ directory."""

from __future__ import annotations

from pathlib import Path

import yaml

from .schema import TaskFamily, TaskSpec


def load_task(task_dir: Path) -> TaskSpec:
    yaml_path = task_dir / "task.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"No task.yaml in {task_dir}")
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    return TaskSpec.from_dict(data, task_dir)


def load_all_tasks(tasks_root: Path) -> list[TaskSpec]:
    tasks = []
    for task_dir in sorted(tasks_root.iterdir()):
        if task_dir.is_dir() and (task_dir / "task.yaml").exists():
            tasks.append(load_task(task_dir))
    return tasks


def filter_tasks(
    tasks: list[TaskSpec],
    family: TaskFamily | None = None,
    task_ids: list[str] | None = None,
) -> list[TaskSpec]:
    result = tasks
    if family:
        result = [t for t in result if t.family == family]
    if task_ids:
        result = [t for t in result if t.task_id in task_ids]
    return result


def get_sequence_tasks(tasks: list[TaskSpec], sequence_id: str) -> list[TaskSpec]:
    seq = [
        t for t in tasks
        if t.episode and t.episode.sequence_id == sequence_id
    ]
    return sorted(seq, key=lambda t: t.episode.episode_number)
