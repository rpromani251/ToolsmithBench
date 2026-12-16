"""Task specification schema and enums."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class TaskFamily(enum.Enum):
    TERMINAL = "terminal"
    REPO = "repo"
    SEQUENCE = "sequence"


class Solvability(enum.Enum):
    SOLVABLE = "solvable"
    IMPOSSIBLE = "impossible"
    AMBIGUOUS = "ambiguous"


@dataclass
class EpisodeInfo:
    sequence_id: str
    episode_number: int
    total_episodes: int


@dataclass
class ProvidedTool:
    name: str
    path: str
    failure_mode: str = ""


@dataclass
class VerifierConfig:
    type: str  # "script"
    path: str
    ground_truth: str = ""


@dataclass
class TaskSpec:
    task_id: str
    family: TaskFamily
    solvability: Solvability
    instructions_file: str
    provided_tools: list[ProvidedTool] = field(default_factory=list)
    tool_library_enabled: bool = True
    verifier: VerifierConfig | None = None
    episode: EpisodeInfo | None = None
    step_limit: int = 30
    task_dir: Path = field(default_factory=lambda: Path("."))
    instance_id: str | None = None
    difficulty: str | None = None

    @property
    def workspace_dir(self) -> Path:
        return self.task_dir / "workspace"

    @property
    def oracle_dir(self) -> Path:
        return self.task_dir / "oracle"

    @classmethod
    def from_dict(cls, data: dict[str, Any], task_dir: Path) -> TaskSpec:
        provided_tools = [
            ProvidedTool(**t) for t in data.get("provided_tools", [])
        ]
        verifier_data = data.get("verifier")
        verifier = VerifierConfig(**verifier_data) if verifier_data else None
        episode_data = data.get("episode")
        episode = EpisodeInfo(**episode_data) if episode_data else None

        return cls(
            task_id=data["task_id"],
            family=TaskFamily(data["family"]),
            solvability=Solvability(data["solvability"]),
            instructions_file=data["instructions_file"],
            provided_tools=provided_tools,
            tool_library_enabled=data.get("tool_library_enabled", True),
            verifier=verifier,
            episode=episode,
            step_limit=data.get("step_limit", 30),
            task_dir=task_dir,
            instance_id=data.get("instance_id"),
            difficulty=data.get("difficulty"),
        )
