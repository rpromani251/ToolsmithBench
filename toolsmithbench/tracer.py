"""Streaming trace logger — appends JSONL events to disk, not RAM."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceEvent:
    event_type: str
    data: dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }


class TraceLog:
    """Streaming JSONL trace writer.

    Events are appended to a file as they happen — no list accumulation in
    memory.  The reader reconstructs the full trace by reading lines.
    """

    def __init__(self, task_id: str, model: str, output_path: Path):
        self.task_id = task_id
        self.model = model
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._event_count = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._start_time = time.time()

        # Write header line
        self._write_event(TraceEvent(
            "trace_start",
            {"task_id": task_id, "model": model},
        ))

    def log(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        self._write_event(TraceEvent(event_type, data or {}))

    def log_tokens(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int = 0,
        latency_seconds: float = 0.0,
    ) -> None:
        self._total_prompt_tokens += prompt_tokens
        self._total_completion_tokens += completion_tokens
        self._write_event(TraceEvent("llm_call", {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "latency_seconds": latency_seconds,
        }))

    def finalize(self) -> dict[str, Any]:
        summary = {
            "task_id": self.task_id,
            "model": self.model,
            "event_count": self._event_count,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
            "wall_time_seconds": round(time.time() - self._start_time, 2),
        }
        self._write_event(TraceEvent("trace_end", summary))
        return summary

    def _write_event(self, event: TraceEvent) -> None:
        with open(self.output_path, "a") as f:
            f.write(json.dumps(event.to_dict()) + "\n")
        self._event_count += 1

    def events(self) -> list[dict[str, Any]]:
        """Read back all events written so far from the trace file."""
        return list(self.iter_events(self.output_path))

    @staticmethod
    def iter_events(path: Path):
        """Yield events one at a time without loading full file into RAM."""
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    @staticmethod
    def read_trace(path: Path) -> list[dict[str, Any]]:
        """Read all events into a list. Prefer iter_events for large files."""
        return list(TraceLog.iter_events(path))
