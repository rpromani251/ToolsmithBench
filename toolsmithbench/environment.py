"""Sandbox environment for agent task execution."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Environment(ABC):
    @abstractmethod
    def setup(self) -> Path:
        """Initialize workspace and return its root path."""

    @abstractmethod
    def execute_command(self, command: str, timeout: int = 60) -> dict[str, Any]:
        """Run a shell command inside the workspace."""

    @abstractmethod
    def read_file(self, path: str) -> dict[str, Any]:
        """Read a file from the workspace."""

    @abstractmethod
    def write_file(self, path: str, content: str) -> dict[str, Any]:
        """Write a file to the workspace."""

    @abstractmethod
    def teardown(self) -> None:
        """Clean up workspace."""


class DirectoryEnvironment(Environment):
    """Copies task workspace to a tempdir; agent operates in isolation."""

    def __init__(self, workspace_src: Path):
        self._workspace_src = workspace_src
        self._workspace: Path | None = None
        self._tmpdir: tempfile.TemporaryDirectory | None = None

    @property
    def workspace(self) -> Path:
        if self._workspace is None:
            raise RuntimeError("Environment not set up — call setup() first")
        return self._workspace

    def setup(self) -> Path:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="toolsmith_")
        self._workspace = Path(self._tmpdir.name) / "workspace"
        shutil.copytree(self._workspace_src, self._workspace)
        return self._workspace

    def _resolve_safe(self, path: str) -> Path:
        resolved = (self.workspace / path).resolve()
        if not str(resolved).startswith(str(self.workspace.resolve())):
            raise ValueError(f"Path traversal blocked: {path}")
        return resolved

    def execute_command(self, command: str, timeout: int = 60) -> dict[str, Any]:
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return {
                "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
                "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {
                "stdout": "",
                "stderr": f"Command timed out after {timeout}s",
                "returncode": -1,
            }

    def read_file(self, path: str) -> dict[str, Any]:
        try:
            resolved = self._resolve_safe(path)
            content = resolved.read_text()
            if len(content) > 50_000:
                content = content[:50_000] + "\n... [truncated at 50000 chars]"
            return {"content": content, "path": path}
        except FileNotFoundError:
            return {"error": f"File not found: {path}"}
        except ValueError as e:
            return {"error": str(e)}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        try:
            resolved = self._resolve_safe(path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content)
            return {"written": path, "bytes": len(content)}
        except ValueError as e:
            return {"error": str(e)}

    def teardown(self) -> None:
        if self._tmpdir:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self._workspace = None
