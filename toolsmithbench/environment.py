"""Sandbox environment for agent task execution."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class SandboxError(RuntimeError):
    """The configured sandbox could not run. Never fall back to host execution."""


def docker_image() -> str | None:
    image = os.environ.get("TOOLSMITH_DOCKER_IMAGE", "").strip()
    if image.startswith("-"):
        raise SandboxError("Invalid Docker image name")
    if not image and os.environ.get("TOOLSMITH_UNSAFE_LOCAL") == "1":
        return None
    return image or "toolsmith-local"


def run_process(
    argv: list[str], workspace: Path, timeout: int, *,
    image: str | None, oracle: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a shell, registration test or verifier with a private home."""
    if not image:
        env = {key: os.environ[key] for key in ("PATH", "LANG", "SYSTEMROOT") if key in os.environ}
        env.update(HOME=str(workspace), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        return subprocess.run(argv, cwd=workspace, env=env, check=False, capture_output=True,
                              text=True, timeout=timeout)

    name = f"toolsmith-{uuid.uuid4().hex}"
    cmd = [
        "docker", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
        "--tmpfs", "/tmp", "--user", f"{os.getuid()}:{os.getgid()}",
        "--mount", f"type=bind,src={workspace.resolve()},dst=/workspace",
        "--workdir", "/workspace", "--env", "HOME=/workspace",
        "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONNOUSERSITE=1",
    ]
    if oracle is not None:
        cmd.extend(["--mount", f"type=bind,src={oracle.resolve()},dst=/oracle,readonly"])
    try:
        result = subprocess.run([*cmd, image, *argv], check=False, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        raise SandboxError("Docker is required. Install Docker and build the sandbox image.") from exc
    except subprocess.TimeoutExpired:
        # Killing the Docker client alone can leave the container running.
        subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True, timeout=10)
        raise
    if result.returncode == 125:
        raise SandboxError(f"Docker failed to start: {result.stderr[:500]}")
    return result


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
    """Temporary workspace for trusted local commands. No OS-level isolation."""

    image: str | None = None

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
        if not resolved.is_relative_to(self.workspace.resolve()):
            raise ValueError(f"Path traversal blocked: {path}")
        return resolved

    def execute_command(self, command: str, timeout: int = 60) -> dict[str, Any]:
        try:
            result = run_process(
                ["/bin/sh", "-c", command], self.workspace, timeout, image=self.image,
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
            content = resolved.read_text(encoding="utf-8")
            if len(content) > 50_000:
                content = content[:50_000] + "\n... [truncated at 50000 chars]"
            return {"content": content, "path": path}
        except FileNotFoundError:
            return {"error": f"File not found: {path}"}
        except OSError as e:
            return {"error": f"Cannot read {path}: {e.strerror}"}
        except ValueError as e:
            return {"error": str(e)}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        try:
            resolved = self._resolve_safe(path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            written = resolved.write_bytes(content.encode("utf-8"))
            return {"written": path, "bytes": written}
        except OSError as e:
            return {"error": f"Cannot write {path}: {e.strerror}"}
        except ValueError as e:
            return {"error": str(e)}

    def teardown(self) -> None:
        if self._tmpdir:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self._workspace = None


class DockerEnvironment(DirectoryEnvironment):
    """Run each command in a fresh container sharing only the task workspace."""

    def __init__(self, workspace_src: Path):
        super().__init__(workspace_src)
        self.image = docker_image()
        if not self.image:
            raise SandboxError("Docker explicitly disabled")

    def preflight(self) -> None:
        """Check the image and workspace mount before starting any model work."""
        result = self.execute_command(
            'test -w /workspace && python3 -c "import pysat.solvers, pytest"',
            timeout=30,
        )
        if result["returncode"] != 0:
            raise SandboxError(f"Docker preflight failed: {result['stderr'][:500]}")
