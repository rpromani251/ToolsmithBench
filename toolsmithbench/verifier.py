"""Verifier interface — runs oracle scripts to judge agent output."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .environment import docker_image, run_process
from .schema import TaskSpec


class Verifier(ABC):
    @abstractmethod
    def verify(self, workspace: Path, task_spec: TaskSpec) -> dict[str, Any]:
        """Return {passed: bool, partial_credit: float, checks: [...]}."""


class ScriptVerifier(Verifier):
    """Runs oracle/verifier.py as a subprocess.

    The verifier script receives:
      --workspace <path>   agent's working directory
      --ground-truth <path>  path to ground_truth file (if configured)

    It must print a JSON object to stdout.
    """

    def verify(self, workspace: Path, task_spec: TaskSpec) -> dict[str, Any]:
        if not task_spec.verifier:
            return {"passed": False, "partial_credit": 0.0, "checks": [],
                    "error": "No verifier configured"}

        verifier_path = task_spec.oracle_dir / task_spec.verifier.path
        if not verifier_path.exists():
            return {"passed": False, "partial_credit": 0.0, "checks": [],
                    "error": f"Verifier not found: {verifier_path}"}

        image = docker_image()
        try:
            # Stage a private oracle only after the action loop has ended.
            with tempfile.TemporaryDirectory(prefix="toolsmith_verify_") as tmp:
                staged = Path(tmp) / "oracle"
                shutil.copytree(task_spec.oracle_dir, staged)
                oracle = Path("/oracle") if image else staged
                root = Path("/workspace") if image else workspace.resolve()
                cmd = ["python3", str(oracle / task_spec.verifier.path), "--workspace", str(root)]
                if task_spec.verifier.ground_truth:
                    cmd.extend(["--ground-truth", str(oracle / task_spec.verifier.ground_truth)])
                result = run_process(cmd, workspace, 120, image=image, oracle=staged)
            if result.returncode != 0:
                return {
                    "passed": False,
                    "partial_credit": 0.0,
                    "checks": [],
                    "error": f"Verifier exited {result.returncode}: {result.stderr[:500]}",
                }
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            return {"passed": False, "partial_credit": 0.0, "checks": [],
                    "error": "Verifier timed out"}
        except json.JSONDecodeError as e:
            return {"passed": False, "partial_credit": 0.0, "checks": [],
                    "error": f"Verifier output not valid JSON: {e}"}
