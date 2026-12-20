"""Persistent tool library with verification, versioning, and retrieval."""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .environment import docker_image, run_process


def _utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate_output(value: str | bytes | None, limit: int = 2000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value[-limit:]


@dataclass
class ToolEntry:
    name: str
    version: int
    content_hash: str
    description: str
    signature: str
    tags: list[str]
    depends_on: list[str]
    origin: str
    created_by_task: str
    created_at: str
    updated_at: str
    tested: bool
    verified: bool
    test_passed: bool
    verification_attempts: int
    abstraction_score: int | None
    abstraction_notes: str
    times_reused: int
    reused_in_tasks: list[str]
    version_history: list[dict[str, Any]]
    example_usage: str


@dataclass
class VerificationResult:
    passed: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
        }


@dataclass
class AbstractionAssessment:
    reusable: bool
    abstraction_score: int | None
    abstraction_notes: str
    suggestions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reusable": self.reusable,
            "abstraction_score": self.abstraction_score,
            "abstraction_notes": self.abstraction_notes,
            "suggestions": self.suggestions,
        }


class ToolLibrary:
    """Manifest-backed persistent tool library."""

    _NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

    def __init__(
        self,
        library_dir: Path,
        *,
        verification_timeout: int = 30,
        enable_embeddings: bool = True,
        trace_path: Path | None = None,
        abstraction_assessor: Callable[..., dict[str, Any]] | None = None,
    ):
        self.library_dir = library_dir
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self._tools_dir = self.library_dir / "tools"
        self._tools_dir.mkdir(exist_ok=True)
        self._manifest_path = self.library_dir / "manifest.json"
        self._embeddings_path = self.library_dir / "embeddings.npy"
        self._embedding_index_path = self.library_dir / "embedding_index.json"
        self._trace_path = trace_path or (self.library_dir / "library_trace.jsonl")
        self._verification_timeout = verification_timeout
        self._enable_embeddings = enable_embeddings
        self._abstraction_assessor = abstraction_assessor
        self._attempt_counters: dict[str, int] = {}
        self._embedding_backend: str | None = None

        if not self._manifest_path.exists():
            if any(self._tools_dir.glob("*/tool.py")):
                raise ValueError(f"Missing manifest for existing tools: {self._manifest_path}")
            self._write_manifest(self._empty_manifest())
        else:
            self._read_manifest()

    def _empty_manifest(self) -> dict[str, Any]:
        return {"schema_version": 2, "tools": []}

    def _safe_read_text(self, path: Path) -> str:
        try:
            return path.read_text()
        except Exception:
            return ""

    def _emit_trace(self, event: str, data: dict[str, Any] | None = None) -> None:
        payload = {"event": event, "event_type": event, "timestamp": time.time()}
        if data:
            payload.update(data)
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._trace_path, "a") as handle:
            handle.write(json.dumps(payload) + "\n")

    def _read_manifest(self) -> dict[str, Any]:
        try:
            with self._manifest_path.open(encoding="utf-8") as handle:
                raw = json.load(handle)
            normalized = self._normalize_manifest(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid library manifest {self._manifest_path}: {exc}") from exc
        if normalized != raw:
            self._write_manifest(normalized)
        return normalized

    def _write_manifest(self, data: dict[str, Any]) -> None:
        # Replace only after a complete write on the same filesystem.
        with tempfile.TemporaryDirectory(dir=self.library_dir) as tmp:
            staged = Path(tmp) / "manifest.json"
            with staged.open("w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            staged.replace(self._manifest_path)

    def _normalize_manifest(self, manifest: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(manifest, dict) or not isinstance(manifest.get("tools"), list):
            raise TypeError("expected a list of tools")
        if manifest.get("schema_version", 1) not in (1, 2):
            raise ValueError("unsupported schema version")
        tools = manifest["tools"]
        known_tool_names = set()
        for entry in tools:
            name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not self._NAME_RE.fullmatch(name):
                raise ValueError("invalid tool name")
            if name in known_tool_names:
                raise ValueError(f"duplicate tool {name}")
            known_tool_names.add(name)
        for source in self._tools_dir.glob("*/tool.py"):
            if source.parent.name not in known_tool_names:
                raise ValueError(f"unindexed tool {source.parent.name}")

        normalized_tools: list[dict[str, Any]] = []
        for raw_entry in tools:
            entry = self._normalize_tool_entry(raw_entry, known_tool_names)
            name = entry["name"]
            normalized_tools.append(entry)
            self._attempt_counters[name] = max(
                self._attempt_counters.get(name, 0),
                int(entry.get("verification_attempts", 0) or 0),
            )

        return {
            "schema_version": 2,
            "tools": sorted(normalized_tools, key=lambda item: item["name"]),
        }

    def _normalize_tool_entry(
        self,
        entry: dict[str, Any],
        known_tool_names: set[str],
    ) -> dict[str, Any]:
        name = str(entry.get("name", "")).strip()
        created_at = str(entry.get("created_at") or _utcnow())
        updated_at = str(entry.get("updated_at") or created_at)
        created_by_task = str(entry.get("created_by_task", ""))
        tool_dir = self._tool_dir(name) if name else None
        code = self._safe_read_text(tool_dir / "tool.py") if tool_dir else ""
        content_hash = str(entry.get("content_hash") or self._hash_text(code))
        version = max(1, int(entry.get("version", 1) or 1))
        description = str(entry.get("description", ""))
        signature = str(entry.get("signature") or self._infer_signature(code))
        tags = self._clean_str_list(entry.get("tags", []))
        depends_on = self._clean_str_list(entry.get("depends_on", []))
        if not depends_on and code:
            depends_on = self._detect_dependencies(code, name, known_tool_names)
        origin = str(entry.get("origin") or ("seed" if created_by_task == "seed" else "agent-authored"))
        tested = bool(entry.get("tested", entry.get("test_passed", False) or entry.get("verified", False)))
        test_passed = bool(entry.get("test_passed", entry.get("verified", False)))
        verified = bool(entry.get("verified", test_passed))
        verification_attempts = max(0, int(entry.get("verification_attempts", 1 if tested else 0) or 0))
        abstraction_score = self._normalize_score(entry.get("abstraction_score"))
        abstraction_notes = str(entry.get("abstraction_notes", ""))
        times_reused = max(0, int(entry.get("times_reused", 0) or 0))
        reused_in_tasks = self._clean_str_list(entry.get("reused_in_tasks", []))
        example_usage = str(entry.get("example_usage", ""))
        version_history = self._normalize_version_history(
            entry.get("version_history", []),
            version=version,
            content_hash=content_hash,
            created_at=updated_at,
            created_by_task=created_by_task,
            test_passed=test_passed,
        )

        return ToolEntry(
            name=name,
            version=version,
            content_hash=content_hash,
            description=description,
            signature=signature,
            tags=tags,
            depends_on=depends_on,
            origin=origin,
            created_by_task=created_by_task,
            created_at=created_at,
            updated_at=updated_at,
            tested=tested,
            verified=verified,
            test_passed=test_passed,
            verification_attempts=verification_attempts,
            abstraction_score=abstraction_score,
            abstraction_notes=abstraction_notes,
            times_reused=times_reused,
            reused_in_tasks=reused_in_tasks,
            version_history=version_history,
            example_usage=example_usage,
        ).__dict__

    def _normalize_version_history(
        self,
        history: Any,
        *,
        version: int,
        content_hash: str,
        created_at: str,
        created_by_task: str,
        test_passed: bool,
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        if isinstance(history, list):
            for raw in history:
                if not isinstance(raw, dict):
                    continue
                normalized.append({
                    "version": max(1, int(raw.get("version", 1) or 1)),
                    "hash": str(raw.get("hash") or raw.get("content_hash") or ""),
                    "created_at": str(raw.get("created_at") or created_at),
                    "created_by_task": str(raw.get("created_by_task", created_by_task)),
                    "test_passed": bool(raw.get("test_passed", False)),
                })
        if not any(item["version"] == version for item in normalized):
            normalized.append({
                "version": version,
                "hash": content_hash,
                "created_at": created_at,
                "created_by_task": created_by_task,
                "test_passed": test_passed,
            })
        return sorted(normalized, key=lambda item: item["version"])

    def _normalize_score(self, value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            score = int(value)
        except (TypeError, ValueError):
            return None
        return max(0, min(100, score))

    def _clean_str_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        cleaned: list[str] = []
        for item in value:
            text = str(item).strip()
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned

    def _tool_dir(self, name: str) -> Path:
        return self._tools_dir / name

    def _find_entry(self, manifest: dict[str, Any], name: str) -> dict[str, Any] | None:
        for entry in manifest.get("tools", []):
            if entry.get("name") == name:
                return entry
        return None

    def _hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _unparse(self, node: ast.AST | None) -> str:
        if node is None:
            return ""
        try:
            return ast.unparse(node)
        except Exception:
            return ""

    def _format_arg(self, arg: ast.arg, default: ast.AST | None = None) -> str:
        text = arg.arg
        if arg.annotation is not None:
            text += f": {self._unparse(arg.annotation)}"
        if default is not None:
            text += f" = {self._unparse(default)}"
        return text

    def _infer_signature(self, code: str) -> str:
        if not code.strip():
            return ""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return ""

        function_nodes = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if not function_nodes:
            return ""

        target = next(
            (node for node in function_nodes if not node.name.startswith("_")),
            function_nodes[0],
        )
        pos_args = list(target.args.posonlyargs) + list(target.args.args)
        defaults = [None] * (len(pos_args) - len(target.args.defaults)) + list(target.args.defaults)
        parts: list[str] = []

        for index, arg in enumerate(target.args.posonlyargs):
            parts.append(self._format_arg(arg, defaults[index]))
        if target.args.posonlyargs:
            parts.append("/")

        offset = len(target.args.posonlyargs)
        for index, arg in enumerate(target.args.args):
            parts.append(self._format_arg(arg, defaults[offset + index]))

        if target.args.vararg is not None:
            vararg = "*" + target.args.vararg.arg
            if target.args.vararg.annotation is not None:
                vararg += f": {self._unparse(target.args.vararg.annotation)}"
            parts.append(vararg)
        elif target.args.kwonlyargs:
            parts.append("*")

        for arg, default in zip(target.args.kwonlyargs, target.args.kw_defaults):
            parts.append(self._format_arg(arg, default))

        if target.args.kwarg is not None:
            kwarg = "**" + target.args.kwarg.arg
            if target.args.kwarg.annotation is not None:
                kwarg += f": {self._unparse(target.args.kwarg.annotation)}"
            parts.append(kwarg)

        signature = f"{target.name}({', '.join(parts)})"
        if target.returns is not None:
            signature += f" -> {self._unparse(target.returns)}"
        return signature

    def _tool_names_from_import_path(
        self,
        import_path: str,
        library_tool_names: set[str],
        self_name: str = "",
    ) -> set[str]:
        segments = [segment for segment in import_path.split(".") if segment]
        if segments and segments[0] == "library":
            segments = segments[1:]
        if segments and segments[0] in library_tool_names and segments[0] != self_name:
            return {segments[0]}
        return set()

    def _detect_dependencies(
        self,
        code: str,
        self_name: str,
        library_tool_names: set[str],
    ) -> list[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []

        used: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    used.update(self._tool_names_from_import_path(alias.name, library_tool_names, self_name))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                used.update(self._tool_names_from_import_path(module, library_tool_names, self_name))
                if module == "library":
                    for alias in node.names:
                        if alias.name in library_tool_names and alias.name != self_name:
                            used.add(alias.name)
        return sorted(used)

    def _detect_cycle(
        self,
        manifest: dict[str, Any],
        tool_name: str,
        depends_on: list[str],
    ) -> list[str] | None:
        graph = {
            entry["name"]: list(entry.get("depends_on", []))
            for entry in manifest.get("tools", [])
        }
        graph[tool_name] = depends_on
        visiting: list[str] = []
        visited: set[str] = set()

        def visit(name: str) -> list[str] | None:
            if name in visiting:
                cycle_start = visiting.index(name)
                return visiting[cycle_start:] + [name]
            if name in visited:
                return None
            visiting.append(name)
            for dep in graph.get(name, []):
                if dep not in graph:
                    continue
                cycle = visit(dep)
                if cycle:
                    return cycle
            visiting.pop()
            visited.add(name)
            return None

        return visit(tool_name)

    def _version_label(self, version: int, content_hash: str) -> str:
        return f"v{version}_{(content_hash or 'unknown')[:6]}"

    def _archive_current_version(self, entry: dict[str, Any]) -> None:
        tool_dir = self._tool_dir(entry["name"])
        versions_dir = tool_dir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        version_label = self._version_label(int(entry["version"]), str(entry.get("content_hash", "")))

        tool_path = tool_dir / "tool.py"
        if tool_path.exists():
            shutil.copy2(tool_path, versions_dir / f"{version_label}.py")

        metadata_path = versions_dir / f"{version_label}_meta.json"
        metadata_path.write_text(json.dumps(entry, indent=2))

        test_path = tool_dir / "test_tool.py"
        if test_path.exists():
            shutil.copy2(test_path, versions_dir / f"{version_label}_test.py")

    def _write_latest_files(
        self,
        entry: dict[str, Any],
        code: str,
        test_code: str | None,
    ) -> None:
        tool_dir = self._tool_dir(entry["name"])
        versions_dir = tool_dir / "versions"
        tool_dir.mkdir(parents=True, exist_ok=True)
        versions_dir.mkdir(parents=True, exist_ok=True)

        (tool_dir / "__init__.py").touch(exist_ok=True)
        (tool_dir / "tool.py").write_text(code)
        (tool_dir / "metadata.json").write_text(json.dumps(entry, indent=2))

        latest_test_path = tool_dir / "test_tool.py"
        if test_code is not None:
            latest_test_path.write_text(test_code)
        elif latest_test_path.exists():
            latest_test_path.unlink()

        version_label = self._version_label(int(entry["version"]), entry["content_hash"])
        (versions_dir / f"{version_label}.py").write_text(code)
        (versions_dir / f"{version_label}_meta.json").write_text(json.dumps(entry, indent=2))

        version_test_path = versions_dir / f"{version_label}_test.py"
        if test_code is not None:
            version_test_path.write_text(test_code)
        elif version_test_path.exists():
            version_test_path.unlink()

    def _verify_tool(
        self,
        name: str,
        code: str,
        test_code: str,
        depends_on: list[str],
    ) -> VerificationResult:
        start = time.time()
        with tempfile.TemporaryDirectory(prefix=f"toolsmithbench_verify_{name}_") as tmpdir:
            sandbox = Path(tmpdir)
            library_root = sandbox / "library"
            library_root.mkdir(parents=True, exist_ok=True)
            (library_root / "__init__.py").touch()

            candidate_dir = library_root / name
            candidate_dir.mkdir(parents=True, exist_ok=True)
            (candidate_dir / "__init__.py").touch()
            (candidate_dir / "tool.py").write_text(code)
            (sandbox / "tool.py").write_text(code)

            for dep in depends_on:
                src = self._tool_dir(dep)
                if dep == name or not src.exists():
                    continue
                shutil.copytree(src, library_root / dep, dirs_exist_ok=True)
                (library_root / dep / "__init__.py").touch(exist_ok=True)

            test_path = sandbox / "test_tool.py"
            test_path.write_text(test_code)
            image = docker_image()
            try:
                result = run_process(
                    ["python3" if image else sys.executable, test_path.name],
                    sandbox, self._verification_timeout, image=image,
                )
                duration_ms = int((time.time() - start) * 1000)
                return VerificationResult(
                    passed=result.returncode == 0,
                    stdout=_truncate_output(result.stdout),
                    stderr=_truncate_output(result.stderr),
                    exit_code=result.returncode,
                    duration_ms=duration_ms,
                )
            except subprocess.TimeoutExpired as exc:
                duration_ms = int((time.time() - start) * 1000)
                return VerificationResult(
                    passed=False,
                    stdout=_truncate_output(exc.stdout),
                    stderr=_truncate_output(exc.stderr or "Verification timed out."),
                    exit_code=-1,
                    duration_ms=duration_ms,
                    timed_out=True,
                )

    def _assess_abstraction(
        self,
        *,
        name: str,
        code: str,
        description: str,
        signature: str,
        depends_on: list[str],
    ) -> AbstractionAssessment:
        if self._abstraction_assessor is not None:
            try:
                raw = self._abstraction_assessor(
                    name=name,
                    code=code,
                    description=description,
                    signature=signature,
                    depends_on=depends_on,
                )
                suggestions = self._clean_str_list(raw.get("suggestions", []))
                score = self._normalize_score(raw.get("abstraction_score"))
                notes = str(raw.get("abstraction_notes", ""))
                reusable = bool(raw.get("reusable", (score or 0) >= 70))
                return AbstractionAssessment(
                    reusable=reusable,
                    abstraction_score=score,
                    abstraction_notes=notes,
                    suggestions=suggestions,
                )
            except Exception as exc:
                fallback = self._heuristic_abstraction_assessment(code, description, signature)
                fallback.suggestions.append(f"External assessor unavailable: {exc}")
                fallback.abstraction_notes = (
                    fallback.abstraction_notes + "; external assessor unavailable"
                ).strip("; ")
                return fallback
        return self._heuristic_abstraction_assessment(code, description, signature)

    def _heuristic_abstraction_assessment(
        self,
        code: str,
        description: str,
        signature: str,
    ) -> AbstractionAssessment:
        score = 55
        notes: list[str] = []
        suggestions: list[str] = []

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return AbstractionAssessment(
                reusable=False,
                abstraction_score=0,
                abstraction_notes="Code does not parse, abstraction could not be assessed.",
                suggestions=["Fix syntax errors before assessing abstraction."],
            )

        functions = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if functions:
            score += 10
            notes.append("Has a callable interface.")
        else:
            suggestions.append("Expose a clear top-level function for reuse.")

        if signature:
            score += 10
            notes.append("Includes an explicit function signature.")
        else:
            suggestions.append("Provide a clear function signature for retrieval and reuse.")

        if description.strip():
            score += 5
            notes.append("Includes a textual description.")
        else:
            suggestions.append("Add a description explaining when to use the tool.")

        docstring = ast.get_docstring(tree)
        if docstring:
            score += 5
            notes.append("Has a module docstring.")
        else:
            suggestions.append("Add a short docstring describing the interface and guarantees.")

        type_hint_count = 0
        hardcoded_numbers = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.annotation is not None or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
                type_hint_count += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if node.value not in (0, 1, -1):
                    hardcoded_numbers += 1

        if type_hint_count:
            score += min(10, type_hint_count * 2)
            notes.append("Uses type hints.")
        else:
            suggestions.append("Add type hints to make reuse safer.")

        if hardcoded_numbers >= 4:
            score -= min(15, hardcoded_numbers)
            suggestions.append("Parameterize hardcoded constants that may be task-specific.")
            notes.append("Contains several hardcoded numeric constants.")

        score = max(0, min(100, score))
        reusable = score >= 70
        if not reusable and not suggestions:
            suggestions.append("Generalize the interface and remove task-specific assumptions.")

        note_text = "; ".join(notes) if notes else "Heuristic assessment only."
        return AbstractionAssessment(
            reusable=reusable,
            abstraction_score=score,
            abstraction_notes=note_text,
            suggestions=suggestions,
        )

    def _update_manifest_entry(self, manifest: dict[str, Any], entry: dict[str, Any]) -> None:
        manifest["tools"] = [
            tool for tool in manifest.get("tools", [])
            if tool.get("name") != entry["name"]
        ]
        manifest["tools"].append(entry)
        manifest["tools"] = sorted(manifest["tools"], key=lambda item: item["name"])

    def _embedding_text(self, entry: dict[str, Any]) -> str:
        fields = [
            entry.get("name", ""),
            entry.get("description", ""),
            entry.get("signature", ""),
            " ".join(entry.get("tags", [])),
            " ".join(entry.get("depends_on", [])),
            entry.get("abstraction_notes", ""),
        ]
        return "\n".join(field for field in fields if field)

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        synonyms = {
            "exactly": ["exo", "exact"],
            "encode": ["encoder", "encoding"],
            "constraint": ["cnf", "clause"],
            "search": ["find", "lookup"],
            "sudoku": ["grid", "puzzle"],
        }
        expanded = list(tokens)
        for token in tokens:
            expanded.extend(synonyms.get(token, []))
        return expanded

    def _cleanup_embedding_files(self) -> None:
        if self._embeddings_path.exists():
            self._embeddings_path.unlink()
        if self._embedding_index_path.exists():
            self._embedding_index_path.unlink()

    def _load_sentence_transformer(self) -> Any | None:
        if not self._enable_embeddings or self._embedding_backend == "sentence-transformers-unavailable":
            return None
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self._embedding_backend = "sentence-transformers"
            return model
        except Exception:
            self._embedding_backend = "sentence-transformers-unavailable"
            return None

    def _save_embeddings(self, manifest: dict[str, Any]) -> str:
        entries = sorted(manifest.get("tools", []), key=lambda item: item["name"])
        if not entries:
            self._cleanup_embedding_files()
            return "none"

        model = self._load_sentence_transformer()
        if model is None:
            self._cleanup_embedding_files()
            return "fuzzy_tag"

        texts = [self._embedding_text(entry) for entry in entries]
        try:
            vectors = model.encode(texts, convert_to_numpy=True)
            import numpy as np

            np.save(self._embeddings_path, np.array(vectors, dtype=float))
            payload = {
                "method": "sentence-transformers",
                "items": [
                    {
                        "name": entry["name"],
                        "version": entry["version"],
                        "content_hash": entry["content_hash"],
                    }
                    for entry in entries
                ],
            }
            self._embedding_index_path.write_text(json.dumps(payload, indent=2))
            return "sentence-transformers"
        except Exception:
            self._cleanup_embedding_files()
            self._embedding_backend = "sentence-transformers-unavailable"
            return "fuzzy_tag"

    def _load_embeddings(self, manifest: dict[str, Any]) -> tuple[list[list[float]], str] | None:
        entries = sorted(manifest.get("tools", []), key=lambda item: item["name"])
        if not entries or not self._embedding_index_path.exists() or not self._embeddings_path.exists():
            return None

        try:
            index_payload = json.loads(self._embedding_index_path.read_text())
            import numpy as np

            matrix = np.load(self._embeddings_path)
        except Exception:
            return None

        items = index_payload.get("items", [])
        if [
            (item.get("name"), item.get("version"), item.get("content_hash"))
            for item in items
        ] != [
            (entry["name"], entry["version"], entry["content_hash"])
            for entry in entries
        ]:
            return None

        method = str(index_payload.get("method", "sentence-transformers"))
        return matrix.tolist(), method

    def _embed_query(self, text: str, method: str) -> list[float] | None:
        if method != "sentence-transformers":
            return None
        model = self._load_sentence_transformer()
        if model is None:
            return None
        try:
            vector = model.encode([text], convert_to_numpy=False)[0]
            return list(map(float, vector))
        except Exception:
            return None

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(left * right for left, right in zip(a, b))
        norm_a = sum(value * value for value in a) ** 0.5
        norm_b = sum(value * value for value in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _fallback_search_scores(
        self,
        query: str,
        entries: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], float]]:
        query_tokens = set(self._tokenize(query))
        scored: list[tuple[dict[str, Any], float]] = []
        for entry in entries:
            description = entry.get("description", "")
            signature = entry.get("signature", "")
            tags = entry.get("tags", [])
            haystack = " ".join([
                entry.get("name", ""),
                description,
                signature,
                " ".join(tags),
                " ".join(entry.get("depends_on", [])),
            ])
            entry_tokens = set(self._tokenize(haystack))
            tag_tokens = set()
            for tag in tags:
                tag_tokens.update(self._tokenize(tag))

            overlap = len(query_tokens & entry_tokens) / max(len(query_tokens | entry_tokens), 1)
            tag_overlap = len(query_tokens & tag_tokens) / max(len(query_tokens | tag_tokens), 1)
            desc_ratio = difflib.SequenceMatcher(None, query.lower(), description.lower()).ratio()
            sig_ratio = difflib.SequenceMatcher(None, query.lower(), signature.lower()).ratio()
            score = (0.45 * tag_overlap) + (0.35 * overlap) + (0.20 * max(desc_ratio, sig_ratio))
            scored.append((entry, score))
        return scored

    def register(
        self,
        name: str,
        code: str,
        description: str,
        tags: list[str] | None = None,
        test_code: str | None = None,
        created_by_task: str = "",
        signature: str | None = None,
        depends_on: list[str] | None = None,
        origin: str | None = None,
        example_usage: str | None = None,
    ) -> dict[str, Any]:
        name = name.strip()
        if not self._NAME_RE.match(name):
            self._emit_trace("tool_registration_rejected", {
                "tool_name": name,
                "reason": "invalid_name",
            })
            return {
                "error": "invalid_tool_name",
                "message": f"Tool name '{name}' must be snake_case.",
            }

        manifest = self._read_manifest()
        existing = self._find_entry(manifest, name)
        known_tool_names = {tool["name"] for tool in manifest.get("tools", [])}
        known_tool_names.add(name)
        warnings: list[str] = []

        try:
            ast.parse(code)
        except SyntaxError as exc:
            self._emit_trace("tool_registration_rejected", {
                "tool_name": name,
                "reason": "syntax_error",
                "line": exc.lineno,
                "offset": exc.offset,
            })
            return {
                "error": "tool_syntax_error",
                "message": (
                    f"Tool '{name}' failed syntax parsing at line {exc.lineno}, "
                    f"column {exc.offset}: {exc.msg}"
                ),
                "line": exc.lineno,
                "offset": exc.offset,
            }

        auto_depends = self._detect_dependencies(code, name, known_tool_names)
        combined_depends = sorted({
            dep for dep in (depends_on or []) + auto_depends
            if dep and dep != name
        })
        available_tool_names = {tool["name"] for tool in manifest.get("tools", [])}
        missing_deps = sorted(dep for dep in combined_depends if dep not in available_tool_names)
        if missing_deps:
            warnings.append(
                f"Dependencies not currently present in library: {', '.join(missing_deps)}"
            )

        cycle = self._detect_cycle(manifest, name, combined_depends)
        if cycle:
            self._emit_trace("tool_registration_rejected", {
                "tool_name": name,
                "reason": "dependency_cycle",
                "cycle": cycle,
            })
            return {
                "error": "dependency_cycle",
                "message": f"Registering '{name}' would create a dependency cycle: {' -> '.join(cycle)}",
                "cycle": cycle,
            }

        attempt = self._attempt_counters.get(
            name,
            existing.get("verification_attempts", 0) if existing else 0,
        )
        verified = False
        test_passed = False
        verification: VerificationResult | None = None

        # Blank and comment-only scripts exit successfully without running a test.
        if test_code is not None and not any(
            line.strip() and not line.lstrip().startswith("#") for line in test_code.splitlines()
        ):
            test_code = None

        self._emit_trace("tool_verification_started", {
            "tool_name": name,
            "has_tests": bool(test_code),
            "attempt": attempt + 1 if test_code else attempt,
        })

        if test_code is not None:
            attempt += 1
            # Stage the complete import chain, but persist direct dependencies only.
            staged_deps = set(combined_depends) & available_tool_names
            for dep in combined_depends:
                transitive, dep_warnings = self._resolve_transitive_dependencies(dep, manifest)
                staged_deps.update(transitive)
                warnings.extend(dep_warnings)
            verification = self._verify_tool(name, code, test_code, sorted(staged_deps))
            self._emit_trace("tool_verification_result", {
                "tool_name": name,
                "passed": verification.passed,
                "exit_code": verification.exit_code,
                "duration_ms": verification.duration_ms,
                "attempt": attempt,
            })
            if not verification.passed:
                self._attempt_counters[name] = attempt
                if existing and existing.get("test_passed"):
                    self._emit_trace("tool_rollback", {
                        "tool_name": name,
                        "from_version": int(existing["version"]) + 1,
                        "to_version": existing["version"],
                        "reason": "new_version_failed_tests",
                    })
                self._emit_trace("tool_registration_rejected", {
                    "tool_name": name,
                    "reason": "verification_failed",
                })
                return {
                    "error": "tool_verification_failed",
                    "message": f"Tool '{name}' failed verification. Fix the code and call register_tool again.",
                    "test_stdout": verification.stdout,
                    "test_stderr": verification.stderr,
                    "exit_code": verification.exit_code,
                    "duration_ms": verification.duration_ms,
                    "verification_attempts": attempt,
                    "attempted_version": int(existing["version"]) + 1 if existing else 1,
                    "rolled_back_to_version": existing["version"] if existing and existing.get("test_passed") else None,
                }
            verified = True
            test_passed = True
        else:
            warnings.append("Tool registered without test_code; stored as unverified.")
            self._emit_trace("tool_verification_result", {
                "tool_name": name,
                "passed": False,
                "exit_code": None,
                "duration_ms": 0,
                "skipped": True,
                "attempt": attempt,
            })

        content_hash = self._hash_text(code)
        signature = (signature or "").strip() or self._infer_signature(code)
        abstraction = self._assess_abstraction(
            name=name,
            code=code,
            description=description,
            signature=signature,
            depends_on=combined_depends,
        )

        now = _utcnow()
        version = int(existing["version"]) + 1 if existing else 1
        created_at = existing["created_at"] if existing else now
        created_by_task = created_by_task or (existing["created_by_task"] if existing else "")
        version_history = list(existing.get("version_history", [])) if existing else []
        version_history.append({
            "version": version,
            "hash": content_hash,
            "created_at": now,
            "created_by_task": created_by_task,
            "test_passed": test_passed,
        })

        entry = ToolEntry(
            name=name,
            version=version,
            content_hash=content_hash,
            description=description,
            signature=signature,
            tags=self._clean_str_list(tags or []),
            depends_on=combined_depends,
            origin=origin or ("seed" if created_by_task == "seed" else "agent-authored"),
            created_by_task=created_by_task,
            created_at=created_at,
            updated_at=now,
            tested=test_code is not None,
            verified=verified,
            test_passed=test_passed,
            verification_attempts=attempt,
            abstraction_score=abstraction.abstraction_score,
            abstraction_notes=abstraction.abstraction_notes,
            times_reused=int(existing["times_reused"]) if existing else 0,
            reused_in_tasks=list(existing.get("reused_in_tasks", [])) if existing else [],
            version_history=sorted(version_history, key=lambda item: item["version"]),
            example_usage=example_usage or existing.get("example_usage", "") if existing else (example_usage or ""),
        ).__dict__

        if existing:
            self._archive_current_version(existing)
        self._write_latest_files(entry, code, test_code)
        self._update_manifest_entry(manifest, entry)
        self._write_manifest(manifest)
        embedding_method = self._save_embeddings(manifest)
        self._attempt_counters[name] = attempt

        self._emit_trace("tool_registered", {
            "tool_name": name,
            "version": version,
            "verified": verified,
            "abstraction_score": abstraction.abstraction_score,
            "embedding_method": embedding_method,
        })

        result = {
            "registered": name,
            "path": str(self._tool_dir(name)),
            "version": version,
            "verified": verified,
            "test_passed": test_passed,
            "verification_attempts": attempt,
            "depends_on": combined_depends,
            "signature": signature,
            "abstraction_score": abstraction.abstraction_score,
            "abstraction_notes": abstraction.abstraction_notes,
            "suggestions": abstraction.suggestions,
            "warnings": warnings,
            "content_hash": content_hash,
        }
        if verification is not None:
            result["verification"] = verification.to_dict()
        return result

    def register_tool(self, **kwargs: Any) -> dict[str, Any]:
        return self.register(**kwargs)

    def browse(self) -> list[dict[str, Any]]:
        manifest = self._read_manifest()
        return [
            {
                "name": entry["name"],
                "description": entry["description"],
                "signature": entry["signature"],
                "tags": entry["tags"],
                "depends_on": entry["depends_on"],
                "version": entry["version"],
                "version_history": entry["version_history"],
                "version_count": len(entry["version_history"]),
                "origin": entry["origin"],
                "verified": entry["verified"],
                "test_passed": entry["test_passed"],
                "verification_attempts": entry["verification_attempts"],
                "abstraction_score": entry["abstraction_score"],
                "abstraction_notes": entry["abstraction_notes"],
                "times_reused": entry["times_reused"],
                "reused_in_tasks": entry["reused_in_tasks"],
                "updated_at": entry["updated_at"],
                "example_usage": entry.get("example_usage", ""),
                "status": "[VERIFIED]" if entry["verified"] and entry["test_passed"] else "[UNVERIFIED]",
            }
            for entry in sorted(manifest.get("tools", []), key=lambda item: item["name"])
        ]

    def browse_library(self) -> list[dict[str, Any]]:
        return self.browse()

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        manifest = self._read_manifest()
        entries = sorted(manifest.get("tools", []), key=lambda item: item["name"])
        if not entries:
            self._emit_trace("tool_search", {
                "query": query,
                "results": [],
                "top_similarity": 0.0,
                "method": "empty",
            })
            return {"query": query, "method": "empty", "results": []}

        top_k = max(1, int(top_k or 5))
        embeddings = self._load_embeddings(manifest)
        if embeddings is None:
            saved_method = self._save_embeddings(manifest)
            embeddings = self._load_embeddings(manifest)
            if embeddings is None:
                method = saved_method if saved_method != "none" else "fuzzy_tag"
                scored = self._fallback_search_scores(query, entries)
            else:
                method = embeddings[1]
                query_vector = self._embed_query(query, method)
                scored = (
                    [
                        (entry, self._cosine_similarity(query_vector, vector))
                        for entry, vector in zip(entries, embeddings[0])
                    ]
                    if query_vector is not None and len(embeddings[0]) == len(entries)
                    else self._fallback_search_scores(query, entries)
                )
                if query_vector is None:
                    method = "fuzzy_tag"
        else:
            method = embeddings[1]
            query_vector = self._embed_query(query, method)
            scored = (
                [
                    (entry, self._cosine_similarity(query_vector, vector))
                    for entry, vector in zip(entries, embeddings[0])
                ]
                if query_vector is not None and len(embeddings[0]) == len(entries)
                else self._fallback_search_scores(query, entries)
            )
            if query_vector is None:
                method = "fuzzy_tag"

        ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
        results = [
            {
                "name": entry["name"],
                "description": entry["description"],
                "signature": entry["signature"],
                "tags": entry["tags"],
                "version": entry["version"],
                "verified": entry["verified"],
                "test_passed": entry["test_passed"],
                "similarity": round(score, 4),
                "depends_on": entry["depends_on"],
                "status": "[VERIFIED]" if entry["verified"] and entry["test_passed"] else "[UNVERIFIED]",
            }
            for entry, score in ranked
        ]

        self._emit_trace("tool_search", {
            "query": query,
            "results": [result["name"] for result in results],
            "top_similarity": results[0]["similarity"] if results else 0.0,
            "method": method,
        })
        return {"query": query, "method": method, "results": results}

    def search_library(self, query: str, top_k: int = 5) -> dict[str, Any]:
        return self.search(query=query, top_k=top_k)

    def get_tool_code(self, name: str) -> str | None:
        tool_path = self._tool_dir(name) / "tool.py"
        if tool_path.exists():
            return tool_path.read_text()
        return None

    def _resolve_transitive_dependencies(
        self,
        tool_name: str,
        manifest: dict[str, Any],
    ) -> tuple[list[str], list[str]]:
        by_name = {
            entry["name"]: entry
            for entry in manifest.get("tools", [])
        }
        warnings: list[str] = []
        resolved: list[str] = []
        visiting: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                warnings.append(f"Dependency cycle detected while resolving '{name}'.")
                return
            entry = by_name.get(name)
            if not entry:
                warnings.append(f"Missing dependency '{name}'.")
                return
            visiting.add(name)
            for dep in entry.get("depends_on", []):
                visit(dep)
                if dep in by_name and dep not in resolved:
                    resolved.append(dep)
            visiting.remove(name)

        visit(tool_name)
        return resolved, list(dict.fromkeys(warnings))

    def _topological_order(self, manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
        by_name = {
            entry["name"]: entry
            for entry in manifest.get("tools", [])
        }
        order: list[str] = []
        warnings: list[str] = []
        temporary: set[str] = set()
        permanent: set[str] = set()

        def visit(name: str) -> None:
            if name in permanent:
                return
            if name in temporary:
                warnings.append(f"Dependency cycle detected while mounting '{name}'.")
                return
            temporary.add(name)
            entry = by_name.get(name)
            if entry:
                for dep in entry.get("depends_on", []):
                    if dep not in by_name:
                        warnings.append(f"Tool '{name}' depends on missing tool '{dep}'.")
                        continue
                    visit(dep)
            temporary.remove(name)
            permanent.add(name)
            if name not in order:
                order.append(name)

        for name in sorted(by_name):
            visit(name)
        return order, list(dict.fromkeys(warnings))

    def mount_to(self, workspace: Path) -> dict[str, Any]:
        """Copy all library tools into workspace/library/ for agent access."""
        manifest = self._read_manifest()
        if not manifest["tools"]:
            return {"mounted": [], "warnings": []}

        dest = workspace / "library"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "__init__.py").touch(exist_ok=True)

        order, warnings = self._topological_order(manifest)
        mounted: list[str] = []
        for tool_name in order:
            src = self._tool_dir(tool_name)
            if not src.exists():
                warnings.append(f"Canonical files for '{tool_name}' are missing.")
                continue
            shutil.copytree(src, dest / tool_name, dirs_exist_ok=True)
            (dest / tool_name / "__init__.py").touch(exist_ok=True)
            mounted.append(tool_name)
            resolved_deps, dep_warnings = self._resolve_transitive_dependencies(tool_name, manifest)
            warnings.extend(dep_warnings)
            self._emit_trace("dependency_resolved", {
                "tool_name": tool_name,
                "resolved_deps": resolved_deps,
            })

        return {
            "mounted": mounted,
            "warnings": list(dict.fromkeys(warnings)),
        }

    @staticmethod
    def _python_imports(source: str) -> set[str]:
        """Collect explicit library imports, including literal dynamic imports."""
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return set()

        used = set()

        def include(module: str) -> None:
            parts = module.split(".")
            if len(parts) >= 2 and parts[0] == "library":
                used.add(parts[1])

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    include(alias.name)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                if node.module == "library":
                    used.update(alias.name for alias in node.names)
                else:
                    include(node.module or "")
            elif isinstance(node, ast.Call) and node.args:
                func = node.func
                dynamic = (
                    isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
                    or isinstance(func, ast.Attribute) and func.attr == "import_module"
                    and isinstance(func.value, ast.Name) and func.value.id == "importlib"
                )
                arg = node.args[0]
                if dynamic and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    include(arg.value)
        return used

    @staticmethod
    def command_imports(command: str) -> set[str]:
        """Recognize common Python -c commands and literal Python here-docs."""
        used = set()
        python = r"(?:[\w./-]*/)?python(?:3(?:\.\d+)?)?"
        heredoc = rf"""(?m)^\s*{python}\s+(?:-\s*)?<<\s*['"]?(\w+)['"]?\s*\n([\s\S]*?)^\1\s*$"""
        for match in re.finditer(heredoc, command):
            used.update(ToolLibrary._python_imports(match[2]))

        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        try:
            tokens = list(lexer)
        except ValueError:
            return used
        for i, token in enumerate(tokens[:-2]):
            if i and tokens[i-1] not in {";", "&&", "||", "|", "env"}:
                continue
            if re.fullmatch(python, token) and tokens[i+1] == "-c":
                used.update(ToolLibrary._python_imports(tokens[i+2]))
        return used

    @staticmethod
    def detect_library_imports(filepath: Path, library_tool_names: set[str]) -> set[str]:
        if filepath.suffix not in {".py", ".sh"} or filepath.is_symlink():
            return set()
        try:
            content = filepath.read_text(errors="ignore")
        except OSError:
            return set()
        parse = ToolLibrary._python_imports if filepath.suffix == ".py" else ToolLibrary.command_imports
        return parse(content) & library_tool_names

    def scan_workspace_reuse(
        self, workspace: Path, task_id: str, *, inline_imports: set[str] | None = None,
        mounted_names: set[str] | None = None,
    ) -> dict[str, Any]:
        # Updates change the manifest, while the workspace keeps the prior version.
        candidates = mounted_names
        if candidates is None:
            candidates = {
                entry["name"] for entry in self._read_manifest()["tools"]
                if any(v["created_by_task"] != task_id for v in entry["version_history"])
            }
        used = candidates.intersection(inline_imports or ())
        for path in workspace.rglob("*"):
            if path.relative_to(workspace).parts[0] == "library" or not path.is_file():
                continue
            used.update(self.detect_library_imports(path, candidates))

        for tool_name in sorted(used):
            self.record_reuse(tool_name, task_id)
        return {"tools_reused": len(used), "tool_names": sorted(used)}

    def record_reuse(self, tool_name: str, task_id: str) -> None:
        manifest = self._read_manifest()
        for entry in manifest.get("tools", []):
            if entry["name"] != tool_name:
                continue
            if task_id not in entry["reused_in_tasks"]:
                entry["reused_in_tasks"].append(task_id)
                entry["times_reused"] += 1
            break
        self._write_manifest(manifest)

    def snapshot(self) -> dict[str, Any]:
        return self._read_manifest()

    def reset(self) -> None:
        if self._tools_dir.exists():
            shutil.rmtree(self._tools_dir)
        self._tools_dir.mkdir(parents=True, exist_ok=True)
        self._attempt_counters.clear()
        self._cleanup_embedding_files()
        self._write_manifest(self._empty_manifest())

    def tool_count(self) -> int:
        return len(self._read_manifest()["tools"])

    def tool_summary(self) -> str:
        tools = self.browse()
        if not tools:
            return "Tool library is empty. You can register tools for future tasks."

        lines = ["Available tools in library:"]
        for tool in tools:
            tags = ", ".join(tool["tags"]) if tool["tags"] else "none"
            lines.append(
                f"\n  ### {tool['status']} `{tool['name']}` v{tool['version']}"
            )
            lines.append(f"  {tool['description']}")
            lines.append(f"  Signature: `{tool['signature']}`")
            lines.append(f"  Tags: {tags}")
            if tool["depends_on"]:
                lines.append(f"  Depends on: {', '.join(tool['depends_on'])}")
            lines.append(f"  Import: `from library.{tool['name']}.tool import ...`")
            if tool.get("example_usage"):
                lines.append("  Example:")
                for eline in tool["example_usage"].strip().splitlines():
                    lines.append(f"    {eline}")

        # Composition hints: find tools that share tags or form dependency chains
        composition = self._generate_composition_hints(tools)
        if composition:
            lines.append("\n### Composition Guide")
            lines.extend(composition)

        return "\n".join(lines)

    def _generate_composition_hints(self, tools: list[dict[str, Any]]) -> list[str]:
        """Identify tools that can compose and generate wiring guidance."""
        if len(tools) < 2:
            return []

        agent_tools = [t for t in tools if t.get("origin") != "seed"]
        if not agent_tools:
            return []

        hints: list[str] = []

        # 1. Dependency chains — tools that explicitly depend on each other
        dep_chains: list[list[str]] = []
        by_name = {t["name"]: t for t in tools}
        for tool in agent_tools:
            for dep in tool.get("depends_on", []):
                if dep in by_name:
                    dep_chains.append([dep, tool["name"]])

        if dep_chains:
            hints.append("**Dependency chains** (import order matters):")
            for chain in dep_chains:
                imports = " → ".join(f"`{n}`" for n in chain)
                hints.append(f"  {imports}")

        # 2. Shared-tag clusters — tools with overlapping tags likely compose
        tag_to_tools: dict[str, list[str]] = {}
        for tool in agent_tools:
            for tag in tool.get("tags", []):
                tag_to_tools.setdefault(tag, []).append(tool["name"])

        clusters = {
            tag: names for tag, names in tag_to_tools.items()
            if len(names) > 1
        }
        if clusters:
            hints.append("**Related tools** (shared tags — likely composable):")
            for tag, names in sorted(clusters.items()):
                hints.append(f"  [{tag}]: {', '.join(f'`{n}`' for n in names)}")

        # 3. Composition template
        if agent_tools:
            hints.append("**Composition pattern:**")
            hints.append("  ```python")
            hints.append("  # Import all relevant library tools")
            for tool in agent_tools:
                sig = tool.get("signature", "")
                func_name = sig.split("(")[0] if sig else tool["name"]
                hints.append(
                    f"  from library.{tool['name']}.tool import {func_name}"
                )
            hints.append("")
            hints.append("  # Wire outputs → inputs between tools")
            hints.append("  # Then combine results for the compound constraint")
            hints.append("  ```")

        return hints
