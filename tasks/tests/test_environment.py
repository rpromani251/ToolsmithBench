import json
import shlex
import subprocess
from pathlib import Path

import pytest

from toolsmithbench import environment
from toolsmithbench.library import ToolLibrary
from toolsmithbench.schema import Solvability, TaskFamily, TaskSpec, VerifierConfig
from toolsmithbench.verifier import ScriptVerifier


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.delenv("TOOLSMITH_DOCKER_IMAGE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-key")
    monkeypatch.setenv("OTHER_SECRET", "synthetic-secret")
    src = tmp_path / "src"
    src.mkdir()
    env = environment.DirectoryEnvironment(src)
    env.setup()
    try:
        yield env
    finally:
        env.teardown()


def test_shell_environment(directory):
    result = directory.execute_command(
        """python3 -c 'import os, json; print(json.dumps([k in os.environ for k in
        ("OPENROUTER_API_KEY", "OTHER_SECRET", "PYTHONPATH")] + [os.environ["HOME"]]))'"""
    )
    assert result["returncode"] == 0
    assert json.loads(result["stdout"]) == [False, False, False, str(directory.workspace)]


def test_sibling_prefix_escape(directory):
    result = directory.write_file("../workspace_extra/file", "data")
    assert "error" in result
    assert not (directory.workspace.parent / "workspace_extra").exists()


def test_reading_a_directory_returns_an_action_error(directory):
    assert "error" in directory.read_file(".")


def test_writing_below_a_file_returns_an_action_error(directory):
    directory.write_file("file", "untouched")
    assert "error" in directory.write_file("file/child", "data")
    assert directory.read_file("file")["content"] == "untouched"


def test_write_reports_utf8_bytes(directory):
    content = "café 🌐\n"
    result = directory.write_file("note.txt", content)
    assert result["bytes"] == len((directory.workspace / "note.txt").read_bytes())
    assert directory.read_file("note.txt")["content"] == content


def test_registration_tests_get_private_home(directory, tmp_path):
    lib = ToolLibrary(tmp_path / "lib")
    result = lib.register("check", "x=1", "test", test_code=(
        "import os, pathlib\nassert pathlib.Path.home().resolve() == pathlib.Path.cwd()\n"
        "assert 'OPENROUTER_API_KEY' not in os.environ"
    ))
    assert result.get("verified"), result


def test_verifier_staged_without_credentials(directory, tmp_path):
    task = TaskSpec("test", TaskFamily.REPO, Solvability.SOLVABLE, "instructions.md",
                    verifier=VerifierConfig("script", "verify.py", "truth.json"), task_dir=tmp_path)
    task.oracle_dir.mkdir()
    (task.oracle_dir / "truth.json").write_text("{}")
    (task.oracle_dir / "verify.py").write_text("""
import json, os, sys
from pathlib import Path
truth = Path(sys.argv[-1])
print(json.dumps({"passed": "OPENROUTER_API_KEY" not in os.environ,
                  "oracle": str(truth.parent), "truth": truth.read_text()}))
""")
    result = ScriptVerifier().verify(directory.workspace, task)
    assert result["passed"]
    assert result["truth"] == "{}"
    assert not Path(result["oracle"]).exists()
    assert (task.oracle_dir / "truth.json").exists()


def test_isolated_commands_only_mount_workspace(directory, tmp_path, monkeypatch):
    # A harmless fixture outside the temporary workspace models the repository.
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    sentinel = oracle / "ground_truth.json"
    sentinel.write_text("{}")
    assert directory.execute_command(f"test -r {shlex.quote(str(sentinel))}")["returncode"] == 0

    monkeypatch.setenv("TOOLSMITH_DOCKER_IMAGE", "test-image")
    env = environment.DockerEnvironment(tmp_path / "src")
    workspace = env.setup()
    calls = []

    def capture(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", capture)
    try:
        env.execute_command("echo hi")
        command, = calls
        assert command[:2] == ["docker", "run"]
        assert command.count("--mount") == 1
        assert str(workspace.resolve()) in command[command.index("--mount") + 1]
        assert str(oracle) not in " ".join(command)
        assert "--network=none" in command
        assert "synthetic-key" not in " ".join(command)
    finally:
        env.teardown()


def test_docker_registration_and_verifier_mounts(directory, tmp_path, monkeypatch):
    task = TaskSpec("test", TaskFamily.REPO, Solvability.SOLVABLE, "instructions.md",
                    verifier=VerifierConfig("script", "verify.py", "truth.json"), task_dir=tmp_path)
    task.oracle_dir.mkdir()
    (task.oracle_dir / "verify.py").touch()
    (task.oracle_dir / "truth.json").touch()
    monkeypatch.setenv("TOOLSMITH_DOCKER_IMAGE", "test-image")
    calls = []

    def capture(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, '{"passed": true}', "")

    monkeypatch.setattr(subprocess, "run", capture)
    lib = ToolLibrary(tmp_path / "lib")
    assert lib.register("check", "x=1", "test", test_code="assert True")["verified"]
    assert ScriptVerifier().verify(directory.workspace, task)["passed"]
    registration, verifier = calls
    assert registration[-3:] == ["test-image", "python3", "test_tool.py"]
    assert registration.count("--mount") == 1
    assert verifier.count("--mount") == 2
    assert any(part.endswith("dst=/oracle,readonly") for part in verifier)
    assert verifier[-5:] == ["/oracle/verify.py", "--workspace", "/workspace",
                             "--ground-truth", "/oracle/truth.json"]


@pytest.mark.skipif(not environment.docker_image(), reason="requires a configured Docker image")
def test_live_docker_isolation(tmp_path, monkeypatch):
    """Check real container behavior in CI without a provider or network request."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-key")
    host_only = tmp_path / "ground_truth.json"
    host_only.write_text("{}")
    src = tmp_path / "src"
    src.mkdir()
    env = environment.DockerEnvironment(src)
    env.setup()
    try:
        result = env.execute_command(f"""python3 - <<'PY'
import os
import socket
from pathlib import Path
from pysat.solvers import Glucose3
assert Path.cwd() == Path.home() == Path("/workspace")
assert not Path({str(host_only)!r}).exists()
assert not Path("/oracle").exists()
assert "OPENROUTER_API_KEY" not in os.environ
assert {{name for _, name in socket.if_nameindex()}} == {{"lo"}}
assert os.statvfs("/").f_flag & os.ST_RDONLY
with Glucose3(bootstrap_with=[[1]]) as solver:
    assert solver.solve()
Path("shared").write_text("persisted")
PY""")
        assert result["returncode"] == 0, result
        assert env.execute_command("cat shared")["stdout"] == "persisted"
    finally:
        env.teardown()


@pytest.mark.parametrize("image", [None, ""])
def test_default_sandbox_is_docker(monkeypatch, image):
    monkeypatch.delenv("TOOLSMITH_UNSAFE_LOCAL", raising=False)
    if image is None:
        monkeypatch.delenv("TOOLSMITH_DOCKER_IMAGE", raising=False)
    else:
        monkeypatch.setenv("TOOLSMITH_DOCKER_IMAGE", image)
    assert environment.docker_image() == "toolsmith-local"


def test_docker_unavailable_aborts_before_first_model_call(monkeypatch, tmp_path):
    from toolsmithbench import runner
    from toolsmithbench.registry import load_task

    monkeypatch.delenv("TOOLSMITH_UNSAFE_LOCAL", raising=False)
    monkeypatch.setenv("TOOLSMITH_DOCKER_IMAGE", "missing-image")

    def unavailable(cmd, **kwargs):
        assert cmd[:2] == ["docker", "run"]
        return subprocess.CompletedProcess(cmd, 125, "", "image unavailable")

    def unexpected(*args, **kwargs):
        pytest.fail("tried a model before checking Docker")

    monkeypatch.setattr(subprocess, "run", unavailable)
    monkeypatch.setattr(runner.LLMAdapter, "chat", unexpected)
    spec = load_task(Path(__file__).parents[1] / "t05_seq_connected_region")
    with pytest.raises(RuntimeError, match="Docker"):
        runner.run_task(spec, "offline", None, tmp_path)
