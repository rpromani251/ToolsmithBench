"""Exercise real tool creation, composition and reuse without a model or API."""

import json

import httpx
import pytest
from click.testing import CliRunner

from toolsmithbench.cli import cli
from toolsmithbench.instances import TASKS, generate_batch, solve
from toolsmithbench.llm import LLMAdapter, LLMResponse
from toolsmithbench.reporting import load_results

CONNECTED = """def connected(nodes, edges):
    seen = {nodes[0]}
    for _ in nodes:
        for u, v in edges:
            if u in seen or v in seen:
                seen.update((u, v))
    return seen == set(nodes)
"""
PATH = """from library.connected.tool import connected

def simple_path(nodes, edges):
    degrees = [sum(v in e for e in edges) for v in nodes]
    return connected(nodes, edges) and sorted(degrees) == [1, 1] + [2] * (len(nodes) - 2)
"""
CHECK = """import json
from library.connected.tool import connected
answer = json.load(open("output.json"))
"""
GRID_CHECK = """from library.simple_path.tool import simple_path
adj = json.load(open("data/problem.json"))["adjacency"]
def edges(nodes):
    return [(u, v) for u in nodes for v in adj[str(u)] if u < v and v in nodes]
fridge, corridor = answer["fridge_cells"], answer["corridor_cells"]
assert connected(fridge, edges(fridge))
assert simple_path(corridor, edges(corridor))
"""


def _script(folder, enabled):
    episodes = iter(TASKS)

    def chat(self, messages, tools):
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
            assert result["returncode"] == 0, result
            assert "PASS" in result["stdout"]
            return LLMResponse([{"id": "end", "name": "submit", "arguments": {}}], "", 0, 0)

        task = next(episodes)
        assert len(tools) == (7 if enabled else 5)
        assert ("register_tool" in messages[0]["content"]) == enabled
        problem = json.loads((folder / task / "workspace/data/problem.json").read_text())
        calls = []

        def call(action, **args):
            calls.append({"id": str(len(calls)), "name": action, "arguments": args})

        call("write_file", path="output.json", content=json.dumps(solve(task, problem)))
        command = "python3 tools/validate.py"
        if enabled and task != TASKS[0]:
            call("browse_library")
            check = (
                GRID_CHECK
                if task == TASKS[2]
                else 'assert connected(answer["path_nodes"], answer["path_edges"])'
            )
            call("write_file", path="check.py", content=CHECK + check)
            command = "python3 check.py && " + command
        if enabled and task != TASKS[2]:
            name, code = ("connected", CONNECTED) if task == TASKS[0] else ("simple_path", PATH)
            call(
                "register_tool",
                name=name,
                code=code,
                description=f"Check graph property {name}",
                tags=["graph"],
                example_usage=f"from library.{name}.tool import {name}",
                test_code=f"from tool import {name}\nassert {name}([1, 2], [(1, 2)])\nassert not {name}([1, 2], [])",
            )
        if not enabled:
            command = "test ! -e library && " + command
        call("execute_command", command=command)
        return LLMResponse(calls, "", 0, 0)

    return chat


def test_scripted_tool_sequence(tmp_path, monkeypatch):
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("Unexpected HTTP"))
    monkeypatch.setattr("toolsmithbench.cli._approve", lambda *a: None)
    root = tmp_path / "batch"
    generate_batch(root, 91, 1, "constrained")
    folder = root / "constrained-91"
    client = CliRunner()
    for enabled in (True, False):
        monkeypatch.setattr(LLMAdapter, "chat", _script(folder, enabled))
        out = tmp_path / ("on" if enabled else "off")
        args = [
            "run-sequence",
            "--instance-dir",
            str(folder),
            "--tasks",
            ",".join(TASKS),
            "--output-dir",
            str(out),
            "--model",
            "scripted",
            "--no-confidence",
        ]
        result = client.invoke(cli, args if enabled else [*args, "--no-library"])
        rows = load_results(out)
        assert result.exit_code == 0 and len(rows) == 3, (
            result.output,
            result.exception,
        )
        assert all(r["passed"] and r["steps"] == 2 and not r["tools_rejected"] for r in rows), (
            result.output
        )
        assert [r["tools_authored"] for r in rows] == ([1, 1, 0] if enabled else [0] * 3)
        assert [r["tools_reused"] for r in rows] == ([0, 1, 2] if enabled else [0] * 3)

    result = client.invoke(
        cli,
        [
            "report",
            "--results-dir",
            str(tmp_path),
            "--lib-on-dir",
            str(tmp_path / "on"),
            "--lib-off-dir",
            str(tmp_path / "off"),
        ],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads((tmp_path / "reports/statistics.json").read_text())
    assert len(stats["pairs"]) == 3
    assert all(p["n"] == 1 and p["delta"] == 0 for p in stats["pairs"])
