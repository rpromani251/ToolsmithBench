"""Deterministic fixtures for exercising the comparison without model calls."""

import inspect
import json

from .instances import TASKS, solve
from .llm import LLMResponse


class SimulatedDrex:
    def decide(self, state, options, *, instructions):
        # Exercise three different choices. No inferred probabilities.
        choice = {TASKS[0]: "write_new", TASKS[1]: "inline", TASKS[2]: "reuse"}[state["task"]]
        if choice not in options:
            choice = "inline"
        return {
            "choice": choice,
            "probabilities": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_usd": "0",
        }


def connected(nodes, edges):
    seen = {nodes[0]}
    for _ in nodes:
        for a, b in edges:
            if a in seen or b in seen:
                seen.update((a, b))
    return seen == set(nodes)


CHECK = """
import json
answer = json.load(open('output.json'))
problem = json.load(open('data/problem.json'))
if 'path_nodes' in answer:
    assert connected(answer['path_nodes'], answer['path_edges'])
else:
    for nodes in answer.values():
        edges = [(u,v) for u in nodes for v in problem['adjacency'][str(u)] if u < v and v in nodes]
        assert connected(nodes, edges)
"""


class ScriptedGenerator:
    """Same solver and action protocol in every arm. Only the instruction varies."""

    def __init__(self, task):
        self.task = task

    def chat(self, messages, tools=None):
        if tools is None:
            return LLMResponse([], "inline", 0, 0)
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
            if result.get("returncode") != 0 or "PASS" not in result["stdout"]:
                raise ValueError("Scripted solution failed the workspace checks")
            return LLMResponse(
                [{"id": "end", "name": "submit", "arguments": {"explanation": "Checked."}}], "", 0, 0
            )

        choice = messages[0]["content"].rsplit("Assigned strategy: ", 1)[1].splitlines()[0]
        problem = json.loads((self.task.workspace_dir / "data/problem.json").read_text())
        answer = solve(self.task.task_id, problem)
        calls = []

        def call(action, **args):
            calls.append({"id": str(len(calls)), "name": action, "arguments": args})

        source = inspect.getsource(connected)
        if choice == "write_new":
            call(
                "register_tool",
                name="connected",
                code=source,
                description="Check connectivity on selected undirected edges.",
                tags=["connectivity"],
                example_usage="from library.connected.tool import connected",
                test_code="from tool import connected\nassert connected([0,1],[(0,1)])\nassert not connected([0,1],[])",
            )
        elif choice == "reuse":
            source = "from library.connected.tool import connected\n"
        call("write_file", path="output.json", content=json.dumps(answer))
        call("write_file", path="check.py", content=source + CHECK)
        call("execute_command", command="python3 check.py && python3 tools/validate.py")
        return LLMResponse(calls, "", 0, 0)
