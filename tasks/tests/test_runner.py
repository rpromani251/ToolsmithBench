"""Offline runner regressions using real workspaces, libraries, traces and verifiers."""

from pathlib import Path

import pytest

from toolsmithbench import runner
from toolsmithbench.library import ToolLibrary
from toolsmithbench.llm import LLMResponse
from toolsmithbench.registry import load_task
from toolsmithbench.tracer import TraceLog

TASK = Path(__file__).parents[1] / "t05_seq_connected_region"


def reply(*calls, text=""):
    return LLMResponse([
        {"id": f"call_{i}", "name": name, "arguments": args}
        for i, (name, args) in enumerate(calls)
    ], text, 1, 1)


SUBMIT = ("submit", {"explanation": "done"})


@pytest.fixture
def library(tmp_path):
    return ToolLibrary(tmp_path / "store")


@pytest.fixture
def simulate(monkeypatch, tmp_path, library):
    def run(*responses, confidence=False):
        responses = iter(responses)
        messages_seen = []

        def chat(self, messages, tools=None):
            messages_seen.append(messages.copy())
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(runner.LLMAdapter, "chat", chat)
        monkeypatch.setattr(runner.time, "sleep", lambda _: None)
        scores = runner.run_task(load_task(TASK), "offline", library, tmp_path, confidence)
        events = TraceLog.read_trace(next((tmp_path / "traces").glob("*.jsonl")))
        return scores, events, messages_seen

    return run


def test_mount_is_not_reuse(library, simulate):
    library.register("conn_encoder", "def encode(): pass", "connectivity",
                     example_usage="from library.conn_encoder.tool import encode",
                     created_by_task="previous")
    scores, _, _ = simulate(reply(SUBMIT))
    assert scores["tools_reused"] == 0


@pytest.mark.parametrize("source,expected", [
    ("from library.conn_encoder.tool import encode", 1),
    ("import library.conn_encoder.tool as c", 1),
    ("# from library.conn_encoder.tool import encode", 0),
    ("s = 'library/conn_encoder/tool.py'", 0),
    ("import library.sat_solver.tool", 0),
    ("import importlib\nimportlib.import_module('library.conn_encoder.tool')", 1),
])
def test_import_evidence(library, simulate, source, expected):
    for name in ("sat", "conn_encoder"):
        library.register(name, "def encode(): pass", "example", created_by_task="previous")
    scores, _, _ = simulate(reply(("write_file", {"path": "solve.py", "content": source}), SUBMIT))
    assert scores["tools_reused"] == expected


@pytest.mark.parametrize("command", [
    'python3 -c "from library.conn_encoder.tool import encode"',
    "python3 - <<'PY'\nfrom library.conn_encoder.tool import encode\nPY",
    "true && python3 -c '" + "x=1;" * 60 + "import library.conn_encoder.tool'",
])
def test_inline_import(library, simulate, command):
    library.register("conn_encoder", "def encode(): pass", "example", created_by_task="previous")
    scores, _, _ = simulate(reply(("execute_command", {"command": command}), SUBMIT))
    assert scores["tools_reused"] == 1
    assert scores["tools_inspired"] == 0


def test_source_read_is_inspiration_only(library, simulate):
    for name in ("sat", "sat_solver"):
        library.register(name, "x=1", "example", created_by_task="previous")
    scores, _, _ = simulate(reply(("read_file", {"path": "library/sat_solver/tool.py"}), SUBMIT))
    assert (scores["tools_reused"], scores["tools_inspired"]) == (0, 1)


@pytest.mark.parametrize("action,expected", [
    (("write_file", {"path": "solve.py", "content": "import library.foo.tool"}), (1, 0)),
    (("read_file", {"path": "library/foo/tool.py"}), (0, 1)),
])
def test_registration_update_keeps_mounted_evidence(library, simulate, action, expected):
    library.register("foo", "x=1", "old", created_by_task="previous")
    update = ("register_tool", {"name": "foo", "description": "edited", "code": "x=2"})
    scores, _, _ = simulate(reply(action, update, SUBMIT))
    assert (scores["tools_reused"], scores["tools_inspired"]) == expected


def test_reuse_tracks_distinct_instances_of_one_task(library, tmp_path, monkeypatch):
    task = load_task(TASK)
    register = ("register_tool", {"name": "foo", "description": "helper", "code": "x=1"})
    use = ("write_file", {"path": "solve.py", "content": "import library.foo.tool"})
    replies = iter([reply(register, use, SUBMIT), reply(use, SUBMIT), reply(use, SUBMIT)])
    monkeypatch.setattr(runner.LLMAdapter, "chat", lambda *a, **kw: next(replies))
    counts = []
    for instance in ("standard-1", "standard-2", "standard-3"):
        task.instance_id = instance
        scores = runner.run_task(task, "offline", library, tmp_path, False)
        assert scores["task_id"] == task.task_id
        counts.append(scores["tools_reused"])
    assert counts == [0, 1, 1]
    entry, = library.snapshot()["tools"]
    assert entry["times_reused"] == 2
    assert len(set(entry["reused_in_tasks"])) == 2


def assert_complete(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
            pending = {call["id"] for call in message.get("tool_calls", [])}
    assert not pending


def test_random_trim_keeps_complete_calls():
    import random

    rng = random.Random(2026)
    begins = []
    for _ in range(200):
        messages = [{"role": "system"}, {"role": "user", "content": "Begin"}]
        for step in range(rng.randint(12, 60)):
            calls = [{"id": f"{step}-{i}"} for i in range(rng.randint(1, 3))]
            messages.append({"role": "assistant", "tool_calls": calls})
            messages.extend({"role": "tool", "tool_call_id": c["id"]} for c in calls)
        runner._trim_messages(messages)
        assert len(messages) <= runner.MAX_CONTEXT_MESSAGES + 1
        assert_complete(messages)
        begins.append(messages[1].get("content"))
    assert begins == ["Begin"] * 200


def test_confidence_requests_keep_complete_calls(simulate):
    read = ("read_file", {"path": "instructions.md"})
    register = ("register_tool", {"name": "foo", "description": "example", "code": "x=1"})
    confidence = reply(text="CONFIDENCE: 90")
    _, _, calls = simulate(confidence, reply(read, read, read), reply(register, read),
                           confidence, reply(SUBMIT, read), confidence, confidence=True)
    assert len(calls) == 6
    for request in calls:
        assert_complete(request)


def test_fatal_error_is_invalid(simulate, tmp_path):
    with pytest.raises(RuntimeError, match="offline failure"):
        simulate(RuntimeError("offline failure"), RuntimeError("offline failure"))
    events = TraceLog.read_trace(next((tmp_path / "traces").glob("*.jsonl")))
    assert "llm_error_fatal" in {e["event_type"] for e in events}
    assert "scores" not in {e["event_type"] for e in events}


def test_report_excludes_fatal_and_resets_appended_runs(tmp_path):
    from toolsmithbench.reporting import load_results

    path = tmp_path / "traces" / "runs.jsonl"
    for task in ("ok", "fatal", "incomplete"):
        trace = TraceLog(task, "offline", path)
        if task == "fatal":
            trace.log("llm_error_fatal", {"step": 15})
        if task != "incomplete":
            trace.log("scores", {"passed": True})
        trace.finalize()
    assert [s["task_id"] for s in load_results(tmp_path)] == ["ok"]


def test_trim_does_not_duplicate_kickoff():
    kickoff = {"role": "user", "content": "Begin working"}
    messages = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}, kickoff]
    messages.extend({"role": "assistant"} for _ in range(28))
    runner._trim_messages(messages)
    assert messages.count(kickoff) == 1


@pytest.mark.parametrize("text,expected", [
    ("On a 0–100 scale I'd say 85", None),
    ("Step 1: investigate", None),
    ("Not sure", None),
    ("CONFIDENCE: 101", None),
    ("CONFIDENCE: 87.5", None),
    ("CONFIDENCE: 15\nmore text", None),
    ("Step 1: verify\nCONFIDENCE: 85\n", 85),
    ("CONFIDENCE: 0", 0),
    ("CONFIDENCE: 100", 100),
])
def test_confidence_requires_final_line(text, expected):
    assert runner.parse_confidence(text) == expected


def test_all_checkpoints_request_structured_confidence(simulate):
    register = ("register_tool", {"name": "foo", "description": "example", "code": "x=1"})
    scores, events, requests = simulate(
        reply(text="CONFIDENCE: 20"), reply(register), reply(text="CONFIDENCE: 50"),
        reply(SUBMIT), reply(text="0-100 scale\nCONFIDENCE: 80"), confidence=True,
    )
    assert all("CONFIDENCE:" in messages[-1]["content"] for messages in requests[::2])
    assert [e["data"]["confidence"] for e in events if e["event_type"] == "confidence_checkpoint"] == [20, 50, 80]
    assert scores["confidence_submission"] == 80


def test_failed_registration_not_authored(simulate):
    register = ("register_tool", {
        "name": "bad", "description": "fails", "code": "x=1", "test_code": "assert False",
    })
    scores, events, _ = simulate(reply(register, SUBMIT))
    assert scores["tools_authored"] == 0
    assert scores["tools_rejected"] == 1
    kinds = [e["event_type"] for e in events]
    assert "tool_registered" not in kinds
    assert kinds.count("tool_registration_rejected") == 1


def test_unverified_registration_still_counts(simulate):
    register = ("register_tool", {"name": "good", "description": "ok", "code": "x=1"})
    scores, _, _ = simulate(reply(register, SUBMIT))
    assert scores["tools_authored"] == 1
    assert scores["tools_rejected"] == 0


def test_oracle_trace_flag_before_truncation(simulate):
    calls = [("execute_command", {"command": "echo " + "x" * 220 + word})
             for word in ("ORACLE", "ground_truth", "normal")]
    _, events, _ = simulate(reply(*calls, SUBMIT))
    assert len([e for e in events if e["event_type"] == "oracle_reference"]) == 2


def test_offline_t05_cli_smoke(monkeypatch, tmp_path):
    """Exercise the Click entry point without any provider or provider credentials."""
    import httpx
    from click.testing import CliRunner

    from toolsmithbench.cli import cli

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("unexpected HTTP"))
    monkeypatch.setattr("toolsmithbench.cli._approve", lambda *a: None)
    # A connected region for the fixed t05 workspace, used as a known-good fixture.
    command = """python3 - <<'PYTHON'
import json
from library.solution_validator.tool import validate_assignment
cells = [24,32,40,48,56,33,34,41,42,43,50,57,58,59,60,61,62,63,55,47]
problem = json.load(open("data/problem.json"))
required = [[cell + 1] for cell in problem["required_cells"]]
assert validate_assignment(required, [cell + 1 for cell in cells])["valid"]
json.dump({"selected_cells": cells, "feasible": True}, open("output.json", "w"))
PYTHON"""
    register = ("register_tool", {
        "name": "grid_id", "description": "Row-major cell index",
        "code": "def index(row, col, width): return row * width + col",
        "test_code": "from tool import index\nassert index(3, 0, 8) == 24",
    })
    responses = iter([
        reply(text="CONFIDENCE: 70"),
        reply(("execute_command", {"command": command})),
        reply(register), reply(text="CONFIDENCE: 95"),
        reply(SUBMIT), reply(text="CONFIDENCE: 90"),
    ])
    monkeypatch.setattr(runner.LLMAdapter, "chat", lambda *a, **kw: next(responses))
    result = CliRunner().invoke(cli, [
        "run", "--task", TASK.name, "--model", "offline", "--output-dir", str(tmp_path),
    ])
    assert result.exit_code == 0, result.exception
    events = TraceLog.read_trace(next((tmp_path / "traces").glob("*.jsonl")))
    assert events[-1]["event_type"] == "trace_end"
    scores = next(e["data"] for e in events if e["event_type"] == "scores")
    assert scores["passed"] is True
    assert scores["tools_authored"] == scores["tools_reused"] == 1
    assert scores["tools_rejected"] == scores["tools_inspired"] == 0
    assert scores["confidence_preflight"] == 70
    assert scores["confidence_submission"] == 90


def test_incomplete_tool_turn_is_counted_and_feedback_precedes_next_action(simulate):
    bad = LLMResponse([], "", 20, 400, generation_error="length")
    scores, events, seen = simulate(bad, reply(SUBMIT))
    assert scores["steps"] == 2 and scores["total_tokens"] == 422
    assert [e["data"]["tool"] for e in events if e["event_type"] == "action"] == ["submit"]
    assert any(e["event_type"] == "generation_error" for e in events)
    assert seen[1][-1]["role"] == "user" and "shorter" in seen[1][-1]["content"]
