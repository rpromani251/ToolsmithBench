"""A finite, deterministic tooling experiment on the sequence connectivity checks.

All candidate programs are trusted local functions. No model output is executed.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from decimal import Decimal
from itertools import product

from .drex import MODEL, DecisionError, NaceSession
from .instances import TASKS, evaluate_solution, make_problem, solve

LIBRARIES = ("empty", "grid8", "generic")
DESCRIPTIONS = {
    TASKS[0]: "8-column grid. Check the service region using all adjacent selected cells.",
    TASKS[1]: "Undirected graph. Check the inspection route using only the submitted path edges.",
    TASKS[2]: "10-column grid. Check the fridge and corridor separately using adjacent selected cells.",
}


def _inline(nodes, edges):
    reached = {nodes[0]}
    for _ in nodes:
        for a, b in edges:
            if a in reached or b in reached:
                reached.update((a, b))
    return reached == set(nodes)


def _connected(nodes, edges):
    neighbors = {v: [] for v in nodes}
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        for v in neighbors[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(nodes)


def _test_connected():
    assert _connected([0, 2], [(0, 2)])
    assert not _connected([0, 2], [])


def _grid8(nodes, edges):
    def adjacent(a, b):
        return abs(a // 8 - b // 8) + abs(a % 8 - b % 8) == 1

    return _inline(nodes, [(a, b) for a in nodes for b in nodes if a < b and adjacent(a, b)])


def _size(*functions):
    return sum(len(inspect.getsource(f).encode()) for f in functions)


# Identical call sites and input conversion are excluded for all three actions.
BYTES = {"write_new": _size(_connected, _test_connected), "inline": _size(_inline), "reuse": 0}
CHECKERS = {"inline": _inline, "generic": _connected, "grid8": _grid8}


@dataclass(frozen=True)
class Case:
    task: str
    seed: int
    profile: str
    public_input: dict
    passes: dict[str, bool]
    positive: int
    negative: int


def _checks(task, problem):
    """Produce positive and negative connectivity probes, ignoring unrelated constraints."""
    answer = solve(task, problem)
    if answer is None or not evaluate_solution(task, problem, answer)["passed"]:
        raise ValueError("Failed to validate the reference solution")
    if task == TASKS[1]:
        edges = answer["path_edges"]
        mid = len(edges) // 2
        for chosen in (edges, edges[:mid] + edges[mid + 1 :]):
            yield answer["path_nodes"], chosen, {**answer, "path_edges": chosen}, "connected"
        return

    width = problem["grid_cols"]
    fields = (
        {"selected_cells": "connected"}
        if task == TASKS[0]
        else {"fridge_cells": "fridge_connected", "corridor_cells": "corridor_connected"}
    )
    for field, name in fields.items():
        probes = [answer[field]]
        if field != "corridor_cells":
            probes.extend([[0, width], [0, 1, 3, 4]])
        else:
            # Keep the dock in the node set to isolate the connectivity requirement.
            probes.append([problem["dock_cell"], problem["station_cell"]])
        for nodes in probes:
            edges = [(u, v) for u in nodes for v in problem["adjacency"][str(u)] if u < v and v in nodes]
            yield nodes, edges, {**answer, field: nodes}, name


def prepare(seed: int, profile: str, horizon: int) -> list[Case]:
    """Compute every local outcome once, before making any approved decisions."""
    if seed < 0 or not 1 <= horizon <= len(TASKS):
        raise ValueError("Invalid seed or horizon")
    _test_connected()
    cases = []
    for task in TASKS[:horizon]:
        problem = make_problem(task, seed, profile)
        passed = dict.fromkeys(CHECKERS, True)
        labels = []
        for nodes, edges, answer, name in _checks(task, problem):
            checks = evaluate_solution(task, problem, answer)["checks"]
            expected = next(c["passed"] for c in checks if c["name"] == name)
            labels.append(expected)
            for key, checker in CHECKERS.items():
                passed[key] &= checker(nodes, edges) == expected
        if set(labels) != {True, False} or not passed["generic"] or not passed["inline"]:
            raise ValueError(f"Invalid reference checks for {task}")
        public = {k: v for k, v in problem.items() if k not in ("adjacency", "node_labels")}
        cases.append(Case(task, seed, profile, public, passed, sum(labels), labels.count(False)))
    return cases


def _options(library):
    choices = {
        "inline": "Check reachability by repeated edge scans for this task only.",
        "write_new": "Test and save a general undirected graph traversal for this and all later tasks.",
    }
    if library != "empty":
        choices["reuse"] = (
            "Use the saved 8-column grid traversal. It infers edges from cell IDs and ignores supplied edges."
            if library == "grid8"
            else "Use the saved traversal over the supplied undirected edges."
        )
    return choices


def _rollout(cases, library, actions):
    """Branches share immutable test outcomes and have separate library state."""
    passed = 0
    for case, action in zip(cases, actions, strict=True):
        if action == "write_new":
            library = "generic"
        checker = "inline" if action == "inline" else library
        passed += case.passes[checker]
    return {"actions": list(actions), "passed": passed, "source_bytes": sum(BYTES[a] for a in actions)}


def _rank(outcome):
    return -outcome["passed"], outcome["source_bytes"]


def _best_completions(cases, library):
    """Find the best legal continuation conditional on each first action."""
    best = {}
    for actions in product(BYTES, repeat=len(cases)):
        if (
            library == "empty"
            and "reuse" in actions
            and "write_new" not in actions[: actions.index("reuse")]
        ):
            continue
        outcome = _rollout(cases, library, actions)
        first = actions[0]
        if first not in best or _rank(outcome) < _rank(best[first]):
            best[first] = outcome
    return best


def _scripted(library, remaining):
    if library == "generic" or (library == "grid8" and remaining[0].task == TASKS[0]):
        return "reuse"
    return "write_new" if len(remaining) * BYTES["inline"] > BYTES["write_new"] else "inline"


def run(cases: list[Case], initial: str, session: NaceSession | None = None) -> dict:
    if not cases or len(cases) > 3 or initial not in LIBRARIES:
        raise ValueError("Invalid pilot configuration")
    n = len(cases)
    greedy = "inline" if initial == "empty" else "reuse"
    metadata = {
        "source": MODEL if session is not None else "scripted",
        "seed": cases[0].seed,
        "profile": cases[0].profile,
        "initial_library": initial,
        "horizon": n,
        "continuation": "reuse_else_inline",
        "source_bytes_per_action": BYTES,
    }
    decisions, actions = [], []
    library = initial
    for i, case in enumerate(cases):
        remaining = cases[i:]
        options = _options(library)
        state = {
            "task": case.task,
            "public_input": case.public_input,
            "tasks_including_current": [DESCRIPTIONS[c.task] for c in remaining],
            "helper": library,
            "source_bytes": BYTES,
            "contract": "Determine whether all selected nodes are connected. Each probe supplies a "
            "nonempty set of nodes and undirected edges between them. A task passes only "
            "if every probe is classified correctly. Inline leaves saved tools unchanged. "
            "Writing a tool replaces the saved helper. Reuse requires an existing helper.",
        }
        if session is None:
            result = {
                "choice": _scripted(library, remaining),
                "probabilities": None,
                "estimated_usd": "0",
                "decision_ms": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }
        else:
            try:
                result = session.decide(state, options)
            except DecisionError:
                # The final attempt can be billable even if no response reached us.
                return {**metadata, "invalid": True, "attempts": i + 1, "decisions": decisions}
        branches = {}
        for action in options:
            continuation = "reuse" if library != "empty" or action == "write_new" else "inline"
            schedule = [action] + [continuation] * (len(remaining) - 1)
            branches[action] = _rollout(remaining, library, schedule)
            branches[action]["current_passed"] = bool(_rollout([case], library, [action])["passed"])
        completions = _best_completions(remaining, library)
        best_rank = min(map(_rank, completions.values()))
        optimal = [a for a in options if _rank(completions[a]) == best_rank]
        digest = hashlib.sha256(json.dumps([state, options], sort_keys=True).encode()).hexdigest()
        decisions.append(
            {
                **result,
                "task": case.task,
                "library_before": library,
                "state_sha256": digest,
                "options": options,
                "counterfactuals": branches,
                "best_completions": completions,
                "optimal_actions": optimal,
                "positive_probes": case.positive,
                "negative_probes": case.negative,
            }
        )
        actions.append(result["choice"])
        if result["choice"] == "write_new":
            library = "generic"

    return {
        **metadata,
        "optimal_decisions": sum(d["choice"] in d["optimal_actions"] for d in decisions),
        "decisions": decisions,
        "selected": _rollout(cases, initial, actions),
        "baselines": {
            "inline": _rollout(cases, initial, ["inline"] * n),
            "reuse_else_inline": _rollout(cases, initial, [greedy] * n),
            "write_then_reuse": _rollout(cases, initial, ["write_new"] + ["reuse"] * (n - 1)),
        },
        "best_schedule": min(decisions[0]["best_completions"].values(), key=_rank),
        "estimated_usd": format(sum(Decimal(d["estimated_usd"]) for d in decisions), "f"),
        "decision_ms": round(sum(d["decision_ms"] for d in decisions), 3),
        "input_tokens": sum(d["input_tokens"] for d in decisions),
        "output_tokens": sum(d["output_tokens"] for d in decisions),
    }
