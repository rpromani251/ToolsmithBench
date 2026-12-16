"""Deterministic connectivity instances and independent SAT + oracle checks."""

from __future__ import annotations

import json
import random
import runpy
import tempfile
from itertools import combinations, pairwise
from pathlib import Path

from pysat.card import CardEnc
from pysat.formula import IDPool
from pysat.solvers import Glucose3

TASKS = ("t05_seq_connected_region", "t06_seq_inspection_path", "t07_seq_warehouse_layout")
PROFILES = ("standard", "constrained")
TEMPLATES = Path(__file__).resolve().parents[1] / "tasks"


def _grid(rows, cols):
    return {
        i: [
            r * cols + c
            for r, c in (
                (i // cols - 1, i % cols),
                (i // cols + 1, i % cols),
                (i // cols, i % cols - 1),
                (i // cols, i % cols + 1),
            )
            if 0 <= r < rows and 0 <= c < cols
        ]
        for i in range(rows * cols)
    }


def _grow(rng, adj, cells, size, forbidden):
    while len(cells) < size:
        border = {v for u in cells for v in adj[u]} - cells - forbidden
        cells.add(rng.choice(sorted(border)))
    return cells


def _inspection(rng, constrained):
    """Plant a simple route, attach remaining nodes and add alternative edges."""
    nodes = list(range(30))
    rng.shuffle(nodes)
    length = rng.randint(19, 24) if constrained else rng.randint(13, 18)
    route = nodes[:length]
    edges = {tuple(sorted(edge)) for edge in pairwise(route)}
    for i in range(length, len(nodes)):
        edges.add(tuple(sorted((nodes[i], rng.choice(nodes[:i])))))
    candidates = sorted(set(combinations(range(30), 2)) - edges)
    edges.update(rng.sample(candidates, (45 if constrained else 55) - len(edges)))
    adjacency = {str(i): [] for i in range(30)}
    for u, v in sorted(edges):
        adjacency[str(u)].append(v)
        adjacency[str(v)].append(u)
    return {
        "num_nodes": 30,
        "edges": [list(e) for e in sorted(edges)],
        "adjacency": adjacency,
        "source": route[0],
        "target": route[-1],
        "checkpoints": sorted(rng.sample(route[1:-1], 12 if constrained else 8)),
        "node_labels": {str(i): f"Station_{i}" for i in range(30)},
    }


def _warehouse(rng, adj):
    """Plant a bent path and a connected strip along its outside corner."""
    across = rng.randint(2, 7)
    down = 9 - across
    row, col = rng.randint(1, 9 - down), rng.randint(0, 8 - across)
    corner = col + across
    flip_r, flip_c, transpose = (rng.choice([True, False]) for _ in range(3))

    def cell(r, c):
        if transpose:
            r, c = c, r
        return (9 - r if flip_r else r) * 10 + (9 - c if flip_c else c)

    path = [cell(row, c) for c in range(col, corner + 1)]
    path.extend(cell(r, corner) for r in range(row + 1, row + down + 1))
    strip = {cell(row - 1, c) for c in range(col, corner + 2)}
    strip.update(cell(r, corner + 1) for r in range(row, row + down + 1))
    return path, _grow(rng, adj, strip, 18, set(path))


def make_problem(task: str, seed: int, profile: str) -> dict:
    if task not in TASKS or profile not in PROFILES:
        raise ValueError("Unknown task or profile")
    rng = random.Random(f"v1/{task}/{profile}/{seed}")
    constrained = profile == "constrained"
    if task == TASKS[1]:
        return _inspection(rng, constrained)

    side = 8 if task == TASKS[0] else 10
    adj = _grid(side, side)
    data = {
        "grid_rows": side,
        "grid_cols": side,
        "num_cells": len(adj),
        "adjacency": {str(v): neighbors for v, neighbors in adj.items()},
    }
    if task == TASKS[0]:
        region = _grow(rng, adj, {rng.randrange(len(adj))}, 20, set())
        data.update(target_size=20, required_cells=sorted(rng.sample(sorted(region), 5)))
        occupied = region
    else:
        path, fridge = _warehouse(rng, adj)
        data.update(
            dock_cell=path[0],
            station_cell=path[-1],
            fridge_size=18,
            corridor_size=10,
            required_fridge_cells=sorted(rng.sample(sorted(fridge), 4)),
        )
        occupied = fridge | set(path)
    data["blocked_cells"] = sorted(rng.sample(sorted(adj.keys() - occupied), 18 if constrained else 8))
    return data


def _exact(solver, pool, literals, count, *, when=None):
    if not 0 <= count <= len(literals):
        clauses = [[]]
    else:
        clauses = CardEnc.equals(lits=literals, bound=count, vpool=pool).clauses
    for clause in clauses:
        solver.add_clause(clause if when is None else [-when, *clause])


def _connected_set(solver, pool, adj, size, required, blocked):
    """Require every selected cell to reach the fixed root in at most size-1 hops."""
    selected = {v: pool.id() for v in adj}
    _exact(solver, pool, list(selected.values()), size)
    for v in required:
        solver.add_clause([selected[v]])
    for v in blocked:
        solver.add_clause([-selected[v]])
    reached = {required[0]: selected[required[0]]}
    for _ in range(size - 1):
        current = {}
        for v, neighbors in adj.items():
            parents = [reached[u] for u in [v, *neighbors] if u in reached]
            if parents:
                current[v] = pool.id()
                solver.add_clause([-current[v], selected[v]])
                solver.add_clause([-current[v], *parents])
        reached = current
    for v, literal in selected.items():
        solver.add_clause([-literal, reached[v]] if v in reached else [-literal])
    return selected


def _solve_inspection(solver, pool, problem):
    endpoints = {problem["source"], problem["target"]}
    selected = {v: pool.id() for v in range(problem["num_nodes"])}
    edges = {tuple(e): pool.id() for e in problem["edges"]}
    for v in endpoints.union(problem["checkpoints"]):
        solver.add_clause([selected[v]])
    for v, literal in selected.items():
        incident = [var for edge, var in edges.items() if v in edge]
        for var in incident:
            solver.add_clause([-var, literal])
        _exact(solver, pool, incident, 1 if v in endpoints else 2, when=literal)

    # Degree constraints allow extra disjoint cycles. Cut them using the
    # chosen edges, never the adjacency of the original graph.
    while solver.solve():
        model = set(solver.get_model())
        chosen = [e for e, var in edges.items() if var in model]
        route = [problem["source"]]
        while route[-1] != problem["target"]:
            route.append(next(v for edge in chosen if route[-1] in edge for v in edge if v not in route))
        if len(chosen) == len(route) - 1:
            return {"path_nodes": route, "path_edges": [list(e) for e in pairwise(route)]}
        solver.add_clause([-edges[e] for e in chosen if e[0] not in route])
    return None


def solve(task: str, problem: dict) -> dict | None:
    """Solve from public constraints alone. No planted solution is supplied."""
    pool = IDPool()
    with Glucose3() as solver:
        if task == TASKS[1]:
            return _solve_inspection(solver, pool, problem)
        adj = _grid(problem["grid_rows"], problem["grid_cols"])
        blocked = problem["blocked_cells"]
        if task == TASKS[0]:
            cells = _connected_set(
                solver, pool, adj, problem["target_size"], problem["required_cells"], blocked
            )
            sets = {"selected_cells": cells}
        elif task == TASKS[2]:
            endpoints = [problem["dock_cell"], problem["station_cell"]]
            fridge = _connected_set(
                solver, pool, adj, problem["fridge_size"], problem["required_fridge_cells"], blocked
            )
            path = _connected_set(solver, pool, adj, problem["corridor_size"], endpoints, blocked)
            for v, neighbors in adj.items():
                solver.add_clause([-path[v], -fridge[v]])
                solver.add_clause([-path[v], *(fridge[u] for u in neighbors)])
                # The oracle counts every adjacent corridor cell as a neighbor.
                _exact(
                    solver, pool, [path[u] for u in neighbors], 1 if v in endpoints else 2, when=path[v]
                )
            sets = {"fridge_cells": fridge, "corridor_cells": path}
        else:
            raise ValueError("Unknown task")
        if not solver.solve():
            return None
        model = set(solver.get_model())
        return {key: [v for v, var in cells.items() if var in model] for key, cells in sets.items()}


def ground_truth(task, problem):
    fields = json.loads((TEMPLATES / task / "oracle/ground_truth.json").read_text())
    return {key: problem[key] for key in fields}


def evaluate_solution(task: str, problem: dict, answer: dict) -> dict:
    """Cross-check against the original trusted oracle, never code from a data bundle."""
    if task not in TASKS:
        raise ValueError("Unknown task")
    verify = runpy.run_path(str(TEMPLATES / task / "oracle/verifier.py"))["verify"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "output.json").write_text(json.dumps(answer))
        truth = root / "ground_truth.json"
        truth.write_text(json.dumps(ground_truth(task, problem)))
        return verify(root, truth)


def validate_solution(task: str, problem: dict, answer: dict) -> None:
    if not evaluate_solution(task, problem, answer)["passed"]:
        raise ValueError(f"{task} oracle rejected the SAT witness")


def _json(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _files(task, instance_id, profile, problem):
    """Use only the tracked template assets. Never copy outputs, caches or other instances."""
    template = TEMPLATES / task
    instructions = (template / "workspace/instructions.md").read_text()
    if task == TASKS[1]:
        instructions = instructions.replace("55 edges", f"{len(problem['edges'])} edges")
        instructions = instructions.replace("8 checkpoint", f"{len(problem['checkpoints'])} checkpoint")
    metadata = (template / "task.yaml").read_text().rstrip()
    metadata += f"\ninstance_id: {instance_id}\ndifficulty: {profile}\n"
    files = {
        "task.yaml": metadata.encode(),
        "workspace/instructions.md": instructions.encode(),
        "workspace/data/problem.json": _json(problem),
        "oracle/ground_truth.json": _json(ground_truth(task, problem)),
        "oracle/verifier.py": (template / "oracle/verifier.py").read_bytes(),
    }
    for tool in sorted((template / "workspace/tools").glob("*.py")):
        files[f"workspace/tools/{tool.name}"] = tool.read_bytes()
    return files


def _check(task, problem):
    solution = solve(task, problem)
    if solution is None:
        raise ValueError(f"{task} is UNSAT")
    validate_solution(task, problem, solution)


def generate_batch(output: Path, seed: int, count: int, difficulty: str) -> int:
    """Publish the complete verified batch atomically into a new directory."""
    if output.exists():
        raise ValueError(f"Destination already exists: {output}")
    if seed < 0 or count < 1 or difficulty not in (*PROFILES, "both"):
        raise ValueError("Invalid generation parameters")
    profiles = PROFILES if difficulty == "both" else (difficulty,)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "batch"
        names = []
        for profile in profiles:
            for number in range(seed, seed + count):
                name = f"{profile}-{number}"
                names.append(name)
                for task in TASKS:
                    problem = make_problem(task, number, profile)
                    _check(task, problem)
                    for relative, content in _files(task, name, profile, problem).items():
                        path = staging / name / task / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(content)
        (staging / "manifest.json").write_bytes(_json({"version": 1, "sequences": sorted(names)}))
        staging.rename(output)
    return len(names) * len(TASKS)


def verify_sequence(folder: Path) -> int:
    profile, _, seed = folder.name.partition("-")
    if profile not in PROFILES or not seed.isdecimal() or seed != str(int(seed)):
        raise ValueError(f"Invalid instance directory: {folder}")
    if {p.name for p in folder.iterdir() if p.is_dir()} != set(TASKS):
        raise ValueError(f"Expected exactly three sequence tasks in {folder}")
    for task in TASKS:
        base = folder / task
        problem = make_problem(task, int(seed), profile)
        files = _files(task, folder.name, profile, problem)
        for relative, expected in files.items():
            if (base / relative).read_bytes() != expected:
                raise ValueError(f"Instance mismatch: {base / relative}")
        # No extra agent inputs or oracle code should be present.
        for path in base.rglob("*"):
            if path.is_symlink() or (path.is_file() and str(path.relative_to(base)) not in files):
                raise ValueError(f"Unexpected instance file: {path}")
        _check(task, problem)
    return len(TASKS)


def verify_batch(folder: Path) -> int:
    manifest = json.loads((folder / "manifest.json").read_text())
    names = sorted(p.name for p in folder.iterdir() if p.is_dir())
    if not names or manifest != {"version": 1, "sequences": names}:
        raise ValueError("Incomplete or incompatible instance manifest")
    return sum(verify_sequence(folder / name) for name in names)
