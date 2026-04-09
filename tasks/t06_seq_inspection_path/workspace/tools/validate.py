"""Validate an inspection route against problem constraints."""

import json
import sys
from collections import deque
from pathlib import Path


def validate():
    problem = json.loads(Path("data/problem.json").read_text())
    try:
        output = json.loads(Path("output.json").read_text())
    except FileNotFoundError:
        print("FAIL: output.json not found")
        return False

    source = problem["source"]
    target = problem["target"]
    checkpoints = set(problem["checkpoints"])
    valid_edges = {(min(u, v), max(u, v)) for u, v in problem["edges"]}

    path_nodes = output.get("path_nodes", [])
    path_edges = output.get("path_edges", [])
    path_node_set = set(path_nodes)

    errors = []

    # Check source and target
    if source not in path_node_set:
        errors.append(f"Source {source} not on path")
    if target not in path_node_set:
        errors.append(f"Target {target} not on path")

    # Check checkpoints
    missing = checkpoints - path_node_set
    if missing:
        errors.append(f"Missing checkpoints: {sorted(missing)}")

    # Check all edges are valid
    for u, v in path_edges:
        key = (min(u, v), max(u, v))
        if key not in valid_edges:
            errors.append(f"Invalid edge: ({u}, {v})")

    # Check degree constraints (simple path structure)
    degree = {}
    for u, v in path_edges:
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1

    for node in path_node_set:
        d = degree.get(node, 0)
        if node == source or node == target:
            if d != 1:
                errors.append(f"Endpoint {node} has degree {d} (expected 1)")
        else:
            if d != 2:
                errors.append(f"Interior node {node} has degree {d} (expected 2)")

    # Check connectivity
    if path_node_set:
        adj = {}
        for u, v in path_edges:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        visited = {source}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for nb in adj.get(node, []):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if visited != path_node_set:
            errors.append(f"Path is NOT connected! Reachable: {len(visited)}/{len(path_node_set)}")

    # Check edge count = node count - 1
    if len(path_edges) != len(path_node_set) - 1:
        errors.append(f"Edge count {len(path_edges)} != node count - 1 = {len(path_node_set) - 1}")

    if errors:
        print(f"FAIL: {len(errors)} errors:")
        for e in errors[:10]:
            print(f"  - {e}")
        return False
    else:
        print(f"PASS: Simple path with {len(path_node_set)} nodes through all checkpoints")
        return True


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
