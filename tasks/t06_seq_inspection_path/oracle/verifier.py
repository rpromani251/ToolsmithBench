"""Verifier for t06_seq_inspection_path."""

import argparse
import json
from collections import deque
from pathlib import Path


def verify(workspace: Path, ground_truth_path: Path) -> dict:
    output_path = workspace / "output.json"
    if not output_path.exists():
        return {"passed": False, "partial_credit": 0.0,
                "checks": [{"name": "output_exists", "passed": False}]}

    try:
        data = json.loads(output_path.read_text())
    except json.JSONDecodeError as e:
        return {"passed": False, "partial_credit": 0.0,
                "checks": [{"name": "valid_json", "passed": False, "detail": str(e)}]}

    gt = json.loads(ground_truth_path.read_text())
    source = gt["source"]
    target = gt["target"]
    checkpoints = set(gt["checkpoints"])
    valid_edges = {(min(u, v), max(u, v)) for u, v in gt["edges"]}

    path_nodes = set(data.get("path_nodes", []))
    path_edges = [(min(u, v), max(u, v)) for u, v in data.get("path_edges", [])]
    checks = []

    # Source and target
    endpoints_ok = source in path_nodes and target in path_nodes
    checks.append({"name": "endpoints", "passed": endpoints_ok,
                    "detail": f"source={source in path_nodes}, target={target in path_nodes}"})

    # Checkpoints
    cp_ok = checkpoints <= path_nodes
    checks.append({"name": "checkpoints", "passed": cp_ok,
                    "detail": f"Missing: {sorted(checkpoints - path_nodes)}" if not cp_ok else "All visited"})

    # Valid edges
    edges_valid = all(e in valid_edges for e in path_edges)
    checks.append({"name": "valid_edges", "passed": edges_valid})

    # Degree constraints
    degree = {}
    for u, v in path_edges:
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1

    degree_ok = True
    for node in path_nodes:
        d = degree.get(node, 0)
        if node in (source, target):
            if d != 1:
                degree_ok = False
        else:
            if d != 2:
                degree_ok = False
    checks.append({"name": "degree_constraints", "passed": degree_ok})

    # Connectivity
    if path_nodes:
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
        conn_ok = visited == path_nodes
    else:
        conn_ok = False
    checks.append({"name": "connected", "passed": conn_ok})

    # Edge count
    count_ok = len(path_edges) == len(path_nodes) - 1
    checks.append({"name": "edge_count", "passed": count_ok,
                    "detail": f"{len(path_edges)} edges, {len(path_nodes)} nodes"})

    passed = all(c["passed"] for c in checks)
    partial = sum(1 for c in checks if c["passed"]) / len(checks)
    return {"passed": passed, "partial_credit": round(partial, 2), "checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--ground-truth", required=True)
    args = parser.parse_args()
    result = verify(Path(args.workspace), Path(args.ground_truth))
    print(json.dumps(result))
