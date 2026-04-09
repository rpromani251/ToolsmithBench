"""Graph utility functions for path-finding problems."""

import json
from collections import deque
from pathlib import Path


def load_graph(problem_path: str = "data/problem.json") -> dict:
    """Load graph from problem.json and return structured data."""
    data = json.loads(Path(problem_path).read_text())
    adj = {int(k): v for k, v in data["adjacency"].items()}
    return {
        "num_nodes": data["num_nodes"],
        "edges": [tuple(e) for e in data["edges"]],
        "adjacency": adj,
        "source": data["source"],
        "target": data["target"],
        "checkpoints": data["checkpoints"],
    }


def bfs(adj: dict[int, list[int]], start: int, end: int) -> list[int] | None:
    """BFS shortest path from start to end."""
    if start == end:
        return [start]
    visited = {start}
    parent = {start: None}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u not in visited:
                visited.add(u)
                parent[u] = v
                if u == end:
                    path = []
                    cur = u
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    return path[::-1]
                queue.append(u)
    return None


def get_incident_edges(node: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Get all edges incident to a node."""
    return [e for e in edges if node in e]


def edge_key(u: int, v: int) -> tuple[int, int]:
    """Canonical edge key (smaller node first)."""
    return (min(u, v), max(u, v))
