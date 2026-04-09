"""Validate a connected region solution against problem constraints."""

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

    selected = set(output.get("selected_cells", []))
    target_size = problem["target_size"]
    blocked = set(problem["blocked_cells"])
    required = set(problem["required_cells"])
    adj = {int(k): v for k, v in problem["adjacency"].items()}

    errors = []

    # Check count
    if len(selected) != target_size:
        errors.append(f"Expected {target_size} cells, got {len(selected)}")

    # Check required
    missing = required - selected
    if missing:
        errors.append(f"Missing required cells: {sorted(missing)}")

    # Check blocked
    blocked_selected = selected & blocked
    if blocked_selected:
        errors.append(f"Selected blocked cells: {sorted(blocked_selected)}")

    # Check connectivity via BFS
    if selected:
        start = next(iter(selected))
        visited = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nb in adj.get(node, []):
                if nb in selected and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if visited != selected:
            unreachable = selected - visited
            errors.append(f"Region is NOT connected! {len(unreachable)} unreachable cells: {sorted(unreachable)[:5]}...")

    if errors:
        print(f"FAIL: {len(errors)} errors:")
        for e in errors:
            print(f"  - {e}")
        return False
    else:
        print(f"PASS: {len(selected)} connected cells, all constraints satisfied")
        return True


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
