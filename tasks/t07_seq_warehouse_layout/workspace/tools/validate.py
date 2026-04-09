"""Validate a warehouse layout against all problem constraints."""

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

    adj = {int(k): v for k, v in problem["adjacency"].items()}
    blocked = set(problem["blocked_cells"])
    dock = problem["dock_cell"]
    station = problem["station_cell"]
    fridge_size = problem["fridge_size"]
    corridor_size = problem["corridor_size"]
    required_fridge = set(problem["required_fridge_cells"])

    fridge = set(output.get("fridge_cells", []))
    corridor = set(output.get("corridor_cells", []))
    errors = []

    # Fridge count
    if len(fridge) != fridge_size:
        errors.append(f"Fridge: expected {fridge_size} cells, got {len(fridge)}")

    # Corridor count
    if len(corridor) != corridor_size:
        errors.append(f"Corridor: expected {corridor_size} cells, got {len(corridor)}")

    # No overlap
    overlap = fridge & corridor
    if overlap:
        errors.append(f"Overlap: {sorted(overlap)}")

    # No blocked
    if fridge & blocked:
        errors.append(f"Fridge on blocked: {sorted(fridge & blocked)}")
    if corridor & blocked:
        errors.append(f"Corridor on blocked: {sorted(corridor & blocked)}")

    # Required fridge
    missing = required_fridge - fridge
    if missing:
        errors.append(f"Missing required fridge: {sorted(missing)}")

    # Fridge connectivity
    if fridge:
        start = next(iter(fridge))
        visited = {start}
        queue = deque([start])
        while queue:
            n = queue.popleft()
            for nb in adj.get(n, []):
                if nb in fridge and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if visited != fridge:
            errors.append(f"Fridge NOT connected! Reachable: {len(visited)}/{len(fridge)}")

    # Corridor: dock and station present
    if dock not in corridor:
        errors.append(f"Dock {dock} not on corridor")
    if station not in corridor:
        errors.append(f"Station {station} not on corridor")

    # Corridor: simple path structure (degree check)
    cor_adj = {}
    for c in corridor:
        cor_adj[c] = [n for n in adj.get(c, []) if n in corridor]
    for c in corridor:
        d = len(cor_adj[c])
        if c in (dock, station):
            if d != 1:
                errors.append(f"Endpoint {c} has corridor degree {d} (expected 1)")
        else:
            if d != 2:
                errors.append(f"Interior corridor {c} has degree {d} (expected 2)")

    # Corridor connectivity
    if corridor:
        visited = {dock}
        queue = deque([dock])
        while queue:
            n = queue.popleft()
            for nb in cor_adj.get(n, []):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if visited != corridor:
            errors.append(f"Corridor NOT connected! Reachable: {len(visited)}/{len(corridor)}")

    # Corridor adjacent to fridge
    for c in corridor:
        if not any(n in fridge for n in adj.get(c, [])):
            errors.append(f"Corridor cell {c} has no fridge neighbor")

    if errors:
        print(f"FAIL: {len(errors)} errors:")
        for e in errors[:10]:
            print(f"  - {e}")
        return False
    else:
        print(f"PASS: {len(fridge)} fridge cells (connected) + {len(corridor)} corridor cells (path), all constraints satisfied")
        return True


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
