"""Verifier for t07_seq_warehouse_layout."""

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
    rows = gt["grid_rows"]
    cols = gt["grid_cols"]
    blocked = set(gt["blocked_cells"])
    dock = gt["dock_cell"]
    station = gt["station_cell"]
    fridge_size = gt["fridge_size"]
    corridor_size = gt["corridor_size"]
    required_fridge = set(gt["required_fridge_cells"])

    def neighbors(cell):
        r, c_ = cell // cols, cell % cols
        nbrs = []
        if r > 0: nbrs.append((r-1)*cols + c_)
        if r < rows-1: nbrs.append((r+1)*cols + c_)
        if c_ > 0: nbrs.append(r*cols + c_-1)
        if c_ < cols-1: nbrs.append(r*cols + c_+1)
        return nbrs

    fridge = set(data.get("fridge_cells", []))
    corridor = set(data.get("corridor_cells", []))
    checks = []

    # Fridge count
    checks.append({"name": "fridge_count", "passed": len(fridge) == fridge_size,
                    "detail": f"{len(fridge)}/{fridge_size}"})

    # Corridor count
    checks.append({"name": "corridor_count", "passed": len(corridor) == corridor_size,
                    "detail": f"{len(corridor)}/{corridor_size}"})

    # No overlap
    checks.append({"name": "no_overlap", "passed": not (fridge & corridor),
                    "detail": f"Overlap: {sorted(fridge & corridor)}" if fridge & corridor else "None"})

    # No blocked
    blk_ok = not (fridge & blocked) and not (corridor & blocked)
    checks.append({"name": "no_blocked", "passed": blk_ok})

    # Required fridge
    checks.append({"name": "required_fridge", "passed": required_fridge <= fridge,
                    "detail": f"Missing: {sorted(required_fridge - fridge)}" if not required_fridge <= fridge else "All"})

    # Fridge connectivity
    if fridge:
        start = next(iter(fridge))
        visited = {start}
        queue = deque([start])
        while queue:
            n = queue.popleft()
            for nb in neighbors(n):
                if nb in fridge and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        fridge_conn = visited == fridge
    else:
        fridge_conn = False
    checks.append({"name": "fridge_connected", "passed": fridge_conn})

    # Corridor endpoints
    ep_ok = dock in corridor and station in corridor
    checks.append({"name": "corridor_endpoints", "passed": ep_ok})

    # Corridor degree
    degree_ok = True
    for c in corridor:
        d = sum(1 for n in neighbors(c) if n in corridor)
        if c in (dock, station):
            if d != 1: degree_ok = False
        else:
            if d != 2: degree_ok = False
    checks.append({"name": "corridor_degree", "passed": degree_ok})

    # Corridor connectivity
    if corridor and dock in corridor:
        visited = {dock}
        queue = deque([dock])
        while queue:
            n = queue.popleft()
            for nb in neighbors(n):
                if nb in corridor and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        cor_conn = visited == corridor
    else:
        cor_conn = False
    checks.append({"name": "corridor_connected", "passed": cor_conn})

    # Corridor adjacent to fridge
    adj_ok = all(any(n in fridge for n in neighbors(c)) for c in corridor)
    checks.append({"name": "corridor_fridge_adjacent", "passed": adj_ok})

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
