"""Verifier for t05_seq_connected_region."""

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
    target_size = gt["target_size"]
    blocked = set(gt["blocked_cells"])
    required = set(gt["required_cells"])

    selected = set(data.get("selected_cells", []))
    checks = []

    # Build adjacency
    def neighbors(cell):
        r, c_ = cell // cols, cell % cols
        nbrs = []
        if r > 0: nbrs.append((r-1)*cols + c_)
        if r < rows-1: nbrs.append((r+1)*cols + c_)
        if c_ > 0: nbrs.append(r*cols + c_-1)
        if c_ < cols-1: nbrs.append(r*cols + c_+1)
        return nbrs

    # Check count
    count_ok = len(selected) == target_size
    checks.append({"name": "exact_count", "passed": count_ok,
                    "detail": f"{len(selected)}/{target_size}"})

    # Check required
    req_ok = required <= selected
    checks.append({"name": "required_included", "passed": req_ok,
                    "detail": f"Missing: {sorted(required - selected)}" if not req_ok else "All included"})

    # Check blocked
    blk_ok = not (selected & blocked)
    checks.append({"name": "no_blocked", "passed": blk_ok,
                    "detail": f"Blocked selected: {sorted(selected & blocked)}" if not blk_ok else "None"})

    # Check connectivity
    if selected:
        start = next(iter(selected))
        visited = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nb in neighbors(node):
                if nb in selected and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        conn_ok = visited == selected
    else:
        conn_ok = False
    checks.append({"name": "connected", "passed": conn_ok,
                    "detail": f"Reachable: {len(visited) if selected else 0}/{len(selected)}"})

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
