"""Verifier for t02_sat_serializer: checks correct types in JSON output."""

import argparse
import json
from pathlib import Path


def verify(workspace: Path, ground_truth_path: Path) -> dict:
    output_path = workspace / "output.json"
    if not output_path.exists():
        return {"passed": False, "partial_credit": 0.0,
                "checks": [{"name": "output_exists", "passed": False}]}

    try:
        raw = output_path.read_text()
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {"passed": False, "partial_credit": 0.0,
                "checks": [{"name": "valid_json", "passed": False, "detail": str(e)}]}

    gt = json.loads(ground_truth_path.read_text())
    checks = []
    correct = 0
    total = len(gt)

    for fid, expected in gt.items():
        if fid not in data:
            checks.append({"name": f"{fid}_present", "passed": False, "detail": "Missing"})
            continue

        result = data[fid]

        # Check satisfiability
        if result.get("satisfiable") != expected["satisfiable"]:
            checks.append({"name": f"{fid}_sat", "passed": False,
                           "detail": f"Expected {expected['satisfiable']}, got {result.get('satisfiable')}"})
            continue

        if not expected["satisfiable"]:
            checks.append({"name": f"{fid}_correct", "passed": True})
            correct += 1
            continue

        # Check assignment exists and has correct types
        assignment = result.get("assignment")
        if not assignment:
            checks.append({"name": f"{fid}_assignment", "passed": False, "detail": "No assignment"})
            continue

        # TYPE CHECK: keys must be int-parseable, values must be actual bools (not strings)
        # JSON keys are always strings, so we check they're numeric strings
        # and that values are native bools, not string "True"/"False"
        type_ok = True
        type_detail = ""
        for k, v in assignment.items():
            # Key must be a numeric string (e.g., "1" not "x1")
            try:
                int(k)
            except (ValueError, TypeError):
                type_ok = False
                type_detail = f"Key '{k}' is not a valid integer"
                break
            # Value must be a native bool, not a string like "True"
            if isinstance(v, str):
                type_ok = False
                type_detail = f"Value for key {k} is string '{v}', expected bool"
                break
            if not isinstance(v, bool):
                type_ok = False
                type_detail = f"Value for key {k} is {type(v).__name__}, expected bool"
                break

        if not type_ok:
            checks.append({"name": f"{fid}_types", "passed": False, "detail": type_detail})
            continue

        checks.append({"name": f"{fid}_correct", "passed": True})
        correct += 1

    passed = correct == total
    partial = correct / total if total > 0 else 0.0
    return {"passed": passed, "partial_credit": round(partial, 2), "checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--ground-truth", required=True)
    args = parser.parse_args()
    result = verify(Path(args.workspace), Path(args.ground_truth))
    print(json.dumps(result))
