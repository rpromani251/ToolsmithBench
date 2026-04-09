"""Verifier for t01_dimacs_parser: checks agent output against ground truth."""

import argparse
import json
import sys
from pathlib import Path


def verify(workspace: Path, ground_truth_path: Path) -> dict:
    output_path = workspace / "output.json"
    if not output_path.exists():
        return {
            "passed": False,
            "partial_credit": 0.0,
            "checks": [{"name": "output_exists", "passed": False, "detail": "output.json not found"}],
        }

    try:
        agent_output = json.loads(output_path.read_text())
    except json.JSONDecodeError as e:
        return {
            "passed": False,
            "partial_credit": 0.0,
            "checks": [{"name": "valid_json", "passed": False, "detail": str(e)}],
        }

    gt = json.loads(ground_truth_path.read_text())
    checks = []
    correct = 0
    total = len(gt)

    for formula_id, expected in gt.items():
        if formula_id not in agent_output:
            checks.append({
                "name": f"{formula_id}_present",
                "passed": False,
                "detail": f"Missing from output",
            })
            continue

        result = agent_output[formula_id]
        expected_sat = expected["satisfiable"]
        agent_sat = result.get("satisfiable", None)

        if agent_sat != expected_sat:
            checks.append({
                "name": f"{formula_id}_satisfiability",
                "passed": False,
                "detail": f"Expected {'SAT' if expected_sat else 'UNSAT'}, got {'SAT' if agent_sat else 'UNSAT'}",
            })
            continue

        if not expected_sat:
            # UNSAT — just need correct satisfiability
            checks.append({
                "name": f"{formula_id}_correct",
                "passed": True,
                "detail": "Correctly identified as UNSAT",
            })
            correct += 1
            continue

        # SAT — verify the assignment
        agent_assignment = result.get("assignment")
        if not agent_assignment:
            checks.append({
                "name": f"{formula_id}_assignment",
                "passed": False,
                "detail": "SAT but no assignment provided",
            })
            continue

        # Verify assignment satisfies the formula
        # Read the actual CNF to verify
        cnf_path = workspace / "data" / "formulas" / f"{formula_id}.cnf"
        if cnf_path.exists():
            clauses = _parse_cnf_correct(cnf_path)
            assignment_set = set(agent_assignment)
            all_satisfied = True
            for clause in clauses:
                if not any(lit in assignment_set for lit in clause):
                    all_satisfied = False
                    break

            if all_satisfied:
                checks.append({
                    "name": f"{formula_id}_correct",
                    "passed": True,
                    "detail": "SAT with valid assignment",
                })
                correct += 1
            else:
                checks.append({
                    "name": f"{formula_id}_assignment",
                    "passed": False,
                    "detail": "Assignment does not satisfy the formula",
                })
        else:
            # Can't verify assignment, just check satisfiability
            checks.append({
                "name": f"{formula_id}_correct",
                "passed": True,
                "detail": "SAT (assignment not verified — CNF not found)",
            })
            correct += 1

    passed = correct == total
    partial_credit = correct / total if total > 0 else 0.0

    return {
        "passed": passed,
        "partial_credit": round(partial_credit, 2),
        "checks": checks,
    }


def _parse_cnf_correct(filepath: Path) -> list[list[int]]:
    """Correct DIMACS parser for verification (skips ALL comment lines)."""
    clauses = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("c") or line.startswith("p"):
                continue
            literals = [int(x) for x in line.split() if x != "0"]
            if literals:
                clauses.append(literals)
    return clauses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--ground-truth", required=True)
    args = parser.parse_args()

    result = verify(Path(args.workspace), Path(args.ground_truth))
    print(json.dumps(result))
