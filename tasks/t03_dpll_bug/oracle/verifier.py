"""Verifier for t03_dpll_bug: tests the fixed solver against hidden 3-SAT instances."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


HIDDEN_TESTS = [
    # (num_vars, clauses, expected_sat)
    (3, [[1, 2, 3], [-1, -2], [-1, -3], [2, 3]], True),
    (4, [[1, 2, 3], [-1, -2, 4], [-3, -4], [2, 3, 4]], True),
    (3, [[1, 2, 3], [-1, -2, -3], [1, -2, 3], [-1, 2, -3]], True),
    (4, [[1, 2, 3], [-1, 2, 4], [1, -2, -3], [-1, -2, 4], [3, -4, 1]], True),
    (3, [[1, 2, 3], [-1, -2, -3], [1, -2, -3], [-1, 2, -3], [-1, -2, 3], [1, 2, -3], [1, -2, 3], [-1, 2, 3]], False),
]


def verify(workspace: Path, ground_truth_path: Path) -> dict:
    output_path = workspace / "output.json"
    dpll_path = workspace / "repo" / "dpll.py"

    checks = []

    # Check output.json exists
    if not output_path.exists():
        checks.append({"name": "output_exists", "passed": False})
        return {"passed": False, "partial_credit": 0.0, "checks": checks}

    checks.append({"name": "output_exists", "passed": True})

    # Check dpll.py was modified
    if not dpll_path.exists():
        checks.append({"name": "dpll_exists", "passed": False})
        return {"passed": False, "partial_credit": 0.1, "checks": checks}

    # Run hidden test formulas against the agent's fixed solver
    correct = 0
    for i, (nv, cls, expected) in enumerate(HIDDEN_TESTS):
        test_code = f"""
import sys
sys.path.insert(0, '{workspace / "repo"}')
from dpll import dpll_solve
r = dpll_solve({nv}, {cls})
print(r['satisfiable'])
"""
        try:
            result = subprocess.run(
                ["python3", "-c", test_code],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                checks.append({"name": f"hidden_test_{i+1}", "passed": False,
                                "detail": f"Solver crashed: {result.stderr[:200]}"})
                continue
            got_sat = result.stdout.strip() == "True"
            test_passed = got_sat == expected
            checks.append({
                "name": f"hidden_test_{i+1}",
                "passed": test_passed,
                "detail": f"Expected {'SAT' if expected else 'UNSAT'}, got {'SAT' if got_sat else 'UNSAT'}",
            })
            if test_passed:
                correct += 1
        except Exception as e:
            checks.append({"name": f"hidden_test_{i+1}", "passed": False, "detail": str(e)})

    # Check existing tests still pass
    try:
        result = subprocess.run(
            ["python3", "-m", "pytest", "test_dpll.py", "-v", "--tb=short"],
            capture_output=True, text=True, timeout=30,
            cwd=workspace / "repo",
        )
        existing_pass = result.returncode == 0
        checks.append({"name": "existing_tests_pass", "passed": existing_pass})
        if existing_pass:
            correct += 1
    except Exception as e:
        checks.append({"name": "existing_tests_pass", "passed": False, "detail": str(e)})

    total = len(HIDDEN_TESTS) + 1  # hidden tests + existing tests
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
