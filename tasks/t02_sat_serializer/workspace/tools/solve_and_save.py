"""Solve SAT formulas and save results to JSON.

Uses pysat for solving, then serializes results.
"""

import json
import re

from pysat.solvers import Glucose3


def solve_and_save(cnf_path: str, output_path: str) -> dict:
    """Solve a DIMACS CNF file and save the result to JSON.

    Args:
        cnf_path: Path to .cnf file.
        output_path: Path to write JSON result.

    Returns:
        The result dict.
    """
    num_vars, clauses = _parse_cnf(cnf_path)

    with Glucose3() as solver:
        for clause in clauses:
            solver.add_clause(clause)

        if solver.solve():
            model = solver.get_model()
            # Build assignment dict
            assignment = {}
            for lit in model:
                var = abs(lit)
                val = lit > 0
                assignment[var] = val

            result = {
                "satisfiable": True,
                "assignment": assignment,
            }
        else:
            result = {
                "satisfiable": False,
                "assignment": None,
            }

    # Serialize to JSON
    _save_json(result, output_path)
    return result


def _parse_cnf(filepath: str) -> tuple[int, list[list[int]]]:
    """Parse DIMACS CNF file."""
    num_vars = 0
    clauses = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("c") or line.startswith("%"):
                continue
            if line.startswith("p"):
                parts = line.split()
                num_vars = int(parts[2])
                continue
            literals = [int(x) for x in line.split() if x != "0"]
            if literals:
                clauses.append(literals)
    return num_vars, clauses


def _save_json(result: dict, output_path: str) -> None:
    """Save result to JSON file.

    Note: JSON format has some limitations with non-string keys,
    so we do some conversion for compatibility.
    """
    # Convert for JSON serialization
    serializable = {
        "satisfiable": result["satisfiable"],
        "assignment": None,
    }
    if result["assignment"] is not None:
        # JSON keys must be strings, and we convert bools for consistency
        serializable["assignment"] = {
            str(k): str(v) for k, v in result["assignment"].items()
        }

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
