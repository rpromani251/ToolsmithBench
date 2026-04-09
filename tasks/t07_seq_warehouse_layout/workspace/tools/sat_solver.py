"""SAT solver wrapper using pysat."""

from pysat.solvers import Glucose3


def solve_sat(num_vars: int, clauses: list[list[int]]) -> dict:
    """Solve a SAT problem.

    Args:
        num_vars: Number of variables.
        clauses: List of clauses (each a list of signed integers).

    Returns:
        Dict with 'satisfiable' (bool) and 'assignment' (list of ints or None).
    """
    with Glucose3() as solver:
        for clause in clauses:
            solver.add_clause(clause)

        if solver.solve():
            model = solver.get_model()
            return {
                "satisfiable": True,
                "assignment": model,
            }
        return {
            "satisfiable": False,
            "assignment": None,
        }
