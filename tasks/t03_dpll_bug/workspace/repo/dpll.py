"""DPLL SAT Solver implementation.

A basic DPLL (Davis-Putnam-Logemann-Loveland) solver for propositional
satisfiability in CNF form.
"""


def dpll_solve(num_vars: int, clauses: list[list[int]]) -> dict:
    """Solve a CNF SAT problem using DPLL.

    Args:
        num_vars: Number of variables.
        clauses: List of clauses (each a list of signed integers).

    Returns:
        Dict with 'satisfiable' (bool) and 'assignment' (dict or None).
    """
    assignment = {}
    result = _dpll([list(c) for c in clauses], assignment, num_vars)
    if result is not None:
        return {"satisfiable": True, "assignment": result}
    return {"satisfiable": False, "assignment": None}


def _dpll(
    clauses: list[list[int]], assignment: dict[int, bool], num_vars: int
) -> dict | None:
    """Recursive DPLL procedure."""
    # Simplify with current assignment
    clauses = _simplify(clauses, assignment)

    # Check for empty clause (conflict)
    if any(len(c) == 0 for c in clauses):
        return None

    # All clauses satisfied
    if not clauses:
        return _fill_remaining(assignment, num_vars)

    # Unit propagation
    changed = True
    while changed:
        changed = False
        for clause in clauses:
            if len(clause) == 1:
                lit = clause[0]
                var = abs(lit)
                val = lit > 0
                if var not in assignment:
                    assignment[var] = val
                    clauses = _simplify(clauses, {var: val})
                    if any(len(c) == 0 for c in clauses):
                        return None
                    changed = True
                    break
                elif assignment[var] != val:
                    return None

        if not clauses:
            return _fill_remaining(assignment, num_vars)

    # Choose unassigned variable
    var = _choose_variable(clauses, assignment, num_vars)
    if var is None:
        return _fill_remaining(assignment, num_vars)

    # Try True first
    assignment[var] = True
    result = _dpll([list(c) for c in clauses], assignment, num_vars)
    if result is not None:
        return result

    # Try False
    new_assignment = dict(assignment)
    new_assignment[var] = False
    return _dpll([list(c) for c in clauses], new_assignment, num_vars)


def _simplify(clauses: list[list[int]], assignment: dict[int, bool]) -> list[list[int]]:
    """Remove satisfied clauses and false literals."""
    new_clauses = []
    for clause in clauses:
        satisfied = False
        new_clause = []
        for lit in clause:
            var = abs(lit)
            if var in assignment:
                if (lit > 0 and assignment[var]) or (lit < 0 and not assignment[var]):
                    satisfied = True
                    break
            else:
                new_clause.append(lit)
        if not satisfied:
            new_clauses.append(new_clause)
    return new_clauses


def _choose_variable(
    clauses: list[list[int]], assignment: dict[int, bool], num_vars: int
) -> int | None:
    """Choose the next unassigned variable that appears in remaining clauses."""
    for clause in clauses:
        for lit in clause:
            var = abs(lit)
            if var not in assignment:
                return var
    for v in range(1, num_vars + 1):
        if v not in assignment:
            return v
    return None


def _fill_remaining(assignment: dict[int, bool], num_vars: int) -> dict[int, bool]:
    """Fill in any unassigned variables with True."""
    result = dict(assignment)
    for v in range(1, num_vars + 1):
        if v not in result:
            result[v] = True
    return result
