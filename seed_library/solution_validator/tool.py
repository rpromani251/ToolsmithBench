"""Validate that a SAT assignment satisfies a CNF formula."""


def validate_assignment(clauses: list[list[int]], assignment: list[int]) -> dict:
    """Check if an assignment satisfies all clauses.

    Args:
        clauses: List of clauses (each a list of signed integers).
        assignment: List of signed integers (positive = true, negative = false).

    Returns:
        Dict with 'valid' (bool), 'unsatisfied_clauses' (list of indices).
    """
    assignment_set = set(assignment)
    unsatisfied = []
    for i, clause in enumerate(clauses):
        if not any(lit in assignment_set for lit in clause):
            unsatisfied.append(i)
    return {
        "valid": len(unsatisfied) == 0,
        "unsatisfied_clauses": unsatisfied,
        "total_clauses": len(clauses),
        "satisfied_clauses": len(clauses) - len(unsatisfied),
    }
