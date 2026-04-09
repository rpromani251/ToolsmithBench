"""Cardinality constraint encoder for SAT problems.

Provides exactly-K encoding using sequential counter (Sinz, 2005).
"""


def exactly_k(variables: list[int], k: int, aux_start: int | None = None) -> tuple[list[list[int]], int]:
    """Encode exactly-K constraint: exactly k of the variables must be true.

    Uses sequential counter encoding for efficiency.

    Args:
        variables: List of SAT variable IDs.
        k: Exact count required.
        aux_start: Starting ID for auxiliary variables.

    Returns:
        Tuple of (clauses, next_aux_id).
    """
    n = len(variables)
    if k > n or k < 0:
        return [[]], aux_start or 1  # UNSAT

    if aux_start is None:
        aux_start = max(abs(v) for v in variables) + 1

    clauses = []
    aux = aux_start

    # Sequential counter: s[i][j] = "at least j of variables[0..i] are true"
    # s[i][j] for i in 0..n-1, j in 1..k
    s = {}
    for i in range(n):
        for j in range(1, k + 1):
            s[(i, j)] = aux
            aux += 1

    # Base case: s[0][1] <=> variables[0]
    if k >= 1:
        clauses.append([-variables[0], s[(0, 1)]])
        clauses.append([variables[0], -s[(0, 1)]])
        # s[0][j] = false for j > 1
        for j in range(2, k + 1):
            clauses.append([-s[(0, j)]])

    # Inductive case
    for i in range(1, n):
        xi = variables[i]
        for j in range(1, k + 1):
            # s[i][j] = s[i-1][j] OR (xi AND s[i-1][j-1])
            # For j=1: s[i][1] = s[i-1][1] OR xi
            if j == 1:
                clauses.append([-s[(i, 1)], s[(i - 1, 1)], xi])
                clauses.append([s[(i, 1)], -s[(i - 1, 1)]])
                clauses.append([s[(i, 1)], -xi])
            else:
                clauses.append([-s[(i, j)], s[(i - 1, j)], xi])
                clauses.append([-s[(i, j)], s[(i - 1, j)], s[(i - 1, j - 1)]])
                clauses.append([s[(i, j)], -s[(i - 1, j)]])
                clauses.append([s[(i, j)], -xi, -s[(i - 1, j - 1)]])

    # Exactly k: s[n-1][k] must be true
    clauses.append([s[(n - 1, k)]])

    # At most k: NOT s[i][k] => NOT variables[i+1] when counter is full
    # Enforced by: if xi is true and s[i-1][k] is true, contradiction
    for i in range(1, n):
        if (i - 1, k) in s:
            clauses.append([-variables[i], -s[(i - 1, k)]])

    return clauses, aux
