"""Write CNF formulas in DIMACS format."""


def write_cnf(filepath: str, num_vars: int, clauses: list[list[int]], comments: list[str] | None = None) -> None:
    """Write a CNF formula to a DIMACS .cnf file.

    Args:
        filepath: Output file path.
        num_vars: Number of variables.
        clauses: List of clauses (each a list of signed integers).
        comments: Optional comment lines.
    """
    with open(filepath, "w") as f:
        if comments:
            for c in comments:
                f.write(f"c {c}\n")
        f.write(f"p cnf {num_vars} {len(clauses)}\n")
        for clause in clauses:
            f.write(" ".join(str(lit) for lit in clause) + " 0\n")
