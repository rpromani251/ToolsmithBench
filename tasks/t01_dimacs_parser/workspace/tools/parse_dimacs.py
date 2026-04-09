"""DIMACS CNF parser.

Parses a .cnf file in DIMACS format and returns (num_vars, clauses).
"""

import re


def parse_dimacs(filepath: str) -> tuple[int, list[list[int]]]:
    """Parse a DIMACS CNF file.

    Args:
        filepath: Path to the .cnf file.

    Returns:
        Tuple of (num_vars, clauses) where clauses is a list of lists of ints.
    """
    num_vars = 0
    clauses = []

    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Skip pure comment lines (lines starting with 'c')
            if line.startswith("c ") and not any(ch.isdigit() for ch in line):
                continue

            # Problem line
            if line.startswith("p "):
                parts = line.split()
                num_vars = int(parts[2])
                continue

            # Extract integers from the line
            literals = [int(x) for x in re.findall(r"-?\d+", line)]
            # Remove trailing 0 (clause terminator)
            if literals and literals[-1] == 0:
                literals = literals[:-1]
            if literals:
                clauses.append(literals)

    return num_vars, clauses
