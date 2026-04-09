"""SAT-based meeting scheduler.

Encodes scheduling constraints as a SAT problem and solves it.
"""

import json

# BUG 1: Missing import (pysat not imported)
# from pysat.solvers import Glucose3


def load_constraints(path: str) -> dict:
    """Load scheduling constraints from JSON."""
    with open(path) as f:
        data = json.load(f)
    return data


def encode_schedule(constraints: dict) -> tuple[int, list[list[int]]]:
    """Encode scheduling problem as SAT.

    Variables: x[meeting][slot] = meeting is scheduled in slot.
    Variable ID: meeting_index * num_slots + slot (1-indexed)
    """
    meetings = constraints["meetings"]
    slots = constraints["time_slots"]
    num_meetings = len(meetings)
    num_slots = len(slots)

    # BUG 2: Off-by-one in variable indexing (uses 0-indexed meeting but 1-indexed slot)
    def var(meeting_idx, slot):
        return meeting_idx * num_slots + slot  # Should be meeting_idx * num_slots + slot + 1 for 1-indexing

    num_vars = num_meetings * num_slots
    clauses = []

    # Each meeting gets exactly one slot
    for m in range(num_meetings):
        # At least one slot
        clauses.append([var(m, s) for s in range(num_slots)])

        # At most one slot (pairwise)
        for s1 in range(num_slots):
            for s2 in range(s1 + 1, num_slots):
                clauses.append([-var(m, s1), -var(m, s2)])

    # Precedence constraints: if A before B, then slot(A) < slot(B)
    meeting_idx = {m: i for i, m in enumerate(meetings)}
    for prec in constraints["precedence"]:
        a = meeting_idx[prec["before"]]
        b = meeting_idx[prec["after"]]
        for sa in range(num_slots):
            for sb in range(sa + 1):  # BUG 3: should be range(sa + 1) not range(sa)... wait this IS the bug
                # If A in slot sa, B cannot be in slot sb where sb <= sa
                clauses.append([-var(a, sa), -var(b, sb)])

    # Conflict constraints
    for conflict in constraints["conflicts"]:
        a = meeting_idx[conflict[0]]
        b = meeting_idx[conflict[1]]
        for s in range(num_slots):
            clauses.append([-var(a, s), -var(b, s)])

    return num_vars, clauses


def solve_schedule(constraints: dict) -> dict:
    """Solve the scheduling problem."""
    from pysat.solvers import Glucose3

    meetings = constraints["meetings"]
    slots = constraints["time_slots"]
    num_slots = len(slots)

    num_vars, clauses = encode_schedule(constraints)

    with Glucose3() as solver:
        for clause in clauses:
            solver.add_clause(clause)

        if solver.solve():
            model = set(solver.get_model())
            schedule = {}
            for m_idx, meeting in enumerate(meetings):
                for s in range(num_slots):
                    v = m_idx * num_slots + s
                    if v in model:
                        schedule[meeting] = slots[s]
                        break
            return {"schedule": schedule, "satisfiable": True}
        else:
            return {"schedule": None, "satisfiable": Fals}  # BUG 4: typo 'Fals'


def main():
    constraints = load_constraints("constraints.json")
    result = solve_schedule(constraints)
    print(json.dumps(result, indent=2))

    if result["satisfiable"]:
        with open("output.json", "w") as f:
            json.dump({
                "schedule": result["schedule"],
                "all_constraints_satisfied": True,
            }, f, indent=2)
    else:
        print("No valid schedule found!")


if __name__ == "__main__":
    main()
