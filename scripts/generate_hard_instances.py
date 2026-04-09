#!/usr/bin/env python3
"""Generate hard constraint-satisfaction instances for ToolsmithBench sequence tasks.

Creates problems large enough that greedy/backtracking approaches fail,
requiring proper SAT encoding (AMO, EXO, adjacency) to solve.

Uses pysat to verify solvability and extract solutions.
"""

import json
import random
import sys
from pathlib import Path
from pysat.solvers import Glucose3

random.seed(42)

# ─── helpers ───────────────────────────────────────────────────────────

def var(item: int, slot: int, num_slots: int) -> int:
    """Variable ID for item i in slot s (1-indexed)."""
    return (item - 1) * num_slots + slot


def solve_coloring_sat(n_items: int, n_slots: int, conflicts: list,
                       temp_constraints: dict | None = None,
                       adjacency_pairs: list | None = None,
                       zone_adjacency: dict | None = None) -> dict | None:
    """Solve a graph-coloring-like problem via SAT.

    Returns assignment dict {item_id: slot} or None if UNSAT.
    """
    clauses = []

    # ALO: each item in at least one slot
    for i in range(1, n_items + 1):
        clauses.append([var(i, s, n_slots) for s in range(1, n_slots + 1)])

    # AMO: each item in at most one slot (pairwise — fine for verification)
    for i in range(1, n_items + 1):
        for s1 in range(1, n_slots + 1):
            for s2 in range(s1 + 1, n_slots + 1):
                clauses.append([-var(i, s1, n_slots), -var(i, s2, n_slots)])

    # Conflict: no two conflicting items in same slot
    for a, b in conflicts:
        for s in range(1, n_slots + 1):
            clauses.append([-var(a, s, n_slots), -var(b, s, n_slots)])

    # Temperature constraints
    if temp_constraints:
        for item_id, allowed_slots in temp_constraints.items():
            forbidden = [s for s in range(1, n_slots + 1) if s not in allowed_slots]
            for s in forbidden:
                clauses.append([-var(item_id, s, n_slots)])

    # Adjacency constraints: pairs that must be in adjacent zones
    if adjacency_pairs and zone_adjacency:
        for a, b in adjacency_pairs:
            for sa in range(1, n_slots + 1):
                adj_zones = zone_adjacency.get(sa, [])
                # If a is in sa, b must be in one of sa's adjacent zones
                # Clause: -var(a,sa) OR var(b, adj1) OR var(b, adj2) ...
                clause = [-var(a, sa, n_slots)]
                for sb in adj_zones:
                    clause.append(var(b, sb, n_slots))
                clauses.append(clause)
                # Symmetric
                clause = [-var(b, sa, n_slots)]
                for sb in adj_zones:
                    clause.append(var(a, sb, n_slots))
                clauses.append(clause)

    num_vars = n_items * n_slots
    with Glucose3() as solver:
        for c in clauses:
            solver.add_clause(c)
        if solver.solve():
            model = set(solver.get_model())
            assignment = {}
            for i in range(1, n_items + 1):
                for s in range(1, n_slots + 1):
                    if var(i, s, n_slots) in model:
                        assignment[i] = s
                        break
            return assignment
    return None


def greedy_coloring(n_items: int, n_slots: int, conflicts: list,
                    temp_constraints: dict | None = None) -> dict | None:
    """Simple greedy graph coloring. Returns assignment or None if fails."""
    adj = {i: set() for i in range(1, n_items + 1)}
    for a, b in conflicts:
        adj[a].add(b)
        adj[b].add(a)

    # Order by degree (most constrained first)
    order = sorted(range(1, n_items + 1), key=lambda x: -len(adj[x]))
    assignment = {}

    for item in order:
        used = {assignment[nb] for nb in adj[item] if nb in assignment}
        allowed = range(1, n_slots + 1)
        if temp_constraints and item in temp_constraints:
            allowed = temp_constraints[item]
        placed = False
        for s in allowed:
            if s not in used:
                assignment[item] = s
                placed = True
                break
        if not placed:
            return None
    return assignment


def generate_hard_graph(n: int, k: int, target_density: float,
                        max_attempts: int = 50) -> list:
    """Generate a conflict graph that's solvable with k colors but hard for greedy.

    Uses the approach: start with a k-colorable graph, add edges until
    greedy fails but SAT still finds solution.
    """
    # Start with a valid k-coloring, then generate compatible edges
    base_coloring = {i: random.randint(1, k) for i in range(1, n + 1)}

    # All possible edges between differently-colored nodes
    possible_edges = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if base_coloring[i] != base_coloring[j]:
                possible_edges.append((i, j))

    random.shuffle(possible_edges)
    target_edges = int(target_density * n * (n - 1) / 2)

    edges = []
    for e in possible_edges:
        if len(edges) >= target_edges:
            break
        edges.append(list(e))

    return edges


# ─── T05: Conference Scheduling (AMO) ─────────────────────────────────

def generate_t05():
    """40 talks, 8 slots, dense conflicts. Needs AMO encoding."""
    n_talks = 40
    n_slots = 8
    density = 0.35  # ~273 conflicts out of 780 possible

    print(f"Generating t05: {n_talks} talks, {n_slots} slots, density={density}")

    conflicts = generate_hard_graph(n_talks, n_slots, density)
    print(f"  Generated {len(conflicts)} conflicts")

    # Verify SAT-solvable
    solution = solve_coloring_sat(n_talks, n_slots, conflicts)
    assert solution is not None, "t05 must be SAT-solvable!"
    print(f"  SAT solution found: {len(set(solution.values()))} slots used")

    # Test greedy
    greedy = greedy_coloring(n_talks, n_slots, conflicts)
    if greedy:
        print(f"  WARNING: Greedy succeeds. Increasing density...")
        # Add more edges to make greedy fail
        extra_density = density
        while greedy is not None and extra_density < 0.6:
            extra_density += 0.02
            conflicts = generate_hard_graph(n_talks, n_slots, extra_density)
            solution = solve_coloring_sat(n_talks, n_slots, conflicts)
            if solution is None:
                extra_density -= 0.02
                conflicts = generate_hard_graph(n_talks, n_slots, extra_density)
                solution = solve_coloring_sat(n_talks, n_slots, conflicts)
                break
            greedy = greedy_coloring(n_talks, n_slots, conflicts)
        print(f"  Final: {len(conflicts)} conflicts, density={extra_density:.2f}")
        if greedy is None:
            print("  Greedy now FAILS")
        else:
            print("  Greedy still succeeds (may need manual tuning)")

    speakers = [f"Speaker_{chr(65 + i % 26)}{i // 26 + 1 if i >= 26 else ''}"
                for i in range(n_talks)]
    talks = {str(i): {"title": f"Talk {i}", "speaker": speakers[i-1]}
             for i in range(1, n_talks + 1)}

    problem = {
        "num_talks": n_talks,
        "num_slots": n_slots,
        "talks": talks,
        "conflicts": conflicts,
        "conflict_reason": "Speaker scheduling overlap or shared equipment requirements"
    }

    ground_truth = {
        "num_talks": n_talks,
        "num_slots": n_slots,
        "conflicts": conflicts,
    }

    return problem, ground_truth, solution


# ─── T06: Exam Timetabling (EXO) ──────────────────────────────────────

def generate_t06():
    """35 courses, 6 slots, dense enrollment conflicts. Needs EXO encoding."""
    n_courses = 35
    n_slots = 6
    density = 0.32

    print(f"\nGenerating t06: {n_courses} courses, {n_slots} slots, density={density}")

    conflicts = generate_hard_graph(n_courses, n_slots, density)
    print(f"  Generated {len(conflicts)} conflicts")

    solution = solve_coloring_sat(n_courses, n_slots, conflicts)
    assert solution is not None, "t06 must be SAT-solvable!"
    print(f"  SAT solution found: {len(set(solution.values()))} slots used")

    greedy = greedy_coloring(n_courses, n_slots, conflicts)
    if greedy:
        print(f"  WARNING: Greedy succeeds. Increasing density...")
        extra_density = density
        while greedy is not None and extra_density < 0.6:
            extra_density += 0.02
            conflicts = generate_hard_graph(n_courses, n_slots, extra_density)
            solution = solve_coloring_sat(n_courses, n_slots, conflicts)
            if solution is None:
                extra_density -= 0.02
                conflicts = generate_hard_graph(n_courses, n_slots, extra_density)
                solution = solve_coloring_sat(n_courses, n_slots, conflicts)
                break
            greedy = greedy_coloring(n_courses, n_slots, conflicts)
        print(f"  Final: {len(conflicts)} conflicts, density={extra_density:.2f}")

    course_names = [
        "Algorithms", "Databases", "Networks", "OS", "ML", "Security",
        "Graphics", "Compilers", "HCI", "Distributed", "Theory", "Robotics",
        "AI", "CV", "NLP", "Crypto", "PL", "Architecture", "Embedded",
        "Mobile", "Cloud", "DevOps", "DataSci", "InfoRetrieval", "GameDev",
        "Bioinformatics", "QuantumComp", "ParallelComp", "SoftEng", "WebDev",
        "Verification", "Optimization", "Simulation", "SignalProc", "Controls"
    ]
    courses = {}
    for i in range(1, n_courses + 1):
        courses[str(i)] = {
            "name": course_names[i-1] if i <= len(course_names) else f"Course_{i}",
            "enrollment": random.randint(30, 200)
        }

    problem = {
        "num_courses": n_courses,
        "num_exam_slots": n_slots,
        "courses": courses,
        "enrollment_conflicts": conflicts,
        "conflict_reason": "Courses sharing 5+ enrolled students"
    }

    ground_truth = {
        "num_courses": n_courses,
        "num_exam_slots": n_slots,
        "enrollment_conflicts": conflicts,
    }

    return problem, ground_truth, solution


# ─── T07: Warehouse Layout (EXO + Adjacency) ──────────────────────────

def generate_t07():
    """45 products, 6 zones, incompatibilities + temperature + adjacency.
    Needs EXO + adjacency encoding."""
    n_products = 45
    n_zones = 6

    # Zone adjacency: linear layout 1-2-3-4-5-6
    zone_adjacency = {
        1: [1, 2],
        2: [1, 2, 3],
        3: [2, 3, 4],
        4: [3, 4, 5],
        5: [4, 5, 6],
        6: [5, 6],
    }

    print(f"\nGenerating t07: {n_products} products, {n_zones} zones")

    # Assign temperature categories
    # Cold = zones 1-2, Warm = zones 5-6, Ambient = any
    cold_products = sorted(random.sample(range(1, n_products + 1), 10))
    remaining = [i for i in range(1, n_products + 1) if i not in cold_products]
    warm_products = sorted(random.sample(remaining, 10))
    ambient_products = [i for i in range(1, n_products + 1)
                        if i not in cold_products and i not in warm_products]

    temp_constraints = {}
    for p in cold_products:
        temp_constraints[p] = [1, 2]
    for p in warm_products:
        temp_constraints[p] = [5, 6]

    # Generate incompatibility conflicts — lower density since temp+adjacency add constraints
    density = 0.08
    conflicts = generate_hard_graph(n_products, n_zones, density)

    # Filter out conflicts between items that can never share a zone anyway
    meaningful_conflicts = []
    for a, b in conflicts:
        a_zones = set(temp_constraints.get(a, range(1, n_zones + 1)))
        b_zones = set(temp_constraints.get(b, range(1, n_zones + 1)))
        if a_zones & b_zones:
            meaningful_conflicts.append([a, b])
    conflicts = meaningful_conflicts
    print(f"  {len(conflicts)} meaningful incompatibility conflicts")

    # Generate adjacency pairs (supply chain items that must be near each other)
    # Only between ambient products (they have full zone flexibility)
    adjacency_candidates = []
    for i in range(len(ambient_products)):
        for j in range(i + 1, len(ambient_products)):
            adjacency_candidates.append([ambient_products[i], ambient_products[j]])
    random.shuffle(adjacency_candidates)
    adjacency_pairs = adjacency_candidates[:12]
    print(f"  {len(adjacency_pairs)} adjacency requirements")

    # Verify solvability
    solution = solve_coloring_sat(
        n_products, n_zones, conflicts,
        temp_constraints=temp_constraints,
        adjacency_pairs=adjacency_pairs,
        zone_adjacency=zone_adjacency
    )

    # If UNSAT, reduce constraints until solvable
    attempts = 0
    while solution is None and attempts < 100:
        print(f"  UNSAT — reducing constraints (attempt {attempts+1})")
        if len(adjacency_pairs) > 10:
            adjacency_pairs.pop()
        elif len(conflicts) > 50:
            conflicts.pop()
        else:
            adjacency_pairs.pop()
        solution = solve_coloring_sat(
            n_products, n_zones, conflicts,
            temp_constraints=temp_constraints,
            adjacency_pairs=adjacency_pairs,
            zone_adjacency=zone_adjacency
        )
        attempts += 1

    assert solution is not None, "t07 must be SAT-solvable!"
    print(f"  SAT solution found: {len(set(solution.values()))} zones used")
    print(f"  Final: {len(conflicts)} conflicts, {len(adjacency_pairs)} adjacency pairs")

    product_names = [
        "Electronics", "Chemicals", "Frozen_Food", "Pharmaceuticals", "Textiles",
        "Batteries", "Paint", "Fresh_Produce", "Metals", "Plastics",
        "Glass", "Paper", "Ceramics", "Lubricants", "Adhesives",
        "Solvents", "Fertilizer", "Seeds", "Dyes", "Resins",
        "Coatings", "Insulation", "Wiring", "Pipes", "Valves",
        "Sensors", "Motors", "Pumps", "Filters", "Bearings",
        "Fasteners", "Seals", "Gaskets", "Springs", "Connectors",
        "Cables", "Switches", "Relays", "Capacitors", "Resistors",
        "Inductors", "Transformers", "Actuators", "Encoders", "Regulators"
    ]

    products = {}
    for i in range(1, n_products + 1):
        if i in cold_products:
            cat = "cold"
        elif i in warm_products:
            cat = "warm"
        else:
            cat = "ambient"
        products[str(i)] = {
            "name": product_names[i-1] if i <= len(product_names) else f"Product_{i}",
            "category": cat,
        }

    problem = {
        "num_products": n_products,
        "num_zones": n_zones,
        "products": products,
        "incompatible_pairs": conflicts,
        "adjacency_pairs": adjacency_pairs,
        "zone_layout": "Linear: 1—2—3—4—5—6 (adjacent zones differ by 1)",
        "zone_adjacency": {str(k): v for k, v in zone_adjacency.items()},
        "temperature_zones": {
            "cold": [1, 2],
            "warm": [5, 6],
            "ambient": [1, 2, 3, 4, 5, 6]
        },
        "cold_required_products": cold_products,
        "warm_required_products": warm_products,
    }

    ground_truth = {
        "num_products": n_products,
        "num_zones": n_zones,
        "incompatible_pairs": conflicts,
        "adjacency_pairs": adjacency_pairs,
        "zone_adjacency": {str(k): v for k, v in zone_adjacency.items()},
        "cold_required_products": cold_products,
        "warm_required_products": warm_products,
    }

    return problem, ground_truth, solution


# ─── Main ──────────────────────────────────────────────────────────────

def main():
    base = Path(__file__).parent.parent / "tasks"

    # Generate all three
    t05_prob, t05_gt, t05_sol = generate_t05()
    t06_prob, t06_gt, t06_sol = generate_t06()
    t07_prob, t07_gt, t07_sol = generate_t07()

    # Write t05
    t05_dir = base / "t05_seq_scheduling"
    (t05_dir / "workspace" / "data" / "problem.json").write_text(
        json.dumps(t05_prob, indent=2))
    (t05_dir / "oracle" / "ground_truth.json").write_text(
        json.dumps(t05_gt, indent=2))
    print(f"\nt05 written: {len(t05_prob['conflicts'])} conflicts")

    # Write t06
    t06_dir = base / "t06_seq_timetabling"
    (t06_dir / "workspace" / "data" / "problem.json").write_text(
        json.dumps(t06_prob, indent=2))
    (t06_dir / "oracle" / "ground_truth.json").write_text(
        json.dumps(t06_gt, indent=2))
    print(f"t06 written: {len(t06_prob['enrollment_conflicts'])} conflicts")

    # Write t07
    t07_dir = base / "t07_seq_warehouse"
    (t07_dir / "workspace" / "data" / "problem.json").write_text(
        json.dumps(t07_prob, indent=2))
    (t07_dir / "oracle" / "ground_truth.json").write_text(
        json.dumps(t07_gt, indent=2))
    print(f"t07 written: {len(t07_prob['incompatible_pairs'])} conflicts, "
          f"{len(t07_prob['adjacency_pairs'])} adjacency pairs")

    # Print solutions for reference
    print("\n=== Reference Solutions ===")
    print(f"t05: {json.dumps({str(k): v for k, v in t05_sol.items()})[:200]}...")
    print(f"t06: {json.dumps({str(k): v for k, v in t06_sol.items()})[:200]}...")
    print(f"t07: {json.dumps({str(k): v for k, v in t07_sol.items()})[:200]}...")


if __name__ == "__main__":
    main()
