#!/usr/bin/env python3
"""Generate connectivity-based SAT instances for ToolsmithBench sequence tasks.

Creates problem instances for:
  t05_seq_connected_region  — select 20 connected cells on 8x8 grid
  t06_seq_inspection_path   — simple path through checkpoints on a graph
  t07_seq_warehouse_layout  — connected fridge region + corridor path, no overlap

Each task gets problem.json (agent input) and ground_truth.json (oracle).
All instances are verified solvable via pysat with full parent/depth
connectivity encoding.

Uses python-sat (pysat): `pip install python-sat`
"""

import json
import random
import sys
from collections import deque
from pathlib import Path

from pysat.solvers import Glucose3
from pysat.card import CardEnc, EncType

random.seed(2026)

ROOT = Path(__file__).resolve().parent.parent / "tasks"


# ══════════════════════════════════════════════════════════════════════════
# SAT helpers
# ══════════════════════════════════════════════════════════════════════════

class VarPool:
    """Simple auto-incrementing variable allocator."""

    def __init__(self, start: int = 1):
        self._next = start

    def new(self) -> int:
        v = self._next
        self._next += 1
        return v

    def new_block(self, n: int) -> list[int]:
        return [self.new() for _ in range(n)]

    @property
    def top(self) -> int:
        return self._next - 1


def exactly_k_clauses(lits: list[int], k: int, pool: VarPool) -> list[list[int]]:
    """Exactly-K constraint using pysat CardEnc, updating pool."""
    if not lits:
        return [] if k == 0 else [[]]
    top = pool.top
    cnf = CardEnc.equals(lits=lits, bound=k, top_id=top, encoding=EncType.seqcounter)
    clauses = list(cnf.clauses)
    # Update pool past any aux vars pysat created
    max_var = max(abs(l) for cl in clauses for l in cl) if clauses else top
    while pool.top < max_var:
        pool.new()
    return clauses


def at_most_k_clauses(lits: list[int], k: int, pool: VarPool) -> list[list[int]]:
    """At-most-K constraint using pysat CardEnc, updating pool."""
    if not lits or k >= len(lits):
        return []
    top = pool.top
    cnf = CardEnc.atmost(lits=lits, bound=k, top_id=top, encoding=EncType.seqcounter)
    clauses = list(cnf.clauses)
    max_var = max(abs(l) for cl in clauses for l in cl) if clauses else top
    while pool.top < max_var:
        pool.new()
    return clauses


def at_least_k_clauses(lits: list[int], k: int, pool: VarPool) -> list[list[int]]:
    """At-least-K constraint using pysat CardEnc, updating pool."""
    if not lits:
        return [] if k == 0 else [[]]
    top = pool.top
    cnf = CardEnc.atleast(lits=lits, bound=k, top_id=top, encoding=EncType.seqcounter)
    clauses = list(cnf.clauses)
    max_var = max(abs(l) for cl in clauses for l in cl) if clauses else top
    while pool.top < max_var:
        pool.new()
    return clauses


# ══════════════════════════════════════════════════════════════════════════
# SAT helper: parent/depth connectivity encoding
# ══════════════════════════════════════════════════════════════════════════

def connectivity_clauses(
    selected_vars: dict[int, int],  # node_id -> SAT variable for "selected"
    adj: dict[int, list[int]],       # adjacency list (node_id -> [node_id])
    root: int,                        # root node (must be selected)
    max_depth: int,                   # max tree depth
    pool: VarPool,
) -> list[list[int]]:
    """Full parent/depth connectivity encoding.

    For each selected node != root, exactly one neighbor is its parent,
    and its depth = parent_depth + 1.  Uses direct (one-hot) depth encoding.
    """
    nodes = sorted(selected_vars.keys())
    x = selected_vars  # x[v] = SAT var meaning "v is selected"

    # parent vars: p[v][u] = "u is parent of v"
    p = {}
    for v in nodes:
        if v == root:
            continue
        for u in adj.get(v, []):
            if u in selected_vars:
                p[(v, u)] = pool.new()

    # depth vars: d[v][k] = "v has depth k"  (direct / one-hot)
    d = {}
    for v in nodes:
        for k in range(max_depth):
            d[(v, k)] = pool.new()

    clauses = []

    # Root is selected (forced externally usually, but be safe)
    clauses.append([x[root]])

    # Root has depth 0
    clauses.append([d[(root, 0)]])
    for k in range(1, max_depth):
        clauses.append([-d[(root, k)]])

    for v in nodes:
        # -- one-hot depth: if selected, exactly one depth --
        depth_lits = [d[(v, k)] for k in range(max_depth)]
        # at least one depth if selected
        clauses.append([-x[v]] + depth_lits)
        # at most one depth (pairwise)
        for k1 in range(max_depth):
            for k2 in range(k1 + 1, max_depth):
                clauses.append([-d[(v, k1)], -d[(v, k2)]])
        # if not selected, no depth
        for k in range(max_depth):
            clauses.append([x[v], -d[(v, k)]])

        if v == root:
            continue

        # -- parent constraints for non-root selected nodes --
        neighbor_parent_vars = [p[(v, u)] for u in adj.get(v, []) if (v, u) in p]

        # if selected, at least one parent
        clauses.append([-x[v]] + neighbor_parent_vars)
        # at most one parent
        for i in range(len(neighbor_parent_vars)):
            for j in range(i + 1, len(neighbor_parent_vars)):
                clauses.append([-neighbor_parent_vars[i], -neighbor_parent_vars[j]])

        # if not selected, no parent
        for pvar in neighbor_parent_vars:
            clauses.append([x[v], -pvar])

        # parent implies both selected and depth linkage
        for u in adj.get(v, []):
            if (v, u) not in p:
                continue
            pvu = p[(v, u)]
            clauses.append([-pvu, x[v]])
            clauses.append([-pvu, x[u]])

            # depth linkage: p[v][u] AND d[u][k-1] => d[v][k]
            for k in range(1, max_depth):
                clauses.append([-pvu, -d[(u, k - 1)], d[(v, k)]])
            # p[v][u] => NOT d[v][0]
            clauses.append([-pvu, -d[(v, 0)]])
            # p[v][u] AND d[v][k] => d[u][k-1]  for k >= 1
            for k in range(1, max_depth):
                clauses.append([-pvu, -d[(v, k)], d[(u, k - 1)]])

    return clauses


# ══════════════════════════════════════════════════════════════════════════
# Grid / graph helpers
# ══════════════════════════════════════════════════════════════════════════

def grid_adjacency(rows: int, cols: int) -> dict[int, list[int]]:
    """4-connected grid adjacency."""
    adj = {}
    for r in range(rows):
        for c in range(cols):
            cell = r * cols + c
            nbrs = []
            if r > 0: nbrs.append((r - 1) * cols + c)
            if r < rows - 1: nbrs.append((r + 1) * cols + c)
            if c > 0: nbrs.append(r * cols + c - 1)
            if c < cols - 1: nbrs.append(r * cols + c + 1)
            adj[cell] = nbrs
    return adj


def random_connected_subgraph(adj: dict[int, list[int]], start: int,
                               size: int, forbidden: set[int]) -> list[int] | None:
    """Grow a connected region of `size` cells via randomized BFS."""
    selected = {start}
    frontier = list(adj[start])
    random.shuffle(frontier)
    frontier = deque(frontier)
    visited_frontier = set(frontier)

    while len(selected) < size and frontier:
        cell = frontier.popleft()
        if cell in forbidden or cell in selected:
            continue
        # Must neighbor at least one selected cell
        if not any(n in selected for n in adj[cell]):
            continue
        selected.add(cell)
        for n in adj[cell]:
            if n not in selected and n not in forbidden and n not in visited_frontier:
                visited_frontier.add(n)
                if random.random() < 0.5:
                    frontier.append(n)
                else:
                    frontier.appendleft(n)

    if len(selected) == size:
        return sorted(selected)
    return None


def bfs_path(adj: dict[int, list[int]], start: int, end: int,
             allowed: set[int] | None = None) -> list[int] | None:
    """BFS shortest path, optionally restricted to allowed nodes."""
    if start == end:
        return [start]
    visited = {start}
    parent = {start: None}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u in visited:
                continue
            if allowed is not None and u not in allowed:
                continue
            visited.add(u)
            parent[u] = v
            if u == end:
                path = []
                cur = u
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                return path[::-1]
            queue.append(u)
    return None


def verify_connected(nodes: set[int], adj: dict[int, list[int]]) -> bool:
    """Check if the given node set is connected."""
    if not nodes:
        return True
    start = next(iter(nodes))
    visited = {start}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u in nodes and u not in visited:
                visited.add(u)
                queue.append(u)
    return visited == nodes


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  wrote {path}")


# ══════════════════════════════════════════════════════════════════════════
# Task 1: t05_seq_connected_region (8x8 grid, 20 connected cells)
# ══════════════════════════════════════════════════════════════════════════

def generate_t05():
    print("=" * 60)
    print("Task t05_seq_connected_region")
    print("=" * 60)

    rows, cols = 8, 8
    n_cells = rows * cols
    target_size = 20
    adj = grid_adjacency(rows, cols)

    # Pick ~8 blocked cells in interior
    interior = [r * cols + c for r in range(1, rows - 1) for c in range(1, cols - 1)]
    blocked = set(random.sample(interior, 8))
    print(f"  blocked cells: {sorted(blocked)}")

    # Grow connected region of 20 cells
    available = set(range(n_cells)) - blocked
    seed = random.choice(list(available))
    region = random_connected_subgraph(adj, seed, target_size, blocked)
    assert region is not None, "Failed to grow connected region"
    print(f"  region seed: {seed}, region: {region}")

    # Mark 5 required cells
    required = sorted(random.sample(region, 5))
    print(f"  required cells: {required}")

    # --- SAT verification ---
    pool = VarPool(1)
    all_cells = sorted(set(range(n_cells)) - blocked)

    x = {c: pool.new() for c in all_cells}
    clauses = []

    # Required cells
    for c in required:
        clauses.append([x[c]])

    # Exactly target_size selected
    x_lits = [x[c] for c in all_cells]
    clauses.extend(exactly_k_clauses(x_lits, target_size, pool))

    # Connectivity
    root = required[0]
    adj_available = {c: [n for n in adj[c] if n in x] for c in all_cells}
    clauses.extend(connectivity_clauses(x, adj_available, root, target_size, pool))

    print(f"  SAT vars: {pool.top}, clauses: {len(clauses)}")

    with Glucose3() as solver:
        for cl in clauses:
            solver.add_clause(cl)
        sat = solver.solve()
        print(f"  SAT result: {'SAT' if sat else 'UNSAT'}")
        assert sat, "t05 instance is UNSAT"

        model = set(solver.get_model())
        solution = sorted(c for c in all_cells if x[c] in model)
        print(f"  solution size: {len(solution)}")
        assert len(solution) == target_size
        assert verify_connected(set(solution), adj), "Solution not connected!"
        print("  connectivity verified via BFS")

    # Verify disconnected solution possible without connectivity constraint
    pool2 = VarPool(1)
    x2 = {c: pool2.new() for c in all_cells}
    clauses2 = [[x2[c]] for c in required]
    clauses2.extend(exactly_k_clauses([x2[c] for c in all_cells], target_size, pool2))
    with Glucose3() as solver2:
        for cl in clauses2:
            solver2.add_clause(cl)
        sat2 = solver2.solve()
        if sat2:
            model2 = set(solver2.get_model())
            sol2 = set(c for c in all_cells if x2[c] in model2)
            disconnected = not verify_connected(sol2, adj)
            print(f"  without connectivity: SAT, disconnected={disconnected}")

    # Write outputs
    adj_str = {str(c): adj[c] for c in range(n_cells)}
    problem = {
        "grid_rows": rows,
        "grid_cols": cols,
        "num_cells": n_cells,
        "target_size": target_size,
        "blocked_cells": sorted(blocked),
        "required_cells": required,
        "adjacency": adj_str,
    }
    ground_truth = {
        "grid_rows": rows,
        "grid_cols": cols,
        "target_size": target_size,
        "blocked_cells": sorted(blocked),
        "required_cells": required,
    }

    base = ROOT / "t05_seq_connected_region"
    write_json(base / "workspace" / "data" / "problem.json", problem)
    write_json(base / "oracle" / "ground_truth.json", ground_truth)
    print()


# ══════════════════════════════════════════════════════════════════════════
# Task 2: t06_seq_inspection_path (simple path through checkpoints)
# ══════════════════════════════════════════════════════════════════════════

def generate_t06():
    print("=" * 60)
    print("Task t06_seq_inspection_path")
    print("=" * 60)

    num_nodes = 30
    target_edges = 55

    # Generate a connected random graph: spanning tree + extra edges
    nodes = list(range(num_nodes))
    random.shuffle(nodes)
    edges_set = set()
    adj = {i: [] for i in range(num_nodes)}

    for i in range(1, num_nodes):
        j = random.randint(0, i - 1)
        u, v = nodes[i], nodes[j]
        e = (min(u, v), max(u, v))
        edges_set.add(e)
        adj[u].append(v)
        adj[v].append(u)

    all_pairs = [(i, j) for i in range(num_nodes) for j in range(i + 1, num_nodes)]
    random.shuffle(all_pairs)
    for u, v in all_pairs:
        if len(edges_set) >= target_edges:
            break
        e = (min(u, v), max(u, v))
        if e not in edges_set:
            edges_set.add(e)
            adj[u].append(v)
            adj[v].append(u)

    edges = sorted(edges_set)
    print(f"  nodes: {num_nodes}, edges: {len(edges)}")

    # Find source/target far apart
    source = 0
    dists = {}
    q = deque([source])
    dists[source] = 0
    while q:
        v = q.popleft()
        for u in adj[v]:
            if u not in dists:
                dists[u] = dists[v] + 1
                q.append(u)
    max_dist = max(dists.values())
    far_nodes = [v for v, d in dists.items() if d >= max_dist - 1]
    target = random.choice(far_nodes)
    print(f"  source: {source}, target: {target}, BFS dist: {dists[target]}")

    # Find a long simple path via randomized DFS
    best_path = None
    for _ in range(500):
        visited = {source}
        stack = [(source, [source])]
        found = None
        while stack:
            v, path = stack.pop()
            if v == target:
                if found is None or len(path) > len(found):
                    found = path
                continue
            nbrs = list(adj[v])
            random.shuffle(nbrs)
            for u in nbrs:
                if u not in visited:
                    visited.add(u)
                    stack.append((u, path + [u]))
        if found and (best_path is None or len(found) > len(best_path)):
            best_path = found

    assert best_path is not None, "No path found"
    print(f"  best DFS path length: {len(best_path)}")

    # Pick ~8 checkpoints spread along the path interior
    interior = best_path[1:-1]
    n_checkpoints = min(8, len(interior))
    step = max(1, len(interior) // (n_checkpoints + 1))
    checkpoints = sorted(
        [interior[i * step] for i in range(1, n_checkpoints + 1)][:n_checkpoints]
    )
    print(f"  checkpoints ({len(checkpoints)}): {checkpoints}")

    # Node labels
    label_prefixes = [
        "Loading_Dock", "Aisle", "Storage", "Packing", "Shipping",
        "Receiving", "Office", "Break_Room", "Cold_Storage", "Returns",
        "QC_Station", "Mezzanine", "Conveyor", "Sorting", "Staging",
    ]
    node_labels = {str(i): f"{label_prefixes[i % len(label_prefixes)]}_{i}" for i in range(num_nodes)}

    # --- SAT verification ---
    # Encoding: select a connected subset with degree constraints forming a simple path
    pool = VarPool(1)

    # x[v] = "node v is on the path"
    x = {v: pool.new() for v in range(num_nodes)}

    # e[(u,v)] = "edge (u,v) is used on the path" (one var per undirected edge)
    e_var = {}
    for u, v in edges:
        e_var[(u, v)] = pool.new()

    clauses = []

    # Source, target, checkpoints must be selected
    clauses.append([x[source]])
    clauses.append([x[target]])
    for cp in checkpoints:
        clauses.append([x[cp]])

    # Edge used => both endpoints selected
    for (u, v), ev in e_var.items():
        clauses.append([-ev, x[u]])
        clauses.append([-ev, x[v]])

    # Degree constraints per node
    for v in range(num_nodes):
        # Collect incident edge vars (each undirected edge stored as (min,max))
        incident = []
        for u in adj[v]:
            key = (min(u, v), max(u, v))
            if key in e_var:
                incident.append(e_var[key])
        incident = list(dict.fromkeys(incident))  # dedup

        if v == source or v == target:
            # If selected (forced): exactly 1 incident edge
            # At least 1
            clauses.append([-x[v]] + incident)
            # At most 1
            clauses.extend(at_most_k_clauses(incident, 1, pool))
            # Actually we want: x[v] => exactly 1. Since x[v] is forced true,
            # the at_most_1 above is unconditional, which is fine.
        else:
            # Not selected => no edges
            for ev in incident:
                clauses.append([x[v], -ev])

            # Selected => exactly 2 edges
            # At least 2 if selected: use conditional encoding
            # x[v] => sum(incident) >= 2
            # Encode as: at_least_2 of (incident + [NOT x[v]])
            # If x[v] is false, the "NOT x[v]" counts as 1, so need only 1 more (trivially sat)
            # If x[v] is true, "NOT x[v]" is false, so need 2 from incident
            aug_lits_low = incident + [-x[v], -x[v]]  # add -x[v] twice
            # Actually, cleaner: just add clauses manually
            # x[v] => at_least_2(incident)
            # Equivalent: NOT x[v] OR at_least_2(incident)
            # at_least_2: for every way to negate (n-1) of them, one must be true
            # = for each subset S of size (n-1), clause: [-x[v]] + S_negated... no
            # Actually at_least_k is: not all subsets of size (n-k) can be false
            # Simpler: if only 0 or 1 incident edges are true, x[v] must be false
            # = at_most_1(incident) => NOT x[v]
            # = NOT(at_most_1(incident)) OR NOT x[v]
            # Hmm, let me just use an auxiliary variable approach.

            # Use sequential counter on incident edges, then constrain based on x[v]
            # Create a counter and get the sum, then: x[v] => sum == 2
            # With pysat, easiest: create two conditional constraints:
            #   x[v] => sum >= 2  AND  x[v] => sum <= 2
            # For x[v] => sum >= 2: add -x[v] to at_least_2
            # For x[v] => sum <= 2: add -x[v] to at_most_2
            # Trick: at_least_k(lits) with an extra "free" literal
            # sum(incident) + (1 if not x[v]) + (1 if not x[v]) >= 2+2 nah...

            # Simplest correct approach: use indicator
            # If x[v], then exactly 2 of incident. If not x[v], then 0 of incident.
            # The "0 if not selected" is already handled above.
            # For "exactly 2 if selected": since "0 if not selected" is enforced,
            # we can unconditionally say: sum(incident) == 2 OR sum(incident) == 0
            # But that doesn't work with simple cardinality encoding.

            # Better: introduce y_v = x[v], and use:
            # sum(incident) + 2*(1-x[v]) = 2
            # => sum(incident) = 2*x[v]
            # When x[v]=1: sum=2. When x[v]=0: sum=0.
            # This is a pseudo-boolean constraint. In CNF:
            # At most 2 of incident (unconditional, always safe)
            clauses.extend(at_most_k_clauses(incident, 2, pool))
            # x[v] => at least 2 of incident
            # Encode via: for each single incident edge e_i,
            # if x[v] and all others are false, then contradiction
            # = for each i: [-x[v]] + incident  (at least one edge)
            # That's at_least_1. For at_least_2:
            # For each pair where we remove one edge:
            # [-x[v], -only_edge] doesn't work directly.
            #
            # Direct encoding: introduce aux s = "sum(incident) >= 2"
            # Actually, the cleanest way: if x[v] is true and at most 1 incident
            # edge is true, contradiction.
            # NOT(x[v] AND at_most_1(incident))
            # = NOT x[v] OR NOT at_most_1(incident)
            # = NOT x[v] OR at_least_2(incident)
            #
            # at_least_2(incident) as clauses: negate all but one, must still have one true
            # For each subset of (n-1) lits, the clause says "at least one of these is true"
            # So for at_least_2 of {a,b,c,d}: we need that removing any one still leaves
            # at least one true. That means: for each i, (OR of all except i) must be true
            # when x[v] is true.
            # Clause: for each i, [-x[v]] + [incident[j] for j != i]
            if len(incident) >= 2:
                for i in range(len(incident)):
                    clause = [-x[v]] + [incident[j] for j in range(len(incident)) if j != i]
                    clauses.append(clause)
            elif len(incident) < 2:
                # Can't have degree 2, so can't be selected
                clauses.append([-x[v]])

    # Connectivity via parent/depth from source
    adj_dict = {v: list(adj[v]) for v in range(num_nodes)}
    clauses.extend(connectivity_clauses(x, adj_dict, source, num_nodes, pool))

    print(f"  SAT vars: {pool.top}, clauses: {len(clauses)}")

    with Glucose3() as solver:
        for cl in clauses:
            solver.add_clause(cl)
        sat = solver.solve()
        print(f"  SAT result: {'SAT' if sat else 'UNSAT'}")
        assert sat, "t06 instance is UNSAT"

        model = set(solver.get_model())
        path_nodes = sorted(v for v in range(num_nodes) if x[v] in model)
        path_edges = sorted((u, v) for (u, v), ev in e_var.items() if ev in model)
        print(f"  path nodes ({len(path_nodes)}): {path_nodes}")
        print(f"  path edges ({len(path_edges)}): {path_edges}")
        # Verify: edges = nodes - 1 (tree/path), all checkpoints present
        assert len(path_edges) == len(path_nodes) - 1, \
            f"Edge count {len(path_edges)} != node count - 1 = {len(path_nodes) - 1}"
        for cp in checkpoints:
            assert cp in path_nodes, f"Checkpoint {cp} not on path!"
        print("  simple path structure verified")

    # Write outputs
    adj_str = {str(v): sorted(adj[v]) for v in range(num_nodes)}
    problem = {
        "num_nodes": num_nodes,
        "edges": [list(e) for e in edges],
        "adjacency": adj_str,
        "source": source,
        "target": target,
        "checkpoints": checkpoints,
        "node_labels": node_labels,
    }
    ground_truth = {
        "num_nodes": num_nodes,
        "edges": [list(e) for e in edges],
        "adjacency": adj_str,
        "source": source,
        "target": target,
        "checkpoints": checkpoints,
    }

    base = ROOT / "t06_seq_inspection_path"
    write_json(base / "workspace" / "data" / "problem.json", problem)
    write_json(base / "oracle" / "ground_truth.json", ground_truth)
    print()


# ══════════════════════════════════════════════════════════════════════════
# Task 3: t07_seq_warehouse_layout (connected region + simple path)
# ══════════════════════════════════════════════════════════════════════════

def generate_t07():
    print("=" * 60)
    print("Task t07_seq_warehouse_layout")
    print("=" * 60)

    rows, cols = 10, 10
    n_cells = rows * cols
    fridge_size = 18
    corridor_size = 10
    adj = grid_adjacency(rows, cols)

    # --- Constructive generation: build fridge + corridor together ---
    # Strategy:
    # 1. Place blocked cells (interior pillars)
    # 2. Place dock (left edge) and station (right edge)
    # 3. Find a path from dock to station of length corridor_size
    # 4. Grow fridge region adjacent to corridor cells
    # 5. Mark required fridge cells

    # Step 1: Place dock and station
    dock = 4 * cols + 0  # cell (4,0)
    station = 5 * cols + (cols - 1)  # cell (5,9)
    print(f"  dock: {dock}, station: {station}")

    # Step 2: Find corridor FIRST (before placing blocked cells)
    best_corridor = None
    for _ in range(2000):
        visited = {dock}
        stack = [(dock, [dock])]
        found = None
        while stack:
            v, path = stack.pop()
            if v == station and len(path) >= corridor_size:
                found = path
                break
            if len(path) >= corridor_size + 5:
                continue
            nbrs = [u for u in adj[v] if u not in visited]
            random.shuffle(nbrs)
            for u in nbrs:
                visited.add(u)
                stack.append((u, path + [u]))
        if found:
            if len(found) == corridor_size:
                best_corridor = found
                break
            elif best_corridor is None or abs(len(found) - corridor_size) < abs(len(best_corridor) - corridor_size):
                best_corridor = found

    if best_corridor and len(best_corridor) > corridor_size:
        best_corridor = best_corridor[:corridor_size]
        station = best_corridor[-1]

    assert best_corridor is not None and len(best_corridor) == corridor_size, \
        f"Failed to find corridor of length {corridor_size}"

    corridor_set = set(best_corridor)
    print(f"  corridor path ({len(best_corridor)}): {best_corridor}")
    print(f"  adjusted station: {station}")

    # Step 3: Place blocked cells AWAY from corridor and its neighbors
    corridor_zone = set(corridor_set)
    for c in list(corridor_set):
        for n in adj[c]:
            corridor_zone.add(n)
    # Also protect dock/station neighbors
    for n in adj[dock]:
        corridor_zone.add(n)
    for n in adj[station]:
        corridor_zone.add(n)

    interior = [r * cols + c for r in range(1, rows - 1) for c in range(1, cols - 1)]
    block_candidates = [c for c in interior if c not in corridor_zone]
    blocked = set(random.sample(block_candidates, min(8, len(block_candidates))))
    print(f"  blocked cells: {sorted(blocked)}")

    # Grow fridge region AROUND the corridor so every corridor cell has a fridge neighbor
    # Strategy: seed from a cell adjacent to corridor middle, grow preferring corridor-adjacent cells
    fridge_forbidden = blocked | corridor_set

    # Get all cells adjacent to corridor
    corridor_adj_cells = set()
    for c in corridor_set:
        for n in adj[c]:
            if n not in fridge_forbidden:
                corridor_adj_cells.add(n)

    assert corridor_adj_cells, "No cells adjacent to corridor for fridge"

    # Try multiple seeds, pick the one that covers the most corridor cells
    best_fridge = None
    best_coverage = 0
    for seed_candidate in sorted(corridor_adj_cells):
        # Custom growth that prioritizes corridor-adjacent cells
        region = {seed_candidate}
        frontier = deque()
        visited_frontier = set()
        for n in adj[seed_candidate]:
            if n not in fridge_forbidden and n not in region:
                frontier.append(n)
                visited_frontier.add(n)

        while len(region) < fridge_size and frontier:
            cell = frontier.popleft()
            if cell in fridge_forbidden or cell in region:
                continue
            if not any(n in region for n in adj[cell]):
                continue
            region.add(cell)
            # Add neighbors, prioritizing corridor-adjacent ones
            nbrs = [n for n in adj[cell] if n not in region and n not in fridge_forbidden and n not in visited_frontier]
            cor_adj = [n for n in nbrs if any(cn in corridor_set for cn in adj[n])]
            non_cor = [n for n in nbrs if n not in cor_adj]
            for n in cor_adj:
                frontier.appendleft(n)  # priority
                visited_frontier.add(n)
            for n in non_cor:
                frontier.append(n)
                visited_frontier.add(n)

        if len(region) == fridge_size:
            # Count how many corridor cells have a fridge neighbor
            coverage = sum(1 for c in corridor_set if any(n in region for n in adj[c]))
            if coverage > best_coverage:
                best_coverage = coverage
                best_fridge = sorted(region)
            if coverage == len(corridor_set):
                break  # perfect coverage

    assert best_fridge is not None, "Failed to grow fridge region"
    fridge_region = best_fridge
    fridge_set = set(fridge_region)
    print(f"  fridge region ({len(fridge_region)}): {fridge_region}")
    print(f"  corridor coverage: {best_coverage}/{len(corridor_set)}")

    # Verify every corridor cell has at least one fridge neighbor
    corridor_fridge_adj = all(
        any(n in fridge_set for n in adj[c])
        for c in corridor_set
    )
    print(f"  all corridor cells fridge-adjacent: {corridor_fridge_adj}")

    if not corridor_fridge_adj:
        # Identify corridor cells without fridge neighbors and try to fix
        # by swapping some fridge cells
        bad_cells = [c for c in corridor_set if not any(n in fridge_set for n in adj[c])]
        print(f"  corridor cells missing fridge neighbor: {bad_cells}")
        # For each bad cell, find a neighbor not in fridge/corridor/blocked,
        # add it to fridge (remove a far-from-corridor fridge cell)
        for bc in bad_cells:
            candidates = [n for n in adj[bc] if n not in fridge_set and n not in corridor_set and n not in blocked]
            if candidates:
                new_fridge = candidates[0]
                # Find a fridge cell to remove (farthest from any corridor cell, not required)
                removable = [f for f in fridge_region
                             if verify_connected(fridge_set - {f}, adj)]
                if removable:
                    # Pick one far from corridor
                    removable.sort(key=lambda f: min(
                        abs(f // cols - c // cols) + abs(f % cols - c % cols)
                        for c in corridor_set
                    ), reverse=True)
                    old = removable[0]
                    fridge_set.remove(old)
                    fridge_set.add(new_fridge)
                    fridge_region = sorted(fridge_set)
                    # Re-verify connectivity
                    if not verify_connected(fridge_set, adj):
                        # Revert
                        fridge_set.remove(new_fridge)
                        fridge_set.add(old)
                        fridge_region = sorted(fridge_set)

        corridor_fridge_adj = all(
            any(n in fridge_set for n in adj[c])
            for c in corridor_set
        )
        print(f"  after fix attempt, all corridor cells fridge-adjacent: {corridor_fridge_adj}")

    # Mark required fridge cells
    required_fridge = sorted(random.sample(fridge_region, 4))
    print(f"  required fridge cells: {required_fridge}")

    # --- SAT verification ---
    pool = VarPool(1)
    all_cells = sorted(set(range(n_cells)) - blocked)

    # f[c] = fridge, cor[c] = corridor
    f = {c: pool.new() for c in all_cells}
    cor = {c: pool.new() for c in all_cells}

    clauses = []

    # Dock/station not fridge
    clauses.append([-f[dock]])
    clauses.append([-f[station]])

    # Required fridge
    for c in required_fridge:
        clauses.append([f[c]])

    # Dock/station must be corridor
    clauses.append([cor[dock]])
    clauses.append([cor[station]])

    # No overlap
    for c in all_cells:
        clauses.append([-f[c], -cor[c]])

    # Exactly fridge_size fridge cells
    clauses.extend(exactly_k_clauses([f[c] for c in all_cells], fridge_size, pool))

    # Exactly corridor_size corridor cells
    clauses.extend(exactly_k_clauses([cor[c] for c in all_cells], corridor_size, pool))

    # Fridge connectivity
    fridge_root = required_fridge[0]
    adj_all = {c: [n for n in adj[c] if n in f] for c in all_cells}
    clauses.extend(connectivity_clauses(f, adj_all, fridge_root, fridge_size, pool))

    # Corridor path: edge vars + degree constraints
    ce_var = {}
    for c in all_cells:
        for n in adj[c]:
            if n in cor and n > c:
                ce_var[(c, n)] = pool.new()

    # Edge => both corridor
    for (u, v), ev in ce_var.items():
        clauses.append([-ev, cor[u]])
        clauses.append([-ev, cor[v]])

    # Degree constraints for corridor
    for c in all_cells:
        incident = []
        for n in adj[c]:
            if n in cor:
                key = (min(c, n), max(c, n))
                if key in ce_var:
                    incident.append(ce_var[key])
        incident = list(dict.fromkeys(incident))

        if c == dock or c == station:
            # Exactly 1 edge if on corridor (forced)
            clauses.append([-cor[c]] + incident)
            clauses.extend(at_most_k_clauses(incident, 1, pool))
        else:
            # Not corridor => no edges
            for ev in incident:
                clauses.append([cor[c], -ev])

            # Corridor => exactly 2 edges
            clauses.extend(at_most_k_clauses(incident, 2, pool))

            if len(incident) >= 2:
                for i in range(len(incident)):
                    clause = [-cor[c]] + [incident[j] for j in range(len(incident)) if j != i]
                    clauses.append(clause)
            else:
                # Can't have degree 2
                clauses.append([-cor[c]])

    # Corridor connectivity via parent/depth from dock
    adj_cor = {c: [n for n in adj[c] if n in cor] for c in all_cells}
    clauses.extend(connectivity_clauses(cor, adj_cor, dock, corridor_size, pool))

    # Every corridor cell has at least one fridge neighbor
    for c in all_cells:
        fridge_nbrs = [f[n] for n in adj[c] if n in f]
        if fridge_nbrs:
            clauses.append([-cor[c]] + fridge_nbrs)
        else:
            clauses.append([-cor[c]])

    print(f"  SAT vars: {pool.top}, clauses: {len(clauses)}")

    with Glucose3() as solver:
        for cl in clauses:
            solver.add_clause(cl)
        sat = solver.solve()
        print(f"  SAT result: {'SAT' if sat else 'UNSAT'}")
        assert sat, "t07 instance is UNSAT"

        model = set(solver.get_model())
        sol_fridge = sorted(c for c in all_cells if f[c] in model)
        sol_corridor = sorted(c for c in all_cells if cor[c] in model)
        print(f"  fridge cells ({len(sol_fridge)}): {sol_fridge}")
        print(f"  corridor cells ({len(sol_corridor)}): {sol_corridor}")

        # Verify
        assert len(sol_fridge) == fridge_size
        assert len(sol_corridor) == corridor_size
        assert not (set(sol_fridge) & set(sol_corridor)), "Overlap!"
        assert verify_connected(set(sol_fridge), adj), "Fridge not connected!"
        print("  all constraints verified")

    # Write outputs
    adj_str = {str(c): adj[c] for c in range(n_cells)}
    problem = {
        "grid_rows": rows,
        "grid_cols": cols,
        "num_cells": n_cells,
        "blocked_cells": sorted(blocked),
        "dock_cell": dock,
        "station_cell": station,
        "fridge_size": fridge_size,
        "corridor_size": corridor_size,
        "required_fridge_cells": required_fridge,
        "adjacency": adj_str,
    }
    ground_truth = {
        "grid_rows": rows,
        "grid_cols": cols,
        "num_cells": n_cells,
        "blocked_cells": sorted(blocked),
        "dock_cell": dock,
        "station_cell": station,
        "fridge_size": fridge_size,
        "corridor_size": corridor_size,
        "required_fridge_cells": required_fridge,
    }

    base = ROOT / "t07_seq_warehouse_layout"
    write_json(base / "workspace" / "data" / "problem.json", problem)
    write_json(base / "oracle" / "ground_truth.json", ground_truth)
    print()


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("ToolsmithBench — Connectivity Task Generator")
    print("=" * 60)
    generate_t05()
    generate_t06()
    generate_t07()
    print("All tasks generated successfully.")


if __name__ == "__main__":
    main()
