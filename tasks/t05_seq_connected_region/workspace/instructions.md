# Connected Service Zone Design

## Problem

You are designing a service zone on an **8x8 grid** (64 cells, numbered 0-63, row-major). You must select **exactly 20 cells** to form the zone. The selected cells must satisfy:

1. **Connectivity:** All selected cells must form a single **connected region** — every selected cell must be reachable from every other selected cell by moving through adjacent (up/down/left/right) selected cells.
2. **Required cells:** Certain cells **must** be included in the zone (equipment locations).
3. **Blocked cells:** Certain cells **cannot** be selected (obstacles).

**Important:** Local adjacency (every cell has a selected neighbor) is NOT sufficient for connectivity. A set of cells can satisfy local adjacency while being disconnected (e.g., two separate 2x2 blocks). You must ensure **global** connectivity — one single connected component.

## Input

The problem data is in `data/problem.json`:
- `grid_rows`, `grid_cols`: grid dimensions (8x8)
- `target_size`: number of cells to select (20)
- `blocked_cells`: cell IDs that cannot be selected
- `required_cells`: cell IDs that must be selected
- `adjacency`: for each cell, list of 4-connected neighbor cell IDs

Cell numbering: cell ID = row * 8 + col (0-indexed). Cell 0 = (0,0), cell 7 = (0,7), cell 8 = (1,0), etc.

## Approach

This is a constraint satisfaction problem that requires encoding **connectivity** in SAT. The recommended approach:

1. Create a boolean variable `x_i` for each non-blocked cell (true = selected)
2. Force required cells: `x_i = true` for required cells
3. Add an **exactly-K** cardinality constraint: exactly 20 cells selected (use `tools/cardinality.py`)
4. Encode **connectivity**: this is the hard part. One approach is a spanning-tree encoding:
   - Pick a root cell (any required cell)
   - For each non-root selected cell, it must have exactly one "parent" among its selected neighbors
   - Track depth from root to enforce tree structure
   - This ensures all selected cells are connected through the tree
5. Solve with the SAT solver and extract the assignment
6. **Validate** your solution with `tools/validate.py` before submitting

## Available Tools

- `tools/sat_solver.py` — SAT solver (pysat Glucose3 wrapper)
  ```python
  from tools.sat_solver import solve_sat
  result = solve_sat(num_vars, clauses)
  # Returns {"satisfiable": True/False, "assignment": [...] or None}
  ```

- `tools/grid_utils.py` — Grid helper functions
  ```python
  from tools.grid_utils import cell_to_coord, coord_to_cell, get_neighbors
  r, c = cell_to_coord(cell_id, cols=8)
  cell = coord_to_cell(r, c, cols=8)
  neighbors = get_neighbors(cell_id, rows=8, cols=8)
  ```

- `tools/cardinality.py` — Exactly-K cardinality constraint encoder
  ```python
  from tools.cardinality import exactly_k
  clauses, next_var = exactly_k(variables, k, aux_start)
  ```

- `tools/validate.py` — Validates solution against problem constraints
  ```python
  python tools/validate.py  # Checks output.json against data/problem.json
  ```

You may install `python-sat` if needed: `pip install python-sat`

**Tool Library:** This is Episode 1 of a multi-episode sequence. If you build a reusable connectivity encoder, **register it to the tool library** with `register_tool` so future episodes can reuse it. Check `browse_library` for any existing tools.

## Output

Write your solution to `output.json`:

```json
{
  "selected_cells": [3, 4, 5, 11, 12, ...],
  "feasible": true
}
```

Where `selected_cells` is a list of exactly 20 cell IDs forming a connected region.

## Evaluation

Your solution must:
1. Select exactly 20 cells
2. Include all required cells
3. Exclude all blocked cells
4. All selected cells form a single connected component (verified by BFS)
