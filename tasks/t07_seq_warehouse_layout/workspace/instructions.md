# Warehouse Layout Design

## Problem

You are designing the layout for a **10x10 warehouse grid** (100 cells). You must place two structures:

1. **Refrigerated area:** Select exactly **18 cells** forming a **connected region** (all cells reachable from each other through adjacent selected cells). Must include required equipment locations.
2. **Picking corridor:** Select exactly **10 cells** forming a **simple path** from the **dock** to the **packing station**. The corridor is the aisle workers walk through.

The structures must satisfy:
- **No overlap:** A cell cannot be both refrigerated and corridor
- **Adjacency:** Every corridor cell must have at least one refrigerated neighbor (the corridor runs alongside the fridge area)
- **Blocked cells:** Some cells are structural pillars and cannot be used for either structure
- **Required fridge cells:** Certain cells must be in the refrigerated area (equipment locations)

## Input

The problem data is in `data/problem.json`:
- `grid_rows`, `grid_cols`: grid dimensions (10x10)
- `blocked_cells`: cell IDs that cannot be used
- `dock_cell`: starting cell for corridor path
- `station_cell`: ending cell for corridor path
- `fridge_size`: number of cells for refrigerated area (18)
- `corridor_size`: number of cells for picking corridor (10)
- `required_fridge_cells`: cell IDs that must be in the fridge area
- `adjacency`: for each cell, list of 4-connected neighbors

Cell numbering: cell ID = row * 10 + col (0-indexed).

## Approach

This requires two structural SAT encodings that interact:

1. **Fridge variables:** `f_i` for each cell (true = refrigerated)
2. **Corridor variables:** `c_i` for each cell (true = corridor)
3. **No overlap:** `(-f_i OR -c_i)` for all cells
4. **Fridge: connected region** — use a connectivity encoder (parent/depth spanning tree)
5. **Corridor: simple path** — use connectivity + degree constraints:
   - Every pair of adjacent corridor cells counts as an edge. You cannot omit edges between selected neighbors.
   - Dock and station: exactly 1 corridor edge
   - Other corridor nodes: exactly 2 corridor edges
6. **Corridor adjacency to fridge:** for each cell, if corridor then at least one neighbor is fridge
7. **Cardinality:** exactly 18 fridge cells, exactly 10 corridor cells
8. **Required/blocked constraints**

## Available Tools

- `tools/sat_solver.py` — SAT solver (pysat Glucose3 wrapper)
- `tools/warehouse_grid.py` — Grid helper for the 10x10 warehouse
- `tools/validate.py` — Validates solution against all constraints

## Output

The example illustrates the JSON format only. Use the actual problem data and required counts.

Write your solution to `output.json`:

```json
{
  "fridge_cells": [10, 11, 12, 20, 21],
  "corridor_cells": [40, 41, 42, 43],
  "feasible": true
}
```

## Evaluation

Your solution must:
1. Select exactly 18 fridge cells forming a connected region
2. Select exactly 10 corridor cells forming a simple path from dock to station
3. No cell is both fridge and corridor
4. Every corridor cell has at least one fridge neighbor
5. All required fridge cells are included
6. No blocked cells are used
