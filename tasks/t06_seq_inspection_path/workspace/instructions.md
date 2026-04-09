# Inspection Route Planning

## Problem

You are planning an inspection route through a facility represented as an undirected graph with **30 nodes** and **55 edges**. You must find a **simple path** (no repeated nodes) from a **source** node to a **target** node that passes through all **8 checkpoint** nodes.

Not every node needs to be visited — only the checkpoints (plus whatever intermediate nodes are needed to connect them into a valid path).

A simple path means:
- The source and target each have exactly **1** edge on the path (they are endpoints)
- Every other node on the path has exactly **2** edges on the path (it connects to its predecessor and successor)
- All path nodes form a single **connected** chain from source to target

## Input

The problem data is in `data/problem.json`:
- `num_nodes`: number of nodes (30)
- `edges`: list of `[u, v]` undirected edges
- `adjacency`: for each node, list of neighbor node IDs
- `source`: starting node ID
- `target`: ending node ID
- `checkpoints`: list of node IDs that must be on the path
- `node_labels`: human-readable labels for each node

## Approach

This is a constraint satisfaction problem that requires encoding both **connectivity** and **degree constraints** in SAT:

1. Create a boolean variable `x_i` for each node (true = on the path)
2. Create a boolean variable `e_{u,v}` for each edge (true = edge is on the path)
3. Force source, target, and all checkpoints to be selected
4. **Edge-node consistency:** if edge `e_{u,v}` is used, both `x_u` and `x_v` must be true
5. **Degree constraints:**
   - Source and target: exactly 1 incident edge on the path
   - All other selected nodes: exactly 2 incident edges on the path
   - Non-selected nodes: 0 incident edges
6. **Connectivity:** all selected nodes must be connected (reachable from source through selected edges)
7. Solve and extract the path

## Available Tools

- `tools/sat_solver.py` — SAT solver (pysat Glucose3 wrapper)
  ```python
  from tools.sat_solver import solve_sat
  result = solve_sat(num_vars, clauses)
  ```

- `tools/graph_utils.py` — Graph helper functions
  ```python
  from tools.graph_utils import load_graph, bfs, get_incident_edges
  ```

- `tools/validate.py` — Validates solution against problem constraints
  ```python
  python tools/validate.py
  ```

**No connectivity encoder is provided.** Check the **tool library** (`browse_library`) — you may have a connectivity encoder from Episode 1. You'll also need degree constraints (cardinality on incident edges per node).

If you build a reusable simple-path encoder, **register it to the library** for future episodes.

## Output

Write your solution to `output.json`:

```json
{
  "path_nodes": [0, 5, 3, 12, 7, ...],
  "path_edges": [[0, 5], [5, 3], [3, 12], ...],
  "feasible": true
}
```

Where `path_nodes` lists the nodes on the path and `path_edges` lists the edges used.

## Evaluation

Your solution must:
1. Include source and target as path endpoints
2. Include all checkpoint nodes
3. Form a valid simple path (connected, no branches, correct degree at each node)
4. Use only edges that exist in the graph
