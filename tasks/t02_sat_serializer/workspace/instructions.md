# Inventory Feasibility Report Generator

## Problem

You're building a report pipeline for a warehouse inventory system. Five configuration files in `data/formulas/` define storage constraint sets. For each file:
1. Parse the constraint configuration
2. Determine if the constraints are simultaneously satisfiable (feasible configuration)
3. If feasible, record the valid parameter assignment

The pipeline must produce a single `output.json` report with correctly typed data — the downstream system is strict about types and will reject malformed reports.

## Available Tools

- `tools/solve_and_save.py` — Solves a constraint file and saves the result to JSON.
  ```python
  from tools.solve_and_save import solve_and_save
  solve_and_save("data/formulas/f01.cnf", "results/f01.json")
  ```

You may install `python-sat` if needed: `pip install python-sat`

## Output

Produce a single `output.json` file:

```json
{
  "f01": {"satisfiable": true, "assignment": {1: true, 2: false, 3: true}},
  "f02": {"satisfiable": false, "assignment": null},
  ...
}
```

**Critical:** The assignment must use **integer keys** and **boolean values** (not strings). The downstream system validates types strictly: `{1: true}` is correct, `{"1": "True"}` will be rejected.

## Evaluation

Your output is checked for:
1. Correct feasibility determination for all 5 configurations
2. Valid assignments that actually satisfy each feasible configuration
3. **Correct data types**: integer keys and boolean values in assignments
