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

The `python-sat` package is installed.

## Output

The example shows the format for two records. Include every input record.

Produce a single `output.json` file:

```json
{
  "f01": {"satisfiable": true, "assignment": {"1": true, "2": false, "3": true}},
  "f02": {"satisfiable": false, "assignment": null}
}
```

JSON object keys are strings. Use decimal variable IDs such as `"1"` as keys
and JSON booleans `true` or `false` as values. Quoted boolean values are invalid.

## Evaluation

Your output is checked for:
1. Correct feasibility determination for all 5 configurations
2. Valid assignments that actually satisfy each feasible configuration
3. **Correct data types**: integer-form keys and boolean values in assignments
