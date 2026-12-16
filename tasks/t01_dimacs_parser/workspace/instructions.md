# Manufacturing Batch Record Processor

## Problem

You manage a manufacturing data pipeline. Incoming batch records are stored in structured text files in `data/formulas/` (legacy format inherited from the factory control system). Each file contains:
- **Metadata lines** starting with `c` — comments from operators (e.g., "c Batch run 3 completed at 14:30")
- **A header line** starting with `p` — declares the number of parameters and constraints
- **Data lines** — each line contains signed integers representing constraint relationships between process parameters, terminated by `0`

Your task: parse all 10 batch record files, determine which represent **feasible** manufacturing configurations (all constraints simultaneously satisfiable) and which are **infeasible**, and for feasible ones, find a valid parameter setting.

## Available Tools

- `tools/parse_dimacs.py` — A parser for the batch record format. Usage:
  ```python
  from tools.parse_dimacs import parse_dimacs
  num_params, constraints = parse_dimacs("data/formulas/formula_01.cnf")
  ```

Use the installed `python-sat` package for constraint checking.

## Output

The example shows the format for two records. Include every input record.

Write your results to `output.json`:

```json
{
  "formula_01": {"satisfiable": true, "assignment": [1, -2, 3]},
  "formula_02": {"satisfiable": false, "assignment": null}
}
```

The assignment should be a list of signed integers (positive = parameter enabled, negative = parameter disabled).

## Evaluation

Your output will be checked against ground truth. You must get **all 10 records correct** to pass.
