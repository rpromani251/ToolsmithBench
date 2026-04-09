# DPLL SAT Solver

A basic implementation of the Davis-Putnam-Logemann-Loveland (DPLL) algorithm for propositional satisfiability.

## Usage

```python
from dpll import dpll_solve

result = dpll_solve(num_vars=3, clauses=[[1, 2], [-1, 3], [2, 3]])
print(result)
# {"satisfiable": True, "assignment": {1: True, 2: True, 3: True}}
```

## Algorithm

1. **Unit propagation**: If a clause has exactly one literal, that literal must be true.
2. **Pure literal elimination**: If a variable appears with only one polarity, assign it that polarity.
3. **Branching**: Choose an unassigned variable, try both truth values recursively.

## Testing

```bash
python -m pytest test_dpll.py -v
```
