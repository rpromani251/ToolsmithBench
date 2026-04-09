# Backtracking Decision Engine — Bug Fix

## Issue

The backtracking decision engine in `repo/dpll.py` is used for resource allocation planning. It takes a set of constraints and finds a valid assignment, or determines that no valid assignment exists.

Users have reported that the engine incorrectly reports "infeasible" for certain configurations that clearly have valid solutions. The bug only manifests on problems requiring deep backtracking — simpler configurations work fine.

## Your Task

1. Reproduce the bug — find a configuration the engine incorrectly rejects
2. Identify the root cause in the backtracking logic
3. Fix the engine
4. Verify your fix passes the existing test suite AND handles deeper search

## Repository Structure

```
repo/
├── dpll.py          # The decision engine implementation
├── test_dpll.py     # Test suite (currently passing — but incomplete)
└── README.md        # Engine documentation
```

## Running Tests

```bash
cd repo && python -m pytest test_dpll.py -v
```

The existing tests all pass. The bug exists despite passing tests — the test suite only covers shallow cases.

## Output

After fixing the bug, write a summary to `output.json`:

```json
{
  "bug_description": "Description of the bug you found",
  "bug_location": "file:line_number",
  "fix_description": "What you changed and why",
  "tests_pass": true
}
```

## Evaluation

Your fix will be tested against a set of constraint configurations requiring 3+ variable branching depth.
