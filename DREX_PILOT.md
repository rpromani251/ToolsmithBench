# When is a reusable tool worth writing?

## What this pilot measures

The decision maker chooses how to check connectivity over one to three
episodes. It sees the public problem, a short description of each remaining
task, available tools and the source size of each action. A fixed menu lets
us evaluate every possible choice locally. No coding model is required.

| Action | Current task | Effect on later tasks |
| --- | --- | --- |
| `inline` | Scan edges repeatedly to propagate reachability | Leave the saved helper unchanged |
| `write_new` | Use a prewritten general graph traversal and its tests | Replace the saved helper with the general version |
| `reuse` | Run the saved checker | Keep it available |

The library starts empty, with an eight-column grid checker, or with the
general checker. Reuse is unavailable when empty. The pilot simulates one
persistent helper slot with trusted local functions. It never executes
source supplied by a model. The coding agent's Docker environment and
persistent Python package library are exercised separately in the harness tests.

## Reproduce offline

Run from the checkout. Each command requires a fresh file.

```bash
python3 -m toolsmithbench.cli drex-pilot --library empty --horizon 1 --output results/pilot/short.json
python3 -m toolsmithbench.cli drex-pilot --library empty --horizon 3 --output results/pilot/long.json
python3 -m toolsmithbench.cli drex-pilot --library grid8 --profile constrained --seed 2026 --output results/pilot/grid.json
```

The default policy is a deterministic rule. Its reports say `scripted`,
contain no model probabilities and have zero inference cost. A generated
instance supplies each task's public input. The harness solves it locally,
checks the answer with the original verifier, and creates connected and
disconnected test cases. The verifier's named connectivity checks provide
the labels. Other constraints such as region size are outside this pilot.
A task passes only if the chosen checker classifies every probe correctly.

The t06 inspection route is a useful trap. Removing a path edge disconnects
the route while keeping the same nodes. A helper that ignores the supplied
edges cannot distinguish those two cases. The t07 warehouse uses ten
columns, so a checker assuming eight columns can misread adjacency.

## Read the report

The primary objective is to maximize the number of tasks passed. Ties go
to the strategy requiring fewer new source bytes. The harness counts the
Python function text, including tests for a new helper, and excludes shared
call sites. Reuse adds zero bytes. Source size is sensitive to formatting
and implementation choices. It is a proxy for effort. No monetary or
runtime savings follow from this ranking.

- `selected` follows the actual choices through the sequence. `baselines`
  gives three fixed policies on the same tasks and initial library.
- `counterfactuals` forces each available action from the same state and
  then reuses the saved helper whenever possible, otherwise inlining.
  These outcomes are conditional on that continuation policy.
- `best_completions` enumerates every legal future sequence conditional on
  each first action. `optimal_actions` includes ties. `best_schedule` gives
  one best sequence from the initial state.
- `probabilities` are the model's choice distribution. Keep them separate
  from the measured returns. A 90% preference for reuse does not imply a
  90% chance of passing. The report includes a state and options hash,
  input and output tokens, estimated inference cost and decision latency.
  Timing covers the SDK call and response validation. It excludes setup,
  precomputing local outcomes and scoring alternative schedules.

For example, with the grid checker at t06, inlining then blindly reusing
the grid checker at t07 passes one of two tasks. Inlining twice passes
both. The first action has different returns under those two continuations.

Varying seeds changes the graphs but can leave the optimal decision
unchanged. The 30 default Phase 2 sequences crossed with three starting
libraries and three horizons yielded only eight distinct best schedules
in the scripted smoke check. This is a small controlled diagnostic.
Repeated versions of the same decision provide little evidence of
generalization. A larger study should hold out entire tool and task families.

## Provider boundary

The optional `.[drex]` extra pins the tested [LiteLLM Decisions SDK](https://docs.litellm.ai/docs/providers/nace).
The SDK test intercepts HTTP in memory and blocks socket connections.
Dependency installation can require network access. Run the tests offline
after installation with `python3 -m pytest -q --strict-config`.

A live pilot requires all of the following in the same invocation.

- The optional SDK and `NACE_API_KEY` on the host.
- `--allow-nace`, `--max-requests` equal to the horizon (one to three),
  and `--max-cost` covering the estimated upper bound.
- Interactive terminal confirmation by typing `APPROVE NACE`.

The SDK calls `nace/drex-max-v2` at Nace directly. It sends the public
decision state and options. No oracle labels, reference answers, or
OpenRouter credentials are needed. The synchronous client rejects a
second outgoing attempt or a different destination. Invalid responses
stop the pilot. An incomplete report records the completed decisions
and attempt count. Check Nace usage before starting again.

The estimated bound uses [Nace's published model limits and price](https://console.nace.ai/docs/drex/reference/models)
of 262,144 tokens per request and $0.04 per million input tokens. The
bound for three requests at that rate is $0.03145728. This is a local
estimate. The provider controls actual billing and any price changes.
The pilot never checks a balance, tops up credit or calls OpenRouter.

## Paired agent study

The [three-way comparison](THREE_WAY.md) adds a rule-based control and can
exercise the agent loop offline with simulated responses. The pilot remains
a separate experiment with a finite menu of implementations.

The end-to-end question is whether the same coding model performs better
when Drex selects its tool strategy. Compare a generator alone with that
generator plus Drex. Match task sequences, starting libraries, available
actions, budgets, model settings and sandbox configuration. Keep each
arm's subsequent library state separate. Alternate arm order and repeat
across seeds. Measure whole-sequence pass counts, total billed cost,
elapsed time, request counts and tool reuse, including all decision
overhead. Report differences over matched sequences with uncertainty.

For a separate action-value study, snapshot a pre-decision workspace and
library, force each feasible action, then use the same continuation policy
and several generator samples per action. Keep the labels hidden until
the decision has been recorded. Compare the decision model's ranking with
empirical returns, including how far its chosen action falls short of the
best observed return. Account for the cost of constructing those labels
separately from deployment cost. This pilot does not run those agent trials.
