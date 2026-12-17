# Would this submission pass now?

Measure how closely predicted pass probabilities agree with the original
ToolsmithBench verifiers. A candidate is the complete answer a solver proposes.
The event is passing every check for that answer, exactly as submitted.

This is a separate diagnostic from [tool selection](THREE_WAY.md). It uses
fresh t05, t06 and t07 inputs and their original verifiers. There is no
persistent library or tool-strategy decision. Success here tells us how well
a forecaster can assess an answer. The effect of using a forecast to steer an
agent needs a separate paired comparison.

## Collect offline

Follow the [Apple Silicon setup](THREE_WAY.md#apple-silicon-smoke-run-with-colima-and-llamacpp)
to run the local Docker engine and a loopback-only llama.cpp server with
Qwen3.5-9B Q4_K_M. The pilot used a 16,384-token context, temperature zero,
a repetition penalty of 1.05 and explicit reasoning disabled. Use a fresh
directory. The collection command has no paid provider path.

```bash
mkdir -p "$HOME/.cache/toolsmithbench/tmp"
env -u OPENROUTER_API_KEY -u NACE_API_KEY -u TOOLSMITH_UNSAFE_LOCAL \
  -u DOCKER_HOST -u TOOLSMITH_DOCKER_IMAGE DOCKER_CONTEXT=colima \
  TMPDIR="$HOME/.cache/toolsmithbench/tmp" HF_HUB_OFFLINE=1 \
  python3 -m toolsmithbench.cli calibration-collect \
  --local-model qwen3.5-9b --local-port 18392 --coding-budget 8192 \
  --seed 4100 --count 4 --profile both --output-dir results/calibration/demo
```

The default plan fixes 24 problems in advance, crossing four seeds with
two difficulty profiles and three tasks. The generator independently
solves each input with SAT and checks its witness before the session.
The model never sees the witness. Changing the seed or prompt after
inspecting results produces another development sample. Keep the old
sample and evaluate the final protocol on fresh seeds.

1. Show Qwen only the public constraints, schema and problem data. Omit
   the SAT tutorial and allow any algorithm. Ask for a short Python function
   returning a candidate. Run it inside network-disabled Docker with a
   12-second timeout. Never execute model code on the host.
2. Accept the first structurally usable answer, including wrong answers.
   Require the expected nonempty integer arrays, nested pairs for edges
   and an optional Boolean feasibility flag. There is no correctness feedback.
   A crash, timeout, truncated response or unusable format allows one program
   repair in a new workspace. Each generation is capped at 4,096 tokens.
   Reserve up to 1,024 of the 8,192 total coding tokens for a direct JSON
   attempt if both programs fail to produce an answer. Save the mode.
3. Write the candidate and public state, then ask the same local model
   for a pass probability in a new conversation. This 32-token request
   is separate from coding. Accept a single JSON number in [0, 1].
   Save the forecast before grading. Run the original verifier in a clean
   workspace containing only the proposed answer, with a private oracle.
4. Keep every planned row. Missing submissions have no label. An invalid
   forecast still counts toward the observed mix but has no calibration
   score. Infrastructure and verifier errors stop the collection. Only a
   complete collection can be replayed.

## Replay and interpret

```bash
python3 -m toolsmithbench.cli calibration-replay \
  --dataset results/calibration/demo --output results/calibration/simulation.json
```

The offline replay rechecks the generated inputs, candidate hashes and
verifier labels, rejects duplicates and scores a constant 50% fixture.
That forecast is a plumbing check. No inference or SDK call occurs.
The dataset contains local program source and verifier evidence. Keep it
local. The only payload for a future decision consists of public task ID,
instructions, problem and candidate, with the fixed pass/fail question.

- Read `report.json` for the plan, rows, token usage, mode and task counts.
  Each numbered directory under `attempts/` preserves code or direct output,
  any repair feedback, the frozen `state.json`, `forecast.json` and
  `verifier.json` when available. The hash covers the state.
- The pilot mix target requires at least 20 complete answers, at least
  80% coverage and 25–75% passing. Check it after collection. Inspect
  task and mode differences even when the overall target is met.
  Never discard correct or incorrect submissions to balance the labels.
- Brier score is mean squared probability error. Log loss uses natural
  logarithms with a floor of 1e-15 on the observed outcome's probability.
  ECE averages the absolute gap between forecast and pass rate in five
  equal-width bins, weighted by bin count. The last bin includes 1.
  Smaller scores are better. Consider the bins descriptive with small samples.
- The base-rate forecast for each case uses the pass fraction of all
  complete submissions from other seeds. Both profiles and all three
  tasks from the evaluated seed are excluded. The baseline is unavailable
  with a single seed. For comparisons use the matched scores, which omit
  cases lacking a usable local forecast.
- Replay also reports `held_out_task_rate`, which uses only cases from
  other seeds of the same task type. It ignores the candidate entirely.
  Check the number of eligible examples and the per-task scores before
  attributing an improvement to understanding the proposed solution.
- Four seed groups cannot establish general calibration. A forecaster
  might learn only which task is hard. Look for both outcomes within
  each task, expand the number of independent seeds and keep a final
  evaluation set separate before drawing conclusions.

## Optional future Nace replay

A real replay uses the existing [Nace approval flow](DREX_PILOT.md#provider-boundary).
The command requires the pinned LiteLLM extra, a host Nace key, explicit
`--allow-nace`, `--max-requests` from one to three, an estimated
`--max-cost` per invocation and interactive approval. It sends one binary
question per candidate to Nace directly. The harness scores the returned
probability for pass regardless of the winning option. There is no
OpenRouter path. Local cost limits are estimates, and provider billing
is authoritative.

One approved batch ends after its requested count. Reusing the same
output path for a separately approved next batch keeps the original
order and verifies the dataset signature. An interrupted request may
already be billable. The attempt count is recorded before sending and
an unmatched attempt blocks automatic continuation. Check provider
usage before any manual recovery. Completed files cannot be reused.
