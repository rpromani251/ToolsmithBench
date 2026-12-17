# Does Drex help Qwen correct failures?

This study separates three decisions. Can Drex tell when a draft will
fail? Can it choose a better answer from a pair? Does Qwen benefit from
seeing its recommendation? The original 24 submissions also support a
separate, exploratory test of direct edits.

## Fresh problems and candidate generation

The plan fixes 40 new seeds (5000–5039), two difficulty profiles and
three tasks per profile. The 240 generated inputs are checked for
solvability before use. None of these seeds occur in the [calibration
pilot](CALIBRATION.md).

The program library comes from the pilot. Include every Qwen program
that produced a structurally usable candidate, regardless of its grade.
Deduplicate identical Python syntax trees. Shuffle the programs for
each problem, execute them serially in isolated Docker workspaces and
take the first two distinct, well-formed answers. Each program has a
one-second CPU limit and a six-second container timeout. A tool that
returns no usable answer contributes no candidate. If fewer than two
answers are available, ask local Qwen to fill the remaining slots with
up to three 768-token direct JSON requests. Ignore differences in array
order, edge orientation and feasibility flags when checking uniqueness.
Answers are never selected by grade.

A seeded schedule balances draft selection and A/B position separately
within each task and profile. The two answers may share code or context.
When a direct answer fills the second slot, it can see the first. The
designation of one as the draft happens after both were proposed. This
estimates the effect of selection over a fixed pool of potential answers.
It does not estimate how often an agent can generate a fix from scratch.
Single-candidate problems retain their draft in every selection arm.

## Prompts and controls

For each draft, send two separate binary choices with identical public
inputs. One uses the [original question](toolsmithbench/calibration.py).
The other appends [task-specific checks](toolsmithbench/repair_study.py)
and asks the model to ignore feasibility claims. Each returns a pass
probability. The gate policies replace a rejected draft whenever an
alternative exists. These policies can break correct answers.

For pairs, a third Drex decision explicitly chooses A or B. That
probability is a preference between candidates, not an estimate of the
absolute chance of passing. Qwen reviews the pair in two independent
conversations using the same system prompt, ordering and temperature.
Only one conversation gives it Drex's recommendation and choice
probability. The order of the two conversations alternates. A malformed
vote retains the draft. Neither sees the original designation, the
candidate source, the other Qwen vote, or any verifier feedback.

The main comparison is Qwen with advice versus Qwen without advice.
Other controls are keeping the draft, always switching, using Drex's
choice directly, and accepting the alternative only if the public
validator rejects the draft and accepts the alternative. The oracle
ceiling counts problems with at least one verified correct candidate.
The public validator and private verifier run separately in Docker
after the votes are frozen. The report independently reruns the trusted
verifiers and checks the hashes before computing scores.

An exploratory check tests a potential shortcut. Some candidate JSON
objects claim feasibility. One baseline switches only when the draft lacks
a positive claim and the alternative claims success. Also compare the
policies on pairs where both answers claim success.

The tie rule asks both reviewers to choose A when indifferent. A post-hoc
position check exchanges A and B for the first two paired problems per
task and profile. It exchanges the labels on the saved Drex advice too,
so the recommended content stays constant. No additional Nace requests
are required.

## Direct repairs

For the original 24 pilot answers, ask Drex to identify the first likely
constraint violation or indicate that none is apparent. Give Qwen the same
draft and checklist twice. One prompt adds the concern selected by Drex.
Both can reply KEEP or write a revised JSON submission in 768 tokens.
There is no alternative solution, Python execution or iterative feedback.
Invalid edits retain the draft. The two interventions are graded only
after both answers are recorded. Report fixes and regressions separately
from the 240-problem selection results. These pilot cases were used in
development and provide exploratory evidence only.

## Reproduction and spending

Use the [local Qwen and Docker setup](THREE_WAY.md#apple-silicon-smoke-run-with-colima-and-llamacpp),
with an 8,192-token context, explicit reasoning disabled, and a fresh
output directory. Use only a trusted pilot directory from the calibration
collector. Preserve its source files. Program selection, solver timeouts
and inference behavior depend on the model build and host.

Set the two paths below in the checkout. The example uses the original
local pilot and a fresh run folder. No weights, private traces or credentials
are distributed with the repository.

```bash
pilot=results/calibration-4100-local/pilot
root=results/new-repair-study
python3 -m toolsmithbench.repair_experiment prepare --root "$root" --pilot "$pilot"
python3 -m toolsmithbench.repair_experiment pairs --root "$root" --local-model qwen3.5-9b --local-port 18392
```

To reproduce the full run, invoke the remaining stages in order using
`python3 -m toolsmithbench.repair_experiment STAGE --root "$root"`.
Each Nace stage requires deliberate authorization. All other stages can
run without a provider key.

| Stage | Additional options | Action |
|---|---|---|
| predict | Explicit Nace approval | Forecast each draft and choose between available answers |
| reviews | Local model and port as above | Record both Qwen votes |
| grade | None | Run public and private checks |
| diagnose | Explicit Nace approval and `--pilot "$pilot"` | Diagnose the 24 pilot cases |
| edits | Local model, port and `--pilot "$pilot"` | Revise and grade the pilot answers |
| reverse | Local model and port | Check position sensitivity |

Explicit Nace approval requires the pinned LiteLLM extra, a Nace key,
`--allow-nace` and interactive approval of each batch of at most three
requests. The harness uses Nace directly. It never needs an OpenRouter
key. The cumulative guard sums the recorded input costs across both
Nace stages in the same root and reserves the maximum for the next
batch before sending it. It stops above an estimated $1. The estimate
uses the pinned model's documented input limit and price. This is a
per-directory estimate, not a provider-enforced account cap. A failed
request can be billable. An incomplete record stops further requests.
Check provider usage before manual recovery. Preserve the original
directory to resume completed batches without paying twice.

Generate a new report offline after the main and direct-edit runs finish.

```bash
python3 -m toolsmithbench.repair_report "$root" "$pilot" --output "$root/summary.json"
```

Report differences in absolute pass rate on the same problems. The
95% percentile intervals resample whole seeds with replacement 10,000
times, keeping all six observations and all paired variants together.
The intervals describe variation over these seeds, conditional on the
chosen tasks, model settings and frozen tools. They omit variation from
generating a new tool library. The task-only calibration baseline uses
the pass rate for that task on the other 39 seeds. Five equal-width
bins summarize calibration. A negative checklist-minus-original Brier
difference favors the checklist. Recorded request durations include
client overhead and cache effects. They do not time a deployed policy.
