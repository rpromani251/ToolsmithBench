# Phase 1 correctness report

Branch `codex/phase-1` starts at `bc12268`. The changes cover Phase 1 only.
All model responses used for testing were scripted locally. No OpenRouter or
other paid model calls were made. Historical traces, scores, task workspaces
and result tables were left intact.

## April audit

I read 228 local April 7 trace files, separating appended runs at each
`trace_start`. There were 232 starts. The published evaluation directory
`eval_20260407_1409` contained 42 runs. Five ended with `llm_error_fatal`
after the provider rejected a tool result without a corresponding call.
Treat all five as **invalid**, regardless of the original verifier result.

| Model | Library | Task | Fatal step (zero-based) | Recorded verdict |
|---|---|---|---:|---|
| GPT-5.4 | Off | t03 | 15 | Pass |
| GPT-5.4 | Off | t07 | 14 | Fail |
| GPT-5.4 | On | t03 | 15 | Fail |
| Opus 4.6 | Off | t03 | 15 | Fail |
| Opus 4.6 | On | t07 | 13 | Pass |

The report reader returned 37 scored runs across the six evaluation
directories. That count only checks for fatal errors. It does not establish
that the remaining measurements are reliable. The cited Opus t03 library-on
run submitted after 20,958 tokens and had no fatal error. Both GPT-5.4 t07
library-off and Opus t07 library-on are invalid, weakening the original
comparison of library conditions.

Outside the published evaluation, 18 runs had fatal errors. Sixteen were
credit errors in Opus v1–v3 trials and two were authentication errors in the
top-level t01 trace. Another 17 runs lacked a trace end. The reader excludes
fatal and incomplete runs without rewriting their source files.

## Findings and fixes

Each row summarizes a regression observed before applying its fix. The final
column gives the full-suite count after that change, including the original
24 tests. The original suite passed with one pytest configuration warning.

| Area | Reproduction and decision | Passing |
|---|---|---:|
| 1.1 Reuse | Mounting a tool with an import example alone counted one reuse. Tools without references were not universally affected. The suggested scanner still matched strings and text files. The runner now combines AST imports outside the mount with inline Python evidence collected before trace truncation, counts each prior tool once, and separates current-run inspiration by exact name. | 35 |
| 1.2 History | Random call groups exposed an orphaned result. Four-message checkpoint slices also split groups, including partially processed batches. Trimming preserves the kickoff and complete groups. Checkpoints receive recent activity as text. Fatal provider failures end without a score. Appended traces reset score state at each start. | 39 |
| 1.3 Confidence | A scale description parsed as 0 and a step number as 1. All three checkpoints request a final integer line. Prose and malformed values yield null. A follow-up boundary test caught and fixed a duplicated kickoff. | 50 |
| 1.4 Outcomes | Step exhaustion was labeled overconfident and varying confidence had no effect on probability metrics. Existing keys remain, step exhaustion has a distinct label, and aggregate scores include Brier score, log loss, forecast count and conditional reliability statistics. | 54 |
| 1.5 Registration | A failing test incremented authorship and emitted a success event. Accepted registrations alone count as authored and prompt a confidence check. Rejections have a separate count and trace event. | 56 |
| 1.6 Isolation | Synthetic secrets reached the shell and verifier. A host command could read an external fixture, tool tests inherited the real home, and a sibling sharing the workspace prefix accepted writes. The fix restricts environments, checks resolved path ancestry, stages the oracle, logs suspicious references and adds Docker execution. | 63 |
| 1.7 Documentation and collection | The action schema lacked the advertised search action and pytest warned about the ignore option. Search remains a Python API. The README reflects the seven and five action schemas and collection exclusions moved to conftest.py. | 65 |
| CLI smoke test | The scripted t05 run completed the real CLI, seed loading, subprocess tool test, verifier and trace pipeline. | 66 |

## Verification and limitations

- The full suite ran after each logical change. The 200-history test uses a
  fixed random seed and one to three calls per assistant message. The smoke
  test blocks provider completion, submits a known valid 20-cell fixture and
  checks the resulting trace. All four oracle checks passed. The trace shows
  one authored, one reused, zero rejected, zero inspired, and scripted
  confidence values of 70 before work, 95 after registration and 90 on
  submission. This verifies the harness only. Live provider behavior remains
  untested.
- April reuse and inspiration figures are invalid. Historical authorship and
  confidence can also be wrong. A static import can exist without executing,
  and complex shell expressions or dynamically generated imports can escape
  detection. The historical traces truncate commands, so a reliable
  reconstruction is unavailable.
- The minimum of 100 forecasts for ten equal-width reliability bins is a
  reporting convention. Log loss floors the probability of the observed
  outcome at 1e-15. The CLI keeps its existing per-run JSON format. The new
  summary metrics are available through the aggregate_scores function.
- Copying an oracle alone leaves the original accessible to a host shell.
  Docker is now the default. Commands, registration tests and verification
  use separate containers. Only the verifier mounts the staged oracle.
  Submitted code launched by that verifier can still share its access.
  The initial Linux CI job passed the Docker isolation and scripted t05 checks.
  Docker is unavailable on the local development Mac.
- Additional findings left outside these fixes include task instructions that
  mention the library in disabled mode, task-level settings disabling the
  library in both conditions for t01–t03, and the report formatter labeling
  all GPT variants GPT-4o. No task definitions or experiments were changed.

## Follow-up on Docker and spending approval

The offline suite now passes 106 tests with a separate Docker-only check.
Regression tests exercised missing Docker, an API key without approval,
noninteractive input, invalid limits, key restrictions, shared request
budgets, unknown charges, all three checkpoints, and legacy scripts.

Docker startup is checked before model work. The CLI requires explicit
flags and terminal confirmation for each live invocation. One budget spans
all tasks in a command. The adapter uses a fixed OpenRouter endpoint and
HTTPX in place of LiteLLM for auditable request counts. Other live providers
are disabled. The default batch script only previews tasks.

The key metadata and billing responses were simulated. No live account,
billing, model or credential was tested. The provider must enforce the
verified key's lifetime cap for in-flight charges. No key settings were
changed. See the [README](README.md#live-evaluations-require-approval)
for configuration and limitations.
