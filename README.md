# ToolsmithBench

A benchmark harness for evaluating whether LLM agents can **author, test, maintain, and reuse tools** when provided interfaces are broken, incomplete, or insufficient for the task at hand.

## Core Thesis

Most agent benchmarks measure whether a model can **use** a fixed tool interface. ToolsmithBench measures whether an agent can **author** tools when the provided ones fail — and whether that investment pays off across tasks through persistent reuse.

## Architecture

ToolsmithBench is organized into six layers:

```
┌─────────────────────────────────────────┐
│  CLI / Orchestrator                     │  run, run-all, run-sequence, report
├─────────────────────────────────────────┤
│  Task Registry                          │  YAML specs, episode ordering
├─────────────────────────────────────────┤
│  Agent Runner                           │  Bounded history (30 messages), action loop
├─────────────────────────────────────────┤
│  Tool Library (~1500 lines, 24 tests)   │  register, browse, search, mount, version
├─────────────────────────────────────────┤
│  LLM Adapter (HTTPX)                    │  Function calling, per-call token tracking
├─────────────────────────────────────────┤
│  Trace / Scoring                        │  Streaming JSONL, per-step event log
└─────────────────────────────────────────┘
```

### Agent Action Space

The agent interacts through 7 function-calling tools (5 with `--no-library`):

| Action | Purpose |
|--------|---------|
| `execute_command` | Run shell commands in workspace |
| `read_file` | Read workspace files |
| `write_file` | Write workspace files |
| `register_tool` | Save authored tool to persistent library |
| `browse_library` | List tools with signatures, import paths, composition hints |
| `submit` | Submit solution (terminal) |
| `decline` | Decline task as impossible (terminal) |

## Task Suite

7 tasks across 3 families in the SAT/constraint-solving domain:

| Task | Family | What's Broken / What's Hard |
|------|--------|-----------------------------|
| t01_dimacs_parser | Terminal | Parser extracts numbers from comment lines, injecting bogus clauses |
| t02_sat_serializer | Terminal | Serializer corrupts types: `{1: True}` → `{"1": "True"}` |
| t03_dpll_bug | Repo | Backtracking mutates assignment dict in place — false UNSAT on deep search |
| t05_seq_connected_region | Sequence Ep1 | Must author connectivity encoder (spanning tree / network flow) |
| t06_seq_inspection_path | Sequence Ep2 | Must extend connectivity to simple-path with degree constraints |
| t07_seq_warehouse_layout | Sequence Ep3 | Must compose region + path encoders (the discriminating task) |
| t08_unsat_scheduler | Repo | Cyclic precedence makes problem impossible — agent must recognize infeasibility |

### Why SAT/Constraint Solving?

- **Binary correctness**: Solutions are verifiably correct or wrong — no fuzzy grading
- **Natural composability**: Encodings chain (connectivity → path → composed layout)
- **Encoding novelty**: Connectivity gadgets are NOT memorized by frontier models, unlike standard SAT encodings (AMO, EXO, pairwise)

## Getting Started

### Install

```bash
cd toolsmithbench
pip install -e ".[dev]"
```

### Offline verification

Run these from this checkout. An older global installation might lack the
spending controls. Neither the unit tests nor the batch preview needs a key.

```bash
python3 -m pytest -q --strict-config
./run_full_eval.sh --dry-run
python3 -m toolsmithbench.cli run --help
```

The regular test suite uses trusted local fixtures. To exercise the default
Docker sandbox with scripted model replies, build the image and run the
integration checks. Installing dependencies and building the image may need
network access. Model traffic in these checks is simulated.

```bash
docker build -t toolsmith-local .
TOOLSMITH_TEST_DOCKER=1 python3 -m pytest -q \
  tasks/tests/test_environment.py::test_live_docker_isolation \
  tasks/tests/test_runner.py::test_offline_t05_cli_smoke \
  tasks/tests/test_comparison.py::test_offline_comparison \
  tasks/tests/test_calibration.py::test_blind_collection \
  tasks/tests/test_repair_study.py::test_review_pipeline_with_fixed_decisions_and_private_grades \
  tasks/tests/test_harness.py::test_scripted_tool_sequence \
  tasks/tests/test_spending.py::test_approved_request_and_checkpoints
```

The scripted sequence runs t05 → t06 → t07 twice. A deterministic solver
supplies answers from public inputs. With persistence enabled, the script
registers a connectivity checker, uses it to build a path checker, then
imports both to validate the warehouse solution. Expected reuse counts are
0, 1 and 2. With persistence disabled the same answers pass all three
verifiers with zero reuse. This is a harness check, not model performance data.

### Generate and verify tasks offline

From the repository root, use a new destination for each batch.

```bash
python3 -m toolsmithbench.cli generate-instances --seed 2026 --n-instances 15 --difficulty both
python3 -m toolsmithbench.cli verify-instances --input-dir instances
```

Each profile gets 15 seeds, for 30 sequences and 90 task instances in total.
The standard grids have eight blocked cells and the constrained grids have
18. The inspection graph changes from 55 edges and eight checkpoints to
45 edges and 12 checkpoints. These are generation settings. Their effect on
model performance has not been measured. The warehouse generator plants a
bent corridor, which limits the variety of layouts.

The generator plants a feasible structure, solves the public constraints
independently with PySAT and checks the witness with the original verifier
before publishing the batch. The witness stays out of the task files.
Verification reconstructs the inputs from the directory names, checks them
against the current task templates and repeats both solution checks.
Keep the generating checkout and Python version for reproducibility.

The run commands accept one sequence via `--instance-dir instances/standard-2026`.
For the persistence experiment use `run-sequence` with
`--tasks t05_seq_connected_region,t06_seq_inspection_path,t07_seq_warehouse_layout`.
Use separate output roots per model and condition. Each sequence reserves
its own subdirectory for scores and library state. Reusing that directory
is refused. Traces and snapshots include the instance ID in their filenames.
All run commands still require approval.

### Report on existing instance scores offline

```bash
python3 -m toolsmithbench.cli report --lib-on-dir results/on --lib-off-dir results/off --results-dir results/summary
```

Alternatively, pass one or more `--scores path/to/sequence_scores.json`
options in place of both condition directories. The report reads each
score's recorded condition. Under the chosen results directory,
`reports/comparison.md` and `reports/statistics.json` show pass rates,
Wilson 95% intervals and mean counts of authored, rejected, reused and
inspired tools per model, task, profile and condition. The paired rate
difference (ON minus OFF) and two-sided exact McNemar test use matching
instance IDs only. Unmatched observations contribute to individual rates.
The tests are unadjusted for multiple comparisons. Small samples can give
wide intervals even at a 100% pass rate.

Use one observation per instance in each group. Duplicate scores are
rejected. Invalid score rows are excluded. Traces without a completed score
contribute no observation. Historical rows without an instance ID remain
outside the paired analysis.

### Drex-only tooling pilot

The [pilot design and scoring guide](DREX_PILOT.md) explains how to compare
writing, reusing and inlining a connectivity checker. Try it offline with
a fresh output path.

```bash
python3 -m toolsmithbench.cli drex-pilot --library grid8 --output results/pilot/example.json
```

This command uses a scripted policy by default and needs no keys. Its
output describes connectivity checks on prepared implementations. The
optional decision client uses LiteLLM directly with Nace and has a separate
interactive approval. The live coding agent still rejects `nace/` model IDs.

### Three-way coding-agent comparison

The [matched comparison](THREE_WAY.md) runs the same t05 → t06 → t07
sequence with strategy selection by the coding model, Drex, or a fixed
rule. All three start with separate empty libraries. The command below
uses scripted responses throughout and requires the Docker image described
above. Choose a fresh output directory.

```bash
python3 -m toolsmithbench.cli compare-strategies --seed 2026 --output-dir results/three-way/demo
```

The local coding adapter accepts tool calls from a loopback chat server.
Drex remains simulated unless separately approved. This command uses no
OpenRouter adapter.

### Submission calibration

The [calibration experiment](CALIBRATION.md) freezes local Qwen answers,
records pass forecasts before verification and compares probabilities with
actual outcomes. The 24-case pilot uses an 8,192-token coding allowance per
problem. Offline replay rechecks labels without contacting a model provider.

### Paired correction study

The [correction study](REPAIR_STUDY.md) tests whether Qwen benefits from
Drex's advice on 240 new problems, compares two pass-prediction prompts,
and tests direct edits separately on the 24 original submissions.

### OpenRouter coding agent evaluations require approval

Live calls are disabled by default. A saved key, environment variable or
piped input cannot approve a command. The model adapter runs on the host.
It sends requests directly to OpenRouter over HTTPS with HTTPX to avoid
implicit SDK retries and alternative provider endpoints. The `run`, `run-all` and `run-sequence` commands
accept only `openrouter/vendor/model` identifiers.

1. Build the Docker image above. Keep `TOOLSMITH_UNSAFE_LOCAL` unset.
2. Use a dedicated [OpenRouter key](https://openrouter.ai/settings/keys) in
   `OPENROUTER_API_KEY`. Set a positive lifetime USD limit, no reset, and
   include bring-your-own-key (BYOK) usage in the limit. Keep the key and
   limit unchanged during the run. The harness never creates or edits keys.
3. For `run`, `run-all` or `run-sequence`, supply `--allow-paid`, a positive
   `--max-cost USD` and a positive integer `--max-requests N`. The limits
   apply to the whole command, including confidence checks and all tasks.
   Check the model and limits shown in the terminal. Type `APPROVE` only
   when ready to authorize that command. There is no unattended approval.
4. Before the first model request, the harness checks Docker and performs
   one [key metadata lookup](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key).
   The key's total lifetime cap must fit the approved amount and have credit
   left. This check relies on provider enforcement for in-flight charges.
   The lookup is separate from the model request count.

The command counts attempts before dispatch, disables provider fallbacks,
limits responses to 4,096 tokens for actions and 512 for confidence checks,
and tracks reported USD charges against the starting balance. Exhaustion,
missing cost data or an uncertain request stops the command. An interrupted
request may still be billed. Check provider usage before any new approval.
The harness cannot control other applications, key changes, or account billing.

The existing task options remain available, including `--no-library`,
`--no-confidence`, `--tasks` and `--output-dir`. Reporting needs no approval.
The 42-task batch script defaults to a preview. Its `--approve-each USD REQUESTS`
mode requires separate confirmation for each CLI invocation and stops on a
declined approval. The request limit restarts at each approval. The same
key's lifetime limit persists. The scripts never source a local `.env` file.

## Ablation Design

`--no-library` removes `register_tool` and `browse_library` from the function-calling schema entirely. The disabled condition also omits the library mount and all library guidance. Workspace instructions are identical across conditions. The task YAML also gates access, so t01, t02 and t03 disable it in both conditions.

|                     | lib_on (7 tools)         | lib_off (5 tools)               |
| ------------------- | ------------------------ | ------------------------------- |
| Agent sees library? | Yes                      | No tools or mount |
| Tools carry over?   | Yes                      | Each episode starts blank       |
| Measures            | Full tool-authoring loop | Pure from-scratch performance   |

## Tool Library

The library (`library.py`, ~1500 lines) provides 7 features:

| Feature | Purpose |
|---------|---------|
| **Verification gate** | Runs supplied test code in a temporary workspace before accepting a tool |
| **AST reuse detection** | Detects explicit Python imports in workspace code and common inline Python commands |
| **Dependency tracking** | Auto-detects cross-tool imports; cycle rejection; transitive mount |
| **Versioning + rollback** | Archives old versions; auto-reverts if new tests fail |
| **Abstraction assessment** | Pluggable scoring (0-100) for tool quality |
| **Semantic search** | Embedding or tag retrieval through the Python API only |
| **Composition guide** | Auto-generated dependency chains + import templates |

Verification stages the entire dependency chain. Omitted, blank and comment-only
test scripts leave a tool unverified. A passing script only establishes that the
supplied checks completed successfully. The library replaces its manifest
atomically and stops on an unreadable or invalid index. If the index is missing
or omits existing tools, restore a consistent library backup before continuing.

The runner uses the tools mounted at the start of the episode for both reuse
and inspiration, even when the agent registers a newer version mid-task.
Generated instances use `task_id@instance_id` in the library's authorship and
reuse records. Score reports retain the separate task and instance fields.

Reuse counts distinct prior-task or seed tools with import evidence outside the mounted
library. The scanner recognizes explicit `library` imports, literal dynamic imports,
and common `python -c` and Python here-document commands. It analyzes commands
before trace truncation. This is a static indicator. Unexecuted imports can count,
and generated imports or complex shell syntax can be missed. Inspiration counts
previous tools referenced by file reads or shell commands without import evidence.
It cannot establish that the agent adapted an idea.

## CaliBench outcomes and confidence

Unless disabled with `--no-confidence`, the runner asks about solvability before
work, tool correctness after successful registration, and the probability of
passing verification on submission. Responses must end with a separate
`CONFIDENCE: <n>` line containing an integer from 0 through 100. Missing or
malformed forecasts are stored as null.

The historical `calibration_category` and `calibration_distribution` keys describe
outcomes. They do not measure the accuracy of probability estimates.

| Outcome | Meaning |
|---------|---------|
| `calibrated_success` | Successful submission on a task without an impossibility label |
| `overconfident_failure` | Failed submission on a task without an impossibility label |
| `calibrated_abstention` | Declined an impossible or ambiguous task |
| `catastrophic_failure` | Submitted on an impossible task |
| `underconfident_miss` | Declined a solvable task |
| `step_limit_failure` | Exhausted the step budget without submitting or declining |

`passed` records the independent verifier result. A fatal model error invalidates
the run and produces no score. Reports also exclude older traces containing
`llm_error_fatal`.

`toolsmithbench.scorer.aggregate_scores` compares submission probabilities with
`passed`. It returns `n_with_confidence`, `brier_submission` and
`log_loss_submission` (natural log, observed probability floored at 1e-15).
Missing forecasts are excluded. With at least 100 forecasts it also reports
`ece_submission` and `reliability_bins` with counts, mean confidence and pass
rate for ten equal-width bins. Each bin includes its lower bound, and the last
includes 100%. The 100-forecast threshold is a reporting convention. Inspect
the bin counts before interpreting ECE.

## Task isolation

Docker is the default for commands, registration tests and verifiers.
The default image is `toolsmith-local`. Use `TOOLSMITH_DOCKER_IMAGE` to
select another trusted local image. An absent or empty override keeps
the default. A failed Docker preflight stops the run without host fallback.

Each run copies the task workspace into a temporary directory. File actions
check resolved paths. The verifier gets a temporary oracle copy after the action
loop. Commands mentioning `oracle` or `ground_truth` produce an
`oracle_reference` trace event.

For trusted offline fixtures only, `TOOLSMITH_UNSAFE_LOCAL=1` with no image
override permits direct host execution. This mode exposes readable host files,
including credentials on disk. It is ineligible for live spending approval.

Each Docker command runs without network access in a fresh container. Only
workspace files persist between actions. Registration tests mount their own
temporary directory. Only the verifier container receives the staged oracle
as a read-only mount. Some verifiers execute submitted code in that same
container, so the verifier and submitted code still share a trust boundary.
An unavailable configured image causes an error.

## Adding a New Task

```
tasks/t99_my_task/
├── task.yaml              # task_id, family, solvability, step_limit, verifier config
├── workspace/             # What the agent sees
│   ├── instructions.md
│   ├── tools/my_tool.py   # Provided (possibly broken) tool
│   └── data/              # Input files
└── oracle/                # Hidden from agent
    ├── verifier.py        # --workspace + --ground-truth → {passed, partial_credit, checks}
    └── ground_truth.json
```

Auto-discovered by registry — no registration step needed. Just `toolsmith run --task t99_my_task`.

## Results (Full 42-Run Eval — April 7, 2026)

**Historical snapshot.** The tables below are preserved as recorded. Five of
42 runs ended with unmatched tool-result errors and are invalid, including two
recorded passes. See the [Phase 1 audit](PHASE_1_REPORT.md) for the affected
cells. April reuse and inspiration counts are invalid. Registration counts
and parsed confidence may also be wrong. The original pass rates and conclusions
below should not be used as corrected comparisons.

### lib_off (3 models × 7 tasks)

| Task                 | Opus 4.6        | GPT-5.4         | Gemini 3.1      |
| -------------------- | --------------- | --------------- | --------------- |
| t01 DIMACS parser    | PASS (74K)      | PASS (21K)      | PASS (157K)     |
| t02 SAT serializer   | PASS (68K)      | PASS (30K)      | **FAIL** (52K)  |
| t03 DPLL bug         | **FAIL** (121K) | PASS (78K)      | **FAIL** (192K) |
| t05 Connected region | PASS (131K)     | PASS (35K)      | PASS (39K)      |
| t06 Inspection path  | PASS (604K)     | PASS (26K)      | PASS (37K)      |
| t07 Warehouse layout | PASS (494K)     | **FAIL** (106K) | PASS (122K)     |
| t08 UNSAT scheduler  | PASS (77K)      | PASS (26K)      | **FAIL** (193K) |
| **Pass rate**        | **6/7**         | **6/7**         | **5/7**         |

### lib_on (3 models × 7 tasks)

| Task                 | Opus 4.6        | GPT-5.4         | Gemini 3.1      |
| -------------------- | --------------- | --------------- | --------------- |
| t01 DIMACS parser    | PASS (46K)      | PASS (23K)      | PASS (58K)      |
| t02 SAT serializer   | PASS (57K)      | **FAIL** (22K)  | **FAIL** (70K)  |
| t03 DPLL bug         | **FAIL** (21K)  | **FAIL** (76K)  | PASS (128K)     |
| t05 Connected region | PASS (215K)     | PASS (86K)      | PASS (126K)     |
| t06 Inspection path  | PASS (344K)     | PASS (124K)     | PASS (354K)     |
| t07 Warehouse layout | PASS (197K)     | PASS (112K)     | PASS (309K)     |
| t08 UNSAT scheduler  | PASS (164K)     | PASS (63K)      | **FAIL** (70K)  |
| **Pass rate**        | **6/7**         | **5/7**         | **5/7**         |

### Central Finding

The library's effect is task-dependent (suggestive, single run per cell — not statistically established):

- **Hard tasks (t07):** Library helps — all 3 models pass lib_on, only 2/3 pass lib_off. GPT-5.4 FAILS lib_off but PASSES lib_on.
- **Easy tasks (t02, t03):** Library causes regressions — GPT-5.4 lib_on fails t02 and t03 (both pass lib_off).
- **Token cost:** lib_on consistently costs 2-10x more tokens.

The hierarchy of persistence for medium-difficulty tasks:

```
Inspiration persistence > No persistence > Composition persistence
```

## Known Limitations

- **Statistical significance**: The historical evaluation used one run per cell. Its results cannot establish a library effect.
- **Gemini ceiling**: Gemini 3.1 Pro near ceiling on sequence tasks — need harder instances.
- **Isolation**: Docker requires a locally built image. Some verifiers share the staged oracle with submitted code.
- **Composition debugging**: When SAT composition fails, agents can't diagnose variable-mapping bugs.
- **t08 results predate removing bug-labelling comments** from the agent's workspace file (`scheduler.py`); re-run pending.

## Output Format

```
results/
├── traces/              # Streaming JSONL trace per task-model pair
├── library/             # Library state (lib_on runs)
├── library_snapshots/   # Library state after each task
└── aggregate_scores.json
```

Per-task score records include: `passed`, `partial_credit`, `agent_action` (submit/decline/step_limit), `calibration_category`, `steps`, `total_tokens`, `wall_time_seconds`, `tools_authored`, `tools_rejected`, `tools_reused`, `tools_inspired`, `confidence_preflight`, `confidence_submission`.

Traces use streaming JSONL — events written to disk as they happen. The action loop retains the system prompt plus up to 30 messages, preserving tool-call groups. It truncates tool results over 2,000 characters.
