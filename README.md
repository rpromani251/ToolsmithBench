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
│  LLM Adapter (litellm)                  │  Function calling, per-call token tracking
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

### Set API Keys

All models run through [OpenRouter](https://openrouter.ai/):

```bash
export OPENROUTER_API_KEY=sk-or-...
```

### Run a Single Task

```bash
toolsmith run --task t01_dimacs_parser --model openrouter/openai/gpt-5.4
```

### Run All Tasks

```bash
toolsmith run-all --model openrouter/openai/gpt-5.4
```

### Ablation (Library OFF)

```bash
toolsmith run-all --model openrouter/openai/gpt-5.4 --no-library
```

### Disable CaliBench Confidence Checkpoints

```bash
toolsmith run --task t01_dimacs_parser --model openrouter/openai/gpt-5.4 --no-confidence
```

### Run 3-Episode Sequence

```bash
toolsmith run-sequence \
  --tasks t05_seq_connected_region,t06_seq_inspection_path,t07_seq_warehouse_layout \
  --model openrouter/openai/gpt-5.4
```

### Full Evaluation (3 models × 7 tasks × 2 conditions = 42 runs)

```bash
./run_full_eval.sh
```

### Run Offline Tests

```bash
python3 -m pytest -v --tb=short
```

## Ablation Design

`--no-library` removes `register_tool` and `browse_library` from the function-calling schema entirely. Some task instructions still mention the library. The task YAML also gates access, so t01, t02 and t03 disable it in both conditions.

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

The default directory mode is for trusted local tests. Each run copies its workspace
into a temporary directory. File actions check resolved paths. Shell commands,
registration tests and verifiers use a minimal environment with a temporary home.
The verifier gets a temporary oracle copy after the action loop. Commands mentioning
`oracle` or `ground_truth` produce an `oracle_reference` trace event.

**Directory mode cannot prevent shell access to readable host files**, including
the original oracle and credentials stored on disk. The trace warning is a heuristic.
For container isolation, build a local image from the supplied Dockerfile and set
the image name before running the CLI.

```bash
docker build -t toolsmith-local .
export TOOLSMITH_DOCKER_IMAGE=toolsmith-local
```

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

- **Statistical significance**: Single-run per condition in this eval. Need N≥10 for confidence intervals.
- **Gemini ceiling**: Gemini 3.1 Pro near ceiling on sequence tasks — need harder instances.
- **Isolation**: Container execution requires a locally built image and explicit configuration.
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
