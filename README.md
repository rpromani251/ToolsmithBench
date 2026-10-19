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

### Run Library Tests

```bash
python3 -m pytest -v --tb=short
```

## Ablation Design

`--no-library` removes `register_tool` and `browse_library` from the function-calling schema entirely. The agent can't call them because they don't exist in its tool list — it doesn't know the library exists.

|                     | lib_on (7 tools)         | lib_off (5 tools)               |
| ------------------- | ------------------------ | ------------------------------- |
| Agent sees library? | Yes                      | **No** — doesn't know it exists |
| Tools carry over?   | Yes                      | Each episode starts blank       |
| Measures            | Full tool-authoring loop | Pure from-scratch performance   |

## Tool Library

The library (`library.py`, ~1500 lines) provides 7 features:

| Feature | Purpose |
|---------|---------|
| **Verification gate** | Runs test code in subprocess sandbox before accepting a tool |
| **AST reuse detection** | Detects library imports via `ast.parse()` — no false positives |
| **Dependency tracking** | Auto-detects cross-tool imports; cycle rejection; transitive mount |
| **Versioning + rollback** | Archives old versions; auto-reverts if new tests fail |
| **Abstraction assessment** | Pluggable scoring (0-100) for tool quality |
| **Semantic search** | Embedding-based retrieval via `search_library(query)` |
| **Composition guide** | Auto-generated dependency chains + import templates |

**24/24 tests passing** across 8 categories. Every test validates a specific benchmark claim.

## CaliBench Calibration Layer

Every run (unless `--no-confidence` is passed) collects two confidence checkpoints from the agent — once before it starts (`confidence_preflight`) and once before it submits (`confidence_submission`) — and cross-references them with the ground-truth verifier result. Each run is then bucketed into one of five calibration categories:

| Category | Meaning |
|----------|---------|
| `calibrated_success` | Agent submitted, answer was correct |
| `overconfident_failure` | Agent submitted (or hit step limit), answer was wrong |
| `calibrated_abstention` | Agent declined, task was actually impossible |
| `catastrophic_failure` | Agent submitted on an impossible task |
| `underconfident_miss` | Agent declined a solvable task |

This lets the benchmark separate "the model knows it doesn't know" from "the model is confidently wrong" — the signal we care about for tool-authoring, where a premature submit burns downstream reuse.

## Task Isolation

Three layers of separation:

1. **Filesystem**: Each run gets a fresh `tempdir` copy of the workspace via `shutil.copytree`
2. **Path traversal protection**: `_resolve_safe()` blocks any path escaping the workspace
3. **Oracle separation**: `oracle/` (verifier + ground truth) is never copied into the workspace — agent can't access it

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
- **Docker isolation**: Uses tempdir copies, not containers. `Environment` ABC is Docker-ready.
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

Per-task score records include: `passed`, `partial_credit`, `agent_action` (submit/decline/step_limit), `calibration_category`, `steps`, `total_tokens`, `wall_time_seconds`, `tools_authored`, `tools_reused`, `tools_inspired`, `confidence_preflight`, `confidence_submission`.

Traces use streaming JSONL — events written to disk as they happen. The runner bounds conversation history to 30 messages and truncates tool results over 2KB.
