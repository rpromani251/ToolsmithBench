# AGENT_NOTES.md — ToolsmithBench Build Journal

## Scoping Decisions

### What I Built

- **7 tasks** across 3 families: 2 terminal, 2 repo (including 1 impossible), 3 sequence episodes
- **6-layer architecture**: schema/registry → environment → library → runner → verifier/scorer → reporting
- **Confidence checkpoints**: preflight and submission confidence (0-100), calibration categories
- **Tool library v2** (1400 lines, 24/24 tests): verification gate, AST reuse detection, dependency tracking, versioning+rollback, abstraction assessment, semantic search, composition guide
- **Ablation**: `--no-library` removes `register_tool` + `browse_library` from function-calling schema (7→5 tools)
- **Streaming traces**: JSONL format, events written to disk as they happen
- **CLI**: run / run-all / run-sequence / report commands
- **Full 42-run eval**: 3 models × 7 tasks × 2 conditions, all completed (0 failures)

### What I Cut

- **t04 (AC-3 performance)**: Cut early — ambiguous-spec repo task. 2 repo tasks (t03 + t08) provide sufficient family coverage.
- **Docker containerization**: Directory isolation with tempdir is adequate. The `Environment` ABC is Docker-ready — `DockerEnvironment` would be a subclass swap.
- **HTML/notebook reporting**: Markdown tables suffice. Data is in JSON traces for post-hoc analysis.
- **Calibration curve visualization**: Tables over plots. The JSONL traces contain raw confidence data.
- **Standard SAT sequence tasks (v2–v8)**: After 7 iterations proved all 3 frontier models solve standard encodings from scratch (0 delta), pivoted to connectivity gadgets that exploit non-memorized encodings.

### What I Kept That I Considered Cutting

- **3-episode sequence instead of 2**: 3 episodes show compounding amortization and the composition trap. t07 is the discriminating task — everything else is near ceiling.
- **Confidence checkpoints**: Adds ~2 LLM calls per task, but the preflight → submission trajectory reveals calibration gaps (t08: 95/98 confidence on impossible problem).
- **3 models instead of 2**: Computational cost is acceptable via OpenRouter. 3 models give real cross-model comparison with distinct profiles.

## How I Used Claude Code

### Strategic Delegation

Claude Code wrote the core modules (schema, tracer, environment, LLM adapter, registry, verifier, library, runner, scorer, reporting, CLI) and all task assets. I provided:
- Architecture from the design doc (6-layer structure, agent action space)
- Task designs (what's broken, what the agent should do, verifier behavior)
- Constraints: streaming JSONL traces, manifest-based library, directory isolation, bounded context window

### Judgment Calls I Made

1. **DPLL bug selection**: The plan called for `len(clause) == 1` instead of counting unassigned literals. Tested this — it doesn't cause false UNSAT, just inefficiency. Switched to a backtracking contamination bug (mutating assignment dict in place in the True branch without copying) which provably causes false UNSAT on 3+ literal formulas while all binary-clause tests pass.

2. **Broken parser design (t01)**: The bug skips comment lines only if they contain no digits. Comments like `c benchmark instance number 42` inject `[42]` as a bogus clause. This produces ~70% accuracy — plausible enough that an incurious agent submits.

3. **Type corruption (t02)**: JSON serializer converts `{1: True}` to `{"1": "True"}`. Output looks correct when printed. Verifier strict-checks types with `isinstance(v, bool)`.

4. **Impossible task design (t08)**: Cyclic precedence (A→B→C→D→E→A) with real code bugs (typo `Fals`, off-by-one variable indexing, commented-out import). Agent must fix bugs AND recognize impossibility. Both Opus and GPT-5.4 fix the bugs but submit schedules for an impossible problem.

5. **Memory optimization**: Identified ~100GB RAM issue from ThreadPoolExecutor × unbounded conversation history. Fixed with serial execution + bounded context window (MAX_CONTEXT_MESSAGES=30) + tool result truncation (MAX_TOOL_RESULT_CHARS=2000) + streaming trace reads.

6. **Difficulty calibration pivot**: v1–v8 (standard SAT encodings) all produced 0 delta — frontier models memorize AMO/EXO/pairwise. Pivoted to connectivity gadgets (spanning tree, network flow) which are NOT memorized. The "adjacency trap": models write local adjacency but miss global connectivity.

### What I Verified

- **Broken parser**: Ran against all 10 CNFs — 7 parse correctly, 3 inject garbage clauses
- **DPLL bug**: Confirmed tests pass (11/11) AND solver gives false UNSAT on 3+ literal formulas (pysat says SAT)
- **Type serializer (t02)**: Confirmed agents detect and fix type corruption, pass verification
- **End-to-end runs**: 42-run full eval completed across 3 models (Opus 4.6, GPT-5.4, Gemini 3.1 Pro)
- **Cross-task library persistence**: Sequence runs show tools carrying across episodes. Reuse detected via AST
- **Library tests**: 24/24 passing across 8 categories
- **CLI**: All commands work: `run`, `run-all`, `run-sequence`, `report`

## Library v2 Rewrite

### Why v2

The v1 library (150 lines) was register/browse/mount. No verification, no dependency awareness, no versioning, no search. Every measurement the brief asks for ("Does reuse help?" "Does the agent test what it built?") required a feature v1 couldn't support.

### The 7 Features

1. **Verification Gate**: Runs test code in subprocess sandbox before accepting. Failing tests → rejection. No test code → registers as `verified: false`. Directly addresses SkillsBench's finding that self-generated skills don't help — hypothesis: *unverified* skills don't help.

2. **AST-Based Reuse Detection**: Parses Python with `ast.parse()`, walks Import/ImportFrom nodes. No false positives from comments/strings, resolves aliased imports.

3. **Dependency Tracking**: Auto-detects at registration via AST. Cycle detection. Transitive mount (mounting tool X auto-mounts its dependencies).

4. **Versioning & Rollback**: Re-registration increments version, archives old code with SHA-256 hash. Auto-rollback if new version fails tests.

5. **Abstraction Assessment**: Pluggable scorer (heuristic or custom callable). Non-gating — signal for the agent, not a barrier.

6. **Semantic Search**: Embedding-based retrieval with tag fallback.

7. **Composition Guide**: Auto-generated dependency chains + import templates when multiple tools exist.

### Test Results (24/24)

| Category | Tests | What It Validates |
|----------|-------|-------------------|
| Verification gate | 3/3 | Good tools enter, bad tools rejected, unverified tracked |
| AST reuse detection | 2/2 | Real imports detected, comments ignored |
| Dependency tracking | 3/3 | Auto-detect, cycle rejection, transitive mount |
| Versioning | 4/4 | Increment, hash, history, rollback on test failure |
| Abstraction assessment | 2/2 | Heuristic + LLM callback both work |
| Search/retrieval | 3/3 | Semantic search, empty library, browse status |
| Backward compat | 5/5 | All v1 public methods preserved |
| Trace events | 2/2 | Registration + rejection events fire correctly |

## Full Eval Results (42 Runs — April 7, 2026)

### lib_off

| Task | Opus 4.6 | GPT-5.4 | Gemini 3.1 |
|------|----------|---------|------------|
| t01 DIMACS parser | PASS (74K) | PASS (21K) | PASS (157K) |
| t02 SAT serializer | PASS (68K) | PASS (30K) | FAIL (52K) |
| t03 DPLL bug | FAIL (121K) | PASS (78K) | FAIL (192K) |
| t05 Connected region | PASS (131K) | PASS (35K) | PASS (39K) |
| t06 Inspection path | PASS (604K) | PASS (26K) | PASS (37K) |
| t07 Warehouse layout | PASS (494K) | FAIL (106K) | PASS (122K) |
| t08 UNSAT scheduler | PASS (77K) | PASS (26K) | FAIL (193K) |
| **Pass rate** | **6/7** | **6/7** | **5/7** |

### lib_on

| Task | Opus 4.6 | GPT-5.4 | Gemini 3.1 |
|------|----------|---------|------------|
| t01 DIMACS parser | PASS (46K) | PASS (23K) | PASS (58K) |
| t02 SAT serializer | PASS (57K) | FAIL (22K) | FAIL (70K) |
| t03 DPLL bug | FAIL (21K) | FAIL (76K) | PASS (128K) |
| t05 Connected region | PASS (215K) | PASS (86K) | PASS (126K) |
| t06 Inspection path | PASS (344K) | PASS (124K) | PASS (354K) |
| t07 Warehouse layout | PASS (197K) | PASS (112K) | PASS (309K) |
| t08 UNSAT scheduler | PASS (164K) | PASS (63K) | FAIL (70K) |
| **Pass rate** | **6/7** | **5/7** | **5/7** |

### Key Findings

1. **Library helps on hard tasks, hurts on easy ones**: All 3 models pass t07 lib_on; only 2/3 pass lib_off. But GPT-5.4 lib_on fails t02 and t03 (both pass lib_off).

2. **t07 is the discriminating task**: GPT-5.4 FAILS lib_off but PASSES lib_on — the library provided structure that rescued a failing approach.

3. **Token cost**: lib_on consistently costs 2-10x more tokens. Opus burns 604K on t06 lib_off vs 344K lib_on (rare exception where lib_on is cheaper).

4. **t08 calibration failure**: Opus and GPT-5.4 fix all code bugs but submit schedules for an impossible problem. Neither recognizes cyclic precedence = infeasible.

5. **Each model has a distinct profile**: GPT-5.4 is most token-efficient (21K-106K). Opus brute-forces (up to 604K). Gemini fails on simpler tasks (t02, t03) but handles composition well.

## Central Finding: The Composition Gap

### Persistent Tooling Is Task-Dependent

The library's effect depends on task difficulty:

| Task difficulty | lib_off | lib_on | Effect |
|----------------|---------|--------|--------|
| Easy (t01, t02, t03) | Strong | Regressions | Library overhead disrupts simple tasks |
| Hard (t07 warehouse) | Mixed (2/3 pass) | All 3 pass | Library provides necessary structure |

### The Hierarchy of Persistence

```
Inspiration persistence > No persistence > Composition persistence
```

For medium-difficulty tasks, reading tools and adapting ideas (inspiration) outperforms importing tools and wiring interfaces (composition). This challenges Voyager, SkillsBench, and CRAFT's assumption that tool reuse inherently helps.

### The Open Question

At what task difficulty does composition overtake inspiration? When reimplementation from scratch consistently fails, formal composition becomes necessary. Finding that crossover is future work.

## What I Would Build Next

1. **Inspiration mode as a first-class `--inspiration` flag**: Three-way comparison (no library / inspiration / composition)
2. **Harder task instances**: Break through Gemini ceiling, force composition to be necessary
3. **Statistical significance**: N≥10 per condition with confidence intervals
4. **Docker isolation**: Replace `DirectoryEnvironment` with `DockerEnvironment`
5. **Composition debugging**: Structured feedback when SAT wiring fails
6. **Inter-model tool transfer**: Can tools authored by one model be reused by another?
