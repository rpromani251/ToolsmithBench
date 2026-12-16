#!/bin/bash
# ToolsmithBench Full Evaluation — Serial Execution
#
# Runs all 42 task evaluations serially (one at a time) to minimize memory usage.
# Phase 1: lib_off — 7 tasks per model (3 models = 21 runs)
# Phase 2: lib_on  — 7 tasks per model (3 models = 21 runs)
#
# Usage:
#   ./run_full_eval.sh              # preview only
#   ./run_full_eval.sh --approve-each USD REQUESTS  # one approval per invocation
#   ./run_full_eval.sh --dry-run    # print commands without executing

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

DRY_RUN=true
if [[ "$#" == 3 && "${1:-}" == "--approve-each" ]]; then
    DRY_RUN=false
    LIMITS=(--allow-paid --max-cost "$2" --max-requests "$3")
elif [[ "$#" != 0 && ( "$#" != 1 || "$1" != "--dry-run" ) ]]; then
    echo "Usage: $0 [--dry-run | --approve-each USD REQUESTS]" >&2
    exit 2
fi

TIMESTAMP=$(date +%Y%m%d_%H%M)
RESULTS_BASE="results/eval_${TIMESTAMP}"
if ! $DRY_RUN; then mkdir -p "$RESULTS_BASE"; fi

MODELS=(
    "openrouter/anthropic/claude-opus-4.6"
    "openrouter/openai/gpt-5.4"
    "openrouter/google/gemini-3.1-pro-preview"
)
MODEL_SLUGS=(opus46 gpt54 gemini31)

ALL_TASKS=(
    t01_dimacs_parser
    t02_sat_serializer
    t03_dpll_bug
    t05_seq_connected_region
    t06_seq_inspection_path
    t07_seq_warehouse_layout
    t08_unsat_scheduler
)

echo "============================================"
echo " ToolsmithBench Full Evaluation (serial)"
echo " Started: $(date)"
echo " Output:  $RESULTS_BASE"
echo "============================================"

FAILED=0
RUN_COUNT=0
TOTAL_RUNS=$(( ${#MODELS[@]} * ${#ALL_TASKS[@]} * 2 ))

# ═══════════════════════════════════════════
#  PHASE 1: lib_off (each model × each task, one at a time)
# ═══════════════════════════════════════════
echo ""
echo "─── Phase 1: lib_off (3 models × 7 tasks = 21 runs) ───"

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    slug="${MODEL_SLUGS[$i]}"
    out_off="${RESULTS_BASE}/${slug}_lib_off"
    if ! $DRY_RUN; then mkdir -p "$out_off"; fi

    for task in "${ALL_TASKS[@]}"; do
        RUN_COUNT=$((RUN_COUNT + 1))

        if $DRY_RUN; then
            echo "[DRY] (${RUN_COUNT}/${TOTAL_RUNS}) ${slug} lib_off: ${task}"
        else
            echo ""
            echo "── (${RUN_COUNT}/${TOTAL_RUNS}) ${slug} lib_off: ${task} ──"
            if ! python3 -m toolsmithbench.cli run "${LIMITS[@]}" --task "$task" --model "$model" --no-library --output-dir "$out_off" 2>&1; then
                echo "WARNING: ${slug} lib_off ${task} failed"
                exit 1
            fi
        fi
    done
done

# ═══════════════════════════════════════════
#  PHASE 2: lib_on (each model runs all tasks sequentially for library persistence)
# ═══════════════════════════════════════════
echo ""
echo "─── Phase 2: lib_on (3 models × 7 tasks = 21 runs) ───"

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    slug="${MODEL_SLUGS[$i]}"
    out_on="${RESULTS_BASE}/${slug}_lib_on"

    RUN_COUNT=$((RUN_COUNT + 1))

    if $DRY_RUN; then
        echo "[DRY] (${RUN_COUNT}/${TOTAL_RUNS}) ${slug} lib_on: all 7 tasks sequential"
        RUN_COUNT=$((RUN_COUNT + 6))  # account for the 7 tasks
    else
        echo ""
        echo "── ${slug} lib_on: 7 tasks sequential ──"
        if ! python3 -m toolsmithbench.cli run-all "${LIMITS[@]}" --model "$model" --output-dir "$out_on" 2>&1; then
            echo "WARNING: ${slug} lib_on failed"
            exit 1
        fi
        RUN_COUNT=$((RUN_COUNT + 6))
    fi
done

if $DRY_RUN; then
    echo ""
    echo "[DRY] Total: ${TOTAL_RUNS} task runs, fully serial"
    exit 0
fi

# ═══════════════════════════════════════════
#  Aggregate & Report
# ═══════════════════════════════════════════
echo ""
echo "─── Aggregating lib_off results ───"

for slug in "${MODEL_SLUGS[@]}"; do
    off_dir="${RESULTS_BASE}/${slug}_lib_off"
    python3 -c "
import json, glob, pathlib
traces = sorted(glob.glob(str(pathlib.Path('${off_dir}') / 'traces' / '*.jsonl')))
scores = []
for t in traces:
    with open(t) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get('event_type') == 'scores':
                scores.append(ev['data'])
pathlib.Path('${off_dir}/aggregate_scores.json').write_text(json.dumps(scores, indent=2))
print(f'  ${slug} lib_off: {len(scores)} task scores aggregated')
" 2>/dev/null || echo "  WARNING: ${slug} lib_off aggregation failed"
done

echo ""
echo "─── Generating Reports ───"

for slug in "${MODEL_SLUGS[@]}"; do
    on_dir="${RESULTS_BASE}/${slug}_lib_on"
    off_dir="${RESULTS_BASE}/${slug}_lib_off"

    if [ -d "${on_dir}/traces" ]; then
        python3 -m toolsmithbench.cli report \
            --results-dir "$on_dir" \
            --lib-on-dir "$on_dir" \
            --lib-off-dir "$off_dir" \
            2>/dev/null || echo "WARNING: report for ${slug} failed"
        echo "Report: ${on_dir}/reports/comparison.md"
    fi
done

echo ""
echo "============================================"
echo " Evaluation Complete: $(date)"
echo " Results: $RESULTS_BASE"
echo " Failed:  ${FAILED} / ${TOTAL_RUNS}"
echo "============================================"
